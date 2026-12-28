#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"
# ledger files (plaintext keys) are never group- or world-readable
umask 077

usage() {
  cat <<'EOF'
Usage: manage.sh <resource> <action> [opts]

app    create  --name <app> [--admin] [--budget <$>] [--duration <1mo>] [--tpm <n>] [--rpm <n>] [--models a,b,c]
                                            ← a team for an application (e.g. kloudchat) and its key;
                                              no --models: every model, now and later.
                                              --admin: the key's owner is a proxy_admin user, so the
                                              app can create its own users, keys and budgets (it can
                                              also do everything else an admin can; team admins
                                              need a LiteLLM Enterprise license)
       rotate  --name <app>                 ← a new key for the app; the old one is revoked
       delete  --name <app> [--yes]         ← revoke the app's keys, remove its team (and admin user)
       list

team   create  --alias <name> [--budget <$>] [--duration <1mo>] [--tpm <n>] [--rpm <n>] [--models a,b,c]
                                            ← no --models: every model, now and later
       list
       delete  --id <team_id>
       models  --id <team_id> --models a,b,c ← replace a team's model list (all: every model)
       sync                                 ← drop models gone from the catalogue from team lists

user   list
       delete  --id <email>
       usage   [--user <email>]             ← spend vs monthly budget
       topup   --user <email> --amount <N>  ← monthly limit +$N until the next budget reset;
                                              reverted by the next user usage/topup run (cron it)

       Applications holding an app key create their own users and keys.

key    issue   --user <email> [--team <alias>] [--alias <name>] [--budget <$>] [--rpm <n>] [--tpm <n>]
                                            ← no --team: a key outside any team
       issue   --service <name> [--budget <$>] [--rpm <n>] [--tpm <n>]   ← service account (500 RPM, 1M TPM unless given)
       list    [--user <email>]             ← LiteLLM view: alias, token hash (revoke takes it)
       show    [--user <email>]             ← plaintext keys from the local ledger
       revoke  --key <sk-... or token hash>

EOF
  exit "${1:-1}"
}

require_arg() { [[ -n "$2" ]] || { err "$1 required"; exit 1; }; }
require_email() {
  [[ "$2" =~ ^[^@]+@[^@]+\.[^@]+$ ]] || { err "$1 must be email: $2"; exit 1; }
}
# Flag value guard: `--foo) need_val "$@"; foo="$2"; shift 2 ;;`
need_val() { [[ -n "${2:-}" ]] || { err "$1 requires a value"; exit 1; }; }

cmd_team_create() {
  local alias="" budget=9999 duration=1mo tpm=1000000 rpm=500 models=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --alias)    need_val "$@"; alias="$2";    shift 2 ;;
      --budget)   need_val "$@"; budget="$2";   shift 2 ;;
      --duration) need_val "$@"; duration="$2"; shift 2 ;;
      --tpm)      need_val "$@"; tpm="$2";      shift 2 ;;
      --rpm)      need_val "$@"; rpm="$2";      shift 2 ;;
      --models)   need_val "$@"; models="$2";   shift 2 ;;
      *) err "Unknown: $1"; exit 1 ;;
    esac
  done
  require_arg --alias "$alias"

  local existing; existing=$(team_id_by_alias "$alias") || exit 1
  if [[ -n "$existing" ]]; then
    echo "team exists: $alias (id=$existing)"; echo "$existing"; return 0
  fi

  # no --models: an empty list, every model now and later
  local models_json; models_json=$(tr ',' '\n' <<<"$models" | jq -R 'select(length > 0)' | jq -s .)
  local payload; payload=$(jq -n \
    --arg a "$alias" --argjson b "$budget" --arg d "$duration" \
    --argjson tpm "$tpm" --argjson rpm "$rpm" --argjson m "$models_json" \
    '{team_alias:$a, max_budget:$b, budget_duration:$d, tpm_limit:$tpm, rpm_limit:$rpm, models:$m}')
  local result; result=$(litellm_post "/team/new" "$payload")
  local team_id; team_id=$(echo "$result" | jq -r '.team_id')

  local cache="${DATA_DIR}/teams.json"
  if ! mkdir -p "${DATA_DIR}" 2>/dev/null; then
    warn "could not write ${DATA_DIR} — team not cached locally"
  elif [[ -f "$cache" ]]; then
    if jq --argjson r "$result" '. += [$r]' "$cache" > "${cache}.tmp"; then
      mv "${cache}.tmp" "$cache"
    else
      rm -f "${cache}.tmp"
      warn "failed to update teams.json — jq error"
    fi
  else
    echo "[$result]" > "$cache"
  fi
  echo "team created: $alias (id=$team_id)"
  echo "$team_id"
}

cmd_team_list() {
  litellm_get "/team/list" | jq -r '.[] | "\(.team_id)\t\(.team_alias)\tbudget:\(if .max_budget == null then "unlimited" else "\(.max_budget)$" end)\tmodels:\(if (.models // []) == [] then "all" else (.models | join(",")) end)"'
}

# Drop a team from the local record of created teams
__forget_team() {
  local cache="${DATA_DIR}/teams.json"
  [[ -f "$cache" ]] || return 0
  if jq --arg id "$1" 'map(select(.team_id != $id))' "$cache" > "${cache}.tmp" 2>/dev/null; then
    mv "${cache}.tmp" "$cache"
  else
    rm -f "${cache}.tmp"
  fi
}

cmd_team_delete() {
  local id=""
  while [[ $# -gt 0 ]]; do case "$1" in --id) need_val "$@"; id="$2"; shift 2 ;; *) shift ;; esac; done
  require_arg --id "$id"
  litellm_post "/team/delete" "$(jq -n --arg id "$id" '{team_ids: [$id]}')" | jq .
  __forget_team "$id"
}

# Restricted teams: models no list names any more are dropped; nothing is added.
# Kept regardless: any local/<id> in models.yaml (a node on hold comes back), any
# OpenRouter model lib.sh or models.yaml names (exclusions can lift), any :free
# model (taken from the live catalogue, which a run may not reach);
# every local/* while a bare-URL endpoint exists (its names are known only while it
# answers); OpenRouter models without an OpenRouter key; LiteLLM's own entries
# (wildcards, all-proxy-models, all-team-models, no-default-models).
cmd_team_sync() {
  local models; models="$(litellm_models_csv)"
  [[ -z "$models" ]] && { err "0 litellm models — run gen-litellm-config + restart first"; exit 1; }
  load_model_catalog || exit 1
  local or=0; has_openrouter && or=1
  local bare=0 item
  for item in $(printf '%s,' "$(env_get NODE_ENDPOINTS)" "$(env_get VLLM_ENDPOINTS)" \
                "$(env_get NODE_IMAGE_ENDPOINTS)" "$(env_get IMAGE_ENDPOINTS)" | tr ', ' '\n\n'); do
    [[ "$item" != *=* ]] && bare=1
  done
  # every name a list in lib.sh or models.yaml gives, excluded right now or not:
  # an exclusion (OR_MODEL_EXCLUDE, a run policy) can lift on a later run
  local named=() prov var m
  for prov in "${OR_PROVIDERS[@]}"; do
    var="${prov##*:}_MODELS[@]"
    for m in "${!var}"; do named+=("${prov%%:*}/$m"); done
  done
  for m in "${CATALOG_IDS[@]}"; do [[ -n "${CATALOG_OR[$m]:-}" ]] && named+=("${CATALOG_OR[$m]}"); done
  named+=("${OR_IMAGE_MODELS[@]}" "${OR_AUDIO_MODELS[@]}")
  local models_json; models_json=$( { tr ',' '\n' <<<"$models"; printf 'local/%s\n' "${CATALOG_IDS[@]}"
      printf '%s\n' "${named[@]}"; } | jq -R 'select(length > 0)' | jq -s 'unique')
  local teams; teams=$(litellm_get "/team/list")
  local rows
  rows=$(jq -r --argjson cat "$models_json" --argjson or "$or" --argjson bare "$bare" '
      .[] | select((.models // []) | length > 0)
      | (.models | map(select(. as $m | ($cat | index($m))
          or ($m | contains("*")) or ($m | IN("all-proxy-models", "all-team-models", "no-default-models"))
          or ($m | endswith(":free"))
          or ($bare == 1 and ($m | startswith("local/")))
          or ($or == 0 and ($m | startswith("local/") | not))))) as $kept
      | (.models - $kept) as $gone | select($gone | length > 0)
      | [.team_id, (.team_alias // "-" | if . == "" then "-" else . end), ($kept | tojson), ($gone | join(","))]
      | @tsv' <<<"$teams") \
    || { err "could not read the team list"; exit 1; }
  local n_ok=0 n_fail=0 tid talias kept gone
  while IFS=$'\t' read -r tid talias kept gone; do
    [[ -z "$tid" ]] && continue
    if [[ "$kept" == "[]" ]]; then
      warn "$talias ($tid): none of its models remain (${gone}) — left as is; set a list with team models"
      continue
    fi
    if litellm_post "/team/update" "$(jq -n --arg id "$tid" --argjson m "$kept" '{team_id:$id, models:$m}')" >/dev/null 2>&1; then
      n_ok=$((n_ok+1)); ok "$talias ($tid): dropped ${gone}"
    else
      n_fail=$((n_fail+1)); err "$talias ($tid)"
    fi
  done <<<"$rows"
  echo "team/sync: ${n_ok} updated, ${n_fail} failed"
}

# A restricted team's model list, replaced
cmd_team_models() {
  local id="" models=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --id)     need_val "$@"; id="$2";     shift 2 ;;
      --models) need_val "$@"; models="$2"; shift 2 ;;
      *) err "Unknown: $1"; exit 1 ;;
    esac
  done
  require_arg --id "$id"; require_arg --models "$models"
  local models_json
  if [[ "$models" == all ]]; then
    litellm_post "/team/update" "$(jq -n --arg id "$id" '{team_id:$id, models:[]}')" >/dev/null || exit 1
    ok "team ${id}: every model"; return 0
  fi
  models_json=$(tr ',' '\n' <<<"$models" | jq -R 'gsub("^\\s+|\\s+$"; "") | select(length > 0)' | jq -s .)
  # an empty list would open every model; that takes --models all
  [[ "$models_json" != "[]" ]] || { err "no model named (--models all for every model)"; exit 1; }
  local known unknown
  known=$(litellm_models_csv | tr ',' '\n' | jq -R . | jq -s .)
  unknown=$(jq -r --argjson k "$known" 'map(select(. as $m | $k | index($m) | not)) | join(", ")' <<<"$models_json")
  [[ -z "$unknown" ]] || warn "not in the catalogue: ${unknown}"
  litellm_post "/team/update" "$(jq -n --arg id "$id" --argjson m "$models_json" '{team_id:$id, models:$m}')" >/dev/null \
    || exit 1
  ok "team ${id}: $(jq -r 'join(", ")' <<<"$models_json")"
}

# Application: team app-<name> plus one team key; the team's budget and limits apply
__app_team() { echo "app-$1"; }

# upperbound_key_generate_params of the LiteLLM config as JSON ({} if unreadable)
__key_ceilings() {
  local cfg="${KLOUDLLM_LITELLM_CONFIG_FILE:-${__PROJECT_DIR}/services/litellm/config.yaml}"
  python3 - "$cfg" 2>/dev/null <<'PY' || echo '{}'
import json, sys, yaml
doc = yaml.safe_load(open(sys.argv[1])) or {}
ub = (doc.get("litellm_settings") or {}).get("upperbound_key_generate_params") or {}
print(json.dumps({k: ub[k] for k in ("rpm_limit", "tpm_limit") if isinstance(ub.get(k), int)}))
PY
}

__app_issue_key() {  # $1=name  $2=team_id  [$3=owner user_id]
  local alias="app-$1-key" result key team ceil limits over
  # the key carries the team's rate limits, else the key ceiling would cap the app;
  # LiteLLM refuses a key above the ceiling, so a team limit over it is capped
  team=$(litellm_get "/team/info?team_id=$2" | jq -c '.team_info // {}') || team='{}'
  ceil=$(__key_ceilings)
  limits=$(jq -cn --argjson tm "$team" --argjson c "$ceil" '
    {rpm_limit: $tm.rpm_limit, tpm_limit: $tm.tpm_limit} | with_entries(select(.value != null))
    | with_entries(if $c[.key] != null and .value > $c[.key] then .value = $c[.key] else . end)')
  over=$(jq -rn --argjson tm "$team" --argjson c "$ceil" '
    [("rpm_limit", "tpm_limit") as $k | select($c[$k] != null and ($tm[$k] // 0) > $c[$k])
     | "\($k) \($tm[$k]) > ceiling \($c[$k])"] | join(", ")')
  [[ -z "$over" ]] || warn "key capped at the key ceiling (${over}); raise upperbound_key_generate_params in services/litellm/config.yaml"
  result=$(litellm_post "/key/generate" "$(jq -n --arg a "$alias" --arg t "$2" --arg u "${3:-}" --argjson l "$limits" \
    '{key_alias:$a, team_id:$t, metadata:{kloudllm_app:true}}
     + (if $u == "" then {} else {user_id:$u} end) + $l')") || return 1
  key=$(echo "$result" | jq -r '.key')
  [[ -n "$key" && "$key" != null ]] || { err "no key in the reply"; return 1; }
  record_issued_key "" "$alias" "$2" "$key" null
  echo "$key"
}

cmd_app_create() {
  local name="" budget="" duration=1mo tpm="" rpm="" models="" admin=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --admin)    admin=1; shift ;;
      --name)     need_val "$@"; name="$2";     shift 2 ;;
      --budget)   need_val "$@"; budget="$2";   shift 2 ;;
      --duration) need_val "$@"; duration="$2"; shift 2 ;;
      --tpm)      need_val "$@"; tpm="$2";      shift 2 ;;
      --rpm)      need_val "$@"; rpm="$2";      shift 2 ;;
      --models)   need_val "$@"; models="$2";   shift 2 ;;
      *) err "Unknown: $1"; exit 1 ;;
    esac
  done
  require_arg --name "$name"
  [[ "$name" =~ ^[a-z0-9][a-z0-9-]*$ ]] || { err "--name: lowercase letters, digits and -: $name"; exit 1; }
  local team; team="$(__app_team "$name")"
  local existing; existing=$(team_id_by_alias "$team") || exit 1
  [[ -n "$existing" ]] && { err "app exists: $name (rotate its key with: app rotate --name $name)"; exit 1; }
  local models_json='[]'
  [[ -n "$models" ]] && models_json=$(echo "$models" | tr ',' '\n' | jq -R . | jq -s .)
  local payload; payload=$(jq -n --arg a "$team" --argjson m "$models_json" --arg d "$duration" \
    --arg b "$budget" --arg tpm "$tpm" --arg rpm "$rpm" '
    {team_alias:$a, models:$m}
    + (if $b   == "" then {} else {max_budget:($b|tonumber), budget_duration:$d} end)
    + (if $tpm == "" then {} else {tpm_limit:($tpm|tonumber)} end)
    + (if $rpm == "" then {} else {rpm_limit:($rpm|tonumber)} end)')
  local team_id; team_id=$(litellm_post "/team/new" "$payload" | jq -r '.team_id')
  [[ -n "$team_id" && "$team_id" != null ]] || { err "team creation failed"; exit 1; }
  local owner=""
  if (( admin )); then
    owner="app-$name"
    litellm_post "/user/new" "$(jq -n --arg u "$owner" '{user_id:$u, user_role:"proxy_admin"}')" >/dev/null \
      || { err "creating the admin user $owner failed"; exit 1; }
  fi
  local key; key=$(__app_issue_key "$name" "$team_id" "$owner") || exit 1
  ok "app created: $name (team $team, id=$team_id${owner:+, admin user $owner})"
  echo "KEY: $key"
  echo "  give the application this key and the base URL ${LITELLM_URL%/litellm}/v1"
  echo "  (from another host: ./scripts/setup.sh urls; ledger: ${DATA_DIR}/keys.json)"
}

cmd_app_delete() {
  local name="" yes="${YES:-0}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --name) need_val "$@"; name="$2"; shift 2 ;;
      --yes|-y) yes=1; shift ;;
      *) err "Unknown: $1"; exit 1 ;;
    esac
  done
  require_arg --name "$name"
  local team_id; team_id=$(team_id_by_alias "$(__app_team "$name")") || exit 1
  [[ -n "$team_id" ]] || { err "no such app: $name (./scripts/manage.sh app list)"; exit 1; }
  if [[ "$yes" != 1 ]]; then
    local answer=""
    read -r -p "delete app $name: revoke its keys and remove its team? [y/N] " answer || true
    [[ "$answer" == [yY]* ]] || { echo "nothing deleted"; exit 1; }
  fi
  local listing tokens owner
  listing=$(litellm_get "/key/list?return_full_object=true&team_id=${team_id}") || exit 1
  tokens=$(jq -c '[.keys[].token]' <<<"$listing")
  owner=$(jq -r --arg a "app-$name-key" 'first(.keys[] | select(.key_alias == $a) | .user_id // empty) // ""' <<<"$listing")
  if [[ "$tokens" != "[]" ]]; then
    litellm_post "/key/delete" "$(jq -n --argjson k "$tokens" '{keys: $k}')" >/dev/null \
      || { err "revoking the app's keys failed; nothing else changed"; exit 1; }
  fi
  litellm_post "/team/delete" "$(jq -n --arg id "$team_id" '{team_ids: [$id]}')" >/dev/null \
    || { err "keys revoked, but removing team $team_id failed: manage.sh team delete --id $team_id"; exit 1; }
  __forget_team "$team_id"
  if [[ "$owner" == "app-$name" ]]; then
    litellm_post "/user/delete" "$(jq -n --arg u "$owner" '{user_ids: [$u]}')" >/dev/null \
      || warn "the admin user $owner remains: manage.sh user delete --id $owner"
  fi
  local cache="${DATA_DIR}/keys.json"
  if [[ -w "$cache" ]] && jq --arg a "^app-$name-key(-retired.*)?$" 'map(select((.key_alias // "") | test($a) | not))' \
       "$cache" > "${cache}.tmp" 2>/dev/null; then
    mv "${cache}.tmp" "$cache"; chmod 600 "$cache"
  else
    rm -f "${cache}.tmp"
  fi
  ok "app deleted: $name ($(jq length <<<"$tokens") key(s) revoked, team $team_id removed)"
}

cmd_app_rotate() {
  local name=""
  while [[ $# -gt 0 ]]; do case "$1" in --name) need_val "$@"; name="$2"; shift 2 ;; *) err "Unknown: $1"; exit 1 ;; esac; done
  require_arg --name "$name"
  local team_id; team_id=$(team_id_by_alias "$(__app_team "$name")") || exit 1
  [[ -n "$team_id" ]] || { err "no such app: $name (./scripts/manage.sh app list)"; exit 1; }
  local listing old owner
  listing=$(litellm_get "/key/list?return_full_object=true&team_id=${team_id}")
  old=$(jq -r --arg a "app-$name-key" '[.keys[] | select(.key_alias == $a) | .token] | join(",")' <<<"$listing")
  owner=$(jq -r --arg a "app-$name-key" 'first(.keys[] | select(.key_alias == $a) | .user_id // empty) // ""' <<<"$listing")
  # aliases are unique: each old key steps aside under its own alias until the new one exists
  local tok stamp moved=() key
  stamp=$(date -u +%Y%m%d%H%M%S)
  __app_unretire() {
    local t
    for t in "${moved[@]}"; do
      litellm_post "/key/update" "$(jq -n --arg k "$t" --arg a "app-$name-key" \
        '{key:$k, key_alias:$a}')" >/dev/null || true
    done
  }
  for tok in ${old//,/ }; do
    if ! litellm_post "/key/update" "$(jq -n --arg k "$tok" --arg a "app-$name-key-retired-$stamp-${#moved[@]}" \
        '{key:$k, key_alias:$a}')" >/dev/null; then
      __app_unretire; err "could not retire the old key; nothing changed"; exit 1
    fi
    moved+=("$tok")
  done
  if ! key=$(__app_issue_key "$name" "$team_id" "$owner"); then
    __app_unretire; err "issuing the new key failed; the old key stays valid"; exit 1
  fi
  if [[ -n "$old" ]]; then
    if litellm_post "/key/delete" "$(jq -n --arg k "$old" '{keys: ($k | split(","))}')" >/dev/null; then
      ledger_retire "app-$name-key" "$key" drop
    else
      ledger_retire "app-$name-key" "$key" mark
      warn "the old key could not be revoked — revoke it with: key revoke"
    fi
  fi
  ok "app key rotated: $name"
  echo "KEY: $key"
}

cmd_app_list() {
  litellm_get "/team/list" | jq -r '.[] | select((.team_alias // "") | startswith("app-"))
    | "\(.team_alias | ltrimstr("app-"))\tteam:\(.team_id)\tbudget:\(.max_budget // "unlimited")\tspend:\(.spend // 0)$\tmodels:\(if (.models // []) == [] then "all" else (.models | join(",")) end)"'
}

cmd_user_list() {
  litellm_get "/user/list" | jq -r '
    (if type == "array" then . else (.users // .data // []) end)[]
    | "\(.user_id)\t\(.user_role)\tspend:\(.spend // 0)$"'
}

# Per-user spend vs monthly budget; RESET = next budget reset date
cmd_user_usage() {
  local user_id=""
  while [[ $# -gt 0 ]]; do case "$1" in --user) need_val "$@"; user_id="$2"; shift 2 ;; *) shift ;; esac; done
  reconcile_topups
  local out; out="$( { printf 'USER\tSPEND\tBUDGET\tUSED\tRESET\n'
    litellm_get "/user/list" | jq -r --arg u "$user_id" '
      (if type == "array" then . else (.users // .data // []) end)[]
      | select($u == "" or .user_id == $u)
      | [ .user_id,
          "$" + ((.spend // 0)|(.*100|round/100)|tostring),
          (if .max_budget == null then "unlimited" else "$" + (.max_budget|tostring) end),
          (if (.max_budget // 0) > 0 then (((.spend // 0)/.max_budget*100)|floor|tostring)+"%" else "-" end),
          ((.budget_reset_at // "-")[0:10]) ] | @tsv'; } )"
  if command -v column >/dev/null 2>&1; then printf '%s\n' "$out" | column -t -s "$(printf '\t')"
  else printf '%s\n' "$out"; fi
}

# Restores original_budget for expired topups
reconcile_topups() {
  local f="${DATA_DIR}/topups.json"
  [[ -s "$f" ]] || return 0
  local now; now=$(date +%s)
  local keep='[]' e uid orig exp exp_s changed=0
  while IFS= read -r e; do
    uid=$(jq -r '.user_id' <<<"$e"); orig=$(jq -r '.original_budget' <<<"$e"); exp=$(jq -r '.expires_at' <<<"$e")
    exp_s=$(date -d "$exp" +%s 2>/dev/null || echo 0)
    if (( exp_s > 0 && now >= exp_s )); then
      if [[ "$orig" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then   # never write max_budget:null (unlimited)
        if litellm_post "/user/update" "$(jq -n --arg u "$uid" --argjson b "$orig" '{user_id:$u, max_budget:$b}')" >/dev/null 2>&1; then
          info "topup expired → restored: $uid monthly limit \$$orig"
          changed=1
        else
          warn "topup expired but restoring $uid to \$$orig failed — kept in the ledger for the next run"
          keep=$(jq -c --argjson x "$e" '. + [$x]' <<<"$keep")
        fi
      else
        warn "invalid original_budget in topup ledger ('$orig') — keeping $uid entry, manual check needed"
        keep=$(jq -c --argjson x "$e" '. + [$x]' <<<"$keep")
      fi
    else
      keep=$(jq -c --argjson x "$e" '. + [$x]' <<<"$keep")
    fi
  done < <(jq -c '.[]' "$f" 2>/dev/null)
  if (( changed )); then echo "$keep" > "$f"; chmod 600 "$f"; fi
  return 0
}

# max_budget += --amount until the next reset; repeated topups keep the first original_budget
cmd_user_topup() {
  local user_id="" amount=""
  while [[ $# -gt 0 ]]; do case "$1" in
    --user)   need_val "$@"; user_id="$2"; shift 2 ;;
    --amount) need_val "$@"; amount="$2"; shift 2 ;;
    *) shift ;; esac; done
  require_arg --user "$user_id"
  require_arg --amount "$amount"
  [[ "$amount" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { err "--amount must be a positive number (in \$): $amount"; return 1; }
  reconcile_topups
  local uinfo; uinfo=$(litellm_get "/user/info?user_id=${user_id}") || { err "failed to look up user: $user_id"; return 1; }
  local curbud spend reset
  curbud=$(echo "$uinfo" | jq -r 'if .user_info.max_budget == null then "" else (.user_info.max_budget|tostring) end')
  [[ -z "$curbud" ]] && { err "this user has no monthly limit (max_budget) (unlimited) and cannot be topped up: $user_id"; return 1; }
  spend=$(echo "$uinfo" | jq -r '.user_info.spend // 0')
  reset=$(echo "$uinfo" | jq -r '.user_info.budget_reset_at // empty')
  local expires
  if [[ -n "$reset" && "$reset" != "null" ]]; then expires="$reset"
  else expires="$(date -d "$(date +%Y-%m-01) +1 month" +%Y-%m-%dT00:00:00Z)"; fi
  local f="${DATA_DIR}/topups.json"; mkdir -p "$DATA_DIR"; [[ -s "$f" ]] || echo '[]' > "$f"
  local original; original=$(jq -r --arg u "$user_id" 'first(.[] | select(.user_id==$u) | .original_budget) // empty' "$f")
  [[ -z "$original" || "$original" == "null" ]] && original="$curbud"
  local new; new=$(awk -v c="$curbud" -v a="$amount" 'BEGIN{printf "%.2f", c+a}')
  litellm_post "/user/update" "$(jq -n --arg u "$user_id" --argjson b "$new" '{user_id:$u, max_budget:$b}')" >/dev/null \
    || { err "top-up failed: $user_id"; return 1; }
  jq --arg u "$user_id" --argjson o "$original" --arg e "$expires" \
     'map(select(.user_id != $u)) + [{user_id:$u, original_budget:$o, expires_at:$e}]' "$f" > "$f.tmp" \
     && mv "$f.tmp" "$f" && chmod 600 "$f"
  ok "top-up: ${user_id} +\$${amount}  (monthly limit \$${curbud} → \$${new}; spend \$${spend} preserved; back to \$${original} after the ${expires%%T*} reset, on the next user usage/topup run)"
}

cmd_user_delete() {
  local id=""
  while [[ $# -gt 0 ]]; do case "$1" in --id) need_val "$@"; id="$2"; shift 2 ;; *) shift ;; esac; done
  require_arg --id "$id"
  litellm_post "/user/delete" "{\"user_ids\":[\"$id\"]}" | jq .
}

# Plaintext key ledger (mode 600); LiteLLM keeps only the hash
record_issued_key() {
  local user_id="$1" key_alias="$2" team_id="$3" key="$4" budget="$5"
  local cache="${DATA_DIR}/keys.json"
  if ! { mkdir -p "$DATA_DIR" && { [[ -f "$cache" ]] || (umask 077; echo '[]' > "$cache"); } \
         && [[ -w "$cache" ]]; } 2>/dev/null; then
    warn "could not write ${cache} — copy the key now; it is not shown again"
    # this directory only: ./data also holds postgres's files, owned by its own uid
    warn "  → sudo install -d -m 700 -o \"\$(id -u)\" -g \"\$(id -g)\" ${DATA_DIR}"
    [[ -e "$cache" && ! -w "$cache" ]] && warn "  → sudo chown \"\$(id -u):\$(id -g)\" ${cache}"
    return 0
  fi
  local entry; entry=$(KLOUDLLM_KEY="$key" jq -n \
    --arg u "$user_id" --arg a "$key_alias" --arg t "$team_id" \
    --argjson b "$budget" --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    '{user_id:$u, key_alias:$a, team_id:$t, key:$ENV.KLOUDLLM_KEY, max_budget:$b, issued_at:$ts}')
  if jq --argjson e "$entry" '. += [$e]' "$cache" > "${cache}.tmp"; then
    mv "${cache}.tmp" "$cache"; chmod 600 "$cache"
  else
    rm -f "${cache}.tmp"; warn "failed to write keys.json — jq error"
  fi
}

# Older ledger entries under an alias: dropped, or renamed to <alias>-retired
ledger_retire() {
  local alias="$1" keep="$2" how="$3" cache="${DATA_DIR}/keys.json"
  [[ -w "$cache" ]] || return 0
  if KLOUDLLM_KEY="$keep" jq --arg a "$alias" --arg how "$how" '
      map(if .key_alias == $a and .key != $ENV.KLOUDLLM_KEY
          then (if $how == "drop" then empty else .key_alias = ($a + "-retired") end)
          else . end)' "$cache" > "${cache}.tmp"; then
    mv "${cache}.tmp" "$cache"; chmod 600 "$cache"
  else
    rm -f "${cache}.tmp"; warn "failed to update keys.json — jq error"
  fi
}

# Rate limits a user or service key gets unless given: the ceiling in the LiteLLM
# config is sized for app keys, which carry their team's limits
KEY_RPM_DEFAULT=500
KEY_TPM_DEFAULT=1000000

cmd_key_issue() {
  local user_id="" team_alias="" key_alias="" budget=9999 service=""
  local rpm="$KEY_RPM_DEFAULT" tpm="$KEY_TPM_DEFAULT"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --user)    need_val "$@"; user_id="$2";    shift 2 ;;
      --team)    need_val "$@"; team_alias="$2"; shift 2 ;;
      --alias)   need_val "$@"; key_alias="$2";  shift 2 ;;
      --budget)  need_val "$@"; budget="$2";     shift 2 ;;
      --service) need_val "$@"; service="$2";    shift 2 ;;
      --rpm)     need_val "$@"; rpm="$2";        shift 2 ;;
      --tpm)     need_val "$@"; tpm="$2";        shift 2 ;;
      *) err "Unknown: $1"; exit 1 ;;
    esac
  done

  if [[ -n "$service" ]]; then
    local alias="${service}-service-key"
    local payload; payload=$(jq -n --arg a "$alias" --argjson b "$budget" --argjson r "$rpm" --argjson t "$tpm" \
      '{key_alias:$a, max_budget:$b, budget_duration:"1mo", user_role:"internal_user", rpm_limit:$r, tpm_limit:$t}')
    local result
    if ! result=$(litellm_post "/key/generate" "$payload" 2>&1); then
      if grep -q 'already exists' <<<"$result"; then
        # LiteLLM holds no plaintext to recover
        err "service key alias '$alias' already exists in LiteLLM."
        err "  → its plaintext, if issued here: ./scripts/manage.sh key show"
        err "  → or replace it: key list (its token hash), key revoke --key <hash>, then issue again"
        err "    or use a different service name: key issue --service <new-name>"
        return 1
      fi
      err "$result"; return 1
    fi
    local key; key=$(echo "$result" | jq -r '.key')
    echo "service key: $service"; echo "KEY: $key"
    record_issued_key "" "$alias" "" "$key" "$budget"
    return 0
  fi

  require_arg "--user or --service" "$user_id"
  require_email --user "$user_id"

  local team_id=""
  if [[ -n "$team_alias" ]]; then
    team_id=$(team_id_by_alias "$team_alias") || exit 1
    [[ -z "$team_id" ]] && { err "team not found: $team_alias (./scripts/manage.sh team list)"; exit 1; }
  fi
  [[ -z "$key_alias" ]] && key_alias="${user_id%%@*}-key"

  local payload; payload=$(jq -n \
    --arg u "$user_id" --arg t "$team_id" --arg a "$key_alias" --argjson b "$budget" \
    --argjson r "$rpm" --argjson tp "$tpm" \
    '{user_id:$u, key_alias:$a, max_budget:$b, budget_duration:"1mo", rpm_limit:$r, tpm_limit:$tp}
     + (if $t == "" then {} else {team_id:$t} end)')
  local result
  if ! result=$(litellm_post "/key/generate" "$payload" 2>&1); then
    if grep -q 'already exists' <<<"$result"; then
      err "key alias '$key_alias' already exists: give another with --alias, or see key show / key list"
      exit 1
    fi
    err "$result"; exit 1
  fi
  local key; key=$(echo "$result" | jq -r '.key')
  echo "key: $key_alias"
  echo "KEY: $key"
  record_issued_key "$user_id" "$key_alias" "$team_id" "$key" "$budget"
}

cmd_key_list() {
  local user_id=""
  while [[ $# -gt 0 ]]; do case "$1" in --user) need_val "$@"; user_id="$2"; shift 2 ;; *) shift ;; esac; done
  local ep="/key/list?return_full_object=true"; [[ -n "$user_id" ]] && ep+="&user_id=${user_id}"
  litellm_get "$ep" | jq -r '.keys[]
    | "\(.key_alias // "unnamed")\t\(.token // "?")\tuser:\(.user_id // "-")\tbudget:\(if .max_budget == null then "unlimited" else "\(.max_budget)$" end)\tspend:\(.spend // 0)$"'
}

# Plaintext keys from the ledger
cmd_key_show() {
  local user_id=""
  while [[ $# -gt 0 ]]; do case "$1" in --user) need_val "$@"; user_id="$2"; shift 2 ;; *) shift ;; esac; done
  local cache="${DATA_DIR}/keys.json"
  [[ -f "$cache" ]] || { err "no stored keys ($cache not created) — recorded only after key issue"; return 1; }
  local rows; rows=$(jq -r --arg u "$user_id" \
    '[.[] | select($u == "" or .user_id == $u)][]
     | "\(.user_id // "-")\t\(.key_alias)\t\(.key)\tbudget:\(if .max_budget == null then "unlimited" else "\(.max_budget)$" end)\t\(.issued_at)"' "$cache")
  [[ -z "$rows" ]] && { err "no matching stored keys${user_id:+ (user=$user_id)}"; return 1; }
  echo "$rows"
}

cmd_key_revoke() {
  local key=""
  while [[ $# -gt 0 ]]; do case "$1" in --key) need_val "$@"; key="$2"; shift 2 ;; *) shift ;; esac; done
  require_arg --key "$key"
  litellm_post "/key/delete" "$(KLOUDLLM_KEY="$key" jq -n '{keys: [$ENV.KLOUDLLM_KEY]}')" | jq .
  local cache="${DATA_DIR}/keys.json"
  # given the token hash (key list), the ledger entry is the key whose SHA-256 it is
  if [[ -f "$cache" && "$key" != sk-* ]]; then
    local k
    while IFS= read -r k; do
      [[ -n "$k" && "$(printf '%s' "$k" | sha256sum | cut -d' ' -f1)" == "$key" ]] && { key="$k"; break; }
    done < <(jq -r '.[].key // empty' "$cache" 2>/dev/null)
  fi
  if [[ -f "$cache" ]] && KLOUDLLM_KEY="$key" jq 'map(select(.key != $ENV.KLOUDLLM_KEY))' "$cache" > "${cache}.tmp" 2>/dev/null; then
    mv "${cache}.tmp" "$cache"; chmod 600 "$cache"
  else
    rm -f "${cache}.tmp"
  fi
}

for arg in "$@"; do [[ "$arg" == -h || "$arg" == --help ]] && { usage 0; }; done
(( $# < 2 )) && usage
resource="$1"; action="$2"; shift 2
case "${resource}/${action}" in
  team/create)  cmd_team_create "$@" ;;
  team/list)    cmd_team_list ;;
  team/delete)  cmd_team_delete "$@" ;;
  team/sync)    cmd_team_sync ;;
  team/models)  cmd_team_models "$@" ;;
  app/create)   cmd_app_create "$@" ;;
  app/rotate)   cmd_app_rotate "$@" ;;
  app/delete)   cmd_app_delete "$@" ;;
  app/list)     cmd_app_list ;;
  user/list)    cmd_user_list ;;
  user/usage)   cmd_user_usage "$@" ;;
  user/topup)   cmd_user_topup "$@" ;;
  user/delete)  cmd_user_delete "$@" ;;
  key/issue)    cmd_key_issue "$@" ;;
  key/list)     cmd_key_list "$@" ;;
  key/show)     cmd_key_show "$@" ;;
  key/revoke)   cmd_key_revoke "$@" ;;
  *)            err "Unknown: ${resource} ${action}"; usage ;;
esac
