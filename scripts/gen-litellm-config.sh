#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
ENV_FILE="${KLOUDLLM_ENV_FILE:-${PROJECT_DIR}/.env}"
CONFIG_FILE="${KLOUDLLM_LITELLM_CONFIG_FILE:-${PROJECT_DIR}/services/litellm/config.yaml}"
CONFIG_EXAMPLE="${KLOUDLLM_LITELLM_CONFIG_EXAMPLE:-${PROJECT_DIR}/services/litellm/config.yaml.example}"
source "${SCRIPT_DIR}/lib.sh"

MARKER_START='# >>> KLOUDLLM_AUTOGEN_START'
MARKER_END='# <<< KLOUDLLM_AUTOGEN_END'
# router_settings.fallbacks marker pair
FB_START='# >>> KLOUDLLM_FALLBACKS_START'
FB_END='# <<< KLOUDLLM_FALLBACKS_END'

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --check-prices) or_price_drift; exit $? ;;
    -h|--help) echo "Usage: $(basename "$0") [--dry-run] [--check-prices]"; exit 0 ;;
    *)         err "Unknown: $arg"; exit 2 ;;
  esac
done

# config.yaml is gitignored; seeded from the example
if [[ ! -f "$CONFIG_FILE" ]]; then
  [[ -f "$CONFIG_EXAMPLE" ]] || { err "neither $CONFIG_FILE nor $CONFIG_EXAMPLE exists."; exit 1; }
  cp "$CONFIG_EXAMPLE" "$CONFIG_FILE"
  info "$CONFIG_FILE ← $CONFIG_EXAMPLE"
fi
assert_regen_writable "$CONFIG_FILE" || exit 1
grep -qF "$MARKER_START" "$CONFIG_FILE" && grep -qF "$MARKER_END" "$CONFIG_FILE" \
  || { err "AUTOGEN markers missing: $CONFIG_FILE"; exit 1; }
grep -qF "$FB_START" "$CONFIG_FILE" && grep -qF "$FB_END" "$CONFIG_FILE" \
  || { err "FALLBACKS markers missing: $CONFIG_FILE — add them under router_settings"; exit 1; }

# Context when /v1/models yields no max_model_len
CTX_FALLBACK=32768

resolve_local_models || exit 1

# OpenRouter routing suffix: ":floor" (cheapest), ":nitro" (throughput), "" (default)
OR_VARIANT="${KLOUDLLM_OR_VARIANT-:floor}"

# local/* deployment head: node key
emit_local_head() {  # $1=model_name  $2=litellm model  $3=api_base
  echo "  - model_name: $1"
  echo "    litellm_params:"
  echo "      model: $2"
  echo "      api_base: ${3%/}/v1"
  echo "      api_key: os.environ/NODE_API_KEY"
}
emit_zero_cost() {
  echo "      input_cost_per_token: 0.0000000000"
  echo "      output_cost_per_token: 0.0000000000"
}

# Free model; name keeps :free
emit_or_free() {
  local slug="$1"
  or_policy_excluded "$slug" && return 0
  echo "  - model_name: ${slug}"
  echo "    litellm_params:"
  echo "      model: openrouter/${slug}"
  echo "      api_key: os.environ/OPENROUTER_API_KEY"
  or_provider_params "$slug"
  echo "    model_info:"
  echo "      input_cost_per_token: 0.0"
  echo "      output_cost_per_token: 0.0"
  or_capability_info "$slug"
  or_policy_info "$slug"
  or_reasoning_info "$slug"
}

# Commercial model: name `<prov>/<id>`, route `openrouter/<route_prov>/<id>`
emit_commercial_or() {
  local prov="$1" id="$2" in_pm="$3" out_pm="$4" route_prov="${5:-$1}"
  has_openrouter || return 0
  or_model_excluded "${prov}/${id}" && return 0
  echo "  - model_name: ${prov}/${id}"
  echo "    litellm_params:"
  echo "      model: openrouter/${route_prov}/${id}$(or_route_variant "${route_prov}/${id}" "$OR_VARIANT")"
  echo "      api_key: os.environ/OPENROUTER_API_KEY"
  or_provider_params "${route_prov}/${id}"
  echo "    model_info:"
  echo "      input_cost_per_token: $(per_token_cost "$in_pm")"
  echo "      output_cost_per_token: $(per_token_cost "$out_pm")"
  or_capability_info "${route_prov}/${id}"
  or_reasoning_info "${route_prov}/${id}"
  or_policy_info "${route_prov}/${id}"
}

# OpenRouter twin of a catalogued local model, registered whether or not a node serves it
emit_or_twin() {  # $1=or-slug  $2=in_pm  $3=out_pm
  or_policy_excluded "$1" && return 0
  echo "  - model_name: $1"
  echo "    litellm_params:"
  echo "      model: openrouter/$1$(or_route_variant "$1" "$OR_VARIANT")"
  echo "      api_key: os.environ/OPENROUTER_API_KEY"
  or_provider_params "$1"
  echo "    model_info:"
  echo "      supports_function_calling: true"
  echo "      supports_tool_choice: true"
  echo "      input_cost_per_token: $(per_token_cost "$2")"
  echo "      output_cost_per_token: $(per_token_cost "$3")"
  or_context_info "$1"
  or_reasoning_info "$1"
  or_policy_info "$1"
}

# Twin slug of a local model, when OpenRouter is configured and the policy keeps it
twin_of() {
  local slug="${CATALOG_OR[$1]:-}"
  [[ -n "$slug" ]] && has_openrouter && ! or_policy_excluded "$slug" && echo "$slug"
  return 0
}

# ctx minus headroom for the tools schema and chat template (uncounted by pre-call checks)
__declared_max_input_tokens() {
  local ctx="$1" headroom="${KLOUDLLM_PRE_CALL_HEADROOM:-4096}"
  local v=$(( ctx - headroom ))
  (( v < 1024 )) && v=$(( ctx > 2048 ? ctx / 2 : ctx ))
  echo "$v"
}

# OpenRouter image model; output_cost_per_token per image token
emit_or_image() {
  local id="$1" out_per_token="$2" in_pm="$3"
  has_openrouter || return 0
  or_policy_excluded "$id" && return 0
  echo "  - model_name: ${id}"
  echo "    litellm_params:"
  echo "      model: openrouter/${id}"
  echo "      api_key: os.environ/OPENROUTER_API_KEY"
  or_provider_params "$id"
  echo "    model_info:"
  echo "      mode: image_generation"
  echo "      input_cost_per_token: $(per_token_cost "$in_pm")"
  echo "      output_cost_per_token: ${out_per_token}"
  or_policy_info "$id"
}

# OpenRouter audio model; per-clip models carry output_cost_per_request
emit_or_audio() {
  local id="$1" in_pm="$2" out_pm="$3" per_call="$4"
  has_openrouter || return 0
  or_policy_excluded "$id" && return 0
  echo "  - model_name: ${id}"
  echo "    litellm_params:"
  echo "      model: openrouter/${id}"
  echo "      api_key: os.environ/OPENROUTER_API_KEY"
  or_provider_params "$id"
  echo "    model_info:"
  echo "      mode: audio_speech"
  echo "      input_cost_per_token: $(per_token_cost "$in_pm")"
  echo "      output_cost_per_token: $(per_token_cost "$out_pm")"
  [[ -n "$per_call" ]] && echo "      output_cost_per_request: ${per_call}"
  or_policy_info "$id"
}

# URLs serving model $1; the whole csv when none answer yet (LiteLLM cooldown recovers)
__vllm_resolved_urls() {
  local id="$1" url_csv="$2" discovered pairs url
  pairs="$(vllm_union_node_models "$url_csv")"
  discovered="$(local IFS=,; for url in $url_csv; do
      url="$(__vllm_normalize_url "$url")"
      awk -F'\t' -v u="$url" -v w="$(local_served_at "$id" "$url")" '$1==u && $2==w {print $1}' <<<"$pairs"
    done | awk '!seen[$0]++')"
  if [[ -n "$discovered" ]]; then echo "$discovered"; return 0; fi
  local IFS=, u
  for u in $url_csv; do
    u="$(__vllm_normalize_url "$u")"
    [[ -n "$u" ]] && echo "$u"
  done | awk '!seen[$0]++'
}

# Non-chat local model, one entry per server
emit_local_other() {  # $1=id  $2=url_csv  $3=api
  local m="$1" url_csv="$2" api="$3" served urls provider mode
  [[ -n "$url_csv" ]] || return 0
  case "$api" in
    embedding)     provider=hosted_vllm; mode=embedding ;;
    rerank)        provider=hosted_vllm; mode=rerank ;;
    transcription) provider=openai;      mode=audio_transcription ;;
    speech)        provider=openai;      mode=audio_speech ;;
    image)         provider=openai;      mode=image_generation ;;
    *) return 0 ;;
  esac
  urls="$(__vllm_resolved_urls "$m" "$url_csv")"
  while IFS= read -r url; do
    [[ -n "$url" ]] || continue
    served="$(local_served_at "$m" "$url")"
    emit_local_head "local/${m}" "${provider}/${served}" "$url"
    [[ "$api" == image ]] && echo "      timeout: 600"
    echo "    model_info:"
    echo "      mode: ${mode}"
    emit_zero_cost
    if [[ "$api" == image ]]; then
      if [[ -n "${CATALOG_EDITS[$m]:-}" ]]; then
        echo "      kloudllm_edits_images: true"
      else
        echo "      kloudllm_draws_images: true"
      fi
    fi
  done <<< "$urls"
}

# Engine and KV cache dtype as the server reports them
emit_vllm_run_info() {  # $1=model  $2=url
  local kv eng
  kv="$(vllm_discover_kv_cache "$2")"
  eng="$(vllm_discover_engine "$2")"
  [[ "$kv" =~ ^[0-9A-Za-z][0-9A-Za-z._+\ -]{0,40}$ ]] && echo "      kloudllm_kv_cache: \"${kv}\""
  [[ "$eng" =~ ^[0-9A-Za-z][0-9A-Za-z._+\ -]{0,40}$ ]] && echo "      kloudllm_engine: \"${eng}\""
  return 0
}

emit_vllm_chat() {  # $1=id  $2=url_csv
  local m="$1" url_csv="$2" urls url ctx tmo pres temp served twin
  [[ -n "$url_csv" ]] || return 0
  twin="$(twin_of "$m")"
  urls="$(__vllm_resolved_urls "$m" "$url_csv")"
  while IFS= read -r url; do
    [[ -n "$url" ]] || continue
    if ! ctx="$(vllm_discover_max_len "$url")"; then
      warn "${url} max_model_len discovery failed — fallback ${CTX_FALLBACK}"
      ctx="$CTX_FALLBACK"
    fi
    served="$(local_served_at "$m" "$url")"
    emit_local_head "local/${m}" "hosted_vllm/${served}" "$url"
    tmo="${CATALOG_TIMEOUT[$m]:-}"
    [[ -n "$tmo" ]] && echo "      timeout: ${tmo}"
    pres="${CATALOG_PRESENCE[$m]:-}"
    [[ "$pres" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] && echo "      presence_penalty: ${pres}"
    temp="${CATALOG_TEMPERATURE[$m]:-}"
    [[ "$temp" =~ ^[0-9]+(\.[0-9]+)?$ ]] && echo "      temperature: ${temp}"
    echo "    model_info:"
    # without these, clients fall back to ReAct text
    echo "      supports_function_calling: true"
    echo "      supports_tool_choice: true"
    echo "      max_input_tokens: $(__declared_max_input_tokens "$ctx")"
    emit_zero_cost
    # per-server cap for the concurrency gate
    echo "      kloudllm_max_inflight: ${CATALOG_MAX_INFLIGHT[$m]:-256}"
    [[ -n "$twin" ]] && echo "      kloudllm_openrouter_twin: ${twin}"
    emit_vllm_run_info "$m" "$url"
  done <<<"$urls"
}

# Catalogue fetched once here, cached for the or_price command substitutions
or_catalogue >/dev/null 2>&1 || true
OR_PRICE_TOTAL=0; OR_PRICE_MOVED=0
or_refresh_prices || true
if (( OR_PRICE_TOTAL > 0 )); then
  if (( OR_PRICE_MOVED > 0 )); then
    info "prices: ${OR_PRICE_TOTAL} read from the catalogue, ${OR_PRICE_MOVED} differ from the declared fallback"
  else
    info "prices: ${OR_PRICE_TOTAL} read from the catalogue, all matching the declared fallback"
  fi
else
  warn "prices: could not reach the catalogue — using the declared fallbacks"
fi

excluded="$(or_excluded_list | paste -sd, -)"
if [[ -n "$excluded" ]]; then
  info "OR_PROVIDER_ALLOW / OR_MODEL_EXCLUDE left out $(tr -cd , <<<"$excluded" | wc -c | awk '{print $1+1}') models: ${excluded//,/, }"
fi

# Run policy decisions up front, before the emit functions read them
if has_openrouter && __or_policy_active; then
  command -v jq &>/dev/null || { err "the run policy needs jq"; exit 1; }
  KLOUDLLM_OR_WORK="$(mktemp -d -t kloudllm-or-work.XXXXXX)"; export KLOUDLLM_OR_WORK
  trap 'rm -rf "${KLOUDLLM_OR_WORK:-}"' EXIT
  or_policy_excluded_list >/dev/null
fi

SECTION=$(
  echo "  ${MARKER_START}"
  # --- local (vLLM and vllm-omni on the GPU nodes) ---
  for m in "${LOCAL_IDS[@]}"; do
    api="$(local_api "$m")"
    if [[ "$api" == chat ]]; then
      emit_vllm_chat "$m" "${LOCAL_URLS[$m]}"
    else
      emit_local_other "$m" "${LOCAL_URLS[$m]}" "$api"
    fi
  done
  # --- OpenRouter twins of the catalogued chat models ---
  if has_openrouter; then
    for m in "${CATALOG_IDS[@]}"; do
      or_slug="${CATALOG_OR[$m]}"
      [[ "${CATALOG_API[$m]}" == chat && -n "$or_slug" ]] || continue
      emit_or_twin "$or_slug" "$(or_price "$or_slug" in)" "$(or_price "$or_slug" out)"
    done
  fi
  # --- commercial (OpenRouter) ---
  for prov in "${OR_PROVIDERS[@]}"; do
    var="${prov##*:}_MODELS[@]"
    for m in "${!var}"; do
      emit_commercial_or "${prov%%:*}" "$m" "${MODEL_PRICE_IN_PM[$m]}" "${MODEL_PRICE_OUT_PM[$m]}"
    done
  done
  # --- free tier, from the live catalogue ---
  free_count=0
  while IFS= read -r free_slug; do
    [[ -n "$free_slug" ]] || continue
    emit_or_free "$free_slug"
    free_count=$((free_count+1))
  done < <(or_free_models)
  if (( free_count > 0 )); then info "registered ${free_count} free models"; fi
  # --- image generation ---
  for m in "${OR_IMAGE_MODELS[@]}"; do
    or_model_excluded "$m" && continue
    emit_or_image "$m" "${MODEL_IMAGE_OUT_COST[$m]}" "${MODEL_IMAGE_IN_PM[$m]}"
  done
  # --- audio generation ---
  for m in "${OR_AUDIO_MODELS[@]}"; do
    or_model_excluded "$m" && continue
    emit_or_audio "$m" "${MODEL_AUDIO_IN_PM[$m]}" "${MODEL_AUDIO_OUT_PM[$m]}" "${MODEL_AUDIO_PER_CALL[$m]:-}"
  done
  echo "  ${MARKER_END}"
)

# No router fallbacks; clients fall back to kloudllm_openrouter_twin themselves
FALLBACKS=$(
  echo "  ${FB_START}"
  echo "  fallbacks: []"
  echo "  ${FB_END}"
)

if [[ -n "${KLOUDLLM_OR_WORK:-}" && -s "${KLOUDLLM_OR_WORK}/excluded.txt" ]]; then
  info "run policy left out $(wc -l < "${KLOUDLLM_OR_WORK}/excluded.txt") models: $(sort -u "${KLOUDLLM_OR_WORK}/excluded.txt" | paste -sd, - | sed 's/,/, /g')"
fi

if (( DRY_RUN )); then echo "$SECTION"; echo "$FALLBACKS"; exit 0; fi

tmp="$(mktemp)"; trap 'rm -rf "$tmp" "$tmp.literal" "${__OR_CATALOGUE_CACHE:-}" "${KLOUDLLM_OR_WORK:-}"' EXIT
KLOUDLLM_SECTION="$SECTION" KLOUDLLM_FALLBACKS="$FALLBACKS" python3 - "$CONFIG_FILE" "$tmp" <<'PY'
import json, os, re, sys, pathlib

def splice(src, start, end, body, what):
    i, j = src.find(start), src.find(end)
    if i == -1 or j == -1 or j < i:
        sys.exit(f"error: {what} markers missing or reversed")
    ls = src.rfind("\n", 0, i) + 1
    le = src.find("\n", j)
    le = len(src) if le == -1 else le
    return src[:ls] + body + src[le:]

src = pathlib.Path(sys.argv[1]).read_text()
src = splice(src, "# >>> KLOUDLLM_AUTOGEN_START", "# <<< KLOUDLLM_AUTOGEN_END",
             os.environ["KLOUDLLM_SECTION"], "AUTOGEN")
src = splice(src, "# >>> KLOUDLLM_FALLBACKS_START", "# <<< KLOUDLLM_FALLBACKS_END",
             os.environ["KLOUDLLM_FALLBACKS"], "FALLBACKS")

# store_prompts_in_spend_logs: false, spliced textually to keep operator comments
lines = src.splitlines(keepends=True)
general = next((i for i, line in enumerate(lines) if line.rstrip() == "general_settings:"), None)
if general is None:
    sys.exit("error: general_settings missing from LiteLLM config")
end = len(lines)
for i in range(general + 1, len(lines)):
    stripped = lines[i].strip()
    if stripped and not lines[i].startswith((" ", "\t", "#")):
        end = i
        break
setting = None
for i in range(general + 1, end):
    if lines[i].lstrip().startswith("store_prompts_in_spend_logs:"):
        setting = i
        break
if setting is not None:
    indent = lines[setting][:len(lines[setting]) - len(lines[setting].lstrip())]
    newline = "\n" if lines[setting].endswith("\n") else ""
    lines[setting] = f"{indent}store_prompts_in_spend_logs: false{newline}"
else:
    insert_at = general + 1
    for i in range(general + 1, end):
        if lines[i].strip().startswith(("master_key:", "store_model_in_db:")):
            insert_at = i + 1
    lines.insert(insert_at, "  store_prompts_in_spend_logs: false\n")

# No video generation: LiteLLM serves these pass-through paths without a key.
# Each list entry (inline or block style) whose path is /orvideo/... is dropped.
def indent_of(line):
    return len(line) - len(line.lstrip())

for i, line in enumerate(lines):
    if line.strip() == "pass_through_endpoints:":
        k, j, kept = indent_of(line), i + 1, []
        item = []
        # list items may sit deeper than the key or at its own indent
        while j < len(lines) and (not lines[j].strip() or indent_of(lines[j]) > k
                                  or (indent_of(lines[j]) == k and lines[j].lstrip().startswith("- "))):
            if lines[j].lstrip().startswith("- "):
                kept.append(item); item = []
            item.append(lines[j]); j += 1
        kept.append(item)
        body = [l for group in kept
                if not re.search(r"""path:\s*["']?/orvideo/""", "".join(group))
                for l in group if not re.match(r"\s*#.*/orvideo/", l)]
        # the key goes with its last entry; other entries stay
        head = [] if not any(l.lstrip().startswith("- ") for l in body) else [line]
        lines[i:j] = head + ([] if not head else body)
        break
lines = [l for l in lines if not re.match(r"\s*#.*/orvideo/", l)]
if any("/orvideo/" in l for l in lines if not l.lstrip().startswith("#")):
    sys.exit("error: /orvideo/ pass-through entries left in the LiteLLM config; remove them by hand")

# Key ceilings still at the earlier defaults (500 RPM, 1M TPM) take the current ones;
# an app key carries its team's limits and LiteLLM refuses one above the ceiling
OLD_CEILINGS = {"rpm_limit": ("500", "5000"), "tpm_limit": ("1000000", "10000000")}
ub = next((i for i, l in enumerate(lines) if l.strip() == "upperbound_key_generate_params:"), None)
if ub is not None:
    for i in range(ub + 1, len(lines)):
        if lines[i].strip() and indent_of(lines[i]) <= indent_of(lines[ub]):
            break
        key, _, value = lines[i].strip().partition(":")
        if key in OLD_CEILINGS and value.split("#")[0].strip() == OLD_CEILINGS[key][0]:
            lines[i] = f"{lines[i][:indent_of(lines[i])]}{key}: {OLD_CEILINGS[key][1]}\n"

# Request callbacks an older config predates: the guard first, then thinking
REQUIRED = ["callbacks.request_guard.guard_instance", "callbacks.local_thinking.thinking_instance"]
ls_at = next((i for i, l in enumerate(lines) if l.rstrip() == "litellm_settings:"), None)
if ls_at is None:
    sys.exit("error: litellm_settings missing from LiteLLM config")
ls_end = next((i for i in range(ls_at + 1, len(lines))
               if lines[i].strip() and not lines[i].startswith((" ", "\t", "#"))), len(lines))
cb = next((i for i in range(ls_at + 1, ls_end) if lines[i].lstrip().startswith("callbacks:")), None)
if cb is None:
    lines[ls_at + 1:ls_at + 1] = ["  callbacks:\n"] + [f'    - "{r}"\n' for r in REQUIRED]
else:
    inline = lines[cb].split(":", 1)[1].split("#", 1)[0].strip()
    if inline in ("null", "~", "[]"):
        inline = "[]"
    if inline:
        names = [n.strip().strip("'\"") for n in inline.strip("[]").split(",") if n.strip()]
        names = [r for r in REQUIRED if r not in names] + names
        pad = lines[cb][:indent_of(lines[cb])]
        lines[cb] = f"{pad}callbacks: {json.dumps(names)}\n"
    else:
        # the list's own items, deeper than the key or at its indent; a
        # commented-out name does not count
        k, end = indent_of(lines[cb]), cb + 1
        while end < ls_end and (not lines[end].strip() or lines[end].lstrip().startswith("#")
                                or indent_of(lines[end]) > k
                                or (indent_of(lines[end]) == k and lines[end].lstrip().startswith("- "))):
            end += 1
        items = [i for i in range(cb + 1, end) if lines[i].lstrip().startswith("- ")]
        def item_name(i):
            return lines[i].split("#", 1)[0].strip()[2:].strip().strip("'\"")
        pad = lines[items[0]][:indent_of(lines[items[0]])] if items else "    "
        at = cb + 1
        for r in REQUIRED:
            found = next((i for i in items if item_name(i) == r), None)
            if found is not None:
                at = found + 1
                continue
            lines.insert(at, f'{pad}- "{r}"\n')
            items = [i + 1 if i >= at else i for i in items]
            at += 1; ls_end += 1
# Literal secrets (not os.environ/ references): the file stays 0600. Every string
# under a secret-like key, and any bearer or sk- value, must be a reference; a
# config that does not parse counts as holding one.
SECRET_KEY = re.compile(r"key|secret|password|passwd|token|authorization|credential|webhook|"
                        r"database_url|dsn", re.I)

def literals(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            here = f"{path}.{k}" if path else str(k)
            if isinstance(v, str) and v.strip() and "os.environ/" not in v and (
                    SECRET_KEY.search(str(k)) or re.match(r"\s*(bearer\s|sk-)", v, re.I)):
                yield here
            else:
                yield from literals(v, here)
    elif isinstance(node, list):
        for n, v in enumerate(node):
            if isinstance(v, str) and v.strip() and "os.environ/" not in v \
                    and re.match(r"\s*(bearer\s|sk-)", v, re.I):
                yield f"{path}[{n}]"
            else:
                yield from literals(v, f"{path}[{n}]")

try:
    import yaml
    literal = list(literals(yaml.safe_load("".join(lines))))
except Exception as e:  # no PyYAML, or a config that does not parse
    literal = [f"unchecked: {type(e).__name__}"]
src = "".join(lines)
pathlib.Path(sys.argv[2]).write_text(src)
if literal:
    pathlib.Path(sys.argv[2] + ".literal").write_text(",".join(map(str, literal)))
PY
# secrets are os.environ/ references: the portal (non-root) reads the file
if [[ -e "$tmp.literal" ]]; then
  warn "$CONFIG_FILE: literal secret at $(cat "$tmp.literal") — kept 0600, so the portal cannot read it; put the value in .env and write os.environ/<NAME>"
  rm -f "$tmp.literal"; chmod 600 "$tmp"
else
  chmod 644 "$tmp"
fi
mv "$tmp" "$CONFIG_FILE"; trap - EXIT

n=$(echo "$SECTION" | grep -c '^  - model_name:' || true)
ok "$CONFIG_FILE — $n models"
info "keys: openrouter=$(has_openrouter && echo y || echo n)"
