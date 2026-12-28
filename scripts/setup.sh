#!/usr/bin/env bash
# Usage: setup.sh <role> [options]
#
# Prerequisite: create .env with ./scripts/gen-env.sh and fill in the keys, and
# describe the GPU nodes in nodes.yaml (copy nodes.example.yaml).
# At least one of OPENROUTER_API_KEY or a GPU node is required.
#
# Roles
#   all [--build]           GPU nodes: install, download, apply; then the stack
#   up [--build]            start the stack here (gateway, LiteLLM, metrics)
#   nodes <command> [...]   the GPU nodes in nodes.yaml:
#     install [--node <n>] [node.sh install options]
#                           vLLM and vllm-omni images, gpu-exporter, on each node
#     download [--node <n>] [<id>... | --all]
#                           weights; default: the models nodes.yaml puts there
#     check | render | apply | endpoints | list | catalog [...]
#                           python3 -m kloudllm <command> (see --help); apply
#                           also regenerates the LiteLLM config and restarts it
#     status | exporter up|down [--node <n>]
#                           scripts/node.sh on each node
#     logs --node <n> [name]
#                           follow one node's logs
#   config                  regenerate services/litellm/config.yaml, restart LiteLLM if it changed
#   urls                    the addresses to give clients
#   stop | start            stop / resume containers, data preserved
#   clean                   DESTRUCTIVE — remove containers and runtime data
#
# Options
#   --build                 build this working tree's images instead of pulling
#                           the published ones
#
# Environment
#   KLOUDLLM_NODES_FILE           nodes file (default ./nodes.yaml)
#   KLOUDLLM_VLLM_WAIT_TIMEOUT    vLLM readiness deadline before config generation, s (default 1200)
#   KLOUDLLM_VLLM_WAIT_INTERVAL   vLLM probe interval, s (default 10)
#   KLOUDLLM_NO_AUTOINSTALL=1     no apt install of PyYAML
#   YES=1                         skip confirmations (clean, apply)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"
source "${SCRIPT_DIR}/lib.sh"

GATEWAY_PORT="$(env_get GATEWAY_PORT)"; GATEWAY_PORT="${GATEWAY_PORT:-8080}"
NODES_FILE="${KLOUDLLM_NODES_FILE:-${PROJECT_DIR}/nodes.yaml}"
export KLOUDLLM_NODES_FILE="$NODES_FILE"

BUILD_LOCAL=0

usage() { sed -n '2,/^[^#]/p' "$0" | sed -n 's/^# \{0,1\}//p'; }

# ───────────────────────── shared steps ─────────────────────────

# PyYAML, the kloudllm package's only dependency
ensure_python_deps() {
  command -v python3 &>/dev/null || { err "python3 not found"; return 1; }
  python3 -c "import yaml" 2>/dev/null && return 0
  if [[ "${KLOUDLLM_NO_AUTOINSTALL:-0}" == "1" ]] || ! command -v apt-get &>/dev/null; then
    err "PyYAML is missing — sudo apt install python3-yaml (or pip install pyyaml)"
    return 1
  fi
  hdr "Installing python3-yaml (apt)"
  sudo apt-get install -y python3-yaml || { err "installation failed"; return 1; }
  ok "installed"
}

kloudllm_py() { ensure_python_deps && python3 -m kloudllm "$@"; }

have_nodes() { [[ -f "$NODES_FILE" ]]; }

step_env_check() {
  hdr "0. Environment"
  require_supported_platform
  ok "OS / ARCH: $(detect_os) / $(detect_arch)"
  command -v docker &>/dev/null || { err "docker not found. curl -fsSL https://get.docker.com | sh"; exit 1; }
  docker compose version &>/dev/null || { err "docker compose v2 is required"; exit 1; }
  ok "docker $(docker --version | awk '{print $3}' | tr -d ,)"
  local free; free="$(get_free_disk_gb)"
  (( free < 20 )) && warn "${free}GB free disk — may be too little to build images" || ok "${free}GB free disk"
}

step_env_validate() {
  hdr "1. .env"
  [[ -f .env ]] || { err ".env not found — run ./scripts/gen-env.sh first"; exit 1; }

  if has_openrouter; then
    ok "OPENROUTER_API_KEY is set"
  elif have_nodes || [[ -n "$(vllm_urls_csv)" ]]; then
    ok "GPU nodes present (local only, no OpenRouter)"
  else
    err "neither OPENROUTER_API_KEY nor a GPU node (nodes.yaml, VLLM_ENDPOINTS) — one of them is required"; exit 1
  fi

  local required=(LITELLM_MASTER_KEY LITELLM_DB_PASSWORD METRICS_KEY NODE_API_KEY) missing=() key
  for key in "${required[@]}"; do
    [[ -z "$(env_get "$key")" || "$(env_get "$key")" == change-me-* ]] && missing+=("$key")
  done
  (( ${#missing[@]} )) && { err "unfilled secrets: ${missing[*]} — ./scripts/gen-env.sh --fill"; exit 1; }
  # gateway rejects shorter /metrics keys
  local metrics_key; metrics_key="$(env_get METRICS_KEY)"
  [[ ${#metrics_key} -ge 32 && "$metrics_key" =~ ^[A-Za-z0-9]+$ ]] \
    || { err "METRICS_KEY must be 32+ alphanumeric characters — openssl rand -hex 32"; exit 1; }
  ok "secrets are set"
}

# Every vLLM URL in .env, id= dropped
vllm_urls_csv() {
  awk '/^(NODE_ENDPOINTS|NODE_IMAGE_ENDPOINTS|VLLM_ENDPOINTS|IMAGE_ENDPOINTS)=/ { sub(/^[^=]*=/, ""); print }' .env 2>/dev/null \
    | tr ',' '\n' | sed 's/^[[:space:]]*//; s/^[^=]*=//; /^$/d' | paste -sd, -
}

# Servers first: gen-litellm-config.sh reads each context from /v1/models
step_wait_vllm() {
  local csv; csv="$(vllm_urls_csv)"
  [[ -n "$csv" ]] || return 0
  hdr "2a. Waiting for the GPU nodes"
  local timeout="${KLOUDLLM_VLLM_WAIT_TIMEOUT:-1200}"
  local interval="${KLOUDLLM_VLLM_WAIT_INTERVAL:-10}"
  local rc=0
  vllm_wait_until_ready "$csv" "vLLM" "$timeout" "$interval" || rc=$?
  case "$rc" in
    0) ok "every model server answers" ;;
    3) warn "not every server was ready within ${timeout}s — contexts will be registered at the default" ;;
    *) warn "server readiness unknown (rc=$rc)" ;;
  esac
  return 0
}

LITELLM_CONFIG_CHANGED=0

file_sha() {
  [[ -f "$1" ]] && sha256sum "$1" | cut -d' ' -f1
  return 0
}

step_gen_configs() {
  hdr "2. Generating configuration"
  ensure_python_deps || return 1
  if have_nodes; then
    python3 -m kloudllm endpoints --write-env
  fi
  local before; before="$(file_sha services/litellm/config.yaml)"
  "${SCRIPT_DIR}/gen-litellm-config.sh"
  [[ "$before" == "$(file_sha services/litellm/config.yaml)" ]] || LITELLM_CONFIG_CHANGED=1
}

restart_if_running() {
  [[ -n "$(docker compose ps -q "$1" 2>/dev/null)" ]] || return 0
  docker compose restart "$1"
  ok "$1 restarted with the new settings"
}

step_apply_configs() {
  (( LITELLM_CONFIG_CHANGED )) && restart_if_running litellm
  return 0
}

step_compose_up() {
  hdr "3. Starting the stack"
  # created as this user before Docker creates ./data as root for postgres
  mkdir -p "$DATA_DIR" 2>/dev/null \
    || warn "${DATA_DIR} not writable — manage.sh cannot keep its key ledger (sudo install -d -m 700 -o \"\$(id -u)\" -g \"\$(id -g)\" ${DATA_DIR})"
  if (( BUILD_LOCAL )); then
    info "--build: images come from this working tree, not from the registry"
    docker compose up -d --build
    ok "containers started"
    step_apply_configs
    return 0
  fi

  # --no-build: a missing published image fails instead of building locally
  docker compose pull --ignore-pull-failures
  if ! docker compose up -d --no-build; then
    err "an image is missing and could not be pulled"
    echo "  → the workflow publishes an image when its service directory changes on main"
    echo "  → to run a working tree ahead of that: ./scripts/setup.sh ${1:-all} --build"
    return 1
  fi
  ok "containers started"
  step_apply_configs
}

gateway_code() {
  curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$1" 2>/dev/null || echo 000
}

step_wait_gateway() {
  hdr "4. Checking the gateway"
  local max=180 step=5 elapsed code litellm
  for elapsed in $(seq 0 "$step" "$max"); do
    code=$(gateway_code "http://localhost:${GATEWAY_PORT}/health")
    litellm=$(gateway_code "http://localhost:${GATEWAY_PORT}/litellm/health/liveliness")
    printf "\r    [%3ds] gateway: %-4s litellm: %-4s" "$elapsed" "$code" "$litellm"
    [[ "$code" == 200 && "$litellm" == 200 ]] && { echo; ok "gateway and LiteLLM responding"; return 0; }
    sleep "$step"
  done
  echo; warn "not responding within ${max}s — docker compose logs gateway litellm"
  return 1
}

# ───────────────────────── addresses ─────────────────────────

role_urls() {
  local host; host="$(hostname -I 2>/dev/null | awk '{print $1}')"
  host="${host:-localhost}"
  local base="http://${host}:${GATEWAY_PORT}"
  hdr "Addresses"
  local portal; portal="$(env_get PORTAL_PUBLIC_URL)"
  printf "  %-22s %s\n" "Portal (users)" "${portal:-$base}/portal/"
  printf "  %-22s %s\n" "OpenAI-compatible API" "${base}/v1"
  printf "  %-22s %s\n" "LiteLLM admin API" "${base}/litellm"
  printf "  %-22s %s\n" "LiteLLM admin UI" "${base}/litellm/ui/  (user 'admin', password LITELLM_MASTER_KEY)"
  printf "  %-22s %s\n" "GPU metrics" "${base}/metrics/targets  (header X-Metrics-Key: METRICS_KEY)"
  echo
  echo "  An application gets its own key: ./scripts/manage.sh app create --name <app>"
  echo "  The master key stays with the operator. Keep the gateway on the private network."
}

# ───────────────────────── GPU nodes ─────────────────────────

# Node rows (id, host, remote_dir, models_root, hold, models, gpu_exporter);
# NODE_FILTER: id, host or SSH target
NODE_FILTER=""
node_rows() {
  have_nodes || { err "no ${NODES_FILE} — copy nodes.example.yaml"; return 1; }
  local rows; rows="$(kloudllm_py list)" || return 1
  if [[ -n "$NODE_FILTER" ]]; then
    rows="$(awk -F'\t' -v k="$NODE_FILTER" '$1==k || $2==k || $2 ~ ("@" k "$")' <<<"$rows")"
    [[ -n "$rows" ]] || { err "no node '${NODE_FILTER}' in ${NODES_FILE}"; return 1; }
  fi
  printf '%s\n' "$rows"
}

# scripts/node.sh on every non-held node, after pushing the repo and seeding .env
run_on_nodes() {  # $1=per-node args mode (fixed|models)  rest=node.sh args
  local mode="$1"; shift
  local rows id host dir root hold models exporter n=0 fail=0 args
  rows="$(node_rows)" || return 1
  while IFS=$'\t' read -r id host dir root hold models exporter; do
    [[ -n "$id" ]] || continue
    if [[ "$hold" == 1 ]]; then
      hdr "[${id}] ${host} — hold, skipped"
      continue
    fi
    args=("$@")
    if [[ "${args[0]:-}" == install && "$exporter" != 1 ]]; then
      args+=(--no-exporter)
    fi
    if [[ "$mode" == models ]]; then
      [[ "$models" == - ]] && { hdr "[${id}] ${host} — no models in nodes.yaml"; continue; }
      local IFS=,; read -r -a args <<<"$models"; unset IFS
      args=(download "${args[@]}")
    fi
    n=$((n+1))
    hdr "[${id}] ${host}: node.sh ${args[*]}"
    if is_local_host "$host"; then
      VLLM_MODELS_ROOT="$root" "${SCRIPT_DIR}/node.sh" "${args[@]}" || { warn "failed: ${id}"; fail=$((fail+1)); }
      continue
    fi
    if ! rsync_push "$host" "$dir"; then warn "rsync failed: ${host}"; fail=$((fail+1)); continue; fi
    rsync_push_env_if_absent "$host" "$dir" "$root" || warn "${host}: could not seed .env"
    local q="" a
    for a in "${args[@]}"; do q+=" $(printf '%q' "$a")"; done
    # models_root from nodes.yaml, the same root compose mounts
    ssh_run "$host" "$dir" "VLLM_MODELS_ROOT=$(printf '%q' "$root") ./scripts/node.sh${q}" \
      || { warn "failed: ${id}"; fail=$((fail+1)); }
  done <<<"$rows"
  echo
  ok "$((n-fail))/${n} nodes succeeded, ${fail} failed"
  (( fail == 0 ))
}

# After node changes: endpoints, LiteLLM config, restart. apply already waited
# for health, so a failed node's servers are not waited on for long
refresh_litellm() {
  KLOUDLLM_VLLM_WAIT_TIMEOUT="${KLOUDLLM_VLLM_WAIT_TIMEOUT:-120}" step_wait_vllm
  step_gen_configs
  step_apply_configs
}

role_nodes() {
  local cmd="${1:-}"; shift || true
  # --node parsed here for SSH-side commands; python commands parse their own
  local rest=() a
  NODE_FILTER=""
  case "$cmd" in
    install|download|status|logs|exporter)
      while [[ $# -gt 0 ]]; do
        case "$1" in
          --node) [[ -n "${2:-}" ]] || { err "--node needs a value"; return 2; }; NODE_FILTER="$2"; shift 2 ;;
          *) rest+=("$1"); shift ;;
        esac
      done ;;
  esac
  case "$cmd" in
    install)  run_on_nodes fixed install "${rest[@]}" ;;
    download)
      if (( ${#rest[@]} )); then run_on_nodes fixed download "${rest[@]}"
      else run_on_nodes models; fi ;;
    status) run_on_nodes fixed status "${rest[@]}" ;;
    logs)
      [[ -n "$NODE_FILTER" ]] || { err "nodes logs follows one node: give --node"; return 2; }
      run_on_nodes fixed logs "${rest[@]}" ;;
    exporter) run_on_nodes fixed exporter "${rest[@]}" ;;
    check|render|endpoints|list|catalog) kloudllm_py "$cmd" "$@" ;;
    apply)
      [[ "${YES:-0}" == 1 ]] && set -- "$@" -y
      # 3: applied with some node failed; the rest still go into LiteLLM
      local rc=0
      kloudllm_py apply "$@" || rc=$?
      (( rc == 0 || rc == 3 )) || return "$rc"
      refresh_litellm || return $?
      (( rc == 0 )) || warn "some nodes failed — see above; LiteLLM was refreshed for the rest"
      return "$rc" ;;
    ""|-h|--help) usage ;;
    *) err "unknown nodes command: $cmd"; return 2 ;;
  esac
}

# ───────────────────────── roles ─────────────────────────

role_up() {
  step_env_check
  step_env_validate
  step_wait_vllm
  step_gen_configs
  step_compose_up up
  local rc=0
  step_wait_gateway || rc=$?
  role_urls
  return "$rc"
}

role_all() {
  step_env_check
  step_env_validate
  if have_nodes; then
    role_nodes install || warn "installation failed on some nodes"
    role_nodes download || warn "download failed on some nodes"
    kloudllm_py apply -y || warn "apply failed — using the endpoints already in .env"
  else
    warn "no ${NODES_FILE} — no GPU nodes set up (OpenRouter and VLLM_ENDPOINTS only)"
  fi
  step_wait_vllm
  step_gen_configs
  step_compose_up all
  local rc=0
  step_wait_gateway || rc=$?
  role_urls
  return "$rc"
}

role_config() {
  step_gen_configs
  step_apply_configs
}

role_stack_stop() {
  hdr "stop — stopping containers (data preserved)"
  docker compose stop 2>&1 | sed 's/^/  /' || true
  ok "stopped — resume with: ./scripts/setup.sh start"
}

role_stack_start() {
  hdr "start — resuming containers"
  docker compose start 2>&1 | sed 's/^/  /' || true
  step_wait_gateway || true
}

role_clean() {
  hdr "clean — DESTRUCTIVE: removes containers and runtime data"
  echo "  Target: docker compose down + ./data (LiteLLM Postgres: keys, teams, spend; key ledger)"
  echo "  GPU nodes are left alone (./scripts/node.sh down on a node)."
  echo "  This cannot be undone."
  if [[ "${YES:-0}" != "1" ]]; then
    local answer
    read -r -p "  Type 'yes' to continue: " answer || answer=""
    [[ "$answer" == "yes" ]] || { echo "  cancelled"; return 1; }
  fi
  docker compose down -v --remove-orphans 2>&1 | sed 's/^/  /' || true
  if [[ -d ./data ]] && ! rm -rf ./data 2>/dev/null; then
    # postgres owns its directory (uid 999, 0700): remove it from a container
    local image
    image="$(grep -m1 '^postgres:' <<<"$(docker compose config --images 2>/dev/null)")" || image=postgres:16.13
    docker run --rm -v "$PWD/data:/d" "$image" sh -c 'rm -rf /d/* /d/.[!.]*' >/dev/null 2>&1 || true
    rm -rf ./data 2>/dev/null || true
  fi
  if [[ -e ./data ]]; then
    err "could not remove ./data (sudo rm -rf ./data); a new .env password would not open the old database"
    return 1
  fi
  ok "clean complete"
}

# ───────────────────────── entry point ─────────────────────────

main() {
  local role="${1:-}"; shift || true
  case "$role" in
    all|up)
      local opt
      for opt in "$@"; do
        case "$opt" in
          --build) BUILD_LOCAL=1 ;;
          *) err "unknown option for ${role}: $opt"; exit 2 ;;
        esac
      done
      if [[ "$role" == all ]]; then role_all; else role_up; fi ;;
    nodes)     role_nodes "$@" ;;
    config)    role_config ;;
    urls)      role_urls ;;
    stop)      role_stack_stop ;;
    start)     role_stack_start ;;
    clean)     role_clean ;;
    ""|-h|--help) usage ;;
    *)         err "unknown role: $role"; echo; usage; exit 2 ;;
  esac
}

main "$@"
