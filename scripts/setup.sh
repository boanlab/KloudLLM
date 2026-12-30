#!/usr/bin/env bash
# Usage: setup.sh <role> [options]
#
# Prerequisite: .env from ./scripts/gen-env.sh. OPENROUTER_API_KEY, a GPU node,
# or both.
#
# Typical use
#   setup.sh up                          the stack
#   setup.sh nodes add ops@10.0.0.11     a GPU node: checks, images, firewall
#   setup.sh deploy qwen3.8-27b bge-m3   models placed where they fit, started
#
# Roles
#   all [--build]           GPU nodes: install, download, apply; then the stack
#   up [--build]            start the stack here (gateway, LiteLLM, metrics)
#   deploy <id>... [--node <n>]
#                           place models on the node with the most room (context
#                           shortened when only that fits), download, start, register
#   undeploy <id>... [--node <n>]
#                           stop models and unregister them
#   models                  catalogue models and the nodes they run on
#   nodes <command> [...]   the GPU nodes in nodes.yaml:
#     add <user@host> [--address <ip>] [--no-firewall]
#                           SSH and sudo checks, nodes.yaml entry, images,
#                           gpu-exporter, firewall
#     remove <n>            stop its models, drop it from nodes.yaml
#     firewall [--node <n>] model ports reachable from this orchestrator only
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

# PyYAML (kloudllm's only dependency)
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

# .env with generated secrets, created or filled in
ensure_env() {
  if [[ -f .env ]]; then "${SCRIPT_DIR}/gen-env.sh" --fill >/dev/null
  else "${SCRIPT_DIR}/gen-env.sh"; fi
}

step_env_validate() {
  hdr "1. .env"
  ensure_env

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
  local metrics_key; metrics_key="$(env_get METRICS_KEY)"
  [[ ${#metrics_key} -ge 32 && "$metrics_key" =~ ^[A-Za-z0-9]+$ ]] \
    || { err "METRICS_KEY must be 32+ alphanumeric characters — openssl rand -hex 32"; exit 1; }
  ok "secrets are set"
}

# Every model server URL in .env
vllm_urls_csv() {
  awk '/^(NODE_ENDPOINTS|NODE_IMAGE_ENDPOINTS|VLLM_ENDPOINTS|IMAGE_ENDPOINTS)=/ { sub(/^[^=]*=/, ""); print }' .env 2>/dev/null \
    | tr ',' '\n' | sed 's/^[[:space:]]*//; s/^[^=]*=//; /^$/d' | paste -sd, -
}

# vLLM readiness before config generation (contexts from /v1/models)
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
  # Ledger directory before Docker creates ./data as root
  mkdir -p "$DATA_DIR" 2>/dev/null \
    || warn "${DATA_DIR} not writable — manage.sh cannot keep its key ledger (sudo install -d -m 700 -o \"\$(id -u)\" -g \"\$(id -g)\" ${DATA_DIR})"
  if (( BUILD_LOCAL )); then
    info "--build: images come from this working tree, not from the registry"
    docker compose up -d --build
    ok "containers started"
    step_apply_configs
    return 0
  fi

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

# Node rows, filtered by NODE_FILTER (id, host or SSH target)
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

# node.sh on every non-held node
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
    ssh_run "$host" "$dir" "VLLM_MODELS_ROOT=$(printf '%q' "$root") ./scripts/node.sh${q}" \
      || { warn "failed: ${id}"; fail=$((fail+1)); }
  done <<<"$rows"
  echo
  ok "$((n-fail))/${n} nodes succeeded, ${fail} failed"
  (( fail == 0 ))
}

# Endpoints, LiteLLM config and restart after node changes
refresh_litellm() {
  KLOUDLLM_VLLM_WAIT_TIMEOUT="${KLOUDLLM_VLLM_WAIT_TIMEOUT:-120}" step_wait_vllm
  step_gen_configs
  step_apply_configs
}

# ───────────────────────── node and model lifecycle ─────────────────────────

ssh_quiet() {  # $1=host, rest=command
  local host="$1"; shift
  ssh -n -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=10 "$host" "$@"
}

# Node packages (apt): tools, uv, Docker, NVIDIA Container Toolkit; driver checked
NODE_PREREQS='set -e
say() { echo "  · $*"; }
apt_install() {
  command -v apt-get >/dev/null || { echo "  ✗ missing $*; no apt-get, install by hand"; exit 1; }
  sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$@" >/dev/null
}
missing=""
for c in jq curl rsync gpg; do command -v "$c" >/dev/null || missing="$missing $c"; done
python3 -c "import yaml" 2>/dev/null || missing="$missing python3-yaml"
if [ -n "$missing" ]; then apt_install $missing; say "installed:$missing"; fi
command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1   || { echo "  ✗ no working NVIDIA driver (nvidia-smi): install R580+, reboot, rerun"; exit 1; }
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sudo -n env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1
  say "installed: uv"
fi
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo -n sh >/dev/null 2>&1
  say "installed: docker"
fi
if ! id -nG | tr " " "\n" | grep -qx docker && ! docker info >/dev/null 2>&1; then
  sudo -n usermod -aG docker "$(id -un)"; say "added $(id -un) to the docker group"
fi
if ! command -v nvidia-ctk >/dev/null; then
  key=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo -n gpg --dearmor --yes -o "$key"
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed "s#deb https://#deb [signed-by=$key] https://#" \
    | sudo -n tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  apt_install nvidia-container-toolkit
  sudo -n nvidia-ctk runtime configure --runtime=docker >/dev/null
  sudo -n systemctl restart docker
  say "installed: nvidia-container-toolkit"
fi
'

node_prereqs() {  # $1=host
  if is_local_host "$1"; then bash -c "$NODE_PREREQS"
  else ssh_quiet "$1" "bash -c $(printf '%q' "$NODE_PREREQS")"; fi
}

# Orchestrator address as the node sees it
orchestrator_ip() {
  if is_local_host "$1"; then hostname -I 2>/dev/null | awk '{print $1}'
  else ssh_quiet "$1" 'echo "${SSH_CLIENT%% *}"' 2>/dev/null; fi
}

node_firewall() {  # $1=node id
  local id="$1" host ip extra=()
  host="$(NODE_FILTER="$id" node_rows | cut -f2)" || return 1
  ip="$(orchestrator_ip "$host")"
  [[ -n "$ip" ]] || { warn "${id}: orchestrator address unknown — firewall left as is"; return 1; }
  is_local_host "$host" && extra=(--gateway-port "$GATEWAY_PORT")
  NODE_FILTER="$id" run_on_nodes fixed firewall --allow "$ip" "${extra[@]}"
}

role_nodes_add() {
  local host="${1:-}" address="" firewall=1
  [[ -n "$host" && "$host" != -* ]] || { err "nodes add <user@host> [--address <ip>] [--no-firewall]"; return 2; }
  shift
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --address) address="${2:-}"; shift 2 ;;
      --no-firewall) firewall=0; shift ;;
      *) err "nodes add: unknown option $1"; return 2 ;;
    esac
  done
  hdr "Adding ${host}"
  if ! ssh_quiet "$host" true 2>/dev/null; then
    err "no key login to ${host}"
    echo "  → ssh-copy-id ${host}    (once, with the node's password; then rerun)"
    return 1
  fi
  ok "SSH key login"
  local user; user="$(ssh_quiet "$host" 'id -un')"
  if ! ssh_quiet "$host" 'sudo -n true' 2>/dev/null; then
    err "${user}@${host#*@} has no passwordless sudo"
    echo "  → ssh -t ${host} \"echo '${user} ALL=(ALL) NOPASSWD:ALL' | sudo tee /etc/sudoers.d/kloudllm-${user}\""
    return 1
  fi
  ok "passwordless sudo"
  node_prereqs "$host" || return 1
  ok "packages, Docker, NVIDIA runtime"
  ensure_env
  # Loopback is unusable from the gateway containers: LAN address instead
  if [[ -z "$address" ]] && is_local_host "$host"; then
    address="$(hostname -I 2>/dev/null | awk '{print $1}')"
  fi
  local id; id="$(kloudllm_py add-node "$host" ${address:+--address "$address"})" || return 1
  ok "in ${NODES_FILE} as ${id}"
  NODE_FILTER="$id" run_on_nodes fixed install || return 1
  if (( firewall )); then node_firewall "$id" || warn "firewall not set — setup.sh nodes firewall --node ${id}"; fi
  kloudllm_py check --node "$id" || true
  echo "  Next: ./scripts/setup.sh deploy <model>...   (./scripts/setup.sh models lists them)"
}

role_nodes_remove() {
  local key="${1:-}"
  [[ -n "$key" ]] || { err "nodes remove <node>"; return 2; }
  local row id hold models
  row="$(NODE_FILTER="$key" node_rows)" || return 1
  IFS=$'\t' read -r id _ _ _ hold models _ <<<"$row"
  if [[ "$hold" != 1 && "$models" != - ]]; then
    local IFS=,; read -r -a list <<<"$models"; unset IFS
    kloudllm_py undeploy "${list[@]}" --node "$id" >/dev/null || return 1
    kloudllm_py apply --node "$id" -y || warn "${id}: its models could not be stopped"
    NODE_FILTER="$id" run_on_nodes fixed exporter down || true
  fi
  kloudllm_py remove-node "$id" >/dev/null || return 1
  ok "${id} removed from ${NODES_FILE}"
  refresh_litellm
}

role_deploy() {
  local node="" models=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --node) node="${2:-}"; shift 2 ;;
      -*) err "deploy: unknown option $1"; return 2 ;;
      *) models+=("$1"); shift ;;
    esac
  done
  (( ${#models[@]} )) || { err "deploy <model>... [--node <n>]   (setup.sh models lists them)"; return 2; }
  have_nodes || { err "no GPU node yet — setup.sh nodes add <user@host>"; return 1; }
  ensure_env
  local before rc=0 out
  before="$(cat "$NODES_FILE")"
  out="$(kloudllm_py deploy "${models[@]}" ${node:+--node "$node"})" || rc=$?
  [[ -n "$out" ]] || return "${rc:-1}"
  declare -A per=()
  local n m
  while IFS=$'\t' read -r n m; do per[$n]+=" $m"; done <<<"$out"
  for n in "${!per[@]}"; do
    # shellcheck disable=SC2086
    if ! NODE_FILTER="$n" run_on_nodes fixed download ${per[$n]}; then
      printf '%s\n' "$before" > "$NODES_FILE"
      err "download failed on ${n} — nodes.yaml restored, nothing started"
      return 1
    fi
  done
  for n in "${!per[@]}"; do
    kloudllm_py apply --node "$n" -y || rc=$?
  done
  refresh_litellm || rc=$?
  return "$rc"
}

role_undeploy() {
  local node="" models=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --node) node="${2:-}"; shift 2 ;;
      -*) err "undeploy: unknown option $1"; return 2 ;;
      *) models+=("$1"); shift ;;
    esac
  done
  (( ${#models[@]} )) || { err "undeploy <model>... [--node <n>]"; return 2; }
  have_nodes || { err "no ${NODES_FILE}"; return 1; }
  local out n rc=0
  out="$(kloudllm_py undeploy "${models[@]}" ${node:+--node "$node"})" || return 1
  [[ -n "$out" ]] || return 0
  for n in $(cut -f1 <<<"$out" | sort -u); do
    kloudllm_py apply --node "$n" -y || rc=$?
  done
  refresh_litellm || rc=$?
  return "$rc"
}

role_nodes() {
  local cmd="${1:-}"; shift || true
  # --node for SSH-side commands
  local rest=() a
  NODE_FILTER=""
  case "$cmd" in
    install|download|status|logs|exporter|firewall)
      while [[ $# -gt 0 ]]; do
        case "$1" in
          --node) [[ -n "${2:-}" ]] || { err "--node needs a value"; return 2; }; NODE_FILTER="$2"; shift 2 ;;
          *) rest+=("$1"); shift ;;
        esac
      done ;;
  esac
  case "$cmd" in
    add)      role_nodes_add "$@" ;;
    remove)   role_nodes_remove "$@" ;;
    firewall)
      local ids id
      ids="$(node_rows | awk -F'\t' '$5 != 1 {print $1}')" || return 1
      for id in $ids; do node_firewall "$id" || true; done ;;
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
      # rc 3: partial apply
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
    # Postgres-owned files: removal from a container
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
    deploy)    role_deploy "$@" ;;
    undeploy)  role_undeploy "$@" ;;
    models)    kloudllm_py models ;;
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
