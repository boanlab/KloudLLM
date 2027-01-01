#!/usr/bin/env bash
# Usage: setup.sh <role> [options]
#
# .env is created on first use (secrets generated). Models come from GPU nodes,
# OpenRouter (OPENROUTER_API_KEY in .env), or both.
#
# Typical use
#   setup.sh up                          the stack
#   setup.sh nodes add ops@10.0.0.11     a GPU node: packages, images, firewall
#   setup.sh deploy qwen3.8-27b bge-m3   models placed where they fit, started
#
# Roles
#   up [--build]            start or refresh the stack here (gateway, LiteLLM, portal)
#   deploy <id>... [--node <n>] [--dry-run]
#                           place models on the node with the most room (context
#                           shortened when only that fits), download, start, register;
#                           rerun to retry; --dry-run: where they fit, nothing changed
#   undeploy <id>... [--node <n>]
#                           stop models and unregister them
#   models                  catalogue models and the nodes they run on
#   upgrade [--build]       after git pull: every node resynced, images rebuilt,
#                           weights completed, applied; then up
#   nodes <command> [...]   the GPU nodes in nodes.yaml:
#     add <user@host> [--address <ip>] [--remote-dir <dir>] [--allow <ip>] [--no-firewall]
#                           SSH and sudo checks, packages, nodes.yaml entry,
#                           images, gpu-exporter, firewall; rerun to repair;
#                           --allow: this orchestrator's IP as the node sees it
#     remove <n> [-y]       stop its models, exporter and firewall; drop it
#     status | logs --node <n> [name]
#                           containers, health, cards / one node's logs
#     check [--node <n>] [--live]
#                           do nodes.yaml's models fit (python3 -m kloudllm check)
#     apply [--node <n>]    bring nodes to nodes.yaml after a hand edit
#     install | download [--node <n>] [...]
#                           images / weights alone (node.sh install, download);
#                           install --image <tag> pins vLLM, --unpin follows the repo
#     prune [--node <n>] [-y]
#                           weights not in nodes.yaml, superseded vLLM images;
#                           listed, -y deletes
#     firewall [--node <n>] [--allow <ip>]
#                           model ports reachable from this orchestrator only
#     exporter up|down [--node <n>]
#                           the hardware metrics container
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
#   YES=1                         skip confirmations (clean, apply, nodes remove)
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
  # Daemon reachability from this shell (the CLI alone works without it)
  local dinfo
  if ! dinfo="$(docker info 2>&1 >/dev/null)"; then
    if grep -qi "permission denied" <<<"$dinfo"; then
      err "$(id -un) cannot use the docker socket (not in the docker group, or not applied yet)"
      echo "  → sudo usermod -aG docker $(id -un), then log out and in (or: newgrp docker), then rerun"
    else
      err "docker daemon not reachable: ${dinfo%%$'\n'*}"
      echo "  → sudo systemctl start docker"
    fi
    exit 1
  fi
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
    warn "no models yet — setup.sh nodes add <user@host> and deploy, or OPENROUTER_API_KEY in .env"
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
  # metrics-shim reads the endpoint keys at creation: recreated when they changed
  if [[ -n "$(docker compose ps -q metrics-shim 2>/dev/null)" ]]; then
    local out; out="$(docker compose up -d --no-build --no-deps metrics-shim 2>&1)" || warn "metrics-shim: ${out}"
    [[ "$out" == *Recreate* ]] && ok "metrics-shim recreated with the new endpoints"
  fi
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
    echo "  → to run a working tree ahead of that: ./scripts/setup.sh ${1:-up} --build"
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
  have_nodes || { err "no GPU node yet — ./scripts/setup.sh nodes add <user@host>"; return 1; }
  local rows; rows="$(kloudllm_py list)" || return 1
  if [[ -n "$NODE_FILTER" ]]; then
    local by_id; by_id="$(awk -F'\t' -v k="$NODE_FILTER" '$1==k' <<<"$rows")"
    rows="${by_id:-$(awk -F'\t' -v k="$NODE_FILTER" '$2==k || $2 ~ ("@" k "$")' <<<"$rows")}"
    [[ -n "$rows" ]] || { err "no node '${NODE_FILTER}' in ${NODES_FILE}"; return 1; }
  fi
  printf '%s\n' "$rows"
}

# node.sh on every non-held node
run_on_nodes() {  # $1=per-node args mode (fixed|models|prune)  rest=node.sh args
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
    elif [[ "$mode" == prune ]]; then
      args=(prune --keep "${models/#-/}" "$@")
    fi
    n=$((n+1))
    hdr "[${id}] ${host}: node.sh ${args[*]}"
    if is_local_host "$host"; then
      VLLM_MODELS_ROOT="$root" "${SCRIPT_DIR}/node.sh" "${args[@]}" || { warn "failed: ${id}"; fail=$((fail+1)); }
      continue
    fi
    if ! rsync_push "$host" "$dir"; then warn "rsync failed: ${host}"; fail=$((fail+1)); continue; fi
    push_node_env "$host" "$dir" "$root" || warn "${host}: could not seed .env"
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
  warn_stack_down
}

# Warning when the stack is down (deploy does not start it)
warn_stack_down() {
  if ! docker info >/dev/null 2>&1; then
    warn "cannot see the stack: docker is not usable in this shell (docker group: log out and in) — the new config applies at ./scripts/setup.sh up"
  elif [[ -z "$(docker compose ps -q --status running litellm 2>/dev/null)" ]]; then
    warn "the stack is not running: no model is served until ./scripts/setup.sh up"
  fi
  return 0
}

# ───────────────────────── node and model lifecycle ─────────────────────────

ssh_quiet() {  # $1=host, rest=command
  local host="$1"; shift
  ssh -n "${SSH_OPTS[@]}" "$host" "$@"
}

# Node packages (apt): tools, uv, Docker, NVIDIA Container Toolkit; driver checked
NODE_PREREQS='set -eo pipefail
say() { echo "  · $*"; }
tools=""
for c in jq curl rsync gpg; do command -v "$c" >/dev/null || tools="$tools $c"; done
python3 -c "import yaml" 2>/dev/null || tools="$tools python3-yaml"
need="$tools"
command -v nvidia-ctk >/dev/null || need="$need nvidia-container-toolkit"
if [ -n "$need" ] && ! command -v apt-get >/dev/null; then
  echo "  ✗ missing:$need — no apt-get here; install them by hand, then rerun"; exit 1
fi
apt_install() {
  sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$@" >/dev/null
}
if [ -n "$tools" ]; then apt_install $tools; say "installed:$tools"; fi
command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 \
  || { echo "  ✗ no working NVIDIA driver (nvidia-smi): install R580+, reboot, rerun"; exit 1; }
if ! command -v uv >/dev/null; then
  f="$(mktemp)"; trap "rm -f $f" EXIT
  curl -LsSf https://astral.sh/uv/install.sh -o "$f"
  sudo -n env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh "$f" >/dev/null 2>&1
  say "installed: uv"
fi
if ! command -v docker >/dev/null; then
  g="$(mktemp)"; trap "rm -f ${f:-} $g" EXIT
  curl -fsSL https://get.docker.com -o "$g"
  sudo -n sh "$g" >/dev/null 2>&1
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

# Remote: one block, parsed whole before it runs, so no step reads the rest as input
node_prereqs() {  # $1=host
  if is_local_host "$1"; then bash -c "$NODE_PREREQS"
  else ssh "${SSH_OPTS[@]}" "$1" bash -s <<<"{ ${NODE_PREREQS}
} </dev/null"; fi
}

# Orchestrator address as the node sees it
orchestrator_ip() {
  if is_local_host "$1"; then hostname -I 2>/dev/null | awk '{print $1}'
  else ssh_quiet "$1" 'echo "${SSH_CLIENT%% *}"' 2>/dev/null; fi
}

node_firewall() {  # $1=node id [$2=orchestrator IP as the node sees it]
  local id="$1" host ip="${2:-}" extra=()
  host="$(NODE_FILTER="$id" node_rows | cut -f2)" || return 1
  [[ -n "$ip" ]] || ip="$(orchestrator_ip "$host")"
  [[ -n "$ip" ]] || { warn "${id}: orchestrator address unknown — firewall left as is"; return 1; }
  is_local_host "$host" && extra=(--gateway-port "$GATEWAY_PORT")
  NODE_FILTER="$id" run_on_nodes fixed firewall --allow "$ip" "${extra[@]}"
}

role_nodes_add() {
  local host="${1:-}" address="" firewall=1 allow="" rdir=""
  [[ -n "$host" && "$host" != -* ]] \
    || { err "nodes add <user@host> [--address <ip>] [--remote-dir <dir>] [--allow <ip>] [--no-firewall]"; return 2; }
  shift
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --address) address="${2:-}"; shift 2 ;;
      --remote-dir) rdir="${2:-}"; shift 2 ;;
      --allow) allow="${2:-}"; shift 2 ;;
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
  local here=(${rdir:+--remote-dir "$rdir"})
  if is_local_host "$host"; then
    # New docker group membership applies from the next login
    docker info >/dev/null 2>&1 \
      || { err "docker is not usable in this shell yet — log out and in (or: newgrp docker), then rerun"; return 1; }
    # Loopback is unusable from the gateway containers: LAN address instead
    [[ -n "$address" ]] || address="$(hostname -I 2>/dev/null | awk '{print $1}')"
    # The node's files live in this checkout
    here=(--remote-dir "$PROJECT_DIR")
  fi
  ensure_env
  local id; id="$(kloudllm_py add-node "$host" ${address:+--address "$address"} "${here[@]}")" || return 1
  ok "in ${NODES_FILE} as ${id}"
  NODE_FILTER="$id" run_on_nodes fixed install || return 1
  if (( firewall )); then node_firewall "$id" "$allow" || warn "firewall not set — setup.sh nodes firewall --node ${id}"; fi
  kloudllm_py check --node "$id" || true
  echo "  Next: ./scripts/setup.sh deploy <model>...   (./scripts/setup.sh models lists them)"
}

role_nodes_remove() {
  local key="" a
  for a in "$@"; do
    case "$a" in -y|--yes) YES=1 ;; --node) ;; -*) err "nodes remove <node> [-y]"; return 2 ;; *) key="$a" ;; esac
  done
  [[ -n "$key" ]] || { err "nodes remove <node> [-y]"; return 2; }
  local row id host hold models
  row="$(NODE_FILTER="$key" node_rows)" || return 1
  IFS=$'\t' read -r id host _ _ hold models _ <<<"$row"
  if [[ "$hold" == 1 ]]; then
    echo "  ${id} (${host}) is on hold: it only leaves ${NODES_FILE}; nothing on it changes."
  else
    echo "  ${id} (${host}): its models stop, its firewall rules go, it leaves ${NODES_FILE}."
    echo "  Images, weights and the node's checkout stay (nodes prune --node ${id} -y first to delete them)."
  fi
  if [[ "${YES:-0}" != 1 ]]; then
    local answer
    read -r -p "  Type 'yes' to continue: " answer || answer=""
    [[ "$answer" == yes ]] || { echo "  cancelled"; return 1; }
  fi
  if [[ "$hold" != 1 ]]; then
    if [[ "$models" != - ]]; then
      local IFS=,; read -r -a list <<<"$models"; unset IFS
      kloudllm_py undeploy "${list[@]}" --node "$id" >/dev/null || return 1
      kloudllm_py apply --node "$id" -y || warn "${id}: its models could not be stopped (unreachable?)"
    fi
    NODE_FILTER="$id" run_on_nodes fixed exporter down || warn "${id}: gpu-exporter left running"
    NODE_FILTER="$id" run_on_nodes fixed firewall --remove || warn "${id}: firewall rules left in place"
  fi
  kloudllm_py remove-node "$id" >/dev/null || return 1
  ok "${id} removed from ${NODES_FILE}"
  refresh_litellm
}

role_deploy() {
  local node="" dry=0 models=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --node) node="${2:-}"; shift 2 ;;
      --dry-run) dry=1; shift ;;
      -*) err "deploy: unknown option $1"; return 2 ;;
      *) models+=("$1"); shift ;;
    esac
  done
  (( ${#models[@]} )) || { err "deploy <model>... [--node <n>] [--dry-run]   (setup.sh models lists them)"; return 2; }
  have_nodes || { err "no GPU node yet — setup.sh nodes add <user@host>"; return 1; }
  ensure_env
  if (( dry )); then
    kloudllm_py deploy "${models[@]}" ${node:+--node "$node"} --dry-run >/dev/null
    return
  fi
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
    kloudllm_py apply --node "$n" -y \
      || { rc=1; warn "${n}: not started — fix the cause above, then rerun the same deploy (or undeploy)"; }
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
    install|download|status|logs|exporter|firewall|prune)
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
      local ids id allow=""
      set -- "${rest[@]}"
      while [[ $# -gt 0 ]]; do
        case "$1" in
          --allow) [[ -n "${2:-}" ]] || { err "--allow needs an IPv4 address"; return 2; }; allow="$2"; shift 2 ;;
          *) err "nodes firewall [--node <n>] [--allow <ip>]: unknown $1"; return 2 ;;
        esac
      done
      ids="$(node_rows | awk -F'\t' '$5 != 1 {print $1}')" || return 1
      for id in $ids; do node_firewall "$id" "$allow" || true; done ;;
    prune) run_on_nodes prune "${rest[@]}" ;;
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

# After git pull: nodes resynced, images rebuilt, weights completed, applied; then the stack
role_upgrade() {
  step_env_check
  step_env_validate
  if have_nodes; then
    # A local node listed before it lived in this checkout moves into it
    local id host dir
    while IFS=$'\t' read -r id host dir _; do
      if is_local_host "$host" && [[ "$dir" != "$PROJECT_DIR" ]]; then
        if kloudllm_py add-node "$host" --remote-dir "$PROJECT_DIR" >/dev/null; then
          ok "${id}: node files now in ${PROJECT_DIR} (${dir} can be removed)"
        else
          warn "${id}: could not move to ${PROJECT_DIR} — nodes add ${host}"
        fi
      fi
    done < <(kloudllm_py list)
    role_nodes install || warn "installation failed on some nodes"
    role_nodes download || warn "download failed on some nodes"
    kloudllm_py apply -y || warn "apply failed — using the endpoints already in .env"
    # Firewall rules in their current form, for the address each node already allows
    local hold extra
    while IFS=$'\t' read -r id host _ _ hold _; do
      [[ "$hold" == 1 ]] && continue
      extra=(); is_local_host "$host" && extra=(--gateway-port "$GATEWAY_PORT")
      NODE_FILTER="$id" run_on_nodes fixed firewall --refresh "${extra[@]}" || warn "${id}: firewall not refreshed"
    done < <(kloudllm_py list)
  else
    warn "no ${NODES_FILE} — no GPU nodes set up (OpenRouter and VLLM_ENDPOINTS only)"
  fi
  step_wait_vllm
  step_gen_configs
  step_compose_up upgrade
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
    upgrade|up)
      local opt
      for opt in "$@"; do
        case "$opt" in
          --build) BUILD_LOCAL=1 ;;
          *) err "unknown option for ${role}: $opt"; exit 2 ;;
        esac
      done
      if [[ "$role" == up ]]; then role_up; else role_upgrade; fi ;;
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
