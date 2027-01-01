#!/usr/bin/env bash
# Usage: node.sh <command> [options]
#
# Runs on a GPU node: prepares it and drives its containers. What it serves is
# decided on the orchestrator (`python3 -m kloudllm apply` writes compose.node.yml).
#
# Commands
#   install [--image <tag>] [--omni-image <tag>] [--unpin] [--no-omni] [--no-exporter] [--reinstall]
#                         GPU runtime check, vLLM image (pull + this repo's layer),
#                         vllm-omni image, model directory, gpu-exporter;
#                         --image/--omni-image pin a version, --unpin follows the repo again
#   download <id>... | --all
#                         weights of catalogued models (kloudllm/models.yaml)
#   models                the catalogue, with what is downloaded here
#   prune [--keep <id,...>] [-y]
#                         weights outside --keep and superseded vLLM images;
#                         listed only, -y deletes
#   up [name...]          start compose.node.yml (every instance, or those named)
#   down                  stop and remove the instances
#   restart [name...]     restart instances
#   logs [name]           follow logs
#   status                instances, health, cards; gpu-exporter
#   exporter up|down      the hardware metrics container alone
#   firewall --allow <ip> [--ports 8000:19999] [--gateway-port <port>] | --refresh | --remove
#                         model, live-check and exporter ports reachable from
#                         <ip> and this node's containers only (DOCKER-USER);
#                         --gateway-port on an orchestrator node; --refresh
#                         rewrites existing rules for the address they allow
#
# Environment (shell, then the node's .env)
#   VLLM_BASE_IMAGE   upstream vLLM image (pinned by install --image; empty: the repo's)
#   VLLM_OMNI_IMAGE   vllm-omni image (recorded by install --omni-image)
#   VLLM_MODELS_ROOT  model storage (default /var/lib/vllm/models)
#   HF_TOKEN          gated repositories
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
ENV_FILE="${PROJECT_DIR}/.env"
source "${SCRIPT_DIR}/lib.sh"

: "${VLLM_MODELS_ROOT:=$(env_get VLLM_MODELS_ROOT)}"
: "${VLLM_MODELS_ROOT:=/var/lib/vllm/models}"
NODE_COMPOSE="${PROJECT_DIR}/compose.node.yml"
NODE_PROJECT=kloudllm-node
EXPORTER_COMPOSE="${PROJECT_DIR}/docker-compose.gpu-exporter.yml"
VLLM_IMAGE_LOCAL="kloudllm-vllm:local"
# One definition, in the compose renderer
OMNI_IMAGE_DEFAULT="$(sed -n 's/^OMNI_IMAGE = "\${VLLM_OMNI_IMAGE:-\(.*\)}"$/\1/p' "${PROJECT_DIR}/kloudllm/compose.py")"

usage() { sed -n '2,/^[^#]/p' "$0" | sed -n 's/^# \{0,1\}//p'; exit "${1:-1}"; }

# Keys removed from the node's .env
env_del() {
  [[ -f "$ENV_FILE" ]] || return 0
  local k; for k in "$@"; do sed -i "/^${k}=/d" "$ENV_FILE"; done
}

# ───────────────────────── catalogue ─────────────────────────

# models.yaml as TSV (system PyYAML, else uv)
catalog_rows() {
  if python3 -c "import yaml" 2>/dev/null; then
    (cd "$PROJECT_DIR" && python3 -m kloudllm catalog)
  elif command -v uv &>/dev/null; then
    (cd "$PROJECT_DIR" && uv run --quiet --no-project --with pyyaml python3 -m kloudllm catalog)
  else
    err "reading kloudllm/models.yaml needs PyYAML (sudo apt install python3-yaml) or uv"
    return 1
  fi
}

declare -A CAT_REPO=() CAT_DIR=() CAT_RUNNER=()
CAT_IDS=()
load_catalog() {
  local rows id api or tmo cap pres temp repo dir runner edits
  rows="$(catalog_rows)" || exit 1
  while IFS=$'\t' read -r id api or tmo cap pres temp repo dir runner edits; do
    [[ -n "$id" ]] || continue
    CAT_IDS+=("$id"); CAT_REPO[$id]="$repo"; CAT_DIR[$id]="$dir"; CAT_RUNNER[$id]="$runner"
  done <<<"$rows"
}

# Unfinished-download marker; a finished download keeps OWN_MARKER (prune's proof)
PARTIAL_MARKER=".kloudllm-downloading"
OWN_MARKER=".kloudllm-weights"

# Weight completeness: indexed shards, else safetensors, else .bin
weights_complete() {
  local dest="$1" index shard shards dir
  [[ -f "$dest/config.json" || -f "$dest/model_index.json" ]] || return 1
  local indexed=0
  while IFS= read -r index; do
    dir="$(dirname "$index")"
    # .bin index beside safetensors: unused
    [[ "$index" == *.bin.index.json ]] && compgen -G "$dir/*.safetensors" >/dev/null && continue
    indexed=1
    # Unreadable (truncated) index: incomplete
    shards="$(jq -r '.weight_map[]' "$index" 2>/dev/null | sort -u)" && [[ -n "$shards" ]] || return 1
    while IFS= read -r shard; do
      [[ -s "$dir/$shard" ]] || return 1
    done <<<"$shards"
  done < <(find "$dest" -maxdepth 2 -name '*.index.json' -not -path '*/.cache/*')
  (( indexed )) && return 0
  compgen -G "$dest/*.safetensors" >/dev/null || compgen -G "$dest/*/*.safetensors" >/dev/null \
    || compgen -G "$dest/*.bin" >/dev/null
}

# ───────────────────────── install ─────────────────────────

cmd_install() {
  local reinstall=0 image="" omni_image="" omni=1 exporter=1 unpin=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --reinstall)   reinstall=1; shift ;;
      --image)       image="$2"; shift 2 ;;
      --omni-image)  omni_image="$2"; shift 2 ;;
      --no-omni)     omni=0; shift ;;
      --no-exporter) exporter=0; shift ;;
      --unpin)       unpin=1; shift ;;
      *) err "unknown option: $1"; usage ;;
    esac
  done
  (( unpin && ${#image} + ${#omni_image} )) && { err "--unpin or --image/--omni-image, not both"; exit 2; }
  [[ -n "$OMNI_IMAGE_DEFAULT" ]] || { err "no vllm-omni default in kloudllm/compose.py"; exit 1; }
  [[ -f "$ENV_FILE" ]] || { cp "${PROJECT_DIR}/.env.node.example" "$ENV_FILE" && chmod 600 "$ENV_FILE"; }

  hdr "0. Environment"
  require_supported_platform
  ok "OS / ARCH: $(detect_os) / $(detect_arch)"
  has_nvidia_gpu || { err "no NVIDIA GPU detected — vLLM requires one"; exit 1; }
  gpu_is_supported || warn "$(get_gpu_name) is outside the supported cards (GB10, RTX 5090, RTX PRO 5000/6000)"
  ok "GPU: $(get_gpu_name) (class=$(detect_gpu_class))"
  command -v docker &>/dev/null || { err "Docker not found."; exit 1; }
  ok "Docker $(docker --version | awk '{print $3}' | tr -d ',')"

  # Real --gpus run: `docker info` Runtimes has false negatives
  hdr "1. GPU runtime"
  if docker run --rm --gpus all --entrypoint nvidia-smi nvcr.io/nvidia/cuda:12.6.3-base-ubuntu24.04 -L &>/dev/null; then
    ok "GPU passthrough confirmed (--gpus all)"
  elif grep -q "Runtimes:.*nvidia" <<<"$(docker info 2>/dev/null)"; then
    warn "GPU passthrough probe failed but the nvidia runtime is registered — likely a CUDA base image pull issue, continuing"
  else
    err "the nvidia container runtime is not working — install nvidia-container-toolkit and restart docker"
    echo "  → sudo apt install -y nvidia-container-toolkit"
    echo "  → sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
    exit 1
  fi

  # Images follow the repo unless pinned with --image / --omni-image; a value
  # recorded without the pin mark (older installs) is dropped
  if (( unpin )) || [[ -z "$image" && "$(env_get VLLM_IMAGE_PINNED)" != 1 ]]; then
    [[ -n "$(env_get VLLM_BASE_IMAGE)" ]] && info "VLLM_BASE_IMAGE $(env_get VLLM_BASE_IMAGE) unpinned"
    env_del VLLM_BASE_IMAGE VLLM_IMAGE_PINNED
  fi
  if (( unpin )) || [[ -z "$omni_image" && "$(env_get VLLM_OMNI_PINNED)" != 1 ]]; then
    env_del VLLM_OMNI_IMAGE VLLM_OMNI_PINNED
  fi

  hdr "2. vLLM image"
  local base; base="${image:-${VLLM_BASE_IMAGE:-$(env_get VLLM_BASE_IMAGE)}}"
  base="${base:-$(vllm_default_image)}"
  [[ -n "$base" ]] || { err "could not determine the vLLM base image — pass --image"; exit 1; }
  echo "  base:    $base"
  echo "  derived: $VLLM_IMAGE_LOCAL"
  if (( reinstall )) || ! docker image inspect "$base" &>/dev/null; then
    echo "  → pull (~10 GB)"
    docker pull "$base"
  fi
  local digest; digest="$(image_base_digest "$base")"
  [[ -n "$digest" ]] && echo "  digest:  $digest"
  # Local layer: pytest (torch._dynamo), audio decoders for transcription
  docker build --quiet --build-arg "BASE_IMAGE=${digest:-$base}" -t "$VLLM_IMAGE_LOCAL" \
    "${PROJECT_DIR}/services/vllm" >/dev/null
  ok "image ready: $(docker image inspect "$VLLM_IMAGE_LOCAL" --format '{{.Size}}' | awk '{printf "%.1fGB",$1/1024/1024/1024}')"
  local current; current="$(env_get VLLM_IMAGE)"
  if [[ -n "$current" && "$current" != "$VLLM_IMAGE_LOCAL" ]]; then
    warn "VLLM_IMAGE=${current} kept (node override); built ${VLLM_IMAGE_LOCAL} alongside"
  else
    env_set VLLM_IMAGE "$VLLM_IMAGE_LOCAL"
  fi
  # Recorded only when chosen: otherwise the repo's default, which upgrades move
  if [[ -n "$image" ]]; then env_set VLLM_BASE_IMAGE "$image"; env_set VLLM_IMAGE_PINNED 1; fi
  [[ -n "$digest" ]] && env_set VLLM_BASE_DIGEST "$digest"
  # Driver vs image CUDA check
  local cuda_err
  if ! cuda_err="$(docker run --rm --gpus all --entrypoint python3 "$VLLM_IMAGE_LOCAL" \
      -c 'import torch; torch.cuda.init(); print(torch.cuda.get_device_name(0))' 2>&1)"; then
    err "CUDA does not initialise in ${VLLM_IMAGE_LOCAL} — driver older than the image's CUDA?"
    echo "$cuda_err" | tail -n 3 | sed 's/^/    /'
    echo "  → driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1); vLLM ${base##*:} needs CUDA 13 (driver R580+)"
    exit 1
  fi
  ok "CUDA initialises in ${VLLM_IMAGE_LOCAL}"

  if (( omni )); then
    hdr "3. vllm-omni image (image and speech models)"
    local oimg; oimg="${omni_image:-$(env_get VLLM_OMNI_IMAGE)}"; oimg="${oimg:-$OMNI_IMAGE_DEFAULT}"
    if (( reinstall )) || ! docker image inspect "$oimg" &>/dev/null; then
      docker pull "$oimg"
    fi
    if [[ -n "$omni_image" ]]; then env_set VLLM_OMNI_IMAGE "$omni_image"; env_set VLLM_OMNI_PINNED 1; fi
    ok "$oimg"
  fi

  hdr "4. Model directory"
  echo "  VLLM_MODELS_ROOT: $VLLM_MODELS_ROOT"
  if [[ ! -d "$VLLM_MODELS_ROOT" ]]; then
    if [[ -w "$(dirname "$VLLM_MODELS_ROOT")" ]]; then
      mkdir -p "$VLLM_MODELS_ROOT"
    else
      sudo mkdir -p "$VLLM_MODELS_ROOT"
      sudo chown "$(id -u):$(id -g)" "$VLLM_MODELS_ROOT"
    fi
  fi
  ok "directory ready: $VLLM_MODELS_ROOT ($(df -h "$VLLM_MODELS_ROOT" 2>/dev/null | awk 'NR==2 {print $4}' || echo '?') free)"

  if (( exporter )); then
    hdr "5. GPU exporter"
    cmd_exporter up || warn "gpu-exporter did not start — no hardware metrics for this node"
  fi

  # GB10: weights stay in the page cache
  if has_gb10 && sudo -n true 2>/dev/null; then
    hdr "6. Host tuning (GB10)"
    "${SCRIPT_DIR}/tune-host.sh" || warn "tune-host.sh failed — run it by hand"
  fi

  hdr "Next"
  echo "  on the orchestrator: ./scripts/setup.sh deploy <model>..."
}

# ───────────────────────── download ─────────────────────────

# A process and every descendant
kill_tree() {  # $1=pid
  local c
  for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c"; done
  kill -TERM "$1" 2>/dev/null || true
}

# "$@", stopped once node.sh's caller exits (a dropped SSH session would leave it running)
run_attached() {
  local watch rc=0 pid
  watch="$(ps -o ppid= -p "$PPID" 2>/dev/null | tr -d ' ')"
  "$@" & pid=$!
  trap 'kill_tree "$pid"; exit 130' INT TERM HUP
  while kill -0 "$pid" 2>/dev/null; do
    if [[ -n "$watch" && "$watch" != 1 ]] && ! kill -0 "$watch" 2>/dev/null; then
      kill_tree "$pid"; wait "$pid" 2>/dev/null || true
      trap - INT TERM HUP
      return 129
    fi
    sleep 2 & wait $! || true
  done
  wait "$pid" || rc=$?
  trap - INT TERM HUP
  return "$rc"
}

pull_one() {
  local id="$1" repo="${CAT_REPO[$1]}" dest="${VLLM_MODELS_ROOT}/${CAT_DIR[$1]}"
  hdr "$id → $repo"
  echo "  dest: $dest"
  # One download per model directory; a concurrent one waits
  mkdir -p "$dest"
  local lock_fd
  exec {lock_fd}>"$dest/.kloudllm-download.lock"
  if ! flock -n "$lock_fd"; then
    echo "  · another download of ${id} is running on this node — waiting for it" >&2
    flock "$lock_fd"
  fi
  local rc=0
  pull_locked "$id" "$repo" "$dest" || rc=$?
  exec {lock_fd}>&-
  return "$rc"
}

pull_locked() {  # $1=id $2=repo $3=dest, under the model's lock
  local id="$1" repo="$2" dest="$3"
  if [[ ! -f "$dest/$PARTIAL_MARKER" ]] && weights_complete "$dest"; then
    touch "$dest/$OWN_MARKER" 2>/dev/null || true
    ok "already downloaded ($(du -sh "$dest" | cut -f1)) — delete the directory to re-download"
    return 0
  fi
  touch "$dest/$PARTIAL_MARKER"
  local excludes=(--exclude "*.msgpack" --exclude "*.h5" --exclude "*.ot" --exclude "*.tflite"
                  --exclude "*.pth" --exclude "*.gguf" --exclude "ggml*" --exclude "coreml/*"
                  --exclude "openvino/*" --exclude "onnx/*")
  case "${CAT_RUNNER[$id]}" in
    image|speech) excludes+=(--exclude "*.jpg" --exclude "*.png") ;;
    *)            excludes+=(--exclude "*fp32*") ;;
  esac
  # hf_xet: Xet-backed repos refuse plain HTTP
  local rc=0
  HF_TOKEN="$(env_get HF_TOKEN)" HF_HUB_DOWNLOAD_TIMEOUT=180 \
    run_attached uv tool run --from "huggingface_hub[hf_xet]" hf download \
      "$repo" --local-dir "$dest" --max-workers 4 "${excludes[@]}" || rc=$?
  (( rc != 129 )) || { err "caller gone — download of $repo stopped; re-run to resume"; return 1; }
  (( rc == 0 )) || { err "download failed: $repo — re-run to resume"; return 1; }
  # .bin kept only when no safetensors
  if compgen -G "$dest/*.safetensors" >/dev/null; then
    rm -f "$dest"/*.bin "$dest"/*.bin.index.json 2>/dev/null || true
  fi
  weights_complete "$dest" || { err "incomplete download: $dest — re-run to resume"; return 1; }
  rm -f "$dest/$PARTIAL_MARKER"
  touch "$dest/$OWN_MARKER"
  ok "received $(du -sh "$dest" | cut -f1)"
}

cmd_download() {
  (( $# )) || { err "name the models: ./scripts/node.sh download <id>... (or --all); ./scripts/node.sh models lists them"; exit 2; }
  command -v uv &>/dev/null || { err "uv not found. curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
  command -v jq &>/dev/null || { err "jq not found. sudo apt install jq"; exit 1; }
  load_catalog
  [[ -n "$(env_get HF_TOKEN)" ]] || warn "HF_TOKEN not set — gated repositories will fail"
  mkdir -p "$VLLM_MODELS_ROOT"
  local ids=() id
  if [[ "$1" == --all ]]; then ids=("${CAT_IDS[@]}"); else ids=("$@"); fi
  for id in "${ids[@]}"; do
    [[ -n "${CAT_REPO[$id]:-}" ]] || { err "unknown model: $id (./scripts/node.sh models)"; exit 2; }
  done
  local failed=()
  for id in "${ids[@]}"; do pull_one "$id" || failed+=("$id"); done
  (( ${#failed[@]} == 0 )) || { err "incomplete: ${failed[*]}"; exit 1; }
}

cmd_models() {
  load_catalog
  printf "  %-22s %-14s %-44s %s\n" ID RUNNER REPOSITORY HERE
  local id here d
  for id in "${CAT_IDS[@]}"; do
    here="-"
    d="${VLLM_MODELS_ROOT}/${CAT_DIR[$id]}"
    if [[ -f "$d/$PARTIAL_MARKER" ]]; then here="partial"
    elif [[ -f "$d/config.json" || -f "$d/model_index.json" ]]; then here="$(du -sh "$d" | cut -f1)"; fi
    printf "  %-22s %-14s %-44s %s\n" "$id" "${CAT_RUNNER[$id]}" "${CAT_REPO[$id]}" "$here"
  done
}

# Weights not kept and superseded upstream images; a list unless -y
cmd_prune() {
  local keep="" yes=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --keep) keep="${2:-}"; shift 2 ;;
      -y|--yes) yes=1; shift ;;
      *) err "prune [--keep <id,...>] [-y]"; exit 2 ;;
    esac
  done
  load_catalog
  local -A kept=()
  local id d img list=()
  IFS=, read -r -a list <<<"$keep"
  for id in "${list[@]}"; do [[ -n "$id" ]] && kept[$id]=1; done
  local dirs=() imgs=() others=()
  local -A known=()
  for id in "${CAT_IDS[@]}"; do
    known[${CAT_DIR[$id]}]=1
    [[ -n "${kept[$id]:-}" ]] && continue
    d="${VLLM_MODELS_ROOT}/${CAT_DIR[$id]}"
    [[ -d "$d" ]] && dirs+=("$d")
  done
  # Directories of models no longer in models.yaml: deleted only when this script downloaded them
  for d in "$VLLM_MODELS_ROOT"/*/; do
    d="${d%/}"
    [[ -d "$d" && -z "${known[${d##*/}]:-}" ]] || continue
    if [[ -f "$d/$OWN_MARKER" || -f "$d/$PARTIAL_MARKER" ]]; then dirs+=("$d")
    elif [[ -f "$d/config.json" || -f "$d/model_index.json" ]]; then others+=("$d"); fi
  done
  local base omni used
  base="$(env_get VLLM_BASE_IMAGE)"; base="${base:-$(vllm_default_image)}"
  omni="$(env_get VLLM_OMNI_IMAGE)"; omni="${omni:-$OMNI_IMAGE_DEFAULT}"
  used="$(docker ps -a --format '{{.Image}}')"
  while read -r img; do
    [[ -z "$img" || "$img" == "$base" || "$img" == "$omni" ]] && continue
    grep -qxF "$img" <<<"$used" || imgs+=("$img")
  done < <(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '^vllm/vllm-(openai|omni):' || true)
  for d in "${others[@]}"; do echo "  kept     $(du -sh "$d" 2>/dev/null | cut -f1)  $d (not downloaded by setup.sh; delete by hand)"; done
  if (( ${#dirs[@]} + ${#imgs[@]} == 0 )); then ok "nothing to prune"; return 0; fi
  for d in "${dirs[@]}"; do echo "  weights  $(du -sh "$d" 2>/dev/null | cut -f1)  $d"; done
  for img in "${imgs[@]}"; do echo "  image    $img"; done
  (( yes )) || { echo "  → nothing deleted; -y deletes these"; return 0; }
  for d in "${dirs[@]}"; do rm -rf "$d" 2>/dev/null || sudo -n rm -rf "$d"; done
  for img in "${imgs[@]}"; do docker rmi "$img" >/dev/null || warn "could not remove $img"; done
  docker image prune -f >/dev/null
  ok "pruned"
}

# ───────────────────────── containers ─────────────────────────

node_compose() {
  [[ -f "$NODE_COMPOSE" ]] || { err "$NODE_COMPOSE not found — the orchestrator writes it: ./scripts/setup.sh nodes apply"; exit 2; }
  docker compose -p "$NODE_PROJECT" -f "$NODE_COMPOSE" "$@"
}

cmd_exporter() {
  case "${1:-up}" in
    up)
      docker compose -f "$EXPORTER_COMPOSE" pull --quiet gpu-exporter \
        || warn "gpu-exporter pull failed — using the local image or building it"
      docker compose -f "$EXPORTER_COMPOSE" up -d gpu-exporter
      ok "gpu-exporter on :$(env_get GPU_EXPORTER_PORT | grep . || echo 9835)" ;;
    down) docker compose -f "$EXPORTER_COMPOSE" down ;;
    *) err "exporter up|down"; exit 2 ;;
  esac
}

cmd_status() {
  if [[ -f "$NODE_COMPOSE" ]]; then
    node_compose ps
    echo
    local c
    for c in $(docker ps -a --filter "label=com.docker.compose.project=${NODE_PROJECT}" --format '{{.Names}}'); do
      printf "  %-32s %-10s cards %s\n" "$c" \
        "$(docker inspect "$c" --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' 2>/dev/null)" \
        "$(reserved_cards "$c")"
    done
  else
    info "no compose.node.yml yet — nothing applied to this node"
  fi
  printf "  %-32s %s\n" gpu-exporter "$(docker inspect kloudllm-gpu-exporter --format '{{.State.Status}}' 2>/dev/null || echo missing)"
}

# DOCKER-USER rules, tagged "kloudllm", re-inserted in order: RETURN rules above the DROP;
# the untagged rules of earlier versions are removed too
cmd_firewall() {
  local allow="" ports="8000:19999" gateway="" remove=0 refresh=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --allow) allow="${2:-}"; shift 2 ;;
      --refresh) refresh=1; shift ;;
      --ports) ports="${2:-}"; shift 2 ;;
      --gateway-port) gateway="${2:-}"; shift 2 ;;
      --remove) remove=1; shift ;;
      *) err "firewall: unknown option $1"; exit 2 ;;
    esac
  done
  command -v iptables &>/dev/null || { err "iptables not found"; exit 1; }
  sudo -n iptables -nL DOCKER-USER &>/dev/null \
    || { err "no DOCKER-USER chain (Docker running?) or no passwordless sudo"; exit 1; }
  if (( refresh )); then
    # Rules re-applied in the current form, from the address they already allow
    allow="$(sudo -n iptables -S DOCKER-USER | sed -nE 's/.*! -s ([0-9.]+)\/32 .*--ctorigdstport [0-9]+:[0-9]+ .*-j DROP.*/\1/p' | head -1)"
    [[ -n "$allow" ]] || { info "no KloudLLM firewall rules here — left as is"; return 0; }
  fi
  if (( ! remove )); then
    [[ "$allow" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] \
      || { err "firewall --allow <orchestrator IPv4> (IPv6 is not handled)"; exit 2; }
    [[ "$ports" =~ ^[0-9]+:[0-9]+$ ]] || { err "firewall --ports <first>:<last>"; exit 2; }
    [[ -z "$gateway" || "$gateway" =~ ^[0-9]+$ ]] || { err "firewall --gateway-port <port>"; exit 2; }
  fi
  local -a tag=(-m comment --comment kloudllm) rule
  local rule_line
  while read -r rule_line; do
    [[ -n "$rule_line" ]] || continue
    read -r -a rule <<<"${rule_line#-A DOCKER-USER }"
    sudo -n iptables -D DOCKER-USER "${rule[@]}"
  done < <(sudo -n iptables -S DOCKER-USER \
    | grep -E -- '--comment kloudllm|^-A DOCKER-USER ! -s [0-9.]+/32 -p tcp -m conntrack --ctorigdstport [0-9]+:[0-9]+ --ctdir ORIGINAL -j DROP$|^-A DOCKER-USER -p tcp -m conntrack --ctorigdstport [0-9]+ --ctdir ORIGINAL -j RETURN$|^-A DOCKER-USER -s 172\.16\.0\.0/12 -j RETURN$' || true)
  if (( remove )); then
    ok "KloudLLM firewall rules removed"
  else
    sudo -n iptables -I DOCKER-USER -p tcp ! -s "$allow" -m conntrack --ctorigdstport "$ports" \
      --ctdir ORIGINAL "${tag[@]}" -j DROP
    # This node's containers (Docker bridges) reach the model ports too
    local br
    for br in br-+ docker0; do
      sudo -n iptables -I DOCKER-USER -i "$br" -p tcp -m conntrack --ctorigdstport "$ports" --ctdir ORIGINAL \
        "${tag[@]}" -j RETURN
    done
    if [[ -n "$gateway" ]]; then
      sudo -n iptables -I DOCKER-USER -p tcp -m conntrack --ctorigdstport "$gateway" --ctdir ORIGINAL \
        "${tag[@]}" -j RETURN
    fi
    ok "ports ${ports} reachable from ${allow} only${gateway:+ (gateway :${gateway} open)}"
  fi
  [[ -n "${KLOUDLLM_FIREWALL_BOOT:-}" ]] && return 0
  # Earlier installs saved rules with netfilter-persistent: saved again, so they stay gone
  if command -v netfilter-persistent &>/dev/null; then sudo -n netfilter-persistent save >/dev/null 2>&1 || true; fi
  # Re-applied after Docker at every boot
  local unit=/etc/systemd/system/kloudllm-firewall.service
  if ! command -v systemctl &>/dev/null; then
    warn "no systemd: rules are lost at reboot — rerun setup.sh nodes firewall"
  elif (( remove )); then
    sudo -n systemctl disable --quiet kloudllm-firewall.service 2>/dev/null || true
    sudo -n rm -f "$unit"; sudo -n systemctl daemon-reload
  else
    printf '%s\n' "[Unit]" "Description=KloudLLM DOCKER-USER rules" \
      "After=docker.service" "Requires=docker.service" "" "[Service]" "Type=oneshot" \
      "Environment=KLOUDLLM_FIREWALL_BOOT=1" \
      "ExecStart=\"${SCRIPT_DIR}/node.sh\" firewall --allow ${allow} --ports ${ports}${gateway:+ --gateway-port ${gateway}}" \
      "" "[Install]" "WantedBy=multi-user.target" | sudo -n tee "$unit" >/dev/null
    sudo -n systemctl daemon-reload && sudo -n systemctl enable --quiet kloudllm-firewall.service \
      && ok "kept across reboots (kloudllm-firewall.service)"
  fi
}

[[ $# -eq 0 ]] && usage
sub="$1"; shift
case "$sub" in
  install)   cmd_install "$@" ;;
  download)  cmd_download "$@" ;;
  prune)     cmd_prune "$@" ;;
  models)    cmd_models ;;
  up)        node_compose up -d --no-build "$@" ;;
  down)      node_compose down --remove-orphans ;;
  restart)   node_compose restart "$@" ;;
  logs)      node_compose logs -f "$@" ;;
  status|ps) cmd_status ;;
  exporter)  cmd_exporter "$@" ;;
  firewall)  cmd_firewall "$@" ;;
  -h|--help) usage 0 ;;
  *)         err "unknown command: $sub"; usage ;;
esac
