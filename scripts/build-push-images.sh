#!/usr/bin/env bash
# Usage: build-push-images.sh [--ns NS] [--tag TAG] [--no-push] [--push-only] [--multi-arch] [SERVICE...]
#
# Manual build + push of KloudLLM's service images (<NS>/kloudllm-*). The
# usual path is .github/workflows/publish-images.yml; setup.sh pulls what is
# published. vLLM is built per node by `scripts/node.sh install`.
#
#   SERVICE...      image short-names to build (default: all):
#                   metrics-shim, gpu-exporter, portal
#   --no-push       build only
#   --push-only     push existing local images only
#   --multi-arch    linux/amd64,linux/arm64 via buildx (needs buildx + QEMU; always pushes)
#   --ns NS         namespace (default KLOUDLLM_IMAGE_NS from .env, else boanlab)
#   --tag TAG       tag (default KLOUDLLM_IMAGE_TAG from .env, else latest)
#
# Pushing needs `docker login`.
set -euo pipefail

__SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$__SCRIPT_DIR/lib.sh"
cd "$__SCRIPT_DIR/.."

# "short-name|dockerfile|context"; image <NS>/kloudllm-<short>:<TAG>, as in compose
BUILD_TABLE=(
  "metrics-shim|services/metrics-shim/Dockerfile|services/metrics-shim"
  "gpu-exporter|services/gpu-exporter/Dockerfile|services/gpu-exporter"
  "portal|portal/Dockerfile|portal"
)

NS=""; TAG=""; DO_BUILD=1; DO_PUSH=1; MULTI=0; SELECTED=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ns)         NS="${2:?--ns value required}"; shift 2 ;;
    --tag)        TAG="${2:?--tag value required}"; shift 2 ;;
    --no-push)    DO_PUSH=0; shift ;;
    --push-only)  DO_BUILD=0; shift ;;
    --multi-arch) MULTI=1; shift ;;
    -h|--help) sed -n '2,/^set -/p' "$0" | sed 's/^# \{0,1\}//;/^set -/d'; exit 0 ;;
    -*) err "unknown option: $1"; exit 2 ;;
    *) SELECTED+=("$1"); shift ;;
  esac
done

NS="${NS:-$(env_get KLOUDLLM_IMAGE_NS 2>/dev/null || true)}"; NS="${NS:-boanlab}"
TAG="${TAG:-$(env_get KLOUDLLM_IMAGE_TAG 2>/dev/null || true)}"; TAG="${TAG:-latest}"
img_of() { echo "${NS}/kloudllm-${1}:${TAG}"; }

if (( ${#SELECTED[@]} )); then
  _filtered=()
  for want in "${SELECTED[@]}"; do
    _hit=0
    for e in "${BUILD_TABLE[@]}"; do
      IFS='|' read -r s _ <<<"$e"
      [[ "$s" == "$want" ]] && { _filtered+=("$e"); _hit=1; break; }
    done
    (( _hit )) || { err "unknown image: '$want' (available: $(for e in "${BUILD_TABLE[@]}"; do IFS='|' read -r s _ <<<"$e"; printf '%s ' "$s"; done))"; exit 2; }
  done
  BUILD_TABLE=("${_filtered[@]}")
fi

hdr "KloudLLM images ${NS}/kloudllm-*:${TAG}  (build=${DO_BUILD} push=${DO_PUSH} multi-arch=${MULTI})"
for e in "${BUILD_TABLE[@]}"; do IFS='|' read -r s _ _ <<<"$e"; echo "  $(img_of "$s")"; done

if (( MULTI )); then
  (( DO_PUSH )) || { err "--multi-arch requires push (multi-platform can't be loaded locally). can't be used with --no-push"; exit 2; }
  docker buildx version >/dev/null 2>&1 || { err "docker buildx required (multi-arch)"; exit 1; }
  if ! docker buildx inspect kloudllm-builder >/dev/null 2>&1; then
    info "creating buildx builder (docker-container driver)"
    docker buildx create --name kloudllm-builder --driver docker-container --bootstrap >/dev/null
  fi
  PLAT="linux/amd64,linux/arm64"
  for e in "${BUILD_TABLE[@]}"; do
    IFS='|' read -r short df ctx <<<"$e"; img="$(img_of "$short")"
    hdr "buildx ${img}  [${PLAT}]"
    docker buildx build --builder kloudllm-builder --platform "$PLAT" \
      -t "$img" -f "$df" --push "$ctx"
  done
  ok "multi-arch build+push done (${#BUILD_TABLE[@]})"
  exit 0
fi

if (( DO_BUILD )); then
  hdr "build (host arch)"
  for e in "${BUILD_TABLE[@]}"; do
    IFS='|' read -r short df ctx <<<"$e"; img="$(img_of "$short")"
    echo "  → build $img"
    docker build -t "$img" -f "$df" "$ctx"
  done
  ok "build done"
fi

if (( DO_PUSH )); then
  hdr "push → Docker Hub"
  grep -q "Username:" <<<"$(docker info 2>/dev/null)" || warn "docker login not confirmed — if push fails, run 'docker login' first."
  for e in "${BUILD_TABLE[@]}"; do
    IFS='|' read -r short _ _ <<<"$e"; img="$(img_of "$short")"
    echo "  → $img"
    docker push "$img" || { err "push failed: $img — check 'docker login' + ${NS} push permission"; exit 1; }
  done
  ok "push done"
fi
