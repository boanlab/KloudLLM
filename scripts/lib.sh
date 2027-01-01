#!/usr/bin/env bash

[[ -n "${__KLOUDLLM_LIB_SH:-}" ]] && return 0
__KLOUDLLM_LIB_SH=1

__R='\033[0;31m'; __G='\033[0;32m'; __Y='\033[1;33m'
__B='\033[1;34m'; __N='\033[0m'

hdr()  { echo; echo -e "${__B}━━━ $* ━━━${__N}"; }
# Log helpers on stderr (generators emit YAML on stdout)
ok()   { echo -e "${__G}✓${__N} $*" >&2; }
info() { echo -e "${__G}[INFO]${__N} $*" >&2; }
warn() { echo -e "${__Y}[WARN]${__N} $*" >&2; }
err()  { echo -e "${__R}✗${__N} $*" >&2; }

detect_os() {
  case "$(uname -s)" in Linux) echo linux ;; *) echo unsupported ;; esac
}

detect_arch() {
  case "$(uname -m)" in
    x86_64|amd64)  echo amd64 ;;
    aarch64|arm64) echo arm64 ;;
    *)             echo unsupported ;;
  esac
}

require_supported_platform() {
  if [[ "$(detect_os)" == unsupported || "$(detect_arch)" == unsupported ]]; then
    err "Unsupported: $(uname -s) $(uname -m) (only Linux amd64/arm64 supported)"
    exit 1
  fi
}

__PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
__DEFAULT_ENV_FILE="${__PROJECT_DIR}/.env"

env_get() {
  local file="${ENV_FILE:-$__DEFAULT_ENV_FILE}"
  [[ -f "$file" ]] || return 0
  grep -E "^$1=" "$file" | head -1 | cut -d= -f2- || true
}

env_set() {
  local key="$1" val="$2" file="${ENV_FILE:-$__DEFAULT_ENV_FILE}"
  [[ -f "$file" ]] || { echo "[env_set] error: ${file} not found" >&2; return 1; }
  if grep -qE "^${key}=" "$file"; then sed -i "s|^${key}=.*|${key}=${val}|" "$file"
  else
    [[ -s "$file" && -n "$(tail -c 1 "$file")" ]] && printf '\n' >> "$file"
    printf '%s=%s\n' "$key" "$val" >> "$file"
  fi
}

# Writability check before a tmp+mv regeneration
assert_regen_writable() {
  local f="$1" d owner me; d="$(dirname "$f")"; me="$(id -un)"
  if [[ -e "$f" && ! -r "$f" ]]; then
    owner="$(stat -c '%U:%G' "$f" 2>/dev/null || echo '?')"
    err "$f not readable (owner: $owner, current user: $me)."
    err "  Running the script with sudo makes it root-owned → fix: sudo chown $(id -u):$(id -g) \"$f\"   (then run without sudo)"
    return 1
  fi
  if [[ ! -w "$d" ]]; then
    owner="$(stat -c '%U:%G' "$d" 2>/dev/null || echo '?')"
    err "Directory $d not writable (owner: $owner, current user: $me) → cannot update $f."
    err "  Fix: sudo chown $(id -u):$(id -g) \"$d\""
    return 1
  fi
  return 0
}

has_nvidia_gpu() { command -v nvidia-smi &>/dev/null && nvidia-smi -L &>/dev/null; }

# ~/.local/bin on PATH (absent under non-interactive ssh)
case ":${PATH}:" in
  *":${HOME}/.local/bin:"*) ;;
  *) [[ -d "${HOME}/.local/bin" ]] && PATH="${HOME}/.local/bin:${PATH}" && export PATH ;;
esac

has_gb10() {
  has_nvidia_gpu || return 1
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | grep -q 'GB10'
}

get_gpu_name() {
  has_nvidia_gpu || { echo ""; return; }
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1
}

detect_gpu_class() {
  has_nvidia_gpu || { echo none; return; }
  has_gb10 && { echo gb10; return; }
  case "$(get_gpu_name)" in
    *"RTX PRO 6000 Blackwell"*|*"RTX 6000 Pro Blackwell"*|*"RTX 6000 PRO Blackwell"*) echo pro6000 ;;
    *"RTX PRO 5000 Blackwell"*|*"RTX 5000 Pro Blackwell"*|*"RTX 5000 PRO Blackwell"*) echo pro5000 ;;
    *"RTX 5090"*) echo rtx5090 ;;
    *)            echo unsupported ;;
  esac
}

gpu_is_supported() {
  case "$(detect_gpu_class)" in
    gb10|pro6000|pro5000|rtx5090) return 0 ;;
    *) return 1 ;;
  esac
}

# Reserved GPU device ids of a container, or "all"
reserved_cards() {
  docker inspect "$1" --format '{{range .HostConfig.DeviceRequests}}{{if lt .Count 0}}all{{else}}{{join .DeviceIDs ","}}{{end}}{{end}}' 2>/dev/null || true
}

get_free_disk_gb() {
  df -BG "${1:-.}" 2>/dev/null | awk 'NR==2 {gsub("G",""); print $4; exit}'
}

# OpenRouter commercial models per provider, picker order
OPENAI_MODELS=(gpt-6-astra gpt-6.1-sol gpt-6.1-terra gpt-6-luna gpt-5.4-nano gpt-5.3-codex gpt-oss-120b gpt-oss-20b)
ANTHROPIC_MODELS=(claude-fable-5.2 claude-opus-5.5 claude-sonnet-5.5 claude-haiku-5.5)
GOOGLE_MODELS=(gemini-4-argon gemini-4-carbon gemini-4-hydrogen gemini-3.8-flash gemini-3.5-flash-lite gemma-4-31b-it gemma-4-26b-a4b-it gemma-3-27b-it gemma-3-12b-it
              gemma-3-4b-it)
XAI_MODELS=(grok-4.7)
PERPLEXITY_MODELS=(sonar sonar-pro)
MISTRALAI_MODELS=(mistral-large-4-0 mistral-medium-3-5 mistral-small-2603 ministral-14b-2512
                  ministral-8b-2512 ministral-3b-2512 codestral-2508 devstral-2512 mistral-nemo
                  voxtral-small-24b-2507)
META_LLAMA_MODELS=(llama-4-maverick llama-4-scout llama-3.3-70b-instruct llama-3.1-8b-instruct
                   llama-3.2-3b-instruct)
NVIDIA_MODELS=(nemotron-3-ultra-550b-a55b nemotron-3.5-super-vl nemotron-3.5-lightning)
DEEPSEEK_MODELS=(deepseek-v4-pro-0813 deepseek-v4.1-flash deepseek-v4.1-flash-1214)
ZAI_MODELS=(glm-5.3 glm-5.3-flash)
MOONSHOTAI_MODELS=(kimi-k3.1-pro kimi-k3 kimi-k3.2-flash)
QWEN_MODELS=(qwen4-max qwen3.8-max-0902 qwen3.7-plus qwen4-35b-a3b qwen3-coder qwen3-coder-next
             qwen3.6-35b-a3b qwen3.5-397b-a17b qwen3.5-9b qwen3.5-35b-a3b qwen3-14b
             qwen3-vl-235b-a22b-instruct)
BYTEDANCE_SEED_MODELS=(seed-2-1-turbo seed-2.0-lite)
TENCENT_MODELS=(hy4-preview)
XIAOMI_MODELS=(mimo-v2.6-flash)
MINIMAX_MODELS=(minimax-m3)
MICROSOFT_MODELS=(phi-4)
# "<OpenRouter provider>:<*_MODELS prefix>"
OR_PROVIDERS=(openai:OPENAI anthropic:ANTHROPIC google:GOOGLE x-ai:XAI
              perplexity:PERPLEXITY nvidia:NVIDIA deepseek:DEEPSEEK z-ai:ZAI
              moonshotai:MOONSHOTAI qwen:QWEN bytedance-seed:BYTEDANCE_SEED
              meta-llama:META_LLAMA mistralai:MISTRALAI microsoft:MICROSOFT
              tencent:TENCENT xiaomi:XIAOMI minimax:MINIMAX)
# Default OR_PROVIDER_ALLOW
OR_PROVIDER_ALLOW_DEFAULT="qwen,deepseek,anthropic,google,moonshotai,nvidia,openai,perplexity,x-ai,z-ai,bytedance-seed,meta-llama,mistralai,microsoft"

# OpenRouter image models, cheapest first
OR_IMAGE_MODELS=(
  bytedance-seed/seedream-5-0-flash
  qwen/qwen-image-2.1-turbo
  bytedance-seed/seedream-5-5
  x-ai/grok-imagine-image-2.0
  qwen/qwen-image-3-pro
  google/gemini-nano-banana-2.1
  openai/gpt-5.4-image-2
  google/gemini-3-pro-image
)
# Images-API-only models (/v1/images/generations); the rest are chat-shaped
OR_IMAGES_API_MODELS=(qwen/qwen-image-2.1-turbo qwen/qwen-image-3-pro)
# Per-image price, USD (Images API route bills per image only; highest size tier)
declare -A MODEL_IMAGE_PER_IMAGE=(
  [qwen/qwen-image-2.1-turbo]=0.0184
  [qwen/qwen-image-3-pro]=0.075
)
# Per image_output token price, USD
declare -A MODEL_IMAGE_OUT_COST=(
  [bytedance-seed/seedream-5-0-flash]=0.0000043114
  [qwen/qwen-image-2.1-turbo]=0.0000044072
  [bytedance-seed/seedream-5-5]=0.0000047904
  [x-ai/grok-imagine-image-2.0]=0.0000095808
  [qwen/qwen-image-3-pro]=0.0000095808
  [google/gemini-nano-banana-2.1]=0.00003
  [openai/gpt-5.4-image-2]=0.0000329196
  [google/gemini-3-pro-image]=0.00012
)
# OpenRouter audio models (chat/completions, streaming)
OR_AUDIO_MODELS=(
  openai/gpt-audio-mini
  openai/gpt-audio
  google/lyria-3-clip-preview
)
# Audio token prices, USD per 1M (text tokens included)
declare -A MODEL_AUDIO_OUT_PM=(
  [openai/gpt-audio-mini]=2.40
  [openai/gpt-audio]=64.00
  [google/lyria-3-clip-preview]=0.00
)
declare -A MODEL_AUDIO_IN_PM=(
  [openai/gpt-audio-mini]=0.60
  [openai/gpt-audio]=32.00
  [google/lyria-3-clip-preview]=0.00
)
# Per-clip price, USD (from the catalogue description)
declare -A MODEL_AUDIO_PER_CALL=(
  [google/lyria-3-clip-preview]=0.04
)

# OpenRouter speech models (/audio/speech)
OR_SPEECH_MODELS=(
  qwen/qwen-audio-3.1-tts-next
)
# Per input character price, USD
declare -A MODEL_SPEECH_PER_CHAR=(
  [qwen/qwen-audio-3.1-tts-next]=0.00000093
)
# OpenRouter rerank models (/rerank, vLLM shape)
OR_RERANK_MODELS=(
  qwen/qwen3-reranker-8b
)
# Rerank price, USD per 1M tokens
declare -A MODEL_RERANK_IN_PM=(
  [qwen/qwen3-reranker-8b]=0.2
)

# Image model input price, USD per 1M tokens
declare -A MODEL_IMAGE_IN_PM=(
  [bytedance-seed/seedream-5-0-flash]=0.00
  [qwen/qwen-image-2.1-turbo]=0.00
  [bytedance-seed/seedream-5-5]=0.00
  [x-ai/grok-imagine-image-2.0]=0.00
  [qwen/qwen-image-3-pro]=0.00
  [google/gemini-nano-banana-2.1]=1.50
  [openai/gpt-5.4-image-2]=0.00
  [google/gemini-3-pro-image]=2.00
)

# Default vLLM base image
VLLM_IMAGE_DEFAULT="vllm/vllm-openai:v0.36.0"

vllm_default_image() {
  case "$(detect_arch)" in
    arm64|amd64) echo "$VLLM_IMAGE_DEFAULT" ;;
    *)           echo "" ;;
  esac
}

# Registry digest of a local image
image_base_digest() {
  docker image inspect "$1" --format '{{if .RepoDigests}}{{index .RepoDigests 0}}{{end}}' 2>/dev/null
}

# Fallback prices, USD per 1M tokens (live prices override)
declare -A MODEL_PRICE_IN_PM=(
  [gpt-6-astra]=10  [gpt-6.1-sol]=2  [gpt-6.1-terra]=1
  [gpt-6-luna]=0.1  [gpt-5.4-nano]=0.2  [gpt-5.3-codex]=1.75
  [claude-fable-5.2]=8  [claude-opus-5.5]=4  [claude-sonnet-5.5]=2
  [claude-haiku-5.5]=0.1  [gemini-4-argon]=2  [gemini-4-carbon]=2
  [gemini-4-hydrogen]=1.5  [gemini-3.8-flash]=0.825  [gemini-3.5-flash-lite]=0.3  [gemma-4-31b-it]=0.079
  [grok-4.7]=2  [sonar]=1  [sonar-pro]=3
  [nemotron-3-ultra-550b-a55b]=0.3  [nemotron-3.5-super-vl]=0.15  [nemotron-3.5-lightning]=0.05
  [deepseek-v4-pro-0813]=0.111  [deepseek-v4.1-flash]=0.3  [glm-5.3]=0.0699
  [glm-5.3-flash]=0.075  [kimi-k3.1-pro]=0.2403  [qwen4-max]=1.425
  [qwen3.8-max-0902]=2  [qwen3-coder]=0.3  [seed-2-1-turbo]=0.5
  [seed-2.0-lite]=0.25  [hy4-preview]=0.834  [mimo-v2.6-flash]=0.14
  [minimax-m3]=0.3
  [gemma-4-26b-a4b-it]=0.06375
  [gemma-3-27b-it]=0.08
  [gemma-3-12b-it]=0.05
  [gemma-3-4b-it]=0.05
  [gpt-oss-120b]=0.09
  [gpt-oss-20b]=0.03
  [llama-3.3-70b-instruct]=0.71
  [llama-4-maverick]=0.35
  [llama-4-scout]=0.1
  [mistral-large-4-0]=0.7
  [mistral-medium-3-5]=1.5
  [mistral-small-2603]=0.15
  [ministral-14b-2512]=0.2
  [ministral-8b-2512]=0.15
  [ministral-3b-2512]=0.1
  [codestral-2508]=0.3
  [devstral-2512]=0.4
  [mistral-nemo]=0.029
  [qwen3.6-35b-a3b]=0.1
  [qwen3.5-9b]=0.085
  [qwen3.5-35b-a3b]=0.14
  [qwen3-vl-235b-a22b-instruct]=0.21
  [kimi-k3]=0.192
  [llama-3.1-8b-instruct]=0.02
  [llama-3.2-3b-instruct]=0.05
  [qwen4-35b-a3b]=0.06
  [qwen3.7-plus]=0.32
  [qwen3.5-397b-a17b]=0.5
  [qwen3-14b]=0.12
  [qwen3-coder-next]=0.12
  [deepseek-v4.1-flash-1214]=0.15
  [kimi-k3.2-flash]=0.3
  [voxtral-small-24b-2507]=0.1
  [phi-4]=0.07
)
declare -A MODEL_PRICE_OUT_PM=(
  [gpt-6-astra]=50  [gpt-6.1-sol]=10  [gpt-6.1-terra]=5
  [gpt-6-luna]=0.5  [gpt-5.4-nano]=1.25  [gpt-5.3-codex]=14
  [claude-fable-5.2]=40  [claude-opus-5.5]=20  [claude-sonnet-5.5]=10
  [claude-haiku-5.5]=0.5  [gemini-4-argon]=10  [gemini-4-carbon]=10
  [gemini-4-hydrogen]=7.5  [gemini-3.8-flash]=4.125  [gemini-3.5-flash-lite]=2.5  [gemma-4-31b-it]=0.132
  [grok-4.7]=6  [sonar]=1  [sonar-pro]=15
  [nemotron-3-ultra-550b-a55b]=1.2  [nemotron-3.5-super-vl]=0.47  [nemotron-3.5-lightning]=0.16
  [deepseek-v4-pro-0813]=4.44  [deepseek-v4.1-flash]=1.2  [glm-5.3]=1.4
  [glm-5.3-flash]=0.25  [kimi-k3.1-pro]=8.4023  [qwen4-max]=4.275
  [qwen3.8-max-0902]=6  [qwen3-coder]=1  [seed-2-1-turbo]=2.5
  [seed-2.0-lite]=2  [hy4-preview]=2.501  [mimo-v2.6-flash]=0.28
  [minimax-m3]=1.2
  [gemma-4-26b-a4b-it]=0.19125
  [gemma-3-27b-it]=0.35
  [gemma-3-12b-it]=0.15
  [gemma-3-4b-it]=0.1
  [gpt-oss-120b]=0.36
  [gpt-oss-20b]=0.13
  [llama-3.3-70b-instruct]=0.71
  [llama-4-maverick]=1.0
  [llama-4-scout]=0.3
  [mistral-large-4-0]=2.1
  [mistral-medium-3-5]=7.5
  [mistral-small-2603]=0.6
  [ministral-14b-2512]=0.2
  [ministral-8b-2512]=0.15
  [ministral-3b-2512]=0.1
  [codestral-2508]=0.9
  [devstral-2512]=2.0
  [mistral-nemo]=0.03
  [qwen3.6-35b-a3b]=0.9
  [qwen3.5-9b]=0.125
  [qwen3.5-35b-a3b]=1.0
  [qwen3-vl-235b-a22b-instruct]=1.9
  [kimi-k3]=16.0
  [llama-3.1-8b-instruct]=0.04
  [llama-3.2-3b-instruct]=0.33
  [qwen4-35b-a3b]=0.36
  [qwen3.7-plus]=1.28
  [qwen3.5-397b-a17b]=3.6
  [qwen3-14b]=0.24
  [qwen3-coder-next]=0.8
  [deepseek-v4.1-flash-1214]=0.6
  [kimi-k3.2-flash]=1.2
  [voxtral-small-24b-2507]=0.3
  [phi-4]=0.14
)

# Fallback prices of OpenRouter twins, USD per 1M tokens
declare -A OR_TWIN_PRICE_IN_PM=(
  [qwen/qwen3.8-27b]=0.06  [qwen/qwen3.8-flash]=0.15
)
declare -A OR_TWIN_PRICE_OUT_PM=(
  [qwen/qwen3.8-27b]=1.96  [qwen/qwen3.8-flash]=0.47
)

per_token_cost() { awk -v v="$1" 'BEGIN { printf "%.10f", v/1000000 }'; }

has_openrouter() { [[ -n "$(env_get OPENROUTER_API_KEY)" ]]; }

# OpenRouter catalogue cache, one fetch per run
__OR_CATALOGUE_CACHE=""

or_catalogue() {
  has_openrouter || return 1
  command -v jq &>/dev/null || return 1
  if [[ -z "$__OR_CATALOGUE_CACHE" || ! -s "$__OR_CATALOGUE_CACHE" ]]; then
    local key tmp; key="$(env_get OPENROUTER_API_KEY)"
    tmp="$(mktemp -t or-catalogue.XXXXXX)" || return 1
    if ! curl -sf --max-time 20 https://openrouter.ai/api/v1/models \
              -H @<(printf 'Authorization: Bearer %s\n' "$key") -o "$tmp" 2>/dev/null; then
      rm -f "$tmp"; return 1
    fi
    __OR_CATALOGUE_CACHE="$tmp"
  fi
  cat "$__OR_CATALOGUE_CACHE"
}

# Reasoning model_info (supports_reasoning keeps reasoning_effort past drop_params)
or_reasoning_info() {
  local slug="$1"
  or_catalogue 2>/dev/null \
    | jq -r --arg s "$slug" '
        first(.data[] | select(.id == $s))
        | select(.supported_parameters // [] | index("reasoning_effort"))
        | (.reasoning // {}) as $r
        | "      supports_reasoning: true",
          (($r.supported_efforts // []) | select(length > 0)
            | "      kloudllm_reasoning_efforts: [" + (map(tojson) | join(", ")) + "]"),
          ($r.default_effort // empty | "      kloudllm_reasoning_default: " + tojson),
          "      kloudllm_reasoning_mandatory: " + (($r.mandatory // false) | tostring)
      ' 2>/dev/null || true
}

# Capability model_info: context, vision, tools
or_capability_info() {
  local slug="$1"
  or_catalogue 2>/dev/null \
    | jq -r --arg s "$slug" '
        first(.data[] | select(.id == $s))
        | (if .context_length then "      max_input_tokens: \(.context_length)" else empty end),
          (if (.architecture.input_modalities // [] | index("image")) then "      supports_vision: true" else empty end),
          (if (.supported_parameters // [] | index("tools")) then empty else "      supports_function_calling: false" end)
      ' 2>/dev/null || true
}

# Context model_info only (twins)
or_context_info() {
  or_catalogue 2>/dev/null \
    | jq -r --arg s "$1" 'first(.data[] | select(.id == $s))
        | .context_length // empty | "      max_input_tokens: \(.)"' 2>/dev/null || true
}

# Live or fallback price, USD per 1M tokens: or_price <slug> in|out [fallback]
or_price() {
  local slug="$1" field="$2" fallback="${3:-}" key live
  if [[ "$field" == "in" ]]; then
    key="prompt";     fallback="${fallback:-${OR_TWIN_PRICE_IN_PM[$slug]:-0}}"
  else
    key="completion"; fallback="${fallback:-${OR_TWIN_PRICE_OUT_PM[$slug]:-0}}"
  fi
  live="$(or_catalogue 2>/dev/null \
          | jq -r --arg s "$slug" --arg k "$key" '
              .data[] | select(.id == $s) | (.pricing[$k] // empty | tonumber * 1000000)
            ' 2>/dev/null | head -1)"
  [[ -n "$live" && "$live" != "null" ]] && echo "$live" || echo "$fallback"
}

# Live prices into the fallback tables; current shell only (sets OR_PRICE_TOTAL/MOVED)
or_refresh_prices() {
  has_openrouter || return 0
  local live; live="$(or_catalogue 2>/dev/null)" || return 0
  [[ -n "$live" ]] || return 0

  local prov disp var m slug pair moved=0 total=0
  for prov in "${OR_PROVIDERS[@]}"; do
    disp="${prov%%:*}"; var="${prov##*:}_MODELS[@]"
    for m in "${!var}"; do
      slug="${disp}/${m}"
      pair="$(jq -r --arg s "$slug" '
                .data[] | select(.id == $s)
                | "\((.pricing.prompt // "0" | tonumber) * 1000000) \((.pricing.completion // "0" | tonumber) * 1000000)"
              ' <<<"$live" 2>/dev/null | head -1)"
      [[ -n "$pair" ]] || continue
      total=$((total+1))
      local lin="${pair%% *}" lout="${pair##* }"
      if ! awk -v a="$lin" -v b="${MODEL_PRICE_IN_PM[$m]:-0}" \
               -v c="$lout" -v d="${MODEL_PRICE_OUT_PM[$m]:-0}" \
              'BEGIN { exit !(a-b < 0.0005 && b-a < 0.0005 && c-d < 0.0005 && d-c < 0.0005) }'; then
        moved=$((moved+1))
      fi
      MODEL_PRICE_IN_PM[$m]="$lin"
      MODEL_PRICE_OUT_PM[$m]="$lout"
    done
  done
  OR_PRICE_TOTAL=$total; OR_PRICE_MOVED=$moved
}

# Free OpenRouter chat models, filtered
or_free_models() {
  local m
  while IFS= read -r m; do
    [[ -n "$m" ]] && ! or_model_excluded "$m" && echo "$m"
  done < <(or_free_models_all)
  return 0
}

# Free OpenRouter chat models, unfiltered
or_free_models_all() {
  has_openrouter || return 0
  command -v jq &>/dev/null || return 0
  or_catalogue 2>/dev/null \
    | jq -r '.data[]
        | select((.pricing.prompt // "0" | tonumber) == 0)
        | select((.pricing.completion // "0" | tonumber) == 0)
        | select(.architecture.output_modalities // [] | index("text"))
        | select(.id | endswith(":free"))
        | select(.id | test("guard|safety|safeguard|moderation") | not)
        | .id' 2>/dev/null | sort
}

# OR_PROVIDER_ALLOW check (shell, then .env)
or_provider_allowed() {  # $1=provider
  local spec="${OR_PROVIDER_ALLOW-$(env_get OR_PROVIDER_ALLOW)}" p
  spec="${spec//[[:space:]]/}"
  spec="${spec:-$OR_PROVIDER_ALLOW_DEFAULT}"
  [[ "$spec" == '*' ]] && return 0
  local IFS=','
  for p in $spec; do [[ "$p" == "$1" ]] && return 0; done
  return 1
}

# Provider filter plus OR_MODEL_EXCLUDE
__or_filter_excluded() {  # $1=provider/model slug, :free kept
  local slug="$1" spec="${OR_MODEL_EXCLUDE-$(env_get OR_MODEL_EXCLUDE)}" pat
  or_provider_allowed "${slug%%/*}" || return 0
  [[ -n "$spec" ]] || return 1
  local IFS=','
  for pat in $spec; do
    pat="${pat//[[:space:]]/}"
    [[ -n "$pat" ]] || continue
    [[ "$pat" == */ ]] && pat="${pat}*"
    # shellcheck disable=SC2053
    if [[ "$slug" == $pat || "${slug%:free}" == $pat ]]; then return 0; fi
  done
  return 1
}

# ── Run policy: OpenRouter endpoints a model may run on (docs/models.md) ──
OR_OPEN_WEIGHT_DEFAULT="openai/gpt-oss-*,google/gemma-*,meta-llama/*,nvidia/nemotron-*,deepseek/*,z-ai/*,moonshotai/*,qwen/qwen3-coder*,qwen/qwen3.5-*,qwen/qwen3.6-*,qwen/qwen3-vl-*,qwen/qwen4-35b-a3b,qwen/qwen3-14b,mistralai/mistral-nemo,mistralai/ministral-*,mistralai/mistral-small-*,mistralai/voxtral-*,microsoft/phi-4"

__or_setting() {  # $1=NAME: shell environment, then .env
  local n="$1"
  if [[ -n "${!n+set}" ]]; then echo "${!n}"; else env_get "$n"; fi
}

__or_policy_active() {
  [[ "$(__or_setting OR_OPEN_WEIGHT_POLICY)" == strict \
     || "$(__or_setting OR_ZDR_ONLY)" == 1 || -n "$(__or_setting OR_PROVIDER_PIN)" ]]
}

# Per-run scratch directory
__or_work() {
  if [[ -z "${KLOUDLLM_OR_WORK:-}" || ! -d "${KLOUDLLM_OR_WORK}" ]]; then
    KLOUDLLM_OR_WORK="$(mktemp -d -t kloudllm-or-work.XXXXXX)"; export KLOUDLLM_OR_WORK
    [[ -z "$(trap -p EXIT)" ]] && trap 'rm -rf "${KLOUDLLM_OR_WORK:-}"' EXIT
  fi
  echo "$KLOUDLLM_OR_WORK"
}

# Cached public OpenRouter GET; rc 1 when unreachable
__or_fetch() {  # $1=api path  $2=cache file
  [[ -s "$2" ]] && return 0
  [[ -e "$2.fail" ]] && return 1
  mkdir -p "$(dirname "$2")"
  if curl -sf --max-time 20 "https://openrouter.ai/api/v1/$1" -o "$2" 2>/dev/null && [[ -s "$2" ]]; then
    return 0
  fi
  rm -f "$2"; : > "$2.fail"; return 1
}

or_zdr_file() { local w; w="$(__or_work)"; __or_fetch endpoints/zdr "$w/zdr.json" && echo "$w/zdr.json"; }
or_endpoints_file() {  # $1=slug, :free dropped
  local w slug="${1%:free}"; w="$(__or_work)"
  __or_fetch "models/${slug}/endpoints" "$w/ep/${slug//\//__}.json" && echo "$w/ep/${slug//\//__}.json"
}

# OR_PROVIDER_PIN providers for a slug
__or_pin_for() {
  local slug="$1" spec pat val IFS=','
  spec="$(__or_setting OR_PROVIDER_PIN)"
  for pat in $spec; do
    pat="${pat#"${pat%%[![:space:]]*}"}"
    [[ "$pat" == *=* ]] || continue
    val="${pat#*=}"; pat="${pat%%=*}"; pat="${pat//[[:space:]]/}"
    # shellcheck disable=SC2053
    if [[ "$slug" == $pat || "${slug%:free}" == $pat ]]; then echo "${val%"${val##*[![:space:]]}"}"; return 0; fi
  done
  return 0
}

__or_is_open_weight() {
  local slug="${1%:free}" spec pat IFS=','
  [[ "$(__or_setting OR_OPEN_WEIGHT_POLICY)" == strict ]] || return 1
  spec="$(__or_setting OR_OPEN_WEIGHT)"; spec="${spec:-$OR_OPEN_WEIGHT_DEFAULT}"
  for pat in $spec; do
    pat="${pat//[[:space:]]/}"
    # shellcheck disable=SC2053
    [[ -n "$pat" && "$slug" == $pat ]] && return 0
  done
  return 1
}

# Run-policy decision JSON (or_policy.py), cached per run
or_decision() {  # $1=provider/model slug
  local slug="$1" w f ep zdr
  __or_policy_active || { echo '{"policy":"none","exclude":false,"provider":null}'; return 0; }
  w="$(__or_work)"; f="$w/dec/${slug//\//__}.json"
  if [[ ! -s "$f" ]]; then
    mkdir -p "$w/dec"
    local args=(decide --slug "$slug" --pin "$(__or_pin_for "$slug")")
    __or_is_open_weight "$slug" && args+=(--open-weight)
    [[ "$(__or_setting OR_ZDR_ONLY)" == 1 ]] && args+=(--zdr-only)
    local q; q="$(__or_setting OR_OPEN_WEIGHT_QUANTIZATIONS)"
    [[ -n "$q" ]] && args+=(--quantizations "$q")
    ep="$(or_endpoints_file "$slug" || true)"; zdr="$(or_zdr_file || true)"
    [[ -n "$ep" && -n "$zdr" ]] && args+=(--endpoints "$ep" --zdr "$zdr")
    python3 "${__PROJECT_DIR}/scripts/or_policy.py" "${args[@]}" > "$f.tmp" && mv "$f.tmp" "$f" \
      || { rm -f "$f.tmp"; echo '{"policy":"none","exclude":false,"provider":null}'; return 0; }
    jq -r '.warnings[]?' "$f" 2>/dev/null | while IFS= read -r line; do warn "$line"; done
    if [[ "$(jq -r .exclude "$f")" == true ]]; then
      echo "$slug ($(jq -r .reason "$f"))" >> "$w/excluded.txt"
    fi
  fi
  cat "$f"
}

or_policy_excluded() {
  [[ "$(or_decision "$1" | jq -r '.exclude // false' 2>/dev/null)" == true ]]
}

or_model_excluded() {  # $1=provider/model slug, :free kept
  __or_filter_excluded "$1" && return 0
  or_policy_excluded "$1"
}

# extra_body.provider line from the policy
or_provider_params() {  # $1=slug
  local p; p="$(or_decision "$1" | jq -c '.provider // empty' 2>/dev/null)"
  [[ -n "$p" ]] && echo "      extra_body: {\"provider\": ${p}}"
  return 0
}

# Route suffix; none for a pinned model
or_route_variant() {  # $1=slug  $2=default suffix
  if [[ -n "$(or_decision "$1" | jq -r '.pinned // empty' 2>/dev/null)" ]]; then return 0; fi
  echo -n "$2"
}

# Run-policy model_info
or_policy_info() {  # $1=slug
  or_decision "$1" | jq -r '
    select(.policy != "none")
    | "      kloudllm_run_policy: " + (.policy | tojson),
      (if .pinned then "      kloudllm_provider_pinned: " + (.pinned | tojson) else empty end),
      (if .quantization then "      kloudllm_quantization: " + (.quantization | tojson) else empty end),
      (if .zdr != null then "      kloudllm_zdr: " + (.zdr | tostring) else empty end)' 2>/dev/null || true
}

or_policy_excluded_list() {
  local m prov var
  has_openrouter || return 0
  __or_policy_active || return 0
  for prov in "${OR_PROVIDERS[@]}"; do
    var="${prov##*:}_MODELS[@]"
    for m in "${!var}"; do
      __or_filter_excluded "${prov%%:*}/$m" && continue
      or_policy_excluded "${prov%%:*}/$m" && echo "${prov%%:*}/$m"
    done
  done
  for m in "${OR_IMAGE_MODELS[@]}" "${OR_AUDIO_MODELS[@]}" "${OR_SPEECH_MODELS[@]}" "${OR_RERANK_MODELS[@]}"; do
    __or_filter_excluded "$m" && continue
    or_policy_excluded "$m" && echo "$m"
  done
  return 0
}

or_excluded_list() {
  local m prov var
  has_openrouter || return 0
  for prov in "${OR_PROVIDERS[@]}"; do
    var="${prov##*:}_MODELS[@]"
    for m in "${!var}"; do
      __or_filter_excluded "${prov%%:*}/$m" && echo "${prov%%:*}/$m"
    done
  done
  for m in "${OR_IMAGE_MODELS[@]}" "${OR_AUDIO_MODELS[@]}" "${OR_SPEECH_MODELS[@]}" "${OR_RERANK_MODELS[@]}"; do
    __or_filter_excluded "$m" && echo "$m"
  done
  while IFS= read -r m; do
    [[ -n "$m" ]] && __or_filter_excluded "$m" && echo "$m"
  done < <(or_free_models_all)
  return 0
}

# Fallback vs live price check; rc 1 on any mismatch
or_price_drift() {
  has_openrouter || { echo "no OPENROUTER_API_KEY — nothing to check" >&2; return 0; }
  command -v jq &>/dev/null || { echo "jq is required" >&2; return 0; }
  local key; key="$(env_get OPENROUTER_API_KEY)"
  local live; live="$(curl -sf --max-time 20 https://openrouter.ai/api/v1/models \
                       -H @<(printf 'Authorization: Bearer %s\n' "$key") 2>/dev/null)" || {
    echo "could not reach the OpenRouter catalogue" >&2; return 0; }

  local drift=0 slug m prov declared_in declared_out actual
  for prov in "${OR_PROVIDERS[@]}"; do
    local disp="${prov%%:*}" var="${prov##*:}_MODELS[@]"
    for m in "${!var}"; do
      slug="${disp}/${m}"
      declared_in="${MODEL_PRICE_IN_PM[$m]:-}"
      declared_out="${MODEL_PRICE_OUT_PM[$m]:-}"
      actual="$(jq -r --arg s "$slug" '
        .data[] | select(.id == $s)
        | "\((.pricing.prompt // "0" | tonumber) * 1000000)\t\((.pricing.completion // "0" | tonumber) * 1000000)"
      ' <<<"$live" 2>/dev/null | head -1)"
      if [[ -z "$actual" ]]; then
        echo "GONE      ${slug} — declared but not in the catalogue; it will 404 on first call"
        drift=1; continue
      fi
      local ain="${actual%%$'\t'*}" aout="${actual##*$'\t'}"
      if ! awk -v a="$ain" -v b="$declared_in" -v c="$aout" -v e="$declared_out" \
              'BEGIN { exit !(a-b < 0.0005 && b-a < 0.0005 && c-e < 0.0005 && e-c < 0.0005) }'; then
        printf 'DRIFT     %-40s declared %s/%s  actual %s/%s\n' \
               "$slug" "$declared_in" "$declared_out" "$ain" "$aout"
        drift=1
      fi
    done
  done
  for slug in "${!OR_TWIN_PRICE_IN_PM[@]}"; do
    actual="$(jq -r --arg s "$slug" '
      .data[] | select(.id == $s)
      | "\((.pricing.prompt // "0" | tonumber) * 1000000)\t\((.pricing.completion // "0" | tonumber) * 1000000)"
    ' <<<"$live" 2>/dev/null | head -1)"
    if [[ -z "$actual" ]]; then
      echo "GONE      ${slug} — a local model's OpenRouter twin is not in the catalogue"
      drift=1; continue
    fi
    local tin="${actual%%$'\t'*}" tout="${actual##*$'\t'}"
    if ! awk -v a="$tin" -v b="${OR_TWIN_PRICE_IN_PM[$slug]}" \
             -v c="$tout" -v e="${OR_TWIN_PRICE_OUT_PM[$slug]}" \
            'BEGIN { exit !(a-b < 0.0005 && b-a < 0.0005 && c-e < 0.0005 && e-c < 0.0005) }'; then
      printf 'DRIFT     %-40s declared %s/%s  actual %s/%s\n' \
             "$slug" "${OR_TWIN_PRICE_IN_PM[$slug]}" "${OR_TWIN_PRICE_OUT_PM[$slug]}" "$tin" "$tout"
      drift=1
    fi
  done

  # Image-only models: separate listing
  local id declared actual_out actual_in images
  images="$(curl -sf --max-time 20 'https://openrouter.ai/api/v1/models?output_modalities=image' \
             -H @<(printf 'Authorization: Bearer %s\n' "$key") 2>/dev/null)" || images='{"data":[]}'
  for id in "${OR_IMAGE_MODELS[@]}"; do
    declared="${MODEL_IMAGE_OUT_COST[$id]:-}"
    actual_out="$(jq -r --arg s "$id" '.data[] | select(.id == $s) | .pricing.image_output // empty' \
                  <<<"$images" | head -1)"
    if [[ -z "$actual_out" ]]; then
      echo "GONE      ${id} — image model not in the catalogue"; drift=1
    elif ! awk -v a="$actual_out" -v b="$declared" 'BEGIN { d=a-b; if (d<0) d=-d; exit !(d < 1e-9) }'; then
      printf 'DRIFT     %-40s image_output declared %s  actual %s\n' "$id" "$declared" "$actual_out"
      drift=1
    fi
  done
  for id in "${OR_AUDIO_MODELS[@]}"; do
    if [[ -n "${MODEL_AUDIO_PER_CALL[$id]:-}" ]]; then
      declared="${MODEL_AUDIO_PER_CALL[$id]}"
      actual_out="$(jq -r --arg s "$id" '.data[] | select(.id == $s) | .description' <<<"$live" \
                    | grep -oE '\$[0-9]+\.?[0-9]* per clip' | head -1 | tr -d '$' | sed 's/ per clip//')"
      if [[ -z "$actual_out" ]]; then
        echo "UNCHECKED ${id} — per-clip price is not stated in the catalogue"
      elif ! awk -v a="$actual_out" -v b="$declared" 'BEGIN { d=a-b; if (d<0) d=-d; exit !(d < 1e-9) }'; then
        printf 'DRIFT     %-40s per clip declared %s  actual %s\n' "$id" "$declared" "$actual_out"
        drift=1
      fi
      continue
    fi
    declared="${MODEL_AUDIO_IN_PM[$id]:-}"
    actual_in="$(jq -r --arg s "$id" '.data[] | select(.id == $s) | ((.pricing.audio // "0" | tonumber) * 1000000)' <<<"$live" | head -1)"
    if ! awk -v a="$actual_in" -v b="$declared" 'BEGIN { d=a-b; if (d<0) d=-d; exit !(d < 0.0005) }'; then
      printf 'DRIFT     %-40s audio-in declared %s  actual %s\n' "$id" "$declared" "$actual_in"
      drift=1
    fi
    declared="${MODEL_AUDIO_OUT_PM[$id]:-}"
    actual_out="$(jq -r --arg s "$id" '.data[] | select(.id == $s) | ((.pricing.audio_output // "0" | tonumber) * 1000000)' <<<"$live" | head -1)"
    if ! awk -v a="$actual_out" -v b="$declared" 'BEGIN { d=a-b; if (d<0) d=-d; exit !(d < 0.0005) }'; then
      printf 'DRIFT     %-40s audio-out declared %s  actual %s\n' "$id" "$declared" "$actual_out"
      drift=1
    fi
  done

  (( drift )) && return 1 || { echo "every declared price matches the catalogue"; return 0; }
}

__vllm_normalize_url() {
  local u="$1"
  u="$(echo "$u" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//;s|/$||')"
  echo "$u"
}
__vllm_probe_url() {
  local probe; probe="$(__vllm_normalize_url "$1")"
  echo "${probe//host.docker.internal/localhost}"
}
# curl with NODE_API_KEY via stdin
__vllm_curl() {
  local key; key="${NODE_API_KEY:-$(env_get NODE_API_KEY)}"
  if [[ -n "$key" ]]; then
    printf 'Authorization: Bearer %s\n' "$key" | curl -H @- "$@"
  else
    curl "$@"
  fi
}
__vllm_node_models() {
  local raw="$1" url probe
  url="$(__vllm_normalize_url "$raw")"
  probe="${url//host.docker.internal/localhost}"
  __vllm_curl -sf --max-time 5 "${probe}/v1/models" 2>/dev/null | jq -r '.data[]?.id' 2>/dev/null || true
}
# "<URL>\t<served name>" per reachable URL
vllm_union_node_models() {
  local urls_csv="$1"
  [[ -n "$urls_csv" ]] || return 0
  local IFS=, u nu tmp
  declare -A __seen_url=()
  for u in $urls_csv; do
    nu="$(__vllm_normalize_url "$u")"
    [[ -n "$nu" ]] || continue
    [[ -n "${__seen_url[$nu]:-}" ]] && continue
    __seen_url[$nu]=1
    tmp="$(__vllm_node_models "$u")"
    if [[ -z "$tmp" ]]; then
      warn "vllm unreachable: $nu"
      continue
    fi
    while IFS= read -r m; do
      [[ -n "$m" ]] && printf '%s\t%s\n' "$nu" "$m"
    done <<<"$tmp"
  done
}

# URL state: 0 ready, 1 loading, 2 unreachable
__vllm_one_state() {
  local probe code
  probe="$(__vllm_probe_url "$1")"
  code="$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 3 --max-time 8 \
            "${probe}/health" 2>/dev/null || true)"
  case "$code" in
    200)      return 0 ;;
    "" | 000) return 2 ;;
    *)        return 1 ;;
  esac
}

# Self-reported max_model_len, 3 tries
vllm_discover_max_len() {
  local raw="$1" probe len
  probe="$(__vllm_normalize_url "$raw")"
  probe="${probe//host.docker.internal/localhost}"
  for _ in 1 2 3; do
    len="$(__vllm_curl -sf --max-time 5 "${probe}/v1/models" 2>/dev/null \
            | jq -r '.data[0].max_model_len // empty' 2>/dev/null)"
    if [[ -n "$len" && "$len" =~ ^[0-9]+$ ]]; then
      echo "$len"; return 0
    fi
    sleep 2
  done
  return 1
}

# Self-reported engine facts; empty when unknown
vllm_discover_engine() {  # "vLLM <version>" from /version
  local v; v="$(curl -sf --max-time 5 "$(__vllm_probe_url "$1")/version" 2>/dev/null \
                | jq -r '.version // empty' 2>/dev/null)"
  [[ "$v" =~ ^[0-9A-Za-z][0-9A-Za-z._+-]*$ ]] && echo "vLLM ${v#v}"
  return 0
}
vllm_discover_kv_cache() {  # cache_dtype of vllm:cache_config_info; `auto` = unsaid
  # Exact label (mamba_*cache_dtype on the same line)
  local v; v="$(curl -sf --max-time 5 "$(__vllm_probe_url "$1")/metrics" 2>/dev/null \
                | grep -m1 '^vllm:cache_config_info' \
                | grep -o '[{,]cache_dtype="[^"]*"' | head -1 | sed 's/^[{,]cache_dtype="\(.*\)"$/\1/')"
  [[ "$v" =~ ^[0-9A-Za-z_]+$ && "$v" != auto ]] && echo "$v"
  return 0
}

# /health wait: vllm_wait_until_ready <csv> <label> [timeout] [interval]; rc 3 on timeout
vllm_wait_until_ready() {
  local urls_csv="$1" label="$2" timeout="${3:-600}" interval="${4:-10}"
  [[ -n "$urls_csv" ]] || return 0
  local deadline; deadline=$(( $(date +%s) + timeout ))
  local IFS=, u nu state
  declare -A __seen=()
  for u in $urls_csv; do
    nu="$(__vllm_normalize_url "$u")"
    [[ -n "$nu" && -z "${__seen[$nu]:-}" ]] || continue
    __seen[$nu]=1
    while :; do
      state=0; __vllm_one_state "$u" || state=$?
      (( state == 0 )) && { echo "  [ready] ${label}: ${nu}" >&2; break; }
      if (( $(date +%s) >= deadline )); then
        echo "  [fail]  ${label}: ${nu} not ready within ${timeout}s" >&2
        return 3
      fi
      (( state == 2 )) && echo "  [wait]  ${label}: ${nu} not answering" >&2 \
                       || echo "  [load]  ${label}: ${nu} loading model…" >&2
      sleep "$interval"
    done
  done
  return 0
}

# kloudllm/models.yaml, loaded once
CATALOG_IDS=()
declare -gA CATALOG_API=() CATALOG_OR=() CATALOG_TIMEOUT=() CATALOG_MAX_INFLIGHT=() \
  CATALOG_PRESENCE=() CATALOG_TEMPERATURE=() CATALOG_EDITS=()
load_model_catalog() {
  (( ${#CATALOG_IDS[@]} )) && return 0
  local rows id api or tmo cap pres temp repo dir runner edits
  rows="$(cd "$__PROJECT_DIR" && python3 -m kloudllm catalog)" \
    || { err "kloudllm/models.yaml unreadable — python3 with PyYAML required"; return 1; }
  while IFS=$'\t' read -r id api or tmo cap pres temp repo dir runner edits; do
    [[ -n "$id" ]] || continue
    CATALOG_IDS+=("$id")
    CATALOG_API[$id]="$api"
    CATALOG_OR[$id]="${or/#-/}"
    CATALOG_TIMEOUT[$id]="${tmo/#-/}"
    CATALOG_MAX_INFLIGHT[$id]="$cap"
    CATALOG_PRESENCE[$id]="${pres/#-/}"
    CATALOG_TEMPERATURE[$id]="${temp/#-/}"
    CATALOG_EDITS[$id]="${edits/#-/}"
  done <<<"$rows"
}

# Local models from NODE_*/VLLM_/IMAGE_ENDPOINTS ("id=url" or a bare URL)
LOCAL_IDS=()
declare -gA LOCAL_URLS=() LOCAL_SERVED=() LOCAL_IMAGE=()
__local_add() {  # $1=id  $2=url  $3=served name
  local id="$1" url
  url="$(__vllm_normalize_url "$2")"
  [[ -n "$id" && -n "$url" ]] || return 0
  [[ -n "${LOCAL_URLS[$id]+set}" ]] || LOCAL_URLS[$id]=""
  LOCAL_SERVED["$id $url"]="${3:-local/$id}"
  [[ ",${LOCAL_URLS[$id]}," == *",${url},"* ]] && return 0
  LOCAL_URLS[$id]="${LOCAL_URLS[$id]:+${LOCAL_URLS[$id]},}${url}"
}
local_served_at() { echo "${LOCAL_SERVED["$1 $(__vllm_normalize_url "$2")"]:-local/$1}"; }
# Model id of a served name
__local_id() { local n="${1#local/}"; echo "${n##*/}"; }
resolve_local_models() {
  load_model_catalog || return 1
  LOCAL_IDS=(); LOCAL_URLS=(); LOCAL_SERVED=(); LOCAL_IMAGE=()
  local item id url served names extra=() IFS=, listed image
  # "i:" prefix: image endpoint
  listed="$(env_get NODE_ENDPOINTS),$(env_get VLLM_ENDPOINTS)"
  image="$(env_get NODE_IMAGE_ENDPOINTS),$(env_get IMAGE_ENDPOINTS)"
  for item in $image; do
    [[ -n "${item//[[:space:]]/}" ]] && listed+=",i:${item}"
  done
  for item in $listed; do
    item="${item//[[:space:]]/}"
    [[ -n "$item" ]] || continue
    image=""; [[ "$item" == i:* ]] && { image=1; item="${item#i:}"; }
    if [[ "$item" == *=* ]]; then
      id="${item%%=*}"; id="${id#local/}"; url="${item#*=}"
      served="$(IFS=$'\n'; for n in $(__vllm_node_models "$url"); do
                  [[ "$(__local_id "$n")" == "$id" || "$(__local_id "${n,,}")" == "${id,,}" ]] && { echo "$n"; break; }
                done)"
      __local_add "$id" "$url" "$served"
      extra+=("$id"); [[ -n "$image" ]] && LOCAL_IMAGE[$id]=1
    else
      names="$(__vllm_node_models "$item")"
      [[ -n "$names" ]] || { warn "model server unreachable, skipped: ${item} (name it as id=url to register it anyway)"; continue; }
      while IFS= read -r served; do
        [[ -n "$served" ]] || continue
        id="$(__local_id "$served")"
        __local_add "$id" "$item" "$served"
        extra+=("$id"); [[ -n "$image" ]] && LOCAL_IMAGE[$id]=1
      done <<<"$names"
    fi
  done
  for id in "${CATALOG_IDS[@]}"; do
    [[ -n "${LOCAL_URLS[$id]:-}" ]] && LOCAL_IDS+=("$id")
  done
  for id in "${extra[@]}"; do
    [[ -n "${CATALOG_API[$id]:-}" || " ${LOCAL_IDS[*]} " == *" ${id} "* ]] && continue
    LOCAL_IDS+=("$id")
  done
  return 0
}

# API kind of a local model
local_api() {
  local api="${CATALOG_API[$1]:-}"
  [[ -n "$api" ]] || { [[ -n "${LOCAL_IMAGE[$1]:-}" ]] && api=image || api=chat; }
  echo "$api"
}

# Registered chat models, CSV
litellm_chat_models_csv() {
  resolve_local_models >/dev/null || return 1
  local out=() m
  if has_openrouter; then
    local prov var
    for prov in "${OR_PROVIDERS[@]}"; do
      var="${prov##*:}_MODELS[@]"
      for m in "${!var}"; do
        or_model_excluded "${prov%%:*}/$m" || out+=("${prov%%:*}/$m")
      done
    done
  fi
  if has_openrouter; then
    while IFS= read -r m; do [[ -n "$m" ]] && out+=("$m"); done < <(or_free_models)
  fi
  for m in "${CATALOG_IDS[@]}"; do
    [[ "${CATALOG_API[$m]}" == chat ]] || continue
    [[ -n "${LOCAL_URLS[$m]:-}" ]] && out+=("local/$m")
    if has_openrouter && [[ -n "${CATALOG_OR[$m]}" ]]; then
      out+=("${CATALOG_OR[$m]}")
    fi
  done
  for m in "${LOCAL_IDS[@]}"; do
    [[ -z "${CATALOG_API[$m]:-}" ]] && out+=("local/$m")
  done
  local IFS=,
  echo "${out[*]:-}"
}

# Every registered model, CSV
litellm_models_csv() {
  local chat m out=()
  resolve_local_models >/dev/null || return 1
  chat="$(litellm_chat_models_csv)" || return 1
  [[ -n "$chat" ]] && out+=("$chat")
  for m in "${LOCAL_IDS[@]}"; do
    [[ -n "${CATALOG_API[$m]:-}" && "${CATALOG_API[$m]}" != chat ]] && out+=("local/$m")
  done
  if has_openrouter; then
    for m in "${OR_IMAGE_MODELS[@]}" "${OR_AUDIO_MODELS[@]}" "${OR_SPEECH_MODELS[@]}" "${OR_RERANK_MODELS[@]}"; do
      or_model_excluded "$m" || out+=("$m")
    done
  fi
  local IFS=,
  echo "${out[*]:-}"
}

LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY:-$(env_get LITELLM_MASTER_KEY)}"
# LITELLM_URL: shell, .env, then the gateway; host-side address
LITELLM_URL="${LITELLM_URL:-$(env_get LITELLM_URL)}"
__gateway_port="$(env_get GATEWAY_PORT)"
LITELLM_URL="${LITELLM_URL:-http://localhost:${__gateway_port:-8080}/litellm}"
LITELLM_URL="${LITELLM_URL//host.docker.internal/localhost}"
LITELLM_URL="${LITELLM_URL//\/\/litellm:/\/\/localhost:}"
DATA_DIR="${KLOUDLLM_LEDGER_DIR:-${__PROJECT_DIR}/data/ledger}"

__litellm_call() {
  local method="$1" endpoint="$2" payload="${3:-}"
  # Key and body via file descriptors, never argv
  local args=(-s -w "\n%{http_code}" -X "$method" "${LITELLM_URL}${endpoint}")
  [[ -n "$payload" ]] && args+=(-H "Content-Type: application/json" --data-binary @-)
  local resp
  # || true: reach the 000 check under set -e
  resp=$(curl "${args[@]}" -H @<(printf 'Authorization: Bearer %s\n' "$LITELLM_MASTER_KEY") <<<"$payload") || true
  local code; code=$(echo "$resp" | tail -1)
  local body; body=$(echo "$resp" | sed '$d')
  if [[ "$code" == 000 ]]; then
    echo "ERROR: cannot reach LiteLLM at ${LITELLM_URL} — is the stack up? (./scripts/setup.sh up;" \
         "GATEWAY_PORT or LITELLM_URL in .env)" >&2
    return 1
  fi
  if (( code < 200 || code >= 300 )); then
    echo "ERROR [HTTP $code]: $body" >&2; return 1
  fi
  echo "$body"
}

litellm_post() { __litellm_call POST "$1" "$2"; }
litellm_get()  { __litellm_call GET  "$1"; }

# Team id for an alias; rc 1 when LiteLLM does not answer
team_id_by_alias() {
  local list
  list=$(litellm_get "/team/list") || return 1
  jq -r --arg a "$1" 'first(.[] | select(.team_alias == $a) | .team_id) // empty' <<<"$list"
}

# ───────────────────────── multi-node dispatch ─────────────────────────

# SSH target is this host
is_local_host() {
  local target="${1#*@}"
  [[ -z "$target" ]] && return 1
  case "$target" in localhost|127.0.0.1|::1) return 0 ;; esac
  local self_short="${HOSTNAME%%.*}"
  [[ "$target" == "$HOSTNAME" || "$target" == "$self_short" ]] && return 0
  local local_ips ip
  local_ips="$(hostname -I 2>/dev/null || true)"
  for ip in $local_ips; do
    [[ "$target" == "$ip" ]] && return 0
  done
  local target_ip
  target_ip="$(getent hosts "$target" 2>/dev/null | awk '{print $1; exit}')"
  if [[ -n "$target_ip" ]]; then
    for ip in $local_ips; do
      [[ "$target_ip" == "$ip" ]] && return 0
    done
  fi
  return 1
}

# SSH to the nodes: key login only, new host keys accepted
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=10)

# Repo push to a node, minus runtime data, secrets, node-owned files
rsync_push() {
  local host="$1" dir="$2"
  # --delete guard: target absent, a KloudLLM checkout, or only node-owned files
  if ! ssh -n "${SSH_OPTS[@]}" "$host" \
      "d=$(printf '%q' "$dir"); [ ! -e \"\$d\" ] || [ -f \"\$d/scripts/node.sh\" ] \
       || [ -z \"\$(ls -A \"\$d\" | grep -vxE '\\.env(\\.tmp)?|compose\\.(node|check)\\.yml')\" ]"; then
    err "${host}:${dir} holds other files — not a KloudLLM checkout; set remote_dir to a dedicated directory"
    return 1
  fi
  echo "  → rsync to ${host}:${dir}/"
  rsync -az --delete \
    --exclude='.git/' \
    --exclude='.env' \
    --exclude='.env.bak*' \
    --exclude='data/' \
    --exclude='nodes.yaml' \
    --exclude='nodes.yaml.bak' \
    --exclude='compose.node.yml' \
    --exclude='compose.check.yml' \
    --exclude='services/litellm/config.yaml' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='.venv/' \
    --rsync-path="mkdir -p '${dir}' && rsync" \
    "${__PROJECT_DIR}/" "${host}:${dir}/"
}

# Orchestrator .env keys a GPU node gets, and keeps equal to the orchestrator's
NODE_ENV_KEY_RE='^(HF_TOKEN|KLOUDLLM_IMAGE_[A-Z0-9_]*|GPU_EXPORTER_PORT)='

# Those keys' non-empty lines in the orchestrator .env
node_env_lines() {
  grep -E "$NODE_ENV_KEY_RE" "${__PROJECT_DIR}/.env" 2>/dev/null | grep -v '^[^=]*=$' || true
}

# Node .env: seeded when absent, else orchestrator-owned keys rewritten when they differ;
# values via stdin, never argv; prints the changed key names
push_node_env() {
  local host="$1" dir="$2" root="$3" tmp rc=0 changed
  if ssh_run "$host" "$dir" "test -f .env" 2>/dev/null; then
    changed="$(node_env_lines | ssh "${SSH_OPTS[@]}" "$host" \
      "cd '${dir}' && umask 077 && re='${NODE_ENV_KEY_RE}' && new=\"\$(cat)\" \
        && old=\"\$(grep -E \"\$re\" .env | grep -v '^[^=]*=\$' | sort)\" \
        && cur=\"\$(printf '%s\\n' \"\$new\" | grep . | sort)\" \
        && if [ \"\$old\" != \"\$cur\" ]; then \
             { grep -Ev \"\$re\" .env || true; [ -z \"\$cur\" ] || printf '%s\\n' \"\$cur\"; } > .env.tmp && mv .env.tmp .env \
             && printf '%s\\n%s\\n' \"\$old\" \"\$cur\" | grep . | sort | uniq -u | cut -d= -f1 | sort -u | paste -sd, -; fi")" \
      || { warn "${host}: .env not updated"; return 0; }
    if [[ -n "$changed" ]]; then
      echo "  → ${host}: .env updated (${changed//,/, })"
      if [[ ",$changed," == *,GPU_EXPORTER_PORT,* ]]; then
        ssh_run "$host" "$dir" "./scripts/node.sh exporter up" >/dev/null \
          || warn "${host}: gpu-exporter not restarted — setup.sh nodes exporter up"
      fi
    fi
    return 0
  fi
  echo "  → ${host}: seeding .env (none present)"
  tmp="$(umask 077; mktemp)"
  node_env_lines > "$tmp"
  echo "VLLM_MODELS_ROOT=${root}" >> "$tmp"
  rsync -az --chmod=F600 --rsync-path="mkdir -p '${dir}' && rsync" "$tmp" "${host}:${dir}/.env" || rc=$?
  rm -f "$tmp"
  return "$rc"
}

# Command in the node's checkout; -n keeps the caller's stdin
ssh_run() {
  local host="$1" dir="$2"; shift 2
  ssh -n "${SSH_OPTS[@]}" -o ServerAliveInterval=30 "$host" \
    "set -e; cd '${dir}' && $*"
}
