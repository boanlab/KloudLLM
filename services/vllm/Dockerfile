# Layer over the upstream vLLM image; BASE_IMAGE (digest of the pulled image) passed by `scripts/node.sh install`
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# torch._dynamo lazy-imports pytest while tracing; engine init fails without it
RUN pip install --no-cache-dir pytest

# Audio decoders for /v1/audio/transcriptions (`vllm[audio]` without changing the base)
RUN pip install --no-cache-dir librosa soundfile
