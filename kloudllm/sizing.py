"""Memory estimate of one model server.

    per card = weights / tp + activation + KV(max_len) / kv_shards
    KV       = (bytes/token x max_len + sliding bytes/sequence) x sessions x 1.10

vllm-omni models (image, speech) have no KV: weights plus activation.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from kloudllm.catalog import MAX_GPU_UTIL, MIN_GPU_UTIL, ModelSpec
from kloudllm.kv_model import ADMISSION_MARGIN, kv_bytes_per_token, sliding_bytes_per_sequence
from kloudllm.types import GB, Dtype

#: Runtime headroom for a generate runner: activation, CUDA-graph capture,
#: hybrid conv state
ACTIVATION_BYTES = 10 * GB

#: Pooling runners capture no decode graphs and keep no per-sequence state
POOLING_ACTIVATION_BYTES = 2 * GB

#: Activation ceiling as a fraction of the card
ACTIVATION_MAX_FRACTION: float = 0.12


def kv_dtype(spec: ModelSpec, args: Optional[Sequence[str]] = None) -> Dtype:
    """KV dtype from ``--kv-cache-dtype`` in the launch args (``spec.args`` when not given),
    the last one winning as in vLLM; vLLM's default (model dtype) is BF16."""
    args = list(spec.args if args is None else args)
    dtype = Dtype.BF16
    for i, a in enumerate(args):
        value = a.partition("=")[2] if a.startswith("--kv-cache-dtype=") else (
            args[i + 1] if a == "--kv-cache-dtype" and i + 1 < len(args) else None)
        if value is not None:
            dtype = Dtype.FP8 if value.startswith("fp8") else Dtype.BF16
    return dtype


def kv_bytes(spec: ModelSpec, max_len: int, sessions: int,
             args: Optional[Sequence[str]] = None) -> int:
    """KV bytes for ``max_len`` across ``sessions``; zero for pooling and omni runners."""
    if spec.is_pooling or spec.is_omni:
        return 0
    if spec.metadata is None:
        raise ValueError(f"{spec.id}: no metadata — bind() must run first")
    dtype = kv_dtype(spec, args)
    per_token = kv_bytes_per_token(spec.metadata, dtype)
    per_seq = sliding_bytes_per_sequence(spec.metadata, dtype)
    return int((per_token * max_len + per_seq) * max(1, sessions) * ADMISSION_MARGIN)


def activation_bytes(spec: ModelSpec, card_bytes: Optional[int] = None) -> int:
    """Runtime headroom by runner, capped by card size; a declared ``activation`` as is."""
    if spec.activation_override is not None:
        return spec.activation_override
    base = POOLING_ACTIVATION_BYTES if spec.is_pooling else ACTIVATION_BYTES
    if card_bytes and card_bytes > 0:
        return min(base, max(1 * GB, int(card_bytes * ACTIVATION_MAX_FRACTION)))
    return base


def kv_shards(spec: ModelSpec, tp: int) -> int:
    """Ways the KV cache divides under TP: ``min(tp, kv_heads)``; 1 for MLA."""
    tp = max(1, tp)
    if spec.metadata is not None and spec.metadata.kv_latent_dim:
        return 1
    heads = spec.metadata.n_kv_heads if spec.metadata and spec.metadata.n_kv_heads else tp
    return max(1, min(tp, heads))


def per_card_need(spec: ModelSpec, *, max_len: int, sessions: int, tp: int,
                  card_bytes: Optional[int] = None, args: Optional[Sequence[str]] = None) -> int:
    """Bytes one card holds for this server (``args``: its launch args, for the KV dtype)."""
    tp = max(1, tp)
    return (
        spec.weight_bytes // tp
        + activation_bytes(spec, card_bytes)
        + kv_bytes(spec, max_len, sessions, args) // kv_shards(spec, tp)
    )


def gpu_util_for(need: int, card_total: int) -> float:
    """--gpu-memory-utilization holding ``need`` on a card of ``card_total``, rounded up."""
    if card_total <= 0:
        return MIN_GPU_UTIL
    stepped = math.ceil(need / card_total * 100) / 100
    return min(MAX_GPU_UTIL, max(MIN_GPU_UTIL, stepped))
