"""Shared data types: dtypes, checkpoint metadata and probed node capacity."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

GB: int = 1024 ** 3


class Dtype(str, Enum):
    """Weight and KV dtype."""

    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    NVFP4 = "nvfp4"

    @property
    def bytes_per_elem(self) -> float:
        return {"bf16": 2, "fp16": 2, "fp8": 1, "nvfp4": 0.5}[self.value]


@dataclass(frozen=True)
class ModelMetadata:
    """Architecture facts from the checkpoint's config.json."""

    model_id: str
    #: Full-attention (KV-bearing) layers
    n_layers: int
    #: KV heads (GQA)
    n_kv_heads: int
    head_dim: int
    weight_dtype: Dtype
    weight_bytes: int
    #: MLA latent width per layer
    kv_latent_dim: Optional[int] = None
    #: Native context (max_position_embeddings)
    native_ctx: int = 0
    #: Sliding-window layers, KV capped at ``sliding_window`` tokens
    sliding_layers: int = 0
    sliding_window: int = 0


#: Discrete-card headroom: clamped fraction of the card
RESERVE_FRACTION: float = 0.08
RESERVE_MIN_BYTES: int = 1 * GB
RESERVE_MAX_BYTES: int = 8 * GB


def default_reserve_bytes(total_vram_bytes: int) -> int:
    """Headroom for a card of this size."""
    if total_vram_bytes <= 0:
        return 0
    scaled = int(total_vram_bytes * RESERVE_FRACTION)
    return max(RESERVE_MIN_BYTES, min(RESERVE_MAX_BYTES, scaled))


@dataclass(frozen=True)
class NodeSpec:
    """Capacity of a probed GPU node."""

    node_id: str
    #: SSH target
    hostname: str
    #: "gb10", "pro5000", ...
    gpu_class: str
    #: Memory of one card
    total_vram_bytes: int
    #: Usable memory on a unified-memory node
    usable_vram_bytes: Optional[int] = None
    gpu_count: int = 1
    #: Foreign GPU memory per card
    foreign_vram_by_card: tuple[int, ...] = ()
    #: "amd64" | "arm64" | "" on probe failure
    arch: str = ""
    #: Checkpoint directories under models_root; None when not probed
    checkpoints: Optional[frozenset[str]] = None

    @property
    def effective_reserve_bytes(self) -> int:
        return default_reserve_bytes(self.total_vram_bytes)
