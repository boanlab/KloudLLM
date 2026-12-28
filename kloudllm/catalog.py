"""models.yaml loader: what each model is and how a node serves it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import yaml

from kloudllm.types import ModelMetadata

#: vLLM runners; image and speech run on vllm-omni
RUNNERS = ("generate", "pooling", "transcription", "image", "speech")

#: Route LiteLLM registers the model under
APIS = ("chat", "embedding", "rerank", "transcription", "image", "speech")
_API_BY_RUNNER = {
    "generate": "chat", "pooling": "embedding", "transcription": "transcription",
    "image": "image", "speech": "speech",
}

#: Card classes (inventory._classify_gpu_name); "default" is the args_by_class fallback
GPU_CLASSES = ("gb10", "rtx5090", "pro5000", "pro6000")

#: In-flight cap per instance for a chat model that declares none
DEFAULT_MAX_INFLIGHT = 256

#: Concurrent full-length sessions the KV estimate assumes
DEFAULT_CONCURRENT_SESSIONS = 4

#: --gpu-memory-utilization bounds; 1.0 fails engine init
MAX_GPU_UTIL = 0.95
MIN_GPU_UTIL = 0.05

#: Health-check grace after a start, seconds
DEFAULT_START_PERIOD = 300

_SIZE = re.compile(r"^\s*([\d.]+)\s*([KMGT]i?B)?\s*$", re.I)
_UNITS = {
    "b": 1, "kb": 10**3, "mb": 10**6, "gb": 10**9, "tb": 10**12,
    "kib": 2**10, "mib": 2**20, "gib": 2**30, "tib": 2**40,
}
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def parse_size(value: Any) -> int:
    """Bytes from an integer or a "21.4GiB" string."""
    if isinstance(value, (int, float)):
        return int(value)
    m = _SIZE.match(str(value))
    if not m:
        raise ValueError(f"unparseable size: {value!r}")
    number, unit = m.group(1), (m.group(2) or "B").lower()
    if unit not in _UNITS:
        raise ValueError(f"unknown unit: {unit}")
    return int(float(number) * _UNITS[unit])


def check_gpu_util(where: str, value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{where}: gpu_util must be a number (a map by card class only in models.yaml)")
    util = float(value)
    if not MIN_GPU_UTIL <= util <= MAX_GPU_UTIL:
        raise ValueError(f"{where}: gpu_util must be within {MIN_GPU_UTIL}-{MAX_GPU_UTIL}, not {util}")
    return util


@dataclass(frozen=True)
class ModelSpec:
    """One catalogued model."""

    id: str
    hf_repo: str
    dir: str
    port: int
    runner: str = "generate"
    api: str = "chat"
    edits: bool = False
    #: Default --max-model-len; 0 takes the checkpoint's native context
    max_len: int = 0
    #: Default --gpu-memory-utilization; None is sized
    gpu_util: Optional[float] = None
    #: By card class ("default" for the rest), over ``gpu_util``
    gpu_util_by_class: dict[str, float] = field(default_factory=dict)
    tensor_parallel: int = 1
    concurrent_sessions: int = DEFAULT_CONCURRENT_SESSIONS
    weight_override: Optional[int] = None
    activation_override: Optional[int] = None
    gpu_classes: tuple[str, ...] = ()
    arches: tuple[str, ...] = ()
    start_period: int = DEFAULT_START_PERIOD
    args: tuple[str, ...] = ()
    args_by_class: dict[str, tuple[str, ...]] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    openrouter: str = ""
    timeout: int = 0
    max_inflight: int = DEFAULT_MAX_INFLIGHT
    presence_penalty: Optional[float] = None
    temperature: Optional[float] = None
    #: Filled by bind()
    metadata: Optional[ModelMetadata] = None

    @property
    def is_pooling(self) -> bool:
        return self.runner == "pooling"

    @property
    def is_omni(self) -> bool:
        """Served by vllm-omni and sized by weight and activation, with no KV cache."""
        return self.runner in ("image", "speech")

    @property
    def served_name(self) -> str:
        return f"local/{self.id}"

    @property
    def weight_bytes(self) -> int:
        if self.weight_override is not None:
            return self.weight_override
        return self.metadata.weight_bytes if self.metadata else 0

    def serves_class(self, gpu_class: str) -> bool:
        """Servable on ``gpu_class``; an unknown class is never excluded."""
        return not self.gpu_classes or gpu_class in ("", "unknown") or gpu_class in self.gpu_classes

    def runs_on(self, arch: str) -> bool:
        return not self.arches or not arch or arch in self.arches

    def util_for(self, gpu_class: str) -> Optional[float]:
        """Declared --gpu-memory-utilization on ``gpu_class``; None is sized."""
        by_class = self.gpu_util_by_class
        return by_class.get(gpu_class, by_class.get("default", self.gpu_util))

    def class_args(self, gpu_class: str) -> tuple[str, ...]:
        if not self.args_by_class:
            return ()
        return self.args_by_class.get(gpu_class, self.args_by_class.get("default", ()))

    def bind(self, metadata: ModelMetadata) -> "ModelSpec":
        """Copy with the checkpoint's facts bound; max_len defaults to the native context."""
        max_len = self.max_len or (0 if self.is_omni else metadata.native_ctx)
        return replace(self, metadata=metadata, max_len=max_len)


def _strings(where: str, value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list")
    return tuple(str(v) for v in value)


def _spec_from_entry(entry: dict) -> ModelSpec:
    model_id = str(entry.get("id") or "").strip()
    if not _ID.match(model_id):
        raise ValueError(f"models.yaml: {model_id!r} is not a valid id (lowercase, digits, . _ -)")
    if not entry.get("hf_repo"):
        raise ValueError(f"{model_id}: hf_repo is required")
    if not entry.get("port"):
        raise ValueError(f"{model_id}: port is required")
    runner = str(entry.get("runner") or "generate").strip().lower()
    if runner not in RUNNERS:
        raise ValueError(f"{model_id}: runner {runner!r} is not one of {', '.join(RUNNERS)}")
    api = str(entry.get("api") or _API_BY_RUNNER[runner]).strip().lower()
    if api not in APIS:
        raise ValueError(f"{model_id}: api {api!r} is not one of {', '.join(APIS)}")
    classes = _strings(f"{model_id}.gpu_classes", entry.get("gpu_classes"))
    unknown = [c for c in classes if c not in GPU_CLASSES]
    if unknown:
        raise ValueError(f"{model_id}: unknown gpu_classes {unknown} (known: {', '.join(GPU_CLASSES)})")
    by_class = {}
    for cls, flags in (entry.get("args_by_class") or {}).items():
        if cls != "default" and cls not in GPU_CLASSES:
            raise ValueError(f"{model_id}: args_by_class names an unknown class {cls!r}")
        by_class[str(cls)] = _strings(f"{model_id}.args_by_class.{cls}", flags)
    util, util_by_class = entry.get("gpu_util"), {}
    if isinstance(util, dict):
        for cls, value in util.items():
            if cls != "default" and cls not in GPU_CLASSES:
                raise ValueError(f"{model_id}: gpu_util names an unknown class {cls!r}")
            util_by_class[str(cls)] = check_gpu_util(f"{model_id}.gpu_util.{cls}", value)
        util = None
    max_inflight = int(entry.get("max_inflight") or DEFAULT_MAX_INFLIGHT)
    if max_inflight <= 0:
        raise ValueError(f"{model_id}: max_inflight must be above zero")
    penalty, temperature = entry.get("presence_penalty"), entry.get("temperature")
    return ModelSpec(
        id=model_id,
        hf_repo=str(entry["hf_repo"]),
        dir=str(entry.get("dir") or model_id),
        port=int(entry["port"]),
        runner=runner,
        api=api,
        edits=bool(entry.get("edits")),
        max_len=int(entry.get("max_len") or 0),
        gpu_util=check_gpu_util(model_id, util),
        gpu_util_by_class=util_by_class,
        tensor_parallel=max(1, int(entry.get("tensor_parallel") or 1)),
        concurrent_sessions=1 if runner in ("image", "speech") else int(
            entry.get("concurrent_sessions") or DEFAULT_CONCURRENT_SESSIONS),
        weight_override=parse_size(entry["weight"]) if entry.get("weight") else None,
        activation_override=parse_size(entry["activation"]) if entry.get("activation") else None,
        gpu_classes=classes,
        arches=_strings(f"{model_id}.arches", entry.get("arches")),
        start_period=int(entry.get("start_period") or DEFAULT_START_PERIOD),
        args=_strings(f"{model_id}.args", entry.get("args")),
        args_by_class=by_class,
        env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
        openrouter=str(entry.get("openrouter") or "").strip(),
        timeout=int(entry.get("timeout") or 0),
        max_inflight=max_inflight,
        presence_penalty=None if penalty is None else float(penalty),
        temperature=None if temperature is None else float(temperature),
    )


def load(path: Path | str) -> dict[str, ModelSpec]:
    """Every catalogued model by id, in file order.

    Raises:
        ValueError: a malformed entry, or an id listed twice.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out: dict[str, ModelSpec] = {}
    for entry in data.get("models") or []:
        spec = _spec_from_entry(entry)
        if spec.id in out:
            raise ValueError(f"models.yaml lists {spec.id} twice")
        out[spec.id] = spec
    return out
