"""Models from the generated LiteLLM config, one per name."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import yaml

log = logging.getLogger("portal.catalog")

#: Kind → (label, route)
KINDS: dict[str, tuple[str, str]] = {
    "chat": ("채팅", "/v1/chat/completions"),
    "embedding": ("임베딩", "/v1/embeddings"),
    "rerank": ("리랭크", "/v1/rerank"),
    "stt": ("음성 인식", "/v1/audio/transcriptions"),
    "tts": ("음성 합성", "/v1/audio/speech"),
    "image": ("이미지 생성", "/v1/images/generations"),
    "image-edit": ("이미지 편집", "/v1/images/edits"),
    "audio": ("오디오 생성", "/v1/chat/completions"),
}
_MODE_KIND = {
    "embedding": "embedding",
    "rerank": "rerank",
    "audio_transcription": "stt",
    "audio_speech": "tts",
    "image_generation": "image",
}


@dataclass
class Model:
    name: str
    local: bool
    kind: str
    route: str
    provider: str
    context: int | None = None
    tools: bool = False
    vision: bool = False
    reasoning: list[str] = field(default_factory=list)
    price_in: float = 0.0  # USD per 1M input tokens
    price_out: float = 0.0  # USD per 1M output tokens
    price_request: float = 0.0  # USD per request
    price_char: float = 0.0  # USD per 1M input characters (speech)
    twin: str | None = None  # OpenRouter twin
    twin_of: str | None = None  # local original
    cap: int | None = None  # per-server in-flight limit
    engine: str | None = None
    kv_cache: str | None = None
    hf_repo: str | None = None
    servers: list[str] = field(default_factory=list)  # base URLs; never rendered

    @property
    def kind_label(self) -> str:
        return KINDS[self.kind][0]

    @property
    def free(self) -> bool:
        return self.local or not (self.price_in or self.price_out or self.price_request
                                  or self.price_char)

    @property
    def gated(self) -> bool:
        """Local chat model under the concurrency gate."""
        return self.local and self.kind == "chat"

    def public(self) -> dict:
        """Public view without servers."""
        return {
            "name": self.name, "local": self.local, "kind": self.kind,
            "kind_label": self.kind_label, "route": self.route, "provider": self.provider,
            "context": self.context, "tools": self.tools, "vision": self.vision,
            "reasoning": self.reasoning, "price_in": self.price_in, "price_out": self.price_out,
            "price_request": self.price_request, "price_char": self.price_char,
            "free": self.free, "twin": self.twin,
            "twin_of": self.twin_of, "replicas": len(self.servers) if self.local else None,
            "engine": self.engine, "kv_cache": self.kv_cache, "hf_repo": self.hf_repo,
        }


def _base(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _kind(info: dict, local: bool) -> str:
    kind = _MODE_KIND.get(info.get("mode") or "", "chat")
    if kind == "image" and info.get("kloudllm_edits_images"):
        return "image-edit"
    if not local and kind == "tts" and not info.get("kloudllm_speech_endpoint"):
        return "audio"
    return kind


def _route(kind: str, local: bool, images_api: bool = False) -> str:
    if not local and kind == "image" and images_api:
        return KINDS["image"][1]
    if not local and kind in ("image", "image-edit", "audio"):
        return "/v1/chat/completions"
    return KINDS[kind][1]


def _per_million(value) -> float:
    try:
        return round(float(value or 0) * 1_000_000, 4)
    except (TypeError, ValueError):
        return 0.0


def _hf_repos(path: Path | None) -> dict[str, str]:
    if not path or not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return {m["id"]: m["hf_repo"] for m in data.get("models") or [] if m.get("id") and m.get("hf_repo")}


def cap_overrides(env: str | None = None) -> dict[str, int]:
    """CONCURRENCY_GATE_CAPS overrides (0 = no gate)."""
    env = os.environ.get("CONCURRENCY_GATE_CAPS") if env is None else env
    if not env:
        return {}
    try:
        return {str(k): int(v) for k, v in json.loads(env).items()}
    except (ValueError, TypeError, AttributeError):
        log.warning("bad CONCURRENCY_GATE_CAPS, using the declared caps")
        return {}


def parse(config: dict, hf_repos: dict[str, str] | None = None,
          caps: dict[str, int] | None = None) -> list[Model]:
    """Models in config order, one per name."""
    hf_repos = hf_repos or {}
    caps = caps or {}
    models: dict[str, Model] = {}
    for entry in config.get("model_list") or []:
        name = entry.get("model_name")
        params = entry.get("litellm_params") or {}
        info = entry.get("model_info") or {}
        if not name:
            continue
        local = name.startswith("local/")
        model = models.get(name)
        if model is None:
            kind = _kind(info, local)
            efforts = info.get("kloudllm_reasoning_efforts") or []
            model = Model(
                name=name, local=local, kind=kind, route=_route(kind, local, bool(info.get("kloudllm_images_api"))),
                provider="KloudLLM" if local else name.split("/", 1)[0],
                context=info.get("max_input_tokens"),
                tools=bool(info.get("supports_function_calling")),
                vision=bool(info.get("supports_vision")),
                reasoning=[str(e) for e in efforts],
                price_in=_per_million(info.get("input_cost_per_token")),
                price_out=_per_million(info.get("output_cost_per_token")),
                price_request=float(info.get("output_cost_per_request")
                                    or info.get("output_cost_per_image") or 0),
                price_char=_per_million(info.get("input_cost_per_character")),
                twin=info.get("kloudllm_openrouter_twin"),
                cap=caps.get(name, info.get("kloudllm_max_inflight")),
                engine=info.get("kloudllm_engine"),
                kv_cache=info.get("kloudllm_kv_cache"),
                hf_repo=hf_repos.get(name.removeprefix("local/")) if local else None,
            )
            models[name] = model
        if local and params.get("api_base"):
            base = _base(params["api_base"])
            if base not in model.servers:
                model.servers.append(base)
    for model in models.values():
        if model.twin and model.twin in models:
            models[model.twin].twin_of = model.name
    return list(models.values())


class Catalog:
    """Parsed config, reloaded on file change."""

    def __init__(self, config_path: str | os.PathLike, catalog_path: str | os.PathLike | None = None):
        self.config_path = Path(config_path)
        self.catalog_path = Path(catalog_path) if catalog_path else None
        self._stamp: tuple | None = None
        self._models: list[Model] = []

    def _mtimes(self) -> tuple:
        def mtime(p: Path | None) -> float | None:
            try:
                return p.stat().st_mtime if p else None
            except OSError:
                return None
        return (mtime(self.config_path), mtime(self.catalog_path))

    def models(self) -> list[Model]:
        stamp = self._mtimes()
        if stamp != self._stamp:
            try:
                config = yaml.safe_load(self.config_path.read_text()) or {}
            except (OSError, yaml.YAMLError) as e:
                # stamp kept: retried next call
                log.warning("cannot read %s: %s", self.config_path, e)
                return self._models
            self._models = parse(config, _hf_repos(self.catalog_path), cap_overrides())
            self._stamp = stamp
        return self._models

    def get(self, name: str) -> Model | None:
        return next((m for m in self.models() if m.name == name), None)
