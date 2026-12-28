"""Live state of local models and GPU nodes, scraped via metrics-shim (cached `ttl` s).

States: ``down`` no server up; ``saturated`` every up server at cap or queueing
(gated models only, the 429 case); ``busy`` waiting, 75 % of cap or KV 90 %;
``ok`` otherwise. ``partial``: some servers down. ``unknown`` when metrics-shim
gave no target list, so nothing can be said about any server.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field

import httpx
from catalog import Model

_SAMPLE = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{([^}]*)\})?\s+(\S+)")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
BUSY_SHARE = 0.75
BUSY_KV = 0.9


def samples(text: str) -> list[tuple[str, dict[str, str], float]]:
    out = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        out.append((match.group(1), dict(_LABEL.findall(match.group(2) or "")), value))
    return out


@dataclass
class Server:
    up: bool
    running: float = 0.0
    waiting: float = 0.0
    kv: float | None = None  # 0..1


def read_server(text: str | None) -> Server:
    if text is None:
        return Server(up=False)
    server = Server(up=True)
    for name, _, value in samples(text):
        if name == "vllm:num_requests_running":
            server.running += value
        elif name == "vllm:num_requests_waiting":
            server.waiting += value
        elif name in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
            server.kv = max(server.kv or 0.0, value)
    return server


def model_state(model: Model, servers: list[Server]) -> dict:
    up = [s for s in servers if s.up]
    state = "ok"
    if not up:
        state = "down"
    else:
        cap = model.cap or 0
        if model.gated and cap and all(s.running >= cap or s.waiting > 0 for s in up):
            state = "saturated"
        elif any(
            s.waiting > 0 or (cap and s.running >= cap * BUSY_SHARE) or (s.kv or 0) >= BUSY_KV
            for s in up
        ):
            state = "busy"
    kvs = [s.kv for s in up if s.kv is not None]
    return {
        "state": state,
        "servers": len(servers),
        "up": len(up),
        "partial": 0 < len(up) < len(servers),
        "running": int(sum(s.running for s in up)),
        "waiting": int(sum(s.waiting for s in up)),
        "capacity": (model.cap or 0) * len(up) if model.gated else None,
        "kv": round(max(kvs), 3) if kvs else None,
    }


def read_gpus(text: str) -> tuple[list[dict], dict]:
    """Per-GPU rows and node memory from gpu-exporter's text."""
    gpus: dict[str, dict] = {}
    node: dict = {}
    names = {
        "kloudllm_gpu_utilization_percent": "util",
        "kloudllm_gpu_memory_used_bytes": "mem_used",
        "kloudllm_gpu_memory_total_bytes": "mem_total",
        "kloudllm_gpu_temperature_celsius": "temp",
        "kloudllm_gpu_power_watts": "power",
    }
    for name, labels, value in samples(text):
        if name in names:
            key = labels.get("gpu") or labels.get("index") or labels.get("uuid") or "0"
            row = gpus.setdefault(key, {"gpu": key, "name": labels.get("name") or labels.get("model")})
            row[names[name]] = value
        elif name == "kloudllm_node_memory_total_bytes":
            node["mem_total"] = value
        elif name == "kloudllm_node_memory_available_bytes":
            node["mem_available"] = value
    return [gpus[k] for k in sorted(gpus, key=lambda k: (len(k), k))], node


@dataclass
class Snapshot:
    at: float
    litellm: bool
    models: dict[str, dict] = field(default_factory=dict)
    nodes: list[dict] = field(default_factory=list)
    error: str | None = None

    def public(self) -> dict:
        return {"at": self.at, "litellm": self.litellm, "models": self.models,
                "nodes": self.nodes, "error": self.error}


class Poller:
    def __init__(self, shim_url: str, litellm_url: str, ttl: float = 5.0, timeout: float = 3.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.transport = transport
        self.shim_url = shim_url.rstrip("/")
        self.litellm_url = litellm_url.rstrip("/")
        self.ttl = ttl
        self.timeout = timeout
        self._snapshot: Snapshot | None = None
        self._lock = asyncio.Lock()

    async def snapshot(self, models: list[Model]) -> Snapshot:
        async with self._lock:
            if self._snapshot and time.time() - self._snapshot.at < self.ttl:
                return self._snapshot
            self._snapshot = await self._poll(models)
            return self._snapshot

    async def _text(self, client: httpx.AsyncClient, url: str) -> str | None:
        try:
            response = await client.get(url)
        except httpx.HTTPError:
            return None
        return response.text if response.status_code == 200 else None

    async def _poll(self, models: list[Model]) -> Snapshot:
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=False, transport=self.transport) as client:
            live, targets_text = await asyncio.gather(
                self._text(client, f"{self.litellm_url}/health/liveliness"),
                self._text(client, f"{self.shim_url}/metrics/targets"),
            )
            snap = Snapshot(at=time.time(), litellm=live is not None)
            targets: list[dict] = []
            if targets_text is None:
                snap.error = "모니터링(metrics-shim)이 응답하지 않아 로컬 모델 상태를 알 수 없다."
            else:
                try:
                    targets = json.loads(targets_text).get("targets") or []
                except ValueError:
                    snap.error = "모니터링(metrics-shim)의 응답을 읽을 수 없어 로컬 모델 상태를 알 수 없다."
            by_url = {t.get("url"): t for t in targets if t.get("url")}
            texts = await asyncio.gather(*(
                self._text(client, f"{self.shim_url}/metrics/{t['name']}") for t in targets
            ))
            text_of = {t["name"]: text for t, text in zip(targets, texts, strict=True)}

        for model in models:
            if not model.local:
                continue
            if snap.error:
                snap.models[model.name] = {
                    "state": "unknown", "servers": len(model.servers), "up": 0, "partial": False,
                    "running": 0, "waiting": 0, "capacity": None, "kv": None, "nodes": [],
                }
                continue
            servers = []
            for url in model.servers:
                target = by_url.get(url)
                servers.append(read_server(text_of.get(target["name"]) if target else None))
            state = model_state(model, servers)
            state["nodes"] = sorted({  # nodes whose server answers
                by_url[url].get("node") for url, server in zip(model.servers, servers, strict=True)
                if server.up and url in by_url and by_url[url].get("node")
            })
            snap.models[model.name] = state

        for target in targets:
            if target.get("kind") != "gpu":
                continue
            text = text_of.get(target["name"])
            gpus, mem = read_gpus(text) if text else ([], {})
            snap.nodes.append({
                "node": target.get("node") or target["name"],
                "up": text is not None,
                "gpus": gpus,
                **mem,
                "models": sorted(n for n, s in snap.models.items() if target.get("node") in s["nodes"]),
            })
        snap.nodes.sort(key=lambda n: n["node"])
        return snap
