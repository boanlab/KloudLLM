"""Concurrency gate: 429 local_saturated when a local chat model is full.

LiteLLM queues on a busy vLLM instead of failing, so clients would only find
out by timing out. A daemon thread polls each local/* chat model's vLLM
/metrics every CONCURRENCY_GATE_TTL seconds; a model is saturated when every
reachable server has running >= cap or anything waiting. The pre-call hook then
refuses with:

    X-KloudLLM-Error: local_saturated
    Retry-After: <s>
    {"error": {"type": "local_saturated", "code": "429", "param": "model",
               "message": "local/<id> is at capacity"}}

The type and header distinguish it from LiteLLM's own rate-limit 429s; clients
may retry on the twin in model_info.kloudllm_openrouter_twin.

Gated models: local/* deployments on hosted_vllm/ with an api_base in
/app/config.yaml, embedding and rerank excluded. Cap: model_info
kloudllm_max_inflight per server, else DEFAULT_CAP. Overrides:
CONCURRENCY_GATE_CAPS ({"local/<model>": <int>}, 0 disables),
CONCURRENCY_GATE_FORCE (CSV of models refused as if saturated).
Unscrapable servers are ignored; with none reachable the request passes.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, Union

from litellm.integrations.custom_logger import CustomLogger

log = logging.getLogger("litellm-concurrency-gate")

POLL_TTL = float(os.environ.get("CONCURRENCY_GATE_TTL", "1.5"))
SCRAPE_TIMEOUT = float(os.environ.get("CONCURRENCY_GATE_SCRAPE_TIMEOUT", "1.0"))
#: Retry-After seconds
RETRY_AFTER = max(1, math.ceil(POLL_TTL * 2))
#: error.type and X-KloudLLM-Error value
ERROR_CODE = "local_saturated"
#: Ungated model_info modes (no chat queue)
_POOLING_MODES = ("embedding", "rerank")
#: Per-server cap without kloudllm_max_inflight
DEFAULT_CAP = 256


def _metrics_url(api_base: str) -> str:
    base = api_base.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base.rstrip("/") + "/metrics"


def _apply_cap_overrides(caps: dict[str, int]) -> None:
    """CONCURRENCY_GATE_CAPS over the declared caps."""
    env_caps = os.environ.get("CONCURRENCY_GATE_CAPS")
    if not env_caps:
        return
    try:
        caps.update({k: int(v) for k, v in json.loads(env_caps).items()})
    except Exception:
        log.warning("concurrency gate: bad CONCURRENCY_GATE_CAPS, using the declared caps")


def _load_gate_map() -> dict:
    """Gate entries {model: {"metrics": [url], "cap": int}} from the LiteLLM config."""
    gate: dict = {}
    try:
        import yaml
        path = os.environ.get("CONFIG_FILE_PATH", "/app/config.yaml")
        cfg = yaml.safe_load(open(path)) or {}

        metrics: dict[str, list[str]] = {}
        caps: dict[str, int] = {}
        for d in cfg.get("model_list", []) or []:
            lp = (d.get("litellm_params") or {})
            mi = (d.get("model_info") or {})
            name = d.get("model_name", "")
            routed = lp.get("model", "")
            if not isinstance(name, str) or not name.startswith("local/"):
                continue
            if mi.get("mode") in _POOLING_MODES:
                continue
            if isinstance(routed, str) and routed.startswith("hosted_vllm/") and lp.get("api_base"):
                url = _metrics_url(lp["api_base"])
                if url not in metrics.setdefault(name, []):
                    metrics[name].append(url)
                declared = mi.get("kloudllm_max_inflight")
                caps.setdefault(name, declared if isinstance(declared, int) and declared > 0
                                else DEFAULT_CAP)
        _apply_cap_overrides(caps)
        for model, cap in caps.items():
            if model in metrics and cap > 0:
                gate[model] = {"metrics": metrics[model], "cap": int(cap)}
            elif cap > 0:
                log.warning("concurrency gate: cap '%s' is inactive — no local vLLM deployment", model)
    except Exception:
        log.exception("concurrency gate: failed to load config — gate disabled")
    return gate


def _scrape(url: str) -> tuple:
    """(running, waiting) from a vLLM /metrics endpoint, summed across engines."""
    running = waiting = 0.0
    found_running = found_waiting = False
    with urllib.request.urlopen(url, timeout=SCRAPE_TIMEOUT) as r:
        for line in r.read().decode("utf-8", "ignore").splitlines():
            metric = line.split("{", 1)[0].split(" ", 1)[0]
            if metric == "vllm:num_requests_running":
                found_running = True
                running += float(line.rsplit(" ", 1)[-1])
            elif metric == "vllm:num_requests_waiting":
                found_waiting = True
                waiting += float(line.rsplit(" ", 1)[-1])
    if not found_running or not found_waiting:
        raise ValueError("vllm concurrency metrics missing")
    if not all(math.isfinite(value) and value >= 0 for value in (running, waiting)):
        raise ValueError("invalid vllm concurrency metrics")
    return running, waiting


class LocalSaturatedError(Exception):
    """A saturated local model's 429.

    LiteLLM renders pre-call hook exceptions from their attributes: status_code
    (also written to error.code), type and param into the body, headers into
    the response.
    """

    def __init__(self, model: str) -> None:
        self.message = f"{model} is at capacity"
        super().__init__(self.message)
        self.model = model
        self.status_code = 429
        self.code = ERROR_CODE
        self.type = ERROR_CODE
        self.param = "model"
        self.headers = {"Retry-After": str(RETRY_AFTER), "X-KloudLLM-Error": ERROR_CODE}


class ConcurrencyGate(CustomLogger):
    def __init__(self):
        self.gate = _load_gate_map()
        self._saturated = {m: False for m in self.gate}
        if self.gate:
            threading.Thread(target=self._poll_loop, name="concurrency-gate", daemon=True).start()
            log.warning(
                "concurrency gate ACTIVE: %s", {m: g["cap"] for m, g in self.gate.items()},
            )
        else:
            log.warning("concurrency gate: no gated models found — inactive")

    def _poll_loop(self):
        debug = os.environ.get("CONCURRENCY_GATE_DEBUG") == "1"
        while True:
            self._poll_once(debug=debug)
            time.sleep(POLL_TTL)

    def _poll_once(self, *, debug: bool = False) -> None:
        # Each endpoint scraped once, in parallel
        urls = sorted({url for g in self.gate.values() for url in g["metrics"]})
        samples_by_url: dict[str, tuple[float, float] | Exception] = {}
        if urls:
            try:
                with ThreadPoolExecutor(max_workers=len(urls),
                                        thread_name_prefix="concurrency-gate-scrape") as executor:
                    futures = {url: executor.submit(_scrape, url) for url in urls}
                    for url, future in futures.items():
                        try:
                            samples_by_url[url] = future.result()
                        except Exception as exc:
                            samples_by_url[url] = exc
            except Exception as exc:
                samples_by_url = {url: exc for url in urls}

        for model, g in self.gate.items():
            samples = [s for s in (samples_by_url[u] for u in g["metrics"])
                       if not isinstance(s, Exception)]
            if not samples:
                # Unobservable: pass
                self._saturated[model] = False
                if debug:
                    log.warning("gate poll %s: no server reachable", model)
                continue
            # All replicas full: least-busy routing uses any free one
            sat = all(running >= g["cap"] or waiting > 0 for running, waiting in samples)
            prev = self._saturated.get(model, False)
            self._saturated[model] = sat
            if sat != prev:
                log.warning(
                    "concurrency gate: %s %s (running=%.0f waiting=%.0f cap=%d)",
                    model, "SATURATED — answering 429" if sat else "has room again",
                    sum(s[0] for s in samples), sum(s[1] for s in samples), g["cap"],
                )
            elif debug:
                log.warning("gate poll %s: sat=%s", model, sat)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: str,
    ) -> Optional[Union[Exception, str, dict]]:
        if not isinstance(data, dict):
            return None
        model = data.get("model")
        if not isinstance(model, str):
            return None
        forced = model in os.environ.get("CONCURRENCY_GATE_FORCE", "").split(",")
        if not forced and not (model in self.gate and self._saturated.get(model)):
            return None
        log.warning("concurrency gate: %s saturated — 429 %s", model, ERROR_CODE)
        raise LocalSaturatedError(model)


gate_instance = ConcurrencyGate()

# Self-registration when the config only imports the module
try:
    import litellm as _litellm
    if gate_instance not in _litellm.callbacks:
        _litellm.callbacks.append(gate_instance)
except Exception:
    log.exception("concurrency gate: self-register failed")
