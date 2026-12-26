from __future__ import annotations

import asyncio
import importlib
import io
import sys
import types
from pathlib import Path

import pytest
import yaml


def _load_gate_module():
    litellm = types.ModuleType("litellm")
    litellm.callbacks = []
    integrations = types.ModuleType("litellm.integrations")
    custom_logger = types.ModuleType("litellm.integrations.custom_logger")

    class CustomLogger:
        pass

    custom_logger.CustomLogger = CustomLogger
    stubs = {
        "litellm": litellm,
        "litellm.integrations": integrations,
        "litellm.integrations.custom_logger": custom_logger,
    }
    # Stubbed only while the gate imports; other tests see the real modules
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    sys.modules.pop("services.litellm.callbacks.concurrency_gate", None)
    try:
        return importlib.import_module("services.litellm.callbacks.concurrency_gate")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _bare_gate(gate_module, gate: dict, saturated: dict | None = None):
    """A gate without config or poll thread."""
    g = gate_module.ConcurrencyGate.__new__(gate_module.ConcurrencyGate)
    g.gate = gate
    g._saturated = saturated or {m: False for m in gate}
    return g


def _hook(g, model: str):
    return asyncio.run(g.async_pre_call_hook(None, None, {"model": model}, "completion"))


def _write_config(tmp_path: Path, monkeypatch, config: dict) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("CONFIG_FILE_PATH", str(path))


def _deployment(name: str, base: str, **info) -> dict:
    return {
        "model_name": name,
        "litellm_params": {"model": f"hosted_vllm/{name}", "api_base": f"{base}/v1"},
        "model_info": info,
    }


def test_every_local_chat_deployment_is_gated_with_its_declared_cap(tmp_path, monkeypatch) -> None:
    gate_module = _load_gate_module()
    _write_config(tmp_path, monkeypatch, {"model_list": [
        _deployment("local/qwen3.8-27b", "http://a:8001", kloudllm_max_inflight=128),
        _deployment("local/qwen3.8-27b", "http://b:8001", kloudllm_max_inflight=128),
        _deployment("local/other", "http://c:8000"),
        _deployment("local/bge-m3", "http://a:8003", mode="embedding"),
        {"model_name": "qwen/qwen3.8-27b", "litellm_params": {"model": "openrouter/qwen/qwen3.8-27b"}},
    ]})
    monkeypatch.delenv("CONCURRENCY_GATE_CAPS", raising=False)
    gate = gate_module._load_gate_map()
    assert gate == {
        "local/qwen3.8-27b": {"metrics": ["http://a:8001/metrics", "http://b:8001/metrics"], "cap": 128},
        "local/other": {"metrics": ["http://c:8000/metrics"], "cap": gate_module.DEFAULT_CAP},
    }


def test_cap_overrides_replace_or_switch_off_a_gate(tmp_path, monkeypatch) -> None:
    gate_module = _load_gate_module()
    _write_config(tmp_path, monkeypatch, {"model_list": [
        _deployment("local/a", "http://a:8000", kloudllm_max_inflight=8),
        _deployment("local/b", "http://b:8000", kloudllm_max_inflight=8),
    ]})
    monkeypatch.setenv("CONCURRENCY_GATE_CAPS", '{"local/a": 2, "local/b": 0}')
    assert gate_module._load_gate_map() == {"local/a": {"metrics": ["http://a:8000/metrics"], "cap": 2}}


def test_a_saturated_model_answers_429_local_saturated_and_keeps_its_name() -> None:
    gate_module = _load_gate_module()
    g = _bare_gate(gate_module, {"local/m": {"metrics": ["u"], "cap": 1}}, {"local/m": True})
    data = {"model": "local/m"}
    with pytest.raises(gate_module.LocalSaturatedError) as caught:
        asyncio.run(g.async_pre_call_hook(None, None, data, "completion"))
    error = caught.value
    assert (error.status_code, error.code, error.type, error.param) == (
        429, "local_saturated", "local_saturated", "model")
    assert error.headers["X-KloudLLM-Error"] == "local_saturated"
    assert error.message == "local/m is at capacity"
    assert int(error.headers["Retry-After"]) >= 1
    assert data == {"model": "local/m"}


def test_a_model_with_room_or_without_a_gate_passes() -> None:
    gate_module = _load_gate_module()
    g = _bare_gate(gate_module, {"local/m": {"metrics": ["u"], "cap": 1}})
    assert _hook(g, "local/m") is None
    assert _hook(g, "qwen/qwen3.8-27b") is None
    assert _hook(g, "local/whisper-large-v3") is None


def test_forced_models_are_refused(monkeypatch) -> None:
    gate_module = _load_gate_module()
    g = _bare_gate(gate_module, {})
    monkeypatch.setenv("CONCURRENCY_GATE_FORCE", "local/x")
    with pytest.raises(Exception) as caught:
        _hook(g, "local/x")
    assert caught.value.status_code == 429


def test_saturated_only_when_every_reachable_server_is(monkeypatch) -> None:
    gate_module = _load_gate_module()
    g = _bare_gate(gate_module, {"local/m": {"metrics": ["http://a/metrics", "http://b/metrics"], "cap": 4}})
    samples = {"http://a/metrics": (4.0, 0.0), "http://b/metrics": (1.0, 0.0)}
    monkeypatch.setattr(gate_module, "_scrape", lambda url: samples[url])
    g._poll_once()
    assert g._saturated["local/m"] is False
    samples["http://b/metrics"] = (0.0, 1.0)
    g._poll_once()
    assert g._saturated["local/m"] is True


def test_an_unreachable_server_is_left_out_and_none_reachable_lets_it_through(monkeypatch) -> None:
    gate_module = _load_gate_module()
    g = _bare_gate(gate_module, {"local/m": {"metrics": ["http://a/metrics", "http://b/metrics"], "cap": 4}})

    def scrape(url):
        if url == "http://b/metrics":
            raise OSError("down")
        return (4.0, 0.0)

    monkeypatch.setattr(gate_module, "_scrape", scrape)
    g._poll_once()
    assert g._saturated["local/m"] is True

    def down(url):
        raise OSError("down")

    monkeypatch.setattr(gate_module, "_scrape", down)
    g._poll_once()
    assert g._saturated["local/m"] is False


def test_shared_endpoints_are_scraped_once_per_cycle(monkeypatch) -> None:
    gate_module = _load_gate_module()
    urls = ["http://a/metrics", "http://b/metrics"]
    g = _bare_gate(gate_module, {"local/x": {"metrics": urls, "cap": 4},
                                 "local/y": {"metrics": urls[:1], "cap": 4}})
    calls: dict[str, int] = {}

    def scrape(url):
        calls[url] = calls.get(url, 0) + 1
        return (0.0, 0.0)

    monkeypatch.setattr(gate_module, "_scrape", scrape)
    g._poll_once()
    assert calls == {u: 1 for u in urls}


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_metrics_without_vllm_counters_or_with_bad_values_are_scrape_failures(monkeypatch) -> None:
    gate_module = _load_gate_module()
    monkeypatch.setattr(gate_module.urllib.request, "urlopen",
                        lambda url, timeout: _Response(b"process_cpu_seconds_total 1\n"))
    with pytest.raises(ValueError):
        gate_module._scrape("http://a/metrics")
    body = b'vllm:num_requests_running{e="0"} nan\nvllm:num_requests_waiting{e="0"} 0\n'
    monkeypatch.setattr(gate_module.urllib.request, "urlopen", lambda url, timeout: _Response(body))
    with pytest.raises(ValueError):
        gate_module._scrape("http://a/metrics")
    body = (b'vllm:num_requests_running{e="0"} 2\nvllm:num_requests_running{e="1"} 1\n'
            b'vllm:num_requests_waiting{e="0"} 0\n')
    monkeypatch.setattr(gate_module.urllib.request, "urlopen", lambda url, timeout: _Response(body))
    assert gate_module._scrape("http://a/metrics") == (3.0, 0.0)
