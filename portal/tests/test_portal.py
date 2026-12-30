from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import catalog  # noqa: E402
import status  # noqa: E402
from catalog import Catalog, parse  # noqa: E402
from snippets import agent_guides, model_examples  # noqa: E402

LOCAL = "os.environ/NODE_API_KEY"
CONFIG = {
    "model_list": [
        {"model_name": "local/qwen3.8-27b",
         "litellm_params": {"model": "hosted_vllm/local/qwen3.8-27b", "api_base": "http://gpu-1:8001/v1", "api_key": LOCAL},
         "model_info": {"supports_function_calling": True, "max_input_tokens": 61440, "input_cost_per_token": 0,
                        "output_cost_per_token": 0, "kloudllm_max_inflight": 4,
                        "kloudllm_openrouter_twin": "qwen/qwen3.8-27b", "kloudllm_engine": "vLLM 0.33.0"}},
        {"model_name": "local/qwen3.8-27b",
         "litellm_params": {"model": "hosted_vllm/local/qwen3.8-27b", "api_base": "http://gpu-2:8001/v1", "api_key": LOCAL},
         "model_info": {"supports_function_calling": True, "max_input_tokens": 61440, "kloudllm_max_inflight": 4,
                        "kloudllm_openrouter_twin": "qwen/qwen3.8-27b"}},
        {"model_name": "local/bge-m3",
         "litellm_params": {"model": "hosted_vllm/local/bge-m3", "api_base": "http://gpu-1:8010/v1", "api_key": LOCAL},
         "model_info": {"mode": "embedding"}},
        {"model_name": "local/whisper-large-v3",
         "litellm_params": {"model": "openai/local/whisper-large-v3", "api_base": "http://gpu-1:8020/v1", "api_key": LOCAL},
         "model_info": {"mode": "audio_transcription"}},
        {"model_name": "local/qwen-image-edit-2511",
         "litellm_params": {"model": "openai/local/qwen-image-edit-2511", "api_base": "http://gpu-2:8093/v1", "api_key": LOCAL},
         "model_info": {"mode": "image_generation", "kloudllm_edits_images": True}},
        {"model_name": "qwen/qwen3.8-27b",
         "litellm_params": {"model": "openrouter/qwen/qwen3.8-27b:floor", "api_key": "os.environ/OPENROUTER_API_KEY"},
         "model_info": {"supports_function_calling": True, "input_cost_per_token": 4.2e-7, "output_cost_per_token": 3e-6}},
        {"model_name": "google/gemini-3-pro-image",
         "litellm_params": {"model": "openrouter/google/gemini-3-pro-image", "api_key": "os.environ/OPENROUTER_API_KEY"},
         "model_info": {"mode": "image_generation", "input_cost_per_token": 2e-6, "output_cost_per_token": 1.2e-4}},
        {"model_name": "google/lyria-3-clip-preview",
         "litellm_params": {"model": "openrouter/google/lyria-3-clip-preview", "api_key": "os.environ/OPENROUTER_API_KEY"},
         "model_info": {"mode": "audio_speech", "output_cost_per_request": 0.04}},
        {"model_name": "qwen/qwen-audio-3.1-tts-next",
         "litellm_params": {"model": "openrouter/qwen/qwen-audio-3.1-tts-next", "api_key": "os.environ/OPENROUTER_API_KEY"},
         "model_info": {"mode": "audio_speech", "kloudllm_speech_endpoint": True,
                        "input_cost_per_character": 9.3e-7}},
        {"model_name": "qwen/qwen-image-3-pro",
         "litellm_params": {"model": "openrouter/qwen/qwen-image-3-pro", "api_key": "os.environ/OPENROUTER_API_KEY"},
         "model_info": {"mode": "image_generation", "kloudllm_images_api": True,
                        "output_cost_per_token": 9.58e-6, "output_cost_per_image": 0.075}},
        {"model_name": "qwen/qwen3-reranker-8b",
         "litellm_params": {"model": "hosted_vllm/qwen/qwen3-reranker-8b",
                            "api_base": "https://openrouter.ai/api/v1", "api_key": "os.environ/OPENROUTER_API_KEY"},
         "model_info": {"mode": "rerank", "input_cost_per_token": 2e-7}},
    ],
}


def by_name(models):
    return {m.name: m for m in models}


def test_deployments_of_one_name_fold_into_one_model() -> None:
    models = by_name(parse(CONFIG, {"qwen3.8-27b": "unsloth/Qwen3.8-27B-NVFP4"}))
    qwen = models["local/qwen3.8-27b"]
    assert qwen.servers == ["http://gpu-1:8001", "http://gpu-2:8001"]
    assert (qwen.local, qwen.kind, qwen.route, qwen.provider) == (True, "chat", "/v1/chat/completions", "KloudLLM")
    assert (qwen.cap, qwen.context, qwen.tools, qwen.free) == (4, 61440, True, True)
    assert qwen.hf_repo == "unsloth/Qwen3.8-27B-NVFP4"
    assert models["qwen/qwen3.8-27b"].twin_of == "local/qwen3.8-27b"


def test_kinds_routes_and_prices() -> None:
    models = by_name(parse(CONFIG))
    assert models["local/bge-m3"].route == "/v1/embeddings"
    assert models["local/whisper-large-v3"].kind == "stt"
    edit = models["local/qwen-image-edit-2511"]
    assert (edit.kind, edit.route) == ("image-edit", "/v1/images/edits")
    # OpenRouter image/audio via chat
    assert models["google/gemini-3-pro-image"].route == "/v1/chat/completions"
    assert models["google/lyria-3-clip-preview"].kind == "audio"
    assert models["google/lyria-3-clip-preview"].price_request == 0.04
    # OpenRouter Images-API models
    assert models["qwen/qwen-image-3-pro"].route == "/v1/images/generations"
    assert models["qwen/qwen-image-3-pro"].price_request == 0.075
    # OpenRouter speech, rerank
    tts = models["qwen/qwen-audio-3.1-tts-next"]
    assert (tts.kind, tts.route, tts.price_char, tts.free) == ("tts", "/v1/audio/speech", 0.93, False)
    rerank = models["qwen/qwen3-reranker-8b"]
    assert (rerank.kind, rerank.route, rerank.local, rerank.servers) == ("rerank", "/v1/rerank", False, [])
    remote = models["qwen/qwen3.8-27b"]
    assert (remote.price_in, remote.price_out, remote.free, remote.provider) == (0.42, 3.0, False, "qwen")


def test_the_public_view_never_carries_servers_or_params() -> None:
    for model in parse(CONFIG):
        text = json.dumps(model.public())
        assert "gpu-1" not in text and "os.environ" not in text and "api_base" not in text


def test_the_catalog_rereads_a_changed_file(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model_list": CONFIG["model_list"][:1]}))
    cat = Catalog(path)
    assert [m.name for m in cat.models()] == ["local/qwen3.8-27b"]
    path.write_text(yaml.safe_dump(CONFIG))
    import os
    os.utime(path, (1, 2))
    assert len(cat.models()) == len(CONFIG["model_list"]) - 1
    assert Catalog(tmp_path / "missing.yaml").models() == []


def test_an_unreadable_config_is_read_once_it_appears(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    cat = Catalog(path)
    assert cat.models() == []
    path.write_text(yaml.safe_dump(CONFIG))
    assert len(cat.models()) == len(CONFIG["model_list"]) - 1


VLLM = lambda running, waiting, kv=0.1: (  # noqa: E731
    f'vllm:num_requests_running{{model_name="m"}} {running}\n'
    f'vllm:num_requests_waiting{{model_name="m"}} {waiting}\nvllm:kv_cache_usage_perc{{model_name="m"}} {kv}\n'
)


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        ([VLLM(0, 0), VLLM(1, 0)], "ok"),
        ([VLLM(3, 0), VLLM(0, 0)], "busy"),          # 3 of 4 is 75 %
        ([VLLM(0, 0, 0.95), VLLM(0, 0)], "busy"),    # KV cache nearly full
        ([VLLM(4, 0), VLLM(1, 2)], "saturated"),     # every server full or queueing
        ([VLLM(4, 0), None], "saturated"),           # silent server ignored
        ([None, None], "down"),
    ],
)
def test_model_state_follows_the_gate(texts, expected) -> None:
    model = by_name(parse(CONFIG))["local/qwen3.8-27b"]
    state = status.model_state(model, [status.read_server(t) for t in texts])
    assert state["state"] == expected
    if expected == "saturated" and None in texts:
        assert state["partial"] and state["capacity"] == 4


def test_an_ungated_model_is_never_saturated() -> None:
    model = by_name(parse(CONFIG))["local/bge-m3"]
    assert status.model_state(model, [status.read_server(VLLM(500, 3))])["state"] == "busy"


def test_gpu_rows_are_read_from_the_exporter() -> None:
    text = (
        'kloudllm_gpu_utilization_percent{gpu="0",name="NVIDIA H200"} 87\n'
        'kloudllm_gpu_memory_used_bytes{gpu="0",name="NVIDIA H200"} 1e11\n'
        'kloudllm_gpu_memory_total_bytes{gpu="0",name="NVIDIA H200"} 1.4e11\n'
        'kloudllm_gpu_utilization_percent{gpu="1",name="NVIDIA H200"} 3\n'
        "kloudllm_node_memory_total_bytes 2e12\n"
    )
    gpus, node = status.read_gpus(text)
    assert [g["gpu"] for g in gpus] == ["0", "1"]
    assert gpus[0]["util"] == 87 and gpus[0]["mem_total"] == 1.4e11 and gpus[0]["name"] == "NVIDIA H200"
    assert node == {"mem_total": 2e12}


def _shim_transport(calls: list[str]) -> httpx.MockTransport:
    targets = [
        {"name": "vllm-gpu-1-8001", "kind": "vllm", "node": "node11", "url": "http://gpu-1:8001"},
        {"name": "vllm-gpu-2-8001", "kind": "vllm", "node": "node12", "url": "http://gpu-2:8001"},
        {"name": "gpu-gpu-1", "kind": "gpu", "node": "node11", "url": "http://gpu-1:9835"},
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        path = request.url.path
        if path == "/health/liveliness":
            return httpx.Response(200, text='"I\'m alive!"')
        if path == "/metrics/targets":
            return httpx.Response(200, json={"targets": targets})
        if path == "/metrics/vllm-gpu-1-8001":
            return httpx.Response(200, text=VLLM(4, 1))
        if path == "/metrics/vllm-gpu-2-8001":
            return httpx.Response(502)
        if path == "/metrics/gpu-gpu-1":
            return httpx.Response(200, text='kloudllm_gpu_utilization_percent{gpu="0",name="GB10"} 50\n')
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def test_the_poller_joins_servers_to_targets_and_caches() -> None:
    calls: list[str] = []
    poller = status.Poller("http://shim:9200", "http://litellm:8000", ttl=60, transport=_shim_transport(calls))
    models = parse(CONFIG)
    snap = asyncio.run(poller.snapshot(models))
    qwen = snap.models["local/qwen3.8-27b"]
    assert (qwen["state"], qwen["up"], qwen["servers"], qwen["nodes"]) == ("saturated", 1, 2, ["node11"])
    assert snap.models["local/bge-m3"]["state"] == "down"  # no target for its server
    assert snap.litellm is True
    assert snap.nodes == [{"node": "node11", "up": True, "gpus": [{"gpu": "0", "name": "GB10", "util": 50.0}],
                           "models": ["local/qwen3.8-27b"]}]
    n = len(calls)
    asyncio.run(poller.snapshot(models))
    assert len(calls) == n  # cached within TTL


def test_without_the_target_list_local_state_is_unknown_not_down() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health/liveliness":
            return httpx.Response(200, text="ok")
        return httpx.Response(503)

    poller = status.Poller("http://shim:9200", "http://litellm:8000", transport=httpx.MockTransport(handle))
    snap = asyncio.run(poller.snapshot(parse(CONFIG)))
    assert snap.error and "metrics-shim" in snap.error
    assert {s["state"] for s in snap.models.values()} == {"unknown"}


def test_the_gate_cap_override_reaches_the_portal() -> None:
    caps = catalog.cap_overrides('{"local/qwen3.8-27b": 0}')
    qwen = by_name(parse(CONFIG, caps=caps))["local/qwen3.8-27b"]
    assert qwen.cap == 0
    busy = status.model_state(qwen, [status.Server(up=True, running=9, waiting=0)])
    assert busy["state"] != "saturated"  # gate off: no 429 to predict
    assert catalog.cap_overrides("not json") == {}


def test_context_reads_in_decimal_units(client) -> None:
    from jinja2 import Environment, FileSystemLoader
    env = Environment(loader=FileSystemLoader(ROOT / "templates"))
    ctx = env.get_template("_macros.html").module.ctx
    assert [str(ctx(n)) for n in (258048, 1000000, 131072, 512, None)] == ["258K", "1M", "131K", "512", "–"]


def test_examples_use_the_route_and_never_a_key() -> None:
    models = by_name(parse(CONFIG))
    base = "http://kloudllm.lab:8080"
    for model in models.values():
        tabs = model_examples(model, base)
        assert tabs, model.name
        joined = "\n".join(code for _, _, code in tabs)
        assert f"{base}{model.route}" in joined or (model.route == "/v1/chat/completions" and f"{base}/v1" in joined)
        assert model.name in joined and "KLOUDLLM_API_KEY" in joined and "sk-" not in joined
    image = "\n".join(c for _, _, c in model_examples(models["google/gemini-3-pro-image"], base))
    assert "modalities" in image and "images/generations" not in image


def test_agent_guides_point_at_the_gateway() -> None:
    guides = {g["id"]: g for g in agent_guides("http://h:8080", "local/qwen3.8-27b", "local/qwen3.8-flash", 61440)}
    claude = json.loads(guides["claude-code"]["steps"][0][2])["env"]
    assert claude["ANTHROPIC_BASE_URL"] == "http://h:8080"  # Claude Code adds /v1/messages
    assert claude["ANTHROPIC_MODEL"] == "local/qwen3.8-27b"
    assert claude["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "local/qwen3.8-flash"
    codex = guides["codex"]["steps"][0][2]
    assert 'base_url = "http://h:8080/v1"' in codex and 'wire_api = "responses"' in codex
    assert "model_context_window = 61440" in codex


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    import importlib.util

    from fastapi.testclient import TestClient

    # by path: metrics-shim also has app.py
    spec = importlib.util.spec_from_file_location("kloudllm_portal_app", ROOT / "app.py")
    portal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(portal)

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(CONFIG))
    monkeypatch.setattr(portal, "CATALOG", Catalog(path))
    monkeypatch.setattr(portal, "POLLER", status.Poller("http://shim:9200", "http://litellm:8000",
                                                        transport=_shim_transport([])))
    return TestClient(portal.app)


def test_pages_render(client) -> None:
    for path in ["/portal/", "/portal/status", "/portal/agents", "/portal/api",
                 "/portal/models/local/qwen3.8-27b", "/portal/models/google/gemini-3-pro-image",
                 "/portal/agents?model=qwen/qwen3.8-27b"]:
        response = client.get(path, headers={"host": "kloudllm.lab:8080"})
        assert response.status_code == 200, path
        assert "http://kloudllm.lab:8080/v1" in response.text
    missing = client.get("/portal/models/nope")
    assert missing.status_code == 404 and "모델 목록" in missing.text  # a page, not raw JSON
    assert client.get("/", follow_redirects=False).headers["location"] == "/portal/"


def test_the_model_page_shows_the_twin_and_the_429(client) -> None:
    text = client.get("/portal/models/local/qwen3.8-27b").text
    assert "local_saturated" in text and "/portal/models/qwen/qwen3.8-27b" in text
    assert "gpu-1" not in text


def test_the_api_page_retry_example_names_a_served_model(client) -> None:
    text = client.get("/portal/api").text
    assert 'model=&#34;local/qwen3.8-27b&#34;, fallback=&#34;qwen/qwen3.8-27b&#34;' in text \
        or 'model="local/qwen3.8-27b", fallback="qwen/qwen3.8-27b"' in text


def test_json_endpoints(client) -> None:
    models = client.get("/portal/api/models").json()["models"]
    assert {m["name"] for m in models} >= {"local/qwen3.8-27b", "qwen/qwen3.8-27b"}
    snap = client.get("/portal/api/status").json()
    assert snap["models"]["local/qwen3.8-27b"]["state"] == "saturated"
    assert "url" not in json.dumps(snap)


def test_kinds_cover_every_mode() -> None:
    assert set(catalog._MODE_KIND.values()) <= set(catalog.KINDS)
