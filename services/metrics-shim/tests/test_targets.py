"""Targets come from the endpoint settings; image servers read as vLLM."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from targets import discover, image_text  # noqa: E402


def _shim_app():
    """Load this service's app.py by path: other services also have an "app" module."""
    pytest.importorskip("fastapi")
    path = Path(__file__).resolve().parents[1] / "app.py"
    spec = importlib.util.spec_from_file_location("metrics_shim_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

ENV = {
    "VLLM_ENDPOINTS": "qwen3.8-27b=http://172.29.52.2:8001,bge-m3=http://172.29.52.2:8003,"
                      "whisper-large-v3=http://172.29.52.2:9000",
    "NODE_ENDPOINTS": "qwen3.8-flash=http://172.29.52.3:8004,qwen3.8-flash=http://172.29.52.5:8004/",
    "IMAGE_ENDPOINTS": "z-image-turbo=http://172.29.52.5:8091,local/qwen-image-2512=http://172.29.52.5:8092",
    "NODE_HOSTS": "10.40.0.254,10.40.0.253",
}


def test_every_endpoint_and_node_becomes_one_target():
    found = {t.name: t for t in discover(ENV)}
    assert {n for n, t in found.items() if t.kind == "vllm"} == {
        "vllm-172-29-52-2-8001",
        "vllm-172-29-52-3-8004",
        "vllm-172-29-52-5-8004",
        "vllm-172-29-52-2-8003",
        "vllm-172-29-52-2-9000",
    }
    assert found["image-172-29-52-5-8091"].model == "local/z-image-turbo"
    assert found["image-172-29-52-5-8091"].url == "http://172.29.52.5:8091"
    assert [t.name for t in found.values() if t.kind == "gpu"] == [
        "gpu-172-29-52-3",
        "gpu-172-29-52-5",
        "gpu-172-29-52-2",
        "gpu-10-40-0-254",
        "gpu-10-40-0-253",
    ]
    assert found["gpu-10-40-0-253"].url == "http://10.40.0.253:9835"


def test_a_node_listed_twice_is_one_target():
    env = {"VLLM_ENDPOINTS": "http://gpu-1:8001,gpu-1:8009", "NODE_HOSTS": "gpu-1"}
    assert [t.name for t in discover(env)] == ["vllm-gpu-1-8001", "vllm-gpu-1-8009", "gpu-gpu-1"]


def test_the_hand_run_and_node_lists_are_read():
    env = {
        "VLLM_ENDPOINTS": "http://gpu-1:8001, qwen3.8-flash=http://gpu-2:8004",
        "NODE_ENDPOINTS": "bge-m3=http://gpu-3:8010",
    }
    names = {t.name for t in discover(env)}
    assert names == {
        "vllm-gpu-1-8001", "vllm-gpu-2-8004", "vllm-gpu-3-8010",
        "gpu-gpu-1", "gpu-gpu-2", "gpu-gpu-3",
    }


def test_no_settings_no_targets():
    assert discover({}) == []
    assert discover({"VLLM_ENDPOINTS": " , ", "IMAGE_ENDPOINTS": "broken"}) == []


def test_the_exporter_port_can_be_moved():
    env = {"NODE_HOSTS": "gpu-9", "GPU_EXPORTER_PORT": "9900"}
    assert discover(env)[0].url == "http://gpu-9:9900"


OMNI = """\
# HELP http_request_duration_seconds Latency
http_request_duration_seconds_bucket{handler="/v1/images/generations",le="5.0",method="POST"} 1.0
http_request_duration_seconds_bucket{handler="/v1/images/generations",le="+Inf",method="POST"} 3.0
http_request_duration_seconds_count{handler="/v1/images/generations",method="POST"} 3.0
http_request_duration_seconds_sum{handler="/v1/images/generations",method="POST"} 21.5
http_request_duration_seconds_count{handler="/health",method="GET"} 99.0
process_cpu_seconds_total 12.0
"""


def test_an_image_server_reads_as_vllm_latency():
    text = image_text("local/z-image-turbo", OMNI)
    m = 'model_name="local/z-image-turbo"'
    assert "_bucket" not in text
    assert f"vllm:e2e_request_latency_seconds_count{{{m}}} 3.0" in text
    assert f"vllm:e2e_request_latency_seconds_sum{{{m}}} 21.5" in text
    assert "99.0" not in text and "process_cpu" not in text


def test_an_image_server_without_counts_still_names_its_model():
    assert image_text("local/qwen-image-2512", None) == (
        'vllm:num_requests_running{model_name="local/qwen-image-2512"} 0\n'
    )


def test_picture_models_from_nodes_yaml_are_targets_too():
    found = discover({"NODE_IMAGE_ENDPOINTS": "qwen-image-edit-2511=http://172.29.52.7:8093"})
    (image,) = [t for t in found if t.kind == "image"]
    assert image.model == "local/qwen-image-edit-2511"
    assert image.url == "http://172.29.52.7:8093"


def test_a_node_label_carries_no_address():
    app = _shim_app()
    assert app.node_label("10.40.0.253") == "node-253"
    assert app.node_label("fd00::12") == "node-12"
    assert app.node_label("[fd00::12]") == "node-12"
    assert app.node_label("gpu-9.lab.internal") == "gpu-9"


def test_nodes_sharing_a_short_label_are_told_apart_without_the_address():
    app = _shim_app()
    nodes = ["10.0.0.11", "10.0.1.11", "10.0.0.12"]
    assert [app.unique_label(a, nodes) for a in nodes] == ["node-11-a", "node-11-b", "node-12"]
    assert app.node_label("::ffff:10.0.0.11") == "node-11"


def test_one_hanging_node_does_not_hold_up_the_target_list(monkeypatch):
    import asyncio
    import time as clock

    monkeypatch.setenv("NODE_HOSTS", "10.40.0.1,10.40.0.2,10.40.0.3")
    app = _shim_app()
    monkeypatch.setattr(app, "HOSTNAME_TIMEOUT_SEC", 0.2)

    async def hang(client, url):
        await asyncio.sleep(5)

    monkeypatch.setattr(app, "_get", hang)
    started = clock.monotonic()
    rows = asyncio.run(app.targets())["targets"]
    assert clock.monotonic() - started < 4.0  # concurrent and bounded, not 3 x 5 s
    assert {r["node"] for r in rows} == {"node-1", "node-2", "node-3"}
