"""nodes.yaml and models.yaml: loading, dry-run, compose rendering, endpoints.
Offline: metadata bound by hand, capacity declared."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from kloudllm import __main__ as cli
from kloudllm import catalog, compose, fit, nodes, sizing
from kloudllm.types import GB, Dtype, ModelMetadata

ROOT = Path(__file__).resolve().parents[2]
CATALOG = catalog.load(ROOT / "kloudllm" / "models.yaml")


def _meta(model_id: str, **kw) -> ModelMetadata:
    base = dict(model_id=model_id, n_layers=16, n_kv_heads=4, head_dim=128,
                weight_dtype=Dtype.BF16, weight_bytes=20 * GB, native_ctx=262144)
    base.update(kw)
    return ModelMetadata(**base)


def _nodes(tmp_path: Path, text: str) -> nodes.Cluster:
    path = tmp_path / "nodes.yaml"
    path.write_text(textwrap.dedent(text))
    return nodes.load(path, CATALOG)


def _fit(node: nodes.Node, **weights: int) -> fit.NodeFit:
    capacity, error = fit.declared_capacity(node)
    assert capacity is not None, error
    bound = {}
    for inst in node.instances:
        spec = inst.model
        if spec.is_omni:
            bound[spec.id] = fit.bind(spec, node, capacity, remote=False)
        else:
            bound[spec.id] = spec.bind(_meta(spec.hf_repo, weight_bytes=weights.get(spec.id, 2 * GB)))
    return fit.evaluate(node, capacity, bound, {})


# ───────────────────────── catalogue ─────────────────────────

def test_the_catalogue_covers_every_kind_of_model():
    apis = {spec.api for spec in CATALOG.values()}
    assert apis == {"chat", "embedding", "rerank", "transcription", "image", "speech"}
    assert CATALOG["qwen3.8-27b"].served_name == "local/qwen3.8-27b"
    assert CATALOG["qwen3.8-27b"].openrouter == "qwen/qwen3.8-27b"
    assert CATALOG["qwen-image-edit-2511"].edits is True
    assert CATALOG["qwen3-tts"].is_omni and CATALOG["z-image-turbo"].is_omni
    assert CATALOG["bge-m3"].is_pooling and not CATALOG["whisper-large-v3"].is_pooling


def test_ports_are_unique_across_the_catalogue():
    ports = [spec.port for spec in CATALOG.values()]
    assert len(ports) == len(set(ports))


def test_args_follow_the_card_class():
    flash = CATALOG["qwen3.8-flash"]
    assert any("disk_offload" in a for a in flash.class_args("gb10"))
    assert flash.class_args("pro6000") == flash.class_args("default")
    assert not flash.serves_class("rtx5090")
    assert flash.serves_class("")


# ───────────────────────── nodes.yaml ─────────────────────────

def test_the_example_loads():
    cluster = nodes.load(ROOT / "nodes.example.yaml", CATALOG)
    assert [n.id for n in cluster.nodes] == ["11", "12", "13"]
    first = cluster.node("ops@10.0.0.11")
    assert first.address == "10.0.0.11"
    assert [i.name for i in first.instances] == [
        "qwen3.8-27b", "bge-m3", "bge-reranker-v2-m3", "whisper-large-v3"]
    assert first.instances[0].container == "kloudllm-qwen3.8-27b"
    assert cluster.node("13").instances[0].cards == (1,)


def test_a_second_instance_needs_its_own_port(tmp_path):
    with pytest.raises(ValueError, match="both take port"):
        _nodes(tmp_path, """
            nodes:
              - host: a@h1
                models: [bge-m3, bge-m3]
            """)
    cluster = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            models:
              - bge-m3
              - {id: bge-m3, port: 8013}
        """)
    assert [i.name for i in cluster.nodes[0].instances] == ["bge-m3", "bge-m3-2"]


@pytest.mark.parametrize(("body", "message"), [
    ("models: [no-such-model]", "not in models.yaml"),
    ("models: [{id: bge-m3, colour: red}]", "unknown fields"),
    ("gpu: h100", "is not one of"),
    ("cards: 1\n                models: [{id: bge-m3, cards: [1]}]", "needs cards"),
    ("models: [{id: bge-m3, cards: [0], tensor_parallel: 2}]", "cards for tensor_parallel"),
    ("models: [{id: bge-m3, gpu_util: 1.5}]", "gpu_util"),
    ("address: 127.0.0.1\n                models: [bge-m3]", "loopback"),
    ("address: localhost\n                models: [bge-m3]", "loopback"),
    ("remote_dir: .\n                models: [bge-m3]", "remote_dir"),
    ("remote_dir: ~/x\n                models: [bge-m3]", "remote_dir"),
    ("remote_dir: /\n                models: [bge-m3]", "remote_dir"),
    ("remote_dir: /opt\n                models: [bge-m3]", "remote_dir"),
    ("remote_dir: /home/ubuntu\n                models: [bge-m3]", "remote_dir"),
])
def test_mistakes_in_nodes_yaml_are_refused(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        _nodes(tmp_path, f"""
            nodes:
              - host: a@h1
                {body}
            """)


# ───────────────────────── dry-run ─────────────────────────

def test_declared_shares_that_fit_pass(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 1
            card_memory: 96GiB
            models:
              - {id: qwen3.8-27b, max_len: 65536, gpu_util: 0.6}
              - {id: bge-m3, gpu_util: 0.05}
        """).nodes[0]
    result = _fit(node, **{"qwen3.8-27b": 30 * GB})
    assert result.ok, (result.problems, [r.problems for r in result.rows])
    assert result.gpu_utils() == {"qwen3.8-27b": 0.6, "bge-m3": 0.05}
    assert result.card_use[0] == sum(r.charge for r in result.rows)


def test_an_overfull_card_fails_the_node(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 1
            card_memory: 96GiB
            models:
              - {id: qwen3.8-27b, gpu_util: 0.7}
              - {id: bge-m3, gpu_util: 0.3}
        """).nodes[0]
    result = _fit(node)
    assert not result.ok
    assert any("card 0" in p for p in result.problems)


def test_a_share_below_the_estimate_is_a_note_not_a_failure(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 1
            card_memory: 96GiB
            models:
              - {id: qwen3.8-27b, max_len: 262144, gpu_util: 0.5}
        """).nodes[0]
    result = _fit(node, **{"qwen3.8-27b": 25 * GB})
    assert result.ok
    assert any("vLLM serves fewer concurrent sequences" in n for n in result.rows[0].notes)


def test_a_share_too_small_to_start_vllm_does_not_fit(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 1
            card_memory: 96GiB
            models:
              - {id: qwen3.8-27b, max_len: 262144, gpu_util: 0.3}
        """).nodes[0]
    result = _fit(node, **{"qwen3.8-27b": 25 * GB})
    assert not result.ok
    assert any("vLLM would not start" in p for p in result.rows[0].problems)


def test_without_a_share_the_estimate_is_rendered(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 1
            card_memory: 96GiB
            models: [{id: bge-reranker-v2-m3, max_len: 4096}]
        """).nodes[0]
    spec = CATALOG["bge-reranker-v2-m3"]
    assert spec.util_for("gb10") is not None and spec.util_for("pro6000") is None
    result = _fit(node)  # a pro6000: the catalogue's share is for GB10 only
    assert result.rows[0].gpu_util == result.rows[0].suggested
    need = sizing.per_card_need(spec.bind(_meta(spec.hf_repo, weight_bytes=2 * GB)),
                                max_len=4096, sessions=1, tp=1, card_bytes=96 * GB)
    assert result.rows[0].suggested == sizing.gpu_util_for(need, 96 * GB)


def test_cards_are_checked_against_the_card_class_and_count(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: rtx5090
            cards: 1
            card_memory: 32GiB
            models: [qwen3.8-flash]
        """).nodes[0]
    result = _fit(node)
    assert any("gb10 or pro6000" in p for p in result.rows[0].problems)


def test_image_models_are_charged_their_weight_on_their_own_card(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 2
            card_memory: 96GiB
            models:
              - {id: qwen-image-2512, cards: [0]}
              - {id: z-image-turbo, cards: [1]}
              - {id: qwen3-tts, cards: [1]}
        """).nodes[0]
    result = _fit(node)
    assert result.ok
    spec = CATALOG["qwen-image-2512"]
    assert result.card_use[0] == spec.weight_override + spec.activation_override
    assert result.gpu_utils() == {}


def test_offline_needs_the_declared_card_memory(tmp_path):
    node = _nodes(tmp_path, "nodes:\n  - host: a@h1\n    models: [bge-m3]\n").nodes[0]
    capacity, error = fit.declared_capacity(node)
    assert capacity is None and "card_memory" in error


# ───────────────────────── compose ─────────────────────────

def test_the_rendered_compose_file_runs_each_instance_on_its_cards(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 2
            card_memory: 96GiB
            models:
              - {id: qwen3.8-27b, max_len: 65536, gpu_util: 0.6, cards: [1],
                 args: [--max-num-seqs, "64"], env: {SOME_FLAG: "a$b"}}
              - {id: z-image-turbo, cards: [0]}
        """).nodes[0]
    doc = yaml.safe_load(compose.render(_fit(node, **{"qwen3.8-27b": 30 * GB})))
    assert doc["name"] == "kloudllm-node"
    chat, image = doc["services"]["qwen3.8-27b"], doc["services"]["z-image-turbo"]

    assert chat["container_name"] == "kloudllm-qwen3.8-27b"
    assert chat["ports"] == ["8001:8000"]
    assert chat["environment"]["VLLM_API_KEY"] == "${NODE_API_KEY:-}"
    assert chat["environment"]["NVIDIA_VISIBLE_DEVICES"] == "1"
    assert chat["environment"]["SOME_FLAG"] == "a$$b"
    assert chat["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["1"]
    cmd = chat["command"]
    assert "entrypoint" not in chat and cmd[0] == "/model" and "--model" not in cmd
    assert cmd[cmd.index("--served-model-name") + 1] == "local/qwen3.8-27b"
    assert cmd[cmd.index("--max-model-len") + 1] == "65536"
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.60"
    assert cmd[-2:] == ["--max-num-seqs", "64"]

    assert image["entrypoint"] == ["vllm"]
    assert image["command"][:3] == ["serve", "/model", "--omni"]
    assert "--gpu-memory-utilization" not in image["command"]
    assert image["volumes"] == ["/var/lib/vllm/models/" + CATALOG["z-image-turbo"].dir + ":/model:ro"]


def test_the_live_check_renders_beside_the_running_instances(tmp_path):
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 1
            card_memory: 96GiB
            models: [{id: bge-m3, gpu_util: 0.1}]
        """).nodes[0]
    doc = yaml.safe_load(compose.render(_fit(node), project="kloudllm-check",
                                        prefix="kloudllm-check-", port_offset=10000))
    service = doc["services"]["bge-m3"]
    assert doc["name"] == "kloudllm-check"
    assert service["container_name"] == "kloudllm-check-bge-m3"
    assert service["ports"] == [f"{CATALOG['bge-m3'].port + 10000}:8000"]
    assert "--runner" in service["command"]


# ───────────────────────── endpoints ─────────────────────────

def test_endpoints_split_images_and_leave_held_nodes_out_of_the_routes(tmp_path):
    cluster = _nodes(tmp_path, """
        nodes:
          - host: a@10.0.0.1
            models: [qwen3.8-27b, z-image-turbo]
          - host: b@10.0.0.2
            address: gpu-2.internal
            models: [qwen3-tts]
          - host: c@10.0.0.3
            hold: true
            models: [bge-m3]
        """)
    assert cli.endpoint_values(cluster) == {
        "NODE_ENDPOINTS": "qwen3.8-27b=http://10.0.0.1:8001,qwen3-tts=http://gpu-2.internal:8094",
        "NODE_IMAGE_ENDPOINTS": "z-image-turbo=http://10.0.0.1:8091",
        "NODE_HOSTS": "10.0.0.1,gpu-2.internal,10.0.0.3",
    }


def test_write_env_replaces_only_its_own_keys(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("A=1\nNODE_ENDPOINTS=old\n# NODE_HOSTS=commented\n")
    monkeypatch.setattr(cli, "ENV_FILE", env)
    cluster = _nodes(tmp_path, "nodes:\n  - host: a@10.0.0.1\n    models: [bge-m3]\n")
    cli.write_endpoints(cluster)
    assert env.read_text().splitlines() == [
        "A=1",
        "NODE_ENDPOINTS=bge-m3=http://10.0.0.1:8003",
        "# NODE_HOSTS=commented",
        "NODE_IMAGE_ENDPOINTS=",
        "NODE_HOSTS=10.0.0.1",
    ]


def test_kv_dtype_follows_the_model_args():
    assert sizing.kv_dtype(CATALOG["qwen3.8-27b"]) is Dtype.FP8
    assert sizing.kv_dtype(CATALOG["whisper-large-v3"]) is Dtype.BF16
    # the launch args as a whole: the last --kv-cache-dtype wins, as in vLLM
    spec = CATALOG["qwen3.8-27b"]
    assert sizing.kv_dtype(spec, [*spec.args, "--kv-cache-dtype", "auto"]) is Dtype.BF16
    assert sizing.kv_dtype(spec, ["--kv-cache-dtype=auto", "--kv-cache-dtype=fp8_e4m3"]) is Dtype.FP8


def test_only_a_failed_ssh_connection_counts_as_unreachable():
    node = nodes.load(ROOT / "nodes.example.yaml", CATALOG).nodes[0]
    dead = fit.NodeFit(node=node, capacity=None, problems=["no answer: unreachable over SSH; timed out"])
    broken = fit.NodeFit(node=node, capacity=None, problems=["no answer: docker ps failed"])
    assert dead.unreachable and not broken.unreachable


def test_a_node_that_was_not_read_is_never_applied(monkeypatch):
    from kloudllm import remote
    node = nodes.load(ROOT / "nodes.example.yaml", CATALOG).nodes[0]
    monkeypatch.setattr(remote, "ssh", lambda *a, **k: pytest.fail("ssh must not run"))
    result = remote.apply(fit.NodeFit(node=node, capacity=None, problems=["no answer: docker ps failed"]),
                          api_key="k", wait=0, log=lambda *_: None)
    assert not result.ok


def test_the_launch_args_follow_the_class_the_check_used(tmp_path):
    import dataclasses
    node = _nodes(tmp_path, """
        nodes:
          - host: a@spark
            gpu: gb10
            card_memory: 120GiB
            models: [qwen3.8-flash]
        """).nodes[0]
    checked = _fit(node, **{"qwen3.8-flash": 30 * GB})
    # nodes.yaml without `gpu:`: the probed class still decides the args
    checked.node = dataclasses.replace(node, gpu_class="")
    command = yaml.safe_load(compose.render(checked))["services"]["qwen3.8-flash"]["command"]
    assert '{"disk_offload": true}' in command


def test_a_live_check_elsewhere_takes_the_target_card_class(tmp_path, monkeypatch):
    from kloudllm import remote
    cluster = _nodes(tmp_path, """
        nodes:
          - host: a@spark
            gpu: gb10
            card_memory: 120GiB
            models: [qwen3.8-flash]
          - host: a@pro
            gpu: pro6000
            card_memory: 96GiB
            models: []
        """)
    source, target = cluster.nodes
    written = []

    def ssh(host, cmd, stdin=None, timeout=None):
        if "cat >" in cmd:
            written.append(stdin)
            return 1, "stop here"
        return 0, ""
    monkeypatch.setattr(remote, "ssh", ssh)
    remote.live_check(_fit(source, **{"qwen3.8-flash": 30 * GB}), target, api_key="k",
                      timeout=1, requests=False, keep=False, log=lambda *_: None)
    command = yaml.safe_load(written[0])["services"]["qwen3.8-flash"]["command"]
    assert '{"disk_offload": true}' not in command and "{}" in command


@pytest.mark.parametrize("probed, declared, expected", [
    ("unknown", "gb10", "gb10"),
    ("unsupported", "gb10", "gb10"),
    ("pro6000", "gb10", "pro6000"),
    ("unknown", "", "unknown"),
])
def test_a_card_the_probe_cannot_name_keeps_the_declared_class(tmp_path, monkeypatch, probed, declared,
                                                                 expected):
    import dataclasses

    from kloudllm import inventory
    from kloudllm.types import NodeSpec
    node = dataclasses.replace(nodes.load(ROOT / "nodes.example.yaml", CATALOG).nodes[0], gpu_class=declared)
    spec = NodeSpec(node_id=node.id, hostname=node.host, gpu_class=probed, total_vram_bytes=96 * GB)
    monkeypatch.setattr(inventory, "probe_node",
                        lambda *a, **k: inventory.NodeProbe(spec=spec, alive=True))
    capacity, _ = fit.probed_capacity(node)
    assert capacity.gpu_class == expected


def test_the_catalogue_share_follows_the_card_class():
    spec = CATALOG["qwen3.8-flash"]
    assert (spec.util_for("gb10"), spec.util_for("pro6000"), spec.util_for("rtx5090")) == (0.81, 0.92, None)


def test_a_hold_node_named_on_the_command_line_is_refused(tmp_path, monkeypatch, capsys):
    from kloudllm import __main__ as cli
    cluster = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            hold: true
        """)
    with pytest.raises(SystemExit) as e:
        cli._selected(cluster, cluster.nodes[0].id)
    assert e.value.code == 2 and "on hold" in capsys.readouterr().err


def test_unknown_top_level_and_default_fields_are_errors(tmp_path):
    with pytest.raises(ValueError, match="top-level"):
        _nodes(tmp_path, "node:\n  - host: a@h1\n")
    with pytest.raises(ValueError, match="defaults: unknown fields model_root"):
        _nodes(tmp_path, "defaults: {model_root: /data}\nnodes:\n  - host: a@h1\n")


def test_missing_weights_are_a_note_before_the_download_and_a_failure_for_apply(tmp_path):
    from dataclasses import replace
    node = _nodes(tmp_path, """
        nodes:
          - host: a@h1
            gpu: pro6000
            cards: 1
            card_memory: 96GiB
            models: [{id: bge-m3}]
        """).nodes[0]
    capacity, _ = fit.declared_capacity(node)
    capacity = replace(capacity, checkpoints=frozenset())
    spec = CATALOG["bge-m3"]
    bound = {spec.id: spec.bind(_meta(spec.hf_repo, weight_bytes=2 * GB))}
    plan = fit.evaluate(node, capacity, bound, {}, weights_required=False)
    assert plan.ok and any("not downloaded yet" in n for n in plan.rows[0].notes)
    assert not fit.evaluate(node, capacity, bound, {}).ok


def test_a_map_gpu_util_on_an_instance_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="gpu_util must be a number"):
        _nodes(tmp_path, """
            nodes:
              - host: a@h1
                models: [{id: bge-m3, gpu_util: {pro6000: 0.1}}]
            """)
