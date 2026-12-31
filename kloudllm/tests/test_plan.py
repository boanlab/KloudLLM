"""Automatic placement and nodes.yaml edits (offline)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from kloudllm import catalog, fit, nodes, plan
from kloudllm.types import GB, Dtype, ModelMetadata

ROOT = Path(__file__).resolve().parents[2]
CATALOG = catalog.load(ROOT / "kloudllm" / "models.yaml")


def _binder(spec, node, capacity):
    if spec.is_omni:
        return fit.bind(spec, node, capacity, remote=False)
    weight = {"qwen3.8-27b": 21 * GB}.get(spec.id, 2 * GB)
    return spec.bind(ModelMetadata(model_id=spec.hf_repo, n_layers=16, n_kv_heads=4, head_dim=256,
                                   weight_dtype=Dtype.BF16, weight_bytes=weight, native_ctx=262144))


def _capacity(cards: dict[str, tuple[int, int]]):
    """Declared capacity per host: (card count, GiB per card)."""
    def of(node):
        count, gib = cards[node.host]
        cap = fit.Capacity(gpu_class="pro6000", arch="amd64", card_count=count, card_total=gib * GB,
                           card_budget=(gib * GB,) * count)
        return cap, ""
    return of


def _data(*hosts: str) -> dict:
    data = plan.read(Path("/nonexistent"))
    for h in hosts:
        assert plan.add_node(data, CATALOG, h)
    return data


def test_a_new_file_starts_with_defaults_and_no_nodes():
    data = plan.read(Path("/nonexistent"))
    assert data["nodes"] == [] and data["defaults"]["remote_dir"] == "KloudLLM"


def test_adding_a_node_twice_keeps_one_entry():
    data = _data("ops@10.0.0.11")
    assert not plan.add_node(data, CATALOG, "ops@10.0.0.11")
    assert len(data["nodes"]) == 1


def test_a_loopback_node_needs_an_address():
    data = _data()
    with pytest.raises(ValueError, match="loopback"):
        plan.add_node(data, CATALOG, "localhost")
    assert plan.add_node(data, CATALOG, "localhost", "10.0.0.5")
    assert data["nodes"][0]["address"] == "10.0.0.5"


def test_a_model_goes_to_the_node_with_more_room():
    data = _data("ops@10.0.0.11", "ops@10.0.0.12")
    cap = _capacity({"ops@10.0.0.11": (1, 32), "ops@10.0.0.12": (1, 96)})
    placed, failed = plan.place(data, CATALOG, ["bge-m3"], capacity_of=cap, binder=_binder, log=lambda _: None)
    assert failed == []
    assert [(p.model, p.node, p.cards, p.max_len) for p in placed] == [("bge-m3", "12", (), 0)]
    assert 0 < placed[0].charge and placed[0].free + placed[0].charge <= 96 * GB
    assert data["nodes"][1]["models"] == ["bge-m3"]


def test_the_context_is_shortened_only_when_the_full_one_does_not_fit():
    data = _data("ops@10.0.0.11")
    roomy = _capacity({"ops@10.0.0.11": (1, 96)})
    placed, _ = plan.place(data, CATALOG, ["qwen3.8-27b"], capacity_of=roomy, binder=_binder,
                           log=lambda _: None)
    assert placed[0].max_len == 0

    data = _data("ops@10.0.0.11")
    tight = _capacity({"ops@10.0.0.11": (1, 40)})
    placed, failed = plan.place(data, CATALOG, ["qwen3.8-27b"], capacity_of=tight, binder=_binder,
                                log=lambda _: None)
    assert failed == []
    assert 0 < placed[0].max_len < CATALOG["qwen3.8-27b"].max_len
    assert data["nodes"][0]["models"][0]["max_len"] == placed[0].max_len


def test_a_multi_card_node_pins_each_model_to_the_freest_card():
    data = _data("ops@10.0.0.13")
    cap = _capacity({"ops@10.0.0.13": (2, 96)})
    placed, _ = plan.place(data, CATALOG, ["qwen-image-2512", "qwen-image-edit-2511"],
                           capacity_of=cap, binder=_binder, log=lambda _: None)
    assert {p.cards for p in placed} == {(0,), (1,)}


def test_what_fits_nowhere_is_reported_and_nothing_is_written():
    data = _data("ops@10.0.0.11")
    cap = _capacity({"ops@10.0.0.11": (1, 16)})
    placed, failed = plan.place(data, CATALOG, ["qwen-image-2512", "nope"], capacity_of=cap,
                                binder=_binder, log=lambda _: None)
    assert placed == []
    assert [f.splitlines()[0] for f in failed] == ["qwen-image-2512: fits on no node",
                                                   "nope: not in kloudllm/models.yaml"]
    assert data["nodes"][0]["models"] == []


def test_what_fits_nowhere_says_why_per_node():
    data = _data("ops@10.0.0.11")
    _, failed = plan.place(data, CATALOG, ["qwen-image-2512"],
                           capacity_of=_capacity({"ops@10.0.0.11": (1, 16)}), binder=_binder,
                           log=lambda _: None)
    assert failed[0].splitlines()[1].strip().startswith("node 11:") and "GiB" in failed[0]


def test_a_placed_model_is_applied_again_not_placed_again_unless_a_node_is_named():
    data = _data("ops@10.0.0.11", "ops@10.0.0.12")
    cap = _capacity({"ops@10.0.0.11": (1, 96), "ops@10.0.0.12": (1, 96)})
    first, _ = plan.place(data, CATALOG, ["bge-m3"], capacity_of=cap, binder=_binder, log=lambda _: None)
    before = [list(n["models"]) for n in data["nodes"]]
    lines: list[str] = []
    placed, _ = plan.place(data, CATALOG, ["bge-m3"], capacity_of=cap, binder=_binder, log=lines.append)
    assert [(p.node, p.existing) for p in placed] == [(first[0].node, True)]
    assert "already on" in lines[0] and [n["models"] for n in data["nodes"]] == before
    other = "11" if data["nodes"][1]["models"] else "12"
    placed, _ = plan.place(data, CATALOG, ["bge-m3"], key=other, capacity_of=cap, binder=_binder,
                           log=lambda _: None)
    assert [(p.model, p.node) for p in placed] == [("bge-m3", other)]


def test_a_hold_node_is_never_chosen():
    data = _data("ops@10.0.0.11", "ops@10.0.0.12")
    data["nodes"][1]["hold"] = True
    cap = _capacity({"ops@10.0.0.11": (1, 96), "ops@10.0.0.12": (1, 96)})
    placed, _ = plan.place(data, CATALOG, ["bge-m3"], capacity_of=cap, binder=_binder, log=lambda _: None)
    assert placed[0].node == "11"
    with pytest.raises(ValueError, match="hold"):
        plan.place(data, CATALOG, ["whisper-large-v3"], key="12", capacity_of=cap, binder=_binder,
                   log=lambda _: None)


def test_a_model_on_a_hold_node_alone_is_not_copied_silently():
    data = _data("ops@10.0.0.11", "ops@10.0.0.12")
    data["nodes"][1].update(hold=True, models=["bge-m3"])
    cap = _capacity({"ops@10.0.0.11": (1, 96), "ops@10.0.0.12": (1, 96)})
    placed, failed = plan.place(data, CATALOG, ["bge-m3"], capacity_of=cap, binder=_binder, log=lambda _: None)
    assert placed == [] and "hold node 12" in failed[0]
    placed, _ = plan.place(data, CATALOG, ["bge-m3"], key="11", capacity_of=cap, binder=_binder,
                           log=lambda _: None)
    assert placed[0].node == "11"


def test_removing_a_node_keeps_the_other_ids():
    data = {"nodes": [{"host": "ops@10.0.0.11"}, {"host": "ops@10.1.0.11"}]}
    plan.remove_node(data, CATALOG, "10.1.0.11")
    assert [n.id for n in nodes.parse(data, CATALOG).nodes] == ["10.0.0.11"]


def test_an_unreachable_node_is_skipped():
    data = _data("ops@10.0.0.11", "ops@10.0.0.12")
    roomy = _capacity({"ops@10.0.0.12": (1, 96)})
    cap = lambda n: (None, "no answer") if n.host.endswith("11") else roomy(n)  # noqa: E731
    lines: list[str] = []
    placed, _ = plan.place(data, CATALOG, ["bge-m3"], capacity_of=cap, binder=_binder, log=lines.append)
    assert placed[0].node == "12" and "skipped" in lines[0]


def test_undeploy_removes_every_instance_or_one_node():
    data = _data("ops@10.0.0.11", "ops@10.0.0.12")
    data["nodes"][0]["models"] = ["bge-m3", {"id": "whisper-large-v3"}]
    data["nodes"][1]["models"] = ["bge-m3"]
    assert plan.unplace(data, CATALOG, ["bge-m3"], "12") == [("12", "bge-m3")]
    assert plan.unplace(data, CATALOG, ["bge-m3", "whisper-large-v3"]) == [
        ("11", "bge-m3"), ("11", "whisper-large-v3")]
    assert [n["models"] for n in data["nodes"]] == [[], []]


def test_remove_node_and_write_keep_a_loadable_file(tmp_path):
    data = _data("ops@10.0.0.11", "ops@10.0.0.12")
    data["nodes"][0]["models"] = [{"id": "qwen3.8-27b", "max_len": 65536}]
    assert plan.remove_node(data, CATALOG, "12") == "12"
    path = tmp_path / "nodes.yaml"
    path.write_text("old\n")
    plan.write(path, data)
    assert (tmp_path / "nodes.yaml.bak").read_text() == "old\n"
    assert path.read_text().startswith("# GPU nodes")
    cluster = nodes.load(path, CATALOG)
    assert [n.id for n in cluster.nodes] == ["11"]
    assert cluster.nodes[0].instances[0].max_len == 65536
    assert yaml.safe_load(path.read_text())["defaults"]["models_root"] == "/var/lib/vllm/models"


def test_a_model_without_metadata_reports_why():
    data = _data("ops@10.0.0.11")
    cap = _capacity({"ops@10.0.0.11": (1, 96)})

    def no_hub(spec, node, capacity):
        raise FileNotFoundError(f"{spec.id}: config.json unreachable")
    _, failed = plan.place(data, CATALOG, ["bge-m3"], capacity_of=cap, binder=no_hub, log=lambda _: None)
    assert failed == ["bge-m3: config.json unreachable"]


def test_adding_a_node_pins_the_ids_of_the_others():
    data = _data("ops@10.0.0.11")
    assert plan.add_node(data, CATALOG, "ops@10.1.0.11")
    ids = [n.id for n in nodes.parse(data, CATALOG).nodes]
    assert ids == ["11", "10.1.0.11"] and data["nodes"][0]["id"] == "11"


def test_adding_a_listed_node_updates_its_address_and_dir():
    data = _data()
    assert plan.add_node(data, CATALOG, "localhost", "10.0.0.4")
    assert not plan.add_node(data, CATALOG, "localhost", "10.0.0.5", "/srv/kloudllm")
    assert data["nodes"][0]["address"] == "10.0.0.5"
    assert nodes.parse(data, CATALOG).nodes[0].remote_dir == "/srv/kloudllm"


def test_an_explicit_node_id_is_kept_and_must_be_unique():
    data = {"nodes": [{"id": "a", "host": "ops@10.0.0.11"}, {"id": "a", "host": "ops@10.0.0.12"}]}
    with pytest.raises(ValueError, match="used twice"):
        nodes.parse(data, CATALOG)
    data["nodes"][1]["id"] = "b"
    assert [n.id for n in nodes.parse(data, CATALOG).nodes] == ["a", "b"]


def test_a_new_node_whose_id_is_taken_is_refused_clearly():
    data = {"nodes": [{"id": "10.1.0.11", "host": "ops@a"}, {"id": "11", "host": "ops@b"}]}
    with pytest.raises(ValueError, match="is taken"):
        plan.add_node(data, CATALOG, "ops@10.1.0.11")
