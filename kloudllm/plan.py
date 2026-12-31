"""nodes.yaml edits: nodes added and removed, models placed where they fit."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from kloudllm import fit, nodes
from kloudllm.catalog import ModelSpec
from kloudllm.inventory import node_id_from_host
from kloudllm.nodes import DEFAULT_MODELS_ROOT, DEFAULT_REMOTE_DIR, Node
from kloudllm.types import GB

HEADER = """\
# GPU nodes and the models each runs. Written by setup.sh (nodes add/remove,
# deploy, undeploy); hand edits are kept, comments are not.
# Fields: docs/models.md#nodesyaml
"""

#: Shortest context tried when a model does not fit at its full one
MIN_MAX_LEN = 8192

CapacityOf = Callable[[Node], tuple[Optional[fit.Capacity], str]]
Binder = Callable[[ModelSpec, Node, fit.Capacity], ModelSpec]


@dataclass(frozen=True)
class Placement:
    model: str
    node: str
    cards: tuple[int, ...] = ()
    #: Shortened context; 0 = the catalogue's
    max_len: int = 0
    #: Bytes charged per card
    charge: int = 0
    #: Bytes left on the card afterwards
    free: int = 0
    #: Already in nodes.yaml; nothing changed
    existing: bool = False


def read(path: Path) -> dict:
    """nodes.yaml data; a new skeleton when absent."""
    if not path.is_file():
        return {"defaults": {"remote_dir": DEFAULT_REMOTE_DIR, "models_root": DEFAULT_MODELS_ROOT,
                             "gpu_exporter": True}, "nodes": []}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("nodes", [])
    data["nodes"] = data["nodes"] or []
    return data


def write(path: Path, data: dict) -> None:
    """nodes.yaml rewritten; the previous file kept as nodes.yaml.bak."""
    if path.is_file():
        path.with_name(path.name + ".bak").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(HEADER + "\n" + body, encoding="utf-8")
    tmp.replace(path)


def _index(data: dict, cluster: nodes.Cluster, key: str) -> int:
    node = cluster.node(key)
    return next(i for i, n in enumerate(cluster.nodes) if n.id == node.id)


def _pin_ids(data: dict, cluster: nodes.Cluster) -> None:
    """Derived ids written out, so a later change of hosts cannot shift them."""
    for j, n in enumerate(cluster.nodes):
        if "id" not in data["nodes"][j]:
            data["nodes"][j] = {"id": n.id, **data["nodes"][j]}


def add_node(data: dict, catalog: dict[str, ModelSpec], host: str,
             address: Optional[str] = None, remote_dir: Optional[str] = None) -> bool:
    """Node appended with a fixed id; False when the host is already listed
    (its address and remote_dir then updated when given)."""
    cluster = nodes.parse(data, catalog)
    for i, n in enumerate(cluster.nodes):
        if n.host == host:
            raw = data["nodes"][i]
            for k, v in (("address", address), ("remote_dir", remote_dir)):
                if v:
                    raw[k] = v
            nodes.parse(data, catalog)
            return False
    _pin_ids(data, cluster)
    taken = {n.id for n in cluster.nodes}
    nid = node_id_from_host(host)
    if nid in taken:
        nid = host.split("@")[-1]
    if nid in taken:
        raise ValueError(f"node id {nid!r} is taken; set the other node's `id:` in nodes.yaml")
    entry: dict[str, Any] = {"id": nid, "host": host}
    if address:
        entry["address"] = address
    if remote_dir:
        entry["remote_dir"] = remote_dir
    entry["models"] = []
    trial = copy.deepcopy(data)
    trial["nodes"].append(entry)
    nodes.parse(trial, catalog)
    data["nodes"].append(entry)
    return True


def remove_node(data: dict, catalog: dict[str, ModelSpec], key: str) -> str:
    """Node removed; its id."""
    cluster = nodes.parse(data, catalog)
    i = _index(data, cluster, key)
    node_id = cluster.nodes[i].id
    _pin_ids(data, cluster)
    del data["nodes"][i]
    return node_id


def _ids(entries: list) -> list[str]:
    return [e if isinstance(e, str) else str(e.get("id")) for e in entries or []]


def unplace(data: dict, catalog: dict[str, ModelSpec], models: list[str],
            key: Optional[str] = None) -> list[tuple[str, str]]:
    """Instances of ``models`` removed (on one node with ``key``); (node id, model) pairs."""
    cluster = nodes.parse(data, catalog)
    targets = [_index(data, cluster, key)] if key else range(len(cluster.nodes))
    removed = []
    for i in targets:
        raw = data["nodes"][i]
        kept = [e for e in raw.get("models") or [] if _ids([e])[0] not in models]
        for model in _ids(raw.get("models")):
            if model in models:
                removed.append((cluster.nodes[i].id, model))
        raw["models"] = kept
    return removed


def _contexts(spec: ModelSpec) -> list[int]:
    """Full context, then halved down to MIN_MAX_LEN (KV-bearing models only)."""
    if spec.is_pooling or spec.is_omni or spec.runner == "transcription" or not spec.max_len:
        return [0]
    out, n = [0], spec.max_len // 2
    while n >= MIN_MAX_LEN:
        out.append(n)
        n //= 2
    return out


def _free(f: fit.NodeFit) -> int:
    """Memory left on the cards of the last instance."""
    assert f.capacity is not None
    return min(f.capacity.card_budget[c] - f.card_use[c] for c in f.rows[-1].cards)


def place(data: dict, catalog: dict[str, ModelSpec], models: list[str], *,
          key: Optional[str] = None, capacity_of: CapacityOf = fit.probed_capacity,
          binder: Optional[Binder] = None,
          log: Callable[[str], None] = print) -> tuple[list[Placement], list[str]]:
    """Each model added to the node with the most room left; (placements, failures)."""
    bind = binder or (lambda spec, node, cap: fit.bind(spec, node, cap, remote=True))
    cluster = nodes.parse(data, catalog)
    candidates = [_index(data, cluster, key)] if key else [
        i for i, n in enumerate(cluster.nodes) if not n.hold]
    if key and cluster.nodes[candidates[0]].hold:
        raise ValueError(f"node {cluster.nodes[candidates[0]].id} is on hold")
    capacity: dict[int, fit.Capacity] = {}
    for i in candidates:
        cap, error = capacity_of(cluster.nodes[i])
        if cap is None:
            log(f"  · {cluster.nodes[i].id}: skipped ({error})")
        else:
            capacity[i] = cap
    bound: dict[tuple[int, str], ModelSpec] = {}
    failed: dict[tuple[int, str], str] = {}

    def evaluate(i: int, trial: dict) -> fit.NodeFit | str:
        try:
            node = nodes.parse(trial, catalog).nodes[i]
        except ValueError as e:
            return str(e).removeprefix("nodes.yaml: ")
        specs, errors = {}, {}
        for inst in node.instances:
            k = (i, inst.model.id)
            if k not in bound and k not in failed:
                try:
                    bound[k] = bind(inst.model, node, capacity[i])
                except FileNotFoundError as e:
                    failed[k] = str(e)
            if k in bound:
                specs[inst.model.id] = bound[k]
            else:
                errors[inst.model.id] = failed[k]
        return fit.evaluate(node, capacity[i], specs, errors, weights_required=False)

    placements: list[Placement] = []
    failures: list[str] = []
    for model in models:
        if model not in catalog:
            failures.append(f"{model}: not in kloudllm/models.yaml")
            continue
        spec = catalog[model]
        where = [cluster.nodes[i].id for i in candidates if model in _ids(data["nodes"][i].get("models"))]
        held = [n.id for j, n in enumerate(cluster.nodes)
                if n.hold and j not in candidates and model in _ids(data["nodes"][j].get("models"))]
        if where:
            log(f"  · {model}: already on {', '.join(where)}"
                + ("" if key else " (--node <node> puts another copy elsewhere)"))
            placements += [Placement(model, w, existing=True) for w in where]
            continue
        if held and not key:
            failures.append(f"{model}: listed on hold node {', '.join(held)}, which KloudLLM does not "
                            "manage; --node <node> places a copy elsewhere")
            continue
        best: Optional[tuple[int, int, dict, Placement]] = None
        why: dict[str, str] = {}
        for max_len in _contexts(spec):
            for i, cap in capacity.items():
                card_sets: list[tuple[int, ...]] = [()]
                if cap.card_count > 1 and spec.tensor_parallel == 1:
                    card_sets = [(c,) for c in range(cap.card_count)]
                for cards in card_sets:
                    entry: dict[str, Any] = {"id": model}
                    if cards:
                        entry["cards"] = list(cards)
                    if max_len:
                        entry["max_len"] = max_len
                    trial = copy.deepcopy(data)
                    trial["nodes"][i].setdefault("models", [])
                    trial["nodes"][i]["models"] = list(trial["nodes"][i]["models"] or []) + [
                        entry if len(entry) > 1 else model]
                    f = evaluate(i, trial)
                    if isinstance(f, str):
                        why[cluster.nodes[i].id] = f
                        continue
                    row = f.rows[-1]
                    if not f.ok or row.charge < row.need:
                        problems = row.problems or f.problems or [
                            p for r in f.rows for p in r.problems]
                        why[cluster.nodes[i].id] = (problems[0] if problems else
                                       f"needs {row.need / GB:.1f} GiB per card, "
                                       f"{row.charge / GB:.1f} GiB available")
                        continue
                    room = _free(f)
                    if best is None or room > best[1]:
                        best = (i, room, trial, Placement(
                            model, cluster.nodes[i].id, cards, max_len, row.charge, room))
            if best is not None:
                break
        if best is None:
            reasons = {failed[(i, model)].removeprefix(f"{model}: ") for i in capacity if (i, model) in failed}
            failures.append(f"{model}: " + ("; ".join(sorted(reasons)) if reasons else "fits on no node"
                                            + ("" if capacity else " (no node answered)"))
                            + ("" if reasons else "".join(f"\n      node {n}: {r}" for n, r in why.items())))
            continue
        i, _, trial, placement = best
        data["nodes"][i]["models"] = trial["nodes"][i]["models"]
        placements.append(placement)
    return placements, failures
