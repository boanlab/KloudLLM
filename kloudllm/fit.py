"""Calculated dry-run: do a node's instances fit on its cards?

Capacity is probed over SSH or, offline, read from nodes.yaml. Each instance is
charged its declared ``gpu_util`` share on its cards, else the estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from kloudllm import inventory, model_metadata, sizing
from kloudllm.catalog import ModelSpec
from kloudllm.nodes import Instance, Node
from kloudllm.types import GB, NodeSpec, default_reserve_bytes


def launch_args(spec: ModelSpec, inst: Instance, gpu_class: str) -> list[str]:
    """The model's own vLLM args, as launched: catalogue, card class, then instance."""
    return [*spec.args, *spec.class_args(gpu_class), *inst.args]


@dataclass(frozen=True)
class Capacity:
    gpu_class: str
    arch: str
    card_count: int
    #: Memory of one card; the base of --gpu-memory-utilization
    card_total: int
    #: Per card: memory less the reserve and foreign use
    card_budget: tuple[int, ...]
    #: Checkpoint directories under models_root; None when not read
    checkpoints: Optional[frozenset[str]] = None
    running: frozenset[str] = frozenset()
    source: str = "probed"
    notes: tuple[str, ...] = ()


@dataclass
class Row:
    instance: Instance
    cards: tuple[int, ...]
    max_len: int = 0
    sessions: int = 0
    #: Estimated bytes per card
    need: int = 0
    #: Bytes per card taken: the gpu_util share, or the estimate
    charge: int = 0
    #: Rendered --gpu-memory-utilization; None for vllm-omni
    gpu_util: Optional[float] = None
    #: Share the estimate needs
    suggested: Optional[float] = None
    running: bool = False
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class NodeFit:
    node: Node
    capacity: Optional[Capacity]
    rows: list[Row] = field(default_factory=list)
    #: Charged bytes per card
    card_use: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems and not any(r.problems for r in self.rows)

    @property
    def unreachable(self) -> bool:
        """No SSH connection at all (not a probe that failed on the node)."""
        return self.capacity is None and any(inventory.UNREACHABLE in p for p in self.problems)

    def gpu_utils(self) -> dict[str, float]:
        """--gpu-memory-utilization by instance name."""
        return {r.instance.name: r.gpu_util for r in self.rows if r.gpu_util is not None}


def probed_capacity(node: Node) -> tuple[Optional[Capacity], str]:
    """(capacity, error) of a node read over SSH."""
    probe = inventory.probe_node(node.id, node.host, models_root=node.models_root)
    if not probe.alive:
        return None, "no answer: " + ("; ".join(probe.raw_errors) or "ssh failed")
    spec: NodeSpec = probe.spec
    count = max(1, spec.gpu_count)
    total = spec.total_vram_bytes
    if spec.usable_vram_bytes is not None:
        base = spec.usable_vram_bytes // count
    else:
        base = total - spec.effective_reserve_bytes
    foreign = list(spec.foreign_vram_by_card[:count]) + [0] * max(0, count - len(spec.foreign_vram_by_card))
    budget = tuple(max(0, base - f) for f in foreign)
    notes = probe.raw_errors
    if any(foreign):
        notes += (
            "memory held outside this project: "
            + ", ".join(f"card {i} {f / GB:.1f} GiB" for i, f in enumerate(foreign) if f),
        )
    # a card the probe could not name keeps the class nodes.yaml declares
    gpu_class = spec.gpu_class
    if gpu_class in ("", "unknown", inventory.UNSUPPORTED_GPU_CLASS) and node.gpu_class:
        gpu_class = node.gpu_class
    return Capacity(
        gpu_class=gpu_class, arch=spec.arch, card_count=count, card_total=total,
        card_budget=budget, checkpoints=spec.checkpoints,
        running=probe.running_containers, source="probed", notes=notes,
    ), ""


def declared_capacity(node: Node) -> tuple[Optional[Capacity], str]:
    """(capacity, error) from nodes.yaml's gpu, cards and card_memory."""
    if not node.card_memory:
        return None, "offline: declare card_memory (and cards, gpu) for this node in nodes.yaml"
    count = max(1, node.card_count or 1)
    total = node.card_memory
    if node.gpu_class == "gb10":
        base = max(0, total - inventory._UNIFIED_RESERVE_BYTES)
    else:
        base = total - default_reserve_bytes(total)
    return Capacity(
        gpu_class=node.gpu_class, arch="", card_count=count, card_total=total,
        card_budget=(base,) * count, source="declared",
    ), ""


def bind(spec: ModelSpec, node: Node, capacity: Capacity, *, remote: bool) -> ModelSpec:
    """The spec with its checkpoint metadata bound.

    Raises:
        FileNotFoundError: no config.json from the cache, the node or the Hub.
    """
    if spec.metadata is not None:
        return spec
    path = f"{node.models_root}/{spec.dir}"
    on_node = remote and capacity.checkpoints is not None and spec.dir in capacity.checkpoints
    weight = spec.weight_override
    if weight is None and on_node:
        weight = model_metadata.measure_weight_bytes(node.host, path)
    if spec.is_omni:
        if not weight:
            raise FileNotFoundError(f"{spec.id}: declare `weight` in models.yaml or download it first")
        return spec.bind(model_metadata.image_metadata(spec.id, weight))
    metadata = model_metadata.fetch(
        spec.hf_repo,
        probe_host=node.host if on_node else None,
        probe_path=f"{path}/config.json" if on_node else None,
        on_disk_weight_bytes=weight,
        hub=True,
    )
    return spec.bind(metadata)


def evaluate(node: Node, capacity: Capacity, bound: dict[str, ModelSpec],
             failed: dict[str, str], *, weights_required: bool = True) -> NodeFit:
    """Charge every instance of ``node`` on its cards. Missing weights fail it, or
    are a note when not ``weights_required`` (a plan checked before the download)."""
    fit = NodeFit(node=node, capacity=capacity, card_use=[0] * capacity.card_count)
    fit.notes.extend(capacity.notes)
    for inst in node.instances:
        # Unpinned: cards 0..tp-1, as vLLM takes them with every card visible
        cards = inst.cards or tuple(range(inst.tensor_parallel))
        row = Row(instance=inst, cards=cards, running=inst.container in capacity.running)
        fit.rows.append(row)
        spec = bound.get(inst.model.id)
        if spec is None:
            row.problems.append(failed.get(inst.model.id, "no metadata"))
            continue
        if not spec.serves_class(capacity.gpu_class):
            row.problems.append(f"needs a {' or '.join(spec.gpu_classes)} card, not {capacity.gpu_class}")
        if not spec.runs_on(capacity.arch):
            row.problems.append(f"does not run on {capacity.arch}")
        if inst.tensor_parallel > capacity.card_count or any(c >= capacity.card_count for c in cards):
            row.problems.append(f"needs cards {list(cards)}; the node has {capacity.card_count}")
            continue
        if capacity.checkpoints is not None and spec.dir not in capacity.checkpoints:
            if weights_required:
                row.problems.append(f"weights missing or incomplete: {node.models_root}/{spec.dir} "
                                    f"(setup.sh nodes download --node {node.id})")
            else:
                row.notes.append(f"weights not downloaded yet: {node.models_root}/{spec.dir} "
                                 f"(setup.sh nodes download, or setup.sh all, before apply)")
        if not inst.cards and capacity.card_count > 1:
            row.notes.append(f"no `cards`: takes card{'s' if len(cards) > 1 else ''} "
                             f"{', '.join(map(str, cards))}")

        row.max_len = 0 if spec.is_omni else (inst.max_len or spec.max_len)
        native = spec.metadata.native_ctx if spec.metadata else 0
        if native and row.max_len > native:
            row.problems.append(f"max_len {row.max_len} is above the native {native}")
        row.sessions = inst.concurrent_sessions or spec.concurrent_sessions
        row.need = sizing.per_card_need(
            spec, max_len=row.max_len, sessions=row.sessions,
            tp=inst.tensor_parallel, card_bytes=capacity.card_total,
            args=launch_args(spec, inst, capacity.gpu_class))
        if spec.is_omni:
            row.charge = row.need
        else:
            row.suggested = sizing.gpu_util_for(row.need, capacity.card_total)
            declared = inst.gpu_util if inst.gpu_util is not None else spec.util_for(capacity.gpu_class)
            row.gpu_util = declared if declared is not None else row.suggested
            row.charge = math.ceil(row.gpu_util * capacity.card_total)
            # vLLM refuses to start without KV for one max_len sequence
            floor = sizing.per_card_need(
                spec, max_len=row.max_len, sessions=1, tp=inst.tensor_parallel,
                card_bytes=capacity.card_total, args=launch_args(spec, inst, capacity.gpu_class))
            if declared is not None and row.charge < floor:
                row.problems.append(
                    f"gpu_util {declared:.2f} holds {row.charge / GB:.1f} GiB; weights, activation and "
                    f"one {row.max_len // 1024}K sequence need {floor / GB:.1f} GiB "
                    f"({sizing.gpu_util_for(floor, capacity.card_total):.2f}) — vLLM would not start")
            elif declared is not None and row.charge < row.need:
                row.notes.append(
                    f"gpu_util {declared:.2f} holds {row.charge / GB:.1f} GiB; the estimate for "
                    f"{row.max_len // 1024}K x {row.sessions} sessions is {row.need / GB:.1f} GiB "
                    f"({row.suggested:.2f}) — vLLM serves fewer concurrent sequences")
        for c in cards:
            fit.card_use[c] += row.charge

    for c, used in enumerate(fit.card_use):
        budget = capacity.card_budget[c]
        if used > budget:
            fit.problems.append(
                f"card {c}: {used / GB:.1f} GiB charged, {budget / GB:.1f} GiB available")
    return fit


def check_node(node: Node, *, offline: bool, weights_required: bool = True) -> NodeFit:
    """Probe (or read the declared) capacity, bind the node's models and charge them."""
    capacity, error = declared_capacity(node) if offline else probed_capacity(node)
    if capacity is None:
        return NodeFit(node=node, capacity=None, problems=[error])
    bound: dict[str, ModelSpec] = {}
    failed: dict[str, str] = {}
    for inst in node.instances:
        spec = inst.model
        if spec.id in bound or spec.id in failed:
            continue
        try:
            bound[spec.id] = bind(spec, node, capacity, remote=not offline)
        except FileNotFoundError as e:
            failed[spec.id] = str(e)
    return evaluate(node, capacity, bound, failed, weights_required=weights_required)
