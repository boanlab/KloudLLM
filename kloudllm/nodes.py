"""nodes.yaml loader: which models run on which GPU node, and how."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from kloudllm.catalog import GPU_CLASSES, ModelSpec, check_gpu_util, parse_size
from kloudllm.inventory import node_ids_for_hosts

DEFAULT_REMOTE_DIR = "KloudLLM"
DEFAULT_MODELS_ROOT = "/var/lib/vllm/models"

#: Compose project of the model containers on a node, and of the live dry-run
NODE_PROJECT = "kloudllm-node"
CHECK_PROJECT = "kloudllm-check"
#: Container name prefix of every model container this project runs
CONTAINER_PREFIX = "kloudllm-"

_NAME = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
_INSTANCE_FIELDS = {
    "id", "name", "port", "cards", "max_len", "gpu_util", "tensor_parallel",
    "concurrent_sessions", "args", "env",
}
_DEFAULT_FIELDS = frozenset({"remote_dir", "models_root", "gpu_exporter"})
_NODE_FIELDS = {
    "host", "address", "gpu", "cards", "card_memory", "models", "hold",
    "gpu_exporter", "remote_dir", "models_root",
}


@dataclass(frozen=True)
class Instance:
    """One model server on a node."""

    model: ModelSpec
    name: str
    port: int
    cards: tuple[int, ...] = ()
    max_len: int = 0
    gpu_util: Optional[float] = None
    tensor_parallel: int = 1
    concurrent_sessions: int = 0
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)

    @property
    def container(self) -> str:
        return f"{CONTAINER_PREFIX}{self.name}"


@dataclass(frozen=True)
class Node:
    id: str
    host: str
    #: Address LiteLLM and the metrics shim call; the SSH host without user@ by default
    address: str
    instances: tuple[Instance, ...] = ()
    #: Card class; "" until probed
    gpu_class: str = ""
    #: For the offline estimate: cards and memory per card
    card_count: int = 0
    card_memory: int = 0
    #: Listed for metrics and inventory only: nothing is checked, started or stopped
    hold: bool = False
    gpu_exporter: bool = True
    remote_dir: str = DEFAULT_REMOTE_DIR
    models_root: str = DEFAULT_MODELS_ROOT

    def url(self, instance: Instance) -> str:
        return f"http://{self.address}:{instance.port}"


@dataclass(frozen=True)
class Cluster:
    nodes: tuple[Node, ...]

    def node(self, key: str) -> Node:
        """A node by id, SSH target or host."""
        for n in self.nodes:
            if key in (n.id, n.host, n.host.rpartition("@")[2], n.address):
                return n
        raise KeyError(f"no node {key!r} in nodes.yaml ({', '.join(n.id for n in self.nodes)})")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-.")


def _instance(where: str, entry: Any, catalog: dict[str, ModelSpec]) -> dict:
    if isinstance(entry, str):
        entry = {"id": entry}
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: a model entry is an id or a mapping")
    foreign = sorted(set(entry) - _INSTANCE_FIELDS)
    if foreign:
        raise ValueError(f"{where}: unknown fields {', '.join(foreign)}")
    model_id = str(entry.get("id") or "").strip()
    if model_id not in catalog:
        raise ValueError(f"{where}: {model_id or '(no id)'} is not in models.yaml")
    return entry


def _build_instances(where: str, entries: list, catalog: dict[str, ModelSpec]) -> tuple[Instance, ...]:
    out: list[Instance] = []
    names: set[str] = set()
    ports: dict[int, str] = {}
    seen: dict[str, int] = {}
    for raw in entries:
        entry = _instance(where, raw, catalog)
        spec = catalog[str(entry["id"]).strip()]
        seen[spec.id] = seen.get(spec.id, 0) + 1
        name = str(entry.get("name") or "").strip() or (
            _slug(spec.id) if seen[spec.id] == 1 else f"{_slug(spec.id)}-{seen[spec.id]}")
        if not _NAME.match(name):
            raise ValueError(f"{where}: instance name {name!r} (lowercase, digits, . -)")
        if name in names:
            raise ValueError(f"{where}: two instances named {name}; give one a `name`")
        names.add(name)
        port = int(entry.get("port") or spec.port)
        if port in ports:
            raise ValueError(f"{where}: {name} and {ports[port]} both take port {port}; give one a `port`")
        ports[port] = name
        cards = tuple(int(c) for c in (entry.get("cards") or ()))
        if any(c < 0 for c in cards) or len(set(cards)) != len(cards):
            raise ValueError(f"{where}: {name}: cards are distinct CUDA ordinals, not {list(cards)}")
        tp = max(1, int(entry.get("tensor_parallel") or spec.tensor_parallel))
        if cards and len(cards) != tp:
            raise ValueError(f"{where}: {name}: {len(cards)} cards for tensor_parallel {tp}")
        out.append(Instance(
            model=spec,
            name=name,
            port=port,
            cards=cards,
            max_len=int(entry.get("max_len") or 0),
            gpu_util=check_gpu_util(f"{where}: {name}", entry.get("gpu_util")),
            tensor_parallel=tp,
            concurrent_sessions=int(entry.get("concurrent_sessions") or 0),
            args=tuple(str(a) for a in (entry.get("args") or ())),
            env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
        ))
    return tuple(out)


_LOOPBACK = re.compile(r"^(localhost|127\.\d+\.\d+\.\d+|::1|\[::1\])$", re.IGNORECASE)


def _address(host: str, n: dict) -> str:
    """Where the gateway containers reach the node; loopback would be their own."""
    address = str(n.get("address") or host.rpartition("@")[2]).strip()
    if _LOOPBACK.match(address):
        raise ValueError(f"nodes.yaml: {host}: address {address!r} is loopback, which inside "
                         "the gateway containers is the container itself — set address: "
                         "to the node's LAN IP")
    return address


def _remote_dir(host: str, value: str) -> str:
    """Checkout on the node, relative to the SSH user's home or absolute; rsync --delete target.

    Refused: empty, ``~``, ``..``, the home itself, and an absolute path of one
    level (``/opt``) or a home directory (``/home/<user>``)."""
    parts = Path(value).parts
    shallow = value.startswith("/") and (
        len(parts) < 3 or (parts[1] == "home" and len(parts) == 3))
    if (not value.strip() or value.startswith("~") or ".." in parts or shallow
            or Path(value) in (Path("."), Path("/"))):
        raise ValueError(f"nodes.yaml: {host}: remote_dir {value!r} must be a dedicated "
                         "directory (e.g. KloudLLM or /opt/kloudllm)")
    return value


def load(path: Path | str, catalog: dict[str, ModelSpec]) -> Cluster:
    """Read nodes.yaml against the catalogue.

    Raises:
        ValueError: a malformed node or instance.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("nodes.yaml: expected `defaults:` and `nodes:` at the top")
    foreign = sorted(set(data) - {"defaults", "nodes"})
    if foreign:
        raise ValueError(f"nodes.yaml: unknown top-level fields {', '.join(map(str, foreign))} "
                         "(defaults, nodes)")
    defaults = data.get("defaults") or {}
    foreign = sorted(set(defaults) - _DEFAULT_FIELDS)
    if foreign:
        raise ValueError(f"nodes.yaml: defaults: unknown fields {', '.join(map(str, foreign))} "
                         f"({', '.join(sorted(_DEFAULT_FIELDS))})")
    entries = data.get("nodes") or []
    hosts = []
    for i, n in enumerate(entries):
        if not isinstance(n, dict) or not str(n.get("host") or "").strip():
            raise ValueError(f"nodes.yaml: node #{i + 1} has no host")
        foreign = sorted(set(n) - _NODE_FIELDS)
        if foreign:
            raise ValueError(f"nodes.yaml: {n['host']}: unknown fields {', '.join(foreign)}")
        hosts.append(str(n["host"]).strip())
    ids = {host: nid for nid, host in node_ids_for_hosts(hosts).items()}
    nodes = []
    for n, host in zip(entries, hosts, strict=True):
        gpu = str(n.get("gpu") or "").strip().lower()
        if gpu and gpu not in GPU_CLASSES:
            raise ValueError(f"nodes.yaml: {host}: gpu {gpu!r} is not one of {', '.join(GPU_CLASSES)}")
        instances = _build_instances(f"nodes.yaml: {host}", n.get("models") or [], catalog)
        card_count = int(n.get("cards") or 0)
        if card_count:
            for inst in instances:
                bad = [c for c in inst.cards if c >= card_count]
                if bad or inst.tensor_parallel > card_count:
                    raise ValueError(f"nodes.yaml: {host}: {inst.name} needs cards the node "
                                     f"does not have ({card_count} declared)")
        nodes.append(Node(
            id=ids[host],
            host=host,
            address=_address(host, n),
            instances=instances,
            gpu_class=gpu,
            card_count=card_count,
            card_memory=parse_size(n["card_memory"]) if n.get("card_memory") else 0,
            hold=bool(n.get("hold")),
            gpu_exporter=bool(n.get("gpu_exporter", defaults.get("gpu_exporter", True))),
            remote_dir=_remote_dir(host, str(n.get("remote_dir") or defaults.get("remote_dir")
                                             or DEFAULT_REMOTE_DIR)),
            models_root=str(n.get("models_root") or defaults.get("models_root") or DEFAULT_MODELS_ROOT),
        ))
    return Cluster(nodes=tuple(nodes))
