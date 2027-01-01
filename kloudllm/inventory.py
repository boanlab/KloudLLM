"""Node probing over SSH: containers, GPUs, architecture, checkpoints."""

from __future__ import annotations

import shlex
import subprocess
import time
from dataclasses import dataclass
from typing import Optional, Sequence

from kloudllm.types import GB, NodeSpec

#: OS share on a unified-memory node
_UNIFIED_RESERVE_BYTES: int = 12 * GB

#: Same as nodes.CONTAINER_PREFIX
MANAGED_PREFIX: str = "kloudllm-"


@dataclass(frozen=True)
class NodeProbe:
    spec: NodeSpec
    #: Both containers and memory read
    alive: bool
    running_containers: frozenset[str] = frozenset()
    raw_errors: tuple[str, ...] = ()


#: ssh's own failure exit status
SSH_FAILED: int = 255

#: Attempts per command on SSH failure
SSH_ATTEMPTS: int = 3


def _ssh(host: str, cmd: str, *, timeout: int = 6,
         attempts: int = SSH_ATTEMPTS) -> tuple[int, str, str]:
    """(rc, stdout, stderr), retried on connection failure; never raises."""
    for attempt in range(attempts):
        if attempt:
            time.sleep(attempt)
        try:
            r = subprocess.run(
                ["ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                 "-o", f"ConnectTimeout={timeout}",
                 "-o", "LogLevel=ERROR",
                 host, cmd],
                capture_output=True, text=True, timeout=timeout + 5,
            )
        except subprocess.TimeoutExpired:
            return 124, "", f"timeout after {timeout}s"
        except OSError as e:
            return 1, "", str(e)
        if r.returncode != SSH_FAILED:
            break
    return r.returncode, r.stdout, r.stderr


def _probe_running_containers(host: str) -> Optional[set[str]]:
    """Running container names; None when ``docker ps`` could not be run."""
    rc, out, _ = _ssh(host, 'docker ps --format "{{.Names}}"')
    if rc != 0:
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def _probe_checkpoints(host: str, models_root: str) -> Optional[frozenset[str]]:
    """Complete checkpoint directories under ``models_root``; None if unreadable."""
    rc, out, _ = _ssh(
        host,
        f"for d in {shlex.quote(models_root)}/*/; do "
        '{ [ -f "$d/config.json" ] || [ -f "$d/model_index.json" ]; } '
        '&& [ ! -e "$d/.kloudllm-downloading" ] && basename "$d"; done; true',
    )
    if rc != 0:
        return None
    return frozenset(line.strip() for line in out.splitlines() if line.strip())


#: Card outside the supported classes
UNSUPPORTED_GPU_CLASS: str = "unsupported"


def _classify_gpu_name(name: str) -> str:
    """Card class from the GPU name, as lib.sh::detect_gpu_class."""
    name = (name or "").lower()
    if "gb10" in name:
        return "gb10"
    if "blackwell" in name and "6000" in name:
        return "pro6000"
    if "blackwell" in name and "5000" in name:
        return "pro5000"
    if "5090" in name:
        return "rtx5090"
    return UNSUPPORTED_GPU_CLASS if name.strip() else "unknown"


#: Per GPU process: container name (or -), MiB, card ordinal
_VRAM_BY_OWNER = r"""
map=$(docker ps --no-trunc --format '{{.ID}} {{.Names}}' 2>/dev/null)
cards=$(nvidia-smi --query-gpu=index,gpu_uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null |
while IFS=, read -r pid mem uuid; do
  pid=$(echo "$pid" | tr -d ' '); mem=$(echo "$mem" | tr -d ' '); uuid=$(echo "$uuid" | tr -d ' ')
  [ -n "$pid" ] || continue
  cid=$(sed -n 's|.*docker-\([0-9a-f]*\)\.scope.*|\1|p' "/proc/$pid/cgroup" 2>/dev/null | head -1)
  name=$(echo "$map" | awk -v c="$cid" 'c != "" && $1 == c {print $2; exit}')
  card=$(echo "$cards" | awk -F, -v u="$uuid" '$2 == u {print $1; exit}')
  echo "${name:--} ${mem} ${card:-0}"
done
"""


def _probe_foreign_vram(host: str, managed: frozenset) -> dict[int, int]:
    """GPU bytes held outside ``managed``, by card ordinal."""
    code, out, _ = _ssh(host, _VRAM_BY_OWNER, timeout=10)
    if code != 0 or not out.strip():
        return {}
    by_card: dict[int, int] = {}
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        name, mib = parts[0], int(parts[1])
        card = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
        if name not in managed:
            by_card[card] = by_card.get(card, 0) + mib * 1024 * 1024
    return by_card


def _probe_gpu_class(host: str) -> str:
    rc, out, _ = _ssh(host, "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1")
    return _classify_gpu_name(out or "")


#: Error marker for a card the driver has taken out of service
GPU_RESET = "GPU reset required"

#: gpu_recovery_action values that mean the card works
_RECOVERY_OK = {"none", "n/a", "[n/a]", "[not supported]", ""}


def _probe_gpu_recovery(host: str) -> list[str]:
    """GPU_RESET errors for cards the driver wants reset (after an Xid); [] if unknown."""
    rc, out, _ = _ssh(host, "nvidia-smi --query-gpu=index,gpu_recovery_action "
                            "--format=csv,noheader 2>/dev/null")
    if rc != 0:
        return []  # older driver: field unsupported
    faults = []
    for line in out.splitlines():
        index, _, action = (p.strip() for p in line.partition(","))
        if action.lower() not in _RECOVERY_OK:
            faults.append(f"{GPU_RESET}: card {index} recovery action '{action}' "
                          "(nvidia-smi -q, dmesg | grep Xid) — reboot the node")
    return faults


def _probe_arch(host: str) -> str:
    """"amd64" | "arm64" | "" on probe failure."""
    rc, out, _ = _ssh(host, "uname -m")
    m = (out or "").strip().lower()
    if m in ("x86_64", "amd64"):
        return "amd64"
    if m in ("aarch64", "arm64"):
        return "arm64"
    return ""


def _probe_gpu_count(host: str) -> int:
    """GPU count; 1 on failure."""
    rc, out, _ = _ssh(host, "nvidia-smi -L 2>/dev/null | grep -c '^GPU'")
    if rc == 0 and out.strip().isdigit():
        return max(1, int(out.strip()))
    return 1


def _probe_card_sizes(host: str) -> tuple[tuple[int, ...], bool]:
    """(bytes per card, is_unified): nvidia-smi, else /proc/meminfo on unified memory (GB10)."""
    rc, out, _ = _ssh(host, "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null")
    if rc == 0:
        sizes = tuple(
            int(line.strip()) * 1024 * 1024            # MiB → B
            for line in out.splitlines() if line.strip().isdigit()
        )
        if sizes:
            return sizes, False
    # Unreachable: no meminfo fallback
    if rc in (SSH_FAILED, 124):
        return (), False
    rc, out, _ = _ssh(host, "awk '/^MemTotal:/ {print $2}' /proc/meminfo")
    if rc == 0 and out.strip().isdigit():
        return (int(out.strip()) * 1024,), True        # kB → B
    return (), False


def probe_node(node_id: str, host: str, *, models_root: Optional[str] = None) -> NodeProbe:
    """Node probe, repeated once if it answers but looks dead."""
    probe = _probe_node_once(node_id, host, models_root=models_root)
    # SSH failures already retried in _ssh
    if not probe.alive and UNREACHABLE not in probe.raw_errors:
        probe = _probe_node_once(node_id, host, models_root=models_root)
    return probe


#: Error marker for SSH connection failure
UNREACHABLE = "unreachable over SSH"


def _probe_node_once(node_id: str, host: str, *, models_root: Optional[str] = None) -> NodeProbe:
    # Connection test first: one timeout per dead node
    rc, _, err = _ssh(host, "true", attempts=2)
    if rc == SSH_FAILED or rc == 124:
        detail = (err or "").strip().splitlines()[-1:] or [""]
        return NodeProbe(spec=NodeSpec(node_id=node_id, hostname=host, gpu_class="unknown",
                                       total_vram_bytes=0),
                         alive=False, raw_errors=(UNREACHABLE, *filter(None, detail)))
    errors: list[str] = []
    listed = _probe_running_containers(host)
    if listed is None:
        errors.append("docker ps failed")
    running = listed or set()

    card_sizes, unified = _probe_card_sizes(host)
    gpu_class = _probe_gpu_class(host)
    # Unified memory only on GB10
    if unified and gpu_class not in ("gb10", "unknown"):
        errors.append(f"{gpu_class} reported no card memory")
        card_sizes, unified = (), False
    gpu_count = _probe_gpu_count(host)
    if card_sizes and len(card_sizes) != gpu_count and not unified:
        gpu_count = len(card_sizes)
    # Sized by the smallest card
    total_vram = min(card_sizes) if card_sizes else 0
    arch = _probe_arch(host)
    alive = listed is not None and total_vram > 0
    if listed is not None and not total_vram:
        errors.append("GPU memory could not be read")
    # A faulted card fails every CUDA context: no instance would start
    faults = _probe_gpu_recovery(host)
    if faults:
        errors[:0] = faults
        alive = False

    usable = max(0, total_vram - _UNIFIED_RESERVE_BYTES) if unified and total_vram else None
    if card_sizes and len(set(card_sizes)) > 1:
        errors.append(
            "mixed card sizes ("
            + ", ".join(f"{s / GB:.0f}G" for s in card_sizes)
            + f") — sized by the smallest, so {sum(card_sizes) / GB:.0f}G of "
            "capacity is not all usable"
        )

    managed = frozenset(c for c in running if c.startswith(MANAGED_PREFIX))
    by_card = _probe_foreign_vram(host, managed)
    foreign_by_card = tuple(by_card.get(i, 0) for i in range(max(1, gpu_count)))

    spec = NodeSpec(
        node_id=node_id,
        hostname=host,
        gpu_class=gpu_class,
        total_vram_bytes=total_vram,
        usable_vram_bytes=usable,
        gpu_count=gpu_count,
        foreign_vram_by_card=foreign_by_card,
        arch=arch,
        checkpoints=(
            _probe_checkpoints(host, models_root) if models_root else None
        ),
    )
    return NodeProbe(
        spec=spec,
        alive=alive,
        running_containers=frozenset(running),
        raw_errors=tuple(errors),
    )


def node_id_from_host(host: str) -> str:
    """Short identifier from an SSH target: last IPv4 octet, else first hostname label."""
    bare = host.split("@")[-1]
    parts = bare.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts):
        return parts[-1]
    return parts[0]


def node_ids_for_hosts(hosts: Sequence[str]) -> dict[str, str]:
    """Node id to SSH target; a shared short id falls back to the bare host."""
    short = [node_id_from_host(h) for h in hosts]
    out: dict[str, str] = {}
    for host, sid in zip(hosts, short, strict=True):
        nid = sid if short.count(sid) == 1 else host.split("@")[-1]
        if nid in out:
            raise ValueError(f"nodes.yaml lists {host} twice")
        out[nid] = host
    return out
