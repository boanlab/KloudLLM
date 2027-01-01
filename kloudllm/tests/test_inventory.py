"""Node probe: a faulted GPU takes the node out of placement (no SSH)."""

from __future__ import annotations

import pytest

from kloudllm import fit, inventory
from kloudllm.nodes import Node


def _fake_ssh(recovery: str):
    def ssh(host, cmd, **_):
        if "gpu_recovery_action" in cmd:
            return 0, recovery, ""
        if "memory.total" in cmd:
            return 0, "124000\n", ""
        if "--query-gpu=name" in cmd:
            return 0, "NVIDIA GB10\n", ""
        if "nvidia-smi -L" in cmd:
            return 0, "1\n", ""
        if cmd == "uname -m":
            return 0, "aarch64\n", ""
        return 0, "", ""
    return ssh


@pytest.mark.parametrize("recovery", ["0, None\n", "0, [N/A]\n", ""])
def test_healthy_card_is_alive(monkeypatch, recovery):
    monkeypatch.setattr(inventory, "_ssh", _fake_ssh(recovery))
    probe = inventory.probe_node("254", "ops@10.0.0.254")
    assert probe.alive
    assert not any(e.startswith(inventory.GPU_RESET) for e in probe.raw_errors)


def test_card_needing_reset_is_skipped(monkeypatch):
    monkeypatch.setattr(inventory, "_ssh", _fake_ssh("0, Reset\n"))
    probe = inventory.probe_node("254", "ops@10.0.0.254")
    assert not probe.alive
    assert probe.raw_errors[0].startswith(inventory.GPU_RESET)
    assert "card 0" in probe.raw_errors[0] and "reboot" in probe.raw_errors[0]


def test_capacity_names_the_fault(monkeypatch):
    monkeypatch.setattr(inventory, "_ssh", _fake_ssh("0, Reset\n"))
    node = Node(id="254", host="ops@10.0.0.254", address="10.0.0.254")
    capacity, error = fit.probed_capacity(node)
    assert capacity is None
    assert error.startswith(inventory.GPU_RESET) and "no answer" not in error
