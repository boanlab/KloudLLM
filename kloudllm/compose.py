"""A node's compose file, rendered from its checked instances.

One service per instance (``kloudllm-<name>``) on ``VLLM_IMAGE`` or ``VLLM_OMNI_IMAGE``;
images and keys come from the node's .env. Port 8000 inside, the instance port outside.
"""

from __future__ import annotations

from typing import Optional

import yaml

from kloudllm.fit import NodeFit, Row, launch_args
from kloudllm.nodes import CONTAINER_PREFIX, NODE_PROJECT, Node

VLLM_IMAGE = "${VLLM_IMAGE:-kloudllm-vllm:local}"
OMNI_IMAGE = "${VLLM_OMNI_IMAGE:-vllm/vllm-omni:v0.30.0}"
CONTAINER_PORT = 8000

_LOGGING = {"driver": "json-file", "options": {"max-size": "50m", "max-file": "5"}}


def _literal(value: str) -> str:
    """A value compose must not interpolate."""
    return str(value).replace("$", "$$")


def _command(row: Row, gpu_class: str) -> list[str]:
    inst, spec = row.instance, row.instance.model
    own = launch_args(spec, inst, gpu_class)
    if spec.is_omni:
        base = ["serve", "/model", "--omni", "--host", "0.0.0.0", "--port", str(CONTAINER_PORT),
                "--served-model-name", spec.served_name]
        return base + [_literal(a) for a in own]
    # image entrypoint is `vllm serve`; the model is its positional argument
    base = ["/model", "--served-model-name", spec.served_name,
            "--host", "0.0.0.0", "--port", str(CONTAINER_PORT)]
    if spec.is_pooling:
        base += ["--runner", "pooling"]
    base += ["--max-model-len", str(row.max_len),
             "--gpu-memory-utilization", f"{row.gpu_util:.2f}",
             "--tensor-parallel-size", str(inst.tensor_parallel)]
    return base + [_literal(a) for a in own]


def _service(node: Node, row: Row, *, gpu_class: str, prefix: str, port_offset: int) -> dict:
    inst, spec = row.instance, row.instance.model
    devices = ",".join(str(c) for c in inst.cards) if inst.cards else "all"
    reservation: dict = {"driver": "nvidia", "capabilities": ["gpu"]}
    if inst.cards:
        reservation["device_ids"] = [str(c) for c in inst.cards]
    else:
        reservation["count"] = "all"
    env = {
        "HF_TOKEN": "${HF_TOKEN:-}",
        # vLLM --api-key: required on /v1, not on /health or /metrics
        "VLLM_API_KEY": "${NODE_API_KEY:-}",
        "NVIDIA_VISIBLE_DEVICES": devices,
    }
    env.update({k: _literal(v) for k, v in {**spec.env, **inst.env}.items()})
    service = {
        "container_name": f"{prefix}{inst.name}",
        "image": OMNI_IMAGE if spec.is_omni else VLLM_IMAGE,
        "restart": "unless-stopped",
        "ipc": "host",
        "logging": _LOGGING,
        "command": _command(row, gpu_class),
        "volumes": [f"{node.models_root}/{spec.dir}:/model:ro"],
        "ports": [f"{inst.port + port_offset}:{CONTAINER_PORT}"],
        "environment": env,
        "deploy": {"resources": {"reservations": {"devices": [reservation]}}},
        "healthcheck": {
            "test": ["CMD-SHELL", f"curl -fs http://localhost:{CONTAINER_PORT}/health || exit 1"],
            "interval": "30s",
            "timeout": "5s",
            "retries": 5,
            "start_period": f"{spec.start_period}s",
        },
    }
    if spec.is_omni:
        service["entrypoint"] = ["vllm"]
    return service


def render(fit: NodeFit, *, project: str = NODE_PROJECT, prefix: str = CONTAINER_PREFIX,
           port_offset: int = 0, only: Optional[set[str]] = None) -> str:
    """Compose YAML for the node's instances (``only``: those names)."""
    services = {}
    # the class the check sized with: probed, else declared in nodes.yaml
    gpu_class = fit.capacity.gpu_class if fit.capacity else fit.node.gpu_class
    for row in fit.rows:
        if only is not None and row.instance.name not in only:
            continue
        if not row.instance.model.is_omni and (row.gpu_util is None or not row.max_len):
            raise ValueError(f"{row.instance.name}: no gpu_util or max_len — the check did not size it")
        services[row.instance.name] = _service(fit.node, row, gpu_class=gpu_class,
                                               prefix=prefix, port_offset=port_offset)
    header = (f"# Rendered by `python3 -m kloudllm` for node {fit.node.id} ({fit.node.host}) "
              "from nodes.yaml and models.yaml.\n# Do not edit: the next apply rewrites it.\n")
    return header + yaml.safe_dump({"name": project, "services": services},
                                   sort_keys=False, allow_unicode=True, width=1000)
