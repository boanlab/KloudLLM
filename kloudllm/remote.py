"""Node work over SSH.

apply   write ``<remote_dir>/compose.node.yml`` and NODE_API_KEY, ``compose up``, wait for /health
live    start the instances under project ``kloudllm-check`` on offset ports, read the
        KV cache vLLM sized, send one small request each, then remove them
"""

from __future__ import annotations

import io
import json
import re
import shlex
import struct
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from kloudllm import compose
from kloudllm.fit import NodeFit, Row, probed_capacity
from kloudllm.nodes import CHECK_PROJECT, CONTAINER_PREFIX, NODE_PROJECT, Node

COMPOSE_FILE = "compose.node.yml"
CHECK_FILE = "compose.check.yml"
CHECK_PREFIX = f"{CONTAINER_PREFIX}check-"
#: Live dry-run host port offset above the instance ports
CHECK_PORT_OFFSET = 10000
#: vLLM containers outside this project that may hold model ports or cards
OTHER_VLLM_PREFIXES = ("vllm-", "omni-")

Log = Callable[[str], None]


def ssh(host: str, command: str, *, stdin: Optional[str] = None,
        timeout: int = 120) -> tuple[int, str]:
    """(exit status, stdout and stderr) of a command on ``host``; never raises."""
    try:
        r = subprocess.run(
            ["ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             "-o", "LogLevel=ERROR", host, command],
            input=stdin, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout}s"
    except OSError as e:
        return 1, str(e)
    return r.returncode, (r.stdout + r.stderr).strip()


def _in_dir(node: Node, command: str) -> str:
    return f"mkdir -p {shlex.quote(node.remote_dir)} && cd {shlex.quote(node.remote_dir)} && {command}"


def _set_env_key(key: str) -> str:
    """Shell that sets KEY=<stdin> in ./.env, kept 0600; the value never enters argv."""
    return (f"umask 077 && touch .env && chmod 600 .env && "
            f"{{ grep -v '^{key}=' .env > .env.tmp || true; }} && "
            f"{{ printf '{key}='; cat; echo; }} >> .env.tmp && mv .env.tmp .env")


def _http(url: str, *, body: Optional[bytes] = None, headers: Optional[dict] = None,
          timeout: float = 10) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read() or b""
    except (urllib.error.URLError, OSError, ValueError):
        return 0, b""


def wait_healthy(urls: dict[str, str], deadline: float, log: Log,
                 dead: Optional[Callable[[], set[str]]] = None) -> dict[str, Optional[float]]:
    """Seconds each name's /health took to answer 200; None for those that never did."""
    started = time.monotonic()
    ready: dict[str, Optional[float]] = {name: None for name in urls}
    while time.monotonic() < deadline:
        for name, url in urls.items():
            if ready[name] is None and _http(f"{url}/health", timeout=3)[0] == 200:
                ready[name] = time.monotonic() - started
                log(f"  {name}: healthy after {ready[name]:.0f}s")
        pending = [n for n, t in ready.items() if t is None]
        if not pending:
            break
        if dead is not None and set(pending) <= dead():
            break
        time.sleep(10)
    return ready


# ───────────────────────── apply ─────────────────────────

@dataclass
class ApplyResult:
    node: Node
    ok: bool
    healthy: dict[str, Optional[float]] = field(default_factory=dict)
    error: str = ""


def other_vllm_containers(fit: NodeFit) -> list[str]:
    running = fit.capacity.running if fit.capacity else frozenset()
    return sorted(c for c in running if c.startswith(OTHER_VLLM_PREFIXES))


def apply(fit: NodeFit, *, api_key: str, wait: Optional[int], log: Log) -> ApplyResult:
    """Write the node's compose file and bring its instances to it."""
    node = fit.node
    if fit.capacity is None:
        return ApplyResult(node, False, error="the node was not read; nothing applied")
    text = compose.render(fit)
    rc, out = ssh(node.host, _in_dir(node, f"cat > {COMPOSE_FILE}"), stdin=text)
    if rc != 0:
        return ApplyResult(node, False, error=f"writing {COMPOSE_FILE}: {out}")
    rc, out = ssh(node.host, _in_dir(node, _set_env_key("NODE_API_KEY")), stdin=api_key)
    if rc != 0:
        return ApplyResult(node, False, error=f"writing NODE_API_KEY to .env: {out}")
    # no instances left: `up` refuses an empty file, `down` removes the old ones.
    # --pull missing: an image changed in the node's .env is fetched; the locally
    # built kloudllm-vllm:local is never pulled while present
    up = (f"docker compose -p {NODE_PROJECT} -f {COMPOSE_FILE} "
          + ("up -d --remove-orphans --pull missing" if fit.rows else "down --remove-orphans"))
    log(f"  {node.id}: {up}")
    rc, out = ssh(node.host, _in_dir(node, up), timeout=900)
    if rc != 0:
        hint = (" — images missing: ./scripts/setup.sh nodes install --node " + node.id
                if any(s in out for s in ("No such image", "pull access denied")) else "")
        return ApplyResult(node, False, error=f"compose up: {out[-2000:]}{hint}")
    if not fit.rows:
        return ApplyResult(node, True)
    if wait is None:
        wait = max(r.instance.model.start_period for r in fit.rows) + 120
    deadline = time.monotonic() + wait
    urls = {r.instance.name: node.url(r.instance) for r in fit.rows}
    healthy = wait_healthy(urls, deadline, log)
    missing = [n for n, t in healthy.items() if t is None]
    return ApplyResult(node, not missing, healthy,
                       error=f"not healthy in time: {', '.join(missing)}" if missing else "")


# ───────────────────────── live dry-run ─────────────────────────

@dataclass
class LiveRow:
    name: str
    healthy_after: Optional[float] = None
    #: KV cache size in tokens (vllm:cache_config_info)
    kv_tokens: Optional[int] = None
    #: Full-length sequences that fit at once
    concurrency: Optional[float] = None
    request: str = ""
    error: str = ""
    log_tail: str = ""


@dataclass
class LiveResult:
    node: Node
    target: Node
    rows: list[LiveRow] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and all(r.healthy_after is not None and not r.error for r in self.rows)


_CACHE_INFO = re.compile(r"^vllm:cache_config_info\{([^}]*)\}", re.M)
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def kv_tokens(metrics: str) -> Optional[int]:
    """KV cache size in tokens from vLLM's /metrics; None when it is not reported."""
    m = _CACHE_INFO.search(metrics or "")
    if not m:
        return None
    labels = dict(_LABEL.findall(m.group(1)))
    try:
        return int(labels["num_gpu_blocks"]) * int(labels["block_size"])
    except (KeyError, ValueError):
        return None


def _silence_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<h", 0) * int(rate * seconds))
    return buf.getvalue()


def _multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (fname, data, mime) in files.items():
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; '
                  f'filename="{fname}"\r\nContent-Type: {mime}\r\n\r\n'.encode())
        out.write(data + b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def smoke_request(row: Row, url: str, api_key: str) -> str:
    """One small request on the instance's API: "ok ..." or the failure."""
    spec = row.instance.model
    auth = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    js = {**auth, "Content-Type": "application/json"}
    name = spec.served_name
    if spec.api == "chat":
        path, body, headers = "/v1/chat/completions", json.dumps(
            {"model": name, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8}).encode(), js
    elif spec.api == "embedding":
        path, body, headers = "/v1/embeddings", json.dumps({"model": name, "input": "ping"}).encode(), js
    elif spec.api == "rerank":
        path, body, headers = "/v1/rerank", json.dumps(
            {"model": name, "query": "ping", "documents": ["ping", "pong"]}).encode(), js
    elif spec.api == "transcription":
        body, ctype = _multipart({"model": name}, {"file": ("silence.wav", _silence_wav(), "audio/wav")})
        path, headers = "/v1/audio/transcriptions", {**auth, "Content-Type": ctype}
    elif spec.api == "image" and not spec.edits:
        path, body, headers = "/v1/images/generations", json.dumps(
            {"model": name, "prompt": "a red circle", "size": "512x512", "n": 1}).encode(), js
    else:
        return "skipped (health only)"
    started = time.monotonic()
    code, data = _http(url + path, body=body, headers=headers, timeout=600)
    took = time.monotonic() - started
    if code == 200:
        return f"ok {path} in {took:.1f}s"
    return f"FAILED {path}: http {code} {data[:200].decode('utf-8', 'replace')}"


def live_check(fit: NodeFit, target: Node, *, api_key: str, timeout: int, requests: bool,
               keep: bool, log: Log) -> LiveResult:
    """Start ``fit``'s instances on ``target`` under the check project, measure, remove."""
    result = LiveResult(node=fit.node, target=target)
    # Same instances, rendered for the target host with the target's card-class args
    gpu_class = fit.capacity.gpu_class if fit.capacity else fit.node.gpu_class
    if target.id != fit.node.id:
        gpu_class = target.gpu_class
        if not gpu_class:
            probed, error = probed_capacity(target)
            if probed is None:
                result.error = f"card class of {target.id} unknown ({error}); set gpu: in nodes.yaml"
                return result
            gpu_class = probed.gpu_class
    staged = NodeFit(node=replace(fit.node, host=target.host, address=target.address,
                                  remote_dir=target.remote_dir, models_root=target.models_root,
                                  gpu_class=gpu_class),
                     capacity=replace(fit.capacity, gpu_class=gpu_class) if fit.capacity else None,
                     rows=fit.rows)
    rc, out = ssh(target.host, "docker ps --format '{{.Names}}'")
    if rc != 0:
        result.error = f"docker ps failed: {out}"
        return result
    busy = [c for c in out.split() if (c.startswith(CONTAINER_PREFIX) and not c.startswith(CHECK_PREFIX)
                                       and c != f"{CONTAINER_PREFIX}gpu-exporter")
            or c.startswith(OTHER_VLLM_PREFIXES)]
    if busy:
        result.error = (f"{target.id} is serving ({', '.join(sorted(busy))}); a live check needs the "
                        "cards to itself — stop them, or check on another node with --on")
        return result

    text = compose.render(staged, project=CHECK_PROJECT, prefix=CHECK_PREFIX,
                          port_offset=CHECK_PORT_OFFSET)
    down = f"docker compose -p {CHECK_PROJECT} -f {CHECK_FILE} down --remove-orphans"
    rc, out = ssh(target.host, _in_dir(target, f"cat > {CHECK_FILE}"), stdin=text)
    if rc == 0:
        rc, out = ssh(target.host, _in_dir(target, _set_env_key("NODE_API_KEY")), stdin=api_key)
    if rc != 0:
        result.error = f"writing {CHECK_FILE}: {out}"
        return result
    try:
        log(f"  {target.id}: starting {len(fit.rows)} instance(s) under {CHECK_PROJECT}")
        rc, out = ssh(target.host, _in_dir(target, f"docker compose -p {CHECK_PROJECT} -f {CHECK_FILE} up -d"),
                      timeout=900)
        if rc != 0:
            result.error = f"compose up: {out[-2000:]}"
            return result
        urls = {r.instance.name: f"http://{target.address}:{r.instance.port + CHECK_PORT_OFFSET}"
                for r in fit.rows}

        def exited() -> set[str]:
            code, names = ssh(target.host, f"docker ps -a --filter status=exited --filter status=dead "
                                           f"--filter name={CHECK_PREFIX} --format '{{{{.Names}}}}'")
            return {n.removeprefix(CHECK_PREFIX) for n in names.split()} if code == 0 else set()

        healthy = wait_healthy(urls, time.monotonic() + timeout, log, dead=exited)
        for row in fit.rows:
            name, url = row.instance.name, urls[row.instance.name]
            live = LiveRow(name=name, healthy_after=healthy[name])
            result.rows.append(live)
            if live.healthy_after is None:
                live.error = "did not become healthy"
                _, live.log_tail = ssh(target.host, f"docker logs --tail 40 {CHECK_PREFIX}{name} 2>&1")
                continue
            if not row.instance.model.is_omni:
                live.kv_tokens = kv_tokens(_http(f"{url}/metrics")[1].decode("utf-8", "replace"))
                if live.kv_tokens is not None and row.max_len:
                    live.concurrency = live.kv_tokens / row.max_len
            if requests:
                live.request = smoke_request(row, url, api_key)
                if live.request.startswith("FAILED"):
                    live.error = live.request
    finally:
        if keep:
            log(f"  --keep: left running on {target.id}; remove with `{down}` in {target.remote_dir}")
        else:
            rc, out = ssh(target.host, _in_dir(target, f"{down} && rm -f {CHECK_FILE}"), timeout=600)
            if rc != 0:
                log(f"  WARNING: cleanup failed on {target.id}: {out[-500:]}")
    return result


def describe_live(result: LiveResult, fit: NodeFit) -> list[str]:
    lines = []
    rows = {r.instance.name: r for r in fit.rows}
    for live in result.rows:
        row = rows[live.name]
        parts = [f"healthy in {live.healthy_after:.0f}s" if live.healthy_after is not None else "NOT HEALTHY"]
        if live.kv_tokens is not None:
            parts.append(f"KV {live.kv_tokens:,} tokens")
            if live.concurrency is not None:
                parts.append(f"{live.concurrency:.1f} x {row.max_len // 1024}K sequences")
        if live.request:
            parts.append(live.request)
        lines.append(f"  {live.name:<24} " + " · ".join(parts))
        if live.log_tail:
            lines.extend("      " + line for line in live.log_tail.splitlines()[-15:])
    return lines
