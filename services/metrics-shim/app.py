"""Metrics shim: GPU-node Prometheus text behind the gateway's `/metrics/*`.

`/metrics/targets` lists targets; `/metrics/<name>` serves one, image servers as vLLM series.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from targets import Target, discover, image_text

LOG = logging.getLogger("metrics-shim")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())

#: Under the portal's 3 s timeout
SCRAPE_TIMEOUT_SEC = float(os.getenv("SCRAPE_TIMEOUT_SEC", "2.5"))
#: Cache lifetime of gpu-exporter hostnames; shorter after a failed lookup
HOSTNAME_TTL_SEC = 300.0
HOSTNAME_RETRY_SEC = 30.0
#: Wait limit of /metrics/targets per gpu-exporter
HOSTNAME_TIMEOUT_SEC = 1.0

TARGETS: dict[str, Target] = {t.name: t for t in discover(dict(os.environ))}
LOG.info("Metrics targets: %s", ", ".join(TARGETS) or "none")

_hostnames: dict[str, tuple[float, str]] = {}
_NODE_INFO = re.compile(r'^kloudllm_node_info\{[^}]*hostname="([^"]+)"', re.M)

app = FastAPI(title="KloudLLM Metrics Shim")


async def _get(client: httpx.AsyncClient, url: str) -> httpx.Response | None:
    try:
        return await client.get(url, follow_redirects=False)
    except httpx.HTTPError as exc:
        LOG.info("scrape %s failed: %s", url, type(exc).__name__)
        return None


def node_label(address: str) -> str:
    """Address-free label for the keyless portal: ``node-<last octet|group>`` or first hostname label."""
    address = address.strip("[]")
    if address.lower().startswith("::ffff:") and "." in address:
        address = address[7:]
    parts = address.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts):
        return f"node-{parts[-1]}"
    if ":" in address:
        return f"node-{address.rsplit(':', 1)[-1] or '0'}"
    return parts[0]


def unique_label(address: str, addresses) -> str:
    """``node_label``; nodes that would share one get -a, -b, ... in address order."""
    label = node_label(address)
    same = sorted({a for a in addresses if node_label(a) == label} | {address})
    if len(same) == 1:
        return label
    n = same.index(address)
    return f"{label}-{chr(ord('a') + n) if n < 26 else n}"


async def _hostname(client: httpx.AsyncClient, address: str) -> str:
    """gpu-exporter's hostname for one node, else a short label without the address."""
    cached = _hostnames.get(address)
    if cached and time.monotonic() < cached[0]:
        return cached[1]
    gpu = next((t for t in TARGETS.values() if t.kind == "gpu" and t.address == address), None)
    name = unique_label(address, (t.address for t in TARGETS.values()))
    ttl = HOSTNAME_RETRY_SEC
    if gpu:
        try:
            response = await asyncio.wait_for(_get(client, f"{gpu.url}/metrics"), HOSTNAME_TIMEOUT_SEC)
        except TimeoutError:
            response = None
        if response and response.status_code == 200 and (match := _NODE_INFO.search(response.text)):
            name, ttl = match.group(1), HOSTNAME_TTL_SEC
    _hostnames[address] = (time.monotonic() + ttl, name)
    return name


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "targets": len(TARGETS)}


@app.get("/metrics/targets")
async def targets() -> dict:
    async with httpx.AsyncClient(timeout=SCRAPE_TIMEOUT_SEC) as client:
        addresses = sorted({t.address for t in TARGETS.values()})
        names = dict(zip(addresses, await asyncio.gather(
            *(_hostname(client, a) for a in addresses)), strict=True))
    return {"targets": [{
        "name": target.name,
        "kind": "gpu" if target.kind == "gpu" else "vllm",
        "node": names[target.address],
        "url": target.url,
    } for target in TARGETS.values()]}


@app.get("/metrics/{name}", response_class=PlainTextResponse)
async def metrics(name: str) -> str:
    target = TARGETS.get(name)
    if target is None:
        raise HTTPException(404, "unknown target")
    async with httpx.AsyncClient(timeout=SCRAPE_TIMEOUT_SEC) as client:
        if target.kind != "image":
            response = await _get(client, f"{target.url}/metrics")
            if not response or response.status_code != 200:
                raise HTTPException(502, "target did not answer")
            return response.text
        health = await _get(client, f"{target.url}/health")
        if not health or health.status_code >= 400:
            raise HTTPException(502, "target did not answer")
        response = await _get(client, f"{target.url}/metrics")
        text = response.text if response and response.status_code == 200 else None
        return image_text(target.model, text)
