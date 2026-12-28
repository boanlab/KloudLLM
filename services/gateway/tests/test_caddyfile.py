"""Static checks on the gateway's routes and the /metrics key.

The behaviour itself (401 without the key, header stripped upstream) is
checked against a running Caddy; these keep the file from drifting.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CADDYFILE = (ROOT / "services/gateway/Caddyfile").read_text()
COMPOSE = (ROOT / "docker-compose.yml").read_text()


def _block(text: str, opener: str) -> str:
    """The brace-balanced block that starts at `opener`."""
    start = text.index(opener)
    depth = 0
    for i in range(text.index("{", start), len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start : i + 1]
    raise AssertionError(f"unbalanced block: {opener}")


def _upstreams() -> set[str]:
    return set(re.findall(r"reverse_proxy (\S+)", CADDYFILE))


def test_only_litellm_metrics_shim_and_the_portal_are_reachable():
    assert _upstreams() == {"litellm:8000", "metrics-shim:9200", "portal:9300"}


def test_the_portal_is_served_under_its_prefix_and_the_root_redirects():
    assert re.findall(r"reverse_proxy (\S+)", _block(CADDYFILE, "handle /portal* {")) == ["portal:9300"]
    assert "redir * /portal/ 302" in _block(CADDYFILE, "handle / {")


def test_the_matcher_compares_the_header_and_requires_a_long_key():
    matcher = re.search(r"@metrics_authorized expression `([^`]+)`", CADDYFILE)
    assert matcher is not None
    assert '{http.request.header.X-Metrics-Key} == "{$METRICS_KEY}"' in matcher.group(1)
    assert 'size("{$METRICS_KEY}") >= 32' in matcher.group(1)


def test_metrics_go_only_to_metrics_shim_with_the_key_stripped():
    authorized = _block(_block(CADDYFILE, "handle /metrics/* {"), "handle @metrics_authorized {")
    assert re.findall(r"reverse_proxy (\S+)", authorized) == ["metrics-shim:9200"]
    assert "header_up -X-Metrics-Key" in authorized


def test_metrics_answer_401_without_the_key():
    metrics = _block(CADDYFILE, "handle /metrics/* {")
    rest = metrics.replace(_block(metrics, "handle @metrics_authorized {"), "")
    assert "respond `{\"error\":\"unauthorized\"}` 401" in rest
    assert "reverse_proxy" not in rest


def test_unknown_paths_are_404():
    assert CADDYFILE.rstrip().endswith("respond `{\"error\":\"unknown path\"}` 404\n\t}\n}")


def test_compose_refuses_to_start_the_gateway_without_a_key():
    gateway = yaml.safe_load(COMPOSE)["services"]["gateway"]
    assert "METRICS_KEY:?" in str(gateway["environment"]["METRICS_KEY"])


def test_compose_gives_metrics_shim_only_the_endpoint_settings():
    env = yaml.safe_load(COMPOSE)["services"]["metrics-shim"]["environment"]
    assert set(env) <= {
        "NODE_ENDPOINTS", "NODE_IMAGE_ENDPOINTS", "NODE_HOSTS",
        "VLLM_ENDPOINTS", "IMAGE_ENDPOINTS", "GPU_EXPORTER_PORT", "LOG_LEVEL",
    }


def test_compose_gives_the_portal_no_secret():
    portal = yaml.safe_load(COMPOSE)["services"]["portal"]
    assert set(portal["environment"]) <= {"PORTAL_PUBLIC_URL", "PORTAL_KEY_CONTACT", "PORTAL_TITLE",
                                          "CONCURRENCY_GATE_CAPS"}  # caps, not a secret
    assert all(v.endswith(":ro") for v in portal["volumes"])
    assert "litellm-data" not in portal["networks"]


def test_internal_litellm_routes_are_refused_inside_the_litellm_block():
    # nested ahead of the proxy, so the order does not rest on Caddy's sorting
    block = _block(CADDYFILE, "handle /litellm/* {")
    assert block.index("handle @litellm_internal") < block.index("reverse_proxy litellm:8000")
    assert "respond `{\"error\":\"not available through the gateway\"}` 403" in block
    matcher = _block(CADDYFILE, "@litellm_internal {")
    assert "/litellm/health " in matcher and "/litellm/debug/*" in matcher
    assert "not path /litellm/health/liveliness" in matcher


def test_litellm_responses_lose_the_node_url_header():
    proxies = [b for b in CADDYFILE.split("reverse_proxy litellm:8000")[1:]]
    assert len(proxies) == 2
    assert all("header_down -X-Litellm-Model-Api-Base" in b.split("}")[0] for b in proxies)
