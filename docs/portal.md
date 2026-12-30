# Portal

Users' pages at `http://<gateway>:<GATEWAY_PORT>/portal/` (`/` redirects).
Read-only and keyless: it cannot call a model or issue a key.
`PORTAL_KEY_CONTACT` tells users whom to ask for one.

| Page | Shows |
|---|---|
| `/portal/` | Every model: kind, state, context, price, tools; filters |
| `/portal/models/<name>` | Endpoint, limits, servers, twin, code samples |
| `/portal/status` | Local models (running, waiting, KV, nodes) and GPU nodes |
| `/portal/agents` | Coding-agent and SDK setup (below) |
| `/portal/api` | Endpoints, authentication, model names, errors |
| `/portal/api/models` | Model data as JSON |
| `/portal/api/status` | Status data as JSON |

## Data sources

- **Models**: `services/litellm/config.yaml` and `kloudllm/models.yaml`,
  mounted read-only and re-read on change. Nothing from `litellm_params`
  (addresses, key references) reaches a page.
- **State**: metrics-shim on the internal network, cached 5 s
  (`PORTAL_STATUS_TTL`); pages refresh every 10 s. LiteLLM's
  `/health/liveliness` drives the API light.

| State | When |
|---|---|
| `saturated` | Chat: every answering server full or queueing (429) |
| `busy` | A server queueing, at 75 % of its cap, or KV 90 % full |
| `down` | No server answers |
| `unknown` | No target list from metrics-shim (banner on every page) |
| `ok` | Otherwise; `(n/m)` when n of m servers answer |

`CONCURRENCY_GATE_CAPS` overrides caps here as in the gate.

## Coding agents

- **Claude Code** uses `/v1/messages` (streaming, thinking and tool calls
  checked on LiteLLM 1.116.0). `ANTHROPIC_BASE_URL` is the gateway without
  `/v1`; `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` keeps beta fields out. Non-Claude
  models are unsupported by Anthropic; quality depends on tool calling.
- **Codex** uses `/v1/responses` (`wire_api = "responses"`), passed to vLLM's
  own implementation.

## Settings

`PORTAL_PUBLIC_URL`, `PORTAL_KEY_CONTACT`, `PORTAL_TITLE`
([env-reference](env-reference.md#3-exposure-and-sizing)). Image
`kloudllm-portal`, built from `portal/`.
