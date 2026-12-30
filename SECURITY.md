# Security policy

## Reporting a vulnerability

Report privately through
[GitHub Security Advisories](https://github.com/boanlab/KloudLLM/security/advisories/new),
not a public issue. Include the component, the impact shown, and steps to
reproduce. Reports are acknowledged within five working days.

## Supported versions

Fixes land on `main` and the next tagged release. Older tags are not patched.

## Threat model

KloudLLM runs inside a private network.

- **Model access is per key.** `/v1/*` and `/litellm/*` need a LiteLLM key.
  Each application has its own team key (budget, model list); the master key
  stays with the operator. An `--admin` app key is a `proxy_admin` and can do
  what the master key can: guard it as such.
- **Admin API and UI** at `/litellm/*` need the master key or an `--admin`
  key. Routes that call every deployment or show internals (`/health`,
  `/debug/*`) get 403 at the gateway.
- **Requests cannot reroute themselves.** Fields such as `user_config`,
  `fallbacks`, `api_base`, `api_key`, `mock_*`, `model_list`, prices,
  OpenRouter's `models`/`provider`/`route` and `extra_body` are refused
  (400 from `callbacks/request_guard.py`, or 401 from LiteLLM first; see
  [API](docs/api.md#refused-fields-400-field_not_allowed)).
- **`/metrics/*`** needs `X-Metrics-Key: <METRICS_KEY>` (else 401); the
  header is stripped before proxying. Read-only.
- **Model servers** need `NODE_API_KEY` on `/v1`; `/health`, `/metrics`,
  pooling and tokenizer routes are open. Node ports must be reachable from
  the orchestrator only ([firewall](docs/prerequisites.md#firewall)).
- **The portal** is open without a key: model list, load, GPU utilisation,
  guides. It holds no key and cannot call a model or issue a key.

Exposing the gateway or node ports to the internet or an untrusted segment
is a configuration mistake, not a vulnerability.

Do report:

- A gateway path to a service it should not reach, `/metrics/*` without the
  key, or a key (master, node, metrics) leaked to a caller or upstream; a
  portal answer carrying a key, a server address or raw metrics.
- An application key acting beyond its team: other teams' keys or spend,
  admin routes, models outside its list.
- Credentials exposed through generated config, logs, rendered compose files
  or the ledger (`data/ledger/`, plaintext keys by design).
- One key's requests billed to another key or team.
