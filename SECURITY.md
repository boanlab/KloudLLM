# Security policy

## Reporting a vulnerability

Report privately through
[GitHub Security Advisories](https://github.com/boanlab/KloudLLM/security/advisories/new).
Do not open a public issue.

Include the affected component, the impact you were able to demonstrate, and
the steps to reproduce it. Reports are acknowledged within five working days.

## Supported versions

Security fixes land on `main` and in the next tagged release. Older tags are
not patched.

## Threat model

This backend runs inside a private network. Five properties follow from that:

- **Model access is per key.** `/v1/*` and `/litellm/*` are authenticated by
  LiteLLM virtual keys. Each application holds its own team key
  (`manage.sh app create`), with the team's budget and model list; the master
  key stays with the operator and is the only key for the admin API.
- **LiteLLM's admin API and admin UI are reachable** at `/litellm/*`,
  authenticated by the master key only.
- **`/metrics/*` requires one shared key.** The gateway answers `401` unless
  the request carries `X-Metrics-Key: <METRICS_KEY>`, and strips the header
  before proxying. Metrics are read-only.
- **GPU-node model servers require `NODE_API_KEY`** on `/v1`; their `/health`
  and `/metrics` are open. The node ports are meant to be reachable from the
  orchestrator only.
- **The portal (`/portal`) is open without a key.** It shows the model list,
  each local model's load and each GPU node's utilisation, and setup guides. It
  reads LiteLLM's config file and metrics-shim, holds no key, and cannot call
  a model or issue a key.

Exposing the gateway port or the node ports to the internet, or to an
untrusted segment of your network, is a configuration mistake rather than a
vulnerability in this project.

Do report:

- A path through the gateway that reaches a service it should not, reaches
  `/metrics/*` without the key, or leaks a key (master, node, metrics) back to
  the caller or to an upstream; a portal page or `/portal/api/*` answer that
  carries a key, a server address or raw metrics.
- A way for an application key to act beyond its team: other teams' keys or
  spend, admin routes, or models outside its list.
- Credential exposure through generated config, logs, rendered compose files,
  or the local ledger (`data/ledger/`), which stores issued keys in plaintext
  by design.
- Any way to make one key's requests bill to another key or team.
