# Prerequisites

- Local models: an orchestrator plus GPU nodes.
- OpenRouter only: the orchestrator alone.

## Orchestrator and GPU nodes

The orchestrator runs `docker-compose.yml` (gateway, LiteLLM and its
database, metrics-shim, portal) and drives the GPU nodes over SSH. It can be
a GPU node itself.

| Requirement | Orchestrator | GPU node |
|---|---|---|
| OS | Linux amd64 or arm64 | Linux amd64 or arm64 |
| Docker | Compose v2 | By `nodes add` |
| Utilities | `jq`, `curl`, `rsync`, `ssh` | By `nodes add` |
| Python | 3.11+, PyYAML | 3, PyYAML (by `nodes add`) |
| Disk | 50 GB | Weights + ~35 GB of images |
| RAM | 16 GB + 600 MB per worker | 16 GB+ (see below) |
| Open ports | Gateway (8080) | Model ports, 9835 |

- `nodes add` installs Docker with the NVIDIA Container Toolkit, `jq`,
  `curl`, `rsync`, `uv` and PyYAML; `setup.sh` apt-installs PyYAML on the
  orchestrator.
- Worker: one LiteLLM worker. `qwen3.8-flash` on a discrete card needs 64 GB
  of node RAM.
- Gateway port: private network only. Node ports: the orchestrator only
  ([firewall](#firewall)).
- macOS and Windows are unsupported.
- No Docker on the orchestrator yet: see [Docker on the orchestrator](#docker-on-the-orchestrator).
- Model servers require `NODE_API_KEY` on `/v1` only; `/health`, `/metrics`,
  `/tokenize`, `/rerank`, `/score`, `/pooling`, `/classify` are open, so
  [firewall](#firewall) the node ports.

### Docker on the orchestrator

```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker            # or log out and in
docker ps                # no "permission denied"
```

The `docker` group applies from the next login; until then `setup.sh up`
stops with a note to log in again.

## GPU nodes

| Requirement | Minimum |
|---|---|
| NVIDIA GPU | GB10, RTX 5090, RTX PRO 5000/6000 Blackwell |
| NVIDIA driver | R580+ (CUDA 13 image) |

- Other cards: `node.sh install` warns that they are outside the supported
  list.
- Models with `gpu_classes` (e.g. `qwen3.8-flash`: GB10 or RTX PRO 6000) fail
  the dry-run elsewhere. What fits: [GPU memory](gpu-memory.md#per-card-class).
- `node.sh install` checks GPU passthrough and CUDA in the built image.

### Adding a node

The node needs a working NVIDIA driver (R580+); `nodes add` installs the rest
on Debian or Ubuntu. From the orchestrator:

```bash
ssh-copy-id <user>@<gpu-node>                 # once, with the node's password
./scripts/setup.sh nodes add <user>@<gpu-node>
```

`nodes add`:

1. Checks key login and passwordless sudo; prints the exact fix if either
   is missing.
2. Installs what is missing over apt: `jq`, `curl`, `rsync`, `python3-yaml`, `uv`,
   Docker (get.docker.com), the NVIDIA Container Toolkit; stops if
   `nvidia-smi` does not work.
3. Lists the node in `nodes.yaml` and prints its id. For an `~/.ssh/config`
   alias pass `--address <ip>`.
4. Pushes the repository to `~/KloudLLM` (mirrored: extra files there are
   deleted) and runs `node.sh install`: GPU and CUDA check, vLLM and
   vllm-omni images, gpu-exporter; on a GB10 also `tune-host.sh`.
5. Sets the [firewall](#firewall); `--no-firewall` skips it.
6. Shows the node's cards and free memory.

`--remote-dir <dir>` puts the checkout elsewhere than `~/KloudLLM`. Rerunning
`nodes add` repairs a node and updates `--address` and `--remote-dir`.

Then deploy models ([models](models.md#deploying)):

```bash
./scripts/setup.sh deploy <model>...
```

Weights download on demand; `nodes download` resumes an interrupted transfer
(`.kloudllm-downloading` marks it). One download runs per model: a second one
waits for it. Interrupting `deploy` (or losing the SSH session) stops the
download on the node within seconds.

The orchestrator can be a GPU node too:

```bash
ssh-copy-id <user>@localhost
./scripts/setup.sh nodes add <user>@localhost
```

It keeps the node's files in this checkout and gets its LAN IP as `address`.
A user just added to the `docker` group logs in again first.

On a node directly: `./scripts/node.sh install|download|models|status`
(`--help`).

### Firewall

Docker-published ports bypass `ufw`. `nodes add` (or
`./scripts/setup.sh nodes firewall`) inserts `DOCKER-USER` rules on the node,
tagged `kloudllm`:

- Ports 8000–19999 (model servers, live checks, gpu-exporter) answer only
  the orchestrator and the node's own containers.
- On an orchestrator that is also a GPU node, the gateway port stays open.
- `kloudllm-firewall.service` applies them again after every boot.
- `nodes remove` deletes them; on the node, `node.sh firewall --remove`.
- IPv4 only; model ports are published on IPv4 only. A `port:` override
  outside 8000–19999 is not covered.
- The orchestrator is the address it connects from over SSH; when the
  gateway reaches the node over another network, pass `--allow <ip>` to
  `nodes add` or `nodes firewall`.

## OpenRouter

`OPENROUTER_API_KEY` from https://openrouter.ai/keys. Without GPU nodes it
serves the commercial catalogue; with them it also adds each local chat
model's twin. All commercial models go through OpenRouter.

## DGX Spark (GB10)

- arm64; the vLLM image is multi-arch.
- Unified memory: usable memory is system RAM less 12 GiB.
- `node.sh install` runs `tune-host.sh`: `vm.swappiness=10` keeps the
  weights' page cache resident.
