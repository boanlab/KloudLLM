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
| Docker | Compose v2 | Compose v2, NVIDIA Container Toolkit |
| Utilities | `jq curl rsync ssh` | `jq curl rsync`, [`uv`](https://docs.astral.sh/uv/) |
| Python | 3.11+ with PyYAML (`setup.sh` apt-installs it) | 3 with PyYAML, or `uv` |
| Disk | 50 GB | Its weights + ~35 GB of images |
| RAM | 16 GB + ~600 MB per LiteLLM worker | 16 GB+; 64 GB for `qwen3.8-flash` on a discrete card |
| Open ports | `GATEWAY_PORT` (8080), private network | Instance ports, gpu-exporter (9835), orchestrator only |

- macOS and Windows are unsupported.
- No Docker yet:
  `curl -fsSL https://get.docker.com | sh && sudo usermod -aG docker $USER`.
- Container logs rotate per service (json-file, 50 MB × 5).
- Model servers require `NODE_API_KEY` on `/v1` only; `/health`, `/metrics`,
  `/tokenize`, `/rerank`, `/score`, `/pooling`, `/classify` are open, so
  [firewall](#firewall) the node ports.

## GPU nodes

| Requirement | Minimum |
|---|---|
| NVIDIA GPU | GB10, RTX 5090, RTX PRO 5000/6000 Blackwell |
| NVIDIA driver | R580+ (CUDA 13 image) |

- Other cards are `unsupported`; `node.sh install` warns.
- Models with `gpu_classes` (e.g. `qwen3.8-flash`: GB10 or RTX PRO 6000) fail
  the dry-run elsewhere. What fits: [GPU memory](gpu-memory.md#per-card-class).
- `node.sh install` checks GPU passthrough and CUDA in the built image.

### Preparing the nodes

From the orchestrator, for every node in `nodes.yaml`:

```bash
./scripts/setup.sh nodes install    # GPU check, images, gpu-exporter
./scripts/setup.sh nodes download   # the weights nodes.yaml puts there
```

Each pushes the repository to `remote_dir` (default `~/KloudLLM`; `.env`,
`nodes.yaml` and rendered files excluded), seeds a missing node `.env`, and
runs `scripts/node.sh` there. The push deletes extra files, so `remote_dir`
must be its own directory: non-empty foreign directories, `/opt`-like paths
and `/home/<user>` are refused.

On a node directly:

```bash
./scripts/node.sh install [--image <tag>] [--omni-image <tag>] \
  [--no-omni] [--no-exporter] [--reinstall]
./scripts/node.sh download qwen3.8-27b bge-m3    # or --all
./scripts/node.sh models                         # catalogue, what is downloaded
./scripts/node.sh status                         # instances, health, cards
```

- `download` leaves `.kloudllm-downloading` until every shard is there;
  `check` treats that as missing and the next `download` resumes. Weights
  copied in by hand count.
- `install --reinstall` re-pulls and rebuilds `kloudllm-vllm:local`;
  `--image` / `--omni-image` are recorded in the node's `.env`.

### SSH

```bash
ssh-copy-id <user>@<gpu-node>        # key login from the orchestrator
ssh <user>@<gpu-node> "echo '<user> ALL=(ALL) NOPASSWD:ALL' \
  | sudo tee /etc/sudoers.d/kloudllm-<user>"
```

Set `address:` (a LAN IP) when `host` is `localhost` (the orchestrator as a
GPU node) or an `~/.ssh/config` alias: the containers cannot use either. A
`localhost` node still needs key login to itself (dry-run and `apply` use SSH).

### Firewall

Docker-published ports bypass `ufw`. On each GPU node, allow only the
orchestrator in `DOCKER-USER`:

```bash
ORCH=10.0.0.10   # orchestrator's LAN IP
sudo iptables -I DOCKER-USER -p tcp ! -s "$ORCH" -m conntrack \
  --ctorigdstport 8000:9999 --ctdir ORIGINAL -j DROP
```

Match the range to your instance ports and `GPU_EXPORTER_PORT`; persist it
(e.g. `iptables-persistent`). On an orchestrator that is also a GPU node, add
these after the drop (`-I` puts each first):

```bash
sudo iptables -I DOCKER-USER -s 172.16.0.0/12 -j RETURN   # Docker subnets
sudo iptables -I DOCKER-USER -p tcp -m conntrack \
  --ctorigdstport 8080 --ctdir ORIGINAL -j RETURN         # GATEWAY_PORT
```

`docker network inspect kloudllm_kloudllm` shows the actual subnet.

### Adding a node

1. Add it to `nodes.yaml` with its `models`.
2. `./scripts/setup.sh nodes install --node <id>`, `nodes download --node <id>`.
3. `nodes check --node <id>`, `nodes apply --node <id>`.

## OpenRouter

`OPENROUTER_API_KEY` from https://openrouter.ai/keys. Without GPU nodes it
serves the commercial catalogue; with them it also adds each local chat
model's twin. All commercial models go through OpenRouter.

## DGX Spark (GB10)

- arm64; the vLLM image is multi-arch.
- Unified memory: usable memory is system RAM less 12 GiB.
- `./scripts/tune-host.sh` sets `vm.swappiness=10` so the weights' page cache
  stays resident.
