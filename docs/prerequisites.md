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
| Docker | Compose v2 | Installed by `nodes add`, with the NVIDIA Container Toolkit |
| Utilities | `jq curl rsync ssh` | Installed by `nodes add` (`jq curl rsync`, `uv`) |
| Python | 3.11+ with PyYAML (`setup.sh` apt-installs it) | 3 (PyYAML installed by `nodes add`) |
| Disk | 50 GB | Its weights + ~35 GB of images |
| RAM | 16 GB + ~600 MB per LiteLLM worker | 16 GB+; 64 GB for `qwen3.8-flash` on a discrete card |
| Open ports | `GATEWAY_PORT` (8080), private network | Instance ports, gpu-exporter (9835), orchestrator only |

- macOS and Windows are unsupported.
- No Docker on the orchestrator yet:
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
2. Installs what is missing over apt: `jq curl rsync python3-yaml`, `uv`,
   Docker (get.docker.com), the NVIDIA Container Toolkit; stops if
   `nvidia-smi` does not work.
3. Lists the node in `nodes.yaml`. A `localhost` node gets its LAN IP as
   `address:`; for an `~/.ssh/config` alias pass `--address <ip>`.
4. Pushes the repository to `~/KloudLLM` (mirrored: extra files there are
   deleted) and runs `node.sh install`: GPU and CUDA check, vLLM and
   vllm-omni images, gpu-exporter; on a GB10 also `tune-host.sh`.
5. Sets the [firewall](#firewall); `--no-firewall` skips it.
6. Shows the node's cards and free memory.

Then `./scripts/setup.sh deploy <model>...`. Weights download on demand;
`download` resumes an interrupted transfer (`.kloudllm-downloading` marks it).

On a node directly: `./scripts/node.sh install|download|models|status`
(`--help`).

### Firewall

Docker-published ports bypass `ufw`. `nodes add` (or
`./scripts/setup.sh nodes firewall`) inserts `DOCKER-USER` rules on the node:
ports 8000–9999 (model servers, gpu-exporter) only from the orchestrator. On
an orchestrator that is also a GPU node the gateway port and Docker subnets
stay open. Rules persist with `iptables-persistent`; without it, rerun
`nodes firewall` after a reboot.

## OpenRouter

`OPENROUTER_API_KEY` from https://openrouter.ai/keys. Without GPU nodes it
serves the commercial catalogue; with them it also adds each local chat
model's twin. All commercial models go through OpenRouter.

## DGX Spark (GB10)

- arm64; the vLLM image is multi-arch.
- Unified memory: usable memory is system RAM less 12 GiB.
- `node.sh install` runs `tune-host.sh`: `vm.swappiness=10` keeps the
  weights' page cache resident.
