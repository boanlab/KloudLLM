# Prerequisites

What must be in place before bringing KloudLLM up.

- Local models: "Orchestrator" plus "GPU nodes"
- OpenRouter only: "Orchestrator" is enough

## Orchestrator

The host running `docker-compose.yml`: the gateway, LiteLLM and its database,
and metrics-shim. It also drives the GPU nodes over SSH. It can be a GPU node
itself.

| Requirement | Orchestrator | GPU node |
|---|---|---|
| OS | Linux amd64 or arm64 | Linux amd64 or arm64 |
| Docker | Compose v2 | Compose v2, NVIDIA Container Toolkit |
| Utilities | `jq curl rsync ssh` | `jq curl rsync`, [`uv`](https://docs.astral.sh/uv/) |
| Python | 3.11+ with PyYAML | 3 with PyYAML, or `uv` |
| Disk | 50 GB | its weights, plus about 35 GB |
| RAM | 16 GB | 16 GB+ |
| Open ports | `GATEWAY_PORT` (8080) | instance ports, gpu-exporter (9835) |

- **Utilities**: a GPU node uses `uv` for downloads.
- **Python**: on the orchestrator `setup.sh` installs `python3-yaml` through
  apt.
- **Disk**: the orchestrator's 50 GB is for images and runtime data; a GPU
  node needs room for the weights it holds plus about 35 GB for the vLLM
  images.
- **RAM**: a GPU node needs 64 GB with `qwen3.8-flash` on a discrete card. The
  orchestrator's scales with `LITELLM_NUM_WORKERS` (4 by default, ~600 MB
  each).
- **Open ports**: `GATEWAY_PORT` on the private network only; each instance's
  port and gpu-exporter on a GPU node reachable from the orchestrator only.
- macOS and Windows are unsupported.
- No Docker yet:

  ```bash
  curl -fsSL https://get.docker.com | sh && sudo usermod -aG docker $USER
  ```

- Container logs rotate per service (json-file, 50 MB × 5), on the GPU nodes
  too, whatever the Docker daemon's own settings.
- Model servers require `NODE_API_KEY` on `/v1` only; `/health`, `/metrics`,
  `/tokenize`, `/rerank`, `/score`, `/pooling` and `/classify` answer without
  it. Firewall the node ports to the orchestrator (below).

## GPU nodes

| Requirement | Minimum |
|---|---|
| NVIDIA GPU | GB10, RTX 5090, RTX PRO 5000/6000 Blackwell |
| NVIDIA Container Toolkit | every model runs in a container |
| NVIDIA driver | R580+ (the vLLM image is built on CUDA 13) |

`node.sh install` checks GPU passthrough first, and CUDA inside the built
image after it; an older driver fails there.

`detect_gpu_class` (`lib.sh`) and `kloudllm/inventory.py` recognise those four;
any other card is `unsupported`, and `node.sh install` warns. A catalogue
model with `gpu_classes` (such as `qwen3.8-flash`: GB10 or RTX PRO 6000) fails
the dry-run on any other class; the rest are checked by memory alone. What
fits on which card: [GPU memory](gpu-memory.md#per-card-class).

### Preparing the nodes

From the orchestrator, for every node in `nodes.yaml`:

```bash
# GPU runtime check, vLLM + vllm-omni images, gpu-exporter
./scripts/setup.sh nodes install
# the weights nodes.yaml puts on each node
./scripts/setup.sh nodes download
```

Each command pushes the repository to the node (`remote_dir`, default
`KloudLLM` under the SSH user's home; `.env`, `nodes.yaml` and rendered files
excluded), seeds a node `.env` when there is none, and runs
`scripts/node.sh` there. The push deletes what the repository does not hold,
so `remote_dir` must be a directory of its own: one that holds other files
is refused, as are `/opt`-like top-level paths and `/home/<user>`. On a node
directly:

```bash
./scripts/node.sh install [--image <tag>] [--omni-image <tag>] \
  [--no-omni] [--no-exporter] [--reinstall]
# or --all
./scripts/node.sh download qwen3.8-27b bge-m3
# the catalogue, with what is downloaded here
./scripts/node.sh models
# instances, health, cards; gpu-exporter
./scripts/node.sh status
```

`download` keeps `.kloudllm-downloading` in a model's directory until every
shard listed in its index is there; `check` treats a directory carrying it as
missing, and the next `download` resumes it. Weights already on a node, from
an earlier download or copied in, count as they are.

`install --reinstall` re-pulls the images and rebuilds `kloudllm-vllm:local`;
`--image` and `--omni-image` choose other upstream images and are recorded in
the node's `.env`.

### SSH

```bash
# Password-less SSH from the orchestrator to each node
ssh-copy-id <your-user>@<gpu-node>

# Non-interactive sudo for node.sh install (model directory) and tune-host.sh
ssh <your-user>@<gpu-node> \
  "echo '<your-user> ALL=(ALL) NOPASSWD:ALL' \
   | sudo tee /etc/sudoers.d/kloudllm-<your-user>"
```

The orchestrator as its own GPU node: list it in `nodes.yaml` (e.g.
`user@localhost`) with key-based login to itself, and set `address:` to its LAN
IP: inside the gateway containers `localhost` is the container itself, so a
loopback address is refused. `setup.sh nodes` runs `node.sh` locally for a
local host, while the dry-run and `apply` still use SSH.

A `host` that is an `~/.ssh/config` alias also needs `address:`, since the
containers do not read the orchestrator's `/etc/hosts` or SSH config.

### Firewall

Docker-published ports bypass `ufw`. Filter them in the `DOCKER-USER` chain
on each GPU node, allowing only the orchestrator:

```bash
ORCH=10.0.0.10   # orchestrator's LAN IP
sudo iptables -I DOCKER-USER -p tcp ! -s "$ORCH" -m conntrack \
  --ctorigdstport 8000:9999 --ctdir ORIGINAL -j DROP
```

Adjust the port range to the instance ports in `nodes.yaml` and
`GPU_EXPORTER_PORT`, and persist the rule (e.g. `iptables-persistent`).

That rule is for a dedicated GPU node. On an orchestrator that is also a GPU
node, LiteLLM reaches the instances from a Docker subnet, and clients reach
`GATEWAY_PORT`, which may sit in the range. Let both through ahead of the
drop (`-I` puts each rule first, so these go after it):

```bash
sudo iptables -I DOCKER-USER -s 172.16.0.0/12 -j RETURN   # Docker subnets
sudo iptables -I DOCKER-USER -p tcp -m conntrack \
  --ctorigdstport 8080 --ctdir ORIGINAL -j RETURN         # GATEWAY_PORT
```

`docker network inspect kloudllm_kloudllm` shows the subnet when the daemon
uses other address pools.

**Adding a node**

1. Add it to `nodes.yaml` with its `models`
2. `./scripts/setup.sh nodes install --node <id>`, then
   `nodes download --node <id>`
3. `./scripts/setup.sh nodes check --node <id>`, then
   `nodes apply --node <id>`

## OpenRouter (no GPU required)

- `OPENROUTER_API_KEY` from https://openrouter.ai/keys.
- Without a GPU node this alone serves the commercial catalogue. With one it
  adds the commercial catalogue and the OpenRouter twin of each local chat
  model, which clients may use when the local one is saturated or down.
- Commercial chat models (OpenAI, Anthropic, Google, DeepSeek and others) all
  go through OpenRouter. There is no direct provider API.

## DGX Spark (GB10)

- arm64; the upstream vLLM image is multi-arch.
- `nvidia-smi memory.total` reports `[N/A]` on unified memory, so usable memory
  is system RAM minus a 12 GiB OS reservation
  (`kloudllm/inventory.py::_UNIFIED_RESERVE_BYTES`), which the dry-run
  budgets with.
- `./scripts/tune-host.sh` sets `vm.swappiness=10` so the page cache holding
  the weights is not reclaimed while idle.
