# GPU memory guide

Whether a node's models fit, how the dry-run decides it, and how much each
model occupies. Read this when writing `nodes.yaml`, sizing a node, or
diagnosing an OOM.

```bash
# calculated, against the node's free memory
./scripts/setup.sh nodes check [--node <id>]
# calculated, against nodes.yaml's card_memory
./scripts/setup.sh nodes check --offline
# start, measure, remove
./scripts/setup.sh nodes check --live [--node <id>] [--on <id>]
```

`nodes check` is `python3 -m kloudllm check`; it changes nothing on the nodes
unless `--live`.

## The calculated dry-run

### Capacity

- **Default**: reads the node over SSH (`nvidia-smi`, `/proc/meminfo`,
  checkpoints under `models_root`, running containers). Budget per card: card
  memory less the reserve, less memory held on that card by processes outside
  this project (anything not in a `kloudllm-*` container).
- **`--offline`**: reads `gpu`, `cards` and `card_memory` from `nodes.yaml`
  (`card_memory` required). Budget per card: card memory less the reserve.

The reserve is 8% of the card, clamped to 1–8 GiB; on GB10 (unified memory,
`nvidia-smi` reports `[N/A]`) it is 12 GiB of system RAM for the OS
(`kloudllm/inventory.py::_UNIFIED_RESERVE_BYTES`).

### Need per instance

`kloudllm/sizing.py`:

```
per card = weights / tensor_parallel + activation + KV / kv_shards
KV       = (bytes per token x max_len + sliding bytes per sequence)
           x sessions x 1.10
```

- Weights: measured on the node over SSH when the checkpoint is there, else
  estimated from `config.json` (node, local cache under
  `~/.cache/kloudllm/models`, or the Hub with `HF_TOKEN`); a catalogue
  `weight` overrides both.
- KV in the model's `--kv-cache-dtype` (fp8, else bf16), on KV-bearing layers
  only; sliding-window layers cost a flat amount per sequence. `kv_shards` is `min(tensor_parallel, kv heads)`, 1 for MLA.
- Activation: 10 GiB for a generate runner, 2 GiB for pooling, capped at 12% of
  the card; a catalogue `activation` overrides.
- Pooling and vllm-omni models hold no KV: weights plus activation.
- `max_len` is the instance's, else the catalogue's, else the native context;
  `sessions` is `concurrent_sessions` (instance, else catalogue, default 4).

### Charge

Each vLLM instance is charged its `--gpu-memory-utilization` share of the card:
the instance's `gpu_util`, else the catalogue's for the card class, else the estimate rounded up
to 0.01 (0.05–0.95). vllm-omni instances are charged their need. An instance
without `cards` is charged on cards `0..tensor_parallel-1`, as vLLM takes them
with every card visible.

Outcomes:

- **A card's charges exceed its budget**: shown as
  `✗ card N: ... charged, ... available`. The node does not fit; `apply`
  refuses it without `--force`.
- **Wrong card class or architecture, cards the node lacks, `max_len` above
  native**: `✗` under the instance. The node does not fit.
- **Weights missing**: `✗` for `apply` and `check --live`; a plain `check`,
  run before the download, notes it as `· weights not downloaded yet`.
- **A declared `gpu_util` below weights + activation + one `max_len`
  sequence**: `✗` under the instance; vLLM would not start.
- **A declared `gpu_util` below the estimate, above that floor**: a `·` note.
  Fits; vLLM serves fewer concurrent sequences than assumed.
- **No `cards` on a multi-card node**: a `·` note. Fits; takes card 0 (and
  up).

```
$ KLOUDLLM_NODES_FILE=nodes.example.yaml \
    python3 -m kloudllm check --offline --node 11
■ 11 (ops@10.0.0.11) — pro6000, 1 x 96 GiB [declared]
  INSTANCE                 CARDS   PORT  MAX_LEN  UTIL    NEED   TAKES  STATE
  qwen3.8-27b              0       8001   131072  0.66   48.9G   63.1G
  bge-m3                   0       8003     8192  0.05    3.7G    4.8G
  bge-reranker-v2-m3       0       8009     8192  0.05    3.7G    4.8G
  whisper-large-v3         0       9000      448  0.15   13.4G   14.3G
  card 0: 87.0 / 88.0 GiB
  → fits
```

`NEED` is the estimate, `TAKES` what the card is charged; `STATE` says
`running` for an instance already up on the node.

The exit status is 0 when every checked node fits, 1 otherwise.

## The live check

`check --live` starts the node's instances for real, measures them and removes
them again:

1. The calculated dry-run runs first; a node that does not fit is skipped
   unless `--force`.
2. The target is the node itself, or another node with `--on <id>` (needs
   `--node`): same cards, ports and flags, on a node that is free. A target
   already serving `kloudllm-*` containers is refused; the check needs the
   cards to itself.
3. `compose.check.yml` is rendered under project `kloudllm-check`
   (containers `kloudllm-check-<name>`, host ports +10000) and started.
4. Waits for every `/health` (`--timeout`, 1800 s); a container that exits is
   reported with the tail of its log.
5. Reads the KV cache vLLM sized from `/metrics`
   (`vllm:cache_config_info`: `num_gpu_blocks × block_size` tokens) and prints
   concurrency as tokens / `max_len`.
6. Sends one small request per instance (chat, embeddings, rerank, a second
   of silence to transcription, a 512×512 picture); speech and image editing
   are checked by health only. `--no-request` skips this.
7. Removes the project and `compose.check.yml`, whatever happened; `--keep`
   leaves it running.

One line per instance: how long it took to become healthy, the KV cache in
tokens and as sequences of `max_len`, and the request's result.

## The lineup

| Model | Quant | Weights | Notes |
|---|---|---:|---|
| `qwen3.8-27b` | NVFP4 | **21.3 GiB** (measured) | Dense, vision, 262144 context, MTP 5 |
| `qwen3.8-flash` | NVFP4 + FP8 table | **78.3 GiB** resident (measured) | MoE, 131072 context, MTP 2 |
| `bge-m3` | BF16 | **~2 GiB** | Pooling, shares a card |
| `bge-reranker-v2-m3` | BF16 | **2.1 GiB** (measured) | Pooling, shares a card |
| `whisper-large-v3` | FP16 | **3.1 GiB** (measured) | 448-token decoder window |
| `z-image-turbo` | BF16 | 24 GiB declared (~31 GB on disk) | vllm-omni, plus 2 GiB activation |
| `qwen-image-2512` | BF16 | 53 GiB declared (~54 GB on disk) | vllm-omni, plus 2 GiB activation |
| `qwen-image-edit-2511` | BF16 | 56 GiB declared (~58 GB on disk) | vllm-omni, plus 2 GiB activation |
| `qwen3-tts` | BF16 | 4.5 GiB declared | vllm-omni, plus 5 GiB activation (its two stages) |

- `qwen3.8-flash` is an NVFP4 body with an FP8 PLE table, 124 GB on disk. It
  takes a GB10 (util 0.81) or an RTX PRO 6000 (util 0.92) to itself.
- NVFP4, FP8 and BF16/FP16 execute on every supported card (GB10, RTX 5090,
  RTX PRO 5000, RTX PRO 6000).
- Flash-Next declares its `weight`: its 48 GiB FP8 PLE table is outside the GPU
  budget, mapped from the checkpoint files on GB10 (page cache) and pinned in
  host RAM on a discrete card.
- Overestimating a weight fails a fit that would work; underestimating
  produces an OOM at startup. The live check settles it.
- `qwen3-tts` passes `gpu_memory_utilization` 0.06 and 0.04 to its two stages
  through `--stage-overrides` (5.7 + 3.8 GiB on a 95.6 GiB card); the fractions
  are of the card, so on a smaller card raise them in the instance's `args`.

## KV cost

| Model | KV per token (fp8) | 128K | 256K |
|---|---:|---:|---:|
| `qwen3.8-27b` | **32 KiB** (16 of 64 layers) | 4.0 GiB | 8.0 GiB |
| `qwen3.8-flash` | **12 KiB** (12 of 48 layers) | 1.5 GiB | 3.0 GiB |

Measured on GB10, from vLLM's KV cache size:

| Model | util | KV tokens | Concurrency |
|---|---:|---:|---|
| `qwen3.8-27b` | 0.56 | 993K | **3.8** sessions at 256K (MTP 5) |
| `qwen3.8-flash` | 0.81 | 773K | **5.9** sessions at 128K (MTP 2) |

At util 0.81, `qwen3.8-flash` leaves about 15 GB of node memory for the PLE
page cache.

KV is what remains of `gpu_util × card` after weights and runtime overhead.
Measured on GB10 for `qwen3.8-27b` at util 0.56: budget 68.1 GiB, weights
21.3 GiB, KV 30.3 GiB, overhead 16.5 GiB with the MTP draft head and its KV.
`qwen3.8-flash` measured 6 GiB of overhead (non-torch 2.6, activation 3.0, CUDA
graph 0.4), its declared `activation`.

If the utilisation of co-resident containers sums past 1.0, whichever starts
last gets only the remainder; on unified memory the OS and page cache need
their share too. The dry-run's per-card sum is what prevents it.

## Per card class

For `qwen3.8-27b` at the native 262144, the need is weights + activation +
8.8 GiB of KV per concurrent session.

| Card | Memory | `qwen3.8-27b` | `qwen3.8-flash` |
|---|---:|---|---|
| RTX 5090 | 32 G | ✗ at 256K | ✗ |
| RTX PRO 5000 | 48 G | ○ 1 session (`concurrent_sessions: 1`) | ✗ |
| RTX PRO 6000 | 96 G | ○ 4 sessions | ○ alone, 2 sessions |
| GB10 | 128 G (unified) | ○ 4 sessions | ○ alone, 8 sessions |

- **RTX 5090**: 29.4 GiB of budget against a 33.9 GiB need for one session;
  use a shorter `max_len`. Retrieval and transcription fit.
- **GB10**: the budget is system RAM less the 12 GiB reserve.

### Several cards

Each instance pins its cards with `cards: [..]`. Compose uses them twice: as
the `device_ids` of the container's GPU reservation, which decides the cards,
and as `NVIDIA_VISIBLE_DEVICES`. The reservation has to carry them: Docker's
nvidia driver sets `NVIDIA_VISIBLE_DEVICES` from the reservation after the
service's own environment, so a `count: all` reservation hands every card to
the container. An instance without `cards` gets `count: all`.

A two-card 96 GiB image node, as in `nodes.example.yaml`:

| Card | Holds | Charged |
|---|---|---:|
| 0 | `qwen-image-2512` + `z-image-turbo` | 55 + 26 GiB |
| 1 | `qwen-image-edit-2511` + `qwen3-tts` | 58 + 9.5 GiB |

## Tuning

Per instance in `nodes.yaml`, over the catalogue:

| Field | Effect |
|---|---|
| `gpu_util` | `--gpu-memory-utilization`; what the card is charged |
| `max_len` | `--max-model-len`; LiteLLM reads it as `max_input_tokens` |
| `concurrent_sessions` | Sessions the estimate assumes; does not limit vLLM |
| `args` | e.g. `[--max-num-seqs, "64"]` after the catalogue's flags |

The catalogue sets for `qwen3.8-27b`: `--max-num-batched-tokens 16384` (the
vision mm-budget's lower bound), `--max-num-seqs 128` (the hybrid conv-state
cache bounds CUDA-graph capture; unset, capture OOMs), MTP 5; for
`qwen3.8-flash`: `--max-num-seqs 16`, matching its `max_inflight`, MTP 2.
Health-check `start_period` is 600 s for the 27B, 1500 s for Flash-Next (it
loads in about 15 minutes) and 120 s for pooling and transcription;
`unhealthy` inside that window is normal.

## Throughput

Measured on GB10, warm, 400-token generations:

| Model | Condition | tok/s |
|---|---|---:|
| `qwen3.8-27b` | Single stream, prose, MTP 5 | 15 |
| `qwen3.8-27b` | Single stream, code, MTP 5 | 24 |
| `qwen3.8-27b` | Single stream, no speculation | 11 |
| `qwen3.8-27b` | 4 / 8 / 16 concurrent requests, aggregate | 45 / 81 / 141 |

One instance batches; a second instance on the same card adds only a second
copy of the weights. Utilisation sets KV capacity, not speed.
