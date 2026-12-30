# GPU memory guide

Whether a node's models fit, and how much each model takes.

```bash
./scripts/setup.sh nodes check [--node <id>]             # against free memory
./scripts/setup.sh nodes check --offline                 # against card_memory
./scripts/setup.sh nodes check --live [--node <id>] [--on <id>]  # real run
```

`nodes check` is `python3 -m kloudllm check`; only `--live` touches the nodes.

## The calculated dry-run

### Capacity

| Mode | Reads | Budget per card |
|---|---|---|
| default | The node over SSH | Card − reserve − memory used outside `kloudllm-*` |
| `--offline` | `gpu`, `cards`, `card_memory` from `nodes.yaml` | Card memory − reserve |

The default reads `nvidia-smi`, `/proc/meminfo`, checkpoints under
`models_root` and running containers.

Reserve: 8% of the card, clamped to 1–8 GiB. GB10 (unified memory): system
RAM less 12 GiB (`kloudllm/inventory.py::_UNIFIED_RESERVE_BYTES`).

### Need per instance

`kloudllm/sizing.py`:

```
per card = weights / tensor_parallel + activation + KV / kv_shards
KV       = (bytes per token x max_len + sliding bytes per sequence)
           x sessions x 1.10
```

- **Weights**: measured on the node, else from `config.json` (node, local
  `~/.cache/kloudllm/models`, or the Hub with `HF_TOKEN`); catalogue `weight`
  overrides.
- **KV**: in `--kv-cache-dtype` (fp8, else bf16), KV-bearing layers only;
  sliding-window layers cost a flat amount per sequence.
  `kv_shards = min(tensor_parallel, kv heads)`, 1 for MLA.
- **Activation**: 10 GiB generate, 2 GiB pooling, capped at 12% of the card;
  catalogue `activation` overrides.
- Pooling and vllm-omni models: weights plus activation, no KV.
- `max_len`: instance, else catalogue, else native. `sessions`:
  `concurrent_sessions` (default 4).

### Charge

- vLLM instance: its `gpu_util` share of the card (instance, else catalogue
  for the class, else the estimate rounded up, 0.05–0.95).
- vllm-omni instance: its need.
- No `cards`: charged on cards `0..tensor_parallel-1`.

| Outcome | Mark | Fits |
|---|---|---|
| Card charges above budget | `✗` | No; `apply` needs `--force` |
| Wrong class or arch, missing cards, `max_len` above native | `✗` | No |
| Weights missing (`apply`, `check --live`) | `✗` | No; plain `check` only notes it |
| Share (or 0.95) below weights + activation + one sequence | `✗` | No; vLLM would not start |
| `gpu_util` below the estimate, above that floor | `·` | Yes; fewer concurrent sequences |
| No `cards` on a multi-card node | `·` | Yes; takes card 0 up |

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

`NEED` is the estimate, `TAKES` the charge, `STATE` `running` if already up.
Exit 0 when every node fits, else 1.

## The live check

`check --live` starts the instances for real, measures, and removes them:

1. Dry-run first; a node that does not fit is skipped unless `--force`.
2. Target: the node, or `--on <id>` (with `--node`) for a free node with the
   same cards. A target running `kloudllm-*` containers is refused.
3. Project `kloudllm-check`: containers `kloudllm-check-<name>`, host ports
   +10000.
4. Waits for `/health` (`--timeout`, 1800 s); a crash prints its log tail.
5. Reads the KV cache from `/metrics` (`vllm:cache_config_info`) and prints
   it as tokens and as sequences of `max_len`.
6. One small request per instance (chat, embeddings, rerank, 1 s of silence,
   a 512×512 picture); speech and image edit: health only.
   `--no-request` skips it.
7. Removes everything; `--keep` leaves it running.

## The lineup

| Model | Quant | Weights | Notes |
|---|---|---:|---|
| `qwen3.8-27b` | NVFP4 | **21.3 GiB** (measured) | Dense, vision, 262144 ctx, MTP 5 |
| `qwen3.8-flash` | NVFP4 + FP8 table | **78.3 GiB** resident (measured) | MoE, 131072 ctx, MTP 2; 124 GB on disk |
| `bge-m3` | BF16 | **~2 GiB** | Pooling |
| `bge-reranker-v2-m3` | BF16 | **2.1 GiB** (measured) | Pooling |
| `whisper-large-v3` | FP16 | **3.1 GiB** (measured) | 448-token decoder |
| `z-image-turbo` | BF16 | 24 GiB declared | vllm-omni, +2 GiB activation; ~31 GB on disk |
| `qwen-image-2512` | BF16 | 53 GiB declared | vllm-omni, +2 GiB activation; ~54 GB on disk |
| `qwen-image-edit-2511` | BF16 | 56 GiB declared | vllm-omni, +2 GiB activation; ~58 GB on disk |
| `qwen3-tts` | BF16 | 4.5 GiB declared | vllm-omni, +5 GiB activation |

- `qwen3.8-flash` takes a GB10 (util 0.81) or RTX PRO 6000 (0.92) alone; its
  48 GiB PLE table is outside the GPU budget.
- `qwen3-tts` sets `gpu_memory_utilization` 0.06 / 0.04 for its two stages
  (`--stage-overrides`, fractions of a 95.6 GiB card); raise them in `args`
  on smaller cards.
- An overestimated weight fails a fit that would work; an underestimated one
  OOMs at start. The live check settles it.

## KV cost

| Model | KV per token (fp8) | 128K | 256K |
|---|---:|---:|---:|
| `qwen3.8-27b` | **32 KiB** (16 of 64 layers) | 4.0 GiB | 8.0 GiB |
| `qwen3.8-flash` | **12 KiB** (12 of 48 layers) | 1.5 GiB | 3.0 GiB |

Measured on GB10:

| Model | util | KV tokens | Concurrency |
|---|---:|---:|---|
| `qwen3.8-27b` | 0.56 | 993K | **3.8** sessions at 256K |
| `qwen3.8-flash` | 0.81 | 773K | **5.9** sessions at 128K |

- `qwen3.8-27b` at 0.56: budget 68.1 GiB = weights 21.3 + KV 30.3 +
  overhead 16.5 (incl. MTP head).
- `qwen3.8-flash`: 6 GiB overhead (its declared `activation`); leaves ~15 GB
  of node memory for the PLE page cache.
- Co-resident `gpu_util` past 1.0: the last to start gets the remainder. The
  dry-run's per-card sum prevents it.

## Per card class

`qwen3.8-27b` at 262144 needs weights + activation + 8.8 GiB per session.

| Card | Memory | `qwen3.8-27b` | `qwen3.8-flash` |
|---|---:|---|---|
| RTX 5090 | 32 G | ✗ at 256K (29.4 GiB budget, 33.9 GiB need) | ✗ |
| RTX PRO 5000 | 48 G | ○ 1 session (`concurrent_sessions: 1`) | ✗ |
| RTX PRO 6000 | 96 G | ○ 4 sessions | ○ alone, 2 sessions |
| GB10 | 128 G (unified) | ○ 4 sessions | ○ alone, 8 sessions |

All four run NVFP4, FP8 and BF16/FP16. Retrieval and transcription fit
everywhere.

### Several cards

Pin each instance with `cards: [..]`; it becomes the GPU reservation's
`device_ids` and `NVIDIA_VISIBLE_DEVICES`. Without `cards` the reservation
is `count: all` and the container sees every card.

Two-card 96 GiB image node (`nodes.example.yaml`):

| Card | Holds | Charged |
|---|---|---:|
| 0 | `qwen-image-2512` + `z-image-turbo` | 55 + 26 GiB |
| 1 | `qwen-image-edit-2511` + `qwen3-tts` | 58 + 9.5 GiB |

## Tuning

Per instance in `nodes.yaml`:

| Field | Effect |
|---|---|
| `gpu_util` | `--gpu-memory-utilization`; the card's charge |
| `max_len` | `--max-model-len`; becomes `max_input_tokens` |
| `concurrent_sessions` | Sessions the estimate assumes; no limit on vLLM |
| `args` | e.g. `[--max-num-seqs, "64"]`, after the catalogue's |

Catalogue flags: `qwen3.8-27b` `--max-num-batched-tokens 16384`,
`--max-num-seqs 128` (needed for CUDA-graph capture), MTP 5;
`qwen3.8-flash` `--max-num-seqs 16`, MTP 2.

## Throughput

Measured on GB10, warm, 400-token generations, `qwen3.8-27b`:

| Condition | tok/s |
|---|---:|
| Single stream, prose, MTP 5 | 15 |
| Single stream, code, MTP 5 | 24 |
| Single stream, no speculation | 11 |
| 4 / 8 / 16 concurrent, aggregate | 45 / 81 / 141 |

One instance batches; a second on the same card only duplicates weights.
`gpu_util` sets KV capacity, not speed.
