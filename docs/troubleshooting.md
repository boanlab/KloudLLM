# Troubleshooting

Symptoms and fixes. Reference detail lives in the neighbouring documents;
shell knobs such as `KLOUDLLM_VLLM_WAIT_TIMEOUT` are in the
[environment variable reference](env-reference.md#7-shell-only-variables).

## After the first run: "this means it worked"

```bash
# 1) Containers healthy, here and on the nodes
docker compose ps
./scripts/setup.sh nodes status

# 2) Model catalogue (LiteLLM publishes no host port; go through the gateway)
KEY=$(grep ^LITELLM_MASTER_KEY .env | cut -d= -f2)
curl -sf -H "Authorization: Bearer $KEY" http://localhost:8080/v1/models \
  | jq -r '.data[].id'
```

- Every container `running (healthy)` means normal.
- `health: starting` past the instance's `start_period` needs diagnosis: 120 s
  for pooling and transcription, 600 s for `qwen3.8-27b`, 1500 s for
  `qwen3.8-flash`, 300 s otherwise.

## nodes check says it does not fit

- `✗ card N: X GiB charged, Y GiB available`: lower `gpu_util` or `max_len`
  of an instance on that card, or move one to another card (`cards`) or node.
- `✗ weights missing or incomplete: ...` (`apply`, `check --live`; a plain
  `check` notes it as `· weights not downloaded yet`):
  `./scripts/setup.sh nodes download --node <id>`; an interrupted download
  (`.kloudllm-downloading` left in the directory) resumes.
- `✗ needs a gb10 or pro6000 card`: the model's `gpu_classes` exclude this
  card.
- `✗ max_len N is above the native M`: lower `max_len`.
- `✗ no answer: unreachable over SSH` (verdict `UNREACHABLE`): SSH to the
  node fails; `check --offline` works from `card_memory` meanwhile.
- `✗ gpu_util ...` with `vLLM would not start`: the share is below weights,
  activation and one `max_len` sequence. Raise `gpu_util` or lower `max_len`.
- `· gpu_util ...` with `vLLM serves fewer concurrent sequences`: it fits, but
  the declared share holds less KV than `concurrent_sessions` at `max_len`.
  Raise `gpu_util` or accept it.

Details: [GPU memory](gpu-memory.md#the-calculated-dry-run). When the estimate
and reality disagree, `nodes check --live --node <id>` settles it.

## nodes apply reports failures

`apply` prints `✗ <node>: ...` per failed node, and skips a node that does not
answer over SSH. The other nodes are applied, `.env` gets the endpoints of all
of them, LiteLLM is refreshed, and the exit status is 3. Requests to a failed
node's models fail until it is fixed and applied again
(`nodes apply --node <id>`). Exit 1 means nothing was applied: a node does
not fit, or none answered.

```bash
./scripts/setup.sh nodes status --node <id>
ssh <node> 'cd KloudLLM && docker compose -p kloudllm-node \
  -f compose.node.yml logs --tail 100 <name>'
```

A note naming `vllm-*` or `omni-*` containers: they run outside the
`kloudllm-node` project and may hold its ports or cards; stop them on the node.

## Container restart loop

```bash
docker ps -a --format "table {{.Names}}\t{{.Status}}\t{{.RestartCount}}"
FMT='{{.RestartCount}} / {{.State.Status}}'
FMT+=' / OOMKilled: {{.State.OOMKilled}} / ExitCode: {{.State.ExitCode}}'
docker inspect <name> --format "$FMT"
docker logs --tail 100 <name>
```

- `OOMKilled: true`: check with `free -h`.
- NVRM OOM (vLLM): see [vLLM cold-start failure](#vllm-cold-start-failure).

## vLLM cold-start failure

Symptom: a `kloudllm-<name>` container restarts forever in `starting`, with
`Engine core initialization failed` in the log.

```bash
docker logs kloudllm-qwen3.8-27b 2>&1 \
  | grep -B 5 "Engine core initialization\|CUDA\|out of memory" \
  | head -30
sudo dmesg -T | grep -iE "nvrm|oom" | tail -10
```

By symptom, its cause and the fix:

- **`_initialize_kv_caches` fails**: `gpu_util` is too low, leaving no room
  for weights plus KV. Raise that instance's `gpu_util` in `nodes.yaml`, then
  `nodes check` and `nodes apply`.
- **`max_num_seqs (...)` followed by `exceeds available Mamba cache
  blocks`**: the hybrid conv-state cache in `qwen3.8-27b` requires
  `max_num_seqs ≤ state blocks` during cudagraph capture. Lower
  `--max-num-seqs` in the instance's `args`; the log prints the block count.
- **`ModuleNotFoundError: 'pytest'`**: the derived image is missing its pytest
  layer. Run `./scripts/node.sh install --reinstall` on the node.
- **`NVRM: Out of memory` (dmesg)**: on unified memory (GB10), page cache plus
  co-resident vLLM. Drop the caches; if it recurs, shrink that node's
  instances.

  ```bash
  sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
  ```

- **OS killer during weight load**: RAM smaller than the weights. Stop other
  containers.
- **`CUDA out of memory`, with every container on GPU 0 in
  `nvidia-smi --query-compute-apps`**: instances without `cards` take card 0.
  Give each instance its `cards` in `nodes.yaml`.

## Swap thrash (mid-stream stall)

When the vLLM KV cache is pushed into swap, per-token latency grows into
seconds.

```bash
free -h                       # 5 GB+ of swap used is suspicious
cat /proc/sys/vm/swappiness   # 60 by default
```

| Action | Notes |
|---|---|
| `./scripts/tune-host.sh` | Persists `vm.swappiness=10` |
| `sudo sysctl vm.swappiness=10` | Immediate, not persistent |
| `sudo swapoff -a && sudo swapon -a` | Clears swap; risks OOM if RAM is tight |
| Fewer or smaller instances on the node | The real fix |

## Streams dropped mid-answer

Clients see `peer closed connection without sending complete message body
(incomplete chunked read)` on several streams at once, and the gateway logs
`aborting with incomplete response` with `reading: unexpected EOF`. Look for a
LiteLLM worker restart at the same second:

```bash
docker logs -t kloudllm-litellm 2>&1 \
  | grep -E 'Child process|WORKER TIMEOUT|Booting worker'
sar -W    # pswpin/s in the same 10-minute slot
```

`Waiting for child process [N]` / `Child process [N] died` with no traceback
is uvicorn's supervisor killing a worker that missed its 5 s ping; every
stream on that worker dies with it. A worker misses the ping when it stalls
holding the GIL, as it does on swap-in when its idle pages were swapped out.
The compose file runs the workers under gunicorn (`--run_gunicorn`, 600 s
heartbeat), which lets such a stall pass as a pause instead of a restart.
Keeping the host out of swap (see [Swap thrash](#swap-thrash-mid-stream-stall))
removes the stall itself.

`reading: context canceled` in the gateway log is the client closing first; it
is not an upstream failure.

## Model server unreachable

Discovery in `gen-litellm-config.sh` hit a TCP failure (`vllm unreachable: <url>`).

```bash
curl -sf http://<node>:8001/health && echo up    # no key needed
printf 'Authorization: Bearer %s\n' "$(grep ^NODE_API_KEY .env | cut -d= -f2)" \
  | curl -sf -H @- http://<node>:8001/v1/models | jq '.data[].id'
```

- `/health` fails: the container is not up; `./scripts/setup.sh nodes status --node <id>`.
- `/health` answers but `/v1/models` is 401: the node runs with another
  `NODE_API_KEY`; `./scripts/setup.sh nodes apply --node <id>` writes the current one.
- Restarting forever: see [vLLM cold-start failure](#vllm-cold-start-failure).

## LiteLLM unreachable

```bash
docker logs --tail 50 kloudllm-litellm
curl -sf http://localhost:8080/litellm/health/liveliness   # 200
```

- **`LITELLM_MASTER_KEY` empty**: `gen-env.sh --fill`, or fill it in.
- **Database migration failed**: is postgres healthy? Check
  `docker logs kloudllm-litellm-db`.
- **Hit `:8000` directly**: use `/v1/*` or `/litellm/*`; the gateway is the
  only published port.
- **`manage.sh` cannot connect**: is the gateway up on `GATEWAY_PORT`? Run
  from elsewhere, set `LITELLM_URL` to
  `http://<host>:<GATEWAY_PORT>/litellm`.

## Models missing

```bash
KEY=$(grep ^LITELLM_MASTER_KEY .env | cut -d= -f2)
curl -sf -H "Authorization: Bearer $KEY" \
  http://localhost:8080/litellm/model/info \
  | jq -r '.data[].model_name' | sort -u
grep -E '^(NODE_|VLLM_|IMAGE_)ENDPOINTS' .env
```

- A `local/*` model missing: no URL for it in the endpoint keys (is it in
  `nodes.yaml`, not on a `hold` node, and applied?). Then `./scripts/setup.sh config`.
- Listed for the master key but not for an application key: the app's team has
  a model list without it; add it with `./scripts/manage.sh team models`, or
  use an app team with no list (every model).
- An OpenRouter model missing: `OR_PROVIDER_ALLOW`, `OR_MODEL_EXCLUDE` or the
  run policy left it out; the generator logs one line naming them.
- Missing from the portal only: the portal reads
  `services/litellm/config.yaml`, which is world-readable only while every
  secret in it is an `os.environ/` reference. The generator names where a
  literal secret sits and keeps the file 0600; move the value into `.env`.

## 429 local_saturated

Every server of that `local/*` model is at `kloudllm_max_inflight` or
queueing. It is the gate working: the client retries after `Retry-After` or
uses the twin ([API](api.md#saturation-429-local_saturated)). To serve more,
add an instance (`nodes.yaml`), or raise the cap (`max_inflight` in the
catalogue, `CONCURRENCY_GATE_CAPS`) where vLLM has the KV to hold it.
`CONCURRENCY_GATE_DEBUG=1` logs the gate's polls.

## /metrics answers 401

The request lacks `X-Metrics-Key`, or the running gateway holds another
`METRICS_KEY` than the client. After changing it, recreate the gateway:

```bash
docker compose up -d --no-deps --force-recreate gateway
```

## Diagnostic helpers

| Command | Purpose |
|---|---|
| `setup.sh nodes check` | The dry-run; `--offline` or `--live` |
| `setup.sh nodes status` | Instances, health and cards on each node |
| `setup.sh nodes logs --node <id>` | One node's logs; add a name for one instance |
| `python3 -m kloudllm render` | The compose file `apply` would write (`--node <id>`) |
| `python3 -m kloudllm endpoints` | What `.env` gets from `nodes.yaml` |
| `manage.sh app list` | Applications |
| `manage.sh team list` | Teams |
| `manage.sh key list` | Virtual keys |
| `manage.sh user usage` | Per-user spend against the budget (`--user <email>`) |
| `manage.sh key show` | Plaintext keys from the local ledger |
| `tune-host.sh --check` | Current `vm.swappiness` against the recommended value |
| `gen-litellm-config.sh --dry-run` | The model list, printed; seeds only a missing config |
| `gen-litellm-config.sh --check-prices` | Declared prices against the OpenRouter catalogue |

## Starting over (destructive)

```bash
./scripts/setup.sh clean        # remove containers and ./data
./scripts/gen-env.sh --force    # regenerate .env
./scripts/setup.sh all
```

> This cannot be undone. Copy the directories below first.

- `./data/litellm/postgres`: LiteLLM's keys, teams, users and spend.
- `./data/ledger`: issued keys in plaintext (`keys.json`), the topup ledger
  (`topups.json`) and the team cache (`teams.json`). LiteLLM stores only key
  hashes, so losing `keys.json` loses the plaintext of every issued key.

`clean` leaves the GPU nodes alone; `./scripts/node.sh down` on a node stops
its instances.

## See also

- [Environment variables](env-reference.md): every `.env` key
- [Models and nodes](models.md): the catalogue and `nodes.yaml`
- [GPU memory](gpu-memory.md): the dry-run and what fits per card
