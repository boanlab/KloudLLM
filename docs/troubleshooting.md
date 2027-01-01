# Troubleshooting

Symptoms and fixes. Shell knobs such as `KLOUDLLM_VLLM_WAIT_TIMEOUT`:
[env-reference](env-reference.md#7-shell-only-variables).

## After the first run: "this means it worked"

```bash
docker compose ps                     # every container running (healthy)
./scripts/setup.sh nodes status       # same on the nodes
KEY=$(grep ^LITELLM_MASTER_KEY .env | cut -d= -f2)
curl -sf -H "Authorization: Bearer $KEY" http://localhost:8080/v1/models \
  | jq -r '.data[].id'
```

`health: starting` is normal within the instance's `start_period`: 120 s for
pooling and transcription, 600 s for `qwen3.8-27b`, 1500 s for
`qwen3.8-flash`, 300 s otherwise.

## setup.sh up stops

| Message | Fix |
|---|---|
| `cannot use the docker socket` | Join the `docker` group, log out and in (or `newgrp docker`), rerun |
| `docker daemon not reachable` | `sudo systemctl start docker`, rerun |
| `docker compose v2 is required` | Install the Compose v2 plugin |

## nodes add or deploy stops

| Message | Fix |
|---|---|
| `no key login to <host>` | `ssh-copy-id <host>` once, then rerun |
| `no passwordless sudo` | Run the printed `sudoers.d` command, then rerun |
| `no working NVIDIA driver` | Install the R580+ driver, reboot, rerun |
| `missing: ... no apt-get` | Install them by hand (non-Debian node), rerun |
| `docker is not usable in this shell` | Log out and in (`newgrp docker`), rerun |
| `<model>: fits on no node` | See the per-node reason; `undeploy` or add a node |
| `<model> on <node>: applied again` | Deployed; `--node <other>` adds a copy |
| `download failed on <node>` | Rerun `deploy`; the download resumes |
| `<node>: not started` | Fix the cause above, rerun the same `deploy` |
| `the stack is not running` | Deployed, not served: `./scripts/setup.sh up` |
| `firewall --allow <orchestrator IPv4>` | IPv6 SSH: rerun with `--allow <IPv4>` |

## nodes check says it does not fit

| Message | Fix |
|---|---|
| `✗ card N: X GiB charged, Y GiB available` | Lower `gpu_util`/`max_len`, or move an instance |
| `✗ weights missing or incomplete` | `nodes download --node <id>` (resumes) |
| `✗ needs a gb10 or pro6000 card` | The model's `gpu_classes` exclude this card |
| `✗ max_len N is above the native M` | Lower `max_len` |
| `✗ no answer: unreachable over SSH` | Fix SSH; `check --offline` works meanwhile |
| `✗ GPU reset required: card N ...` | The driver took the card out of service after an Xid (`dmesg \| grep Xid`); reboot the node. `deploy` and `apply` skip it until then |
| `✗ ... holds ...` / `vLLM would not start` | Raise `gpu_util` or lower `max_len` |
| `· gpu_util ...` / `fewer concurrent sequences` | Fits, with less KV than `concurrent_sessions` needs |

A plain `check` notes missing weights as `· weights not downloaded yet`.
Details: [GPU memory](gpu-memory.md#the-calculated-dry-run); when estimate and
reality disagree, `nodes check --live --node <id>` settles it.

## nodes apply reports failures

- Exit 3: a node failed (`✗ <node>: ...`) or did not answer SSH; the rest
  were applied, `.env` and LiteLLM refreshed. Fix it, then
  `nodes apply --node <id>`.
- Exit 1: nothing applied (a node does not fit, or none answered).
- A note naming `vllm-*` or `omni-*` containers: they run outside the
  `kloudllm-node` project and may hold its ports or cards; stop them.

```bash
./scripts/setup.sh nodes status --node <id>
./scripts/setup.sh nodes logs --node <id> <name>
```

## Container restart loop

```bash
docker ps -a --format "table {{.Names}}\t{{.Status}}\t{{.RestartCount}}"
FMT='{{.RestartCount}} / {{.State.Status}}'
FMT+=' / OOMKilled: {{.State.OOMKilled}} / ExitCode: {{.State.ExitCode}}'
docker inspect <name> --format "$FMT"
docker logs --tail 100 <name>
```

`OOMKilled: true`: check `free -h`. vLLM failing: next section.

## vLLM cold-start failure

A `kloudllm-<name>` container restarts in `starting` with
`Engine core initialization failed`.

```bash
docker logs kloudllm-qwen3.8-27b 2>&1 \
  | grep -B 5 "Engine core initialization\|CUDA\|out of memory" | head -30
sudo dmesg -T | grep -iE "nvrm|oom" | tail -10
```

| Symptom | Fix |
|---|---|
| `_initialize_kv_caches` fails | Raise `gpu_util`; `nodes check`, `nodes apply` |
| `exceeds available Mamba cache blocks` | Lower `--max-num-seqs` in `args` |
| `ModuleNotFoundError: 'pytest'` | `nodes install --reinstall`, `nodes apply` |
| `NVRM: Out of memory` (dmesg, GB10) | Drop caches (below); shrink instances if it recurs |
| OS killer during weight load | RAM below the weights; stop other containers |
| `CUDA out of memory`, all on GPU 0 | Give each instance its `cards` |

The Mamba message comes after `max_num_seqs (...)` and gives the block
count. Dropping caches: `sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'`.

## Swap thrash (mid-stream stall)

KV cache in swap makes each token take seconds. Check `free -h` (5 GB+ of
swap used is suspicious) and `cat /proc/sys/vm/swappiness`.

| Action | Notes |
|---|---|
| `./scripts/tune-host.sh` | Persists `vm.swappiness=10` |
| `sudo sysctl vm.swappiness=10` | Immediate, not persistent |
| `sudo swapoff -a && sudo swapon -a` | Clears swap; risks OOM |
| Fewer or smaller instances | The real fix |

## Streams dropped mid-answer

Clients see `incomplete chunked read` on several streams; the gateway logs
`aborting with incomplete response`. Usually a LiteLLM worker stalled (often
on swap-in) and was restarted:

```bash
docker logs -t kloudllm-litellm 2>&1 \
  | grep -E 'Child process|WORKER TIMEOUT|Booting worker'
sar -W    # pswpin/s at the same time
```

Workers ride out short stalls; keep the host out of swap
([Swap thrash](#swap-thrash-mid-stream-stall)). `reading: context canceled`
is the client closing first.

## Model server unreachable

`gen-litellm-config.sh` logs `vllm unreachable: <url>`.

```bash
curl -sf http://<node>:8001/health && echo up    # no key needed
printf 'Authorization: Bearer %s\n' "$(grep ^NODE_API_KEY .env | cut -d= -f2)" \
  | curl -sf -H @- http://<node>:8001/v1/models | jq '.data[].id'
```

- `/health` fails: container down; `setup.sh nodes status --node <id>`.
- `/v1/models` is 401: the node has another `NODE_API_KEY`;
  `setup.sh nodes apply --node <id>`.

## LiteLLM unreachable

```bash
docker logs --tail 50 kloudllm-litellm
curl -sf http://localhost:8080/litellm/health/liveliness   # 200
```

- `LITELLM_MASTER_KEY` empty: rerun `setup.sh up` (it fills `.env`).
- Database migration failed: `docker logs kloudllm-litellm-db`.
- `:8000` is not published; use the gateway.
- `manage.sh` from another host: `LITELLM_URL=http://<host>:<GATEWAY_PORT>/litellm`.

## Models missing

```bash
KEY=$(grep ^LITELLM_MASTER_KEY .env | cut -d= -f2)
curl -sf -H "Authorization: Bearer $KEY" \
  http://localhost:8080/litellm/model/info \
  | jq -r '.data[].model_name' | sort -u
grep -E '^(NODE_|VLLM_|IMAGE_)ENDPOINTS' .env
```

- `local/*` missing: no URL in the endpoint keys (not in `nodes.yaml`, on a
  `hold` node, or not applied); then `./scripts/setup.sh config`.
- Missing for an app key only: its team's model list lacks it;
  `manage.sh team models`.
- OpenRouter model missing: `OR_PROVIDER_ALLOW`, `OR_MODEL_EXCLUDE` or the run
  policy; the generator logs what it left out.
- "literal secret at …": every secret in `services/litellm/config.yaml` must
  be an `os.environ/` reference; move the value into `.env`. The config is
  unchanged until then.

## 429 local_saturated

Every server of the model is at `kloudllm_max_inflight` or queueing
([API](api.md#saturation-429-local_saturated)). To serve more: add an
instance, or raise `max_inflight` / `CONCURRENCY_GATE_CAPS` where vLLM has
the KV. `CONCURRENCY_GATE_DEBUG=1` logs the gate.

## /metrics answers 401

Missing `X-Metrics-Key`, or the gateway holds another `METRICS_KEY`. After
changing it: `setup.sh up` ([rotating secrets](operations.md#rotating-secrets)).

## Diagnostic helpers

| Command | Purpose |
|---|---|
| `setup.sh nodes check` | Dry-run; `--offline` or `--live` |
| `setup.sh nodes status` | Instances, health, cards per node |
| `setup.sh nodes logs --node <id> [name]` | One node's logs |
| `python3 -m kloudllm render --node <id>` | The compose file `apply` would write |
| `python3 -m kloudllm endpoints` | What `.env` gets from `nodes.yaml` |
| `manage.sh app list` / `team list` / `key list` | Applications, teams, keys |
| `manage.sh user usage [--user <email>]` | Spend against budget |
| `manage.sh key show` | Plaintext keys from the ledger |
| `tune-host.sh --check` | Current `vm.swappiness` |
| `gen-litellm-config.sh --dry-run` | The model list, printed |
| `gen-litellm-config.sh --check-prices` | Declared vs OpenRouter prices |

## Starting over (destructive)

See [operations](operations.md#starting-over-destructive) and back up first
([backup](operations.md#backup)).
