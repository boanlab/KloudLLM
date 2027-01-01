# Operations

Day-two tasks after [deploying](../README.md#deploy-from-scratch).

## Upgrading

```bash
git pull
./scripts/setup.sh upgrade
```

- Resyncs every node's checkout, rebuilds the vLLM image on the repo's base
  image, completes the weights, applies the nodes, then runs `setup.sh up`.
- Nodes follow the repo's vLLM and vllm-omni versions. To pin one, see
  [pinning an image](#pinning-an-image).
- `setup.sh nodes prune` lists the weights a node no longer runs (models
  dropped from `models.yaml` included) and superseded vLLM images; `-y`
  deletes them. Weights `setup.sh` did not download are only listed.
  A `models_root` shared between nodes (NFS) holds other nodes' weights too:
  do not prune it.
- `upgrade --build` builds the stack's images from the working tree.

### Pinning an image

```bash
./scripts/setup.sh nodes install --image <tag> --node <n>   # --omni-image <tag> for vllm-omni
./scripts/setup.sh nodes apply --node <n>
```

`nodes install --unpin --node <n>` follows the repo again.

## Changing a deployed model

Edit its entry in `nodes.yaml` ([fields](models.md#nodesyaml)):

```yaml
  - id: '11'
    host: ops@10.0.0.11
    models:
      - id: qwen3.8-27b
        max_len: 131072
        gpu_util: 0.6
```

```bash
./scripts/setup.sh nodes apply --node 11   # checks the fit, then restarts
```

## Moving a model

```bash
./scripts/setup.sh deploy qwen3.8-27b --node 12   # second copy, serving
./scripts/setup.sh undeploy qwen3.8-27b --node 11
```

## Removing a node

```bash
./scripts/setup.sh nodes remove 11
```

Stops its models and gpu-exporter, removes its firewall rules, drops it from
`nodes.yaml`; a `hold` node is only dropped. Left on the machine: images,
weights (`models_root`), the checkout (`remote_dir`) and its `.env`.

To delete the weights and images too, prune before removing:

```bash
./scripts/setup.sh nodes prune --node 11 -y
./scripts/setup.sh nodes remove 11
```

## Backup

```bash
U="$(sed -n 's/^LITELLM_DB_USER=//p' .env)"; U="${U:-litellm}"   # DB user
docker exec kloudllm-litellm-db pg_dump -U "$U" -d litellm > litellm.sql
tar czf kloudllm-backup.tgz litellm.sql .env \
  $(ls -d nodes.yaml data/ledger 2>/dev/null)
```

- The archive holds every secret and plaintext key: keep it like `.env`.

Restore into a fresh checkout:

```bash
tar xzf kloudllm-backup.tgz
U="$(sed -n 's/^LITELLM_DB_USER=//p' .env)"; U="${U:-litellm}"
docker compose up -d --wait litellm-db
docker exec kloudllm-litellm-db psql -q -U "$U" -d postgres \
  -c 'DROP DATABASE litellm' -c 'CREATE DATABASE litellm'
docker exec -i kloudllm-litellm-db psql -q -U "$U" -d litellm < litellm.sql
./scripts/setup.sh up
```

On another machine, the GPU nodes know only the old orchestrator. Log in to
each once, then set the firewall again:

```bash
ssh-copy-id <user@host>                # once per node
./scripts/setup.sh nodes firewall      # add --allow <ip> if the nodes were added with it
```

## Rotating secrets

| Secret | New value | Then |
|---|---|---|
| Application key | | `manage.sh app rotate --name <app>` |
| `LITELLM_MASTER_KEY` | `sk-` + `openssl rand -hex 32` | `setup.sh up` |
| `METRICS_KEY` | `openssl rand -hex 32` | `setup.sh up` |
| `NODE_API_KEY` | `node-` + `openssl rand -hex 24` | `nodes apply`, `up` |
| `LITELLM_DB_PASSWORD` | `openssl rand -hex 16` | below |
| `HF_TOKEN` | from Hugging Face | `setup.sh nodes status` |

- Put the new value in `.env`, then run the command.
- Application keys stay valid across a master key change; the admin UI
  password is the new master key.
- Any `setup.sh nodes` command copies `HF_TOKEN` to the nodes; an empty one
  is removed there.
- `NODE_API_KEY` reaches the nodes in `nodes.yaml`; servers listed by hand in
  `VLLM_ENDPOINTS` or `IMAGE_ENDPOINTS` need it set there too.

The database keeps its password, so change it there first:

```bash
U="$(sed -n 's/^LITELLM_DB_USER=//p' .env)"; U="${U:-litellm}"
NEW="$(openssl rand -hex 16)"
printf "ALTER USER \"%s\" PASSWORD '%s';\n" "$U" "$NEW" \
  | docker exec -i kloudllm-litellm-db psql -q -U "$U" -d litellm
echo "$NEW"   # into .env as LITELLM_DB_PASSWORD, then setup.sh up
```

## Starting over (destructive)

```bash
./scripts/setup.sh clean   # containers and ./data: keys, teams, spend
./scripts/setup.sh up
```

`.env` and the GPU nodes stay as they are; back up first.
