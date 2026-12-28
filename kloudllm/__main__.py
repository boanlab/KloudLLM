"""KloudLLM node control: what runs on each GPU node is nodes.yaml.

    python3 -m kloudllm check [--node N] [--offline]   calculated dry-run (default)
    python3 -m kloudllm check --live [--node N] [--on M] [--timeout S] [--no-request] [--keep]
                                                         start, measure and remove the instances
    python3 -m kloudllm render --node N [--offline]     the node's compose file, printed
    python3 -m kloudllm apply [--node N] [-y] [--force] check, then bring nodes to nodes.yaml
    python3 -m kloudllm endpoints [--write-env]         where each model answers (.env keys)
    python3 -m kloudllm list                             nodes.yaml as TSV, for the shell scripts
    python3 -m kloudllm catalog                          models.yaml as TSV, for the shell scripts

nodes.yaml is read from KLOUDLLM_NODES_FILE, else ./nodes.yaml (see
nodes.example.yaml); NODE_API_KEY and HF_TOKEN from the environment, else .env.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from kloudllm import catalog, compose, fit, nodes, remote
from kloudllm.types import GB

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_YAML = Path(__file__).resolve().parent / "models.yaml"
ENV_FILE = PROJECT_DIR / ".env"


def _env(key: str, default: str = "") -> str:
    if os.environ.get(key):
        return os.environ[key]
    try:
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            if k.strip() == key:
                return v.strip()
    except FileNotFoundError:
        pass
    return default


def _nodes_file() -> Path:
    raw = os.environ.get("KLOUDLLM_NODES_FILE") or _env("KLOUDLLM_NODES_FILE")
    return Path(raw) if raw else PROJECT_DIR / "nodes.yaml"


def _load(required: bool = True) -> nodes.Cluster:
    path = _nodes_file()
    if not path.is_file():
        if required:
            print(f"{path} not found — copy nodes.example.yaml and list your GPU nodes", file=sys.stderr)
            raise SystemExit(2)
        return nodes.Cluster(nodes=())
    try:
        return nodes.load(path, catalog.load(MODELS_YAML))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from e


def _selected(cluster: nodes.Cluster, key: Optional[str]) -> list[nodes.Node]:
    """Nodes to act on: ``key`` alone, else every node not on hold. A hold node is
    never checked, started or stopped, also when named."""
    if not cluster.nodes:
        print("error: nodes.yaml lists no node (a `nodes:` list of hosts)", file=sys.stderr)
        raise SystemExit(2)
    if key:
        try:
            node = cluster.node(key)
        except KeyError as e:
            print(f"error: {e.args[0]}", file=sys.stderr)
            raise SystemExit(2) from e
        if node.hold:
            print(f"error: node {node.id} is on hold (hold: true in nodes.yaml); "
                  "nothing is checked, started or stopped there", file=sys.stderr)
            raise SystemExit(2)
        return [node]
    return [n for n in cluster.nodes if not n.hold]


def _log(line: str) -> None:
    print(line, flush=True)


def print_fit(f: fit.NodeFit) -> None:
    node, cap = f.node, f.capacity
    head = f"■ {node.id} ({node.host})"
    if cap:
        head += (f" — {cap.gpu_class or 'unknown'}, {cap.card_count} x {cap.card_total / GB:.0f} GiB"
                 f" [{cap.source}]")
    print(head)
    if f.rows:
        print(f"  {'INSTANCE':<24} {'CARDS':<6} {'PORT':>5} {'MAX_LEN':>8} {'UTIL':>5} "
              f"{'NEED':>7} {'TAKES':>7}  STATE")
    for r in f.rows:
        util = f"{r.gpu_util:.2f}" if r.gpu_util is not None else "-"
        state = "running" if r.running else ""
        print(f"  {r.instance.name:<24} {','.join(map(str, r.cards)):<6} {r.instance.port:>5} "
              f"{r.max_len or '-':>8} {util:>5} {r.need / GB:>6.1f}G {r.charge / GB:>6.1f}G  {state}")
        for p in r.problems:
            print(f"      ✗ {p}")
        for n in r.notes:
            print(f"      · {n}")
    if cap:
        for c, used in enumerate(f.card_use):
            print(f"  card {c}: {used / GB:.1f} / {cap.card_budget[c] / GB:.1f} GiB")
    for p in f.problems:
        print(f"  ✗ {p}")
    for n in f.notes:
        print(f"  · {n}")
    verdict = "fits" if f.ok else "UNREACHABLE" if f.unreachable else "DOES NOT FIT"
    print(f"  → {verdict}")
    print()


def cmd_check(args) -> int:
    cluster = _load()
    selected = _selected(cluster, args.node)
    if not selected:
        print("no node to check (every node is on hold)")
        return 0
    # the plan is checked before the download; starting (--live) needs the weights
    fits = _check_all(selected, offline=args.offline, weights_required=args.live)
    for f in fits:
        print_fit(f)
    if not args.live:
        return 0 if all(f.ok for f in fits) else 1

    if not _env("NODE_API_KEY"):
        print("error: NODE_API_KEY is empty — ./scripts/gen-env.sh --fill", file=sys.stderr)
        return 2
    target_of = {}
    if args.on:
        if len(selected) != 1:
            print("error: --on needs --node", file=sys.stderr)
            return 2
        try:
            target_of[selected[0].id] = cluster.node(args.on)
        except KeyError as e:
            print(f"error: {e.args[0]}", file=sys.stderr)
            return 2
    rc = 0
    for f in fits:
        if not f.ok and not args.force:
            print(f"■ live check of {f.node.id} skipped: the estimate does not fit (--force runs it anyway)")
            rc = 1
            continue
        target = target_of.get(f.node.id, f.node)
        print(f"■ live check of {f.node.id} on {target.id}")
        result = remote.live_check(f, target, api_key=_env("NODE_API_KEY"), timeout=args.timeout,
                                   requests=not args.no_request, keep=args.keep, log=_log)
        if result.error:
            print(f"  ✗ {result.error}")
        for line in remote.describe_live(result, f):
            print(line)
        print(f"  → {'passed' if result.ok else 'FAILED'}\n")
        if not result.ok:
            rc = 1
    return rc


def _check_all(selected, *, offline: bool, weights_required: bool = True) -> list:
    """Each node's check; a progress line per probed node on stderr."""
    out = []
    for n in selected:
        if not offline:
            print(f"· probing {n.id} ({n.host}) over SSH ...", file=sys.stderr, flush=True)
        out.append(fit.check_node(n, offline=offline, weights_required=weights_required))
    return out


def cmd_render(args) -> int:
    (node,) = _selected(_load(), args.node)
    f = fit.check_node(node, offline=args.offline)
    if not f.ok:
        print_fit(f)
        print("the node does not fit; nothing rendered", file=sys.stderr)
        return 1
    sys.stdout.write(compose.render(f))
    return 0


def cmd_apply(args) -> int:
    cluster = _load()
    selected = _selected(cluster, args.node)
    api_key = _env("NODE_API_KEY")
    if not api_key:
        print("error: NODE_API_KEY is empty — ./scripts/gen-env.sh --fill", file=sys.stderr)
        return 2
    fits = _check_all(selected, offline=False)
    for f in fits:
        print_fit(f)
    # a node with no SSH connection is skipped; it does not hold back the others.
    # One that answers but fails its probe (docker, GPU memory) stays and blocks.
    unreachable = [f for f in fits if f.unreachable]
    fits = [f for f in fits if not f.unreachable]
    for f in unreachable:
        print(f"■ {f.node.id}: no answer over SSH — skipped")
    bad = [f.node.id for f in fits if not f.ok]
    if bad and not args.force:
        print(f"not applied: {', '.join(bad)} do(es) not fit (--force applies anyway)")
        return 1
    # a node never read (capacity None) is not applied even with --force: its rows
    # are unknown, and an empty compose file would take its servers down
    unprobed = [f for f in fits if f.capacity is None]
    fits = [f for f in fits if f.capacity is not None]
    for f in unprobed:
        print(f"■ {f.node.id}: could not be read — skipped")
    if not fits:
        print("not applied: no node answered")
        return 1
    if not args.yes:
        answer = input(f"apply to {', '.join(f.node.id for f in fits)}? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("cancelled")
            return 1
    # 3: applied, but some node failed or was skipped
    rc = 3 if unreachable or unprobed else 0
    for f in fits:
        others = remote.other_vllm_containers(f)
        if others:
            print(f"  · {f.node.id}: other vLLM containers run ({', '.join(others)}); "
                  "stop them if they hold these ports or cards")
        print(f"■ applying {f.node.id}")
        result = remote.apply(f, api_key=api_key, wait=args.wait, log=_log)
        if result.ok:
            print(f"  ✓ {f.node.id}: {len(f.rows)} instance(s) healthy")
        else:
            print(f"  ✗ {f.node.id}: {result.error}")
            rc = 3
    write_endpoints(cluster)
    return rc


def endpoint_values(cluster: nodes.Cluster) -> dict[str, str]:
    """.env values for where each model answers; hold nodes are left out of the routes."""
    vllm, images, hosts = [], [], []
    for node in cluster.nodes:
        if node.address not in hosts:
            hosts.append(node.address)
        if node.hold:
            continue
        for inst in node.instances:
            entry = f"{inst.model.id}={node.url(inst)}"
            (images if inst.model.api == "image" else vllm).append(entry)
    return {"NODE_ENDPOINTS": ",".join(vllm), "NODE_IMAGE_ENDPOINTS": ",".join(images),
            "NODE_HOSTS": ",".join(hosts)}


def write_endpoints(cluster: nodes.Cluster) -> None:
    values = endpoint_values(cluster)
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.is_file() else []
    out, seen = [], set()
    for line in lines:
        key = line.partition("=")[0].strip()
        if key in values and not line.lstrip().startswith("#"):
            out.append(f"{key}={values[key]}")
            seen.add(key)
        else:
            out.append(line)
    out.extend(f"{k}={v}" for k, v in values.items() if k not in seen)
    ENV_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")


def cmd_endpoints(args) -> int:
    cluster = _load(required=False)
    if args.write_env:
        write_endpoints(cluster)
    for key, value in endpoint_values(cluster).items():
        print(f"{key}={value}")
    return 0


def cmd_list(args) -> int:
    """One line per node: id, SSH target, remote_dir, models_root, hold (1 or -),
    model ids, gpu_exporter (1 or -)."""
    del args
    for n in _load().nodes:
        models = ",".join(i.model.id for i in n.instances) or "-"
        print("\t".join((n.id, n.host, n.remote_dir, n.models_root, "1" if n.hold else "-", models,
                         "1" if n.gpu_exporter else "-")))
    return 0


def cmd_catalog(args) -> int:
    """One line per model: id, api, openrouter, timeout, max_inflight,
    presence_penalty, temperature, hf_repo, dir, runner, edits; "-" for empty."""
    del args
    for s in catalog.load(MODELS_YAML).values():
        fields = (
            s.id, s.api, s.openrouter, s.timeout or "", s.max_inflight,
            "" if s.presence_penalty is None else s.presence_penalty,
            "" if s.temperature is None else s.temperature,
            s.hf_repo, s.dir, s.runner, "1" if s.edits else "",
        )
        print("\t".join(str(f) if f != "" else "-" for f in fields))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="kloudllm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="dry-run: do the nodes' models fit?")
    p.add_argument("--node", help="one node (id, host or SSH target)")
    p.add_argument("--offline", action="store_true",
                   help="no SSH: capacity from nodes.yaml's gpu, cards and card_memory")
    p.add_argument("--live", action="store_true", help="start the instances, measure, remove them")
    p.add_argument("--on", help="run the live check on this node instead (needs --node)")
    p.add_argument("--timeout", type=int, default=1800, help="seconds to wait for health (live)")
    p.add_argument("--no-request", action="store_true", help="health and KV only (live)")
    p.add_argument("--keep", action="store_true", help="leave the check containers running (live)")
    p.add_argument("--force", action="store_true", help="live check even when the estimate does not fit")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("render", help="print a node's compose file")
    p.add_argument("--node", required=True)
    p.add_argument("--offline", action="store_true")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("apply", help="bring nodes to nodes.yaml")
    p.add_argument("--node")
    p.add_argument("-y", "--yes", action="store_true", help="no confirmation")
    p.add_argument("--force", action="store_true", help="apply a node that does not fit")
    p.add_argument("--wait", type=int, default=None,
                   help="seconds to wait for health (default: the longest start_period + 120)")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("endpoints", help="where each model answers")
    p.add_argument("--write-env", action="store_true", help="write NODE_* keys into .env")
    p.set_defaults(func=cmd_endpoints)

    sub.add_parser("list", help="nodes.yaml as TSV").set_defaults(func=cmd_list)
    sub.add_parser("catalog", help="models.yaml as TSV").set_defaults(func=cmd_catalog)

    args = parser.parse_args(argv)
    # Gated repositories' config.json
    if _env("HF_TOKEN"):
        os.environ.setdefault("HF_TOKEN", _env("HF_TOKEN"))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
