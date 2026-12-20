"""Paired, order-balanced load tests against two private local Ollama endpoints."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from infergrid.benchmarks.replay import run
from infergrid.gateway.client import generate_via_gateway
from infergrid.gateway.server import temporary_gateway


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs=2, type=int, default=[11434, 11435])
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--queue-only", action="store_true", help="change only the queue cutoff")
    profile.add_argument("--cpu-only", action="store_true", help="change only the per-worker thread count")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--rate", type=float, default=8)
    parser.add_argument("--burst", type=int, default=16)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--max-queue-ms", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (1 <= args.burst <= 64 and args.burst <= args.requests <= 10000 and .1 <= args.rate <= 1000
            and 1 <= args.threads <= 256 and 1 <= args.slots <= 4 and 1 <= args.max_queue_ms <= 60000):
        parser.error("Invalid benchmark bounds")
    root = Path("results/evaluations") / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(vars(args), indent=2))
    variants = {"baseline": {}, "tuned": dict(worker_slots=args.slots, max_queue_ms=args.max_queue_ms,
                                               cpu_threads=args.threads)}
    if args.cpu_only:
        variants["tuned"] = dict(cpu_threads=args.threads)
    elif args.queue_only:
        variants["tuned"] = dict(max_queue_ms=args.max_queue_ms)
    with (root / "summary.csv").open("w", newline="") as f:
        for n, name in enumerate(("baseline", "tuned", "tuned", "baseline"), 1):
            seed = args.seed + (n-1)//2
            print(f"Trial {n} {name}, seed {seed}", flush=True)
            with temporary_gateway(4, 64, "edf", 750, workers=args.workers, routing="adaptive",
                                   **variants[name]) as port:
                warmed = {generate_via_gateway(port, "Say hello.", 8).worker_port for _ in args.workers}
                if warmed != set(args.workers):
                    raise RuntimeError("Warm-up did not reach both workers")
                params = SimpleNamespace(port=port, requests=args.requests, rate=args.rate,
                                         burst=args.burst, inflight=64, seed=seed)
                stats = run(params, root / f"{n}-{name}")
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    state = json.load(r)
                row = dict(trial=n, variant=name, seed=seed, capacity=state["capacity"],
                           queue_limited=state["limited"], **stats)
                if n == 1:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    print("Comparison saved to", root / "summary.csv")


if __name__ == "__main__":
    main()
