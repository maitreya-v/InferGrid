"""Run matched, sequential gateway sweeps and compare them against FIFO."""

from argparse import Namespace
from datetime import datetime, timezone

from ..gateway import POLICIES
from ..gateway.server import temporary_gateway
from . import load
from .report import STYLE, number, table
from .workloads import fresh_prefixes


def change(value, reference):
    if value is None or not reference:
        return None
    return 100 * (value / reference - 1)


def comparison_rows(results):
    """Keep failed levels visible but suppress misleading speed comparisons."""
    levels = {}
    for policy, summary in results.items():
        for row in summary:
            levels.setdefault(row["clients"], {}).setdefault(policy, {})[row["kind"]] = row

    rows = []
    for clients, policies in sorted(levels.items()):
        base = policies["fifo"]
        for policy, groups in policies.items():
            total = groups["all"]
            comparable = all(g["all"]["succeeded"] == g["all"]["requests"] for g in (base, groups))
            short = groups.get("short", {}).get("p95_latency_ms")
            rate = total["tokens_per_s"]
            rows.append(dict(
                clients=clients, policy=policy, succeeded=total["succeeded"], requests=total["requests"],
                tokens_per_s=rate, short_p95_ms=short,
                mean_cached_tokens=total.get("mean_cached_tokens"),
                prefill_p95_ms=groups.get("prefill", {}).get("p95_latency_ms"),
                decode_p95_ms=groups.get("decode", {}).get("p95_latency_ms"),
                queue_p95_ms=total["p95_gateway_queue_ms"], queue_max_ms=total["max_gateway_queue_ms"],
                throughput_change_pct=change(rate, base["all"]["tokens_per_s"]) if comparable else None,
                short_change_pct=change(short, base.get("short", {}).get("p95_latency_ms")) if comparable else None,
            ))
    return rows


def display(row):
    def delta(key):
        if row["policy"] == "fifo":
            return "base"
        return "—" if row[key] is None else f"{row[key]:+.1f}%"

    return [str(row["clients"]), row["policy"], f'{row["succeeded"]}/{row["requests"]}',
            number(row["tokens_per_s"]), delta("throughput_change_pct"),
            number(row["short_p95_ms"]), delta("short_change_pct"),
            number(row["prefill_p95_ms"]), number(row["decode_p95_ms"]), number(row["queue_p95_ms"]),
            number(row["queue_max_ms"]), number(row["mean_cached_tokens"])]


def report(args, rows, folder, order):
    headers = ["Clients", "Policy", "OK", "Tok/s", "Δ rate", "Short p95", "Δ short",
               "Prefill p95", "Decode p95", "Queue p95", "Queue max", "Cached"]
    data = [display(r) for r in rows]
    print("\nPolicy comparison against FIFO (latency in ms)")
    print("Cached = mean input tokens reused per successful request")
    for cells in [headers, *data]:
        print(" ".join(f"{v:>{max(8, len(h))}}" for h, v in zip(headers, cells)))
    links = " · ".join(f'<a href="{policy}/report.html">{policy.upper()}</a>' for policy in order)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>InferGrid · Scheduling policies</title><style>{STYLE}</style></head><body><main>
<header><small>INFERGRID &nbsp; / &nbsp; SCHEDULING</small><h1>Scheduling policies</h1>
<p>{args.requests} mixed requests per level · {args.concurrency} active · {args.queue_size} waiting capacity
· {args.aging_ms} ms aging · seed {args.seed} · Ollama slots {args.slots or 'unspecified'} (label)</p></header>
<h2>Latency and throughput relative to FIFO</h2>
<p>Compare successful counts first. A negative change in short-request p95 means faster short replies.
Check throughput and latency for long prompts (prefill) and long outputs (decode) alongside it.</p>
{table(headers, data)}
<p>Cached is the mean number of reused input tokens per successful request. Check for differences
between policies before attributing speedups to scheduling.</p>
<p>Times are in milliseconds. Queue max is the longest wait across successful requests. A dash marks missing samples or
a comparison with failed requests. Each policy ran once. Repeat in reverse order to check for drift.</p>
<h2>Request timelines in execution order</h2><p>{links}</p></main></body></html>"""
    load.write_csv(folder / "comparison.csv", rows)
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    print(f"Comparison saved to {path}")


def run(args, output):
    folder = output / datetime.now(timezone.utc).strftime("policies_%Y%m%d-%H%M%S-%f")
    results = {}
    order = POLICIES[::-1] if args.reverse else POLICIES
    print(f"Mixed workload | {args.requests} requests per level | {args.concurrency} gateway slots | "
          f"Ollama slots (label) {args.slots or 'unknown'}", flush=True)
    # Sample jointly so each policy and client level has its own prompt namespace.
    levels = len(args.clients)
    prefixes = fresh_prefixes(levels * len(order))
    for index, policy in enumerate(order):
        with temporary_gateway(args.concurrency, args.queue_size, policy, args.aging_ms) as port:
            config = Namespace(backend="gateway", workload=args.workload, requests=args.requests,
                               seed=args.seed, clients=args.clients, slots=args.slots, port=port,
                               label_prefixes=prefixes[index * levels:(index + 1) * levels])
            request = load.gateway_source(config)
            if config.policy != policy:
                raise RuntimeError("Unexpected policy reported by temporary gateway")
            results[policy] = load.sweep(config, request, folder / policy)
    rows = comparison_rows(results)
    report(args, rows, folder, order)
    if any(r["succeeded"] != r["requests"] for r in rows):
        raise SystemExit("Some requests failed. Check each policy's requests.csv.")
