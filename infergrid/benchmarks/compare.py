"""Compare one scheduling or routing choice at a time under matched load."""

from argparse import Namespace
from datetime import datetime, timezone

from ..gateway import DEFAULT_POLICIES, DEFAULT_ROUTES
from ..gateway.server import temporary_gateway
from . import load
from .report import STYLE, number, table, worker_table
from .workloads import fresh_prefixes


def change(value, reference):
    if value is None or not reference:
        return None
    return 100 * (value / reference - 1)


def comparison_rows(results, *, baseline="fifo", scheduler=None):
    """Keep failed levels visible but suppress misleading speed comparisons."""
    levels = {}
    for policy, summary in results.items():
        for row in summary:
            levels.setdefault(row["clients"], {}).setdefault(policy, {})[row["kind"]] = row

    rows = []
    for clients, policies in sorted(levels.items()):
        base = policies[baseline]
        for policy, groups in policies.items():
            total = groups["all"]
            comparable = all(g["all"]["succeeded"] == g["all"]["requests"] for g in (base, groups))
            short = groups.get("short", {}).get("p95_latency_ms")
            rate = total["tokens_per_s"]
            rows.append(dict(
                clients=clients, policy=scheduler or policy, succeeded=total["succeeded"], requests=total["requests"],
                tokens_per_s=rate, short_p95_ms=short,
                goodput=total.get("goodput"), slo_pct=total.get("slo_pct"), rejected=total.get("rejected", 0),
                predicted_prefix_tokens=total.get("mean_predicted_prefix_tokens"),
                ttft_p95_ms=total.get("p95_ttft_ms"),
                mean_cached_tokens=total.get("mean_cached_tokens"),
                prefill_p95_ms=groups.get("prefill", {}).get("p95_latency_ms"),
                decode_p95_ms=groups.get("decode", {}).get("p95_latency_ms"),
                queue_p95_ms=total["p95_gateway_queue_ms"], queue_max_ms=total["max_gateway_queue_ms"],
                throughput_change_pct=change(rate, base["all"]["tokens_per_s"]) if comparable else None,
                short_change_pct=change(short, base.get("short", {}).get("p95_latency_ms")) if comparable else None,
            ))
            if scheduler is not None:
                rows[-1]["routing"] = policy
    return rows


def display(row, baseline):
    variant = row.get("routing", row["policy"])

    def delta(key):
        if variant == baseline:
            return "base"
        return "—" if row[key] is None else f"{row[key]:+.1f}%"

    return [str(row["clients"]), variant, f'{row["succeeded"]}/{row["requests"]}',
            number(row["tokens_per_s"]), delta("throughput_change_pct"),
            number(row["short_p95_ms"]), delta("short_change_pct"),
            number(row["prefill_p95_ms"]), number(row["decode_p95_ms"]), number(row["queue_p95_ms"]),
            number(row["queue_max_ms"]), number(row["mean_cached_tokens"]),
            number(row["predicted_prefix_tokens"]), number(row["ttft_p95_ms"]),
            number(row["goodput"]), number(row["slo_pct"]), str(row["rejected"])]


def report(args, rows, folder, order, distribution, baseline):
    routing = bool(args.workers)
    title = "Worker routing" if routing else "Scheduling policies"
    context = (f"{args.policy.upper()} scheduler · workers {', '.join(map(str, args.workers))} · "
               if routing else "")
    if args.slo_ms:
        context += f"Completion budgets {args.slo_ms} ms · predictive {args.predictive} · "
    if "sjf-aging" in order or args.policy == "sjf-aging":
        context += f"{args.aging_ms} ms aging · "
    headers = ["Clients", "Routing" if routing else "Policy", "OK", "Tok/s", "Δ rate", "Short p95", "Δ short",
               "Prefill p95", "Decode p95", "Queue p95", "Queue max", "Cached", "Predicted", "TTFT p95", "Good/s", "SLO %", "Rejected"]
    data = [display(r, baseline) for r in rows]
    widths = [max(8, len(h)) for h in headers]
    widths[1] = max(map(len, order))
    print(f"\n{title} against {baseline.upper()} (latency in ms)")
    print("Cached = mean input tokens reused per successful request")
    for cells in [headers, *data]:
        print(" ".join(f"{v:>{w}}" for w, v in zip(widths, cells)))
    links = " · ".join(f'<a href="{policy}/report.html">{policy.upper()}</a>' for policy in order)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>InferGrid · {title}</title><style>{STYLE}</style></head><body><main>
<header><small>INFERGRID &nbsp; / &nbsp; COMPARISON</small><h1>{title}</h1>
<p>{args.requests} {args.workload} requests per level · {args.concurrency} active · {args.queue_size} waiting capacity
· {context}seed {args.seed} · {args.engine} slots {args.slots or 'unspecified'} (label)</p></header>
<h2>Latency and throughput relative to {baseline.upper()}</h2>
<p>Compare successful counts first. A negative change in short-request p95 means faster short replies.
Check throughput and latency for long prompts (prefill) and long outputs (decode) alongside it.</p>
{table(headers, data)}
<p>Cached is the mean number of reused input tokens per successful request. Predicted estimates prefix reuse from prompt history. Check for differences
between runs before attributing speedups to a policy.</p>
<p>Times are in milliseconds. Queue max is the longest wait across successful requests. A dash marks missing samples or
a comparison with failed requests. Each policy ran once. Repeat in reverse order to check for drift.</p>
{worker_table(distribution) if routing else ""}
<h2>Request timelines in execution order</h2><p>{links}</p></main></body></html>"""
    if routing:
        load.write_csv(folder / "workers.csv", distribution)
    load.write_csv(folder / "comparison.csv", rows)
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    print(f"Comparison saved to {path}")


def run(args, output):
    variants = (args.routes or DEFAULT_ROUTES) if args.workers else DEFAULT_POLICIES
    if args.slo_ms and not args.workers:
        variants = ("fifo", "edf")
    experiment = "routing" if args.workers else "policies"
    folder = output / datetime.now(timezone.utc).strftime(f"{experiment}_%Y%m%d-%H%M%S-%f")
    results = {}
    distribution = []
    order = variants[::-1] if args.reverse else variants
    print(f"{args.workload.title()} workload | {args.requests} requests per level | {args.concurrency} gateway slots | "
          f"{args.engine} slots (label) {args.slots or 'unknown'}", flush=True)
    # Sample jointly so each policy and client level has its own prompt namespace.
    levels = len(args.clients)
    prefixes = fresh_prefixes(levels * len(order))
    for index, variant in enumerate(order):
        policy = args.policy if args.workers else variant
        options = dict(workers=args.workers, routing=variant) if args.workers else {}
        if args.predictive:
            options["predictive"] = True
        if args.engine == "vllm":
            options.update(engine=args.engine, model=args.model)
            options.setdefault("workers", (8000,))
        with temporary_gateway(args.concurrency, args.queue_size, policy, args.aging_ms, **options) as port:
            config = Namespace(backend="gateway", workload=args.workload, requests=args.requests,
                               seed=args.seed, slo_ms=args.slo_ms, clients=args.clients, slots=args.slots, port=port,
                               label_prefixes=prefixes[index * levels:(index + 1) * levels])
            request = load.gateway_source(config)
            if config.policy != policy:
                raise RuntimeError("Unexpected policy reported by temporary gateway")
            if args.workers and (config.routing != variant or tuple(args.workers) != config.workers):
                raise RuntimeError("Unexpected worker routing reported by temporary gateway")
            results[variant], workers = load.sweep(config, request, folder / variant)
            if args.workers:
                distribution.extend(dict(row, routing=variant) for row in workers)
    rows = comparison_rows(results, baseline=variants[0], scheduler=args.policy if args.workers else None)
    report(args, rows, folder, order, distribution, variants[0])
    if any(r["succeeded"] != r["requests"] for r in rows):
        raise SystemExit("Some requests failed. Check each policy's requests.csv.")
