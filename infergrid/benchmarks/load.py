"""Schedule requests and capture client-side timings on a shared clock."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
from functools import partial
from http.client import HTTPException
import json
from threading import Barrier
from time import perf_counter_ns

from ..backends.ollama import MODEL, generate
from ..gateway.client import generate_via_gateway
from ..metrics import Measurement, baseline, summarize
from .report import render
from .workloads import workload


def ollama_request(job, *, gateway_port=None):
    """Timestamp the first nonempty chunk on the same clock as dispatch and finish."""
    first_ns = None

    def on_text(_):
        nonlocal first_ns
        if first_ns is None:
            first_ns = perf_counter_ns()

    wait_ms = None
    if gateway_port:
        result, wait_ms, _, _ = generate_via_gateway(gateway_port, job.prompt, job.limit, on_text)
    else:
        result = generate(job.prompt, job.limit, on_text)
    if first_ns is None:
        raise RuntimeError("No streamed text received")
    return Measurement(first_ns, result.prompt_tokens, result.cached_tokens,
                       result.output_tokens, result.prefill_ms, result.stop_reason,
                       gateway_queue_ms=wait_ms)


def run_level(request, jobs, clients):
    """Release the first wave together. Refill each client as soon as it is free."""
    if not 1 <= clients <= len(jobs):
        raise ValueError("Need at least one request per client")
    gate = Barrier(clients)

    def measure(index_job):
        index, job = index_job
        if index < clients:
            gate.wait(timeout=15)
        start = perf_counter_ns()
        try:
            result = request(job)
            error = ""
        except (OSError, HTTPException, RuntimeError, ValueError) as exc:
            result = None
            error = f"{type(exc).__name__}: {exc}"
        return job, start, perf_counter_ns(), result, error

    with ThreadPoolExecutor(max_workers=clients) as pool:
        calls = list(pool.map(measure, enumerate(jobs)))
    origin = min(start for _, start, _, _, _ in calls)
    rows = []
    for job, start, end, result, error in calls:
        rows.append(dict(
            clients=clients, request=job.number, kind=job.kind, label=job.label,
            limit=job.limit, success=result is not None, error=error,
            start_ms=(start - origin) / 1e6, end_ms=(end - origin) / 1e6,
            latency_ms=(end - start) / 1e6,
            first_ms=(result.first_ns - origin) / 1e6 if result else None,
            ttft_ms=(result.first_ns - start) / 1e6 if result else None,
            prompt_tokens=result.prompt_tokens if result else None,
            cached_tokens=result.cached_tokens if result else None,
            output_tokens=result.output_tokens if result else None,
            prefill_ms=result.prefill_ms if result else None,
            stop_reason=result.stop_reason if result else None,
            slot_wait_ms=result.slot_wait_ms if result else None,
            gateway_queue_ms=result.gateway_queue_ms if result else None,
        ))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def show(groups, gateway, mixed):
    stats = groups[0]

    def value(key):
        n = stats[key]
        return f"{n:8.1f}" if n is not None else "       -"

    ok = f"{stats['succeeded']}/{stats['requests']}"
    fields = ["p50_latency_ms", "p95_latency_ms", "p99_latency_ms",
              "p50_ttft_ms", "p95_ttft_ms", "requests_per_s", "tokens_per_s"]
    if gateway:
        fields.append("p95_gateway_queue_ms")
    line = f"{stats['clients']:7d} {ok:>9} " + " ".join(map(value, fields))
    if mixed:
        p95 = next((g["p95_latency_ms"] for g in groups if g["kind"] == "short"), None)
        line += f" {p95:9.1f}" if p95 is not None else "         -"
    print(line, flush=True)


def execute(args, request, directory):
    directory.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "model": MODEL, "started_utc": datetime.now(timezone.utc).isoformat()}
    config.pop("command", None)
    (directory / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    records, summary, reference = [], [], {}
    print("Latency and time to first text (TTFT) in ms")
    columns = "Clients        OK      p50      p95      p99 TTFT p50 TTFT p95    req/s    tok/s"
    if args.backend == "gateway":
        columns += "    Q p95"
    if args.workload == "mixed":
        columns += " Short p95"
    print(columns)
    for level, clients in enumerate(args.clients):
        jobs = workload(args.requests, args.workload, args.seed, level)
        rows = run_level(request, jobs, clients)
        if clients == 1:
            reference = baseline(rows)
        stats = summarize(rows, reference)
        records.extend(rows)
        summary.extend(stats)
        show(stats, args.backend == "gateway", args.workload == "mixed")
        errors = [r["error"] for r in rows if not r["success"]]
        if errors:
            print(f"  {len(errors)} failed. First error: {errors[0]}")
        # Persist each completed level even if a later one is interrupted.
        write_csv(directory / "requests.csv", records)
        write_csv(directory / "summary.csv", summary)

    report = directory / "report.html"
    report.write_text(render(config, records, summary), encoding="utf-8")
    if args.requests < 100:
        print("Small samples: treat tail percentiles as exploratory. Try --requests 100 or more.")
    print(f"Report saved to {report}")
    return all(r["success"] for r in records)


def run(args, output):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    directory = output / f"{args.backend}_{stamp}"
    print(f"{MODEL} | {args.backend} | {args.workload} | {args.requests} requests per level", flush=True)
    if args.backend == "cpu":
        from ..backends.cpu import cpu_pool
        source = cpu_pool(min(args.slots, max(args.clients)))
    else:
        print(f"Ollama server slots (user label): {args.slots or 'unknown'}. Server settings unchanged.")
        # Exclude one warm-up from each sweep. Record the gateway's actual settings.
        if args.backend == "gateway":
            _, _, args.gateway_concurrency, args.gateway_queue_size = generate_via_gateway(
                args.port, "Say hello.", 4)
            print(f"FIFO gateway on port {args.port} | {args.gateway_concurrency} active | "
                  f"{args.gateway_queue_size} waiting | Q p95 measures gateway wait in ms")
            source = nullcontext(partial(ollama_request, gateway_port=args.port))
        else:
            generate("Say hello.", 4)
            source = nullcontext(ollama_request)
    with source as request:
        if not execute(args, request, directory):
            raise SystemExit("Some requests failed. See requests.csv for details.")
