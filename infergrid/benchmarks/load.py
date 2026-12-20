"""Schedule requests and capture client-side timings on a shared clock."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from http.client import HTTPException
import json
from threading import Barrier
from time import perf_counter_ns

from ..backends import vllm
from ..backends.endpoints import endpoint
from ..backends.ollama import MODEL, generate
from ..gateway.client import generate_via_gateway
from ..metrics import Measurement, baseline, summarize, worker_stats
from .report import render
from .workloads import fresh_prefixes, workload


def ollama_request(job, *, gateway_port=None, settings=None, direct=None, dynamic=False):
    """Timestamp the first nonempty chunk on the same clock as dispatch and finish."""
    first_ns = None

    def on_text(_):
        nonlocal first_ns
        if first_ns is None:
            first_ns = perf_counter_ns()

    reply = None
    if gateway_port:
        reply = generate_via_gateway(gateway_port, job.prompt, job.limit, on_text, budget_ms=job.budget_ms)
        actual = replace(reply.settings, workers=settings.workers) if dynamic and settings else reply.settings
        if settings is not None and actual != settings:
            raise RuntimeError("Gateway settings changed during the benchmark")
        result = reply.observation
    else:
        result = (direct or generate)(job.prompt, job.limit, on_text)
    if first_ns is None:
        raise RuntimeError("No streamed text received")
    return Measurement(first_ns, result.prompt_tokens, result.cached_tokens,
                       result.output_tokens, result.prefill_ms, result.stop_reason,
                       gateway_queue_ms=reply.wait_ms if reply else None,
                       estimated_cost_ms=reply.estimated_cost_ms if reply else None,
                       worker_port=reply.worker_port if reply else None,
                       worker_active_before=reply.worker_active_before if reply else None,
                       worker_work_ms_before=reply.worker_work_ms_before if reply else None,
                       worker_static_ms_before=reply.worker_static_ms_before if reply else None,
                       decode_ms=result.decode_ms, predicted_prefix_tokens=reply.prefix_tokens if reply else None,
                       worker_pool=reply.settings.workers if reply else ())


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
            budget_ms=job.budget_ms,
            met_slo=(result is not None and end - start <= job.budget_ms * 1e6) if job.budget_ms else None,
            rejected=error.startswith("RuntimeError: Gateway HTTP 429:"),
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
            estimated_cost_ms=result.estimated_cost_ms if result else None,
            worker_port=result.worker_port if result else None,
            worker_pool=",".join(map(str, result.worker_pool)) if result and result.worker_pool else None,
            worker_active_before=result.worker_active_before if result else None,
            worker_work_ms_before=result.worker_work_ms_before if result else None,
            worker_static_ms_before=result.worker_static_ms_before if result else None,
            decode_ms=result.decode_ms if result else None,
            predicted_prefix_tokens=result.predicted_prefix_tokens if result else None,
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


def sweep(args, request, directory):
    directory.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "model": getattr(args, "model", MODEL), "started_utc": datetime.now(timezone.utc).isoformat()}
    config.pop("command", None)
    if "label_prefixes" not in config:
        config["label_prefixes"] = fresh_prefixes(len(args.clients))
    (directory / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    records, summary, reference = [], [], {}
    distribution = []
    print("Latency and time to first text (TTFT) in ms")
    columns = "Clients        OK      p50      p95      p99 TTFT p50 TTFT p95    req/s    tok/s"
    if args.backend == "gateway":
        columns += "    Q p95"
    if args.workload == "mixed":
        columns += " Short p95"
    print(columns)
    for level, clients in enumerate(args.clients):
        jobs = workload(args.requests, args.workload, args.seed, level,
                        prefixes=config["label_prefixes"])
        if config.get("slo_ms"):
            budgets = dict(zip(("short", "prefill", "decode"), args.slo_ms))
            jobs = [replace(job, budget_ms=budgets.get(job.kind, args.slo_ms[0])) for job in jobs]
        rows = run_level(request, jobs, clients)
        if clients == 1:
            reference = baseline(rows)
        stats = summarize(rows, reference)
        records.extend(rows)
        summary.extend(stats)
        show(stats, args.backend == "gateway", args.workload == "mixed")
        if config.get("slo_ms"):
            total = stats[0]
            print(f"  SLO {total['met_slo']}/{total['requests']} · goodput {total['goodput']:.2f} req/s"
                  f" · rejected {total['rejected']}")
        errors = [r["error"] for r in rows if not r["success"]]
        if errors:
            print(f"  {len(errors)} failed. First error: {errors[0]}")
        # Persist each completed level even if a later one is interrupted.
        write_csv(directory / "requests.csv", records)
        write_csv(directory / "summary.csv", summary)
        if config.get("workers"):
            workers = list(config["workers"])
            if config.get("dynamic_workers"):
                for row in rows:
                    if row["worker_pool"]:
                        for worker in map(endpoint, row["worker_pool"].split(",")):
                            if worker not in workers:
                                workers.append(worker)
            distribution.extend(worker_stats(rows, workers))
            write_csv(directory / "workers.csv", distribution)

    report = directory / "report.html"
    report.write_text(render(config, records, summary, distribution), encoding="utf-8")
    if args.requests < 100:
        print("Small samples: treat tail percentiles as exploratory. Try --requests 100 or more.")
    print(f"Report saved to {report}")
    return summary, distribution


def execute(args, request, directory):
    stats, _ = sweep(args, request, directory)
    return all(row["succeeded"] == row["requests"] for row in stats)


def gateway_source(args):
    """Capture server settings from the unmeasured warm-up, then enforce them."""
    first = generate_via_gateway(args.port, "Say hello.", 4)
    settings = first.settings
    warmed = {first.worker_port}
    dynamic = getattr(args, "dynamic_workers", False)
    remaining = () if dynamic else settings.workers[1:]
    for _ in remaining:
        reply = generate_via_gateway(args.port, "Say hello.", 4)
        if reply.settings != settings:
            raise RuntimeError("Gateway settings changed during warm-up")
        warmed.add(reply.worker_port)
    if not dynamic and warmed != set(settings.workers):
        # A calibrated router can favor one fast idle worker. Give the other
        # workers a chance to receive warm-up traffic before starting the clock.
        count = min(len(settings.workers), settings.concurrency, 32)
        with ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(generate_via_gateway, args.port, "Say hello.", 4) for _ in range(count)]
            for job in jobs:
                reply = job.result()
                if reply.settings != settings:
                    raise RuntimeError("Gateway settings changed during warm-up")
                warmed.add(reply.worker_port)
        if warmed != set(settings.workers):
            raise RuntimeError("Warm-up missed a worker. Check routing and concurrent traffic.")
    args.engine, args.model = settings.engine, settings.model
    args.workers = settings.workers
    args.routing = settings.routing
    args.gateway_concurrency = settings.concurrency
    args.gateway_queue_size = settings.queue_size
    args.predictive = settings.predictive
    args.policy = settings.policy
    args.aging_ms = settings.aging_ms
    aging = f" ({settings.aging_ms} ms)" if settings.aging_ms else ""
    print(f"{settings.policy.upper()}{aging} gateway on port {args.port} | "
          f"{settings.concurrency} active | {settings.queue_size} waiting | Q p95 in ms")
    if len(settings.workers) > 1:
        print(f"Routing {settings.routing} | workers {list(settings.workers)}")
    return partial(ollama_request, gateway_port=args.port, settings=settings, dynamic=dynamic)


def run(args, output):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    directory = output / f"{args.backend}_{stamp}"
    print(f"{args.backend} | {args.workload} | {args.requests} requests per level", flush=True)
    if args.backend == "cpu":
        from ..backends.cpu import cpu_pool
        source = cpu_pool(min(args.slots, max(args.clients)))
    else:
        print(f"Server slots (user label): {args.slots or 'unknown'}. Server settings unchanged.")
        # Exclude one warm-up from each sweep. Record the gateway's actual settings.
        if args.backend == "gateway":
            source = nullcontext(gateway_source(args))
        elif args.backend == "vllm":
            direct = partial(vllm.generate, worker=args.endpoint, model=args.model)
            direct("Say hello.", 4)
            source = nullcontext(partial(ollama_request, direct=direct))
        else:
            generate("Say hello.", 4)
            source = nullcontext(ollama_request)
    print(f"Model {args.model}")
    with source as request:
        if not execute(args, request, directory):
            raise SystemExit("Some requests failed. See requests.csv for details.")
