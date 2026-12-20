"""Command-line interface for local inference experiments."""

import argparse
from http.client import HTTPException
from pathlib import Path
from threading import BrokenBarrierError

from .backends import vllm
from .backends.endpoints import endpoint
from .backends.ollama import MODEL, generate
from .benchmarks import experiments, load
from .benchmarks.workloads import PROMPT
from .gateway.pools import parse_pool
from .gateway import DEFAULT_AGING_MS, DEFAULT_PORT, DEFAULT_WORKERS, POLICIES, ROUTING_POLICIES


def repeat_count(value):
    count = int(value)
    if not 1 <= count <= 50:
        raise argparse.ArgumentTypeError("choose between 1 and 50 repeats")
    return count


def gateway_port(value):
    port = int(value)
    if not 1 <= port <= 65535 or port == 11434:
        raise argparse.ArgumentTypeError("choose a port from 1 to 65535 other than Ollama's 11434")
    return port


def thread_counts(value):
    if "=" not in value:
        return int(value)
    result = {}
    for part in value.split(","):
        name, _, count = part.partition("=")
        worker = endpoint(name)
        if worker in result:
            raise ValueError("Duplicate worker")
        result[worker] = int(count)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m infergrid", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    observe = commands.add_parser("observe", help="stream one answer and show timing")
    observe.add_argument("prompt", nargs="?", default=PROMPT)
    observe.add_argument("--tokens", type=int, default=48, help="maximum output tokens")

    experiment = commands.add_parser("experiment", help="compare prompt lengths, model loading or request pairs")
    experiment.add_argument("suite", choices=experiments.SUITES, nargs="?", default="lengths",
                            help="starts unloads Qwen before each trial")
    experiment.add_argument("--repeats", type=repeat_count, default=5)

    commands.add_parser("cpu-reference", help="reproduce CPU examples on the original Mac")
    server = commands.add_parser("serve", help="run the inference gateway")
    server.add_argument("--bind", default="127.0.0.1", choices=("127.0.0.1", "0.0.0.0"))
    server.add_argument("--port", type=gateway_port, default=DEFAULT_PORT)
    server.add_argument("--discover", type=endpoint, metavar="DNS:PORT",
                        help="poll a headless Service for ready IPv4 workers")
    server.add_argument("--health-interval", type=int, default=5, help="seconds between probes (0 disables)")
    server.add_argument("--prefill-worker", type=endpoint, help="dedicated vLLM NIXL producer host:port")
    server.add_argument("--worker-slots", type=int, help="maximum active calls per ready replica")
    server.add_argument("--max-queue-ms", type=int, help="shed waiting requests with HTTP 429 after this limit")
    server.add_argument("--cpu-threads", type=thread_counts, metavar="N|WORKER=N,...",
                        help="Ollama generation threads per worker")
    server.add_argument("--tenant-rps", type=int, default=0, help="requests per tenant per second (0 disables)")
    server.add_argument("--pool", type=parse_pool, action="append", default=[], metavar="MODEL=WORKER,WORKER",
                        help="additional model with dedicated workers (repeatable)")
    server.add_argument("--routing", choices=ROUTING_POLICIES, default="round-robin")

    replay = commands.add_parser("replay", help="send a seeded open-loop burst workload")
    replay.add_argument("--port", type=gateway_port, default=DEFAULT_PORT)
    replay.add_argument("--rate", type=float, default=4, help="average offered requests per second")
    replay.add_argument("--burst", type=int, default=4, help="simultaneous arrivals per burst")
    replay.add_argument("--requests", type=int, default=40)
    replay.add_argument("--inflight", type=int, default=48, help="client limit, beyond which arrivals are dropped")
    replay.add_argument("--seed", type=int, default=42)
    benchmark = commands.add_parser("benchmark", help="measure latency and throughput under load")
    benchmark.add_argument("--backend", choices=["ollama", "vllm", "gateway", "cpu"], default="ollama")
    benchmark.add_argument("--dynamic-workers", action="store_true",
                           help="allow gateway membership changes while measuring autoscaling")
    compare = commands.add_parser("compare", help="compare queue policies or, with --workers, routing strategies")
    compare.add_argument("--reverse", action="store_true", help="reverse the policy order")
    compare.add_argument("--routes", nargs="+", choices=ROUTING_POLICIES,
                         help="compare selected routers with --workers, using the first as baseline")
    compare.set_defaults(backend="gateway")

    for cmd in (observe, benchmark):
        cmd.add_argument("--port", type=gateway_port, help="gateway port (default 8080)")
        cmd.add_argument("--endpoint", type=endpoint, help="direct vLLM host:port or port (default 8000)")
    observe.add_argument("--backend", choices=["ollama", "vllm", "gateway"], default="ollama")
    for cmd in (observe, benchmark, server, compare):
        cmd.add_argument("--model", type=vllm.model_name, help="served model name for the gateway or vLLM")
    for cmd in (server, compare):
        cmd.add_argument("--engine", choices=["ollama", "vllm"], default="ollama")
        cmd.add_argument("--workers", type=endpoint, nargs="+", metavar="HOST:PORT",
                         help="distinct worker host:port addresses or local ports")
        cmd.add_argument("--predictive", action="store_true", help="reject predicted completion deadline misses")
        cmd.add_argument("--policy", choices=POLICIES, help="fixed scheduling policy for serving or routing (default FIFO)")
        cmd.add_argument("--concurrency", type=int, default=4, help="active generation limit (default 4)")
        cmd.add_argument("--queue-size", type=int, default=64, help="waiting capacity (default 64)")
        cmd.add_argument("--aging-ms", type=int, help="time to maximum priority for sjf-aging (default 750)")
    for cmd in (benchmark, compare):
        cmd.add_argument("--workload", choices=["mixed", "uniform", "shared"], default="mixed")
        cmd.add_argument("--clients", nargs="+", type=int, default=[1, 2, 4, 8, 10],
                         help="max outstanding requests at each level (default 1 2 4 8 10)")
        cmd.add_argument("--requests", type=int, default=20 if cmd is benchmark else 100,
                         help="requests per level (default %(default)s)")
        cmd.add_argument("--slo-ms", nargs=3, type=int, metavar=("SHORT", "PREFILL", "DECODE"),
                         help="completion latency targets in ms (uniform uses SHORT)")
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--slots", type=int, help="Ollama parallelism label only, or CPU pool size")

    args = parser.parse_args(argv)
    if args.command == "replay":
        if not (1 <= args.requests <= 100000 and 1 <= args.burst <= args.requests
                and .1 <= args.rate <= 10000 and 1 <= args.inflight <= 256):
            replay.error("Use 1–100000 requests, burst up to requests, rate 0.1–10000 and inflight 1–256")
        return args
    if hasattr(args, "model"):
        engine = getattr(args, "engine", None) or getattr(args, "backend", None)
        if engine != "vllm" and ((args.model and args.command != "serve") or getattr(args, "endpoint", None)):
            parser.error("--model and --endpoint are for vLLM")
        args.model = (args.model or vllm.MODEL) if engine == "vllm" else (args.model or MODEL)
        if hasattr(args, "endpoint") and engine == "vllm":
            args.endpoint = args.endpoint or 8000
    if args.command == "compare" and args.routes is not None:
        if not args.workers or len(set(args.routes)) != len(args.routes) or len(args.routes) < 2:
            compare.error("--routes requires --workers and at least two distinct routing strategies")
    if args.command in ("serve", "compare"):
        cmd = server if args.command == "serve" else compare
        if cmd is server:
            if not 0 <= args.health_interval <= 3600:
                cmd.error("--health-interval must be 0 to 3600 seconds")
            if args.discover is not None:
                if args.workers or not args.health_interval or not isinstance(args.discover, str):
                    cmd.error("--discover needs DNS:PORT, enabled probes and no --workers")
                args.workers = [args.discover]
        if args.workers is not None:
            if len(args.workers) != len(set(args.workers)):
                cmd.error("provide distinct worker ports from 1 through 65535")
            if cmd is compare and len(args.workers) < 2:
                cmd.error("routing comparisons require at least two workers")
            if cmd is server and args.port in args.workers:
                cmd.error("the gateway cannot route to its own port")
        elif cmd is server:
            args.workers = (8000,) if args.engine == "vllm" else DEFAULT_WORKERS
            if args.port in args.workers:
                cmd.error("the gateway cannot route to itself")
        elif args.policy is not None:
            cmd.error("compare --policy requires --workers to hold scheduling fixed")
        args.policy = args.policy or "fifo"
        if args.concurrency < 1 or args.queue_size < 0:
            cmd.error("use positive --concurrency and nonnegative --queue-size")
        if args.aging_ms is not None:
            if args.workers and args.policy != "sjf-aging":
                cmd.error("--aging-ms requires --policy sjf-aging")
            if args.aging_ms <= 0:
                cmd.error("--aging-ms must be positive")
        else:
            args.aging_ms = DEFAULT_AGING_MS
    if args.command in ("observe", "benchmark"):
        if args.backend == "gateway":
            args.port = args.port or DEFAULT_PORT
        elif args.port is not None:
            parser.error("--port requires --backend gateway")
        else:
            del args.port
    if args.command not in ("benchmark", "compare"):
        return args
    cmd = compare if args.command == "compare" else benchmark
    if args.command == "benchmark":
        if args.dynamic_workers and args.backend != "gateway":
            benchmark.error("--dynamic-workers requires --backend gateway")
    if not 1 <= min(args.clients) <= max(args.clients) <= args.requests:
        cmd.error("each client count must be positive and no larger than --requests")
    if len(set(args.clients)) != len(args.clients):
        cmd.error("use distinct client counts")
    args.clients.sort()
    if args.slo_ms and not all(1 <= n <= 600_000 for n in args.slo_ms):
        cmd.error("completion budgets must be 1 to 600000 ms")
    if cmd is compare and (args.predictive or args.policy == "edf") and not args.slo_ms:
        cmd.error("supply three completion targets with --slo-ms")
    if args.backend == "cpu" and args.slots is None:
        args.slots = 2
    if args.slots is not None and args.slots < 1:
        cmd.error("--slots must be positive")
    return args


def observe(args):
    label = "Gateway" if args.backend == "gateway" else args.model
    print(f"Prompt  {args.prompt}\n{label}  ", end="", flush=True)

    def output(text):
        print(text, end="", flush=True)

    if args.backend == "gateway":
        from .gateway.client import generate_via_gateway
        reply = generate_via_gateway(args.port, args.prompt, args.tokens, output)
        result = reply.observation
        print(f"\n\n{reply.settings.model} · {reply.settings.routing} · worker {reply.worker_port}"
              f" · queue {reply.wait_ms:.1f} ms", end="")
    elif args.backend == "vllm":
        result = vllm.generate(args.prompt, args.tokens, output, worker=args.endpoint, model=args.model)
    else:
        result = generate(args.prompt, args.tokens, output)

    cache = "unknown" if result.cached_tokens is None else result.cached_tokens
    print(f"\n\nInput     {result.prompt_tokens} tokens ({cache} cached)")
    print(f"Output    {result.output_tokens} tokens (finish: {result.stop_reason})")
    if result.load_ms is not None:
        print(f"\nServer    Load {result.load_ms:.1f} ms  |  Prefill {result.prefill_ms:.1f} ms"
              f"  |  Decode {result.decode_ms:.1f} ms")
    print(f"Client    First text {result.ttft_ms:.1f} ms  |  Finished {result.latency_ms:.1f} ms")
    if result.tokens_per_second is not None:
        print(f"Speed     {result.tokens_per_second:.1f} output tokens/s during generation")


def main(argv=None):
    args = parse_args(argv)
    output = Path.cwd() / "results"
    try:
        if args.command == "observe":
            observe(args)
        elif args.command == "experiment":
            experiments.run(args.suite, args.repeats, output / "experiments")
        elif args.command == "cpu-reference":
            from .benchmarks import cpu_reference
            cpu_reference.run(output / "experiments")
        elif args.command == "serve":
            from .gateway.server import serve
            serve(args.port, args.concurrency, args.queue_size, args.policy, args.aging_ms,
                  workers=args.workers, routing=args.routing, bind=args.bind, engine=args.engine, model=args.model,
                  worker_slots=args.worker_slots, max_queue_ms=args.max_queue_ms, cpu_threads=args.cpu_threads,
                  pools=args.pool, tenant_rps=args.tenant_rps, prefill_worker=args.prefill_worker,
                  predictive=args.predictive, discover=args.discover, health_interval=args.health_interval)
        elif args.command == "compare":
            from .benchmarks.compare import run
            run(args, output / "comparisons")
        elif args.command == "replay":
            from .benchmarks.replay import run
            run(args, output / "replays")
        elif args.command == "benchmark":
            load.run(args, output / "benchmarks")
    except (OSError, HTTPException, RuntimeError, ValueError, BrokenBarrierError) as error:
        raise SystemExit(f"\n{args.command} failed: {error}") from error
