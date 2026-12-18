"""Command-line interface for local inference experiments."""

import argparse
from http.client import HTTPException
from pathlib import Path
from threading import BrokenBarrierError

from .backends.ollama import MODEL, generate
from .benchmarks import experiments, load
from .benchmarks.workloads import PROMPT


def repeat_count(value):
    count = int(value)
    if not 1 <= count <= 50:
        raise argparse.ArgumentTypeError("choose between 1 and 50 repeats")
    return count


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
    benchmark = commands.add_parser("benchmark", help="measure latency and throughput under load")
    benchmark.add_argument("--clients", nargs="+", type=int, default=[1, 2, 4, 8, 10],
                           help="max outstanding requests at each level (default 1 2 4 8 10)")
    benchmark.add_argument("--requests", type=int, default=20, help="requests per level (default 20)")
    benchmark.add_argument("--workload", choices=["mixed", "uniform"], default="mixed")
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--backend", choices=["ollama", "cpu"], default="ollama")
    benchmark.add_argument("--slots", type=int, help="Ollama parallelism label only, or CPU pool size (default 2 on CPU)")
    args = parser.parse_args(argv)
    if args.command != "benchmark":
        return args
    if not 1 <= min(args.clients) <= max(args.clients) <= args.requests:
        benchmark.error("each client count must be positive and no larger than --requests")
    if len(set(args.clients)) != len(args.clients):
        benchmark.error("use distinct client counts")
    args.clients.sort()
    if args.backend == "cpu" and args.slots is None:
        args.slots = 2
    if args.slots is not None and args.slots < 1:
        benchmark.error("--slots must be positive")
    return args


def observe(args):
    print(f"Prompt  {args.prompt}\n{MODEL}  ", end="", flush=True)
    result = generate(args.prompt, args.tokens, lambda text: print(text, end="", flush=True))

    cache = "unknown" if result.cached_tokens is None else result.cached_tokens
    print(f"\n\nInput     {result.prompt_tokens} tokens ({cache} cached)")
    print(f"Output    {result.output_tokens} tokens (finish: {result.stop_reason})")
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
        elif args.command == "benchmark":
            load.run(args, output / "benchmarks")
    except (OSError, HTTPException, RuntimeError, ValueError, BrokenBarrierError) as error:
        raise SystemExit(f"\n{args.command} failed: {error}") from error
