"""Measure how length, model loading and concurrent requests affect Qwen."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from statistics import median
from threading import Barrier, BrokenBarrierError
from time import perf_counter_ns

from observe import MODEL, generate, unload


# Each request has a different three-digit label near the start of the prompt.
# This limits reuse of the long passage from a previous request.
def prompt_for(label, long_input=False):
    passage = ("A small red boat crossed the lake. " * 48 + "\n") if long_input else ""
    return (f"Run {label:03}.\n{passage}"
            "List the numbers from 1 to 100, separated by commas. Begin with 1.")


CASES = [("short", 16), ("long", 16), ("short", 64), ("long", 64)]


def length_cases(repeats):
    # Rotate the order so one case does not always go first.
    for trial in range(1, repeats + 1):
        shift = (trial - 1) % len(CASES)
        for i, (size, limit) in enumerate(CASES[shift:] + CASES[:shift]):
            label = 100 + (trial - 1) * len(CASES) + i
            yield trial, size, limit, label


def measure_lengths(repeats):
    generate("Say hello.", 4)  # Discard warm-up. Record model load separately.
    for trial, size, limit, label in length_cases(repeats):
        prompt = prompt_for(label, size == "long")
        result = generate(prompt, limit)
        yield dict(model=MODEL, trial=trial, size=size, limit=limit,
                   label=label, **asdict(result))


def save_rows(rows, name):
    directory = Path(__file__).parent / "results"
    directory.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = directory / f"ollama_{name}_{stamp}.csv"
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Raw measurements saved to {path}")


def summarize(rows):
    print("Medians per request, times in milliseconds")
    print("Input   Cap    In   Out   Prefill    First   Decode    Total")
    for size, limit in CASES:
        group = [r for r in rows if (r["size"], r["limit"]) == (size, limit)]
        values = [median(r[key] for r in group) for key in
                  ("prompt_tokens", "output_tokens", "prefill_ms", "ttft_ms", "decode_ms", "latency_ms")]
        print(f"{size:6} {limit:4} {values[0]:5g} {values[1]:5g}"
              f" {values[2]:9.1f} {values[3]:8.1f} {values[4]:8.1f} {values[5]:8.1f}")
    if any(r["output_tokens"] != r["limit"] for r in rows):
        print("Some outputs differed from the cap. Compare actual output counts in the CSV.")
    if any((r["cached_tokens"] or 0) > 0 for r in rows):
        print("Some input tokens were cached. See cached_tokens for each request.")
    if any(r["cached_tokens"] is None for r in rows):
        print("Ollama omitted a cache count. Empty cells mean unknown.")


def measure_starts(repeats):
    for trial in range(1, repeats + 1):
        unload()
        for offset, mode in enumerate(("fresh", "warm")):
            label = 300 + (trial - 1) * 2 + offset
            result = generate(prompt_for(label), 16)
            yield dict(model=MODEL, trial=trial, mode=mode, label=label, **asdict(result))


def measure_pairs(repeats):
    generate("Say hello.", 4)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for trial in range(1, repeats + 1):
            modes = ["serial", "concurrent"]
            if trial % 2 == 0:
                modes.reverse()
            for i, mode in enumerate(modes):
                label = 400 + (trial - 1) * 4 + i * 2
                prompts = [prompt_for(label), prompt_for(label + 1)]
                gate = Barrier(2) if mode == "concurrent" else None

                def request(prompt):
                    if gate:
                        gate.wait(timeout=10)
                    start = perf_counter_ns()
                    result = generate(prompt, 32)
                    return start, perf_counter_ns(), result

                calls = list(pool.map(request, prompts)) if gate else [request(p) for p in prompts]
                wall_ms = (max(c[1] for c in calls) - min(c[0] for c in calls)) / 1e6
                a, b = [c[2] for c in calls]
                yield dict(model=MODEL, trial=trial, mode=mode, label_a=label, label_b=label + 1,
                           inputs_a=a.prompt_tokens, inputs_b=b.prompt_tokens,
                           cached_a=a.cached_tokens, cached_b=b.cached_tokens,
                           outputs_a=a.output_tokens, outputs_b=b.output_tokens,
                           first_a_ms=a.ttft_ms, first_b_ms=b.ttft_ms,
                           latency_a_ms=a.latency_ms, latency_b_ms=b.latency_ms,
                           pair_wall_ms=wall_ms, aggregate_tps=(a.output_tokens + b.output_tokens) * 1000 / wall_ms)


def summarize_modes(rows, suite):
    if suite == "starts":
        print("Medians in ms          Load    First    Total")
        for mode in ("fresh", "warm"):
            group = [r for r in rows if r["mode"] == mode]
            values = [median(r[k] for r in group) for k in ("load_ms", "ttft_ms", "latency_ms")]
            print(f"{mode:18} {values[0]:8.1f} {values[1]:8.1f} {values[2]:8.1f}")
        print("Check cached_tokens in the CSV. Warm requests can also reuse prompt tokens.")
    else:
        print("Medians         First ms  Request ms  Pair ms  Output tokens/s")
        for mode in ("serial", "concurrent"):
            group = [r for r in rows if r["mode"] == mode]
            first, latency = [median(r[f"{k}_{side}_ms"] for r in group for side in ("a", "b"))
                              for k in ("first", "latency")]
            wall = median(r["pair_wall_ms"] for r in group)
            rate = median(r["aggregate_tps"] for r in group)
            print(f"{mode:14} {first:9.1f} {latency:11.1f} {wall:8.1f} {rate:16.1f}")
        if any(r["outputs_a"] != 32 or r["outputs_b"] != 32 for r in rows):
            print("Some outputs differed from the cap of 32. Check actual counts in the CSV.")


def repeat_count(value):
    count = int(value)
    if not 1 <= count <= 50:
        raise argparse.ArgumentTypeError("choose between 1 and 50 repeats")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    suites = {"lengths": measure_lengths, "starts": measure_starts, "pairs": measure_pairs}
    parser.add_argument("suite", nargs="?", choices=suites, default="lengths",
                        help="lengths (default), starts (unloads Qwen each trial), or pairs")
    parser.add_argument("--repeats", type=repeat_count, default=5)
    args = parser.parse_args()
    print(f"{MODEL}  |  {args.suite}  |  {args.repeats} trials", flush=True)
    try:
        rows = list(suites[args.suite](args.repeats))
    except (OSError, HTTPException, RuntimeError, ValueError, BrokenBarrierError) as error:
        raise SystemExit(str(error)) from error
    if args.suite == "lengths":
        summarize(rows)
    else:
        summarize_modes(rows, args.suite)
    save_rows(rows, args.suite)


if __name__ == "__main__":
    main()
