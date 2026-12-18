"""Reproduce the saved, CPU-only examples on the original Mac without a server."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from threading import Barrier

from _local_llama import backend, context, load_model
from experiments import CASES, length_cases, prompt_for
from observe import MODEL, PROMPT

REPEATS = 5


def write_csv(directory, name, rows):
    with (directory / f"cpu_{name}.csv").open("x", newline="") as file:
        columns = ["model", "backend", *rows[0].keys()]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(model=MODEL, backend="llama.cpp-cpu", **row))


def trace_and_lengths(directory, run):
    run("Say hello.", 4)
    r = run(PROMPT, 48)
    tokens = [{"number": i, "id": t, "text": piece, "elapsed_ms": round(ms, 3)}
              for i, (t, piece, ms) in enumerate(zip(r["token_ids"], r["pieces"], r["stamps"]), 1)]
    trace = dict(model=MODEL, backend="llama.cpp ac4cdde, CPU, 4 threads", prompt=PROMPT,
                 input_tokens_including_template=r["prompt_tokens"], tokenization_ms=round(r["tokenize_ms"], 3),
                 prefill_ms=round(r["prefill_ms"], 3), time_to_first_token_ms=round(r["first_ms"], 3),
                 total_ms_including_stop=round(r["total_ms"], 3), output=r["text"], tokens=tokens)
    (directory / "token_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(f"Qwen generated {r['output_tokens']} tokens  |  {r['text']}")
    for token in tokens:
        print(f"{token['elapsed_ms']:7.2f} ms   {token['text']!r}")
    print("Measuring warm requests…", flush=True)
    rows = []
    for trial, size, limit, label in length_cases(REPEATS):
        r = run(prompt_for(label, size == "long"), limit)
        fields = ("prompt_tokens", "output_tokens", "tokenize_ms", "prefill_ms",
                  "first_ms", "after_first_ms", "total_ms")
        rows.append(dict(trial=trial, size=size, limit=limit, label=label,
                         **{k: round(r[k], 3) for k in fields}))
    write_csv(directory, "lengths", rows)
    for size, limit in CASES:
        group = [r for r in rows if (r["size"], r["limit"]) == (size, limit)]
        first = median(r["first_ms"] for r in group)
        total = median(r["total_ms"] for r in group)
        print(f"{size:5} input, cap {limit}   first {first:6.1f} ms   total {total:6.1f} ms")


def starts(directory, lib):
    rows = []
    for trial in range(1, REPEATS + 1):
        with load_model(lib) as (model, load), context(lib, model) as (run, setup):
            for mode in ("fresh", "warm"):
                label = 300 + trial
                r = run(prompt_for(label), 16)
                rows.append(dict(trial=trial, mode=mode, label=label, prompt_tokens=r["prompt_tokens"],
                                 output_tokens=r["output_tokens"], model_load_ms=round(load, 3),
                                 context_setup_ms=round(setup, 3), prefill_ms=round(r["prefill_ms"], 3),
                                 first_including_setup_ms=round(load + setup + r["first_ms"], 3),
                                 total_including_setup_ms=round(load + setup + r["total_ms"], 3)))
                load = setup = 0  # Reuse the loaded weights and context for the warm measurement.
    write_csv(directory, "starts", rows)
    for mode in ("fresh", "warm"):
        first = median(r["first_including_setup_ms"] for r in rows if r["mode"] == mode)
        print(f"{mode:5} model            first {first:6.1f} ms")


def pairs(directory, runners):
    rows = []
    for run in runners:
        run("Say hello.", 4)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for trial in range(1, REPEATS + 1):
            modes = ("serial", "concurrent") if trial % 2 else ("concurrent", "serial")
            prompts = [prompt_for(400 + 2 * (trial - 1) + i) for i in range(2)]
            for mode in modes:
                if mode == "concurrent":
                    gate = Barrier(2)
                    jobs = [pool.submit(fn, p, 32, gate) for fn, p in zip(runners, prompts)]
                    a, b = [job.result() for job in jobs]
                else:
                    a, b = [fn(p, 32) for fn, p in zip(runners, prompts)]
                if (a["prompt_tokens"], a["output_tokens"]) != (b["prompt_tokens"], b["output_tokens"]):
                    raise RuntimeError("Pair has unequal work. Inspect individual requests.")
                wall = (max(a["end"], b["end"]) - min(a["start"], b["start"])) / 1e6
                rows.append(dict(trial=trial, mode=mode, threads_per_request=4,
                                 inputs_each=a["prompt_tokens"], outputs_each=a["output_tokens"],
                                 first_a_ms=round(a["first_ms"], 3), first_b_ms=round(b["first_ms"], 3),
                                 latency_a_ms=round(a["total_ms"], 3), latency_b_ms=round(b["total_ms"], 3),
                                 pair_wall_ms=round(wall, 3),
                                 aggregate_tps=round((a["output_tokens"] + b["output_tokens"]) * 1000 / wall, 3)))
    write_csv(directory, "pairs", rows)
    for mode in ("serial", "concurrent"):
        wall = median(r["pair_wall_ms"] for r in rows if r["mode"] == mode)
        print(f"{mode:10} pair           wall {wall:6.1f} ms")


def main():
    with backend() as lib:
        directory = Path(__file__).parent / "results" / datetime.now().strftime("cpu_%Y%m%d-%H%M%S-%f")
        directory.mkdir(parents=True)
        with load_model(lib) as (model, _), context(lib, model) as (run, _):
            trace_and_lengths(directory, run)
        starts(directory, lib)
        with load_model(lib) as (model, _), context(lib, model) as (one, _), context(lib, model) as (two, _):
            pairs(directory, (one, two))
    print(f"Saved CPU measurements to {directory}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
