# Capacity, latency and failure recovery

These tests ran on two native Ollama CPU workers serving Qwen2.5 0.5B. The baseline used adaptive routing, EDF, a gateway limit of four and an unmodified Ollama thread count. Each comparison ran baseline then tuned for seed 42, followed by tuned then baseline for seed 43. A new gateway warmed both workers before each trial. Each seed repeats identical text, so cache reuse and other machine activity can affect results. The two seeds provide exploratory evidence.

| Change | Requests per variant | Completed, baseline → tuned | Within target, baseline → tuned | Tuned HTTP 429 |
| --- | ---: | ---: | ---: | ---: |
| [1,200 ms queue cutoff](queue.csv) | 64 | 64 → 29 | 22 → 24 | 35 |
| [Two generation threads per worker](threads.csv) | 48 | 48 → 48 | 36 → 16 | 0 |
| [Cutoff, two threads and one slot per worker](combined.csv) | 64 | 64 → 22 | 10 → 15 | 42 |

No trial had client drops, HTTP 503s or broken streams. The queue-only change lowered p95 among **completed** calls from 8.92 to 2.39 seconds for seed 42 and from 5.40 to 1.90 seconds for seed 43. It served fewer requests, and the number meeting their target fell from 16 to 12 on the second seed. Throughput dropped with two fixed threads on this Mac in both trials. Automatic threading remains the native default. Container CPU limits require their own measurements.

## Reproduce

Start the native demo and avoid other inference traffic. The queue and combined comparisons send bursts of 16 at eight offered requests per second. The thread-only comparison uses bursts of four at four per second. Use the repository root.

```sh
python3 scripts/local_stack.py start
python3 -m scripts.evaluate --queue-only
python3 -m scripts.evaluate --cpu-only --threads 2 --burst 4 --rate 4 --requests 24
python3 -m scripts.evaluate
```

Each run writes a configuration, per-trial request CSVs and a comparison summary under `results/evaluations/`. Goodput counts timely completions per second over the full run including drain time. Compare counts and rejections as well as latency.

## Crash test

`python3 -m scripts.failure_test` starts two private Ollama workers with temporary homes and the installed model store. It kills the first while a long response streams, with additional requests queued. It checks for an incomplete response, removal from discovery, successful traffic on the survivor, return of the replacement and no leaked capacity.

An initial run exposed a stale routing decision before the next health poll. After adding a failure-triggered probe, [three consecutive runs](recovery.json) each completed all 12 background requests. The three interrupted streams terminated without replay. Removal and rediscovery times are observer polling intervals. Rediscovery timing starts after the replacement answers its model probe, excluding process startup and model load.
