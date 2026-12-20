# Benchmarking concurrent requests

The benchmark measures when adding more clients stops improving throughput and starts increasing latency. Each client sends its next request as soon as the previous one completes.

## Run the experiment

Use Python 3.10+ from the repository root. The Ollama client uses the Python standard library. It sends requests only to `127.0.0.1:11434`.

If your existing Ollama server already uses two parallel slots, leave it running. Otherwise, stop that server when idle and run `OLLAMA_NUM_PARALLEL=2 ollama serve` in a separate terminal. Check that `ollama list` includes `qwen2.5:0.5b`.

```sh
python3 -m infergrid benchmark --slots 2
```

**Clients** control how many requests the benchmark can have in flight. **Slots** control how many requests the server can work on at once. For Ollama, `--slots` only labels the run. The benchmark cannot change or verify the server setting.

Each run writes a timestamped folder under `results/benchmarks/`. Open the printed path to **report.html**. Expand a client count to see the timelines and the breakdown by request type. Each timeline starts at the same origin within its group. Hover over any row for the exact times and token counts.

| Question | Command |
| --- | --- |
| What happens in one burst of 10 equal requests? | `python3 -m infergrid benchmark --slots 2 --clients 1 10 --requests 10 --workload uniform` |
| How does the mixed workload behave with more samples? | `python3 -m infergrid benchmark --slots 2 --requests 100` |
| How do I test four parallel slots? | Start Ollama with `OLLAMA_NUM_PARALLEL=4 ollama serve`, then run `python3 -m infergrid benchmark --slots 4` with the same workload and sample count. |
| How do I run the optional CPU reference on the original Mac? | `python3 -m infergrid benchmark --backend cpu --slots 2` |
| How do I test the code offline? | `python3 -m unittest discover -s tests -v` |

For a direct measurement of time waiting to enter Ollama, run the [FIFO gateway comparison](gateway.md). The gateway measures its own queue. Ollama's internal queue remains unobserved.

## Workload

The default sweep sends 20 requests at each of 1, 2, 4, 8 and 10 clients. One short Ollama warm-up precedes the sweep and is excluded. A barrier releases the first wave together. The benchmark replaces each finished request until all 20 have been dispatched, then waits for the remaining replies before advancing. This is a closed-loop load test. A slow response delays the next submission from that client.

| Type | Requests per 20 | Prompt | Output cap |
| --- | ---: | --- | ---: |
| Short | 12 | Count from 1 to 100 | 16 |
| Prefill | 4 | Same task after a repeated passage | 16 |
| Decode | 4 | Same short task | 96 |

`--workload uniform` uses only short prompts capped at 32 tokens. Both profiles request an average of 32 output tokens per request for a complete mix. Compare the actual token counts in the CSV in case the model stops early. The default seed of 42 keeps the request mix and submission order consistent. Each client level gets a fresh numeric prefix, recorded in `run.json` under `label_prefixes`. The request number completes the label to limit prompt reuse. Check `mean_cached_tokens` in `summary.csv` when comparing runs. Simultaneous requests can reach the server in a different order. Keep settings and prompt lengths fixed when comparing server configurations.

## How to read the numbers

- **Latency** runs from client dispatch until completion. TTFT measures time to the first nonempty text chunk. A request can have low TTFT and a long generation.
- **p50, p95 and p99** use linear interpolation over successful requests. With 20 samples, the p99 mostly reflects the slowest request. Use more samples and repeat runs before drawing conclusions about rare delays.
- **Throughput** divides completed requests or actual output tokens by wall time from the first dispatch to the last completion, including time spent on failures. Per-type rates use the same denominator. Success rate counts every attempt.
- **Extra TTFT** is the positive difference between each request's TTFT and the one-client median for that request type. It includes possible queueing, cache effects and slower computation under contention. It is unavailable when the one-client reference is missing. Ollama's exact queue time remains unknown.
- **CPU slot wait** measures the time spent acquiring a context in a first-in, first-out queue. The CPU adapter uses separate contexts sharing the same model, with four CPU threads per active request. This timing is specific to that adapter.

The report uses **requests.csv** for individual measurements, **summary.csv** for whole-level and per-type statistics, and **run.json** for settings. Raw rows include actual start, first text and end offsets on a shared clock per level. Blank fields mean unavailable. Failures are recorded without retries. A failed warm-up stops the run before measurement. Results stay local by default.

## CPU reference · Two slots

One 100-request sweep on the development Mac, with 20 successful requests at every level. The optional [CPU adapter](../infergrid/backends/cpu.py) uses the local llama.cpp build directly. Ollama runs use a separate backend and may have different performance.

| Clients | Output tokens/s | Median latency | p95 latency | Median slot wait |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 97.0 | 172 ms | 671 ms | <1 ms |
| 2 | 130.7 | 281 ms | 870 ms | <1 ms |
| 4 | 129.1 | 1,001 ms | 1,380 ms | 289 ms |
| 8 | 127.8 | 1,620 ms | 2,241 ms | 1,211 ms |
| 10 | 127.6 | 1,967 ms | 2,964 ms | 1,580 ms |

Throughput flattened around two clients. At ten clients, the median request spent 1.58 seconds waiting for a free slot. For just the short requests, p95 latency rose from 299 ms with two clients to 2,513 ms with ten. That is the measurement to revisit when testing a scheduling policy.

## Follow a request through the code

The [command line](../infergrid/cli.py) selects the workload and the backend.
[workloads.py](../infergrid/benchmarks/workloads.py) creates the request mix.
[load.py](../infergrid/benchmarks/load.py) runs each concurrency level and records timings.
[metrics.py](../infergrid/metrics.py) calculates percentiles and throughput.
[report.py](../infergrid/benchmarks/report.py) builds the standalone HTML report.

## Timed traffic and overload

For an arrival schedule independent of the server's response time, try `python3 -m infergrid replay --port 18080 --rate 4 --burst 8 --requests 40`. Each burst contains eight arrivals every two seconds. With `--inflight 48`, any arrival beyond 48 outstanding calls is counted as a client drop. The default seed is 42. Reusing a seed also reuses prompt text and may increase cache hits. The replay writes `requests.csv` and `summary.json` in a new directory under `results/replays/`. The [measured examples](../examples/traffic/) show completion targets, throughput and rejections.

A fixed-membership gateway benchmark warms the model before timing. If serial warm-ups all land on the same worker, the client tries one concurrent wave bounded by the number of workers, admission capacity and 32 clients. It stops if any worker is still missing. Avoid other traffic during comparisons.
