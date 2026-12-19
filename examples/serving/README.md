# CPU serving experiments

On December 19, 2026, InferGrid ran two local Ollama 0.40.23 processes on the same Apple Silicon Mac. Both loaded Qwen2.5 0.5B with two parallel slots each. Metal was unavailable in the test session. Both processes ran on CPU. The CSVs contain comparison summaries with empty columns removed.

## Does predicted prefix reuse improve serving?

```sh
python3 -m infergrid compare --workers 11434 11435 --routes adaptive prefix --workload shared --clients 4 --concurrency 4 --slots 2 --requests 100
python3 -m infergrid compare --workers 11434 11435 --routes adaptive prefix --workload shared --clients 4 --concurrency 4 --slots 2 --requests 100 --reverse
```

All 400 requests completed. Each request generated 16 tokens. Every strategy saw the same order of four recurring document types, with fresh document identifiers between runs.

| Order | Routing | Mean cached input tokens | Output tokens/s | TTFT p95 (ms) | Completion p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| [Forward](forward.csv) | Adaptive | 384.5 | 78.1 | 1,243 | 1,607 |
| Forward | Prefix | 372.6 | 68.0 | 1,362 | 2,511 |
| [Reverse](reverse.csv) | Prefix | 372.7 | 63.4 | 1,469 | 2,501 |
| Reverse | Adaptive | 372.7 | 63.0 | 1,538 | 1,854 |

The prefix router estimated 370 and 379 reusable tokens per request. Actual average reuse was similar, but adaptive routing already achieved as much reuse or more. Relative throughput changed by −12.9% and +0.6%. Completion p95 was worse for prefix routing in both runs. These results favor adaptive routing as a starting point on this workload. Worker-level history cannot tell which KV blocks are still available on individual execution slots.

Two shorter trials with 20 requests per policy initially favored prefix routing by 14.6% and 16.1% at four clients. The larger runs did not reproduce those gains. The two orderings also show substantial run-to-run variation. These measurements cannot establish performance on separate GPUs.

## Can deadlines increase goodput?

```sh
python3 -m infergrid compare --clients 6 --requests 30 --concurrency 2 --slo-ms 800 1800 2600
```

One worker ran the mixed workload with a two-slot gateway. All 60 requests completed. In this [small sample](deadlines.csv), FIFO met 4 of 30 budgets and EDF met 8 of 30. Goodput rose from 0.33 to 0.67 requests/s. Long-output p95 increased from 3.79 to 4.48 seconds. The budgets were deliberately demanding. More trials are needed before selecting a policy.

## Worker loss during streaming

A separate four-client run sent 60 requests through two workers. One worker was stopped with two assigned requests and restarted during the run. The client recorded 34 completions with both workers eligible, 25 with a single eligible worker and one incomplete stream. The replacement handled ten requests. Another test verified one successful retry when a worker disappeared before response headers. A partial stream is never replayed.
