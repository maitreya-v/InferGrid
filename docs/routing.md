# Routing requests across Ollama workers

The scheduler decides which waiting request gets a free gateway slot. The router then assigns that request to one Ollama process. Each stream stays on the selected worker until it ends or fails.

## Start two local workers

Use separate terminals. If Ollama already runs on port 11434 with four parallel slots, leave it running and start just the second worker.

```sh
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=4 ollama serve
```

```sh
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 ollama serve
```

Both workers need access to `qwen2.5:0.5b`. They share the Mac's compute and memory. Running two processes can increase memory use and contention. This experiment measures how the router distributes work on one machine.

## Compare routing strategies

From the repository root in another terminal, run the following.

```sh
python3 -m infergrid compare --workers 11434 11435 --concurrency 4 --slots 4 --clients 4 8 10 --requests 100
```

This starts a temporary loopback gateway for each strategy. It keeps FIFO scheduling fixed, makes one unmeasured warm-up per worker, and sends 1,200 measured requests across four strategies and three client levels. You can leave another gateway running on port 8080. Keep unrelated inference traffic idle during the sweep.

| Strategy | How a worker is chosen |
| --- | --- |
| `round-robin` | Cycle through ports, regardless of load. |
| `least-connections` | Choose the worker with the fewest active requests from this gateway. |
| `workload` | Add up the original cost estimates of active requests and choose the lowest total. |
| `adaptive` | Update each stream's remaining cost during generation and choose the lowest total. |

For example, worker A has one long generation estimated at 420 ms. Worker B has two short generations estimated at 75 ms each. Least-connections picks A because it has one request. Workload routing picks B because its estimated work totals 150 ms.

The [router](../infergrid/gateway/routing.py) rotates ties. It reserves the worker under a lock, releases the lock before sending the request, and removes the reservation on completion or error. The [estimate](scheduling.md) uses prompt length and the output cap. The adaptive and prefix strategies change a reservation as text arrives. The router cannot see traffic from other clients, the actual stopping point in advance or queues inside Ollama.

- `--concurrency 4` limits all active streams across the gateway to four in total. A worker can receive multiple requests. Each Ollama process controls its own execution slots.
- `--slots 4` records the intended parallelism **per worker**. The flag does not reconfigure the servers.
- `--policy sjf-aging` holds the queue policy at SJF with aging for every router. FIFO is the default.
- `--reverse` repeats the comparison in the opposite order when supplied on a second run. Use it to check whether execution order affects the ranking.

Omit `--workers` to run the original single-worker [scheduling comparison](scheduling.md).

## Compare static and adaptive estimates

Run the two workload strategies alone to focus on progress tracking. The first strategy listed after `--routes` provides the baseline. Add `--reverse` on a second run to change the execution order while keeping the same baseline.

```sh
python3 -m infergrid compare --workers 11434 11435 --routes workload adaptive --concurrency 4 --slots 4 --clients 8 --requests 100
```

Suppose worker A has generated 94 of up to 100 tokens and worker B still has a 25-token request to process. At 4.4 ms per token, A has about 26 ms of decoding left. B has about 110 ms of decoding plus any prefill. The static strategy continues charging A for all 100 tokens and chooses B. Adaptive routing sees six tokens left on A and chooses A.

### How the estimate changes

1. Before text arrives, keep the prompt processing estimate and multiply the output limit by the worker's historical time per token. Each worker starts at 4.4 ms per token.
2. At the first text, remove prefill. Use a cumulative `eval_count` when present. Otherwise estimate progress from nonempty text chunks. The initial estimate is one token per chunk. Chunks can represent several tokens or part of a token.
3. After at least three additional estimated tokens, average the worker's historical time per token with the live time per token since first text. Multiply this rate by the remaining token budget. Count at least one token until the final event. A stalled stream retains its reservation.
4. On completion, use the final `eval_duration / eval_count` and token count per nonempty chunk to update that worker's moving averages. A reply of 16 or more tokens contributes 25% of the new estimate. Shorter replies contribute proportionally less. A stream that fails before final counters leaves the history unchanged.

The [progress estimator](../infergrid/gateway/progress.py) keeps these measurements in memory for the life of each gateway. It tracks numbers only. The model can stop before the requested limit, so these estimates are approximate. Each worker's active estimates are added together even when the worker processes several requests concurrently. Use the total for relative ranking.

## Interpret the report

Open the printed `index.html` under `results/comparisons/routing_*/`. Start with successful counts, then compare throughput and short-request p95 against the first selected strategy, normally round-robin. Check the long-output p95 and cached tokens before drawing conclusions.

- **Worker distribution** lists completed requests, long-output jobs, generated tokens and latency by worker. Equal counts can hide unequal token loads. Per-worker token rates use the entire level's wall time, so they sum to overall throughput. Decode ms/token divides the sum of reported decode durations by the sum of generated tokens.
- **Queue p95** covers waiting for global admission. Waiting inside a worker contributes to end-to-end latency and time to first text.
- **Raw measurements** in each strategy's `requests.csv` include the worker port, active count and estimated outstanding work just before assignment for each successful request. Compare `worker_work_ms_before` with `worker_static_ms_before` to see how the live estimate differs from the original costs on the selected worker. These fields describe the same worker and exclude the incoming request. Failed attempts remain in the overall results. The combined `workers.csv` breaks down successful work by routing strategy, client count and port.

## Serve one strategy

```sh
python3 -m infergrid serve --port 8081 --workers 11434 11435 --routing adaptive --concurrency 4
```

From another terminal, run `curl -s http://127.0.0.1:8081/health` to inspect active requests, outstanding work and cumulative assignments. For adaptive routing, the same endpoint shows estimated remaining tokens, historical decode time per token, tokens per chunk and the number of calibration samples. Assignment counts include warm-ups and failed assignments. See [worker discovery and partial failure](gateway.md#discovery-and-partial-failure) for model probes and the pre-stream retry policy.

## Compare prefix locality against live workload

```sh
python3 -m infergrid compare --workers 11434 11435 --routes adaptive prefix --workload shared --clients 1 4 --requests 100
```

Repeat with `--reverse`. The shared profile repeats four long documents with different request labels at the end. Each level and policy gets a fresh set of document IDs. The mixed profile continues to put a unique label first.

The prefix router uses adaptive remaining work minus a credit of 0.11 ms per estimated reusable token. A busy worker can lose to an idle one even when it has a matching prefix. The cost model uses the original Mac calibration. Incoming decode cost is assumed equal across workers. Prefix history is worker-local and updated only on successful completion. Each entry identifies the full prefix through a 64-character boundary using a process-keyed fingerprint. Each worker keeps up to 4,096 entries, expiring after 120 seconds.

**Predicted** reports the mean estimated overlap, using four characters per token. **Cached** uses the engine's reported input reuse when available. The router cannot see actual KV cache residency, eviction, chat templates or individual engine slots. Check both columns against TTFT, including repeated trials in reverse order.

## Calibrating prefix estimates

`--routing calibrated` scores each worker by estimated remaining work plus the incoming request's prefill and decode cost. It uses the same keyed prefix history as `prefix`. The gateway discounts predicted reuse when reported cached tokens fall short, using a moving average with weight 0.25. It learns prefill cost per uncached token from at least 32 fresh tokens and limits each sample to 0.25–4 times the current estimate. Decode uses that worker's observed rate. Missing counters leave the respective estimate unchanged. Prefix matches are hints. The server may evict cache entries, and a worker can report more reused tokens than the gateway predicted. Worker-local estimates reset when a worker leaves discovery.
