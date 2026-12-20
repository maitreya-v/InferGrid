# Measuring queue time with the FIFO gateway

A client can measure how long it waits for the first text. That wait includes everything from dispatch through the first streamed chunk. The gateway measures one part directly, the time a request spends waiting for permission to reach Ollama.

## Run a matched comparison

Keep the same model and Ollama process running for both sweeps. These examples assume Ollama is already configured with four parallel slots. If your server uses another value, change both `--slots` labels and start with a matching `--concurrency`. Omit `--slots` if the setting is unknown.

In one terminal, start InferGrid from the repository root.

```sh
python3 -m infergrid serve --concurrency 4 --queue-size 64
```

In a second terminal, run both commands from the same repository. Run them sequentially so they do not compete for the model.

```sh
python3 -m infergrid benchmark --backend ollama --slots 4 --requests 100
python3 -m infergrid benchmark --backend gateway --slots 4 --requests 100
```

Each sweep makes one unmeasured warm-up request and 500 measured requests across five client counts. Both use the [same seeded mix](benchmarking.md) and send identical generation parameters. To check for warm-cache or thermal effects, repeat the sweeps in reverse order.

| Setting | Controls |
| --- | --- |
| `--clients 1 2 4 8 10` | Maximum simultaneous client requests at each benchmark level |
| `serve --concurrency 4` | Maximum requests InferGrid can forward at once |
| `serve --queue-size 64` | Number of additional requests that can wait. Set to zero for immediate rejection when busy. |
| `benchmark --slots 4` | Label for the Ollama setting. Only the Ollama server controls its own parallelism. |
| `--port 8080` | Gateway port. Use the same value on the server and gateway benchmark. |

## Read the results

Start with the ten-client row. Compare the number of successful requests before comparing latency. A service that drops requests can appear faster.

- **Short p95** measures end-to-end latency for the short requests. The default 100-request mix includes 60 short requests at each level.
- **tok/s** measures total generated output tokens per second across all successful requests over the full elapsed time.
- **Q p95** measures the 95th percentile of gateway queue time among successful requests. Immediate admission contributes zero. Each queued request uses a monotonic clock from enqueue until a slot is handed to it.
- **TTFT p95** includes gateway waiting, HTTP overhead, possible waiting inside Ollama and model computation. Subtracting two p95 values would combine different requests. For a per-request breakdown, use `ttft_ms` and `gateway_queue_ms` on the same row in `requests.csv`.

The printed report path points to a directory under `results/benchmarks/`. Gateway runs record the server's concurrency and queue capacity in `run.json`. The HTML report shows gateway waiting in orange. Direct Ollama runs leave the gateway measurements blank.

At a fixed Ollama setting, try lowering only the gateway limit to two. A rise in gateway queue time can coincide with less contention downstream. Compare short-request latency and throughput to see the net effect. Use FIFO as the baseline for the [scheduling comparison](scheduling.md).

## Inspect the service

```sh
curl -s http://127.0.0.1:8080/health
curl -N -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain inference in one sentence.","options":{"num_predict":32}}' \
  http://127.0.0.1:8080/api/generate
```

`GET /health` shows active and waiting requests plus rejected and expired counts since startup. It reports the gateway's state independently of Ollama availability.

`POST /api/generate` supports a streaming subset of Ollama's API. The gateway accepts a JSON body up to 64 KiB, a nonempty prompt and an optional output limit from 1 to 1,024 tokens. It uses the benchmark's fixed Qwen model, context and sampling settings. Each line of the response is a JSON event. The `X-InferGrid-Queue-Ns` response header contains the queue duration in nanoseconds. The gateway also reports its policy, estimated cost and any aging interval through `X-InferGrid-Policy`, `X-InferGrid-Cost-Ns` and `X-InferGrid-Aging-Ms`.

With the default FIFO policy, the [scheduler](../infergrid/gateway/scheduler.py) orders validated requests by arrival at the queue. A slot stays occupied during streaming. When the stream ends or fails, the oldest waiter gets that slot. A full queue returns HTTP 429. A request that waits 60 seconds without admission expires with HTTP 503. An upstream failure before streaming returns HTTP 502. A stream that ends without final metrics counts as a failure. The benchmark records failures and does not retry them.

The [server](../infergrid/gateway/server.py) listens on loopback by default and uses local Ollama on port 11434. To use multiple ports, see [worker routing](routing.md). It is a local experiment with one thread per connection. The queue bounds admission to inference, while the HTTP server can accept additional connections. Stop it with Ctrl+C.

## Discovery and partial failure

With `serve`, InferGrid polls the configured model list every five seconds. Override the interval with `--health-interval`. Zero disables polling for static endpoints. `--discover workers:11434` refreshes the set from IPv4 DNS records, including individual addresses from a Kubernetes headless Service. A temporary DNS error retains the last responding workers until a successful lookup. Changes take effect on the next poll. A worker that leaves the pool stops receiving new requests, while active requests retain their existing connections. A replacement starts with empty cache history.

- `GET /health` reports gateway liveness, queue state and current workers.
- `GET /ready` returns 503 when the eligible worker set is empty. Model presence is checked independently of whether the model is warm.
- `GET /metrics` exposes Prometheus text metrics for successful-stream timing, queue demand, output, cache observations, admission and failure counters.

A transient connection failure or upstream 502, 503 or 504 before response headers can trigger **one** attempt on a different worker. A client may see 502 if the retry fails. Once streaming begins the gateway closes incomplete streams without retrying. A failed worker can remain eligible until the next probe. The server offers no exactly-once guarantee. Temporary comparison gateways keep a fixed worker set. Standalone benchmarks also flag configuration changes during a sweep to avoid mixing worker populations.

## Multiple models and tenant controls

Use one engine per gateway. Each additional model needs a separate set of static endpoints serving that exact model. For example, with two separately provisioned Ollama models, run

```sh
python3 -m infergrid serve --port 18081 --workers 11434 --model qwen2.5:0.5b \
  --pool qwen2.5:1.5b=11436,11437 --policy fair --tenant-rps 8
```

Select a model with the JSON `model` field. Only operator-configured names are accepted. All pools share the gateway's concurrency and queue limits. Health probes check each pool independently. Readiness means at least one worker is available across all models. Inspect `/health` for per-model availability. DNS discovery supports a single pool.

Set `X-InferGrid-Tenant` to a trusted label of up to 64 letters, digits, periods, underscores or hyphens. Missing labels use `default`. With `fair`, each tenant with waiting work gets one turn in rotation, FIFO within each tenant. This distributes starts, without guaranteeing equal GPU time or protecting queue space. Predictive admission cannot be combined with fair scheduling. The optional per-process token bucket starts full, holds one second of traffic, and refills continuously. A zero rate disables it. At most 4096 tenant buckets are retained. Rate-limited requests get HTTP 429. These labels provide no authentication. Keep the demo private and have a trusted ingress replace client labels before any shared deployment.

## Cancel a generation

Send a unique random 32-digit lowercase hexadecimal `X-InferGrid-Request-Id` with either streaming endpoint. To stop it, POST `{}` to `/api/cancel` with JSON content type, the same ID and the same tenant. The gateway returns 200 for accepted cancellation, 404 for an unknown or finished request, and 409 for duplicate live IDs on generation. Use the same gateway process for both calls.

Queued cancellations are checked every 50 ms. The gateway interrupts the upstream socket once connected. Before headers the original request returns 409. A partially sent stream closes without a successful terminal event. The backend may take longer to reclaim its compute. Each output write finishes before reading another event, with a 15 second socket timeout for stalled clients. Metrics include `infergrid_cancelled_total` and `infergrid_rate_limited_total`.

## Capacity and overload controls

Use `--worker-slots N` with one model pool to cap each ready worker at N active generations. This setting also caps gateway admission at N times the ready worker count, up to `--concurrency`. It never reconfigures the backend. Match the value to the actual Ollama parallelism. With health polling enabled, the gateway rechecks worker availability after upstream failures before handing off the released slot. Retries remain limited to failures before the response starts.

Set `--max-queue-ms N` (1–60000) to decline calls that waited too long with HTTP 429. If the caller supplies a shorter completion budget, that shorter budget bounds the wait. The cutoff applies both during waiting and on handoff. It never stops an admitted generation. Omit the flag to retain the original 60-second queue timeout and HTTP 503. Observe `infergrid_capacity` and `infergrid_limited_total` in Prometheus or the Grafana dashboard. The original concurrency metric is the configured ceiling.

`--cpu-threads 2` sets the Ollama generation thread count at dispatch. Use `--cpu-threads 'worker-a:11434=2,worker-b:11434=1'` for unequal static CPU limits. The map must cover every configured worker. Leave this setting unset for automatic threading. The gateway rejects client-supplied thread counts. The thread setting is independent of the container CPU limit.
