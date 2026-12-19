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

The [server](../infergrid/gateway/server.py) listens on loopback only and forwards to local Ollama on port 11434 by default. To use multiple ports, see [worker routing](routing.md). It is a local experiment with one thread per connection. The queue bounds admission to inference, while the HTTP server can accept additional connections. Stop it with Ctrl+C.
