# InferGrid

InferGrid is a streaming inference gateway and benchmark suite for Ollama and vLLM. It schedules requests, routes them across workers and measures user-visible latency alongside throughput.

See the [vLLM and streaming chat guide](docs/vllm.md) for OpenAI-compatible streaming, model selection and remote workers.

[Watch the measured traffic replay](examples/traffic/demo.mp4) · [Review the results and raw CSVs](examples/traffic/) · [Deploy the gateway](docs/deployment.md)

## Request flow

```mermaid
flowchart TD
    A[Playground or API client] --> B[Model selection and tenant limits]
    B --> C[Bounded queue]
    C -->|No capacity| D[HTTP 429]
    C -->|Admitted| E[Worker selection]
    E --> F[Worker A]
    E --> G[Worker B]
    F --> H[Stream to client]
    G --> H
    C -. Queue metrics .-> I[Prometheus]
    E -. Worker metrics .-> I
    I --> J[Grafana]
    I --> K[KEDA on Kubernetes]
```

The [gateway guide](docs/gateway.md#multiple-models-and-tenant-controls) covers dedicated model pools, cancellation and fair queueing. The [GPU experiment](docs/deployment.md#experimental-split-serving) separates prefill and decode.

## What happened under load?

The [paired CPU experiments](examples/tuning/) compare 352 scheduled requests across 12 trials. Bounding queue time reduced latency for successful calls while rejecting part of each burst. The native demo keeps automatic threading and two slots per healthy worker.

In the [local Kubernetes stress test](examples/traffic/#kubernetes-scale-out), KEDA scaled from two workers to four and back to two. The new workers completed 53 of 133 successful requests. The gateway answered another prompt after scale-in. All four pods shared one machine.

The workload exceeded capacity. Of 1,440 scheduled arrivals, the client skipped 316 at its concurrency limit. Of the 1,124 sent, 991 received HTTP 429 and 60 finished within their latency targets. No request returned HTTP 503.

![Ready workers rose from two to four at 39.1 seconds and returned to two at 213.4 seconds. The gateway limited 991 requests.](examples/traffic/recovery.png)

## Verification

```sh
python3 -B -m unittest discover -s tests
python3 -m scripts.failure_test
python3 -m scripts.evaluate --queue-only
```

The failure test starts two isolated Ollama processes and kills one while it is streaming. It needs the local Qwen model. The evaluation expects two existing workers on ports 11434 and 11435. The [CI workflow](.github/workflows/ci.yml) runs offline tests, deployment configuration checks, Prometheus rule fixtures and a Docker build on pushes and pull requests. A manual run can deploy to a disposable cluster and test scaling.

## What can we test?

| Question | Experiment |
| --- | --- |
| Can we route a prompt toward a worker that has already seen most of it? | [Prefix locality and adaptive routing](docs/routing.md#compare-prefix-locality-against-live-workload) |
| Can we finish more requests within their latency budgets? | [Deadline scheduling, admission and goodput](docs/scheduling.md#completion-targets-and-predictive-admission) |
| What happens when a worker disappears during streaming? | [Worker discovery and retries](docs/gateway.md#discovery-and-partial-failure) |
| How do we observe changes in capacity under load? | [Docker Compose, Kubernetes, Grafana and KEDA](docs/deployment.md) |

The gateway assigns each request to a model replica. Each engine controls its own token batching and KV cache. Prefix routing estimates likely overlap from recent prompts, while the benchmark records actual cache reuse separately when the engine reports it.

## Local demo on Apple Silicon

With Ollama installed and `qwen2.5:0.5b` already downloaded, the [native launcher](docs/deployment.md#native-demo-on-apple-silicon) starts two CPU workers, the gateway, Prometheus and Grafana in the background. Keep the worker ports free before starting it.

```sh
python3 scripts/local_stack.py start
python3 -m infergrid observe --backend gateway --port 18080 "Explain token generation in one sentence."
python3 scripts/local_stack.py status
```

Open the [playground](http://127.0.0.1:18080/) to stream one, two or four copies of a prompt, inspect each request's worker and timeline, or cancel outstanding work. The last 20 traces stay in the current tab. To generate independent arrivals, run `python3 -m infergrid replay --port 18080 --requests 40 --burst 8 --rate 4`.

Open [Grafana](http://127.0.0.1:3000/d/infergrid) to watch requests. Run `python3 scripts/local_stack.py stop` to release the ports.

## Quick start

Use Python 3.10 or newer and a running local Ollama server. The Python client uses only the standard library. From the repository root, check that `ollama list` includes `qwen2.5:0.5b`. If needed, run `ollama pull qwen2.5:0.5b`.

```sh
python3 -m infergrid observe
python3 -m infergrid experiment lengths
python3 -m infergrid benchmark --requests 100
```

The benchmark runs the same mix of requests at 1, 2, 4, 8 and 10 concurrent clients. Open the printed `report.html` path to see individual request timelines and latency percentiles.

To compare parallelism settings, configure `OLLAMA_NUM_PARALLEL` when starting Ollama. Pass the matching value to the benchmark with `--slots`. **For Ollama, this flag only labels the run.** InferGrid cannot verify or change the server setting.

## Compare scheduling policies

With Ollama running, compare FIFO, shortest job first (SJF) and SJF with aging in one command.

```sh
python3 -m infergrid compare --concurrency 4 --clients 4 8 10 --requests 100
```

InferGrid runs the same mixed workload through three temporary gateways in sequence. Open the printed `index.html` to compare short-request p95, long-request latency, throughput and maximum queue wait. The [scheduling guide](docs/scheduling.md) explains the cost estimate and how to tune aging.

## Compare worker routing

With Ollama running on two local ports, compare round-robin, least-connections, static workload and adaptive routing while keeping one FIFO queue.

```sh
python3 -m infergrid compare --workers 11434 11435 --concurrency 4 --clients 4 8 10 --requests 100
```

Add `--routes workload adaptive` to compare the original cost estimate with one that updates as tokens arrive. The [routing guide](docs/routing.md) explains worker setup, progress estimation and the per-worker results.

## Measure gateway queue time

Start the local FIFO gateway in a separate terminal with Ollama already running.

```sh
python3 -m infergrid serve --concurrency 4
```

Run the same benchmark through the gateway from the repository root.

```sh
python3 -m infergrid benchmark --backend gateway --requests 100
```

Compare **Short p95** and **tok/s** with the direct run. **Q p95** shows time waiting for a gateway slot. See the [gateway guide](docs/gateway.md) for configuration, overload behavior and a matched comparison.

## Example results

The [CPU serving experiments](examples/serving/README.md) include 400 shared-document requests in two policy orders. Prefix routing changed throughput by −12.9% and +0.6% relative to adaptive routing. Its p95 completion latency was higher in both orders. The example deployments use adaptive routing. The prefix strategy remains available for experiments.

### Earlier native Ollama baseline

On a MacBook Air M5 with Qwen 2.5 0.5B, the run labeled eight slots delivered 25% more output tokens per second at ten clients. Median time to first text dropped by 360 ms, while the slowest requests took longer to finish at the 95th percentile.

| Ollama slots | Output tokens/s | Median time to first text | Median latency | p95 latency |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 356.2 | 571.3 ms | 797.1 ms | 1,501.0 ms |
| 8 | 446.3 | 211.5 ms | 444.0 ms | 1,733.5 ms |

Each row covers 100 mixed requests at ten clients from one sweep. Results can vary across runs and hardware.

## Project layout

| Path | Purpose |
| --- | --- |
| [infergrid/cli.py](infergrid/cli.py) | Command-line options and dispatch |
| [infergrid/backends/](infergrid/backends/) | Ollama and vLLM streaming clients, plus an optional llama.cpp CPU reference |
| [infergrid/benchmarks/](infergrid/benchmarks/) | Workloads, experiments, load tests and HTML reports |
| [infergrid/gateway/](infergrid/gateway/) | Streaming HTTP server, queue scheduling and worker routing |
| [infergrid/metrics.py](infergrid/metrics.py) | Latency percentiles, throughput and timing summaries |
| [deploy/](deploy/) | Kubernetes manifests, NVIDIA overlay, monitoring and optional worker scaling |
| [tests/](tests/) | Offline tests |
| [examples/cpu/](examples/cpu/) | Recorded CPU measurements and token trace |
| [docs/](docs/) | Experiment guides and interpretation |
| `results/` | Local experiment CSVs and benchmark reports, ignored by Git |

Read the [inference guide](docs/inference.md) for prefill, decoding, warm starts and request pairs. The [benchmarking guide](docs/benchmarking.md) explains concurrency, workloads and how to read the reports.

## Development

```sh
python3 -m infergrid --help
python3 -m unittest discover -s tests -v
```
