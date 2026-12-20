# What changed under load?

[Watch the 18-second replay](demo.mp4). The animation uses the recorded client timeline from [bursts.csv](bursts.csv). Each horizontal line represents one request. The queue interval uses the gateway's measured wait duration aligned to the client send time. The blue interval includes transport, model loading and any waiting inside the engine. It cannot isolate prefill compute.

## Does cache awareness improve throughput?

![Forward and reverse routing benchmarks](routing.png)

We used Qwen2.5 0.5B on two local Ollama CPU processes with two parallel slots each, four clients and four gateway slots. All 600 requests completed. The [first sweep](forward.csv) ran adaptive, prefix and calibrated in that order. The [second](reverse.csv) reversed them. Each policy received 100 requests per sweep.

| Route | Forward tokens/s | Reverse tokens/s | Forward p95 latency | Reverse p95 latency |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 73.1 | 34.5 | 2.27 s | 3.96 s |
| Prefix | 66.8 | 45.2 | 2.54 s | 3.54 s |
| Calibrated | 61.2 | 61.4 | 2.03 s | 2.96 s |

Calibrated routing had the lowest p95 in both sweeps. It lost 16.3% throughput against adaptive in the first sweep and gained 77.9% in the second. The first strategy ran fastest both times. The runs share hardware and do not isolate thermal effects or background load. Two sweeps do not establish a general throughput advantage. Adaptive remains the demo default.

With two idle native workers, reproduce from the repository root.

```sh
python3 -m infergrid compare --workers 11434 11435 --routes adaptive prefix calibrated --workload shared --clients 4 --concurrency 4 --slots 2 --requests 100
python3 -m infergrid compare --workers 11434 11435 --routes adaptive prefix calibrated --workload shared --clients 4 --concurrency 4 --slots 2 --requests 100 --reverse
```

## Open-loop arrivals

The replay client schedules arrivals independently of earlier completions. It uses synthetic support tickets, code generation, incident summaries and classification prompts. Targets of 1500, 5000, 3500 and 1000 ms respectively are test inputs. The time budget begins at planned arrival for the report and at gateway receipt for admission. The client records both dispatch and planned times to expose generator lag. Goodput counts completed requests within target per wall-clock second. Client drops, HTTP 429s and stream errors are reported separately. Only successful calls enter latency percentiles.

```sh
python3 -m infergrid replay --port 18080 --requests 40 --burst 1 --rate 1
python3 -m infergrid replay --port 18080 --requests 40 --burst 8 --rate 4
```

| Scenario | Completed | Within target | HTTP 429 | Successful p95 |
| --- | ---: | ---: | ---: | ---: |
| [One request per second](steady.csv) | 40/40 | 40 | 0 | 1.09 s |
| [Five bursts of eight](bursts.csv) | 40/40 | 1 | 0 | 28.18 s |
| [Two bursts of sixteen, small queue](overload.csv) | 7/32 | 4 | 25 | 5.16 s |

The video shows the slow first burst run. It had no controlled warm-up and the machine was also being used for Docker testing during this session. In [four additional runs](warm.csv) we created a fresh gateway per run, warmed each worker with a four-token request and repeated the same seeded traffic. With predictive admission off, on, on and off, 36, 32, 31 and 30 requests met target. No requests were rejected in those runs. Neither the initial slowdown nor the difference between runs can be attributed to one cause from these measurements.

The overload test changed both traffic and admission settings. The lower p95 excludes the 25 rejected requests. Neither run dropped arrivals at the client. Use separate shells for the small-queue test.

```sh
python3 -m infergrid serve --port 18081 --workers 11434 11435 --concurrency 2 --queue-size 4 --policy fair --routing adaptive
python3 -m infergrid replay --port 18081 --requests 32 --burst 16 --rate 16 --inflight 24
```

## Containers with unequal capacity

The Docker smoke test ran eight mixed requests each at two and four clients, using two and one CPUs respectively for workers A and B. [Worker measurements](docker.csv) show the adaptive router sent 11 of 16 requests to A. The [first run](docker-initial.csv) produced 8.3 and 7.1 tokens/s with overlapping traffic. The [repeat](docker-repeat.csv) produced 10.8 and 10.7 tokens/s. Both completed all 16 requests. At four clients, gateway queue p95 was zero on both runs while first-text p95 was 18.74 and 6.13 seconds. The gateway admitted requests promptly, but cannot separate worker queueing from model execution using those measurements. These small runs check functionality. The workload and CPU limits differ from the native shared-prompt comparison.

The [updated Compose run](docker-tuned.csv) matched generation threads to the CPU limits, used one slot per worker and limited gateway queue time to 2.5 seconds. [Each worker](docker-tuned-workers.csv) completed eight requests. All five containers passed health checks and Grafana accepted all 25 dashboard queries.

| Clients | Original repeat, tokens/s | Updated, tokens/s | Original median latency | Updated median latency |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 10.8 | 39.9 | 3.06 s | 0.52 s |
| 4 | 10.7 | 37.0 | 7.13 s | 2.69 s |

Each row covers eight requests and 208 output tokens per configuration. The runs occurred at different times and several settings changed together. These small samples cannot establish which change helped or predict sustained throughput.

To rebuild the charts and video, install Pillow and imageio-ffmpeg in an isolated Python environment and run `python examples/traffic/render.py`. They are optional dependencies for the demo only.

## Kubernetes scale-out

![Observed worker count and cumulative queue-limit rejections during scale-out and recovery](recovery.png)

On one local kind node, KEDA 2.21.0 scaled a CPU deployment running Qwen2.5 0.5B. Both trials scheduled the same 60 bursts of 24 arrivals at two-second intervals with at most 24 outstanding requests. The updated gateway used one slot per ready worker up to four, one generation thread per pod and a 1.2-second queue limit. The autoscaler also considered recent rejections.

| Outcome | [Original](cluster-requests.csv) | [Updated](cluster-tuned.csv) |
| --- | ---: | ---: |
| Scheduled | 1,440 | 1,440 |
| Skipped at the client | 1,385 | 316 |
| Sent to the gateway | 55 | 1,124 |
| Completed | 22 | 133 |
| Within target, among completions | 0 | 60 |
| HTTP 429 | 0 | 991 |
| HTTP 503 | 33 | 0 |
| Successful p95 | 130.88 s | 9.44 s |
| Output tokens/s | 2.60 | 28.98 |

The [updated timeline](scale-tuned.csv) first showed four ready workers at 39.1 seconds and returned to two at 213.4 seconds, relative to the first health poll. Workers 3 and 4 completed 26 and 27 measured requests. After scale-in the gateway confirmed two slots and generated another response. The three separate generation checks are excluded from the replay totals. The timeline's assigned count sums only current workers, so it drops when workers leave.

The gateway limited 991 calls at the queue deadline. These appear in the timeline's `limited` column, separately from full-queue rejections. Only 9.2% of scheduled requests completed and 4.2% met their targets. Faster rejection freed client slots for later arrivals. The latency comparison only includes completions, and the two runs admitted different mixes of requests. The experiment verifies scaling and recovery under overload. It cannot isolate a speedup from scaling alone.

### Original run

![Ready workers and queue depth during scale-out](scaling.png)

One local kind node ran the CPU base deployment with KEDA 2.21.0. The gateway used EDF and adaptive routing with four active slots and a 64-position queue. Each pod had a single Ollama slot. After the initial two workers were ready, the generator scheduled 24 arrivals every two seconds for two minutes. The client limited outstanding calls to 24.

- KEDA requested four pods. The [sampled timeline](scale.csv) first showed four ready workers 47.2 seconds after the first health check. The initial two were visible at 3.0 seconds. The scaled workers served five and four measured requests respectively.
- Of 1,440 scheduled arrivals, 1,385 never left the client. Of the 55 HTTP calls sent, 22 succeeded and 33 returned HTTP 503. The gateway recorded 33 queue expirations. No call met its target. Successful-request p95 was 130.88 seconds. See the [request log](cluster-requests.csv) with worker addresses replaced by labels.
- The timeline includes an initial observation and a separate four-token check while the last streams drained. The latter completed on a new worker after 34.82 seconds of queueing. Neither observation appears in the 55 measured calls.
- All replicas shared a single machine. More ready replicas did not raise the four-request gateway limit. This run demonstrates discovery and overload behavior. It cannot establish a throughput improvement from adding workers.

The original stress test returned nonzero on replay errors and removed its cluster. The updated runner saves the timeline and attempts a final generation even after a replay failure. See the [deployment guide](../../docs/deployment.md#disposable-scale-out-test).
