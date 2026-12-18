# Scheduling short and long requests

At ten clients and four active slots, 59 of 60 short requests waited in the FIFO gateway during a local Qwen 2.5 0.5B run. The median short request spent 74% of its end-to-end time in the queue. The scheduling experiment asks whether changing who goes next improves short-request latency without sacrificing throughput or delaying long requests excessively.

## Run the comparison

Leave Ollama running. From the repository root, run the following for a server configured with four parallel slots.

```sh
python3 -m infergrid compare --concurrency 4 --slots 4 --clients 4 8 10 --requests 100
```

InferGrid starts a temporary gateway on a free loopback port for each policy. Each gateway handles one warm-up and the same seeded workload before shutting down. An existing gateway on port 8080 can stay running. Keep other traffic off Ollama for the duration.

This command runs 900 measured requests. Each policy sees 60 short requests, 20 long prompts and 20 long outputs at each client count. Four clients provide a control with little or no waiting. Eight and ten clients give the scheduler a choice of waiting requests. The concurrent arrival order can vary even with a fixed seed.

### Check prompt reuse

An earlier four-slot comparison replayed identical prompts across policies. At ten clients, Ollama reported 443 of 444 input tokens cached for every long prompt in the two later sweeps, versus 28–31 tokens for FIFO. This gave the later sweeps less prompt processing to do.

InferGrid now assigns each policy and client level a distinct six-digit prefix for its request labels. The seed still fixes the workload order. Prefixes are sampled afresh for each comparison and recorded in each policy's `run.json`. A shared prompt template can still generate cache hits. Inspect **Cached** for the average number of input tokens reused per successful request. A dash means some or all counts were unavailable.

With four clients and four active slots, a zero in **Queue max** for all three policies means the scheduler had no opportunity to reorder requests. Treat performance differences at that level as evidence of other effects. Repeat in reverse order to check for changes due to caching, temperature or other activity.

```sh
python3 -m infergrid compare --concurrency 4 --slots 4 --clients 4 8 10 --requests 100 --reverse
```

The `--slots` flag records an Ollama setting. The `--concurrency` flag sets the gateway limit. Omit `--slots` if the server setting is unknown.

## How the gateway chooses

A free slot admits a request immediately. When a slot opens with requests waiting, the [scheduler](../infergrid/gateway/scheduler.py) chooses one. It never interrupts ongoing generation. Equal scores preserve queue order.

| Policy | Selection when a slot opens | Main tradeoff |
| --- | --- | --- |
| `fifo` | Earliest arrival | A long job ahead of a short job can delay it. |
| `sjf` | Smallest estimated cost | A stream of cheaper arrivals can repeatedly bypass an expensive job. |
| `sjf-aging` | Smallest cost after discounting time already spent waiting | Long jobs gain priority with age, which limits how often short jobs can jump ahead. |

The gateway estimates work from the prompt and output cap before calling Ollama. It has no access to the benchmark class or the eventual output length.

```text
estimated input tokens = ceil(prompt characters / 4)
estimated cost in ms = 0.11 × estimated input tokens + 4.4 × output cap
aging score = estimated cost × max(0, 1 − wait in ms / aging interval in ms)
```

The [length experiment](inference.md) measured about 43 ms of extra prefill for 385 additional input tokens and 212 ms of extra decode time for 48 additional output tokens. The coefficients approximate these marginal costs. Four characters per token is a rough English-text estimate. Other languages, early stopping, prompt caching and hardware can all change the ranking. Use the score to rank expected work. It excludes waiting time and other sources of latency.

The default aging interval is 750 ms, close to the observed 750.9 ms FIFO queue p95 at ten clients. A job estimated at 400 ms that has waited 675 ms scores 40 ms, so it moves ahead of a new job costing 70 ms. At 750 ms the score reaches zero. Fully aged jobs go in arrival order. Actual waits can exceed the interval if all slots are busy or older jobs are still waiting. The [gateway timeout](gateway.md) still applies.

Use `--aging-ms 1500` on the comparison command to slow down the priority increase. To serve one policy continuously on a separate port, run the following.

```sh
python3 -m infergrid serve --port 8081 --policy sjf-aging --concurrency 4 --aging-ms 750
```

## Read the results

Open the printed `index.html` under `results/comparisons/`. The same table is saved as `comparison.csv`. Each policy has its own HTML timelines, settings and per-request CSV with `estimated_cost_ms` and `gateway_queue_ms`.

1. Compare completion counts first. The report hides relative changes if either run dropped requests.
2. Look for a negative **Δ short** and a steady or positive **Δ rate** versus FIFO. These compare short-request p95 and overall output tokens per second, respectively.
3. Check **Prefill p95** and **Decode p95**. These are end-to-end latencies for long prompts and long outputs, respectively. **Queue max** shows the longest wait among successful requests.
4. Check whether the same tradeoff appears in the reverse run. With 20 samples per long-request class, a single slow request can affect the tail substantially.
