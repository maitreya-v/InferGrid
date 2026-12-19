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

## Completion targets and predictive admission

```sh
python3 -m infergrid compare --concurrency 2 --clients 6 --requests 100 --slo-ms 800 1800 2600
python3 -m infergrid serve --policy edf --predictive --concurrency 2
```

With targets, scheduling comparisons use FIFO and earliest deadline first (EDF). The three budgets in milliseconds apply to short, prefill-heavy and decode-heavy requests respectively. Uniform requests use the short budget. Shared documents use the prefill budget. Set the same options on `benchmark --backend gateway` to test a persistent server. Direct engine benchmarks use the targets for reporting only.

For API clients, send the optional `X-InferGrid-Deadline-Ms` header with a relative **completion** budget of 1 to 600000 ms. EDF runs the earliest absolute deadline next and preserves arrival order on ties. Unbudgeted requests run after budgeted ones. Running generations cannot be interrupted.

With `--predictive`, the gateway forecasts when a candidate would finish from active slot estimates, queue order and predicted generation cost. It returns HTTP 429 with retry guidance when the request appears infeasible at arrival or slot handoff. The estimate uses the original Qwen cost model, so validate it for your hardware before enabling it. The gateway measures from admission processing. The client includes the network round trip in its deadline check.

Goodput is successful requests completed on time divided by total elapsed seconds. The compliance denominator includes every attempted request, including errors and rejections. A sweep with any failed requests saves the reports and exits nonzero. This is a closed-loop test. Fast rejections can change the offered rate, so compare rejected counts and compliance alongside goodput.
