"""Prometheus text exposition with bounded labels and cumulative histograms."""

from threading import Lock


class Telemetry:
    limits = (.01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60)

    def __init__(self):
        self.lock = Lock()
        self.counts = dict(completed=0, errors=0, retries=0, output_tokens=0,
                           budgeted=0, met_slo=0, predicted_prefix_tokens=0, cached_tokens=0,
                           cache_observations=0, cancelled=0, rate_limited=0)
        self.histograms = {key: [0] * (len(self.limits) + 2) for key in ("ttft", "latency", "queue")}

    def increment(self, name):
        with self.lock:
            self.counts[name] += 1

    def complete(self, *, event, latency, first, wait, budget, predicted):
        with self.lock:
            self.counts["completed"] += 1
            self.counts["output_tokens"] += event["eval_count"]
            self.counts["predicted_prefix_tokens"] += predicted
            if type(event.get("prompt_eval_cached_count")) is int:
                self.counts["cached_tokens"] += event["prompt_eval_cached_count"]
                self.counts["cache_observations"] += 1
            if budget and latency <= budget / 1000:
                self.counts["met_slo"] += 1
            for key, value in (("ttft", first), ("latency", latency), ("queue", wait)):
                hist = self.histograms[key]
                for i, upper in enumerate(self.limits):
                    hist[i] += int(value <= upper)
                hist[-2] += 1
                hist[-1] += value

    def render(self, scheduler, router):
        lines = []

        def describe(name, kind, help_text):
            lines.extend([f"# HELP infergrid_{name} {help_text}", f"# TYPE infergrid_{name} {kind}"])

        state = scheduler.snapshot()
        for key in ("waiting", "active", "concurrency", "capacity", "queue_size", "pending_work_seconds"):
            describe(key, "gauge", "Gateway " + key.replace("_", " ") + ".")
            lines.append(f"infergrid_{key} {state[key]}")
        for key in ("rejected", "expired", "infeasible", "limited"):
            describe(key + "_total", "counter", "Scheduler requests " + key + ".")
            lines.append(f"infergrid_{key}_total {state[key]}")
        workers = router.snapshot()["workers"]
        describe("ready_workers", "gauge", "Workers currently eligible for routing.")
        lines.append(f"infergrid_ready_workers {len(workers)}")
        for key, name in (("active", "active"), ("outstanding_ms", "outstanding_seconds"),
                          ("assigned", "assigned_total")):
            describe("worker_" + name, "counter" if key == "assigned" else "gauge",
                     "Worker " + name.replace("_", " ") + ".")
            for worker in workers:
                value = worker[key] / 1000 if key == "outstanding_ms" else worker[key]
                lines.append(f'infergrid_worker_{name}{{worker="{worker["port"]}"}} {value}')
        with self.lock:
            for key, value in self.counts.items():
                describe(key + "_total", "counter", "Gateway " + key.replace("_", " ") + ".")
                lines.append(f"infergrid_{key}_total {value}")
            for key, hist in self.histograms.items():
                name = f"infergrid_{key}_seconds"
                describe(key + "_seconds", "histogram", f"Gateway {key} for completed streams.")
                for upper, count in zip((*self.limits, "+Inf"), hist):
                    lines.append(f'{name}_bucket{{le="{upper}"}} {count}')
                lines.append(f"{name}_count {hist[-2]}")
                lines.append(f"{name}_sum {hist[-1]}")
        return ("\n".join(lines) + "\n").encode()
