"""Request measurements, latency percentiles and throughput summaries."""

from dataclasses import dataclass
from math import floor
from statistics import median


@dataclass(frozen=True)
class Measurement:
    first_ns: int
    prompt_tokens: int
    cached_tokens: int | None
    output_tokens: int
    prefill_ms: float | None
    stop_reason: str
    slot_wait_ms: float | None = None  # CPU worker pool only
    gateway_queue_ms: float | None = None  # Admission wait, excluding Ollama's internal queue
    estimated_cost_ms: float | None = None
    worker_port: int | str | None = None
    worker_active_before: int | None = None
    worker_work_ms_before: float | None = None
    worker_static_ms_before: float | None = None
    decode_ms: float | None = None
    predicted_prefix_tokens: int | None = None
    worker_pool: tuple[int | str, ...] = ()


def percentile(values, p):
    """Linear interpolation between ordered samples. Empty groups have no latency."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lo = floor(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo])


def baseline(rows):
    """Single-client first-text latency for each class with successful samples."""
    return {kind: median(r["ttft_ms"] for r in rows if r["success"] and r["kind"] == kind)
            for kind in {r["kind"] for r in rows if r["success"]}}


def summarize(rows, reference):
    """Failures occupy wall time but contribute neither throughput nor latency samples."""
    wall_ms = max(r["end_ms"] for r in rows) - min(r["start_ms"] for r in rows)
    for r in rows:
        typical = reference.get(r["kind"])
        # This includes compute contention and cache effects as well as possible queueing.
        r["excess_ttft_ms"] = (max(0.0, r["ttft_ms"] - typical)
                               if r["success"] and typical is not None else None)
    summaries = []
    for kind in ["all", *sorted({r["kind"] for r in rows})]:
        group = rows if kind == "all" else [r for r in rows if r["kind"] == kind]
        ok = [r for r in group if r["success"]]
        outputs = sum(r["output_tokens"] for r in ok)
        stats = dict(clients=rows[0]["clients"], kind=kind, requests=len(group),
                     succeeded=len(ok), success_pct=100 * len(ok) / len(group),
                     wall_ms=wall_ms, output_tokens=outputs,
                     requests_per_s=len(ok) * 1000 / wall_ms if wall_ms else None,
                     tokens_per_s=outputs * 1000 / wall_ms if wall_ms else None)
        constrained = all(r.get("budget_ms") for r in group)
        met = sum(bool(r.get("met_slo")) for r in group) if constrained else None
        stats.update(met_slo=met, goodput=met * 1000 / wall_ms if constrained and wall_ms else None,
                     slo_pct=100 * met / len(group) if constrained else None,
                     rejected=sum(bool(r.get("rejected")) for r in group))
        cached = [r["cached_tokens"] for r in ok if r.get("cached_tokens") is not None]
        stats["mean_cached_tokens"] = sum(cached) / len(ok) if ok and len(cached) == len(ok) else None
        predicted = [r["predicted_prefix_tokens"] for r in ok if r.get("predicted_prefix_tokens") is not None]
        stats["mean_predicted_prefix_tokens"] = sum(predicted) / len(ok) if ok and len(predicted) == len(ok) else None
        for field in ("latency_ms", "ttft_ms", "excess_ttft_ms", "slot_wait_ms", "gateway_queue_ms"):
            samples = [r[field] for r in ok if r.get(field) is not None]
            for p in (50, 95, 99):
                stats[f"p{p}_{field}"] = percentile(samples, p) if len(samples) == len(ok) else None
        waits = [r["gateway_queue_ms"] for r in ok if r.get("gateway_queue_ms") is not None]
        stats["max_gateway_queue_ms"] = max(waits, default=None) if len(waits) == len(ok) else None
        summaries.append(stats)
    return summaries


def worker_stats(rows, ports):
    """Break down completed work by worker, using the same wall clock as the level."""
    wall_ms = max(r["end_ms"] for r in rows) - min(r["start_ms"] for r in rows)
    stats = []
    for port in ports:
        done = [r for r in rows if r["success"] and r["worker_port"] == port]
        tokens = sum(r["output_tokens"] for r in done)
        durations = [r["decode_ms"] for r in done if r.get("decode_ms") is not None]
        per_token = sum(durations) / tokens if tokens and len(durations) == len(done) else None
        stats.append(dict(clients=rows[0]["clients"], worker_port=port, completed=len(done),
                          decode_ms_per_token=per_token,
                          long_outputs=sum(r["kind"] == "decode" for r in done),
                          output_tokens=tokens, tokens_per_s=tokens * 1000 / wall_ms if wall_ms else None,
                          p95_latency_ms=percentile([r["latency_ms"] for r in done], 95)))
    return stats
