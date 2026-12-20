"""Open-loop traffic with bounded client concurrency and explicit missed arrivals."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
import json
from random import Random
from threading import BoundedSemaphore
from time import monotonic, perf_counter_ns, sleep

from ..backends.ollama import read_stream
from ..metrics import percentile


def scenario(count, rate, burst, seed):
    rng = Random(seed)
    for i in range(count):
        tenant, kind, cap, target, prompt = rng.choice([
            ("helpdesk", "support", 32, 1500, "A parcel is two days late. Write a brief, empathetic reply."),
            ("engineering", "code", 96, 5000, "Write a Python function to deduplicate a list in order. Include a test."),
            ("operations", "summary", 48, 3500, "Summarize this incident. " + " ".join(
                f"At 14:{j:02d}, queue depth was {j*(20-j)} and {2+j//6} workers were ready."
                for j in range(20))),
            ("helpdesk", "classify", 12, 1000, "Label this ticket as billing or delivery. I was charged twice.")
        ])
        yield i + 1, (i // burst) * burst / rate, tenant, kind, cap, target, f"Case {seed}-{i}. {prompt}"


def send(port, start, job, slots):
    number, offset, tenant, kind, cap, target, prompt = job
    row = dict(number=number, tenant=tenant, kind=kind, target_ms=target, due_ms=round(offset*1000, 3),
               sent_ms=None, status="client_drop", worker=None, queue_ms=None, first_ms=None,
               end_ms=None, output_tokens=0, met_target=False)
    if slots is None:
        return row
    client = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        row["sent_ms"] = round((monotonic()-start)*1000, 3)
        body = json.dumps(dict(prompt=prompt, options=dict(num_predict=cap)))
        started = perf_counter_ns()
        client.request("POST", "/api/generate", body, {"Content-Type": "application/json",
                       "X-InferGrid-Tenant": tenant, "X-InferGrid-Deadline-Ms": str(target)})
        with client.getresponse() as response:
            row["status"] = str(response.status)
            if response.status == 200:
                row["worker"] = response.getheader("X-InferGrid-Worker")
                row["queue_ms"] = int(response.getheader("X-InferGrid-Queue-Ns")) / 1e6

                def on_text(_):
                    if row["first_ms"] is None:
                        row["first_ms"] = round((monotonic()-start)*1000, 3)

                obs = read_stream(response, started, on_text, timings=False)
                row["output_tokens"] = obs.output_tokens
    except (OSError, HTTPException, ValueError, RuntimeError, TypeError, AttributeError):
        row["status"] = "stream_error"
    finally:
        row["end_ms"] = round((monotonic()-start)*1000, 3)
        row["met_target"] = row["status"] == "200" and row["end_ms"] - row["due_ms"] <= target
        client.close()
        slots.release()
    return row


def summary(rows):
    ok = [r for r in rows if r["status"] == "200"]
    elapsed = max(r["end_ms"] or r["due_ms"] for r in rows) / 1000
    drops = sum(r["status"] == "client_drop" for r in rows)
    return dict(offered=len(rows), sent=len(rows)-drops, completed=len(ok), rejected=sum(r["status"] == "429" for r in rows),
                client_drops=drops, http_503=sum(r["status"] == "503" for r in rows),
                errors=sum(r["status"] not in ("200", "429", "client_drop") for r in rows),
                p95_ms=percentile([r["end_ms"]-r["due_ms"] for r in ok], 95),
                met_target=sum(r["met_target"] for r in rows),
                goodput=sum(r["met_target"] for r in rows)/elapsed if elapsed else 0,
                tokens_per_s=sum(r["output_tokens"] for r in ok)/elapsed if elapsed else 0)


def run(args, root):
    jobs = list(scenario(args.requests, args.rate, args.burst, args.seed))
    slots = BoundedSemaphore(args.inflight)
    pending = []
    with ThreadPoolExecutor(args.inflight) as pool:
        start = monotonic()
        for job in jobs:
            sleep(max(0, start + job[1] - monotonic()))
            if slots.acquire(blocking=False):
                pending.append(pool.submit(send, args.port, start, job, slots))
            else:
                pending.append(send(args.port, start, job, None))
    rows = [f if isinstance(f, dict) else f.result() for f in pending]
    output = root / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    with (output / "requests.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    stats = summary(rows)
    (output / "summary.json").write_text(json.dumps(dict(config=vars(args), results=stats), indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Replay saved to {output}")
    if stats["errors"] or not stats["completed"]:
        raise RuntimeError(f"{stats['completed']} of {stats['sent']} sent calls completed, "
                           f"{stats['errors']} errors including {stats['http_503']} HTTP 503s, "
                           f"{stats['client_drops']} unsent arrivals")

    return stats
