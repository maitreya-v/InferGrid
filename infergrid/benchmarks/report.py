"""Build a fully offline report from the same rows written to the CSVs."""

from html import escape

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f6f7f4;color:#152b3a;font:15px/1.55 system-ui,sans-serif}
main{max-width:1080px;padding:36px 22px;margin:auto}
header{border-bottom:2px solid #152b3a;padding-bottom:18px}
small{font-weight:700;letter-spacing:.13em;color:#056656}
h1{font-size:clamp(26px,5vw,40px);line-height:1.2;letter-spacing:-.04em;margin:8px 0}
h2{font-size:21px;margin:28px 0 6px}
p{color:#425869;max-width:86ch;margin:7px 0 16px}
header p{margin:0}
.scroll{overflow-x:auto}
table{font-size:14px;width:100%;border-collapse:collapse;background:white;white-space:nowrap}
th,td{padding:10px 12px;text-align:right;border-bottom:1px solid #dce3e4;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left;font-weight:600}
thead{background:#e6edec}
tbody tr:hover{background:#ecf7f4}
details{margin-bottom:10px;background:white;border:1px solid #dce3e4}
summary{padding:12px 16px;cursor:pointer;font-weight:650}
details[open] summary{border-bottom:1px solid #dce3e4}
.chart{margin:14px 14px 18px;font:13px/1.6 ui-monospace,monospace}
.row{display:grid;grid-template-columns:106px 1fr 65px 65px;gap:8px;align-items:center;min-height:27px}
.row span:nth-last-child(-n+2){text-align:right}
.row:hover{background:#f2f6f7}
.axis{display:flex;justify-content:space-between}
.track{background:#f1f4f5;height:13px;position:relative}
i{display:inline-block;height:100%;vertical-align:middle}
.track i{position:absolute}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:#354c5a;font-size:14px;margin-bottom:12px}
.legend i{width:12px;height:12px;margin-right:6px;border-radius:2px}
.wait{background:#c46e18}.prefill{background:#4d73b4}.output{background:#098273}.error{background:#ba3547}
@media(max-width:610px){main{padding:18px 8px}.chart{margin:8px;font-size:11px}.row{grid-template-columns:87px 1fr 42px 42px;gap:4px}}
"""


def number(value):
    return "—" if value is None else f"{value:,.1f}"


def table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in rows)
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def worker_table(distribution):
    headers = ["Clients", "Worker", "Completed", "Long outputs", "Tokens", "Tok/s", "Decode ms/token", "p95 ms"]
    if "routing" in distribution[0]:
        headers.insert(1, "Routing")
    rows = []
    for entry in sorted(distribution, key=lambda r: r["clients"]):
        cells = [entry["clients"], entry["worker_port"], entry["completed"], entry["long_outputs"],
                 entry["output_tokens"], number(entry["tokens_per_s"]), number(entry["decode_ms_per_token"]),
                 number(entry["p95_latency_ms"])]
        if "routing" in entry:
            cells.insert(1, entry["routing"])
        rows.append(cells)
    return ("<h2>Worker distribution</h2><p>Completed requests by worker address. "
            "Tok/s uses elapsed time for the client level. Decode ms/token divides total worker decode time by output tokens. "
            "The long-output column counts requests with a 96-token cap.</p>" + table(headers, rows))


def timeline(rows):
    wall = max(r["end_ms"] for r in rows) or 1

    def bar(style, begin, end):
        return (f'<i class="{style}" style="left:{100*begin/wall:.5f}%;'
                f'width:{100*(end-begin)/wall:.5f}%"></i>')

    chart = [f'<div class="chart"><div class="row"><span>ID / kind</span>'
             f'<div class="axis"><span>0</span><span>{wall:,.0f} ms</span></div>'
             '<span>TTFT</span><span>Total</span></div>']
    for r in sorted(rows, key=lambda row: row["start_ms"]):
        start, first, end = r["start_ms"], r["first_ms"], r["end_ms"]
        if r["success"]:
            wait = r.get("gateway_queue_ms")
            acquired = start + (wait if wait is not None else r["slot_wait_ms"] or 0)
            marks = bar("wait", start, acquired) if acquired > start else ""
            marks += bar("prefill", acquired, first) + bar("output", first, end)
            tip = (f'Start {start:.1f} ms, first text {first:.1f} ms, finish {end:.1f} ms. '
                   f'{r["prompt_tokens"]} input, {r["output_tokens"]} output tokens.')
            if wait is not None:
                tip += f' Gateway queue {wait:.1f} ms.'
            if r.get("worker_port") is not None:
                tip += f' Worker {r["worker_port"]}.'
            if r.get("worker_static_ms_before") is not None and r.get("worker_work_ms_before") is not None:
                tip += (f' Work at dispatch {r["worker_work_ms_before"]:.1f} ms'
                        f' (original estimates {r["worker_static_ms_before"]:.1f} ms).')
            if r.get("estimated_cost_ms") is not None:
                tip += f' Estimated work {r["estimated_cost_ms"]:.1f} ms.'
            if r["slot_wait_ms"] is not None:
                tip += f' Wait for slot {r["slot_wait_ms"]:.1f} ms.'
        else:
            marks = bar("error", start, end)
            tip = r["error"]
        chart.append(f'<div class="row" title="{escape(tip)}">'
                     f'<span>{r["request"]:02} {escape(r["kind"])}</span>'
                     f'<div class="track">{marks}</div><span>{number(r["ttft_ms"])}</span>'
                     f'<span>{number(r["latency_ms"])}</span></div>')
    chart.append("</div>")
    return "".join(chart)


def render(config, records, summaries, distribution=()):
    cpu = config["backend"] == "cpu"
    slots = config["slots"] or "unspecified"
    source = f"CPU · {slots} configured slots" if cpu else f"Ollama · reported slots {slots}"
    if config["backend"] == "vllm":
        source = "vLLM · OpenAI streaming"
    totals = [s for s in summaries if s["kind"] == "all"]
    wait = "slot_wait_ms" if cpu else "excess_ttft_ms"
    label = "Wait p95" if cpu else "Extra TTFT p95"
    description = ("Wait measures time spent acquiring a CPU slot." if cpu else
                   "Extra TTFT is the increase over the median for the same request type with one client, "
                   "clamped at zero. Queueing, cache reuse and compute contention can all affect it.")
    gateway = config["backend"] == "gateway"
    if gateway:
        policy = config.get("policy", "fifo").upper()
        if config.get("aging_ms"):
            policy += f" ({config['aging_ms']} ms)"
        source = (f"{policy} gateway · {config['gateway_concurrency']} active · "
                  f"{config['gateway_queue_size']} waiting capacity · {config.get('engine', 'ollama')} slots {slots} (label)")
        if config.get("dynamic_workers"):
            source += f" · {config['routing']} · dynamic workers"
        elif len(config.get("workers", ())) > 1:
            source += f" · {config['routing']} · {len(config['workers'])} workers"
        wait, label = "gateway_queue_ms", "Queue p95"
        description = ("Queue p95 measures waiting inside InferGrid. Workers can also queue requests "
                       "after admission. The orange segment shows the measured duration aligned to "
                       "client dispatch, which precedes arrival at the gateway.")
    sections = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>InferGrid · Inference under load</title><style>{STYLE}</style></head><body><main>
<header><small>INFERGRID &nbsp; / &nbsp; LOAD TEST</small><h1>Inference under load</h1>
<p>{escape(config["model"])} · {escape(source)} · {escape(config["workload"])} workload ·
{config["requests"]} requests per level · seed {config["seed"]}</p></header>
<h2>Throughput and latency</h2>
<p>Times are in milliseconds. TTFT measures time to first text. The p95 column shows the
latency at the 95th percentile. Compare it with output tokens per second as clients increase.</p>"""]
    fields = ["success_pct", "requests_per_s", "tokens_per_s", "p50_latency_ms",
              "p95_latency_ms", "p99_latency_ms", "p95_ttft_ms", "p95_" + wait]
    sections.append(table(["Clients", "OK %", "Req/s", "Tok/s", "p50", "p95", "p99", "TTFT p95", label],
                          [[s["clients"], *(number(s[k]) for k in fields)] for s in totals]))
    sections.append(f"<p>{description} A dash means unavailable. Small samples give rough tail estimates.</p>")
    if config.get("slo_ms"):
        sections.append("<h2>Completion deadlines</h2><p>Goodput counts successful requests that finished "
                        "within budget per second. Rejections and errors count as misses. "
                        f"Short, prefill and decode budgets in ms are {escape(str(config['slo_ms']))}. "
                        f"Predictive admission is {'on' if config.get('predictive') else 'off'}.</p>")
        sections.append(table(["Clients", "On time", "SLO %", "Goodput (req/s)", "Rejected"],
                              [[s["clients"], s["met_slo"], number(s["slo_pct"]), number(s["goodput"]),
                                s["rejected"]] for s in totals]))
    if distribution and (config.get("dynamic_workers") or len(config.get("workers", ())) > 1):
        sections.append(worker_table(distribution))
    sections.append('<h2>Request timelines</h2><p>Each row starts at dispatch. Read across to see when '
                    'text first arrived and when the request finished. Each group uses its own time scale.</p>')
    legend = [("wait", "Waiting for CPU slot")] if cpu else []
    if gateway:
        legend.append(("wait", "Gateway queue"))
    legend += [("prefill", "Until first text"), ("output", "First text to finish")]
    if any(not r["success"] for r in records):
        legend.append(("error", "Failed request"))
    sections.append('<div class="legend">' + "".join(
        f'<span><i class="{style}"></i>{name}</span>' for style, name in legend) + "</div>")
    for s in reversed(totals):
        n = s["clients"]
        expanded = " open" if s is totals[-1] else ""
        sections.append(f'<details{expanded}><summary>{n} client{"s" if n != 1 else ""} · '
                        f'{s["succeeded"]}/{s["requests"]} completed · {number(s["wall_ms"])} ms</summary>')
        sections.append(timeline([r for r in records if r["clients"] == n]))
        sections.append(table(["Request type", "Completed", "TTFT p50", "TTFT p95", "Total p50", "Total p95"],
                              [[r["kind"], f'{r["succeeded"]}/{r["requests"]}',
                                *(number(r[k]) for k in ("p50_ttft_ms", "p95_ttft_ms",
                                                         "p50_latency_ms", "p95_latency_ms"))]
                               for r in summaries if r["clients"] == n and r["kind"] != "all"]))
        sections.append("</details>")
    sections.append("</main></body></html>")
    return "\n".join(sections)
