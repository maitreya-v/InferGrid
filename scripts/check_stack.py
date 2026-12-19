"""Exercise a running local gateway and all provisioned dashboard queries."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def read(port, path, body=None):
    payload = json.dumps(body).encode() if body else None
    req = Request(f"http://127.0.0.1:{port}{path}", payload, {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", type=int, default=8080)
    parser.add_argument("--grafana", type=int, default=3000)
    parser.add_argument("--min-workers", type=int, default=2)
    args = parser.parse_args()
    state = json.loads(read(args.gateway, "/ready"))
    if state["ready_workers"] < args.min_workers:
        raise SystemExit(f"Too few workers ready: {state}")
    lines = read(args.gateway, "/api/generate", {"prompt": "Say hello.", "options": {"num_predict": 16}})
    events = [json.loads(line) for line in lines.splitlines() if line]
    if not events or not events[-1].get("done") or not any(e.get("response") for e in events):
        raise SystemExit("Incomplete generation")
    print(f"{state['ready_workers']} workers ready, {events[-1]['eval_count']} output tokens")

    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / "deploy/base/monitoring/dashboards/infergrid.json").read_text())
    actual = json.loads(read(args.grafana, "/api/dashboards/uid/infergrid"))["dashboard"]
    def queries(dashboard):
        return [t["expr"] for panel in dashboard["panels"] for t in panel["targets"]]

    if queries(actual) != queries(expected):
        raise SystemExit("Provisioned dashboard differs from the repository")

    def query(expr):
        path = "/api/datasources/proxy/uid/infergrid-prom/api/v1/query?" + urlencode({"query": expr})
        result = json.loads(read(args.grafana, path))
        if result["status"] != "success":
            raise SystemExit(f"Query failed: {expr}")
        return result["data"]["result"]

    deadline = monotonic() + 30
    while not any(float(r["value"][1]) >= 1 for r in query('infergrid_completed_total{job="infergrid"}')):
        if monotonic() >= deadline:
            raise SystemExit("No completed requests found in Prometheus after 30 seconds")
        sleep(1)
    for expr in queries(actual):
        query(expr)
    print(f"Grafana served {len(actual['panels'])} panels and accepted {len(queries(actual))} queries")


if __name__ == "__main__":
    main()
