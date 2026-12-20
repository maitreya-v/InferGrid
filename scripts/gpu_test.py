"""Check an already deployed, isolated InferGrid GPU cluster without changing its resources."""

import argparse
from contextlib import contextmanager
import json
from math import isfinite
from pathlib import Path
import re
import selectors
import subprocess
from time import monotonic, sleep
from urllib.request import urlopen
from uuid import uuid4

from infergrid.gateway.client import generate_via_gateway


def transfer_metrics(text):
    totals = dict(transfers=0, bytes=0, failures=0)
    names = {"vllm:nixl_xfer_time_seconds_count": "transfers", "vllm:nixl_bytes_transferred_sum": "bytes",
             "vllm:nixl_num_failed_transfers_total": "failures", "vllm:nixl_num_failed_transfers": "failures"}
    for line in text.splitlines():
        match = re.fullmatch(r'([^ {]+)(?:\{.*\})?\s+(\S+)(?:\s+.*)?', line)
        if match and match[1] in names:
            value = float(match[2])
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid NIXL counter")
            totals[names[match[1]]] += value
    return totals


def check_transfer(before, after):
    delta = {key: after[key] - value for key, value in before.items()}
    if delta["transfers"] <= 0 or delta["bytes"] <= 0 or delta["failures"] != 0:
        raise RuntimeError(f"Unverified NIXL handoff, metric changes {delta}")
    return delta


def gpu_pods(data):
    pods = {}
    for pod in data["items"]:
        status = pod.get("status", {})
        ready = any(c["type"] == "Ready" and c["status"] == "True" for c in status.get("conditions", []))
        if not ready or pod["metadata"].get("deletionTimestamp"):
            continue
        gpu = sum(int(c.get("resources", {}).get("limits", {}).get("nvidia.com/gpu", 0))
                  for c in pod["spec"]["containers"])
        if gpu < 1:
            raise RuntimeError("Expected NVIDIA GPU resource limits on every serving pod")
        pods[status["podIP"] + ":8000"] = pod["metadata"]["name"]
    return pods


@contextmanager
def forward(command):
    with subprocess.Popen([*command, "port-forward", "--address", "127.0.0.1", "service/gateway", ":8080"],
                          stdout=subprocess.PIPE, text=True) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if not selector.select(timeout=30):
                    raise RuntimeError("Gateway port forwarding timed out")
                match = re.search(r"127\.0\.0\.1:(\d+) ->", proc.stdout.readline())
                if not match:
                    raise RuntimeError("Gateway port forwarding failed")
            yield int(match[1])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--mode", choices=["replicas", "split"], required=True)
    args = parser.parse_args()
    command = ["kubectl", "--context", args.context, "-n", "infergrid"]

    def read(*cmd):
        return subprocess.check_output([*command, *cmd], text=True, timeout=30)

    def pods(label):
        return gpu_pods(json.loads(read("get", "pods", "-l", f"app={label}", "-o", "json")))

    decoders = pods("worker")
    split = args.mode == "split"
    if len(decoders) != (1 if split else 2) or len(pods("producer")) != int(split):
        raise RuntimeError("Unexpected pool sizes. Check pod readiness and the selected profile.")

    def metrics():
        decoder = next(iter(decoders.values()))
        path = f"/api/v1/namespaces/infergrid/pods/{decoder}:8000/proxy/metrics"
        return transfer_metrics(read("get", "--raw", path))

    with forward(command) as port:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            state = json.load(response)
        if (state["engine"] != "vllm" or bool(state.get("prefill_worker")) != split
                or {w["port"] for w in state["workers"]} != set(decoders)):
            raise RuntimeError("Gateway membership or serving profile differs from the ready pods")
        before = metrics() if split else None
        served = set()
        run = uuid4().hex
        for i in range(4):
            prompt = f"Trial {run}-{i}. " + "Traffic went up and a worker joined. " * 32 + "Summarize briefly."
            reply = generate_via_gateway(port, prompt, 24)
            if reply.observation.output_tokens < 1:
                raise RuntimeError("No output")
            served.add(reply.worker_port)
        if served != set(decoders) or decoders != pods("worker"):
            raise RuntimeError("Worker membership changed or a replica did not serve any traffic")
        result = dict(mode=args.mode, generations=4, serving_workers=len(served))
        if split:
            end = monotonic() + 30
            while True:
                after = metrics()
                if after["bytes"] > before["bytes"] or monotonic() >= end:
                    break
                sleep(1)
            result.update(check_transfer(before, after))
    root = Path("results/gpu")
    root.mkdir(exist_ok=True, parents=True)
    (root / f"{args.mode}-{run}.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
