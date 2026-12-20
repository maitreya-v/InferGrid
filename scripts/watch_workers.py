"""Sample live gateway membership and estimated queued work until interrupted."""

import argparse
import csv
import json
from time import monotonic, sleep
from urllib.request import urlopen


def sample(state, elapsed):
    workers = state["workers"]
    return dict(seconds=round(elapsed, 1), ready=len(workers), active=state["active"],
                waiting=state["waiting"], pending_work_seconds=state["pending_work_seconds"],
                capacity=state.get("capacity"), limited=state.get("limited"),
                rejected=state["rejected"], expired=state["expired"],
                assigned=sum(w["assigned"] for w in workers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=38080)
    parser.add_argument("output")
    args = parser.parse_args()
    start = None
    with open(args.output, "x", newline="") as file:
        while True:
            try:
                with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                    data = json.load(response)
                now = monotonic()
                row = sample(data, now-start if start is not None else 0)
                if start is None:
                    start = now
                    writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
            except OSError:
                pass
            sleep(3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
