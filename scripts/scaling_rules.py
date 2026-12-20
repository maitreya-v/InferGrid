"""Build a promtool fixture directly from the KEDA manifest. Requires PyYAML."""

import json
from pathlib import Path

import yaml


def main():
    spec = yaml.safe_load(Path("deploy/base/kubernetes/autoscaling.yaml").read_text())["spec"]
    trigger, = spec["triggers"]
    if trigger["metricType"] != "AverageValue":
        raise ValueError("Expected one demand target per replica")
    config = trigger["metadata"]
    # Check the signal with the configured bounds, independently of HPA timing.
    expr = (f'clamp(ceil(({config["query"]}) / {config["threshold"]}), '
            f'{spec["minReplicaCount"]}, {spec["maxReplicaCount"]})')
    samples = {
        "active": "0 2 2 0+0x20",
        "waiting": "0 2 2 0+0x20",
        "limited_total": "0+0x10 10+0x12",
        "rejected_total": "0+0x23",
    }
    checks = [(0, 2), (10, 4), (45, 2), (60, 4), (100, 2)]
    test = dict(interval="5s",
                input_series=[dict(series='infergrid_' + name + '{job="infergrid"}', values=values)
                              for name, values in samples.items()],
                promql_expr_test=[dict(expr=expr, eval_time=f"{t}s", exp_samples=[dict(labels="{}", value=n)])
                                  for t, n in checks])
    print(json.dumps(dict(evaluation_interval="5s", tests=[test])))


if __name__ == "__main__":
    main()
