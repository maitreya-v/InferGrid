import json
import socket
import unittest
from unittest.mock import patch

from infergrid.gateway.discovery import Monitor, resolve
from infergrid.gateway.routing import NoWorker, Router
from infergrid.gateway.scheduler import Scheduler
from infergrid.gateway.telemetry import Telemetry


class DiscoveryTests(unittest.TestCase):
    @patch("infergrid.gateway.discovery.socket.getaddrinfo")
    def test_dns_deduplicates_and_sorts(self, lookup):
        lookup.return_value = [(0, 0, 0, "", (f"10.0.0.{i}", 8000)) for i in (2, 1, 2)]
        self.assertEqual(resolve("workers:8000"), ("10.0.0.1:8000", "10.0.0.2:8000"))

    @patch("infergrid.gateway.discovery.available")
    @patch("infergrid.gateway.discovery.resolve")
    def test_service_changes_and_temporarily_unavailable_dns(self, lookup, available):
        router = Router(["workers:8000"])
        monitor = Monitor(router, "vllm", "Qwen", 5, "workers:8000")
        lookup.side_effect = [(8000, 8001), socket.gaierror(), (), (8001,)]
        available.side_effect = lambda worker, *_: worker == 8001
        for expected in [(8001,), (8001,), (), (8001,)]:
            monitor.refresh()
            self.assertEqual(router.ports, expected)
            if not expected:
                with self.assertRaises(NoWorker), router.reserve(4):
                    self.fail()

    def test_stream_drains_after_removal_and_does_not_pollute_replacement(self):
        router = Router([8000, 8001], "prefix")
        with router.reserve(10, output_limit=4, prompt="q"*128) as original:
            router.reconcile([8001])
            self.assertEqual(original.members, (8000, 8001))
            router.reconcile([8000, 8001])
            router.observe(original, json.dumps(dict(done=True, response="ok", eval_count=2)))
            with router.reserve(10, output_limit=4, prompt="q"*128, exclude={8001}) as other:
                self.assertEqual((other.port, other.prefix_tokens, other.active_before), (8000, 0, 0))
        self.assertEqual(router.snapshot()["workers"][0]["active"], 0)

    def test_cumulative_metrics(self):
        metrics = Telemetry()
        metrics.increment("budgeted")
        metrics.complete(event=dict(eval_count=8), latency=.5, first=.25, wait=0, budget=500, predicted=0)
        data = metrics.render(Scheduler(1, 2), Router()).decode()
        for sample in ('infergrid_ttft_seconds_bucket{le="0.1"} 0',
                       'infergrid_ttft_seconds_bucket{le="0.25"} 1',
                       'infergrid_ttft_seconds_bucket{le="+Inf"} 1',
                       'infergrid_ttft_seconds_count 1', 'infergrid_met_slo_total 1',
                       'infergrid_cache_observations_total 0', 'infergrid_output_tokens_total 8'):
            self.assertIn(sample, data)
