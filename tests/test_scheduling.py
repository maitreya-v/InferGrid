"""Policy choices at exact queue ages, independent of OS thread timing."""

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import unittest
from unittest.mock import patch

from infergrid.benchmarks.compare import comparison_rows
from infergrid.cli import parse_args
from infergrid.gateway.scheduler import Scheduler, estimate_cost_ns
from infergrid.gateway.server import temporary_gateway
from tests.test_gateway import await_queue


class PolicyTests(unittest.TestCase):
    def order(self, policy, arrivals, releases):
        scheduler = Scheduler(1, len(arrivals), policy, aging_ms=100)
        order = []

        def worker(index, cost):
            with scheduler.slot(cost_ns=cost) as wait_ns:
                order.append(index)
                return wait_ns

        times = [t for t, cost in arrivals] + releases
        with patch("infergrid.gateway.scheduler.perf_counter_ns",
                   side_effect=[t * 1_000_000 for t in times]), ThreadPoolExecutor(len(arrivals)) as pool:
            with scheduler.slot():
                tasks = []
                for index, (_, cost) in enumerate(arrivals):
                    tasks.append(pool.submit(worker, index, cost))
                    await_queue(scheduler, index + 1)
            for task in tasks:
                task.result(timeout=3)
            for position, index in enumerate(order):
                self.assertEqual(tasks[index].result(), (releases[position] - arrivals[index][0]) * 1_000_000)
        self.assertEqual(scheduler.snapshot()["active"], 0)
        return order

    def test_fifo_ignores_cost_and_sjf_keeps_ties_stable(self):
        jobs = [(0, 100), (1, 12), (2, 12), (3, 40)]
        releases = [10, 20, 30, 40]
        self.assertEqual(self.order("fifo", jobs, releases), [0, 1, 2, 3])
        self.assertEqual(self.order("sjf", jobs, releases), [1, 2, 3, 0])

    def test_aging_promotes_before_threshold(self):
        jobs = [(0, 100), (60, 40)]
        self.assertEqual(self.order("sjf-aging", jobs, [61, 70]), [0, 1])
        self.assertEqual(self.order("sjf", jobs, [61, 70]), [1, 0])

    def test_aging_recomputes_when_each_slot_opens(self):
        # First the cheapest wins. At the next release the oldest has aged out.
        jobs = [(0, 1000), (80, 1), (85, 2)]
        self.assertEqual(self.order("sjf-aging", jobs, [90, 100, 110]), [1, 0, 2])

    def test_fully_aged_tickets_keep_arrival_order(self):
        jobs = [(0, 500), (1, 300), (99, 1)]
        self.assertEqual(self.order("sjf-aging", jobs, [101, 102, 103]), [0, 1, 2])

    def test_timeout_does_not_consume_future_slot(self):
        for policy in ("sjf", "sjf-aging"):
            scheduler = Scheduler(1, 1, policy)
            with scheduler.slot():
                with self.assertRaises(TimeoutError), scheduler.slot(timeout=0, cost_ns=100):
                    self.fail("Expired request admitted")
            with scheduler.slot(cost_ns=10) as wait:
                self.assertEqual(wait, 0)

    def test_cost_uses_prompt_size_and_cap(self):
        self.assertEqual(estimate_cost_ns("abcd", 1), 4_510_000)
        self.assertGreater(estimate_cost_ns("abcde", 1), estimate_cost_ns("abcd", 1))
        self.assertGreater(estimate_cost_ns("abcd", 2), estimate_cost_ns("abcd", 1))
        self.assertEqual(estimate_cost_ns("a", 1), estimate_cost_ns("b", 1))

    def test_cli_rejects_invalid_policy_settings(self):
        for args in (["serve", "--policy", "other"], ["serve", "--aging-ms", "3"],
                     ["compare", "--aging-ms", "0"], ["compare", "--queue-size", "-1"],
                     ["compare", "--clients", "10", "--requests", "9"]):
            with self.subTest(args=args), patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                parse_args(args)

    @patch("infergrid.gateway.server.Gateway")
    def test_temporary_gateway_shuts_down_after_failed_sweep(self, factory):
        gateway = factory.return_value.__enter__.return_value
        gateway.server_port = 45678
        with self.assertRaisesRegex(RuntimeError, "warmup"):
            with temporary_gateway(4, 64, "sjf-aging", 750) as port:
                self.assertEqual(port, 45678)
                raise RuntimeError("warmup failed")
        factory.assert_called_once_with(0, 4, 64, "sjf-aging", 750)
        gateway.serve_forever.assert_called_once()
        gateway.shutdown.assert_called_once()
        factory.return_value.__exit__.assert_called_once()

    def test_comparison_uses_fifo_even_in_reverse_and_suppresses_failed_deltas(self):
        def stats(rate, latency, ok):
            return [dict(clients=8, kind="all", succeeded=ok, requests=100, tokens_per_s=rate,
                         p95_gateway_queue_ms=10, max_gateway_queue_ms=20),
                    dict(clients=8, kind="short", p95_latency_ms=latency)]
        rows = comparison_rows({"sjf-aging": stats(90, 60, 99), "sjf": stats(110, 50, 100),
                                "fifo": stats(100, 100, 100)})
        self.assertIsNone(rows[0]["throughput_change_pct"])
        self.assertIsNone(rows[0]["short_change_pct"])
        self.assertAlmostEqual(rows[1]["throughput_change_pct"], 10)
        self.assertAlmostEqual(rows[1]["short_change_pct"], -50)
