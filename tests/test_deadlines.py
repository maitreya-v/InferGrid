"""Deadline scheduling, rejection at entry and handoff, and SLO accounting."""

from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

from infergrid.gateway.scheduler import Infeasible, Scheduler
from infergrid.metrics import summarize
from tests.test_gateway import await_queue


class DeadlineTests(unittest.TestCase):
    def test_order_uses_absolute_deadlines_and_unbudgeted_runs_last(self):
        scheduler = Scheduler(1, 4, "edf")
        order = []

        def work(i, budget):
            with scheduler.slot(budget_ms=budget):
                order.append(i)

        with patch("infergrid.gateway.scheduler.perf_counter_ns",
                   side_effect=[i * 10**6 for i in [0, 10, 50, 60, 70, 80, 90, 100]]), ThreadPoolExecutor(4) as pool:
            with scheduler.slot():
                tasks = []
                for i, ms in enumerate([None, 100, 80, 30]):
                    tasks.append(pool.submit(work, i, ms))
                    await_queue(scheduler, i + 1)
            for task in tasks:
                task.result()
        self.assertEqual(order, [3, 1, 2, 0])

    def test_impossible_deadlines_never_occupy_capacity(self):
        scheduler = Scheduler(1, 2, "edf", predictive=True)
        with self.assertRaises(Infeasible), scheduler.slot(cost_ns=100_000_000, budget_ms=20):
            self.fail()
        with scheduler.slot(cost_ns=1_000_000_000):
            with self.assertRaises(Infeasible), scheduler.slot(cost_ns=1_000_000, budget_ms=100):
                self.fail()
        state = scheduler.snapshot()
        self.assertEqual((state["active"], state["waiting"], state["infeasible"]), (0, 0, 2))

    def test_expired_handoff_releases_next_waiter(self):
        scheduler = Scheduler(1, 3, "edf", predictive=True)
        def work(budget):
            with scheduler.slot(cost_ns=1_000_000, budget_ms=budget) as waited:
                return waited

        with patch("infergrid.gateway.scheduler.perf_counter_ns",
                   side_effect=[i * 10**6 for i in [0, 1, 2, 100, 100]]), ThreadPoolExecutor(2) as pool:
            with scheduler.slot():
                expired = pool.submit(work, 50)
                await_queue(scheduler, 1)
                valid = pool.submit(work, 200)
                await_queue(scheduler, 2)
            with self.assertRaises(Infeasible):
                expired.result()
            self.assertEqual(valid.result(), 98_000_000)
        self.assertEqual(scheduler.snapshot()["active"], 0)

    def test_goodput_uses_elapsed_time_and_counts_all_offered_requests(self):
        rows = [dict(clients=3, kind="short", start_ms=0, end_ms=end, latency_ms=end,
                     ttft_ms=10, output_tokens=2, success=ok, rejected=not ok, budget_ms=500,
                     met_slo=ok and end <= 500)
                for end, ok in [(500, True), (1000, True), (1, False)]]
        total = summarize(rows, {})[0]
        self.assertEqual((total["goodput"], total["succeeded"], total["rejected"]), (1, 2, 1))
        self.assertAlmostEqual(total["slo_pct"], 100 / 3)
