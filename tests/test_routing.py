"""Check atomic worker selection, clean-up, and admission-independent routing."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stderr
from io import StringIO
from threading import Barrier
import unittest

from infergrid.cli import parse_args
from infergrid.gateway.routing import Router


class RoutingTests(unittest.TestCase):
    def test_round_robin_cycles_even_if_first_worker_is_busy(self):
        router = Router([11434, 11435])
        with router.reserve(900):
            with router.reserve(50) as second:
                self.assertEqual(second.port, 11435)
            with router.reserve(10) as third:
                self.assertEqual((third.port, third.active_before, third.work_ns_before), (11434, 1, 900))

    def test_least_connections_skips_busy_worker(self):
        router = Router([11434, 11435], "least-connections")
        with router.reserve(900):
            for _ in range(4):
                with router.reserve(50) as assignment:
                    self.assertEqual(assignment.port, 11435)

    def test_workload_tracks_estimated_work_across_concurrent_calls(self):
        router = Router([11434, 11435], "workload")
        with ExitStack() as stack:
            assignments = [stack.enter_context(router.reserve(cost)) for cost in [500, 90, 80, 60]]
            self.assertEqual([a.port for a in assignments], [11434, 11435, 11435, 11435])
            self.assertEqual(assignments[-1].active_before, 2)
            self.assertEqual(assignments[-1].work_ns_before, 170)
        self.assertTrue(all(w["outstanding_ms"] == 0 for w in router.snapshot()["workers"]))

    def test_concurrent_selection_reserves_before_unlocking(self):
        router = Router([11434, 11435, 11436], "least-connections")
        gate = Barrier(13)

        def hold():
            with router.reserve(500_000):
                gate.wait(timeout=5)
                gate.wait(timeout=5)

        with ThreadPoolExecutor(12) as pool:
            tasks = [pool.submit(hold) for _ in range(12)]
            gate.wait(timeout=5)
            busy = router.snapshot()["workers"]
            gate.wait(timeout=5)
            for task in tasks:
                task.result()
        self.assertEqual([w["active"] for w in busy], [4, 4, 4])
        self.assertEqual([w["outstanding_ms"] for w in busy], [2, 2, 2])
        self.assertEqual([w["active"] for w in router.snapshot()["workers"]], [0, 0, 0])

    def test_error_restores_worker_accounting(self):
        router = Router([11434, 11435], "workload")
        with self.assertRaises(BrokenPipeError), router.reserve(1_000_000):
            raise BrokenPipeError
        worker = router.snapshot()["workers"][0]
        self.assertEqual((worker["active"], worker["outstanding_ms"], worker["assigned"]), (0, 0, 1))

    def test_invalid_workers_rejected_before_network_io(self):
        for argv in (["compare", "--workers", "11434"], ["serve", "--workers", "8080"],
                     ["serve", "--workers", "11435", "11435"], ["serve", "--workers", "0"],
                     ["serve", "--workers", "65536"], ["compare", "--policy", "fifo"]):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)
