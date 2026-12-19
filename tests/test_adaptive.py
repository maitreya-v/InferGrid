"""Deterministic streaming progress and worker-specific routing checks."""

from contextlib import redirect_stderr
from io import StringIO
import json
import unittest
from unittest.mock import patch

from infergrid.cli import parse_args
from infergrid.gateway.routing import Router
from infergrid.gateway.scheduler import estimate_cost_ns


def reserve(router, limit):
    return router.reserve(estimate_cost_ns("test", limit), output_limit=limit)


def emit(router, assignment, **event):
    router.observe(assignment, json.dumps(event).encode() + b"\n")


class AdaptiveTests(unittest.TestCase):
    def test_nearly_complete_long_generation_changes_the_next_selection(self):
        for policy, expected_port in [("workload", 11435), ("adaptive", 11434)]:
            router = Router([11434, 11435], policy)
            with reserve(router, 100) as long, reserve(router, 25):
                emit(router, long, response="part", eval_count=94)
                with reserve(router, 8) as new:
                    self.assertEqual(new.port, expected_port)
                    if policy == "adaptive":
                        self.assertEqual(new.work_ns_before, 6 * 4_400_000)
                        self.assertEqual(new.static_ns_before, estimate_cost_ns("test", 100))

    def test_live_speed_excludes_first_text_delay_and_empty_events(self):
        router = Router(policy="adaptive")
        with reserve(router, 16) as job:
            with patch("infergrid.gateway.routing.perf_counter_ns",
                       side_effect=[0, 1_000_000_000, 1_030_000_000]):
                emit(router, job, done=False, response="")
                self.assertEqual(router.snapshot()["workers"][0]["remaining_tokens"], 16)
                emit(router, job, response="first")
                self.assertEqual(router.snapshot()["workers"][0]["outstanding_ms"], 66)
                emit(router, job, response="more", eval_count=4)
            state = router.snapshot()["workers"][0]
            self.assertEqual(state["remaining_tokens"], 12)
            # 30 ms for 3 more tokens. Blend 10 ms/token with the initial 4.4.
            self.assertAlmostEqual(state["outstanding_ms"], 12 * 7.2)

    def test_final_counts_calibrate_chunk_size_and_per_worker_speed(self):
        router = Router([11434, 11435], "adaptive")
        with reserve(router, 32) as first:
            for _ in range(8):
                emit(router, first, response="text")
            for _ in range(2):
                emit(router, first, done=True, eval_count=16, eval_duration=160_000_000)
            slow, other = router.snapshot()["workers"]
            self.assertEqual(slow["samples"], 1)
            self.assertEqual(slow["decode_ms_per_token"], 5.8)
            self.assertEqual(slow["tokens_per_chunk"], 1.25)
            self.assertEqual(slow["outstanding_ms"], 0)
            self.assertEqual(other["samples"], 0)
        with reserve(router, 16), reserve(router, 16) as second:
            self.assertEqual(second.port, 11434)
            with reserve(router, 4) as next_job:
                self.assertEqual(next_job.port, 11435)
            emit(router, second, response="partial")
            state = router.snapshot()["workers"][0]
            self.assertEqual(state["remaining_tokens"], 14.75)
            self.assertAlmostEqual(state["outstanding_ms"], 14.75 * 5.8)

    def test_unfinished_stream_has_positive_work_until_done(self):
        router = Router(policy="adaptive")
        with reserve(router, 1) as job:
            for data in (b"bad-json", b"[]", b'{"response":"a"}', b'{"response":"b"}'):
                router.observe(job, data)
            self.assertGreater(router.snapshot()["workers"][0]["outstanding_ms"], 0)
            emit(router, job, done=True, eval_count=1, eval_duration=0)
            state = router.snapshot()["workers"][0]
            self.assertEqual(state["outstanding_ms"], 0)
            self.assertEqual(state["samples"], 0)

    def test_failed_stream_does_not_erase_another_reservation(self):
        router = Router(policy="adaptive")
        with reserve(router, 16) as live:
            emit(router, live, response="x")
            before = router.snapshot()["workers"][0]["outstanding_ms"]
            with self.assertRaises(BrokenPipeError), reserve(router, 40) as broken:
                emit(router, broken, response="y")
                raise BrokenPipeError
            emit(router, broken, done=True, eval_count=2, eval_duration=1)
            state = router.snapshot()["workers"][0]
            self.assertEqual(state["outstanding_ms"], before)
            self.assertEqual(state["samples"], 0)
            self.assertEqual(state["active"], 1)
        self.assertEqual(router.snapshot()["workers"][0]["outstanding_ms"], 0)

    def test_compare_routes_validation(self):
        base = ["compare", "--workers", "11434", "11435", "--routes"]
        for args in [base + ["adaptive"], base + ["workload", "workload"],
                     ["compare", "--routes", "workload", "adaptive"]]:
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(args)
        args = parse_args(base + ["workload", "adaptive", "--reverse"])
        self.assertEqual(args.routes, ["workload", "adaptive"])
