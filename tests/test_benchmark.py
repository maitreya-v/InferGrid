"""Offline tests for the load generator, metrics, and reports."""

import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from time import perf_counter_ns
import unittest
from unittest.mock import patch

from infergrid.backends.ollama import Observation
from infergrid.benchmarks import load, workloads
from infergrid import metrics
from infergrid.cli import parse_args
from infergrid.benchmarks.report import render
from infergrid.backends.cpu import SlotPool


def sample(job):
    return metrics.Measurement(perf_counter_ns(), 56, None, job.limit, 12, "length")


def row(start, end, first, tokens, kind="short"):
    return dict(clients=2, kind=kind, start_ms=start, end_ms=end, latency_ms=end - start,
                ttft_ms=first, success=first is not None, output_tokens=tokens, slot_wait_ms=None)


class WorkloadTests(unittest.TestCase):
    def test_same_mix_and_order_unique_labels(self):
        jobs = workloads.workload(20, "mixed", 42, 0)
        other = workloads.workload(20, "mixed", 42, 1)
        self.assertEqual([j.kind for j in jobs], [j.kind for j in other])
        self.assertEqual(len(set(j.prompt for j in jobs + other)), 40)
        self.assertCountEqual([j.kind for j in jobs], ["short"] * 12 + ["decode"] * 4 + ["prefill"] * 4)
        for j in jobs:
            self.assertEqual(j.limit, 96 if j.kind == "decode" else 16)
            self.assertEqual("boat" in j.prompt, j.kind == "prefill")

    def test_uniform_matches_pair_output_limit(self):
        self.assertTrue(all(j.limit == 32 for j in workloads.workload(10, "uniform", 0, 0)))

    def test_invalid_load_rejected_before_contacting_server(self):
        for args in (["--requests", "0"], ["--clients", "2", "2"], ["--slots", "0"],
                     ["--clients", "10", "--requests", "4"], ["--clients", "-1"]):
            with self.subTest(args=args), patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                parse_args(["benchmark", *args])

    def test_concurrency_is_real_and_bounded(self):
        gate = Barrier(3)
        lock = Lock()
        active = peak = 0

        def run(job):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(active, peak)
            if job.number <= 3:
                gate.wait(timeout=3)
            with lock:
                active -= 1
            return sample(job)

        rows = load.run_level(run, workloads.workload(7, "mixed", 2, 0), 3)
        self.assertEqual(peak, 3)
        self.assertEqual(len(rows), 7)
        self.assertEqual(min(r["start_ms"] for r in rows), 0)
        for r in rows:
            self.assertLessEqual(r["start_ms"], r["first_ms"])
            self.assertLessEqual(r["first_ms"], r["end_ms"])
            self.assertAlmostEqual(r["first_ms"] - r["start_ms"], r["ttft_ms"])

    def test_ollama_first_chunk_and_actual_output_count(self):
        def stream(prompt, limit, on_text):
            on_text("one")
            on_text(" two")
            return Observation(56, 10, 2, 1, 3, 5, 4, 9, "stop")

        with patch.object(load, "generate", stream), patch.object(load, "perf_counter_ns", return_value=99) as clock:
            result = load.ollama_request(workloads.Request(1, "short", 5))
        clock.assert_called_once()
        self.assertEqual((result.first_ns, result.output_tokens), (99, 2))
        self.assertIsNone(result.slot_wait_ms)


class MetricTests(unittest.TestCase):
    def test_cache_average_distinguishes_zero_from_unknown_and_excludes_failures(self):
        rows = [row(0, 80, 10, 4), row(0, 90, 20, 4), row(0, 100, None, None)]
        rows[0]["cached_tokens"] = 0
        self.assertIsNone(metrics.summarize(rows, {})[0]["mean_cached_tokens"])
        rows[1]["cached_tokens"] = 30
        self.assertEqual(metrics.summarize(rows, {})[0]["mean_cached_tokens"], 15)

    def test_percentile_interpolation(self):
        self.assertIsNone(metrics.percentile([], 99))
        self.assertEqual(metrics.percentile([10], 95), 10)
        self.assertEqual(metrics.percentile([100, 0, 90], 50), 90)
        self.assertAlmostEqual(metrics.percentile([0, 100], 95), 95)
        self.assertAlmostEqual(metrics.percentile([0, 100], 99), 99)

    def test_throughput_uses_wall_time_including_failures(self):
        rows = [row(0, 100, 10, 9), row(0, 160, 30, 7), row(100, 200, None, None)]
        stats = metrics.summarize(rows, {})[0]
        self.assertEqual(stats["tokens_per_s"], 80)
        self.assertEqual(stats["requests_per_s"], 10)
        self.assertAlmostEqual(stats["success_pct"], 200 / 3)
        self.assertEqual(stats["p50_latency_ms"], 130)
        self.assertEqual(stats["p50_ttft_ms"], 20)
        self.assertIsNone(stats["p95_excess_ttft_ms"])

    def test_excess_ttft_matches_class_and_clamps_at_zero(self):
        base = metrics.baseline([row(0, 80, 10, 4), row(0, 90, 20, 4), row(0, 150, 70, 4, "prefill")])
        rows = [row(0, 90, 40, 8), row(0, 100, 60, 8, "prefill")]
        stats = metrics.summarize(rows, base)
        self.assertEqual([r["excess_ttft_ms"] for r in rows], [25, 0])
        self.assertIsNone(stats[0]["p95_slot_wait_ms"])
        self.assertEqual(len(stats), 3)

    def test_all_failures_reported_and_escaped(self):
        def failed(job):
            raise TimeoutError("<timeout>")

        rows = load.run_level(failed, workloads.workload(3, "mixed", 1, 0), 2)
        stats = metrics.summarize(rows, {})
        self.assertEqual(stats[0]["success_pct"], 0)
        self.assertEqual(stats[0]["tokens_per_s"], 0)
        self.assertIsNone(stats[0]["p99_latency_ms"])
        config = dict(backend="ollama", slots=None, model="test", workload="mixed", requests=3, seed=1)
        html = render(config, rows, stats)
        self.assertIn("&lt;timeout&gt;", html)
        self.assertNotIn("<timeout>", html)


class SlotPoolTests(unittest.TestCase):
    def test_older_request_gets_released_slot_before_new_client(self):
        pool = SlotPool(["slot"])
        active = pool.reserve().result(timeout=1)
        first = pool.reserve()
        second = pool.reserve()
        self.assertFalse(first.done())
        pool.release(active)
        newcomer = pool.reserve()
        self.assertTrue(first.done())
        self.assertFalse(second.done())
        self.assertFalse(newcomer.done())
        pool.release(first.result())
        self.assertTrue(second.done())
        self.assertFalse(newcomer.done())
        pool.release(second.result())
        self.assertEqual(newcomer.result(timeout=1), "slot")

    def test_failure_returns_context_to_pool(self):
        def failed(prompt, limit):
            raise RuntimeError("generation failed")

        pool = SlotPool([failed])
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            pool(workloads.Request(1, "short", 1000))
        self.assertIs(pool.reserve().result(timeout=1), failed)


class CommandTests(unittest.TestCase):
    def test_csv_and_report_cover_each_attempt_and_preserve_config(self):
        args = parse_args(["benchmark", "--clients", "3", "1", "--requests", "5", "--slots", "2"])
        with TemporaryDirectory() as temp, patch("sys.stdout", StringIO()):
            folder = Path(temp) / "trial"
            self.assertTrue(load.execute(args, sample, folder))
            config = json.loads((folder / "run.json").read_text())
            self.assertEqual(config["clients"], [1, 3])
            self.assertEqual(config["slots"], 2)
            with (folder / "requests.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(r["slot_wait_ms"] == "" for r in rows))
            with (folder / "summary.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
            report = (folder / "report.html").read_text()
            self.assertEqual(report.count('class="track"'), 10)
            self.assertEqual(report.count("<details"), 2)
            with self.assertRaises(FileExistsError):
                load.execute(args, sample, folder)


if __name__ == "__main__":
    unittest.main()
