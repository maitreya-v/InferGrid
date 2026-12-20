"""Exercise FIFO scheduling and real HTTP streams over local socket pairs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, redirect_stdout
import csv
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from io import StringIO
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from infergrid.cli import main, parse_args
from infergrid.gateway.client import generate_via_gateway
from infergrid.gateway.scheduler import QueueFull, Scheduler
from infergrid.gateway.server import Handler
from infergrid.gateway.routing import Router
from infergrid.metrics import percentile


def await_queue(scheduler, depth):
    deadline = monotonic() + 3
    while scheduler.snapshot()["waiting"] != depth:
        if monotonic() > deadline:
            raise AssertionError(scheduler.snapshot())
        sleep(0.001)


class SchedulingTests(unittest.TestCase):
    def test_fifo_full_queue_and_exact_handoff_time(self):
        scheduler = Scheduler(1, 2)
        order = []

        def worker(label):
            with scheduler.slot() as wait_ns:
                order.append(label)
                return wait_ns

        with patch("infergrid.gateway.scheduler.perf_counter_ns", side_effect=[10, 20, 50, 90]), \
                ThreadPoolExecutor(2) as pool:
            with scheduler.slot() as wait:
                self.assertEqual(wait, 0)
                first = pool.submit(worker, 1)
                await_queue(scheduler, 1)
                second = pool.submit(worker, 2)
                await_queue(scheduler, 2)
                with self.assertRaises(QueueFull):
                    worker(3)
            self.assertEqual((first.result(), second.result()), (40, 70))
        self.assertEqual(order, [1, 2])
        self.assertEqual(scheduler.snapshot()["rejected"], 1)
        self.assertEqual(scheduler.snapshot()["active"], 0)

    def test_timeout_and_failure_return_capacity(self):
        scheduler = Scheduler(2, 1)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with scheduler.slot(), scheduler.slot():
                self.assertEqual(scheduler.snapshot()["active"], 2)
                with self.assertRaises(TimeoutError), scheduler.slot(timeout=0):
                    self.fail("Expired request admitted")
                self.assertEqual(scheduler.snapshot()["waiting"], 0)
                raise RuntimeError("failed")
        self.assertEqual(scheduler.snapshot()["active"], 0)
        self.assertEqual(scheduler.snapshot()["expired"], 1)

    def test_cli_validation(self):
        for args in (["serve", "--concurrency", "0"], ["serve", "--queue-size", "-1"],
                     ["serve", "--port", "11434"], ["benchmark", "--port", "8000"]):
            with self.subTest(args=args), \
                    patch("sys.stderr", StringIO()), self.assertRaises(SystemExit):
                parse_args(args)


class FakeOllama(BaseHTTPRequestHandler):
    def log_request(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.prompts.append(data)
        self.server.destinations.append(self.server.port)
        if data["prompt"] == "fail" or (data["prompt"] == "retry" and self.server.port == 11434):
            self.send_response(503)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"response":"Hello","done":false}\n')
        if data["prompt"] == "pause":
            self.server.resume.wait(3)
        if data["prompt"] == "truncate":
            return
        final = dict(response="!", done=True, prompt_eval_count=12, eval_count=2,
                     load_duration=0, prompt_eval_duration=1000, eval_duration=2000)
        self.wfile.write(json.dumps(final).encode() + b"\n")


class GatewayTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.server = SimpleNamespace(scheduler=Scheduler(1, 4), router=Router(), prompts=[],
                                      destinations=[], resume=Event())
        self.pool = stack.enter_context(ThreadPoolExecutor(16))
        stack.callback(self.server.resume.set)

        def serve(sock, handler, port):
            with sock:
                server = SimpleNamespace(**vars(self.server), port=port)
                handler(sock, ("127.0.0.1", 0), server)

        def connect(connection):
            handler = {8080: Handler, 11434: FakeOllama, 11435: FakeOllama}[connection.port]
            connection.sock, peer = socket.socketpair()
            connection.sock.settimeout(5)
            self.pool.submit(serve, peer, handler, connection.port)

        stack.enter_context(patch.object(HTTPConnection, "connect", connect))

    def request(self, method, path, body=None):
        with ExitStack() as stack:
            client = HTTPConnection("127.0.0.1", 8080)
            stack.callback(client.close)
            if body is None:
                client.request(method, path)
            else:
                client.request(method, path, json.dumps(body), {"Content-Type": "application/json"})
            response = stack.enter_context(client.getresponse())
            return response.status, json.load(response)

    def test_first_chunk_arrives_before_completion_and_second_request_waits(self):
        received = Event()
        first = self.pool.submit(generate_via_gateway, 8080, "pause", 16, lambda text: received.set())
        self.assertTrue(received.wait(2))
        self.assertFalse(first.done())
        second = self.pool.submit(generate_via_gateway, 8080, "next", 8)
        await_queue(self.server.scheduler, 1)
        status, state = self.request("GET", "/health")
        self.assertEqual((status, state["active"], state["waiting"]), (200, 1, 1))
        self.assertEqual(len(self.server.prompts), 1)
        self.server.resume.set()
        reply = first.result()
        self.assertEqual((reply.wait_ms, reply.settings.concurrency, reply.settings.queue_size), (0, 1, 4))
        reply = second.result()
        self.assertGreater(reply.wait_ms, 0)
        self.assertEqual(reply.observation.output_tokens, 2)
        self.assertEqual(self.server.prompts[1]["options"]["num_predict"], 8)

    def test_sjf_reorders_waiters_using_real_request_fields(self):
        self.server.scheduler = Scheduler(1, 3, "sjf")
        with self.server.scheduler.slot():
            futures = []
            for prompt, limit in (("long output", 96), ("long prompt" * 100, 16), ("short", 16)):
                futures.append(self.pool.submit(generate_via_gateway, 8080, prompt, limit))
                await_queue(self.server.scheduler, len(futures))
        replies = [f.result(timeout=3) for f in futures]
        self.assertEqual([p["prompt"] for p in self.server.prompts],
                         ["short", "long prompt" * 100, "long output"])
        self.assertEqual(replies[0].settings.policy, "sjf")
        self.assertGreater(replies[0].estimated_cost_ms, replies[1].estimated_cost_ms)

    def test_compare_matches_work_without_replaying_cached_prompts(self):
        @contextmanager
        def paired(concurrency, capacity, policy, aging_ms):
            self.server.scheduler = Scheduler(concurrency, capacity, policy, aging_ms)
            yield 8080

        with TemporaryDirectory() as tmp, patch("infergrid.cli.Path.cwd", return_value=Path(tmp)), \
                patch("infergrid.benchmarks.compare.temporary_gateway", paired), redirect_stdout(StringIO()):
            main(["compare", "--concurrency", "1", "--requests", "5", "--clients", "3",
                  "--aging-ms", "370", "--reverse"])
            root, = (Path(tmp) / "results/comparisons").glob("policies_*")
            with (root / "comparison.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["policy"] for r in rows], ["sjf-aging", "sjf", "fifo"])
            self.assertEqual(len(self.server.prompts), 18)
            original = None
            labels = set()
            for row in rows:
                policy = row["policy"]
                run = root / policy
                config = json.loads((run / "run.json").read_text())
                self.assertEqual(config["policy"], policy)
                self.assertEqual(config["aging_ms"], 370 if policy == "sjf-aging" else None)
                self.assertIn(policy.upper(), (run / "report.html").read_text())
                self.assertIn(f"{policy}/report.html", (root / "index.html").read_text())
                with (run / "requests.csv").open() as file:
                    requests = list(csv.DictReader(file))
                for r in requests:
                    self.assertTrue(r["label"].startswith(str(config["label_prefixes"][0])))
                    self.assertNotIn(r["label"], labels)
                    labels.add(r["label"])
                jobs = [(len(r["label"]), r["kind"], r["limit"], float(r["estimated_cost_ms"]))
                        for r in requests]
                if original is None:
                    original = jobs
                self.assertEqual(jobs, original)

    def test_adaptive_gateway_exposes_live_progress_and_preserves_text(self):
        self.server.scheduler = Scheduler(2, 3)
        self.server.router = Router([11434], "adaptive")
        arrived = Event()
        chunks = []

        def on_text(chunk):
            chunks.append(chunk)
            arrived.set()

        first = self.pool.submit(generate_via_gateway, 8080, "pause", 16, on_text)
        self.assertTrue(arrived.wait(2))
        _, status = self.request("GET", "/health")
        self.assertEqual(status["workers"][0]["remaining_tokens"], 15)
        second = generate_via_gateway(8080, "next", 8)
        self.assertEqual(second.worker_work_ms_before, 66)
        self.assertLess(second.worker_work_ms_before, second.worker_static_ms_before)
        self.server.resume.set()
        self.assertEqual(first.result().observation.output_tokens, 2)
        self.assertEqual(chunks, ["Hello", "!"])
        _, status = self.request("GET", "/health")
        self.assertEqual(status["workers"][0]["samples"], 2)

    def test_routing_keeps_stream_reserved_until_completion(self):
        self.server.scheduler = Scheduler(2, 3)
        self.server.router = Router([11434, 11435], "least-connections")
        arrived = Event()
        first = self.pool.submit(generate_via_gateway, 8080, "pause", 32, lambda _: arrived.set())
        self.assertTrue(arrived.wait(2))
        for _ in range(2):
            next_reply = generate_via_gateway(8080, "next", 16)
            self.assertEqual(next_reply.worker_port, 11435)
        _, state = self.request("GET", "/health")
        self.assertEqual(state["workers"][0]["active"], 1)
        self.assertEqual(state["routing"], "least-connections")
        self.server.resume.set()
        self.assertEqual(first.result().worker_port, 11434)
        self.assertEqual(self.server.destinations, [11434, 11435, 11435])

    def test_routing_comparison_warms_both_workers_and_records_destinations(self):
        @contextmanager
        def paired(concurrency, capacity, policy, aging_ms, workers, routing):
            self.server.scheduler = Scheduler(concurrency, capacity, policy, aging_ms)
            self.server.router = Router(workers, routing)
            yield 8080

        with TemporaryDirectory() as tmp, patch("infergrid.cli.Path.cwd", return_value=Path(tmp)), \
                patch("infergrid.benchmarks.compare.temporary_gateway", paired), redirect_stdout(StringIO()):
            main(["compare", "--workers", "11434", "11435", "--clients", "1", "4", "--requests", "10",
                  "--concurrency", "2", "--policy", "sjf-aging", "--reverse"])
            root, = (Path(tmp) / "results/comparisons").glob("routing_*")
            with (root / "comparison.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(r["policy"] == "sjf-aging" for r in rows))
            self.assertEqual(rows[3]["routing"], "round-robin")
            self.assertEqual(float(rows[3]["throughput_change_pct"]), 0)
            self.assertEqual(len(self.server.prompts), 88)
            self.assertIn("Worker distribution", (root / "index.html").read_text())
            with (root / "workers.csv").open() as file:
                self.assertEqual(sum(int(r["completed"]) for r in csv.DictReader(file)), 80)
            for index, name in enumerate(["adaptive", "workload", "least-connections", "round-robin"]):
                self.assertEqual(self.server.destinations[index*22:index*22+2], [11434, 11435])
                folder = root / name
                self.assertIn("Worker distribution", (folder / "report.html").read_text())
                with (folder / "workers.csv").open() as file:
                    workers = list(csv.DictReader(file))
                self.assertEqual(len(workers), 4)
                self.assertEqual(sum(int(w["completed"]) for w in workers), 20)
                with (folder / "requests.csv").open() as file:
                    jobs = list(csv.DictReader(file))
                self.assertEqual({r["worker_port"] for r in jobs}, {"11434", "11435"})
                self.assertTrue(all(int(r["worker_active_before"]) < 2 for r in jobs))

    def test_dynamic_benchmark_accepts_membership_changes_only(self):
        from infergrid.benchmarks.load import gateway_source, run_level
        from infergrid.benchmarks.workloads import workload
        args = parse_args(["benchmark", "--backend", "gateway", "--dynamic-workers"])
        with redirect_stdout(StringIO()):
            request = gateway_source(args)
        self.server.router.reconcile([11435])
        rows = run_level(request, workload(2, "mixed", 9, 0), 1)
        self.assertTrue(all(r["success"] and r["worker_pool"] == "11435" for r in rows))
        self.server.router = Router([11435], "adaptive")
        with self.assertRaisesRegex(RuntimeError, "settings changed"):
            request(workload(1, "mixed", 9, 0)[0])

    def test_bad_requests_and_overload_do_not_reach_ollama(self):
        for body in ([], {}, {"prompt": "unused", "keep_alive": 0},
                     {"prompt": "unused", "options": {"num_predict": True}},
                     {"prompt": "unused", "stream": False}):
            self.assertEqual(self.request("POST", "/api/generate", body)[0], 400)
        self.server.scheduler = Scheduler(1, 0)
        with self.server.scheduler.slot(), self.assertRaisesRegex(RuntimeError, "429"):
            generate_via_gateway(8080, "full", 8)
        self.assertEqual(self.server.prompts, [])

    def test_fail_over_once_before_headers_never_after_stream_start(self):
        self.server.router = Router([11434, 11435])
        reply = generate_via_gateway(8080, "retry", 8)
        self.assertEqual(reply.worker_port, 11435)
        self.assertEqual(self.server.destinations, [11434, 11435])
        with self.assertRaisesRegex(RuntimeError, "before"):
            generate_via_gateway(8080, "truncate", 8)
        self.assertEqual(self.server.destinations, [11434, 11435, 11434])
        self.assertEqual(self.server.scheduler.snapshot()["active"], 0)

    def test_no_workers_not_ready_and_capacity_recovers(self):
        self.server.router.reconcile([])
        self.assertEqual(self.request("GET", "/ready")[0], 503)
        with self.assertRaisesRegex(RuntimeError, "503"):
            generate_via_gateway(8080, "next", 8)
        self.server.router.reconcile([11435])
        self.assertEqual(self.request("GET", "/ready")[0], 200)
        self.assertEqual(generate_via_gateway(8080, "next", 8).worker_port, 11435)

    def test_observe_via_gateway_shows_routing_and_live_text(self):
        with redirect_stdout(StringIO()) as out:
            main(["observe", "--backend", "gateway", "--port", "8080", "test generation"])
        self.assertIn("Hello!", out.getvalue())
        self.assertIn("round-robin · worker 11434 · queue 0.0 ms", out.getvalue())
        self.assertEqual(self.server.prompts[0]["prompt"], "test generation")

    def test_direct_and_gateway_use_identical_inputs(self):
        from infergrid.backends.ollama import generate
        generate("Compare outputs", 23)
        generate_via_gateway(8080, "Compare outputs", 23)
        self.assertEqual(self.server.prompts[0], self.server.prompts[1])

    def test_upstream_errors_do_not_wedge_the_gateway(self):
        for prompt, message in (("fail", "502"), ("truncate", "before")):
            with self.assertRaisesRegex(RuntimeError, message):
                generate_via_gateway(8080, prompt, 16)
        self.assertEqual(generate_via_gateway(8080, "again", 16).observation.output_tokens, 2)

    def test_benchmark_records_queue_times_and_excludes_warmup(self):
        with TemporaryDirectory() as tmp, patch("infergrid.cli.Path.cwd", return_value=Path(tmp)), \
                redirect_stdout(StringIO()) as out:
            main(["benchmark", "--backend", "gateway", "--clients", "1", "3", "--requests", "5"])
            directory, = (Path(tmp) / "results/benchmarks").glob("gateway_*")
            self.assertEqual(len(self.server.prompts), 11)
            self.assertIn("Short p95", out.getvalue())
            self.assertEqual(json.loads((directory / "run.json").read_text())["gateway_concurrency"], 1)
            with (directory / "requests.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 10)
            for row in rows:
                self.assertLessEqual(float(row["gateway_queue_ms"]), float(row["ttft_ms"]))
                self.assertEqual(row["slot_wait_ms"], "")
            with (directory / "summary.csv").open() as file:
                waits = [float(r["gateway_queue_ms"]) for r in rows if r["clients"] == "1"]
                first_level = next(csv.DictReader(file))
                self.assertEqual(float(first_level["p95_gateway_queue_ms"]), percentile(waits, 95))
                self.assertEqual(float(first_level["max_gateway_queue_ms"]), max(waits))
            self.assertIn("Queue p95", (directory / "report.html").read_text())
