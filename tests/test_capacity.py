from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from threading import Event
import unittest
from unittest.mock import patch

from infergrid.cli import thread_counts
from infergrid.gateway.routing import NoWorker, Router
from infergrid.gateway.scheduler import Scheduler, WaitLimit
from infergrid.gateway.server import Gateway, temporary_gateway
from infergrid.gateway.telemetry import Telemetry
from tests.test_gateway import await_queue


class CapacityTests(unittest.TestCase):
    def test_resize_wakes_waiters_and_drains_on_scale_in(self):
        scheduler = Scheduler(4, 10)
        scheduler.resize(1)
        started, resume = Event(), Event()

        def work():
            with scheduler.slot():
                started.set()
                resume.wait(3)

        with ThreadPoolExecutor(2) as pool:
            with scheduler.slot():
                queued = pool.submit(work)
                await_queue(scheduler, 1)
                scheduler.resize(2)
                self.assertTrue(started.wait(2))
                scheduler.resize(1)
                self.assertEqual(scheduler.snapshot()["active"], 2)
                next_job = pool.submit(work)
                await_queue(scheduler, 1)
                resume.set()
                queued.result(timeout=2)
                self.assertEqual(scheduler.snapshot()["waiting"], 1)
            next_job.result(timeout=2)
        self.assertEqual(scheduler.snapshot()["active"], 0)

    def test_limit_applies_during_wait_without_waiting_for_handoff(self):
        s = Scheduler(1, 2, max_queue_ms=10)
        with s.slot():
            with self.assertRaises(WaitLimit), s.slot():
                self.fail()
        self.assertEqual((s.snapshot()["limited"], s.snapshot()["expired"]), (1, 0))
        data = Telemetry().render(s, Router())
        self.assertIn(b"infergrid_limited_total 1", data)

    def test_handoff_race_does_not_admit_expired_ticket(self):
        s = Scheduler(1, 2, max_queue_ms=5000)
        def work():
            with s.slot(budget_ms=1000):
                self.fail("admitted expired ticket")
        with patch("infergrid.gateway.scheduler.perf_counter_ns") as clock, ThreadPoolExecutor(1) as pool:
            clock.return_value = 1
            with s.slot():
                queued = pool.submit(work)
                await_queue(s, 1)
                clock.return_value = 1_000_000_001
            with self.assertRaises(WaitLimit):
                queued.result(timeout=2)
        self.assertEqual(s.snapshot()["active"], 0)
        self.assertEqual(s.snapshot()["limited"], 1)

    def test_per_worker_reservation_limit_and_membership(self):
        with Gateway(0, 4, 4, workers=(11434,11435), worker_slots=1) as g:
            self.assertEqual(g.scheduler.capacity, 2)
            with g.router.reserve(1), g.router.reserve(1):
                with self.assertRaises(NoWorker), g.router.reserve(1):
                    self.fail()
            g.router.reconcile([])
            self.assertEqual(g.scheduler.capacity, 0)
            g.router.reconcile([11434,11435,11436])
            self.assertEqual(g.scheduler.capacity, 3)

    def test_thread_map_validation(self):
        self.assertEqual(thread_counts("worker-a:11434=2,11435=1"), {"worker-a:11434":2,11435:1})
        for options in [dict(cpu_threads=0), dict(cpu_threads={11435:1}),
                        dict(worker_slots=0), dict(cpu_threads=1, engine="vllm"),
                        dict(worker_slots=1, pools=[("other",[11435])])]:
            with self.assertRaises(ValueError):
                Gateway(0, 2, 4, **options)

    def test_client_cannot_set_threads(self):
        with temporary_gateway(1, 0, "fifo", 750, cpu_threads=1) as port:
            client = HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                client.request("POST", "/api/generate", json.dumps(dict(prompt="hi", options=dict(num_thread=4))),
                               {"Content-Type":"application/json"})
                with client.getresponse() as response:
                    self.assertEqual(response.status, 400)
            finally:
                client.close()

    def test_live_health_checks_expand_and_shrink_admission(self):
        from contextlib import ExitStack
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Worker(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                models = [{"name":"qwen2.5:0.5b"}] if self.server.ready else []
                self.wfile.write(json.dumps({"models":models}).encode())

            def log_request(self, *args):
                pass

        with ExitStack() as stack:
            workers = []
            for i in range(4):
                worker = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Worker))
                worker.ready = i < 2
                thread = Thread(target=worker.serve_forever, args=(.01,))
                thread.start()
                stack.callback(thread.join)
                stack.callback(worker.shutdown)
                workers.append(worker)
            ports = [w.server_port for w in workers]
            with Gateway(0, 4, 8, workers=ports, worker_slots=1, health_interval=1) as gateway:
                for count in (2, 4, 2, 0, 2):
                    for i, w in enumerate(workers):
                        w.ready = i < count
                    gateway.pools.monitors[0].refresh()
                    self.assertEqual(gateway.router.ports, tuple(ports[:count]))
                    self.assertEqual(gateway.scheduler.snapshot()["capacity"], count)
