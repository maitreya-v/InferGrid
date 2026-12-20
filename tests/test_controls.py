from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from threading import Event
import unittest
from unittest.mock import patch

from infergrid.gateway.controls import Cancellation, Cancelled, Controls
from infergrid.gateway.pools import parse_pool
from infergrid.gateway.prefix import PrefillHistory
from infergrid.gateway.routing import Router
from infergrid.gateway.scheduler import Scheduler
from infergrid.gateway.server import Gateway, temporary_gateway
from tests.test_gateway import FakeOllama, await_queue
from http.server import ThreadingHTTPServer
from threading import Thread


class ControlTests(unittest.TestCase):
    def test_feedback_and_missing_data(self):
        history = PrefillHistory()
        history.learn(dict(prompt_eval_count=100, prompt_eval_duration=22000000), 90)
        self.assertEqual(history.samples, 0)
        history.learn(dict(prompt_eval_count=100, prompt_eval_cached_count=0,
                           prompt_eval_duration=22000000), 90)
        self.assertEqual(history.confidence, .75)
        self.assertEqual(history.estimate(100, 100), 3437500)
        router = Router((8000, 8001), "calibrated")
        with router.reserve(1, output_limit=16, prompt="x"*128) as job:
            router.observe(job, dict(response="hi", done=True, eval_count=16, eval_duration=16000000))
        with router.reserve(1, output_limit=16, prompt="y"*128) as other:
            self.assertEqual(job.port, other.port)

    def test_rate_limits_are_bounded_and_refill(self):
        buckets = Controls(2, capacity=2)
        with patch("infergrid.gateway.controls.monotonic", side_effect=[0, 0, 0, 0, 0, .5, 2]):
            self.assertEqual([buckets.allow(k) for k in "aaabcac"],
                             [True, True, False, True, False, True, True])

    def test_fair_rotation_and_cancel(self):
        scheduler = Scheduler(1, 5, "fair")
        order = []
        def run(name, token=None):
            with scheduler.slot(tenant=name[0], cancel=token):
                order.append(name)
        with ThreadPoolExecutor(5) as pool:
            with scheduler.slot():
                token = Cancellation()
                cancelled = pool.submit(run, "c0", token)
                await_queue(scheduler, 1)
                token.stop()
                with self.assertRaises(Cancelled):
                    cancelled.result(timeout=1)
                for n, name in enumerate(["a1", "a2", "b1", "b2"], 1):
                    pool.submit(run, name)
                    await_queue(scheduler, n)
        self.assertEqual(order, ["a1", "b1", "a2", "b2"])
        self.assertEqual(scheduler.snapshot()["active"], 0)

    def test_invalid_pools(self):
        for pool in ["x=11434", "qwen2.5:0.5b=11435"]:
            with self.assertRaises(ValueError):
                Gateway(0, 1, 1, pools=[parse_pool(pool)])

    def test_live_cancel_and_model_selection(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama) as worker:
            worker.port = worker.server_port
            worker.prompts, worker.destinations, worker.resume = [], [], Event()
            thread = Thread(target=worker.serve_forever, args=(.02,))
            thread.start()
            try:
                with temporary_gateway(1, 2, "fifo", 750, pools=[("extra", (worker.port,))]) as port:
                    def send(path, data, tenant="test"):
                        client = HTTPConnection("127.0.0.1", port, timeout=3)
                        client.request("POST", path, json.dumps(data), {
                            "Content-Type": "application/json", "X-InferGrid-Request-Id": "a"*32,
                            "X-InferGrid-Tenant": tenant})
                        response = client.getresponse()
                        client.close()
                        return response
                    job = dict(prompt="pause", model="extra")
                    with send("/api/generate", job) as stream:
                        self.assertEqual(stream.status, 200)
                        self.assertIn(b"Hello", stream.readline())
                        self.assertEqual(worker.prompts[0]["model"], "extra")
                        with send("/api/generate", job) as duplicate:
                            self.assertEqual(duplicate.status, 409)
                        with send("/api/cancel", {}, "other") as other:
                            self.assertEqual(other.status, 404)
                        with send("/api/cancel", {}) as cancel:
                            self.assertEqual(cancel.status, 200)
                        self.assertEqual(stream.read(), b"")
                        self.assertFalse(worker.resume.is_set())
                    with send("/api/generate", dict(prompt="hi", model="absent")) as missing:
                        self.assertEqual(missing.status, 400)
            finally:
                worker.resume.set()
                worker.shutdown()
                thread.join()
