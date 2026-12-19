import json
import unittest
from unittest.mock import patch

from infergrid.benchmarks.workloads import workload
from infergrid.gateway.prefix import PrefixIndex, blocks
from infergrid.gateway.routing import Router
from infergrid.gateway.scheduler import estimate_cost_ns


class PrefixTests(unittest.TestCase):
    def test_cumulative_blocks_expire_and_evict(self):
        cache = PrefixIndex(capacity=2, ttl=10)
        with patch("infergrid.gateway.prefix.monotonic", return_value=10):
            cache.remember(blocks("a" * 192))
            self.assertEqual(len(cache.entries), 2)
            self.assertEqual(cache.tokens(blocks("a" * 192)), 48)
            self.assertEqual(cache.tokens(blocks("a" * 64)), 0)
            self.assertEqual(cache.tokens(blocks("b" + "a" * 191)), 0)
            self.assertEqual(cache.tokens(blocks("a" * 128 + "b" * 64)), 32)
        with patch("infergrid.gateway.prefix.monotonic", return_value=20):
            self.assertEqual(cache.tokens(blocks("a" * 192)), 0)

    def test_reuse_until_another_worker_would_be_faster(self):
        router = Router([8000, 8001], "prefix")
        text = "x" * 1280
        def reserve():
            return router.reserve(estimate_cost_ns(text, 16), prompt=text, output_limit=16)

        with reserve() as first:
            router.observe(first, json.dumps(dict(done=True, response="ok", eval_count=1)))
        with reserve() as second:
            self.assertEqual((second.port, second.prefix_tokens), (8000, 320))
            with reserve() as third:
                self.assertEqual((third.port, third.prefix_tokens), (8001, 0))

    def test_failed_stream_does_not_teach_affinity(self):
        router = Router([8000, 8001], "prefix")
        for port in [8000, 8001, 8000]:
            with router.reserve(10, prompt="a" * 256, output_limit=2) as assignment:
                self.assertEqual((assignment.port, assignment.prefix_tokens), (port, 0))
                router.observe(assignment, b'{"response":"a"}')
                router.observe(assignment, b'{"error":"failed","done":true,"eval_count":1}')

    def test_shared_workload_repeats_documents_only_within_a_level(self):
        jobs = workload(40, "shared", 42, 0)
        self.assertEqual(len({j.document for j in jobs}), 4)
        self.assertEqual(len({j.prompt for j in jobs}), 40)
        other = workload(40, "shared", 42, 1)
        self.assertFalse({j.document for j in jobs} & {j.document for j in other})
        self.assertEqual([j.document[-1] for j in jobs], [j.document[-1] for j in other])
