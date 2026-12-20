from io import BytesIO
import json
import unittest
from unittest.mock import MagicMock, patch

from infergrid.backends import vllm
from infergrid.gateway.server import Gateway
from tests.test_vllm import TEXT, USAGE, END


def worker(data):
    client = MagicMock()
    response = BytesIO(data)
    response.status = 200
    client.getresponse.return_value = response
    return client


class DisaggregatedTests(unittest.TestCase):
    @patch("infergrid.backends.vllm.HTTPConnection")
    def test_producer_and_consumer_contract(self, connect):
        transfer = dict(remote_engine_id="abc", remote_host="ignored", remote_port=5600,
                        remote_block_ids=[5, 8], remote_request_id="producer-id")
        producer = worker(json.dumps(dict(kv_transfer_params=transfer)).encode())
        consumer = worker(TEXT + USAGE + END)
        connect.side_effect = [producer, consumer]
        with vllm.request(vllm.generation_payload("test", 12), 8001, "Qwen",
                          prefill_worker="producer:8000") as (events, _):
            reply = [json.loads(line) for line in events]
        first, second = [json.loads(c.request.call_args.args[2]) for c in (producer, consumer)]
        self.assertEqual(first["max_tokens"], 1)
        self.assertFalse(first["stream"])
        self.assertNotIn("stream_options", first)
        self.assertTrue(first["kv_transfer_params"]["do_remote_decode"])
        self.assertEqual(second["max_tokens"], 12)
        self.assertTrue(second["stream"])
        self.assertEqual(second["kv_transfer_params"]["remote_host"], "producer")
        self.assertEqual(second["kv_transfer_params"]["remote_block_ids"], [5, 8])
        self.assertEqual(producer.request.call_args.args[3]["X-Request-Id"],
                         consumer.request.call_args.args[3]["X-Request-Id"])
        self.assertEqual(reply[0]["response"], "hello world")
        self.assertEqual(reply[-1]["eval_count"], 2)
        self.assertNotIn("kv_transfer_params", reply[-1])

    @patch("infergrid.backends.vllm.HTTPConnection")
    def test_no_silent_fallback(self, connect):
        connect.return_value = worker(b'{"kv_transfer_params":{}}')
        with self.assertRaises(RuntimeError), vllm.request(
                vllm.generation_payload("hi", 5), 8001, "Qwen", prefill_worker=8000):
            self.fail()
        self.assertEqual(connect.call_count, 1)

    def test_reject_invalid_producer(self):
        with self.assertRaises(ValueError):
            Gateway(0, 1, 1, prefill_worker=8000)
        with self.assertRaises(ValueError):
            Gateway(0, 1, 1, engine="vllm", workers=[8000], prefill_worker=8000)
