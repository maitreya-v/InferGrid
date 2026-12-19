"""Streaming interoperability, without requiring installed inference engines."""

import json
import unittest
from contextlib import redirect_stderr
from io import BytesIO, StringIO
from unittest.mock import patch

from infergrid.backends import vllm
from infergrid.backends.endpoints import address, endpoint
from infergrid.cli import parse_args
from infergrid.gateway.chat import ChatStream, parse_chat
from infergrid.gateway.server import parse_payload
from infergrid.gateway.progress import DecodeHistory, StreamProgress


def sse(data):
    return b"data: " + json.dumps(data).encode() + b"\n\n"


TEXT = sse(dict(choices=[dict(delta=dict(content="hello world"), finish_reason="stop")]))
USAGE = sse(dict(choices=[], usage=dict(prompt_tokens=40, completion_tokens=2,
                                       prompt_tokens_details=dict(cached_tokens=16))))
END = b"data: [DONE]\n\n"


class AdapterTests(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(address("11434"), ("127.0.0.1", 11434))
        self.assertEqual(address("pod-2.workers:8000"), ("pod-2.workers", 8000))
        for name in ("foo", "x:0", ":9000", "bad@host:9000", "a\r\nb:8000", "http://abc:8000"):
            with self.assertRaises(ValueError):
                endpoint(name)
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parse_args(["serve", "--workers", "8000", "localhost:8000"])
        self.assertEqual(parse_args(["serve", "--engine", "vllm"]).workers, (8000,))

    @patch("infergrid.backends.vllm.HTTPConnection")
    def test_stream_reads_exact_usage_leaves_server_times_unknown(self, connect):
        stream = BytesIO(b": ping\n" + sse(dict(choices=[dict(delta=dict(role="assistant"))])) +
                         TEXT + USAGE + END)
        stream.status = 200
        connect.return_value.getresponse.return_value = stream
        chunks = []
        result = vllm.generate("Hi", 12, chunks.append, worker="worker:8000", model="Qwen")
        connect.assert_called_once_with("worker", 8000, timeout=120)
        method, path, body, _ = connect.return_value.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertTrue(json.loads(body)["stream_options"]["include_usage"])
        self.assertEqual(json.loads(body)["max_tokens"], 12)
        self.assertEqual(chunks, ["hello world"])
        self.assertEqual((result.prompt_tokens, result.output_tokens, result.cached_tokens), (40, 2, 16))
        self.assertIsNone(result.decode_ms)
        self.assertIsNone(result.prefill_ms)
        self.assertIsNone(result.tokens_per_second)

    def test_incomplete_streams_fail(self):
        for stream in (TEXT + END, TEXT + USAGE, USAGE + END, sse(dict(error="failure")),
                       TEXT + sse(dict(choices=[], usage=dict(completion_tokens=True))) + END):
            with self.assertRaises(RuntimeError):
                list(vllm.events(BytesIO(stream)))

    def test_generation_honors_configured_model(self):
        self.assertEqual(parse_payload(b'{"prompt":"hi","model":"qwen"}', "qwen")["prompt"], "hi")
        with self.assertRaises(ValueError):
            parse_payload(b'{"prompt":"hi","model":"wrong-model"}', "qwen")

    def test_chat_roundtrip(self):
        payload = dict(model="Qwen", messages=[dict(role="user", content="Hi")], stream=True,
                       stream_options={"include_usage": True})
        job, usage = parse_chat(json.dumps(payload), "Qwen")
        self.assertEqual(job["prompt"], "Hi")
        with self.assertRaises(ValueError):
            parse_chat(json.dumps(dict(payload, tools=[])), "Qwen")
        chat = ChatStream("Qwen", usage)
        body = chat.encode(dict(response="yes", done=True, prompt_eval_count=40, eval_count=2))
        text, end = map(json.loads, vllm.events(BytesIO(body)))
        self.assertEqual(text["response"], "yes")
        self.assertEqual(end["eval_count"], 2)
        self.assertNotIn("prompt_eval_cached_count", end)

    def test_rate_estimate_from_stream_without_server_timing(self):
        history = DecodeHistory()
        progress = StreamProgress(100, 16)
        progress.observe({"response": "a"}, 30, history)
        progress.observe({"response": "b"}, 10_000_030, history)
        progress.observe({"done": True, "eval_count": 2}, 10_000_030, history)
        self.assertEqual(history.samples, 1)
        self.assertGreater(history.ns_per_token, 4_400_000)
