"""Offline checks for the local Ollama client and the experiment design."""

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infergrid.backends import ollama
from infergrid.benchmarks import experiments, workloads


def event(**changes):
    data = dict(done=True, response="ference", prompt_eval_count=43,
                prompt_eval_cached_count=10, eval_count=2, load_duration=2_000_000,
                prompt_eval_duration=12_000_000, eval_duration=20_000_000)
    return json.dumps({**data, **changes}).encode() + b"\n"


class StreamTests(unittest.TestCase):
    def test_first_text_ignores_metadata_and_includes_final_piece(self):
        pieces = []
        lines = [b"\n", b'{"response":"","done":false}', b'{"response":"In"}', event()]
        with patch("infergrid.backends.ollama.perf_counter_ns", side_effect=[4_000_000, 18_000_000, 37_000_000]):
            r = ollama.read_stream(lines, 1_000_000, pieces.append)
        self.assertEqual("".join(pieces), "Inference")
        self.assertEqual((r.ttft_ms, r.latency_ms), (17, 36))
        self.assertEqual((r.load_ms, r.prefill_ms, r.decode_ms), (2, 12, 20))
        self.assertEqual((r.prompt_tokens, r.cached_tokens, r.output_tokens), (43, 10, 2))
        self.assertEqual(r.tokens_per_second, 100)

    def test_uses_reported_tokens_instead_of_counting_chunks(self):
        final = json.loads(event(response="text", eval_count=4))
        del final["prompt_eval_cached_count"]
        r = ollama.read_stream([json.dumps(final)], 0)
        self.assertIsNone(r.cached_tokens)
        self.assertEqual(r.output_tokens, 4)
        self.assertEqual(r.tokens_per_second, 200)

    def test_zero_generation_time(self):
        self.assertIsNone(ollama.read_stream([event(eval_duration=0)], 0).tokens_per_second)

    def test_failed_or_incomplete_streams(self):
        for lines, reason in [
            ([b'{"error":"model missing"}'], "model missing"),
            ([b'{"response":"In"}'], "before"),
            ([event(response="")], "no answer"),
            ([b'{"done":true,"response":"In"}'], "Missing Ollama metric"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                ollama.read_stream(lines, 0)

    @patch("infergrid.backends.ollama.HTTPConnection")
    def test_request_is_local_and_connection_is_closed(self, connection):
        client = connection.return_value
        response = io.BytesIO(event())
        response.status = 200
        client.getresponse.return_value = response
        ollama.generate("abc", 16)
        connection.assert_called_once_with("127.0.0.1", 11434, timeout=120)
        method, url, body, _ = client.request.call_args.args
        self.assertEqual((method, url), ("POST", "/api/generate"))
        payload = json.loads(body)
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["model"], "qwen2.5:0.5b")
        self.assertEqual(payload["options"]["num_predict"], 16)
        client.close.assert_called_once()

    @patch("infergrid.backends.ollama.HTTPConnection")
    def test_http_error_closes_connection(self, connection):
        client = connection.return_value
        response = io.BytesIO(b'model missing')
        response.status = 404
        client.getresponse.return_value = response
        with self.assertRaisesRegex(RuntimeError, "404.*model missing"):
            ollama.generate("abc", 16)
        client.close.assert_called_once()

    @patch("infergrid.backends.ollama.HTTPConnection")
    def test_bad_request_never_contacts_ollama(self, connection):
        for prompt, limit in [("", 16), ("abc", 0), ("abc", 1025)]:
            with self.assertRaises(ValueError):
                ollama.generate(prompt, limit)
        connection.assert_not_called()


class ExperimentTests(unittest.TestCase):
    def test_design_varies_one_factor_at_a_time(self):
        cases = list(workloads.length_cases(5))
        self.assertEqual(len({case[-1] for case in cases}), 20)
        for trial in range(1, 6):
            self.assertCountEqual([(s, n) for t, s, n, _ in cases if t == trial],
                                  [("short", 16), ("long", 16), ("short", 64), ("long", 64)])
        self.assertGreater(len(workloads.prompt_for(101, True)), len(workloads.prompt_for(101)))

    @patch("infergrid.benchmarks.experiments.generate")
    def test_length_warmup_excluded(self, generate):
        generate.return_value = ollama.read_stream([event()], 0)
        rows = list(experiments.measure_lengths(1))
        self.assertEqual((generate.call_count, len(rows)), (5, 4))

    @patch("infergrid.benchmarks.experiments.unload")
    @patch("infergrid.benchmarks.experiments.generate")
    def test_unload_only_before_fresh_request(self, generate, unload):
        order = []
        unload.side_effect = lambda: order.append("unload")
        def respond(prompt, limit):
            order.append("generate")
            return ollama.read_stream([event()], 0)
        generate.side_effect = respond
        rows = list(experiments.measure_starts(2))
        self.assertEqual(order, ["unload", "generate", "generate"] * 2)
        self.assertEqual([r["mode"] for r in rows], ["fresh", "warm"] * 2)

    @patch("infergrid.benchmarks.experiments.generate")
    def test_pair_throughput_uses_wall_time_and_actual_tokens(self, generate):
        generate.return_value = ollama.read_stream([event(eval_count=11)], 0)
        rows = list(experiments.measure_pairs(2))
        self.assertEqual(generate.call_count, 9)
        self.assertEqual([r["mode"] for r in rows], ["serial", "concurrent", "concurrent", "serial"])
        for row in rows:
            self.assertAlmostEqual(row["aggregate_tps"] * row["pair_wall_ms"] / 1000, 22)

    def test_csv_is_saved_without_overwriting_previous_run(self):
        with tempfile.TemporaryDirectory() as d:
            with patch("builtins.print"):
                for _ in range(2):
                    experiments.save_rows([{"test": 3, "cached": None}], "lengths", Path(d))
            files = list(Path(d).glob("ollama_lengths_*.csv"))
            self.assertEqual(len(files), 2)
            with files[0].open() as f:
                self.assertEqual(list(csv.DictReader(f)), [{"test": "3", "cached": ""}])


if __name__ == "__main__":
    unittest.main()
