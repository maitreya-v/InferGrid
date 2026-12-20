from http.client import HTTPConnection
import unittest

from infergrid.benchmarks.replay import scenario, summary
from infergrid.gateway.server import temporary_gateway


class ReplayTests(unittest.TestCase):
    def test_seed_and_bursts(self):
        jobs = list(scenario(5, 4, 2, 1))
        self.assertEqual(jobs, list(scenario(5, 4, 2, 1)))
        self.assertEqual([j[1] for j in jobs], [0, 0, .5, .5, 1])
        self.assertEqual(len(set(j[-1] for j in jobs)), 5)

    def test_failures_count_against_goodput(self):
        rows = [dict(status=status, due_ms=0, end_ms=end, output_tokens=2, met_target=status=="200")
                for status, end in [("200", 1000), ("429", 100), ("stream_error", 2000), ("client_drop", None)]]
        self.assertEqual(summary(rows), dict(offered=4, sent=3, http_503=0, completed=1, rejected=1, errors=1, client_drops=1,
                                              p95_ms=1000, met_target=1, goodput=.5, tokens_per_s=1))

    def test_assets_allowlist_and_health(self):
        with temporary_gateway(1, 1, "fifo", 750) as port:
            for path, code, expected in [("/", 200, b"Request playground"), ("/app.js", 200, b"/api/cancel"),
                                         ("/app.css", 200, b"@media"), ("/health", 200, b'"models"'),
                                         ("/../gateway/server.py", 404, b"Unknown endpoint")]:
                client = HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    client.request("GET", path)
                    with client.getresponse() as response:
                        self.assertEqual(response.status, code)
                        self.assertIn(expected, response.read())
                finally:
                    client.close()

    def test_concurrent_warmup_covers_missed_worker(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch
        from infergrid.benchmarks.load import gateway_source
        from infergrid.gateway.client import Settings
        settings = Settings("fifo", 2, 4, None, workers=(11434, 11435), routing="calibrated")
        replies = [SimpleNamespace(worker_port=n, settings=settings) for n in (11434, 11434, 11434, 11435)]
        with patch("infergrid.benchmarks.load.generate_via_gateway", side_effect=replies) as request, \
                redirect_stdout(StringIO()):
            gateway_source(SimpleNamespace(port=8080))
            self.assertEqual(request.call_count, 4)

    def test_replay_cli_checks_bounds(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from infergrid.cli import parse_args
        for flag, val in [("--rate", "nan"), ("--inflight", "0"), ("--burst", "41")]:
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                parse_args(["replay", flag, val])
