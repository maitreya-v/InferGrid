"""Exercise the public commands without a running model server."""

from contextlib import ExitStack, redirect_stdout
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from infergrid.cli import main


def response():
    body = dict(response="Hello", done=True, prompt_eval_count=43, eval_count=1,
                load_duration=1_000_000, prompt_eval_duration=2_000_000, eval_duration=3_000_000)
    stream = BytesIO(json.dumps(body).encode())
    stream.status = 200
    return stream


class CommandTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.results = root / "results"
        self.output = stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(patch("infergrid.cli.Path.cwd", return_value=root))
        connection = stack.enter_context(patch("infergrid.backends.ollama.HTTPConnection"))
        connection.return_value.getresponse.side_effect = response

    def test_observe_streams_without_saving_a_run(self):
        main(["observe", "Say hello", "--tokens", "1"])
        self.assertIn("Hello", self.output.getvalue())
        self.assertIn("Prefill 2.0 ms", self.output.getvalue())
        self.assertFalse(self.results.exists())

    def test_experiments_create_their_own_results_directory(self):
        for name, count in (("lengths", 4), ("pairs", 2), ("starts", 2)):
            with self.subTest(name=name):
                main(["experiment", name, "--repeats", "1"])
                path, = (self.results / "experiments").glob(f"ollama_{name}_*.csv")
                with path.open() as file:
                    self.assertEqual(len(list(csv.DictReader(file))), count)

    def test_benchmark_writes_one_report_with_all_levels(self):
        main(["benchmark", "--clients", "1", "2", "--requests", "2", "--slots", "2"])
        run, = (self.results / "benchmarks").glob("ollama_*")
        self.assertEqual(json.loads((run / "run.json").read_text())["clients"], [1, 2])
        self.assertTrue((run / "report.html").is_file())
        self.assertTrue((run / "summary.csv").is_file())
        with (run / "requests.csv").open() as file:
            self.assertEqual(len(list(csv.DictReader(file))), 4)
