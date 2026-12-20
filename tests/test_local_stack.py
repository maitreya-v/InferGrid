"""Exercise launcher safety without starting services or downloading binaries."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    from scripts import local_stack
except ImportError:
    local_stack = None


@unittest.skipIf(local_stack is None, "Native launcher requires POSIX file locks")
class LocalStackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        state = patch.object(local_stack, "STATE", self.root)
        state.start()
        self.addCleanup(state.stop)

    def test_integrity_failure_stops_before_unpacking(self):
        downloads = self.root / "downloads"
        downloads.mkdir()
        archive = downloads / "grafana.tgz"
        archive.write_bytes(b"not a release")
        with patch("subprocess.run") as run, self.assertRaisesRegex(RuntimeError, "Checksum"):
            local_stack.install("grafana")
        run.assert_not_called()
        self.assertFalse(archive.exists())

    def test_start_is_idempotent_and_stop_only_signals_our_supervisor(self):
        self.assertFalse(local_stack.running())
        with local_stack.lock("supervisor.lock") as held:
            self.assertTrue(held)
            with patch.object(local_stack, "ready", return_value=True), patch("subprocess.Popen") as launch, \
                    redirect_stdout(StringIO()):
                self.assertTrue(local_stack.start())
                launch.assert_not_called()
        with redirect_stdout(StringIO()):
            local_stack.stop_stack()
        self.assertFalse((self.root / "stop").exists())

    def test_local_provisioning(self):
        local_stack.configure()
        self.assertIn("127.0.0.1:18080", (self.root / "prometheus.yml").read_text())
        directory = self.root / "provisioning"
        self.assertIn("127.0.0.1:9090", (directory / "datasources/prometheus.yaml").read_text())
        self.assertIn(str(local_stack.MONITORING), (directory / "dashboards/provider.yaml").read_text())
