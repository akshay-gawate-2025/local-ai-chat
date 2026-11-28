import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class LoggingTests(unittest.TestCase):
    def run_script(self, script, log_dir):
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env={**os.environ, "LOCAL_AI_CHAT_LOG_DIR": str(log_dir)},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_writes_log_file_and_json_events(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_script(
                "import logging, app_logging\n"
                "app_logging.configure_logging('test')\n"
                "app_logging.log_event('request', model='m', total_s=1.23456)\n"
                "logging.getLogger('x').warning('warned')\n",
                folder,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            event = json.loads((Path(folder) / "events.jsonl").read_text())
            self.assertEqual(
                (event["event"], event["model"], event["total_s"]),
                ("request", "m", 1.235),
            )
            self.assertIn("warned", (Path(folder) / "app.log").read_text())

    def test_uncaught_thread_exception_is_logged(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_script(
                "import threading, app_logging\n"
                "app_logging.configure_logging('test')\n"
                "t = threading.Thread(target=lambda: 1 / 0)\n"
                "t.start(); t.join()\n",
                folder,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("ZeroDivisionError", (Path(folder) / "app.log").read_text())


if __name__ == "__main__":
    unittest.main()
