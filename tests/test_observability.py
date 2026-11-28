import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import log_report
from app_logging import OutputQuality

ROOT = Path(__file__).resolve().parent.parent


class OutputQualityTests(unittest.TestCase):
    def test_flags_repeated_lines_even_when_split_across_chunks(self):
        quality = OutputQuality()
        for _ in range(30):
            for chunk in ("<USER>Could you provide", " the local time?\n"):
                quality.feed(chunk)

        summary = quality.summary()

        self.assertGreater(summary["repeated_line_ratio"], 0.9)
        self.assertTrue(summary["runaway"])
        self.assertFalse(summary["prompt_leak"])

    def test_detects_prompt_leak_across_chunk_boundary(self):
        quality = OutputQuality()
        quality.feed("hello <USER_INFOR")
        quality.feed("MATION>\nThe USER's OS version is mac.\n")

        self.assertTrue(quality.summary()["prompt_leak"])

    def test_short_normal_reply_is_clean(self):
        quality = OutputQuality()
        quality.feed("pong")

        self.assertEqual(
            quality.summary(),
            {"lines": 0, "repeated_line_ratio": 0.0, "prompt_leak": False, "runaway": False},
        )

    def test_very_long_reply_is_runaway(self):
        quality = OutputQuality()
        quality.feed("x" * 25000)

        self.assertTrue(quality.summary()["runaway"])


class LoggingSetupTests(unittest.TestCase):
    def run_script(self, script, log_dir, **env):
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env={**os.environ, "LOCAL_AI_CHAT_LOG_DIR": str(log_dir), **env},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_writes_app_log_events_and_never_the_prompt_text(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_script(
                "import app_logging as a, logging\n"
                "a.configure_logging('t')\n"
                "a.log_event('ui_action', action='x', nested={'k': [1, 2]})\n"
                "with a.timed('thing', model='m'): pass\n"
                "logging.getLogger('x').warning('warned')\n",
                folder,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            events = [
                json.loads(line)
                for line in (Path(folder) / "events.jsonl").read_text().splitlines()
            ]
            names = [event["event"] for event in events]
            self.assertEqual(names, ["ui_action", "thing"])
            self.assertTrue(events[1]["ok"])
            self.assertIn("duration_s", events[1])
            self.assertEqual(events[0]["nested"], {"k": [1, 2]})
            app_log = (Path(folder) / "app.log").read_text()
            self.assertIn("warned", app_log)
            self.assertTrue((Path(folder) / "crash.log").exists())

    def test_unhandled_thread_exception_is_logged(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_script(
                "import app_logging as a, threading\n"
                "a.configure_logging('t')\n"
                "t = threading.Thread(target=lambda: 1/0, name='worker')\n"
                "t.start(); t.join()\n",
                folder,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("ZeroDivisionError", (Path(folder) / "app.log").read_text())
            self.assertIn("unhandled_exception", (Path(folder) / "events.jsonl").read_text())

    def test_telemetry_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_script(
                "import app_logging as a\n"
                "a.configure_logging('t'); a.log_event('x')\n",
                folder,
                LOCAL_AI_CHAT_TELEMETRY="0",
            )

            self.assertFalse((Path(folder) / "events.jsonl").exists())

    def test_unwritable_log_folder_does_not_crash_the_app(self):
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "file"
            blocker.write_text("not a folder")
            result = self.run_script(
                "import app_logging as a\n"
                "a.configure_logging('t'); a.log_event('x')\n",
                blocker / "logs",
            )

            self.assertEqual(result.returncode, 0, result.stderr)


class LogReportTests(unittest.TestCase):
    def test_summarises_requests_errors_and_quality_signals(self):
        now = time.time()
        events = [
            {"ts": now, "session": "a", "event": "request_start", "request": "1", "model": "m1", "history_chars": 10, "workspace_is_app_dir": True},
            {"ts": now, "session": "a", "event": "request_end", "request": "1", "outcome": "ok", "total_s": 10.0, "ttft_s": 4.0, "chars_per_s": 30.0, "reply_chars": 100, "prompt_leak": True, "runaway": False},
            {"ts": now, "session": "a", "event": "request_start", "request": "2", "model": "m1", "history_chars": 20},
            {"ts": now, "session": "a", "event": "request_end", "request": "2", "outcome": "error", "error_type": "URLError", "total_s": 2.0},
            {"ts": now, "session": "a", "event": "ollama_call", "endpoint": "/api/delete", "method": "DELETE", "ok": False, "duration_s": 0.01},
            {"ts": now, "session": "a", "event": "ui_stall", "lag_s": 1.5},
            {"ts": now, "session": "a", "event": "heartbeat", "rss_mib": 200.0, "mem_available_gib": 3.5},
            {"ts": now, "session": "a", "event": "ui_action", "action": "new_chat"},
        ]

        summary = log_report.summarise(events)

        self.assertEqual(summary["requests"]["count"], 2)
        self.assertEqual(summary["requests"]["outcomes"], {"ok": 1, "error": 1})
        self.assertEqual(summary["requests"]["errors_by_type"], {"URLError": 1})
        self.assertEqual(summary["requests"]["by_model"]["m1"]["count"], 2)
        self.assertEqual(summary["suspicious_replies"]["prompt_leak"], 1)
        self.assertEqual(summary["suspicious_replies"]["workspace_is_app_dir"], 1)
        self.assertEqual(summary["ollama_calls"]["DELETE /api/delete"]["failed"], 1)
        self.assertEqual(summary["ui"]["worst_stall_s"], 1.5)
        self.assertEqual(summary["resources"]["peak_rss_mib"], 200.0)
        self.assertEqual(summary["usage"], {"new_chat": 1})
        self.assertIn("Requests", log_report.render(summary))

    def test_read_events_skips_corrupt_lines_and_old_events(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.jsonl"
            path.write_text(
                json.dumps({"ts": 1, "event": "old"}) + "\n"
                "{not json\n"
                + json.dumps({"ts": time.time(), "event": "new"})
                + "\n"
            )

            events = log_report.read_events(Path(folder), oldest=time.time() - 60)

            self.assertEqual([event["event"] for event in events], ["new"])

    def test_since_parsing(self):
        self.assertAlmostEqual(log_report.parse_since("1h"), time.time() - 3600, delta=2)
        self.assertEqual(log_report.parse_since("all"), 0.0)


if __name__ == "__main__":
    unittest.main()
