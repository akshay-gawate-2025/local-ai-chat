import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import platform_support
from chat_history import ChatHistoryStore
from local_chat_app import (
    MAX_PRIOR_TRANSCRIPT_CHARS,
    MAX_PRIOR_TURN_CHARS,
    LocalChatApp,
    choose_default_model,
)
from ollama_service import OllamaClient


class DefaultModelTests(unittest.TestCase):
    def test_skips_ocr_and_vision_models_and_prefers_the_smallest_chat_model(self):
        models = ["glm-ocr:latest", "qwen3-vl:8b-instruct", "qwen3.5:9b", "qwen3.6:35b"]
        metadata = {
            "glm-ocr:latest": {"size_bytes": 2},
            "qwen3-vl:8b-instruct": {"size_bytes": 6},
            "qwen3.5:9b": {"size_bytes": 6},
            "qwen3.6:35b": {"size_bytes": 23},
        }

        self.assertEqual(choose_default_model(models, metadata), "qwen3.5:9b")

    def test_uses_preferred_model_when_installed(self):
        self.assertEqual(
            choose_default_model(["a", "b"], preferred="b"), "b"
        )

    def test_falls_back_to_first_model_when_nothing_looks_like_chat(self):
        self.assertEqual(choose_default_model(["x-ocr", "y-embed"]), "x-ocr")


class PromptHistoryTests(unittest.TestCase):
    def make_app(self):
        return LocalChatApp.__new__(LocalChatApp)

    def test_each_prior_turn_and_the_total_are_capped(self):
        app = self.make_app()
        huge = "x" * 40000
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": huge},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": huge},
            {"role": "user", "content": "latest question"},
        ]

        prompt = app._make_agent_prompt(history)

        self.assertIn("latest question", prompt)
        self.assertLess(len(prompt), MAX_PRIOR_TRANSCRIPT_CHARS + MAX_PRIOR_TURN_CHARS)
        self.assertIn("[truncated]", prompt)

    def test_latest_message_is_never_truncated(self):
        app = self.make_app()
        latest = "y" * 50000

        prompt = app._make_agent_prompt(
            [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": latest},
            ]
        )

        self.assertTrue(prompt.endswith(latest))

    def test_single_message_is_sent_unchanged(self):
        app = self.make_app()

        self.assertEqual(
            app._make_agent_prompt([{"role": "user", "content": "pong"}]), "pong"
        )

    def test_flag_survives_saving_chat_history(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ChatHistoryStore(Path(folder) / "chats.json")
            chats = [
                {
                    "id": "c",
                    "title": "t",
                    "updated_at": 1.0,
                    "messages": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "junk", "flagged": "runaway"},
                    ],
                }
            ]

            store.save(chats)

            self.assertEqual(store.load(), chats)


class _Response:
    def __init__(self, body=b""):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.body


class VariantCleanupTests(unittest.TestCase):
    def test_delete_unloads_the_model_first_and_accepts_an_empty_reply(self):
        calls = []

        def opener(request, timeout=None):
            calls.append((request.method, request.full_url, json.loads(request.data)))
            if request.full_url.endswith("/api/generate"):
                return _Response(b'{"done": true}')
            return _Response(b"")

        OllamaClient(opener=opener).delete_context_variant("localai-ui-ctx-x")

        self.assertEqual(
            [(method, url.rsplit("/api/", 1)[1]) for method, url, _ in calls],
            [("POST", "generate"), ("DELETE", "delete")],
        )
        self.assertEqual(calls[0][2]["keep_alive"], 0)
        self.assertEqual(calls[1][2], {"model": "localai-ui-ctx-x"})

    def test_delete_still_runs_if_unload_fails(self):
        calls = []

        def opener(request, timeout=None):
            calls.append(request.full_url.rsplit("/api/", 1)[1])
            if request.full_url.endswith("/api/generate"):
                raise OSError("unload failed")
            return _Response(b"")

        OllamaClient(opener=opener).delete_context_variant("v")

        self.assertEqual(calls, ["generate", "delete"])

    def test_empty_reply_is_still_an_error_for_other_endpoints(self):
        client = OllamaClient(opener=lambda request, timeout=None: _Response(b""))

        with self.assertRaises(json.JSONDecodeError):
            client.create_context_variant("m", 4096, "abcdef123456")


class MacosBudgetTests(unittest.TestCase):
    def run_with_override(self, total_gib, override_mb):
        result = Mock(stdout=f"{override_mb}\n")
        with patch("platform_support.subprocess.run", return_value=result):
            return platform_support.macos_gpu_budget_bytes(total_gib * 1024**3)

    def test_default_budget_is_two_thirds_of_a_small_mac(self):
        self.assertEqual(self.run_with_override(16, 0), int(16 * 1024**3 * 0.66))

    def test_default_budget_is_three_quarters_of_a_large_mac(self):
        self.assertEqual(self.run_with_override(64, 0), int(64 * 1024**3 * 0.75))

    def test_wired_limit_override_is_honoured_and_capped_at_total(self):
        self.assertEqual(self.run_with_override(36, 30000), 30000 * 1024**2)
        self.assertEqual(self.run_with_override(8, 99999), 8 * 1024**3)

    def test_unknown_total_gives_no_budget(self):
        self.assertIsNone(platform_support.macos_gpu_budget_bytes(None))

    def test_default_workspace_is_not_the_app_folder(self):
        self.assertNotEqual(
            platform_support.default_workspace().resolve(),
            Path(__file__).resolve().parent.parent,
        )


if __name__ == "__main__":
    unittest.main()
