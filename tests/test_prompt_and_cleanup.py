import json
import unittest
from pathlib import Path

import platform_support
from local_chat_app import (
    MAX_PRIOR_TRANSCRIPT_CHARS,
    MAX_PRIOR_TURN_CHARS,
    LocalChatApp,
)
from ollama_service import OllamaClient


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

    def test_empty_reply_is_still_an_error_for_other_endpoints(self):
        client = OllamaClient(opener=lambda request, timeout=None: _Response(b""))

        with self.assertRaises(json.JSONDecodeError):
            client.create_context_variant("m", 4096, "abcdef123456")


class DefaultWorkspaceTests(unittest.TestCase):
    def test_default_workspace_is_not_the_app_folder(self):
        self.assertNotEqual(
            platform_support.default_workspace().resolve(),
            Path(__file__).resolve().parent.parent,
        )


if __name__ == "__main__":
    unittest.main()
