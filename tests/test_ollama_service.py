import json
import unittest
from unittest.mock import Mock

from ollama_service import OllamaClient


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


class _StreamingResponse:
    def __init__(self, updates):
        self.lines = [
            json.dumps(update).encode("utf-8") + b"\n"
            for update in updates
        ]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self.lines)


class OllamaClientTests(unittest.TestCase):
    def make_client(self, payload):
        opener = Mock(return_value=_Response(payload))
        return OllamaClient(opener=opener), opener

    def test_list_models_filters_temporary_variants_and_normalizes_details(self):
        client, opener = self.make_client({
            "models": [
                {"name": "zeta", "size": 20, "details": {"format": "gguf"}},
                {"name": "localai-ui-ctx-temporary"},
                {"name": "alpha", "details": None},
                None,
                {},
            ]
        })

        models = client.list_models()

        self.assertEqual([model["name"] for model in models], ["alpha", "zeta"])
        self.assertEqual(models[0]["format"], "")
        self.assertEqual(models[1]["format"], "GGUF")
        self.assertEqual(opener.call_args.args[0].full_url, "http://localhost:11434/api/tags")
        self.assertEqual(opener.call_args.kwargs["timeout"], 3)

    def test_runtime_info_extracts_context_and_fp16_cache_estimate(self):
        client, _opener = self.make_client({
            "parameters": "temperature 0.7\nnum_ctx 8192",
            "model_info": {
                "model.block_count": 8,
                "model.attention.head_count_kv": 2,
                "model.attention.key_length": 4,
                "model.attention.value_length": 4,
                "model.context_length": 32768,
            },
        })

        self.assertEqual(
            client.get_model_runtime_info("model"),
            {
                "context_length": 32768,
                "configured_context_length": 8192,
                "kv_cache_bytes_per_token": 256,
            },
        )

    def test_create_context_variant_posts_expected_configuration(self):
        client, opener = self.make_client({"status": "success"})

        variant = client.create_context_variant("model", 16384, "1234567890abcdef")

        request = opener.call_args.args[0]
        self.assertEqual(variant, "localai-ui-ctx-1234567890ab")
        self.assertEqual(request.method, "POST")
        self.assertEqual(json.loads(request.data), {
            "model": variant,
            "from": "model",
            "parameters": {"num_ctx": 16384},
            "stream": False,
        })

    def test_pull_model_streams_progress_until_success(self):
        opener = Mock(return_value=_StreamingResponse([
            {"status": "pulling model", "completed": 5, "total": 10},
            {"status": "success"},
        ]))
        client = OllamaClient(opener=opener)
        progress = Mock()

        client.pull_model("qwen2.5:0.5b", progress)

        request = opener.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/pull")
        self.assertEqual(request.method, "POST")
        self.assertEqual(json.loads(request.data), {
            "name": "qwen2.5:0.5b",
            "stream": True,
        })
        self.assertEqual(progress.call_args_list, [
            unittest.mock.call("pulling model", 5, 10),
            unittest.mock.call("success", 0, 0),
        ])

    def test_pull_model_surfaces_ollama_errors(self):
        client = OllamaClient(opener=Mock(return_value=_StreamingResponse([
            {"error": "model not found"},
        ])))

        with self.assertRaisesRegex(RuntimeError, "model not found"):
            client.pull_model("missing")

    def test_api_error_is_not_treated_as_a_successful_response(self):
        client, _opener = self.make_client({"error": "model not found"})

        with self.assertRaisesRegex(RuntimeError, "model not found"):
            client.load_model("missing", 4096)

    def test_non_object_api_response_is_rejected(self):
        client, _opener = self.make_client([])

        with self.assertRaisesRegex(ValueError, "invalid response"):
            client.list_models()

    def test_invalid_optional_model_metadata_does_not_break_the_catalog(self):
        client, _opener = self.make_client({
            "models": [{
                "name": "model",
                "size": "not-a-number",
                "details": {"context_length": "invalid"},
            }]
        })

        model = client.list_models()[0]

        self.assertEqual(model["size_bytes"], 0)
        self.assertIsNone(model["context_length"])


if __name__ == "__main__":
    unittest.main()
