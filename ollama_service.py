"""HTTP client for the local Ollama API."""

import json
import re
import time
import urllib.request
from typing import Any, Callable, Protocol

from app_logging import log, log_event


DEFAULT_OLLAMA_API = "http://localhost:11434"


class OllamaGateway(Protocol):
    """Operations required by the UI, allowing alternate clients in tests."""

    @property
    def openai_base_url(self) -> str: ...

    def list_models(self) -> list[dict[str, object]]: ...

    def get_model_runtime_info(self, model_name: str) -> dict[str, int | None]: ...

    def create_context_variant(
        self, model_name: str, context_tokens: int, request_id: str
    ) -> str: ...

    def delete_context_variant(self, variant: str) -> None: ...

    def load_model(self, model_name: str, context_tokens: int) -> None: ...

    def pull_model(
        self,
        model_name: str,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> None: ...

    def chat(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


class OllamaClient:
    """Owns Ollama HTTP requests, independently of the desktop interface."""

    def __init__(self, base_url=DEFAULT_OLLAMA_API, opener=urllib.request.urlopen):
        self.base_url = base_url.rstrip("/")
        self._opener = opener

    @property
    def openai_base_url(self):
        return f"{self.base_url}/v1"

    def _request(self, endpoint, payload=None, method=None, timeout=30):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers=headers,
            method=method,
        )
        return self._opener(request, timeout=timeout)

    def _request_json(
        self, endpoint, payload=None, method=None, timeout=30, allow_empty=False
    ):
        started = time.monotonic()
        http_method = method or ("POST" if payload is not None else "GET")
        quiet = endpoint == "/api/ps"
        try:
            with self._request(endpoint, payload, method, timeout) as response:
                body = response.read().decode("utf-8")
                # Some endpoints (for example DELETE /api/delete) reply with an
                # empty body on success.
                result = {} if allow_empty and not body.strip() else json.loads(body)
        except Exception as error:
            log.warning("Ollama %s %s failed: %s: %s", http_method, endpoint, type(error).__name__, error)
            log_event(
                "ollama_call",
                endpoint=endpoint,
                method=http_method,
                ok=False,
                duration_s=time.monotonic() - started,
                error_type=type(error).__name__,
            )
            raise
        if not quiet:
            log_event(
                "ollama_call",
                endpoint=endpoint,
                method=http_method,
                ok=True,
                duration_s=time.monotonic() - started,
            )
        if not isinstance(result, dict):
            raise ValueError(f"Ollama returned an invalid response for {endpoint}.")
        if result.get("error"):
            raise RuntimeError(str(result["error"]))
        return result

    @staticmethod
    def _positive_int(value):
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if number > 0 else None

    @staticmethod
    def _kv_cache_bytes_per_token(model_info):
        """Estimate an FP16 K/V cache from Ollama architecture metadata."""
        block_key = next(
            (key for key in model_info if key.endswith(".block_count")), None
        )
        if block_key is None:
            return None
        prefix = block_key.rsplit(".", 1)[0]
        try:
            layers = int(model_info[block_key])
            if layers <= 0:
                return None
            kv_heads = model_info.get(f"{prefix}.attention.head_count_kv")
            key_length = model_info.get(f"{prefix}.attention.key_length")
            value_length = model_info.get(f"{prefix}.attention.value_length")
            if not kv_heads:
                kv_heads = model_info.get(f"{prefix}.attention.head_count")
            if not key_length or not value_length:
                embedding = int(model_info[f"{prefix}.embedding_length"])
                head_count = int(model_info[f"{prefix}.attention.head_count"])
                if head_count <= 0:
                    return None
                key_length = value_length = max(1, embedding // head_count)

            def per_layer(value):
                if isinstance(value, list):
                    values = [int(item) for item in value]
                    if len(values) == layers:
                        return values
                    if len(values) == 1:
                        return values * layers
                    return None
                return [int(value)] * layers

            heads_per_layer = per_layer(kv_heads)
            keys_per_layer = per_layer(key_length)
            values_per_layer = per_layer(value_length)
            if any(
                values is None
                for values in (heads_per_layer, keys_per_layer, values_per_layer)
            ):
                return None
            if any(
                value <= 0
                for values in (heads_per_layer, keys_per_layer, values_per_layer)
                for value in values
            ):
                return None
            elements_per_token = sum(
                heads * (key_width + value_width)
                for heads, key_width, value_width in zip(
                    heads_per_layer, keys_per_layer, values_per_layer
                )
            )
            return elements_per_token * 2
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return None

    def list_models(self):
        """Return installed models with display and memory metadata."""
        payload = self._request_json("/api/tags", timeout=3)
        installed = payload.get("models", [])
        if not isinstance(installed, list):
            raise ValueError("Ollama returned an invalid model catalog.")

        catalog = []
        for model in installed:
            if not isinstance(model, dict) or not model.get("name"):
                continue
            name = str(model["name"])
            if name.startswith("localai-ui-ctx-"):
                continue
            details = model.get("details")
            if not isinstance(details, dict):
                details = {}
            size_bytes = self._positive_int(model.get("size")) or 0
            identity_text = " ".join(
                (name, str(details.get("parent_model", "")))
            ).casefold()
            catalog.append({
                "name": name,
                "format": str(details.get("format", "")).upper(),
                "context_length": self._positive_int(details.get("context_length")),
                "size_bytes": size_bytes,
                "configured_context_length": None,
                "kv_cache_bytes_per_token": None,
                "uncensored": any(
                    marker in identity_text
                    for marker in ("uncensored", "abliterat", "heretic", "dolphin")
                ),
            })
        return sorted(catalog, key=lambda model: model["name"])

    def get_model_runtime_info(self, model_name):
        payload = self._request_json(
            "/api/show",
            {"model": model_name},
            timeout=8,
        )
        match = re.search(
            r"(?im)^\s*num_ctx\s+(\d+)\s*$",
            str(payload.get("parameters", "")),
        )
        model_info = payload.get("model_info")
        if not isinstance(model_info, dict):
            model_info = {}
        native_context = None
        for key, value in model_info.items():
            if not isinstance(key, str):
                continue
            if key.endswith(".context_length") or key == "context_length":
                native_context = self._positive_int(value)
                if native_context is not None:
                    break
        configured_context = (
            self._positive_int(match.group(1)) if match else None
        )
        return {
            "context_length": native_context,
            "configured_context_length": configured_context,
            "kv_cache_bytes_per_token": self._kv_cache_bytes_per_token(model_info),
        }

    def running_models(self):
        """Return models currently loaded in Ollama (``/api/ps``)."""
        result = self._request_json("/api/ps", timeout=3)
        models = []
        for item in result.get("models") or []:
            if not isinstance(item, dict):
                continue
            size = self._positive_int(item.get("size"))
            vram = self._positive_int(item.get("size_vram")) or 0
            models.append(
                {
                    "name": item.get("name"),
                    "size_bytes": size,
                    "vram_bytes": vram,
                    "gpu_percent": round(100 * vram / size) if size else None,
                    "context_length": self._positive_int(item.get("context_length")),
                    "expires_at": item.get("expires_at"),
                }
            )
        return models

    def create_context_variant(self, model_name, context_tokens, request_id):
        variant = f"localai-ui-ctx-{request_id[:12]}"
        result = self._request_json(
            "/api/create",
            {
                "model": variant,
                "from": model_name,
                "parameters": {"num_ctx": int(context_tokens)},
                "stream": False,
            },
            method="POST",
            timeout=120,
        )
        if result.get("status") != "success":
            raise RuntimeError("Ollama could not apply the selected context window.")
        return variant

    def unload_model(self, model_name):
        """Ask Ollama to drop a model from memory now (``keep_alive`` 0)."""
        self._request_json(
            "/api/generate",
            {"model": model_name, "prompt": "", "stream": False, "keep_alive": 0},
            method="POST",
            timeout=15,
        )

    def delete_context_variant(self, variant):
        # Unload first: once the model is deleted Ollama can no longer find it
        # by name, so the loaded copy would stay in memory until keep_alive
        # expires.
        try:
            self.unload_model(variant)
        except Exception as error:
            log.warning("Could not unload temporary variant %s: %s", variant, error)
        self._request_json(
            "/api/delete",
            {"model": variant},
            method="DELETE",
            timeout=15,
            allow_empty=True,
        )

    def load_model(self, model_name, context_tokens):
        self._request_json(
            "/api/generate",
            {
                "model": model_name,
                "prompt": "",
                "stream": False,
                "keep_alive": "10m",
                "options": {"num_ctx": int(context_tokens)},
            },
            method="POST",
            timeout=240,
        )

    def pull_model(self, model_name, progress_callback=None):
        request = self._request(
            "/api/pull",
            {"name": model_name, "stream": True},
            method="POST",
            timeout=600,
        )
        completed_successfully = False
        with request as response:
            for line in response:
                if not line.strip():
                    continue
                update = json.loads(line.decode("utf-8"))
                if not isinstance(update, dict):
                    raise ValueError("Ollama returned an invalid model download update.")
                if update.get("error"):
                    raise RuntimeError(str(update["error"]))
                status = str(update.get("status", "Downloading model…"))
                completed = self._positive_int(update.get("completed")) or 0
                total = self._positive_int(update.get("total")) or 0
                if progress_callback is not None:
                    progress_callback(status, completed, total)
                if status.casefold() == "success":
                    completed_successfully = True
        if not completed_successfully:
            raise RuntimeError("Ollama ended the model download without confirming success.")

    def chat(self, model_name, messages, options=None):
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
        }
        if options is not None:
            payload["options"] = options
        return self._request_json(
            "/api/chat",
            payload,
            method="POST",
            timeout=240,
        )
