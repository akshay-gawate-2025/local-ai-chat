"""Validated, atomic persistence for local chat history."""

import json
import logging
import math
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Protocol


class ChatHistoryError(OSError):
    """History could not be read or safely persisted."""


class ChatHistoryRepository(Protocol):
    """Storage operations required by the desktop UI."""

    def load(self) -> list[dict[str, Any]]: ...

    def save(self, chats: list[dict[str, Any]]) -> None: ...


class ChatHistoryStore:
    """Load and save the app's local chat records."""

    _VALID_ROLES = {"user", "assistant", "notice"}

    def __init__(self, path):
        self.path = Path(path)
        self._preserve_unreadable_file = False

    def load(self):
        try:
            if not self.path.exists():
                return []
            with self.path.open("r", encoding="utf-8") as history_file:
                records = json.load(history_file)
            if not isinstance(records, list):
                raise ValueError("The history file must contain a JSON list.")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            self._preserve_unreadable_file = True
            raise ChatHistoryError(
                f"Could not read chat history at {self.path}: {error}"
            ) from error

        chats = []
        for record in records:
            if not isinstance(record, dict) or not isinstance(
                record.get("messages"), list
            ):
                continue
            messages = []
            for message in record["messages"]:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in self._VALID_ROLES
                    or not isinstance(message.get("content"), str)
                ):
                    continue
                clean_message = {
                    "role": message["role"],
                    "content": message["content"],
                }
                for key in ("display", "model", "flagged"):
                    if isinstance(message.get(key), str):
                        clean_message[key] = message[key]
                messages.append(clean_message)
            if not messages:
                continue
            try:
                updated_at = float(record.get("updated_at") or 0)
            except (TypeError, ValueError):
                updated_at = 0.0
            if not math.isfinite(updated_at):
                updated_at = 0.0
            chats.append({
                "id": str(record.get("id") or uuid.uuid4().hex),
                "title": str(record.get("title") or "New chat"),
                "updated_at": updated_at,
                "messages": messages,
            })
        return sorted(chats, key=lambda chat: chat["updated_at"], reverse=True)

    def save(self, chats):
        if self._preserve_unreadable_file:
            raise ChatHistoryError(
                f"Chat history at {self.path} was not loaded; refusing to overwrite it."
            )
        records = sorted(
            (chat for chat in chats if chat.get("messages")),
            key=lambda chat: chat.get("updated_at", 0),
            reverse=True,
        )[:100]
        temporary_path = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as history_file:
                temporary_path = Path(history_file.name)
                json.dump(records, history_file, ensure_ascii=False, indent=2)
                history_file.flush()
                os.fsync(history_file.fileno())
            os.replace(temporary_path, self.path)
        except (OSError, TypeError, ValueError) as error:
            raise ChatHistoryError(
                f"Could not save chat history at {self.path}: {error}"
            ) from error
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    logging.exception(
                        "Could not remove temporary chat history file %s",
                        temporary_path,
                    )
