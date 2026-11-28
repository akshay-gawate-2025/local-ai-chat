import json
import tempfile
import unittest
from pathlib import Path

from chat_history import ChatHistoryError, ChatHistoryStore


class ChatHistoryStoreTests(unittest.TestCase):
    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chats.json"
            store = ChatHistoryStore(path)
            chats = [{
                "id": "chat-1",
                "title": "A chat",
                "updated_at": 123.0,
                "messages": [
                    {"role": "user", "content": "Question", "display": "Question"},
                    {"role": "assistant", "content": "Answer", "model": "local"},
                ],
            }]

            store.save(chats)

            self.assertEqual(store.load(), chats)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_corrupt_history_is_preserved_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chats.json"
            original = b'{"incomplete":'
            path.write_bytes(original)
            store = ChatHistoryStore(path)

            with self.assertRaises(ChatHistoryError):
                store.load()
            with self.assertRaisesRegex(ChatHistoryError, "refusing to overwrite"):
                store.save([{
                    "id": "new",
                    "title": "New",
                    "updated_at": 1,
                    "messages": [{"role": "user", "content": "New chat"}],
                }])

            self.assertEqual(path.read_bytes(), original)

    def test_invalid_records_and_timestamps_are_safely_normalized(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chats.json"
            path.write_text(json.dumps([
                {
                    "id": "valid",
                    "title": "Valid",
                    "updated_at": "not-a-number",
                    "messages": [
                        {"role": "user", "content": "Keep"},
                        {"role": "system", "content": "Drop"},
                    ],
                },
                {"id": "invalid", "messages": "not a list"},
            ]), encoding="utf-8")

            chats = ChatHistoryStore(path).load()

            self.assertEqual(chats, [{
                "id": "valid",
                "title": "Valid",
                "updated_at": 0.0,
                "messages": [{"role": "user", "content": "Keep"}],
            }])


if __name__ == "__main__":
    unittest.main()
