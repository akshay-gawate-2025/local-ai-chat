import unittest
from unittest.mock import Mock, patch

from local_chat_app import LocalChatApp, recommend_ollama_models


class LocalChatAppShutdownTests(unittest.TestCase):
    def test_close_stops_speech_before_destroying_the_window(self):
        app = LocalChatApp.__new__(LocalChatApp)
        shutdown_order = []
        app.root = Mock()
        app.root.destroy.side_effect = lambda: shutdown_order.append("destroy")
        app.cancel_event = None
        app.speech_busy = True
        app._stop_speech_response = Mock(
            side_effect=lambda: shutdown_order.append("stop_speech")
        )
        app.dictation_stop = None
        app._spelling_after_id = None
        app._slider_tick_player = None
        app._private_ui_font_loaded = False

        app._on_close()

        app._stop_speech_response.assert_called_once_with()
        self.assertEqual(shutdown_order, ["stop_speech", "destroy"])


class ModelRecommendationTests(unittest.TestCase):
    def test_recommendations_fit_the_available_memory(self):
        recommendations = recommend_ollama_models(8 * 1024**3)

        self.assertEqual(
            [recommendation[0] for recommendation in recommendations],
            ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b"],
        )
        self.assertTrue(all(recommendation[3] for recommendation in recommendations))

    def test_low_or_unknown_memory_only_recommends_the_smallest_model(self):
        for memory_bytes in (0, None):
            with self.subTest(memory_bytes=memory_bytes):
                recommendations = recommend_ollama_models(memory_bytes)

                self.assertEqual(
                    recommendations,
                    [("qwen2.5:0.5b", 2, 0.4, False)],
                )


class OllamaSetupButtonTests(unittest.TestCase):
    def make_app(self):
        app = LocalChatApp.__new__(LocalChatApp)
        app.start_server_button = Mock()
        app.start_server_button.winfo_manager.return_value = ""
        return app

    def test_missing_ollama_shows_install_action(self):
        app = self.make_app()

        with patch.object(LocalChatApp, "_find_ollama_executable", return_value=None):
            app._show_start_ollama(True)

        app.start_server_button.configure.assert_called_once_with(
            text="Install Ollama",
            command=app._open_ollama_download,
            state="normal",
        )

    def test_empty_model_catalog_shows_model_setup_action(self):
        app = self.make_app()

        app._show_start_ollama(True, model_setup=True)

        app.start_server_button.configure.assert_called_once_with(
            text="Get a model",
            command=app._show_model_recommendations,
            state="normal",
        )


if __name__ == "__main__":
    unittest.main()
