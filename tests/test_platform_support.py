import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import platform_support

SAY_OUTPUT = """Albert              en_US    # Hello! My name is Albert.
Eddy (English (US)) en_US    # Hello! My name is Eddy.
Kyoko               ja_JP    # こんにちは、私の名前はKyokoです。
Daniel              en_GB    # Hello! My name is Daniel.
"""


def completed(stdout):
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


class MacosVoiceTests(unittest.TestCase):
    def test_lists_english_voices_including_names_with_spaces_and_parentheses(self):
        with patch("platform_support.subprocess.run", return_value=completed(SAY_OUTPUT)):
            voices = platform_support.list_macos_voices()

        self.assertEqual(
            voices,
            [
                ("Offline · Albert", "Albert"),
                ("Offline · Eddy (English (US))", "Eddy (English (US))"),
                ("Offline · Daniel", "Daniel"),
            ],
        )


class PathTests(unittest.TestCase):
    def test_app_data_dir_is_named_after_the_app(self):
        self.assertEqual(platform_support.app_data_dir().name, "LocalAIChat")

    def test_macos_app_data_dir_is_in_application_support(self):
        with patch.object(platform_support, "IS_WINDOWS", False), patch.object(
            platform_support, "IS_MACOS", True
        ):
            self.assertEqual(
                platform_support.app_data_dir(),
                Path.home() / "Library" / "Application Support" / "LocalAIChat",
            )


if __name__ == "__main__":
    unittest.main()
