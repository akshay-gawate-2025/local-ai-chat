import unittest

from spelling_service import OfflineSpellChecker


class OfflineSpellCheckerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = OfflineSpellChecker()

    def test_finds_typo_and_returns_a_useful_replacement(self):
        text = "Please corect this sentnce."
        misspellings = self.checker.find_misspellings(text)

        self.assertEqual(
            [(word, text[start:end]) for start, end, word in misspellings],
            [("corect", "corect"), ("sentnce", "sentnce")],
        )
        self.assertIn("correct", self.checker.suggestions("corect"))

    def test_ignores_acronyms_urls_email_addresses_and_session_words(self):
        text = "NASA visitted https://example.com bad@exampl.com wrod"

        misspellings = self.checker.find_misspellings(
            text, ignored_words={"visitted"}
        )

        self.assertEqual([word for _start, _end, word in misspellings], ["wrod"])

    def test_suggestions_are_capped(self):
        self.assertLessEqual(len(self.checker.suggestions("speling", limit=3)), 3)


if __name__ == "__main__":
    unittest.main()
