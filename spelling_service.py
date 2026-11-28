"""Offline spelling checks for chat composer text."""

import re
import threading

from spellchecker import SpellChecker


_WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
_NON_PROSE_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s]+|[^\s@]+@[^\s@]+\.[^\s@]+",
    re.IGNORECASE,
)


class OfflineSpellChecker:
    """Provide local spelling errors and ranked replacement suggestions."""

    def __init__(self, language="en"):
        self._checker = SpellChecker(language=language)
        self._lock = threading.RLock()

    @staticmethod
    def _normalize(word):
        return word.replace("’", "'").casefold()

    def find_misspellings(self, text, ignored_words=()):
        ignored = {self._normalize(word) for word in ignored_words}
        excluded_ranges = [
            match.span() for match in _NON_PROSE_PATTERN.finditer(text)
        ]
        words = []
        for match in _WORD_PATTERN.finditer(text):
            word = match.group()
            normalized = self._normalize(word)
            if (
                len(normalized) < 2
                or word.isupper()
                or normalized in ignored
                or any(
                    match.start() < excluded_end and match.end() > excluded_start
                    for excluded_start, excluded_end in excluded_ranges
                )
            ):
                continue
            words.append((match.start(), match.end(), word, normalized))

        with self._lock:
            unknown = self._checker.unknown({word[3] for word in words})
        return [
            (start, end, word)
            for start, end, word, normalized in words
            if normalized in unknown
        ]

    def suggestions(self, word, limit=8):
        normalized = self._normalize(word)
        with self._lock:
            candidates = self._checker.candidates(normalized) or set()
            ranked = sorted(
                (candidate for candidate in candidates if candidate != normalized),
                key=lambda candidate: (
                    -self._checker.word_frequency[candidate],
                    candidate,
                ),
            )
        return ranked[:limit]
