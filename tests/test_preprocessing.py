"""Tests for text preprocessing pipelines."""

from __future__ import annotations

import unittest

from src.preprocessing import (
    clean_extreme,
    clean_none,
    clean_optimum,
    get_preprocessor,
    strip_html,
)


class _DummyStemmer:
    def stem(self, token: str) -> str:
        return token.rstrip("s") if len(token) > 3 else token


class PreprocessingTests(unittest.TestCase):
    def test_clean_none_preserves_raw_text(self) -> None:
        raw = "<html><body><b>Market</b> surges 5% at https://example.com!</body></html>"
        self.assertEqual(clean_none(raw), raw)

    def test_strip_html_removes_tags_and_collapses_spaces(self) -> None:
        raw = "<html><body><b>Reuters</b> - Tech   stocks rise<br></body></html>"
        self.assertEqual(strip_html(raw), "Reuters - Tech stocks rise")

    def test_clean_optimum_removes_noise_and_normalizes_digits(self) -> None:
        raw = "<html><b>Reuters:</b> Apple shares up 12% at https://example.com!</html>"
        cleaned = clean_optimum(raw, stopwords={"reuters", "up", "at"})
        self.assertEqual(cleaned, "apple shares num")

    def test_clean_extreme_applies_stemming(self) -> None:
        raw = "<body>Markets surge in earnings!</body>"
        cleaned = clean_extreme(raw, stopwords={"in"}, stemmer=_DummyStemmer())
        self.assertEqual(cleaned, "market surge earning")

    def test_get_preprocessor_dispatch_and_validation(self) -> None:
        self.assertIs(get_preprocessor("None"), clean_none)
        self.assertIs(get_preprocessor("Optimum"), clean_optimum)
        self.assertIs(get_preprocessor("Extreme"), clean_extreme)
        with self.assertRaises(ValueError):
            get_preprocessor("Invalid")


if __name__ == "__main__":
    unittest.main()
