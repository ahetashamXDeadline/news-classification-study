"""Text preprocessing pipelines for the None, Optimum, and Extreme regimes."""

from __future__ import annotations

import re
from typing import Callable, Iterable

from src.config import EDA_NOISE_TOKENS

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"http\S+|www\.\S+")
_DIGIT_RE = re.compile(r"\d+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Minimal fallback English stopword set used only when NLTK stopwords are unavailable.
_FALLBACK_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
        "to", "was", "were", "will", "with",
    }
)


def get_english_stopwords() -> set[str]:
    """Return NLTK English stopwords if available, otherwise a minimal fallback."""
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        return set(_FALLBACK_STOPWORDS)


def build_stopword_set(extra_tokens: Iterable[str] = EDA_NOISE_TOKENS) -> set[str]:
    """Combine standard English stopwords with corpus-specific noise tokens."""
    return get_english_stopwords().union(extra_tokens)


def strip_html(text: str) -> str:
    """Remove HTML tags and collapse consecutive whitespace."""
    cleaned = _HTML_TAG_RE.sub(" ", str(text))
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def clean_none(text: str) -> str:
    """Baseline (No Preprocessing): retain raw text string as-is."""
    return str(text)


def clean_optimum(
    text: str,
    stopwords: set[str] | frozenset[str] | None = None,
) -> str:
    """Apply balanced normalization without stemming.

    Mirrors ``preprocess_optimum`` from ``02_optimum_preprocessing.ipynb``:
    strips HTML tags, lowercases, removes URLs, normalizes numeric sequences
    to ``"num"``, strips punctuation/non-alphabetic characters, filters English
    and EDA noise stopwords, and removes tokens of length <= 2 (except ``"num"``).
    """
    stop_set = stopwords if stopwords is not None else build_stopword_set()

    normalized = _HTML_TAG_RE.sub(" ", str(text)).lower()
    normalized = _URL_RE.sub(" ", normalized)
    normalized = _DIGIT_RE.sub(" num ", normalized)
    normalized = _NON_ALPHA_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    tokens = [
        tok
        for tok in normalized.split()
        if tok not in stop_set and (len(tok) > 2 or tok == "num")
    ]
    return " ".join(tokens)


def clean_extreme(
    text: str,
    stopwords: set[str] | frozenset[str] | None = None,
    stemmer: object | None = None,
) -> str:
    """Apply aggressive normalization with Porter stemming.

    Removes HTML tags, lowercases, removes URLs and non-alphabetic characters,
    filters English and EDA noise stopwords, and applies Porter stemming.
    """
    stop_set = stopwords if stopwords is not None else build_stopword_set()

    if stemmer is None:
        try:
            from nltk.stem import PorterStemmer

            stemmer = PorterStemmer()
        except ImportError as exc:
            raise ImportError(
                "nltk is required for Porter stemming in clean_extreme."
            ) from exc

    normalized = _HTML_TAG_RE.sub(" ", str(text)).lower()
    normalized = _URL_RE.sub(" ", normalized)
    normalized = _NON_ALPHA_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    tokens = [
        stemmer.stem(tok)
        for tok in normalized.split()
        if tok not in stop_set
    ]
    return " ".join(tokens)


_PREPROCESSORS: dict[str, Callable[[str], str]] = {
    "None": clean_none,
    "Optimum": clean_optimum,
    "Extreme": clean_extreme,
}


def get_preprocessor(regime: str) -> Callable[[str], str]:
    """Return the preprocessing callable for ``'None'``, ``'Optimum'``, or ``'Extreme'``."""
    if regime not in _PREPROCESSORS:
        valid = ", ".join(_PREPROCESSORS.keys())
        raise ValueError(f"Unknown preprocessing regime {regime!r}. Expected one of: {valid}")
    return _PREPROCESSORS[regime]
