"""
Offline-safe classical NLP preprocessing utilities for TruthLens.

Uses scikit-learn's built-in English stopword list and NLTK's pure-Python
SnowballStemmer so preprocessing works reliably with zero external corpus
downloads on local, Render, and read-only Vercel serverless runtimes.
"""

import re
import string
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_STEMMER = SnowballStemmer("english")
_STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)
_PUNCT_TRANS = str.maketrans("", "", string.punctuation)


def preprocess_text(text: str) -> str:
    """Normalize, de-punctuate, remove stopwords, and stem raw text."""
    if not isinstance(text, str) or not text.strip():
        return ""

    lowered = text.lower()
    cleaned = re.sub(r"[^\w\s]", " ", lowered).translate(_PUNCT_TRANS)
    tokens = cleaned.split()
    stemmed = [
        _STEMMER.stem(token)
        for token in tokens
        if token not in _STOP_WORDS and len(token) > 1
    ]
    return " ".join(stemmed)


def split_sentences(text: str) -> list[str]:
    """Split raw article text into clean non-trivial sentences."""
    if not isinstance(text, str) or not text.strip():
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [part.strip() for part in raw_parts if len(part.strip()) >= 12]
