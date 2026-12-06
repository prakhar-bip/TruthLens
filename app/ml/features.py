"""
Custom scikit-learn feature engineering transformers for TruthLens.

All transformers live in an importable package module (`app.ml.features`)
so serialized scikit-learn Pipelines load reliably across FastAPI, pytest,
Render, and Vercel environments.
"""

import math
import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from app.utils.text_processor import preprocess_text, split_sentences

SENSATIONAL_LEXICON = frozenset({
    "shocking", "exposed", "expose", "secret", "whistleblower", "conspiracy",
    "hoax", "censored", "bombshell", "miracle", "alert", "warning",
    "unbelievable", "coverup", "cabal", "urgent", "share", "leaked", "leak",
    "suppressed", "hidden", "mainstream", "elite", "elites", "bunkers",
    "fabricated", "terrified", "scandal", "exclusive", "rumors", "unverified",
    "unconfirmed", "forbidden", "truth", "lied", "blackout", "anonymous",
})

ATTRIBUTION_LEXICON = frozenset({
    "according", "reported", "official", "officials", "study", "researchers",
    "data", "committee", "published", "survey", "analysts", "regulators",
    "peer", "reviewed", "statement", "statements", "estimates", "findings",
    "spokesperson", "agency", "agencies", "department", "percent", "audit",
    "auditors", "report", "quarterly", "statistics", "methodology", "trial",
})

STYLOMETRIC_FEATURE_NAMES = [
    "word_count_log",
    "avg_word_len",
    "avg_sentence_len",
    "lexical_diversity",
    "uppercase_ratio",
    "all_caps_word_ratio",
    "exclamation_density",
    "question_density",
    "digit_density",
    "sensational_cue_ratio",
    "attribution_cue_ratio",
]


def compute_stylometric_dict(text: str) -> dict[str, float]:
    """Compute quantitative linguistic & stylometric features for a single text."""
    if not isinstance(text, str) or not text.strip():
        return {name: 0.0 for name in STYLOMETRIC_FEATURE_NAMES}

    char_len = max(len(text), 1)
    words_raw = re.findall(r"[A-Za-z0-9']+", text)
    alpha_words = re.findall(r"[A-Za-z]+", text)
    sentences = split_sentences(text) or [text.strip()]

    word_count = len(words_raw)
    alpha_chars = [c for c in text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    all_caps_words = [w for w in alpha_words if len(w) >= 2 and w.isupper()]

    lower_alpha = [w.lower() for w in alpha_words]
    total_alpha_words = max(len(lower_alpha), 1)
    unique_alpha = len(set(lower_alpha))

    sensational_hits = sum(1 for w in lower_alpha if w in SENSATIONAL_LEXICON)
    attribution_hits = sum(1 for w in lower_alpha if w in ATTRIBUTION_LEXICON)

    exclamations = text.count("!")
    questions = text.count("?")
    digits = sum(1 for c in text if c.isdigit())

    return {
        "word_count_log": round(math.log1p(word_count), 4),
        "avg_word_len": round(
            sum(len(w) for w in words_raw) / max(word_count, 1), 4
        ),
        "avg_sentence_len": round(word_count / max(len(sentences), 1), 4),
        "lexical_diversity": round(unique_alpha / total_alpha_words, 4),
        "uppercase_ratio": round(len(upper_chars) / max(len(alpha_chars), 1), 4),
        "all_caps_word_ratio": round(len(all_caps_words) / total_alpha_words, 4),
        "exclamation_density": round((exclamations / char_len) * 100.0, 4),
        "question_density": round((questions / char_len) * 100.0, 4),
        "digit_density": round((digits / char_len) * 100.0, 4),
        "sensational_cue_ratio": round(sensational_hits / total_alpha_words, 4),
        "attribution_cue_ratio": round(attribution_hits / total_alpha_words, 4),
    }


class TextCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying deterministic NLP preprocessing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [preprocess_text(text) for text in X]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["cleaned_text"], dtype=object)


class StylometricTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer extracting a dense matrix of stylometric features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            feats = compute_stylometric_dict(text)
            rows.append([feats[name] for name in STYLOMETRIC_FEATURE_NAMES])
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(STYLOMETRIC_FEATURE_NAMES, dtype=object)
