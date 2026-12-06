"""
Core ML & Classical NLP Analysis Service for TruthLens.

Zero LLMs or external generative APIs: combines trained scikit-learn
Pipelines (TF-IDF word/char n-grams + stylometry + linear classifiers),
NLTK VADER lexicon sentiment analysis, linear coefficient feature attribution,
and unsupervised TF-IDF sentence centrality extraction.
"""

import json
import os
import re
import joblib
import nltk
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.ml.features import compute_stylometric_dict
from app.utils.text_processor import preprocess_text, split_sentences

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODELS_DIR = os.path.join(BASE_DIR, "app", "models")
BUNDLED_NLTK_DATA = os.path.join(BASE_DIR, "app", "nltk_data")

if os.path.exists(BUNDLED_NLTK_DATA) and BUNDLED_NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, BUNDLED_NLTK_DATA)

_STEMMER = SnowballStemmer("english")


def _load_vader() -> SentimentIntensityAnalyzer:
    """Initialize VADER from bundled offline lexicon with /tmp fallback."""
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        fallback_dir = "/tmp/nltk_data" if os.name != "nt" else os.path.join(BASE_DIR, "app", "nltk_data")
        os.makedirs(fallback_dir, exist_ok=True)
        if fallback_dir not in nltk.data.path:
            nltk.data.path.insert(0, fallback_dir)
        nltk.download("vader_lexicon", download_dir=fallback_dir, quiet=True)
        return SentimentIntensityAnalyzer()


_SIA = _load_vader()


def _extract_linear_coef(classifier) -> np.ndarray | None:
    """Extract linear weight matrix uniformly from LogisticRegression, SGD, or CalibratedLinearSVC."""
    if hasattr(classifier, "coef_"):
        return np.asarray(classifier.coef_, dtype=np.float64)
    if hasattr(classifier, "calibrated_classifiers_"):
        coefs = []
        for cal_clf in classifier.calibrated_classifiers_:
            base = getattr(cal_clf, "estimator", None) or getattr(cal_clf, "base_estimator", None)
            if base is not None and hasattr(base, "coef_"):
                coefs.append(np.asarray(base.coef_, dtype=np.float64))
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def _build_stem_surface_map(text: str) -> dict[str, str]:
    """Map stemmed tokens back to readable surface words appearing in the input text."""
    surface_map: dict[str, str] = {}
    for raw_word in re.findall(r"[A-Za-z0-9]+", text.lower()):
        stem = _STEMMER.stem(raw_word)
        if stem not in surface_map and len(raw_word) > 1:
            surface_map[stem] = raw_word
    return surface_map


def _humanize_ngram(ngram: str, surface_map: dict[str, str]) -> str:
    """Convert stemmed n-gram feature back into readable article wording when possible."""
    parts = ngram.split()
    return " ".join(surface_map.get(p, p) for p in parts)


class TruthLensAnalyzer:
    """Core ML inference and explainability engine."""

    BIAS_LABELS = {0: "LEFT", 1: "CENTER", 2: "RIGHT"}

    def __init__(self, models_dir: str | None = None):
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        self.credibility_pipeline = None
        self.bias_pipeline = None
        self.model_metadata: dict = {}
        self.load_models()

    @property
    def models_loaded(self) -> bool:
        return self.credibility_pipeline is not None and self.bias_pipeline is not None

    def load_models(self):
        """Load serialized scikit-learn pipelines and evaluation metadata."""
        cred_path = os.path.join(self.models_dir, "credibility_pipeline.joblib")
        bias_path = os.path.join(self.models_dir, "bias_pipeline.joblib")
        meta_path = os.path.join(self.models_dir, "model_metadata.json")

        try:
            if os.path.exists(cred_path):
                self.credibility_pipeline = joblib.load(cred_path)
            if os.path.exists(bias_path):
                self.bias_pipeline = joblib.load(bias_path)
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    self.model_metadata = json.load(f)
        except Exception as exc:
            raise RuntimeError(f"Failed to load ML pipelines from {self.models_dir}: {exc}") from exc

    def _explain_credibility(self, text: str, surface_map: dict[str, str], top_k: int = 6) -> list[dict]:
        """Compute per-token ML feature contributions pushing toward REAL or FAKE."""
        if self.credibility_pipeline is None:
            return []

        features = self.credibility_pipeline.named_steps["features"]
        word_pipe = dict(features.transformer_list).get("word_tfidf")
        clf = self.credibility_pipeline.named_steps["classifier"]
        coef = _extract_linear_coef(clf)

        if word_pipe is None or coef is None:
            return []

        tfidf = word_pipe.named_steps["tfidf"]
        vocab = tfidf.get_feature_names_out()
        word_vec = word_pipe.transform([text])
        word_coef = coef[0, : len(vocab)]  # positive = class 1 (FAKE), negative = class 0 (REAL)

        nonzero_indices = word_vec.indices
        if len(nonzero_indices) == 0:
            return []

        contributions = []
        for idx in nonzero_indices:
            weight = float(word_vec[0, idx] * word_coef[idx])
            if abs(weight) < 1e-4:
                continue
            contributions.append({
                "term": _humanize_ngram(str(vocab[idx]), surface_map),
                "weight": round(abs(weight), 4),
                "signed_weight": round(weight, 4),
                "direction": "FAKE" if weight > 0 else "REAL",
            })

        contributions.sort(key=lambda item: item["weight"], reverse=True)
        return contributions[:top_k]

    def _explain_bias(
        self, text: str, pred_class_idx: int, bias_label: str, surface_map: dict[str, str], top_k: int = 5
    ) -> list[dict]:
        """Compute per-token ML feature contributions driving the predicted political lean."""
        if self.bias_pipeline is None:
            return []

        features = self.bias_pipeline.named_steps["features"]
        word_pipe = dict(features.transformer_list).get("word_tfidf")
        clf = self.bias_pipeline.named_steps["classifier"]
        coef = _extract_linear_coef(clf)

        if word_pipe is None or coef is None or pred_class_idx >= coef.shape[0]:
            return []

        tfidf = word_pipe.named_steps["tfidf"]
        vocab = tfidf.get_feature_names_out()
        word_vec = word_pipe.transform([text])
        class_coef = coef[pred_class_idx, : len(vocab)]

        nonzero_indices = word_vec.indices
        if len(nonzero_indices) == 0:
            return []

        signals = []
        for idx in nonzero_indices:
            weight = float(word_vec[0, idx] * class_coef[idx])
            if weight <= 1e-4:
                continue
            signals.append({
                "term": _humanize_ngram(str(vocab[idx]), surface_map),
                "weight": round(weight, 4),
                "lean": bias_label,
            })

        signals.sort(key=lambda item: item["weight"], reverse=True)
        return signals[:top_k]

    def _extract_key_sentences(self, text: str, max_sentences: int = 2) -> list[dict]:
        """Rank sentences via unsupervised TF-IDF cosine centrality to the document centroid."""
        sentences = split_sentences(text)
        if not sentences:
            return []
        if len(sentences) == 1:
            return [{"sentence": sentences[0], "centrality": 1.0}]

        try:
            vec = TfidfVectorizer(preprocessor=preprocess_text)
            matrix = vec.fit_transform(sentences)
            if matrix.shape[1] == 0:
                return [{"sentence": s, "centrality": 1.0} for s in sentences[:max_sentences]]

            centroid = np.asarray(matrix.mean(axis=0))
            sims = cosine_similarity(matrix, centroid).ravel()
            ranked_indices = np.argsort(sims)[::-1][:max_sentences]
            # Preserve original reading order among top central sentences
            selected_indices = sorted(ranked_indices.tolist())
            return [
                {"sentence": sentences[i], "centrality": round(float(sims[i]), 3)}
                for i in selected_indices
            ]
        except ValueError:
            return [{"sentence": s, "centrality": 1.0} for s in sentences[:max_sentences]]

    def _derive_linguistic_flags(
        self, stylometry: dict[str, float], prediction: str, truth_score: int, bias_label: str
    ) -> list[dict]:
        """Derive deterministic, threshold-based linguistic signals from measured ML features."""
        flags: list[dict] = []

        if stylometry["exclamation_density"] >= 0.4:
            flags.append({
                "label": f"High exclamation density ({stylometry['exclamation_density']:.2f} per 100 chars)",
                "polarity": "warning",
            })
        if stylometry["all_caps_word_ratio"] >= 0.05:
            pct = stylometry["all_caps_word_ratio"] * 100
            flags.append({
                "label": f"Elevated ALL-CAPS emphasis ({pct:.1f}% of alphabetic words)",
                "polarity": "warning",
            })
        if stylometry["sensational_cue_ratio"] >= 0.03:
            pct = stylometry["sensational_cue_ratio"] * 100
            flags.append({
                "label": f"Sensationalist / clickbait vocabulary detected ({pct:.1f}% cue ratio)",
                "polarity": "warning",
            })
        if stylometry["attribution_cue_ratio"] >= 0.03:
            pct = stylometry["attribution_cue_ratio"] * 100
            flags.append({
                "label": f"Institutional & source attribution language present ({pct:.1f}% cue ratio)",
                "polarity": "positive",
            })
        if stylometry["digit_density"] >= 0.5:
            flags.append({
                "label": f"Contains quantitative figures / numeric density ({stylometry['digit_density']:.2f} per 100 chars)",
                "polarity": "positive",
            })
        if stylometry["lexical_diversity"] >= 0.65:
            flags.append({
                "label": f"Diverse vocabulary richness (type-token ratio {stylometry['lexical_diversity']:.2f})",
                "polarity": "neutral",
            })

        if not flags:
            flags.append({
                "label": (
                    f"Credibility classified as {prediction} ({truth_score}%) with "
                    f"{bias_label} framing using TF-IDF n-gram and stylometric features"
                ),
                "polarity": "positive" if prediction == "REAL" else "warning",
            })

        return flags

    def analyze_text(self, text: str) -> dict:
        """Run end-to-end Core ML inference and explainability on raw article text."""
        if not self.models_loaded:
            raise RuntimeError("ML pipelines are not loaded. Run `python -m app.ml.train` first.")

        # 1. Credibility Prediction via full scikit-learn Pipeline
        cred_probs = self.credibility_pipeline.predict_proba([text])[0]
        cred_pred_idx = int(np.argmax(cred_probs))
        real_prob = float(cred_probs[0])
        fake_prob = float(cred_probs[1])
        prediction_label = "REAL" if cred_pred_idx == 0 else "FAKE"
        confidence = float(max(real_prob, fake_prob) * 100.0)
        truth_score = int(round(real_prob * 100))

        # 2. Sentiment Analysis via offline NLTK VADER
        sentiment_scores = _SIA.polarity_scores(text)
        compound = float(sentiment_scores["compound"])
        if compound >= 0.05:
            sentiment_label = "POSITIVE"
        elif compound <= -0.05:
            sentiment_label = "NEGATIVE"
        else:
            sentiment_label = "NEUTRAL"

        # 3. Political Bias Prediction via full scikit-learn Pipeline
        bias_probs_arr = self.bias_pipeline.predict_proba([text])[0]
        bias_pred_idx = int(np.argmax(bias_probs_arr))
        bias_label = self.BIAS_LABELS[bias_pred_idx]
        bias_probs = {
            "LEFT": round(float(bias_probs_arr[0] * 100), 1),
            "CENTER": round(float(bias_probs_arr[1] * 100), 1),
            "RIGHT": round(float(bias_probs_arr[2] * 100), 1),
        }

        # 4. Core ML Explainability & Linguistic Telemetry
        surface_map = _build_stem_surface_map(text)
        stylometry = compute_stylometric_dict(text)
        word_count = len(re.findall(r"[A-Za-z0-9']+", text))
        sentence_count = max(len(split_sentences(text)), 1)

        credibility_signals = self._explain_credibility(text, surface_map)
        bias_signals = self._explain_bias(text, bias_pred_idx, bias_label, surface_map)
        key_sentences = self._extract_key_sentences(text, max_sentences=2)
        linguistic_flags = self._derive_linguistic_flags(
            stylometry, prediction_label, truth_score, bias_label
        )

        cred_model_name = (
            self.model_metadata.get("tasks", {})
            .get("credibility", {})
            .get("selected_model", "LinearClassifier")
        )
        bias_model_name = (
            self.model_metadata.get("tasks", {})
            .get("political_bias", {})
            .get("selected_model", "LinearClassifier")
        )

        pipeline_summary = (
            f"Classified as {prediction_label} ({confidence:.1f}% confidence) by the "
            f"{cred_model_name} TF-IDF + Stylometry pipeline, with {bias_label} political "
            f"framing ({bias_probs[bias_label]}%) from the {bias_model_name} classifier "
            f"and {sentiment_label.lower()} VADER polarity (compound {compound:+.2f})."
        )

        return {
            "prediction": prediction_label,
            "confidence": round(confidence, 1),
            "truth_score": truth_score,
            "credibility_probabilities": {
                "REAL": round(real_prob * 100, 1),
                "FAKE": round(fake_prob * 100, 1),
            },
            "sentiment": {
                "label": sentiment_label,
                "score": round(compound, 2),
                "details": {
                    "pos": round(sentiment_scores["pos"] * 100, 1),
                    "neu": round(sentiment_scores["neu"] * 100, 1),
                    "neg": round(sentiment_scores["neg"] * 100, 1),
                },
            },
            "bias": {
                "label": bias_label,
                "probabilities": bias_probs,
            },
            "ml_insights": {
                "pipeline_summary": pipeline_summary,
                "credibility_signals": credibility_signals,
                "bias_signals": bias_signals,
                "key_sentences": key_sentences,
                "linguistic_flags": linguistic_flags,
                "stylometric_profile": {
                    "word_count": word_count,
                    "sentence_count": sentence_count,
                    **stylometry,
                },
                "models": {
                    "credibility_model": cred_model_name,
                    "bias_model": bias_model_name,
                    "sentiment_engine": "NLTK VADER Lexicon",
                },
            },
        }
