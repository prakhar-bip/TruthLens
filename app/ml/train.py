"""
End-to-end Core ML training, cross-validation, evaluation, and export pipeline.

Usage:
    python -m app.ml.train
"""

import csv
from datetime import datetime, timezone
import json
import os
import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from app.ml.features import StylometricTransformer, TextCleaner

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "app", "models")


def _load_csv_dataset(csv_path: str, text_col: str = "text", label_col: str = "label"):
    """Load and deduplicate text/label rows from CSV using stdlib csv."""
    texts = []
    labels = []
    seen = set()

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get(text_col) or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            texts.append(text)
            labels.append(int(row[label_col]))

    return texts, np.asarray(labels, dtype=np.int64)


def build_credibility_pipeline(classifier) -> Pipeline:
    """Build full raw-text -> features -> classifier Pipeline for Credibility."""
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                Pipeline([
                    ("clean", TextCleaner()),
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            max_features=8000,
                            min_df=2,
                            sublinear_tf=True,
                        ),
                    ),
                ]),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=6000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "stylometry",
                Pipeline([
                    ("extract", StylometricTransformer()),
                    ("scale", StandardScaler()),
                ]),
            ),
        ]
    )
    return Pipeline([
        ("features", features),
        ("classifier", classifier),
    ])


def build_bias_pipeline(classifier) -> Pipeline:
    """Build full raw-text -> features -> classifier Pipeline for Political Bias."""
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                Pipeline([
                    ("clean", TextCleaner()),
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            max_features=8000,
                            min_df=2,
                            sublinear_tf=True,
                        ),
                    ),
                ]),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=6000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline([
        ("features", features),
        ("classifier", classifier),
    ])


def _select_and_evaluate(
    task_name: str,
    X: list[str],
    y: np.ndarray,
    pipeline_builder,
    candidates: list[tuple[str, object]],
    label_names: list[str],
    is_binary: bool,
):
    """Run stratified split, 5-fold CV candidate selection, and held-out eval."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidate_results = []
    best_name = None
    best_clf = None
    best_cv_score = -1.0

    for name, clf in candidates:
        pipe = pipeline_builder(clf)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        mean_f1 = float(np.mean(scores))
        std_f1 = float(np.std(scores))
        candidate_results.append({
            "model": name,
            "cv_f1_macro_mean": round(mean_f1, 4),
            "cv_f1_macro_std": round(std_f1, 4),
        })
        if mean_f1 > best_cv_score + 1e-4:
            best_cv_score = mean_f1
            best_name = name
            best_clf = clf

    best_pipeline = pipeline_builder(best_clf)
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    y_prob = best_pipeline.predict_proba(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro"))
    rec = float(recall_score(y_test, y_pred, average="macro"))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "selected_model": best_name,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "classes": label_names,
        "cv_candidates": candidate_results,
        "test_accuracy": round(acc, 4),
        "test_precision_macro": round(prec, 4),
        "test_recall_macro": round(rec, 4),
        "test_f1_macro": round(f1, 4),
        "confusion_matrix": cm,
    }
    if is_binary:
        metrics["test_roc_auc"] = round(float(roc_auc_score(y_test, y_prob[:, 1])), 4)

    # Count extracted features
    try:
        n_features = int(best_pipeline.named_steps["features"].transform([X_train[0]]).shape[1])
        metrics["feature_count"] = n_features
    except Exception:
        pass

    print(f"\n=== {task_name} ===")
    print("CV Candidate Comparison:")
    for res in candidate_results:
        print(
            f"  - {res['model']}: F1-macro = {res['cv_f1_macro_mean']:.4f} "
            f"(+/- {res['cv_f1_macro_std']:.4f})"
        )
    print(f"Selected: {best_name}")
    print(f"Held-out Test Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=label_names))

    return best_pipeline, metrics


def train_all(
    news_csv: str | None = None,
    bias_csv: str | None = None,
    models_dir: str | None = None,
) -> dict:
    """Train both TruthLens Core ML pipelines and export artifacts + metadata."""
    news_path = news_csv or os.path.join(DATA_DIR, "news_dataset.csv")
    bias_path = bias_csv or os.path.join(DATA_DIR, "bias_dataset.csv")
    out_dir = models_dir or MODELS_DIR
    os.makedirs(out_dir, exist_ok=True)

    X_news, y_news = _load_csv_dataset(news_path, text_col="text", label_col="label")
    X_bias, y_bias = _load_csv_dataset(bias_path, text_col="text", label_col="label")

    credibility_candidates = [
        ("LogisticRegression", LogisticRegression(C=1.5, max_iter=1000, random_state=RANDOM_STATE)),
        ("SGDClassifier", SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, random_state=RANDOM_STATE)),
        ("CalibratedLinearSVC", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=RANDOM_STATE), cv=3)),
    ]

    bias_candidates = [
        ("LogisticRegression", LogisticRegression(C=1.5, max_iter=1000, random_state=RANDOM_STATE)),
        ("SGDClassifier", SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, random_state=RANDOM_STATE)),
        ("CalibratedLinearSVC", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=RANDOM_STATE), cv=3)),
    ]

    cred_pipeline, cred_metrics = _select_and_evaluate(
        task_name="Credibility Classifier (REAL vs FAKE)",
        X=X_news,
        y=y_news,
        pipeline_builder=build_credibility_pipeline,
        candidates=credibility_candidates,
        label_names=["REAL", "FAKE"],
        is_binary=True,
    )

    bias_pipeline, bias_metrics = _select_and_evaluate(
        task_name="Political Bias Classifier (LEFT / CENTER / RIGHT)",
        X=X_bias,
        y=y_bias,
        pipeline_builder=build_bias_pipeline,
        candidates=bias_candidates,
        label_names=["LEFT", "CENTER", "RIGHT"],
        is_binary=False,
    )

    cred_model_file = os.path.join(out_dir, "credibility_pipeline.joblib")
    bias_model_file = os.path.join(out_dir, "bias_pipeline.joblib")
    metadata_file = os.path.join(out_dir, "model_metadata.json")

    joblib.dump(cred_pipeline, cred_model_file, compress=3)
    joblib.dump(bias_pipeline, bias_model_file, compress=3)

    metadata = {
        "pipeline_version": "2.0.0-core-ml",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "scikit_learn_version": sklearn.__version__,
        "llm_integrations": False,
        "tasks": {
            "credibility": cred_metrics,
            "political_bias": bias_metrics,
        },
    }

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nExported pipelines to {out_dir}:")
    print(f"  - {os.path.basename(cred_model_file)}")
    print(f"  - {os.path.basename(bias_model_file)}")
    print(f"  - {os.path.basename(metadata_file)}")
    return metadata


if __name__ == "__main__":
    train_all()
