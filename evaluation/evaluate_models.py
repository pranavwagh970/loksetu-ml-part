"""Evaluate the current LokSetu text-classification model and save metrics.

Run from the project folder with:

    python evaluation/evaluate_models.py

The script evaluates priority and department suggestions. Duplicate detection is
reported as unavailable until duplicate_group_id labels are added to the CSV.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "loksetu_combined_training_dataset.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RANDOM_STATE = 42


DEPARTMENT_RULES = {
    "solid waste": ("sanitation", "waste management", "garbage", "dumping"),
    "water supply": ("water", "waterworks", "water management"),
    "drainage": ("drainage",),
    "roads": ("road", "roads", "highways", "pothole"),
    "electrical": ("electrical", "electric"),
    "garden and parks": ("park", "garden", "recreation"),
    "traffic": ("traffic", "parking"),
    "public safety": ("public safety",),
    "noise control": ("noise",),
    "community services": ("community", "event management"),
}


def normalize_department(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    for department, keywords in DEPARTMENT_RULES.items():
        if any(keyword in text for keyword in keywords):
            return department
    return "other"


def safe_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH).fillna("")
    for column in ("description", "category", "secondary_category"):
        data[column] = data[column].astype(str)
    data["model_text"] = (
        data["description"] + " " + data["category"] + " " + data["secondary_category"]
    ).str.strip()
    data["department_target"] = data["department_label"].map(normalize_department)
    return data


def make_pipeline(model_name: str) -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        max_features=5000,
    )

    if model_name == "logistic_regression":
        estimator = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    elif model_name == "linear_svm":
        estimator = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
    elif model_name == "multinomial_nb":
        estimator = MultinomialNB(alpha=0.1)
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("tfidf", vectorizer), ("model", estimator)])


# Logistic Regression is the model currently used by streamlit_app.py.
# Other model implementations remain in make_pipeline() for possible future
# comparisons, but they are not evaluated or shown by the current pipeline.
MODEL_NAMES = OrderedDict([("logistic_regression", "Logistic Regression")])


def multiclass_brier_score(y_true: np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> float | None:
    """Return the multiclass Brier score; lower is better."""
    if probabilities is None:
        return None
    class_to_index = {value: index for index, value in enumerate(classes)}
    encoded = np.zeros_like(probabilities, dtype=float)
    for row, label in enumerate(y_true):
        if label in class_to_index:
            encoded[row, class_to_index[label]] = 1.0
    return float(np.mean(np.sum((probabilities - encoded) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> float | None:
    """Estimate ECE over ten confidence bins; lower is better."""
    if probabilities is None or len(y_true) == 0:
        return None
    prediction_indexes = np.argmax(probabilities, axis=1)
    predictions = classes[prediction_indexes]
    confidence = np.max(probabilities, axis=1)
    correct = predictions == y_true
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, 11)[:-1]:
        upper = lower + 0.1
        selected = (confidence >= lower) & ((confidence < upper) if upper < 1.0 else (confidence <= upper))
        if selected.any():
            ece += float(selected.mean()) * abs(float(correct[selected].mean()) - float(confidence[selected].mean()))
    return float(ece)


def probability_estimate(model: Pipeline, features: Any) -> tuple[np.ndarray | None, str]:
    """Get probabilities when available, or softmax-normalized SVM scores."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features), "predict_proba"
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features))
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities, "softmax(decision_function)"
    return None, "unavailable"


def evaluate_task(
    data: pd.DataFrame,
    task_name: str,
    target_column: str,
    cv_folds: int,
    test_size: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labelled = data[data[target_column].astype(str).str.strip() != ""].copy()
    if labelled[target_column].nunique() < 2:
        return [], {"status": "skipped", "reason": "Fewer than two target classes."}

    x = labelled["model_text"]
    y = labelled[target_column].to_numpy()
    train_x, test_x, train_y, test_y = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
        "f1_weighted": make_scorer(f1_score, average="weighted", zero_division=0),
    }
    rows: list[dict[str, Any]] = []

    for model_key, model_label in MODEL_NAMES.items():
        estimator = make_pipeline(model_key)
        started = time.perf_counter()
        cv_result = cross_validate(
            estimator,
            x,
            y,
            cv=folds,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        cv_seconds = time.perf_counter() - started

        holdout_model = clone(estimator)
        holdout_model.fit(train_x, train_y)
        predictions = holdout_model.predict(test_x)
        probabilities, confidence_source = probability_estimate(holdout_model, test_x)
        classes = np.asarray(holdout_model.classes_)
        holdout_metrics = {
            "holdout_accuracy": float(accuracy_score(test_y, predictions)),
            "holdout_balanced_accuracy": float(balanced_accuracy_score(test_y, predictions)),
            "holdout_precision_macro": float(precision_score(test_y, predictions, average="macro", zero_division=0)),
            "holdout_recall_macro": float(recall_score(test_y, predictions, average="macro", zero_division=0)),
            "holdout_f1_macro": float(f1_score(test_y, predictions, average="macro", zero_division=0)),
            "holdout_f1_weighted": float(f1_score(test_y, predictions, average="weighted", zero_division=0)),
            "brier_score": multiclass_brier_score(test_y, probabilities, classes),
            "expected_calibration_error": expected_calibration_error(test_y, probabilities, classes),
            "confidence_source": confidence_source,
        }

        report = classification_report(test_y, predictions, output_dict=True, zero_division=0)
        report_path = RESULTS_DIR / f"{safe_name(task_name)}_{safe_name(model_key)}_classification_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        labels = list(classes)
        matrix = confusion_matrix(test_y, predictions, labels=labels)
        matrix_path = RESULTS_DIR / f"{safe_name(task_name)}_{safe_name(model_key)}_confusion_matrix.csv"
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(matrix_path)

        rows.append(
            {
                "task": task_name,
                "model": model_label,
                "model_key": model_key,
                "labelled_rows": int(len(labelled)),
                "test_rows": int(len(test_y)),
                "classes": int(len(classes)),
                "cv_folds": int(cv_folds),
                "cv_seconds": round(cv_seconds, 3),
                **{f"cv_{metric}_mean": float(np.mean(cv_result[f"test_{metric}"])) for metric in scoring},
                **{f"cv_{metric}_std": float(np.std(cv_result[f"test_{metric}"])) for metric in scoring},
                **holdout_metrics,
            }
        )

    task_rows = [row for row in rows if row["task"] == task_name]
    best = max(task_rows, key=lambda row: (row["cv_f1_macro_mean"], row["cv_balanced_accuracy_mean"]))
    summary = {
        "status": "evaluated",
        "labelled_rows": len(labelled),
        "recommended_by_macro_f1": best["model"],
        "selection_metric": "cv_f1_macro_mean",
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LokSetu complaint models.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of stratified CV folds (default: 5).")
    parser.add_argument("--test-size", type=float, default=0.20, help="Holdout fraction (default: 0.20).")
    args = parser.parse_args()
    if args.cv_folds < 2:
        raise SystemExit("--cv-folds must be at least 2")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    priority_rows, priority_summary = evaluate_task(data, "priority", "priority_label", args.cv_folds, args.test_size)
    department_rows, department_summary = evaluate_task(data, "department", "department_target", args.cv_folds, args.test_size)
    comparison = priority_rows + department_rows
    pd.DataFrame(comparison).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    duplicate_labels = data["duplicate_group_id"].astype(str).str.strip()
    duplicate_status = {
        "status": "skipped" if not duplicate_labels.ne("").any() else "needs_group_evaluation",
        "labelled_rows": int(duplicate_labels.ne("").sum()),
        "reason": "No confirmed duplicate_group_id labels exist; add reviewed duplicate groups before calculating precision/recall.",
    }
    report = {
        "dataset": str(DATA_PATH.name),
        "dataset_rows": int(len(data)),
        "random_state": RANDOM_STATE,
        "test_size": args.test_size,
        "cv_folds": args.cv_folds,
        "tasks": {
            "priority": priority_summary,
            "department": department_summary,
            "duplicate_detection": duplicate_status,
        },
        "results_file": "model_comparison.csv",
        "notes": [
            "Cross-validation means and standard deviations are the primary comparison.",
            "Holdout metrics are included as a second check on an unseen 20% split.",
            "SVM confidence metrics use softmax-normalized decision scores and are not calibrated probabilities.",
            "The dataset is a prototype mix and does not establish Pune production performance.",
        ],
    }
    (RESULTS_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Evaluation complete. Results saved in: {RESULTS_DIR}")
    print(pd.DataFrame(comparison)[["task", "model", "cv_f1_macro_mean", "cv_f1_macro_std", "holdout_f1_macro"]].to_string(index=False))
    print("Duplicate evaluation:", duplicate_status["status"])


if __name__ == "__main__":
    main()
