"""Result loading, aggregation, and evaluation helpers."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from src.config import CLASS_NAMES, PREPROCESSING_REGIMES

_VERSION_SUFFIX_RE = re.compile(r"_V\d+$")


def normalize_model_name(name: str) -> str:
    """Strip trailing experiment version suffixes such as ``_V1``."""
    return _VERSION_SUFFIX_RE.sub("", name)


def load_results(
    results_dir: str | Path = "results",
    regimes: tuple[str, ...] = PREPROCESSING_REGIMES,
) -> list[dict[str, Any]]:
    """Load and combine per-regime JSON result files with normalized model names."""
    base = Path(results_dir)
    records: list[dict[str, Any]] = []
    for regime in regimes:
        path = base / f"results_{regime}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing result file: {path}")
        with path.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)
        for row in rows:
            cleaned = dict(row)
            cleaned["Model"] = normalize_model_name(cleaned["Model"])
            records.append(cleaned)
    return records


def compute_cross_strategy_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-preprocessing summary statistics from loaded result records."""
    if not records:
        raise ValueError("Cannot summarize an empty records list.")

    best_overall = max(records, key=lambda r: r["Macro-F1"])

    by_regime: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_regime[row["Preprocessing"]].append(row)
        by_model[row["Model"]].append(row)

    regime_means = {
        regime: {
            "mean_accuracy": mean(r["Accuracy"] for r in rows),
            "mean_macro_f1": mean(r["Macro-F1"] for r in rows),
        }
        for regime, rows in by_regime.items()
    }

    model_means = {
        model: mean(r["Macro-F1"] for r in rows)
        for model, rows in by_model.items()
    }

    bi_scores = [
        r["Macro-F1"] for r in records if "Bidirectional" in r["Model"]
    ]
    uni_scores = [
        r["Macro-F1"]
        for r in records
        if "Bidirectional" not in r["Model"]
        and any(arch in r["Model"] for arch in ("SimpleRNN", "GRU", "LSTM"))
    ]

    best_regime = max(regime_means, key=lambda k: regime_means[k]["mean_macro_f1"])
    worst_regime = min(regime_means, key=lambda k: regime_means[k]["mean_macro_f1"])
    best_avg_model = max(model_means, key=lambda k: model_means[k])

    return {
        "total_runs": len(records),
        "best_overall": best_overall,
        "best_regime": best_regime,
        "worst_regime": worst_regime,
        "best_avg_model": best_avg_model,
        "regime_means": regime_means,
        "model_means": model_means,
        "bidirectional_mean_macro_f1": mean(bi_scores) if bi_scores else None,
        "unidirectional_mean_macro_f1": mean(uni_scores) if uni_scores else None,
    }


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    class_names: list[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, and per-class metrics using scikit-learn."""
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
    )
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro-F1": float(f1_score(y_true, y_pred, average="macro")),
        "report": report,
    }
