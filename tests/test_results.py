"""Tests for result loading, schema integrity, and cross-strategy aggregation."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.evaluation import (
    compute_cross_strategy_summary,
    load_results,
    normalize_model_name,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


class ResultsIntegrityTests(unittest.TestCase):
    def test_normalize_model_name(self) -> None:
        self.assertEqual(normalize_model_name("Bidirectional_LSTM_V1"), "Bidirectional_LSTM")
        self.assertEqual(normalize_model_name("Logistic Regression"), "Logistic Regression")

    def test_load_results_schema_and_counts(self) -> None:
        records = load_results(RESULTS_DIR)
        self.assertEqual(len(records), 24)
        required_keys = {
            "Preprocessing",
            "Model",
            "Accuracy",
            "Macro-F1",
            "F1_Sports",
            "F1_World",
            "F1_Business",
            "F1_SciTech",
        }
        for row in records:
            self.assertTrue(required_keys.issubset(row.keys()))
            self.assertGreaterEqual(row["Accuracy"], 0.0)
            self.assertLessEqual(row["Accuracy"], 1.0)
            self.assertGreaterEqual(row["Macro-F1"], 0.0)
            self.assertLessEqual(row["Macro-F1"], 1.0)

    def test_cross_strategy_summary_matches_reported_winners(self) -> None:
        records = load_results(RESULTS_DIR)
        summary = compute_cross_strategy_summary(records)

        self.assertEqual(summary["best_overall"]["Model"], "Bidirectional_LSTM")
        self.assertEqual(summary["best_overall"]["Preprocessing"], "Extreme")
        self.assertAlmostEqual(summary["best_overall"]["Macro-F1"], 0.919224, places=6)
        self.assertEqual(summary["best_regime"], "Extreme")
        self.assertGreater(
            summary["bidirectional_mean_macro_f1"],
            summary["unidirectional_mean_macro_f1"],
        )


if __name__ == "__main__":
    unittest.main()
