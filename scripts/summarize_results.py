"""Print a formatted cross-preprocessing summary table from results/*.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import compute_cross_strategy_summary, load_results


def format_markdown_table(records: list[dict]) -> str:
    """Build a Markdown summary table of Macro-F1 across all preprocessing regimes."""
    by_model: dict[str, dict[str, float]] = {}
    for row in records:
        by_model.setdefault(row["Model"], {})[row["Preprocessing"]] = row["Macro-F1"]

    ranked = sorted(
        by_model.items(),
        key=lambda item: sum(item[1].values()) / len(item[1]),
        reverse=True,
    )

    lines = [
        "| Model | None | Optimum | Extreme | Best Regime |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for model, scores in ranked:
        best_regime = max(scores, key=scores.get)
        lines.append(
            f"| {model} | {scores['None']:.4f} | {scores['Optimum']:.4f} "
            f"| {scores['Extreme']:.4f} | {best_regime} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default=str(PROJECT_ROOT / "results"),
        help="Directory containing results_None.json, results_Optimum.json, and results_Extreme.json.",
    )
    args = parser.parse_args()

    records = load_results(args.results_dir)
    summary = compute_cross_strategy_summary(records)

    print(format_markdown_table(records))
    print()
    best = summary["best_overall"]
    print(
        f"Best overall : {best['Model']} ({best['Preprocessing']}) -> "
        f"Accuracy={best['Accuracy']:.4f}, Macro-F1={best['Macro-F1']:.4f}"
    )
    print(f"Best regime  : {summary['best_regime']} (mean Macro-F1={summary['regime_means'][summary['best_regime']]['mean_macro_f1']:.4f})")
    print(f"Worst regime : {summary['worst_regime']} (mean Macro-F1={summary['regime_means'][summary['worst_regime']]['mean_macro_f1']:.4f})")
    print(
        f"Bidirectional vs Unidirectional RNN mean Macro-F1: "
        f"{summary['bidirectional_mean_macro_f1']:.4f} vs {summary['unidirectional_mean_macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
