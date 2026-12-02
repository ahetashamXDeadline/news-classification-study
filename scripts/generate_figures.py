"""Regenerate Figures 1-4 from results/*.json without Google Colab dependencies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, PREPROCESSING_REGIMES
from src.evaluation import load_results

COLORS = {"None": "#e74c3c", "Extreme": "#f39c12", "Optimum": "#2ecc71"}
ORDERED_LABELS = ["None", "Extreme", "Optimum"]


def generate_all_figures(results_dir: Path, output_dir: Path) -> list[Path]:
    """Generate and save all comparison figures to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    master_df = pd.DataFrame(load_results(results_dir, regimes=PREPROCESSING_REGIMES))
    saved_paths: list[Path] = []

    models = master_df["Model"].unique()
    x = np.arange(len(models))
    width = 0.25

    # Figure 1: Grouped bar chart across all models and preprocessing regimes
    fig, ax = plt.subplots(figsize=(18, 6))
    for i, prep in enumerate(ORDERED_LABELS):
        subset = master_df[master_df["Preprocessing"] == prep].set_index("Model")
        vals = [subset.loc[m, "Macro-F1"] if m in subset.index else 0 for m in models]
        bars = ax.bar(
            x + i * width,
            vals,
            width,
            label=f"{prep} preprocessing",
            color=COLORS[prep],
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.003,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Macro-F1 Score", fontsize=12)
    ax.set_title(
        "Figure 1 — Macro-F1 Score: All Models × All Preprocessing Strategies",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
    ax.set_ylim(0.70, 1.02)
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    fig.tight_layout()
    p1 = output_dir / "fig1_all_models_all_preprocessing.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # Figure 2: Mean Accuracy & Macro-F1 per preprocessing strategy
    summary = master_df.groupby("Preprocessing")[["Accuracy", "Macro-F1"]].mean().loc[ORDERED_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Figure 2 — Average Performance per Preprocessing Strategy",
        fontsize=13,
        fontweight="bold",
    )
    for ax, metric in zip(axes, ["Accuracy", "Macro-F1"]):
        bars = ax.bar(
            summary.index,
            summary[metric],
            color=[COLORS[p] for p in summary.index],
            edgecolor="white",
            width=0.45,
        )
        for bar, val in zip(bars, summary[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )
        ax.set_title(f"Mean {metric}", fontsize=12, fontweight="bold")
        ax.set_ylabel(metric, fontsize=11)
        ax.set_ylim(0.80, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p2 = output_dir / "fig2_preprocessing_average_comparison.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # Figure 3: Per-class F1 heatmaps (one per preprocessing regime)
    f1_cols = ["F1_Sports", "F1_World", "F1_Business", "F1_SciTech"]
    for prep in ORDERED_LABELS:
        subset = (
            master_df[master_df["Preprocessing"] == prep]
            .sort_values("Macro-F1", ascending=False)
            .reset_index(drop=True)
        )
        heatmap_data = subset.set_index("Model")[f1_cols]
        heatmap_data.columns = CLASS_NAMES

        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt=".3f",
            cmap="YlGn",
            vmin=0.75,
            vmax=1.0,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": "F1-Score", "shrink": 0.8},
            ax=ax,
        )
        ax.set_title(
            f"Figure 3 — Per-class F1 Heatmap ({prep} Preprocessing)\n"
            "Darker green = better. Models ranked best → worst by Macro-F1.",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("News Category", fontsize=11)
        ax.set_ylabel("Model", fontsize=11)
        ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right", fontsize=10)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
        fig.tight_layout()
        p3 = output_dir / f"fig3_perclass_heatmap_{prep}.png"
        fig.savefig(p3, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p3)

    # Figure 4: Macro-F1 trajectory across preprocessing strategies
    fig, ax = plt.subplots(figsize=(14, 6))
    for model in models:
        m_data = (
            master_df[master_df["Model"] == model]
            .set_index("Preprocessing")
            .reindex(ORDERED_LABELS)
        )
        ax.plot(
            ORDERED_LABELS,
            m_data["Macro-F1"].values,
            marker="o",
            linewidth=1.5,
            markersize=6,
            label=model,
            alpha=0.8,
        )
    ax.set_xlabel("Preprocessing Strategy", fontsize=12)
    ax.set_ylabel("Macro-F1 Score", fontsize=12)
    ax.set_title(
        "Figure 4 — Model Performance Trajectory Across Preprocessing Strategies",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.set_ylim(0.70, 1.02)
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    p4 = output_dir / "fig4_trajectory_line_chart.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "figures")
    args = parser.parse_args()

    paths = generate_all_figures(args.results_dir, args.output_dir)
    for path in paths:
        print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
