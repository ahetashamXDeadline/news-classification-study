"""Core modules for the Multi-Class News Classification Study."""

from src.config import CLASS_NAMES, PREPROCESSING_REGIMES, SEED
from src.evaluation import compute_cross_strategy_summary, load_results
from src.preprocessing import clean_extreme, clean_none, clean_optimum, get_preprocessor

__all__ = [
    "CLASS_NAMES",
    "PREPROCESSING_REGIMES",
    "SEED",
    "clean_extreme",
    "clean_none",
    "clean_optimum",
    "compute_cross_strategy_summary",
    "get_preprocessor",
    "load_results",
]
