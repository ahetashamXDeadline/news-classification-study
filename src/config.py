"""Shared configuration constants matching the experimental setup."""

SEED: int = 42

CLASS_NAMES: list[str] = [
    "Sports",
    "World News",
    "Business",
    "Science and Technology",
]

PREPROCESSING_REGIMES: tuple[str, ...] = ("None", "Optimum", "Extreme")

# Domain-specific noise tokens identified during exploratory data analysis
# (HTML markup remnants and generic wire-service terms).
EDA_NOISE_TOKENS: frozenset[str] = frozenset(
    {
        "news",
        "headlines",
        "b",
        "br",
        "markup",
        "read",
        "more",
        "html",
        "body",
        "new",
        "reuters",
        "said",
        "ap",
        "lt",
        "gt",
        "nbsp",
        "http",
        "www",
        "com",
    }
)

# Sequence and representation hyperparameters
MAX_SEQUENCE_LEN: int = 50
TOKENIZER_NUM_WORDS: int = 30000
WORD2VEC_DIM: int = 100
WORD2VEC_WINDOW: int = 5
WORD2VEC_MIN_COUNT: int = 1

# Google Drive source file IDs used in the Colab training notebooks
DATASET_GDRIVE_IDS: dict[str, str] = {
    "train": "1GTZiuK3VaEKPsG82oAaWfOnQQ4oeXQ-e",
    "test": "1CmPPAwO64uUTBvUMThrfYNG3XjtR8wFc",
}
