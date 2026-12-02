# Multi-Class News Classification Study

A controlled comparative study evaluating **eight classification architectures** across **three text preprocessing regimes** on a four-class news headline and description benchmark (Sports, World News, Business, and Science & Technology).

**Course:** CSE440 — Natural Language Processing (Group 09), Brac University  
**Authors:** Mahamudul Islam Shaikh (`23241017`) & Ahetasham Shifat (`23201216`)  
**Paper:** [Multi_Class_News_Classification_Study.pdf](docs/Multi_Class_News_Classification_Study.pdf)

---

## Key Findings

1. **Best Overall System:** **Bidirectional LSTM** with **Extreme preprocessing** achieved **91.94% accuracy** and **0.9192 Macro-F1** across the 12,000-sample test split.
2. **Preprocessing Impact:** Aggressive normalization (`Extreme`: HTML stripping, lowercasing, URL/punctuation removal, stopword filtering, and Porter stemming) improved Macro-F1 for every model over raw text (`None`) except `SimpleRNN`, raising the eight-model average Macro-F1 from **0.8721** (`None`) to **0.8980** (`Extreme`)—with Bi-LSTM gaining **+4.01 percentage points** (`0.8791` to `0.9192`).
3. **Recurrent Stability & Bidirectionality:** Gated sequence models (`LSTM`, `Bi-LSTM`, `GRU`, `Bi-GRU`) remained stable across all regimes, whereas `SimpleRNN` collapsed under `Optimum` preprocessing (`Macro-F1 = 0.1923`, pulling the `Optimum` eight-model average down to **0.8179**). Across all recurrent architectures, bidirectional models averaged **0.8924** Macro-F1 versus **0.8052** for unidirectional variants.
4. **Classical Baseline Competitiveness:** TF-IDF + Logistic Regression achieved **91.15% accuracy** (`0.9112` Macro-F1) under `Extreme` preprocessing—within 0.8 percentage points of the top neural model at a fraction of the compute cost.

---

## Experimental Results

Macro-F1 scores across all 24 `(Model × Preprocessing)` runs from [`results/`](results/):

| Model | None | Optimum | Extreme | Best Regime |
| :--- | :---: | :---: | :---: | :---: |
| Bidirectional_LSTM | 0.8791 | 0.9157 | **0.9192** | Extreme |
| LSTM | 0.8795 | 0.9134 | **0.9185** | Extreme |
| GRU | 0.8760 | 0.9112 | **0.9146** | Extreme |
| Bidirectional_GRU | 0.8712 | 0.9112 | **0.9146** | Extreme |
| Deep Neural Network | 0.8933 | 0.9022 | **0.9137** | Extreme |
| Logistic Regression | 0.8973 | 0.9071 | **0.9112** | Extreme |
| Bidirectional_SimpleRNN | 0.8395 | 0.8899 | **0.8911** | Extreme |
| SimpleRNN | **0.8405** | 0.1923 | 0.8009 | None |

### Per-Class F1 Breakdown (`Extreme` Preprocessing)

| Model | Sports | World News | Business | Sci & Tech | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bidirectional_LSTM | **0.8837** | 0.8980 | 0.9730 | **0.9221** | **0.9194** | **0.9192** |
| LSTM | 0.8815 | **0.8989** | **0.9740** | 0.9195 | 0.9188 | 0.9185 |
| GRU | 0.8770 | 0.8940 | 0.9720 | 0.9155 | 0.9148 | 0.9146 |
| Bidirectional_GRU | 0.8779 | 0.8900 | 0.9717 | 0.9188 | 0.9148 | 0.9146 |
| Deep Neural Network | 0.8830 | 0.8916 | 0.9663 | 0.9138 | 0.9141 | 0.9137 |
| Logistic Regression | 0.8802 | 0.8877 | 0.9622 | 0.9149 | 0.9115 | 0.9112 |
| Bidirectional_SimpleRNN | 0.8547 | 0.8584 | 0.9588 | 0.8925 | 0.8916 | 0.8911 |
| SimpleRNN | 0.6789 | 0.7161 | 0.9539 | 0.8549 | 0.8014 | 0.8009 |

<p align="center">
  <img src="reports/figures/fig1_all_models_all_preprocessing.png" alt="Macro-F1 across all models and preprocessing regimes" width="95%">
</p>

<p align="center">
  <img src="reports/figures/fig2_preprocessing_average_comparison.png" alt="Mean Accuracy and Macro-F1 per preprocessing regime" width="85%">
</p>

<p align="center">
  <img src="reports/figures/fig3_perclass_heatmap_Extreme.png" alt="Per-class F1 heatmap under Extreme preprocessing" width="75%">
</p>

---

## Methodology Overview

- **Dataset:** Four-class news dataset (`text`, `label`) wrapped in HTML boilerplate. After removing 29,004 exact duplicate rows from the 88,829 raw training samples (leaving **59,996** deduplicated training samples across near-balanced classes, split 90/10 stratified into train/validation, plus **12,000** held-out test samples).
- **Preprocessing Regimes:**
  - `None`: Raw text preserved as-is (`max_features=5000` for TF-IDF).
  - `Optimum`: HTML tag stripping, lowercasing, URL removal, digit-to-`num` normalization, punctuation removal, NLTK + corpus-specific stopword filtering (`news`, `headlines`, `reuters`, `ap`, `html`, `br`, etc.), and short-token filtering without stemming (`max_features=10000` for TF-IDF).
  - `Extreme`: Aggressive normalization with stopword removal and Porter stemming (`max_features=10000` for TF-IDF).
- **Representations & Models:**
  - **TF-IDF (`ngram_range=(1, 2)`, `min_df=2`):** Multinomial Logistic Regression (`saga`, `class_weight="balanced"`, tuned `C`) and a 4-layer Dense DNN (`512 → 256 → 128 → 4`, BatchNorm + Dropout, tuned learning rate).
  - **Skip-gram Word2Vec (`vector_size=100`, `window=5`, `sg=1`) + Keras `Tokenizer` (`num_words=30000`, `max_len=50`):** `SimpleRNN`, `GRU`, `LSTM`, and their `Bidirectional` variants (grid-searched over units `{64, 128, 256}` and dropout `{0.2, 0.4, 0.5}`).

---

## Repository Structure

```text
news-classification-study/
├── docs/
│   └── Multi_Class_News_Classification_Study.pdf   # IEEE-format project report
├── notebooks/
│   ├── 01_baseline_no_preprocessing.ipynb          # Full pipeline & outputs (None regime)
│   ├── 02_optimum_preprocessing.ipynb              # Deduplication + EDA + Optimum regime
│   └── 03_cross_strategy_comparison.ipynb          # Cross-regime tables & figures
├── reports/
│   └── figures/                                    # Exported comparison charts & heatmaps
├── results/
│   ├── results_None.json                           # Saved test metrics (None)
│   ├── results_Optimum.json                        # Saved test metrics (Optimum)
│   └── results_Extreme.json                        # Saved test metrics (Extreme)
├── scripts/
│   ├── generate_figures.py                         # Regenerate Figures 1-4 locally
│   └── summarize_results.py                        # Print cross-regime Markdown summary
├── src/
│   ├── config.py                                   # Shared constants & hyperparameters
│   ├── evaluation.py                               # Result loading & aggregation helpers
│   ├── models.py                                   # LR, DNN, and RNN builders
│   └── preprocessing.py                            # None, Optimum, and Extreme cleaners
├── tests/
│   ├── test_preprocessing.py                       # Unit tests for text normalization
│   └── test_results.py                             # Schema & metric integrity checks
├── requirements.txt
└── README.md
```

> **Note on Notebooks:** `notebooks/01_baseline_no_preprocessing.ipynb` and `notebooks/02_optimum_preprocessing.ipynb` preserve the full Colab execution outputs for the `None` and `Optimum` experiments. The `Extreme` experiment outputs are captured in `results/results_Extreme.json`, analyzed in `notebooks/03_cross_strategy_comparison.ipynb`, and implemented in `src/preprocessing.py` (`clean_extreme`).

---

## Quick Start

### 1. Summarize Metrics & Run Integrity Tests (Standard Library Only)

```bash
python3 scripts/summarize_results.py
python3 -m unittest discover -s tests -v
```

### 2. Regenerate Comparison Figures Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 scripts/generate_figures.py
```

### 3. Run Notebooks

- To review the trained runs and confusion matrices directly, open any notebook under [`notebooks/`](notebooks/).
- `notebooks/03_cross_strategy_comparison.ipynb` automatically loads from local `../results/` when run inside the repository and falls back to Google Drive if executed standalone in Colab.
