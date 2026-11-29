# Task 2 – Uzbek Sentiment Classification

## Overview
A sentiment classification pipeline for Uzbek product/service reviews with three classes:
**positive**, **neutral**, **negative**. It covers Uzbek-specific text cleaning, de-duplication,
a leak-free train/validation/test protocol, model selection, error analysis and a CLI for inference.

## Results (held-out test set, 23,253 reviews)

| Model | Macro-F1 | Accuracy | F1 positive | F1 neutral | F1 negative |
|---|---|---|---|---|---|
| Majority-class baseline | 0.278 | 0.717 | 0.835 | 0.000 | 0.000 |
| **Char TF-IDF (3–5) + logistic regression** | **0.673** | **0.868** | **0.934** | **0.268** | **0.816** |

- **Macro-F1 is the main metric.** The data is ~77% positive, so accuracy rewards ignoring the minority classes.
- **Neutral is the hard class.** Many reviews mix praise and criticism ("yaxshi ekan, lekin juda kichkina"),
  and star ratings are a noisy proxy for text sentiment. See the notebook's error analysis.
- Full metrics are saved to `models/metrics.json`.

---

## Dataset
`data/uzbek_sentiment_train.csv` — 352,151 reviews with columns:
- `normalized_review_text` – Uzbek user feedback
- `rating` – one of {excellent, good, fair, poor, very poor}

| Rating | Sentiment |
|---|---|
| excellent, good | positive |
| fair | neutral |
| poor, very poor | negative |

**De-duplication:** reviews are very short (median 4 words) and 117k rows are exact duplicates
("super", "ajoyib", "zo'r"...). Without removing them, ~30% of test reviews also appear in training
and the score is inflated. Duplicates are collapsed and 1,968 texts that appear with conflicting
labels are dropped, which leaves 232,525 unique reviews.

---

## Evaluation protocol
1. Clean text → map ratings → de-duplicate.
2. Stratified split: **80% train / 10% validation / 10% test**.
3. Model selection on **validation** with macro-F1 (2 models × 3 regularisation strengths + baseline).
4. Refit the winner on train + validation; evaluate **once** on test.

## Text preprocessing
- Lowercasing and apostrophe normalisation (`o‘`, `oʻ`, `o’`, `` o` `` → `o'`)
- Emoji → sentiment tokens (`EMO_POS`, `EMO_NEG`); invisible emoji modifiers (variation selectors, skin tones) removed first
- URL, e-mail and number placeholders
- Repeated punctuation and whitespace collapsed

## Models

| Model | Features | Classifier |
|---|---|---|
| A | word TF-IDF, 1–2 grams | linear SVM (SGD, hinge loss) |
| B | character TF-IDF, 3–5 grams within word boundaries | logistic regression (SGD, log loss) |

Both use `class_weight="balanced"` and sub-linear TF scaling. Model B won on validation: character
n-grams handle the very inconsistent spelling of Uzbek reviews (*zor / zo'r / zur*, *yaxshi / yahshi*).

---

## Project structure

```
task2-sentiment/
├── data/uzbek_sentiment_train.csv
├── models/
│   ├── best_model.joblib       # trained pipeline (scikit-learn version pinned in requirements.txt)
│   └── metrics.json            # validation grid + test metrics
├── notebooks/01_exploration_and_results.ipynb
├── src/
│   ├── config.py               # paths, split sizes, selection metric, label mapping
│   ├── preprocessing.py        # Uzbek text cleaning
│   ├── utils.py                # loading, de-duplication, splits
│   ├── evaluate.py             # metrics
│   ├── train.py                # training / model selection CLI
│   └── infer.py                # inference CLI
├── tests/
└── README.md
```

## Usage
From inside `task2-sentiment/`:

```bash
python -m src.train                      # ~1-2 min on a laptop; writes models/ (model + metrics)
python -m src.infer --text "Xizmat juda zo'r edi" "Umuman yoqmadi, juda yomon"
python -m pytest tests                   # unit tests
```

Example output:
```
positive	Xizmat juda zo'r edi
negative	Umuman yoqmadi, juda yomon
```

## Next steps
- Tune per-class decision thresholds on validation to improve the neutral class
- Treat the 5-level rating as an ordinal target instead of collapsing to 3 classes
- Fine-tune a multilingual transformer (e.g. XLM-R) and compare under the same protocol
- Manually relabel a sample to measure how much of the remaining error is label noise
