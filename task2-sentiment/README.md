# Task 2 – Uzbek Sentiment Classification

## Overview
This project implements a complete sentiment classification pipeline for Uzbek text.
The system classifies user feedback into three categories:

- **Positive**
- **Neutral**
- **Negative**

The model is trained using a labeled dataset of Uzbek product/service reviews and can
predict sentiment for new, unseen Uzbek sentences.

---

## Dataset
The dataset file is:

data/uzbek_sentiment_train.csv


It contains:
- `normalized_review_text` – Uzbek user feedback
- `rating` – one of {excellent, good, fair, poor, very poor}

The ratings are mapped to sentiment classes as follows:

| Rating      | Sentiment |
|-------------|-----------|
| excellent   | positive  |
| good        | positive  |
| fair        | neutral   |
| poor        | negative  |
| very poor   | negative  |

---

## Project Structure

task2_sentiment/
├── data/
│ └── uzbek_sentiment_train.csv
├── models/
│ └── best_model.joblib
├── notebooks/
│ └── 01_exploration_and_results.ipynb
├── src/
│ ├── config.py
│ ├── preprocessing.py
│ ├── utils.py
│ ├── train.py
│ ├── evaluate.py
│ └── infer.py
└── README.md


---

## Text Preprocessing
The Uzbek text is cleaned using:
- Apostrophe normalization (`o‘`, `oʻ`, `o'` → `'`)
- Emoji conversion to sentiment tokens (`EMO_POS`, `EMO_NEG`)
- URL, email, and number normalization
- Punctuation and whitespace normalization

This improves consistency and model generalization.

---

## Feature Engineering
TF-IDF vectorization is used to convert text into numerical features.

Two representations are tested:
1. **Word-level TF-IDF (1–2 grams)** – captures sentiment phrases.
2. **Character-level TF-IDF (3–5 grams)** – robust to spelling and apostrophe variations.

---

## Models
Two different models are trained:

| Model | Features | Classifier |
|------|--------|------------|
| Model A | Word TF-IDF | Linear margin classifier (hinge loss) |
| Model B | Character TF-IDF | Logistic classifier (log-loss) |

Class imbalance is handled using `class_weight="balanced"`.

---

## Evaluation Metrics
The following required metrics are computed:

- **Accuracy**
- **Precision (positive class)**
- **Recall (positive class)**
- **F1-score (positive class)**
- **Confusion Matrix**

Results for both models are printed during training and compared.

---

## Training
To train the models and save the best one:

```bash
python -m src.train
```
This will generate:

models/best_model.joblib

## Inference

To predict sentiment for a new Uzbek sentence:

```bash
python -m src.infer --text "Xizmat juda zo'r edi"
```

Example output:
positive

## Error Analysis

Error analysis is performed in the notebook using confusion matrices and misclassified
examples to identify difficult cases such as:
 - neutral vs positive ambiguity
 - mixed sentiment sentences
 - short or vague feedback