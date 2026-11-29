# Uzbek NLP & Speech — Applied Machine Learning Tasks

Three applied ML / data tasks built around Uzbek language data:

| Task | What it does | Highlights |
|---|---|---|
| [**Task 1 — Audio preprocessing for Uzbek STT**](task1-audio/) | Turns long, noisy recordings into clean 3–20 s speech segments + metadata for speech-to-text training | WebRTC VAD with smoothing, cuts placed in pauses, SNR vs. noise floor, multi-file CLI, unit + end-to-end tests |
| [**Task 2 — Uzbek sentiment classification**](task2-sentiment/) | Classifies 352k Uzbek product reviews as positive / neutral / negative | De-duplication, leak-free train/val/test protocol, macro-F1 model selection, error analysis, CLI inference |
| [**Task 3 — Data cleaning & EDA**](task3a_datascience/) | Cleaning ([3A](task3a_datascience/)) and exploratory analysis ([3B](task3b_datascience/)) on the Titanic dataset | Per-column missing-value decisions, leakage removal, outlier handling with justification |

## Key result — Task 2 (held-out test set)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority-class baseline | 0.278 | 0.717 |
| **Char TF-IDF + logistic regression** | **0.673** | **0.868** |

Macro-F1 is the main metric because ~77% of reviews are positive. Model and regularisation were chosen
on a validation set; the test set was used once. Details and error analysis are in the
[Task 2 notebook](task2-sentiment/notebooks/01_exploration_and_results.ipynb).

---

## Repository structure

```
.
├── task1-audio/            # src/, tests/, notebooks/, README.md
├── task2-sentiment/        # data/, models/, src/, tests/, notebooks/, README.md
├── task3a_datascience/     # src/, tests/, notebooks/, README.md
├── task3b_datascience/     # src/, notebooks/, README.md
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Mac / Linux: source venv/bin/activate
pip install -r requirements.txt
```

Task 1 also needs `ffmpeg` for `.mp3` / `.m4a` files (see [Task 1 README](task1-audio/README.md)).

## Running

Each task is run from inside its own folder:

```bash
# Task 1 – segment recordings
cd task1-audio
python -m src.preprocess --input path/to/recordings/ --outdir dataset/audio --meta dataset/metadata.csv

# Task 2 – train, evaluate, predict
cd task2-sentiment
python -m src.train
python -m src.infer --text "Xizmat juda zo'r edi"

# Task 3 – notebooks
cd task3a_datascience
jupyter nbconvert --to notebook --execute --inplace notebooks/data_cleaning_champion.ipynb
```

## Tests

```bash
cd task1-audio && python -m pytest tests && cd ..
cd task2-sentiment && python -m pytest tests && cd ..
cd task3a_datascience && python -m pytest tests && cd ..
```
