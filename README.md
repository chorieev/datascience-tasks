# Uzbek NLP & Speech Tasks — Submission Overview

This repository contains solutions for three applied machine learning tasks:

- **Task 1 — Audio Data Preprocessing for Uzbek Speech-to-Text**
- **Task 2 — Uzbek Sentiment Classification**
- **Task 3 — General Data Science Skills (EDA or Data Cleaning)**

Each task is implemented in its own folder with:
- `src/` — reusable code
- `notebooks/` — a short report and demonstration
- `README.md` — task-specific instructions

A single shared Python environment is used for all tasks via the root `requirements.txt`.

---

## Repository Structure

```
your-submission/
├── task1_audio/
│   ├── src/
│   ├── notebooks/
│   └── README.md
├── task2_sentiment/
│   ├── src/
│   ├── notebooks/
│   └── README.md
├── task3_datascience/
│   ├── src/
│   ├── notebooks/
│   └── README.md
├── requirements.txt
└── README.md
```

---

## Environment Setup (All Tasks)

### 1) Create and activate a virtual environment (recommended)

From the project root:

```bash
python -m venv venv
```

Activate:

**Windows**
```bash
venv\Scripts\activate
```

**Mac / Linux**
```bash
source venv/bin/activate
```

---

### 2) Install Python dependencies

```bash
pip install -r requirements.txt
```

---

## Task 1 — Audio Data Preprocessing (Uzbek STT)

### Goal
Convert long, noisy, unsegmented Uzbek audio into short, clean speech segments for training speech-to-text models.

The pipeline:
- Converts audio to **mono**
- Resamples to **16 kHz**
- Removes silence using **WebRTC VAD** (with librosa fallback)
- Splits into **3–20 second** segments
- Filters low-quality segments (RMS threshold)
- Saves audio segments and `metadata.csv` with timestamps and SNR estimate

### System dependency (ffmpeg)

For `.mp3` or `.m4a` audio files, `ffmpeg` must be installed:

- **Mac:** `brew install ffmpeg`
- **Linux:** `sudo apt install ffmpeg`
- **Windows:** install from https://ffmpeg.org and add to PATH

Verify:
```bash
ffmpeg -version
```

### Run Task 1

From the project root:

```bash
cd task1_audio
python -m src.preprocess --input "<YOUR_AUDIO_FILE>" --outdir dataset/audio --meta dataset/metadata.csv
```

---

## Task 2 — Uzbek Sentiment Classification

From the project root:

```bash
cd task2_sentiment
```

Follow instructions in `task2_sentiment/README.md`.

---

## Task 3 — General Data Science Skills

From the project root:

```bash
cd task3_datascience
```

Follow instructions in `task3_datascience/README.md`.
