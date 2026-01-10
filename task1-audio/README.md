# Uzbek Speech-to-Text – Audio Preprocessing (Task 1)

## Overview

This project implements an end-to-end audio preprocessing pipeline for training an Uzbek Speech-to-Text (STT) system.  
The pipeline takes raw, long, noisy, multi-speaker recordings and converts them into short, clean, training-ready speech segments with structured metadata.

Important: This task does NOT perform transcription.  
Only audio segmentation and quality filtering are performed.

---

## What the pipeline does

For each raw audio file:

1. Loads audio and converts it to mono
2. Resamples to 16 kHz
3. Removes long silences using WebRTC Voice Activity Detection
4. Falls back to librosa silence splitting if VAD fails
5. Splits speech into 3–20 second segments
6. Filters out very quiet or invalid segments
7. Saves each segment as a WAV file
8. Writes metadata for every segment

---

## Output format

After running the pipeline, you get:

dataset/
├── audio/
│   ├── <uuid>.wav
│   ├── <uuid>.wav
│   └── ...
└── metadata.csv

### metadata.csv columns

| Column | Description |
|--------|-------------|
| file_name | Name of the saved audio segment |
| duration_sec | Length of the segment in seconds |
| start_time | Start position in original audio (seconds) |
| end_time | End position in original audio (seconds) |
| snr_estimate | Heuristic signal-to-noise ratio in dB (optional) |

---

## Why 16 kHz and mono?

16 kHz is the standard for most speech recognition models because it:
- Captures all important speech frequencies
- Reduces compute and storage compared to 44.1/48 kHz

Mono is used because speech recognition models expect a single audio channel and it avoids stereo mismatch issues.

---

## Project structure

task1_audio/
├── src/
│   ├── preprocess.py
│   ├── utils.py
│   ├── config.py
│   └── __init__.py
├── notebooks/
│   └── 01_audio_preprocessing_report.ipynb
└── README.md

---

## Installation

Python 3.9+ recommended.

Install dependencies:

pip install -r requirements.txt

You may also need ffmpeg installed for m4a or mp3 files (required by pydub).

---

## Running the pipeline

From inside the task1_audio directory:
```bash
python -m src.preprocess --input "W-T Germany.m4a" --outdir dataset/audio --meta dataset/metadata.csv
```
This will:
- Save all WAV segments into dataset/audio/
- Write dataset/metadata.csv

---

## Configuration

All tunable parameters are in:

src/config.py

Key parameters:
- TARGET_SR – sample rate
- MIN_SEG_SEC, MAX_SEG_SEC – segment length bounds
- VAD_AGGRESSIVENESS – silence removal strength
- LIBROSA_TOP_DB – fallback silence detection
- RMS_THRESHOLD – filter very quiet segments
- SNR_FRAME_MS – SNR estimation frame size

---

## Notebook report

The notebook:

notebooks/01_audio_preprocessing_report.ipynb

Contains:
- Design explanation
- Pipeline walkthrough
- Example run
- Dataset statistics and visualizations
- Limitations and next steps

---

## Limitations

This preprocessing pipeline intentionally does NOT include:
- Transcription
- Speaker diarization
- Text alignment

It is designed to produce clean, well-segmented audio suitable for later acoustic model training.

---

## Typical use case

This pipeline prepares raw Uzbek audio for:
- CTC-based ASR models
- Whisper-style encoders
- wav2vec / HuBERT / self-supervised speech models
