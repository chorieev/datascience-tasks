# Task 1 – Audio Preprocessing for Uzbek Speech-to-Text

## Overview

An audio preprocessing pipeline that turns long, noisy, unsegmented Uzbek recordings into short,
clean, training-ready speech segments with structured metadata, for training speech-to-text (STT) models.

This task covers audio segmentation and quality filtering only; transcription is out of scope.

---

## What the pipeline does

For each raw recording:

1. Decodes the audio (any ffmpeg format), converts it to **mono** and resamples to **16 kHz**
2. Detects speech with **WebRTC VAD** (30 ms frames); falls back to librosa energy splitting if VAD finds nothing
3. **Smooths** the VAD output: pads speech by 300 ms and merges pauses shorter than 300 ms,
   so a single quiet frame does not cut a sentence and word edges are not clipped
4. Splits long speech regions into **equal-length 3–20 s segments**, moving each cut to the
   **quietest point within ±1 s** so cuts land in pauses, not mid-word
5. Drops near-silent segments (RMS gate)
6. Estimates **SNR** per segment against the recording's noise floor (non-speech frames)
7. Saves every segment as a WAV file and writes one row per segment to `metadata.csv`

Several files or whole folders can be processed in one run.

---

## Output format

```
dataset/
├── audio/
│   ├── <uuid>.wav
│   └── ...
└── metadata.csv
```

| Column | Description |
|--------|-------------|
| file_name | Name of the saved audio segment |
| source_file | Recording the segment came from |
| duration_sec | Length of the segment in seconds |
| start_time | Start position in the source recording (seconds) |
| end_time | End position in the source recording (seconds) |
| snr_estimate | Estimated signal-to-noise ratio in dB |

---

## Why 16 kHz and mono?

16 kHz is the standard for most speech recognition models: it keeps the frequency band that matters
for speech while cutting compute and storage compared with 44.1/48 kHz. Mono avoids channel mismatch,
since STT models expect a single channel.

---

## Project structure

```
task1-audio/
├── src/
│   ├── preprocess.py      # pipeline + CLI (audio I/O, VAD)
│   ├── segmentation.py    # pure-numpy logic: VAD smoothing, splitting, SNR (unit-tested)
│   ├── utils.py           # normalisation, RMS quality gate
│   └── config.py          # all tunable parameters
├── tests/
│   ├── test_segmentation.py
│   └── test_pipeline.py   # end-to-end run with audio I/O and VAD mocked
├── notebooks/
│   └── 01_audio_preprocessing_report.ipynb
└── README.md
```

---

## Setup

Install the shared environment from the repository root (see the main README), plus `ffmpeg`
for `.mp3` / `.m4a` files:

- **Mac:** `brew install ffmpeg`
- **Linux:** `sudo apt install ffmpeg`
- **Windows:** install from https://ffmpeg.org and add it to PATH

---

## Running the pipeline

From inside `task1-audio/`:

```bash
# one file
python -m src.preprocess --input "path/to/recording.m4a" --outdir dataset/audio --meta dataset/metadata.csv

# a whole folder (and/or several files)
python -m src.preprocess --input raw_audio/ --outdir dataset/audio --meta dataset/metadata.csv
```

Run the tests:

```bash
python -m pytest tests
```

---

## Configuration

All parameters live in `src/config.py` and can be overridden from the CLI (`--help`):

- `TARGET_SR` – sample rate
- `MIN_SEG_SEC`, `MAX_SEG_SEC` – segment length bounds
- `VAD_AGGRESSIVENESS`, `VAD_FRAME_MS` – WebRTC VAD controls
- `VAD_PADDING_FRAMES`, `VAD_MIN_GAP_FRAMES` – VAD smoothing
- `CUT_SEARCH_SEC` – how far a cut may move to find a pause
- `LIBROSA_TOP_DB` – fallback silence detection
- `RMS_THRESHOLD` – filter very quiet segments
- `SNR_FRAME_MS` – frame size for the SNR fallback heuristic

---

## Notebook report

`notebooks/01_audio_preprocessing_report.ipynb` explains the design choices, runs the pipeline on your
recordings and shows segment duration and SNR distributions. Raw recordings are not included in this
repository, so set `INPUT_AUDIO` to your own file(s) before running it.

---

## Limitations

The pipeline intentionally does **not** include transcription, speaker diarization or text alignment.
It produces clean, well-segmented audio for later acoustic-model training (CTC-based ASR,
Whisper-style encoders, wav2vec 2.0 / HuBERT).
