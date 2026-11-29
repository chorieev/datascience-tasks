"""
Audio preprocessing for Uzbek speech-to-text training data.

load (mono, 16 kHz) -> WebRTC VAD (librosa fallback) -> smoothing -> split into 3-20 s segments
(cuts placed in pauses) -> RMS quality gate -> save WAV segments + metadata.csv
"""
import argparse
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    TARGET_SR, MIN_SEG_SEC, MAX_SEG_SEC,
    VAD_AGGRESSIVENESS, VAD_FRAME_MS, VAD_PADDING_FRAMES, VAD_MIN_GAP_FRAMES,
    CUT_SEARCH_SEC, LIBROSA_TOP_DB, RMS_THRESHOLD, SNR_FRAME_MS,
    AUDIO_EXTENSIONS, DEFAULT_OUTPUT_DIR, DEFAULT_META_FILE,
)
from .segmentation import Region, frames_to_regions, split_region, estimate_snr_db
from .utils import quality_filter

logger = logging.getLogger(__name__)

METADATA_COLUMNS = ["file_name", "source_file", "duration_sec", "start_time", "end_time", "snr_estimate"]


# ================= LOAD AUDIO =================
def load_audio(path: str, target_sr: int = TARGET_SR) -> np.ndarray:
    """Decode any ffmpeg-supported file with pydub; return mono int16 samples at target_sr."""
    from pydub import AudioSegment  # imported here so the pure logic is testable without pydub

    logger.info(f"Loading audio: {path}")
    audio = AudioSegment.from_file(path).set_channels(1).set_frame_rate(target_sr).set_sample_width(2)
    return np.array(audio.get_array_of_samples(), dtype=np.int16)


# ================= SPEECH DETECTION =================
def vad_speech_flags(samples: np.ndarray, sr: int, aggressiveness: int, frame_ms: int) -> Tuple[np.ndarray, int]:
    """Per-frame WebRTC VAD decisions. Returns (flags, frame_len_in_samples)."""
    import webrtcvad

    if frame_ms not in (10, 20, 30):
        raise ValueError("WebRTC VAD requires frame_ms in {10, 20, 30}")
    vad = webrtcvad.Vad(aggressiveness)
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(samples) // frame_len
    flags = np.fromiter(
        (vad.is_speech(samples[i * frame_len:(i + 1) * frame_len].tobytes(), sr) for i in range(n_frames)),
        dtype=bool, count=n_frames,
    )
    return flags, frame_len


def librosa_regions(signal: np.ndarray, top_db: int) -> List[Region]:
    """Fallback: energy-based non-silent intervals from librosa."""
    import librosa

    logger.warning("VAD found no speech; using librosa fallback split")
    return [(int(s), int(e)) for s, e in librosa.effects.split(signal, top_db=top_db)]


def noise_floor_rms(signal: np.ndarray, flags: np.ndarray, frame_len: int) -> Optional[float]:
    """RMS of frames the VAD marked as non-speech: a recording-level noise estimate for SNR."""
    idx = np.flatnonzero(~flags)
    if len(idx) == 0:
        return None
    frames = np.stack([signal[i * frame_len:(i + 1) * frame_len] for i in idx])
    return float(np.sqrt(np.mean(frames ** 2)))


# ================= PIPELINE =================
def process_file(input_path: str, output_dir: str, **p) -> List[Dict[str, Any]]:
    """Process one recording; write its segments; return metadata rows."""
    sr = p["target_sr"]
    samples = load_audio(input_path, sr)
    signal = samples.astype(np.float32) / 32768.0
    logger.info(f"Duration: {len(signal) / sr:.1f} s (mono, {sr} Hz)")

    flags, frame_len = vad_speech_flags(samples, sr, p["vad_aggressiveness"], p["vad_frame_ms"])
    regions = frames_to_regions(flags, frame_len, p["padding_frames"], p["min_gap_frames"], len(signal))
    noise_rms = noise_floor_rms(signal, flags, frame_len)
    if not regions:
        regions = librosa_regions(signal, p["librosa_top_db"])
        noise_rms = None
    logger.info(f"Speech regions: {len(regions)}")

    segments: List[Region] = []
    for start, end in regions:
        segments += split_region(start, end, sr, p["min_seg_sec"], p["max_seg_sec"],
                                 signal=signal, search_sec=p["cut_search_sec"])
    logger.info(f"Segments after splitting: {len(segments)}")

    import soundfile as sf

    rows: List[Dict[str, Any]] = []
    snr_frame = int(sr * p["snr_frame_ms"] / 1000)
    for start, end in segments:
        seg = signal[start:end]
        if not quality_filter(seg, p["rms_threshold"]):
            continue
        file_name = f"{uuid.uuid4()}.wav"
        sf.write(os.path.join(output_dir, file_name), seg, sr)
        snr = estimate_snr_db(seg, noise_rms, snr_frame)
        rows.append({
            "file_name": file_name,
            "source_file": os.path.basename(input_path),
            "duration_sec": round((end - start) / sr, 2),
            "start_time": round(start / sr, 3),
            "end_time": round(end / sr, 3),
            "snr_estimate": None if snr is None else round(snr, 2),
        })

    kept = sum(r["duration_sec"] for r in rows)
    logger.info(f"Saved {len(rows)} segments, {kept / 60:.1f} min of speech "
                f"({kept / max(len(signal) / sr, 1e-9):.0%} of the recording)")
    return rows


def collect_inputs(inputs: List[str]) -> List[str]:
    """Expand directories into the audio files they contain."""
    files: List[str] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            files += sorted(str(f) for f in path.rglob("*") if f.suffix.lower() in AUDIO_EXTENSIONS)
        else:
            files.append(str(path))
    return files


def process_audio(
    inputs: List[str],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    meta_file: str = DEFAULT_META_FILE,
    target_sr: int = TARGET_SR,
    min_seg_sec: float = MIN_SEG_SEC,
    max_seg_sec: float = MAX_SEG_SEC,
    vad_aggressiveness: int = VAD_AGGRESSIVENESS,
    vad_frame_ms: int = VAD_FRAME_MS,
    padding_frames: int = VAD_PADDING_FRAMES,
    min_gap_frames: int = VAD_MIN_GAP_FRAMES,
    cut_search_sec: float = CUT_SEARCH_SEC,
    librosa_top_db: int = LIBROSA_TOP_DB,
    rms_threshold: float = RMS_THRESHOLD,
    snr_frame_ms: int = SNR_FRAME_MS,
) -> pd.DataFrame:
    """Run the pipeline over one or more files / directories and write metadata.csv."""
    if isinstance(inputs, str):
        inputs = [inputs]
    params = dict(target_sr=target_sr, min_seg_sec=min_seg_sec, max_seg_sec=max_seg_sec,
                  vad_aggressiveness=vad_aggressiveness, vad_frame_ms=vad_frame_ms,
                  padding_frames=padding_frames, min_gap_frames=min_gap_frames,
                  cut_search_sec=cut_search_sec, librosa_top_db=librosa_top_db,
                  rms_threshold=rms_threshold, snr_frame_ms=snr_frame_ms)

    os.makedirs(output_dir, exist_ok=True)
    meta_dir = os.path.dirname(meta_file)
    if meta_dir:
        os.makedirs(meta_dir, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for path in collect_inputs(inputs):
        try:
            rows += process_file(path, output_dir, **params)
        except Exception:
            logger.exception(f"Failed to process {path}; skipping")

    df = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    df.to_csv(meta_file, index=False)
    if df.empty:
        logger.error("No segments saved: audio may be silent or everything was filtered out")
    else:
        logger.info(f"Metadata: {len(df)} rows -> {meta_file}")
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audio preprocessing pipeline for Uzbek STT data")
    p.add_argument("--input", "-i", required=True, nargs="+",
                   help="Audio file(s) and/or directories (.wav/.mp3/.m4a/.flac/.ogg)")
    p.add_argument("--outdir", "-o", default=DEFAULT_OUTPUT_DIR, help="Output directory for segments")
    p.add_argument("--meta", "-m", default=DEFAULT_META_FILE, help="Path to output metadata CSV")
    p.add_argument("--sr", type=int, default=TARGET_SR, help="Target sample rate")
    p.add_argument("--min_sec", type=float, default=MIN_SEG_SEC, help="Minimum segment length (seconds)")
    p.add_argument("--max_sec", type=float, default=MAX_SEG_SEC, help="Maximum segment length (seconds)")
    p.add_argument("--vad_aggr", type=int, default=VAD_AGGRESSIVENESS, help="VAD aggressiveness (0-3)")
    p.add_argument("--vad_frame_ms", type=int, default=VAD_FRAME_MS, help="VAD frame size in ms (10/20/30)")
    p.add_argument("--padding_frames", type=int, default=VAD_PADDING_FRAMES, help="VAD padding (frames)")
    p.add_argument("--min_gap_frames", type=int, default=VAD_MIN_GAP_FRAMES, help="Min pause that splits speech (frames)")
    p.add_argument("--top_db", type=int, default=LIBROSA_TOP_DB, help="Librosa split top_db (fallback)")
    p.add_argument("--rms_th", type=float, default=RMS_THRESHOLD, help="RMS threshold for filtering")
    p.add_argument("--snr_frame_ms", type=int, default=SNR_FRAME_MS, help="Frame size for SNR estimate (ms)")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args()
    process_audio(
        inputs=args.input, output_dir=args.outdir, meta_file=args.meta, target_sr=args.sr,
        min_seg_sec=args.min_sec, max_seg_sec=args.max_sec, vad_aggressiveness=args.vad_aggr,
        vad_frame_ms=args.vad_frame_ms, padding_frames=args.padding_frames,
        min_gap_frames=args.min_gap_frames, librosa_top_db=args.top_db,
        rms_threshold=args.rms_th, snr_frame_ms=args.snr_frame_ms,
    )


if __name__ == "__main__":
    main()
