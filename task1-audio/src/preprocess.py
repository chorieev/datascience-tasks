import os
import uuid
import math
import logging
import argparse
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pydub import AudioSegment
import webrtcvad

from .config import (
    TARGET_SR,
    MIN_SEG_SEC,
    MAX_SEG_SEC,
    VAD_AGGRESSIVENESS,
    VAD_FRAME_MS,
    LIBROSA_TOP_DB,
    RMS_THRESHOLD,
    SNR_FRAME_MS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_META_FILE,
)
from .utils import quality_filter, estimate_snr_db, normalize_if_int16_like

# ================= LOGGER =================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# ================= LOAD AUDIO =================
def load_audio(path: str, target_sr: int = TARGET_SR) -> AudioSegment:
    """
    Load audio with pydub, convert to mono and target sample rate.
    """
    logger.info(f"Loading audio: {path}")
    audio = AudioSegment.from_file(path)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(target_sr)
    logger.info(f"Converted to mono / {target_sr} Hz")
    return audio


# ================= VAD SPLIT (keeps original positions) =================
def vad_split(
    audio: AudioSegment,
    target_sr: int = TARGET_SR,
    vad_aggressiveness: int = VAD_AGGRESSIVENESS,
    frame_ms: int = VAD_FRAME_MS,
) -> List[Dict[str, Any]]:
    """
    Returns list of voiced chunks with absolute positions in samples:
      [{"samples": np.ndarray[int16], "start_sample": int, "end_sample": int}, ...]
    """
    logger.info("Trying WebRTC VAD")

    if frame_ms not in (10, 20, 30):
        raise ValueError("WebRTC VAD requires frame_ms in {10, 20, 30}")

    vad = webrtcvad.Vad(vad_aggressiveness)
    frame_len = int(target_sr * frame_ms / 1000)

    samples = np.array(audio.get_array_of_samples()).astype(np.int16)

    total_frames = len(samples) // frame_len
    if total_frames <= 0:
        return []

    voiced_chunks: List[Dict[str, Any]] = []
    in_voiced = False
    current_frames: List[np.ndarray] = []
    current_start_frame: Optional[int] = None

    for fi in range(total_frames):
        start = fi * frame_len
        end = start + frame_len
        frame = samples[start:end]

        is_speech = vad.is_speech(frame.tobytes(), target_sr)

        if is_speech:
            if not in_voiced:
                in_voiced = True
                current_start_frame = fi
                current_frames = []
            current_frames.append(frame)
        else:
            if in_voiced:
                chunk = np.concatenate(current_frames) if current_frames else None
                if chunk is not None and len(chunk) > 0:
                    start_sample = int(current_start_frame * frame_len)  # type: ignore
                    end_sample = int(fi * frame_len)
                    voiced_chunks.append({
                        "samples": chunk,
                        "start_sample": start_sample,
                        "end_sample": end_sample,
                    })
                in_voiced = False
                current_frames = []
                current_start_frame = None

    if in_voiced and current_frames:
        chunk = np.concatenate(current_frames)
        start_sample = int(current_start_frame * frame_len)  # type: ignore
        end_sample = int(total_frames * frame_len)
        voiced_chunks.append({
            "samples": chunk,
            "start_sample": start_sample,
            "end_sample": end_sample,
        })

    logger.info(f"VAD chunks: {len(voiced_chunks)}")
    return voiced_chunks


# ================= FALLBACK (librosa split keeps original positions) =================
def librosa_split(
    path: str,
    target_sr: int = TARGET_SR,
    top_db: int = LIBROSA_TOP_DB
) -> List[Dict[str, Any]]:
    """
    Fallback silence-based split using librosa.effects.split.
    Returns list of chunks with absolute positions in samples:
      [{"samples": np.ndarray[float32], "start_sample": int, "end_sample": int}, ...]
    """
    logger.warning("Using librosa fallback split")
    y, sr = librosa.load(path, sr=target_sr, mono=True)
    intervals = librosa.effects.split(y, top_db=top_db)
    logger.info(f"Librosa intervals: {len(intervals)}")

    chunks: List[Dict[str, Any]] = []
    for s, e in intervals:
        chunks.append({
            "samples": y[s:e],
            "start_sample": int(s),
            "end_sample": int(e),
        })
    return chunks


# ================= CHUNK (keeps absolute positions) =================
def chunk_audio(
    chunks: List[Dict[str, Any]],
    target_sr: int = TARGET_SR,
    min_seg_sec: float = MIN_SEG_SEC,
    max_seg_sec: float = MAX_SEG_SEC
) -> List[Dict[str, Any]]:
    """
    Split each voiced chunk into windows with max length.
    Keeps absolute positions relative to the original audio.
    """
    segments: List[Dict[str, Any]] = []
    min_len = int(min_seg_sec * target_sr)
    max_len = int(max_seg_sec * target_sr)

    for ch in chunks:
        x = ch["samples"]
        base_start = int(ch["start_sample"])

        if len(x) < min_len:
            continue

        for i in range(0, len(x), max_len):
            seg = x[i:i + max_len]
            if len(seg) >= min_len:
                seg_start = base_start + i
                seg_end = seg_start + len(seg)
                segments.append({
                    "samples": seg,
                    "start_sample": int(seg_start),
                    "end_sample": int(seg_end),
                })

    logger.info(f"Segments after chunking: {len(segments)}")
    return segments


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_segment_wav(
    segment: np.ndarray,
    out_path: str,
    sr: int
) -> None:
    """
    Write segment to WAV as float32 in [-1, 1].
    """
    seg_f32 = normalize_if_int16_like(segment)
    sf.write(out_path, seg_f32.astype(np.float32), sr)


def process_audio(
    input_audio_path: str,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    meta_file: str = DEFAULT_META_FILE,
    target_sr: int = TARGET_SR,
    min_seg_sec: float = MIN_SEG_SEC,
    max_seg_sec: float = MAX_SEG_SEC,
    vad_aggressiveness: int = VAD_AGGRESSIVENESS,
    vad_frame_ms: int = VAD_FRAME_MS,
    librosa_top_db: int = LIBROSA_TOP_DB,
    rms_threshold: float = RMS_THRESHOLD,
    snr_frame_ms: int = SNR_FRAME_MS,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
      - load, mono, resample
      - VAD split (fallback librosa)
      - chunk to 3-20 seconds
      - filter low-RMS segments
      - save segments + metadata.csv

    Returns the metadata DataFrame.
    """
    logger.info("====== START ======")
    logger.info(f"Input: {input_audio_path}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Metadata file: {meta_file}")

    ensure_dir(output_dir)

    audio = load_audio(input_audio_path, target_sr=target_sr)

    chunks = vad_split(
        audio,
        target_sr=target_sr,
        vad_aggressiveness=vad_aggressiveness,
        frame_ms=vad_frame_ms,
    )

    if len(chunks) == 0:
        chunks = librosa_split(
            input_audio_path,
            target_sr=target_sr,
            top_db=librosa_top_db
        )

    segments = chunk_audio(
        chunks,
        target_sr=target_sr,
        min_seg_sec=min_seg_sec,
        max_seg_sec=max_seg_sec
    )

    metadata: List[Dict[str, Any]] = []

    for seg_info in segments:
        seg = seg_info["samples"]

        if not quality_filter(seg, rms_threshold=rms_threshold):
            continue

        uid = str(uuid.uuid4())
        file_name = f"{uid}.wav"
        out_path = os.path.join(output_dir, file_name)

        write_segment_wav(seg, out_path, sr=target_sr)

        start_time = seg_info["start_sample"] / target_sr
        end_time = seg_info["end_sample"] / target_sr
        duration_sec = (seg_info["end_sample"] - seg_info["start_sample"]) / target_sr

        snr_db = estimate_snr_db(seg, sr=target_sr, frame_ms=snr_frame_ms)
        snr_val = None if (isinstance(snr_db, float) and math.isnan(snr_db)) else round(float(snr_db), 2)

        metadata.append({
            "file_name": file_name,
            "duration_sec": round(float(duration_sec), 2),
            "start_time": round(float(start_time), 3),
            "end_time": round(float(end_time), 3),
            "snr_estimate": snr_val,
        })

    if len(metadata) == 0:
        logger.error("NO SEGMENTS SAVED — audio may be silent or filtered out")
        # Still write an empty metadata file for reproducibility
        df_empty = pd.DataFrame(columns=["file_name", "duration_sec", "start_time", "end_time", "snr_estimate"])
        df_empty.to_csv(meta_file, index=False)
        return df_empty

    df = pd.DataFrame(metadata, columns=[
        "file_name",
        "duration_sec",
        "start_time",
        "end_time",
        "snr_estimate",
    ])
    df.to_csv(meta_file, index=False)

    logger.info(f"Saved {len(df)} segments to '{output_dir}'")
    logger.info(f"Metadata saved to '{meta_file}'")
    logger.info("====== DONE ======")
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audio preprocessing pipeline (Task 1)")
    p.add_argument("--input", "-i", required=True, help="Path to input audio file (e.g., .wav/.mp3/.m4a)")
    p.add_argument("--outdir", "-o", default=DEFAULT_OUTPUT_DIR, help="Output directory for segments")
    p.add_argument("--meta", "-m", default=DEFAULT_META_FILE, help="Path to output metadata CSV")

    # Optional overrides
    p.add_argument("--sr", type=int, default=TARGET_SR, help="Target sample rate")
    p.add_argument("--min_sec", type=float, default=MIN_SEG_SEC, help="Minimum segment length (seconds)")
    p.add_argument("--max_sec", type=float, default=MAX_SEG_SEC, help="Maximum segment length (seconds)")

    p.add_argument("--vad_aggr", type=int, default=VAD_AGGRESSIVENESS, help="VAD aggressiveness (0-3)")
    p.add_argument("--vad_frame_ms", type=int, default=VAD_FRAME_MS, help="VAD frame size in ms (10/20/30)")

    p.add_argument("--top_db", type=int, default=LIBROSA_TOP_DB, help="Librosa split top_db (fallback)")
    p.add_argument("--rms_th", type=float, default=RMS_THRESHOLD, help="RMS threshold for filtering")
    p.add_argument("--snr_frame_ms", type=int, default=SNR_FRAME_MS, help="Frame size for SNR estimate (ms)")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    process_audio(
        input_audio_path=args.input,
        output_dir=args.outdir,
        meta_file=args.meta,
        target_sr=args.sr,
        min_seg_sec=args.min_sec,
        max_seg_sec=args.max_sec,
        vad_aggressiveness=args.vad_aggr,
        vad_frame_ms=args.vad_frame_ms,
        librosa_top_db=args.top_db,
        rms_threshold=args.rms_th,
        snr_frame_ms=args.snr_frame_ms,
    )


if __name__ == "__main__":
    main()
