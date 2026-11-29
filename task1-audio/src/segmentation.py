"""
Pure-numpy segmentation logic (no audio I/O), so it can be unit-tested in isolation.

Pipeline:
  frame-level speech flags  ->  smoothed speech regions  ->  training segments (min..max seconds)
"""
from typing import List, Optional, Tuple

import numpy as np

Region = Tuple[int, int]  # (start_sample, end_sample), end exclusive


def frames_to_regions(
    is_speech: np.ndarray,
    frame_len: int,
    padding_frames: int = 10,
    min_gap_frames: int = 10,
    total_samples: Optional[int] = None,
) -> List[Region]:
    """
    Turn per-frame VAD decisions into speech regions in samples.

    Raw VAD output flickers: a single quiet frame inside a sentence would split it,
    and words are clipped at the edges. Two smoothing steps fix this:
      - padding: extend every speech run by `padding_frames` on each side (keeps word onsets/endings)
      - gap merging: join runs separated by fewer than `min_gap_frames` non-speech frames
    """
    flags = np.asarray(is_speech, dtype=bool)
    n = len(flags)
    if n == 0 or not flags.any():
        return []

    # Find raw runs of speech frames: [start, end)
    padded = np.concatenate([[False], flags, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    # Pad and clip to the valid frame range
    starts = np.maximum(starts - padding_frames, 0)
    ends = np.minimum(ends + padding_frames, n)

    # Merge runs that overlap after padding or are separated by a short gap
    merged: List[List[int]] = [[int(starts[0]), int(ends[0])]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - merged[-1][1] < min_gap_frames:
            merged[-1][1] = max(merged[-1][1], int(e))
        else:
            merged.append([int(s), int(e)])

    limit = total_samples if total_samples is not None else n * frame_len
    return [(s * frame_len, min(e * frame_len, limit)) for s, e in merged]


def frame_rms(x: np.ndarray, frame_len: int) -> np.ndarray:
    """RMS energy per non-overlapping frame (last partial frame dropped)."""
    n_frames = len(x) // frame_len
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)
    xr = x[: n_frames * frame_len].astype(np.float32).reshape(n_frames, frame_len)
    return np.sqrt(np.mean(xr ** 2, axis=1))


def split_region(
    start: int,
    end: int,
    sr: int,
    min_sec: float,
    max_sec: float,
    signal: Optional[np.ndarray] = None,
    search_sec: float = 1.0,
    frame_ms: int = 20,
) -> List[Region]:
    """
    Split one speech region into segments of length in [min_sec, max_sec].

    - Regions shorter than min_sec are dropped.
    - Long regions are split into *equal-length* pieces (no short leftover tail is thrown away).
    - If `signal` (the full waveform) is given, each cut is moved to the quietest frame within
      +/- search_sec of the ideal cut, so cuts land in pauses rather than mid-word.
    """
    min_len, max_len = int(min_sec * sr), int(max_sec * sr)
    if end - start < min_len:
        return []

    frame_len = max(1, int(sr * frame_ms / 1000))
    search = int(search_sec * sr)
    segments: List[Region] = []
    cur = start
    while end - cur > max_len:
        remaining = end - cur
        n_pieces = int(np.ceil(remaining / max_len))
        target = cur + remaining // n_pieces

        # Allowed cut range keeps this piece and everything after it within bounds
        lo = max(cur + min_len, target - search, end - (n_pieces - 1) * max_len)
        hi = min(cur + max_len, target + search, end - min_len)
        cut = target
        if signal is not None and hi - lo > frame_len:
            energies = frame_rms(signal[lo:hi], frame_len)
            if len(energies):
                cut = lo + int(np.argmin(energies)) * frame_len + frame_len // 2
        cut = int(min(max(cut, lo), hi))
        segments.append((cur, cut))
        cur = cut
    segments.append((cur, end))
    return segments


def estimate_snr_db(segment: np.ndarray, noise_rms: Optional[float], frame_len: int) -> Optional[float]:
    """
    SNR estimate in dB.

    If `noise_rms` (measured on the recording's non-speech frames) is available, use
    SNR = 20*log10(segment_rms / noise_rms). Otherwise fall back to a within-segment
    heuristic: 80th vs 20th percentile of frame RMS. Returns None if it cannot be computed.
    """
    x = segment.astype(np.float32)
    if len(x) == 0:
        return None
    if noise_rms is not None and noise_rms > 0:
        sig = float(np.sqrt(np.mean(x ** 2)))
        return float(20.0 * np.log10((sig + 1e-12) / noise_rms))
    rms = frame_rms(x, frame_len)
    if len(rms) < 2:
        return None
    return float(20.0 * np.log10((np.percentile(rms, 80) + 1e-12) / (np.percentile(rms, 20) + 1e-12)))
