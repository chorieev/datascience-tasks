import math
import numpy as np


def normalize_if_int16_like(x: np.ndarray) -> np.ndarray:
    """
    If the signal looks like PCM16 range, normalize to [-1, 1].
    Accepts float or int arrays; returns float32.
    """
    xf = x.astype(np.float32)
    if np.max(np.abs(xf)) > 2.0:
        xf = xf / 32768.0
    return xf


def quality_filter(segment: np.ndarray, rms_threshold: float) -> bool:
    """
    Conservative RMS gate to skip near-silent segments.
    Works for int16 or float arrays.
    """
    x = normalize_if_int16_like(segment)
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    return rms > float(rms_threshold)


def estimate_snr_db(segment: np.ndarray, sr: int, frame_ms: int) -> float:
    """
    Heuristic SNR estimate from within-segment frame RMS distribution.
    signal_rms ~ 80th percentile, noise_rms ~ 20th percentile.
    Returns SNR in dB.
    """
    x = normalize_if_int16_like(segment)

    frame_len = max(1, int(sr * frame_ms / 1000))
    if len(x) < frame_len * 2:
        return float("nan")

    n_frames = len(x) // frame_len
    xr = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(xr ** 2, axis=1)) + 1e-12

    noise_rms = float(np.percentile(frame_rms, 20))
    signal_rms = float(np.percentile(frame_rms, 80))

    snr = 20.0 * math.log10(signal_rms / (noise_rms + 1e-12))
    return snr
