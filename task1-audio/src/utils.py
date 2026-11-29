import numpy as np


def normalize_if_int16_like(x: np.ndarray) -> np.ndarray:
    """
    If the signal looks like PCM16 range, normalize to [-1, 1].
    Accepts float or int arrays; returns float32.
    """
    xf = x.astype(np.float32)
    if xf.size and np.max(np.abs(xf)) > 2.0:
        xf = xf / 32768.0
    return xf


def quality_filter(segment: np.ndarray, rms_threshold: float) -> bool:
    """
    Conservative RMS gate to skip near-silent segments.
    Works for int16 or float arrays.
    """
    x = normalize_if_int16_like(segment)
    if x.size == 0:
        return False
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    return rms > float(rms_threshold)
