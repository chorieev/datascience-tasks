import numpy as np
import pytest

from src.segmentation import frames_to_regions, split_region, estimate_snr_db
from src.utils import quality_filter, normalize_if_int16_like

SR = 16000
FRAME = 480  # 30 ms at 16 kHz


def flags(pattern: str) -> np.ndarray:
    return np.array([c == "1" for c in pattern])


def test_no_speech_gives_no_regions():
    assert frames_to_regions(flags("0000"), FRAME) == []
    assert frames_to_regions(np.array([], dtype=bool), FRAME) == []


def test_short_pause_is_merged_long_pause_splits():
    f = flags("111" + "00" + "111" + "0" * 20 + "111")
    regions = frames_to_regions(f, FRAME, padding_frames=0, min_gap_frames=5)
    assert regions == [(0, 8 * FRAME), (28 * FRAME, 31 * FRAME)]


def test_padding_is_clipped_to_recording():
    f = flags("1" + "0" * 10)
    regions = frames_to_regions(f, FRAME, padding_frames=3, min_gap_frames=0, total_samples=11 * FRAME)
    assert regions == [(0, 4 * FRAME)]


def test_region_shorter_than_min_is_dropped():
    assert split_region(0, int(2.9 * SR), SR, 3, 20) == []


def test_region_within_bounds_is_kept_whole():
    assert split_region(100, 100 + 10 * SR, SR, 3, 20) == [(100, 100 + 10 * SR)]


@pytest.mark.parametrize("seconds", [20.5, 21, 39, 41, 95.3])
def test_long_region_split_into_valid_contiguous_pieces(seconds):
    end = int(seconds * SR)
    signal = np.random.default_rng(0).normal(0, 0.1, end).astype(np.float32)
    segs = split_region(0, end, SR, 3, 20, signal=signal)
    assert segs[0][0] == 0 and segs[-1][1] == end                # nothing lost at the edges
    assert all(a[1] == b[0] for a, b in zip(segs, segs[1:]))      # contiguous
    assert all(3 * SR <= e - s <= 20 * SR for s, e in segs)       # every piece within bounds


def test_cut_moves_to_pause():
    # 30 s of "speech" with a silent gap at 14.5-15.5 s: the single cut should land in the gap
    end = 30 * SR
    signal = np.full(end, 0.2, dtype=np.float32)
    signal[int(14.5 * SR):int(15.5 * SR)] = 0.0
    (_, cut), _ = split_region(0, end, SR, 3, 20, signal=signal, search_sec=1.0)
    assert 14.5 * SR <= cut <= 15.5 * SR


def test_snr_uses_noise_floor_when_available():
    seg = np.full(SR, 0.1, dtype=np.float32)
    assert estimate_snr_db(seg, noise_rms=0.01, frame_len=320) == pytest.approx(20.0, abs=1e-3)
    assert estimate_snr_db(np.array([], dtype=np.float32), 0.01, 320) is None


def test_quality_filter_and_normalisation():
    assert not quality_filter(np.zeros(SR), 0.0003)
    assert quality_filter(np.full(SR, 0.01), 0.0003)
    assert normalize_if_int16_like(np.array([16384], dtype=np.int16))[0] == pytest.approx(0.5)
