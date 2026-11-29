"""End-to-end test of process_audio with audio I/O and VAD replaced by fakes (no pydub/webrtcvad needed)."""
import sys
import types

import numpy as np
import pandas as pd

from src import preprocess

SR = 16000


def test_process_audio_end_to_end(tmp_path, monkeypatch):
    # 2 s silence, 25 s "speech", 3 s silence, 1 s "speech" (too short), 2 s silence
    parts = [(2, 0), (25, 1), (3, 0), (1, 1), (2, 0)]
    rng = np.random.default_rng(0)
    samples = np.concatenate([
        (rng.normal(0, 3000 if speech else 30, sec * SR)).astype(np.int16) for sec, speech in parts
    ])

    def fake_vad(samps, sr, aggressiveness, frame_ms):
        frame = int(sr * frame_ms / 1000)
        n = len(samps) // frame
        energy = np.abs(samps[: n * frame].astype(np.float32).reshape(n, frame)).mean(axis=1)
        return energy > 500, frame

    written = []
    fake_sf = types.SimpleNamespace(write=lambda path, data, sr: written.append((path, len(data))))
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setattr(preprocess, "load_audio", lambda path, sr: samples)
    monkeypatch.setattr(preprocess, "vad_speech_flags", fake_vad)

    meta = tmp_path / "meta" / "metadata.csv"
    df = preprocess.process_audio(["recording.m4a"], output_dir=str(tmp_path / "audio"), meta_file=str(meta))

    assert list(df.columns) == preprocess.METADATA_COLUMNS
    assert len(df) == 2                                   # 25 s region -> 2 pieces; 1 s region dropped
    assert (df["duration_sec"].between(3, 20)).all()
    assert (df["source_file"] == "recording.m4a").all()
    assert df["snr_estimate"].notna().all() and (df["snr_estimate"] > 30).all()
    assert len(written) == 2
    assert pd.read_csv(meta).shape[0] == 2
