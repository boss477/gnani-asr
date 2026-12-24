import wave

import numpy as np
import pandas as pd
import pytest

from asreval.sample import assert_blind, cut_wav, raw_windows, run_sample, stratified_sample


def test_stratified_covers_decisions_and_weights(synth_manifest):
    s = stratified_sample(synth_manifest, n=70, seed=1)
    assert len(s) == 70
    counts = s["status"].value_counts()
    assert set(counts.index) == {"ACCEPT", "REVIEW", "REJECT"}
    assert counts.min() >= 20  # equal share per decision, not proportional
    # weights reproduce stratum sizes: sum of weights per stratum == stratum size
    sizes = (synth_manifest.assign(bucket=synth_manifest["duration"].map(
        lambda d: "<3s" if d < 3 else "3-10s" if d < 10 else ">=10s"))
        .assign(stratum=lambda d: d["status"] + "|" + d["language"] + "|" + d["bucket"])
        .groupby("stratum").size())
    w = s.groupby("stratum")["weight"].sum()
    assert np.allclose(w, sizes[w.index])
    assert s["segment_id"].is_unique


def test_raw_windows(synth_manifest):
    w = raw_windows(synth_manifest, n=20, win=30.0, seed=2)
    assert len(w) == 20
    assert np.allclose(w["end"] - w["start"], 30.0)
    assert (w["vad_covered_s"] >= 0).all() and (w["vad_covered_s"] <= 30.0 + 1e-6).all()


def test_run_sample_outputs_are_blind(synth_manifest, cfg, tmp_path):
    res = run_sample(synth_manifest, tmp_path / "s", cfg, n=60, n_windows=20)
    assert res["segments"] == 60 and res["windows"] == 20
    blind = pd.read_csv(tmp_path / "s" / "blind_export.csv")
    key = pd.read_csv(tmp_path / "s" / "sample_key.csv", dtype=str)
    assert_blind(tmp_path / "s" / "blind_export.csv", synth_manifest)
    assert not any(sid in " ".join(blind["clip_id"]) for sid in key["segment_id"].dropna())
    assert set(key["split"]) == {"tune", "test"}
    assert (tmp_path / "splits.json").is_file()


def test_assert_blind_catches_leak(synth_manifest, tmp_path):
    leak = synth_manifest["hyp_whisper_large"].str.len().idxmax()
    p = tmp_path / "bad.csv"
    pd.DataFrame({"clip_id": ["x"], "audio_path": [synth_manifest.loc[leak, "hyp_whisper_large"]]}).to_csv(p, index=False)
    with pytest.raises(AssertionError, match="leaked"):
        assert_blind(p, synth_manifest)
    pd.DataFrame({"clip_id": ["x"], "status": ["ACCEPT"]}).to_csv(p, index=False)
    with pytest.raises(AssertionError, match="status"):
        assert_blind(p, synth_manifest)


def test_cut_wav(tmp_path):
    src = tmp_path / "a.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
    cut_wav(src, 0.5, 2.0, tmp_path / "c" / "x.wav")
    with wave.open(str(tmp_path / "c" / "x.wav")) as r:
        assert r.getnframes() == 24000 and r.getframerate() == 16000
