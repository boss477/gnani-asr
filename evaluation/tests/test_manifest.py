import json

import pytest

from asreval.config import load_config
from asreval.manifest import get_path, load_manifest, manifest_from_rows, normalise_flags, MISSING


def test_dotted_and_fallback_paths():
    row = {"a": {"b": 1}, "c": 2}
    assert get_path(row, "a.b") == 1
    assert get_path(row, ["x.y", "c"]) == 2
    assert get_path(row, "a.z") is MISSING


@pytest.mark.parametrize("value", [["overlap", "wrong_script"], {"overlap": True, "wrong_script": 1, "x": False},
                                   "overlap, wrong_script", [{"name": "overlap"}, {"type": "wrong_script"}]])
def test_flag_formats(value):
    assert normalise_flags(value) == ("overlap", "wrong_script")


def test_required_and_duplicates(cfg):
    base = {"segment_id": "s1", "recording_id": "r1", "start": 0, "end": 1}
    df = manifest_from_rows([base], cfg)
    assert df.loc[0, "duration"] == 1 and df.loc[0, "language"] == "und"
    with pytest.raises(ValueError, match="end"):
        manifest_from_rows([{"segment_id": "s1", "recording_id": "r1", "start": 0}], cfg)
    with pytest.raises(ValueError, match="duplicate"):
        manifest_from_rows([base, base], cfg)


def test_field_names_configurable(tmp_path):
    (tmp_path / "asreval.json").write_text(json.dumps(
        {"fields": {"segment_id": "uid", "start": "t0", "end": "t1"},
         "hypotheses": {"whisper_large": "asr.text"}}), encoding="utf-8")
    cfg = load_config(tmp_path / "asreval.json")
    (tmp_path / "m.jsonl").write_text(json.dumps(
        {"uid": "x", "recording_id": "r", "t0": 1.0, "t1": 2.5, "asr": {"text": "hello"}}) + "\n", encoding="utf-8")
    df = load_manifest(tmp_path / "m.jsonl", cfg)
    assert df.loc[0, "segment_id"] == "x" and df.loc[0, "hyp_whisper_large"] == "hello"
    assert df.loc[0, "duration"] == 1.5


def test_synthetic_manifest_reads(synth_manifest):
    assert {"hyp_whisper_large", "hyp_whisper_small", "hyp_indicconformer"} <= set(synth_manifest.columns)
    assert set(synth_manifest["status"]) == {"ACCEPT", "REVIEW", "REJECT"}
