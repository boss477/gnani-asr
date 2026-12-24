import pandas as pd
import pytest

from asreval.gold import load_gold
from asreval.score import JoinError, add_scores, build_eval_table, label_bad, load_scored


def _setup(tmp_path, cfg, gold_rows, key_split="test"):
    from asreval.manifest import manifest_from_rows
    man = manifest_from_rows([
        {"segment_id": "s1", "recording_id": "r1", "start": 0, "end": 4, "language": "hi",
         "hypotheses": {"whisper_large": {"text": "आज मौसम अच्छा है"}}},
        {"segment_id": "s2", "recording_id": "r2", "start": 0, "end": 4, "language": "hi",
         "hypotheses": {"whisper_large": {"text": "नमस्ते"}}},
    ], cfg)
    key = pd.DataFrame({"clip_id": ["c1", "c2"], "kind": "segment", "segment_id": ["s1", "s2"],
                        "recording_id": ["r1", "r2"], "status": "REVIEW", "language": "hi",
                        "weight": 1.0, "split": key_split, "start": 0.0, "end": 4.0, "duration": 4.0})
    p = tmp_path / "g.csv"
    pd.DataFrame(gold_rows).to_csv(p, index=False)
    return man, key, load_gold(p)


G = {"annotator": "a", "blind": "yes", "split": "test", "notes": "", "duration": 4}


def test_bad_labels(tmp_path, cfg):
    man, key, gold = _setup(tmp_path, cfg, [
        {**G, "clip_id": "c1", "language": "hi", "transcript_human": "आज मौसम अच्छा है"},
        {**G, "clip_id": "c2", "language": "ta", "transcript_human": "வணக்கம்"},
    ])
    seg, _ = build_eval_table(man, key, gold)
    seg = add_scores(seg, cfg).set_index("clip_id")
    assert not seg.loc["c1", "bad"] and seg.loc["c1", "cer_whisper_large_norm"] == 0
    assert set(seg.loc["c2", "bad_reasons"].split(";")) == {"wrong_language", "high_cer"}


def test_no_speech_is_bad_and_excluded_from_cer(tmp_path, cfg):
    man, key, gold = _setup(tmp_path, cfg, [
        {**G, "clip_id": "c1", "language": "hi", "transcript_human": "<no_speech>"}])
    seg = add_scores(build_eval_table(man, key, gold)[0], cfg)
    assert seg.loc[0, "bad"] and pd.isna(seg.loc[0, "cer_whisper_large_norm"])


def test_join_errors(tmp_path, cfg):
    man, key, gold = _setup(tmp_path, cfg, [{**G, "clip_id": "zz", "language": "hi", "transcript_human": "x"}])
    with pytest.raises(JoinError, match="not in sample key"):
        build_eval_table(man, key, gold)
    man, key, gold = _setup(tmp_path, cfg, [{**G, "clip_id": "c1", "language": "hi", "transcript_human": "x"}],
                            key_split="tune")
    with pytest.raises(JoinError, match="split"):
        build_eval_table(man, key, gold)
    man, key, gold = _setup(tmp_path, cfg, [{**G, "clip_id": "c1", "language": "hi", "transcript_human": "x"}])
    with pytest.raises(JoinError, match="frozen"):
        build_eval_table(man, key, gold, split_of={"r1": "tune", "r2": "test"})


def test_score_table_on_demo(demo_run):
    t = pd.read_csv(demo_run / "score" / "score_table.csv")
    assert set(t["norm"]) == {"raw", "norm"} and set(t["split"]) == {"tune", "test"}
    ok = t.dropna(subset=["cer_lo"])
    assert ((ok["cer_lo"] <= ok["cer"] + 1e-9) & (ok["cer"] <= ok["cer_hi"] + 1e-9)).all()
    s = load_scored(demo_run / "score" / "scored_clips.csv")
    assert s["bad"].dtype == bool and isinstance(s.loc[0, "flags"], tuple)
