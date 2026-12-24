import json

import numpy as np
import pandas as pd
import pytest

from asreval import splits as splitmod
from asreval.config import load_config
from asreval.manifest import load_manifest
from asreval.rules import RULES, add_features, keep_mask, run_rules
from asreval.score import load_scored
from asreval.splits import SplitLeakError


def _inputs(demo_run):
    cfg = load_config(None)
    man = load_manifest(demo_run / "synthetic_data" / "manifest.jsonl", cfg)
    scored = load_scored(demo_run / "score" / "scored_clips.csv")
    return cfg, man, scored, splitmod.load(demo_run / "splits.json")


def test_thresholds_ignore_test_labels(demo_run, tmp_path):
    """Flipping every TEST label must not move any tuned threshold."""
    cfg, man, scored, split_of = _inputs(demo_run)
    a = run_rules(man, scored, split_of, tmp_path / "a", cfg)
    flipped = scored.copy()
    t = flipped["split"] == "test"
    flipped.loc[t, "bad"] = ~flipped.loc[t, "bad"]
    run_rules(man, flipped, split_of, tmp_path / "b", cfg)
    ta = json.loads((tmp_path / "a" / "thresholds.json").read_text())["rules"]
    tb = json.loads((tmp_path / "b" / "thresholds.json").read_text())["rules"]
    assert {k: v["threshold"] for k, v in ta.items()} == {k: v["threshold"] for k, v in tb.items()}
    assert a["n_test_gold"] > 0 and a["n_tune_gold"] > 0


def test_frozen_thresholds_are_reused(demo_run, tmp_path):
    cfg, man, scored, split_of = _inputs(demo_run)
    run_rules(man, scored, split_of, tmp_path, cfg)
    first = (tmp_path / "thresholds.json").read_text()
    changed = scored.copy()
    changed.loc[changed["split"] == "tune", "bad"] = True
    res = run_rules(man, changed, split_of, tmp_path, cfg)
    assert res["threshold_status"].startswith("reused")
    assert (tmp_path / "thresholds.json").read_text() == first


def test_leak_raises(demo_run, tmp_path):
    cfg, man, scored, split_of = _inputs(demo_run)
    bad = scored.copy()
    rec = bad.loc[bad["split"] == "test", "recording_id"].iloc[0]
    i = bad.index[bad["split"] == "tune"][0]
    bad.loc[i, "recording_id"] = rec
    with pytest.raises(SplitLeakError):
        run_rules(man, bad, split_of, tmp_path, cfg)


def test_rule_table_fields(demo_run):
    res = json.loads((demo_run / "rules" / "rules.json").read_text())
    names = [r["rule"] for r in res["rules"]]
    assert names == [r.name for r in RULES]
    for r in res["rules"]:
        assert 0 <= r["pct_audio_kept"] <= 100
        assert r["review_min_per_audio_hour"] >= 0
    base = next(r for r in res["rules"] if r["rule"] == "review_everything")
    assert base["pct_audio_kept"] == 0
    assert all(r["review_min_per_audio_hour"] <= base["review_min_per_audio_hour"] + 1e-9 for r in res["rules"])


def test_empty_text_and_unknown_language_never_kept(cfg):
    df = pd.DataFrame({"hyp_whisper_large": ["", "abc", "abc"], "hyp_indicconformer": ["", "abc", "abc"],
                       "language": ["hi", "und", "hi"], "flags": [(), (), ()], "status": "REVIEW",
                       "logprob_whisper_large": [0.0, 0.0, 0.0]})
    df = add_features(df, cfg)
    rule = next(r for r in RULES if r.name == "whisper_indic_agree")
    assert list(keep_mask(df, rule, 0.5)) == [False, False, True]


def test_flag_metrics_counts_add_up(demo_run):
    f = pd.read_csv(demo_run / "rules" / "flags_table.csv")
    assert ((f["tp"] + f["fp"] + f["fn"] + f["tn"]) == f["n"]).all()
