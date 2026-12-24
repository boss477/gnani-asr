import json

import pandas as pd

from asreval.cli import main


def test_four_commands_separately(tmp_path):
    d = tmp_path
    assert main(["synth", "--out", str(d / "data"), "--per-lang", "3", "--und", "1"]) == 0
    m = str(d / "data" / "manifest.jsonl")
    assert main(["sample", "--manifest", m, "--out", str(d / "sample"), "--n", "60", "--windows", "20"]) == 0
    assert main(["annotate-synthetic", "--key", str(d / "sample" / "sample_key.csv"),
                 "--truth", str(d / "data" / "_synthetic_truth.jsonl"), "--out", str(d / "gold.csv")]) == 0
    assert main(["score", "--manifest", m, "--key", str(d / "sample" / "sample_key.csv"), "--gold",
                 str(d / "gold.csv"), "--splits", str(d / "splits.json"), "--out", str(d / "score")]) == 0
    assert main(["rules", "--manifest", m, "--scored", str(d / "score" / "scored_clips.csv"),
                 "--splits", str(d / "splits.json"), "--out", str(d / "rules")]) == 0
    assert main(["report", "--manifest", m, "--score", str(d / "score"), "--rules", str(d / "rules"),
                 "--timings", str(d / "data" / "timings.jsonl"), "--out", str(d / "report")]) == 0
    md = (d / "report" / "report.md").read_text(encoding="utf-8")
    for heading in ("## 1. Accept rules", "## 2. Agreement lie", "## 3. CER / WER", "## 6. Cost"):
        assert heading in md


def test_demo_report_and_summary(demo_run):
    md = (demo_run / "report" / "report.md").read_text(encoding="utf-8")
    assert "| `agree_plus_flags`" in md and "whisper_large vs whisper_small" in md
    s = json.loads((demo_run / "report" / "summary.json").read_text(encoding="utf-8"))
    assert {"rules", "agreement", "cost", "definitions", "recommended_rule", "audit"} <= set(s)
    assert s["cost"]["measured"] and s["cost"]["gpu_min_per_audio_hour"] > 0
    json.dumps(s, allow_nan=False)  # strict JSON: no NaN/Infinity
