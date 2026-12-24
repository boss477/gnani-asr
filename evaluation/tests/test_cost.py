import pandas as pd
import pytest

from asreval.cost import StageTimer, cost_summary, load_timings


def test_stage_timer_writes_rows(tmp_path):
    log = tmp_path / "t.jsonl"
    with StageTimer(log, file="a.wav", stage="whisper", gpu=True, audio_s=60):
        pass
    with pytest.raises(ZeroDivisionError):
        with StageTimer(log, file="a.wav", stage="vad", audio_s=60):
            1 / 0
    t = load_timings(log)
    assert list(t["stage"]) == ["whisper", "vad"] and list(t["ok"]) == [True, False]


def test_cost_numbers():
    t = pd.DataFrame([
        {"file": "a", "stage": "whisper", "gpu": True, "audio_s": 1800, "wall_s": 120, "bytes_out": 0},
        {"file": "a", "stage": "vad", "gpu": False, "audio_s": 1800, "wall_s": 60, "bytes_out": 5e8},
        {"file": "b", "stage": "whisper", "gpu": True, "audio_s": 1800, "wall_s": 60, "bytes_out": 5e8},
    ])
    c = cost_summary(t)
    assert c["audio_hours"] == 1.0
    assert c["wall_min_per_audio_hour"] == 4.0
    assert c["gpu_min_per_audio_hour"] == 3.0
    assert c["gb_per_audio_hour"] == 1.0
    assert c["seconds_per_file_median"] == 120.0


def test_review_cost_from_rules():
    rules = {"rules": [{"rule": "review_everything", "review_min_per_accepted_hour": 400.0,
                        "review_min_per_audio_hour": 300.0, "review_source": "ASSUMPTION"}]}
    c = cost_summary(None, rules_result=rules)
    assert c["measured"] is False and c["review_min_per_accepted_hour"] == 400.0
