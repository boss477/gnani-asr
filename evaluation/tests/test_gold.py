import pandas as pd
import pytest

from asreval.gold import GoldSchemaError, load_gold, write_gold_template

ROW = {"clip_id": "c1", "language": "ta", "duration": 3.2, "transcript_human": "நான்",
       "annotator": "a1", "blind": "yes", "split": "test", "notes": ""}


def _csv(tmp_path, rows):
    p = tmp_path / "gold.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_loads_csv_and_jsonl(tmp_path):
    g = load_gold(_csv(tmp_path, [ROW, {**ROW, "clip_id": "c2", "transcript_human": "<no_speech>", "blind": "no"}]))
    assert list(g["blind"]) == [True, False]
    assert g.set_index("clip_id").loc["c2", "is_no_speech"]
    p = tmp_path / "gold.jsonl"
    pd.DataFrame([ROW]).to_json(p, orient="records", lines=True, force_ascii=False)
    assert load_gold(p).iloc[0]["transcript_human"] == "நான்"


@pytest.mark.parametrize("bad, msg", [
    ({"split": "train"}, "split"),
    ({"transcript_human": ""}, "transcript_human"),
    ({"blind": "maybe"}, "blind"),
])
def test_rejects_bad_values(tmp_path, bad, msg):
    with pytest.raises(GoldSchemaError, match=msg):
        load_gold(_csv(tmp_path, [{**ROW, **bad}]))


def test_rejects_missing_column_and_duplicates(tmp_path):
    with pytest.raises(GoldSchemaError, match="missing"):
        load_gold(_csv(tmp_path, [{k: v for k, v in ROW.items() if k != "annotator"}]))
    with pytest.raises(GoldSchemaError, match="duplicate"):
        load_gold(_csv(tmp_path, [ROW, ROW]))


def test_template_is_loadable_after_filling(tmp_path):
    clips = pd.DataFrame({"clip_id": ["c1"], "duration": [2.0], "split": ["tune"]})
    write_gold_template(clips, tmp_path / "t.csv")
    t = pd.read_csv(tmp_path / "t.csv", dtype=str, keep_default_na=False)
    assert t.loc[0, "language"] == ""  # not pre-filled from LID on purpose
    t.loc[0, ["language", "transcript_human", "annotator"]] = ["hi", "हाँ", "a1"]
    t.to_csv(tmp_path / "t.csv", index=False)
    assert load_gold(tmp_path / "t.csv").loc[0, "split"] == "tune"
