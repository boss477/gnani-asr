"""Each pilot finding from the user's notes, encoded as a check the harness must pass."""
import pandas as pd

from asreval.agreement import pair_table, shared_errors
from asreval.audit import repetition_run, script_mismatches, short_gap_language_flips
from asreval.metrics import pair_char_diff
from asreval.rules import RULES, add_features, keep_mask


def test_pause_split_language_flip(pilot_manifest):
    flips = short_gap_language_flips(pilot_manifest, max_gap=0.5, short_s=2.0)
    assert len(flips) == 1
    f = flips.iloc[0]
    assert f["gap_s"] == 0.36 and f["languages"] == "ta->hi" and f["short_part_s"] == 1.3
    # The fix: once pauses <= 0.5 s are joined, the 0.36 s gap no longer exists.
    moved = pilot_manifest.copy()
    moved.loc[moved["segment_id"] == "pilot_ta_split_b", "start"] = 15.8
    assert short_gap_language_flips(moved, max_gap=0.5).empty


def test_english_for_tamil(pilot_manifest, cfg):
    s = script_mismatches(pilot_manifest, cfg).set_index("segment_id")
    assert s.loc["pilot_ta_english", "latin_for_indic"]
    assert s.loc["pilot_ta_english", "expected"] == "Tamil"


def test_confident_loop_beats_correct_hindi(pilot_manifest, cfg):
    df = add_features(pilot_manifest, cfg).set_index("segment_id")
    loop, hindi = df.loc["pilot_kn_loop"], df.loc["pilot_hi_correct"]
    assert loop["f_conf"] == -0.25 and hindi["f_conf"] == -0.44
    rule = next(r for r in RULES if r.name == "whisper_confidence")
    sub = df.loc[["pilot_kn_loop", "pilot_hi_correct"]].reset_index()
    # Any threshold that keeps the correct Hindi clip also keeps the loop.
    for thr in (-0.44, -0.3, -0.25):
        kept = dict(zip(sub["segment_id"], keep_mask(sub, rule, thr)))
        assert not (kept["pilot_hi_correct"] and not kept["pilot_kn_loop"])
    assert repetition_run(loop["hyp_whisper_large"]) >= 8
    assert repetition_run(hindi["hyp_whisper_large"]) == 1


def test_whisper_sizes_share_four_hindi_errors(pilot_manifest, pilot_gold):
    row = pilot_manifest.set_index("segment_id").loc["pilot_hi_shared"]
    ref = pilot_gold["pilot_hi_shared"]["transcript_human"]
    assert shared_errors(ref, row["hyp_whisper_large"], row["hyp_whisper_small"]) == (4, 4, 4)
    # ...and the two-Whisper agreement rule would have accepted it.
    assert pair_char_diff(row["hyp_whisper_large"], row["hyp_whisper_small"]) == 0.0


def test_agreement_lie_table(pilot_manifest, pilot_gold, cfg):
    from asreval.score import add_scores
    rows = pilot_manifest[pilot_manifest["segment_id"].isin(pilot_gold)].copy()
    rows["transcript_human"] = rows["segment_id"].map(lambda s: pilot_gold[s]["transcript_human"])
    rows["language_lid"] = rows["language"]
    rows["language_gold"] = rows["segment_id"].map(lambda s: pilot_gold[s]["language"])
    rows["is_no_speech"] = rows["is_unintelligible"] = False
    scored = add_scores(rows, cfg)
    t = pair_table(scored, cfg).set_index("pair")
    ws = t.loc["whisper_large vs whisper_small"]
    # The Whisper pair agrees on 4 of 4 clips and is wrong on 3 of them (shared errors, loop, English).
    assert ws["agree_n"] == 4 and ws["agree_wrong"] == 3


def test_short_clip_indicconformer_wrong_script(pilot_manifest):
    row = pilot_manifest.set_index("segment_id").loc["pilot_short_ic"]
    assert row["duration"] < 3 and pair_char_diff(row["hyp_whisper_large"], row["hyp_indicconformer"]) == 1.0


def test_overlap_rate_example():
    # Tamil 2-minute sample: 28 of 40 segments flagged for overlap.
    from asreval.audit import flag_rates
    df = pd.DataFrame({"language": ["ta"] * 40, "flags": [("overlap",)] * 28 + [()] * 12})
    r = flag_rates(df).set_index("flag").loc["overlap"]
    assert r["flagged"] == 28 and r["pct"] == 70.0
