import pandas as pd

from asreval.agreement import corpus_diff_by_bucket, shared_errors
from asreval.audit import repetition_run, run_audit


def test_shared_errors_counts_only_identical():
    ref = "a b c d"
    assert shared_errors(ref, "a x c d", "a x c d") == (1, 1, 1)
    assert shared_errors(ref, "a x c d", "a y c d") == (0, 1, 1)


def test_corpus_diff_by_duration(cfg):
    df = pd.DataFrame({"duration": [1.5, 1.8, 5.0, 6.0],
                       "hyp_whisper_large": ["हाँ जी", "ठीक है", "आज मौसम अच्छा है", "कल मिलते हैं"],
                       "hyp_indicconformer": ["ಹೌದು", "சரி", "आज मौसम अच्छा हैं", "कल मिलते हैं"]})
    t = corpus_diff_by_bucket(df, cfg).set_index("bucket")
    assert t.loc["<3s", "median_char_diff"] == 1.0
    assert t.loc[">=3s", "median_char_diff"] < 0.1


def test_repetition_run():
    assert repetition_run("ನ ನ ನ ನ ನ") == 5
    assert repetition_run("hahahaha") == 4
    assert repetition_run("normal sentence here") == 1


def test_audit_on_synthetic(synth_manifest, cfg):
    a = run_audit(synth_manifest, cfg)
    assert a["segments"] == len(synth_manifest)
    assert a["latin_for_indic"] >= 1 and a["repetition_loops"].get("whisper_large", 0) >= 1
