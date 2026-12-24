import math

import numpy as np
import pytest

from asreval.metrics import align, bootstrap_ratio, cer, edits, levenshtein, pair_char_diff, wer, wilson
from asreval.textnorm import RAW


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein(["a", "b"], ["a", "b"]) == 0


def test_cer_wer_basic():
    assert cer("abc", "abd") == pytest.approx(1 / 3)
    assert wer("the cat sat", "the cat sit") == pytest.approx(1 / 3)
    assert cer("a b", "ab") == 0.0  # CER ignores spaces (documented)
    assert cer("", "") == 0.0 and cer("", "x") == 1.0


def test_raw_vs_norm_differ_on_punctuation():
    assert cer("Hello, world", "hello world", RAW) > 0
    assert cer("Hello, world", "hello world") == 0


def test_pair_char_diff_wrong_script_is_100pct():
    assert pair_char_diff("हाँ बिल्कुल", "ಹೌದು") == 1.0
    assert pair_char_diff("same", "same") == 0.0
    assert pair_char_diff("", "") == 0.0


def test_align_ops():
    ops = align("a b c".split(), "a x c d".split())
    assert ("S", 1, "b", "x") in ops and ("I", 3, None, "d") in ops


def test_wilson_known_values():
    lo, hi = wilson(0, 13)
    assert lo == 0.0 and hi == pytest.approx(0.2281, abs=1e-3)
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_bootstrap_by_recording():
    num = [1, 2, 3, 4, 0, 1]
    den = [10, 10, 10, 10, 10, 10]
    groups = ["r1", "r1", "r2", "r2", "r3", "r3"]
    lo, hi = bootstrap_ratio(num, den, groups, iters=3000, seed=1)
    point = sum(num) / sum(den)
    assert lo <= point <= hi
    # identical groups -> zero-width interval
    lo2, hi2 = bootstrap_ratio([1, 1], [10, 10], ["a", "b"], iters=500)
    assert lo2 == pytest.approx(0.1) and hi2 == pytest.approx(0.1)


def test_matches_jiwer_if_installed():
    jiwer = pytest.importorskip("jiwer")
    ref, hyp = "the quick brown fox", "the quack brown fax jumps"
    assert wer(ref, hyp, RAW) == pytest.approx(jiwer.wer(ref, hyp))
