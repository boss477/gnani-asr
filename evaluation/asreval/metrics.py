"""Edit distance, CER/WER, Wilson and recording-level bootstrap intervals.

The edit distance is implemented here (no dependency). If `jiwer` is
installed, tests check that our WER/CER match it on the same strings.
"""
from __future__ import annotations

import math
from typing import Hashable, Sequence

import numpy as np

from .textnorm import NORM, NormOptions, normalise


def _z(level: float) -> float:
    try:
        from scipy.stats import norm  # optional
        return float(norm.ppf(0.5 + level / 2))
    except Exception:  # scipy missing: exact enough for the usual levels
        return {0.90: 1.6448536, 0.95: 1.9599640, 0.99: 2.5758293}.get(round(level, 2), 1.9599640)


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def align(ref: Sequence, hyp: Sequence) -> list[tuple[str, int, object, object]]:
    """Minimum-edit alignment. Returns error ops only:
    ("S", ref_index, ref_tok, hyp_tok), ("D", ref_index, ref_tok, None),
    ("I", ref_index_before, None, hyp_tok)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops.append(("S", i - 1, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", i - 1, ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", i, None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def char_units(text: str) -> list[str]:
    """Characters with spaces removed (CER convention used here; documented)."""
    return [c for c in text if not c.isspace()]


def word_units(text: str) -> list[str]:
    return text.split()


def edits(ref: str, hyp: str, unit: str = "char", opts: NormOptions = NORM) -> tuple[int, int]:
    """(edit count, reference length) after normalisation."""
    r, h = normalise(ref, opts), normalise(hyp, opts)
    f = char_units if unit == "char" else word_units
    ru, hu = f(r), f(h)
    return levenshtein(ru, hu), len(ru)


def cer(ref: str, hyp: str, opts: NormOptions = NORM) -> float:
    e, n = edits(ref, hyp, "char", opts)
    return e / n if n else (0.0 if e == 0 else 1.0)


def wer(ref: str, hyp: str, opts: NormOptions = NORM) -> float:
    e, n = edits(ref, hyp, "word", opts)
    return e / n if n else (0.0 if e == 0 else 1.0)


def pair_char_diff(a: str, b: str, opts: NormOptions = NORM) -> float:
    """Symmetric model-vs-model difference: edits / max length, in [0, 1].
    Two outputs in different scripts come out near 1.0 (100 %)."""
    ua, ub = char_units(normalise(a, opts)), char_units(normalise(b, opts))
    if not ua and not ub:
        return 0.0
    return levenshtein(ua, ub) / max(len(ua), len(ub))


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = _z(level)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ratio(num: Sequence[float], den: Sequence[float], groups: Sequence[Hashable],
                    iters: int = 2000, level: float = 0.95, seed: int = 13) -> tuple[float, float]:
    """Percentile CI of sum(num)/sum(den), resampling whole GROUPS (recordings)
    with replacement. Clips from one recording are correlated (same speaker,
    channel, topic), so resampling clips would give falsely narrow intervals."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    if len(num) == 0:
        return (float("nan"), float("nan"))
    codes, uniq = _codes(groups)
    g = len(uniq)
    gnum = np.bincount(codes, weights=num, minlength=g)
    gden = np.bincount(codes, weights=den, minlength=g)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(iters, g))
    sn, sd = gnum[idx].sum(1), gden[idx].sum(1)
    ok = sd > 0
    if not ok.any():
        return (float("nan"), float("nan"))
    ratios = sn[ok] / sd[ok]
    a = (1 - level) / 2
    return float(np.quantile(ratios, a)), float(np.quantile(ratios, 1 - a))


def _codes(groups):
    uniq = {}
    codes = np.array([uniq.setdefault(x, len(uniq)) for x in groups], dtype=np.int64)
    return codes, list(uniq)


def ratio(num, den) -> float:
    d = float(np.sum(den))
    return float(np.sum(num)) / d if d > 0 else float("nan")
