"""Agreement-lie analysis: when two systems agree, how often are they both wrong?

Model agreement is cheap to compute on the whole corpus, so it is tempting to
auto-accept on it. It only works if the systems' errors are independent. The
pilot showed they are not: both Whisper sizes made the same 4 Hindi spelling
errors. This module measures, per system pair:

  pct_agree           share of clips whose outputs differ by <= agree threshold
  wrong_given_agree   share of agreeing clips where the agreed text is wrong
                      vs the human transcript (CER > bad threshold)
  shared errors       word-level errors (same reference position, same wrong
                      word) that both systems make, vs each system's total

Corpus-level agreement (no gold needed) is also reported by duration bucket,
because the pilot found Whisper vs IndicConformer differed by a median 17 % on
clips >= 3 s but 100 % (often a different script) on clips < 3 s.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .metrics import align, pair_char_diff, wilson
from .sample import duration_bucket
from .textnorm import normalise


def error_set(ref: str, hyp: str) -> set:
    r, h = normalise(ref).split(), normalise(hyp).split()
    out = set()
    for op, idx, _rt, ht in align(r, h):
        out.add((op, idx, ht))
    return out


def shared_errors(ref: str, hyp_a: str, hyp_b: str) -> tuple[int, int, int]:
    ea, eb = error_set(ref, hyp_a), error_set(ref, hyp_b)
    return len(ea & eb), len(ea), len(eb)


def _text_wrong(row, s: str, thr: float) -> bool:
    if row["is_unintelligible"]:
        return True
    if row["is_no_speech"]:
        return normalise(row[f"hyp_{s}"]) != ""
    c = row.get(f"cer_{s}_norm", np.nan)
    return bool(c == c and c > thr)


def pair_table(gold: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ev = cfg["eval"]
    sys_ = [c[4:] for c in gold.columns if c.startswith("hyp_")]
    rows = []
    for a, b in combinations(sys_, 2):
        d = gold[gold[f"hyp_{a}"].notna() & gold[f"hyp_{b}"].notna()]
        d = d[(d[f"hyp_{a}"] != "") | (d[f"hyp_{b}"] != "") | d["is_no_speech"]]
        if d.empty:
            continue
        diff = np.array([pair_char_diff(x, y) for x, y in zip(d[f"hyp_{a}"], d[f"hyp_{b}"])])
        agree = diff <= ev["agree_cer_threshold"]
        exact = np.array([normalise(x) == normalise(y) for x, y in zip(d[f"hyp_{a}"], d[f"hyp_{b}"])])
        wrong_a = np.array([_text_wrong(r, a, ev["bad_cer_threshold"]) for _, r in d.iterrows()])
        k, n = int((agree & wrong_a).sum()), int(agree.sum())
        lo, hi = wilson(k, n, ev["ci_level"])
        sh = [shared_errors(r["transcript_human"], r[f"hyp_{a}"], r[f"hyp_{b}"])
              for _, r in d.iterrows() if not (r["is_no_speech"] or r["is_unintelligible"])]
        s_sh, s_a, s_b = (sum(x[i] for x in sh) for i in range(3)) if sh else (0, 0, 0)
        rows.append({
            "pair": f"{a} vs {b}", "n_clips": len(d),
            "pct_agree": 100 * agree.mean(), "pct_exact_match": 100 * exact.mean(),
            "median_char_diff": float(np.median(diff)),
            "agree_n": n, "agree_wrong": k,
            "pct_wrong_given_agree": 100 * k / n if n else np.nan,
            "wrong_given_agree_lo": 100 * lo if n else np.nan,
            "wrong_given_agree_hi": 100 * hi if n else np.nan,
            "shared_word_errors": s_sh, f"errors_a": s_a, "errors_b": s_b,
            "pct_of_a_errors_shared": 100 * s_sh / s_a if s_a else np.nan,
            "pct_of_b_errors_shared": 100 * s_sh / s_b if s_b else np.nan,
        })
    return pd.DataFrame(rows)


def corpus_diff_by_bucket(corpus: pd.DataFrame, cfg: dict, cut_s: float = 3.0) -> pd.DataFrame:
    """Model-vs-model difference on every segment (no gold), split at cut_s."""
    sys_ = [c[4:] for c in corpus.columns if c.startswith("hyp_")]
    rows = []
    for a, b in combinations(sys_, 2):
        d = corpus[corpus[f"hyp_{a}"].notna() & corpus[f"hyp_{b}"].notna()]
        if d.empty:
            continue
        diff = np.array([pair_char_diff(x, y) for x, y in zip(d[f"hyp_{a}"], d[f"hyp_{b}"])])
        short = d["duration"].to_numpy() < cut_s
        for name, m in ((f"<{cut_s:g}s", short), (f">={cut_s:g}s", ~short)):
            if m.any():
                rows.append({"pair": f"{a} vs {b}", "bucket": name, "n_segments": int(m.sum()),
                             "median_char_diff": float(np.median(diff[m])),
                             "pct_agree": 100 * float((diff[m] <= cfg["eval"]["agree_cer_threshold"]).mean())})
    return pd.DataFrame(rows)


__all__ = ["pair_table", "corpus_diff_by_bucket", "shared_errors", "duration_bucket"]
