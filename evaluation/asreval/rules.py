"""Tune candidate accept rules on the TUNE split, freeze them, report on TEST.

Each rule decides "auto-keep this segment" from model outputs only (no gold),
so % audio kept can be MEASURED on every test-split segment of the corpus.
Whether kept clips are actually good needs gold, so bad-clip rates are
ESTIMATED from the gold test clips:
  * unweighted: k bad / n kept gold clips, Wilson 95 % CI (what the sample shows)
  * weighted:   each clip weighted by stratum size / clips sampled (what the
                corpus would show), 95 % CI from a bootstrap over recordings.

Review minutes use measured review_seconds from the TUNE gold clips when the
annotators logged them; otherwise the assumption in config.review_assumptions
(clearly labelled in the output).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import agreement
from .metrics import bootstrap_ratio, pair_char_diff, ratio, wilson
from .splits import SplitLeakError, assert_disjoint


@dataclass(frozen=True)
class Rule:
    name: str
    description: str
    feature: str | None = None       # column the threshold applies to
    direction: str = "ge"            # keep if feature >= thr ("ge") or <= thr ("le")
    needs: tuple[str, ...] = ()      # hypothesis systems required
    no_serious_flags: bool = False
    fixed: str | None = None         # "accept_status" | "none"


RULES = [
    Rule("review_everything", "Today's setting: auto-accept off, every segment reviewed", fixed="none"),
    Rule("pipeline_would_accept", "Pipeline's own would-be ACCEPT decision", fixed="accept_status"),
    Rule("whisper_confidence", "Whisper avg log-prob >= t (confidence only)", "f_conf", "ge"),
    Rule("two_whisper_agree", "Two Whisper sizes differ by <= t", "f_two_whisper", "le",
         ("whisper_large", "whisper_small")),
    Rule("whisper_indic_agree", "Whisper vs IndicConformer differ by <= t", "f_whisper_indic", "le",
         ("whisper_large", "indicconformer")),
    Rule("agree_plus_flags", "Whisper+IndicConformer agree (<= t) and no serious flag", "f_whisper_indic", "le",
         ("whisper_large", "indicconformer"), no_serious_flags=True),
]


def add_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    prim = cfg["primary_hypothesis"]
    lp = f"logprob_{prim}"
    df["f_conf"] = df[lp] if lp in df.columns else df.get("confidence", np.nan)

    def pdiff(a, b):
        if f"hyp_{a}" not in df.columns or f"hyp_{b}" not in df.columns:
            return np.full(len(df), np.nan)
        return np.array([np.nan if _null(x) or _null(y) else pair_char_diff(x, y)
                         for x, y in zip(df[f"hyp_{a}"], df[f"hyp_{b}"])])

    df["f_two_whisper"] = pdiff("whisper_large", "whisper_small")
    df["f_whisper_indic"] = pdiff("whisper_large", "indicconformer")
    col = f"hyp_{prim}"
    df["has_text"] = df[col].fillna("").astype(str).str.strip().ne("") if col in df.columns else False
    unknown = {u.lower() for u in cfg["unknown_languages"]}
    lang_col = "language_lid" if "language_lid" in df.columns else "language"
    df["known_language"] = ~df[lang_col].fillna("").astype(str).str.lower().isin(unknown)
    serious = set(cfg["serious_flags"])
    df["has_serious_flag"] = df["flags"].map(lambda fl: bool(serious & set(fl or ())))
    return df


def _null(x) -> bool:
    return x is None or (isinstance(x, float) and x != x)


def available(rule: Rule, df: pd.DataFrame) -> bool:
    if rule.feature and df[rule.feature].isna().all():
        return False
    return all(f"hyp_{s}" in df.columns for s in rule.needs)


def keep_mask(df: pd.DataFrame, rule: Rule, thr: float | None) -> np.ndarray:
    if rule.fixed == "none":
        return np.zeros(len(df), dtype=bool)
    if rule.fixed == "accept_status":
        return (df["status"] == "ACCEPT").to_numpy()
    f = df[rule.feature].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        m = f >= thr if rule.direction == "ge" else f <= thr
    m = m & ~np.isnan(f)
    # Preconditions for EVERY threshold rule (a design choice, stated in the
    # report): never auto-accept an empty transcript or an unknown language.
    m = m & df["has_text"].to_numpy(dtype=bool) & df["known_language"].to_numpy(dtype=bool)
    if rule.no_serious_flags:
        m = m & ~df["has_serious_flag"].to_numpy(dtype=bool)
    return m


def tune_threshold(rule: Rule, tune: pd.DataFrame, cfg: dict) -> dict:
    """Most audio kept on TUNE gold clips (weighted) with weighted bad rate <=
    target. Ties -> stricter threshold. Uses only tune rows."""
    ev = cfg["eval"]
    if rule.fixed:
        return {"threshold": None, "feasible": True, "tuned_on_clips": len(tune)}
    vals = np.unique(tune[rule.feature].dropna().to_numpy(dtype=float))
    order = vals[::-1] if rule.direction == "ge" else vals  # strict -> loose
    w = tune["weight"].to_numpy(dtype=float)
    dur = tune["duration"].to_numpy(dtype=float)
    bad = tune["bad"].to_numpy(dtype=bool)
    best = None
    for thr in order:
        k = keep_mask(tune, rule, thr)
        if k.sum() < ev["min_kept_clips_for_tuning"]:
            continue
        rate = (w * bad * k).sum() / (w * k).sum()
        kept = (w * dur * k).sum()
        if rate <= ev["target_bad_rate"] and (best is None or kept > best[1] + 1e-12):
            best = (float(thr), kept, rate, int(k.sum()))
    if best is None:
        strict = float("inf") if rule.direction == "ge" else float("-inf")
        return {"threshold": strict, "feasible": False, "tuned_on_clips": len(tune),
                "note": "no threshold met the target bad rate on tune; rule keeps nothing"}
    return {"threshold": best[0], "feasible": True, "tuned_on_clips": len(tune),
            "tune_weighted_bad_rate": best[2], "tune_kept_clips": best[3]}


def review_model(tune_gold: pd.DataFrame, cfg: dict) -> dict:
    ra = cfg["review_assumptions"]
    if "review_seconds" in tune_gold.columns and tune_gold["review_seconds"].notna().sum() >= 5:
        x = tune_gold.dropna(subset=["review_seconds"])
        rtf = float(x["review_seconds"].sum() / x["duration"].sum())
        return {"source": f"measured on {len(x)} tune clips", "review_rtf": rtf, "per_clip_overhead_s": 0.0}
    return {"source": "ASSUMPTION (no review_seconds in gold)", "review_rtf": ra["review_rtf"],
            "per_clip_overhead_s": ra["per_clip_overhead_s"]}


def evaluate_rule(rule: Rule, thr, test_gold: pd.DataFrame, test_corpus: pd.DataFrame,
                  cfg: dict, review: dict) -> dict:
    ev = cfg["eval"]
    kc = keep_mask(test_corpus, rule, thr)
    dur = test_corpus["duration"].to_numpy(dtype=float)
    total_h, kept_h = dur.sum() / 3600, (dur * kc).sum() / 3600
    rev_s = (review["review_rtf"] * dur + review["per_clip_overhead_s"]) * ~kc
    review_min = rev_s.sum() / 60

    kg = keep_mask(test_gold, rule, thr)
    w = test_gold["weight"].to_numpy(dtype=float)
    bad = test_gold["bad"].to_numpy(dtype=bool)
    n_kept, k_bad = int(kg.sum()), int((bad & kg).sum())
    lo, hi = wilson(k_bad, n_kept, ev["ci_level"])
    wb = ratio(w * bad * kg, w * kg) if n_kept else float("nan")
    wlo, whi = bootstrap_ratio(w * bad * kg, w * kg, test_gold["recording_id"],
                               ev["bootstrap_iters"], ev["ci_level"], ev["seed"]) if n_kept else (np.nan, np.nan)
    good = ~bad
    good_recall = ratio(w * good * kg, w * good)
    # Share of reviewed (not auto-kept) audio a reviewer would accept: weighted
    # good rate among not-kept gold clips (ESTIMATE).
    nk = ~kg
    good_after_review = ratio(w * good * nk, w * nk) if nk.any() else float("nan")
    review_h = total_h - kept_h
    accepted_h = kept_h + (review_h * good_after_review if good_after_review == good_after_review else 0)
    return {
        "rule": rule.name, "description": rule.description, "threshold": thr,
        "pct_audio_kept": 100 * kept_h / total_h if total_h else float("nan"),
        "kept_hours": kept_h, "test_audio_hours": total_h,
        "gold_kept": n_kept, "gold_kept_bad": k_bad,
        "bad_rate": k_bad / n_kept if n_kept else float("nan"), "bad_rate_lo": lo, "bad_rate_hi": hi,
        "bad_rate_weighted": wb, "bad_rate_weighted_lo": wlo, "bad_rate_weighted_hi": whi,
        "good_clip_recall_weighted": good_recall,
        "review_min_per_audio_hour": review_min / total_h if total_h else float("nan"),
        "review_min_per_accepted_hour": review_min / accepted_h if accepted_h else float("nan"),
        "review_source": review["source"],
    }


def flag_metrics(test_gold: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lvl = cfg["eval"]["ci_level"]
    rows = []
    all_flags = sorted({f for fl in test_gold["flags"] for f in fl})
    for flag in all_flags:
        pred = test_gold["flags"].map(lambda fl: flag in fl).to_numpy(dtype=bool)
        if flag in ("wrong_language", "lid_mismatch"):
            truth, tname = test_gold["bad_reasons"].fillna("").str.contains("wrong_language").to_numpy(), "gold language != LID"
        elif flag == "overlap" and "overlap" in test_gold.columns and test_gold["overlap"].notna().any():
            ok = test_gold["overlap"].notna().to_numpy()
            pred = pred[ok]
            truth, tname = test_gold.loc[ok, "overlap"].astype(bool).to_numpy(), "gold overlap label"
        else:
            truth, tname = test_gold["bad"].to_numpy(dtype=bool), "clip bad (any reason)"
        tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
        fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
        p, r, f = (tp, tp + fp), (tp, tp + fn), (fp, fp + tn)
        rows.append({"flag": flag, "truth": tname, "n": len(pred), "fired": tp + fp,
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": p[0] / p[1] if p[1] else np.nan, "precision_ci": wilson(*p, lvl),
                     "recall": r[0] / r[1] if r[1] else np.nan, "recall_ci": wilson(*r, lvl),
                     "fpr": f[0] / f[1] if f[1] else np.nan, "fpr_ci": wilson(*f, lvl)})
    return pd.DataFrame(rows)


def run_rules(corpus: pd.DataFrame, scored: pd.DataFrame, split_of: dict, out_dir, cfg: dict,
              retune: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    corpus = add_features(corpus, cfg)
    scored = add_features(scored, cfg)
    corpus["split"] = corpus["recording_id"].astype(str).map(split_of)
    if corpus["split"].isna().any():
        raise SplitLeakError("some manifest recordings have no frozen split; re-run `sample` first")
    tune = scored[scored["split"] == "tune"]
    test = scored[scored["split"] == "test"]
    assert_disjoint(tune["recording_id"], test["recording_id"])
    assert_disjoint(corpus.loc[corpus["split"] == "tune", "recording_id"],
                    corpus.loc[corpus["split"] == "test", "recording_id"])

    thr_path = out / "thresholds.json"
    tune_ids = sorted(tune["clip_id"])
    if thr_path.is_file() and not retune:
        frozen = json.loads(thr_path.read_text(encoding="utf-8"))
        if set(frozen.get("tune_recordings", [])) & set(test["recording_id"]):
            raise SplitLeakError("frozen thresholds were tuned on recordings now in test")
        thresholds = frozen["rules"]
        status = "reused frozen thresholds.json"
    else:
        thresholds = {r.name: tune_threshold(r, tune, cfg) for r in RULES if available(r, scored)}
        thr_path.write_text(json.dumps({
            "target_bad_rate": cfg["eval"]["target_bad_rate"],
            "bad_cer_threshold": cfg["eval"]["bad_cer_threshold"],
            "tune_clip_ids": tune_ids, "tune_recordings": sorted(set(tune["recording_id"])),
            "rules": thresholds}, indent=2, default=float), encoding="utf-8")
        status = "tuned on tune split and frozen"

    review = review_model(tune, cfg)
    test_corpus = corpus[corpus["split"] == "test"]
    rows, skipped = [], []
    for r in RULES:
        if r.name not in thresholds:
            skipped.append(r.name)
            continue
        res = evaluate_rule(r, thresholds[r.name]["threshold"], test, test_corpus, cfg, review)
        res["feasible_on_tune"] = thresholds[r.name]["feasible"]
        rows.append(res)
    table = pd.DataFrame(rows)
    flags = flag_metrics(test, cfg)
    pairs = agreement.pair_table(test, cfg)
    buckets = agreement.corpus_diff_by_bucket(test_corpus, cfg)
    table.to_csv(out / "rules_table.csv", index=False)
    flags.to_csv(out / "flags_table.csv", index=False)
    pairs.to_csv(out / "agreement_table.csv", index=False)
    buckets.to_csv(out / "agreement_by_duration.csv", index=False)
    result = {"threshold_status": status, "n_tune_gold": len(tune), "n_test_gold": len(test),
              "n_tune_recordings": tune["recording_id"].nunique(),
              "n_test_recordings": test["recording_id"].nunique(),
              "skipped_rules": skipped, "review_model": review,
              "rules": rows, "flags": flags.to_dict(orient="records"),
              "agreement": pairs.to_dict(orient="records"),
              "agreement_by_duration_corpus_test": buckets.to_dict(orient="records")}
    (out / "rules.json").write_text(json.dumps(result, indent=2, default=_json_default), encoding="utf-8")
    return result


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if o != o else float(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)
