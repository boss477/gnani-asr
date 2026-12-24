"""Write report.md (tables) and summary.json from score/rules outputs."""
from __future__ import annotations

import datetime as _dt
import json
import math
from pathlib import Path

import pandas as pd

from .audit import run_audit
from .cost import cost_summary, load_timings


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else round(o, 6)
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def _pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and (math.isnan(x))) else f"{100 * x:.{d}f}%"


def _ci(lo, hi, scale=100, d=1):
    if lo is None or hi is None or (isinstance(lo, float) and math.isnan(lo)):
        return ""
    return f" [{scale * lo:.{d}f}, {scale * hi:.{d}f}]"


def _num(x, d=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a" if x is None or math.isnan(x) else ("keep none" if x > 0 else "keep none")
    return f"{x:.{d}f}"


def _table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def upper_bound(r: dict) -> float:
    """The stricter of the Wilson (sample) and bootstrap (weighted) upper bounds."""
    vals = [v for v in (r.get("bad_rate_hi"), r.get("bad_rate_weighted_hi"))
            if v is not None and not math.isnan(v)]
    return max(vals) if vals else float("inf")


def kept_clips_needed(target: float, level_z: float = 1.96) -> int:
    """Smallest n with Wilson upper bound <= target when 0 of n are bad."""
    n = 1
    while n < 100000:
        p_hi = (level_z ** 2 / n) / (1 + level_z ** 2 / n)
        if p_hi <= target:
            return n
        n += 1
    return n


def pick_rule(rules: list[dict], target: float) -> dict | None:
    """Most audio kept among rules whose bad-rate UPPER CI bound on test
    (stricter of Wilson and bootstrap) is <= target. Conservative on purpose:
    small gold sets give wide CIs, and a rate of 0/13 is not proof of < 5 %."""
    ok = [r for r in rules if r["pct_audio_kept"] > 0 and upper_bound(r) <= target]
    return max(ok, key=lambda r: r["pct_audio_kept"]) if ok else None


def build_report(manifest: pd.DataFrame, score_dir, rules_dir, out_dir, cfg: dict,
                 timings_path=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    score = json.loads((Path(score_dir) / "score.json").read_text(encoding="utf-8"))
    st = pd.read_csv(Path(score_dir) / "score_table.csv")
    rules = json.loads((Path(rules_dir) / "rules.json").read_text(encoding="utf-8"))
    audit = run_audit(manifest, cfg)
    timings = load_timings(timings_path) if timings_path else None
    ev = cfg["eval"]
    best = pick_rule(rules["rules"], ev["target_bad_rate"])
    cost = cost_summary(timings, rules_result=rules, rule_name=best["rule"] if best else None)

    md = [f"# ASR curation evaluation report",
          "",
          f"Generated {_dt.date.today().isoformat()}. Thresholds: {rules['threshold_status']}. "
          f"Tune split: {rules['n_tune_gold']} gold clips from {rules['n_tune_recordings']} recordings; "
          f"test split (all numbers below): {rules['n_test_gold']} gold clips from "
          f"{rules['n_test_recordings']} recordings. No recording is in both.",
          "",
          "**Measured vs estimated.** % audio kept is measured on every test-split segment (rules need only "
          "model outputs). Bad-clip rates are estimated from human gold clips: the unweighted rate with a "
          "Wilson 95% CI describes the gold sample; the weighted rate re-weights clips by how many corpus "
          "segments each one stands for, with a 95% bootstrap CI over recordings. "
          f"Review minutes: {rules['review_model']['source']}.",
          ""]
    if best:
        md += [f"**Recommended rule on this data:** `{best['rule']}` keeps {best['pct_audio_kept']:.1f}% of test audio "
               f"with an estimated bad-clip rate of {_pct(best['bad_rate_weighted'])}"
               f"{_ci(best['bad_rate_weighted_lo'], best['bad_rate_weighted_hi'])} "
               f"(both upper bounds within the {_pct(ev['target_bad_rate'], 0)} target).", ""]
    else:
        md += [f"**No rule is proven safe yet.** No rule keeps audio with a bad-rate upper 95% bound "
               f"(stricter of Wilson and bootstrap) within the {_pct(ev['target_bad_rate'], 0)} target on the "
               f"test split. Even with zero bad clips observed, a rule needs about "
               f"{kept_clips_needed(ev['target_bad_rate'])} kept gold test clips before its Wilson upper bound "
               f"drops to {_pct(ev['target_bad_rate'], 0)}. Until then keep reviewing, and read the table as "
               "a ranking, not a guarantee.", ""]

    md += ["## 1. Accept rules (test split, thresholds frozen on tune)", "",
           _table(["Rule", "Threshold", "% audio kept", "Gold kept (bad)", "Bad rate, sample [Wilson 95%]",
                   "Bad rate, weighted [bootstrap 95%]", "Good clips kept", "Review min / audio h",
                   "Review min / accepted h"],
                  [[f"`{r['rule']}`" + ("" if r.get("feasible_on_tune", True) else " (no feasible t on tune)"),
                    "-" if r["threshold"] is None else _num(r["threshold"], 3),
                    f"{r['pct_audio_kept']:.1f}%", f"{r['gold_kept']} ({r['gold_kept_bad']})",
                    _pct(r["bad_rate"]) + _ci(r["bad_rate_lo"], r["bad_rate_hi"]),
                    _pct(r["bad_rate_weighted"]) + _ci(r["bad_rate_weighted_lo"], r["bad_rate_weighted_hi"]),
                    _pct(r["good_clip_recall_weighted"]),
                    _num(r["review_min_per_audio_hour"], 0), _num(r["review_min_per_accepted_hour"], 0)]
                   for r in rules["rules"]]), ""]
    if rules["skipped_rules"]:
        md += [f"Not available (missing system outputs): {', '.join(rules['skipped_rules'])}.", ""]

    md += ["## 2. Agreement lie (test gold)", "",
           "When two systems agree, how often is the agreed text still wrong, and how many errors do they share?", ""]
    if rules["agreement"]:
        md += [_table(["Pair", "Clips", "% agree", "% wrong given agree [Wilson 95%]", "Shared word errors",
                       "% of A's errors shared", "% of B's errors shared"],
                      [[a["pair"], a["n_clips"], f"{a['pct_agree']:.1f}%",
                        ("n/a" if a["pct_wrong_given_agree"] is None or math.isnan(a["pct_wrong_given_agree"])
                         else f"{a['pct_wrong_given_agree']:.1f}%" + _ci(a["wrong_given_agree_lo"], a["wrong_given_agree_hi"], 1)),
                        a["shared_word_errors"], _num(a["pct_of_a_errors_shared"], 1) + "%",
                        _num(a["pct_of_b_errors_shared"], 1) + "%"] for a in rules["agreement"]]), ""]
    if rules["agreement_by_duration_corpus_test"]:
        md += ["Model-vs-model difference on all test-split segments (no gold needed):", "",
               _table(["Pair", "Duration", "Segments", "Median char diff", "% agree"],
                      [[b["pair"], b["bucket"], b["n_segments"], f"{100 * b['median_char_diff']:.0f}%",
                        f"{b['pct_agree']:.1f}%"] for b in rules["agreement_by_duration_corpus_test"]]), ""]

    md += ["## 3. CER / WER vs human transcripts (test split)", "",
           "Pooled over the gold sample (stratified, so not a corpus average). CER ignores spaces. "
           "Raw = whitespace only; norm = NFC, punctuation/danda removed, zero-width dropped, digits to ASCII.", ""]
    t = st[(st["split"] == "test")]
    piv = []
    for (s, by, g), x in t.groupby(["system", "by", "group"], sort=False):
        raw = x[x["norm"] == "raw"]
        nrm = x[x["norm"] == "norm"]
        if nrm.empty:
            continue
        n = nrm.iloc[0]
        piv.append([s, f"{by}={g}", int(n["n_clips"]), int(n["n_recordings"]),
                    _pct(raw.iloc[0]["cer"]) if len(raw) else "n/a",
                    _pct(n["cer"]) + _ci(n["cer_lo"], n["cer_hi"]),
                    _pct(n["wer"]) + _ci(n["wer_lo"], n["wer_hi"])])
    md += [_table(["System", "Group", "Clips", "Recordings", "CER raw", "CER norm [95% CI]", "WER norm [95% CI]"], piv), ""]

    md += ["## 4. Evidence flags vs gold (test split, unweighted)", ""]
    if rules["flags"]:
        md += [_table(["Flag", "Truth", "Fired / n", "Precision", "Recall", "FPR"],
                      [[f["flag"], f["truth"], f"{f['fired']} / {f['n']}",
                        _pct(f["precision"]) + _ci(*f["precision_ci"]), _pct(f["recall"]) + _ci(*f["recall_ci"]),
                        _pct(f["fpr"]) + _ci(*f["fpr_ci"])] for f in rules["flags"]]), ""]

    w = score.get("windows_test", {})
    md += ["## 5. Speech the VAD missed (raw 30 s windows, test split)", ""]
    if w.get("n_windows"):
        md += [f"{w['windows_with_missed_speech']} of {w['n_windows']} windows had speech outside VAD segments "
               f"({_pct(w['rate'])}{_ci(w['rate_lo'], w['rate_hi'])}); about "
               f"{_num(w['missed_speech_s_per_audio_hour'], 0)} s of missed speech per audio hour "
               "(lower bound: speech inside VAD padding counts as caught).", ""]
    else:
        md += ["No annotated raw windows in the test split.", ""]

    md += ["## 6. Cost", ""]
    if cost.get("measured"):
        md += [_table(["Measure", "Value"], [
            ["Audio hours timed", _num(cost["audio_hours"], 2)],
            ["Wall-clock min per audio hour", _num(cost["wall_min_per_audio_hour"], 1)],
            ["GPU-min per audio hour (stage wall time, upper bound)", _num(cost["gpu_min_per_audio_hour"], 1)],
            ["Seconds per file (median / p90)", f"{cost['seconds_per_file_median']:.1f} / {cost['seconds_per_file_p90']:.1f}"],
            ["GB written per audio hour", _num(cost["gb_per_audio_hour"], 3)],
            [f"Review min per accepted hour ({cost.get('review_rule', 'n/a')})", _num(cost.get("review_min_per_accepted_hour"), 0)],
        ]), ""]
    else:
        md += ["No timings file given (`--timings`), so compute cost is not measured.", ""]

    md += ["## 7. Pilot failure modes on the whole manifest", "",
           _table(["Check", "Count"], [
               ["Language flips across pauses <= %.2f s with a part < %.1f s" % (ev["max_join_gap_s"], ev["short_fragment_s"]),
                audit["short_gap_language_flips"]],
               ["Transcript script differs from LID language", audit["script_mismatches"]],
               ["...of which Latin text for an Indic language", audit["latin_for_indic"]],
               ["Repetition loops (run >= 4), by system",
                ", ".join(f"{k}: {v}" for k, v in audit["repetition_loops"].items()) or "0"],
           ]), ""]
    top = sorted(audit["flag_rates"], key=lambda r: -r["pct"])[:8]
    if top:
        md += ["Highest flag rates by LID language:", "",
               _table(["Language", "Flag", "Flagged / segments"],
                      [[r["language"], r["flag"], f"{r['flagged']} / {r['segments']} ({r['pct']:.0f}%)"] for r in top]), ""]

    md += ["## Definitions and assumptions", "",
           f"- Bad clip (definition): human says no speech or unintelligible, human language differs from LID, "
           f"or normalised CER of `{cfg['primary_hypothesis']}` > {ev['bad_cer_threshold']:.2f}.",
           f"- Agreement (definition): symmetric char difference <= {ev['agree_cer_threshold']:.2f}.",
           f"- Tuning target (choice): weighted bad rate <= {ev['target_bad_rate']:.2f} on the tune split.",
           f"- Split: {int(100 * ev['tune_fraction'])}% of recordings tune / rest test, by recording, frozen in splits.json.",
           f"- Review cost: {rules['review_model']['source']} (rtf {rules['review_model']['review_rtf']:.2f}, "
           f"overhead {rules['review_model']['per_clip_overhead_s']:.0f} s/clip).",
           "- Every threshold rule also requires a non-empty transcript and a known LID language (design choice).",
           "- Reviewed audio counts as accepted at the weighted good rate of non-kept gold clips (estimate).",
           ""]
    if score.get("notes"):
        md += ["Notes: " + " ".join(score["notes"]), ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    summary = _clean({
        "generated": _dt.date.today().isoformat(),
        "threshold_status": rules["threshold_status"],
        "gold": {"tune_clips": rules["n_tune_gold"], "test_clips": rules["n_test_gold"],
                 "tune_recordings": rules["n_tune_recordings"], "test_recordings": rules["n_test_recordings"]},
        "recommended_rule": best["rule"] if best else None,
        "kept_gold_clips_needed_for_target": kept_clips_needed(ev["target_bad_rate"]),
        "rules": rules["rules"], "agreement": rules["agreement"],
        "cer_test_all": t[(t["by"] == "language") & (t["group"] == "ALL")].to_dict("records"),
        "vad_windows": w, "cost": cost,
        "audit": {k: v for k, v in audit.items() if k != "flag_rates"},
        "definitions": {"bad_cer_threshold": ev["bad_cer_threshold"],
                        "agree_cer_threshold": ev["agree_cer_threshold"],
                        "target_bad_rate": ev["target_bad_rate"], "tune_fraction": ev["tune_fraction"],
                        "primary_hypothesis": cfg["primary_hypothesis"]},
    })
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
