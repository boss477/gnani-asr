"""Join pipeline manifest + sample key + human gold, then score CER/WER.

What is MEASURED here: per-system CER/WER against human transcripts on the
sampled clips, raw and normalised, with 95 % bootstrap CIs that resample whole
recordings.

What it is NOT: a corpus-wide error rate. The sample over-represents ACCEPT
and short/rare strata on purpose, so pooled CER here describes the gold
sample. Per-decision rows are the fair comparison; corpus-level rates are
re-weighted in rules.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import prisma
from .gold import load_gold
from .manifest import systems
from .metrics import bootstrap_ratio, edits, ratio, wilson
from .textnorm import MODES, normalise


class JoinError(ValueError):
    pass


def build_eval_table(manifest: pd.DataFrame, key: pd.DataFrame, gold: pd.DataFrame,
                     split_of: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (segment clips joined with gold, raw-window clips joined with gold)."""
    key = key.copy()
    key["clip_id"] = key["clip_id"].astype(str)
    g = gold.set_index("clip_id")
    unknown = sorted(set(g.index) - set(key["clip_id"]))
    if unknown:
        raise JoinError(f"gold clips not in sample key: {unknown[:5]}")
    k = key[key["clip_id"].isin(g.index)].copy()
    k = k.join(g[[c for c in g.columns if c not in ("duration",)]], on="clip_id", rsuffix="_gold")
    mism = k[k["split"] != k["split_gold"]]
    if len(mism):
        raise JoinError(f"clip {mism['clip_id'].iloc[0]}: gold split differs from sample key")
    if split_of is not None:
        frozen = k["recording_id"].astype(str).map(split_of)
        bad = k[frozen != k["split"]]
        if len(bad):
            raise JoinError(f"clip {bad['clip_id'].iloc[0]}: split differs from frozen splits.json")
    k = k.drop(columns=["split_gold"]).rename(columns={"language": "language_lid",
                                                         "language_gold": "language_gold"})
    seg = k[k["kind"] == "segment"].copy()
    win = k[k["kind"] == "window"].copy()
    m = manifest.set_index("segment_id")
    seg["segment_id"] = seg["segment_id"].astype(str)
    missing = sorted(set(seg["segment_id"]) - set(m.index))
    if missing:
        raise JoinError(f"segments in key but not in manifest: {missing[:5]}")
    mcols = [c for c in manifest.columns if c.startswith(("hyp_", "logprob_"))] + \
            ["flags", "no_speech_prob", "confidence", "audio_path"]
    seg = seg.join(m[mcols], on="segment_id")
    seg["duration"] = seg["segment_id"].map(m["duration"])
    # gold "language" column came through the join un-suffixed when the key had
    # its own "language" (LID): pandas keeps the key's; fetch the human one.
    seg["language_gold"] = seg["clip_id"].map(g["language"])
    win["language_gold"] = win["clip_id"].map(g["language"])
    return seg.reset_index(drop=True), win.reset_index(drop=True)


def _edits(ref, hyp, unit, opts):
    if hyp is None or (isinstance(hyp, float) and hyp != hyp):
        return (np.nan, np.nan)  # system has no output for this clip
    return edits(ref, hyp, unit, opts)


def add_scores(seg: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    seg = seg.copy()
    for s in [c[4:] for c in seg.columns if c.startswith("hyp_")]:
        for mode, opts in MODES.items():
            ce = [_edits(r, h, "char", opts) for r, h in zip(seg["transcript_human"], seg[f"hyp_{s}"])]
            we = [_edits(r, h, "word", opts) for r, h in zip(seg["transcript_human"], seg[f"hyp_{s}"])]
            seg[f"cedits_{s}_{mode}"] = [e for e, _ in ce]
            seg[f"cref_{s}_{mode}"] = [n for _, n in ce]
            seg[f"wedits_{s}_{mode}"] = [e for e, _ in we]
            seg[f"wref_{s}_{mode}"] = [n for _, n in we]
            n = np.asarray(seg[f"cref_{s}_{mode}"], dtype=float)
            e = np.asarray(seg[f"cedits_{s}_{mode}"], dtype=float)
            with np.errstate(invalid="ignore"):
                seg[f"cer_{s}_{mode}"] = np.where(n > 0, e / np.maximum(n, 1), np.where(e > 0, 1.0, np.where(np.isnan(e), np.nan, 0.0)))
    special = seg["is_no_speech"] | seg["is_unintelligible"]
    for c in [c for c in seg.columns if c.startswith(("cedits_", "cref_", "wedits_", "wref_", "cer_"))]:
        seg.loc[special, c] = np.nan
    seg = label_bad(seg, cfg)
    return seg


def label_bad(seg: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """DEFINITION of a bad clip, if its primary transcript were accepted."""
    ev, prim = cfg["eval"], cfg["primary_hypothesis"]
    unknown = set(cfg["unknown_languages"])
    reasons = []
    for r in seg.itertuples():
        why = []
        if r.is_unintelligible:
            why.append("unintelligible")
        if r.is_no_speech:
            why.append("no_speech")
        gl = str(getattr(r, "language_gold", "") or "").lower()
        if gl and gl not in unknown and str(r.language_lid).lower() != gl:
            why.append("wrong_language")
        c = getattr(r, f"cer_{prim}_norm", np.nan)
        if c == c and c > ev["bad_cer_threshold"]:  # c == c: not NaN
            why.append("high_cer")
        reasons.append(";".join(why))
    seg = seg.copy()
    seg["bad_reasons"] = reasons
    seg["bad"] = seg["bad_reasons"] != ""
    return seg


def score_table(seg: pd.DataFrame, cfg: dict, split: str = "test") -> pd.DataFrame:
    ev = cfg["eval"]
    d = seg if split == "all" else seg[seg["split"] == split]
    rows = []
    sys_ = [c[4:] for c in d.columns if c.startswith("hyp_")]
    groups = [("language", "ALL", d)] + [("language", l, x) for l, x in d.groupby("language_gold")] + \
             [("status", st, x) for st, x in d.groupby("status")]
    for s in sys_:
        for mode in MODES:
            for by, val, x in groups:
                x = x.dropna(subset=[f"cref_{s}_{mode}"])
                x = x[x[f"hyp_{s}"].notna()]
                if x.empty:
                    continue
                ce, cn = x[f"cedits_{s}_{mode}"], x[f"cref_{s}_{mode}"]
                we, wn = x[f"wedits_{s}_{mode}"], x[f"wref_{s}_{mode}"]
                clo, chi = bootstrap_ratio(ce, cn, x["recording_id"], ev["bootstrap_iters"], ev["ci_level"], ev["seed"])
                wlo, whi = bootstrap_ratio(we, wn, x["recording_id"], ev["bootstrap_iters"], ev["ci_level"], ev["seed"])
                rows.append({"split": split, "system": s, "norm": mode, "by": by, "group": val,
                             "n_clips": len(x), "n_recordings": x["recording_id"].nunique(),
                             "ref_chars": int(cn.sum()), "cer": ratio(ce, cn), "cer_lo": clo, "cer_hi": chi,
                             "ref_words": int(wn.sum()), "wer": ratio(we, wn), "wer_lo": wlo, "wer_hi": whi})
    return pd.DataFrame(rows)


def window_summary(win: pd.DataFrame, cfg: dict, split: str = "test", tolerance_s: float = 2.0) -> dict:
    """VAD-miss estimate from raw 30 s windows. Lower bound: VAD-covered seconds
    include padding, so speech inside a covered span is assumed caught."""
    d = win if split == "all" else win[win["split"] == split]
    d = d[d.get("speech_present").notna()] if "speech_present" in d else d.head(0)
    if d.empty:
        return {"n_windows": 0}
    sp = d["speech_seconds"].fillna(0.0) if "speech_seconds" in d else pd.Series(0.0, index=d.index)
    missed_s = np.maximum(0.0, sp - d["vad_covered_s"].astype(float))
    missed = d["speech_present"].astype(bool) & ((d["vad_covered_s"].astype(float) <= 0) | (missed_s > tolerance_s))
    k, n = int(missed.sum()), len(d)
    lo, hi = wilson(k, n, cfg["eval"]["ci_level"])
    total_s = float((d["end"].astype(float) - d["start"].astype(float)).sum())
    return {"n_windows": n, "windows_with_speech": int(d["speech_present"].astype(bool).sum()),
            "windows_with_missed_speech": k, "rate": k / n, "rate_lo": lo, "rate_hi": hi,
            "missed_speech_s_per_audio_hour": float(missed_s[missed].sum()) / total_s * 3600 if total_s else None,
            "tolerance_s": tolerance_s}


def flags_to_str(v) -> str:
    return ";".join(v) if isinstance(v, (list, tuple)) else ("" if v is None or v != v else str(v))


def run_score(manifest: pd.DataFrame, key_path, gold_path, out_dir, cfg: dict,
              split_of: dict | None = None, clips_dir=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(key_path, dtype={"segment_id": str, "recording_id": str, "clip_id": str})
    gold = load_gold(gold_path)
    seg, win = build_eval_table(manifest, key, gold, split_of)
    notes = []
    if prisma.enabled():
        if clips_dir:
            got = prisma.transcribe_clips(seg["clip_id"], seg["language_lid"], clips_dir, out / "prisma_cache.jsonl")
            seg["hyp_prisma"] = seg["clip_id"].map(got)
            notes.append(f"Prisma: {len(got)} clips transcribed (request format is an unverified assumption).")
        else:
            notes.append("Prisma enabled but no --clips-dir given; skipped.")
    seg = add_scores(seg, cfg)
    table = pd.concat([score_table(seg, cfg, "test"), score_table(seg, cfg, "tune")], ignore_index=True)
    seg_out = seg.copy()
    seg_out["flags"] = seg_out["flags"].map(flags_to_str)
    seg_out.to_csv(out / "scored_clips.csv", index=False, encoding="utf-8")
    win.to_csv(out / "scored_windows.csv", index=False, encoding="utf-8")
    table.to_csv(out / "score_table.csv", index=False, encoding="utf-8")
    summary = {
        "n_segment_clips": len(seg), "n_window_clips": len(win),
        "by_split": seg["split"].value_counts().to_dict(),
        "blind_share": float(seg["blind"].fillna(False).astype(bool).mean()) if len(seg) else None,
        "systems": systems(seg),
        "bad_rate_in_sample_unweighted": float(seg["bad"].mean()) if len(seg) else None,
        "windows_test": window_summary(win, cfg, "test"),
        "notes": notes,
    }
    (out / "score.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return summary


def load_scored(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"segment_id": str, "recording_id": str, "clip_id": str},
                     keep_default_na=True)
    df["flags"] = df["flags"].fillna("").map(lambda s: tuple(x for x in str(s).split(";") if x))
    for c in ("bad", "is_no_speech", "is_unintelligible"):
        df[c] = df[c].astype(str).str.lower().isin(["true", "1"])
    if "overlap" in df.columns:
        df["overlap"] = df["overlap"].map(lambda v: None if pd.isna(v) else str(v).lower() in ("true", "1", "yes"))
    for c in [c for c in df.columns if c.startswith("hyp_")]:
        df[c] = df[c].fillna("").astype(str)
    return df
