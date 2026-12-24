"""Manifest audit: re-check known pilot failure modes on the whole corpus.

These checks need no gold. Each is tied to something the pilot actually saw:

* short_gap_language_flips: a 0.36 s pause split a Tamil clip and the 1.3 s
  remainder came out as Hindi. After the fix (join pauses <= 0.5 s) this count
  should be 0; a non-zero count means the fix regressed or another gap size
  causes it.
* script_mismatch: transcript script differs from the LID language's script,
  e.g. Whisper wrote "So, let me tell you, how are you going to make it?" for
  Tamil speech (Latin text, Tamil LID).
* repetition_loops: Whisper small looped a Kannada syllable with a BETTER
  log-prob (-0.25) than a correct Hindi clip (-0.44), so confidence cannot
  catch loops; this counts them directly.
* flag rates per language: e.g. the 2-minute Tamil sample had 28 of 40
  segments flagged for overlap.
"""
from __future__ import annotations

import re

import pandas as pd

from .textnorm import dominant_script, normalise


def short_gap_language_flips(df: pd.DataFrame, max_gap: float = 0.5, short_s: float = 2.0,
                             same_speaker: bool = True) -> pd.DataFrame:
    rows = []
    for rec, g in df.sort_values(["recording_id", "start"]).groupby("recording_id"):
        recs = g.to_dict("records")
        for p, n in zip(recs, recs[1:]):
            gap = n["start"] - p["end"]
            if not (0 <= gap <= max_gap):
                continue
            if same_speaker and p.get("speaker_id") and n.get("speaker_id") and p["speaker_id"] != n["speaker_id"]:
                continue
            if p["language"] != n["language"] and min(p["duration"], n["duration"]) < short_s:
                rows.append({"recording_id": rec, "first": p["segment_id"], "second": n["segment_id"],
                             "gap_s": round(gap, 3), "languages": f"{p['language']}->{n['language']}",
                             "short_part_s": round(min(p["duration"], n["duration"]), 3)})
    return pd.DataFrame(rows)


def script_mismatches(df: pd.DataFrame, cfg: dict, min_share: float = 0.5) -> pd.DataFrame:
    col = f"hyp_{cfg['primary_hypothesis']}"
    expect = cfg["language_scripts"]
    rows = []
    if col not in df.columns:
        return pd.DataFrame(rows)
    for r in df.itertuples():
        want = expect.get(str(r.language).lower())
        text = getattr(r, col)
        if not want or not isinstance(text, str) or not text.strip():
            continue
        got, share = dominant_script(text)
        if got and got != want and share >= min_share:
            rows.append({"segment_id": r.segment_id, "language": r.language, "expected": want,
                         "got": got, "latin_for_indic": got == "Latin" and want != "Latin"})
    return pd.DataFrame(rows)


def repetition_run(text: str, max_unit: int = 4) -> int:
    """Longest run of an immediately repeated unit (a word, or a 1-4 char
    sequence without spaces), e.g. 'ಕ ಕ ಕ ಕ ಕ' -> 5."""
    t = normalise(text)
    words = t.split()
    best, run = 1 if words else 0, 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    s = t.replace(" ", "")
    for k in range(1, max_unit + 1):
        m = re.findall(r"((.{%d})\2+)" % k, s)
        for whole, unit in m:
            best = max(best, len(whole) // len(unit))
    return best


def repetition_loops(df: pd.DataFrame, cfg: dict, min_run: int = 4) -> pd.DataFrame:
    rows = []
    for c in [c for c in df.columns if c.startswith("hyp_")]:
        for r in df[["segment_id", "language", c] + [x for x in df.columns if x == f"logprob_{c[4:]}"]].itertuples(index=False):
            text = r[2]
            if isinstance(text, str) and text:
                n = repetition_run(text)
                if n >= min_run:
                    rows.append({"system": c[4:], "segment_id": r[0], "language": r[1], "run": n,
                                 "avg_logprob": r[3] if len(r) > 3 else None})
    return pd.DataFrame(rows)


def flag_rates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang, g in df.groupby("language"):
        counts = pd.Series([f for fl in g["flags"] for f in set(fl)]).value_counts()
        for flag, k in counts.items():
            rows.append({"language": lang, "flag": flag, "segments": len(g), "flagged": int(k),
                         "pct": 100 * k / len(g)})
    return pd.DataFrame(rows)


def run_audit(df: pd.DataFrame, cfg: dict) -> dict:
    ev = cfg["eval"]
    flips = short_gap_language_flips(df, ev["max_join_gap_s"], ev["short_fragment_s"])
    scripts = script_mismatches(df, cfg)
    loops = repetition_loops(df, cfg)
    return {
        "segments": len(df), "recordings": int(df["recording_id"].nunique()),
        "short_gap_language_flips": len(flips),
        "short_gap_language_flip_examples": flips.head(5).to_dict("records"),
        "script_mismatches": len(scripts),
        "latin_for_indic": int(scripts["latin_for_indic"].sum()) if len(scripts) else 0,
        "repetition_loops": loops.groupby("system").size().to_dict() if len(loops) else {},
        "flag_rates": flag_rates(df).to_dict("records"),
    }
