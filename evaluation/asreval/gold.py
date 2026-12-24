"""Gold-set schema, template writer and loader (CSV or JSONL).

Required columns (one row per clip a human transcribed):
  clip_id          opaque ID from the sample key (hides the stratum)
  language         language the HUMAN heard (ISO code, e.g. ta, hi; "und")
  duration         seconds
  transcript_human the human transcript, or a special token:
                     <no_speech>       nothing intelligible was said
                     <unintelligible>  speech, but cannot be transcribed
  annotator        annotator ID
  blind            true if the annotator never saw any model output
  split            tune | test (copied from the frozen recording split)
  notes            free text

Optional columns:
  speech_present   yes/no, for raw 30 s windows
  speech_seconds   human estimate of speech seconds in a raw window
  overlap          yes/no, two speakers talking at once
  review_seconds   measured time the annotator spent on the clip
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = ["clip_id", "language", "duration", "transcript_human", "annotator",
            "blind", "split", "notes"]
OPTIONAL = ["speech_present", "speech_seconds", "overlap", "review_seconds"]
NO_SPEECH = "<no_speech>"
UNINTELLIGIBLE = "<unintelligible>"
SPLITS = ("tune", "test")

_TRUE = {"1", "true", "yes", "y", "t"}
_FALSE = {"0", "false", "no", "n", "f", ""}


class GoldSchemaError(ValueError):
    pass


def _to_bool(v, col: str, clip: str):
    if isinstance(v, bool):
        return v
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise GoldSchemaError(f"clip {clip}: column '{col}' must be yes/no, got {v!r}")


def load_gold(path: str | Path, require_transcripts: bool = True) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in (".jsonl", ".json"):
        df = pd.read_json(path, lines=True, dtype=False)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise GoldSchemaError(f"{path}: missing columns {missing}")
    df = df.copy()
    df["clip_id"] = df["clip_id"].astype(str).str.strip()
    if (df["clip_id"] == "").any():
        raise GoldSchemaError(f"{path}: empty clip_id")
    dup = df["clip_id"][df["clip_id"].duplicated()]
    if len(dup):
        raise GoldSchemaError(f"{path}: duplicate clip_id {dup.iloc[0]}")
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    bad = df.loc[~df["split"].isin(SPLITS), "clip_id"]
    if len(bad):
        raise GoldSchemaError(f"clip {bad.iloc[0]}: split must be tune or test")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["language"] = df["language"].astype(str).str.strip().str.lower()
    df["transcript_human"] = df["transcript_human"].fillna("").astype(str).str.strip()
    df["notes"] = df["notes"].fillna("").astype(str)
    df["blind"] = [_to_bool(v, "blind", c) for v, c in zip(df["blind"], df["clip_id"])]
    for col in ("speech_present", "overlap"):
        if col in df.columns:
            df[col] = [_to_bool(v, col, c) for v, c in zip(df[col], df["clip_id"])]
    for col in ("speech_seconds", "review_seconds"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if require_transcripts:
        empty = df.loc[df["transcript_human"] == "", "clip_id"]
        if len(empty):
            raise GoldSchemaError(
                f"clip {empty.iloc[0]}: transcript_human is empty "
                f"(use {NO_SPEECH} or {UNINTELLIGIBLE} instead of leaving it blank)")
    df["is_no_speech"] = df["transcript_human"] == NO_SPEECH
    df["is_unintelligible"] = df["transcript_human"] == UNINTELLIGIBLE
    return df


def write_gold_template(clips: pd.DataFrame, path: str | Path) -> None:
    """Blank gold sheet: clip_id, duration and split pre-filled; the rest is
    for the annotator. `language` is left blank on purpose so the human label
    is not anchored on the model's LID guess."""
    t = pd.DataFrame({
        "clip_id": clips["clip_id"],
        "language": "",
        "duration": clips["duration"].round(3),
        "transcript_human": "",
        "annotator": "",
        "blind": "yes",
        "split": clips["split"],
        "notes": "",
        "speech_present": "",
        "speech_seconds": "",
        "overlap": "",
        "review_seconds": "",
    })
    t.to_csv(path, index=False, encoding="utf-8-sig")  # Excel-friendly for Indic scripts
