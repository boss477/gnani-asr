"""Read the curation pipeline's JSONL manifest into a flat DataFrame.

Field names come from config.py ("fields", "hypotheses", "logprobs").
Canonical columns produced:
  segment_id, recording_id, speaker_id, audio_path, recording_audio_path,
  start, end, duration, sampling_rate, language, status, confidence,
  flags (sorted tuple of flag names), hyp_<system>, logprob_<system>,
  no_speech_prob
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

MISSING = object()
DECISIONS = ("ACCEPT", "REVIEW", "REJECT")


def get_path(row: dict, spec: str | list[str]) -> Any:
    """Look up a dotted path (or the first present of several) in a dict."""
    for path in ([spec] if isinstance(spec, str) else spec):
        cur: Any = row
        ok = True
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return MISSING


def normalise_flags(value: Any) -> tuple[str, ...]:
    """Accept list[str], list[{"name"/"type"/"flag": ...}], dict{flag: bool}
    or a comma-separated string."""
    if value is MISSING or value is None or (isinstance(value, float) and pd.isna(value)):
        return ()
    names: list[str] = []
    if isinstance(value, str):
        names = [v.strip() for v in value.replace(";", ",").split(",")]
    elif isinstance(value, dict):
        names = [k for k, v in value.items() if v]
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, dict):
                n = item.get("name") or item.get("type") or item.get("flag")
                if n and item.get("value", True):
                    names.append(str(n))
            elif item:
                names.append(str(item))
    return tuple(sorted({n for n in names if n}))


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i}: bad JSON ({exc})") from exc
    return rows


def manifest_from_rows(rows: list[dict], cfg: dict) -> pd.DataFrame:
    f = cfg["fields"]
    out = []
    for i, r in enumerate(rows):
        rec: dict[str, Any] = {}
        for key in ("segment_id", "recording_id", "speaker_id", "audio_path",
                    "recording_audio_path", "start", "end", "duration", "sampling_rate",
                    "language", "language_confidence", "confidence", "status",
                    "needs_review", "recording_duration", "validated_transcript"):
            v = get_path(r, f[key])
            rec[key] = None if v is MISSING else v
        rec["flags"] = normalise_flags(get_path(r, f["flags"]))
        for name, spec in cfg["hypotheses"].items():
            v = get_path(r, spec)
            rec[f"hyp_{name}"] = None if v is MISSING else ("" if v is None else str(v))
        for name, spec in cfg.get("logprobs", {}).items():
            v = get_path(r, spec)
            rec[f"logprob_{name}"] = None if v is MISSING else v
        v = get_path(r, cfg.get("no_speech_prob", []))
        rec["no_speech_prob"] = None if v is MISSING else v
        for req in ("segment_id", "recording_id", "start", "end"):
            if rec[req] is None:
                raise ValueError(f"manifest row {i + 1}: missing '{req}' "
                                 f"(looked for {f[req]}); set it in asreval.json")
        out.append(rec)
    df = pd.DataFrame(out)
    df["segment_id"] = df["segment_id"].astype(str)
    df["recording_id"] = df["recording_id"].astype(str)
    for c in ("start", "end"):
        df[c] = df[c].astype(float)
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["duration"] = df["duration"].fillna(df["end"] - df["start"])
    df["language"] = df["language"].fillna("und").astype(str)
    df["status"] = df["status"].fillna("REVIEW").astype(str).str.upper()
    if df["segment_id"].duplicated().any():
        dup = df.loc[df["segment_id"].duplicated(), "segment_id"].iloc[0]
        raise ValueError(f"duplicate segment_id in manifest: {dup}")
    if df["recording_audio_path"].isna().all():
        # ASSUMPTION: audio_path is the full recording when no separate key exists.
        df["recording_audio_path"] = df["audio_path"]
    for c in [c for c in df.columns if c.startswith("logprob_")] + ["no_speech_prob", "confidence"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Drop hypothesis columns that no row provides.
    for c in [c for c in df.columns if c.startswith("hyp_")]:
        if df[c].isna().all():
            df = df.drop(columns=c)
    return df


def load_manifest(path: str | Path, cfg: dict) -> pd.DataFrame:
    return manifest_from_rows(read_jsonl(path), cfg)


def systems(df: pd.DataFrame) -> list[str]:
    return [c[4:] for c in df.columns if c.startswith("hyp_")]


def recording_durations(df: pd.DataFrame) -> pd.Series:
    """Recording length: explicit field if given, else last segment end
    (ASSUMPTION: under-counts trailing silence after the last segment)."""
    explicit = pd.to_numeric(df.get("recording_duration"), errors="coerce")
    by_end = df.groupby("recording_id")["end"].max()
    if explicit is not None and explicit.notna().any():
        exp = df.assign(_rd=explicit).groupby("recording_id")["_rd"].max()
        return exp.fillna(by_end)
    return by_end


def recording_languages(df: pd.DataFrame) -> dict[str, str]:
    """Majority-by-duration LID language per recording."""
    g = df.groupby(["recording_id", "language"])["duration"].sum().reset_index()
    g = g.sort_values(["recording_id", "duration"], ascending=[True, False])
    return dict(g.drop_duplicates("recording_id")[["recording_id", "language"]].values)
