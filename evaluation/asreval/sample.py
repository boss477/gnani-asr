"""Pick the clips a human will transcribe, and export them blind.

Two parts:

1. Segment sample (~60-80 clips) stratified by would-be decision
   (ACCEPT / REVIEW / REJECT) x language x duration bucket. Decisions get an
   equal share first (the corpus is mostly REVIEW/REJECT, so a proportional
   sample would contain almost no ACCEPTs to test). Inside a decision the
   share is proportional to stratum size with at least one clip per stratum
   while the budget lasts. Each clip carries weight = stratum size / clips
   sampled from it, so corpus-level rates can be re-weighted later.

2. Raw windows (default 20 x 30 s) drawn uniformly over recording time,
   ignoring VAD, to estimate speech the VAD missed.

Outputs (in --out):
  blind_export.csv   for annotators: clip_id, audio file, start/end. No model
                     text, no decision, no flags, no confidence, no LID.
  sample_key.csv     DO NOT share with annotators: maps clip_id -> segment,
                     stratum, weight, split.
  gold_template.csv  blank gold sheet to fill in.
  clips/*.wav        optional (--cut-wavs) one WAV per clip, named by clip_id.
"""
from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from .gold import write_gold_template
from .manifest import DECISIONS, recording_durations, recording_languages
from . import splits as splitmod

BUCKETS = [(0.0, 3.0, "<3s"), (3.0, 10.0, "3-10s"), (10.0, float("inf"), ">=10s")]


def duration_bucket(d: float) -> str:
    for lo, hi, name in BUCKETS:
        if lo <= d < hi:
            return name
    return BUCKETS[-1][2]


def _largest_remainder(sizes: dict[str, int], budget: int, min_one: bool = True) -> dict[str, int]:
    """Allocate `budget` across strata proportional to size, capped at size."""
    alloc = {k: 0 for k in sizes}
    keys = sorted(sizes, key=lambda k: (-sizes[k], k))
    if min_one:
        for k in keys:
            if budget <= 0:
                break
            if sizes[k] > 0:
                alloc[k] = 1
                budget -= 1
    while budget > 0:
        room = {k: sizes[k] - alloc[k] for k in keys if sizes[k] - alloc[k] > 0}
        if not room:
            break
        total = sum(room.values())
        quotas = {k: budget * room[k] / total for k in room}
        floors = {k: min(int(q), room[k]) for k, q in quotas.items()}
        given = sum(floors.values())
        for k, v in floors.items():
            alloc[k] += v
        budget -= given
        if budget > 0:
            rem = sorted(room, key=lambda k: (-(quotas[k] - int(quotas[k])), -sizes[k], k))
            for k in rem:
                if budget <= 0:
                    break
                if alloc[k] < sizes[k]:
                    alloc[k] += 1
                    budget -= 1
            if given == 0 and all(alloc[k] >= sizes[k] for k in room):
                break
    return alloc


def stratified_sample(df: pd.DataFrame, n: int = 70, seed: int = 13) -> pd.DataFrame:
    df = df.copy()
    df["bucket"] = df["duration"].map(duration_bucket)
    df["stratum"] = df["status"] + "|" + df["language"] + "|" + df["bucket"]
    decisions = [d for d in DECISIONS if (df["status"] == d).any()]
    others = sorted(set(df["status"]) - set(DECISIONS))
    decisions += others
    dec_sizes = {d: int((df["status"] == d).sum()) for d in decisions}
    # Equal share per decision, capped by availability (remainder redistributed).
    dec_alloc = {d: 0 for d in decisions}
    budget = min(n, len(df))
    while budget > 0:
        open_ = [d for d in decisions if dec_alloc[d] < dec_sizes[d]]
        if not open_:
            break
        share = max(1, budget // len(open_))
        for d in open_:
            take = min(share, dec_sizes[d] - dec_alloc[d], budget)
            dec_alloc[d] += take
            budget -= take
            if budget == 0:
                break
    rng = np.random.default_rng(seed)
    picked = []
    for d in decisions:
        sub = df[df["status"] == d]
        sizes = sub.groupby("stratum").size().to_dict()
        alloc = _largest_remainder(sizes, dec_alloc[d])
        for stratum, k in sorted(alloc.items()):
            if k <= 0:
                continue
            pool = sub[sub["stratum"] == stratum].sort_values("segment_id")
            idx = rng.choice(len(pool), size=k, replace=False)
            chosen = pool.iloc[np.sort(idx)].copy()
            chosen["weight"] = sizes[stratum] / k
            picked.append(chosen)
    out = pd.concat(picked, ignore_index=True) if picked else df.head(0).assign(weight=[])
    return out


def raw_windows(df: pd.DataFrame, n: int = 20, win: float = 30.0, seed: int = 13) -> pd.DataFrame:
    durs = recording_durations(df)
    durs = durs[durs >= win]
    if durs.empty or n <= 0:
        return pd.DataFrame(columns=["recording_id", "start", "end", "vad_covered_s"])
    rng = np.random.default_rng(seed + 1)
    recs = rng.choice(durs.index.to_numpy(), size=n, replace=True,
                      p=(durs / durs.sum()).to_numpy())
    rows = []
    for rec in recs:
        start = float(rng.uniform(0, durs[rec] - win))
        end = start + win
        seg = df[df["recording_id"] == rec]
        covered = _covered(seg[["start", "end"]].to_numpy(), start, end)
        path = seg["recording_audio_path"].dropna()
        rows.append({"recording_id": rec, "start": round(start, 3), "end": round(end, 3),
                     "vad_covered_s": round(covered, 3),
                     "recording_audio_path": path.iloc[0] if len(path) else None})
    return pd.DataFrame(rows)


def _covered(intervals: np.ndarray, a: float, b: float) -> float:
    """Seconds of [a, b] covered by the union of intervals."""
    clipped = sorted((max(s, a), min(e, b)) for s, e in intervals if e > a and s < b)
    total, cur_s, cur_e = 0.0, None, None
    for s, e in clipped:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def clip_id(kind: str, key: str, seed: int) -> str:
    return ("c" if kind == "segment" else "w") + hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:10]


def cut_wav(src: str | Path, start: float, end: float, dst: str | Path) -> None:
    """Cut [start, end] from a PCM WAV with the standard library only."""
    with wave.open(str(src), "rb") as r:
        sr = r.getframerate()
        r.setpos(min(int(start * sr), r.getnframes()))
        frames = r.readframes(max(0, int((end - start) * sr)))
        params = r.getparams()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as w:
        w.setparams(params)
        w.writeframes(frames)


def run_sample(df: pd.DataFrame, out_dir: str | Path, cfg: dict, n: int = 70,
               n_windows: int = 20, window_s: float = 30.0, splits_path: str | Path | None = None,
               cut_wavs: bool = False, seed: int | None = None) -> dict:
    ev = cfg["eval"]
    seed = ev["seed"] if seed is None else seed
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits_path = Path(splits_path) if splits_path else out.parent / "splits.json"
    split_of = splitmod.load_or_create(splits_path, recording_languages(df),
                                       ev["tune_fraction"], ev["split_salt"])

    seg = stratified_sample(df, n=n, seed=seed)
    seg["clip_id"] = [clip_id("segment", s, seed) for s in seg["segment_id"]]
    seg["kind"] = "segment"
    win = raw_windows(df, n=n_windows, win=window_s, seed=seed)
    if len(win):
        win["clip_id"] = [clip_id("window", f"{r}@{s}", seed) for r, s in zip(win["recording_id"], win["start"])]
        win["kind"] = "window"
        win["duration"] = win["end"] - win["start"]
        win["audio_path"] = win["recording_audio_path"]
        win["weight"] = 1.0
    key = pd.concat([seg, win], ignore_index=True, sort=False)
    key["split"] = key["recording_id"].map(split_of)
    key = key.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle: order leaks nothing

    if cut_wavs:
        for r in key.itertuples():
            src = r.recording_audio_path if r.kind == "window" else r.audio_path
            if isinstance(src, str) and Path(src).is_file():
                # ASSUMPTION: start/end are offsets into this file. If audio_path
                # is already a per-segment WAV, set the "start"/"end" mapping or
                # skip --cut-wavs.
                cut_wav(src, r.start, r.end, out / "clips" / f"{r.clip_id}.wav")

    blind = pd.DataFrame({
        "clip_id": key["clip_id"],
        "task": np.where(key["kind"] == "window",
                         "say if there is speech, estimate speech seconds, transcribe it",
                         "transcribe"),
        "audio_path": key["audio_path"],
        "clip_wav": [f"clips/{c}.wav" if cut_wavs else "" for c in key["clip_id"]],
        "start": key["start"].round(3),
        "end": key["end"].round(3),
        "duration": key["duration"].round(3),
    })
    # utf-8-sig so Excel on Windows shows Indic text correctly when annotators open it.
    blind.to_csv(out / "blind_export.csv", index=False, encoding="utf-8-sig")
    keep = ["clip_id", "kind", "segment_id", "recording_id", "speaker_id", "status",
            "language", "bucket", "stratum", "weight", "split", "start", "end",
            "duration", "vad_covered_s"]
    key.reindex(columns=keep).to_csv(out / "sample_key.csv", index=False, encoding="utf-8")
    write_gold_template(key, out / "gold_template.csv")
    return {
        "segments": int((key["kind"] == "segment").sum()),
        "windows": int((key["kind"] == "window").sum()),
        "by_status": key[key["kind"] == "segment"]["status"].value_counts().to_dict(),
        "by_split": key["split"].value_counts().to_dict(),
        "out": str(out),
    }


def assert_blind(export_path: str | Path, df: pd.DataFrame) -> None:
    """Fail if any model text, decision or flag value leaks into the export."""
    text = Path(export_path).read_text(encoding="utf-8-sig")
    header = text.splitlines()[0].lower()
    for banned in ("hyp", "transcript", "status", "flag", "confidence", "language", "logprob"):
        if banned in header:
            raise AssertionError(f"blind export has a '{banned}' column")
    for c in [c for c in df.columns if c.startswith("hyp_")]:
        for t in df[c].dropna():
            t = str(t).strip()
            if len(t) >= 8 and t in text:
                raise AssertionError(f"model text leaked into blind export: {t[:30]!r}")
