"""Cost tracking: what does one hour of curated audio cost?

Drop `StageTimer` into the pipeline to log one JSONL row per (file, stage):

    from asreval.cost import StageTimer
    with StageTimer("timings.jsonl", file=wav, stage="whisper", gpu=True, audio_s=dur):
        run_whisper(...)

Then `asreval report --timings timings.jsonl` turns it into:
  wall-clock min per audio hour   sum of stage wall time / audio hours
  GPU-min per audio hour          sum of wall time of stages marked gpu=True
                                  (ASSUMPTION: the GPU is busy for the whole
                                  stage; real utilisation is lower)
  seconds per file                median and p90 of per-file wall time
  GB per audio hour               bytes written / audio hours
  review-min per accepted hour    from the rules evaluation (see rules.py)
Stages are assumed to run one after another; if you run files in parallel the
wall-clock figure is a sum of work, not elapsed time.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


class StageTimer:
    def __init__(self, log_path, file: str, stage: str, gpu: bool = False,
                 audio_s: float | None = None, bytes_out: int | None = None):
        self.log_path, self.row = Path(log_path), {"file": str(file), "stage": stage, "gpu": gpu,
                                                    "audio_s": audio_s, "bytes_out": bytes_out}

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.row["wall_s"] = round(time.perf_counter() - self.t0, 4)
        self.row["ok"] = exc[0] is None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(self.row) + "\n")
        return False


def load_timings(path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    for c in ("audio_s", "bytes_out", "wall_s"):
        if c not in df.columns:
            df[c] = np.nan
    df["gpu"] = df["gpu"].fillna(False).astype(bool) if "gpu" in df.columns else False
    return df


def cost_summary(timings: pd.DataFrame | None, audio_hours: float | None = None,
                 rules_result: dict | None = None, rule_name: str | None = None) -> dict:
    out: dict = {"measured": timings is not None}
    if timings is not None and len(timings):
        per_file_audio = timings.groupby("file")["audio_s"].max()
        hours = audio_hours if audio_hours else float(per_file_audio.sum()) / 3600
        per_file_wall = timings.groupby("file")["wall_s"].sum()
        out.update({
            "files": int(timings["file"].nunique()), "audio_hours": hours,
            "wall_min_per_audio_hour": float(timings["wall_s"].sum()) / 60 / hours if hours else None,
            "gpu_min_per_audio_hour": float(timings.loc[timings["gpu"], "wall_s"].sum()) / 60 / hours if hours else None,
            "seconds_per_file_median": float(per_file_wall.median()),
            "seconds_per_file_p90": float(per_file_wall.quantile(0.9)),
            "gb_per_audio_hour": float(timings["bytes_out"].fillna(0).sum()) / 1e9 / hours if hours else None,
            "by_stage": timings.groupby("stage").agg(wall_s=("wall_s", "sum"), gpu=("gpu", "max"))
                               .assign(min_per_audio_hour=lambda x: x["wall_s"] / 60 / hours if hours else np.nan)
                               .reset_index().to_dict("records"),
        })
    if rules_result:
        rows = {r["rule"]: r for r in rules_result.get("rules", [])}
        pick = rows.get(rule_name) if rule_name else None
        if pick is None and rows:
            pick = rows.get("review_everything") or next(iter(rows.values()))
        if pick:
            out["review_rule"] = pick["rule"]
            out["review_min_per_accepted_hour"] = pick["review_min_per_accepted_hour"]
            out["review_min_per_audio_hour"] = pick["review_min_per_audio_hour"]
            out["review_source"] = pick["review_source"]
    return out
