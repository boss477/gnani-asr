"""All configurable names and numbers live here, in one place.

Two kinds of values are kept apart on purpose:

* FIELD NAMES: how to read the curation pipeline's JSONL manifest. These are
  my best guess from the pipeline description, NOT read from the real
  manifest (the real files live on the user's machine). If your manifest uses
  other keys, override them in an `asreval.json` file instead of editing code.

* EVALUATION NUMBERS: thresholds that DEFINE what "bad" means (an analyst
  choice, not a measurement) and review-cost ASSUMPTIONS used only when no
  measured review time exists in the gold set. Every report prints these so a
  reader can see which numbers were chosen and which were measured.

Override any key with a JSON file (deep-merged):

    {"fields": {"segment_id": "seg_id"},
     "hypotheses": {"whisper_large": ["asr.whisper.text"]},
     "eval": {"bad_cer_threshold": 0.15}}
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    # Canonical name -> key in the manifest (dotted path for nested dicts, or
    # a list of candidate paths: the first one present in a row wins).
    "fields": {
        "segment_id": ["segment_id", "seg_id", "id"],
        "recording_id": ["recording_id", "rec_id"],
        "speaker_id": ["speaker_id", "speaker"],
        "audio_path": ["audio_path", "audio_filepath", "path"],
        # Path of the full (16 kHz mono) recording, used to cut raw windows.
        # If missing, audio_path is assumed to be the full recording.
        "recording_audio_path": ["recording_audio_path", "source_audio_path"],
        "start": ["start", "start_s", "offset"],
        "end": ["end", "end_s"],
        "duration": ["duration", "duration_s"],
        "sampling_rate": ["sampling_rate", "sample_rate", "sr"],
        "language": ["language", "lang", "lid_language"],
        "language_confidence": ["language_confidence", "lid_confidence"],
        "machine_transcript": ["machine_transcript", "text", "transcript"],
        "validated_transcript": ["validated_transcript"],
        "confidence": ["confidence"],
        "flags": ["flags", "evidence_flags"],
        # Would-be decision (ACCEPT / REVIEW / REJECT) the pipeline assigned.
        "status": ["status", "decision"],
        "needs_review": ["needs_review", "review", "review_flag"],
        "model_versions": ["model_versions"],
        "recording_duration": ["recording_duration", "source_duration"],
    },
    # One entry per ASR system. Missing systems are simply skipped (a rule that
    # needs them is reported as "not available").
    "hypotheses": {
        "whisper_large": ["hypotheses.whisper_large.text", "machine_transcript"],
        "whisper_small": ["hypotheses.whisper_small.text", "hypotheses.whisper_turbo.text"],
        "indicconformer": ["hypotheses.indicconformer.text", "second_opinion.text"],
    },
    "logprobs": {
        "whisper_large": ["hypotheses.whisper_large.avg_logprob", "avg_logprob"],
        "whisper_small": ["hypotheses.whisper_small.avg_logprob"],
    },
    "no_speech_prob": ["hypotheses.whisper_large.no_speech_prob", "no_speech_prob"],
    # The transcript that would be accepted into the dataset.
    "primary_hypothesis": "whisper_large",
    # Flags that block acceptance in the "agreement + all flags" rule.
    "serious_flags": [
        "hallucination_repetition",
        "hallucination_no_speech",
        "hallucination_stock_phrase",
        "words_over_silence",
        "uncovered_speech",
        "wrong_language",
        "wrong_script",
        "model_disagreement",
        "overlap",
    ],
    # Expected script per language code, used by script checks.
    "language_scripts": {
        "hi": "Devanagari",
        "ta": "Tamil",
        "kn": "Kannada",
        "bn": "Bengali",
        "gu": "Gujarati",
        "en": "Latin",
    },
    # Values treated as "language unknown".
    "unknown_languages": ["und", "unknown", "uncertain", ""],
    "eval": {
        # DEFINITION (choice, not measurement): a kept clip is "bad" if the
        # accepted transcript's normalised CER vs the human transcript is
        # above this, or the language/speech labels are wrong.
        "bad_cer_threshold": 0.10,
        # DEFINITION: two systems "agree" when their symmetric character
        # difference is at or below this.
        "agree_cer_threshold": 0.10,
        # Thresholds are tuned to keep the most audio while the (weighted)
        # bad-clip rate on the TUNE split stays at or below this target.
        "target_bad_rate": 0.05,
        "min_kept_clips_for_tuning": 3,
        "tune_fraction": 0.40,
        "split_salt": "asreval-v1",
        "bootstrap_iters": 2000,
        "ci_level": 0.95,
        "seed": 13,
        # Pilot finding: a 0.36 s pause split a Tamil clip. Gaps at or below
        # this are treated as "should have been joined".
        "max_join_gap_s": 0.5,
        "short_fragment_s": 2.0,
    },
    # ASSUMPTIONS used only when the gold set has no measured review_seconds.
    "review_assumptions": {
        "review_rtf": 3.0,          # minutes of review per minute of audio
        "per_clip_overhead_s": 15.0,  # open / listen / decide per clip
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Default config, deep-merged with `path` or ./asreval.json if present."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    candidate = Path(path) if path else Path("asreval.json")
    if candidate.is_file():
        with open(candidate, encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, json.load(fh))
    elif path:
        raise FileNotFoundError(f"config file not found: {path}")
    return cfg
