"""Recording-level tune/test split, frozen to disk.

Rule this module enforces: thresholds are tuned only on clips from TUNE
recordings (default 40 %), and the reported numbers come only from TEST
recordings (60 %). Splitting by recording (not by clip) matters because clips
of the same recording share speaker, mic and topic; a clip-level split would
leak and flatter the test numbers.

The split is stratified by the recording's majority LID language and is a
pure function of (recording_id, salt), so it is reproducible. Once written to
splits.json it is never changed; new recordings are appended.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _h(rec: str, salt: str) -> str:
    return hashlib.sha1(f"{salt}:{rec}".encode("utf-8")).hexdigest()


def assign_splits(recording_langs: dict[str, str], tune_fraction: float = 0.4,
                  salt: str = "asreval-v1") -> dict[str, str]:
    by_lang: dict[str, list[str]] = {}
    for rec, lang in recording_langs.items():
        by_lang.setdefault(lang, []).append(rec)
    out = {}
    carry = 0.0  # carry rounding across languages so the global share is ~tune_fraction
    for lang in sorted(by_lang):
        recs = sorted(by_lang[lang], key=lambda r: _h(r, salt))
        want = len(recs) * tune_fraction + carry
        n_tune = int(round(want))
        n_tune = min(max(n_tune, 0), len(recs))
        carry = want - n_tune
        for i, r in enumerate(recs):
            out[r] = "tune" if i < n_tune else "test"
    return out


def load_or_create(path: str | Path, recording_langs: dict[str, str],
                   tune_fraction: float = 0.4, salt: str = "asreval-v1") -> dict[str, str]:
    path = Path(path)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        frozen = data["recordings"]
        new = {r: l for r, l in recording_langs.items() if r not in frozen}
        if new:
            frozen.update(assign_splits(new, tune_fraction, salt))
            data["recordings"] = frozen
            path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        return frozen
    splits = assign_splits(recording_langs, tune_fraction, salt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tune_fraction": tune_fraction, "salt": salt,
                                "recordings": splits}, indent=2, sort_keys=True),
                    encoding="utf-8")
    return splits


def load(path: str | Path) -> dict[str, str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["recordings"]


class SplitLeakError(RuntimeError):
    pass


def assert_disjoint(tune_recordings, test_recordings) -> None:
    both = set(tune_recordings) & set(test_recordings)
    if both:
        raise SplitLeakError(f"recordings in both tune and test: {sorted(both)[:5]}")
