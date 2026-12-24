"""Synthetic corpus so the whole harness can run without any real audio.

Everything here is MADE UP: random syllable "words" in the right Unicode
scripts, invented error rates, invented timings. It exists to exercise the
code paths and to reproduce the SHAPE of the pilot findings (shared Whisper
spelling errors, English text for Tamil speech, confident Kannada loops,
IndicConformer collapsing on clips < 3 s, heavy overlap in one Tamil
conversation). None of the numbers it produces describe Gnani data.

Writes: manifest.jsonl, timings.jsonl, _synthetic_truth.jsonl (the hidden
"human" answer, used only by `simulate_annotations`).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import pair_char_diff
from .textnorm import dominant_script

ALPHABETS = {
    "hi": ("कखगचजटडतदनपबमयरलवसह", "ािीुूेैोौ"),
    "ta": ("கஙசஞடணதநபமயரலவழளறன", "ாிீுூெேைொோ"),
    "kn": ("ಕಖಗಚಜಟಡತದನಪಬಮಯರಲವಸಹ", "ಾಿೀುೂೆೇೈೊೋ"),
    "bn": ("কখগচজটডতদনপবমযরলসহ", "ািীুূেৈোৌ"),
    "gu": ("કખગચજટડતદનપબમયરલવસહ", "ાિીુૂેૈોૌ"),
}
SCRIPTS = {"hi": "Devanagari", "ta": "Tamil", "kn": "Kannada", "bn": "Bengali", "gu": "Gujarati"}
ENGLISH_FOR_TAMIL = "So, let me tell you, how are you going to make it?"  # seen in the pilot
STOCK_PHRASE = "Thank you for watching."
LANGS = ["kn", "bn", "gu", "ta", "hi"]


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def make_word(rng, lang: str) -> str:
    cons, signs = ALPHABETS[lang]
    return "".join(cons[rng.integers(len(cons))] + (signs[rng.integers(len(signs))] if rng.random() < 0.7 else "")
                   for _ in range(rng.integers(1, 4)))


def variant(word: str, lang: str, salt: str) -> str:
    """Deterministic misspelling: swap one vowel sign (same input -> same error)."""
    cons, signs = ALPHABETS[lang]
    h = _h(salt + word)
    chars = list(word)
    pos = [i for i, c in enumerate(chars) if c in signs]
    if pos:
        i = pos[h % len(pos)]
        chars[i] = signs[(signs.index(chars[i]) + 1 + h % (len(signs) - 1)) % len(signs)]
    else:
        chars.append(signs[h % len(signs)])
    return "".join(chars)


def corrupt(words, lang, rng, p_random, salt, systematic=True):
    out = []
    for w in words:
        if systematic and _h("sys" + w) % 12 == 0:      # shared by both Whisper sizes
            out.append(variant(w, lang, "whisper"))
        elif rng.random() < p_random:
            r = rng.random()
            if r < 0.7:
                out.append(variant(w, lang, salt + str(rng.integers(1000))))
            elif r < 0.85:
                continue  # deletion
            else:
                out.extend([w, make_word(rng, lang)])  # insertion
        else:
            out.append(w)
    return out


def generate(out_dir, n_per_lang: int = 5, n_und: int = 3, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = [(lang, f"rec_{lang}_{i:02d}") for lang in LANGS for i in range(n_per_lang)]
    recs += [(LANGS[rng.integers(5)], f"rec_und_{i:02d}") for i in range(n_und)]
    manifest, truth, timings = [], [], []
    for true_lang, rec in recs:
        is_und = rec.startswith("rec_und")
        conversation = rec == "rec_ta_00"  # the heavy-overlap Tamil conversation
        n_spk = 2 if conversation else int(rng.integers(1, 4))
        t = float(rng.uniform(0.5, 2.0))
        missed = []
        n_seg = int(rng.integers(14, 26))
        for j in range(n_seg):
            if rng.random() < 0.2:  # a long stretch with no segment; often VAD missed speech in it
                gap = float(rng.uniform(8, 15))
                if rng.random() < 0.7:
                    ms = t + float(rng.uniform(1, gap - 6))
                    missed.append((ms, ms + float(rng.uniform(2.5, 5.0))))
                t += gap
            dur = float(np.clip(rng.lognormal(math.log(4.5), 0.75), 0.6, 28.0))
            start, end = t, t + dur
            t = end + (0.36 if rng.random() < 0.05 else float(rng.uniform(0.6, 2.0)))
            sid = f"{rec}_s{j:03d}"
            spk = f"{rec}_spk{int(rng.integers(n_spk))}"
            has_speech = rng.random() > 0.04
            overlap = bool(rng.random() < (0.7 if conversation else 0.08)) and has_speech
            short = dur < 3.0
            words = [make_word(rng, true_lang) for _ in range(max(1, round(dur * 2.2)))]
            ref = " ".join(words) if has_speech else "<no_speech>"
            # LID: short clips and overlap get it wrong more often; "und" recordings stay unknown.
            p_lid_wrong = (0.35 if dur < 1.5 else 0.12 if short else 0.03) + (0.05 if overlap else 0)
            lid_wrong = rng.random() < p_lid_wrong
            lid = (rng.choice([l for l in LANGS if l != true_lang]) if lid_wrong else true_lang)
            lid_conf = float(rng.uniform(0.35, 0.65) if lid_wrong else rng.uniform(0.7, 0.99))
            if is_und and rng.random() < 0.6:
                lid, lid_conf = "und", float(rng.uniform(0.2, 0.5))
            p_err = (0.03 if not short else 0.10) * (2.0 if overlap else 1.0)
            kind = "normal"
            if not has_speech:
                kind = "stock" if rng.random() < 0.6 else "empty"
            elif true_lang == "ta" and rng.random() < 0.06:
                kind = "english"
            elif true_lang == "kn" and rng.random() < 0.08:
                kind = "loop"
            # Whisper large
            if kind == "stock":
                wl, lp_l = STOCK_PHRASE, -0.45
            elif kind == "empty":
                wl, lp_l = "", -0.9
            elif kind == "english":
                wl, lp_l = ENGLISH_FOR_TAMIL, -0.30
            elif kind == "loop":
                syl = ALPHABETS["kn"][0][rng.integers(5)]
                wl, lp_l = " ".join([syl] * int(rng.integers(6, 12))), -0.25
            elif lid_wrong and lid in ALPHABETS:
                # Decoding forced into the wrong language: text in the LID's script (pilot: Tamil -> Hindi).
                wl = " ".join(make_word(rng, lid) for _ in words)
                lp_l = -0.35 + float(rng.normal(0, 0.1))
            else:
                hw = corrupt(words, true_lang, rng, p_err, "L")
                wl = " ".join(hw)
                lp_l = -0.12 - 1.5 * p_err + float(rng.normal(0, 0.08))
            # Whisper small: same systematic errors, more random ones, often the same hallucination
            if kind in ("stock", "english", "loop") and rng.random() < 0.7:
                ws = wl
            elif kind == "empty" or not has_speech:
                ws = "" if rng.random() < 0.5 else STOCK_PHRASE
            elif lid_wrong and lid in ALPHABETS:
                ws = " ".join(make_word(rng, lid) for _ in words)
            else:
                ws = " ".join(corrupt(words, true_lang, rng, p_err * 2, "S"))
            lp_s = lp_l - float(rng.uniform(0.02, 0.15))
            # IndicConformer: independent errors; on < 3 s often a different script entirely
            if not has_speech:
                ic = ""
            elif lid_wrong and lid in ALPHABETS:
                ic = " ".join(make_word(rng, lid) for _ in words)
            elif short and rng.random() < 0.7:
                other = rng.choice([l for l in LANGS if l != true_lang])
                ic = " ".join(make_word(rng, other) for _ in words)
            else:
                ic = " ".join(corrupt(words, true_lang, rng, p_err * 2.5, "IC", systematic=False))
            # Evidence flags (stand-ins for the pipeline's detectors)
            flags = []
            if kind == "loop":
                flags.append("hallucination_repetition")
            if wl == STOCK_PHRASE:
                flags.append("hallucination_stock_phrase")
            if not has_speech and wl:
                flags.append("words_over_silence")
            exp = SCRIPTS.get(lid)
            got, _ = dominant_script(wl)
            if exp and got and got not in (exp,):
                flags.append("wrong_script")
            if lid_conf < 0.6:
                flags.append("wrong_language")
            diff = pair_char_diff(wl, ic)
            if diff > 0.3:
                flags.append("model_disagreement")
            if (overlap and rng.random() < 0.85) or (not overlap and rng.random() < 0.06):
                flags.append("overlap")
            if lp_l > -0.35 and not flags and diff <= 0.10:
                status = "ACCEPT"
            elif {"hallucination_repetition", "hallucination_stock_phrase", "words_over_silence", "wrong_script"} & set(flags):
                status = "REJECT"
            else:
                status = "REVIEW"
            manifest.append({
                "audio_path": f"synthetic_audio/{rec}_16k.wav", "recording_id": rec, "segment_id": sid,
                "speaker_id": spk, "start": round(start, 3), "end": round(end, 3),
                "duration": round(dur, 3), "sampling_rate": 16000, "language": lid,
                "language_confidence": round(lid_conf, 3),
                "machine_transcript": wl, "validated_transcript": None,
                "confidence": round(math.exp(lp_l), 4),
                "hypotheses": {
                    "whisper_large": {"text": wl, "avg_logprob": round(lp_l, 4),
                                      "no_speech_prob": round(float(rng.uniform(0.6, 0.95) if not has_speech else rng.uniform(0, 0.3)), 3)},
                    "whisper_small": {"text": ws, "avg_logprob": round(lp_s, 4)},
                    "indicconformer": {"text": ic},
                },
                "flags": sorted(set(flags)), "status": status, "needs_review": True,
                "model_versions": {"whisper_large": "synthetic", "indicconformer": "synthetic"},
            })
            truth.append({"segment_id": sid, "recording_id": rec, "language": true_lang,
                          "transcript": ref, "overlap": overlap, "has_speech": has_speech,
                          "start": start, "end": end})
        rec_len = t + 1.0
        truth.append({"recording_id": rec, "missed_speech": missed, "recording_duration": rec_len})
        for m in manifest:
            if m["recording_id"] == rec:
                m["recording_duration"] = round(rec_len, 3)
        for stage, gpu, rtf in (("resample", False, 0.01), ("vad", False, 0.02), ("diarization", True, 0.06),
                                ("lid", True, 0.01), ("whisper_large", True, 0.12),
                                ("indicconformer", True, 0.04), ("flags", False, 0.005)):
            timings.append({"file": f"{rec}.wav", "stage": stage, "gpu": gpu, "audio_s": round(rec_len, 2),
                            "wall_s": round(rec_len * rtf * float(rng.uniform(0.8, 1.25)), 3),
                            "bytes_out": int(rec_len * 16000 * 2) if stage == "resample" else 2048})
    _write_jsonl(out / "manifest.jsonl", manifest)
    _write_jsonl(out / "_synthetic_truth.jsonl", truth)
    _write_jsonl(out / "timings.jsonl", timings)
    return {"recordings": len(recs), "segments": len(manifest), "out": str(out)}


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def simulate_annotations(key_path, truth_path, out_path, seed: int = 3) -> int:
    """Fill a gold sheet from the hidden synthetic truth (DEMO ONLY)."""
    rng = np.random.default_rng(seed)
    key = pd.read_csv(key_path, dtype={"segment_id": str, "recording_id": str})
    truth = [json.loads(l) for l in Path(truth_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    seg = {t["segment_id"]: t for t in truth if "segment_id" in t}
    rec = {t["recording_id"]: t for t in truth if "missed_speech" in t}
    rows = []
    for r in key.itertuples():
        base = {"clip_id": r.clip_id, "annotator": f"synth_annotator_{rng.integers(1, 3)}", "blind": "yes",
                "split": r.split, "duration": round(r.duration, 3), "notes": "synthetic"}
        if r.kind == "segment":
            t = seg[r.segment_id]
            base.update({"language": t["language"], "transcript_human": t["transcript"],
                         "overlap": "yes" if t["overlap"] else "no",
                         "review_seconds": round(r.duration * float(rng.uniform(2.5, 4.0)) + float(rng.uniform(5, 20)), 1)})
        else:
            a, b = r.start, r.end
            sp = sum(max(0.0, min(b, s["end"]) - max(a, s["start"]))
                     for s in seg.values() if s["recording_id"] == r.recording_id and s["has_speech"])
            sp += sum(max(0.0, min(b, e) - max(a, s)) for s, e in rec[r.recording_id]["missed_speech"])
            lang = next((s["language"] for s in seg.values() if s["recording_id"] == r.recording_id), "und")
            base.update({"language": lang if sp > 0.5 else "und",
                         "transcript_human": "<unintelligible>" if sp > 0.5 else "<no_speech>",
                         "speech_present": "yes" if sp > 0.5 else "no", "speech_seconds": round(sp, 1)})
        rows.append(base)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return len(df)
