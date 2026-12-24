r"""Long-window pipeline: decode 20-28 s windows with one recording-level language, then attribute words to speakers.

Differences from local_pilot.py, each aimed at a measured pilot failure:
  - stereo call legs are decoded separately instead of being mixed
  - language is pooled over the recording instead of guessed per short clip
  - Whisper and IndicConformer hear 20-28 s of context, cut at real silences
  - every row carries both transcripts; nothing is ever accepted automatically

  python scripts\long_decode.py --audio data\raw\audio_022.wav --out data\long --diarize
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gnani.checkpoint import sha256_file  # noqa: E402
from gnani.core import stable_id  # noqa: E402
from gnani.longform import (pack_windows, pool_language, speaker_of, split_streams,  # noqa: E402
                            turns_from_words, words_between)
from local_pilot import SR, Models, whisper_flags  # noqa: E402
from second_opinion import IndicConformer, disagreement  # noqa: E402

PAD = int(0.15 * SR)
TURN_GAP = int(1.0 * SR)
NEAR = int(0.5 * SR)


def load_streams(path, max_seconds):
    import soundfile as sf
    from scipy.signal import resample_poly
    rate = sf.info(str(path)).samplerate
    y, _ = sf.read(str(path), frames=int(max_seconds * rate) if max_seconds else -1, dtype='float32', always_2d=True)
    g = math.gcd(rate, SR)
    return [(name, x if rate == SR else resample_poly(x, SR // g, rate // g).astype(np.float32))
            for name, x in split_streams(y)]


def lid_probs(models, clip):
    import torch
    models.lid(clip)  # loads the model
    with torch.no_grad():
        logp = models._lid.classify_batch(torch.from_numpy(clip).unsqueeze(0))[0].reshape(-1)
    labels = models._lid.hparams.label_encoder.decode_ndim(list(range(len(logp))))
    return {l.split(':')[0].strip(): float(p) for l, p in zip(labels, torch.softmax(logp, 0))}


def shift(words, offset):
    return [{**w, 'start': w['start'] + offset, 'end': w['end'] + offset} for w in words]


def decode(path, models, indic, a):
    clock, timing = time.monotonic, {}

    def timed(stage, fn):
        t = clock()
        out = fn()
        timing[stage] = timing.get(stage, 0) + clock() - t
        return out

    recording = stable_id(path.name, sha256_file(path))[:16]
    streams = timed('load', lambda: load_streams(path, a.max_seconds))
    speech = {name: timed('vad', lambda: models.vad(y)) for name, y in streams}
    windows = [(name, y, s, e) for name, y in streams for s, e in pack_windows(speech[name])]
    probs = [((e - s) / SR, timed('lid', lambda: lid_probs(models, y[s:e])))
             for _, y, s, e in windows if e - s >= SR]
    language, share = (a.language, None) if a.language else pool_language(probs)
    tracks = {}
    for name, y in streams:
        found = timed('diarize', lambda: models.diarize(y)) if len(streams) == 1 and a.diarize else None
        speaker = name.upper() if len(streams) > 1 else 'SPEAKER_00'
        tracks[name] = found or [(s, e, speaker) for s, e in speech[name]]
    rows = []
    for name, y, s, e in windows:
        lo, hi = max(0, s - PAD), min(len(y), e + PAD)
        clip = y[lo:hi]
        asr = timed('whisper', lambda: models.asr(clip, language if language != 'und' else None))
        words = [{**w, 'speaker': speaker_of(w['start'], w['end'], tracks[name], NEAR)} for w in shift(asr['words'], lo)]
        second = shift(timed('indicconformer', lambda: indic.words(clip, language)), lo) if language in indic.masks else None
        flags = whisper_flags(asr, language)
        turns = turns_from_words(words, TURN_GAP)
        edges = [(t[-1]['end'] + n[0]['start']) // 2 for t, n in zip(turns, turns[1:])]
        for turn, start, end in zip(turns, [lo] + edges, edges + [hi]):
            if end <= start:
                end = start + 1
            text = ''.join(w['text'] for w in turn).strip()
            other = words_between(second, start, end) if second is not None else None
            other_text = ' '.join(w['text'] for w in other) if other is not None else None
            speaker = turn[0]['speaker']
            rows.append({
                'segment_id': stable_id(recording, name, start, end), 'recording_id': recording, 'stream_id': name,
                'start_sample': start, 'end_sample': end, 'start_s': start / SR, 'end_s': end / SR,
                'duration_s': (end - start) / SR, 'sample_rate_hz': SR, 'speaker_id': speaker,
                'language': language, 'language_share': share, 'transcript_hypothesis': text,
                'words': shift(turn, -start), 'second_transcript': other_text,
                'second_words': shift(other, -start) if other is not None else None,
                'grapheme_disagreement': disagreement(text, other_text) if other_text is not None else None,
                'confidence': {'avg_logprob': float(np.mean([math.log(max(w['probability'], 1e-6)) for w in turn])),
                               'window_avg_logprob': asr['avg_logprob'], 'no_speech_prob': asr['no_speech_prob']},
                'flags': sorted(set(flags + ([] if speaker else ['SPEAKER_UNCERTAIN']))),
                'quality': 'HUMAN_REVIEW', 'human_review': True, 'validated_transcript': None,
                'source_path': str(path), 'model_versions': dict(models.versions), 'schema_version': '2.0-long'})
    seconds = sum(len(y) for _, y in streams) / SR / len(streams)
    info = {'file': path.name, 'recording_id': recording, 'streams': len(streams), 'audio_s': seconds,
            'windows': len(windows), 'rows': len(rows), 'language': language, 'language_share': share,
            'seconds': {k: round(v, 2) for k, v in timing.items()}}
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audio', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-seconds', type=float, default=0)
    ap.add_argument('--whisper-model', default='turbo')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--language', help='force this language (oracle test); default pools it over the recording')
    ap.add_argument('--diarize', action='store_true')
    a = ap.parse_args()
    models, indic = Models(a.whisper_model, a.device, a.diarize), IndicConformer(a.device)
    for p in map(Path, a.audio):
        rows, info = decode(p, models, indic, a)
        folder = Path(a.out) / info['recording_id']
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        (folder / 'info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
