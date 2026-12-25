r"""Which simple rule could accept clips? Thresholds are chosen on tune; test is read only when asked.

  python scripts\accept_rules.py --gold gold --tune data\v2_tune --third-tune data\v2_tune_large
  add --test data\v2_test --third-test data\v2_test_large for the single final run

A clip is bad when more than 10% of its characters are wrong. Only clips lying fully inside a gold window count.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnani.scoring import align, errors, normalise  # noqa: E402
from score_gold import accept_spellings, load_spellings  # noqa: E402

BAD_CER, AGREE, TARGET, Z = 0.10, 0.10, 0.05, 1.96
SERIOUS = {'REPETITION_LOOP', 'EMPTY_TRANSCRIPT', 'SCRIPT_MISMATCH', 'LOW_SUPPORT', 'SPEAKER_UNCERTAIN'}


def segment_errors(reference, words, spellings):
    """{segment: (edits, reference characters)}. words: [(time, text, segment)] in time order."""
    pairs = [(t, seg) for _, text, seg in words for t in normalise(text).split()]
    hyp = ''.join(t for t, _ in pairs)
    owner = [seg for t, seg in pairs for _ in t]
    ref = ''.join(accept_spellings(normalise(reference.replace('[?]', ' ')).split(), hyp, spellings))
    out, last = defaultdict(lambda: [0, 0]), owner[0] if owner else None
    for op, i, j in align(ref, hyp):
        last = owner[j] if j is not None else last
        out[last][0] += op != '='
        out[last][1] += i is not None
    return {k: tuple(v) for k, v in out.items() if k is not None}


def difference(a, b):
    a, b = (normalise(x or '').replace(' ', '') for x in (a, b))
    return errors(a, b)[0] / max(len(a), len(b)) if a and b else 1.0


def wilson(k, n):
    p, d = k / n, 1 + Z * Z / n
    mid, half = (p + Z * Z / (2 * n)) / d, Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return max(0, mid - half), min(1, mid + half)


def load(gold, split, run, third):
    with open(gold / 'KEY_do_not_open_while_transcribing.csv', encoding='utf-8') as fh:
        key = [r for r in csv.DictReader(fh) if r['split'] == split]
    rows = defaultdict(list)
    for p in Path(run).glob('*/manifest.jsonl'):
        here = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]
        if third:
            other = {(r['start_sample'], r['end_sample'], r['stream_id']): r['transcript_hypothesis'] for r in map(
                json.loads, (Path(third) / p.parent.name / 'manifest.jsonl').read_text(encoding='utf-8').splitlines())}
            for r in here:
                r['third'] = other[r['start_sample'], r['end_sample'], r['stream_id']]
        for r in here:
            rows[Path(r['source_path'].replace('\\', '/')).name].append(r)
    clips, spellings = [], load_spellings(gold)
    for g in key:
        text = (gold / 'transcribe' / f"{g['clip']}.txt").read_text(encoding='utf-8-sig').strip()
        if not text:
            continue
        a, b, words = float(g['start_s']), float(g['end_s']), []
        for n, r in enumerate(rows[g['source']]):
            for w in r['words'] or []:
                t = (r['start_sample'] + (w['start'] + w['end']) / 2) / r['sample_rate_hz']
                if a <= t < b:
                    words.append((t, w['text'], n))
        got = segment_errors(text, sorted(words), spellings)
        for n, (e, chars) in got.items():
            r = rows[g['source']][n]
            if r['start_s'] < a - .05 or r['end_s'] > b + .05:
                continue
            main, second = r['transcript_hypothesis'], r.get('second_transcript')
            clips.append({'bad': e / chars > BAD_CER if chars else True, 'seconds': r['duration_s'],
                          'confidence': r['confidence']['avg_logprob'], 'clean': not SERIOUS & set(r['flags']),
                          'models': difference(main, second) <= AGREE,
                          'whispers': difference(second, r['third']) <= AGREE if third else None})
    return clips


def pick_threshold(clips):
    """Lowest confidence that keeps the bad rate on tune at the target, or None."""
    for t in sorted({c['confidence'] for c in clips}):
        kept = [c for c in clips if c['confidence'] >= t]
        if sum(c['bad'] for c in kept) / len(kept) <= TARGET:
            return t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gold', required=True, type=Path)
    ap.add_argument('--tune', required=True)
    ap.add_argument('--third-tune')
    ap.add_argument('--test')
    ap.add_argument('--third-test')
    a = ap.parse_args()
    tune = load(a.gold, 'tune', a.tune, a.third_tune)
    if not tune:
        sys.exit('no tune transcripts yet')
    t = pick_threshold(tune)
    rules = {f'confidence only (>= {t:.2f})' if t is not None else 'confidence only (no threshold works)':
             lambda c: t is not None and c['confidence'] >= t,
             'two Whispers agree': lambda c: c['whispers'],
             'Whisper and IndicConformer agree': lambda c: c['models'],
             'agree and no serious flag': lambda c: c['models'] and c['clean']}
    for name, clips in (('tune', tune), ('test', load(a.gold, 'test', a.test, a.third_test) if a.test else [])):
        if not clips:
            continue
        print(f"\n{name}: {len(clips)} clips, {sum(c['bad'] for c in clips)} bad")
        for rule, keep in rules.items():
            if rule == 'two Whispers agree' and clips[0]['whispers'] is None:
                continue
            kept = [c for c in clips if keep(c)]
            share = sum(c['seconds'] for c in kept) / sum(c['seconds'] for c in clips)
            line = f'  {rule:38s} kept {len(kept):3d} ({share:.0%} of audio)'
            if kept:
                k = sum(c['bad'] for c in kept)
                lo, hi = wilson(k, len(kept))
                line += f'  bad {k}/{len(kept)} = {k / len(kept):.0%} [{lo:.0%}, {hi:.0%}]'
            print(line)


if __name__ == '__main__':
    main()
