r"""Compare runs of the same recording without references. Shows behaviour, not accuracy.

  python scripts\compare_runs.py --recording e9d5672bbe82692e --script 0B80-0BFF original=data\v1 new=data\v2
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gnani.scoring import normalise  # noqa: E402

RATE = 16000


def loops(text):
    w = text.split()
    return max(Counter(zip(w, w[1:], w[2:])).values(), default=0) >= 4


def distance(a, b):
    a, b = normalise(a), normalise(b)
    n = max(len(a), len(b))
    return edits(a, b) / n if n else 0.0


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='name=folder')
    ap.add_argument('--recording', required=True)
    ap.add_argument('--script', required=True, help='Unicode range of the expected script, e.g. 0B80-0BFF')
    a = ap.parse_args()
    lo, hi = (int(x, 16) for x in a.script.split('-'))
    for spec in a.runs:
        name, folder = spec.split('=', 1)
        path = Path(folder) / a.recording / 'manifest.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        texts = [r['transcript_hypothesis'] or '' for r in rows]
        native = [sum(lo <= ord(c) <= hi for c in t) for t in texts]
        latin = [sum(c.isascii() and c.isalpha() for c in t) for t in texts]
        frames = set()
        for r in rows:
            frames.update(range(r['start_sample'] * 100 // RATE, r['end_sample'] * 100 // RATE))
        print(f'\n{name}: {len(rows)} clips, {len(frames) / 100:.0f} s covered')
        print('  language labels', dict(Counter(r['language'] for r in rows).most_common(4)))
        print('  decoded as     ', dict(Counter(r.get('asr_language', r['language']) for r in rows).most_common(4)))
        print(f'  Latin letters {sum(latin)}, of which {sum(x for x, n in zip(latin, native) if n <= 5)} in clips without native script')
        print(f'  loops {sum(map(loops, texts))}, empty {sum(not t.strip() for t in texts)}')
        pairs = [(r['end_sample'] - r['start_sample'], distance(r['transcript_hypothesis'] or '', r['second_transcript'] or ''))
                 for r in rows if r.get('second_transcript') is not None]
        for label, low, high in (('<1 s', 0, 1), ('1-3 s', 1, 3), ('>3 s', 3, 1e9)):
            d = [x for n, x in pairs if low * RATE <= n < high * RATE]
            if d:
                print(f'  model agreement {label}: n={len(d)}, median difference {median(d):.0%}, within 10%: {sum(x <= .1 for x in d)}')


if __name__ == '__main__':
    main()
