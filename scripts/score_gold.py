r"""Score pipeline runs against blind transcripts of raw-audio windows.

  python scripts\score_gold.py --gold gold --run baseline=data\base long=data\long --split tune

Words are placed on the recording clock and cut to each gold window, so runs with different segments are
comparable. `name:second` scores the second transcript of a run. Reads --split test only when asked.
If gold/english_spellings.csv (english,native) exists, an English word written in native script is not an error.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gnani.scoring import align, bootstrap, errors, is_latin, normalise  # noqa: E402

BUCKETS = ((1, '<1s'), (3, '1-3s'), (float('inf'), '>3s'))


def load_run(folder, field):
    """{source file: [(time, word, segment duration)]} in recording order."""
    out = defaultdict(list)
    for p in Path(folder).glob('*/manifest.jsonl'):
        for line in p.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            for w in r.get(field) or []:
                middle = (r['start_sample'] + (w['start'] + w['end']) / 2) / r['sample_rate_hz']
                out[Path(r['source_path'].replace('\\', '/')).name].append((middle, w['text'], r['duration_s']))
    return {k: sorted(v, key=lambda x: x[0]) for k, v in out.items()}


def load_spellings(gold):
    """{english word: [accepted native spellings]}"""
    path, out = Path(gold) / 'english_spellings.csv', defaultdict(list)
    if path.exists():
        with open(path, encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                if (r['native'] or '').strip():
                    out[normalise(r['english'])].append(normalise(r['native']).replace(' ', ''))
    return out


def accept_spellings(ref_words, hyp, spellings):
    """Use the native spelling of an English word wherever that brings the reference closer to the output."""
    words = list(ref_words)
    best = errors(''.join(words), hyp)[0]
    for i, w in enumerate(ref_words):
        for native in spellings.get(w, ()):
            trial = words[:i] + [native] + words[i + 1:]
            edits = errors(''.join(trial), hyp)[0]
            if edits < best:
                words, best = trial, edits
    return words


def score_clip(reference, words, spellings=None):
    """Edits for characters and words, plus character edits by the duration of the segment that produced them."""
    ref_words = normalise(reference.replace('[?]', ' ')).split()
    pairs = [(t, d) for _, text, d in words for t in normalise(text).split()]
    hyp = ''.join(t for t, _ in pairs)
    english = [is_latin(w) for w in ref_words]
    ref_words = accept_spellings(ref_words, hyp, spellings or {})
    ref = ''.join(ref_words)
    seconds = [d for t, d in pairs for _ in t]
    ops = align(ref, hyp)
    buckets, last = defaultdict(lambda: [0, 0]), None
    for op, i, j in ops:
        last = seconds[j] if j is not None else last
        name = 'no output' if last is None else next(b for limit, b in BUCKETS if last < limit)
        buckets[name][0] += op != '='
        buckets[name][1] += i is not None
    word_ops = align(ref_words, [t for t, _ in pairs])
    latin = [op != '=' for op, i, _ in word_ops if i is not None and english[i]]
    return {'edits': sum(o != '=' for o, _, _ in ops), 'chars': len(ref),
            'word_edits': sum(o != '=' for o, _, _ in word_ops), 'words': len(ref_words),
            'latin_wrong': sum(latin), 'latin': len(latin), 'buckets': buckets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gold', required=True)
    ap.add_argument('--run', nargs='+', required=True, help='name=folder or name:second=folder')
    ap.add_argument('--split', choices=('tune', 'test'), default='tune')
    ap.add_argument('--out', help='write per-clip numbers here as CSV')
    a = ap.parse_args()
    gold = Path(a.gold)
    with open(gold / 'KEY_do_not_open_while_transcribing.csv', encoding='utf-8') as fh:
        key = [r for r in csv.DictReader(fh) if r['split'] == a.split]
    texts = {r['clip']: (gold / 'transcribe' / f"{r['clip']}.txt").read_text(encoding='utf-8-sig').strip() for r in key}
    empty = [c for c, t in texts.items() if not t]
    if empty:
        print(f'skipping {len(empty)} of {len(key)} clips with no transcript yet: {" ".join(empty)}')
    detail, spellings = [], load_spellings(gold)
    for spec in a.run:
        name, folder = spec.split('=', 1)
        words = load_run(folder, 'second_words' if name.endswith(':second') else 'words')
        rows, buckets = [], defaultdict(lambda: [0, 0])
        for r in key:
            if r['clip'] in empty:
                continue
            inside = [w for w in words.get(r['source'], []) if float(r['start_s']) <= w[0] < float(r['end_s'])]
            s = score_clip(texts[r['clip']], inside, spellings)
            for b, (e, n) in s.pop('buckets').items():
                buckets[b][0] += e
                buckets[b][1] += n
            rows.append({'run': name, 'clip': r['clip'], 'source': r['source'], **s})
        detail += rows
        total = {k: sum(r[k] for r in rows) for k in ('edits', 'chars', 'word_edits', 'words', 'latin_wrong', 'latin')}
        if not total['chars']:
            print(f'{name}: nothing to score')
            continue
        ci = bootstrap([(r['source'], r['edits'], r['chars']) for r in rows])
        print(f"{name:18s} CER {total['edits'] / total['chars']:.3f}"
              + (f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else ' [no interval: one recording]')
              + f"  WER {total['word_edits'] / total['words']:.3f}  English words wrong {total['latin_wrong']}/{total['latin']}"
              + f"  ({len(rows)} clips, {len({r['source'] for r in rows})} recordings)")
        print('   by segment length: ' + '  '.join(f'{b} {e / n:.3f} (n={n})' for b, (e, n) in sorted(buckets.items()) if n))
    if a.out and detail:
        with open(a.out, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, detail[0])
            w.writeheader()
            w.writerows(detail)


if __name__ == '__main__':
    main()
