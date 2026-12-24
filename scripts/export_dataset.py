r"""Join machine manifests with human reviews and write the dataset files.

  python scripts\export_dataset.py --runs data\test_hi_ta_large-v3 --out data\dataset

dataset.jsonl  every segment, with its latest human review if there is one
train.jsonl    only reviewed segments with a transcript, one known speaker and no open issue
"""
import argparse
import json
import shutil
from pathlib import Path


def merge(row, review):
    """Latest review wins; the machine hypothesis is always kept beside it."""
    row = dict(row)
    row['validated_transcript'] = review.get('validated_transcript') if review else None
    row['validation_source'] = 'human' if row['validated_transcript'] else 'pending'
    row['open_issues'] = review['open_issues'] if review else ['NOT_REVIEWED']
    if row['speaker_id']:
        row['open_issues'] = [i for i in row['open_issues'] if i != 'SPEAKER_UNCERTAIN']
    ready = bool(row['validated_transcript']) and not row['open_issues'] and bool(row['speaker_id'])
    if row['quality'] != 'REJECT':
        row['quality'] = 'ACCEPT' if ready else 'HUMAN_REVIEW'
    row['human_review'] = row['quality'] == 'HUMAN_REVIEW'
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--reviews', default='data/reviews.jsonl')
    ap.add_argument('--out', default='data/dataset')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reviews = {}
    if Path(a.reviews).exists():
        for line in open(a.reviews, encoding='utf-8'):
            r = json.loads(line)
            reviews[r['audio_sha256']] = r  # the exact audio that was heard, whatever run made it
    rows = []
    for manifest in sorted(m for run in a.runs for m in Path(run).glob('*/manifest.jsonl')):
        for line in open(manifest, encoding='utf-8'):
            row = json.loads(line)
            if 'audio_path' not in row:
                continue
            row = merge(row, reviews.get(row['audio_sha256']))
            rel = Path('audio') / row['recording_id'] / (row['speaker_id'] or '_unknown') / Path(row['audio_path']).name
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(manifest.parent / row['audio_path'], out / rel)
            rows.append({**row, 'audio_path': rel.as_posix()})
    for name, keep in (('dataset.jsonl', rows), ('train.jsonl', [r for r in rows if r['quality'] == 'ACCEPT'])):
        (out / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in keep), encoding='utf-8')
        print(name, len(keep), 'rows')


if __name__ == '__main__':
    main()
