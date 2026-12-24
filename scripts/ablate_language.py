r"""Oracle test: keep a run's segments, force the correct language, decode again.

The gap to the original run is the cost of wrong language labels; what remains is segmentation and the model.

  python scripts\ablate_language.py --run data\v1 --out data\v1_lang --language ta
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode import load_streams  # noqa: E402
from local_pilot import Models, whisper_flags  # noqa: E402
from second_opinion import IndicConformer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--language', required=True)
    ap.add_argument('--whisper-model', default='turbo')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    models, indic = Models(a.whisper_model, a.device, False), IndicConformer(a.device)
    for p in Path(a.run).glob('*/manifest.jsonl'):
        rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]
        if not rows:
            continue
        y = load_streams(Path(rows[0]['source_path']), 0)[0][1]
        for r in rows:
            clip = y[r['start_sample']:r['end_sample']]
            asr = models.asr(clip, a.language)
            r.update(language=a.language, asr_language=a.language, transcript_hypothesis=asr['text'], words=asr['words'],
                     second_words=indic.words(clip, a.language), flags=whisper_flags(asr, a.language))
            r['second_transcript'] = ' '.join(w['text'] for w in r['second_words'])
        folder = Path(a.out) / p.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        print(p.parent.name, len(rows), flush=True)


if __name__ == '__main__':
    main()
