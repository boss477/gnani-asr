r"""Second opinion: transcribe exported clips with IndicConformer and compare with Whisper.

  python scripts\second_opinion.py --dataset sample_output\conversation_reviewed_dataset

Updates dataset.jsonl in place: adds `second_transcript`, sets `grapheme_disagreement`, and replaces
VERIFIER_MISSING with TEXT_CONFLICT when the texts differ. It never accepts a segment.
Needs: pip install onnxruntime-gpu==1.20.2 huggingface-hub, and accepted access to the gated model.

The model must be told the language. Short clips have unreliable labels, so each clip uses the main
language of its recording. The model's published ONNX files are run directly (CTC, greedy), so no
remote Python code is executed.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gnani.validation import edit_distance, normalized  # noqa: E402

REPO = 'ai4bharat/indic-conformer-600m-multilingual'
REVISION = '2a77d305038dfc502fd9464e7d028b90381976cb'
BLANK = 256


class IndicConformer:
    def __init__(self, device='cuda'):
        import torch  # first: its CUDA libraries are the ones onnxruntime uses
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        assets = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=['assets/*', 'config.json'],
                                        ignore_patterns=['assets/joint_*', 'assets/rnnt*'])) / 'assets'
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()
        self.pre = torch.jit.load(str(assets / 'preprocessor.ts'), map_location='cpu')
        self.encoder = ort.InferenceSession(str(assets / 'encoder.onnx'), providers=providers)
        self.ctc = ort.InferenceSession(str(assets / 'ctc_decoder.onnx'), providers=providers)
        self.vocab = json.loads((assets / 'vocab.json').read_text(encoding='utf-8'))
        self.masks = json.loads((assets / 'language_masks.json').read_text(encoding='utf-8'))
        self.provider = self.encoder.get_providers()[0]

    def path(self, audio, language):
        """Best token per encoder frame, and its probability."""
        import torch
        wav = torch.from_numpy(audio).unsqueeze(0)
        with torch.no_grad():
            signal, length = self.pre(input_signal=wav, length=torch.tensor([wav.shape[-1]]))
        encoded, _ = self.encoder.run(['outputs', 'encoded_lengths'],
                                      {'audio_signal': signal.numpy(), 'length': length.numpy()})
        logits = self.ctc.run(['logprobs'], {'encoder_output': encoded})[0][0][:, self.masks[language]]
        p = np.exp(logits - logits.max(-1, keepdims=True))
        return logits.argmax(-1).tolist(), (1 / p.sum(-1)).tolist()

    def transcribe(self, audio, language):
        return ctc_text(self.path(audio, language)[0], self.vocab[language])

    def words(self, audio, language):
        path, probability = self.path(audio, language)
        return ctc_words(path, self.vocab[language], len(audio), probability)


def ctc_text(path, vocab, blank=BLANK):
    """Greedy CTC: merge repeats, then drop blanks."""
    kept = [t for i, t in enumerate(path) if t != blank and (i == 0 or t != path[i - 1])]
    return ''.join(vocab[t] for t in kept).replace('\u2581', ' ').strip()


def ctc_words(path, vocab, samples, probability=None, blank=BLANK):
    """Words with sample times taken from the frames where their tokens fire."""
    words, step = [], samples / max(1, len(path))
    for i, t in enumerate(path):
        if t == blank or (i and t == path[i - 1]):
            continue
        token = vocab[t]
        if token.startswith('\u2581') or not words:
            words.append({'text': '', 'start': round(i * step), 'end': 0, 'probability': 1.0})
        words[-1]['text'] += token.replace('\u2581', '')
        words[-1]['end'] = round((i + 1) * step)
        if probability:
            words[-1]['probability'] = min(words[-1]['probability'], probability[i])
    return [w for w in words if w['text']]


def disagreement(a, b):
    """Character edits divided by the longer text: 0 is identical, 1 is nothing in common."""
    a, b = normalized(a), normalized(b)
    return edit_distance(a, b) / max(len(a), len(b)) if a or b else 0.0


def main_language(rows):
    """Most spoken time among this recording's labelled segments."""
    seconds = Counter()
    for r in rows:
        if r['language'] != 'und':
            seconds[r['language']] += r['duration_s']
    return seconds.most_common(1)[0][0] if seconds else None


def apply_opinion(row, text, language):
    row = dict(row)
    score = disagreement(row['transcript_hypothesis'], text)
    row['second_transcript'] = text
    row['second_language'] = language
    row['features'] = {**row['features'], 'grapheme_disagreement': score}
    flags = set(row['flags']) - {'VERIFIER_MISSING', 'TEXT_CONFLICT'}
    row['flags'] = sorted(flags | ({'TEXT_CONFLICT'} if score > 0 else set()))
    row['model_versions'] = {**row['model_versions'], 'second_opinion': f'{REPO}@{REVISION[:8]} ctc'}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    import soundfile as sf
    root = Path(a.dataset)
    path = root / 'dataset.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    languages = {rid: main_language([r for r in rows if r['recording_id'] == rid])
                 for rid in {r['recording_id'] for r in rows}}
    model = IndicConformer(a.device)
    out, started = [], time.monotonic()
    for r in rows:
        language = languages[r['recording_id']]
        if language not in model.masks:
            out.append(r)  # unsupported language keeps VERIFIER_MISSING
            continue
        audio, rate = sf.read(str(root / r['audio_path']), dtype='float32')
        assert rate == 16000, r['audio_path']
        out.append(apply_opinion(r, model.transcribe(audio, language), language))
    seconds = time.monotonic() - started
    temporary = path.with_suffix('.partial')
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf-8')
    temporary.replace(path)
    print(f'{len(out)} clips, {sum(r["duration_s"] for r in out):.0f} s audio in {seconds:.1f} s on {model.provider}')


if __name__ == '__main__':
    main()
