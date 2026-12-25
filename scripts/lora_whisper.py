r"""Fine-tune Whisper with LoRA on public FLEURS Tamil. Scores FLEURS test once before and once after training.

  python scripts\lora_whisper.py --model D:\gnani-lora\models\whisper-small --data D:\gnani-lora\data\fleurs\data\ta_in --out D:\gnani-lora\runs\small

The epoch is chosen on dev. Every epoch is saved; run the same command again to resume. No Gnani audio is used.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ['USE_HUB_KERNELS'] = 'NO'  # optional GPU add-ons that need a download; training fails offline without this

import soundfile as sf  # noqa: E402
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gnani.scoring import errors, normalise  # noqa: E402

MAX_LABEL = 448  # Whisper's decoder limit


def read_split(data, split, limit):
    with open(data / f'{split}.tsv', encoding='utf-8') as fh:
        rows = [(data / 'wav' / split / r[1], r[3]) for r in csv.reader(fh, delimiter='\t', quoting=csv.QUOTE_NONE)]
    return rows[:limit] if limit else rows


def features(processor, rows):
    audio = []
    for path, _ in rows:
        y, rate = sf.read(path, dtype='float32')
        if rate != 16000:
            raise ValueError(f'{path}: {rate} Hz')
        audio.append(y)
    return processor(audio, sampling_rate=16000, return_tensors='pt').input_features


def autocast(device):
    return torch.autocast(device, dtype=torch.float16, enabled=device == 'cuda')


@torch.no_grad()
def score(model, processor, rows, batch, device):
    model.eval()
    chars, words, hypotheses = [0, 0], [0, 0], []
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        with autocast(device):
            ids = model.generate(input_features=features(processor, part).to(device), language='ta', task='transcribe',
                                 max_new_tokens=440, max_length=None)
        for (path, ref), hyp in zip(part, processor.batch_decode(ids, skip_special_tokens=True)):
            r, h = normalise(ref).split(), normalise(hyp).split()
            for total, (e, n) in ((chars, errors(''.join(r), ''.join(h))), (words, errors(r, h))):
                total[0] += e
                total[1] += n
            hypotheses.append({'file': path.name, 'ref': ref, 'hyp': hyp})
    return {'cer': chars[0] / chars[1], 'wer': words[0] / words[1], 'clips': len(rows)}, hypotheses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='clips per split, for a quick check')
    ap.add_argument('--score-only', action='store_true', help='score the model as it is on FLEURS test, no training')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(13)
    torch.manual_seed(13)
    processor = WhisperProcessor.from_pretrained(a.model, language='tamil', task='transcribe')
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device)
    start = model.config.decoder_start_token_id
    splits = {s: read_split(a.data, s, a.limit) for s in ('train', 'dev', 'test')}
    train = []
    for row in splits['train']:
        ids = processor.tokenizer(row[1]).input_ids
        ids = ids[1:] if ids[0] == start else ids  # the model adds the start token itself
        if len(ids) <= MAX_LABEL:
            train.append((row, ids))

    log_path, state_path = a.out / 'results.json', a.out / 'last.pt'
    settings = {k: str(v) for k, v in vars(a).items()}
    log = json.loads(log_path.read_text()) if log_path.exists() else {'settings': settings, 'epochs': []}
    if {k: v for k, v in log['settings'].items() if k != 'epochs'} != {k: v for k, v in settings.items() if k != 'epochs'}:
        sys.exit(f'{a.out} holds a run with other settings; use a new --out')

    def save():
        log_path.write_text(json.dumps(log, indent=1))
        print(json.dumps(log['epochs'][-1] if log['epochs'] else {k: log[k] for k in log if k != 'settings'}), flush=True)

    def test(name):
        log[name], hyps = score(model, processor, splits['test'], a.batch, a.device)
        (a.out / f'{name}.jsonl').write_text(''.join(json.dumps(h, ensure_ascii=False) + '\n' for h in hyps), encoding='utf-8')
        print(name, log[name], flush=True)

    log.update(train_clips=len(train), train_clips_too_long=len(splits['train']) - len(train))
    if 'test_before' not in log:
        test('test_before')
        if a.score_only:
            save()
            return
        log['dev_before'], _ = score(model, processor, splits['dev'], a.batch, a.device)
        save()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=.05, target_modules=['q_proj', 'v_proj']))
    weights = [p for p in model.parameters() if p.requires_grad]
    log['trainable'], log['parameters'] = sum(p.numel() for p in weights), sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(weights, lr=a.lr)
    scaler = torch.amp.GradScaler(a.device, enabled=a.device == 'cuda')
    done = 0
    if state_path.exists():
        state = torch.load(state_path, weights_only=True)
        set_peft_model_state_dict(model, state['lora'])
        opt.load_state_dict(state['opt'])
        scaler.load_state_dict(state['scaler'])
        done = state['epoch']

    steps = -(-len(train) // a.batch)
    for epoch in range(done, a.epochs):
        model.train()
        order = random.Random(13 + epoch).sample(train, len(train))
        t0, total = time.time(), 0.0
        for n in range(steps):
            part = order[n * a.batch:(n + 1) * a.batch]
            longest = max(len(ids) for _, ids in part)
            labels = torch.tensor([ids + [-100] * (longest - len(ids)) for _, ids in part])
            at = epoch * steps + n
            for g in opt.param_groups:  # warm up over 50 steps, then fall linearly to zero
                g['lr'] = a.lr * min(1, (at + 1) / 50) * (1 - at / (a.epochs * steps))
            with autocast(a.device):
                loss = model(input_features=features(processor, [r for r, _ in part]).to(a.device), labels=labels.to(a.device)).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            total += loss.item()
            if n % 25 == 0:
                print(f'epoch {epoch + 1} step {n}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
        dev, _ = score(model, processor, splits['dev'], a.batch, a.device)
        torch.save(get_peft_model_state_dict(model), a.out / f'epoch{epoch + 1}.pt')
        torch.save({'lora': get_peft_model_state_dict(model), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch + 1}, state_path)
        log['epochs'] = log['epochs'][:epoch] + [{'epoch': epoch + 1, 'loss': total / steps, 'dev': dev, 'seconds': time.time() - t0}]
        save()

    if 'test_after' not in log:
        best = min(log['epochs'], key=lambda e: e['dev']['cer'])['epoch']
        set_peft_model_state_dict(model, torch.load(a.out / f'epoch{best}.pt', weights_only=True))
        log['best_epoch'] = best
        test('test_after')
        save()


if __name__ == '__main__':
    main()
