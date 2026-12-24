r"""Local CPU pilot for 1-2 recordings (Windows-friendly).

Reuses the project's own rules: gnani.segmentation, gnani.validation, gnani.checkpoint.
Automatic ACCEPT stays disabled: every machine result is HUMAN_REVIEW or REJECT
until a calibrated, approved policy exists (see docs/VALIDATION_STRATEGY.md).

PowerShell (from the project root):
  $env:PYTHONPATH = "src"
  python scripts\local_pilot.py --audio data\raw\audio_040.wav --max-seconds 120
  # with diarization (needs a Hugging Face token with pyannote terms accepted):
  $env:HF_TOKEN = "<token>"; python scripts\local_pilot.py --audio data\raw\audio_040.wav --diarize
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, sys, time, traceback, unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gnani.core import decide, stable_id, intervals_union          # noqa: E402
from gnani.segmentation import segment_turns                         # noqa: E402
from gnani.validation import evidence                                # noqa: E402
from gnani.checkpoint import commit, complete, sha256_file           # noqa: E402

SR = 16000
PILOT_VERSION = 'local-pilot-0.4'
MERGE_GAP_MS = 500             # join speech across short pauses; uncalibrated, test on more files
MIN_LID_SECONDS = 1.0          # shorter clips -> language 'und'
MAX_COMPRESSION = 2.4          # Whisper's own hallucination heuristic
NO_SPEECH_PROB = 0.6
LOW_AVG_LOGPROB = -1.0
STOCK_PHRASES = ('thank you for watching', 'thanks for watching', 'subscribe',
                 'subtitles by', 'amara.org')
# Expected script per language (first word of the Unicode character name).
SCRIPTS = {'hi': 'DEVANAGARI', 'mr': 'DEVANAGARI', 'ne': 'DEVANAGARI', 'ta': 'TAMIL', 'te': 'TELUGU',
           'kn': 'KANNADA', 'ml': 'MALAYALAM', 'bn': 'BENGALI', 'as': 'BENGALI', 'gu': 'GUJARATI',
           'pa': 'GURMUKHI', 'ur': 'ARABIC', 'en': 'LATIN'}


# ---------------- audio ----------------
def load_audio(path: Path, max_seconds: float | None):
    import soundfile as sf
    from scipy.signal import resample_poly
    info = sf.info(str(path))
    frames = info.frames if not max_seconds else min(info.frames, int(max_seconds * info.samplerate))
    y, rate = sf.read(str(path), frames=frames, dtype='float32', always_2d=True)
    channels = y.shape[1]
    y = y.mean(axis=1)  # pilot downmix; stereo call legs need routing review (ARCHITECTURE.md step 2)
    if rate != SR:
        g = math.gcd(rate, SR)
        y = resample_poly(y, SR // g, rate // g).astype(np.float32)
    if not np.isfinite(y).all():
        raise ValueError('non-finite samples after decode')
    meta = {'source_rate_hz': rate, 'source_channels': channels, 'source_subtype': info.subtype,
            'source_frames_read': frames, 'source_duration_s': info.frames / rate,
            'canonical_frames': len(y), 'clip_fraction': float(np.mean(np.abs(y) >= 0.999)),
            'downmixed': channels > 1, 'bounded_seconds': max_seconds}
    return y, meta


# ---------------- models (lazy, each a plain callable) ----------------
class Models:
    def __init__(self, whisper_model: str, device: str, diarize: bool):
        self.device, self.whisper_name, self.diarize_enabled = device, whisper_model, diarize
        self.versions = {'pilot': PILOT_VERSION}
        self._vad = self._lid = self._asr = self._diar = None

    def vad(self, y):
        import torch
        from silero_vad import load_silero_vad, get_speech_timestamps
        if self._vad is None:
            self._vad = load_silero_vad()
            self.versions['vad'] = 'silero-vad ' + _ver('silero_vad')
        ts = get_speech_timestamps(torch.from_numpy(y), self._vad, sampling_rate=SR, return_seconds=False)
        return [(int(t['start']), int(t['end'])) for t in ts]

    def diarize(self, y):
        """Returns [(start, end, speaker)] or None when disabled."""
        if not self.diarize_enabled:
            return None
        import torch
        if self._diar is None:
            from pyannote.audio import Pipeline
            token = os.environ.get('HF_TOKEN')
            if not token:
                raise RuntimeError('HF_TOKEN not set')
            from pyannote.audio.core.task import Problem, Resolution, Specifications
            # PyTorch 2.6 loads weights only by default; allow just the types these checkpoints contain.
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion, Problem, Resolution, Specifications]):
                self._diar = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', use_auth_token=token)
            if self._diar is None:
                raise RuntimeError('pyannote model unavailable: accept its terms on Hugging Face and check HF_TOKEN')
            self._diar.to(torch.device(self.device))
            self.versions['diarization'] = 'pyannote/speaker-diarization-3.1 / pyannote.audio ' + _ver('pyannote.audio')
        out = self._diar({'waveform': torch.from_numpy(y).unsqueeze(0), 'sample_rate': SR})
        ann = getattr(out, 'speaker_diarization', out)
        return [(max(0, round(t.start * SR)), round(t.end * SR), spk)
                for t, _, spk in ann.itertracks(yield_label=True)]

    def lid(self, clip):
        if len(clip) < MIN_LID_SECONDS * SR:
            return {'language': 'und', 'score': None, 'reason': 'SHORT_LID'}
        import torch
        if self._lid is None:
            # Windows: make sure the HF cache exists and copy files instead of symlinking
            # (symlinks need admin / Developer Mode on Windows).
            cache = Path(os.environ.setdefault('HF_HOME', str(Path('models') / 'hf_cache')))
            (cache / 'hub').mkdir(parents=True, exist_ok=True)
            Path('models/lid_voxlingua107').mkdir(parents=True, exist_ok=True)
            from speechbrain.inference.classifiers import EncoderClassifier
            kwargs = {}
            try:
                from speechbrain.utils.fetching import LocalStrategy
                kwargs['local_strategy'] = LocalStrategy.COPY
            except ImportError:
                pass
            self._lid = EncoderClassifier.from_hparams(
                source='speechbrain/lang-id-voxlingua107-ecapa', savedir='models/lid_voxlingua107',
                run_opts={'device': self.device}, **kwargs)
            self.versions['lid'] = 'speechbrain/lang-id-voxlingua107-ecapa / speechbrain ' + _ver('speechbrain')
        with torch.no_grad():
            _, score, _, label = self._lid.classify_batch(torch.from_numpy(clip).unsqueeze(0))
        text = label[0] if isinstance(label, (list, tuple)) else str(label)
        return {'language': text.split(':')[0].strip(), 'score': float(score.reshape(-1)[0]), 'reason': None}

    def asr(self, clip, language=None):
        if self._asr is None:
            import whisper
            self._asr = whisper.load_model(self.whisper_name, device=self.device)
            self.versions['asr'] = f'openai-whisper {_ver("whisper")} {self.whisper_name}'
        r = self._asr.transcribe(clip, task='transcribe', language=language, temperature=0, beam_size=5,
                                 word_timestamps=True, condition_on_previous_text=False,
                                 fp16=(self.device == 'cuda'))
        segs = r.get('segments', [])
        words = [{'text': w['word'], 'start': round(float(w['start']) * SR),
                  'end': round(float(w['end']) * SR), 'probability': w.get('probability')}
                 for s in segs for w in s.get('words', [])]
        return {'text': r.get('text', '').strip(), 'language': r.get('language'), 'words': words,
                'avg_logprob': min((s['avg_logprob'] for s in segs), default=None),
                'no_speech_prob': max((s['no_speech_prob'] for s in segs), default=None),
                'compression_ratio': max((s['compression_ratio'] for s in segs), default=None)}


def _ver(mod):
    try:
        from importlib.metadata import version
        return version({'whisper': 'openai-whisper'}.get(mod, mod).replace('_', '-'))
    except Exception:
        return 'unknown'


def retry(fn, attempts=2, label=''):
    """Bounded retries; every failure is recorded by the caller, never hidden."""
    for i in range(attempts):
        try:
            return fn(), None
        except Exception as e:  # noqa: BLE001
            err = f'{type(e).__name__}: {e}'
            print(f'  [{label}] attempt {i + 1}/{attempts} failed: {err}')
            if i + 1 == attempts:
                return None, err
            time.sleep(1 + i)


# ---------------- extra transcript checks (no ground truth needed) ----------------
def dominant_script(text):
    names = Counter(unicodedata.name(ch, '?').split()[0] for ch in text if ch.isalpha())
    return names.most_common(1)[0][0] if names else None


def whisper_flags(asr, lid_lang):
    flags = []
    t = (asr['text'] or '').lower()
    if asr['compression_ratio'] is not None and asr['compression_ratio'] > MAX_COMPRESSION:
        flags.append('REPETITION_LOOP')
    if re.search(r'(\b\w+\b)(\s+\1\b){3,}', t):
        flags.append('REPETITION_LOOP')
    if any(p in t for p in STOCK_PHRASES):
        flags.append('POSSIBLE_HALLUCINATION')
    if (asr['no_speech_prob'] or 0) > NO_SPEECH_PROB and t:
        flags.append('POSSIBLE_HALLUCINATION')
    if asr['avg_logprob'] is not None and asr['avg_logprob'] < LOW_AVG_LOGPROB:
        flags.append('LOW_SUPPORT')
    if lid_lang not in ('und', None) and asr['language'] and asr['language'] != lid_lang:
        flags.append('LID_CONFLICT')
    expected = SCRIPTS.get(lid_lang if lid_lang not in ('und', None) else asr['language'])
    script = dominant_script(t)
    if expected and script and script != expected:
        flags.append('SCRIPT_MISMATCH')
    return flags


# ---------------- one recording ----------------
def run_recording(y, recording_id, models, time_budget_s):
    started = time.monotonic()
    failures = []
    speech, err = retry(lambda: models.vad(y), label='vad')
    if err:
        return [], [{'stage': 'vad', 'error': err}], {}
    tracks, err = retry(lambda: models.diarize(y), attempts=1, label='diarization')
    if err:
        failures.append({'stage': 'diarization', 'error': err, 'fallback': 'speaker unknown'})
    if tracks:
        turns = [{'start': a, 'end': b, 'speakers': [s]} for a, b, s in tracks]
        overlaps = _overlap_spans(tracks)
    else:  # fallback: one turn per speech island, speaker unknown -> SPEAKER_UNCERTAIN
        turns = [{'start': a, 'end': b, 'speakers': []} for a, b in join_pauses(speech)]
        overlaps = []
    clips = segment_turns(recording_id, 'ch0', turns, speech if tracks else join_pauses(speech), gap_ms=MERGE_GAP_MS)
    rows = []
    for c in clips:
        if time.monotonic() - started > time_budget_s:
            rows.append({**_base(c), 'quality': 'PENDING', 'flags': ['TIME_BUDGET'], 'human_review': False})
            continue
        audio = y[c['start']:c['end']]
        seg_speech = [(max(a, c['start']), min(b, c['end'])) for a, b in speech if min(b, c['end']) > max(a, c['start'])]
        overlap = any(min(b, c['end']) > max(a, c['start']) for a, b in overlaps)
        lid, err = retry(lambda: models.lid(audio), label='lid')
        if err:
            failures.append({'stage': 'lid', 'segment_id': c['segment_id'], 'error': err})
            lid = {'language': 'und', 'score': None, 'reason': 'LID_FAILED'}
        asr, err = retry(lambda: models.asr(audio), label='asr')
        if err:
            failures.append({'stage': 'asr', 'segment_id': c['segment_id'], 'error': err})
            rows.append({**_base(c), 'quality': 'HUMAN_REVIEW', 'flags': ['ASR_ERROR'], 'human_review': True})
            continue
        attempts = [asr]
        if 'LID_CONFLICT' in whisper_flags(asr, lid['language']):
            # One alternate decode in the LID language. Both attempts are kept and the row stays in review.
            alt, err = retry(lambda: models.asr(audio, lid['language']), attempts=1, label='asr-alt')
            if err:
                failures.append({'stage': 'asr_alt', 'segment_id': c['segment_id'], 'error': err})
            else:
                attempts.append(alt)
                if not {'REPETITION_LOOP', 'SCRIPT_MISMATCH'} & set(whisper_flags(alt, lid['language'])):
                    asr = alt
        words = [(c['start'] + w['start'], c['start'] + w['end']) for w in asr['words'] if w['end'] > w['start']]
        ev = evidence(asr['text'], None, seg_speech, words, lid['language'], c['speakers'], overlap)
        flags = sorted(set(ev['flags'] + c['flags'] + whisper_flags(asr, lid['language'])
                           + ([lid['reason']] if lid['reason'] else [])
                           + (['LID_CONFLICT'] if len(attempts) > 1 else [])))
        quality = decide(flags)  # no approved policy -> never ACCEPT
        rows.append({**_base(c), 'language': lid['language'], 'language_score': lid['score'],
                     'asr_language': asr['language'], 'transcript_hypothesis': asr['text'],
                     'asr_attempts': [{k: x[k] for k in ('language', 'text', 'avg_logprob', 'compression_ratio')}
                                      for x in attempts],
                     'validated_transcript': None, 'words': asr['words'],
                     'confidence': {'avg_logprob': asr['avg_logprob'], 'no_speech_prob': asr['no_speech_prob'],
                                    'compression_ratio': asr['compression_ratio'], 'calibrated': None},
                     'features': ev['features'], 'overlap': overlap, 'flags': flags,
                     'quality': quality, 'human_review': quality == 'HUMAN_REVIEW'})
    signals = {'vad_spans': speech, 'diarization_tracks': tracks, 'elapsed_s': time.monotonic() - started}
    return rows, failures, signals


def join_pauses(speech, max_seconds=20):
    """Very short clips get wrong languages, so join islands split by a short pause."""
    out = []
    for a, b in speech:
        if out and a - out[-1][1] <= MERGE_GAP_MS * SR / 1000 and b - out[-1][0] <= max_seconds * SR:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _overlap_spans(tracks):
    ev = sorted([(a, 1) for a, b, _ in tracks] + [(b, -1) for a, b, _ in tracks])
    out, active, start = [], 0, None
    for t, d in ev:
        active += d
        if active >= 2 and start is None:
            start = t
        elif active < 2 and start is not None:
            if t > start:
                out.append((start, t))
            start = None
    return out


def _base(c):
    return {'segment_id': c['segment_id'], 'recording_id': c['recording_id'], 'stream_id': c['stream_id'],
            'start_sample': c['start'], 'end_sample': c['end'], 'start_s': c['start'] / SR,
            'end_s': c['end'] / SR, 'duration_s': (c['end'] - c['start']) / SR, 'sample_rate_hz': SR,
            'channels': 1, 'speaker_id': c['speakers'][0] if len(c['speakers']) == 1 else None,
            'speaker_ids': c['speakers'], 'segment_flags': c['flags']}


# ---------------- driver ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audio', nargs='+', required=True)
    ap.add_argument('--out', default='data/local_pilot')
    ap.add_argument('--max-seconds', type=float, default=120, help='decode only the first N seconds (0 = all)')
    ap.add_argument('--whisper-model', default='small', help='small on CPU; large-v3 on GPU')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--diarize', action='store_true')
    ap.add_argument('--time-budget', type=float, default=1800, help='seconds per recording before stopping')
    a = ap.parse_args()
    import soundfile as sf
    config = {k: v for k, v in vars(a).items() if k != 'audio'}
    config_hash = stable_id(PILOT_VERSION, config)
    models = Models(a.whisper_model, a.device, a.diarize)
    root = Path(a.out)
    incomplete = 0
    for p in map(Path, a.audio):
        src_sha = sha256_file(p)
        recording_id = stable_id(p.name, src_sha)[:16]
        folder = root / recording_id
        key = stable_id(config_hash, src_sha)
        if complete(folder, key):
            print(f'skip {p.name}: valid checkpoint'); continue
        print(f'processing {p.name} -> {folder}')
        try:
            y, meta = load_audio(p, a.max_seconds or None)
            rows, failures, signals = run_recording(y, recording_id, models, a.time_budget)
        except Exception:
            failures, rows, signals, meta = [{'stage': 'recording', 'error': traceback.format_exc()[-1500:]}], [], {}, {}
            y = None
        clip_files = {}
        for r in rows:
            if y is None or r['quality'] == 'PENDING':
                continue
            spk = r['speaker_id'] or ('_overlap' if r['speaker_ids'] else '_unknown')
            rel = Path('audio') / spk / f"{r['segment_id'][:16]}.wav"
            (folder / rel.parent).mkdir(parents=True, exist_ok=True)
            sf.write(str(folder / rel), y[r['start_sample']:r['end_sample']], SR, subtype='PCM_16')
            r['audio_path'] = rel.as_posix()
            r['audio_sha256'] = sha256_file(folder / rel)
        for r in rows:
            r.update(source_path=str(p), source_sha256=src_sha, model_versions=models.versions,
                     config_hash=config_hash, schema_version='1.0-local')
        recording = {'recording_id': recording_id, 'source': str(p), 'source_sha256': src_sha,
                     'audio_meta': meta, 'signals': signals, 'config': config, 'model_versions': models.versions}
        counts = {q: sum(r['quality'] == q for r in rows) for q in ('ACCEPT', 'HUMAN_REVIEW', 'REJECT', 'PENDING')}
        # Crashed or time-limited recordings get a non-matching key, so the next run redoes them.
        finished = counts['PENDING'] == 0 and not any(f['stage'] in ('recording', 'vad') for f in failures)
        incomplete += not finished
        commit(folder, key if finished else 'incomplete:' + key, {
            'recording.json': json.dumps(recording, indent=2, default=str).encode(),
            'manifest.jsonl': ''.join(json.dumps(r, ensure_ascii=False, default=str) + '\n' for r in rows).encode(),
            'failures.jsonl': ''.join(json.dumps(f) + '\n' for f in failures).encode(),
            'summary.json': json.dumps({'segments': len(rows), **counts, 'failures': len(failures),
                                        'elapsed_s': signals.get('elapsed_s')}, indent=2).encode()})
        assert counts['ACCEPT'] == 0, 'automatic ACCEPT must stay disabled in the pilot'
        print(f'  {len(rows)} segments {counts}, {len(failures)} failures')
    sys.exit(1 if incomplete else 0)


if __name__ == '__main__':
    main()
