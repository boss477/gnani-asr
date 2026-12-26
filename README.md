# Multilingual ASR dataset curation: pilot

Turns noisy conversational audio into segments with a speaker, language, transcript, warning flags and a review status.
A machine transcript is treated as a guess until a person confirms it. Automatic ACCEPT is off.

```mermaid
flowchart LR
  A[Audio] --> B[Quality check, 16 kHz mono] --> C[Silero VAD]
  B --> D[pyannote speakers]
  C --> E[Segments]
  D --> E
  E --> F[Language ID] --> G[Whisper] --> I[Evidence flags]
  G --> H[IndicConformer check] --> I
  I --> J{Decision}
  J -->|unusable or no speech| R[REJECT]
  J -->|any doubt| K[HUMAN_REVIEW]
  K -->|approved, no open issue| L[ACCEPT: train.jsonl]
```

## Results

On 14 Tamil test clips from 9 recordings that were not used for tuning:

| Model | Role | Result |
|---|---|---|
| IndicConformer 600M | Main transcript in the new pipeline (`scripts/decode.py`) | 13.6% CER |
| Whisper turbo | Second opinion in the new pipeline | 38.1% CER on the same clips; used to flag clips for review |
| Whisper small + LoRA | Fine-tuning exercise, not used in the pipeline | 33.6% to 15.3% CER on public FLEURS Tamil |

The submitted pipeline scored 57.8% CER on the same clips, or 34.4% against 11.4% without one clip where it looped.
Read the limits in [`docs/gold_results.md`](docs/gold_results.md) before quoting these, above all how the reference transcripts
were made. Fine-tuning details are in [`docs/lora_results.md`](docs/lora_results.md).

**Reference transcripts:** 20 of the 21 Tamil windows have one, about 12 minutes of audio: 14 for testing and 6 for tuning.
They are used for scoring but kept out of this repository, because the audio and its transcripts belong to the company.

The diagram above and the status below describe the submitted pipeline.

## Status

Run on a few Hindi, Tamil and Kannada clips on an 8 GB RTX 4060 Laptop GPU. **Not** run on all 82 files.
IndicConformer has checked the 67 conversation clips as a separate step after export.
Not in the pipeline yet: calibrated automatic accept, stereo routing, review screen.
Speaker separation ran on two conversation samples. The files in `docs/` describe the target design,
so they cover more than the code does.
The newer two-minute Hindi and Tamil speaker-aware runs and five Tamil corrections are documented in
`docs/PILOT_RESULTS_UPDATE.md`. Their clips and manifests are in `sample_output/conversation_reviewed_dataset/`.

## Run (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"; $env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests

# Put WAV files in data\raw first
.\.venv\Scripts\python.exe scripts\run_batch.py --audio data\raw\audio_013.wav data\raw\audio_014.wav --timeout 600 -- --device cuda --whisper-model turbo --out data\demo
.\.venv\Scripts\python.exe scripts\export_dataset.py --runs data\demo --out data\dataset
```

Use `--device cpu --whisper-model small` without a GPU. Running the same command again skips finished files.
### Speaker separation (optional)

```powershell
.\.venv\Scripts\python.exe -m pip install pyannote.audio==3.3.2 huggingface-hub==0.28.1
$env:HF_TOKEN = "<your Hugging Face token>"
.\.venv\Scripts\python.exe scripts\run_batch.py --audio data\raw\audio_022.wav --timeout 900 -- --device cuda --whisper-model turbo --max-seconds 120 --diarize --out data\demo_speakers
```

First accept the terms of `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0` on Hugging Face.
PyTorch 2.6 blocks these checkpoints by default. The script allows only the four types they need and keeps the
safety check on. If speaker separation fails, the output says so and segments go to review with no speaker ID.

### Second opinion (optional)

```powershell
.\.venv\Scripts\python.exe -m pip install onnxruntime-gpu==1.20.2 huggingface-hub==0.28.1
.\.venv\Scripts\python.exe scripts\second_opinion.py --dataset data\dataset
```

First accept the terms of `ai4bharat/indic-conformer-600m-multilingual` on Hugging Face. Run this after the export step.
If the plain `onnxruntime` package is installed, remove it first, because the two packages share files.
It adds `second_transcript`, measures the difference from Whisper, and never accepts a segment by itself.

## Output

`dataset.jsonl` has one row per segment: audio path, recording, segment and speaker IDs, start, end, duration,
sampling rate, language, machine and validated transcripts, confidence values, flags, status, review flag and
model versions. `train.jsonl` holds only ACCEPT rows. It is empty in the sample output because every reviewed clip
still has an open issue.

| File | Purpose |
|---|---|
| `scripts/local_pilot.py` | Pipeline for one or more recordings |
| `scripts/run_batch.py` | One process per file, timeout, retry |
| `scripts/export_dataset.py` | Adds human reviews and writes the dataset |
| `scripts/second_opinion.py` | Compares Whisper with IndicConformer |
| `src/gnani/` | Segmentation, evidence, decision and checkpoint rules |
