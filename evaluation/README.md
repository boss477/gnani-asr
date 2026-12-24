# asreval: measured numbers for an ASR dataset-curation pipeline

A small evaluation harness for a multilingual ASR curation pipeline (hash,
16 kHz mono resample, Silero VAD, pyannote diarization, VoxLingua107 LID,
Whisper + IndicConformer, evidence flags, REJECT/REVIEW/ACCEPT, JSONL
manifest). It turns the pipeline's manifest plus a small human gold set into
tables you can defend:

1. Accept-rule table: % audio kept, bad-clip rate with CIs, good clips kept,
   reviewer minutes, for each candidate auto-accept rule.
2. Agreement-lie table: when two systems agree, how often are they both wrong,
   and how many errors do they share.
3. CER/WER per system and language, raw vs normalised, with bootstrap CIs.
4. Precision / recall / FPR of each evidence flag against the gold labels.
5. VAD misses from raw 30 s windows.
6. Cost: wall-clock and GPU minutes per audio hour, seconds per file, GB per
   hour, review minutes per accepted hour.
7. An audit of the pilot's known failure modes over the whole manifest.

No audio or transcripts from any real corpus are in this repo. Everything
under `examples/` is synthetic or hand-written, and only paths are ever stored.

## Quickstart

```bash
pip install -e ".[dev]"     # Python 3.10+, Windows/Linux/macOS, CPU only
asreval demo --out examples/demo_run    # synthetic end-to-end run, ~5 s
pytest                                   # 64 tests
```

Then open `examples/demo_run/report/report.md`. **Every number in the demo
comes from made-up data** (see `asreval/synth.py`); it shows what the tables
look like and that the logic behaves, not how your pipeline performs.

## Real run: four commands

PowerShell and bash read the same. Keep real runs under `runs/` (git-ignored).

```bash
# 1. Pick ~70 clips + 20 raw windows, export them blind, freeze the split.
asreval sample --manifest D:/gnani/out/manifest.jsonl --out runs/r1/sample --n 70 --windows 20 --cut-wavs

#    Annotators get runs/r1/sample/blind_export.csv and clips/*.wav only.
#    They fill runs/r1/sample/gold_template.csv; save it as runs/r1/gold.csv.

# 2. Score every system against the humans.
asreval score --manifest D:/gnani/out/manifest.jsonl --key runs/r1/sample/sample_key.csv \
              --gold runs/r1/gold.csv --splits runs/r1/splits.json --out runs/r1/score

# 3. Tune each accept rule on the tune split, freeze, evaluate on test.
asreval rules --manifest D:/gnani/out/manifest.jsonl --scored runs/r1/score/scored_clips.csv \
              --splits runs/r1/splits.json --out runs/r1/rules

# 4. Write report.md + summary.json.
asreval report --manifest D:/gnani/out/manifest.jsonl --score runs/r1/score --rules runs/r1/rules \
               --timings D:/gnani/out/timings.jsonl --out runs/r1/report
```

`python -m asreval ...` works the same if the console script is not on PATH.

## Reading your manifest

Field names are a guess from the pipeline description; all of them live in
`asreval/config.py`. If yours differ, copy `asreval.example.json` to
`asreval.json` (picked up from the working directory, or pass `--config`) and
change only what differs. Dotted keys reach into nested objects, and a list
means "first key present wins".

Canonical fields: `segment_id`, `recording_id`, `speaker_id`, `audio_path`,
`start`, `end`, `duration`, `sampling_rate`, `language`, `status`, `flags`,
`confidence`, plus one transcript per system (`whisper_large`,
`whisper_small`, `indicconformer`) and Whisper `avg_logprob`. Missing systems
are skipped and the rules that need them are listed as "not available".
`flags` may be a list of names, a list of `{"name": ...}` objects, a
`{flag: bool}` dict, or a comma-separated string.

## Gold set

`asreval/gold.py` defines the schema. CSV or JSONL, one row per clip:

| Column | Meaning |
|---|---|
| `clip_id` | opaque ID from the sample key (hides the stratum from annotators) |
| `language` | language the human heard (`ta`, `hi`, ..., `und`); left blank in the template so it is not anchored on LID |
| `duration` | seconds |
| `transcript_human` | the transcript, or `<no_speech>` / `<unintelligible>` |
| `annotator` | annotator ID |
| `blind` | yes if they never saw model output |
| `split` | `tune` or `test`, pre-filled from the frozen recording split |
| `notes` | free text |
| optional | `speech_present`, `speech_seconds` (raw windows), `overlap`, `review_seconds` |

The blind export has no model text, decision, flag, confidence or LID column,
and `sample` checks the file for leaked model text before it finishes.

## Rules and honesty about the numbers

**Split.** Recordings, not clips, are split 40 % tune / 60 % test, stratified
by majority LID language, and written to `splits.json`. Once written it never
changes (new recordings are appended). `rules` tunes thresholds on tune clips
only, writes `thresholds.json`, and reuses it on later runs unless you pass
`--retune`. It raises an error if any recording is in both splits. A test
checks that flipping every test label leaves every threshold unchanged.

**Candidate rules** (each threshold rule also needs a non-empty transcript and
a known LID language):

| Rule | Keeps a segment when |
|---|---|
| `review_everything` | never (today's setting, the baseline) |
| `pipeline_would_accept` | pipeline status is ACCEPT |
| `whisper_confidence` | Whisper avg log-prob >= t |
| `two_whisper_agree` | the two Whisper sizes differ by <= t |
| `whisper_indic_agree` | Whisper vs IndicConformer differ by <= t |
| `agree_plus_flags` | Whisper vs IndicConformer differ by <= t and no serious flag |

Tuning picks the t that keeps the most (weighted) audio on tune while the
weighted bad rate stays <= 5 %.

**Measured vs estimated vs assumed.**

- *Measured on the whole test split:* % audio kept (rules only read model
  outputs), corpus agreement by duration, the pilot audit.
- *Estimated from gold:* bad-clip rate (unweighted with Wilson CI; weighted by
  stratum with a bootstrap CI over recordings), flag precision/recall/FPR,
  CER/WER. The sample over-represents ACCEPT and rare strata on purpose, so
  pooled CER describes the gold sample, not the corpus.
- *Definitions you can change:* bad clip = no speech, unintelligible, wrong
  language, or normalised CER > 0.10; agree = char difference <= 0.10.
- *Assumptions:* review time is 3 min per audio minute + 15 s per clip
  unless the gold set has `review_seconds` (then it is measured on tune);
  GPU minutes are the wall time of GPU stages (an upper bound).

**How big the gold set must be.** A rule is only recommended when the
stricter of its Wilson and bootstrap upper bounds is within the target. With
zero bad clips seen, that takes about 73 kept test clips for a 5 % target, 35
for 10 %, and 189 for 2 %. A 70-clip gold set gives ~40 test clips across all
strata, so expect "no rule proven safe yet" and read the table as a ranking.
That is the honest answer, and the report says it.

## Pilot findings encoded

`examples/pilot_cases/` holds hand-written rows that reproduce each pilot
finding, and `tests/test_pilot_cases.py` checks the harness catches them:
the 0.36 s pause that turned a 1.3 s Tamil remainder into Hindi, English text
for Tamil speech, a Kannada loop at log-prob -0.25 beating correct Hindi at
-0.44, the 4 Hindi spelling errors both Whisper sizes share, IndicConformer's
~100 % difference on clips < 3 s, and the 28-of-40 Tamil overlap rate.

## Cost logging

```python
from asreval.cost import StageTimer
with StageTimer("timings.jsonl", file=wav_path, stage="whisper_large", gpu=True, audio_s=dur):
    result = model.transcribe(...)
```

One row per file and stage; `asreval report --timings timings.jsonl` turns it
into per-audio-hour costs. Stages are summed, so parallel runs report total
work rather than elapsed time.

## Optional Prisma v3 comparison

Off unless `ASREVAL_PRISMA=1`. Set `PRISMA_API_URL`, `PRISMA_API_KEY` and
optionally `PRISMA_TRANSCRIPT_FIELD` (dotted path in the JSON reply), cut the
clip WAVs with `sample --cut-wavs`, and pass `score --clips-dir`. Prisma then
appears as one more system in every table. **The request format in
`asreval/prisma.py` (multipart upload, bearer token) is an assumption, not
checked against Gnani's API docs**; adjust `build_request` and
`parse_response` first. Replies are cached so each clip is sent once. No
other network call exists anywhere in the package.

## Layout

```
asreval/
  config.py     field names, definitions, assumptions (one place)
  manifest.py   JSONL manifest -> DataFrame
  gold.py       gold schema, loader, template
  splits.py     frozen recording-level tune/test split
  sample.py     stratified sample, raw windows, blind export, WAV cutting
  textnorm.py   Unicode/script normalisation, script detection
  metrics.py    edit distance, CER/WER, Wilson, recording bootstrap
  score.py      join + score, bad-clip labels, VAD-window summary
  rules.py      candidate rules, tuning on tune, evaluation on test, flags
  agreement.py  agreement-lie analysis
  audit.py      pilot failure-mode checks on the whole manifest
  cost.py       StageTimer + cost summary
  report.py     report.md + summary.json
  prisma.py     optional API comparison (env-gated)
  synth.py      synthetic corpus for the demo and tests
tests/          64 tests (one is skipped unless jiwer is installed)
examples/       pilot_cases/ and a full synthetic demo_run/
```

Dependencies: numpy and pandas. scipy (exact z for non-95 % intervals) and
jiwer (a cross-check test) are optional. Runs on CPU; nothing here needs the
GPU, which stays free for the pipeline itself.
