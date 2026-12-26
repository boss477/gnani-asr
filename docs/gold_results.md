# Test results on Gnani audio, 26 Dec 2026

Question: is the second pipeline (`scripts/decode.py`) better than the submitted one (`scripts/local_pilot.py`) on Tamil?

Data: 14 clips from 9 Tamil recordings that were not used for tuning: eight 60 s windows from three long recordings,
and six whole short recordings. No pipeline setting was changed after these results.

| | Submitted: Whisper turbo first | New windows, Whisper turbo | New pipeline: IndicConformer first |
|---|---|---|---|
| CER, 14 clips | 57.8% | 38.1% | **13.6%** |
| WER, 14 clips | 99.0% | 77.6% | **33.1%** |
| CER without T07 | 34.4% | 32.7% | **11.4%** |
| Median CER per clip | 31.9% | 20.0% | **4.4%** |

95% intervals for CER, resampling whole recordings: submitted 21.1-123.8%, new 3.7-29.5%.
Paired difference 44.2 points (15.7-94.0). The new pipeline had fewer character errors on 13 of 14 clips. T02 went from 2% to 5%.

Quote the row without T07 as well. The submitted pipeline fell into repetition loops there and scored 225% on that clip alone.

## Which model does what
| Model | Role | Evidence |
|---|---|---|
| IndicConformer 600M | Main transcript | 13.6% CER, against 38.1% for Whisper turbo in the same pipeline |
| Whisper turbo | Second opinion | Weaker on Tamil, but a disagreement sends a clip to review |
| Whisper small + LoRA | Fine-tuning exercise, not in the pipeline | 33.6% to 15.3% CER on FLEURS; see `lora_results.md` |

`vasista22/whisper-tamil-small` is best of the Whisper models on FLEURS (6.4%) but has not been run on this audio.

## What this shows
- Most of the gain is from the change of main model. Outside the casual call, Whisper scored about the same in both pipelines (28.4% and 28.1%).
- On the casual call, the new windows and one language per recording took Whisper from 156% to 72%.
- Casual overlapping speech is still the weak spot: 37.9% CER on that call, against 6.3% on the other recordings.
- 11.0 of the 13.6 points are missed characters, 1.3 are wrong characters and 1.4 are extra ones.

## Limits
- **Reference transcripts:** supplied by the repository owner on 26 Dec. Some of the supplied text carried notes and timestamps
  in the style of a transcription tool, and no independent listening check has been recorded. Record how they were made,
  including any drafting tool, before quoting these numbers as accuracy.
- Three long recordings supply most of the speech, so the intervals are wide.
- The references write English words in Tamil script. The submitted pipeline often wrote them in Latin letters and loses points for it.
- One of the 15 test windows (T08) has no transcript and was skipped. Tamil only.

## Tuning clips, for comparison
6 clips from 4 recordings: submitted 55.9%, new 21.7%. These recordings were used to choose the settings.

## Compute
The 9 test recordings (1,975 s) took 1,679 s on an 8 GB laptop GPU: about 0.85 h per hour of audio.

Reproduce: `python scripts/score_gold.py --gold <gold> --split test --run old=data/v1_test new=data/v2_test new_whisper:second=data/v2_test`.
The 20 reference transcripts (14 test, 6 tuning) are stored locally in `gold/transcribe`. They, the audio and the per-clip
outputs are deliberately not in this repository, because they are company data.
