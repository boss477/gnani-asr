# Tuning results, 25 Dec 2026

Behaviour only. There are no reference transcripts yet, so nothing here says which run is more accurate.
All figures are for `audio_022` (871 s, Tamil), which dominates the four tuning files. The other three are 4-9 s clips.
No test file has been run through any pipeline.

| | Original | Original segments, Tamil forced | New |
|---|---|---|---|
| Clips | 234 | 234 | 182 |
| Clips labelled Tamil / undecided / another language | 111 / 68 / 55 | 234 / 0 / 0 | 182 / 0 / 0 |
| Clips decoded as English | 83 | 0 | 0 |
| Latin letters in the main transcript | 3,071 | 74 | 0 |
| Clips with a repetition loop (same three words 4+ times) | 4 | 16 | 2 |
| Clips under 1 s | 68 | 68 | 18 |
| Audio covered | 754 s | 754 s | 796 s |
| Whisper and IndicConformer within 10% | not run | 0 of 234 | 6 of 182 |

Main transcript: Whisper turbo in the first two columns, IndicConformer in the new pipeline.

## What this shows
- 3,018 of the original's 3,071 Latin letters are in clips with almost no Tamil script. Whisper was writing English sentences, not keeping the speakers' English words.
- The clip label and the decoding language can differ: 111 clips are labelled Tamil, but only 98 of the 234 were decoded as Tamil.
- Forcing Tamil removes the English but raises loops from 4 to 16. Wrong language was one fault, not the only one.
- With Tamil forced on the original segments, the two models differ by a median 97% under 1 s, 81% at 1-3 s and 37% above 3 s.
- Agreement between these two models cannot be the accept rule as it stands: it would keep about 3% of clips.
- The new pipeline writes English words in Tamil script. Scoring has to treat those fairly.
- The extra 42 s covered may be pauses inside windows rather than recovered speech.

## Compute time, new pipeline, audio_022
Whisper 1,508 s, diarization 592 s, IndicConformer 49 s, language ID 10 s, voice detection 9 s: about 2.5 h per hour of audio on an 8 GB laptop GPU.
This is one call. The 9 test recordings later took about 0.85 h per hour of audio; see `gold_results.md`.

Reproduce: `scripts/compare_runs.py`.
