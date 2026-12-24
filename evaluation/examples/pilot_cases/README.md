# Pilot cases (hand-written, synthetic-looking)

Seven manifest rows that reproduce the SHAPE of what the pilot found. The
sentences are generic everyday phrases written for this repo, not Gnani
audio or transcripts. `tests/test_pilot_cases.py` checks the harness catches
each one.

| Row(s) | Pilot finding | Harness check |
|---|---|---|
| `pilot_ta_split_a/b` | 0.36 s pause split a Tamil clip; the 1.3 s remainder came out Hindi | `audit.short_gap_language_flips` finds it; with a 0.8 s gap it would not |
| `pilot_ta_english` | Whisper wrote English for Tamil speech | `audit.script_mismatches` marks Latin-for-Indic |
| `pilot_kn_loop` vs `pilot_hi_correct` | Whisper looped a Kannada syllable at log-prob -0.25, better than correct Hindi at -0.44 | confidence-only rule keeps the loop and drops the correct clip; `audit.repetition_run` catches the loop |
| `pilot_hi_shared` | Both Whisper sizes shared the same 4 Hindi spelling errors | `agreement.shared_errors` returns 4 shared of 4 each; the two-Whisper rule would accept it |
| `pilot_short_ic` | IndicConformer on < 3 s clips: ~100 % char diff, wrong script | `metrics.pair_char_diff` = 1.0 |

`gold_reference.jsonl` holds the reference text for the rows the tests score.
