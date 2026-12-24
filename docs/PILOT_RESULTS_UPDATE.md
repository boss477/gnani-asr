# Pilot results update — 20 December 2026

The slides and technical report include these results. This note gives the details of the speaker-aware runs on the first two minutes of `audio_024.wav` and `audio_022.wav` using the local RTX 4060 GPU.

| Recording | Segments | Detected speaker labels | Human review | Reject | Processing failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi `audio_024.wav` | 27 | 3 | 27 | 0 | 0 |
| Tamil `audio_022.wav` | 40 | 2 | 40 | 0 | 0 |

The detected speaker counts are model estimates. The Tamil reviewer corrected five transcript hypotheses. The reviewer heard a different person in clip 1 and the same speaking person in clips 2–5, consistent with the model's two labels for those clips. Clips 2 and 3 contain background `uh/hh` sounds without intelligible words from another person. Clip 1 has a clean boundary. Clip 2 appears to lose a word at the end. Clip 4 is complete, although one phrase remains uncertain.

An earlier run rejected seven Tamil segments for having no speech. They were empty clips: when one speaker's turn sat inside another's, the cutting code trimmed both clips wrongly. This is fixed and covered by a test, and both recordings were run again. The Hindi segments kept the same boundaries. The Tamil clips now hold about 26 seconds more audio.

`sample_output/tamil_conversation_reviews.jsonl` keeps these judgments alongside the hashes of the exact audio the reviewer heard. After the fix, clips 2 and 3 are longer, so their corrections no longer apply to the new audio and both are back to not reviewed. The corrections for clips 1, 4 and 5 still apply. `sample_output/conversation_reviewed_dataset/dataset.jsonl` contains 67 segments and their audio clips. Its `train.jsonl` is empty because open review issues remain. The machine hypotheses remain available beside the human corrections. No full-dataset accuracy is claimed.

## Second opinion: IndicConformer

All 67 clips (237 s of audio) were transcribed in 13.8 s on the RTX 4060, excluding model loading. Each clip used its recording's main language.

| Clips | Count | Median character difference from Whisper | More than half different |
| --- | ---: | ---: | ---: |
| 3 s or longer | 28 | 17% | 2 |
| Under 3 s | 39 | 100% | 34 |

In both of the longer clips that differ by more than half, Whisper wrote English for Tamil speech. Three current clips have a listener's
correction, made before this model ran:

| Clip | Whisper vs listener | IndicConformer vs listener |
| --- | ---: | ---: |
| 1 | 94% | 1% |
| 4 (one phrase uncertain) | 56% | 42% |
| 5 | 37% | 11% |

Three clips are too few for an accuracy claim. Script changes such as "Hello" and "ஹலோ" count as fully different, and one very short clip got no
text from IndicConformer. All 67 clips remain in human review.

This work also exposed a bug: text comparison dropped Indic vowel signs, so `की` and `का` looked equal. It is fixed and tested.

The run used `pyannote.audio` 3.3.2 with PyTorch 2.6. `local_pilot.py` allows only the checkpoint types that the speaker models need, so PyTorch's safe loading stays on, and it moves the diarization pipeline to the selected GPU. The pilot has not run on all 82 recordings.
