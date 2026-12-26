# Whisper small + LoRA on public Tamil

Question: how far can about 2,400 public Tamil clips take Whisper small on one 8 GB laptop GPU?

Data: FLEURS Tamil (2,367 train, 377 dev, 591 test clips). No Gnani audio was used.

| 591 FLEURS test clips | CER (95% interval) | WER (95% interval) |
|---|---|---|
| Whisper small as released | 33.6% (28.4-40.6) | 82.5% (74.2-94.3) |
| Whisper small + this LoRA | 15.3% (13.4-17.4) | 48.6% (46.1-51.8) |
| `vasista22/whisper-tamil-small`, a public model | 6.4% (5.6-7.6) | 23.5% (21.9-25.1) |

Same clips, decoding settings and scoring code for all three. Intervals resample the 336 different test sentences, because FLEURS repeats sentences across speakers.

## Dev scores by epoch
| Epoch | Train loss | Dev CER | Dev WER |
|---|---|---|---|
| Before | - | 30.9% | 88.2% |
| 1 | 0.350 | 17.3% | 55.9% |
| 2 | 0.225 | 16.0% | 51.4% |
| 3 (used) | 0.164 | 15.0% | 50.8% |
| 4 | 0.128 | 15.4% | 50.6% |

The epoch with the lowest dev CER was used. Test was scored once before and once after training.

## What this shows
- The LoRA cut character errors by 54% and word errors by 41%. It made fewer character errors on 554 of 591 clips and more on 26.
- Dev CER stopped improving at epoch 3 while training loss kept falling. More epochs on the same data are unlikely to help much.
- 21 clips are still above 50% CER, against 45 before.
- The public model is much better. It saw far more Tamil, but it was also trained differently, so the gap is not explained by data alone.

## Follow-up: the same LoRA on the public Tamil model
| `vasista22/whisper-tamil-small` | Dev CER | Test CER | Test WER |
|---|---|---|---|
| As released | 2.9% | 6.4% | 23.5% |
| + LoRA, best of 2 epochs (learning rate 1e-4) | 3.8% | 7.5% | 24.6% |

It got slightly worse. The model's page lists FLEURS train and dev among its training data, so this data was not new to it,
and its dev score here is not a fair estimate.

## Limits
- FLEURS is read speech. This does not show how the model does on phone calls, and it is not used in the pipeline.
- One seed and one setting: no ablation of rank or learning rate.

Setup: rank 16, alpha 32, dropout 0.05, `q_proj` and `v_proj`, 1.77 M trainable weights (0.7%), learning rate 5e-4, batch 8, fp16.
Reproduce: `scripts/lora_whisper.py`.
