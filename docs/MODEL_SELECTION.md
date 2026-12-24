# Model selection and evidence

## What the pilot uses, and why

| Stage | Model in the code | Why I chose it | Known weakness |
|---|---|---|---|
| Speech detection | Silero VAD | Small, and separate from Whisper. Removes silence, where Whisper can invent text | Can miss faint speech |
| Speakers | pyannote speaker-diarization-3.1 | Estimates the number of speakers and finds overlap | Gated access, version-sensitive. The overlap flag may be too sensitive |
| Language | SpeechBrain VoxLingua107 ECAPA | 107 languages, light to run, and separate from Whisper's own language guess | Unreliable on short speech. Clips under 1 s are marked `und` |
| Transcription | Whisper turbo (conversations); turbo and large-v3 (short clips) | One model for many languages, with word timings that can be compared with detected speech | Can loop or invent text. large-v3 filled an 8 GB GPU on long audio |
| Second opinion | IndicConformer 600M (CTC), run on the 67 conversation clips | Built for 22 Indian languages and not Whisper, so errors should overlap less | Must be told the language, and weak on very short clips. English still needs its own second model |

IndicConformer runs from its published ONNX files, without executing the repository's remote code. Its model card now recommends
the newer Indic-Transcribe, which is worth comparing next. Segments that differ carry `TEXT_CONFLICT` and go to human review.

Two Whisper models are not independent: in the pilot, large-v3 and turbo made the same four Hindi spelling mistakes.

Community-1, listed below as preferred for the target design, reports a lower published error rate than 3.1.
The pilot ran on 3.1, so comparing the two on labelled clips is a next step.

## Candidates compared for the target design

Recommendations conditional on the Kaggle pilot. Model cards and repositories establish published capabilities and terms. No runtime, language mix or in-domain accuracy has been measured. Compare on identical annotated clips. Published metrics below have different denominators.

| Stage and source | Quality and coverage | Cost and deployment | Published license and choice |
|---|---|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) | Broad multilingual speech detection, no speaker IDs. Check faint speech recall | Small streaming Torch model, use CUDA tensors and state, test GPU support | MIT. Use alongside track union if GPU probe passes |
| [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | Regular and exclusive output. Card reports CALLHOME DER 26.7% vs 28.5% for 3.1. No language labels | Torch CUDA, clustering and host memory grow with recording length. Reuse tracks as VAD baseline | Gated CC BY 4.0. Preferred, retain attribution |
| [Sortformer v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1) | Up to four speakers, risky with unknown counts | NeMo GPU stack, published A6000 timing does not predict Kaggle performance | CC BY-NC 4.0. Exclude by default |
| [VoxLingua107 ECAPA](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | 107 spoken languages per card, 6.7% dev error, uncertain short and minority speech | Small batched SpeechBrain CUDA classifier, cheaper than another large encoder | Apache 2.0. Default LID |
| [MMS LID](https://huggingface.co/facebook/mms-lid-126) | 126 languages, check exact codes, wider inventory alone cannot resolve switches | Larger Transformers encoder, more memory per window | CC BY-NC 4.0. Exclude by default |
| [Whisper](https://github.com/openai/whisper) large-v3 vs turbo | Multilingual, variable by language. Prefer full decoder until turbo matches validation quality | Reference table estimates large ~10 GB and turbo ~6 GB, ~8x relative turbo speed on its benchmark. Use FP16 CUDA | MIT upstream code and weights. Pin native checkpoint and checksum. [HF conversion](https://huggingface.co/openai/whisper-large-v3) separately lists Apache 2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Same family, test decoding parity, never independent validation | Published large-v2 FP16 beam 5 uses 4525 MB unbatched vs 6090 MB batch 8 on RTX 3070 Ti. Check CT2 CUDA 12 and cuDNN 9 requirements | MIT runtime. Optional throughput experiment only |
| [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) | English CTC, read speech domain, test conversational accents | 16 kHz Transformers GPU, greedy decode and alignment from one pass | Apache 2.0. English verifier |
| [IndicConformer 600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | 22 scheduled Indian languages, language-conditioned CTC/RNNT. Verify individual scripts and switch errors | ~1.2 GB FP16 weights alone if supported, ONNX custom code. Check actual precision, CUDA provider and graph placement | Gated MIT. Preferred for supported Indic routes after review of pinned remote code |
| [MMS ASR](https://huggingface.co/facebook/mms-1b-all) | Broad adapter coverage, card gives conflicting counts. Verify actual adapters and vocabularies | ~2 GB FP16 weights alone, batch by adapter | CC BY-NC 4.0. Exclude by default |

Weight estimates are parameters × bytes, excluding activations, workspace and runtime. Other peak VRAM and throughput are unknown. Profile each stage separately. Use Torch and matching torchaudio, SoundFile/libsndfile for supported WAV and stateful resampling such as python-soxr. Freeze dependencies after GPU tests. Isolate incompatible ONNX and Torch environments. Do not assume the Indic wrapper exposes logits or uses GPU by default.

Build a route table from observed languages against pinned label inventories, script, tokenizer, gate, license and tested CUDA path. Whisper can provide fallback LID on auto decodes but shares ASR errors. If Silero fails use track union and mark missing independent evidence. If diarization access fails block mixed-speaker production. Missing verifiers lead to review. No NC use without explicit rights clearance. Record dependency licenses and notices separately from data rights. See the [Whisper paper](https://arxiv.org/abs/2212.04356) for multitask training and domain variation.
