# Versioned data contract

Use UTF-8 JSONL per shard, streamed one object per line, and mono lossless WAV PCM16 at 16,000 Hz. Paths relative to release root. Use SHA-256 over canonical JSON arrays of ID inputs, integer sample offsets, finite numbers, UTC timestamps, explicit null plus missing reason for unavailable values. Every row carries schema_version, run_id and shard_id.

| Artifact | Required payload |
|---|---|
| run.json | Git commit, resolved config and hash, input version and archive inventory, model IDs, revisions, hashes, licenses, dependency lock, device, seeds, policy and normalizer versions |
| recordings.jsonl | recording_id = hash(dataset version, member path, source SHA), member path, CRC if available, SHA, bytes, codec, source_rate_hz, channels, frames, duration_s, channel routing and resampling map, duplicate_of, quality metrics, language distribution, dominant or mul/und label, split group, status |
| tracks.jsonl | recording_id, stream_id, start_sample, end_sample, kind (vad, regular, exclusive, overlap, nonspeech, lid), local speaker IDs, probabilities or top labels when supplied, block and seam flags |
| segments.jsonl | segment_id = hash(recording_id, stream_id, start_sample, end_sample, sorted speakers, segmentation config hash), parent_ids, active, source frame bounds, canonical bounds, speech ranges, padding, speaker_ids, overlap fraction, boundary flags, channel and audio hash/path |
| attempts.jsonl | segment_id, attempt_id, model revision, role, options, raw text, normalized text, edit map, words with relative sample spans, detected/forced language, top LID scores, timing source, decoder statistics, errors |
| evidence.jsonl | evidence_id, segment_id, revision, attempt IDs, evidence profile, named numeric features and units, alignment spans, missing reasons, flags, initial decision, score, policy ID |
| reviews.jsonl | segment_id, prior and new revision, reviewer pseudonym, UTC, corrected text and labels, reason codes, adjudication and disposition |
| failures.jsonl | source locator, recording_id and segment_id when known, stage, attempt, error class, retryable, resolution |
| manifest.jsonl | One current row per active segment across all outcomes. Contract below |
| train.jsonl, dev.jsonl, test.jsonl | Disjoint ACCEPT-only projections of manifest by group. Reserve human-verified references for evaluation |
| checksums.json, DONE | Artifact paths, sizes, hashes and counts excluding marker and checksum file itself. Marker contains checksum index hash and stage cache key |

All canonical ranges are half-open on the recording clock. Source bounds = floor(start × source_rate/16000), ceil(end × source_rate/16000), clipped to source frames after delay compensation. Record any clock offset. Duration = (end_sample − start_sample)/16000 including padding. Speaker IDs scoped to recording and stream. Unknown speaker is null. Keep unresolved mixtures under quarantine with all candidate IDs, never label mixed audio as isolated. Paths use `audio/<recording_id>/<speaker_id>/<segment_id>.wav` for single-speaker clips. Use a separate quarantine prefix for unresolved clips. Keep one file per utterance and a speaker index of ordered segment IDs.

Also derive review.jsonl as the HUMAN_REVIEW subset and speakers.jsonl keyed by recording_id, stream_id and speaker_id with ordered segment IDs. Keep raw hypotheses in attempts even after correction.

## Manifest fields

- Identity strings recording_id, stream_id, segment_id, revision, evidence_id (hash of segment_id and revision), split_group and nullable split. Include member path, start_sample, end_sample, source_start_frame, source_end_frame.
- audio_path, audio_sha256, channels=1, sample_rate_hz=16000, duration_s, speaker_id, speaker_ids[], overlap_fraction.
- language (BCP 47 or mul/und), language_spans[] with relative start/end samples, label and evidence source, transcript (selected candidate or null), validated_transcript (required only for ACCEPT), selected_attempt_id, validation_source (machine, human or pending).
- confidence (nullable probability for unedited selected hypothesis), policy_id, reason_codes[], quality (ACCEPT, HUMAN_REVIEW, REJECT), human_review (true exactly for pending HUMAN_REVIEW), reviewed (historical boolean), duplicate_of nullable. Example reasons include SPEAKER_UNCERTAIN, SWITCH, LOW_SUPPORT, EDGE_CUT, VERIFIER_MISSING, TEXT_CONFLICT and NO_SPEECH.

Require unique current IDs, valid foreign keys, exact WAV frame counts, nonempty validated text, resolved speaker and language for ACCEPT. Human-verified mul requires spans. Link previous revisions and retain superseded rows in history. Assign entire recordings, exact duplicates and known shared conversations or speakers to one split by frozen group map before calibration. Keep calibration groups out of evaluation. Unknown cross-recording identities preclude claiming speaker-disjoint splits. Reconcile every input with a status and every active clip with a disposition. Exclude unresolved failures from release and report missing hours.
