"""Pure manifest, interval and quality rules. No media operations."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


def stable_id(*parts):
    payload = json.dumps(parts, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def intervals_union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if start < 0 or end <= start:
            raise ValueError('invalid half-open interval')
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def interval_length(intervals):
    return sum(e-s for s,e in intervals_union(intervals))


def intersection_length(a, b):
    left, right = intervals_union(a), intervals_union(b)
    i = j = total = 0
    while i < len(left) and j < len(right):
        total += max(0, min(left[i][1], right[j][1])-max(left[i][0],right[j][0]))
        if left[i][1] < right[j][1]: i += 1
        else: j += 1
    return total


def coverage(speech, words):
    s, w = interval_length(speech), interval_length(words)
    common = intersection_length(speech, words)
    return {'uncovered_speech_fraction': (s-common)/s if s else None,
            'unsupported_words_fraction': (w-common)/w if w else None}


def decide(flags, confidence=None, policy=None):
    """Automatic acceptance requires an approved calibrated policy."""
    if 'UNUSABLE_MEDIA' in flags or 'NO_SPEECH' in flags or 'DUPLICATE' in flags:
        return 'REJECT'
    if flags or policy is None or not policy.get('approved') or confidence is None:
        return 'HUMAN_REVIEW'
    if not policy.get('required_evidence_complete'):
        return 'HUMAN_REVIEW'
    threshold = policy.get('threshold')
    if threshold is None or not 0 <= threshold <= 1:
        return 'HUMAN_REVIEW'
    return 'ACCEPT' if confidence >= threshold else 'HUMAN_REVIEW'


def checkpoint_complete(path, expected_key):
    from .checkpoint import complete
    return complete(path, expected_key)
