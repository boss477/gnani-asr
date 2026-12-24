"""Pure rules for long-window decoding: stream routing, window packing, language pooling, word attribution."""
from __future__ import annotations
from collections import defaultdict

import numpy as np


def split_streams(y, max_corr=0.2):
    """y is (frames, channels). Uncorrelated stereo is two call legs, so keep them apart; otherwise downmix."""
    if y.shape[1] == 2:
        left, right = y[:, 0], y[:, 1]
        if left.std() > 0 and right.std() > 0 and abs(np.corrcoef(left, right)[0, 1]) < max_corr:
            return [('ch0', left.copy()), ('ch1', right.copy())]
    return [('mix', y.mean(axis=1))]


def pack_windows(speech, rate=16000, max_s=28, min_s=20):
    """Group speech islands into windows of at most max_s, cutting at the longest silence after min_s."""
    longest = int(max_s * rate)
    islands = []
    for a, b in speech:
        while b - a > longest:  # no silence to use: hard cut
            islands.append((a, a + longest))
            a += longest
        islands.append((a, b))
    windows, i = [], 0
    while i < len(islands):
        start, j = islands[i][0], i
        while j + 1 < len(islands) and islands[j + 1][1] - start <= longest:
            j += 1
        if j + 1 < len(islands):
            late = [k for k in range(i, j + 1) if islands[k][1] - start >= min_s * rate]
            if late:
                j = max(late, key=lambda k: islands[k + 1][0] - islands[k][1])
        windows.append((start, islands[j][1]))
        i = j + 1
    return windows


def pool_language(scores):
    """scores: [(seconds, {language: probability})]. Returns (language, share of the pooled evidence)."""
    total = defaultdict(float)
    for seconds, probs in scores:
        for language, p in probs.items():
            total[language] += seconds * p
    if not total:
        return 'und', None
    best = max(total, key=total.get)
    return best, total[best] / sum(total.values())


def speaker_of(start, end, tracks, tolerance):
    """Speaker with the most overlap, else the nearest one within tolerance, else None."""
    overlap = defaultdict(int)
    for a, b, speaker in tracks:
        overlap[speaker] += max(0, min(end, b) - max(start, a))
    if overlap and max(overlap.values()) > 0:
        return max(overlap, key=overlap.get)
    near = [(max(a - end, start - b), speaker) for a, b, speaker in tracks]
    return min(near)[1] if near and min(near)[0] <= tolerance else None


def turns_from_words(words, max_gap):
    """Consecutive words by one speaker, split at pauses longer than max_gap. Words carry a 'speaker'."""
    turns = []
    for w in words:
        if turns and turns[-1][-1]['speaker'] == w['speaker'] and w['start'] - turns[-1][-1]['end'] <= max_gap:
            turns[-1].append(w)
        else:
            turns.append([w])
    return turns


def words_between(words, start, end):
    return [w for w in words if start <= (w['start'] + w['end']) / 2 < end]
