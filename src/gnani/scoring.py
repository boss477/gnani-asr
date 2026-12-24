"""Script-aware CER/WER. Never uses Whisper's normaliser, which strips Indic vowel signs."""
from __future__ import annotations
import random
import unicodedata


def normalise(text):
    out = []
    for c in unicodedata.normalize('NFC', text or ''):
        kind = unicodedata.category(c)
        if kind == 'Cf':
            continue  # joiners must vanish, not split the word
        out.append(str(unicodedata.digit(c)) if kind == 'Nd' else c if kind[0] in 'LM' else ' ')
    return ' '.join(''.join(out).casefold().split())


def align(ref, hyp):
    """Levenshtein backtrace: [(op, ref index or None, hyp index or None)], op in = S D I."""
    n, m = len(ref), len(hyp)
    cost = [list(range(m + 1))]
    for i in range(1, n + 1):
        prev, row = cost[-1], [i]
        for j in range(1, m + 1):
            row.append(min(prev[j - 1] + (ref[i - 1] != hyp[j - 1]), prev[j] + 1, row[-1] + 1))
        cost.append(row)
    ops, i, j = [], n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            ops.append(('=' if ref[i] == hyp[j] else 'S', i, j))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            ops.append(('D', i, None))
        else:
            j -= 1
            ops.append(('I', None, j))
    return ops[::-1]


def errors(ref, hyp):
    """(edits, reference length) for characters without spaces, or for words if given lists."""
    return sum(op != '=' for op, _, _ in align(ref, hyp)), len(ref)


def is_latin(word):
    return any('LATIN' in unicodedata.name(c, '') for c in word)


def bootstrap(clips, seed=13, rounds=2000):
    """95% interval of pooled edits/length, resampling whole recordings. clips: [(recording, edits, length)]."""
    by = {}
    for recording, e, n in clips:
        old = by.get(recording, (0, 0))
        by[recording] = (old[0] + e, old[1] + n)
    if len(by) < 2:
        return None
    rng, items, rates = random.Random(seed), list(by.values()), []
    for _ in range(rounds):
        pick = rng.choices(items, k=len(items))
        rates.append(sum(e for e, _ in pick) / max(1, sum(n for _, n in pick)))
    rates.sort()
    return rates[int(.025 * rounds)], rates[int(.975 * rounds) - 1]
