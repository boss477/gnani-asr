"""Evidence features and conservative uncalibrated disposition."""
from __future__ import annotations
import unicodedata
from .core import coverage, decide


def normalized(text):
    text=unicodedata.normalize('NFC',text or '').casefold()
    # Keep combining marks: \w drops Indic vowel signs, which made different words look equal.
    return ' '.join(''.join(c if unicodedata.category(c)[0] in 'LMN' else ' ' for c in text).split())


def edit_distance(left,right):
    previous=list(range(len(right)+1))
    for i,a in enumerate(left,1):
        row=[i]
        for j,b in enumerate(right,1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(a!=b)))
        previous=row
    return previous[-1]


def evidence(primary, secondary, speech, words, language, speaker_ids, overlap=False):
    p=normalized(primary); q=normalized(secondary) if secondary is not None else None
    features=coverage(speech,words)
    features['grapheme_disagreement']=edit_distance(p,q)/max(len(p),len(q)) if q is not None and max(len(p),len(q)) else None
    flags=[]
    if not speech: flags.append('NO_SPEECH')
    elif not p: flags.append('EMPTY_TRANSCRIPT')
    if q is None: flags.append('VERIFIER_MISSING')
    elif p!=q: flags.append('TEXT_CONFLICT')
    if language in ('und','mul',None): flags.append('LANGUAGE_UNCERTAIN')
    if len(speaker_ids)!=1 or overlap: flags.append('SPEAKER_UNCERTAIN')
    if features['uncovered_speech_fraction'] is not None and features['uncovered_speech_fraction']>0:
        flags.append('UNCOVERED_SPEECH')
    if features['unsupported_words_fraction'] is not None and features['unsupported_words_fraction']>0:
        flags.append('UNSUPPORTED_WORD_TIMING')
    return {'features':features,'flags':sorted(set(flags)),'quality':decide(flags),'confidence':None}
