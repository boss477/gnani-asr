"""Unicode / script normalisation for scoring Indic and English text.

Scores are always reported twice: RAW (only whitespace trimmed) and NORM
(NFC, punctuation incl. danda removed, Latin lower-cased, zero-width joiners
dropped, native digits mapped to ASCII). The gap between the two tells you how
much of an error rate is spelling/formatting rather than recognition.

Dropping ZWJ/ZWNJ is a common scoring convention but it can merge two
spellings that a native reader would call different; it is an option so you
can turn it off and see whether it matters for your data.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

ZERO_WIDTH = {"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060"}

# Unicode blocks for the scripts we care about.
_BLOCKS = [
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Oriya", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Devanagari", 0xA8E0, 0xA8FF),  # Devanagari Extended
]


@dataclass(frozen=True)
class NormOptions:
    unicode_form: str | None = "NFC"
    strip_punct: bool = True
    lowercase: bool = True
    drop_zero_width: bool = True
    native_digits_to_ascii: bool = True


RAW = NormOptions(unicode_form=None, strip_punct=False, lowercase=False,
                  drop_zero_width=False, native_digits_to_ascii=False)
NORM = NormOptions()
MODES = {"raw": RAW, "norm": NORM}


def char_script(ch: str) -> str | None:
    """Script name for a letter or combining mark, else None."""
    cat = unicodedata.category(ch)
    if not (cat.startswith("L") or cat.startswith("M")):
        return None
    cp = ord(ch)
    for name, lo, hi in _BLOCKS:
        if lo <= cp <= hi:
            return name
    if "LATIN" in unicodedata.name(ch, ""):
        return "Latin"
    return "Other"


def script_counts(text: str) -> Counter:
    return Counter(s for s in (char_script(c) for c in text) if s)


def dominant_script(text: str) -> tuple[str | None, float]:
    """(script, share of letters in that script). (None, 0.0) for no letters."""
    counts = script_counts(text)
    total = sum(counts.values())
    if not total:
        return None, 0.0
    name, n = counts.most_common(1)[0]
    return name, n / total


_WS = re.compile(r"\s+")


def normalise(text: str | None, opts: NormOptions = NORM) -> str:
    if text is None:
        return ""
    s = str(text)
    if opts.unicode_form:
        s = unicodedata.normalize(opts.unicode_form, s)
    out = []
    for ch in s:
        if opts.drop_zero_width and ch in ZERO_WIDTH:
            continue
        cat = unicodedata.category(ch)
        if opts.strip_punct and (cat.startswith("P") or cat.startswith("S")):
            out.append(" ")
            continue
        if opts.native_digits_to_ascii and cat == "Nd":
            out.append(str(unicodedata.digit(ch)))
            continue
        out.append(ch)
    s = "".join(out)
    if opts.lowercase:
        s = s.lower()
    return _WS.sub(" ", s).strip()


def is_special_token(text: str | None) -> bool:
    return bool(text) and str(text).strip().startswith("<") and str(text).strip().endswith(">")
