from asreval.textnorm import NORM, RAW, dominant_script, normalise


def test_dominant_script_per_language():
    assert dominant_script("நான் நாளை வருவேன்")[0] == "Tamil"
    assert dominant_script("आज मौसम अच्छा है")[0] == "Devanagari"
    assert dominant_script("ನಾನು ಮನೆಗೆ")[0] == "Kannada"
    assert dominant_script("আমি বাড়ি যাব")[0] == "Bengali"
    assert dominant_script("હું ઘરે જાઉં")[0] == "Gujarati"
    assert dominant_script("So, let me tell you")[0] == "Latin"
    assert dominant_script("123 ...") == (None, 0.0)


def test_norm_strips_punct_danda_zero_width_and_case():
    assert normalise("Hello, World!") == "hello world"
    assert normalise("ठीक है।") == "ठीक है"
    assert normalise("क्\u200dष") == "क्ष"
    assert normalise("  a   b ") == "a b"


def test_native_digits_to_ascii():
    assert normalise("१२३ ௧௨") == "123 12"


def test_nfc_merges_nukta_spellings():
    # U+0958 is a composition exclusion; NFC decomposes it, so both spellings match.
    assert normalise("\u0958") == normalise("\u0915\u093c")


def test_raw_keeps_formatting():
    assert normalise("Hello, World!", RAW) == "Hello, World!"
    assert normalise("ठीक है।", RAW) == "ठीक है।"
    assert normalise(None, NORM) == ""
