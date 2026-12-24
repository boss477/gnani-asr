import json

import pytest

from asreval import prisma


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("ASREVAL_PRISMA", raising=False)
    assert not prisma.enabled()


def test_needs_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("PRISMA_API_URL", raising=False)
    (tmp_path / "x.wav").write_bytes(b"RIFF")
    with pytest.raises(RuntimeError, match="PRISMA_API_URL"):
        prisma.transcribe(tmp_path / "x.wav")


def test_fake_transport_and_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("ASREVAL_PRISMA", "1")
    monkeypatch.setenv("PRISMA_API_URL", "https://example.invalid/v3/asr")
    monkeypatch.setenv("PRISMA_API_KEY", "k")
    monkeypatch.setenv("PRISMA_TRANSCRIPT_FIELD", "result.text")
    (tmp_path / "c1.wav").write_bytes(b"RIFFdata")
    calls = []

    def fake(url, body, headers, timeout):
        calls.append((url, headers))
        assert b'name="file"' in body and b"RIFFdata" in body and b'name="language"' in body
        return json.dumps({"result": {"text": "வணக்கம்"}}).encode()

    assert prisma.enabled()
    got = prisma.transcribe_clips(["c1", "c2"], ["ta", "ta"], tmp_path, tmp_path / "cache.jsonl", transport=fake)
    assert got == {"c1": "வணக்கம்"} and calls[0][1]["Authorization"] == "Bearer k"
    prisma.transcribe_clips(["c1"], ["ta"], tmp_path, tmp_path / "cache.jsonl", transport=fake)
    assert len(calls) == 1  # cached, not sent twice
