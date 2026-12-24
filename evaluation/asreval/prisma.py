"""Optional comparison against Gnani's Prisma v3 ASR API.

OFF unless ASREVAL_PRISMA=1. Needs PRISMA_API_URL and PRISMA_API_KEY.

ASSUMPTION, NOT VERIFIED: I have not seen the Prisma v3 API reference. This
client posts the clip WAV as multipart/form-data (field "file", plus
"language"), sends "Authorization: Bearer <key>", and reads the transcript from
the JSON field named by PRISMA_TRANSCRIPT_FIELD (default "transcript"; a dotted
path like "result.text" works). Check this against the real docs and adjust
`build_request` / `parse_response` before trusting any number it produces.

Results are cached in a JSONL file so each clip is sent once.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Callable

ENABLE_ENV = "ASREVAL_PRISMA"


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "").strip() == "1"


def build_request(wav: bytes, filename: str, language: str | None) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    if language:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n{language}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f"Content-Type: audio/wav\r\n\r\n".encode() + wav + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def parse_response(body: bytes, field: str) -> str:
    cur = json.loads(body.decode("utf-8"))
    for part in field.split("."):
        cur = cur[part]
    return str(cur)


def _urllib_transport(url: str, body: bytes, headers: dict, timeout: float) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec - user-configured URL
        return resp.read()


def transcribe(wav_path: str | Path, language: str | None = None,
               transport: Callable[[str, bytes, dict, float], bytes] | None = None,
               timeout: float = 60.0) -> str:
    url = os.environ.get("PRISMA_API_URL")
    key = os.environ.get("PRISMA_API_KEY")
    if not url or not key:
        raise RuntimeError("set PRISMA_API_URL and PRISMA_API_KEY")
    body, ctype = build_request(Path(wav_path).read_bytes(), Path(wav_path).name, language)
    headers = {"Content-Type": ctype, "Authorization": f"Bearer {key}"}
    raw = (transport or _urllib_transport)(url, body, headers, timeout)
    return parse_response(raw, os.environ.get("PRISMA_TRANSCRIPT_FIELD", "transcript"))


def transcribe_clips(clip_ids, languages, clips_dir: str | Path, cache_path: str | Path,
                     transport=None) -> dict[str, str]:
    """Return {clip_id: text}. Skips clips with no WAV in clips_dir."""
    cache_path = Path(cache_path)
    cache: dict[str, str] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["clip_id"]] = r["text"]
    with open(cache_path, "a", encoding="utf-8") as fh:
        for cid, lang in zip(clip_ids, languages):
            if cid in cache:
                continue
            wav = Path(clips_dir) / f"{cid}.wav"
            if not wav.is_file():
                continue
            text = transcribe(wav, lang, transport=transport)
            cache[cid] = text
            fh.write(json.dumps({"clip_id": cid, "text": text}, ensure_ascii=False) + "\n")
    return cache
