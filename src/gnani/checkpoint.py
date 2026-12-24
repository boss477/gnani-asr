"""Crash-safe, per-recording file checkpoints for Kaggle output shards."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def complete(folder, key):
    folder = Path(folder)
    try:
        marker = json.loads((folder / 'DONE').read_text())
        if marker['key'] != key or not marker['files']:
            return False
        return all('/' not in name and name not in {'.', '..'} and
                   sha256_file(folder / name) == digest
                   for name, digest in marker['files'].items())
    except (OSError, KeyError, ValueError, TypeError):
        return False


def commit(folder, key, files):
    """Publish payloads before DONE; caller writes only inside its own folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not files:
        raise ValueError('empty checkpoint')
    hashes = {}
    for name, payload in files.items():
        if Path(name).name != name or name in {'.', '..', 'DONE'}:
            raise ValueError('unsafe payload name')
        target = folder / name
        temporary = folder / (name + '.partial')
        with temporary.open('wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        hashes[name] = sha256_file(target)
    marker = folder / 'DONE.partial'
    with marker.open('w') as stream:
        json.dump({'key':key,'files':hashes},stream,sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(marker, folder / 'DONE')
    return hashes
