r"""Run the pilot on several files, one subprocess per file, with a hard timeout.

A hung model cannot be stopped from inside its own process, so each recording gets its own.
Finished recordings are skipped by local_pilot.py's checkpoint. Model loading repeats per file:
that is the price of isolation and is small for long recordings.

PowerShell:
  python scripts\run_batch.py --audio data\raw\audio_013.wav data\raw\audio_014.wav -- --device cuda
Everything after `--` is passed to local_pilot.py.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run_one(command, timeout, attempts=2):
    for attempt in range(1, attempts + 1):
        started = time.monotonic()
        try:
            code = subprocess.run(command, timeout=timeout).returncode
            status = 'ok' if code == 0 else f'exit {code}'
        except subprocess.TimeoutExpired:
            status = 'timeout'
        if status == 'ok':
            break
    return {'status': status, 'attempts': attempt, 'seconds': round(time.monotonic() - started, 1)}


def main():
    argv = sys.argv[1:]
    split = argv.index('--') if '--' in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument('--audio', nargs='+', required=True)
    ap.add_argument('--timeout', type=float, default=1800, help='seconds per file per attempt')
    ap.add_argument('--log', default='data/batch_log.jsonl')
    a = ap.parse_args(argv[:split])
    script = str(Path(__file__).with_name('local_pilot.py'))
    failed = 0
    for audio in a.audio:
        result = run_one([sys.executable, script, '--audio', audio, *argv[split + 1:]], a.timeout)
        failed += result['status'] != 'ok'
        with open(a.log, 'a', encoding='utf-8') as log:
            log.write(json.dumps({'audio': audio, **result}) + '\n')
        print(audio, result)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
