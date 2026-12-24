import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asreval.config import load_config  # noqa: E402
from asreval.manifest import load_manifest  # noqa: E402


@pytest.fixture
def cfg():
    return load_config(None)


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    from asreval.synth import generate
    d = tmp_path_factory.mktemp("synth")
    generate(d, seed=7)
    return d


@pytest.fixture(scope="session")
def synth_manifest(synth_dir):
    return load_manifest(synth_dir / "manifest.jsonl", load_config(None))


@pytest.fixture(scope="session")
def pilot_manifest():
    return load_manifest(ROOT / "examples" / "pilot_cases" / "manifest.jsonl", load_config(None))


@pytest.fixture(scope="session")
def pilot_gold():
    p = ROOT / "examples" / "pilot_cases" / "gold_reference.jsonl"
    return {r["segment_id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


@pytest.fixture(scope="session")
def demo_run(tmp_path_factory):
    """Full synthetic run through the CLI: synth -> sample -> annotate -> score -> rules -> report."""
    from asreval.cli import main
    out = tmp_path_factory.mktemp("demo") / "run"
    assert main(["demo", "--out", str(out)]) == 0
    return out
