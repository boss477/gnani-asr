"""Command line: asreval {sample,score,rules,report} (+ synth, annotate-synthetic, demo).

Typical real run (Windows paths work the same):

  asreval sample --manifest out/manifest.jsonl --out run/sample --n 70 --windows 20
  #   ... humans fill run/sample/gold_template.csv -> run/gold.csv ...
  asreval score  --manifest out/manifest.jsonl --key run/sample/sample_key.csv --gold run/gold.csv --out run/score
  asreval rules  --manifest out/manifest.jsonl --scored run/score/scored_clips.csv --out run/rules
  asreval report --manifest out/manifest.jsonl --score run/score --rules run/rules --timings timings.jsonl --out run/report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import splits as splitmod
from .config import load_config
from .manifest import load_manifest


def _p(path) -> Path:
    return Path(path)


def cmd_sample(a, cfg):
    from .sample import assert_blind, run_sample
    df = load_manifest(a.manifest, cfg)
    res = run_sample(df, a.out, cfg, n=a.n, n_windows=a.windows, window_s=a.window_s,
                     splits_path=a.splits or _p(a.out).parent / "splits.json", cut_wavs=a.cut_wavs, seed=a.seed)
    assert_blind(_p(a.out) / "blind_export.csv", df)
    print(json.dumps(res, indent=2))


def cmd_score(a, cfg):
    from .score import run_score
    df = load_manifest(a.manifest, cfg)
    split_of = splitmod.load(a.splits) if a.splits and _p(a.splits).is_file() else None
    print(json.dumps(run_score(df, a.key, a.gold, a.out, cfg, split_of, a.clips_dir), indent=2, default=str))


def cmd_rules(a, cfg):
    from .rules import run_rules
    from .score import load_scored
    df = load_manifest(a.manifest, cfg)
    res = run_rules(df, load_scored(a.scored), splitmod.load(a.splits), a.out, cfg, retune=a.retune)
    for r in res["rules"]:
        print(f"{r['rule']:24s} kept {r['pct_audio_kept']:5.1f}%  bad(weighted) "
              f"{100 * r['bad_rate_weighted'] if r['bad_rate_weighted'] == r['bad_rate_weighted'] else float('nan'):5.1f}%")
    print(f"thresholds: {res['threshold_status']} -> {_p(a.out) / 'thresholds.json'}")


def cmd_report(a, cfg):
    from .report import build_report
    df = load_manifest(a.manifest, cfg)
    s = build_report(df, a.score, a.rules, a.out, cfg, a.timings)
    print(f"wrote {_p(a.out) / 'report.md'} and summary.json; recommended rule: {s['recommended_rule']}")


def cmd_synth(a, cfg):
    from .synth import generate
    print(json.dumps(generate(a.out, a.per_lang, a.und, a.seed), indent=2))


def cmd_annotate(a, cfg):
    from .synth import simulate_annotations
    print(f"wrote {simulate_annotations(a.key, a.truth, a.out)} synthetic gold rows to {a.out}")


def cmd_demo(a, cfg):
    """Synthetic end-to-end run: synth -> sample -> fake annotation -> score -> rules -> report."""
    import shutil
    from .report import build_report
    from .rules import run_rules
    from .sample import assert_blind, run_sample
    from .score import load_scored, run_score
    from .synth import generate, simulate_annotations
    out = _p(a.out)
    if out.exists():
        shutil.rmtree(out)
    data = out / "synthetic_data"
    generate(data, seed=a.seed)
    df = load_manifest(data / "manifest.jsonl", cfg)
    run_sample(df, out / "sample", cfg, n=70, n_windows=20, splits_path=out / "splits.json")
    assert_blind(out / "sample" / "blind_export.csv", df)
    simulate_annotations(out / "sample" / "sample_key.csv", data / "_synthetic_truth.jsonl", out / "gold.csv")
    split_of = splitmod.load(out / "splits.json")
    run_score(df, out / "sample" / "sample_key.csv", out / "gold.csv", out / "score", cfg, split_of)
    run_rules(df, load_scored(out / "score" / "scored_clips.csv"), split_of, out / "rules", cfg)
    s = build_report(df, out / "score", out / "rules", out / "report", cfg, data / "timings.jsonl")
    print(f"demo done: {out / 'report' / 'report.md'} (recommended rule: {s['recommended_rule']})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="asreval", description=__doc__.splitlines()[0])
    p.add_argument("--config", help="JSON overrides (default ./asreval.json if present)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="stratified gold sample + raw windows + blind export")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=70, help="segment clips (60-80 suggested)")
    s.add_argument("--windows", type=int, default=20, help="raw windows ignoring VAD")
    s.add_argument("--window-s", type=float, default=30.0)
    s.add_argument("--splits", help="frozen splits.json (default: next to --out)")
    s.add_argument("--cut-wavs", action="store_true", help="write clips/<clip_id>.wav (PCM WAV input)")
    s.add_argument("--seed", type=int)
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("score", help="CER/WER vs gold, raw and normalised, bootstrap CIs")
    s.add_argument("--manifest", required=True)
    s.add_argument("--key", required=True, help="sample_key.csv from `sample`")
    s.add_argument("--gold", required=True, help="filled gold CSV or JSONL")
    s.add_argument("--splits", help="frozen splits.json, checked against the gold split column")
    s.add_argument("--clips-dir", help="clip WAVs, needed only for the optional Prisma comparison")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("rules", help="tune accept rules on tune split, report on test split")
    s.add_argument("--manifest", required=True)
    s.add_argument("--scored", required=True, help="scored_clips.csv from `score`")
    s.add_argument("--splits", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--retune", action="store_true", help="overwrite frozen thresholds.json")
    s.set_defaults(fn=cmd_rules)

    s = sub.add_parser("report", help="markdown tables + summary.json")
    s.add_argument("--manifest", required=True)
    s.add_argument("--score", required=True, help="output dir of `score`")
    s.add_argument("--rules", required=True, help="output dir of `rules`")
    s.add_argument("--timings", help="timings.jsonl written by asreval.cost.StageTimer")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("synth", help="write a synthetic manifest/timings (no real data)")
    s.add_argument("--out", required=True)
    s.add_argument("--per-lang", type=int, default=5)
    s.add_argument("--und", type=int, default=3)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("annotate-synthetic", help="fill gold from synthetic truth (demo only)")
    s.add_argument("--key", required=True)
    s.add_argument("--truth", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_annotate)

    s = sub.add_parser("demo", help="full synthetic run of sample/score/rules/report")
    s.add_argument("--out", default="examples/demo_run")
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_demo)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    a.fn(a, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
