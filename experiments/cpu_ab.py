"""Run resumable, paired four-suit experiments with the standalone Rust player."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from experiments import build_engine
from experiments.colab_phase4 import ROOT, merge_and_verify_arms, run_sharded_arm


BUILD = ROOT / 'build' / 'p01'
INPUTS = ('web/static/game.js', 'web/static/nets/value.bin', 'vnet/rank.bin')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    if not shutil.which('node'):
        raise SystemExit('Node.js is required for independent replay.')
    lock = json.loads((ROOT / 'benchmarks/ziegler-lock.json').read_text(encoding='utf8'))
    reference = ROOT / 'build/reference' / lock['commit']
    for name in INPUTS:
        path = reference / name
        if not path.is_file() or digest(path) != lock['sha256'][name]:
            raise SystemExit(f'Missing or mismatched input: {path}')
    meta_path = BUILD / 'engine-build.json'
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in build_engine.SRC_DIR.rglob('*.rs')}
    meta = json.loads(meta_path.read_text(encoding='utf8')) if meta_path.exists() else {}
    bench = BUILD / ('spider_bench.exe' if os.name == 'nt' else 'spider_bench')
    if (meta.get('sources') != sources or not bench.is_file()
            or digest(bench) != meta.get('bench_sha256')):
        meta = build_engine.build(out=BUILD, skip_tests=True)
    return bench, meta, {name: lock['sha256'][name] for name in INPUTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['strong-fast', 'strong-max'], default='strong-max')
    parser.add_argument('--profiles', nargs='+', default=['m0', 'm1-full', 'open2'],
                        choices=['m0', 'm1-full', 'm1-cands', 'm1-budget', 'open2'])
    parser.add_argument('--first', type=int, default=9_600_001)
    parser.add_argument('--count', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--shard-size', type=int, default=64)
    parser.add_argument('--budget-us', type=int)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/cpu-ab')
    args = parser.parse_args()
    if len(set(args.profiles)) != len(args.profiles) or len(args.profiles) < 2:
        parser.error('Select at least two distinct profiles. The first is the baseline.')
    if min(args.count, args.workers, args.shard_size) < 1 or not 0 <= args.first <= 2**64 - args.count:
        parser.error('Invalid count, worker count, shard size or seed range.')
    if args.budget_us is None:
        args.budget_us = 1_500_000 if args.mode == 'strong-max' else 250_000
    if not 50_000 <= args.budget_us <= 10_000_000:
        parser.error('Expected a per-decision budget from 50000 to 10000000 microseconds.')

    bench, meta, inputs = prepare()
    settings = dict(mode=args.mode, first=args.first, workers=args.workers, shard_size=args.shard_size,
                    threads=1, budget_us=args.budget_us, engine=meta, inputs=inputs)
    # Separate incompatible builds and schedules. A longer run can reuse full shards.
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    name = f'{args.mode}-{args.first}-{key}'
    root = args.out.resolve()
    run_dir = root / 'runs' / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf8')
    arms = []
    for profile in args.profiles:
        arm, _ = run_sharded_arm(root, name, profile, 4, args.first, args.count, args.mode, profile,
                                 args.budget_us, args.workers, 1, shard_size=args.shard_size, bench=bench)
        arms.append(arm)
    report = merge_and_verify_arms(root, name, 4, args.first, args.count, arms)
    print('Paired results:', report / 'summary.json')


if __name__ == '__main__':
    main()
