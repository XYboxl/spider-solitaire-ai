"""Resumable Google Colab Pro (200 CU) orchestrator for Spider Solitaire Phase 4 (M0 -> M4)."""
import argparse
import collections
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd, env=None, check=True):
    print('+', ' '.join(str(x) for x in cmd), flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run([str(x) for x in cmd], cwd=str(ROOT), env=merged_env, check=check)


def _bench_bin():
    name = 'spider_bench.exe' if os.name == 'nt' else 'spider_bench'
    return ROOT / 'build' / 'Release' / name


def _wilson_95(wins, n):
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _mcnemar_p(b, c):
    total = b + c
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2 ** total))


def _paired_summary(base_rows, cand_rows):
    bmap = {int(r['seed']): bool(r['won']) for r in base_rows}
    cmap = {int(r['seed']): bool(r['won']) for r in cand_rows}
    keys = sorted(set(bmap) & set(cmap))
    n = len(keys)
    if n == 0:
        return {}
    cand_only = sum(1 for k in keys if cmap[k] and not bmap[k])
    base_only = sum(1 for k in keys if bmap[k] and not cmap[k])
    both_won = sum(1 for k in keys if bmap[k] and cmap[k])
    both_lost = sum(1 for k in keys if not bmap[k] and not cmap[k])
    return dict(
        n=n,
        both_won=both_won,
        both_lost=both_lost,
        cand_only=cand_only,
        base_only=base_only,
        win_diff=(cand_only - base_only) / n,
        mcnemar_p=_mcnemar_p(cand_only, base_only),
    )


def run_sharded_arm(
    drive_dir: Path,
    run_name: str,
    arm_name: str,
    suits: int,
    first: int,
    count: int,
    mode: str,
    profile: str,
    budget_us: int,
    workers: int,
    threads: int,
    shard_size: int = 128,
    value_net: Path = None,
    stop: int = None,
    extra_args: list = None,
    bench: Path = None,
):
    """Run an arm in deterministic shards stored in `drive_dir` for seamless Colab resume."""
    arm_dir = drive_dir / 'runs' / run_name / arm_name
    shards_dir = arm_dir / 'shards'
    shards_dir.mkdir(parents=True, exist_ok=True)
    merged_deals = arm_dir / 'deals.jsonl'

    all_rows = []
    for offset in range(0, count, shard_size):
        s_first = first + offset
        s_count = min(shard_size, count - offset)
        s_dir = shards_dir / f'shard_{s_first}_{s_count}'
        s_deals = s_dir / 'deals.jsonl'
        s_sum = s_dir / 'summary.json'
        done = False
        if s_deals.is_file() and s_sum.is_file():
            lines = [ln for ln in s_deals.read_text(encoding='utf8').splitlines() if ln.strip()]
            if len(lines) == s_count:
                done = True
        if not done:
            tmp_dir = shards_dir / f'.tmp_{s_first}_{s_count}'
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            cmd = [
                bench or _bench_bin(), 'play',
                '--suits', str(suits),
                '--first', str(s_first),
                '--count', str(s_count),
                '--mode', mode,
                '--profile', profile,
                '--budget-us', str(budget_us),
                '--workers', str(workers),
                '--threads', str(threads),
                '--arm', arm_name,
                '--suite-name', f'{run_name}',
                '--dump-dir', str(tmp_dir),
            ]
            if value_net is not None:
                cmd.extend(['--value-net', str(value_net)])
            if stop is not None:
                cmd.extend(['--stop', str(stop)])
            if extra_args:
                cmd.extend(extra_args)
            _run(cmd)
            if s_dir.exists():
                shutil.rmtree(s_dir)
            tmp_dir.rename(s_dir)
            _run(['node', str(ROOT / 'experiments' / 'verify_ziegler.mjs'), str(s_dir)])

        for ln in s_deals.read_text(encoding='utf8').splitlines():
            if ln.strip():
                all_rows.append(json.loads(ln))

    all_rows.sort(key=lambda r: int(r['seed']))
    with merged_deals.open('w', encoding='utf8') as f:
        for r in all_rows:
            f.write(json.dumps(r) + '\n')

    wins = sum(1 for r in all_rows if r['won'])
    lock = json.loads((ROOT / 'benchmarks' / 'ziegler-lock.json').read_text(encoding='utf8'))
    summary = {
        'suite': run_name,
        'schedule': [[suits, first, count]],
        'arm_budgets': {arm_name: budget_us},
        'threads': threads,
        'workers': workers,
        'profile': profile,
        'reference': {'commit': lock['commit']},
        'groups': [{
            'suits': suits,
            'arm': arm_name,
            'games': len(all_rows),
            'wins': wins,
            'win_rate': wins / len(all_rows) if all_rows else 0.0,
            'wilson_95': _wilson_95(wins, len(all_rows)),
            'mean_sets': sum(r['sets'] for r in all_rows) / len(all_rows) if all_rows else 0.0,
            'mean_steps': sum(r['steps'] for r in all_rows) / len(all_rows) if all_rows else 0.0,
            'mean_game_ms': sum(r['game_ms'] for r in all_rows) / len(all_rows) if all_rows else 0.0,
            'mean_think_ms': sum(r['think_ms'] for r in all_rows) / len(all_rows) if all_rows else 0.0,
        }],
        'paired': [],
    }
    (arm_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    _run(['node', str(ROOT / 'experiments' / 'verify_ziegler.mjs'), str(arm_dir)])
    print(f'[VERIFIED] {run_name}/{arm_name}: {wins}/{len(all_rows)} ({100*wins/len(all_rows):.2f}%)', flush=True)
    return arm_dir, all_rows


def merge_and_verify_arms(drive_dir: Path, run_name: str, suits: int, first: int, count: int, arm_dirs: list):
    out_dir = drive_dir / 'runs' / run_name / '_combined'
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_by_arm = {}
    all_rows = []
    groups = []
    arm_budgets = {}
    for ad in arm_dirs:
        s = json.loads((ad / 'summary.json').read_text(encoding='utf8'))
        arm = s['groups'][0]['arm']
        groups.append(s['groups'][0])
        arm_budgets.update(s['arm_budgets'])
        arows = [json.loads(ln) for ln in (ad / 'deals.jsonl').read_text(encoding='utf8').splitlines() if ln.strip()]
        rows_by_arm[arm] = arows
        all_rows.extend(arows)

    arm_order = {g['arm']: idx for idx, g in enumerate(groups)}
    all_rows.sort(key=lambda r: (int(r['seed']), arm_order[r['arm']]))
    with (out_dir / 'deals.jsonl').open('w', encoding='utf8') as f:
        for r in all_rows:
            f.write(json.dumps(r) + '\n')

    base_arm = groups[0]['arm']
    paired = [
        {'base': base_arm, 'arm': g['arm'], **_paired_summary(rows_by_arm[base_arm], rows_by_arm[g['arm']])}
        for g in groups[1:]
    ]
    lock = json.loads((ROOT / 'benchmarks' / 'ziegler-lock.json').read_text(encoding='utf8'))
    summary = {
        'suite': run_name,
        'schedule': [[suits, first, count]],
        'arm_budgets': arm_budgets,
        'reference': {'commit': lock['commit']},
        'groups': groups,
        'paired': paired,
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    _run(['node', str(ROOT / 'experiments' / 'verify_ziegler.mjs'), str(out_dir)])
    for p in paired:
        print(
            f"  PAIRED {p['arm']} vs {p['base']}: +{p['cand_only']}/-{p['base_only']} "
            f"({100*p['win_diff']:+.2f}pp, p={p['mcnemar_p']:.4g})",
            flush=True,
        )
    return out_dir


def run_sharded_collect(
    drive_dir: Path,
    tag: str,
    suits: int,
    first: int,
    count: int,
    mode: str,
    profile: str,
    budget_us: int,
    workers: int,
    q_worlds: int,
    q_prob: float,
    shard_size: int = 1000,
    value_net: Path = None,
):
    out_dir = drive_dir / 'datasets' / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for offset in range(0, count, shard_size):
        s_first = first + offset
        s_count = min(shard_size, count - offset)
        shard_file = out_dir / f's{suits}_{s_first}_{s_count}.jsonl'
        done_flag = out_dir / f's{suits}_{s_first}_{s_count}.done'
        if done_flag.is_file() and shard_file.is_file():
            continue
        tmp_file = out_dir / f'.tmp_s{suits}_{s_first}_{s_count}.jsonl'
        cmd = [
            _bench_bin(), 'collect',
            '--suits', str(suits),
            '--first', str(s_first),
            '--count', str(s_count),
            '--mode', mode,
            '--profile', profile,
            '--budget-us', str(budget_us),
            '--workers', str(workers),
            '--q-worlds', str(q_worlds),
            '--q-prob', str(q_prob),
            '--out', str(tmp_file),
        ]
        if value_net is not None:
            cmd.extend(['--value-net', str(value_net)])
        _run(cmd)
        if shard_file.exists():
            shard_file.unlink()
        tmp_file.rename(shard_file)
        done_flag.write_text('ok\n', encoding='utf8')
    return out_dir


def cmd_bootstrap(args):
    _run([sys.executable, '-m', 'experiments.build_reference'])
    _run([sys.executable, '-m', 'experiments.build_engine'])
    if os.name != 'nt':
        _run([
            'g++', '-std=c++17', '-O3', '-DNDEBUG', '-shared', '-fPIC',
            'native/engine.cpp', 'native/api.cpp', '-Inative',
            '-o', 'build/Release/libspider_native.so',
        ])
    _run([_bench_bin(), 'micro'])
    _run([sys.executable, 'experiments/train_spv4.py', '--numpy-parity-check'])
    if args.workers > 1:
        _run([_bench_bin(), 'play', '--suits', '4', '--first', '9600001', '--count', '32', '--mode', 'strong-fast', '--workers', str(args.workers), '--threads', '1'])


def _parse_suits(spec: str):
    suits = []
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v not in (1, 2, 4):
            raise ValueError(f'Unsupported suit count {v}; expected subset of 1,2,4')
        if v not in suits:
            suits.append(v)
    if not suits:
        raise ValueError('--suits must specify at least one suit in {1,2,4}')
    return suits


def _try_reuse_arm(drive_dir: Path, run_name: str, arm_name: str, expected_games: int):
    arm_dir = drive_dir / 'runs' / run_name / arm_name
    sum_p = arm_dir / 'summary.json'
    deals_p = arm_dir / 'deals.jsonl'
    if sum_p.is_file() and deals_p.is_file():
        s = json.loads(sum_p.read_text(encoding='utf8'))
        if s.get('groups') and s['groups'][0].get('games') == expected_games:
            print(f'[REUSE] Reusing verified {run_name}/{arm_name} ({expected_games} games)', flush=True)
            return arm_dir
    return None


def cmd_m0(args):
    dd = args.drive_dir
    suits_list = args.suits_list

    if 2 in suits_list:
        # 1. 2-suit dev256 strong-max baseline + diagnostic probes (stop=8 vs stop=0)
        a_max, _ = run_sharded_arm(dd, 'm0-2suit-dev256', 'm0-strong-max', 2, 9600001, 256, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=64)
        a_stop0, _ = run_sharded_arm(dd, 'm0-2suit-dev256', 'm0-strong-max-stop0', 2, 9600001, 256, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=64, stop=0)
        merge_and_verify_arms(dd, 'm0-2suit-dev256', 2, 9600001, 256, [a_max, a_stop0])

        # 2. Deferred 2-suit holdout1000 strong-max baseline + 2-suit strong-fast baseline
        a2f, _ = run_sharded_arm(dd, 'm0-2suit-holdout1000', 'strong-fast', 2, 9500001, 1000, 'strong-fast', 'm0', 250_000, args.workers, 1, shard_size=250)
        a2m, _ = run_sharded_arm(dd, 'm0-2suit-holdout1000', 'm0-strong-max', 2, 9500001, 1000, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=125)
        merge_and_verify_arms(dd, 'm0-2suit-holdout1000', 2, 9500001, 1000, [a2f, a2m])

    # 3. Aligned 4-suit and 1-suit holdout1000 strong-max@1.5s baselines
    if 4 in suits_list:
        a4f, _ = run_sharded_arm(dd, 'm0-4suit-holdout1000', 'strong-fast', 4, 9500001, 1000, 'strong-fast', 'm0', 250_000, args.workers, 1, shard_size=250)
        a4m, _ = run_sharded_arm(dd, 'm0-4suit-holdout1000', 'm0-strong-max', 4, 9500001, 1000, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=100)
        merge_and_verify_arms(dd, 'm0-4suit-holdout1000', 4, 9500001, 1000, [a4f, a4m])

    if 1 in suits_list:
        a1f, _ = run_sharded_arm(dd, 'm0-1suit-holdout1000', 'strong-fast', 1, 9500001, 1000, 'strong-fast', 'm0', 250_000, args.workers, 1, shard_size=250)
        a1m, _ = run_sharded_arm(dd, 'm0-1suit-holdout1000', 'm0-strong-max', 1, 9500001, 1000, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=125)
        merge_and_verify_arms(dd, 'm0-1suit-holdout1000', 1, 9500001, 1000, [a1f, a1m])


def cmd_m1(args):
    dd = args.drive_dir
    profiles = ('m0', 'm1-full') if args.fast_track else ('m0', 'm1-cands', 'm1-budget', 'm1-full')
    for suits, name, first, count in [
        (4, 'dev256', 9600001, 256),
        (4, 'tune512', 9100001, 512),
        (2, 'dev256', 9600001, 256),
        (2, 'tune512', 9100001, 512),
        (1, 'dev256', 9600001, 256),
        (1, 'tune512', 9100001, 512),
    ]:
        if suits not in args.suits_list:
            continue
        rname = f'm1-{suits}suit-{name}'
        arms = []
        for prof in profiles:
            ad, _ = run_sharded_arm(dd, rname, f'{prof}-max', suits, first, count, 'strong-max', prof, 1_500_000, args.workers, args.threads, shard_size=128)
            arms.append(ad)
        merge_and_verify_arms(dd, rname, suits, first, count, arms)


def cmd_m2_collect(args):
    dd = args.drive_dir
    qw = 16 if args.fast_track else 32
    for suits, n_fast in ((4, 20000), (2, 15000), (1, 5000)):
        if suits in args.suits_list:
            run_sharded_collect(dd, 'r1/fast', suits, 10000001, n_fast, 'strong-fast', 'm0', 250_000, args.workers, 0, 0.0, shard_size=2000)
    for suits, n_q in ((4, 3000), (2, 1500)):
        if suits in args.suits_list:
            run_sharded_collect(dd, 'r1/q32', suits, 10100001, n_q, 'strong-fast', 'm0', 250_000, args.workers, qw, 0.15, shard_size=500)


def cmd_m2_train(args):
    out = args.drive_dir / 'models' / 'spv4_r1.bin'
    _run([
        sys.executable, 'experiments/train_spv4.py', 'train',
        '--data-dir', str(args.drive_dir / 'datasets' / 'r1'),
        '--out', str(out),
        '--epochs', str(args.epochs),
        '--batch-size', str(args.batch_size),
    ])
    _run([_bench_bin(), 'micro', '--value-net', str(out)])
    _run([_bench_bin(), 'spv4-parity', '--value-net', str(out)])


def cmd_m2_eval(args):
    dd = args.drive_dir
    net = args.model or (dd / 'models' / 'spv4_r1.bin')
    for suits in args.suits_list:
        rname = f'm2-{suits}suit-dev256'
        a_base = _try_reuse_arm(dd, f'abl-{suits}suit-dev256', 'm0-max', 256) or _try_reuse_arm(dd, f'm1-{suits}suit-dev256', 'm0-max', 256)
        if a_base is None:
            a_base, _ = run_sharded_arm(dd, rname, 'm0-max', suits, 9600001, 256, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=128)
        a_v, _ = run_sharded_arm(dd, rname, 'spv4-r1-val', suits, 9600001, 256, 'strong-max', 'm2-value', 1_500_000, args.workers, args.threads, shard_size=128, value_net=net)
        a_j, _ = run_sharded_arm(dd, rname, 'spv4-r1-joint', suits, 9600001, 256, 'strong-max', 'm2-joint', 1_500_000, args.workers, args.threads, shard_size=128, value_net=net)
        a_f0, _ = run_sharded_arm(dd, f'{rname}-fast', 'm0-fast', suits, 9600001, 256, 'strong-fast', 'm0', 250_000, args.workers, 1, shard_size=256)
        a_fj, _ = run_sharded_arm(dd, f'{rname}-fast', 'spv4-r1-fast', suits, 9600001, 256, 'strong-fast', 'm2-joint', 250_000, args.workers, 1, shard_size=256, value_net=net)
        merge_and_verify_arms(dd, rname, suits, 9600001, 256, [a_base, a_v, a_j])
        merge_and_verify_arms(dd, f'{rname}-fast', suits, 9600001, 256, [a_f0, a_fj])


def cmd_m3_collect(args):
    dd = args.drive_dir
    net = args.model or (dd / 'models' / 'spv4_r1.bin')
    if args.fast_track:
        cfg = {4: (2500, 350_000, 16, 0.15), 2: (1500, 350_000, 16, 0.15), 1: (500, 350_000, 0, 0.0)}
    else:
        cfg = {4: (5000, 1_500_000, 32, 0.15), 2: (3500, 1_500_000, 32, 0.15), 1: (500, 1_500_000, 0, 0.0)}
    for suits in args.suits_list:
        n_g, bus, qw, qp = cfg[suits]
        run_sharded_collect(dd, 'r2/onpolicy', suits, 11000001, n_g, 'strong-max', 'm2-joint', bus, args.workers, qw, qp, shard_size=250, value_net=net)


def cmd_m3_train(args):
    dd = args.drive_dir
    out = dd / 'models' / 'spv4_r2.bin'
    init_pt = args.init_checkpoint or (dd / 'models' / 'spv4_r1.pt')
    _run([
        sys.executable, 'experiments/train_spv4.py', 'train',
        '--data-dir', str(dd / 'datasets' / 'r1'),
        '--r2-dir', str(dd / 'datasets' / 'r2'),
        '--r2-weight', '2.0',
        '--init-checkpoint', str(init_pt),
        '--out', str(out),
        '--epochs', str(args.epochs),
        '--batch-size', str(args.batch_size),
    ])
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    reg = {
        'active': 'spv4-r2',
        'models': {
            'spv4-r2': {
                'path': str(out),
                'sha256': sha,
                'format': 'SPV4',
                'profile': 'm2-joint',
            }
        },
    }
    (dd / 'models' / 'phase4-models.json').write_text(json.dumps(reg, indent=2) + '\n', encoding='utf8')
    print(f'SPV4-r2 ready: {out} sha256={sha}', flush=True)


def cmd_m3_eval(args):
    dd = args.drive_dir
    r1 = dd / 'models' / 'spv4_r1.bin'
    r2 = args.model or (dd / 'models' / 'spv4_r2.bin')
    for suits in args.suits_list:
        rname = f'm3-{suits}suit-tune512'
        if args.fast_track:
            a_base = _try_reuse_arm(dd, f'm1-{suits}suit-tune512', 'm0-max', 512)
            if a_base is None:
                a_base, _ = run_sharded_arm(dd, rname, 'm0-max', suits, 9100001, 512, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=128)
            a2v, _ = run_sharded_arm(dd, rname, 'spv4-r2-val', suits, 9100001, 512, 'strong-max', 'm2-value', 1_500_000, args.workers, args.threads, shard_size=128, value_net=r2)
            a2j, _ = run_sharded_arm(dd, rname, 'spv4-r2-joint', suits, 9100001, 512, 'strong-max', 'm2-joint', 1_500_000, args.workers, args.threads, shard_size=128, value_net=r2)
            merge_and_verify_arms(dd, rname, suits, 9100001, 512, [a_base, a2v, a2j])
        else:
            a0, _ = run_sharded_arm(dd, rname, 'm0-max', suits, 9100001, 512, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=128)
            a1, _ = run_sharded_arm(dd, rname, 'spv4-r1-joint', suits, 9100001, 512, 'strong-max', 'm2-joint', 1_500_000, args.workers, args.threads, shard_size=128, value_net=r1)
            a2v, _ = run_sharded_arm(dd, rname, 'spv4-r2-val', suits, 9100001, 512, 'strong-max', 'm2-value', 1_500_000, args.workers, args.threads, shard_size=128, value_net=r2)
            a2j, _ = run_sharded_arm(dd, rname, 'spv4-r2-joint', suits, 9100001, 512, 'strong-max', 'm2-joint', 1_500_000, args.workers, args.threads, shard_size=128, value_net=r2)
            merge_and_verify_arms(dd, rname, suits, 9100001, 512, [a0, a1, a2v, a2j])


def cmd_m4(args):
    dd = args.drive_dir
    if args.model is not None:
        net = args.model
        prof = args.profile
    elif (dd / 'models' / 'spv4_r2.bin').is_file():
        net = dd / 'models' / 'spv4_r2.bin'
        prof = args.profile
    elif (dd / 'models' / 'spv4_r1.bin').is_file():
        net = dd / 'models' / 'spv4_r1.bin'
        prof = args.profile
    else:
        net = None
        prof = 'm0' if args.profile in ('m2-value', 'm2-joint') else args.profile
        print('[INFO] No SPV4 bin found; evaluating m0 search profile with default SPV3 weights', flush=True)

    suites = [
        (4, 'holdout1000', 9500001, 1000),
        (4, 'fresh1000', 9900001, 1000),
        (2, 'holdout1000', 9500001, 1000),
        (1, 'holdout1000', 9500001, 1000),
    ]
    for suits, sname, first, count in suites:
        if suits not in args.suits_list:
            continue
        rname = f'm4-{suits}suit-{sname}'
        a_m0 = _try_reuse_arm(dd, f'm0-{suits}suit-{sname}', 'm0-strong-max', count) if sname == 'holdout1000' else None
        if a_m0 is None:
            a_m0, _ = run_sharded_arm(dd, rname, 'm0-strong-max', suits, first, count, 'strong-max', 'm0', 1_500_000, args.workers, args.threads, shard_size=125)
        a_fast, _ = run_sharded_arm(dd, rname, 'phase4-strong-fast', suits, first, count, 'strong-fast', prof, 250_000, args.workers, 1, shard_size=250, value_net=net)
        a_max, _ = run_sharded_arm(dd, rname, 'phase4-strong-max', suits, first, count, 'strong-max', prof, 1_500_000, args.workers, args.threads, shard_size=125, value_net=net)
        arms = [a_m0, a_fast, a_max]
        if args.with_ultra and suits in (2, 4):
            a_ultra, _ = run_sharded_arm(dd, rname, 'phase4-strong-max-ultra', suits, first, count, 'strong-max', prof, 4_000_000, max(1, args.workers // 2), max(args.threads, 2), shard_size=100, value_net=net)
            arms.append(a_ultra)
        merge_and_verify_arms(dd, rname, suits, first, count, arms)


def cmd_status(args):
    runs_dir = args.drive_dir / 'runs'
    if not runs_dir.is_dir():
        print('No runs yet in', args.drive_dir)
        return
    for d in sorted(runs_dir.iterdir()):
        comb = d / '_combined' / 'summary.json'
        if comb.is_file():
            s = json.loads(comb.read_text(encoding='utf8'))
            print(f'=== {d.name} ===')
            for g in s['groups']:
                print(f"  {g['arm']:24s}: {g['wins']:4d}/{g['games']:<4d} ({100*g['win_rate']:5.2f}%) sets={g['mean_sets']:.3f} game_ms={g['mean_game_ms']:.0f}")
            for p in s.get('paired', []):
                print(f"    vs {p['base']:18s} -> {p['arm']:22s}: +{p['cand_only']}/-{p['base_only']} ({100*p['win_diff']:+.2f}pp, p={p['mcnemar_p']:.4g})")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--drive-dir', type=Path, default=Path('results/phase4-colab'))
    cli.add_argument('--workers', type=int, default=0, help='0 = auto detect os.cpu_count()')
    cli.add_argument('--threads', type=int, default=1)
    cli.add_argument('--suits', type=str, default='4,2,1', help='Comma-separated suit subset, e.g. 4,2,1 or 2')
    cli.add_argument('--fast-track', action='store_true', help='Skip redundant arms, reuse M0/M1 baselines, use q16 and lighter R2')
    sub = cli.add_subparsers(dest='cmd', required=True)

    sub.add_parser('bootstrap')
    sub.add_parser('m0')
    sub.add_parser('m1')
    sub.add_parser('m2-collect')

    p_m2t = sub.add_parser('m2-train')
    p_m2t.add_argument('--epochs', type=int, default=12)
    p_m2t.add_argument('--batch-size', type=int, default=256)

    p_m2e = sub.add_parser('m2-eval')
    p_m2e.add_argument('--model', type=Path, default=None)

    p_m3c = sub.add_parser('m3-collect')
    p_m3c.add_argument('--model', type=Path, default=None)

    p_m3t = sub.add_parser('m3-train')
    p_m3t.add_argument('--epochs', type=int, default=15)
    p_m3t.add_argument('--batch-size', type=int, default=256)
    p_m3t.add_argument('--init-checkpoint', type=Path, default=None)

    p_m3e = sub.add_parser('m3-eval')
    p_m3e.add_argument('--model', type=Path, default=None)

    p_m4 = sub.add_parser('m4')
    p_m4.add_argument('--model', type=Path, default=None)
    p_m4.add_argument('--profile', type=str, default='m2-joint')
    p_m4.add_argument('--with-ultra', action='store_true')

    sub.add_parser('status')

    args = cli.parse_args()
    if args.workers <= 0:
        args.workers = max(1, os.cpu_count() or 8)
    args.suits_list = _parse_suits(args.suits)
    dispatch = {
        'bootstrap': cmd_bootstrap,
        'm0': cmd_m0,
        'm1': cmd_m1,
        'm2-collect': cmd_m2_collect,
        'm2-train': cmd_m2_train,
        'm2-eval': cmd_m2_eval,
        'm3-collect': cmd_m3_collect,
        'm3-train': cmd_m3_train,
        'm3-eval': cmd_m3_eval,
        'm4': cmd_m4,
        'status': cmd_status,
    }
    dispatch[args.cmd](args)


if __name__ == '__main__':
    main()
