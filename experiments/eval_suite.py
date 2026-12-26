"""Paired, resumable suite evaluator with exact replay verification via verify_ziegler.mjs."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from spider import core
from spider.line_player import reference_opening
from spider.policy import Policy, default_target

ROOT = Path(__file__).resolve().parents[1]
VALID_ARMS = ('strong-fast', 'strong-max', 'reference', 'reference-ranked')


def opening_digest(board):
    raw = bytearray([board.suits])
    for c in range(10):
        raw.extend(board.cards[c][:board.len[c]])
    raw.extend(reversed(board.stock[:board.stock_n]))
    return hashlib.sha256(raw).hexdigest()


def wilson_95(wins, n):
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def mcnemar_exact_p(b, c):
    total = b + c
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2 ** total))


def paired_stats(base_rows, cand_rows):
    base_map = {r['seed']: bool(r['won']) for r in base_rows}
    cand_map = {r['seed']: bool(r['won']) for r in cand_rows}
    keys = sorted(set(base_map) & set(cand_map))
    n = len(keys)
    if n == 0:
        return {}
    both_won = sum(1 for k in keys if base_map[k] and cand_map[k])
    both_lost = sum(1 for k in keys if not base_map[k] and not cand_map[k])
    cand_only = sum(1 for k in keys if cand_map[k] and not base_map[k])
    base_only = sum(1 for k in keys if base_map[k] and not cand_map[k])
    draws = np.random.default_rng(741).multinomial(
        n, [cand_only / n, base_only / n, (n - cand_only - base_only) / n], size=10000
    )
    ci = np.quantile((draws[:, 0] - draws[:, 1]) / n, [0.025, 0.975]).tolist()
    return dict(
        n=n,
        both_won=both_won,
        both_lost=both_lost,
        cand_only=cand_only,
        base_only=base_only,
        win_diff=(cand_only - base_only) / n,
        paired_bootstrap_95=ci,
        mcnemar_p=mcnemar_exact_p(cand_only, base_only),
    )


def _play_one(task):
    suits, seed, arm, budget_us, limit, threads = task
    opening = reference_opening(suits, seed)
    board = opening
    history = []
    trace = []
    tiers = collections.Counter()
    think_ns = 0
    calls = 0
    cached = 0
    worlds_total = 0
    rollouts_total = 0
    net_evals_total = 0
    endgame_solved = 0
    pruned_lost = 0
    min_stock = int(board.stock_n)
    min_hidden = sum(int(board.hidden[c]) for c in range(10))
    end = 'limit'

    started = perf_counter_ns()
    with Policy(arm, budget_us, threads=threads) as player:
        for step_idx in range(limit):
            public = core.observe(board)
            min_stock = min(min_stock, int(public.stock_n))
            min_hidden = min(min_hidden, sum(int(public.hidden[c]) for c in range(10)))
            if core.won(public):
                end = 'win'
                break
            legal_moves = core.legal(public)
            if not legal_moves:
                end = 'deadlock'
                break
            pk = core.policy_key(public)
            if history.count(pk) >= 6:
                end = 'loop'
                break
            history.append(pk)

            t0 = perf_counter_ns()
            move = player.choose(public, history, core.POLICY_SEED_BASE + step_idx)
            think_ns += perf_counter_ns() - t0
            calls += 1

            last = player.last
            if last.get('cached'):
                cached += 1
            else:
                tiers[str(last.get('tier', 0))] += 1
                worlds_total += int(last.get('worlds', 0))
                rollouts_total += int(last.get('rollouts', 0))
                net_evals_total += int(last.get('net_evals', 0))
            if last.get('endgame_solved'):
                endgame_solved = 1
            pruned_lost += int(last.get('pruned_lost', 0))

            if move is None:
                end = player.reason or 'give_up'
                break
            if move not in legal_moves:
                raise RuntimeError(f'Illegal move {move} emitted by {arm} on {suits}/{seed} at step {step_idx}')
            trace.append([int(move.src), int(move.start), int(move.dst)])
            board = core.apply(board, move)

    elapsed_ms = (perf_counter_ns() - started) / 1e6
    final_pub = core.observe(board)
    won = bool(core.won(final_pub))
    if won:
        end = 'win'
    return dict(
        arm=arm,
        seed=seed,
        suits=suits,
        deck_sha256=opening_digest(opening),
        won=won,
        sets=sum(int(x) for x in final_pub.done),
        steps=len(trace),
        end=end,
        game_ms=round(elapsed_ms, 3),
        think_ms=round(think_ns / 1e6, 3),
        think_calls=calls,
        cached=cached,
        worlds_total=worlds_total,
        rollouts_total=rollouts_total,
        net_evals_total=net_evals_total,
        endgame_solved=endgame_solved,
        pruned_lost=pruned_lost,
        min_stock_reached=min_stock,
        min_hidden_reached=min_hidden,
        tiers=dict(tiers),
        trace=trace,
    )


def _parse_arm_budgets(spec):
    out = {}
    if not spec:
        return out
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        arm, val = part.split('=', 1)
        arm = arm.strip()
        if arm not in VALID_ARMS:
            raise ValueError(f'unknown arm in --arm-budgets: {arm}')
        out[arm] = int(val)
    return out


def _summarize_group(suits, arm, rows):
    n = len(rows)
    wins = sum(1 for r in rows if r['won'])
    outcomes = collections.Counter(r['end'] for r in rows)
    total_noncached = sum(max(0, r['think_calls'] - r['cached']) for r in rows)
    worlds_sum = sum(r['worlds_total'] for r in rows)
    rollouts_sum = sum(r['rollouts_total'] for r in rows)
    return dict(
        suits=suits,
        arm=arm,
        games=n,
        wins=wins,
        win_rate=wins / n if n else 0.0,
        wilson_95=wilson_95(wins, n),
        mean_sets=sum(r['sets'] for r in rows) / n if n else 0.0,
        mean_steps=sum(r['steps'] for r in rows) / n if n else 0.0,
        mean_game_ms=sum(r['game_ms'] for r in rows) / n if n else 0.0,
        mean_think_ms=sum(r['think_ms'] for r in rows) / n if n else 0.0,
        outcomes=dict(outcomes),
        endgame_solved_games=sum(1 for r in rows if r.get('endgame_solved')),
        pruned_lost_total=sum(r.get('pruned_lost', 0) for r in rows),
        mean_worlds_per_call=(worlds_sum / total_noncached) if total_noncached else 0.0,
        mean_rollouts_per_call=(rollouts_sum / total_noncached) if total_noncached else 0.0,
        stage_survival={
            **{f'stock_le_{s}': sum(1 for r in rows if r['min_stock_reached'] <= s) / n for s in (40, 30, 20, 10, 0)},
            'hidden_0': sum(1 for r in rows if r['min_hidden_reached'] == 0) / n,
        } if n else {},
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--suite', type=Path, required=True)
    cli.add_argument('--arms', nargs='+', choices=VALID_ARMS, required=True)
    cli.add_argument('--budget-us', type=int)
    cli.add_argument('--arm-budgets', type=str, default='')
    cli.add_argument('--threads', type=int, default=0)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--games', type=int)
    cli.add_argument('--profile', type=str, default=None)
    cli.add_argument('--value-net', type=Path, default=None)
    cli.add_argument('--ranker-net', type=Path, default=None)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--skip-verify', action='store_true')
    args = cli.parse_args()

    if args.profile:
        os.environ['SPIDER_ENGINE_PROFILE'] = args.profile
    if args.value_net is not None:
        os.environ['SPIDER_VALUE_NET'] = str(args.value_net.resolve())
    if args.ranker_net is not None:
        os.environ['SPIDER_RANKER_NET'] = str(args.ranker_net.resolve())

    suite = json.loads(args.suite.read_text(encoding='utf8'))
    suits = int(suite['suits'])
    first = int(suite['first'])
    count = int(args.games) if args.games is not None else int(suite['count'])
    limit = int(suite.get('limit', 5000))
    if count <= 0 or count > int(suite['count']):
        raise ValueError(f'invalid --games count {count} for suite with {suite["count"]} deals')

    arm_budgets = _parse_arm_budgets(args.arm_budgets)
    resolved_budgets = {}
    for arm in args.arms:
        if arm in arm_budgets:
            resolved_budgets[arm] = arm_budgets[arm]
        elif args.budget_us is not None:
            resolved_budgets[arm] = int(args.budget_us)
        else:
            resolved_budgets[arm] = default_target(arm)

    args.out.mkdir(parents=True, exist_ok=True)
    deals_path = args.out / 'deals.jsonl'
    existing = {}
    if deals_path.is_file():
        for line in deals_path.read_text(encoding='utf8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            existing[(int(row['suits']), str(row['arm']), int(row['seed']))] = row

    tasks = []
    for idx in range(count):
        seed = first + idx
        order = args.arms if idx % 2 == 0 else list(reversed(args.arms))
        for arm in order:
            key = (suits, arm, seed)
            if key not in existing:
                tasks.append((suits, seed, arm, resolved_budgets[arm], limit, args.threads))

    if tasks:
        with deals_path.open('a', encoding='utf8') as f:
            if args.workers <= 1:
                for i, t in enumerate(tasks, 1):
                    row = _play_one(t)
                    existing[(row['suits'], row['arm'], row['seed'])] = row
                    f.write(json.dumps(row) + '\n')
                    if i % 8 == 0:
                        f.flush()
                        print(f'[{i}/{len(tasks)}] {row["arm"]} seed={row["seed"]} end={row["end"]} sets={row["sets"]} {row["game_ms"]:.0f}ms', flush=True)
            else:
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for i, row in enumerate(pool.map(_play_one, tasks), 1):
                        existing[(row['suits'], row['arm'], row['seed'])] = row
                        f.write(json.dumps(row) + '\n')
                        if i % 8 == 0:
                            f.flush()
                            print(f'[{i}/{len(tasks)}] {row["arm"]} seed={row["seed"]} end={row["end"]} sets={row["sets"]} {row["game_ms"]:.0f}ms', flush=True)

    # Sort deterministic canonical deals.jsonl by seed then arm order
    arm_rank = {a: i for i, a in enumerate(args.arms)}
    valid_seeds = set(range(first, first + count))
    selected_rows = [
        row for (s, arm, seed), row in existing.items()
        if s == suits and arm in arm_rank and seed in valid_seeds
    ]
    selected_rows.sort(key=lambda r: (r['seed'], arm_rank[r['arm']]))
    with deals_path.open('w', encoding='utf8') as f:
        for row in selected_rows:
            f.write(json.dumps(row) + '\n')

    by_arm = {arm: [r for r in selected_rows if r['arm'] == arm] for arm in args.arms}
    groups = [_summarize_group(suits, arm, by_arm[arm]) for arm in args.arms]
    base_arm = args.arms[0]
    paired = [
        dict(base=base_arm, arm=arm, **paired_stats(by_arm[base_arm], by_arm[arm]))
        for arm in args.arms[1:]
    ]

    ref_meta_path = ROOT / 'build' / 'Release' / 'ziegler-build.json'
    eng_meta_path = ROOT / 'build' / 'Release' / 'engine-build.json'
    summary = dict(
        suite=suite['name'],
        schedule=[[suits, first, count]],
        arm_budgets=resolved_budgets,
        threads=args.threads,
        workers=args.workers,
        profile=os.environ.get('SPIDER_ENGINE_PROFILE'),
        value_net=os.environ.get('SPIDER_VALUE_NET'),
        ranker_net=os.environ.get('SPIDER_RANKER_NET'),
        reference=json.loads(ref_meta_path.read_text(encoding='utf8')),
        engine=json.loads(eng_meta_path.read_text(encoding='utf8')),
        groups=groups,
        paired=paired,
    )
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')

    if not args.skip_verify:
        proc = subprocess.run(
            ['node', str(ROOT / 'experiments' / 'verify_ziegler.mjs'), str(args.out)],
            check=True,
            capture_output=True,
            text=True,
        )
        print('VERIFIED:', proc.stdout.strip())

    for g in groups:
        ci = g['wilson_95']
        print(
            f"{g['arm']:18s} {g['wins']:4d}/{g['games']:<4d} "
            f"win={100*g['win_rate']:5.2f}% [{100*ci[0]:5.2f}%, {100*ci[1]:5.2f}%] "
            f"sets={g['mean_sets']:.2f} steps={g['mean_steps']:.1f} "
            f"time={g['mean_game_ms']:.0f}ms endgame={g['endgame_solved_games']} pruned={g['pruned_lost_total']}"
        )
    for p in paired:
        ci = p['paired_bootstrap_95']
        print(
            f"PAIRED {p['arm']} vs {p['base']}: "
            f"+{p['cand_only']} / -{p['base_only']} (diff={100*p['win_diff']:+.2f}pp, "
            f"95%CI=[{100*ci[0]:+.2f}pp, {100*ci[1]:+.2f}pp], McNemar p={p['mcnemar_p']:.4g})"
        )


if __name__ == '__main__':
    main()
