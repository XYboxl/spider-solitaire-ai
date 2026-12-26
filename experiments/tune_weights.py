"""Phase 2 stage-weight & concave-empty optimizer using multi-threaded spider_bench on tune512."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_EXE = ROOT / 'build' / 'Release' / 'spider_bench.exe'


def wilson_95(wins, n):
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


def compare_outcomes(base_bits, cand_bits):
    assert len(base_bits) == len(cand_bits)
    n = len(base_bits)
    b = sum(1 for x, y in zip(base_bits, cand_bits) if x == '0' and y == '1')
    c = sum(1 for x, y in zip(base_bits, cand_bits) if x == '1' and y == '0')
    draws = np.random.default_rng(741).multinomial(n, [b / n, c / n, (n - b - c) / n], size=10000)
    ci = np.quantile((draws[:, 0] - draws[:, 1]) / n, [0.025, 0.975]).tolist()
    return dict(
        n=n,
        cand_only=b,
        base_only=c,
        win_diff=(b - c) / n,
        paired_bootstrap_95=ci,
        mcnemar_p=mcnemar_exact_p(b, c),
    )


def merge_specs(specs):
    entries = []
    seen = {}
    for spec in specs:
        for raw in spec.split(','):
            item = raw.strip()
            if not item:
                continue
            lhs, _ = item.split('=', 1)
            key = lhs.strip()
            if key in seen:
                entries[seen[key]] = item
            else:
                seen[key] = len(entries)
                entries.append(item)
    return ','.join(entries)


def run_eval(first, count, workers, weights, adv_margin, budget_us, cache):
    ckey = f"{first}:{count}:{weights}:{adv_margin:.4f}:{budget_us}"
    if ckey in cache:
        return cache[ckey]
    cmd = [
        str(BENCH_EXE),
        'play',
        '--mode', 'strong-fast',
        '--suits', '4',
        '--first', str(first),
        '--count', str(count),
        '--budget-us', str(budget_us),
        '--threads', '1',
        '--workers', str(workers),
        '--adv-margin', f'{adv_margin:.4f}',
        '--dump-outcomes',
    ]
    if weights:
        cmd.extend(['--weights', weights])
    proc = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    data['weights'] = weights
    data['adv_margin'] = adv_margin
    cache[ckey] = data
    return data


def _local_neighbors(spec, adv_margin):
    neighbors = []
    if 'e1=' in spec or 'etail=' in spec:
        neighbors.append((merge_specs([spec, 'all:e1=130,all:etail=65']), adv_margin))
        neighbors.append((merge_specs([spec, 'all:e1=145,all:etail=55']), adv_margin))
    else:
        neighbors.append((merge_specs([spec, 'all:e1=125,all:e2=103,all:etail=70']), adv_margin))
    if 'early:hidden=' in spec:
        neighbors.append((merge_specs([spec, 'early:hidden=80,early:clear=20']), adv_margin))
    else:
        neighbors.append((merge_specs([spec, 'early:hidden=80,early:dig=8']), adv_margin))
    if abs(adv_margin - 0.04) < 1e-6:
        neighbors.append((spec, 0.03))
    else:
        neighbors.append((spec, 0.04))
    return neighbors[:4]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--suite', type=Path, default=ROOT / 'benchmarks' / 'suite-tune512.json')
    cli.add_argument('--screen-count', type=int, default=256)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--budget-us', type=int, default=250_000)
    cli.add_argument('--out', type=Path, default=ROOT / 'results' / 'phase2-tune512')
    args = cli.parse_args()

    suite = json.loads(args.suite.read_text(encoding='utf8'))
    first = int(suite['first'])
    full_count = int(suite['count'])
    screen_n = min(int(args.screen_count), full_count)

    args.out.mkdir(parents=True, exist_ok=True)
    trials_path = args.out / 'trials.json'
    cache = {}
    if trials_path.is_file():
        saved = json.loads(trials_path.read_text(encoding='utf8'))
        cache = saved.get('cache', {})

    def save(log):
        trials_path.write_text(json.dumps(dict(cache=cache, **log), indent=2) + '\n', encoding='utf8')

    # Stage A: Baseline
    base = run_eval(first, screen_n, args.workers, '', 0.04, args.budget_us, cache)
    print(f"[Stage A] baseline ({screen_n}): {base['wins']}/{screen_n} ({100*base['win_rate']:.2f}%) sets={base['mean_sets']:.3f} game={base['mean_game_s']:.3f}s wall={base['wall_s']:.1f}s", flush=True)

    # Stage B: 12 Individual structural probes
    probes = [
        ('concave_gentle', 'all:e1=120,all:e2=100,all:etail=75', 0.04),
        ('concave_medium', 'all:e1=135,all:e2=105,all:etail=60', 0.04),
        ('concave_sharp', 'all:e1=150,all:e2=110,all:etail=50', 0.04),
        ('concave_endgame', 'all:end_e1=70,all:end_e2=45,all:end_etail=20', 0.04),
        ('deal_flip_30', 'all:deal_flip=30', 0.04),
        ('deal_flip_60', 'all:deal_flip=60', 0.04),
        ('early_uncover', 'early:hidden=85,early:hidden_sq=-6,early:dig=12,early:clear=22,early:off=-13,early:wrong=-5', 0.04),
        ('late_assembly', 'late:same=6,late:run_sq=11,late:ranks=12,late:off=-14,late:wrong=-5,late:king=8', 0.04),
        ('global_dig_same_king', 'all:dig=10,all:same=4,all:king=6', 0.04),
        ('wider_beam', 'all:beam=400,late:beam=500', 0.04),
        ('adv_025', '', 0.025),
        ('adv_060', '', 0.06),
    ]

    stage_b = []
    winners = []
    for name, spec, adv in probes:
        res = run_eval(first, screen_n, args.workers, spec, adv, args.budget_us, cache)
        paired = compare_outcomes(base['outcomes'], res['outcomes'])
        entry = dict(name=name, spec=spec, adv_margin=adv, wins=res['wins'], win_rate=res['win_rate'],
                     mean_sets=res['mean_sets'], mean_game_s=res['mean_game_s'], wall_s=res['wall_s'], paired=paired)
        stage_b.append(entry)
        is_winner = (res['wins'] > base['wins']) or (res['wins'] == base['wins'] and res['mean_sets'] > base['mean_sets'] + 0.05)
        if is_winner and res['mean_game_s'] <= 6.0:
            winners.append(entry)
        print(f"[Stage B] {name:20s}: {res['wins']:3d}/{screen_n} ({100*res['win_rate']:5.2f}%) sets={res['mean_sets']:.3f} +{paired['cand_only']}/-{paired['base_only']} p={paired['mcnemar_p']:.3f} game={res['mean_game_s']:.3f}s wall={res['wall_s']:.1f}s{' *WIN*' if is_winner else ''}", flush=True)
        save(dict(stage_a=base, stage_b=stage_b, stage_c=[], stage_d={}))

    # Stage C: Greedy Composition + Local Refinement
    winners.sort(key=lambda e: (e['wins'], e['mean_sets']), reverse=True)
    best_spec, best_adv, best_res = '', 0.04, base
    stage_c = []
    for w in winners:
        cand_spec = merge_specs([best_spec, w['spec']]) if w['spec'] else best_spec
        cand_adv = w['adv_margin'] if abs(w['adv_margin'] - 0.04) > 1e-6 else best_adv
        if cand_spec == best_spec and abs(cand_adv - best_adv) < 1e-6:
            continue
        res = run_eval(first, screen_n, args.workers, cand_spec, cand_adv, args.budget_us, cache)
        kept = (res['wins'], res['mean_sets']) > (best_res['wins'], best_res['mean_sets']) and res['mean_game_s'] <= 6.0
        paired = compare_outcomes(base['outcomes'], res['outcomes'])
        stage_c.append(dict(step=f"add:{w['name']}", spec=cand_spec, adv_margin=cand_adv, wins=res['wins'],
                            mean_sets=res['mean_sets'], mean_game_s=res['mean_game_s'], kept=kept, paired=paired))
        print(f"[Stage C] add {w['name']:18s}: {res['wins']:3d}/{screen_n} sets={res['mean_sets']:.3f} +{paired['cand_only']}/-{paired['base_only']} game={res['mean_game_s']:.3f}s {'KEPT' if kept else 'DROP'}", flush=True)
        if kept:
            best_spec, best_adv, best_res = cand_spec, cand_adv, res
        save(dict(stage_a=base, stage_b=stage_b, stage_c=stage_c, stage_d={}))

    for idx, (nspec, nadv) in enumerate(_local_neighbors(best_spec, best_adv), 1):
        if nspec == best_spec and abs(nadv - best_adv) < 1e-6:
            continue
        res = run_eval(first, screen_n, args.workers, nspec, nadv, args.budget_us, cache)
        kept = (res['wins'], res['mean_sets']) > (best_res['wins'], best_res['mean_sets']) and res['mean_game_s'] <= 6.0
        paired = compare_outcomes(base['outcomes'], res['outcomes'])
        stage_c.append(dict(step=f"refine:{idx}", spec=nspec, adv_margin=nadv, wins=res['wins'],
                            mean_sets=res['mean_sets'], mean_game_s=res['mean_game_s'], kept=kept, paired=paired))
        print(f"[Stage C] refine #{idx:<11d}: {res['wins']:3d}/{screen_n} sets={res['mean_sets']:.3f} +{paired['cand_only']}/-{paired['base_only']} game={res['mean_game_s']:.3f}s {'KEPT' if kept else 'DROP'}", flush=True)
        if kept:
            best_spec, best_adv, best_res = nspec, nadv, res
        save(dict(stage_a=base, stage_b=stage_b, stage_c=stage_c, stage_d={}))

    # Stage D: Full tune512 confirmation (N=512)
    base512 = run_eval(first, full_count, args.workers, '', 0.04, args.budget_us, cache)
    if best_spec == '' and abs(best_adv - 0.04) < 1e-6:
        cand512 = base512
    else:
        cand512 = run_eval(first, full_count, args.workers, best_spec, best_adv, args.budget_us, cache)
    paired512 = compare_outcomes(base512['outcomes'], cand512['outcomes'])
    ci_b = wilson_95(base512['wins'], full_count)
    ci_c = wilson_95(cand512['wins'], full_count)
    promoted = (
        (paired512['cand_only'] - paired512['base_only'] >= 5)
        and cand512['mean_sets'] > base512['mean_sets']
        and cand512['mean_game_s'] <= 6.0
    )
    stage_d = dict(
        count=full_count,
        base=dict(wins=base512['wins'], win_rate=base512['win_rate'], wilson_95=ci_b, mean_sets=base512['mean_sets'], mean_game_s=base512['mean_game_s']),
        best=dict(spec=best_spec, adv_margin=best_adv, wins=cand512['wins'], win_rate=cand512['win_rate'], wilson_95=ci_c, mean_sets=cand512['mean_sets'], mean_game_s=cand512['mean_game_s']),
        paired=paired512,
        promoted=promoted,
    )
    save(dict(stage_a=base, stage_b=stage_b, stage_c=stage_c, stage_d=stage_d))
    print(
        f"\n[Stage D tune{full_count}] BASE {base512['wins']}/{full_count} ({100*base512['win_rate']:.2f}%) sets={base512['mean_sets']:.3f} vs "
        f"BEST {cand512['wins']}/{full_count} ({100*cand512['win_rate']:.2f}%) sets={cand512['mean_sets']:.3f} | "
        f"+{paired512['cand_only']}/-{paired512['base_only']} ({100*paired512['win_diff']:+.2f}pp, p={paired512['mcnemar_p']:.4g}) promoted={promoted}",
        flush=True,
    )


if __name__ == '__main__':
    main()
