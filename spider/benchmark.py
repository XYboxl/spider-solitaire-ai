"""Paired, reproducible deals. Stores per-deal results and latency summaries."""
import argparse
import ctypes as ct
import csv
import hashlib
import json
import math
from time import perf_counter_ns
from array import array
from collections import Counter
from pathlib import Path
from . import core
from .timing import decision_thread
from .play import play
from .policy import default_target

MASK = (1 << 64) - 1
BASE = {'train': 100_000, 'dev': 1_000_000, 'test': 9_000_000}
ENDINGS = ('win', 'deadlock', 'loop', 'limit', 'invalid')
LIMIT_NS = 20_000_000


def deck_seed(split, index):
    if not 0 <= index < 100_000:
        raise ValueError('deal index outside split')
    # SplitMix64 finalizer is a permutation on 64-bit integers.
    x = BASE[split] + index
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


def latency(times,deadline_ns=LIMIT_NS):
    if not times:
        return {}
    ts = sorted(times)
    return dict(mean_ms=sum(ts) / len(ts) / 1e6, p99_ms=ts[math.ceil(.99 * len(ts))-1] / 1e6,
                max_ms=ts[-1] / 1e6, violations=sum(t>=deadline_ns for t in ts) if deadline_ns is not None else 0)


def acceptance(groups,deadline_ms=20):
    violations=sum(g['step'].get('violations',0) for g in groups)
    measured=sum(round(g['n']*g['mean_steps']) for g in groups)
    return dict(threshold_ms=deadline_ms,comparison='strictly less than' if deadline_ms is not None else 'timing reported',
                measured_steps=measured,violations=violations,passed=bool(measured and not violations))


def paired(rows, suits, base, cand):
    by_route = {r: {row['seed']: int(row['result'] == 'win') for row in rows
                    if row['suits'] == suits and row['route'] == r} for r in (base, cand)}
    keys = sorted(set(by_route[base]) & set(by_route[cand]))
    if not keys:
        return {}
    plus = sum(by_route[cand][k] > by_route[base][k] for k in keys)
    minus = sum(by_route[cand][k] < by_route[base][k] for k in keys)
    # Resample the paired deals (three possible win-differences) as a multinomial.
    import numpy as np
    n = len(keys)
    draws = np.random.default_rng(741).multinomial(n, [plus/n, minus/n, (n-plus-minus)/n], size=10000)
    endpoints = np.quantile((draws[:, 0] - draws[:, 1]) / n, [.025, .975])
    return dict(n=n, model_only=plus, baseline_only=minus, win_difference=(plus-minus)/n,
                paired_bootstrap_95=endpoints.tolist())


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    rows, groups = [], []
    deadline_ns=None if args.deadline_ms is None else args.deadline_ms*1e6
    with (args.out/'deals.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['suits','route','index','seed','result','sets','steps',
            'policy_max_ms','step_max_ms','policy_violations','step_violations','undos'])
        writer.writeheader()
        for suits in args.suits:
            for route in args.routes:
                p_all, s_all, ends = array('Q'), array('Q'), Counter()
                total_sets = 0
                total_undos=0
                game_ms=[]
                budget=args.budget_us if args.budget_us is not None else default_target(route)
                for index in range(args.start, args.start + args.games):
                    seed = index if args.deal_source=='ziegler' else deck_seed(args.split, index)
                    started=perf_counter_ns()
                    samples=[]
                    game=play(seed,suits,args.undo,route,budget,args.limit,samples=samples,
                              deal_source=args.deal_source,stop_on_deadline=False)
                    end,sets,undos=game['end'],game['sets'],game['undos']
                    p=[x[0] for x in samples]
                    s=[x[1] for x in samples]
                    game_ms.append((perf_counter_ns()-started)/1e6)
                    if end == 'invalid':
                        raise RuntimeError(f'illegal policy output at deal {index}')
                    ends[end] += 1
                    p_all.extend(p)
                    s_all.extend(s)
                    total_sets += sets
                    total_undos+=undos
                    row = dict(suits=suits,route=route,index=index,seed=seed,result=end,sets=sets,steps=len(p),undos=undos,
                        policy_max_ms=max(p,default=0)/1e6,step_max_ms=max(s,default=0)/1e6,
                        policy_violations=sum(t>=deadline_ns for t in p) if deadline_ns is not None else 0,
                        step_violations=sum(t>=deadline_ns for t in s) if deadline_ns is not None else 0)
                    rows.append(row)
                    writer.writerow(row)
                    if (index-args.start+1) % 100 == 0:
                        f.flush()
                n = args.games
                group = dict(suits=suits,route=route,model_route=core.selected_route(suits,route),
                    n=n,win_rate=ends['win']/n,mean_sets=total_sets/n,
                    mean_steps=len(s_all)/n,mean_game_ms=sum(game_ms)/n,mean_undos=total_undos/n,
                    deadlock_rate=ends['deadlock']/n,outcomes=dict(ends),
                    policy=latency(p_all,deadline_ns), step=latency(s_all,deadline_ns))
                groups.append(group)
                print(json.dumps(group), flush=True)
    config = {k:v for k,v in vars(args).items() if k != 'out'}
    dll = Path(core.lib._name)
    base_route = args.routes[0]
    result = dict(config=config, dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),groups=groups,
        acceptance=acceptance(groups,args.deadline_ms),
        paired=[dict(suits=s,base=base_route,route=r,**paired(rows,s,base_route,r)) for s in args.suits for r in args.routes[1:]])
    ref_meta = core.ROOT / 'build/Release/ziegler-build.json'
    if ref_meta.is_file():
        result['reference'] = json.loads(ref_meta.read_text(encoding='utf8'))
    eng_meta = core.ROOT / 'build/Release/engine-build.json'
    if eng_meta.is_file():
        result['engine'] = json.loads(eng_meta.read_text(encoding='utf8'))
    (args.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=BASE, default='test')
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--games',type=int,default=1000)
    parser.add_argument('--limit',type=int,default=5000)
    parser.add_argument('--budget-us',type=int)
    parser.add_argument('--deadline-ms',type=float,help='optional end-to-end timing gate')
    parser.add_argument('--deal-source',choices=('local','ziegler'),default='local',
                        help='ziegler uses --start as a literal upstream seed; local uses the named split')
    parser.add_argument('--suits',type=int,nargs='+',choices=(1,2,4),default=[1,2,4])
    parser.add_argument('--routes',type=core.route_number,nargs='+',choices=core.ROUTE_IDS,default=[core.STRONG],
                        metavar=core.ROUTE_USAGE)
    parser.add_argument('--out',type=Path,default=Path('results/current'))
    scheduler=parser.add_mutually_exclusive_group()
    scheduler.add_argument('--above-normal',action='store_true',
                        help='temporarily raise only the decision thread priority on Windows')
    scheduler.add_argument('--games-scheduler',action='store_true',
                           help='temporarily register the decision thread with Windows MMCSS Games')
    parser.add_argument('--undo',action='store_true',help='separate undo-probe game track, undo counts as an action')
    args = parser.parse_args()
    if args.undo and args.out==Path('results/current'):
        args.out=Path('results/undo')
    max_index=2**64 if args.deal_source=='ziegler' else 100_000
    if (not 0<=args.start<args.start+args.games<=max_index or args.limit<=0 or
            (args.budget_us is not None and not 0<args.budget_us<=2_147_483_647) or
            (args.deadline_ms is not None and not 0<args.deadline_ms<math.inf)):
        parser.error('invalid count, range or time budget')
    with decision_thread(args.above_normal,games=args.games_scheduler):
        result=run(args)
    if not result['acceptance']['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
