"""Play identical upstream deals and replay every result independently with both rules engines."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from spider import core
from spider.line_player import LinePlayer, UnsupportedBoard, reference_game, reference_opening


def opening_digest(board):
    raw=bytearray([board.suits])
    for c in range(10): raw.extend(board.cards[c][:board.len[c]])
    raw.extend(reversed(board.stock[:board.stock_n]))
    return hashlib.sha256(raw).hexdigest()


def percentile(values,q):
    if not values: return 0.
    return sorted(values)[math.ceil(q*len(values))-1]


def half_interval(wins,n):
    z=1.95996398454
    p=wins/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-half),min(1.,center+half)]


def run_game(board,arm,cap,limit):
    actions,steps,thinking,targets,history=[],[],[],[],[]
    cached=0
    tiers=Counter()
    work=0
    end='limit'
    player=None if arm=='legacy' else LinePlayer(dynamic=arm!='upstream',ranked=arm=='ranked')
    changes=0
    try:
        for i in range(limit):
            start=perf_counter_ns()
            obs=core.observe(board)
            if core.won(obs): end='win';break
            has_moves=core.legal(obs)
            if not has_moves: end='deadlock';break
            t=perf_counter_ns()
            if player:
                try: move=player.choose(obs,cap)
                except UnsupportedBoard:
                    end='unsupported_column';break
                if move is None:
                    thinking.append((perf_counter_ns()-t)/1e6)
                    end='give_up';break
                entry=player.last
                changes+=entry.get('changed',0)
                if entry['cached']: cached+=1
                else:
                    tiers[str(entry['tier'])]+=1
                    work+=entry['work']
                    if entry['budget_us']: targets.append(entry['budget_us']/1000)
            else:
                k=core.policy_key(obs)
                if history.count(k)>=4: end='loop';break
                history.append(k)
                move=core.decide(obs,history,core.POLICY_SEED_BASE+i,core.STRONG_FAST,1000)
            thinking.append((perf_counter_ns()-t)/1e6)
            if move not in has_moves: raise ValueError(f'illegal {arm} move {move}')
            board=core.apply(board,move)
            actions.append(move)
            steps.append((perf_counter_ns()-start)/1e6)
        if core.won(board):end='win'
    finally:
        if player: player.close()
    return board,actions,steps,thinking,targets,cached,tiers,work,end,changes


def compare(folder,schedule,cap,limit,arms=('upstream','adaptive','legacy')):
    folder.mkdir(parents=True,exist_ok=True)
    all_rows,groups=[],[]
    with (folder/'deals.jsonl').open('w',encoding='utf8') as log:
        for suits,first,count in schedule:
            for arm in arms:
                total_steps=[]; total_thinking=[]; total_targets=[]; rows=[]
                for seed in range(first,first+count):
                    opening=reference_opening(suits,seed)
                    start=perf_counter_ns()
                    board,moves,steps,think,targets,cached,tiers,work,end,changes=run_game(opening,arm,cap,limit)
                    elapsed=(perf_counter_ns()-start)/1e6
                    # z_reference runs upstream's original full-game play() and
                    # checks the output with local C++. Verify facade parity too.
                    if arm=='upstream':
                        ref,final=reference_game(suits,seed,limit)
                        if moves!=ref or core.key(board)!=core.key(final):
                            raise ValueError(f'upstream trace mismatch at {suits}/{seed}, streamed={len(moves)} official={len(ref)}')
                    replay=opening
                    for m in moves: replay=core.apply(replay,m)
                    if core.key(replay)!=core.key(board) or not core.valid(board):
                        raise ValueError('local trace verification failed')
                    record=dict(suits=suits,seed=seed,arm=arm,deck_sha256=opening_digest(opening),end=end,
                        won=core.won(board),sets=sum(board.done),steps=len(moves),game_ms=elapsed,
                        total_think_ms=sum(think),p99_step_ms=percentile(steps,.99),max_step_ms=max(steps,default=0),
                        cached=cached,searches=sum(tiers.values()),tiers=dict(tiers),work=work,ranker_changes=changes,
                        target_ms=sorted(set(targets)),trace=moves)
                    log.write(json.dumps(record,separators=(',',':'))+'\n')
                    log.flush()
                    rows.append(record); all_rows.append(record)
                    total_steps.extend(steps);total_thinking.extend(think);total_targets.extend(targets)
                wins=sum(x['won'] for x in rows)
                g=dict(suits=suits,arm=arm,games=count,wins=wins,win_rate=wins/count,wilson95=half_interval(wins,count),
                       mean_sets=sum(x['sets'] for x in rows)/count,mean_steps=len(total_steps)/count,
                       mean_game_ms=sum(x['game_ms'] for x in rows)/count,
                       mean_think_ms=sum(total_thinking)/max(1,len(total_thinking)),p99_step_ms=percentile(total_steps,.99),
                       max_step_ms=max(total_steps,default=0),deadlock_rate=sum(x['end']=='deadlock' for x in rows)/count,
                       endings=dict(Counter(x['end'] for x in rows)),cached_steps=sum(x['cached'] for x in rows),
                       ranker_changes=sum(x['ranker_changes'] for x in rows),
                       search_targets_ms=sorted(set(total_targets)))
                print(json.dumps(g),flush=True);groups.append(g)
    import numpy as np
    pairs=[]
    for suits,first,count in schedule:
        r={(x['seed'],x['arm']):x for x in all_rows if x['suits']==suits}
        for arm in (a for a in arms if a!='upstream'):
            plus=minus=0
            for seed in range(first,first+count):
                u,a=r[seed,'upstream'],r[seed,arm]
                assert a['deck_sha256']==u['deck_sha256']
                plus+=a['won'] and not u['won']; minus+=u['won'] and not a['won']
            draws=np.random.default_rng(991).multinomial(count,[plus/count,minus/count,1-(plus+minus)/count],10000)
            ci=np.quantile((draws[:,0]-draws[:,1])/count,[.025,.975])
            pairs.append(dict(suits=suits,arm=arm,only_arm=plus,only_upstream=minus,
                              diff=(plus-minus)/count,paired_bootstrap95=ci.tolist()))
    obj=dict(reference=json.loads((core.ROOT/'build/Release/ziegler-build.json').read_text()),
             local_engine_sha256=hashlib.sha256(Path(core.lib._name).read_bytes()).hexdigest(),
             dynamic_max_target_us=cap,action_limit=limit,schedule=schedule,groups=groups,pairs=pairs)
    (folder/'summary.json').write_text(json.dumps(obj,indent=2),encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first',type=int,default=9_300_001)
    cli.add_argument('--games',type=int,default=100)
    cli.add_argument('--suits',nargs='+',type=int,choices=[1,2,4],default=[4])
    cli.add_argument('--arms',nargs='+',choices=('upstream','ranked','adaptive','legacy'),default=['upstream','ranked','legacy'])
    cli.add_argument('--max-think-ms',type=float,default=250)
    cli.add_argument('--limit',type=int,default=5000)
    cli.add_argument('--out',type=Path,default=Path('results/ziegler'))
    cli.add_argument('--study',type=Path,help='run the entire predeclared combination of suits and seeds')
    opt=cli.parse_args()
    if opt.study:
        spec=json.loads(opt.study.read_text(encoding='utf8'))
        schedule=[(x['suits'],x['first'],x['count']) for x in spec['deals']]
        if spec['upstream_commit']!=json.loads((core.ROOT/'benchmarks/ziegler-lock.json').read_text())['commit']:
            cli.error('study and installed reference revisions disagree')
        compare(opt.out,schedule,spec['dynamic_max_target_us'],spec['limit'],spec['arms'])
        raise SystemExit(0)
    if opt.games<=0 or opt.limit<=0 or not 1<=opt.max_think_ms*1000<=2_147_483_647 or not 0<=opt.first<opt.first+opt.games<=2**64:
        cli.error('invalid seed range, game count, action limit or target')
    if 'upstream' not in opt.arms or len(set(opt.arms))!=len(opt.arms): cli.error('specify the upstream arm once and distinct comparisons')
    compare(opt.out,[(s,opt.first,opt.games) for s in opt.suits],round(opt.max_think_ms*1000),opt.limit,opt.arms)
