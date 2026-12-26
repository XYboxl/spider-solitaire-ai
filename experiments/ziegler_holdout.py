"""Resumable paired holdout for the pinned non-peeking player and the production policy."""
import argparse
import collections
import concurrent.futures
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np

from .versus_ziegler import half_interval,opening_digest,run_game
from spider import core
from spider.line_player import reference_opening,reference_game,library as line_library,verified_model
from spider.policy import Policy


def task(args):
    suits,seed,first,cap,limit=args
    opening=reference_opening(suits,seed)
    out=[]
    for arm in (('upstream','ranked') if seed%2 else ('ranked','upstream')):
        start=perf_counter_ns()
        final,trace,steps,think,targets,cached,tiers,work,end,changed=run_game(opening,arm,cap,limit)
        elapsed=(perf_counter_ns()-start)/1e6
        checked=(arm=='upstream' and (seed-first)%50==0)
        if checked:
            actions,truth=reference_game(suits,seed,limit)
            if actions!=trace or core.key(final)!=core.key(truth):
                raise RuntimeError(f'original Rust line diverged at {suits}/{seed}')
        out.append(dict(arm=arm,seed=seed,suits=suits,deck_sha256=opening_digest(opening),
                        won=core.won(final),sets=sum(final.done),steps=len(trace),end=end,game_ms=elapsed,
                        total_think_ms=sum(think),think_calls=len(think),work=work,cached=cached,
                        tiers=dict(tiers),search_targets_ms=sorted(set(targets)),ranker_changes=changed,
                        original_full_game_checked=checked,step_us=[round(t*1000) for t in steps],trace=trace))
    return out


def policy_game(opening, seed, arm, cap, limit):
    board = opening
    history, trace, step_us, reviews = [], [], [], []
    tiers = collections.Counter()
    think_ns = calls = opportunities = cached = changes = 0
    end = 'limit'
    started = perf_counter_ns()
    with Policy(arm, cap) as player:
        for _ in range(limit):
            tick = perf_counter_ns()
            public = core.observe(board)
            if core.won(public):
                end = 'win'
                break
            legal = core.legal(public)
            if not legal:
                end = 'deadlock'
                break
            history.append(core.policy_key(public))
            decision = perf_counter_ns()
            move = player.choose(public, history, core.POLICY_SEED_BASE + len(trace))
            think_ns += perf_counter_ns() - decision
            calls += 1
            stats = player.last
            if not stats.get('cached') and 'tier' in stats:
                tiers[str(stats['tier'])] += 1
            opportunities += stats.get('review_opportunity', 0)
            if stats.get('reviewed'):
                reviews.append(dict(step=len(trace), **{k[7:]: v for k, v in stats.items()
                                                        if k.startswith('review_')}))
            changes += stats.get('changed', 0)
            if move is None:
                end = player.reason or 'give_up'
                break
            if move not in legal:
                raise ValueError(f'illegal {arm} move {move} at seed {seed}')
            cached += stats.get('cached', 0)
            board = core.apply(board, move)
            trace.append(move)
            step_us.append(round((perf_counter_ns() - tick) / 1000))
    elapsed_ms = (perf_counter_ns() - started) / 1e6
    won = core.won(board)
    if not core.valid(board):
        raise ValueError(f'invalid final board at seed {seed}')
    return dict(arm=arm, suits=opening.suits, seed=seed, deck_sha256=opening_digest(opening),
                won=won, sets=sum(board.done), steps=len(trace), end='win' if won else end,
                game_ms=elapsed_ms, total_think_ms=think_ns/1e6, think_calls=calls,
                cached=cached, ranker_changes=changes, step_us=step_us, trace=trace,
                review_opportunities=opportunities, reviews=reviews, tiers=dict(tiers))


def policy_pair(args, challenger):
    suits, seed, _, cap, limit = args
    opening = reference_opening(suits, seed)
    arms = ('strong', challenger) if seed % 2 else (challenger, 'strong')
    return [policy_game(opening, seed, arm, cap, limit) for arm in arms]


def review_summary(rows):
    reviews = [v for row in rows for v in row['reviews']]
    return dict(opportunities=sum(row['review_opportunities'] for row in rows),
                reviews=len(reviews), by_event=dict(collections.Counter(v['event'] for v in reviews)),
                contested=sum(v['choices'] > 1 for v in reviews),
                worlds=sum(v['worlds'] for v in reviews), rollouts=sum(v['rollouts'] for v in reviews),
                six_worlds_or_more=sum(v['worlds'] >= 6 for v in reviews),
                overrides=sum(v['changed'] for v in reviews),
                games_with_override=sum(any(v['changed'] for v in r['reviews']) for r in rows),
                review_time_s=sum(v['elapsed_us'] for v in reviews)/1e6)


def run(manifest,folder):
    spec=json.loads(manifest.read_text(encoding='utf8'))
    arms=spec['arms']
    is_selective=arms==['strong','selective']
    policy_study=is_selective or arms==['strong','wide']
    if (not policy_study and arms!=['upstream','ranked']) or not 1<=spec['workers']<=2:
        raise ValueError('unsupported holdout settings')
    meta=json.loads((core.ROOT/'build/Release/ziegler-build.json').read_text(encoding='utf8'))
    if spec['upstream_commit']!=meta['commit']: raise ValueError('unexpected reference revision')
    model=core.ROOT/'build/reference'/meta['commit']/'vnet/rank.bin'
    identity=dict(spec=spec,reference=meta,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                  local_engine_sha256=hashlib.sha256(Path(core.lib._name).read_bytes()).hexdigest(),
                  python_code_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in
                      [Path(__file__),core.ROOT/'experiments/versus_ziegler.py',core.ROOT/'spider/line_player.py'])).hexdigest())
    if policy_study:
        files = [core.ROOT / name for name in ('spider/policy.py', 'spider/core.py', 'reference/bridge.rs')]
        files.append(Path(line_library()._name))
        identity['planner_inputs'] = {p.relative_to(core.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in files}
    folder.mkdir(parents=True,exist_ok=True)
    identity_file=folder/'run.json'
    recorded=json.loads(identity_file.read_text(encoding='utf8')) if identity_file.is_file() else None
    if recorded is not None and recorded['spec']!=spec:
        raise ValueError('this directory contains a different study schedule')
    summary_file=folder/'summary.json'
    if recorded is not None and summary_file.is_file() and (folder/'deals.jsonl').is_file():
        previous=json.loads(summary_file.read_text(encoding='utf8'))
        expected_schedule=[[x['suits'],x['first'],x['count']] for x in spec['deals']]
        if (previous['schedule']!=expected_schedule or previous['reference']!=recorded['reference'] or
            previous['local_engine_sha256']!=recorded['local_engine_sha256'] or
            previous['model_sha256']!=recorded['model_sha256']):
            raise ValueError('completed result does not match its recorded study')
        subprocess.run(['node',str(core.ROOT/'experiments/verify_ziegler.mjs'),str(folder)],check=True)
        print('Verified completed study:',folder,flush=True)
        return
    if recorded is not None and recorded!=identity:
        raise ValueError('incomplete study uses different sources or binaries; resume it with the recorded build')
    if recorded is None:
        with identity_file.open('x',encoding='utf8') as f: json.dump(identity,f,indent=2)
    journal=folder/'completed'
    journal.mkdir(exist_ok=True)
    schedule=[(x['suits'],x['first'],x['count']) for x in spec['deals']]
    tasks=[(s,i,first,spec['dynamic_max_target_us'],spec['limit']) for s,first,n in schedule for i in range(first,first+n)]
    def pair_path(s,seed): return journal/f'{s}-{seed}.json'
    pending=[a for a in tasks if not pair_path(*a[:2]).exists()]
    if pending:
        play_pair=partial(policy_pair,challenger=arms[1]) if policy_study else task
        with concurrent.futures.ProcessPoolExecutor(max_workers=spec['workers']) as pool:
            for index,rows in enumerate(pool.map(play_pair,pending,chunksize=1),1):
                dest=pair_path(rows[0]['suits'],rows[0]['seed'])
                tmp=dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(rows,separators=(',',':')),encoding='utf8')
                os.replace(tmp,dest)
                if index%(32 if policy_study else 50)==0: print('completed pairs',len(tasks)-len(pending)+index,'/',len(tasks),flush=True)
    groups,pairs=[],[]
    allrows=[]
    with (folder/'deals.jsonl').open('w',encoding='utf8') as out:
        for s,i,*_ in tasks:
            rows=json.loads(pair_path(s,i).read_text(encoding='utf8'))
            if {(r['suits'],r['seed'],r['arm']) for r in rows}!={(s,i,a) for a in spec['arms']} or len(rows)!=2:
                raise ValueError('incorrect journal record')
            if rows[0]['deck_sha256']!=rows[1]['deck_sha256']:
                raise ValueError('paired arms used different openings')
            for row in rows:
                out.write(json.dumps(row,separators=(',',':'))+'\n')
            allrows.extend(rows)
    for s,first,n in schedule:
        indexed={(r['arm'],r['seed']):r for r in allrows if r['suits']==s}
        for arm in spec['arms']:
            rows=[indexed[arm,i] for i in range(first,first+n)]
            ts=np.fromiter((v for r in rows for v in r['step_us']),dtype=np.int64)
            wins=sum(r['won'] for r in rows)
            groups.append(dict(arm=arm,suits=s,games=n,wins=wins,win_rate=wins/n,wilson95=half_interval(wins,n),
                mean_sets=sum(r['sets'] for r in rows)/n,mean_steps=len(ts)/n,mean_game_ms=sum(r['game_ms'] for r in rows)/n,
                mean_think_ms=sum(r['total_think_ms'] for r in rows)/sum(r['think_calls'] for r in rows),
                p99_step_ms=float(np.quantile(ts,.99,method='inverted_cdf'))/1000,max_step_ms=int(ts.max())/1000,
                deadlock_rate=sum(r['end']=='deadlock' for r in rows)/n,endings=dict(collections.Counter(r['end'] for r in rows)),
                cached_steps=sum(r['cached'] for r in rows),ranker_changes=sum(r['ranker_changes'] for r in rows)))
            if is_selective:
                groups[-1]['review'] = review_summary(rows)
            if policy_study:
                tiers=collections.Counter()
                for row in rows: tiers.update(row.get('tiers',{}))
                groups[-1]['search_tiers']=dict(tiers)
        base,challenger=arms
        diffs=np.array([int(indexed[challenger,i]['won'])-int(indexed[base,i]['won']) for i in range(first,first+n)])
        plus,minus=int((diffs>0).sum()),int((diffs<0).sum())
        sample=np.random.default_rng(179).multinomial(n,[plus/n,minus/n,1-(plus+minus)/n],10000)
        pair=dict(suits=s,arm=challenger,only_arm=plus,diff=float(diffs.mean()),
                  paired_bootstrap95=np.quantile((sample[:,0]-sample[:,1])/n,[.025,.975]).tolist())
        if policy_study:
            discordant=plus+minus
            exact=min(1.,2*sum(math.comb(discordant,k) for k in range(min(plus,minus)+1))/2**discordant)
            pair.update(base=base,only_base=minus,exact_mcnemar_p=exact,
                        identical_traces=sum(indexed[base,i]['trace']==indexed[challenger,i]['trace']
                                             for i in range(first,first+n)))
            if not discordant:
                pair['zero_discordance_abs_gain_bound95']=-math.expm1(math.log(.05)/n)
        else:
            pair['only_upstream']=minus
        pairs.append(pair)
    summary=dict(reference=meta,schedule=schedule,groups=groups,pairs=pairs,workers=spec['workers'],
                 local_engine_sha256=identity['local_engine_sha256'],dynamic_max_target_us=spec['dynamic_max_target_us'],
                 model_sha256=identity['model_sha256'],action_limit=spec['limit'])
    temporary=folder/'summary.tmp'
    temporary.write_text(json.dumps(summary,indent=2),encoding='utf8')
    os.replace(temporary,summary_file)
    subprocess.run(['node',str(core.ROOT/'experiments/verify_ziegler.mjs'),str(folder)],check=True)
    print(json.dumps(summary['groups']),flush=True)
    print(json.dumps(pairs),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',type=Path,default=core.ROOT/'benchmarks/ziegler-holdout.json')
    cli.add_argument('--out',type=Path,default=core.ROOT/'results/ziegler-holdout')
    args=cli.parse_args()
    run(args.study,args.out)
