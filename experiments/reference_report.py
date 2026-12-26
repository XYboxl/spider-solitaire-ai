"""Export compact per-seed and paired statistics from independently verified holdouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def export(paths,output,web=None):
    output.mkdir(parents=True,exist_ok=True)
    all_pairs=[]
    records=[]
    total_actions=0
    revision=None
    for folder in paths:
        summary=json.loads((folder/'summary.json').read_text(encoding='utf8'))
        verification=json.loads((folder/'independent-replay.json').read_text(encoding='utf8'))
        current_revision=summary['reference']['commit']
        if revision is None: revision=current_revision
        if (not verification['all_openings_and_outcomes_match'] or verification['commit']!=current_revision
                or current_revision!=revision):
            raise ValueError('independent replay failed')
        groups={(g['suits'],g['arm']):g for g in summary['groups']}
        pairs={p['suits']:p for p in summary['pairs'] if p['arm']=='ranked'}
        indexed={}
        digest=hashlib.sha256()
        with (folder/'deals.jsonl').open('rb') as file:
            for line in file:
                digest.update(line)
                row=json.loads(line)
                pair=indexed.setdefault((row['suits'],row['seed']),{})
                if row['arm'] in pair: raise ValueError('duplicate trace')
                pair[row['arm']]=row
        if digest.hexdigest()!=verification['trace_file_sha256'] or verification['verified_deals']!=2*len(indexed):
            raise ValueError('the trace file changed since its independent replay')
        for (s,seed),pair in indexed.items():
            a,b=pair['upstream'],pair['ranked']
            if a['deck_sha256']!=b['deck_sha256']: raise ValueError('different decks')
            all_pairs.append(dict(suits=s,seed=seed,deck_sha256=a['deck_sha256'],
                upstream_win=int(a['won']),strong_win=int(b['won']),upstream_sets=a['sets'],strong_sets=b['sets'],
                upstream_steps=a['steps'],strong_steps=b['steps'],upstream_end=a['end'],strong_end=b['end'],
                upstream_game_ms=round(a['game_ms'],4),strong_game_ms=round(b['game_ms'],4),
                ranked_changes=b['ranker_changes']))
        for s in sorted(pairs):
            a,b=groups[s,'upstream'],groups[s,'ranked']
            records.append(dict(suits=s,games=a['games'],upstream_wins=a['wins'],strong_wins=b['wins'],
                upstream_win_rate=a['win_rate'],strong_win_rate=b['win_rate'],strong_wilson95=b['wilson95'],
                gain=pairs[s]['diff'],paired_ci=pairs[s]['paired_bootstrap95'],
                strong_only=pairs[s]['only_arm'],upstream_only=pairs[s]['only_upstream'],
                strong_mean_sets=b['mean_sets'],strong_mean_steps=b['mean_steps'],
                upstream_mean_game_s=a['mean_game_ms']/1000,strong_mean_game_s=b['mean_game_ms']/1000,
                strong_mean_think_ms=b['mean_think_ms'],strong_p99_step_ms=b['p99_step_ms'],
                strong_max_step_ms=b['max_step_ms'],strong_deadlock_rate=b['deadlock_rate'],
                ranker_changes=b['ranker_changes'],cached_steps=b['cached_steps']))
        total_actions+=verification['verified_atomic_actions']
    if len({(r['suits'],r['seed']) for r in all_pairs})!=len(all_pairs): raise ValueError('duplicate test pair')
    all_pairs.sort(key=lambda r:(r['suits'],r['seed']))
    with (output/'per-seed.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=all_pairs[0].keys())
        writer.writeheader()
        writer.writerows(all_pairs)
    result=dict(upstream_commit=revision,verified_openings=len(all_pairs),
                verified_trajectories=2*len(all_pairs),verified_actions=total_actions,
                suits=sorted(records,key=lambda r:r['suits']))
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    if web:
        raw=json.loads(web.read_text(encoding='utf8'))
        if raw['commit']!=revision: raise ValueError('web reference uses another upstream revision')
        by_deal={(r['suits'],r['seed']):r for r in all_pairs}
        joined=[]
        used=set()
        for game in raw['games']:
            key=game['suits'],game['seed']
            if key in used: raise ValueError('duplicate web comparison deal')
            used.add(key)
            row=by_deal[key]
            if game['deck_sha256']!=row['deck_sha256']: raise ValueError('web reference deal mismatch')
            joined.append(dict(suits=game['suits'],seed=game['seed'],deck_sha256=game['deck_sha256'],web_win=game['won'],
                web_analysis_line_win=game['upstream_analysis_line_won'],
                strong_win=bool(row['strong_win']),line_win=bool(row['upstream_win']),
                web_ms=game['game_ms'],strong_ms=row['strong_game_ms'],line_ms=row['upstream_game_ms'],
                web_world_rollouts=game['world_rollouts'],web_move_hash=game['upstream_move_hash']))
        n=len(joined)
        if n==0: raise ValueError('empty web reference')
        compare=dict(commit=revision,games=n,binary_sha256=raw['binary_sha256'],model_sha256=raw['model_sha256'],
                     wins={arm:sum(r[arm+'_win'] for r in joined) for arm in ('web','strong','line','web_analysis_line')},
                     mean_game_s={arm:sum(r[arm+'_ms'] for r in joined)/(1000*n) for arm in ('web','strong','line')},
                     web_only=sum(r['web_win'] and not r['strong_win'] for r in joined),
                     strong_only=sum(r['strong_win'] and not r['web_win'] for r in joined),deals=joined)
        (output/'web-comparison.json').write_text(json.dumps(compare,indent=2),encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs='+',type=Path)
    cli.add_argument('--out',type=Path,default=Path('results/ziegler-final'))
    cli.add_argument('--web',type=Path,help='join an upstream web-computer probe on matching deck hashes')
    args=cli.parse_args()
    export(args.folders,args.out,args.web)
