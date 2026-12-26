"""Locate the first differing move in pairs of verified public-policy trajectories."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .versus_ziegler import opening_digest
from spider import core
from spider.line_player import reference_opening


def compare(folder):
    by_game={}
    with (folder/'deals.jsonl').open(encoding='utf8') as file:
        for line in file:
            row=json.loads(line)
            if row['arm'] in ('upstream','ranked'):
                by_game.setdefault((row['suits'],row['seed']),{})[row['arm']]=row
    totals=Counter()
    examples={}
    for (suits,seed),pair in by_game.items():
        ref,candidate=pair['upstream'],pair['ranked']
        if ref['deck_sha256']!=candidate['deck_sha256']:
            raise ValueError('mismatched deal')
        a,b=ref['trace'],candidate['trace']
        common=min(len(a),len(b))
        i=next((j for j in range(common) if a[j]!=b[j]),common)
        if i==len(a)==len(b):
            totals[suits,'identical','same']+=1
            continue
        position=reference_opening(suits,seed)
        if opening_digest(position)!=ref['deck_sha256']: raise ValueError('opening digest mismatch')
        for move in a[:i]: position=core.apply(position,move)
        outcome='same_result'
        if ref['won']!=candidate['won']: outcome='ranked_only' if candidate['won'] else 'upstream_only'
        stage=str(position.stock_n//10)
        totals[suits,stage,outcome]+=1
        key=f'{suits}/{outcome}'
        if outcome!='same_result' and key not in examples:
            examples[key]=dict(seed=seed,suits=suits,atomic_move=i+1,remaining_stock_rows=int(stage),
                hidden_cards=sum(position.hidden),completed_suits=sum(position.done),
                upstream_move=a[i] if i<len(a) else None, ranked_move=b[i] if i<len(b) else None)
    result=dict(groups=[dict(suits=s,first_difference_with_rows_left=k,outcome=o,games=n)
                        for (s,k,o),n in sorted(totals.items())],examples=examples)
    (folder/'first-differences.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    compare(cli.parse_args().folder)
