"""Recompute the release timing gate using the raw per-deal CSV and the loaded DLL."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from spider import core
from spider.benchmark import acceptance,deck_seed


def check_group(g,rows,deadline_ms=20):
    n=len(rows)
    if n!=g['n'] or n<=0: raise ValueError('wrong group size')
    totals=Counter(r['result'] for r in rows)
    if totals!=Counter(g['outcomes']): raise ValueError('endings disagree')
    if any(r['result'] not in ('deadlock','loop','limit','win','give_up') or not 0<=int(r['sets'])<=8
           or (r['result']=='win')!=(int(r['sets'])==8) for r in rows):
        raise ValueError('invalid outcome')
    expected={'win_rate':totals['win']/n,'deadlock_rate':totals['deadlock']/n,
              'mean_steps':sum(int(r['steps']) for r in rows)/n,'mean_sets':sum(int(r['sets']) for r in rows)/n}
    if any(not math.isclose(g[k],v,rel_tol=1e-12,abs_tol=1e-12) for k,v in expected.items()):
        raise ValueError('group means disagree')
    for metric in ('policy','step'):
        maxima=[float(r[metric+'_max_ms']) for r in rows]
        counts=[int(r[metric+'_violations']) for r in rows]
        if any(not math.isfinite(m) or m<0 or not 0<=c<=int(r['steps']) or (deadline_ms is not None and m>=deadline_ms)!=(c>0)
               for r,m,c in zip(rows,maxima,counts)):
            raise ValueError(f'inconsistent {metric} deadline classification')
        reported=g[metric]
        if max(maxima,default=0)!=reported.get('max_ms',0) or sum(counts)!=reported.get('violations',0):
            raise ValueError(f'{metric} maxima or violation counts disagree')


def audit(folder):
    info=json.loads((folder/'summary.json').read_text(encoding='utf8'))
    cfg=info['config']
    with (folder/'deals.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    expected={(s,r,i) for s in cfg['suits'] for r in cfg['routes']
              for i in range(cfg['start'],cfg['start']+cfg['games'])}
    actual={(int(r['suits']),int(r['route']),int(r['index'])) for r in rows}
    if actual!=expected or len(rows)!=len(expected):
        raise ValueError('incomplete or duplicated paired deals')
    def expected_seed(index):
        return index if cfg.get('deal_source')=='ziegler' else deck_seed(cfg['split'],index)
    if any(int(r['seed'])!=expected_seed(int(r['index'])) for r in rows):
        raise ValueError('deal manifest differs')
    deadline=cfg.get('deadline_ms',20)
    gate=acceptance(info['groups'],deadline)
    if gate['measured_steps']!=sum(int(r['steps']) for r in rows):
        raise ValueError('step counts disagree')
    if gate['violations']!=sum(int(r['step_violations']) for r in rows):
        raise ValueError('violation counts disagree')
    keys=[(g['suits'],g['route']) for g in info['groups']]
    if len(set(keys))!=len(keys) or set(keys)!={(s,r) for s in cfg['suits'] for r in cfg['routes']}:
        raise ValueError('missing or duplicated experimental group')
    for g in info['groups']:
        group=[r for r in rows if int(r['suits'])==g['suits'] and int(r['route'])==g['route']]
        check_group(g,group,deadline)
    gate.update(deals=len(rows),max_ms=max(float(r['step_max_ms']) for r in rows),
                matches_loaded_dll=hashlib.sha256(Path(core.lib._name).read_bytes()).hexdigest()==info['dll_sha256'])
    (folder/'acceptance.json').write_text(json.dumps(gate,indent=2),encoding='utf8')
    return gate


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    gate=audit(parser.parse_args().folder)
    print(json.dumps(gate))
    if not gate['passed'] or not gate['matches_loaded_dll']: raise SystemExit(2)
