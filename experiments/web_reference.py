"""Probe the upstream expensive multi-world computer on specified seeds and record all costs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from spider import core
from spider.line_player import reference_opening
from .versus_ziegler import opening_digest


def run(suits,first,count,out,workers=1):
    root=core.ROOT
    lock=json.loads((root/'benchmarks/ziegler-lock.json').read_text())
    model=root/'build/reference'/lock['commit']/'web/static/nets/value.bin'
    binary=root/'build/Release'/('ziegler-web-strong.exe' if os.name=='nt' else 'ziegler-web-strong')
    if hashlib.sha256(model.read_bytes()).hexdigest()!=lock['sha256']['web/static/nets/value.bin']:
        raise ValueError('incorrect upstream value network')
    env={k:v for k,v in os.environ.items() if not k.startswith('S_') and not k.startswith('SPIDER_')}
    env.update(S_THREADS=str(workers),S_NET=str(model))
    proc=subprocess.run([str(binary),str(suits),str(first),str(count)],env=env,check=True,
                        stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8')
    games=[]
    for line in proc.stdout.splitlines():
        fields=line.split()
        if not fields or not fields[0].isdigit(): continue
        if len(fields)!=12: raise ValueError(f'unrecognized computer output: {line}')
        seed,base,won,turns,open_,changed,rolls,values,ms=map(int,fields[:9])
        games.append(dict(seed=seed,suits=suits,upstream_analysis_line_won=bool(base),won=bool(won),turns=turns,
                          contested=open_,changed=changed,world_rollouts=rolls,network_values=values,
                          game_ms=ms,upstream_move_hash=fields[9],deck_sha256=opening_digest(reference_opening(suits,seed))))
    games.sort(key=lambda g:g['seed'])
    if [g['seed'] for g in games]!=list(range(first,first+count)): raise ValueError('missing games')
    out.parent.mkdir(parents=True,exist_ok=True)
    data=dict(commit=lock['commit'],binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),suits=suits,
              model_sha256=lock['sha256']['web/static/nets/value.bin'],workers=workers,games=games,config=proc.stderr.strip(),
              cli_summary=proc.stdout.splitlines()[-1])
    out.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps(games),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--suits',type=int,choices=(1,2,4),default=4)
    cli.add_argument('--first',type=int,default=9_400_001)
    cli.add_argument('--count',type=int,default=1)
    cli.add_argument('--workers',type=int,choices=(1,2),default=1)
    cli.add_argument('--out',type=Path,default=Path('results/ziegler-web-reference.json'))
    a=cli.parse_args()
    if a.count<=0 or not 0<=a.first<a.first+a.count<=2**64: cli.error('invalid seed range')
    run(a.suits,a.first,a.count,a.out,a.workers)
