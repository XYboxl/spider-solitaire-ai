"""Freeze or verify the standard 3,000 test boards independently of a policy."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from spider import core
from spider.benchmark import deck_seed

ROOT=Path(__file__).resolve().parents[1]
FIELDS=('suits','index','seed','deck_sha256')


def rows():
    for suits in (1,2,4):
        for index in range(1000):
            seed=deck_seed('test',index)
            board=core.initial(seed,suits)
            cards=bytearray([suits])
            for c in range(10):
                cards.extend(board.cards[c][:board.len[c]])
            cards.extend(reversed(board.stock[:board.stock_n]))
            yield dict(suits=str(suits),index=str(index),seed=str(seed),deck_sha256=sha256(cards).hexdigest())


def verify(path):
    with path.open(encoding='ascii',newline='') as f:
        manifest=csv.DictReader(f)
        if tuple(manifest.fieldnames or ())!=FIELDS:
            raise ValueError('invalid manifest header')
        count=0
        for expected in rows():
            if next(manifest,None)!=expected:
                raise ValueError(f"deal diverges at suits={expected['suits']}, index={expected['index']}")
            count+=1
        if next(manifest,None) is not None: raise ValueError('unexpected trailing deals')
    return count


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=ROOT/'benchmarks/test-v1.csv')
    cli.add_argument('--freeze',action='store_true')
    args=cli.parse_args()
    if args.freeze:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('x',encoding='ascii',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows())
    print(f'{verify(args.out)} deck commitments verified')
