"""Compare the original upstream neural ranker's atomic moves to the archived strong player."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from spider import core
from spider.line_player import reference_opening, verified_model
from .versus_ziegler import opening_digest


MOVE = re.compile(r'Move \{ from: (\d+), to: (\d+), count: (\d+) \}|Deal')
DECISION = re.compile(r'(None|Some\(Deal\)|Some\(Line\(\[(.*)\]\)\)) \(\d+ candidates, chose #\d+\)')
GAME_END = re.compile(r'seed (\d+): (WIN|loss) suits (\d+) decisions (\d+) contested (\d+) overruled (\d+) rollouts (\d+)')
TOTAL = re.compile(r'seed\s+(\d+):\s+(WIN|loss)\s+suits\s+(\d+)\s+moves\s+(\d+)\s+work\s+(\d+)')


def original_traces(proc):
    games = {}
    trace, decisions = [], 0
    for line in proc.stderr.splitlines():
        picked = DECISION.fullmatch(line.strip())
        if picked:
            decisions += 1
            if picked[1] == 'Some(Deal)':
                trace.append(None)
            elif picked[2]:
                moves = list(MOVE.finditer(picked[2]))
                if ', '.join(m[0] for m in moves) != picked[2]:
                    raise ValueError(f'unrecognized upstream move list {picked[2]}')
                trace.extend(None if m[0] == 'Deal' else tuple(map(int, m.groups())) for m in moves)
        end = GAME_END.fullmatch(line.strip())
        if end:
            seed = int(end[1])
            if seed in games or decisions != int(end[4]) or int(end[7]) != 0:
                raise ValueError(f'unexpected decision count or rollouts at {seed}')
            games[seed] = (trace, int(end[6]))
            trace, decisions = [], 0
    if trace or decisions:
        raise ValueError('incomplete upstream trace')
    return games


def run(folder, first, count, out, binary):
    verified = json.loads((folder/'independent-replay.json').read_text())
    meta = json.loads((folder/'summary.json').read_text())
    lock = json.loads((core.ROOT/'benchmarks/ziegler-lock.json').read_text())
    trace_path = folder/'deals.jsonl'
    if (not verified['all_openings_and_outcomes_match'] or
            lock['commit'] != verified['commit'] or lock['commit'] != meta['reference']['commit'] or
            hashlib.sha256(trace_path.read_bytes()).hexdigest() != verified['trace_file_sha256']):
        raise ValueError('local archive failed integrity check')
    expected = {}
    with trace_path.open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            if row['suits'] == 4 and first <= row['seed'] < first+count and row['arm'] == 'ranked':
                expected[row['seed']] = row
    if sorted(expected) != list(range(first, first+count)):
        raise ValueError('local archive does not cover this seed range')

    model = verified_model('vnet/rank.bin')
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith('SPIDER_')}
    env.update(SPIDER_P_NET=str(model), SPIDER_P_FROM='1', SPIDER_P_NET_MARGIN='0.04',
               SPIDER_THREADS='1', SPIDER_P_TRACE='1')
    proc = subprocess.run([str(binary), '4', str(first), str(count)], env=env, check=True,
                          capture_output=True, encoding='utf8')
    upstream = original_traces(proc)
    totals = {int(m[1]): (m[2]=='WIN', int(m[3]), int(m[4])) for line in proc.stdout.splitlines()
              if (m := TOTAL.fullmatch(line.strip()))}
    if upstream.keys() != expected.keys() or totals.keys() != expected.keys():
        raise ValueError('missing ranker results')
    compared = []
    for seed, (trace, overrides) in sorted(upstream.items()):
        row = expected[seed]
        board = reference_opening(4, seed)
        if opening_digest(board) != row['deck_sha256']:
            raise ValueError('deck digest mismatch')
        moves = []
        for atom in trace:
            if atom is None:
                move = core.Move(-1, 0, 0)
            else:
                src, dst, n = atom
                move = core.Move(src, board.len[src]-n, dst)
            board = core.apply(board, move)
            moves.append(list(move))
        won, sets, steps = totals[seed]
        if (won, sets, steps) != (core.won(board), sum(board.done), len(moves)):
            raise ValueError(f'original CLI and C++ replay disagree at {seed}')
        common = next((i for i,(a,b) in enumerate(zip(moves,row['trace'])) if a!=b),
                      min(len(moves),len(row['trace'])))
        compared.append(dict(seed=seed, deck_sha256=row['deck_sha256'], ranker_won=won,
                             strong_won=row['won'], ranker_sets=sets, strong_sets=row['sets'],
                             ranker_steps=steps, strong_steps=row['steps'], ranker_overrides=overrides,
                             strong_overrides=row['ranker_changes'], common_prefix=common,
                             identical=common==steps==row['steps']))
    summary = dict(commit=lock['commit'], binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                   model_sha256=lock['sha256']['vnet/rank.bin'], source_archive=verified['trace_file_sha256'],
                   settings=dict(from_stage=1, net_margin=.04, threads=1, original_rollouts=0),
                   games=count, first=first, ranker_wins=sum(r['ranker_won'] for r in compared),
                   strong_wins=sum(r['strong_won'] for r in compared),
                   identical_traces=sum(r['identical'] for r in compared),
                   ranker_actions_replayed=sum(r['ranker_steps'] for r in compared))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(**summary, deals=compared),indent=2),encoding='utf8')
    print(json.dumps(summary))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive', type=Path, default=core.ROOT/'results/ziegler-holdout')
    cli.add_argument('--first', type=int, default=9_500_001)
    cli.add_argument('--count', type=int, default=32)
    cli.add_argument('--binary', type=Path, default=core.ROOT/'build/Release'/('ziegler-ranker.exe' if os.name=='nt' else 'ziegler-ranker'))
    cli.add_argument('--out', type=Path, default=core.ROOT/'results/ziegler-final/ranker-comparison.json')
    args = cli.parse_args()
    if args.count < 1 or not 0 <= args.first < args.first+args.count <= 2**64:
        cli.error('invalid seed range')
    run(args.archive, args.first, args.count, args.out, args.binary.resolve())
