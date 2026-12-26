"""Play one seeded game with a public-knowledge policy; optionally probe with undo."""
import argparse
import json
import math
from time import perf_counter_ns
from . import core
from .game import Game
from .policy import Policy
from .line_player import reference_opening


def play(seed, suits, undo, route=core.STRONG, budget_us=None, limit=5000, *, samples=None,
         deadline_ms=None,deal_source='local',stop_on_deadline=None):
    if stop_on_deadline is False: deadline_ms=None
    if limit<1: raise ValueError('action limit must be positive')
    if deadline_ms is not None and not 0<deadline_ms<math.inf: raise ValueError('deadline must be positive and finite')
    if deal_source not in ('local','ziegler'): raise ValueError('unknown deal source')
    opening=reference_opening(suits,seed) if deal_source=='ziegler' else None
    game=Game(seed,suits,undo=undo,opening=opening)
    with Policy(route,budget_us) as player:
        return _play(game,player,seed,suits,undo,limit,samples,deadline_ms,deal_source)


def _play(game,player,seed,suits,undo,limit,samples,deadline_ms,deal_source):
    history = []
    max_ns = 0
    undos = 0
    pending_undo = False
    think_total=0
    cached=0
    targets=set()
    end = 'limit'
    for i in range(limit):
        begin = perf_counter_ns()
        thinking=begin
        obs = game.observation()
        if core.won(obs):
            end = 'win'
            break
        if pending_undo:
            picked=perf_counter_ns()
            game.undo()
            player.reset()
            pending_undo = False
            undos += 1
        else:
            if not core.legal(obs):
                end = 'deadlock'
                break
            k = core.policy_key(obs)
            if history.count(k) >= 6:
                end = 'loop'
                break
            history.append(k)
            thinking=perf_counter_ns()
            probe = game.probe_move() if undo and i+1 < limit else None
            move=probe
            if move is None:
                move=player.choose(obs,history,core.POLICY_SEED_BASE+i,remembered=undo)
                cached+=int(player.last.get('cached',0))
                if player.last.get('budget_us'): targets.add(player.last['budget_us']/1000)
                if move is None:
                    end=player.reason or 'give_up'
                    finished=perf_counter_ns()
                    think_total+=finished-thinking
                    if deadline_ms is not None and finished-begin>=deadline_ms*1e6: end='deadline'
                    break
            picked=perf_counter_ns()
            game.play(move)
            pending_undo = probe is not None
        elapsed = perf_counter_ns() - begin
        think_total+=picked-thinking
        max_ns = max(elapsed, max_ns)
        if samples is not None: samples.append((picked-thinking,elapsed))
        if deadline_ms is not None and elapsed >= deadline_ms*1e6:
            end = 'deadline'
            break
    board = game.observation()
    if end != 'deadline' and core.won(board):
        end = 'win'
    return dict(mode='undo' if undo else 'strict',seed=seed,suits=suits,route=player.route,deal_source=deal_source,
                model_route=core.selected_route(suits,player.route),think_ms=think_total/1e6,
                cached_steps=cached,search_targets_ms=sorted(targets),deadline_ms=deadline_ms,
                steps=game.steps,sets=sum(board.done),undos=undos,end=end,max_ms=max_ns/1e6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--suits', type=int, choices=(1,2,4), default=4)
    parser.add_argument('--undo', action='store_true')
    parser.add_argument('--route',type=core.route_number,choices=core.ROUTE_IDS,default=core.STRONG,metavar=core.ROUTE_USAGE)
    parser.add_argument('--budget-us',type=int,help='largest target per new plan; strong-max defaults to 1500000, strong-fast/reference to 250000')
    parser.add_argument('--deadline-ms',type=float,help='optional measured end-to-end deadline')
    parser.add_argument('--deal-source',choices=('local','ziegler'),default='local')
    parser.add_argument('--limit', type=int, default=5000)
    result=play(**vars(parser.parse_args()))
    print(json.dumps(result,indent=2))
    if result['end']=='deadline': raise SystemExit(2)
