"""Persistent policy for simulator, benchmarks and desktop play."""
from . import core
from .engine import DEFAULT_FAST_US, DEFAULT_MAX_US, EnginePlayer
from .line_player import DEFAULT_TARGET_US, LinePlayer, UnsupportedBoard


def default_target(route):
    number = core.route_number(route)
    if number == core.STRONG_MAX:
        return DEFAULT_MAX_US
    if number in (core.STRONG_FAST, core.REFERENCE, core.REFERENCE_RANKED):
        return DEFAULT_FAST_US
    raise ValueError('unknown search route')


def _progress_value(board):
    """Conservative heuristic fallback for non-standard boards (allow_empty / len > 48)."""
    pairs = 0
    for c in range(10):
        for i in range(board.hidden[c] + 1, board.len[c]):
            hi, lo = board.cards[c][i - 1], board.cards[c][i]
            pairs += hi < 52 and lo < 52 and hi // 13 == lo // 13 and hi == lo + 1
    return 150 * sum(board.done) - 11 * sum(board.hidden) + 9 * list(board.len).count(0) + 3 * pairs


def _fallback_move(board, history=()):
    moves = core.legal(board)
    if not moves:
        return None
    visited = set(history)
    best_move = None
    best_score = None
    for mv in moves:
        nxt = core.apply(board, mv)
        non_loop = 1 if core.policy_key(nxt) not in visited else 0
        score = (non_loop, _progress_value(nxt), 1 if mv.src >= 0 else 0)
        if best_score is None or score > best_score:
            best_score = score
            best_move = mv
    return best_move


class Policy:
    def __init__(self, route=core.STRONG, budget_us=None, *, threads=0):
        self.route = core.selected_route(4, route)
        self.budget_us = default_target(self.route) if budget_us is None else int(budget_us)
        if not 0 < self.budget_us <= 2_147_483_647:
            raise ValueError('invalid search time target')
        self.threads = int(threads)
        self.line = None
        self.last = {}
        self.reason = None

    def reset(self):
        if self.line:
            self.line.reset()
        self.last = {}
        self.reason = None

    def close(self):
        if self.line:
            self.line.close()
            self.line = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def choose(self, board, history=(), seed=1, *, remembered=False):
        del seed, remembered
        route = core.selected_route(board.suits, self.route)
        self.reason = None

        if board.allow_empty or max(board.len[:10]) > 48:
            if route in (core.REFERENCE, core.REFERENCE_RANKED):
                raise UnsupportedBoard('upstream supports the standard rules and up to 48 cards per column')
            if self.line:
                self.line.reset()
            self.last = dict(budget_us=self.budget_us, backend='fallback', cached=0)
            mv = _fallback_move(board, history)
            if mv is None:
                self.reason = 'give_up'
            return mv

        if route in (core.STRONG_FAST, core.STRONG_MAX):
            mode = 'strong-fast' if route == core.STRONG_FAST else 'strong-max'
            if (not isinstance(self.line, EnginePlayer)
                    or self.line.suits != board.suits
                    or self.line.threads != self.threads):
                self.close()
                self.line = EnginePlayer(
                    suits=board.suits,
                    mode=mode,
                    target_us=self.budget_us,
                    threads=self.threads,
                )
            move = self.line.choose(board, self.budget_us)
            self.last = dict(self.line.last, backend=mode)
            if move is None:
                self.reason = 'give_up'
            return move

        if not isinstance(self.line, LinePlayer):
            self.close()
            self.line = LinePlayer(dynamic=route == core.REFERENCE_RANKED, ranked=route == core.REFERENCE_RANKED)
        move = self.line.choose(board, self.budget_us)
        backend = 'reference-ranked' if route == core.REFERENCE_RANKED else 'reference'
        self.last = dict(self.line.last, backend=backend)
        if move is None:
            self.reason = 'give_up'
        return move
