"""Forward-only play and reversible play share a public observation boundary."""
from . import core


class Game:
    def __init__(self, seed, suits=4, allow_empty=False, undo=False, *, opening=None):
        if opening is not None and (not core.valid(opening) or opening.suits!=suits or opening.allow_empty!=allow_empty):
            raise ValueError('opening does not match game rules')
        self._real = core.initial(seed, suits, allow_empty) if opening is None else opening.copy()
        self.undo_enabled = undo
        self._stack = []
        # Hidden positions are never rearranged by legal forward actions.
        self._table_memory = {}
        self._stock_memory = {}
        self.steps = 0

    @property
    def can_undo(self):
        return self.undo_enabled and bool(self._stack)

    def observation(self):
        obs = core.observe(self._real)
        for (col, depth), card in self._table_memory.items():
            if depth < obs.hidden[col]:
                obs.cards[col][depth] = card
        for slot, card in self._stock_memory.items():
            if slot < obs.stock_n:
                obs.stock[slot] = card
        return obs

    def play(self, move):
        before = self.observation()
        real = core.apply(self._real, move)
        if self.undo_enabled:
            after = core.observe(real)
            for col in range(10):
                if after.hidden[col] < before.hidden[col]:
                    slot = after.hidden[col]
                    self._table_memory[col, slot] = after.cards[col][slot]
                if move.src == -1:
                    if sum(after.done) == sum(before.done) or after.len[col] == before.len[col] + 1:
                        card = after.cards[col][after.len[col] - 1]
                    else:
                        # A deal can complete only by placing an ace on a 2.
                        card = before.cards[col][before.len[col] - 1] // 13 * 13
                    self._stock_memory[before.stock_n - 1 - col] = card
            self._stack.append(self._real)
        self._real = real
        self.steps += 1
        return self.observation()

    def undo(self):
        if not self.can_undo:
            raise ValueError('no available game undo')
        self._real = self._stack.pop()
        self.steps += 1
        return self.observation()

    def probe_move(self):
        """Choose an informative forward move; the caller may undo it once observed."""
        if not self.undo_enabled:
            return None
        board = self.observation()
        for m in core.legal(board):
            if m.src == -1:
                if any(board.stock[i] == core.UNKNOWN for i in range(board.stock_n - 10, board.stock_n)):
                    return m
            elif m.start == board.hidden[m.src] and m.start and board.cards[m.src][m.start - 1] == core.UNKNOWN:
                return m
        return None
