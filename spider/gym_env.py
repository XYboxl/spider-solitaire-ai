"""Gymnasium Spider with zero-based actions and separate truncation."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from . import core
from .game import Game

UNDO = 1301


# 1 deal action, followed by (source, moved suffix length 1..13, destination).
def encode_move(board, move):
    if move.src < 0:
        return 0
    return 1 + (move.src * 13 + board.len[move.src] - move.start - 1) * 10 + move.dst


def decode_move(board, code):
    if code == 0:
        return core.Move(-1, 0, 0)
    part, dst = divmod(code - 1, 10)
    src, length_minus_one = divmod(part, 13)
    return core.Move(src, board.len[src] - length_minus_one - 1, dst)


class SpiderEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, suits=4, allow_empty=False, max_steps=400, undo=False):
        self.suits, self.allow_empty, self.max_steps = suits, allow_empty, max_steps
        self.undo_enabled=undo
        self.action_space = spaces.Discrete(1302 if undo else 1301)
        fields={
            'cards': spaces.Box(0, 255, (10, 104), np.uint8),
            'length': spaces.Box(0, 104, (10,), np.uint8),
            'hidden': spaces.Box(0, 44, (10,), np.uint8),
            'stock_n': spaces.Discrete(51), 'done': spaces.Box(0, 8, (4,), np.uint8),
            'suits': spaces.Discrete(5), 'allow_empty': spaces.Discrete(2),
        }
        if undo: fields['known_stock']=spaces.Box(0,255,(50,),np.uint8)
        self.observation_space=spaces.Dict(fields)
        self.game = None

    def _output(self, board, actions):
        cards = np.full((10, 104), core.UNKNOWN, dtype=np.uint8)
        for col in range(10):
            cards[col, :board.len[col]] = board.cards[col][:board.len[col]]
        mask = np.zeros(self.action_space.n, dtype=np.int8)
        for action in actions:
            mask[encode_move(board, action)] = 1
        obs=dict(cards=cards, length=np.array(board.len), hidden=np.array(board.hidden),
                 stock_n=int(board.stock_n), done=np.array(board.done), suits=self.suits,
                 allow_empty=int(self.allow_empty))
        if self.undo_enabled:
            known=np.full(50,core.UNKNOWN,np.uint8)
            known[:board.stock_n]=board.stock[:board.stock_n]
            obs['known_stock']=known
            mask[UNDO]=int(self.game.can_undo and not core.won(board))
        return obs,{'action_mask':mask}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        deal_seed = int(self.np_random.bit_generator.random_raw())
        self.game = Game(deal_seed, self.suits, self.allow_empty, undo=self.undo_enabled)
        board = self.game.observation()
        return self._output(board, core.legal(board))

    def step(self, action):
        if self.game is None:
            raise gym.error.ResetNeeded()
        if not self.action_space.contains(action):
            raise ValueError('action outside action space')
        board = self.game.observation()
        # Masked actions are self-loops, also consuming the external step limit.
        try:
            board = self.game.undo() if action==UNDO else self.game.play(decode_move(board,int(action)))
        except ValueError:
            self.game.steps += 1
        actions = core.legal(board)
        win = core.won(board)
        terminated = bool(win or (not actions and not self.game.can_undo))
        truncated = self.game.steps >= self.max_steps and not terminated
        obs, info = self._output(board, actions)
        if terminated or truncated:
            self.game = None
        return obs, float(win), terminated, truncated, info
