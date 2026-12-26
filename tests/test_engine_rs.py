import ctypes as ct
import os
import unittest

from spider import core
from spider.engine import CStats, EnginePlayer, _load
from spider.line_player import reference_opening


def _endgame_zero_hidden():
    board = core.State()
    board.suits = 4
    board.stock_n = 0
    for i in range(50):
        board.stock[i] = core.UNKNOWN
    board.done[0] = 2
    board.done[1] = 2
    board.done[2] = 2
    board.done[3] = 1
    # Remaining 13 cards of suit 3 (rank 12 down to 0 -> 51 down to 39)
    col0 = [51, 50, 49, 48, 47, 46, 45, 44]  # K..6
    col1 = [43, 42, 41]                      # 5..3
    col2 = [40, 39]                          # 2, A
    for c, cards in enumerate((col0, col1, col2)):
        board.len[c] = len(cards)
        board.hidden[c] = 0
        for i, v in enumerate(cards):
            board.cards[c][i] = v
    return board


def _endgame_one_hidden_forced():
    board = core.State()
    board.suits = 4
    board.stock_n = 0
    for i in range(50):
        board.stock[i] = core.UNKNOWN
    board.done[0] = 2
    board.done[1] = 2
    board.done[2] = 2
    board.done[3] = 1
    # col0 has hidden K♦ (51) covered by Q♦ (50); moving Q♦ to empty col2 reveals 51,
    # uniquely deduced by card counting from the remaining 103 visible/done cards.
    board.cards[0][0] = 51
    board.cards[0][1] = 50
    board.len[0] = 2
    board.hidden[0] = 1
    tail = [49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39]  # J..A
    board.len[1] = len(tail)
    board.hidden[1] = 0
    for i, v in enumerate(tail):
        board.cards[1][i] = v
    return board


class EngineRsTest(unittest.TestCase):
    def test_ffi_rejects_unmasked_hidden_or_stock_cards(self):
        lib = _load()
        handle = lib.e_new(4, 1, 1)
        self.assertTrue(handle)
        try:
            act = core._Move()
            stats = CStats()

            # Raw unmasked board still contains real hidden cards -> must reject (-2)
            unmasked = core.initial(42, 4)
            rc = lib.e_choose(handle, ct.byref(unmasked), 50_000, ct.byref(act), ct.byref(stats))
            self.assertEqual(rc, -2)

            # Publicly observed board except one unmasked stock card -> must reject (-2)
            bad_stock = core.observe(unmasked)
            bad_stock.stock[0] = 0
            rc2 = lib.e_choose(handle, ct.byref(bad_stock), 50_000, ct.byref(act), ct.byref(stats))
            self.assertEqual(rc2, -2)
        finally:
            lib.e_free(handle)

    def test_hidden_card_invariance_fast_and_max(self):
        obs = core.observe(reference_opening(4, 9187002))
        real_a = core.sample(obs, 19)
        real_b = core.sample(obs, 71)
        self.assertNotEqual(core.key(real_a), core.key(real_b))

        for mode, budget in (('strong-fast', 100_000), ('strong-max', 60_000)):
            with EnginePlayer(4, mode=mode, target_us=budget, threads=1) as pa, \
                 EnginePlayer(4, mode=mode, target_us=budget, threads=1) as pb:
                mv_a = pa.choose(real_a)
                mv_b = pb.choose(real_b)
                self.assertEqual(mv_a, mv_b)
                self.assertIn(mv_a, core.legal(obs))

    def test_m0_and_m1_profiles_play_legally_and_preserve_invariance(self):
        obs = core.observe(reference_opening(2, 9600001))
        real_a = core.sample(obs, 13)
        real_b = core.sample(obs, 29)
        prev = os.environ.get('SPIDER_ENGINE_PROFILE')
        try:
            for prof in ('m0', 'm1-full'):
                os.environ['SPIDER_ENGINE_PROFILE'] = prof
                with EnginePlayer(2, mode='strong-max', target_us=120_000, threads=2) as pa, \
                     EnginePlayer(2, mode='strong-max', target_us=120_000, threads=2) as pb:
                    mv_a = pa.choose(real_a)
                    mv_b = pb.choose(real_b)
                    self.assertEqual(mv_a, mv_b)
                    self.assertIn(mv_a, core.legal(obs))
        finally:
            if prev is None:
                os.environ.pop('SPIDER_ENGINE_PROFILE', None)
            else:
                os.environ['SPIDER_ENGINE_PROFILE'] = prev

    def test_strong_max_runs_multiworld_search(self):
        obs = core.observe(reference_opening(4, 9600001))
        with EnginePlayer(4, mode='strong-max', target_us=250_000, threads=2) as player:
            mv = player.choose(obs)
            self.assertIn(mv, core.legal(obs))
            self.assertGreater(player.last['worlds'], 0)

    def test_zero_hidden_endgame_exact_solver_wins(self):
        board = _endgame_zero_hidden()
        self.assertTrue(core.valid(board))
        with EnginePlayer(4, mode='strong-fast', target_us=250_000, threads=1) as player:
            solved_flag = 0
            for _ in range(10):
                if core.won(board):
                    break
                mv = player.choose(core.observe(board))
                self.assertIsNotNone(mv)
                self.assertIn(mv, core.legal(board))
                solved_flag |= player.last.get('endgame_solved', 0)
                board = core.apply(board, mv)
            self.assertTrue(core.won(board))
            self.assertEqual(solved_flag, 1)

    def test_one_hidden_forced_deduction_wins(self):
        board = _endgame_one_hidden_forced()
        self.assertTrue(core.valid(board))
        with EnginePlayer(4, mode='strong-fast', target_us=250_000, threads=1) as player:
            solved_flag = 0
            for _ in range(15):
                if core.won(board):
                    break
                mv = player.choose(core.observe(board))
                self.assertIsNotNone(mv)
                self.assertIn(mv, core.legal(board))
                solved_flag |= player.last.get('endgame_solved', 0)
                board = core.apply(board, mv)
            self.assertTrue(core.won(board))
            self.assertEqual(solved_flag, 1)

    def test_reset_and_multi_suit_legality(self):
        for suits in (1, 2, 4):
            board = core.initial(123 + suits, suits)
            with EnginePlayer(suits, mode='strong-fast', target_us=80_000, threads=1) as player:
                mv1 = player.choose(board)
                self.assertIn(mv1, core.legal(board))
                board2 = core.apply(board, mv1)
                mv2 = player.choose(board2)
                self.assertIn(mv2, core.legal(board2))
                player.reset()
                mv1_again = player.choose(board)
                self.assertEqual(mv1, mv1_again)


if __name__ == '__main__':
    unittest.main()
