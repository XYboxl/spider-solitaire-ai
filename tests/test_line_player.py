import unittest
from spider import core
from spider.line_player import LinePlayer, reference_game, reference_opening
from spider.policy import Policy


class ReferencePlayerTest(unittest.TestCase):
    def test_public_observation_is_the_only_policy_input(self):
        obs=core.observe(reference_opening(4,42))
        real_a,real_b=core.sample(obs,41),core.sample(obs,82)
        self.assertNotEqual(core.key(real_a),core.key(real_b))
        for dynamic in (True,False):
            with LinePlayer(dynamic) as a,LinePlayer(dynamic) as b:
                self.assertEqual(a.choose(real_a),b.choose(real_b))
                self.assertEqual(a.last['work'],b.last['work'])

    def test_reference_reproduces_the_upstream_full_game(self):
        expected,final=reference_game(4,9187002)
        board=reference_opening(4,9187002)
        with LinePlayer(False) as player:
            for upstream_action in expected:
                move=player.choose(core.observe(board))
                self.assertEqual(move,upstream_action)
                board=core.apply(board,move)
            self.assertIsNone(player.choose(core.observe(board)))
        self.assertEqual(core.key(final),core.key(board))

    def test_late_ranking_ignores_real_stock_and_hidden_order(self):
        opening=reference_opening(4,5111)
        for _ in range(4): opening=core.apply(opening,core.Move(-1,0,0))
        obs=core.observe(opening)
        self.assertEqual(obs.stock_n,10)
        with Policy('reference-ranked') as a,Policy('reference-ranked') as b:
            self.assertEqual(a.choose(core.sample(obs,1)),b.choose(core.sample(obs,2)))
            self.assertEqual(a.last['tier'],5)
            self.assertEqual(a.last['changed'],b.last['changed'])

    def test_dynamic_budget_and_verified_plan_reuse(self):
        board=reference_opening(4,9187001)
        targets=set()
        reused=0
        with Policy('reference-ranked',250_000) as player:
            for _ in range(35):
                move=player.choose(board)
                if move is None: break
                self.assertIn(move,core.legal(board))
                targets.add(player.last['budget_us'])
                reused+=player.last['cached']
                board=core.apply(board,move)
        self.assertGreater(reused,0)
        self.assertGreater(len(targets-{0}),1)

    def test_empty_deal_variant_uses_legal_fallback_and_reference_rejects(self):
        from spider.line_player import UnsupportedBoard
        board=core.initial(442,4,True)
        with Policy('strong-fast') as p:
            self.assertIn(p.choose(board),core.legal(board))
            self.assertEqual(p.last['backend'],'fallback')
        with Policy('reference') as p:
            with self.assertRaises(UnsupportedBoard):
                p.choose(board)
