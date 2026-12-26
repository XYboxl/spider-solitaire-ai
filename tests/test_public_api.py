import unittest
from spider import core
from spider.game import Game
from spider.benchmark import deck_seed


class PublicApiTest(unittest.TestCase):
    def test_canonical_route_selection_and_validation(self):
        expected = {
            'strong-fast': core.STRONG_FAST,
            'fast': core.STRONG_FAST,
            'strong-max': core.STRONG_MAX,
            'max': core.STRONG_MAX,
            'strong': core.STRONG,
            'auto': core.STRONG_MAX,
            'reference': core.REFERENCE,
            'reference-ranked': core.REFERENCE_RANKED,
        }
        for name, route_id in expected.items():
            for suits in (1, 2, 4):
                self.assertEqual(core.route_number(name), route_id)
                self.assertEqual(core.selected_route(suits, name), route_id)
                self.assertEqual(core.selected_route(suits, route_id), route_id)
        for bad in ('student', 'legacy', 'wide', 0, 5, 99):
            with self.assertRaises(ValueError):
                core.selected_route(4, bad)

    def test_hidden_card_invariance_across_canonical_routes(self):
        obs = core.observe(core.initial(155, 4))
        real_a, real_b = core.sample(obs, 19), core.sample(obs, 71)
        self.assertNotEqual(core.key(real_a), core.key(real_b))
        for route in ('strong-fast', 'reference', 'reference-ranked'):
            self.assertEqual(
                core.decide(real_a, seed=17, route=route, budget_us=100_000),
                core.decide(obs, seed=17, route=route, budget_us=100_000),
            )
            self.assertEqual(
                core.decide(real_b, seed=17, route=route, budget_us=100_000),
                core.decide(obs, seed=17, route=route, budget_us=100_000),
            )

    def test_parallel_steps_agree_with_serial(self):
        boards = [core.initial(i, 2) for i in range(17)]
        moves = [core.legal(b)[0] for b in boards]
        moves[-1] = core.Move(12,0,9)
        result, ok = core.apply_batch(boards,moves,2)
        self.assertEqual(ok,[True]*16+[False])
        for idx in range(16):
            self.assertEqual(core.key(result[idx]),core.key(core.apply(boards[idx],moves[idx])))
        self.assertEqual(bytes(result[-1]),bytes(boards[-1]))

    def test_public_history_is_independent_of_hidden_layout(self):
        obs = core.observe(core.initial(21))
        boards = [core.observe(core.sample(obs, i)) for i in (1, 2)]
        self.assertEqual(core.key(boards[0]), core.key(boards[1]))
        self.assertEqual(
            core.decide(boards[0], seed=58, route='strong-fast', budget_us=100_000),
            core.decide(boards[1], seed=58, route='strong-fast', budget_us=100_000),
        )
        self.assertEqual(
            core.decide(core.sample(obs, 23), seed=17, route='strong-fast', budget_us=100_000),
            core.decide(obs, seed=17, route='strong-fast', budget_us=100_000),
        )

    def test_game_undo_preserves_only_observed_information(self):
        game = Game(11, undo=True)
        before = game.observation()
        move = next(m for m in core.legal(before) if m.src == -1)
        after = game.play(move)
        restored = game.undo()
        self.assertEqual(core.key(core.observe(restored)),core.key(before))
        for col in range(10):
            self.assertEqual(restored.stock[49-col], after.cards[col][after.len[col]-1])
        self.assertTrue(core.valid(restored, public=True))
        self.assertTrue(core.valid(core.sample(restored, 4)))
        self.assertEqual(sum(c != core.UNKNOWN for c in restored.stock[:50]),10)
        with self.assertRaises(ValueError):
            Game(11).undo()

    def test_undo_remembers_revealed_card(self):
        game = Game(17,undo=True)
        before = game.observation()
        move = next(m for m in core.legal(before) if m.src >= 0)
        after = game.play(move)
        restored = game.undo()
        i = int(before.hidden[move.src])-1
        self.assertEqual(restored.cards[move.src][i], after.cards[move.src][i])
        self.assertNotEqual(restored.cards[move.src][i], core.UNKNOWN)
        self.assertTrue(core.valid(core.sample(restored,84)))

    def test_fixed_distinct_splits(self):
        seeds = {deck_seed(split,index) for split in ('train','dev','test') for index in range(1000)}
        self.assertEqual(len(seeds),3000)

    def test_winning_move_and_undo_are_exact(self):
        game=Game(0,1,undo=True)
        board=core.State()
        board.suits=1
        board.done[0]=7
        board.len[0],board.len[1]=12,1
        for i in range(12): board.cards[0][i]=12-i
        board.cards[1][0]=0
        self.assertTrue(core.valid(board))
        game._real=board
        prior=game.observation()
        move=core.Move(1,0,0)
        after=game.play(move)
        self.assertTrue(core.won(after))
        self.assertTrue(core.valid(after))
        self.assertEqual(core.key(game.undo()),core.key(prior))

    def test_gymnasium_entry(self):
        from gymnasium.utils.env_checker import check_env
        from spider.gym_env import SpiderEnv
        env = SpiderEnv()
        check_env(env,skip_render_check=True)
        obs,info = env.reset(seed=8)
        action = int(info['action_mask'].nonzero()[0][0])
        after,reward,ended,truncated,info = env.step(action)
        self.assertTrue(env.observation_space.contains(after))
        self.assertLess(after['stock_n'],obs['stock_n'])

    def test_gym_undo_exposes_only_learned_stock_positions(self):
        from gymnasium.utils.env_checker import check_env
        from spider.gym_env import SpiderEnv,UNDO
        env=SpiderEnv(suits=4,undo=True)
        check_env(env,skip_render_check=True)
        before,info=env.reset(seed=31)
        self.assertEqual(info['action_mask'][UNDO],0)
        dealt,_,_,_,info=env.step(0)
        self.assertEqual(info['action_mask'][UNDO],1)
        back,_,ended,truncated,info=env.step(UNDO)
        self.assertFalse(ended or truncated)
        self.assertEqual(info['action_mask'][UNDO],0)
        self.assertEqual(back['stock_n'],50)
        self.assertTrue((before['cards']==back['cards']).all())
        self.assertTrue((back['known_stock'][:40]==core.UNKNOWN).all())
        for col in range(10):
            self.assertEqual(back['known_stock'][49-col],dealt['cards'][col,dealt['length'][col]-1])


if __name__ == '__main__':
    unittest.main()
