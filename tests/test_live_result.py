import json
import unittest

import numpy as np
from PIL import Image

from experiments.live_acceptance import fresh, input_outcome, record, replay
from spider import core
from spider.desktop import Controller
from spider.live_classic import LiveClassicReader, win_screen


class LiveResultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=core.ROOT/'results/microsoft-live'
        cls.cfg=json.loads((core.ROOT/'profiles/classic.json').read_text())
        cls.cfg['live_corners']='profiles/classic-live-corners.npz'
        events=[json.loads(row) for row in (folder/'events.jsonl').read_text().splitlines()]
        cls.before,cls.move,_,_=replay(events)
        cls.after=core.apply(cls.before,cls.move)
        cls.frames={}
        for name in ('opening-client','last-client','congratulations','win-screen'):
            with Image.open(folder/(name+'.png')) as src:
                cls.frames[name]=np.array(src.convert('RGB'))

    def test_terminal_screens_are_gated_by_the_rules(self):
        self.assertIsNone(win_screen(self.frames['opening-client']))
        self.assertIsNone(win_screen(self.frames['win-screen']))  # level-up panel
        reader=LiveClassicReader(self.cfg)
        reader.expected=self.after
        self.assertFalse(core.won(reader.read(self.frames['opening-client']).board))
        for name,marker in (('last-client','victory_animation'),('congratulations','congratulations')):
            move,reading=input_outcome(self.cfg,self.before,self.move,self.frames[name])
            self.assertEqual(move,self.move)
            self.assertEqual(reading.terminal_screen,marker)
            self.assertTrue(core.won(reading.board))

    def test_end_of_game_accepts_two_different_animation_frames(self):
        frame=self.frames['last-client']
        other=frame.copy()
        other[260:305,410:465]=255
        frames=iter((frame,other))
        reader=LiveClassicReader(self.cfg)
        reader.expected=self.after
        ctl=Controller(lambda:next(frames),reader,lambda *_:self.fail('unexpected mouse input'))
        self.assertTrue(core.won(ctl.observe().board))

    def test_fresh_and_replay_support_1_2_4_suits(self):
        for suits in (1, 2, 4):
            state = core.observe(core.initial(100 + suits, suits))
            self.assertTrue(fresh(state))
            self.assertTrue(fresh(state, suits))
            wrong = 4 if suits != 4 else 2
            self.assertFalse(fresh(state, wrong))
            events = [dict(type='opening', board=record(state))]
            board, pending, steps, deals = replay(events)
            self.assertEqual(board.suits, suits)
            self.assertIsNone(pending)
            self.assertEqual((steps, deals), (0, 0))

    def test_under_toolbar_column_ignores_toolbar_labels_and_icon_occlusion(self):
        cfg = self.cfg.copy()
        cfg['suits'] = 4
        base = self.frames['opening-client']
        col = 6
        x = cfg['x'][col]
        w, h = cfg['card_width'], cfg['card_height']
        face_y = 123
        face_patch = base[face_y:face_y + h, x:x + w].copy()

        # Stack 21 copies of the real face card at 25px gap down to y = 623 + 107 = 730.
        frame = base.copy()
        n = 21
        step = 25
        for i in range(n):
            y = face_y + i * step
            frame[y:y + h, x:x + w] = face_patch

        # Apply semi-transparent dark toolbar overlay from y = 695 downward, and
        # draw bright white toolbar text over dark green felt below the final card.
        frame[695:730, x:x + w] = (frame[695:730, x:x + w].astype(np.float32) * 0.5).astype(np.uint8)
        frame[730:, x:x + w] = (14, 61, 39)
        frame[744:760, x + 10:x + w - 10:2] = (250, 250, 250)

        reader = LiveClassicReader(cfg)
        backs, rows = reader._column(frame, x, col)
        self.assertEqual(backs, 4)
        self.assertEqual([card for _, card in rows], [3] * n)

        # Corrupt the toolbar overlay region with solid dark/orange icon pixels so
        # the bottom detector stops at y = 696; the fallback sweep must recover it.
        occluded = frame.copy()
        occluded[696:, x:x + w] = (200, 90, 40)
        backs2, rows2 = LiveClassicReader(cfg)._column(occluded, x, col)
        self.assertEqual(backs2, 4)
        self.assertEqual([card for _, card in rows2], [3] * n)

    def test_archived_under_toolbar_live_captures(self):
        cfg = self.cfg.copy()
        for name in ('20261205-165309-508', '20261129-170622-838'):
            folder = core.ROOT / 'results' / 'live-games' / name
            if not (folder / 'events.jsonl').is_file() or not (folder / 'last-client.png').is_file():
                continue
            events = [json.loads(row) for row in (folder / 'events.jsonl').read_text(encoding='utf8').splitlines()]
            board, pending, _, _ = replay(events)
            if pending is None:
                continue
            with Image.open(folder / 'last-client.png') as src:
                frame = np.array(src.convert('RGB'))
            cfg['suits'] = board.suits
            actual, reading = input_outcome(cfg, board, pending, frame)
            self.assertEqual(actual, pending)
            cold = LiveClassicReader(cfg).read(frame)
            self.assertEqual(record(cold.board), record(reading.board))
