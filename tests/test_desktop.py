import unittest
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image, ImageDraw
from spider import core
from spider.desktop import Controller, Deadline, Reader, Reading, Unreadable, WindowsBoard, _glyph, verify


def fixture():
    # All assets here are locally drawn test pixels. No live screenshot is used.
    w,h=440,210
    image=Image.new('RGB',(w,h),(40,135,55))
    d=ImageDraw.Draw(image)
    boxes={'rank':[2,2,11,9], 'suit':[17,2,4,7]}
    cfg=dict(size=[w,h],suits=1,x=[5+43*i for i in range(10)],table_y=[12,135],
             edge_x=1,card_width=34,card_height=50,min_face_gap=10,min_face_height=7,
             min_rank_height=4,stock_probes=[[6+5*i,170] for i in range(5)],
             stock_rgb=[[0,0,160],[25,30,255]],done_slots=[],glyphs={'rank':{},'suit':{}},
             rank_box=boxes['rank'],suit_box=boxes['suit'])
    for rank in range(13):
        tile=Image.new('RGB',(11,9),'white')
        p=ImageDraw.Draw(tile)
        p.line([0,0,0,6],fill='black')
        p.line([0,6,8,6],fill='black')
        for bit in range(4):
            if rank & (1<<bit): p.line([2+bit*2,0,2+bit*2,4],fill='black')
        cfg['glyphs']['rank'][str(rank)]=_glyph(tile).astype(int).ravel().tolist()
    cfg['margin']=.001
    obs=core.observe(core.initial(23,1))
    for c,x in enumerate(cfg['x']):
        y=12
        for _ in range(obs.hidden[c]):
            d.rectangle([x,y,x+30,y+7],fill=(0,10,200))
            d.line([x,y,x+30,y],fill='white')
            y+=8
        d.rectangle([x,y,x+30,y+49],fill='white')
        rank=obs.cards[c][obs.hidden[c]]
        d.line([x+2,y+2,x+2,y+8],fill='black')
        d.line([x+2,y+8,x+10,y+8],fill='black')
        for bit in range(4):
            if rank & (1<<bit): d.line([x+4+bit*2,y+2,x+4+bit*2,y+6],fill='black')
    for pt in cfg['stock_probes']: d.point(tuple(pt),fill=(0,0,220))
    return cfg,np.asarray(image),obs


class DesktopTest(unittest.TestCase):
    def test_read_waits_for_two_matching_public_boards(self):
        a=core.observe(core.initial(1))
        b=core.observe(core.initial(2))
        feed=iter((a,b,b))
        reader=Mock()
        reader.read.side_effect=lambda f:Reading(f,[],[])
        controller=Controller(lambda:next(feed),reader,lambda *_:self.fail('read dispatched input'))
        self.assertEqual(core.key(controller.observe().board),core.key(b))
        self.assertEqual(reader.read.call_count,3)

    def test_failed_drag_does_not_dispatch_a_second_input(self):
        win=WindowsBoard.__new__(WindowsBoard)
        win.p={}
        win.hwnd=10
        win.u=Mock()
        win.bounds=lambda:(0,0,100,100)
        win.u.GetForegroundWindow.return_value=10
        win.u.GetAncestor.return_value=10
        win.u.SetCursorPos.side_effect=(True,True,False)
        with patch('spider.desktop.action_points',return_value=((1,3),(20,40))):
            with self.assertRaisesRegex(OSError,'destination'):
                win.execute(core.Move(0,1,3),None)
        self.assertEqual([c.args[0] for c in win.u.mouse_event.call_args_list],[2,4])

    def test_classic_scaling_uses_client_pixel_coordinates(self):
        from spider.classic import scale_classic_profile
        import json
        cfg=json.loads((core.ROOT/'profiles/classic.json').read_text())
        scaled=scale_classic_profile(cfg,1280,960)
        self.assertEqual(scaled['size'],[1280,960])
        self.assertEqual(scaled['card_width'],100)
        self.assertEqual(scaled['card_height'],134)
        self.assertEqual(scaled['x'][3],round(cfg['x'][3]*1.25))
        self.assertEqual(scaled['deal_point'],[round(k*1.25) for k in cfg['deal_point']])
        self.assertEqual(cfg['size'],[1024,768])
        with self.assertRaises(ValueError): scale_classic_profile(cfg,1280,720)

    def test_repeated_policy_position_is_a_strategy_termination(self):
        board=core.observe(core.initial(25,4))
        class StaticReader:
            def read(self,frame): return Reading(frame,[],[])
        ctl=Controller(lambda:board,StaticReader(),lambda *_:self.fail('unexpected input'),clock=lambda:0)
        ctl.policy_history=[core.policy_key(board)]*4
        result=ctl.step(route='strong-fast')
        self.assertEqual(result['reason'],'loop')
        self.assertTrue(result['terminal'])
        self.assertFalse(result['win'] or result['timing']['input_dispatched'])

    def test_distinct_mss_buffers_detect_a_changed_card_pixel(self):
        cfg,_,_=fixture()
        reader=Reader(cfg)
        bgra=np.full((9,16,4),31,dtype=np.uint8)
        other=bgra.copy()
        left=bgra[:,2:11,2::-1]
        right=other[:,2:11,2::-1]
        self.assertTrue(reader.same_frame(left,right))
        right[8,8,2]=90
        self.assertFalse(reader.same_frame(left,right))

    def test_already_won_has_no_input_and_returns_timing(self):
        board=core.State()
        board.suits=1
        board.done[0]=8
        class FinalReader:
            def read(self,frame):
                return Reading(core.observe(frame),[],[])
        ctl=Controller(lambda:board,FinalReader(),lambda *_:self.fail('unexpected input'),clock=lambda:0)
        result=ctl.step()
        self.assertTrue(result['win'] and result['terminal'])
        self.assertFalse(result['timing']['input_dispatched'])
        self.assertEqual(result['timing']['phase'],'terminal')

    def test_deal_ace_collects_and_exposes_a_hidden_card(self):
        # Give one column K..2 on top of a hidden card; deal the matching
        # ace onto it. All remaining cards are distributed across the other columns.
        board=core.State()
        board.suits=4
        bag=[card for card in range(52) for _ in range(2)]
        column=[38]+list(range(12,0,-1))
        board.len[0]=len(column)
        board.hidden[0]=1
        for i,card in enumerate(column): board.cards[0][i]=card;bag.remove(card)
        bag.remove(0)
        board.stock_n=10
        board.stock[9]=0
        for i in range(9): board.stock[i]=bag.pop()
        for i,card in enumerate(bag):
            c=1+i%9
            board.cards[c][board.len[c]]=card
            board.len[c]+=1
        self.assertTrue(core.valid(board))
        obs=core.observe(board)
        m=core.Move(-1,0,0)
        after=core.observe(core.apply(board,m))
        self.assertEqual(after.done[0],1)
        self.assertEqual(after.hidden[0],0)
        self.assertTrue(verify(obs,m,after))

    def test_pixels_to_board(self):
        cfg,img,obs=fixture()
        read=Reader(cfg).read(img)
        self.assertEqual(core.key(read.board),core.key(obs))
        changed=img.copy()
        changed[170,6]=0
        with self.assertRaises(Unreadable): Reader(cfg).read(changed)

    def test_transition_rejects_plausible_wrong_board(self):
        for suits in (1,2,4):
            real=core.initial(74,suits)
            for i in range(45):
                obs=core.observe(real)
                moves=core.legal(obs)
                if not moves: break
                m=moves[-1] if i%8==0 else moves[i%len(moves)]
                real=core.apply(real,m)
                new=core.observe(real)
                self.assertTrue(verify(obs,m,new))
                self.assertFalse(verify(obs,m,core.observe(core.initial(32,suits))))

    def test_one_action_and_timeout(self):
        real=core.initial(33)
        class Capture:
            def __init__(self): self.board=real;self.clicks=0
            def frame(self): return self.board
            def read(self,b): return Reading(core.observe(b),[],[])
            def execute(self,m,b):
                self.clicks+=1
                self.board=core.apply(self.board,m)
        cap=Capture()
        ctl=Controller(cap.frame,cap,cap.execute,clock=lambda:5)
        result=ctl.step()
        self.assertEqual(cap.clicks,1)
        self.assertTrue(verify(core.observe(real),result['move'],core.observe(cap.board)))
        cap=Capture()
        # Exactly at the boundary after input is a failure. It also leaves the
        # action applied, so the controller must not submit it again.
        ctl=Controller(cap.frame,cap,cap.execute,clock=lambda:20_000_000 if cap.clicks else 0,deadline_ms=20)
        with self.assertRaises(Deadline): ctl.step()
        with self.assertRaises(RuntimeError): ctl.step()
        self.assertEqual(cap.clicks,1)

    def test_longer_move_keeps_real_time_and_sends_input_once(self):
        actual=core.initial(33)
        before=core.observe(actual)
        class Source:
            def __init__(self): self.board=actual; self.inputs=0
            def capture(self): return self.board
            def read(self,b): return Reading(core.observe(b),[],[])
            def execute(self,move,_):
                self.inputs+=1
                self.board=core.apply(self.board,move)
        s=Source()
        ctl=Controller(s.capture,s,s.execute,clock=lambda:125_000_000 if s.inputs else 0)
        result=ctl.step(budget_us=250_000)
        self.assertEqual(s.inputs,1)
        self.assertEqual(result['ms'],125.0)
        self.assertTrue(verify(before,result['move'],core.observe(s.board)))

    def test_changed_board_before_drag_cancels_slow_plan(self):
        first=core.initial(40,1)
        later=core.apply(first,core.Move(-1,0,0))
        # _stable takes two matching readings. The next reading sequence is
        # an independent edit that occurred while the engine was planning.
        frames=iter([first,first,later,later])
        class Source:
            def read(self,b): return Reading(core.observe(b),[],[])
        ctl=Controller(lambda:next(frames),Source(),lambda *_:self.fail('stale input'),clock=lambda:0)
        with self.assertRaisesRegex(Unreadable,'changed while'):
            ctl.step()
        self.assertFalse(ctl.timing['input_dispatched'])


if __name__=='__main__': unittest.main()
