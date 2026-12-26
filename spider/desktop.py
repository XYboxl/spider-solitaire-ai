"""Calibrated Microsoft Spider reader and single-step closed-loop controller."""
import argparse
import ctypes as ct
from ctypes import wintypes
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from . import core
from .timing import decision_thread
from .policy import Policy, default_target
from .vision_native import load_columns


class Unreadable(ValueError):
    pass


def _runs(mask):
    indices = np.flatnonzero(mask)
    return [r for r in np.split(indices, np.where(np.diff(indices) != 1)[0]+1) if len(r)]


def _ink(rgb):
    a = np.asarray(rgb)[:, :, :3].astype(np.int16)
    return (a.max(2) < 145) | ((a[:,:,0] > 125) & (a[:,:,0] > a[:,:,1]+48))


def _corner(rgb):
    return np.asarray(Image.fromarray(_ink(rgb)).resize((13,12),Image.Resampling.NEAREST),dtype=bool)


def _glyph(rgb):
    ink = _ink(rgb)
    y, x = np.nonzero(ink)
    if not len(x):
        raise Unreadable('empty card glyph')
    cropped = ink[y.min():y.max()+1, x.min():x.max()+1]
    return np.asarray(Image.fromarray(cropped).resize((12,14),Image.Resampling.NEAREST),dtype=bool)


class Glyphs:
    def __init__(self, cfg):
        self.bank = {}
        for kind,pairs in cfg['glyphs'].items():
            samples=[]
            labels=[]
            for key, variants in pairs.items():
                images=np.asarray(variants,bool).reshape(-1,14,12)
                samples.extend(images)
                labels.extend([int(key)]*len(images))
            self.bank[kind]=(np.asarray(samples),np.asarray(labels))
        self.max_error = cfg.get('max_error',.12)
        self.margin = cfg.get('margin',.025)
        self.cache = {}
        self.corners={}
        for kind,classes in cfg.get('corners',{}).items():
            masks,labels=[],[]
            for label,variants in classes.items():
                images=np.asarray(variants,bool).reshape(-1,12,13)
                masks.extend(images)
                labels.extend([int(label)]*len(images))
            self.corners[kind]=(np.asarray(masks),np.asarray(labels))

    def classify(self, kind, crop):
        return self.match(kind,crop)[0]

    def match(self,kind,crop):
        key=kind,crop.shape,crop.tobytes()
        if key in self.cache:
            hit=self.cache[key]
            if hit is None: raise Unreadable(f'ambiguous {kind}')
            return hit
        if len(self.cache)>=2048: self.cache.clear()
        self.cache[key]=None
        g = _glyph(crop)
        bank, labels = self.bank[kind]
        if not len(labels): raise Unreadable(f'no {kind} examples')
        residual=(bank!=g).mean(axis=(1,2))
        i=int(np.argmin(residual))
        second=residual[labels!=labels[i]]
        if residual[i] > self.max_error or (len(second) and second.min()-residual[i]<self.margin):
            raise Unreadable(f'ambiguous {kind}')
        self.cache[key]=int(labels[i]),float(residual[i])
        return self.cache[key]

    def exposed(self,kind,crop,visible,known):
        if visible>=crop.shape[0]: return self.match(kind,crop)
        sampled=(2*np.arange(12)+1)*crop.shape[0]//24
        height=int(np.sum(sampled<visible))
        if not height or kind not in self.corners:
            if known is None: raise Unreadable('covered glyph has no earlier observation')
            return known,0.
        ink=_corner(crop)[:height]
        masks,labels=self.corners[kind]
        matches=(masks[:,:height]!=ink).sum(axis=(1,2))
        if kind=='suit' and ink.any():
            pixels=crop[:max(0,visible)].astype(np.int16)
            red=np.any((pixels[:,:,0]>125)&(pixels[:,:,0]>pixels[:,:,1]+48))
            matches=np.where(labels%2==int(red),matches,10000)
        errors=np.full(13,10000)
        np.minimum.at(errors,labels,matches)
        top=int(np.argmin(errors))
        area=height*13
        if errors[top]>max(1,.10*area): raise Unreadable('inconsistent exposed glyph')
        if known is not None and errors[known]==errors[top]: return known,errors[top]/area
        best=errors[top]
        errors[top]=10000
        if errors.min()-best<max(1,.018*area): raise Unreadable('ambiguous exposed glyph')
        return top,best/area


@dataclass
class Reading:
    board: core.State
    rows: list
    centers: list
    terminal_screen: str | None = None


def _tile(rgb, x, y, box):
    dx,dy,w,h=box
    crop=rgb[y+dy:y+dy+h,x+dx:x+dx+w]
    if crop.shape[:2]!=(h,w):
        raise Unreadable('card glyph outside calibrated area')
    return crop


class Reader:
    """Coordinates are client pixels. Row detection uses the white card interior
    and the bright border of card backs. Layout and theme are profile data."""
    def __init__(self, cfg):
        self.cfg, self.glyphs = cfg, Glyphs(cfg)
        if (len(cfg['x'])!=10 or cfg['suits'] not in (1,2,4) or
                not 0<=cfg['table_y'][0]<cfg['table_y'][1]<=cfg['size'][1] or
                any(x<0 or x+cfg['card_width']>cfg['size'][0] for x in cfg['x'])):
            raise ValueError('invalid Spider profile geometry')
        self._columns={}
        self.expected=None
        self.native=load_columns(cfg,self.glyphs)

    def _faces(self,rgb,x,first,last,col,backs):
        p=self.cfg
        distance=last-first
        if distance < -3: raise Unreadable('invalid card height')
        if abs(distance)<=3:
            counts=[1]
        else:
            min_gap=p.get('min_face_gap',13)
            max_gap=p.get('max_face_gap',35)
            first_count=1+max(1,(distance-2+max_gap-1)//max_gap)
            last_count=1+(distance+2)//min_gap
            counts=range(first_count,last_count+1)
        solutions=[]
        known_count=(self.expected.len[col]-backs if self.expected is not None and
                     self.expected.hidden[col]==backs else -1)
        options=[(n,False) for n in counts]
        if known_count>0 and ((known_count==1 and abs(distance)<=3) or
                              (known_count>1 and distance>=known_count-1)):
            options.insert(0,(known_count,True))
        for count,prior in options:
            ys=[first] if count==1 else [first+round(distance*i/(count-1)) for i in range(count)]
            rows=[]
            cost=0
            try:
                for row,y in enumerate(ys):
                    known=None
                    if (self.expected is not None and self.expected.hidden[col]==backs
                            and self.expected.len[col]==backs+count):
                        card=self.expected.cards[col][backs+row]
                        if card!=core.UNKNOWN: known=card
                    exposed=ys[row+1]-y if row+1<count else p['card_height']
                    rank,err=self.glyphs.exposed('rank',_tile(rgb,x,y,p['rank_box']),
                                                 exposed-p['rank_box'][1],None if known is None else known%13)
                    cost+=err
                    suit=0
                    if p['suits']!=1:
                        suit,err=self.glyphs.exposed('suit',_tile(rgb,x,y,p['suit_box']),
                                                     exposed-p['suit_box'][1],None if known is None else known//13)
                        cost+=err
                    card=suit*13+rank
                    if prior and known is not None and card!=known:
                        raise Unreadable('changed visible card')
                    rows.append((int(y),card))
            except Unreadable: continue
            if prior: return rows
            solutions.append((cost/count,rows))
        if not solutions: raise Unreadable('no consistent face positions')
        solutions.sort(key=lambda s:s[0])
        if len(solutions)>1 and solutions[1][0]-solutions[0][0]<.008:
            raise Unreadable('ambiguous stack spacing')
        return solutions[0][1]

    def _column(self,rgb,x,col):
        p=self.cfg
        lo,hi=p['table_y']
        tile=rgb[lo:hi,x:x+p['card_width'],:3]
        if self.native is not None:
            decoded=self.native.read(tile,lo,p['suits'],self.expected,col)
            if decoded is None: raise Unreadable(f'ambiguous card column {col+1}')
            backs,rows=decoded
        else:
            cached=self._columns.get((p['suits'],col))
            if self.expected is None and cached is not None and np.array_equal(cached[0],tile): return cached[1:]
            white=tile[:,p['edge_x'],:].min(1)>p.get('white',195)
            backs=0
            first=None
            for run in _runs(white):
                if len(run)>=p['min_face_height']:
                    first=int(run[0])+lo
                    break
                if len(run)<=p.get('back_border_max',3): backs+=1
            if first is None and backs: raise Unreadable('backs without a face')
            rows=[]
            if first is not None:
                last_top=lo+int(np.flatnonzero(white)[-1])+1-p['card_height']
                rows=self._faces(rgb,x,first,last_top,col,backs)
        if backs>(5 if col<4 else 4) or backs+len(rows)>104:
            raise Unreadable('impossible column geometry')
        if self.native is None and self.expected is None: self._columns[p['suits'],col]=(tile.copy(),backs,rows)
        return backs,rows

    def same_frame(self,left,right):
        if left is None or left.shape!=right.shape: return False
        if self.native and left.dtype==right.dtype==np.uint8:
            if left.flags.c_contiguous and right.flags.c_contiguous:
                return self.native.same(left.ctypes.data,right.ctypes.data,left.nbytes)
            if (left.ndim==3 and left.shape[1]>0 and left.shape[2]==3 and left.strides[1:]==right.strides[1:]
                    and left.strides[1] in (3,4) and abs(left.strides[2])==1):
                h,w,_=left.shape
                offset=min(0,2*left.strides[2])
                length=(w-1)*left.strides[1]+3
                return self.native.same_rows(left.ctypes.data+offset,right.ctypes.data+offset,h,
                                             left.strides[0],right.strides[0],length)
        return np.array_equal(left,right)

    def read(self, rgb):
        p=self.cfg
        if (rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or
                (rgb.shape[1],rgb.shape[0])!=tuple(p['size'])):
            raise Unreadable('window size differs from calibration')
        b=core.State()
        b.suits=p['suits']
        b.allow_empty=p.get('allow_empty',False)
        row_positions=[]
        for col,x in enumerate(p['x']):
            backs,rows=self._column(rgb,x,col)
            b.len[col]=backs+len(rows)
            b.hidden[col]=backs
            for j in range(backs): b.cards[col][j]=core.UNKNOWN
            for j,(_,card) in enumerate(rows,backs): b.cards[col][j]=card
            row_positions.append([y for y,_ in rows])
        def occupied(xy, bounds):
            x,y=xy
            c=rgb[y,x,:3]
            return bool(np.all(c>=bounds[0]) and np.all(c<=bounds[1]))
        if 'stock_band' in p:
            x,y,w,h=p['stock_band']
            strip=rgb[y:y+h,x:x+w,:3]
            if self.native:
                count=self.native.stock_rows(strip)
            else:
                white=(strip.min(2)>205).mean(0)>.78
                blue=((strip[:,:,2].astype(int)-strip[:,:,0])>60).mean(0)>.60
                count=sum(blue[group[-1]+1:group[-1]+5].any() for group in _runs(white))
                if not count and np.any(blue): count=-1
            if not 0<=count<=5:
                raise Unreadable('ambiguous stock borders')
            b.stock_n=10*count
        else:
            b.stock_n=10*sum(occupied(pt,p['stock_rgb']) for pt in p['stock_probes'])
        for i in range(b.stock_n): b.stock[i]=core.UNKNOWN
        self._read_done(rgb,b)
        if not core.valid(b, public=True):
            raise Unreadable('card counts or visible multiplicities disagree')
        return Reading(b,row_positions,[x+p['card_width']//2 for x in p['x']])

    def _read_done(self,rgb,b):
        p=self.cfg
        for x,y in p.get('done_slots',[]):
            pixel=rgb[y+2,x+p['edge_x'],:3]
            if not (np.all(pixel>=p['done_rgb'][0]) and np.all(pixel<=p['done_rgb'][1])): break
            try:
                rank=self.glyphs.classify('rank',_tile(rgb,x,y,p['rank_box']))
            except Unreadable: break
            if rank not in p.get('done_ranks',[12]): break
            suit=0 if b.suits==1 else self.glyphs.classify('suit',_tile(rgb,x,y,p['suit_box']))
            b.done[suit]+=1


def verify(before, move, observed):
    """Bind only the identities revealed by the new screen, then replay the move."""
    if not core.valid(observed,public=True) or move not in core.legal(before): return False
    filled=before.copy()
    for c in range(10):
        gap=before.hidden[c]-observed.hidden[c]
        if gap<0 or gap>1: return False
        if gap:
            slot=observed.hidden[c]
            if slot>=observed.len[c]: return False
            card=observed.cards[c][slot]
            if filled.cards[c][slot] not in (core.UNKNOWN,card): return False
            filled.cards[c][slot]=card
        if move.src<0:
            if observed.len[c]==before.len[c]+1:
                card=observed.cards[c][observed.len[c]-1]
            elif before.len[c] and observed.len[c]<before.len[c]:
                card=before.cards[c][before.len[c]-1]//13*13
            else: return False
            slot=before.stock_n-1-c
            if filled.stock[slot] not in (core.UNKNOWN,card): return False
            filled.stock[slot]=card
    if not core.valid(filled,public=True): return False
    predicted=core.observe(core.apply(filled,move))
    return core.key(predicted)==core.key(core.observe(observed))


class Deadline(TimeoutError):
    pass


def action_points(profile, move, read):
    if move is None:
        return profile['undo_point'],profile['undo_point']
    if move.src==-1:
        return profile['deal_point'],profile['deal_point']
    index=move.start-read.board.hidden[move.src]
    source=(read.centers[move.src],read.rows[move.src][index]+4)
    rows=read.rows[move.dst]
    offset=profile.get('drop_offset',profile['card_height']//2)
    y=rows[-1]+offset if rows else profile['table_y'][0]+12
    return source,(read.centers[move.dst],y)


class Controller:
    def __init__(self, capture, reader, execute, clock=time.perf_counter_ns, *, sync_timeout_ms=2000, deadline_ms=None):
        if sync_timeout_ms<=0 or (deadline_ms is not None and deadline_ms<=0):
            raise ValueError('timeouts must be positive')
        self.capture,self.reader,self.execute,self.clock=capture,reader,execute,clock
        self.sync_ns=round(sync_timeout_ms*1e6)
        self.deadline_ns=None if deadline_ms is None else round(deadline_ms*1e6)
        self.player=None
        self.history=[]
        self.policy_history=[]
        self.steps=0
        self.halted=False
        self.undos=[]
        self.memory_table={}
        self.memory_stock={}
        self.timing={}
        self._verified_frame=None
        self._verified_read=None

    def _check(self, start):
        if self.deadline_ns is not None and self.clock()-start>=self.deadline_ns:
            raise Deadline('configured step deadline reached')

    def _terminal(self,start,read_at,reason):
        elapsed=self.clock()-start
        self._check(start)
        self.timing.update(phase='terminal',decide_ms=(start+elapsed-read_at)/1e6)
        return dict(terminal=True,win=reason=='win',reason=reason,ms=elapsed/1e6,
                    move=None,undo=False,probe=False,timing=self.timing.copy())

    def observe(self):
        """Read a stable public board using the same synchronization as a live turn."""
        start=self.clock()
        self.timing={'phase':'read_before','input_dispatched':False}
        reading=self._stable(start,lambda _:True)
        self._check(start)
        return reading

    def _stable(self,start,accept):
        expires=self.clock()+self.sync_ns
        last=None
        prior_pixels=None
        prior_frame=self._verified_frame
        prior_read=self._verified_read
        while True:
            self._check(start)
            if self.clock()>=expires: raise Deadline('stable verified game observation timed out')
            frame=self.capture()
            self._check(start)
            if self.clock()>=expires: raise Deadline('capture exceeded the observation timeout')
            if isinstance(frame,np.ndarray) and self.reader.same_frame(prior_frame,frame):
                if accept(prior_read.board):
                    self._verified_frame=prior_frame
                    self._verified_read=prior_read
                    self._check(start)
                    return prior_read
                continue
            try: read=self.reader.read(frame)
            except Unreadable as exc:
                self.timing['read_retries']=self.timing.get('read_retries',0)+1
                self.timing['last_read_error']=str(exc)
                last=None
                prior_pixels=None
                prior_frame=None
                continue
            key=core.key(read.board)
            # Both the decoded observation and the tableau geometry must repeat.
            fingerprint=(key,read.rows,read.terminal_screen)
            pixels=None
            if isinstance(frame,np.ndarray):
                top,bottom=self.reader.cfg['table_y']
                pixels=frame[top:bottom:6,::6,:3].copy()
            # Animated cards move between frames after the last set. The live
            # reader emits this marker only for a rule-predicted win and a
            # recognized win screen. Require the same marker twice.
            same_pixels=read.terminal_screen is not None or pixels is None or np.array_equal(prior_pixels,pixels)
            if fingerprint==last and same_pixels and accept(read.board):
                if isinstance(frame,np.ndarray):
                    self._verified_frame=frame if not frame.flags.writeable else frame.copy()
                    self._verified_read=read
                self._check(start)
                return read
            last=fingerprint
            prior_pixels=pixels
            if isinstance(frame,np.ndarray):
                prior_frame=frame if not frame.flags.writeable else frame.copy()
                prior_read=read

    def step(self, route=core.STRONG, undo=False, explore=False, budget_us=None):
        if self.halted: raise RuntimeError('previous step requires resynchronization')
        route=core.route_number(route)
        if budget_us is None: budget_us=default_target(route)
        if not 0<budget_us<=2_147_483_647: raise ValueError('invalid decision budget')
        if self.player is None or (self.player.route,self.player.budget_us)!=(route,budget_us):
            if self.player: self.player.close()
            self.player=Policy(route,budget_us)
        start=self.clock()
        self.timing={'phase':'read_before','input_dispatched':False}
        try:
            before=self._stable(start,lambda b:True)
            read_at=self.clock()
            self.timing.update(phase='decide',read_before_ms=(read_at-start)/1e6)
            if self.history and core.key(before.board)!=self.history[-1]:
                raise Unreadable('unexpected external board change')
            board=before.board.copy()
            for (c,i),card in self.memory_table.items():
                if i<board.hidden[c]: board.cards[c][i]=card
            for i,card in self.memory_stock.items():
                if i<board.stock_n: board.stock[i]=card
            if undo:
                if not self.undos: raise ValueError('no verified move to undo')
                move=None
                projected=self.undos[-1]
                target=core.key(projected)
                accept=lambda b:core.key(b)==target
            else:
                if core.won(board) or not core.legal(board):
                    return self._terminal(start,read_at,'win' if core.won(board) else 'deadlock')
                move=None
                if explore:
                    for m in core.legal(board):
                        reveals=(m.src>=0 and m.start and m.start==board.hidden[m.src]
                                 and board.cards[m.src][m.start-1]==core.UNKNOWN)
                        if reveals or (m.src<0 and core.UNKNOWN in board.stock[board.stock_n-10:board.stock_n]):
                            move=m
                            break
                probe=move is not None
                self.policy_history.append(core.policy_key(board))
                if self.policy_history.count(self.policy_history[-1])>=5:
                    return self._terminal(start,read_at,'loop')
                if move is None:
                    move=self.player.choose(board,self.policy_history,core.POLICY_SEED_BASE+self.steps,remembered=explore)
                    self.timing['search']=self.player.last.copy()
                    if move is None: return self._terminal(start,read_at,self.player.reason or 'give_up')
                if move not in core.legal(board): raise ValueError('illegal policy output')
                projected=core.apply(board,move)
                accept=lambda b:verify(board,move,b)
            decided_at=self.clock()
            self._check(start)
            self.timing.update(phase='pre_input',decide_ms=(decided_at-read_at)/1e6)
            # A human, animation or another app can change the position during
            # a long search. Bind coordinates to a fresh verified observation.
            latest=self._stable(start,lambda b:True)
            if core.key(latest.board)!=core.key(before.board):
                raise Unreadable('public board changed while the AI was thinking')
            input_at=self.clock()
            self._check(start)
            self.timing.update(phase='input',pre_input_ms=(input_at-decided_at)/1e6)
            # An exception from OS input can leave a partly submitted drag.
            self.timing['input_attempted']=True
            self.execute(move,latest)
            issued_at=self.clock()
            self.timing.update(phase='verify',input_dispatched=True,input_ms=(issued_at-input_at)/1e6)
            self._check(start)
            if isinstance(self.reader,Reader): self.reader.expected=projected
            after=self._stable(start,accept)
            if isinstance(self.reader,Reader): self.reader.expected=after.board
            if undo:
                self.undos.pop()
                self.player.reset()
            else:
                self.undos.append(before.board.copy())
                if explore:
                    for c in range(10):
                        if after.board.hidden[c]<board.hidden[c]:
                            i=after.board.hidden[c]
                            self.memory_table[c,i]=after.board.cards[c][i]
                        if move.src<0:
                            self.memory_stock[board.stock_n-1-c]=(after.board.cards[c][after.board.len[c]-1]
                                if after.board.len[c]==board.len[c]+1 else board.cards[c][board.len[c]-1]//13*13)
            self.history.append(core.key(after.board))
            self.steps+=1
            elapsed=self.clock()-start
            self._check(start)
            self.timing.update(phase='verified',verify_ms=(start+elapsed-issued_at)/1e6)
            win=core.won(after.board)
            return dict(terminal=win,win=win,ms=elapsed/1e6,move=move,undo=undo,
                        probe=False if undo else probe,timing=self.timing.copy())
        except Exception:
            self.halted=True
            raise


class _GUIThreadInfo(ct.Structure):
    _fields_ = [('cbSize', wintypes.DWORD), ('flags', wintypes.DWORD),
                ('hwndActive', wintypes.HWND), ('hwndFocus', wintypes.HWND),
                ('hwndCapture', wintypes.HWND), ('hwndMenuOwner', wintypes.HWND),
                ('hwndMoveSize', wintypes.HWND), ('hwndCaret', wintypes.HWND),
                ('rcCaret', wintypes.RECT)]


class _MouseInput(ct.Structure):
    _fields_=[('dx',wintypes.LONG),('dy',wintypes.LONG),('mouseData',wintypes.DWORD),
              ('dwFlags',wintypes.DWORD),('time',wintypes.DWORD),('dwExtraInfo',ct.c_size_t)]


class _PointerInput(ct.Structure):
    _fields_=[('type',wintypes.DWORD),('mi',_MouseInput)]


class GameWindow:
    def __init__(self, profile):
        self.p=profile
        self.u=ct.windll.user32
        self.u.FindWindowW.argtypes=[wintypes.LPCWSTR,wintypes.LPCWSTR]
        self.u.FindWindowW.restype=wintypes.HWND
        self.u.GetForegroundWindow.restype=wintypes.HWND
        self.u.GetClientRect.argtypes=[wintypes.HWND,ct.POINTER(wintypes.RECT)]
        self.u.ClientToScreen.argtypes=[wintypes.HWND,ct.POINTER(wintypes.POINT)]
        self.u.GetAncestor.argtypes=[wintypes.HWND,wintypes.UINT]
        self.u.GetAncestor.restype=wintypes.HWND
        self.u.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ct.POINTER(wintypes.DWORD)]
        self.u.GetWindowThreadProcessId.restype=wintypes.DWORD
        self.u.WindowFromPoint.argtypes=[wintypes.POINT]
        self.u.WindowFromPoint.restype=wintypes.HWND
        # Prefer per-monitor v2 coordinates on mixed-DPI Windows desktops.
        # DPI awareness is fixed at startup if the parent runtime already set it.
        try:
            dpi=self.u.SetProcessDpiAwarenessContext
            dpi.argtypes=[wintypes.HANDLE]
            dpi.restype=wintypes.BOOL
            dpi(ct.c_void_p(-4))
        except AttributeError:
            self.u.SetProcessDPIAware()
        self.hwnd=self.u.FindWindowW(None,profile['title'])
        expected=profile.get('process_name','Solitaire.exe')
        if not self.hwnd:
            self.hwnd=self._find_window_by_process(expected)
        if not self.hwnd: raise Unreadable('target window unavailable')
        self.pid=self._owner_pid()
        self.child=None
        if self._process_name(self.pid).casefold()!=expected.casefold():
            # Some Windows 10 UWP titles use an ApplicationFrameHost top-level
            # window. Bind to the actual game process among its child windows.
            children=self._matching_children(self.hwnd,expected)
            if not children: raise Unreadable('target title has no matching game process')
            self.child=children[0]

    def _matching_children(self,parent,expected):
        child_type=ct.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
        children=[]
        def inspect_child(hwnd,_):
            pid=self._owner_pid(hwnd)
            if pid and self._process_name(pid).casefold()==expected.casefold():
                children.append((hwnd,pid))
                return False
            return True
        self.u.EnumChildWindows.argtypes=[wintypes.HWND,child_type,wintypes.LPARAM]
        self.u.EnumChildWindows.restype=wintypes.BOOL
        self.u.EnumChildWindows(parent,child_type(inspect_child),0)
        return children

    def _find_window_by_process(self,expected):
        enum_type=ct.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
        self.u.IsWindowVisible.argtypes=[wintypes.HWND]
        self.u.IsWindowVisible.restype=wintypes.BOOL
        self.u.EnumWindows.argtypes=[enum_type,wintypes.LPARAM]
        self.u.EnumWindows.restype=wintypes.BOOL
        found=[]
        def inspect_top(hwnd,_):
            if not self.u.IsWindowVisible(hwnd): return True
            pid=self._owner_pid(hwnd)
            if pid and self._process_name(pid).casefold()==expected.casefold():
                found.append(hwnd)
                return False
            if self._matching_children(hwnd,expected):
                found.append(hwnd)
                return False
            return True
        self.u.EnumWindows(enum_type(inspect_top),0)
        return found[0] if found else None

    def _owner_pid(self,hwnd=None):
        result=wintypes.DWORD()
        self.u.GetWindowThreadProcessId(self.hwnd if hwnd is None else hwnd,ct.byref(result))
        return result.value

    @staticmethod
    def _process_name(pid):
        k=ct.WinDLL('kernel32',use_last_error=True)
        k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        k.OpenProcess.restype=wintypes.HANDLE
        k.CloseHandle.argtypes=[wintypes.HANDLE]
        k.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,
                                             ct.POINTER(wintypes.DWORD)]
        h=k.OpenProcess(0x1000,False,pid)
        if not h: return ''
        try:
            name=ct.create_unicode_buffer(32768)
            length=wintypes.DWORD(len(name))
            if not k.QueryFullProcessImageNameW(h,0,name,ct.byref(length)): return ''
            return Path(name.value).name
        finally:
            k.CloseHandle(h)

    def game_focus(self):
        """Query only whether the bound game owns the active window and keyboard focus."""
        game_pid = self.child[1] if self.child else self.pid
        info = _GUIThreadInfo()
        info.cbSize = ct.sizeof(info)
        self.u.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ct.POINTER(_GUIThreadInfo)]
        foreground = self.u.GetForegroundWindow() == self.hwnd
        active = focused = False
        if foreground and self.u.GetGUIThreadInfo(0, ct.byref(info)):
            active = bool(info.hwndActive and self.u.GetAncestor(info.hwndActive, 2) == self.hwnd)
            focused = bool(info.hwndFocus and self.u.GetAncestor(info.hwndFocus, 2) == self.hwnd
                           and self._owner_pid(info.hwndFocus) == game_pid)
        return dict(hwnd=self.hwnd, game_pid=game_pid, foreground=foreground,
                    active=active, keyboard_focus=focused, ready=foreground and active and focused)

    def focus(self):
        """Acquire the game window once during setup, before timed play."""
        if self.u.GetForegroundWindow()==self.hwnd: return
        self.u.IsIconic.argtypes=[wintypes.HWND]
        self.u.ShowWindowAsync.argtypes=[wintypes.HWND,ct.c_int]
        self.u.SetForegroundWindow.argtypes=[wintypes.HWND]
        if self.u.IsIconic(self.hwnd): self.u.ShowWindowAsync(self.hwnd,9)
        self.u.SetForegroundWindow(self.hwnd)
        end=time.monotonic()+.4
        while time.monotonic()<end:
            if self.u.GetForegroundWindow()==self.hwnd: return
            time.sleep(.01)
        raise Unreadable('could not acquire the game foreground window')

    def bounds(self):
        if self.u.GetForegroundWindow()!=self.hwnd: raise Unreadable('target lost focus')
        if self._owner_pid()!=self.pid or (self.child and self._owner_pid(self.child[0])!=self.child[1]):
            raise Unreadable('game process changed')
        rect=wintypes.RECT()
        origin=wintypes.POINT(0,0)
        if not self.u.GetClientRect(self.hwnd,ct.byref(rect)) or not self.u.ClientToScreen(self.hwnd,ct.byref(origin)):
            raise Unreadable('client geometry unavailable')
        return origin.x,origin.y,rect.right,rect.bottom


class WindowsBoard(GameWindow):
    def __init__(self, profile, *, require_game_focus=False, fit_classic_client=False):
        super().__init__(profile)
        from PIL import ImageGrab
        self.grab=ImageGrab.grab
        self.require_game_focus=require_game_focus
        self.fit_classic_client=fit_classic_client
        self.mss=None
        try:
            import mss
            self.mss=mss.mss()
        except ImportError:
            pass

    def bounds(self):
        area=super().bounds()
        if self.require_game_focus and not self.game_focus()['ready']:
            raise Unreadable('the game does not own the active window and keyboard focus')
        return area

    def board_rect(self):
        x,y,w,h=self.bounds()
        if not getattr(self,'fit_classic_client',False): return x,y,w,h
        lw,lh=self.p['size']
        height=round(w*lh/lw)
        caption=h-height
        if w<=0 or height<=0 or not -1<=caption<=round(48*w/lw):
            raise Unreadable(f'unsupported live Classic client {w}x{h}')
        return x,y+max(0,caption),w,min(h,height)

    def capture(self):
        x,y,w,h=self.board_rect()
        size=tuple(self.p['size'])
        if (w,h)!=size and not self.fit_classic_client: raise Unreadable(f'client size {w}x{h} differs from profile')
        if self.mss is not None:
            data=np.asarray(self.mss.grab((x,y,x+w,y+h)))
            # MSS on Windows returns an independently owned buffer for each grab.
            data.flags.writeable=False
            frame=data[:,:,:3][:,:,::-1]
        else:
            frame=np.asarray(self.grab(bbox=(x,y,x+w,y+h),all_screens=True).convert('RGB'))
        if self.board_rect()!=(x,y,w,h): raise Unreadable('game moved during capture')
        if (w,h)!=size:
            frame=np.asarray(Image.fromarray(frame).resize(size,Image.Resampling.BILINEAR))
        return frame

    def execute(self, move, read):
        x,y,w,h=self.board_rect()
        a,b=action_points(self.p,move,read)
        if getattr(self,'fit_classic_client',False):
            lw,lh=self.p['size']
            a,b=[(round(px*w/lw),round(py*h/lh)) for px,py in (a,b)]
        for px,py in (a,b):
            if not (0<=px<w and 0<=py<h): raise Unreadable('target outside game')
            window=self.u.WindowFromPoint(wintypes.POINT(x+px,y+py))
            if self.u.GetAncestor(window,2)!=self.hwnd: raise Unreadable('target is occluded')
        if self.p.get('send_pointer'):
            self._send_pointer((x+a[0],y+a[1]),(x+b[0],y+b[1]))
            return
        if not self.u.SetCursorPos(x+a[0],y+a[1]): raise OSError('cursor placement failed')
        if self.u.GetForegroundWindow()!=self.hwnd: raise Unreadable('target lost focus before input')
        self.u.mouse_event(2,0,0,0,0)
        try:
            if a!=b:
                drag_ms=self.p.get('drag_duration_ms',0)
                steps=max(6,int(max(abs(a[0]-b[0]),abs(a[1]-b[1]))/40)) if drag_ms else 2
                if drag_ms: time.sleep(.09)
                for i in range(1,steps):
                    if drag_ms: time.sleep(drag_ms/1000/steps)
                    if self.u.GetForegroundWindow()!=self.hwnd: raise Unreadable('target lost focus during drag')
                    if not self.u.SetCursorPos(x+a[0]+(b[0]-a[0])*i//steps,y+a[1]+(b[1]-a[1])*i//steps):
                        raise OSError('cursor movement failed during drag')
                if self.u.GetForegroundWindow()!=self.hwnd:
                    raise Unreadable('target lost focus during drag')
                if not self.u.SetCursorPos(x+b[0],y+b[1]):
                    raise OSError('cursor placement failed at drag destination')
                if drag_ms: time.sleep(max(.18,drag_ms/1000))
        finally:
            self.u.mouse_event(4,0,0,0,0)

    def _send_pointer(self, start, end):
        left,top,width,height=(self.u.GetSystemMetrics(i) for i in (76,77,78,79))
        def emit(flags,point=None):
            dx=dy=0
            if point is not None:
                dx=((point[0]-left)*65536+32768)//width
                dy=((point[1]-top)*65536+32768)//height
                flags|=0x8000|0x4000|0x2000|1
            packet=_PointerInput(0,_MouseInput(dx,dy,0,flags,0,0))
            self.u.SendInput.argtypes=[wintypes.UINT,ct.POINTER(_PointerInput),ct.c_int]
            if self.u.SendInput(1,ct.byref(packet),ct.sizeof(packet))!=1:
                raise OSError('Windows did not accept the mouse input')
        emit(0,start)
        time.sleep(.035)
        if not self.game_focus()['ready']: raise Unreadable('game lost focus before pointer down')
        pos=wintypes.POINT()
        if not self.u.GetCursorPos(ct.byref(pos)) or max(abs(start[0]-pos.x),abs(start[1]-pos.y))>2:
            raise Unreadable('pointer did not reach the selected card')
        emit(2)
        try:
            if start!=end:
                time.sleep(.045)
                n=max(6,max(abs(a-b) for a,b in zip(start,end))//35)
                for i in range(1,n+1):
                    if self.u.GetForegroundWindow()!=self.hwnd: raise Unreadable('game lost focus during pointer movement')
                    emit(0,tuple(a+(b-a)*i//n for a,b in zip(start,end)))
                    time.sleep(.015)
                time.sleep(.12)
            else:
                time.sleep(.04)
        finally:
            emit(4)


def calibrate(spec, output):
    """Use labeled card corners from existing theme images. Persist glyph masks only."""
    cfg=json.loads(spec.read_text(encoding='utf8'))
    cfg['glyphs']={'rank':{},'suit':{}}
    cfg['corners']={'rank':{},'suit':{}}
    for ref in cfg.pop('examples'):
        with Image.open(spec.parent/ref['file']) as img:
            arr=np.asarray(img.convert('RGB'))
        for kind in ('rank','suit'):
            if kind in ref:
                tile=_tile(arr,ref['x'],ref['y'],cfg[kind+'_box'])
                for field,mask in [('glyphs',_glyph(tile)),('corners',_corner(tile))]:
                    variants=cfg[field][kind].setdefault(str(ref[kind]),[])
                    values=mask.astype(int).ravel().tolist()
                    if values not in variants: variants.append(values)
    if len(cfg['glyphs']['rank'])!=13 or (cfg['suits']>1 and len(cfg['glyphs']['suit'])<cfg['suits']):
        raise ValueError('the profile needs each rank and each active suit')
    output.write_text(json.dumps(cfg,ensure_ascii=False),encoding='utf8')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest='mode',required=True)
    cal=cmd.add_parser('calibrate')
    cal.add_argument('spec',type=Path)
    cal.add_argument('output',type=Path)
    preflight=cmd.add_parser('preflight',help='query the game window and focus without activation, capture or input')
    preflight.add_argument('profile',type=Path)
    for name in ('read','play'):
        sub=cmd.add_parser(name)
        sub.add_argument('profile',type=Path)
        sub.add_argument('--undo',action='store_true')
        sub.add_argument('--route',choices=core.ROUTE_IDS,type=core.route_number,default=core.STRONG,metavar=core.ROUTE_USAGE)
        sub.add_argument('--steps',type=int,default=5000)
        sub.add_argument('--suits',choices=(1,2,4),type=int)
        sub.add_argument('--budget-us',type=int)
        sub.add_argument('--sync-timeout-ms',type=float,default=2000)
        sub.add_argument('--deadline-ms',type=float,help='optional hard wall-clock gate')
        scheduler=sub.add_mutually_exclusive_group()
        scheduler.add_argument('--above-normal',action='store_true')
        scheduler.add_argument('--games-scheduler',action='store_true')
        sub.add_argument('--scale-classic',action='store_true',help='scale the Classic layout to a proportional client')
    args=cli.parse_args()
    if args.mode=='calibrate':
        calibrate(args.spec,args.output)
        return
    p=json.loads(args.profile.read_text(encoding='utf8'))
    if args.mode=='preflight':
        try:
            result=GameWindow(p).game_focus()
        except (Unreadable,OSError) as exc:
            result=dict(ready=False,reason=str(exc))
        print(json.dumps(result))
        if not result['ready']: raise SystemExit(2)
        return
    if args.suits: p['suits']=args.suits
    window=WindowsBoard(p)
    window.focus()
    if args.scale_classic:
        from .classic import scale_classic_profile
        _,_,width,height=window.bounds()
        p=scale_classic_profile(p,width,height)
        window.p=p
    reader=Reader(p)
    ctl=Controller(window.capture,reader,window.execute,sync_timeout_ms=args.sync_timeout_ms,deadline_ms=args.deadline_ms)
    if args.mode=='read':
        start=time.perf_counter_ns()
        b=ctl.observe().board
        elapsed=time.perf_counter_ns()-start
        print(json.dumps(dict(hidden=list(b.hidden),stock=b.stock_n,done=list(b.done),
              visible=[list(b.cards[i][b.hidden[i]:b.len[i]]) for i in range(10)],ms=elapsed/1e6)))
        if args.deadline_ms is not None and elapsed>=args.deadline_ms*1e6: raise SystemExit(2)
        return
    pending=False
    with decision_thread(args.above_normal,games=args.games_scheduler):
        for _ in range(args.steps):
            t=time.perf_counter_ns()
            try:
                result=ctl.step(args.route,undo=pending,explore=args.undo,budget_us=args.budget_us)
                wall=time.perf_counter_ns()-t
                if args.deadline_ms is not None and wall>=args.deadline_ms*1e6: raise Deadline('configured end-to-end deadline reached')
                result['wall_ms']=wall/1e6
            except (Unreadable,Deadline,OSError) as e:
                print(json.dumps(dict(status='halted',reason=str(e),ms=(time.perf_counter_ns()-t)/1e6,timing=ctl.timing)),flush=True)
                raise SystemExit(2)
            print(json.dumps(result),flush=True)
            if result['terminal']: break
            pending=args.undo and result['probe']
        else:
            print(json.dumps(dict(status='limit',steps=ctl.steps)),flush=True)


if __name__=='__main__':
    main()
