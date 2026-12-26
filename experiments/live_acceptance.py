"""Play one real Microsoft Spider deal and archive every independently checkable public transition."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from spider import core
from spider.desktop import Controller, Deadline, GameWindow, Unreadable, WindowsBoard, action_points, verify
from spider.live_classic import LiveClassicReader
from spider.policy import Policy


def record(board):
    return dict(hidden=list(board.hidden), visible=[list(board.cards[c][board.hidden[c]:board.len[c]])
                for c in range(10)], stock=board.stock_n, done=list(board.done), suits=board.suits)


def restore(data):
    board=core.State()
    board.suits=data['suits']
    board.stock_n=data['stock']
    board.stock[:board.stock_n]=[core.UNKNOWN]*board.stock_n
    board.done[:]=data['done']
    for c,(h,cs) in enumerate(zip(data['hidden'],data['visible'],strict=True)):
        board.hidden[c]=h
        board.len[c]=h+len(cs)
        board.cards[c][:board.len[c]]=[core.UNKNOWN]*h+cs
    if not core.valid(board,public=True): raise ValueError('invalid public record')
    return board


def fresh(board, suits=None):
    return (core.valid(board,public=True) and board.suits in (1,2,4) and
            (suits is None or board.suits==suits) and not board.allow_empty and
            list(board.hidden)==[5]*4+[4]*6 and list(board.len)==[6]*4+[5]*6 and
            board.stock_n==50 and not any(board.done))


def replay(events):
    if not events or events[0]['type']!='opening': raise ValueError('missing recorded opening')
    board=restore(events[0]['board'])
    if not fresh(board): raise ValueError('incomplete Microsoft opening')
    pending=None
    steps=deals=0
    for e in events[1:]:
        if e['type']=='input':
            move=core.Move(*e['move'])
            if pending is not None or e['before']!=record(board) or move not in core.legal(board):
                raise ValueError('invalid or overlapping input')
            pending=move
        elif e['type']=='verified':
            after=restore(e['board'])
            actual=core.Move(*e['actual_move']) if 'actual_move' in e else pending
            if (pending is None or actual is None or actual[:2]!=pending[:2]
                    or not verify(board,actual,after)): raise ValueError('screen transition disagrees with rules')
            steps+=1
            deals+=int(pending.src<0)
            pending=None
            board=after
        elif e['type']=='unchanged':
            if pending is None or e['board']!=record(board): raise ValueError('unverified unchanged screen')
            pending=None
        else: raise ValueError('unknown event in live journal')
    return board,pending,steps,deals


def input_outcome(cfg,before,intended,frame):
    """Resolve a delivered drag from the stable new cards and all possible legal destinations."""
    choices=[m for m in core.legal(before) if m[:2]==intended[:2]]
    reader=LiveClassicReader(cfg)
    matching=[]
    for move in [intended]+[m for m in choices if m!=intended]:
        reader.expected=core.apply(before,move)
        try: reading=reader.read(frame)
        except Unreadable: continue
        if verify(before,move,reading.board): matching.append((move,reading))
    if len(matching)==1: return matching[0]
    if not matching:
        reader.expected=before
        try: reading=reader.read(frame)
        except Unreadable: pass
        else:
            if record(reading.board)==record(before): return None,reading
    raise Unreadable('the pending input has no unique visible outcome')


def report(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf8')
    os.replace(temp,path)


def play(folder, profile, suits=None, target_us=None, route='strong', *, stop_event=None, on_log=None):
    def _emit(*parts):
        msg=' '.join(str(p) for p in parts)
        if on_log is not None: on_log(msg)
        if sys.stdout is not None: print(msg,flush=True)
    log=folder/'events.jsonl'
    if log.is_file():
        digest=hashlib.sha256(log.read_bytes()).hexdigest()
        for name in ('acceptance.json','evidence.json'):
            path=folder/name
            if not path.is_file(): continue
            prior=json.loads(path.read_text(encoding='utf8'))
            complete=(prior.get('status')=='passed' and prior.get('trace_sha256')==digest
                      or prior.get('audit_status')=='passed' and
                      prior.get('source_hashes',{}).get('events.jsonl')==digest)
            if complete:
                _emit(f'Already completed: {folder}')
                return True
    events=[json.loads(line) for line in log.read_text(encoding='utf8').splitlines()] if log.exists() else []
    if events:
        recorded_suits=int(events[0]['board']['suits'])
        if suits is not None and int(suits)!=recorded_suits:
            raise ValueError(f'journal has {recorded_suits}-suit game, not {suits}-suit')
        suits=recorded_suits
    else:
        suits=4 if suits is None else int(suits)
    if suits not in (1,2,4): raise ValueError(f'unsupported suits: {suits}')
    if target_us is None:
        target_us=250_000 if route in ('strong-fast','fast','reference','reference-ranked') else 600_000
    cfg=json.loads(profile.read_text(encoding='utf8'))
    cfg.update(suits=suits, live_corners='profiles/classic-live-corners.npz',send_pointer=True,drop_offset=15)
    # Acquire no image or input unless the game's own process has keyboard focus.
    focus=GameWindow(cfg).game_focus()
    if not focus['ready']: raise Unreadable('game foreground and keyboard focus are required')
    window=WindowsBoard(cfg,require_game_focus=True,fit_classic_client=True)
    if window.hwnd!=focus['hwnd']: raise Unreadable('game window changed')
    reader=LiveClassicReader(cfg)
    folder.mkdir(parents=True,exist_ok=True)
    def append(data):
        data['utc_ns']=time.time_ns()
        with log.open('a',encoding='utf8') as stream:
            stream.write(json.dumps(data,separators=(',',':'))+'\n')
            stream.flush()
        events.append(data)
    def send(move,reading):
        if move is None or move not in core.legal(reading.board): raise ValueError('invalid strict action')
        append(dict(type='input',before=record(reading.board),move=move,points=action_points(cfg,move,reading),
                    pointer='SendInput'))
        window.execute(move,reading)
    last_frame=None
    def capture():
        nonlocal last_frame
        last_frame=window.capture()
        return last_frame
    ctl=Controller(capture,reader,send,sync_timeout_ms=5000)
    def reconcile(board,pending):
        until=time.monotonic()+8
        previous=None
        while time.monotonic()<until:
            if stop_event is not None and stop_event.is_set(): raise KeyboardInterrupt
            try: actual,read=input_outcome(cfg,board,pending,capture())
            except Unreadable:
                previous=None
                time.sleep(.15)
                continue
            observed=(actual,record(read.board))
            if observed==previous: break
            previous=observed
            time.sleep(.15)
        else: raise Unreadable('no stable uniquely matching outcome for the pending input')
        if actual is None:
            append(dict(type='unchanged',board=record(read.board)))
        else:
            append(dict(type='verified',board=record(read.board),recovered=True,
                        actual_move=actual,execution_mismatch=actual!=pending))
            if actual!=pending: _emit('observed delivery',actual,'requested',pending)
        return actual,read
    tick=time.perf_counter()
    reason='limit'
    try:
        if stop_event is not None and stop_event.is_set(): raise KeyboardInterrupt
        if events:
            board,pending,_,_=replay(events)
            if events[0]['hwnd']!=window.hwnd: raise Unreadable('bound game window changed')
            reader.expected=core.apply(board,pending) if pending else board
            if pending:
                _,read=reconcile(board,pending)
            else:
                read=ctl._stable(ctl.clock(),lambda b:record(b)==record(board))
        else:
            read=ctl.observe()
            if not fresh(read.board, suits): raise Unreadable(f'game is not at a standard untouched {suits}-suit opening')
            reference=folder/'opening-window.png'
            if reference.exists():
                with Image.open(reference) as image:
                    if image.size!=(1026,802): raise Unreadable('unsupported reference window geometry')
                    observed=LiveClassicReader(cfg).read(np.asarray(image.convert('RGB').crop((1,33,1025,801))))
                if record(observed.board)!=record(read.board):
                    raise Unreadable('native client and recorded opening disagree')
            append(dict(type='opening',hwnd=window.hwnd,pid=focus['game_pid'],board=record(read.board)))
            Image.fromarray(last_frame).save(folder/'opening-client.png')
        board,_,steps,_=replay(events)
        ctl.steps=steps
        ctl.history=[core.key(board)]
        reader.expected=board
        # Restore the same planner's history across a capture/synchronization retry.
        ctl.player=Policy(route,target_us)
        for event in events:
            if event['type']=='input':
                prior=restore(event['before'])
                proposal=ctl.player.choose(prior)
                if proposal!=core.Move(*event['move']): ctl.player.reset()
            if event.get('execution_mismatch') or event['type']=='unchanged': ctl.player.reset()
        if core.won(board): reason='win'
        while ctl.steps<5000 and reason!='win':
            if stop_event is not None and stop_event.is_set():
                reason='interrupted'
                break
            try:
                turn=ctl.step(route,budget_us=target_us)
            except Deadline:
                if not ctl.timing.get('input_dispatched') or events[-1]['type']!='input': raise
                pending=core.Move(*events[-1]['move'])
                actual,reading=reconcile(board,pending)
                if actual is None: raise Unreadable('input did not move a card')
                board=reading.board
                ctl.steps+=1
                ctl.history.append(core.key(board))
                ctl._verified_read=reading
                ctl._verified_frame=last_frame.copy()
                reader.expected=board
                ctl.halted=False
                if actual!=pending: ctl.player.reset()
                if core.won(board): reason='win'
                continue
            if turn['timing']['input_dispatched']:
                after=ctl._verified_read.board
                append(dict(type='verified',board=record(after),step_ms=turn['ms']))
                if ctl.steps%10==0 or sum(after.done)>sum(board.done):
                    _emit('verified',ctl.steps,'stock',after.stock_n,'sets',sum(after.done))
                board=after
            if turn['terminal']:
                reason=turn.get('reason','win' if turn['win'] else 'deadlock')
                break
    except KeyboardInterrupt:
        reason='interrupted'
    except (Deadline,Unreadable,OSError,ValueError) as error:
        reason=str(error)
        _emit('halted',reason,ctl.timing.get('last_read_error',''))
    finally:
        if ctl.player: ctl.player.close()
        if window.mss: window.mss.close()
    if last_frame is not None: Image.fromarray(last_frame).save(folder/'last-client.png')
    board,pending,steps,deals=replay(events) if events else (None,None,0,0)
    win=bool(board and core.won(board))
    dead=bool(board and not win and not core.legal(board))
    passed=bool(steps and pending is None and ((reason=='win' and win) or (reason=='deadlock' and dead)))
    result=dict(source='Microsoft Solitaire Collection / live Windows client',focus=focus,
                suits=board.suits if board else suits,route=route,
                status='passed' if passed else 'incomplete',reason=reason,verified_actions=steps,
                execution_mismatches=sum(bool(e.get('execution_mismatch')) for e in events),
                deals=deals,sets=sum(board.done) if board else None,undos=0,
                pending=pending,attempt_seconds=round(time.perf_counter()-tick,3),last_phase=ctl.timing,
                trace_sha256=hashlib.sha256(log.read_bytes()).hexdigest() if log.exists() else None)
    report(folder/'acceptance.json',result)
    _emit(json.dumps(result))
    return passed


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder',type=Path,default=core.ROOT/'results/microsoft-live')
    cli.add_argument('--profile',type=Path,default=core.ROOT/'profiles/classic.json')
    cli.add_argument('--suits',type=int,choices=(1,2,4),default=None)
    cli.add_argument('--route',type=str,default='strong')
    cli.add_argument('--budget-us',type=int,default=None)
    cli.add_argument('--replay',action='store_true')
    args=cli.parse_args()
    if args.replay:
        board,pending,steps,deals=replay([json.loads(e) for e in (args.folder/'events.jsonl').read_text().splitlines()])
        print(json.dumps(dict(actions=steps,deals=deals,sets=sum(board.done),win=core.won(board),pending=pending)))
    elif not play(args.folder,args.profile,suits=args.suits,target_us=args.budget_us,route=args.route):
        raise SystemExit(2)
