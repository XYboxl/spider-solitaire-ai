"""Check recognition and synchronization with classic game art on known boards."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile
import numpy as np
from PIL import Image
from spider import core
from spider.classic import load_cards,resource
from spider.desktop import Controller, Deadline, Reader, Unreadable, action_points, verify
from spider.timing import decision_thread


def run(path, cfg, closed_loop=False, full_games=0,deadline_ms=None,crosscheck=None):
    with ZipFile(path) as archive:
        faces=load_cards(archive)
        from io import BytesIO
        back=Image.open(BytesIO(resource(archive,'cardbacks/large/classic/classic.png'))).convert('RGBA')
    r=Reader(cfg)
    size=cfg['card_width'],cfg['card_height']
    def sprite(image):
        fitted=image.resize(size,Image.Resampling.BILINEAR)
        return fitted.convert('RGB'),fitted.getchannel('A')
    face={k:sprite(v) for k,v in faces.items()}
    back=sprite(back)
    background=(32,120,68)
    canvas=Image.new('RGB',cfg['size'],background)
    drawn=[None]*10
    previous_piles=None
    def render(board):
        nonlocal previous_piles
        def draw(sprite,x,y):
            canvas.paste(sprite[0],(x,y),sprite[1])
        for c,x in enumerate(cfg['x']):
            y,bottom=cfg['table_y']
            visible_cards=tuple(board.cards[c][board.hidden[c]:board.len[c]])
            column=(board.hidden[c],visible_cards)
            if column==drawn[c]:
                continue
            canvas.paste(background,(x,y,x+size[0],bottom))
            drawn[c]=column
            for _ in range(board.hidden[c]):
                draw(back,x,y)
                y+=13
            visible=board.len[c]-board.hidden[c]
            room=cfg['table_y'][1]-y-size[1]-1
            gap=min(29,room//max(1,visible-1))
            for card in visible_cards:
                draw(face[card],x,y)
                y+=gap
        piles=(board.stock_n,tuple(board.done))
        if piles!=previous_piles:
            canvas.paste(background,(0,cfg['table_y'][1],*cfg['size']))
            for i in range(board.stock_n//10): draw(back,818+6*i,560)
            index=0
            for suit,count in enumerate(board.done):
                for _ in range(count):
                    draw(face[13*suit+12],*cfg['done_slots'][index])
                    index+=1
            previous_piles=piles
        return np.asarray(canvas)
    total=correct=wrong=0
    rejected=Counter()
    times=[]
    for suits in (1,2,4):
        cfg['suits']=suits
        for seed in range(8):
            b=core.initial(3000+seed,suits)
            old=None
            for step in range(7):
                total+=1
                img=render(b)
                start=perf_counter_ns()
                try: obs=r.read(img).board
                except Unreadable as e:
                    times.append((perf_counter_ns()-start)/1e6)
                    rejected[str(e)]+=1
                    old=None
                else:
                    times.append((perf_counter_ns()-start)/1e6)
                    expected=core.observe(b)
                    good=core.key(expected)==core.key(obs)
                    if old is not None: good=good and verify(old,m,obs)
                    correct+=int(good)
                    wrong+=int(not good)
                    old=obs
                choices=core.legal(b)
                if not choices: break
                m=choices[-1] if step%3==0 else choices[0]
                b=core.apply(b,m)
    # These are complete 104-card positions with seven and eight collected suits.
    # Also exercise an extended tableau spanning most of the calibrated height.
    b=core.State()
    b.suits=4
    b.done[:]=[1,2,2,2]
    b.len[0],b.len[1]=12,1
    for i in range(12): b.cards[0][i]=12-i
    b.cards[1][0]=0
    m=core.Move(1,0,0)
    end=core.apply(b,m)
    long=core.State()
    long.suits=4
    initial=core.initial(8123)
    visible=[c for i in range(10) for c in initial.cards[i][:initial.len[i]]]+list(initial.stock[:20])
    long.stock_n=30
    long.stock[:30]=initial.stock[20:50]
    for col,n in enumerate([14,8,8,8,6,6,6,6,6,6]):
        long.len[col]=n
        long.cards[col][:n]=visible[:n]
        del visible[:n]
    assert not visible
    for test in (b,end,long):
        assert core.valid(test)
        total+=1
        img=render(test)
        start=perf_counter_ns()
        try: observed=r.read(img).board
        except Unreadable as exc:
            rejected[str(exc)]+=1
        else:
            good=core.key(observed)==core.key(core.observe(test))
            if test is end: good=good and verify(core.observe(b),m,observed)
            correct+=int(good)
            wrong+=int(not good)
        times.append((perf_counter_ns()-start)/1e6)
    result=dict(frames=total,correct=correct,false_accepts=wrong,rejections=dict(rejected),
                read_mean_ms=float(np.mean(times)),read_p99_ms=float(np.percentile(times,99)),read_max_ms=max(times))
    if closed_loop:
        result['closed_loop']=check_controller(cfg,render,b,deadline_ms=deadline_ms)
    if full_games:
        result['full_games']=check_controller(cfg,render,b,full_games,deadline_ms)
    if crosscheck is not None:
        result['upstream_traces']=replay_decisions(cfg,render,crosscheck)
    return result


def replay_decisions(cfg,render,folder):
    """Verify every observation along the same complete upstream traces used for the AI study."""
    from spider.line_player import reference_opening
    read_count=0
    games=[]
    source=folder/'deals.jsonl'
    for line in source.open(encoding='utf8'):
        row=json.loads(line)
        if row['arm']!='ranked': continue
        cfg['suits']=row['suits']
        reader=Reader(cfg)
        board=reference_opening(row['suits'],row['seed'])
        count=0
        try:
            current=reader.read(render(board)).board
            if core.key(current)!=core.key(core.observe(board)): raise ValueError('initial observation differs')
            read_count+=1
            for move_tuple in row['trace']:
                move=core.Move(*move_tuple)
                reader.expected=core.apply(current,move)
                board=core.apply(board,move)
                observed=reader.read(render(board)).board
                if not verify(current,move,observed) or core.key(observed)!=core.key(core.observe(board)):
                    raise ValueError('post-action observation differs')
                current=observed
                count+=1
                read_count+=1
            if core.won(board)!=row['won'] or sum(board.done)!=row['sets']:
                raise ValueError('terminal outcome differs')
        except (Unreadable,ValueError) as exc:
            games.append(dict(suits=row['suits'],seed=row['seed'],checked_actions=count,error=str(exc)))
            continue
        games.append(dict(suits=row['suits'],seed=row['seed'],checked_actions=count,won=row['won']))
    if not games: raise ValueError('no ranked traces')
    return dict(source=str(source),games=len(games),verified_frames=read_count,
                failed=sum('error' in g for g in games),records=games)


def check_controller(cfg,render,winning_position,full_games=0,deadline_ms=None):
    """Decode the controller's pixel coordinates independently against the drawn layout."""
    if full_games:
        cases=[(core.initial(seed,suits),False,False,seed)
               for suits in (1,2,4) for seed in range(5100,5100+full_games)]
    else:
        cases=[(core.initial(5020+seed,suits),seed==0,False,5020+seed) for suits in (1,2,4) for seed in range(4)]
        cases.append((winning_position,False,True,None))
    durations=[]
    errors=Counter()
    inputs=undos=verified=0
    solved=False
    records=[]
    games=[]
    for board,explore,finish,seed in cases:
        cfg['suits']=board.suits
        image=render(board)
        saved=[]
        pending=False
        ending='limit'
        def execute(move,read):
            nonlocal board,image,inputs,undos
            start,end=action_points(cfg,move,read)
            inputs+=1
            if start==end and start==cfg['undo_point']:
                board=saved.pop()
                undos+=1
            else:
                if start==end and start==cfg['deal_point']:
                    actual=core.Move(-1,0,0)
                else:
                    def hit_column(point):
                        return next(i for i,x in enumerate(cfg['x']) if x<=point[0]<x+cfg['card_width'])
                    src,dst=hit_column(start),hit_column(end)
                    first=cfg['table_y'][0]+13*board.hidden[src]
                    count=board.len[src]-board.hidden[src]
                    gap=min(29,(cfg['table_y'][1]-first-cfg['card_height']-1)//max(1,count-1))
                    index=min(count-1,(start[1]-first)//gap)
                    actual=core.Move(src,board.hidden[src]+index,dst)
                if actual!=move: raise ValueError('drag points selected a different move')
                saved.append(board)
                board=core.apply(board,actual)
            image=render(board)
        control=Controller(lambda:image,Reader(cfg),execute,deadline_ms=deadline_ms)
        limit=5000 if full_games else (1 if finish else 5)
        for _ in range(limit):
            begin=perf_counter_ns()
            try:
                out=control.step(undo=pending,explore=explore)
            except (Deadline,Unreadable,ValueError) as e:
                durations.append((perf_counter_ns()-begin)/1e6)
                errors[type(e).__name__+' '+control.timing.get('phase','unknown')]+=1
                ending=f'{type(e).__name__}: {e}'
                audit=dict(result=type(e).__name__,elapsed_ms=durations[-1],**control.timing)
                # Inspect the fixture after the timed operation ended. Ground
                # truth is available only to the replay driver, never the policy.
                try:
                    recovered=control.reader.read(image).board
                    audit['after_timeout_matches_fixture']=core.key(recovered)==core.key(core.observe(board))
                except Unreadable as exc:
                    audit['frame_error_after_timeout']=str(exc)
                    if 'column' in str(exc):
                        audit['column_shapes']=[(int(board.hidden[c]),int(board.len[c])) for c in range(10)]
                        audit['visible_columns']=[list(board.cards[c][board.hidden[c]:board.len[c]]) for c in range(10)]
                records.append(audit)
                break
            elapsed=(perf_counter_ns()-begin)/1e6
            durations.append(elapsed)
            if out['timing']['input_dispatched']: verified+=1
            records.append(dict(result=out['timing']['phase'],elapsed_ms=elapsed,controller_ms=out['ms'],
                                **out['timing']))
            if deadline_ms is not None and elapsed>=deadline_ms:
                errors['Deadline return']+=1
                ending='Deadline: configured end-to-end return limit reached'
                break
            if out['terminal']:
                ending=out.get('reason','win' if out['win'] else 'deadlock')
                if finish: solved=out['win']
                break
            pending=explore and out['probe']
        games.append(dict(seed=seed,suits=board.suits,steps=control.steps,sets=sum(board.done),ending=ending))
    return dict(cases=len(cases),attempts=len(durations),verified_steps=verified,input_calls=inputs,
                undos=undos,errors=dict(errors),winning_fixture_verified=solved,
                deadline_ms=deadline_ms,over_limit=sum(t>=deadline_ms for t in durations) if deadline_ms is not None else 0,max_ms=max(durations),
                mean_ms=float(np.mean(durations)),games=games,records=records)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('--profile',type=Path,default=Path('profiles/classic.json'))
    cli.add_argument('--out',type=Path,default=Path('results/theme-replay.json'))
    cli.add_argument('--closed-loop',action='store_true')
    cli.add_argument('--deadline-ms',type=float,help='optional hard timing limit for this replay')
    cli.add_argument('--verify-traces',type=Path,help='re-render and verify the published candidate action traces')
    scheduler=cli.add_mutually_exclusive_group()
    scheduler.add_argument('--above-normal',action='store_true',help='use the same temporary Windows priority as live play')
    scheduler.add_argument('--games-scheduler',action='store_true')
    cli.add_argument('--full-games',type=int,default=0,help='fixed additional full deals per suit')
    a=cli.parse_args()
    if a.full_games<0: cli.error('--full-games must be nonnegative')
    if a.deadline_ms is not None and not 0<a.deadline_ms<float('inf'): cli.error('--deadline-ms must be positive and finite')
    with decision_thread(a.above_normal,games=a.games_scheduler):
        stats=run(a.archive,json.loads(a.profile.read_text()),a.closed_loop,a.full_games,a.deadline_ms,a.verify_traces)
    stats['above_normal']=a.above_normal
    stats['games_scheduler']=a.games_scheduler
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(stats,indent=2))
    print({key:({k:v for k,v in val.items() if k not in ('records','games')} if key in ('closed_loop','full_games','upstream_traces') else val)
           for key,val in stats.items()})
    if stats['correct']!=stats['frames'] or (a.deadline_ms is not None and stats['read_max_ms']>=a.deadline_ms):
        raise SystemExit(2)
    for key in ('closed_loop','full_games'):
        batch=stats.get(key)
        if batch and (batch['over_limit'] or batch['errors']):
            raise SystemExit(2)
    if stats.get('upstream_traces',{}).get('failed',0):
        raise SystemExit(2)
