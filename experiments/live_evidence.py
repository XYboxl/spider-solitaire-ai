"""Audit the saved Microsoft Spider screenshots and input journal without accessing the desktop."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .live_acceptance import fresh, input_outcome, record, replay, report
from spider import core
from spider.live_classic import LiveClassicReader, win_screen


def audit(folder):
    prior_run=json.loads((folder/'acceptance.json').read_text(encoding='utf8'))
    names=['events.jsonl','opening-client.png','last-client.png']
    for name in ('opening-window.png','congratulations.png'):
        if (folder/name).is_file(): names.append(name)
    paths={name:folder/name for name in names}
    hashes={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()}
    if hashes['events.jsonl']!=prior_run['trace_sha256']:
        raise ValueError('the input journal differs from the saved live run')
    events=[json.loads(line) for line in paths['events.jsonl'].read_text(encoding='utf8').splitlines()]
    before,pending,steps,deals=replay(events)
    suits=int(events[0]['board']['suits'])
    if suits not in (1,2,4): raise ValueError(f'unsupported suits in live journal: {suits}')
    cfg=json.loads((core.ROOT/'profiles/classic.json').read_text(encoding='utf8'))
    cfg['live_corners']='profiles/classic-live-corners.npz'
    cfg['suits']=suits
    if steps!=prior_run['verified_actions']: raise ValueError('wrong count of live confirmations')
    for name in ('opening-window.png','opening-client.png'):
        if name not in paths: continue
        with Image.open(paths[name]) as src:
            image=src.convert('RGB')
            if name=='opening-window.png':
                if image.size!=(1026,802): raise ValueError('unexpected opening-window crop')
                image=image.crop((1,33,1025,801))
            opening=LiveClassicReader(cfg).read(np.asarray(image)).board
        if not fresh(opening, suits) or record(opening)!=events[0]['board']:
            raise ValueError(f'{name} differs from the recorded untouched opening')
    actual=None
    after=before
    markers=[]
    with Image.open(paths['last-client.png']) as src:
        frame=np.asarray(src.convert('RGB'))
        if pending is not None:
            actual,reading=input_outcome(cfg,before,pending,frame)
            after=reading.board
            if core.won(after):
                phase=prior_run.get('last_phase',{})
                if not phase.get('input_dispatched') or list(pending)!=prior_run.get('pending'):
                    raise ValueError('final input is not confirmed as dispatched in the original live report')
        else:
            reader=LiveClassicReader(cfg)
            reader.expected=before
            reading=reader.read(frame)
            if record(reading.board)!=record(before):
                raise ValueError('final screenshot differs from the last verified state')
        if reading.terminal_screen: markers.append(reading.terminal_screen)
    if 'congratulations.png' in paths:
        with Image.open(paths['congratulations.png']) as src:
            if win_screen(np.asarray(src.convert('RGB')))!='congratulations' or not core.won(after):
                raise ValueError('result panel and replayed game disagree')
        markers.append('congratulations')
    mismatch=pending is not None and actual is not None and actual!=pending
    won=core.won(after)
    deadlock=not won and pending is None and not core.legal(after)
    passed=(won or deadlock) and steps+int(actual is not None)>0
    player_type=None
    pointer_counts={}
    for event in events:
        if event['type']=='input':
            player_type=event.get('pointer','legacy')
            group=pointer_counts.setdefault(player_type,dict(inputs=0,destination_mismatches=0))
            group['inputs']+=1
        elif event['type']=='verified' and event.get('execution_mismatch'):
            pointer_counts[player_type]['destination_mismatches']+=1
    if mismatch: pointer_counts[player_type]['destination_mismatches']+=1
    return dict(game='Microsoft Spider',suits=suits,undo=False,live_run_status=prior_run['status'],
                audit_status='passed' if passed else 'incomplete', won=won, terminal_screens=markers,
                execution_mismatches=sum(g['destination_mismatches'] for g in pointer_counts.values()),
                input_methods=pointer_counts, final_move_by_rules=list(actual) if won and actual else None,
                source_hashes=hashes,opening_boards_match=True,opening=record(opening),
                inputs_recorded=sum(e['type']=='input' for e in events),
                live_confirmed=steps,actions_with_observed_outcome=steps+int(actual is not None),
                pending_requested=pending,pending_observed=actual,actual_destination_differs=mismatch,
                source_column=actual.src+1 if actual and actual.src>=0 else None,
                requested_destination=pending.dst+1 if pending and pending.src>=0 else None,
                observed_destination=actual.dst+1 if actual and actual.src>=0 else None,
                confirmed_deals=deals+int(actual is not None and actual.src<0),
                sets=sum(after.done),remaining_stock_rows=after.stock_n//10,
                terminal_by_rules=won or deadlock,last_board=record(after))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path,nargs='?',default=core.ROOT/'results/microsoft-live')
    args=cli.parse_args()
    evidence=audit(args.folder)
    report(args.folder/'evidence.json',evidence)
    print(json.dumps({k:v for k,v in evidence.items() if k not in ('source_hashes','opening','last_board')}))
    if evidence['audit_status']!='passed': raise SystemExit(2)
