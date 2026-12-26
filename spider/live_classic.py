"""Match the subpixel-filtered corners drawn by Microsoft Solitaire's Classic theme."""
import argparse
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from . import core
from .desktop import Reader, Reading, Unreadable, _runs


def dialog_tiles(rgb):
    image=Image.fromarray(rgb)
    boxes=((303,46,413,92),(213,417,303,451),(412,417,491,451))
    return np.stack([np.asarray(image.crop(box).resize((64,24),Image.Resampling.BILINEAR))
                     for box in boxes])


@lru_cache(maxsize=1)
def _dialog_reference():
    with Image.open(core.ROOT/'profiles'/'classic-win-dialog.png') as image:
        return np.array(image.convert('RGB'),dtype=np.int16).reshape(3,24,64,3)


def win_screen(rgb):
    """Recognize the Classic win celebration or the Chinese end-of-game panel."""
    if rgb.dtype!=np.uint8 or rgb.shape!=(768,1024,3): return None
    tiles=dialog_tiles(rgb).astype(np.int16)
    if np.all(np.abs(tiles-_dialog_reference()).mean(axis=(1,2,3))<10):
        return 'congratulations'
    # Eight illuminated destinations occupy the bottom of the Classic win
    # animation while the tableau above them is predominantly green felt.
    lit=[(rgb[567:656,x+5:x+70].min(2)>224).mean() for x in range(25,800,99)]
    if min(lit)<.70: return None
    green=[]
    for x in range(25,990,99):
        patch=rgb[82:156,x+8:x+70].astype(np.int16)
        green.append(((patch[:,:,1]>patch[:,:,0]+24)&(patch[:,:,1]>patch[:,:,2]+8)).mean())
    return 'victory_animation' if sum(v>.68 for v in green)>=8 else None


def make_templates(archive, output):
    from .classic import load_cards
    with ZipFile(archive) as z:
        cards=load_cards(z)
    bank=[]
    whole=[]
    for card in range(52):
        face=cards[card]
        bg=Image.new('RGBA', face.size, 'white')
        bg.alpha_composite(face)
        green=bg.getchannel('G')
        whole.append(np.array(bg.convert('RGB').resize((32,43),Image.Resampling.BILINEAR))[2:-2,2:-2])
        sx,sy=face.width/79.5,face.height/107
        phases=[]
        for dy in (-1.5,-.75,0,.75,1.5):
            for dx in (-1.5,-.75,0,.75,1.5):
                patch=green.transform((15,25),Image.Transform.AFFINE,
                      (sx,0,(2+dx)*sx,0,sy,(3+dy)*sy),Image.Resampling.BILINEAR)
                phases.append(255-np.asarray(patch))
        bank.append(phases)
    np.savez_compressed(output, corners=np.asarray(bank), faces=np.asarray(whole))


class LiveClassicReader(Reader):
    def __init__(self, cfg):
        super().__init__(cfg)
        with np.load(core.ROOT/cfg['live_corners'],allow_pickle=False) as data:
            self.templates=data['corners'].astype(np.float32)/255
            self.faces=data['faces'].astype(np.float32)/255
        self._matches={}
        self._last_columns={}

    def read(self,rgb):
        if self.expected is not None and core.won(self.expected):
            marker=win_screen(rgb)
            if marker:
                return Reading(self.expected.copy(),[[] for _ in range(10)],[],marker)
        return super().read(rgb)

    def _read_done(self,rgb,b):
        left=104-b.stock_n-sum(b.len)
        if left<0 or left%13: raise Unreadable('tableau and stock do not conserve full sets')
        if not left: return
        y=self.cfg['done_slots'][0][1]
        count=left//13
        if count>8: raise Unreadable('too many completed sets')
        for i in range(count):
            x=98+round(i*25.6)
            cols=7 if i+1<count else self.faces.shape[2]
            matches=[]
            for dx in (0,-1,1):
                crop=rgb[y:y+107,x+dx:x+dx+80]
                actual=np.asarray(Image.fromarray(crop).resize((32,43),Image.Resampling.BILINEAR))[2:-2,2:2+cols]
                if rgb[y+2,x+dx+18].min()<185: continue
                field=actual.astype('f')/255
                errors=np.square(self.faces[:13*b.suits,:,:cols]-field).mean((1,2,3))
                pick=int(errors.argmin())
                if pick%13==12 and errors[pick]<.035: matches.append((errors[pick],pick))
            if not matches: raise Unreadable(f'unrecognized collected king {i+1} of {count}')
            b.done[min(matches)[1]//13]+=1

    def _corner_card(self, rgb, x, y, gap, known):
        if gap==self.cfg['card_height']:
            area=rgb[y:y+gap,x:x+self.cfg['card_width']]
            if area.shape[:2]!=(gap,self.cfg['card_width']): raise Unreadable('incomplete top card')
            sample=np.asarray(Image.fromarray(area).resize((32,43),Image.Resampling.BILINEAR))[2:-2,2:-2]
            field=sample.astype(np.float32)/255
            clear_end=self.cfg.get('live_tool_bar_y',round(694*self.cfg['size'][1]/768))
            clear=min(len(field),(clear_end-y)*43//gap-3)
            if clear<8: raise Unreadable('too little of the final face is visible above the controls')
            field=field[:clear]
            faces=self.faces[:13*self.cfg['suits'],:clear]
            errors=np.square(faces-field).mean(axis=(1,2,3))
            order=np.argsort(errors)
            best=int(order[0])
            rival=int(order[1])
            distinct=np.max(np.abs(faces[best]-faces[rival]),axis=2)>.10
            if not np.any(distinct): raise Unreadable('complete card templates coincide')
            best_detail=float(np.square(faces[best][distinct]-field[distinct]).mean())
            next_detail=float(np.square(faces[rival][distinct]-field[distinct]).mean())
            if errors[best]>.065 or next_detail-best_detail<max(.004,.15*next_detail):
                raise Unreadable('ambiguous complete card')
            if clear<len(sample):
                corner,_=self._corner_card(rgb,x,y,min(28,clear_end-y),known)
                if corner!=best: raise Unreadable('complete card disagrees with corner')
            return best,float(errors[best])
        height=min(25,gap-3)
        if height<8:
            if known!=core.UNKNOWN: return known,0.
            raise Unreadable('unseen card has too little visible rank')
        area=rgb[y+3:y+3+height,x+2:x+17]
        if area.shape!=(height,15,3): raise Unreadable('corner extends outside the game')
        key=(area.tobytes(),known,self.cfg['suits'])
        if key in self._matches: return self._matches[key]
        g=1-area[:,:,1].astype(np.float32)/255
        red=np.any(area[:,:,0].astype(np.int16)-area[:,:,1]>70)
        ids=np.asarray([c for c in range(self.cfg['suits']*13) if c//13%2==int(red)])
        if not len(ids): raise Unreadable('card color conflicts with suit mode')
        # Each phase is one texture-sampling alignment. Compare fractional ink
        # coverage directly to preserve thin strokes and distinguish 3 from 8.
        delta=self.templates[ids,:,:height]-g
        err=np.square(delta)
        def label_score(errors,labels,prior):
            scores=sorted((float(errors[labels==label].min()),int(label)) for label in set(labels))
            cost,label=scores[0]
            if cost>.09: raise Unreadable('live glyph mismatch')
            if len(scores)>1 and scores[1][0]-cost<.005:
                for d,i in scores:
                    if i==prior and d<=cost+.005: return i,d
                raise Unreadable('ambiguous live glyph')
            return label,cost
        rank,rcost=label_score(err[:,:,:min(height,13)].mean((2,3)).min(1),ids%13,
                               known%13 if known!=core.UNKNOWN else -1)
        if height>=19:
            suit,scost=label_score(err[:,:,14:].mean((2,3)).min(1),ids//13,
                                   known//13 if known!=core.UNKNOWN else -1)
        elif len(set(ids//13))==1:
            suit,scost=int(ids[0]//13),0.
        elif known!=core.UNKNOWN and known//13%2==int(red):
            suit,scost=known//13,0.
        else:
            raise Unreadable('unobserved suit is covered')
        best,cost=suit*13+rank,(rcost+scost)/2
        if len(self._matches)>4096: self._matches.clear()
        self._matches[key]=best,cost
        return best,cost

    def _column(self,rgb,x,col):
        cfg=self.cfg
        lo=cfg['table_y'][0]
        base_hi=cfg.get('live_table_bottom',round(.90*cfg['size'][1]))
        hi=base_hi
        # Long real columns can pass the stock's top edge. The green felt
        # between this column and any lower control delimits its own region.
        strip=rgb[lo:hi,x+4:x+cfg['card_width']-4:5].astype(np.int16)
        felt=(strip[:,:,1]>strip[:,:,0]+20)&(strip[:,:,1]>strip[:,:,2]+8)
        blank=(felt.mean(axis=1)>.91).astype(np.int8)
        gaps=np.flatnonzero(np.convolve(blank,np.ones(6,dtype=np.int8),'valid')==6)
        under_toolbar=False
        if len(gaps):
            hi=max(lo+8,lo+int(gaps[0]))
        else:
            bar_y=cfg.get('live_tool_bar_y',round(694*cfg['size'][1]/768))
            lower=rgb[hi:,x+6:x+cfg['card_width']-6:3].astype(np.int16)
            ys=np.arange(hi,rgb.shape[0])[:,None]
            paper=(lower.min(2)>102)&(np.ptp(lower,axis=2)<25)&((ys<=bar_y)|(lower.max(2)<195))
            felt_bar=(lower[:,:,1]>lower[:,:,0]+15)&(lower[:,:,1]>lower[:,:,2]+5)
            outside=np.convolve(((paper.mean(1)<.24)|(felt_bar.mean(1)>.30)).astype(np.int8),
                                np.ones(4,dtype=np.int8),'valid')
            ends=np.flatnonzero(outside==4)
            if not len(ends):
                hi=rgb.shape[0]
                under_toolbar=True
            elif int(ends[0])>0:
                hi+=int(ends[0])
                under_toolbar=True
        column=rgb[lo:hi,x:x+cfg['card_width']]
        cache_slice=rgb[lo:rgb.shape[0] if under_toolbar else hi,x:x+cfg['card_width']]
        expected=self.expected
        known=tuple(expected.cards[col][expected.hidden[col]:expected.len[col]]) if expected is not None else ()
        memo=(known,expected.hidden[col] if expected is not None else None)
        old=self._last_columns.get(col)
        if old is not None and old[0]==memo and np.array_equal(old[1],cache_slice): return old[2]
        runs=_runs(column[:,cfg['edge_x']].min(1)>cfg['white'])
        backs=0
        first=None
        for run in runs:
            if len(run)>=cfg['min_face_height']:
                first=lo+int(run[0]);break
            if len(run)<=cfg['back_border_max']: backs+=1
        if first is None:
            if backs: raise Unreadable(f'column {col+1} has backs without a face')
            result=(0,[])
        else:
            if backs>(5 if col<4 else 4): raise Unreadable(f'too many backs in column {col+1}')
            end=hi if under_toolbar else lo+int(runs[-1][-1])+1
            distance=end-cfg['card_height']-first
            if abs(distance)<=7 and abs(first-(lo+13*backs))<=6:
                # The game's hint glow masks a few white edge pixels. Its full
                # face still starts immediately below the fixed-height backs.
                first=lo+13*backs
                distance=0
            elif distance < -3 and not under_toolbar:
                raise Unreadable(f'incomplete face in column {col+1}')

            def solve_distance(dist):
                if dist<-3: return []
                if abs(dist)<=3: counts=[1]
                elif expected is not None and backs==expected.hidden[col] and len(known)>1: counts=[len(known)]
                else: counts=range(1+max(1,(dist-2+34)//35),2+(dist+2)//10)
                found=[]
                for n in counts:
                    if n>104-backs: continue
                    ys=[first] if n==1 else [first+round(dist*i/(n-1)) for i in range(n)]
                    target=known if expected is not None and expected.hidden[col]==backs and len(known)==n else [core.UNKNOWN]*n
                    rows=[]
                    cost=0.
                    try:
                        for i,y in enumerate(ys):
                            gap=ys[i+1]-y if i+1<n else cfg['card_height']
                            try:
                                c,err=self._corner_card(rgb,x,y,gap,target[i])
                                if target[i]!=core.UNKNOWN and c!=target[i]: raise Unreadable('observed card changed')
                            except Unreadable:
                                shifts=[]
                                for shift in (-2,-1,1,2,-3,3):
                                    try: candidate,score=self._corner_card(rgb,x,y+shift,gap,target[i])
                                    except Unreadable: continue
                                    if target[i] in (core.UNKNOWN,candidate):
                                        shifts.append((score+.001*abs(shift),candidate))
                                if not shifts: raise
                                err,c=min(shifts)
                            rows.append((y,c));cost+=err
                    except Unreadable: continue
                    found.append((cost/n,rows))
                return found

            solutions=solve_distance(distance)
            if not solutions and under_toolbar:
                min_dist=max(1,base_hi-cfg['card_height']-first)
                max_dist=rgb.shape[0]-cfg['card_height']-first
                if max_dist>=min_dist:
                    cands=list(range(min_dist,max_dist+1,4))
                    if cands[-1]!=max_dist: cands.append(max_dist)
                    best_by_cards={}
                    for cand in cands:
                        for score,rows in solve_distance(cand):
                            cards=tuple(c for _,c in rows)
                            prev=best_by_cards.get(cards)
                            if prev is None or score<prev[0]:
                                best_by_cards[cards]=(score,rows)
                    solutions=list(best_by_cards.values())
            solutions.sort(key=lambda item:item[0])
            if not solutions or (len(solutions)>1 and solutions[1][0]-solutions[0][0]<.003):
                raise Unreadable(f'ambiguous live column {col+1}, backs={backs}, span={distance}')
            result=(backs,solutions[0][1])
        self._last_columns[col]=(memo,cache_slice.copy(),result)
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    make_templates(args.archive,args.output)
