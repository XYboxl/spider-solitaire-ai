"""Compare template matching with a CPU convolutional classifier on the same card corners."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter
from spider.classic import load_cards
from spider.desktop import Glyphs, Unreadable, _glyph


def examples(cards, profile, widths, variants):
    result=[]
    for card,face in sorted(cards.items()):
        for width in widths:
            scale=width/80
            resized=face.resize((width,round(107*scale)),Image.Resampling.BILINEAR)
            bg=Image.new('RGBA',resized.size,'white')
            bg.alpha_composite(resized)
            for offset_x,offset_y,blur in variants:
                img=bg.convert('RGB')
                if blur: img=img.filter(ImageFilter.GaussianBlur(blur))
                crops=[]
                for kind in ('rank','suit'):
                    x,y,w,h=profile[kind+'_box']
                    box=(round(scale*x)+offset_x,round(scale*y)+offset_y,
                         round(scale*(x+w))+offset_x,round(scale*(y+h))+offset_y)
                    crops.append(np.asarray(img.crop(box)))
                result.append((card,crops))
    return result


def patches(masks):
    windows=sliding_window_view(np.array(masks,np.float32),(3,3),axis=(1,2))
    return np.ascontiguousarray(windows.reshape(-1,12,10,9))


def forward(x,w,b,v,c):
    h=np.maximum(0,x@w+b)
    pooled=h.reshape(-1,6,2,5,2,w.shape[1]).mean((2,4)).reshape(len(x),-1)
    logits=pooled@v+c
    probs=np.exp(logits-logits.max(1,keepdims=True))
    probs/=probs.sum(1,keepdims=True)
    return probs,h,pooled


def fit(examples_,kind,classes,rng):
    masks,labels=[],[]
    for card,crops in examples_:
        try: masks.append(_glyph(crops[kind]))
        except Unreadable: continue
        labels.append(card%13 if kind==0 else card//13)
    x=patches(masks)
    labels=np.asarray(labels)
    channels=8
    params=[rng.normal(0,.28,(9,channels)),np.zeros(channels),
            rng.normal(0,.13,(30*channels,classes)),np.zeros(classes)]
    params=[np.asarray(p,np.float32) for p in params]
    momentum=[np.zeros_like(p) for p in params]
    variance=[np.zeros_like(p) for p in params]
    step=0
    for _ in range(36):
        indices=rng.permutation(len(labels))
        for j in range(0,len(indices),48):
            subset=indices[j:j+48]
            batch=x[subset]
            probs,h,pooled=forward(batch,*params)
            delta=probs
            delta[np.arange(len(batch)),labels[subset]]-=1
            delta/=len(batch)
            dpool=(delta@params[2].T).reshape(-1,6,5,channels)/4
            dh=(dpool.repeat(2,axis=1).repeat(2,axis=2))*(h>0)
            grads=[batch.reshape(-1,9).T@dh.reshape(-1,channels),
                   dh.sum((0,1,2)),pooled.T@delta,delta.sum(0)]
            step+=1
            for p,g,m,v in zip(params,grads,momentum,variance):
                m*=.9; m+=.1*g
                v*=.999; v+=.001*g*g
                p-=.006*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-7)
    return params


def collect_scores(method,items,bank,nets):
    errors=[]
    times=[]
    for target,corners in items:
        start=perf_counter_ns()
        labels=[]
        confidence=1.
        try:
            for i,kind in enumerate(('rank','suit')):
                if method=='template':
                    bank.cache.clear()  # Compare cold card-corner inference for both methods.
                    label=bank.classify(kind,corners[i])
                else:
                    prob=forward(patches([_glyph(corners[i])]),*nets[i])[0][0]
                    label=int(np.argmax(prob))
                    confidence=min(confidence,float(prob[label]))
                labels.append(label)
            prediction=labels[0]+13*labels[1]
        except Unreadable:
            prediction=-1
            confidence=-1.
        times.append((perf_counter_ns()-start)/1e6)
        errors.append((target,prediction,confidence))
    return errors,times


def metrics(scores,threshold):
    rows,times=scores
    counts=Counter('reject' if label<0 or conf<threshold else 'correct' if label==actual else 'wrong'
                   for actual,label,conf in rows)
    return dict(cards=len(rows),correct=counts['correct'],wrong_accept=counts['wrong'],rejected=counts['reject'],
                pair_mean_ms=float(np.mean(times)),pair_p99_ms=float(np.percentile(times,99)),pair_max_ms=max(times))


def run(archive_path,profile_path,output):
    cfg=json.loads(profile_path.read_text())
    bank=Glyphs(cfg)
    rng=np.random.default_rng(130047)
    training_variants=[(0,0,0),(-1,0,.25),(0,1,.25),(1,-1,.38),(1,1,.55)]
    eval_variants=[(0,0,0),(1,0,.35),(-1,1,.5)]
    with ZipFile(archive_path) as archive:
        classic=load_cards(archive)
        train=examples(classic,cfg,[64,72,80,88,96],training_variants)
        validation=examples(classic,cfg,[76,84],eval_variants)
        nets=[fit(train,i,k,rng) for i,k in enumerate((13,4))]
        scores=collect_scores('cnn',validation,bank,nets)
        # Choose the most inclusive validation threshold with zero wrong accepts;
        # the two holdout themes never participate in threshold selection.
        threshold=np.nextafter(1.,2.)
        for x in (0,.6,.75,.85,.9,.95,.98,.995,1.):
            if metrics(scores,x)['wrong_accept']==0:
                threshold=x
                break
        result=dict(seed=130047,train_cards=len(train),validation_cards=len(validation),
                    model='3x3 convolution, 8 channels, ReLU, 2x2 average pool, linear softmax head per glyph',
                    cnn_threshold=float(threshold),validation=metrics(scores,threshold),held_out={})
        for theme in ('classic','dailychallenge','high_contrast'):
            cards=classic if theme=='classic' else load_cards(archive,theme)
            test=examples(cards,cfg,[68,92,104],eval_variants)
            result['held_out'][theme]={m:metrics(collect_scores(m,test,bank,nets),0 if m=='template' else threshold)
                                       for m in ('template','cnn')}
    output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output/'glyph_cnn.npz',**{f'{kind}_{name}':p for kind,net in zip(('rank','suit'),nets)
                  for name,p in zip(('kernel','bias','dense','offset'),net)})
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    for theme,methods in result['held_out'].items():
        print(theme,methods,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('--profile',type=Path,default=Path('profiles/classic.json'))
    cli.add_argument('--out',type=Path,default=Path('results/vision-models'))
    args=cli.parse_args()
    run(args.archive,args.profile,args.out)
