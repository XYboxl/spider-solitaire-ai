"""Generate a Classic-theme glyph profile from an installed Microsoft game archive."""
import argparse
import io
import json
from pathlib import Path
import re
import struct
import subprocess
from zipfile import ZipFile
import zlib
import numpy as np
from PIL import Image
from .desktop import _corner, _glyph, _tile


def resource(archive,name):
    info=archive.getinfo(name)
    if info.compress_type!=34:
        return archive.read(info)
    with Path(archive.filename).open('rb') as f:
        f.seek(info.header_offset)
        header=f.read(30)
        n,e=struct.unpack_from('<HH',header,26)
        f.seek(n+e,1)
        packed=f.read(info.compress_size)
    try:
        import brotli
        data=brotli.decompress(packed)
    except ImportError:
        script="process.stdout.write(require('node:zlib').brotliDecompressSync(require('node:fs').readFileSync(0)))"
        data=subprocess.run(['node','-e',script],input=packed,stdout=subprocess.PIPE,check=True).stdout
    if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:
        raise ValueError('corrupt theme resource')
    return data


def load_cards(archive,theme='classic'):
    root=f'themes/large/{theme}/cards/atlas.'
    data=resource(archive,root+'atlasindex')
    atlas=Image.open(io.BytesIO(resource(archive,root+'webp'))).convert('RGBA')
    cards={}
    prefix=re.escape(f'themes\\large\\{theme}\\cards\\'.encode())
    matches=list(re.finditer(prefix+rb'([0-9]{1,2})([shcd])\x00',data))
    strides={right.start()-left.start() for left,right in zip(matches,matches[1:])}
    if len(matches)!=52 or len(strides)!=1:
        raise ValueError('unsupported card atlas record layout')
    # The fixed-size filename field is padded to the longest name in the
    # table. Nine little-endian uint32 fields follow it in each record.
    name_bytes=strides.pop()-9*4
    for match in matches:
        rank=int(match[1])-1
        suit=b'shcd'.index(match[2])
        offset=match.start()+name_bytes
        if offset<match.end() or any(data[match.end():offset]):
            raise ValueError('invalid card atlas name padding')
        page,x,y,w,h=struct.unpack_from('<5I',data,offset)
        if page or not (w>0 and h>0 and x+w<=atlas.width and y+h<=atlas.height):
            raise ValueError('unsupported card atlas layout')
        cards[suit*13+rank]=atlas.crop((x,y,x+w,y+h))
    if len(cards)!=52: raise ValueError('incomplete classic card atlas')
    return cards


def profile(cards,suits):
    # Game-space coordinates on a 1024 x 768 surface. The outer Windows title
    # bar is absent when the input origin is the upper-left client pixel.
    cfg=dict(title='Solitaire & Casual Games',size=[1024,768],suits=suits,
        x=[26,125,224,323,422,521,620,719,818,917],table_y=[71,550],
        edge_x=20,card_width=80,card_height=107,rank_box=[2,4,13,12],
        suit_box=[2,17,13,12],min_face_height=7,min_face_gap=13,
        back_border_max=4,min_rank_height=8,white=185,max_error=.165,margin=.012,
        stock_band=[812,574,40,72],stock_rgb=[[0,50,90],[120,205,255]],
        done_slots=[[26+i*24,560] for i in range(8)],done_rgb=[[190,190,190],[255,255,255]],
        deal_point=[865,615],undo_point=[870,734],glyphs={'rank':{},'suit':{}},corners={'rank':{},'suit':{}})
    for card,face in sorted(cards.items()):
        rank,suit=card%13,card//13
        face=face.resize((80,107),Image.Resampling.BILINEAR)
        bg=Image.new('RGBA',face.size,'white')
        bg.alpha_composite(face)
        pixels=np.asarray(bg.convert('RGB'))
        for name,label in [('rank',rank),('suit',suit)]:
            tile=_tile(pixels,0,0,cfg[name+'_box'])
            for field,mask in [('glyphs',_glyph(tile)),('corners',_corner(tile))]:
                variants=cfg[field][name].setdefault(str(label),[])
                values=mask.astype(int).ravel().tolist()
                if values not in variants: variants.append(values)
    return cfg


def scale_classic_profile(cfg,width,height):
    """Keep one calibrated geometry for proportional resizes of the 4:3 client."""
    base_w,base_h=cfg['size']
    if width<=0 or height<=0 or abs(width*base_h-height*base_w)>max(base_w,base_h)*2:
        raise ValueError('classic automatic scaling requires the calibrated aspect ratio')
    if [width,height]==list(cfg['size']): return cfg
    result=cfg.copy()
    sx,sy=width/base_w,height/base_h
    def transform(values,scales):
        return [round(value*s) for value,s in zip(values,scales)]
    result['size']=[width,height]
    result['x']=[round(x*sx) for x in cfg['x']]
    result['table_y']=[round(y*sy) for y in cfg['table_y']]
    for name in ('rank_box','suit_box','stock_band'):
        if name in cfg: result[name]=transform(cfg[name],(sx,sy,sx,sy))
    for name in ('deal_point','undo_point'):
        result[name]=transform(cfg[name],(sx,sy))
    for name in ('done_slots','stock_probes'):
        if name in cfg: result[name]=[transform(pos,(sx,sy)) for pos in cfg[name]]
    for name in ('edge_x','card_width'):
        result[name]=round(cfg[name]*sx)
    for name,default in [('card_height',107),('min_face_height',7),('min_face_gap',13),
                         ('max_face_gap',35),('back_border_max',4),('min_rank_height',8)]:
        result[name]=max(1,round(cfg.get(name,default)*sy))
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--suits',type=int,choices=(1,2,4),default=4)
    cli.add_argument('--width',type=int,default=1024)
    cli.add_argument('--height',type=int,default=768)
    a=cli.parse_args()
    with ZipFile(a.archive) as archive:
        cfg=scale_classic_profile(profile(load_cards(archive),a.suits),a.width,a.height)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(cfg,separators=(',',':')),encoding='utf8')


if __name__=='__main__': main()
