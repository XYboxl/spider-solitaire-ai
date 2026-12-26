"""ctypes bridge for the optional accelerated card-column reader."""
import ctypes as ct

from . import core


class _Glyph(ct.Structure):
    _fields_=[('bits',ct.c_uint64*3),('label',ct.c_int)]


class _Layout(ct.Structure):
    _fields_=[('rank',ct.c_int*4),('suit',ct.c_int*4)]+[
        (k,ct.c_int) for k in ('edge','card_height','white','min_face','border_max','min_gap','max_gap','suits')
    ]+[('max_error',ct.c_double),('margin',ct.c_double)]


class _Column(ct.Structure):
    _fields_=[('backs',ct.c_int),('count',ct.c_int),('ys',ct.c_int*104),('cards',ct.c_int*104)]


def _bank(pair):
    masks,labels=pair
    values=(_Glyph*len(labels))()
    for entry,mask,label in zip(values,masks,labels):
        entry.label=int(label)
        for i,v in enumerate(mask.ravel()):
            if v: entry.bits[i//64]|=1<<(i%64)
    return values


class NativeColumns:
    def __init__(self,path,cfg,glyphs):
        self.lib=ct.CDLL(str(path))
        self.call=self.lib.vision_column
        self.call.restype=ct.c_int
        self.call.argtypes=[ct.c_void_p]+[ct.c_int]*5+[ct.POINTER(_Layout)]+[ct.POINTER(_Glyph),ct.c_int]*4+[
            ct.POINTER(ct.c_uint8),ct.c_int,ct.c_int,ct.POINTER(_Column)]
        self.rank=_bank(glyphs.bank['rank'])
        self.suit=_bank(glyphs.bank['suit'])
        self.rank_corner=_bank(glyphs.corners.get('rank',([],[])))
        self.suit_corner=_bank(glyphs.corners.get('suit',([],[])))
        self.stock=self.lib.vision_stock
        self.stock.argtypes=[ct.c_void_p]+[ct.c_int]*5
        self.stock.restype=ct.c_int
        self.same=self.lib.vision_same_bytes
        self.same.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t]
        self.same.restype=ct.c_bool
        self.same_rows=self.lib.vision_same_rows
        self.same_rows.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_size_t]
        self.same_rows.restype=ct.c_bool
        self.layout=_Layout((ct.c_int*4)(*cfg['rank_box']),(ct.c_int*4)(*cfg['suit_box']),cfg['edge_x'],
            cfg['card_height'],cfg.get('white',195),cfg['min_face_height'],cfg.get('back_border_max',3),
            cfg.get('min_face_gap',13),cfg.get('max_face_gap',35),cfg['suits'],glyphs.max_error,glyphs.margin)

    def read(self,tile,base,suits,expected,col):
        self.layout.suits=suits
        out=_Column()
        down,count,known=-1,-1,None
        if expected is not None:
            down=expected.hidden[col]
            count=expected.len[col]-down
            known=ct.cast(ct.byref(expected.cards[col],down),ct.POINTER(ct.c_uint8))
        ok=self.call(tile.ctypes.data,tile.shape[1],tile.shape[0],*tile.strides,ct.byref(self.layout),
                     self.rank,len(self.rank),self.suit,len(self.suit),
                     self.rank_corner,len(self.rank_corner),self.suit_corner,len(self.suit_corner),
                     known,count,down,ct.byref(out))
        if not ok: return None
        return out.backs,[(base+out.ys[i],out.cards[i]) for i in range(out.count)]

    def stock_rows(self,tile):
        return self.stock(tile.ctypes.data,tile.shape[1],tile.shape[0],*tile.strides)


def load_columns(cfg,glyphs):
    root=core.ROOT/'build'
    for folder in (root/'Release',root):
        for name in ('spider_vision.dll','libspider_vision.so','libspider_vision.dylib'):
            path=folder/name
            if path.is_file(): return NativeColumns(path,cfg,glyphs)
    return None
