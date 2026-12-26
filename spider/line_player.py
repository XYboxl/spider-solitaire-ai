"""Per-game public-information adapter for the pinned daniel-ziegler/spider library."""
import ctypes as ct
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import weakref

from . import core

DEFAULT_TARGET_US = 250_000
CAPACITY = -2


class Work(ct.Structure):
    _fields_ = [('budget_us',ct.c_uint64),('elapsed_us',ct.c_uint64),('work',ct.c_uint64),
                ('beam',ct.c_uint32),('depth',ct.c_uint32),('tier',ct.c_uint32),('cached',ct.c_uint32),
                ('candidates',ct.c_uint32),('changed',ct.c_uint32)]

    def record(self):
        return {name:int(getattr(self,name)) for name,_ in self._fields_}


@lru_cache(maxsize=1)
def library():
    folder=core.ROOT/'build'/'Release'
    path=next((folder/n for n in ('spider_ziegler.dll','libspider_ziegler.so','libspider_ziegler.dylib')
               if (folder/n).is_file()),None)
    if path is None:
        raise ImportError('Build the reference adapter with python -m experiments.build_reference')
    dll=ct.CDLL(str(path))
    board=ct.POINTER(core.State)
    move=ct.POINTER(core._Move)
    i32=ct.POINTER(ct.c_int)
    signatures={
        'z_version':(ct.c_uint32,[]),'z_new':(ct.c_void_p,[]),'z_free':(None,[ct.c_void_p]),
        'z_load_ranker':(ct.c_int,[ct.c_char_p,ct.c_size_t]),
        'z_choose':(ct.c_int,[ct.c_void_p,board,ct.c_uint32,ct.c_uint64,move,ct.POINTER(Work)]),
        'z_opening':(ct.c_int,[ct.c_uint8,ct.c_uint64,board]),
        'z_reference':(ct.c_int,[ct.c_uint8,ct.c_uint64,ct.c_size_t,move,i32,i32]),
    }
    for name,(returns,params) in signatures.items():
        func=getattr(dll,name)
        func.restype,func.argtypes=returns,params
    if dll.z_version()!=3: raise ImportError('reference adapter ABI mismatch; rebuild with experiments.build_reference')
    return dll


@lru_cache(maxsize=2)
def verified_model(name):
    lock=json.loads((core.ROOT/'benchmarks/ziegler-lock.json').read_text(encoding='utf8'))
    path=core.ROOT/'build'/'reference'/lock['commit']/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=lock['sha256'][name]:
        raise ImportError('missing or invalid model; run python -m experiments.build_reference')
    return path


@lru_cache(maxsize=1)
def load_ranker():
    path=verified_model('vnet/rank.bin')
    encoded=str(path).encode('utf8')
    if not library().z_load_ranker(encoded,len(encoded)): raise ImportError('failed to load candidate ranker')


class LinePlayer:
    """Retain upstream reversible-move history and a checked continuation between real steps."""
    def __init__(self,dynamic=True,*,ranked=False,wide=False):
        self.mode=3 if wide else 2 if ranked else int(dynamic)
        self.dll=library()
        self.handle=self.dll.z_new()
        self._release=weakref.finalize(self,self.dll.z_free,self.handle)
        self.last={}

    def close(self):
        self._release()
        self.handle=None

    def reset(self):
        self.close()
        self.handle=self.dll.z_new()
        self._release=weakref.finalize(self,self.dll.z_free,self.handle)
        self.last={}

    def __enter__(self): return self
    def __exit__(self,*_): self.close()

    def choose(self,board,cap_us=DEFAULT_TARGET_US):
        if not self.handle: raise RuntimeError('closed player')
        if not 0<cap_us<=2_147_483_647: raise ValueError('invalid thinking budget')
        # A second projection makes callers passing a complete simulator state safe.
        # The planner only holds visible cards and the number of remaining stock rows.
        if not core.valid(board,public=True): raise ValueError('invalid public board')
        obs=core.observe(board)
        move,work=core._Move(),Work()
        if self.mode in (2,3) and board.suits==4: load_ranker()
        code=self.dll.z_choose(self.handle,ct.byref(obs),self.mode,cap_us,ct.byref(move),ct.byref(work))
        self.last=work.record()
        if code==CAPACITY: raise UnsupportedBoard('line-player column capacity or variant')
        if code<0: raise RuntimeError('upstream line search failed')
        return move.unpack() if code else None


class UnsupportedBoard(ValueError):
    pass


def reference_opening(suits,seed):
    if suits not in (1,2,4) or not 0<=seed<2**64: raise ValueError('invalid reference deal')
    result=core.State()
    if not library().z_opening(suits,seed,ct.byref(result)) or not core.valid(result):
        raise RuntimeError('invalid reference opening')
    return result


def reference_game(suits,seed,limit=5000):
    """Ground-truth runner for the exact upstream default; verify every move in the C++ engine."""
    moves=(core._Move*limit)()
    win,sets=ct.c_int(),ct.c_int()
    size=library().z_reference(suits,seed,limit,moves,ct.byref(win),ct.byref(sets))
    if size<0: raise RuntimeError('upstream reference failed')
    board=reference_opening(suits,seed)
    actions=[moves[i].unpack() for i in range(size)]
    for move in actions: board=core.apply(board,move)
    if bool(win.value)!=core.won(board) or sets.value!=sum(board.done):
        raise ValueError('reference replay disagrees with the local engine')
    return actions,board
