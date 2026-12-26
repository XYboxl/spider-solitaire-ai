"""Python boundary for the C++17 Spider engine. The controller owns the real deck."""
import ctypes as ct
import os
from pathlib import Path
import sys
from typing import NamedTuple


def resource_root():
    """Return bundle resource root when frozen with PyInstaller, else repo root."""
    if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[1]


ROOT = resource_root()
UNKNOWN = 255
U8 = ct.c_uint8
U64 = ct.c_uint64
POLICY_SEED_BASE = 0xa0761d6478bd642f
STRONG_FAST = 1
STRONG_MAX = 2
REFERENCE = 3
REFERENCE_RANKED = 4
STRONG = STRONG_MAX
ROUTE_IDS = (STRONG_FAST, STRONG_MAX, REFERENCE, REFERENCE_RANKED)
ROUTE_NAMES = {
    'strong-fast': STRONG_FAST,
    'fast': STRONG_FAST,
    'strong-max': STRONG_MAX,
    'max': STRONG_MAX,
    'strong': STRONG_MAX,
    'auto': STRONG_MAX,
    'reference': REFERENCE,
    'reference-ranked': REFERENCE_RANKED,
}
ROUTE_USAGE = 'strong-fast|strong-max|strong|reference|reference-ranked|1..4'


def route_number(value):
    """Map canonical route names or integer IDs (1..4) to route numbers."""
    if isinstance(value, str):
        key = value.strip().lower()
        if key in ROUTE_NAMES:
            return ROUTE_NAMES[key]
        return int(key)
    return int(value)


def selected_route(suits, route):
    if suits not in (1, 2, 4):
        raise ValueError('suits must be 1, 2 or 4')
    if isinstance(route, str):
        route = route_number(route)
    if route not in ROUTE_IDS:
        raise ValueError('unknown search route')
    return route


class State(ct.Structure):
    _fields_ = [('cards', U8 * 104 * 10), ('len', U8 * 10), ('hidden', U8 * 10),
                ('stock', U8 * 50), ('stock_n', U8), ('done', U8 * 4),
                ('suits', U8), ('allow_empty', ct.c_bool)]

    def copy(self):
        return State.from_buffer_copy(self)


class Move(NamedTuple):
    src: int
    start: int
    dst: int


class _Move(ct.Structure):
    _fields_ = [('src', ct.c_int), ('start', ct.c_int), ('dst', ct.c_int)]

    def unpack(self):
        return Move(self.src, self.start, self.dst)


def _load():
    names = ('spider_native.dll', 'libspider_native.so', 'libspider_native.dylib')
    paths = [ROOT / 'build' / sub / name for sub in ('Release', '') for name in names]
    if os.environ.get('SPIDER_DLL'):
        paths.insert(0, Path(os.environ['SPIDER_DLL']))
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise ImportError("Build the native engine first (Windows: .\\build.ps1)")
    lib = ct.CDLL(str(path.resolve()))
    ptr = ct.POINTER(State)
    specs = {
        'state_size': (ct.c_size_t, []),
        'state_initial': (ct.c_int, [ptr, U64, ct.c_int, ct.c_bool]),
        'state_observe': (None, [ptr, ptr]),
        'state_sample': (ct.c_int, [ptr, U64, ptr]),
        'state_valid': (ct.c_bool, [ptr, ct.c_bool]),
        'state_won': (ct.c_bool, [ptr]), 'state_key': (U64, [ptr]), 'policy_key': (U64,[ptr]),
        'state_legal': (ct.c_int, [ptr, ct.POINTER(_Move), ct.c_int]),
        'state_apply': (ct.c_bool, [ptr, _Move]),
        'state_apply_batch': (None, [ptr, ct.POINTER(_Move), ct.POINTER(U8), ct.c_int, ct.c_int]),
    }
    for name, (restype, argtypes) in specs.items():
        func = getattr(lib, name)
        func.restype, func.argtypes = restype, argtypes
    if lib.state_size() != ct.sizeof(State):
        raise ImportError('Incompatible native state layout')
    return lib


lib = _load()


def initial(seed, suits=4, allow_empty=False):
    out = State()
    if not lib.state_initial(out, seed, suits, allow_empty):
        raise ValueError('suits must be 1, 2 or 4')
    return out


def observe(state):
    out = State()
    lib.state_observe(state, out)
    return out


def valid(state, public=False):
    return lib.state_valid(state, public)


def sample(belief, seed):
    if not valid(belief, public=True):
        raise ValueError('inconsistent observation')
    out = State()
    if not lib.state_sample(belief, seed, out):
        raise ValueError('cannot sample this observation')
    return out


def key(state):
    return lib.state_key(state)


def policy_key(state):
    return lib.policy_key(state)


def won(state):
    return lib.state_won(state)


def legal(state):
    buf = (_Move * 128)()
    n = lib.state_legal(state, buf, len(buf))
    if n > len(buf):
        buf = (_Move * n)()
        lib.state_legal(state, buf, n)
    return [buf[i].unpack() for i in range(n)]


def apply(state, move):
    out = state.copy()
    if not lib.state_apply(out, _Move(*move)):
        raise ValueError(f'illegal move {move}')
    return out


def apply_batch(states, moves, workers=1):
    """Advance independent boards, returning contiguous states and a success mask."""
    if len(states) != len(moves) or workers < 1:
        raise ValueError('expected equally sized batches and a positive worker count')
    n = len(states)
    out, ops, ok = (State * n)(*states), (_Move * n)(*(_Move(*m) for m in moves)), (U8 * n)()
    lib.state_apply_batch(out, ops, ok, n, workers)
    return out, list(map(bool, ok))


def decide(state, visited=(), seed=1, route=STRONG, budget_us=None, *, remembered=False):
    if not valid(state, public=True):
        raise ValueError('invalid observation')
    route=selected_route(state.suits,route)
    if budget_us is None:
        from .policy import default_target
        budget_us=default_target(route)
    if not 0 < budget_us <= 2_147_483_647:
        raise ValueError('invalid observation or decision budget')
    from .policy import Policy
    with Policy(route, budget_us) as policy:
        return policy.choose(state, visited, seed, remembered=remembered) or Move(-2, 0, 0)
