"""Persistent ctypes wrapper for the self-owned Rust engine (`spider_engine.dll`)."""
import ctypes as ct
import hashlib
import json
import os
import sys
from pathlib import Path
from . import core

ROOT = core.ROOT
LOCK_PATH = ROOT / 'benchmarks' / 'ziegler-lock.json'
PHASE4_MODELS_PATH = ROOT / 'benchmarks' / 'phase4-models.json'
ENGINE_VERSION = 1

MODE_FAST = 1
MODE_MAX = 2
DEFAULT_FAST_US = 250_000
DEFAULT_MAX_US = 1_500_000


class UnsupportedBoard(ValueError):
    """Raised when a board cannot be handled by the standard 48-card fixed-rule engine."""


class CStats(ct.Structure):
    _fields_ = [
        ('budget_us', ct.c_uint64),
        ('elapsed_us', ct.c_uint64),
        ('work', ct.c_uint64),
        ('beam', ct.c_uint32),
        ('depth', ct.c_uint32),
        ('tier', ct.c_uint32),
        ('cached', ct.c_uint32),
        ('candidates', ct.c_uint32),
        ('changed', ct.c_uint32),
        ('worlds', ct.c_uint32),
        ('rollouts', ct.c_uint64),
        ('net_evals', ct.c_uint64),
        ('endgame_solved', ct.c_uint32),
        ('pruned_lost', ct.c_uint32),
    ]

    def as_dict(self):
        return {name: int(getattr(self, name)) for name, _ in self._fields_}


def _dll_name():
    if os.name == 'nt':
        return 'spider_engine.dll'
    return 'libspider_engine.dylib' if sys.platform == 'darwin' else 'libspider_engine.so'


def _verify_file(path, expected_sha256):
    if not path.is_file():
        raise FileNotFoundError(f'Missing model file: {path}')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(f'Checksum mismatch for {path}: {actual} != {expected_sha256}')


def _resolve_path(raw):
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def _model_paths():
    lock = json.loads(LOCK_PATH.read_text(encoding='utf8'))
    ref_dir = ROOT / 'build' / 'reference' / lock['commit']
    sha = lock['sha256']
    default_val = ref_dir / 'web/static/nets/value.bin'
    default_rnk = ref_dir / 'vnet/rank.bin'

    env_val = os.environ.get('SPIDER_VALUE_NET', '').strip()
    env_rnk = os.environ.get('SPIDER_RANKER_NET', '').strip()

    val_path = None
    val_sha = None
    rnk_path = None
    rnk_sha = None

    if env_val:
        val_path = _resolve_path(env_val)
    elif PHASE4_MODELS_PATH.is_file():
        reg = json.loads(PHASE4_MODELS_PATH.read_text(encoding='utf8'))
        active = reg.get('active')
        if active:
            entry = reg.get('models', {}).get(active)
            if not entry:
                raise RuntimeError(f'Active Phase 4 model {active!r} missing from {PHASE4_MODELS_PATH}')
            val_path = _resolve_path(entry['path'])
            val_sha = entry.get('sha256')
            if entry.get('ranker_path'):
                rnk_path = _resolve_path(entry['ranker_path'])
                rnk_sha = entry.get('ranker_sha256')

    if val_path is None:
        val_path = default_val
        val_sha = sha['web/static/nets/value.bin']
    if env_rnk:
        rnk_path = _resolve_path(env_rnk)
        rnk_sha = None
    elif rnk_path is None:
        rnk_path = default_rnk
        rnk_sha = sha['vnet/rank.bin']

    if val_sha:
        _verify_file(val_path, val_sha)
    elif not val_path.is_file():
        raise FileNotFoundError(f'Missing value net file: {val_path}')

    if rnk_sha:
        _verify_file(rnk_path, rnk_sha)
    elif not rnk_path.is_file():
        raise FileNotFoundError(f'Missing ranker net file: {rnk_path}')

    return str(val_path), str(rnk_path)


_LIB = None
_MODELS_LOADED = False


def _load():
    global _LIB, _MODELS_LOADED
    if _LIB is None:
        dll_path = ROOT / 'build' / 'Release' / _dll_name()
        if not dll_path.is_file():
            raise RuntimeError(f'Missing Rust engine library {dll_path}; run build.ps1 first')
        lib = ct.CDLL(str(dll_path))
        lib.e_version.restype = ct.c_uint32
        lib.e_version.argtypes = []
        if lib.e_version() != ENGINE_VERSION:
            raise RuntimeError(f'spider_engine version mismatch: expected {ENGINE_VERSION}')

        lib.e_load_models.restype = ct.c_int
        lib.e_load_models.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_char_p, ct.c_size_t]
        lib.e_new.restype = ct.c_void_p
        lib.e_new.argtypes = [ct.c_uint8, ct.c_uint32, ct.c_uint32]
        lib.e_free.restype = None
        lib.e_free.argtypes = [ct.c_void_p]
        lib.e_reset.restype = None
        lib.e_reset.argtypes = [ct.c_void_p]
        lib.e_choose.restype = ct.c_int
        lib.e_choose.argtypes = [
            ct.c_void_p,
            ct.POINTER(core.State),
            ct.c_uint64,
            ct.POINTER(core._Move),
            ct.POINTER(CStats),
        ]
        _LIB = lib

    if not _MODELS_LOADED:
        val_p, rnk_p = _model_paths()
        vb = val_p.encode('utf8')
        rb = rnk_p.encode('utf8')
        if _LIB.e_load_models(vb, len(vb), rb, len(rb)) != 1:
            raise RuntimeError('e_load_models failed to load value.bin or rank.bin')
        _MODELS_LOADED = True
    return _LIB


def _normalize_mode(mode):
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key in ('strong-fast', 'fast'):
            return MODE_FAST
        if key in ('strong-max', 'max', 'strong'):
            return MODE_MAX
    elif mode in (MODE_FAST, MODE_MAX):
        return int(mode)
    raise ValueError(f'unknown engine mode: {mode!r}')


class EnginePlayer:
    """Stateful single-game Rust search & multi-world player."""

    def __init__(self, suits=4, mode='strong-max', target_us=None, threads=0):
        if suits not in (1, 2, 4):
            raise ValueError(f'unsupported suit count: {suits}')
        self.lib = _load()
        self.suits = int(suits)
        self.mode = _normalize_mode(mode)
        self.threads = int(threads)
        default_us = DEFAULT_FAST_US if self.mode == MODE_FAST else DEFAULT_MAX_US
        self.target_us = default_us if target_us is None else int(target_us)
        if not 0 < self.target_us <= 2_147_483_647:
            raise ValueError('invalid search time target')
        self.handle = self.lib.e_new(self.suits, self.mode, self.threads)
        if not self.handle:
            raise RuntimeError('e_new failed to create EnginePlayer')
        self.last = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()

    def close(self):
        handle = getattr(self, 'handle', None)
        if handle:
            self.lib.e_free(handle)
            self.handle = None

    def reset(self):
        if not self.handle:
            raise RuntimeError('EnginePlayer already closed')
        self.lib.e_reset(self.handle)
        self.last = {}

    def choose(self, board, target_us=None):
        if not self.handle:
            raise RuntimeError('EnginePlayer already closed')
        if board.suits != self.suits:
            raise UnsupportedBoard(f'EnginePlayer configured for {self.suits} suits, got {board.suits}')
        if board.allow_empty or any(int(board.len[c]) > 48 for c in range(10)):
            raise UnsupportedBoard('EnginePlayer requires allow_empty=False and column len <= 48')
        obs = core.observe(board)
        cap = self.target_us if target_us is None else int(target_us)
        if not 0 < cap <= 2_147_483_647:
            raise ValueError('invalid search time target')
        act = core._Move()
        stats = CStats()
        rc = self.lib.e_choose(self.handle, ct.byref(obs), cap, ct.byref(act), ct.byref(stats))
        self.last = stats.as_dict()
        if rc == 1:
            return act.unpack()
        if rc == 0:
            return None
        if rc == -2:
            raise UnsupportedBoard('board rejected by Rust public-state validator')
        raise RuntimeError(f'e_choose failed with status {rc}')
