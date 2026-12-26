"""Temporary priority of the caller's decision thread for latency experiments."""
from contextlib import contextmanager
import ctypes as ct
import sys


@contextmanager
def decision_thread(enabled=False, *, games=False):
    if enabled and games:
        raise ValueError('choose one Windows scheduling mode')
    if not (enabled or games):
        yield
        return
    if sys.platform!='win32':
        raise RuntimeError('this scheduling profile requires Windows')
    if games:
        avrt=ct.WinDLL('avrt',use_last_error=True)
        register=avrt.AvSetMmThreadCharacteristicsW
        register.argtypes=[ct.c_wchar_p,ct.POINTER(ct.c_ulong)]
        register.restype=ct.c_void_p
        revert=avrt.AvRevertMmThreadCharacteristics
        revert.argtypes=[ct.c_void_p]
        revert.restype=ct.c_int
        index=ct.c_ulong()
        handle=register('Games',ct.byref(index))
        if not handle: raise ct.WinError(ct.get_last_error())
        try:
            yield
        finally:
            if not revert(handle): raise ct.WinError(ct.get_last_error())
        return
    kernel=ct.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentThread.restype=ct.c_void_p
    kernel.GetThreadPriority.argtypes=[ct.c_void_p]
    kernel.SetThreadPriority.argtypes=[ct.c_void_p,ct.c_int]
    handle=kernel.GetCurrentThread()
    old=kernel.GetThreadPriority(handle)
    if old==0x7fffffff or not kernel.SetThreadPriority(handle,max(old,1)):
        raise ct.WinError(ct.get_last_error())
    try: yield
    finally:
        if not kernel.SetThreadPriority(handle,old):
            raise ct.WinError(ct.get_last_error())
