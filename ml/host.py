# SPDX-License-Identifier: Apache-2.0
"""Optional Linux x86-64 API. Keep OS resources in the host process."""
from contextlib import contextmanager
import ctypes as c
import os
from pathlib import Path
import threading

_lib = c.CDLL(str(Path(__file__).parent / "build/libmlhost.so"), use_errno=True)


def _api(name, result, *args):
    fn = getattr(_lib, "ml_" + name)
    fn.argtypes, fn.restype = args, result
    return fn


_i, _n, _ptr = c.c_int, c.c_size_t, c.c_void_p
avx2 = _api("avx2", _i)
vnni = _api("vnni", _i)
mxcsr = _api("mxcsr", c.c_uint)
_flush = _api("flush", None, _i)
_restore = _api("restore", None, c.c_uint)
_dot = _api("dot", _i, c.c_char_p, c.c_char_p, _n, c.POINTER(c.c_int64), _i)
_qlinear = _api("qlinear", _i, _ptr, _ptr, _ptr, _n, _n, _n)
_cast = _api("cast", None, c.POINTER(c.c_int32), c.POINTER(c.c_float), _n)
_trunc = _api("trunc", None, c.POINTER(c.c_float), c.POINTER(c.c_int32), _n)
_bind = _api("bind", _i, _ptr, _n, _i)
_direct = _api("direct", _i, _i, c.c_int64, _n, _ptr, _i)
_shared = _api("shared", _ptr, _n)
_detach = _api("detach", _i, _ptr)


def check(err):
    if err:
        raise OSError(err, os.strerror(err))


@contextmanager
def flush_denormals(enabled=True):
    """Thread-local. Only use synchronously, with no thread or task switches."""
    old = mxcsr()
    try:
        _flush(bool(enabled))
        yield
    finally:
        _restore(old)


def dot(a, b, *, simd=True):
    a, b = bytes(a), bytes(b)
    if len(a) != len(b):
        raise ValueError("different dot product lengths")
    result = c.c_int64()
    if simd not in (True, False, "avx2"):
        raise ValueError("use True, False or 'avx2'")
    status = _dot(a, b, len(a), c.byref(result), 2 if simd == "avx2" else int(simd))
    if status < 0:
        check(-status)
    return result.value


def cast_i32(values):
    if any(not isinstance(x, int) or not -(2**31) <= x < 2**31 for x in values):
        raise ValueError("expected int32")
    data = (c.c_int32 * len(values))(*values)
    floats = (c.c_float * len(values))()
    _cast(data, floats, len(data))
    return list(floats)


def trunc_f32(values):
    data = (c.c_float * len(values))(*values)
    out = (c.c_int32 * len(values))()
    _trunc(data, out, len(data))
    return list(out)


def node_id(node):
    if not isinstance(node, int) or not 0 <= node < 1024:
        raise ValueError("invalid NUMA node")
    return node


def bind(mapping, node):
    check(_bind(c.addressof(c.c_char.from_buffer(mapping)), len(mapping), node_id(node)))


def direct_read(fd, pos, size, node=None):
    if not 0 <= pos < 2**63 or not 0 < size <= 131072:
        raise ValueError("invalid direct I/O range")
    buf = c.create_string_buffer(size)
    check(_direct(fd, pos, size, buf, -1 if node is None else node_id(node)))
    return buf.raw


class SharedBytes:
    """Private System V shared bytes with bounded, copied reads and writes."""
    def __init__(self, size):
        if not isinstance(size, int) or not 0 < size < 2**63:
            raise ValueError("invalid shared segment size")
        self._size = size
        self._lock = threading.Lock()
        self._addr = None

    def __enter__(self):
        with self._lock:
            if self._addr:
                raise RuntimeError("already attached")
            self._addr = _shared(self._size)
            if not self._addr:
                check(c.get_errno())
        return self

    def _range(self, start, length):
        if not self._addr:
            raise RuntimeError("detached")
        if not isinstance(start, int) or not isinstance(length, int) or min(start, length) < 0 or start+length > self._size:
            raise ValueError("range outside segment")
        return self._addr + start

    def read(self, start, length):
        with self._lock:
            return c.string_at(self._range(start, length), length)

    def write(self, start, data):
        data = bytes(data)
        with self._lock:
            c.memmove(self._range(start, len(data)), data, len(data))

    def __exit__(self, *exc):
        with self._lock:
            check(_detach(self._addr))
            self._addr = None


def fork_shared(data, transform):
    """Transform a fixed-size buffer in a child before starting any thread pools."""
    if len(os.listdir('/proc/self/task')) != 1:
        raise RuntimeError("fork_shared needs a single-threaded host")
    with SharedBytes(len(data)) as shared:
        shared.write(0, data)
        pid = os.fork()
        if pid == 0:
            try:
                result = bytes(transform(shared.read(0, len(data))))
                if len(result) != len(data):
                    os._exit(2)
                shared.write(0, result)
            except BaseException:
                os._exit(1)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        if status:
            raise ChildProcessError(f"transform failed, status {status}")
        return shared.read(0, len(data))


@contextmanager
def affinity(cpus):
    """Temporarily restrict this thread to an allowed subset."""
    before = os.sched_getaffinity(0)
    requested = set(cpus)
    if not requested or not requested.issubset(before):
        raise ValueError("CPU set outside current affinity")
    try:
        os.sched_setaffinity(0, requested)
        yield
    finally:
        os.sched_setaffinity(0, before)


@contextmanager
def pinned_buffer(size):
    """Anonymous page-aligned staging storage, subject to RLIMIT_MEMLOCK."""
    import mmap
    if not 0 < size < 2**63:
        raise ValueError("invalid pinned size")
    libc = c.CDLL(None, use_errno=True)
    with mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as buf:
        ptr = c.c_void_p(c.addressof(c.c_char.from_buffer(buf)))
        if libc.mlock(ptr, _n(size)) != 0:
            check(c.get_errno())
        try:
            yield buf
        finally:
            if libc.munlock(ptr, _n(size)) != 0:
                check(c.get_errno())
