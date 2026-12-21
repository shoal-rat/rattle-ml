# SPDX-License-Identifier: Apache-2.0
"""Linux TCP host transport. Own the context until the consuming device has finished."""
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import mmap
import os
import select
import socket
import struct
import sys

# Linux UAPI, include/uapi/linux/uio.h and asm-generic/socket.h.
SCM_LINEAR, SCM_DMA, SO_RELEASE = 78, 79, 80
MSG_SOCK_DEVMEM = 0x02000000
SO_ZEROCOPY, MSG_ZEROCOPY = 60, 0x04000000
FRAG = struct.Struct("=QIIII")
ERROR = struct.Struct("=IBBBBII")


@dataclass(frozen=True)
class DeviceSlice:
    buffer_id: int
    offset: int
    length: int


def _release(sock, tokens):
    libc = ctypes.CDLL(None, use_errno=True)
    for i in range(0, len(tokens), 128):
        chunk = tokens[i:i+128]
        payload = b"".join(struct.pack("=II", t, 1) for t in chunk)
        freed = libc.setsockopt(sock.fileno(), socket.SOL_SOCKET, SO_RELEASE,
                                ctypes.c_char_p(payload), ctypes.c_uint(len(payload)))
        if freed < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        if freed != len(chunk):
            raise OSError("kernel released only part of the DMA buffer")


@contextmanager
def receive(sock, size, capacities):
    """Yield ordered bytes and device slices on an already configured TCP RX socket.
    capacities maps registered DMA buffer IDs to their sizes. Synchronize before exit.
    A truncated or invalid control record invalidates the connection.
    """
    if not sys.platform.startswith("linux") or not 1 <= size <= 1 << 20:
        raise ValueError("Linux TCP and a 1..1048576 byte window required")
    if sock.family not in (socket.AF_INET, socket.AF_INET6) or sock.type != socket.SOCK_STREAM:
        raise ValueError("expected TCP")
    buf = bytearray(size)
    n, controls, flags, _ = sock.recvmsg_into([buf], 1024*socket.CMSG_SPACE(FRAG.size), MSG_SOCK_DEVMEM)
    tokens, fragments = [], []
    try:
        if not 0 <= n <= size or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
            raise OSError("truncated device metadata")
        total = linear = 0
        for level, kind, raw in controls:
            if level != socket.SOL_SOCKET or kind not in (SCM_LINEAR, SCM_DMA):
                continue
            offset, length, token, key, reserved = FRAG.unpack(raw)
            if reserved or length == 0 or total+length > n:
                raise OSError("invalid fragment extent")
            if kind == SCM_DMA:
                if key not in capacities or offset+length > capacities[key] or token in tokens:
                    raise OSError("invalid DMA range or token")
                tokens.append(token)
                fragments.append(DeviceSlice(key, offset, length))
            else:
                if linear+length > size:
                    raise OSError("invalid host range")
                fragments.append(bytes(buf[linear:linear+length]))
                linear += length
            total += length
        if not fragments and n:
            if n > size:
                raise OSError("unreported fragment")
            fragments.append(bytes(buf[:n]))
        elif total != n:
            raise OSError("missing device metadata")
    except BaseException:
        sock.close()
        raise
    try:
        yield fragments
    finally:
        if tokens:
            try:
                _release(sock, tokens)
            except BaseException:
                sock.close()
                raise


class ZeroCopySender:
    """One outstanding send on a fresh, dedicated blocking Linux TCP socket."""
    def __init__(self, sock):
        if not sys.platform.startswith("linux") or sock.family not in (socket.AF_INET, socket.AF_INET6):
            raise ValueError("Linux TCP required")
        if sock.type != socket.SOCK_STREAM or sock.gettimeout() is not None:
            raise ValueError("use a blocking TCP socket")
        if sock.getsockopt(socket.SOL_SOCKET, SO_ZEROCOPY):
            raise ValueError("use a fresh socket")
        sock.setsockopt(socket.SOL_SOCKET, SO_ZEROCOPY, 1)
        self.sock, self.seq = sock, 0

    def send(self, data, timeout_ms=10000):
        """Return (bytes sent, kernel copied). The caller handles short writes."""
        if not data or not 0 < timeout_ms <= 600000:
            raise ValueError("invalid send or completion timeout")
        # A private copy keeps the application free to recycle its source buffer.
        # The kernel can retain these pages independent of the Python allocator.
        with mmap.mmap(-1, len(data), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as stage:
            stage[:] = data
            try:
                sent = self.sock.send(stage, MSG_ZEROCOPY)
                if sent <= 0:
                    raise ConnectionError("empty send")
                poller = select.poll()
                poller.register(self.sock, 0)
                if not poller.poll(timeout_ms):
                    raise TimeoutError("zero-copy completion not received")
                _, controls, flags, _ = self.sock.recvmsg(1, 512, socket.MSG_ERRQUEUE)
                if flags & socket.MSG_CTRUNC:
                    raise OSError("truncated completion")
                for level, kind, data in controls:
                    if (level, kind) not in ((socket.IPPROTO_IP, 11), (socket.IPPROTO_IPV6, 25)):
                        continue
                    err, origin, _, code, _, first, last = ERROR.unpack_from(data)
                    if err or origin != 5 or first != self.seq or last != self.seq:
                        raise OSError("unexpected send completion")
                    self.seq = (self.seq+1) & 0xffffffff
                    return sent, bool(code & 1)
                raise OSError("missing send completion")
            except BaseException:
                self.sock.close()
                raise


@dataclass(frozen=True)
class Transfer:
    host_bytes: int
    dma_bytes: int


def receive_into(sock, target, buffers, *, require_dma=False):
    """Fill an owned flat uint8 tensor from a TCP stream.

    buffers maps kernel DMA buffer IDs to the exact registered byte tensors.
    RX memory must be coherent and remain registered throughout this call.
    The destination may be partially written on error. Discard it on failure.
    """
    import torch

    def validate(t):
        if (t.dtype != torch.uint8 or t.ndim != 1 or t.layout != torch.strided
                or not t.is_contiguous() or t.device.type not in ("cpu", "cuda")
                or t.device != target.device or t.is_neg()):
            raise ValueError("use contiguous 1D uint8 tensors on one CPU or CUDA device")

    validate(target)
    if require_dma and (not target.is_cuda or not buffers or not target.numel()):
        raise ValueError("DMA validation requires a CUDA destination and registered buffers")
    buffers = dict(buffers)
    for key, t in buffers.items():
        validate(t)
        if type(key) is not int or not 0 <= key < 2**32 or t.storage_offset() or not t.numel():
            raise ValueError("invalid registered buffer")
        if (t.data_ptr() < target.data_ptr() + target.numel()
                and target.data_ptr() < t.data_ptr() + t.numel()):
            raise ValueError("target aliases a registered buffer")
    sizes = {k: t.numel() for k, t in buffers.items()}
    at = dma = 0
    stream = torch.cuda.current_stream(target.device) if target.is_cuda else None
    if stream is not None:
        with torch.cuda.device(target.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("receive cannot run during CUDA graph capture")
    while at < target.numel():
        size = min(target.numel() - at, 1 << 20)
        with receive(sock, size, sizes) as fragments:
            if not fragments:
                raise EOFError("short tensor")
            try:
                for frag in fragments:
                    if isinstance(frag, DeviceSlice):
                        src = buffers[frag.buffer_id].narrow(0, frag.offset, frag.length)
                        dma += frag.length
                    else:
                        src = torch.frombuffer(bytearray(frag), dtype=torch.uint8)
                    target.narrow(0, at, src.numel()).copy_(src)
                    at += src.numel()
            finally:
                # The NIC may overwrite an RX page immediately after token release.
                if stream is not None:
                    stream.synchronize()
    if require_dma and not dma:
        raise RuntimeError("all bytes arrived in host memory")
    return Transfer(at - dma, dma)
