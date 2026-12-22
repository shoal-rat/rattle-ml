# SPDX-License-Identifier: Apache-2.0
"""Little endian packets to an isolated Rattle ML worker. One stream per context."""
import math
import mmap
import os
from pathlib import Path
import struct
import subprocess
import threading

HERE = Path(__file__).resolve().parent
LIMIT = 65536
FORMATS = {"f16": (0, 2), "bf16": (1, 2), "e4m3fn": (2, 1), "e5m2": (3, 1)}


def blocks(length):
    for start in range(0, length, LIMIT):
        yield start, min(LIMIT, length - start)


def f32(values):
    return struct.pack(f"<{len(values)}f", *values)


class Worker:
    def __init__(self, path=None):
        path = path or os.environ.get("RATTLE_ML_WORKER") or HERE / "build/worker-portable"
        self.path = Path(path).resolve()
        self.owner = os.getpid()
        self.lock = threading.Lock()
        self.proc = subprocess.Popen([self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        if self.owner != os.getpid():
            return
        with self.lock:
            try:
                self.proc.stdin.close()
                status = self.proc.wait(timeout=5)
                if status and kind is None:
                    raise RuntimeError(f"worker exited with {status}")
            finally:
                if self.proc.poll() is None:
                    self.proc.kill()
                    self.proc.wait()
                self.proc.stdout.close()

    def _request(self, op, n, payload, expected):
        if self.owner != os.getpid():
            raise RuntimeError("open a fresh worker in the child process")
        widths = (2, 2, 1, 1)
        if not 0 <= op <= 16 or not 0 <= n <= LIMIT:
            raise ValueError("invalid frame")
        if op < 4:
            sizes = 4*n, widths[op]*n
        elif op < 8:
            sizes = widths[op-4]*n, 4*n
        elif op >= 12:
            sizes = 4*n, 4*n
        elif op == 11:
            rows, = struct.unpack_from("<I", payload)
            if not rows or not n or rows*n > LIMIT:
                raise ValueError("invalid matrix")
            sizes = 4+n+n*rows, 8*rows
        else:
            sizes = ((2*n, 8), (4+8*n, 4*n), (4*n, 4*n))[op-8]
        if (len(payload), expected) != sizes:
            raise ValueError("invalid frame size")
        with self.lock:
            try:
                self.proc.stdin.write(struct.pack("<BI", op, n) + payload)
                self.proc.stdin.flush()
                result = self.proc.stdout.read(expected)
                if len(result) != expected:
                    raise EOFError("short ML response")
                return result
            except BaseException:
                self.proc.kill()
                self.proc.wait()
                raise

    def pack(self, fmt, values):
        op, width = FORMATS[fmt]
        return b"".join(self._request(op, n, f32(values[i:i+n]), n * width)
                        for i, n in blocks(len(values)))

    def decode(self, fmt, data):
        op, width = FORMATS[fmt]
        data = memoryview(data).cast("B")
        if len(data) % width:
            raise ValueError("incomplete element")
        for i, n in blocks(len(data) // width):
            raw = bytes(data[i*width:(i+n)*width])
            yield self._request(op + 4, n, raw, 4 * n)

    def unpack(self, fmt, data):
        return [v for chunk in self.decode(fmt, data) for (v,) in struct.iter_unpack("<f", chunk)]

    def dot(self, activations, weights):
        a, b = memoryview(activations).cast("B"), memoryview(weights).cast("B")
        if len(a) != len(b):
            raise ValueError("different dot product lengths")
        total = 0
        for i, n in blocks(len(a)):
            data = bytes(a[i:i+n]) + bytes(b[i:i+n])
            total += struct.unpack("<q", self._request(8, n, data, 8))[0]
        return total

    def matvec(self, activations, weights):
        """One activation vector and row-major signed weight bytes."""
        a, b = memoryview(activations).cast("B"), memoryview(weights).cast("B")
        n = len(a)
        if not n or len(b) % n:
            raise ValueError("incompatible shapes")
        if n > LIMIT:
            return [self.dot(a, b[i:i+n]) for i in range(0, len(b), n)]
        chunk = LIMIT // n
        result = []
        for i in range(0, len(b), n*chunk):
            block = b[i:i+n*chunk]
            rows = len(block) // n
            payload = struct.pack("<I", rows) + bytes(a) + bytes(block)
            result.extend(struct.unpack(f"<{rows}q", self._request(11, n, payload, rows*8)))
        return result

    def activation(self, name, values):
        op = {"erf": 12, "erfc": 13, "gelu": 14, "gelu_grad": 15}[name]
        result = []
        for i, n in blocks(len(values)):
            payload = f32(values[i:i+n])
            result.extend(struct.unpack(f"<{n}f", self._request(op, n, payload, 4*n)))
        return result

    def cast_i32(self, values):
        result = []
        for i, n in blocks(len(values)):
            payload = struct.pack(f"<{n}i", *values[i:i+n])
            result.extend(struct.unpack(f"<{n}f", self._request(10, n, payload, 4*n)))
        return result

    def trunc_f32(self, values):
        result = []
        for i, n in blocks(len(values)):
            payload = self._request(16, n, f32(values[i:i+n]), 4*n)
            result.extend(struct.unpack(f"<{n}i", payload))
        return result

    def sgd(self, weights, gradients, rate):
        if len(weights) != len(gradients) or not math.isfinite(rate) or rate < 0:
            raise ValueError("invalid SGD input")
        result = []
        for i, n in blocks(len(weights)):
            data = f32([rate]) + f32(weights[i:i+n]) + f32(gradients[i:i+n])
            result.extend(struct.unpack(f"<{n}f", self._request(9, n, data, 4*n)))
        return result

    def weights(self, path, fmt, offset=0, count=None, *, direct=False, node=None, prefetch=False):
        """Yield bounded chunks of little endian fp32 bytes from a packed checkpoint."""
        width = FORMATS[fmt][1]
        with open(path, "rb", buffering=0) as source:
            yield from self._read(source, fmt, width, offset, count, direct, node, prefetch)

    def _read(self, source, fmt, width, offset, count, direct, node, prefetch):
        if prefetch and (direct or node is not None or not hasattr(mmap, "MADV_WILLNEED")):
            raise ValueError("prefetch requires file mmap with MADV_WILLNEED")
        size = os.fstat(source.fileno()).st_size
        length = size - offset if count is None else count * width
        if offset < 0 or length < 0 or length % width or offset + length > size:
            raise ValueError("invalid weight range")
        for i, n in blocks(length // width):
            pos = offset + i * width
            if direct:
                from host import direct_read
                buf = direct_read(source.fileno(), pos, n*width, node)
            elif node is not None:
                from host import bind
                with mmap.mmap(-1, n*width, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as scratch:
                    bind(scratch, node)
                    if os.preadv(source.fileno(), [scratch], pos) != n*width:
                        raise EOFError("short NUMA read")
                    buf = scratch[:]
            else:
                base = pos - pos % mmap.ALLOCATIONGRANULARITY
                skip = pos - base
                with mmap.mmap(source.fileno(), skip + n*width, access=mmap.ACCESS_READ,
                               offset=base) as mapping:
                    if prefetch:
                        mapping.madvise(mmap.MADV_WILLNEED)
                    buf = mapping[skip:]
            yield from self.decode(fmt, buf)
    def safetensors(self, path, name, *, direct=False, node=None, prefetch=False):
        """Stream a single selected tensor as consecutive FP32 byte chunks."""
        from checkpoint import index, PACKED
        with open(path, "rb") as source:
            entry = index(source)[name]
            if entry.dtype not in PACKED:
                raise ValueError("select a low precision tensor")
            fmt = PACKED[entry.dtype]
            yield from self._read(source, fmt, FORMATS[fmt][1], entry.offset,
                                  entry.count, direct, node, prefetch)

    def tensor(self, path, fmt, shape, *, device="cpu", offset=0, **io):
        """Stream a single weight tensor into PyTorch. The caller owns GPU state."""
        import torch
        shape = tuple(shape)
        if any(type(d) is not int or d < 0 for d in shape):
            raise ValueError("negative dimension")
        count = math.prod(shape)
        result = torch.empty(count, dtype=torch.float32, device=device)
        at = 0
        for chunk in self.weights(path, fmt, offset, count, **io):
            values = torch.frombuffer(bytearray(chunk), dtype=torch.float32)
            result[at:at+len(values)].copy_(values)
            at += len(values)
        return result.reshape(shape)
