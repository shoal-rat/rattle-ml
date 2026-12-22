# SPDX-License-Identifier: Apache-2.0
import errno
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

from rattle_ml import HERE, Worker, f32

@unittest.skipUnless((HERE / 'build/libmlhost.so').exists(), 'build the optional Linux host')
class Host(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import host
        cls.h = host

    def test_dot_and_tail(self):
        r = random.Random(51)
        for n in (0, 1, 63, 64, 65, 4095, 262143, 262144, 262145, 1048591):
            a, b = r.randbytes(n), r.randbytes(n)
            target = self.h.dot(a, b, simd=False)
            self.assertEqual(self.h.dot(a, b), target)
            self.assertEqual(self.h.dot(a, b, simd="avx2"), target)
            self.assertEqual(self.h.dot(b'\xff'*n, b'\x80'*n, simd="avx2"), -32640*n)
            self.assertEqual(self.h.dot(b'\xff'*n, b'\x80'*n), -32640*n)

    def test_cast(self):
        ints = [-2**31, 2**31-1, 2**24+1, 2**24+3, -1, 0, 1, 10, -2**24-1]
        self.assertEqual(f32(self.h.cast_i32(ints)), f32(ints))
        with self.assertRaises(ValueError):
            self.h.cast_i32([2**31])

    def test_trunc(self):
        raw = random.Random(173).randbytes(4*100001)
        values = [v for v, in struct.iter_unpack("<f", raw)]
        values += [math.nan, math.inf, -math.inf, 2**31, -2**31, 1.99, -1.99, -0.]
        expected = [0 if math.isnan(x) else int(max(-2**31,min(x,2**31-1))) for x in values]
        self.assertEqual(self.h.trunc_f32(values), expected)
        self.assertEqual(self.h.trunc_f32(values[-7:]), expected[-7:])

    def test_nested_flush(self):
        old = self.h.mxcsr()
        with self.assertRaises(RuntimeError):
            with self.h.flush_denormals():
                self.assertEqual(self.h.mxcsr() & 0x8040, 0x8040)
                with self.h.flush_denormals(False):
                    self.assertFalse(self.h.mxcsr() & 0x8040)
                self.assertEqual(self.h.mxcsr() & 0x8040, 0x8040)
                raise RuntimeError()
        self.assertEqual(self.h.mxcsr() & 0xffc0, old & 0xffc0)

    def test_fork(self):
        subprocess.run([sys.executable, "-c",
            "import host; assert host.fork_shared(b'abc', bytes.upper) == b'ABC'"],
            cwd=HERE, check=True, timeout=10)
        with self.h.SharedBytes(11) as b:
            b.write(9, b"ab")
            self.assertEqual(b.read(9, 2), b"ab")
            with self.assertRaises(ValueError):
                b.write(10, b"ab")
        with self.assertRaises(RuntimeError):
            b.read(0, 1)

    def test_direct(self):
        self.check_weights(direct=True)

    def test_numa(self):
        self.check_weights(node=0)

    def test_direct_numa(self):
        self.check_weights(node=0, direct=True)

    def check_weights(self, **kw):
        with tempfile.TemporaryDirectory() as root, Worker() as worker:
            p = Path(root) / "data.bin"
            p.write_bytes(b'xyz' + b'\x80\x3f' * 70003)
            try:
                result = b"".join(worker.weights(p, "bf16", 3, **kw))
            except OSError as err:
                if err.errno in (errno.ENOSYS, errno.EPERM, errno.EOPNOTSUPP):
                    self.skipTest(str(err))
                raise
            self.assertEqual(result, f32([1.] * 70003))
