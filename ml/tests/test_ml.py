# SPDX-License-Identifier: Apache-2.0
import math
import os
import random
import struct
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rattle_ml import Worker, FORMATS, LIMIT, f32


def oracle(fmt, raw):
    if fmt == "f16":
        return struct.unpack("<e", struct.pack("<H", raw))[0]
    if fmt == "bf16":
        return struct.unpack("<f", struct.pack("<I", raw << 16))[0]
    m, bias = (3, 7) if fmt == "e4m3fn" else (2, 15)
    x = raw & 127
    sign = -1.0 if raw >= 128 else 1.0
    if x == 127 or (m == 2 and x > 124):
        return math.nan
    if m == 2 and x == 124:
        return sign * math.inf
    e, frac = divmod(x, 1 << m)
    return sign * math.ldexp((1.0 if e else 0.0) + frac / (1 << m), max(e, 1) - bias)


class Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = Worker()
        cls.addClassCleanup(cls.w.__exit__, None, None, None)

    def test_all_encodings(self):
        for fmt, (_, width) in FORMATS.items():
            size = 1 << (8 * width)
            data = b"".join(i.to_bytes(width, "little") for i in range(size))
            actual = self.w.unpack(fmt, data)
            self.assertEqual(len(actual), size)
            again = self.w.pack(fmt, actual)
            for i, value in enumerate(actual):
                expect = oracle(fmt, i)
                if math.isnan(expect):
                    self.assertTrue(math.isnan(value))
                else:
                    self.assertEqual(f32([expect]), f32([value]), (fmt, i))
                    self.assertEqual(again[i*width:(i+1)*width], data[i*width:(i+1)*width])

    def test_rounding(self):
        for fmt, last in zip(FORMATS, (0x7bff, 0x7f7f, 126, 123)):
            width = FORMATS[fmt][1]
            xs, expected = [], bytearray()
            for i in range(last):
                mid = (oracle(fmt, i) + oracle(fmt, i+1)) / 2
                key = struct.unpack("<I", f32([mid]))[0]
                for delta, encoded in [(-1, i), (0, i + i%2), (1, i+1)]:
                    xs.append(struct.unpack("<f", struct.pack("<I", key+delta))[0])
                    expected.extend(encoded.to_bytes(width, "little"))
            self.assertTrue(self.w.pack(fmt, xs) == expected, fmt)
            self.assertEqual(self.w.pack(fmt, [math.inf])[0:width],
                             (last if fmt == "e4m3fn" else last+1).to_bytes(width, "little"))
        self.assertEqual(self.w.pack("f16", [65519., 65520., -65520.]), bytes.fromhex("ff7b007c00fc"))

    def test_dot(self):
        rng = random.Random(543)
        for n in (0, 1, 15, 16, 17, 71, LIMIT, LIMIT+11, 200000):
            a, b = rng.randbytes(n), rng.randbytes(n)
            self.assertEqual(self.w.dot(a, b), sum(x*y for x,y in zip(a, memoryview(b).cast("b"))))
        self.assertEqual(self.w.dot(b'\xff'*100000, b'\x80'*100000), -3264000000)
        with self.assertRaises(ValueError):
            self.w.dot(b'1', b'')

    def test_activation(self):
        def cdf(x):
            return 0.5*math.erfc(-x/math.sqrt(2.))
        def grad(x):
            return cdf(x)+x*math.exp(-0.5*x*x)/math.sqrt(2*math.pi)
        xs = [i/2048 for i in range(-32768,32769)] + [-0., 1e20, -1e20]
        for op, ref in [("erf",math.erf),("erfc",math.erfc),("gelu",lambda x:x*cdf(x)),
                        ("gelu_grad",grad)]:
            actual = self.w.activation(op, xs)
            self.assertTrue(f32(actual)==f32([ref(x) for x in xs]),op)
            self.assertTrue(math.isnan(self.w.activation(op,[math.nan])[0]))
        self.assertEqual(self.w.activation("gelu",[-math.inf,math.inf]),[0.,math.inf])
        self.assertEqual(self.w.activation("gelu_grad",[-math.inf,math.inf]),[0.,1.])

    def test_packed_cast(self):
        r = random.Random(1729)
        values = [r.randrange(-(1<<31), 1<<31) for _ in range(100003)]
        for shift in range(31):
            for d in (-1, 0, 1):
                values.extend([2**shift+d, -(2**shift+d)])
        values.extend([-(1<<31), (1<<31)-1])
        self.assertTrue(f32(self.w.cast_i32(values)) == f32(values))

    def test_trunc_f32(self):
        raw = random.Random(2026).randbytes(4*100003)
        values = [v for v, in struct.iter_unpack("<f", raw)]
        for exponent in range(256):
            for frac in [0, 1, 0x3fffff, 0x7fffff]:
                value, = struct.unpack("<f", struct.pack("<I", exponent << 23 | frac))
                values.extend((value, -value))
        for tail in range(8):
            values.append([-0., 1.99, -1.99, math.inf, -math.inf, math.nan, 2**31, -2**31][tail])
            x = values[-(8+tail):]
            expected = [0 if math.isnan(v) else int(max(-2**31, min(v, 2**31-1))) for v in x]
            self.assertEqual(self.w.trunc_f32(x), expected)
        expected = [0 if math.isnan(v) else int(max(-2**31, min(v, 2**31-1))) for v in values]
        self.assertEqual(self.w.trunc_f32(values), expected)

    def test_sgd(self):
        self.assertEqual(self.w.sgd([1.]*65545, [-2.]*65545, 0.5), [2.]*65545)
        for rate in [-1, math.nan, math.inf]:
            with self.assertRaises(ValueError):
                self.w.sgd([], [], rate)

    def test_offset(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "packed"
            offset = 2**36 + 3
            data = self.w.pack("f16", [1., -2.] * 33000)
            with path.open("wb") as stream:
                stream.seek(offset)
                stream.write(data)
            parts = list(self.w.weights(path, "f16", offset))
            self.assertEqual(len(parts), 2)
            self.assertEqual(b"".join(parts), f32([1., -2.]*33000))
            for start in [-1, offset+1, offset+len(data)+1]:
                with self.assertRaises(ValueError):
                    list(self.w.weights(path, "f16", start))
            with self.assertRaises(ValueError):
                list(self.w.weights(path, "f16", offset, 66001))

    def test_reject_frames(self):
        for payload in [b"\x00", struct.pack("<BI", 0, LIMIT+1), b"\x07\x01\0\0\0", b"\xff\0\0\0\0"]:
            proc = subprocess.run([self.w.path], input=payload, capture_output=True, timeout=5)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, b"")

    def test_concurrent(self):
        with ThreadPoolExecutor(4) as pool:
            result = list(pool.map(lambda i: self.w.dot(bytes([i])*100, b"\x02"*100), range(32)))
            self.assertEqual(result, [200*i for i in range(32)])
