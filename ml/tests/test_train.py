# SPDX-License-Identifier: Apache-2.0
import json
import math
import os
import random
import struct
import subprocess
import unittest

from rattle_ml import Worker, FORMATS, HERE, LIMIT


class Train(unittest.TestCase):
    def test_matvec(self):
        r = random.Random(37)
        with Worker() as w:
            for n, rows in [(8, 8200), (17, 7), (2048, 33), (LIMIT+1, 2)]:
                x, y = r.randbytes(n), r.randbytes(n*rows)
                expected = [sum(a*b for a,b in zip(x, memoryview(y)[i:i+n].cast("b")))
                            for i in range(0, n*rows, n)]
                self.assertEqual(w.matvec(x,y),expected)
            for x, y in [(b"",b""), (b"xx",b"123")]:
                with self.assertRaises(ValueError):
                    w.matvec(x,y)
            for n, rows in [(0, 1), (1, 0), (65536, 2), (1, 2**32-1)]:
                out = subprocess.run([w.path], input=struct.pack("<BII",11,n,rows),
                                     capture_output=True, timeout=5)
                self.assertNotEqual(out.returncode,0)

    def test_next_byte(self):
        data = b"abc" * 10000
        with Worker() as w:
            trainer = w.path.with_name(w.path.name.replace("worker-", "train-"))
            for fmt, (_, width) in FORMATS.items():
                out = subprocess.run([trainer, fmt],input=data,capture_output=True,check=True,timeout=60)
                stats = json.loads(out.stderr)
                self.assertEqual(stats["transitions"],len(data)-1)
                self.assertAlmostEqual(stats["initial_nll"], math.log(256))
                self.assertLess(stats["final_nll"],0.1)
                self.assertEqual(len(out.stdout),65536*width)
                table = w.unpack(fmt, out.stdout)
                for x,y in zip(b'abc',b'bca'):
                    scores = table[256*x:256*x+256]
                    self.assertEqual(scores.index(max(scores)),y)
            for fmt, payload in [('f16',b'a'), ('bf16',b''), ('invalid',data)]:
                out = subprocess.run([trainer,fmt],input=payload,capture_output=True,timeout=10)
                self.assertNotEqual(out.returncode,0)
                self.assertEqual(out.stdout,b'')
