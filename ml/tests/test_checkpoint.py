# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import struct
import mmap
import tempfile
import unittest
from checkpoint import index
from rattle_ml import Worker, f32


class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"test.safetensors"

    def test_index(self):
        def write(raw):
            self.path.write_bytes(struct.pack("<Q", len(raw))+raw+b"\x80\x3f")
        body = b'"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}'
        write(b'{'+body+b'}')
        with Worker() as worker:
            self.assertEqual(list(worker.safetensors(self.path,"a")), [f32([1.])])
            if hasattr(mmap, "MADV_WILLNEED"):
                self.assertEqual(list(worker.safetensors(self.path,"a",prefetch=True)), [f32([1.])])
            with self.assertRaises(ValueError):
                list(worker.safetensors(self.path,"a",direct=True,prefetch=True))
            for bad in (body+b','+body, body+b','+body.replace(b'"a"',b'"b"'),
                        body.replace(b'[1]',b'[true]'),body.replace(b'[1]',b'[-1]'),
                        body.replace(b'[1]',b'[4611686018427387904,4]'),
                        body.replace(b'0,2',b'1,3'),body.replace(b'0,2',b'0,1')):
                write(b'{'+bad+b'}')
                with self.assertRaises(ValueError):
                    list(worker.safetensors(self.path,"a"))
            for raw in (b'',struct.pack("<Q",2**63), b"\0"*8):
                self.path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    list(worker.safetensors(self.path,"a"))

    def test_reference(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("install torch and safetensors for interoperability")
        values = [1., -2., 0.125]*22000
        packed = {str(dt): torch.tensor(values,dtype=dt).reshape(-1,3)
                  for dt in (torch.float16,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e5m2)}
        save_file(dict(packed, empty=torch.empty(0,dtype=torch.float16), other=torch.ones(5)),
                  self.path, metadata={"version":"test"})
        with self.path.open("rb") as f:
            table = index(f)
        with Worker() as worker:
            from torch_ml import load_packed
            for name in packed:
                x = load_packed(self.path,name)
                self.assertEqual(x.dtype,packed[name].dtype)
                self.assertTrue(torch.equal(x.view(torch.uint8),packed[name].view(torch.uint8)))
                self.assertEqual(table[name].shape,(22000,3))
                chunks = list(worker.safetensors(self.path,name))
                self.assertEqual(len(chunks),2)
                self.assertTrue(b"".join(chunks)==f32(values))
            self.assertEqual(list(worker.safetensors(self.path,"empty")),[])
            with self.assertRaises(ValueError):
                list(worker.safetensors(self.path,"other"))
            with self.assertRaises(KeyError):
                list(worker.safetensors(self.path,"absent"))
