# SPDX-License-Identifier: Apache-2.0
import importlib.util
import tempfile
import unittest
from pathlib import Path
from rattle_ml import Worker, FORMATS

@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class Bridge(unittest.TestCase):
    def run_device(self, device):
        import torch
        import torch_ml as ml
        with Worker() as w, tempfile.TemporaryDirectory() as folder:
            for fmt, (_, width) in FORMATS.items():
                path = Path(folder) / "weights"
                raw = b"".join(i.to_bytes(width,"little") for i in range(1 << (width*8)))
                path.write_bytes(b'abc'+raw)
                actual = w.tensor(path, fmt, (len(raw)//width,), offset=3, device=device)
                expected = torch.frombuffer(bytearray(raw),dtype=ml.TYPES[fmt]).float()
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)
            a = torch.tensor([[255,3]], dtype=torch.uint8, device=device)
            b = torch.tensor([[-128,5]], dtype=torch.int8, device=device)
            self.assertEqual(ml.qlinear(a,b).item(), w.dot(b'\xff\x03', b'\x80\x05'))
            p = torch.tensor([0.25, -0.5], device=device, requires_grad=True)
            ml.fake_quantize(p, "e4m3fn").sum().backward()
            ml.step(w, [p], .125)
            torch.testing.assert_close(p.cpu(), torch.tensor([.125, -.625]))

    def test_cpu(self):
        self.run_device("cpu")

    def test_strided_step(self):
        import torch
        import torch_ml as ml
        with Worker() as worker:
            for shape in [(300,221), (2,0), ()]:
                p = torch.ones(shape).T if shape else torch.ones(())
                p.requires_grad_()
                p.grad = torch.full_like(p, -2.)
                ml.step(worker, [p], .25)
                torch.testing.assert_close(p, torch.full_like(p, 1.5))

    def test_training(self):
        import torch
        import torch_ml as ml
        with Worker() as worker:
            x = torch.eye(16)
            y = torch.arange(16, dtype=torch.float32) / 8
            w = torch.zeros(16, requires_grad=True)
            for _ in range(24):
                loss = ((x @ ml.fake_quantize(w, "bf16") - y) ** 2).mean()
                loss.backward()
                ml.step(worker, [w], 2.)
                w.grad = None
            self.assertLess(float(loss.detach()), 0.0001)

    def test_mxcsr(self):
        from rattle_ml import HERE
        if not (HERE / 'build/libmlhost.so').exists():
            self.skipTest("build Linux host")
        import torch
        import host
        small = torch.tensor([1.e-40], dtype=torch.float32)
        old = host.mxcsr() & 0xffc0
        with host.flush_denormals(False):
            self.assertGreater((small * 1.0).item(), 0.0)
            with host.flush_denormals(True):
                self.assertEqual((small * 1.0).item(), 0.)
            self.assertGreater((small * 1.0).item(), 0.0)
        self.assertEqual(host.mxcsr() & 0xffc0, old)

    def test_cuda(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.run_device("cuda")
