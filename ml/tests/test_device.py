# SPDX-License-Identifier: Apache-2.0
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rattle_ml import HERE, Worker


class LaneTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "no C++ compiler")
    def test_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp)/"lanes"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++14", "-O2",
                            "-Wall", "-Wextra", "-Werror", str(HERE/"tests/lanes.cpp"),
                            "-o", str(binary)], check=True)
            subprocess.run([binary], check=True, timeout=30)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch missing")
class Device(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
    def test_tensor_tcp(self):
        import devnet
        import torch
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with socket.create_connection(listener.getsockname(), timeout=3) as tx:
                rx, _ = listener.accept()
                with rx:
                    rx.settimeout(3)
                    tx.sendall(b"abcdefg")
                    tx.shutdown(socket.SHUT_WR)
                    target = torch.empty(7, dtype=torch.uint8)
                    with self.assertRaises(ValueError):
                        devnet.receive_into(rx, target, {}, require_dma=True)
                    info = devnet.receive_into(rx, target, {})
                    self.assertEqual(bytes(target.tolist()), b"abcdefg")
                    self.assertEqual(info, devnet.Transfer(7, 0))
                    with self.assertRaises(EOFError):
                        devnet.receive_into(rx, target, {})

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
    def test_mixed_fragments(self):
        import torch
        import devnet as net
        dest = torch.zeros(8, dtype=torch.uint8)
        storage = torch.arange(20, dtype=torch.uint8)
        sock = Mock(family=socket.AF_INET, type=socket.SOCK_STREAM)
        def recv(buf, space, flags):
            buf[0][:2] = b'ab'
            return 5, [(socket.SOL_SOCKET, 79, net.FRAG.pack(3,3,111,12,0)),
                       (socket.SOL_SOCKET, 78, net.FRAG.pack(0,2,0,0,0))], 0, None
        def second(buf, space, flags):
            return 3, [(socket.SOL_SOCKET, 79, net.FRAG.pack(11,3,112,12,0))], 0, None
        calls = iter([recv, second])
        sock.recvmsg_into.side_effect = lambda *args: next(calls)(*args)
        def release(sock, tokens):
            # Simulate immediate reuse as soon as the token is returned.
            start = 3 if tokens == [111] else 11
            storage[start:start+3].fill_(255)
        with patch.object(net, "_release", side_effect=release) as free:
            info = net.receive_into(sock, dest, {12:storage})
            self.assertEqual(info, net.Transfer(2, 6))
            self.assertEqual(dest.tolist(), [3,4,5,97,98,11,12,13])
            self.assertEqual(free.call_count, 2)
        with self.assertRaises(ValueError):
            net.receive_into(sock, dest, {12:dest})
        sock.recvmsg_into.side_effect = [(9, [], 0, None)]
        with self.assertRaises(OSError):
            net.receive_into(sock, dest, {})
        sock.close.assert_called_once()

    def test_device_contract(self):
        import torch
        from cuda_ml import qlinear_exact
        x = torch.zeros((1, 4), dtype=torch.uint8)
        w = torch.zeros((3, 4), dtype=torch.int8)
        with self.assertRaises(ValueError):
            qlinear_exact(x, w)
        with self.assertRaises(ValueError):
            qlinear_exact(x, w[:, :3])
        with self.assertRaises(TypeError):
            qlinear_exact(x.float(), w)

    def test_exact_cpu(self):
        import torch
        import torch_ml
        g = torch.Generator().manual_seed(74)
        with Worker() as worker:
            for k in (0, 3, 17, 64, 129, 100003):
                x = torch.randint(0, 256, (2, 2, k), dtype=torch.uint8, generator=g).transpose(0,1)
                w = torch.randint(-128, 128, (k, 3), dtype=torch.int8, generator=g).T
                x[0,0].fill_(255)
                w[0].fill_(-128)
                out = torch_ml.qlinear_exact(x,w)
                with patch.object(torch_ml.Path, "is_file", return_value=False):
                    ref = torch_ml.qlinear_exact(x,w)
                self.assertEqual(out.dtype, torch.int64)
                self.assertTrue(torch.equal(out, ref))
                if k:
                    weights = bytes(w.contiguous().view(torch.uint8).flatten().tolist())
                    for row, output in zip(x.reshape(4,k), out.view(4,3)):
                        self.assertEqual(output.tolist(), worker.matvec(bytes(row.tolist()), weights))
                self.assertEqual(torch_ml.qlinear_exact(x[0,0], w[:0]).shape, (0,))
            self.assertEqual(out[0,0,0].item(), -32640*100003)

    def test_cuda_dp4a(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from torch_ml import qlinear_exact
        with Worker() as worker, torch.cuda.stream(torch.cuda.Stream()):
            g = torch.Generator().manual_seed(7)
            for k in (0, 1, 3, 4, 17, 127, 128, 129, 4097, 100003):
                x = torch.randint(0, 256, (2, 2, k), dtype=torch.uint8, generator=g)
                w = torch.randint(-128, 128, (5, k), dtype=torch.int8, generator=g)
                x[0,0].fill_(255)
                w[0].fill_(-128)
                a = x.cuda().transpose(0,1).contiguous().transpose(0,1)
                result = qlinear_exact(a, w.cuda())
                actual = result.cpu()
                self.assertEqual(actual.dtype, torch.int64)
                self.assertEqual(actual.shape, (2,2,5))
                if not k:
                    self.assertEqual(actual.abs().sum().item(),0)
                else:
                    weights = bytes(w.view(torch.uint8).flatten().tolist())
                    for row, output in zip(x.view(4,k), actual.view(4,5)):
                        self.assertEqual(output.tolist(),worker.matvec(bytes(row.tolist()),weights))
            # Exceeds a single grid. Exercise the grid stride and zero-row case.
            one = torch.ones(262145,1,dtype=torch.uint8,device="cuda")
            w = torch.full((1,1),-127,dtype=torch.int8,device="cuda")
            self.assertTrue((qlinear_exact(one, w)==-127).all().item())
            self.assertEqual(qlinear_exact(one,w[:0]).numel(),0)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
class Registration(unittest.TestCase):
    @staticmethod
    def reply(seq, family, body):
        import struct
        return (struct.pack("=IHHII", 20+len(body), family, 0, seq, 311)
                + bytes((1 if seq == 1 else 13, 1, 0, 0)) + body, [], 0, (0, 0))

    def test_registration_lifetime(self):
        import devmem
        import struct
        ctrl = Mock()
        ctrl.recvmsg.side_effect = [
            self.reply(1, 16, struct.pack("=HHHxx", 6, 1, 31)),
            self.reply(2, 31, struct.pack("=HHI", 8, 4, 101))]
        storage = object()
        with (patch.object(devmem.socket, "socket") as create,
              patch.object(devmem.socket, "if_nametoindex", return_value=7),
              patch.object(devmem, "_export", return_value=10),
              patch.object(devmem.os, "set_inheritable"),
              patch.object(devmem.os, "close") as close):
            create.return_value.__enter__.return_value = ctrl
            with self.assertRaisesRegex(RuntimeError, "consumer"):
                with devmem.rx_queue("example", 11, storage) as buffers:
                    self.assertEqual(buffers, {101:storage})
                    raw, peer = ctrl.sendto.call_args.args
                    self.assertEqual(peer, (0,0))
                    self.assertEqual(struct.unpack_from("=IHHIIBBH", raw),
                                     (56,31,1,2,0,13,1,0))
                    self.assertEqual(raw[20:], struct.pack("=HHIHHIHHHHIHHI",
                                     8,1,7,8,3,10,20,0x8002,8,1,11,8,3,0))
                    close.assert_not_called()
                    raise RuntimeError("consumer")
            create.return_value.__exit__.assert_called_once()
            close.assert_called_once_with(10)

    def test_control_errors(self):
        import devmem
        import errno
        import struct
        ctrl = Mock()
        for bad in [self.reply(3, 16, b""), self.reply(1, 16, b"\0"*8),
                    (b"", [], socket.MSG_TRUNC, (0, 0)),
                    self.reply(1, 16, struct.pack("=HHHxx",6,1,44)*2)]:
            ctrl.recvmsg.return_value = bad
            with self.assertRaises(OSError):
                devmem._family(ctrl)
        ctrl.recvmsg.return_value = (struct.pack("=IHHIIi",20,2,0,1,0,-errno.EPERM),[],0,(0,0))
        with self.assertRaises(PermissionError):
            devmem._family(ctrl)

    def test_payload(self):
        probe = subprocess.check_output([sys.executable, HERE/"tests/hardware.py", "--payload"])
        self.assertEqual(len(probe), 2*(2**20+3))
        self.assertEqual(probe[2**20:2**20+5], b"one\xff\xfe")
        self.assertEqual(probe[-3:], b"two")
