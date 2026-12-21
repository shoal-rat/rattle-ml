# SPDX-License-Identifier: Apache-2.0
import errno
import os
import socket
import sys
import unittest
from unittest.mock import Mock, patch
from rattle_ml import HERE


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
class Transport(unittest.TestCase):
    def pair(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            a = socket.create_connection(listener.getsockname(), timeout=3)
            self.addCleanup(a.close)
            a.settimeout(None)
            b, _ = listener.accept()
            self.addCleanup(b.close)
            b.settimeout(3)
            return a, b

    def test_receive(self):
        import devnet as net
        a, b = self.pair()
        a.sendall(b"hello")
        with net.receive(b, 5, {}) as pieces:
            self.assertEqual(pieces, [b"hello"])

    def test_zerocopy(self):
        import devnet as net
        a, b = self.pair()
        try:
            sender = net.ZeroCopySender(a)
        except OSError as err:
            if err.errno in (errno.ENOPROTOOPT, errno.EOPNOTSUPP):
                self.skipTest(str(err))
            raise
        for value in (b'a',b'b'):
            n, copied = sender.send(value*16384, timeout_ms=3000)
            self.assertEqual(b.recv(n, socket.MSG_WAITALL),value*n)
            self.assertIsInstance(copied, bool)

    def test_fragments(self):
        import devnet as net
        sock = Mock(family=socket.AF_INET,type=socket.SOCK_STREAM)
        def recv(buf, space, flags):
            buf[0][:2] = b'ab'
            return 5, [(socket.SOL_SOCKET, 78, net.FRAG.pack(0,2,0,0,0)),
                       (socket.SOL_SOCKET, 79, net.FRAG.pack(5,3,101,7,0))], 0, None
        sock.recvmsg_into.side_effect = recv
        with patch.object(net,'_release') as release:
            with self.assertRaises(RuntimeError):
                with net.receive(sock, 32, {7: 8}) as result:
                    self.assertEqual(result, [b'ab',net.DeviceSlice(7,5,3)])
                    raise RuntimeError("consumer")
            release.assert_called_once_with(sock, [101])
        with self.assertRaises(OSError):
            with net.receive(sock, 32, {7: 7}):
                self.fail()
        sock.close.assert_called_once()

    @unittest.skipUnless((HERE/'build/libmlhost.so').exists(), 'build optional host')
    def test_affinity_and_lock(self):
        import host
        original = os.sched_getaffinity(0)
        cpu = min(original)
        with host.affinity([cpu]):
            self.assertEqual(os.sched_getaffinity(0),{cpu})
        self.assertEqual(original,os.sched_getaffinity(0))
        with host.pinned_buffer(4096) as page:
            page[:3] = b"abc"
            self.assertEqual(page[:3], b"abc")
        self.assertTrue(page.closed)
