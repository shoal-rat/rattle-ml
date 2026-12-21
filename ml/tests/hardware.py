#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict device acceptance. No networking unless an RX queue is named."""
import argparse
import json
from pathlib import Path
import socket
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def payload():
    # Two frames, each with a partial final read. Make reuse visible.
    return (bytes(range(256)) * 4096 + b"one", bytes(reversed(range(256))) * 4096 + b"two")


def check_rx(interface, queue, address, port):
    import devmem
    import devnet
    import torch

    if address == "0.0.0.0":
        raise ValueError("specify the receiver's interface address")
    socket.inet_pton(socket.AF_INET, address)
    pool = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    frames = []
    with devmem.rx_queue(interface, queue, pool) as buffers, socket.socket() as listener:
        listener.settimeout(60)
        listener.bind((address, port))
        listener.listen(1)
        print(json.dumps({"ready": listener.getsockname()}), flush=True)
        client, _ = listener.accept()
        with client:
            client.settimeout(15)
            for block in payload():
                target = torch.empty(len(block), dtype=torch.uint8, device="cuda")
                transfer = devnet.receive_into(client, target, buffers, require_dma=True)
                frames.append((target, block, transfer))
            if client.recv(1):
                raise ValueError("long probe")
        for target, block, transfer in frames:
            if not torch.equal(target.cpu(), torch.frombuffer(bytearray(block), dtype=torch.uint8)):
                raise ValueError("corrupt probe")
            print(json.dumps({"matched": True, "dma_bytes": transfer.dma_bytes,
                              "host_bytes": transfer.host_bytes}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--payload", action="store_true", help="write the probe to stdout and exit")
    mode.add_argument("--rx", nargs=4, metavar=("INTERFACE", "QUEUE", "LOCAL_IP", "PORT"))
    args = parser.parse_args()
    if args.payload:
        for block in payload():
            sys.stdout.buffer.write(block)
        return
    import torch
    if not torch.cuda.is_available() or torch.version.hip:
        raise SystemExit("Required NVIDIA CUDA device unavailable")
    from test_device import Device
    from test_torch import Bridge
    tests = unittest.TestSuite([Bridge("test_cuda"), Device("test_cuda_dp4a")])
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful() or result.skipped or result.testsRun != 2:
        raise SystemExit(1)
    torch.cuda.synchronize()
    print(json.dumps({"device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
                      "tests": result.testsRun, "rx_requested": bool(args.rx)}))
    if args.rx:
        interface, queue, address, port = args.rx
        check_rx(interface, int(queue), address, int(port))


if __name__ == "__main__":
    main()
