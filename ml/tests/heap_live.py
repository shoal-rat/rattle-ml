#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drive the actual Rattle allocator. Sampling between small batches bounds growth."""
import argparse
import json
from pathlib import Path
import select
import struct
import subprocess


def sample(pid):
    proc = Path("/proc")/str(pid)
    with (proc/"maps").open() as f:
        vmas = sum(1 for _ in f)
    status = {line.split(":")[0]: line.split()[1] for line in (proc/"status").read_text().splitlines()
              if line.startswith(("VmSize:", "VmRSS:", "VmPTE:"))}
    return vmas, *(int(status[key]) for key in ("VmSize", "VmRSS", "VmPTE"))


def drive(binary, blocks):
    limit = int(Path("/proc/sys/vm/max_map_count").read_text())
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            def check(expected):
                if not select.select([child.stdout], [], [], 30)[0]:
                    raise TimeoutError("allocator stalled")
                if child.stdout.read(4) != struct.pack("<I", expected):
                    raise RuntimeError(f"allocation failed before {expected} blocks")
                return sample(child.pid)

            initial = check(0)
            n = 0
            while n < blocks:
                count = min(blocks-n, 32 if n < 128 else 128)
                child.stdin.write(bytes([count]))
                child.stdin.flush()
                n += count
                now = check(n)
                if now[0] + 256 >= limit or now[2] + now[3] > 512*1024:
                    raise RuntimeError(f"stopping at {n} blocks to preserve host resources: {now}")
            child.stdin.write(b"\0")
            child.stdin.flush()
            if child.wait(timeout=60) != 0:
                raise RuntimeError("final data check or deallocation failed")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    return dict(blocks=n, capacity_bytes=n*(2**21 - 4096), vma_delta=now[0]-initial[0],
                vm_delta_kib=now[1]-initial[1], rss_kib=now[2], page_tables_kib=now[3],
                max_map_count=limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--blocks", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.blocks <= 65536:
        parser.error("use 1..65536 blocks")
    print(json.dumps(drive(args.binary.resolve(), args.blocks)))
