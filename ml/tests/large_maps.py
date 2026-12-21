# SPDX-License-Identifier: Apache-2.0
"""Optional Linux stress test of independent anonymous reservations, no page writes."""
import ctypes as c
import json
import mmap
from pathlib import Path
from heap_policy import lengths


def measure(sizes):
    libc = c.CDLL(None, use_errno=True)
    libmap = libc.mmap
    libmap.restype = c.c_void_p
    libmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_long]
    reserved = []
    libc.madvise.argtypes = [c.c_void_p, c.c_size_t, c.c_int]
    libc.munmap.argtypes = [c.c_void_p, c.c_size_t]

    def count():
        with open("/proc/self/maps") as regions:
            return sum(1 for _ in regions)
    try:
        # Keep bookkeeping allocations from perturbing the mmap layout.
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        before = count()
        for i in range(32768):
            n = sizes[i%2]
            addr = libmap(None, n, mmap.PROT_READ | mmap.PROT_WRITE, flags, -1, 0)
            if addr == c.c_void_p(-1).value:
                raise OSError(c.get_errno(), "mmap")
            reserved.append((addr,n))
            hint = 14 if n == 2097152 else 15 if n % 524288 else 0
            if hint and libc.madvise(addr,n,hint):
                raise OSError(c.get_errno(), "madvise")
        return {"blocks":len(reserved),"reserved_gib":sum(sizes)/65536,"vma_delta":count()-before}
    finally:
        for addr, n in reversed(reserved):
            if libc.munmap(addr, n):
                raise OSError(c.get_errno(), "munmap")


if __name__ == '__main__':
    print(json.dumps({"vm.max_map_count":int(Path("/proc/sys/vm/max_map_count").read_text()),
                      "original":measure(lengths(False)),"dense":measure(lengths(True))}))
