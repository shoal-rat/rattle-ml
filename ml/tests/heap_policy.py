#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile the two arithmetic helpers from alloc.rt as Rust, then exercise their
mapping lengths on an isolated Linux mapping. No Rattle proof is implied."""
import ctypes as c
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2] / "rattle/library/heap/src"
alloc = (ROOT / 'alloc.rt').read_text()
sizes = (ROOT / 'size.rt').read_text()
names = "SEGMENT MAPPING_UNIT DENSE_WEIGHTS DECLINING LEAST_DECLINING MOST_UNFILLED".split()
source = "\n".join(re.search(rf"const {n}: [^;]+;", sizes+alloc)[0] for n in names)
for func in ('padding', 'declining'):
    source += "\n" + re.search(rf"fn {func}\(.*?\n\}}", alloc, re.S)[0]
source = re.sub(r"    ensures .*\n", "", source)
source += """
fn main() {
    for needed in 0..=5*SEGMENT {
        let pad = padding(needed);
        assert!(pad < SEGMENT);
        if DENSE_WEIGHTS {
            assert_eq!(declining(needed), 0);
            assert_ne!(needed+pad, SEGMENT);
            assert_eq!((needed+pad)%MAPPING_UNIT, 0);
        }
    }
    let size = SEGMENT - 4096;
    let needed = size + 96;
    let ordinary = needed + padding(needed);
    println!("{} {}", ordinary, ordinary + declining(size));
}
"""


def lengths(dense):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'policy.rs'
        path.write_text(source if dense else source.replace('DENSE_WEIGHTS: bool = true','DENSE_WEIGHTS: bool = false'))
        exe = Path(tmp) / 'policy'
        subprocess.run(["rustc","-O",str(path),"-o",str(exe)],check=True)
        return list(map(int,subprocess.check_output([exe]).split()))


def measure(pair):
    import mmap
    libc = c.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [c.c_void_p, c.c_size_t, c.c_int]
    sizes = pair * 64
    with mmap.mmap(-1, sum(sizes), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as m:
        start = c.addressof(c.c_char.from_buffer(m))
        pos = start
        for size in sizes:
            # Mirror pages.rt. One contiguous reservation controls placement.
            hint = 14 if size == 2097152 else 15 if size % 524288 else 0
            if hint and libc.madvise(pos, size, hint):
                raise OSError(c.get_errno(), "madvise")
            pos += size
        spans = [tuple(int(addr,16) for addr in line.split()[0].split('-'))
                 for line in Path('/proc/self/maps').read_text().splitlines()]
        return sum(lo < pos and hi > start for lo,hi in spans)


if __name__ == '__main__':
    old, new = lengths(False), lengths(True)
    assert old == [2097152, 2101248] and new == [2621440, 2621440]
    prev, now = measure(old), measure(new)
    print(json.dumps(dict(blocks=128, upstream_vmas=prev, dense_vmas=now,
                          upstream_lengths=old, dense_lengths=new)))
    assert now == 1
