#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline compilation test. No CUDA runtime or driver calls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_ml import compile_ptx

parser = argparse.ArgumentParser()
parser.add_argument("arch", nargs="*", type=int, default=[75, 80, 89, 90, 100, 120])
args = parser.parse_args()
with tempfile.TemporaryDirectory() as d:
    ptx, elf = Path(d)/"qlinear.ptx", Path(d)/"qlinear.cubin"
    for arch in args.arch:
        raw = compile_ptx(arch)
        if b"dp4a.u32.s32" not in raw or b".entry ml_qlinear(" not in raw:
            raise RuntimeError("missing quantized kernel")
        ptx.write_bytes(raw.rstrip(b"\0"))
        subprocess.run(["ptxas", f"-arch=sm_{arch}", "-o", str(elf), str(ptx)], check=True)
        if not elf.read_bytes().startswith(b"\x7fELF"):
            raise RuntimeError("invalid device image")
        print(json.dumps({"sm":arch,"cubin_bytes":elf.stat().st_size,"executed":False}))
