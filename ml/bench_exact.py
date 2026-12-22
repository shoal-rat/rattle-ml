# SPDX-License-Identifier: Apache-2.0
"""Single-thread CPU comparison with exact semantics and byte inputs on both paths."""
import json
from statistics import median
from time import perf_counter_ns

import torch
import host
from torch_ml import qlinear_exact


def compare(batch, rows, width):
    rng = torch.Generator().manual_seed(74)
    x = torch.randint(0, 256, (batch, width), dtype=torch.uint8, generator=rng)
    w = torch.randint(-128, 128, (rows, width), dtype=torch.int8, generator=rng)
    x[0].fill_(255)
    w[0].fill_(-128)
    xl, wl = x.long(), w.long()
    expected = xl @ wl.T
    if expected[0, 0].item() != -32640 * width:
        raise RuntimeError("reference mismatch")
    times = [[], [], []]
    for i in range(24):
        for j in range(3):
            mode = (i+j) % 3
            start = perf_counter_ns()
            if mode == 0:
                value = x.long() @ w.long().T
            elif mode == 1:
                value = xl @ wl.T
            else:
                value = qlinear_exact(x, w)
            elapsed = perf_counter_ns() - start
            if not torch.equal(value, expected):
                raise RuntimeError("exact kernel mismatch")
            if i >= 3:
                times[mode].append(elapsed)
    baseline, wide, packed = map(median, times)
    print(json.dumps(dict(batch=batch, rows=rows, width=width, torch=torch.__version__,
                          vnni=bool(host.vnni()), avx2=bool(host.avx2()),
                          int64_ns=baseline, preconverted_ns=wide, packed_ns=packed,
                          ratio=round(baseline/packed, 3), preconverted_ratio=round(wide/packed, 3))))


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare(4, 256, 2049)
    compare(2, 8, 100003)
