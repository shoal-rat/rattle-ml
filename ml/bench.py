#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the same C ABI on identical buffers. Timings include Python dispatch."""
import json
from random import Random
from statistics import median
from time import perf_counter_ns
from host import dot, vnni

rng = Random(1977)
a, b = rng.randbytes(1048579), rng.randbytes(1048579)
expected = dot(a,b,simd=False)
samples = [[], []]
for i in range(32):
    for mode in [i % 2, 1 - i % 2]:
        start = perf_counter_ns()
        value = dot(a,b,simd=mode)
        elapsed = perf_counter_ns() - start
        if value != expected:
            raise RuntimeError("dot mismatch")
        if i >= 2:
            samples[mode].append(elapsed)
baseline, dispatched = map(median, samples)
print(json.dumps(dict(n=len(a), vnni=bool(vnni()), baseline_ns=baseline,
                      dispatched_ns=dispatched, ratio=round(baseline/dispatched, 3))))
