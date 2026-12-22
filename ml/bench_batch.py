# SPDX-License-Identifier: Apache-2.0
"""Time the IPC benefit of batching, with the same worker and same data."""
import json
from random import Random
from statistics import median
from time import perf_counter_ns
from rattle_ml import Worker

rng = Random(81)
rows, n = 512, 128
a, b = rng.randbytes(n), rng.randbytes(n*rows)
samples = [[], []]
with Worker() as w:
    for i in range(23):
        for mode in [i % 2, 1 - i % 2]:
            start = perf_counter_ns()
            if mode:
                batch = w.matvec(a,b)
            else:
                single = [w.dot(a,b[k:k+n]) for k in range(0,len(b),n)]
            elapsed = perf_counter_ns()-start
            if i >= 3:
                samples[mode].append(elapsed)
        if batch != single:
            raise RuntimeError("batch mismatch")
    baseline, batched = map(median, samples)
    print(json.dumps(dict(worker=w.path.name, rows=rows, cols=n, single_ns=baseline,
                          batch_ns=batched, ratio=round(baseline/batched,3))))
