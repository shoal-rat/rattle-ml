#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A deterministic checkpoint and training experiment with machine readable output."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter
from rattle_ml import Worker, FORMATS, f32


def run(worker, fmt, steps):
    # Orthogonal columns make the expected optimum independently checkable.
    x = [[1.,1.,1.,1.], [1.,-1.,1.,-1.], [1.,1.,-1.,-1.], [1.,-1.,-1.,1.]]
    y = [2.125, -1.125, 0.875, 3.125]
    w = [0.] * 4
    losses = []
    start = perf_counter()
    for _ in range(steps):
        q = worker.unpack(fmt, worker.pack(fmt, w))
        errors = [sum(a*b for a,b in zip(row, q)) - label for row,label in zip(x,y)]
        losses.append(sum(z*z for z in errors)/len(x))
        grad = [2*sum(row[i]*e for row,e in zip(x,errors))/len(x) for i in range(len(w))]
        w = worker.sgd(w, grad, 0.125)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "checkpoint"
        path.write_bytes(worker.pack(fmt, w))
        from struct import unpack
        q = unpack("<4f", b"".join(worker.weights(path, fmt)))
        mse = sum((sum(a*b for a,b in zip(row,q))-label)**2 for row,label in zip(x,y))/len(x)
        if not math.isfinite(mse) or mse >= losses[0] * 0.01:
            raise RuntimeError(f"{fmt} did not converge: {mse}")
        return dict(format=fmt, steps=steps, initial_mse=losses[0], checkpoint_mse=mse,
                    checkpoint_bytes=path.stat().st_size, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    elapsed_s=round(perf_counter()-start, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--format", choices=FORMATS)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    with Worker() as worker:
        print(json.dumps({"worker": worker.path.name,
              "binary_sha256": hashlib.sha256(worker.path.read_bytes()).hexdigest(),
              "runs": [run(worker, fmt, args.steps) for fmt in ([args.format] if args.format else FORMATS)]},
              indent=2, allow_nan=False))
