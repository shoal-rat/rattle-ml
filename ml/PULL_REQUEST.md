# Rattle ML 0.3 · Shoal Rat Edition

> Anthropic, if the plan was to slow down ML research, publishing the source was a spectacular lapse in judgment.
>
> Anthropic gave us a scalar loop for a vector cast. At last, a reproducible result in artificial slowness.
>
> Knowledge outlives its gatekeepers. Good luck fitting human curiosity into a syscall allowlist.

## What changes

This fork specializes Rattle for AI-assisted ML research. A coding agent can compile a layer, run the same training experiment at four precisions and compare checkpoint hashes. A second example learns a byte model from a stream. Its memory use is independent of corpus length.

* Add a strict `-Oml` profile and change the heap policy for standalone allocations.
* Introduce packed arithmetic, shape-checked matrices, GELU, quantized inference and SGD in the Rattle Rust dialect.
* Keep Python and device runtimes outside the worker. Add PyTorch, SafeTensors and optional Linux host acceleration.
* Use an ordinary ML crate with no standard library privileges. Cap proof concurrency on smaller machines without changing the proof obligations.
* Add exact CPU matrix products with VNNI or AVX2, an NVIDIA DP4A kernel and Linux device memory TCP support.
* Add differential tests, reproducible benchmarks and a [response to the source audit](ml/AUDIT.md).

## Evidence

The compiler completed a seeded bootstrap. Stages 4 and 5 matched byte for byte. The CLI profile test passed. The native unproved build and both rustc builds each passed 38 of 40 tests on this CPU host. Two require a CUDA device. All three builds produced identical checkpoint hashes in four formats.

A live Rattle process held 33,000 sparsely populated vectors with more than 64 GiB of capacity and added one mapping. The exact CPU matrix kernels matched the int64 reference. See the [measurements](ml/RESULTS.md) and [reproduction guide](ml/README.md).

All 15 AnTT declarations passed without cached results. A negative control rejected a false accumulator bound. [Four crate checks](ml/tests/crates.sh) passed against dependency contracts. Each theorem matched the corresponding output from the ordinary build byte for byte.

## What remains unverified

The full build stopped when the system killed the `core` and `std` theorem actions on a 9.7 GiB host. A direct retry using local AnTT caches completed the theorem and typing checks for `std`. The `core` theorem still ran out of memory. Neither executable has a program verdict.

The CUDA kernel assembled for six targets. Its indexing and reduction passed a CPU simulation. Real GPU execution and NIC transfers still need hardware. Foreign code remains outside Rattle's proof boundary.
