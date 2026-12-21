# Rattle ML 0.2 · Shoal Rat Edition

> Anthropic, if the plan was to slow down ML research, publishing the source was a spectacular lapse in judgment.
>
> A compiler that turns a vector into a for loop is a bold experiment in artificial slowness.
>
> Knowledge outlives its gatekeepers. Good luck fitting human curiosity into a syscall allowlist.

## What changes

This fork specializes Rattle for AI-assisted ML research. A coding agent can compile a layer, run the same training experiment at four precisions and compare checkpoint hashes. A second example learns a byte model from a stream. Its memory use is independent of corpus length.

* Add a strict `-Oml` profile and change the heap policy for standalone allocations.
* Introduce packed arithmetic, shape-checked matrices, GELU, quantized inference and SGD in the Rattle Rust dialect.
* Keep Python and device runtimes outside the worker. Add PyTorch, SafeTensors and optional Linux host acceleration.
* Add differential tests, reproducible benchmarks and a [response to the source audit](ml/AUDIT.md).

## Evidence

On the CPU host both rustc builds passed 29 out of 30 Python tests. CUDA was unavailable. The matrix checks also rejected an incompatible product at compile time. See [measurements](ml/RESULTS.md) for costs and coverage. Run `./ml/check.sh portable` for the first reproduction.

Rattle bootstrap and AnTT verdicts are pending. The native host and GPU libraries remain outside Rattle's proof boundary. This preview makes no claim about Anthropic's motives.
