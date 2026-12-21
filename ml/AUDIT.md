# What changed after the source audit

We compared [macintog's source audit](https://github.com/macintog/rattle-ml-audit) with [Rattle 3237c149](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56). The [original post](https://x.com/macintogdev/status/2134722652149358923) makes a claim about intent. The report describes a static analysis and reports no overt tampering. The engineering questions below can be tested independently of that claim.

| Concern | Path in this fork | Remaining boundary |
|---|---|---|
| FP16, BF16 and FP8 | Four compact storage types, operators, packing, decoding, FP32 master weights | No new primitive types in MIR. Operators promote to FP32 before rounding. |
| SIMD casts | The ML library splits signed 32-bit inputs into exact partial values. Host AVX2 converts in both directions. | Other generic casts in core still use the original lowering. |
| Quantized dot | Exact signed 64-bit totals with portable, SIMD, AVX2 and VNNI implementations | Only the native host emits VNNI. Rattle's x86 theorem is unchanged. |
| Activations | FP32 erf, erfc, GELU and gradient in the ML library | Reference math with f64 intermediates. No claim of correct rounding for every input. |
| Tensor type algebra and specialization | Matrix dimensions are const parameters. Inner dimensions must agree. Dynamic data uses flat buffers and checked frames. Strict O3 reports fallback failures. | No general const expression evaluator. Existing compiler table, prover and specialization limits remain. |
| Python, GPU and FTZ | Separate worker plus host PyTorch adapter. Scoped host MXCSR, restored on unwind. | No proof for an arbitrary shared object, GPU driver or foreign pointer. PyTorch owns the device. Rattle's floating point model is unchanged. |
| Checkpoint and heap | Bounded mapped reads, optional prefetch, SafeTensors, direct I/O, dense allocation policy | Extra virtual space near 2 MiB. No fixed 64 GiB failure threshold was reproduced. |
| Multiprocessing and placement | Linux host supplies mbind, thread affinity, mlock, fork and private SysV segments | Subject to permissions and OS limits. No global memory policy changes or cross-process inspection. |
| Network | Linux TCP completion handling and DMA buffer receive metadata on configured sockets | The operator must supply the NIC and DMA buffer setup. Real device DMA remains untested. |
| Lints, hash defaults and atomics | Compatibility compilation forbids unsafe code and bidi controls in comments and literals. The worker uses dense arrays for byte counts. The host serializes each connection. | This leaves general Rattle lint handling, hash seeding and atomic orderings intact. |
| Provers, VM assumptions and external model rules | Reproducible local tests need no hosted AI service. Proof flags stay enabled on the Rattle targets. | This project supplies no missing oracle or new hardware theorem. It cannot change a third party's service policy. |

The [validation notes](RESULTS.md) distinguish source changes, tests on the host and work that still requires a proof build or hardware. Never treat a successful compatibility build as a verdict.
