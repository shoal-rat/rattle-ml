# Rattle ML 0.3 validation

Local Linux x86-64, AMD EPYC 9V74, Python 3.12.16 and PyTorch 2.16.0+cpu. The compatibility builds used rustc 1.100.1 and nightly 2026-08-15. Each ran 40 Python tests. 38 passed and the two CUDA tests were skipped. The native CPU extension also passed the address and undefined behavior sanitizer harness with leak detection off.

## Native compiler and proofs

The [seeded bootstrap](../rattle/bootstrap.sh) completed with nightly 2026-08-15 on Linux x86_64. The stage 0 AnTT build used opt-level 1. Stage 1 used an existing community compiler. After an interrupted image link, the build resumed with the repository's `build_image` and `link` steps. Stages 4 and 5 produced byte-identical directories. The seed remains trusted. This run omits the from-scratch reference backend and the separate compiler proof suites.

| Executable | SHA256 |
|---|---|
| Seed | `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0` |
| Stage 4, stage 5 and installed compiler | `589bfc9a6dac88f6344996588d556b0f496fd7a190d648d4d12d48fc2706b91b` |

The installed compiler passed [the CLI configuration suite](../rattle/tests/config/builds.sh). `-Oml` and its expanded flags gave the same executable for the smoke test. Conflicting optimization flags failed. The native unproved build passed the arithmetic examples and rejected `Matrix<2, 3> × Matrix<4, 2>` at the call site. It passed 38 of 40 Python tests with the same two CUDA skips. All four checkpoint hashes matched the Rust builds. The layer example produced BF16 values of 1.953125 on the diagonal and approximately −0.158203 on the other entries.

AnTT, built from source, checked all 15 declarations in [Lib.antt](proofs/src/Lib.antt) with `--no-cache`. No holes or rejections were reported. The project enables the native natural-number extension. Replacing the signed 32-bit bound with 2,139,095,039 forced a rejection. A frame of 65,536 maximal products reaches 2,139,095,040 in absolute value. The proofs cover the stated arithmetic models. They do not prove that the GPU, C or Rattle code implements them.

### Crate checks and program verdicts

[The crate checks](tests/crates.sh) passed for the ML library, heap allocator, inference worker and byte trainer with Bazel 9.3.1 and `--define checked=off`. Each uses the contracts of its dependencies. The two libraries also passed the typing step. All four `.theorem` files matched their counterparts from the ordinary build byte for byte. The manual targets only request proof outputs. They publish no executable.

The full build kept the original dependency requirements. Bazel reported `Killed` for the `core` and `std` theorem actions on this 9.7 GiB machine without swap, even with one Bazel job and one proof thread per large crate. A Bazel action query confirmed that both program verdicts consume both theorems.

I retried the two theorem actions directly with the bootstrapped compiler. I used the arguments from `bazel aquery`, separate output paths and the local AnTT cache entries from the interrupted run. The `std` theorem file was 863,632,202 bytes. Its separate typing action passed. The `core` action still ran out of memory before writing its output, even with a streaming compressor waiting for the result. No cached proof was copied into Bazel's outputs. Neither program received a verdict. The training tests use the explicitly unproved native build or the Rust compatibility builds.

## Native memory test

The [live heap probe](tests/heap_live.py) held 33,000 vectors in a Rattle executable built with strict whole-program O3. Their capacity was 69,070,848,000 bytes. Compared with the same process before allocating, Linux reported 84,480,000 KiB of extra virtual space and one extra mapping. At the final sample RSS was 133,040 KiB and page tables used 132,364 KiB. The process checked all sentinel bytes and returned successfully. The test touches only a few pages per allocation.

## Exact CPU matrix products

[bench_exact.py](bench_exact.py) rotates three implementations over 21 measured trials after three warmups. All results matched exactly. These are single-thread medians on a VNNI machine with the benchmark pinned to one logical CPU. Another build was running on separate cores. The byte-input PyTorch reference widens the operands on every call. The second reference starts with wide tensors. The packed path consumes bytes directly. All three produce int64 outputs.

| Batch × rows × width | Widen each call | Already int64 | Packed bytes |
|---|---:|---:|---:|
| 4 × 256 × 2049 | 2.894 ms | 1.888 ms | 0.236 ms |
| 2 × 8 × 100003 | 9.564 ms | 7.298 ms | 0.289 ms |

These numbers compare exact integer reductions on two shapes. They cannot predict training throughput or a comparison against reduced precision GEMM.

## Device status

NVRTC and ptxas from CUDA 12.9 with cuda-bindings 12.9.11 compiled and assembled the mixed signedness DP4A kernel for SM 75, 80, 89, 90, 100 and 120. The [CPU harness](tests/lanes.cpp) ran the kernel's indexing and reduction with simulated shuffle reads and a software four-byte operation. It checked output guards, idle warps, repeated grid iterations and unaligned tails against scalar int64 sums under AddressSanitizer and UndefinedBehaviorSanitizer. Adding those test hooks left the generated PTX byte-identical on all six targets. No NVIDIA driver or device was available. The [strict hardware check](tests/hardware.py) exited with an error as expected on that host.

Ordinary TCP delivery was tested on loopback. The mixed host and device tests simulate delivery and immediate reuse of returned buffers. Netlink registration and cleanup used simulated replies. The execution environment refused to open a generic netlink socket. No real GPU memory export, queue binding or device transfer is claimed.

## Coverage

| Test | Observation |
|---|---|
| Low precision | All 131,584 encodings checked against independent decoders and PyTorch CPU. Every adjacent positive finite midpoint and both neighboring FP32 values checked. |
| Kernel arithmetic | Random cast inputs and power-of-two boundaries matched binary32. Byte dot tests cover a result below INT32_MIN. |
| PyTorch | CPU training, scoped FTZ/DAZ, fake quantization and checkpoint reload passed. No CUDA device was present. |
| Native host | Direct I/O with an unaligned file offset and final partial page passed. NUMA node 0, direct I/O plus NUMA, SysV sharing and fork passed. Multiple NUMA nodes were unavailable. |
| Heap | A controlled 128-block experiment produced 128 VMAs with upstream hints and one with dense hints. A separate sparse file test read a slice above offset 64 GiB. |
| Native diagnostics | AddressSanitizer and UndefinedBehaviorSanitizer passed for the C arithmetic harness. LeakSanitizer could not run under the environment's tracer. |

## Additional checks in 0.2

* A SafeTensors 0.8.0 writer produced a mixed checkpoint. Streaming and mapped PyTorch loads agreed for four packed dtypes. Duplicate keys, gaps, overflow and overlapping ranges were rejected.
* Incompatible inner dimensions produced compiler error E0308. The GELU forward and gradient results, erf and erfc matched Python math rounded to FP32 on a grid of 65,537 inputs from −16 to 16.
* The BF16 byte model trained on `abcabcabcabc` reduced mean training NLL from 5.545177 to 0.038307. Tests reloaded all four formats and recovered the next byte after a, b and c.
* CPU affinity and page locking passed. TCP loopback received ordinary data and returned completions for two MSG_ZEROCOPY sends. DMA metadata and cleanup used simulated tokens. No NIC transfer to GPU memory was tested.
* Both AVX2 and AVX-512 paths matched the scalar dot result. FP32 truncation covered 100,001 random bit patterns and exceptional values.

## Checkpoint error

A deterministic four-variable regression uses 32 full-batch updates, FP32 master weights and a packed forward pass. Starting mean squared error was 4.078125. The scalar and SIMD builds agreed on every checkpoint hash.

| Storage | Reloaded MSE | Bytes |
|---|---:|---:|
| F16 | 0 | 8 |
| BF16 | 0 | 8 |
| E4M3FN | 0 | 4 |
| E5M2 | 0.015625 | 4 |

## Interpreting performance

One set of 30 alternating timed trials on 1,048,579 byte pairs measured 209,656 ns median for the C baseline and 25,378.5 ns with AVX-512 VNNI dispatch. That is about 8.26× for this dot product on this host. The baseline uses normal compiler optimizations. This comparison says nothing about total model training time. The host binary contained both `vpdpbusd` and `vcvtdq2ps`.

Using `RATTLE_ML_WORKER=ml/build/worker-simd python3 ml/bench_batch.py`, 20 alternating measured trials of 512 rows by 128 bytes gave 10.673 ms median for individual pipe requests and 0.297 ms for batching. The observed 35.97× gain measures reduced IPC overhead with an identical numeric result.

The allocator test reserves one contiguous range to control placement. It applies the runtime's advice based on the lengths produced by the extracted helpers. Dense mode rounds a 2 MiB mapping to 2.5 MiB. This makes an explicit trade of virtual address space for fewer mapping boundaries. Real fragmentation, the kernel's policy and `vm.max_map_count` still matter. The test did not allocate 64 GiB of physical memory.

The optional Linux stress test `python3 ml/tests/large_maps.py` used 32,768 independent anonymous mappings with the extracted length policy. With vm.max_map_count at 65,530, the original policy reserved 64.0625 GiB and added 32,772 process VMAs, including bookkeeping. Dense mode reserved 80 GiB and added one. Both succeeded. No payload pages were written. Skip this test on a host with constrained virtual memory or strict commitment limits.

## Boundaries

Rattle's [foreign interface](../rattle/compiler/backend/abi/ffi/README.md) does not extend an executable theorem to arbitrary Python, C or device code. This distribution uses a standalone worker so that a Rattle verdict can apply to that worker independently. The native host library has no such proof. No proof settings were relaxed. The original generic SIMD cast and the formal Linux model are unchanged. The new ML operations use their own paths.
