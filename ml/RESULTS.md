# Rattle ML 0.2 validation

Local Linux x86-64, AMD EPYC 9V74, Python 3.12.16 and PyTorch 2.16.0+cpu. The compatibility builds used rustc 1.100.1 and nightly 2026-08-15. Each executed 30 Python tests, with 29 passing and CUDA unavailable. The fork changes the compiler front end and allocator. Their isolated tests compile extracted functions with rustc. Full bootstrap, Bazel and AnTT verdicts are outstanding.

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
