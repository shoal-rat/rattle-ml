# Rattle ML research guide

Run everything from the repository root. Start with a trusted, immutable input file. Python 3.10+, a little endian machine and rustc with edition 2024 support are enough for the portable path. PyTorch is optional. The Linux native extension requires x86-64 and a recent GCC.

## Choose a build

| Command | What it exercises |
|---|---|
| `./ml/check.sh portable` | Stable Rust, scalar compatibility kernels and the Python suite |
| `./ml/check.sh simd` | Nightly Rust with portable SIMD, using the same ML sources. Tested with nightly 2026-08-15. |
| `./ml/check.sh native-unproved` | Fork compiler with `-Oml`, explicit `--unproved`, arithmetic checks and shape tests. Bootstrap first. |
| `./ml/tests/crates.sh` | AnTT arithmetic checks and four independent Rattle crate proofs against dependency contracts. Bootstrap first. |
| `./ml/check.sh rattle` | The Rattle Bazel target with its normal proof requirements and strict O3 settings. Bootstrap first. |

Each successful `check.sh` run builds the optional native extension on Linux x86-64. `./ml/build.sh portable` alone skips that step. To use a nondefault executable from Python set `RATTLE_ML_WORKER` to its absolute path. Use the same binary for every trial in a series. A worker runs trusted kernels in a separate process. It is not a security sandbox.

Follow the [bootstrap instructions](../rattle/README.md#building-from-source) on x86-64 Linux, then run the Rattle checks.

```sh
(cd rattle && bazel test //tests/config:builds_test)
./ml/tests/crates.sh
./ml/check.sh rattle
```

The native modes both run [the arithmetic checks](proofs/src/Lib.antt) without the AnTT cache. Set `ANTT` to an absolute checker path if necessary. A second run has to reject a deliberately false bound.

Use [crates.sh](tests/crates.sh) for quick feedback on the ML library, heap, worker and byte trainer. It builds manual `.crate_proof` targets against the contracts of their dependencies. It also checks typing for the two libraries. These targets emit no executable and give no whole-program verdict. For example, to check just the worker, run `(cd rattle && bazel build --define checked=off //examples/ml_worker:ml_worker.crate_proof)`. The regular executable targets still require the dependency theorems and a program verdict.

To limit resource use, add the following lines to your local `rattle/user.bazelrc`. They run one action at a time and cap proof threads within it. Serializing individual crates can still require substantial memory. The upstream compiler's own `//compiler:proved` and `//compiler:verdicts` tests are separate, much larger builds.

```text
build --jobs=1 --define rattle_proof_threads=4
build --define rattle_theorem_threads_core=1 --define rattle_theorem_threads_std=1
```

Add `//research/ml` and `//library/std` to a Rattle crate's dependencies. The legacy label `//library/ml` forwards to that ordinary crate. This keeps ML code out of the compiler's privileged standard library list. A Rust dialect file can use the following directly.

```rust
use ml::{BF16, dot_u8_i8, sgd};
let weight = BF16::from_f32(0.75);
let mut w = [weight.to_f32()];
sgd(&mut w, &[0.5], 0.25);
assert_eq!(w[0], 0.625);
assert_eq!(dot_u8_i8(&[255, 1], &[128, 127]), -32513);
```

The CLI profile `-Oml` expands to `-O3 --whole-program --no-fallback`. Its existing checks reject incremental and conflicting levels. It makes no promise about the instruction chosen for any specific loop. Bazel requests the same options directly in the worker rule.

## Work with weights

```sh
PYTHONPATH=ml python3 - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from rattle_ml import Worker
with TemporaryDirectory() as d, Worker() as worker:
    p = Path(d) / 'weights'
    p.write_bytes(worker.pack('bf16', [0.25, -0.5, 0.75, 1.0]))
    print(worker.unpack('bf16', p.read_bytes()))
    print(worker.dot(bytes([255, 1]), bytes([128, 127])))
    # With PyTorch installed:
    # print(worker.tensor(p, 'bf16', (2, 2), device='cpu'))
PY
```

- Formats are little endian. Encoding rounds once to nearest with ties to even. E4M3FN saturates at ±448. Other formats overflow to signed infinity. NaNs are canonicalized. Arithmetic and optimizer state use FP32. These are storage types in the ML library, without new primitive MIR types.
- `worker.weights(path, fmt, offset=0, count=None)` yields decoded FP32 byte chunks of at most 256 KiB. Offset is in bytes. Count is in elements. Only a window is mapped at a time. Never truncate a mapped file. `tensor` allocates its full output on the requested device.
- Build with `./ml/native/build.sh` for `direct=True` or `node=0`. The latter binds scratch pages before the read. The former reopens the descriptor through Linux procfs and uses aligned O_DIRECT reads with a checked tail. Filesystems with other alignment requirements may refuse. Unsupported requests raise an error. Plain mmap is the portable path.
- `host.dot` accepts unsigned activations and signed weights stored as raw bytes. It dispatches VNNI when available. `host.cast_i32` uses AVX2 where available. Host acceleration is separate from the Rattle worker. Both implementations handle tails.
- Use `with host.flush_denormals():` only around synchronous host arithmetic that tolerates loss of subnormals. It restores the calling thread's MXCSR on exit, including exceptions. Existing MKL and PyTorch worker threads have independent state.
- Linux `host.fork_shared(data, transform)` uses private SysV memory, inherited across fork and marked for deletion on final detach. Call before starting thread pools or initializing CUDA. Only use trusted fixed-size transforms. Use a fresh Worker in a child.
- `torch_ml.fake_quantize` uses a straight-through gradient. `qlinear` computes a dequantized float matmul and may round large sums. Use `worker.dot` for exact integer checks. `torch_ml.step` provides reference CPU updates through the worker and device updates through PyTorch. GPU driver calls remain with PyTorch. No arbitrary ioctl interface is exposed.

## What an agent can check

Run `./ml/check.sh portable` before editing, then choose a kernel and change only that kernel. Compare JSON checkpoint errors and hashes from `python3 ml/research.py`. Repeat with the SIMD and Rattle modes when available. Run `python3 ml/bench.py` on an idle host to time the C ABI with and without dispatch. Keep skipped devices visible. Require the actual Bazel verdict before describing a Rattle program as verified.

The worker accepts a byte opcode and a little endian u32 count up to 65,536. Operations 0 through 3 encode FP32 in table order, 4 through 7 decode, 8 returns one signed i64 dot product for two byte arrays, 9 reads a float rate followed by weights and gradients, and 10 converts signed i32 to FP32. Invalid or truncated packets terminate the process. The host checks both request and response lengths. Pipes copy data, so use the native or PyTorch route for bandwidth sensitive work.

## Compile a layer and train a byte model

```sh
./ml/compile.sh portable ml/layer.rs ml/build/layer
ml/build/layer
./ml/build.sh portable
printf 'abcabcabcabc' | ml/build/train-portable bf16 > ml/build/bytes.bf16
RATTLE_ML_WORKER=ml/build/worker-portable python3 ml/bench_batch.py
```

The standalone compiler wrapper accepts a trusted Rust source file and links the ML library with rustc. Replace `portable` with `simd` for the nightly library. Use `native-unproved` to compile the experiment with the fork's Rattle compiler during development. The [example](layer.rs) multiplies two matrices, applies GELU and rounds to BF16. The output of `Matrix<R,C>::multiply` with a `Matrix<C,N>` is an optional `Matrix<R,N>`. Dimensions must be positive. The constructor checks the buffer length. The negative compilation test intentionally passes incompatible matrices.

The [byte trainer](../rattle/examples/train_bytes/src/main.rs) reads standard input once and counts transitions across chunk boundaries. It trains 256 conditional distributions for 32 steps using quantized logits and FP32 master weights. It reports mean negative log likelihood on standard error. Standard output holds 256 × 256 raw logits in row order. Each row is indexed by the previous byte. This example demonstrates a training pipeline. The repeated three-character input is a smoke test with no held-out data.

```python
# Run with PYTHONPATH=ml after training.
from rattle_ml import Worker
with Worker() as worker:
    scores = worker.tensor("ml/build/bytes.bf16", "bf16", (256, 256))
    print(chr(int(scores[ord("a")].argmax())))  # b
```

Opcode 11 reads a u32 row count, one unsigned activation vector and a row-major signed byte matrix. It returns one i64 per row. The count in the frame header is the vector width. Each matrix frame contains at most 65,536 weights. `worker.matvec` splits larger inputs. Operations 12 through 15 apply `erf`, `erfc`, `gelu` or `gelu_grad` to an FP32 vector. Use `worker.activation(name, values)` to select one. Opcode 16 converts FP32 to signed i32 with truncation toward zero, saturation and NaN mapped to zero. Call `worker.trunc_f32(values)` for that direction and `worker.cast_i32(values)` for the reverse.

## Read a named checkpoint tensor

```python
from rattle_ml import Worker
with Worker() as w:
    for block in w.safetensors("model.safetensors", "layer.weight"):
        print(len(block))  # decoded FP32 bytes
```

The streaming reader checks duplicate names, extents, gap-free coverage and shapes before decoding. It accepts a header up to 16 MiB and rank up to 64. It supports the four packed formats in the example and permits common byte-aligned numeric tensors elsewhere in the same file. Use `prefetch=True` with the file mapping path for MADV_WILLNEED. The direct and NUMA modes accept the same arguments as `weights`. Keep the file immutable for the lifetime of a read.

For an existing PyTorch training loop, install PyTorch and safetensors. Call `torch_ml.load_packed(path, name, device="cpu")` for a mapped tensor in its original dtype. Treat it as immutable. Moving it to a GPU requires a device copy. The interoperability tests use safetensors 0.8.0.

## Linux host options

`host.trunc_f32` saturates on overflow and maps NaN to zero. `host.dot(..., simd="avx2")` selects the wide multiply path when available. `host.affinity(cpus)` and `host.pinned_buffer(size)` are context managers. They restore the caller's prior CPU set and release staging pages respectively. Release all memory views before returning a buffer.

For a fresh, dedicated blocking TCP socket, `devnet.ZeroCopySender(sock).send(data)` returns the byte count and whether Linux reported a copy. Handle short writes. The sender stages input in a private mapping and waits for one completion at a time. This is a kernel transport option and still involves a user space copy. Use one sender per socket from one thread.

On a [configured Linux RX socket](https://docs.kernel.org/networking/devmem.html), use `with devnet.receive(sock, size, capacities) as fragments` to obtain ordered bytes and device slices. Supply capacities by registered DMA buffer ID. Synchronize device consumers inside the context before it releases the tokens. The module targets Linux x86-64. Out-of-range metadata invalidates the connection. Network tests use loopback and simulated fragments.

## Exact matrix products

`torch_ml.qlinear_exact(x, weights)` takes unsigned bytes of shape `[..., K]` and signed bytes of shape `[N, K]` on the same device. The result has shape `[..., N]` and dtype `torch.int64`. It accepts noncontiguous tensors. Keep the input storage alive and unchanged while a kernel reads it. CPU tensors use the Linux extension if built, otherwise PyTorch int64 matmul. The CUDA path uses the current PyTorch stream and requires eager execution on an NVIDIA device with DP4A support. GPU driver calls are outside the Rattle worker.

```sh
./ml/native/build.sh
python3 ml/bench_exact.py
PYTHONPATH=ml python3 - <<'PY'
import torch
from torch_ml import qlinear_exact
x = torch.full((1, 100003), 255, dtype=torch.uint8)
w = torch.full((1, 100003), -128, dtype=torch.int8)
assert qlinear_exact(x, w).item() == -32640 * 100003
PY
```

For offline device compilation, install NVIDIA's `cuda-bindings`, NVRTC and the CUDA assembler. Put `ptxas` on PATH and NVRTC on the dynamic loader's search path. The tested versions are in [RESULTS.md](RESULTS.md). Pass individual architecture numbers to select a subset. For execution, also install a matching CUDA build of PyTorch and build a worker first.

```sh
python3 ml/tests/compile_cuda.py 75 80 89 90 100 120
RATTLE_ML_WORKER="$PWD/ml/build/worker-rattle" python3 ml/tests/hardware.py
```

Hardware acceptance fails on a missing device, a skipped test or any disagreement with the worker. It covers tails, transposed batches, a sum below the int32 minimum, an alternate stream and a grid that needs more than one pass.

## Receive GPU data from a prepared NIC

This optional test requires a dedicated Linux test interface with header split, RSS isolation and flow steering already configured. Read the [Linux devmem TCP requirements](https://docs.kernel.org/networking/devmem.html) and [NVIDIA memory ordering requirements](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html) first. Use an idle reserved queue with the required network administration capability. Binding a live queue can interrupt traffic. The library leaves interface policy untouched. CUDA DMA-BUF export must be supported. Use only a trusted peer on a private test network.

```sh
# Receiver, after building the default portable worker
python3 ml/tests/hardware.py --rx "$IFACE" "$QUEUE" "$LOCAL_IP" "$PORT"
# Peer, after the receiver prints its ready address. Use OpenBSD netcat.
python3 ml/tests/hardware.py --payload | nc -N "$LOCAL_IP" "$PORT"
```

The receiver checks two different payloads. Each must include actual DMA fragments. All bytes must match after token release. A host-only delivery fails this test. For applications, `devmem.rx_queue(interface, queue, storage)` exports a dedicated, page-aligned CUDA byte tensor. Keep the context open until every receiving TCP socket has closed. Pass its mapping to `devnet.receive_into(sock, target, buffers, require_dma=True)`. The destination must be separate from the registered storage. Each receive copies fragments to owned storage, then waits for the CUDA stream before returning the pages to the NIC. Discard a partial destination after an error.

## Observe the live Rattle heap

```sh
./ml/compile.sh native-unproved ml/tests/heap_live.rs ml/build/heap-live
python3 ml/tests/heap_live.py ml/build/heap-live
```

This Linux probe holds 128 alternating ordinary and zeroed vectors. On a host that can reserve over 81 GiB of address space, add `--blocks 33000` to exercise the 64 GiB boundary. It reads the child's mapping count and resident memory through procfs. The child checks the first byte of every vector before release. Avoid the large run under strict overcommit or tight memory limits. It measures sparse allocations and stops early if sampled RSS plus page tables exceeds 512 MiB.
