# SPDX-License-Identifier: Apache-2.0
"""Optional NVIDIA backend. cuda-bindings, NVRTC and PyTorch stay in the host."""
import ctypes
from functools import lru_cache
from pathlib import Path
import threading

SOURCE = Path(__file__).with_name("cuda") / "qlinear.cu"


def _checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA operation failed: {status!r}")
    return values[0] if values else None


def compile_ptx(arch):
    """Compile the real device source, also usable on build hosts without a GPU."""
    from cuda.bindings import nvrtc as nv
    if type(arch) is not int or arch < 61:
        raise ValueError("dp4a requires compute capability 6.1+")
    prog = _checked(nv.nvrtcCreateProgram(SOURCE.read_bytes(), b"qlinear.cu", 0, [], []))
    try:
        opts = [b"--std=c++14", f"--gpu-architecture=compute_{arch}".encode()]
        (status,) = nv.nvrtcCompileProgram(prog, len(opts), opts)
        if int(status):
            buf = bytearray(_checked(nv.nvrtcGetProgramLogSize(prog)))
            _checked(nv.nvrtcGetProgramLog(prog, buf))
            raise RuntimeError(buf.decode(errors="replace").rstrip("\0"))
        buf = bytearray(_checked(nv.nvrtcGetPTXSize(prog)))
        _checked(nv.nvrtcGetPTX(prog, buf))
        return bytes(buf)
    finally:
        _checked(nv.nvrtcDestroyProgram(prog))


_LOCK = threading.Lock()


@lru_cache(maxsize=None)
def _load(context, arch):
    # The framework owns the CUDA context and its lifetime. Keep one module per
    # context until teardown so an asynchronous launch cannot outlive its module.
    from cuda.bindings import driver as cu
    module = _checked(cu.cuModuleLoadData(compile_ptx(arch)))
    try:
        return module, _checked(cu.cuModuleGetFunction(module, b"ml_qlinear"))
    except BaseException:
        cu.cuModuleUnload(module)
        raise


def qlinear_exact(x, weights):
    """CUDA [..., K] uint8 times [N, K] int8, returning exact [..., N] int64."""
    import torch
    if x.dtype != torch.uint8 or weights.dtype != torch.int8:
        raise TypeError("expected uint8 activations and int8 weights")
    if x.ndim < 1 or weights.ndim != 2 or x.shape[-1] != weights.shape[-1]:
        raise ValueError("incompatible shapes")
    if x.device != weights.device or x.device.type != "cuda" or torch.version.hip:
        raise ValueError("use one NVIDIA device")
    if x.layout != torch.strided or weights.layout != torch.strided:
        raise ValueError("expected strided inputs")
    rows, width = weights.shape
    if width > (2**63 - 1) // 32640:
        raise OverflowError("dot product may exceed int64")
    with torch.cuda.device(x.device):
        output = torch.empty((*x.shape[:-1], rows), dtype=torch.int64, device=x.device)
        if not output.numel() or not width:
            return output.zero_()
        from cuda.bindings import driver as cu
        stream = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("eager CUDA execution required")
        x, weights = x.resolve_neg().contiguous(), weights.resolve_neg().contiguous()
        major, minor = torch.cuda.get_device_capability()
        with _LOCK:
            context = _checked(cu.cuCtxGetCurrent())
            _, kernel = _load(int(context), major * 10 + minor)
        for t in (x, weights):
            t.record_stream(stream)
        args = (x.data_ptr(), weights.data_ptr(), output.data_ptr(), output.numel(), rows, width)
        types = (ctypes.c_void_p,) * 3 + (ctypes.c_uint64,) * 3
        blocks = min((output.numel() + 3) // 4, 65535)
        _checked(cu.cuLaunchKernel(kernel, blocks, 1, 1, 128, 1, 1, 0,
                                    cu.CUstream(stream.cuda_stream), (args, types), 0))
        return output
