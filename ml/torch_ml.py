# SPDX-License-Identifier: Apache-2.0
"""PyTorch owns device memory and all driver calls. No raw device pointers cross the pipe."""
import math
from pathlib import Path
import torch
from rattle_ml import blocks

TYPES = {"f16": torch.float16, "bf16": torch.bfloat16,
         "e4m3fn": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}


def fake_quantize(x, fmt, scale=1.0):
    """Scaled fake quantization with a straight-through gradient for finite inputs."""
    if not x.is_floating_point() or not 0 < scale < float('inf'):
        raise ValueError("expected floating data and a positive finite scale")
    dtype = TYPES[fmt]
    scaled = x.detach().float() / scale
    if fmt == "e4m3fn":
        scaled = scaled.clamp(-448., 448.)
    rounded = (scaled.to(dtype).float() * scale).to(x.dtype)
    return rounded + (x - x.detach())


def qlinear(activations, weights, a_scale=1., w_scale=1.):
    """Inference using a PyTorch matmul on the calling device. Last axis is the input."""
    if activations.dtype != torch.uint8 or weights.dtype != torch.int8:
        raise TypeError("expected uint8 activations and int8 weights")
    if activations.ndim < 1 or weights.ndim != 2 or activations.shape[-1] != weights.shape[-1]:
        raise ValueError("expected [..., K] and [N, K]")
    return (activations.float() @ weights.float().T) * (a_scale * w_scale)


def qlinear_exact(x, weights):
    """Eager, exact [..., K] @ [N, K].T for uint8 x int8 on CPU or NVIDIA.

    Inputs must remain alive and unmodified for the duration of the operation.
    Noncontiguous tensors are copied. The native CPU path is synchronous.
    """
    if x.dtype != torch.uint8 or weights.dtype != torch.int8:
        raise TypeError("expected uint8 activations and int8 weights")
    if x.ndim < 1 or weights.ndim != 2 or x.shape[-1] != weights.shape[-1]:
        raise ValueError("incompatible shapes")
    if x.layout != torch.strided or weights.layout != torch.strided or x.device != weights.device:
        raise ValueError("use strided tensors on the same device")
    if x.is_cuda:
        from cuda_ml import qlinear_exact as cuda_kernel
        return cuda_kernel(x, weights)
    if x.device.type != "cpu":
        raise ValueError("expected CPU or CUDA tensors")
    rows, width = weights.shape
    if width > (2**63 - 1) // 32640:
        raise OverflowError("dot product may exceed int64")
    shape = (*x.shape[:-1], rows)
    if not x.numel() or not rows:
        return torch.zeros(shape, dtype=torch.int64, device="cpu")
    if not Path(__file__).with_name("build").joinpath("libmlhost.so").is_file():
        return x.long() @ weights.long().T
    import host
    x, weights = x.resolve_neg().contiguous(), weights.resolve_neg().contiguous()
    out = torch.empty(shape, dtype=torch.int64, device="cpu")
    host.check(host._qlinear(x.data_ptr(), weights.data_ptr(), out.data_ptr(),
                             x.numel() // width, rows, width))
    return out


@torch.no_grad()
def step(worker, parameters, lr):
    """Reference SGD for dense float32 tensors. GPU updates stay on the GPU."""
    if lr < 0 or not math.isfinite(lr):
        raise ValueError("invalid learning rate")
    for p in parameters:
        if p.grad is None:
            continue
        if p.dtype != torch.float32 or p.grad.is_sparse:
            raise TypeError("expected dense float32 parameters and gradients")
        if p.device.type == "cpu":
            # Bound temporary Python lists to a worker frame, even for large weights.
            flat, grad = p.flatten(), p.grad.flatten()
            for start, n in blocks(flat.numel()):
                view = flat[start:start+n]
                values = worker.sgd(view.tolist(), grad[start:start+n].tolist(), lr)
                view.copy_(torch.tensor(values, dtype=p.dtype, device=p.device))
            if not p.is_contiguous():
                p.copy_(flat.reshape_as(p))
        else:
            p.add_(p.grad, alpha=-lr)


def load_packed(path, name, device="cpu"):
    """Keep weights in their storage dtype. Use the official mapped reader.
    Treat returned CPU tensors as immutable. Keep the file unchanged while in use.
    """
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        values = checkpoint.get_tensor(name)
        if values.dtype not in TYPES.values():
            raise ValueError("expected F16, BF16, E4M3FN or E5M2")
        return values.to(device=device)
