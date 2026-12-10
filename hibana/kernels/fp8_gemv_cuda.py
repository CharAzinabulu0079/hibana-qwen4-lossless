"""CUDA small-M FP8 GEMV (see csrc/fp8_gemv.cu), compiled on first use.

Extended in v1.0.0 to support M=1..9, small-N occupancy (N<=512),
dual-scale fused GDN qkv+z projection, and half-warp K=256 (hc_up) with optional SiLU.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "fp8_gemv.cu"
EXT_MAX_ROWS = 9

COUNTERS = {
    "gemv_m5_9_calls": 0,
    "gemv_k256_calls": 0,
    "gemv_dual_qkvz_calls": 0,
    "b12x_moe_calls": 0,
    "ple_gpu_graph_gathers": 0,
}


def counters() -> dict[str, int]:
    return dict(COUNTERS)


@lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load

    from hibana.engine.config import current
    arch = current().cuda_arch
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch)
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(
        name=f"hibana_fp8_gemv_{revision}",
        sources=[str(_SRC)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def fp8_gemv_cuda(x_q: torch.Tensor, w_q: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """x_q: [M<=9, K] fp8, w_q: [N, K] fp8, alpha: [] or [1] fp32 -> [M, N] bf16."""
    return _module().fp8_gemv(x_q.contiguous(), w_q, alpha.reshape(1).contiguous())


def fp8_gemv_quant_cuda(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor, scale_out: torch.Tensor | None = None) -> torch.Tensor:
    """x: BF16 [M<=9, K], quantized per tensor inside the GEMV; w_q: [N, K] fp8 -> [M, N] bf16."""
    if x.shape[0] > 4:
        COUNTERS["gemv_m5_9_calls"] += 1
    return _module().fp8_gemv_quant(x.contiguous(), w_q, w_scale.reshape(1).contiguous(), scale_out)


def fp8_gemv_quant_dual_cuda(x: torch.Tensor, w_q: torch.Tensor, w_scale1: torch.Tensor, w_scale2: torch.Tensor, split_row: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact dual-scale fused projection returning two contiguous tensors (out1[M, split_row], out2[M, N - split_row])."""
    COUNTERS["gemv_dual_qkvz_calls"] += 1
    sr = int(split_row)
    m = x.shape[0]
    n = w_q.shape[0]
    flat = _module().fp8_gemv_quant_dual(
        x.contiguous(), w_q, w_scale1.reshape(1).contiguous(), w_scale2.reshape(1).contiguous(), sr
    ).view(-1)
    cut = m * sr
    return flat[:cut].view(m, sr), flat[cut:].view(m, n - sr)


def fp8_gemv_quant_k256_cuda(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor, *, silu: bool = False) -> torch.Tensor:
    """Half-warp K=256 FP8 GEMV with optional fused SiLU (e.g. hc_up [8192, 256])."""
    COUNTERS["gemv_k256_calls"] += 1
    return _module().fp8_gemv_quant_k256(x.contiguous(), w_q, w_scale.reshape(1).contiguous(), bool(silu))
