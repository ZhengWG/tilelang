"""Optional SOTA baselines used by the H20 comparison harness.

Each helper returns None when the library is missing so a partial install
still produces a TileLang-vs-available-baseline table.
"""

from __future__ import annotations

from collections.abc import Callable


def try_triton_matmul(a, b, *, trans_B: bool) -> Callable | None:
    """Return a callable C = A @ B or A @ B.T using a fixed Triton config.

    The tile (128, 128, 64) and 3-stage pipeline match the TileLang default so
    the first comparison is schedule-vs-schedule, not autotune-vs-default.
    """
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None

    @triton.jit
    def _kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TRANS_B: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        if TRANS_B:
            b_ptrs = b_ptr + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)
        else:
            b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_remaining = K - k * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_remaining)
            b_mask = (offs_k[:, None] < k_remaining) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c = acc.to(tl.float16)
        c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
        tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

    def run():
        import torch

        m, k = a.shape
        if trans_B:
            n, k_b = b.shape
            stride_bn, stride_bk = b.stride()
        else:
            k_b, n = b.shape
            stride_bk, stride_bn = b.stride()
        if k != k_b:
            raise ValueError(f"K mismatch: A {a.shape} vs B {b.shape}")
        c = torch.empty((m, n), device=a.device, dtype=torch.float16)
        grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
        _kernel[grid](
            a,
            b,
            c,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            stride_bn,
            stride_bk,
            c.stride(0),
            c.stride(1),
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=64,
            TRANS_B=trans_B,
            num_warps=4,
            num_stages=3,
        )
        return c

    return run


def try_flash_attn(q, k, v, *, causal: bool) -> Callable | None:
    try:
        from flash_attn import flash_attn_func
    except ImportError:
        return None

    def run():
        return flash_attn_func(q, k, v, causal=causal)

    return run


def try_flash_mla():
    try:
        from flash_mla import flash_mla_with_kvcache, get_mla_metadata
    except ImportError:
        return None
    return flash_mla_with_kvcache, get_mla_metadata
