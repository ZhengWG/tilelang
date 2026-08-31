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


def _import_first(candidates: tuple[tuple[str, str], ...]):
    """Try ``(module, attr)`` pairs and return the first callable."""
    import importlib

    last_err = None
    for module_name, attr in candidates:
        try:
            mod = importlib.import_module(module_name)
            obj = getattr(mod, attr)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
        return obj
    return None if last_err is None else None


def detect_sglang_backends() -> dict:
    """Probe the libraries SGLang dispatches on Hopper. No CUDA launch."""
    info = {}

    def _mark(name: str, loader):
        try:
            obj = loader()
            info[name] = {"available": obj is not None, "detail": None if obj is None else "ok"}
        except Exception as exc:  # noqa: BLE001
            info[name] = {"available": False, "detail": str(exc)}

    _mark("flash_attn", lambda: _try_import("flash_attn"))
    _mark("sgl_kernel_fa3", lambda: try_sgl_kernel_fa3_varlen())
    _mark("sgl_kernel_kvcache", lambda: try_sgl_kernel_kvcache())
    _mark("flash_mla", try_flash_mla)
    _mark("flashinfer_mla", try_flashinfer_mla)
    _mark("deep_gemm", try_deepgemm_fp8_nt)
    _mark("flashinfer_fp8_sm90", try_flashinfer_fp8_sm90)
    _mark("sglang_tilelang_fp8", try_sglang_tilelang_fp8)
    _mark("sglang", lambda: _try_import("sglang"))
    try:
        import flash_attn

        info["flash_attn"]["version"] = getattr(flash_attn, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        pass
    return info


def _try_import(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def try_flash_attn_func():
    try:
        from flash_attn import flash_attn_func
    except ImportError:
        return None
    return flash_attn_func


def try_flash_attn_varlen():
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError:
        return None
    return flash_attn_varlen_func


def try_flash_attn_kvcache():
    """Dao-AILab flash-attn decode API (contiguous or paged)."""
    for attr in ("flash_attn_with_kvcache",):
        fn = _import_first(
            (
                ("flash_attn", attr),
                ("flash_attn.flash_attn_interface", attr),
            )
        )
        if fn is not None:
            return fn
    return None


def try_sgl_kernel_fa3_varlen():
    """SGLang's actual FA3 prefill entry (sgl-kernel, ver=3)."""
    return _import_first(
        (
            ("sgl_kernel.flash_attn", "flash_attn_varlen_func"),
            ("sgl_kernel", "flash_attn_varlen_func"),
        )
    )


def try_sgl_kernel_kvcache():
    """SGLang's actual FA3 decode entry (sgl-kernel)."""
    return _import_first(
        (
            ("sgl_kernel.flash_attn", "flash_attn_with_kvcache"),
            ("sgl_kernel", "flash_attn_with_kvcache"),
        )
    )


def try_flashinfer_mla():
    try:
        from flashinfer.mla import BatchMLAPagedAttentionWrapper
    except ImportError:
        return None
    return BatchMLAPagedAttentionWrapper


def try_deepgemm_fp8_nt() -> Callable | None:
    """Return ``run(a, a_scale, b, b_scale, out)`` for DeepGEMM NT FP8.

    Tries the current ``fp8_gemm_nt`` API first, then the older
    ``gemm_fp8_fp8_bf16_nt`` name used by earlier SGLang wrappers.
    """
    try:
        import deep_gemm
    except ImportError:
        return None

    def run(a, a_scale, b, b_scale, out):
        lhs, rhs = (a, a_scale), (b, b_scale)
        if hasattr(deep_gemm, "fp8_gemm_nt"):
            deep_gemm.fp8_gemm_nt(lhs, rhs, out)
            return out
        if hasattr(deep_gemm, "gemm_fp8_fp8_bf16_nt"):
            deep_gemm.gemm_fp8_fp8_bf16_nt(lhs, rhs, out)
            return out
        raise RuntimeError("deep_gemm has neither fp8_gemm_nt nor gemm_fp8_fp8_bf16_nt")

    return run


def try_flashinfer_fp8_sm90() -> Callable | None:
    """SGLang ``flashinfer_deepgemm`` path (swapAB when M < 32)."""
    try:
        import flashinfer
    except ImportError:
        return None
    gemm = getattr(getattr(flashinfer, "gemm", None), "fp8_blockscale_gemm_sm90", None)
    if gemm is None:
        return None

    def run(a, a_scale, b, b_scale, out):
        # API variants differ by flashinfer version; try the common one.
        result = gemm(a, b, a_scale, b_scale, out_dtype=out.dtype)
        out.copy_(result)
        return out

    return run


def try_sglang_tilelang_fp8() -> Callable | None:
    """SGLang's already-tuned TileLang FP8 wrapper, if the package is installed."""
    return _import_first(
        (
            ("sglang.srt.layers.tilelang_gemm_wrapper.gemm", "fp8_blockwise_gemm"),
            ("sglang.srt.layers.tilelang_gemm_wrapper", "fp8_blockwise_gemm"),
            ("sglang.srt.layers.tilelang_gemm_wrapper.entry", "fp8_gemm"),
        )
    )


def make_fa3_prefill_callable(q, k, v, *, causal: bool) -> tuple[str, Callable] | None:
    """Prefer sgl-kernel varlen (what SGLang calls), else pip flash_attn."""
    import torch

    sgl_varlen = try_sgl_kernel_fa3_varlen()
    if sgl_varlen is not None:
        batch, seq_len, heads, dim = q.shape
        q_unpad = q.reshape(batch * seq_len, heads, dim)
        k_unpad = k.reshape(batch * seq_len, k.shape[2], dim)
        v_unpad = v.reshape(batch * seq_len, v.shape[2], dim)
        cu = torch.arange(0, batch + 1, device=q.device, dtype=torch.int32) * seq_len

        def run():
            out = sgl_varlen(
                q_unpad,
                k_unpad,
                v_unpad,
                cu,
                cu,
                max_seqlen_q=seq_len,
                max_seqlen_k=seq_len,
                causal=causal,
            )
            return out.view(batch, seq_len, heads, dim)

        return "sgl_kernel_fa3_varlen", run

    fa = try_flash_attn_func()
    if fa is not None:

        def run():
            return fa(q, k, v, causal=causal)

        return "flash_attn_func", run
    return None


def make_fa3_decode_callable(q, k_cache, v_cache, cache_seqlens) -> tuple[str, Callable] | None:
    """Prefer sgl-kernel kvcache, else pip flash_attn_with_kvcache."""
    for name, fn in (
        ("sgl_kernel_fa3_kvcache", try_sgl_kernel_kvcache()),
        ("flash_attn_with_kvcache", try_flash_attn_kvcache()),
    ):
        if fn is None:
            continue

        def run(func=fn):
            return func(q, k_cache, v_cache, cache_seqlens=cache_seqlens, causal=True)

        return name, run
    # Last resort: flash_attn_func on the single query vs full cache.
    fa = try_flash_attn_func()
    if fa is not None:

        def run():
            return fa(q, k_cache, v_cache, causal=False)

        return "flash_attn_func_decode", run
    return None


def make_flash_mla_callable(q, blocked_k, block_table, cache_seqlens, dv):
    pair = try_flash_mla()
    if pair is None:
        return None
    flash_mla_with_kvcache, get_mla_metadata = pair
    s_q = q.shape[1]
    h_q = q.shape[2]
    h_kv = blocked_k.shape[2]
    tile_scheduler_metadata, num_splits = get_mla_metadata(cache_seqlens, s_q * h_q // h_kv, h_kv)

    def run():
        return flash_mla_with_kvcache(
            q,
            blocked_k,
            block_table,
            cache_seqlens,
            dv,
            tile_scheduler_metadata,
            num_splits,
            causal=True,
        )

    return run


def make_flashinfer_mla_callable(q, blocked_k, block_table, cache_seqlens, block_size, dv):
    Wrapper = try_flashinfer_mla()
    if Wrapper is None:
        return None
    import math

    import torch

    b, s_q, h_q, d = q.shape
    q_nope, q_pe = q[..., :dv].contiguous(), q[..., dv:].contiguous()
    blocked_k_nope = blocked_k[..., :dv].contiguous()
    blocked_k_pe = blocked_k[..., dv:].contiguous()
    kv_indptr = [0]
    kv_indices = []
    for i in range(b):
        seq_len = int(cache_seqlens[i])
        num_blocks = (seq_len + block_size - 1) // block_size
        kv_indices.extend(block_table[i, :num_blocks].tolist())
        kv_indptr.append(kv_indptr[-1] + num_blocks)
    q_indptr = torch.arange(0, b + 1, device=q.device, dtype=torch.int32) * s_q
    kv_indptr_t = torch.tensor(kv_indptr, dtype=torch.int32, device=q.device)
    kv_indices_t = torch.tensor(kv_indices, dtype=torch.int32, device=q.device)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device=q.device)
    wrapper = Wrapper(workspace, backend="fa3")
    wrapper.plan(
        q_indptr,
        kv_indptr_t,
        kv_indices_t,
        cache_seqlens,
        h_q,
        dv,
        d - dv,
        block_size,
        True,
        1 / math.sqrt(d),
        q.dtype,
        blocked_k.dtype,
    )

    def run():
        output, _lse = wrapper.run(
            q_nope.view(-1, h_q, dv),
            q_pe.view(-1, h_q, d - dv),
            blocked_k_nope,
            blocked_k_pe,
            return_lse=True,
        )
        return output.view(b, s_q, h_q, dv)

    return run
