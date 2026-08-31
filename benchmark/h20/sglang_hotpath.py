"""SGLang H20 hot-path operator comparison.

Calls the same libraries SGLang dispatches on Hopper (FA3 via sgl-kernel /
flash-attn, FlashMLA, FlashInfer MLA, DeepGEMM FP8) and times in-repo
TileLang kernels on serving-shaped work. This is not an sglang server.

Matched contracts:

* FA3 MHA/GQA prefill — dense/equal-length GQA vs ``flash_attn_varlen_func``
* FA3 GQA decode — compact KV vs ``flash_attn_with_kvcache`` (SGLang is paged)
* MLA decode — paged ``page_size=64`` vs FlashMLA / FlashInfer
* FP8 blockwise GEMM — 1d2d vs DeepGEMM / flashinfer swapAB

Not in this harness: paged FA3, CUDA graphs, MoE grouped GEMM, GDN, DSA/NSA.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = Path(__file__).resolve().parent
for path in (HARNESS_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from baselines import (  # noqa: E402
    detect_sglang_backends,
    make_fa3_decode_callable,
    make_fa3_prefill_callable,
    make_flash_mla_callable,
    make_flashinfer_mla_callable,
    try_deepgemm_fp8_nt,
    try_flashinfer_fp8_sm90,
    try_sglang_tilelang_fp8,
)

# Serving-like shapes. Tags name the model they come from.
FA3_PREFILL_PRESETS = {
    "smoke": [
        {
            "tag": "llama8b-prefill-1k",
            "batch": 2,
            "heads": 32,
            "groups": 4,
            "seq_len": 1024,
            "dim": 128,
            "causal": True,
        },
    ],
    "full": [
        {
            "tag": "llama8b-prefill-1k",
            "batch": 2,
            "heads": 32,
            "groups": 4,
            "seq_len": 1024,
            "dim": 128,
            "causal": True,
        },
        {
            "tag": "llama8b-prefill-4k",
            "batch": 2,
            "heads": 32,
            "groups": 4,
            "seq_len": 4096,
            "dim": 128,
            "causal": True,
        },
        {
            "tag": "qwen7b-prefill-2k",
            "batch": 2,
            "heads": 28,
            "groups": 7,
            "seq_len": 2048,
            "dim": 128,
            "causal": True,
        },
        {
            "tag": "llama70b-tp8-prefill-2k",
            "batch": 2,
            "heads": 8,
            "groups": 8,
            "seq_len": 2048,
            "dim": 128,
            "causal": True,
        },
    ],
}

FA3_DECODE_PRESETS = {
    "smoke": [
        {
            "tag": "llama8b-decode-b16-2k",
            "batch": 16,
            "heads": 32,
            "groups": 4,
            "seq_k": 2048,
            "dim": 128,
        },
    ],
    "full": [
        {
            "tag": "llama8b-decode-b16-2k",
            "batch": 16,
            "heads": 32,
            "groups": 4,
            "seq_k": 2048,
            "dim": 128,
        },
        {
            "tag": "llama8b-decode-b64-4k",
            "batch": 64,
            "heads": 32,
            "groups": 4,
            "seq_k": 4096,
            "dim": 128,
        },
        {
            "tag": "llama70b-tp8-decode-b32-4k",
            "batch": 32,
            "heads": 8,
            "groups": 8,
            "seq_k": 4096,
            "dim": 128,
        },
    ],
}

MLA_PAGED_PRESETS = {
    "smoke": [
        {
            "tag": "dsv3-mla-b16-2k",
            "batch": 16,
            "heads": 128,
            "kv_ctx": 2048,
            "dim": 512,
            "pe_dim": 64,
            "page_size": 64,
        },
    ],
    "full": [
        {
            "tag": "dsv3-mla-b16-2k",
            "batch": 16,
            "heads": 128,
            "kv_ctx": 2048,
            "dim": 512,
            "pe_dim": 64,
            "page_size": 64,
        },
        {
            "tag": "dsv3-mla-b32-4k",
            "batch": 32,
            "heads": 128,
            "kv_ctx": 4096,
            "dim": 512,
            "pe_dim": 64,
            "page_size": 64,
        },
        {
            "tag": "dsv3-mla-b64-4k",
            "batch": 64,
            "heads": 128,
            "kv_ctx": 4096,
            "dim": 512,
            "pe_dim": 64,
            "page_size": 64,
        },
    ],
}

# DeepSeek-V3 / Llama-3.1-8B linear shapes. Decode M is the token batch.
FP8_GEMM_PRESETS = {
    "smoke": [
        {"tag": "decode-m1-4k-1k", "M": 1, "N": 4096, "K": 1024, "phase": "decode"},
        {"tag": "prefill-m1k-4k-4k", "M": 1024, "N": 4096, "K": 4096, "phase": "prefill"},
    ],
    "full": [
        {"tag": "decode-m1-4k-1k", "M": 1, "N": 4096, "K": 1024, "phase": "decode"},
        {"tag": "decode-m8-4k-4k", "M": 8, "N": 4096, "K": 4096, "phase": "decode"},
        {"tag": "decode-m16-7k-7k", "M": 16, "N": 7168, "K": 7168, "phase": "decode"},
        {"tag": "decode-m32-4k-14k", "M": 32, "N": 4096, "K": 14336, "phase": "decode"},
        {"tag": "decode-m64-14k-4k", "M": 64, "N": 14336, "K": 4096, "phase": "decode"},
        {"tag": "prefill-m1k-4k-4k", "M": 1024, "N": 4096, "K": 4096, "phase": "prefill"},
        {"tag": "prefill-m2k-7k-7k", "M": 2048, "N": 7168, "K": 7168, "phase": "prefill"},
        {"tag": "prefill-m4k-4k-14k", "M": 4096, "N": 4096, "K": 14336, "phase": "prefill"},
    ],
}

UNMATCHED = (
    "paged FA3 (TileLang GQA is compact KV)",
    "CUDA graphs / scheduler metadata",
    "MoE grouped GEMM (DeepGEMM / CUTLASS / Triton fused_moe)",
    "GDN (Triton / FlashInfer linear attention)",
    "DSA/NSA CUDA (flashmla_sparse / fa3; TileLang is ROCm default)",
)


def _bench(fn: Callable, *, warmup: float = 25, rep: float = 100) -> float:
    from tilelang.profiler import do_bench

    return float(do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))


def _ratio(baseline_ms, tilelang_ms):
    if baseline_ms is None or tilelang_ms is None or tilelang_ms == 0:
        return None
    return baseline_ms / tilelang_ms


def _tflops(flops, ms):
    if ms is None or ms == 0:
        return None
    return flops / (ms * 1e-3) * 1e-12


def _gbps(nbytes, ms):
    if ms is None or ms == 0:
        return None
    return nbytes / (ms * 1e-3) / 1e9


def _pad_to(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def per_token_cast_to_fp8(x):
    import torch

    assert x.dim() == 2 and x.size(1) % 128 == 0
    m, n = x.shape
    x_view = x.view(m, -1, 128)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    return (x_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, n), (
        x_amax / 448.0
    ).view(m, -1)


def per_block_cast_to_fp8(x):
    import torch

    m, n = x.shape
    x_padded = torch.zeros(_ceildiv(m, 128) * 128, _ceildiv(n, 128) * 128, dtype=x.dtype, device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, 128, x_padded.size(1) // 128, 128)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    x_scaled = (x_view * (448.0 / x_amax)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), (x_amax / 448.0).view(
        x_view.size(0), x_view.size(2)
    )


def ref_fp8_blockwise(a_fp8, b_fp8, a_scale, b_scale, out_dtype):
    """Dequant + matmul reference. Works for any M (including decode)."""
    m, k = a_fp8.shape
    n = b_fp8.shape[0]
    a = a_fp8.float() * a_scale.repeat_interleave(128, dim=1)[:, :k]
    b_scale_full = b_scale.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
    b = b_fp8.float() * b_scale_full
    return (a @ b.T).to(out_dtype)


def _gqa_ref(q, k, v, *, causal: bool, groups: int):
    import torch.nn.functional as F

    q_bhsd = q.transpose(1, 2)
    k_bhsd = k.transpose(1, 2)
    v_bhsd = v.transpose(1, 2)
    try:
        out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal, enable_gqa=True)
    except TypeError:
        k_rep = k_bhsd.repeat_interleave(groups, dim=1)
        v_rep = v_bhsd.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(q_bhsd, k_rep, v_rep, is_causal=causal)
    return out.transpose(1, 2).contiguous()


def run_fa3_prefill(torch, preset: str, out: Path) -> list[dict]:
    from tilelang.utils.tensor import torch_assert_close

    from kernels import compile_gqa, hopper_isa_markers

    rows = []
    for spec in FA3_PREFILL_PRESETS[preset]:
        tag = spec["tag"]
        B, H, G, S, D = spec["batch"], spec["heads"], spec["groups"], spec["seq_len"], spec["dim"]
        causal = spec["causal"]
        h_kv = H // G
        print(f"== FA3 prefill {tag} B={B} Hq={H} Hkv={h_kv} S={S} D={D}")
        t0 = time.time()
        kernel = compile_gqa(B, H, S, D, groups=G, is_causal=causal)
        compile_s = time.time() - t0
        source = kernel.get_kernel_source()
        isa = hopper_isa_markers(source)
        (out / f"sglang_fa3_prefill_{tag}.cu.txt").write_text(source)

        q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, S, h_kv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, S, h_kv, D, device="cuda", dtype=torch.float16)
        ref = _gqa_ref(q, k, v, causal=causal, groups=G)
        tl_out = kernel(q, k, v)
        torch.cuda.synchronize()
        torch_assert_close(tl_out, ref, atol=1e-2, rtol=1e-2)

        tl_ms = _bench(lambda: kernel(q, k, v))
        fa_name, fa_ms = None, None
        try:
            fa = make_fa3_prefill_callable(q, k, v, causal=causal)
            if fa is not None:
                fa_name, fa_fn = fa
                fa_fn()
                torch.cuda.synchronize()
                fa_ms = _bench(fa_fn)
        except Exception as exc:  # noqa: BLE001
            print(f"  FA3 prefill baseline skipped: {exc}")
            fa_name, fa_ms = None, None
        flops = 4.0 * B * H * S * S * D
        if causal:
            flops *= 0.5
        row = {
            "op": "fa3_prefill",
            "sglang_backend": "fa3",
            "contract": "equal_length_gqa_vs_fa3_varlen",
            "tag": tag,
            "shape": f"B{B} Hq{H} Hkv{h_kv} S{S} D{D}",
            "compile_s": compile_s,
            "tilelang_ms": tl_ms,
            "fa3_name": fa_name,
            "fa3_ms": fa_ms,
            "tilelang_tflops": _tflops(flops, tl_ms),
            "fa3_tflops": _tflops(flops, fa_ms),
            "vs_fa3": _ratio(fa_ms, tl_ms),
            "isa": isa,
            "correct": True,
        }
        print(
            f"  tl={_fmt(row['tilelang_tflops'])}  fa3={_fmt(row['fa3_tflops'])} TFLOP/s  "
            f"vs_fa3={_fmt(row['vs_fa3'])}  baseline={fa_name}  isa={isa}"
        )
        rows.append(row)
    return rows


def run_fa3_decode(torch, preset: str, out: Path) -> list[dict]:
    from tilelang.utils.tensor import torch_assert_close

    from kernels import compile_gqa_decode, hopper_isa_markers

    rows = []
    for spec in FA3_DECODE_PRESETS[preset]:
        tag = spec["tag"]
        B, H, G, Sk, D = spec["batch"], spec["heads"], spec["groups"], spec["seq_k"], spec["dim"]
        h_kv = H // G
        print(f"== FA3 decode {tag} B={B} Hq={H} Hkv={h_kv} Sk={Sk} (compact KV)")
        t0 = time.time()
        kernel = compile_gqa_decode(B, H, Sk, D, groups=G)
        compile_s = time.time() - t0
        source = kernel.get_kernel_source()
        isa = hopper_isa_markers(source)
        (out / f"sglang_fa3_decode_{tag}.cu.txt").write_text(source)

        q = torch.randn(B, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, Sk, h_kv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, Sk, h_kv, D, device="cuda", dtype=torch.float16)
        q_bshd = q.unsqueeze(1)
        ref = _gqa_ref(q_bshd, k, v, causal=False, groups=G).squeeze(1)
        tl_out = kernel(q, k, v)
        torch.cuda.synchronize()
        torch_assert_close(tl_out, ref, atol=1e-2, rtol=1e-2)

        tl_ms = _bench(lambda: kernel(q, k, v))
        cache_seqlens = torch.full((B,), Sk, device="cuda", dtype=torch.int32)
        fa_name, fa_ms = None, None
        try:
            fa = make_fa3_decode_callable(q_bshd, k, v, cache_seqlens)
            if fa is not None:
                fa_name, fa_fn = fa
                fa_fn()
                torch.cuda.synchronize()
                fa_ms = _bench(fa_fn)
        except Exception as exc:  # noqa: BLE001
            print(f"  FA3 decode baseline skipped: {exc}")
            fa_name, fa_ms = None, None
        flops = 4.0 * B * H * 1 * Sk * D
        nbytes = (B * Sk * h_kv * D * 2 + B * H * D * 2) * 2
        row = {
            "op": "fa3_decode",
            "sglang_backend": "fa3",
            "contract": "compact_kv_vs_fa3_kvcache_not_paged",
            "tag": tag,
            "shape": f"B{B} Hq{H} Hkv{h_kv} Sk{Sk} D{D}",
            "compile_s": compile_s,
            "tilelang_ms": tl_ms,
            "fa3_name": fa_name,
            "fa3_ms": fa_ms,
            "tilelang_tflops": _tflops(flops, tl_ms),
            "fa3_tflops": _tflops(flops, fa_ms),
            "tilelang_gbps": _gbps(nbytes, tl_ms),
            "fa3_gbps": _gbps(nbytes, fa_ms),
            "vs_fa3": _ratio(fa_ms, tl_ms),
            "isa": isa,
            "correct": True,
        }
        print(
            f"  tl={_fmt(row['tilelang_gbps'])}  fa3={_fmt(row['fa3_gbps'])} GB/s  "
            f"vs_fa3={_fmt(row['vs_fa3'])}  baseline={fa_name}  isa={isa}"
        )
        rows.append(row)
    return rows


def _build_paged_mla(torch, spec):
    b = spec["batch"]
    h_q = spec["heads"]
    kv_ctx = spec["kv_ctx"]
    dv = spec["dim"]
    dpe = spec["pe_dim"]
    page_size = spec["page_size"]
    h_kv = 1
    s_q = 1
    d = dv + dpe
    cache_seqlens = torch.full((b,), kv_ctx, device="cuda", dtype=torch.int32)
    max_seqlen = int(cache_seqlens.max())
    max_seqlen_pad = _pad_to(max_seqlen, 256)
    q = torch.randn(b, s_q, h_q, d, device="cuda", dtype=torch.float16)
    block_table = torch.arange(
        b * max_seqlen_pad // page_size, dtype=torch.int32, device="cuda"
    ).view(b, max_seqlen_pad // page_size)
    blocked_k = torch.randn(block_table.numel(), page_size, h_kv, d, device="cuda", dtype=torch.float16)
    return {
        "b": b,
        "s_q": s_q,
        "h_q": h_q,
        "h_kv": h_kv,
        "d": d,
        "dv": dv,
        "dpe": dpe,
        "page_size": page_size,
        "max_seqlen_pad": max_seqlen_pad,
        "q": q,
        "block_table": block_table,
        "blocked_k": blocked_k,
        "cache_seqlens": cache_seqlens,
    }


def run_mla_paged(torch, preset: str, out: Path) -> list[dict]:
    from tilelang.utils.tensor import torch_assert_close

    from kernels import hopper_isa_markers

    sys.path.insert(0, str(REPO_ROOT / "examples" / "deepseek_mla"))
    from example_mla_decode_paged import mla_decode_tilelang, run_torch_mla  # type: ignore

    rows = []
    for spec in MLA_PAGED_PRESETS[preset]:
        tag = spec["tag"]
        ctx = _build_paged_mla(torch, spec)
        b, h_q, h_kv = ctx["b"], ctx["h_q"], ctx["h_kv"]
        dv, dpe, d = ctx["dv"], ctx["dpe"], ctx["d"]
        page_size, max_seqlen_pad = ctx["page_size"], ctx["max_seqlen_pad"]
        print(f"== MLA paged {tag} B={b} H={h_q} kv={spec['kv_ctx']} page={page_size}")
        q_nope = ctx["q"][..., :dv].contiguous()
        q_pe = ctx["q"][..., dv:].contiguous()
        blocked_k_nope = ctx["blocked_k"][..., :dv].contiguous()
        blocked_k_pe = ctx["blocked_k"][..., dv:].contiguous()
        num_split = 1
        block_n = 64
        block_h = min(64, h_q // h_kv)
        softmax_scale = d**-0.5
        out_partial = torch.empty(b, h_q, num_split, dv, dtype=torch.float16, device="cuda")
        glse = torch.empty(b, h_q, num_split, dtype=torch.float16, device="cuda")

        t0 = time.time()
        kernel = mla_decode_tilelang(
            b, h_q, h_kv, max_seqlen_pad, dv, dpe, block_n, block_h, num_split, page_size, softmax_scale
        )
        compile_s = time.time() - t0
        source = kernel.get_kernel_source()
        isa = hopper_isa_markers(source)
        (out / f"sglang_mla_{tag}.cu.txt").write_text(source)

        def _tl():
            return kernel(
                q_nope.view(-1, h_q, dv),
                q_pe.view(-1, h_q, dpe),
                blocked_k_nope.view(-1, h_kv, dv),
                blocked_k_pe.view(-1, h_kv, dpe),
                ctx["block_table"],
                ctx["cache_seqlens"],
                glse,
                out_partial,
            ).view(b, 1, h_q, dv)

        tl_out = _tl()
        ref = run_torch_mla(
            ctx["q"],
            ctx["block_table"],
            ctx["blocked_k"],
            max_seqlen_pad,
            page_size,
            b,
            1,
            ctx["cache_seqlens"],
            h_q,
            h_kv,
            d,
            dv,
            True,
            torch.float16,
        )
        torch.cuda.synchronize()
        torch_assert_close(tl_out, ref, atol=1e-2, rtol=1e-2)
        tl_ms = _bench(_tl)

        flash_mla_ms = None
        try:
            flash_mla_fn = make_flash_mla_callable(
                ctx["q"], ctx["blocked_k"], ctx["block_table"], ctx["cache_seqlens"], dv
            )
            if flash_mla_fn is not None:
                flash_mla_fn()
                torch.cuda.synchronize()
                flash_mla_ms = _bench(flash_mla_fn)
        except Exception as exc:  # noqa: BLE001
            print(f"  FlashMLA skipped: {exc}")

        flashinfer_ms = None
        try:
            flashinfer_fn = make_flashinfer_mla_callable(
                ctx["q"], ctx["blocked_k"], ctx["block_table"], ctx["cache_seqlens"], page_size, dv
            )
            if flashinfer_fn is not None:
                flashinfer_fn()
                torch.cuda.synchronize()
                flashinfer_ms = _bench(flashinfer_fn)
        except Exception as exc:  # noqa: BLE001
            print(f"  FlashInfer MLA skipped: {exc}")

        flops = 2 * b * h_q * spec["kv_ctx"] * (d + dv)
        nbytes = (spec["kv_ctx"] * b * h_kv * d + b * h_q * d + b * h_q * dv) * 2
        row = {
            "op": "mla_paged",
            "sglang_backend": "flashmla|flashinfer|fa3",
            "contract": "paged_kv_page_size_64",
            "tag": tag,
            "shape": f"B{b} H{h_q} kv{spec['kv_ctx']} D{dv}+{dpe} page{page_size}",
            "compile_s": compile_s,
            "tilelang_ms": tl_ms,
            "flash_mla_ms": flash_mla_ms,
            "flashinfer_ms": flashinfer_ms,
            "tilelang_tflops": _tflops(flops, tl_ms),
            "flash_mla_tflops": _tflops(flops, flash_mla_ms),
            "flashinfer_tflops": _tflops(flops, flashinfer_ms),
            "tilelang_gbps": _gbps(nbytes, tl_ms),
            "vs_flash_mla": _ratio(flash_mla_ms, tl_ms),
            "vs_flashinfer": _ratio(flashinfer_ms, tl_ms),
            "isa": isa,
            "correct": True,
        }
        print(
            f"  tl={_fmt(row['tilelang_tflops'])}  flashmla={_fmt(row['flash_mla_tflops'])}  "
            f"flashinfer={_fmt(row['flashinfer_tflops'])} TFLOP/s  isa={isa}"
        )
        rows.append(row)
    return rows


def run_fp8_gemm(torch, preset: str, out: Path) -> list[dict]:
    from kernels import compile_fp8_blockwise, hopper_isa_markers

    rows = []
    deepgemm = try_deepgemm_fp8_nt()
    fi_fp8 = try_flashinfer_fp8_sm90()
    sgl_tl = try_sglang_tilelang_fp8()
    for spec in FP8_GEMM_PRESETS[preset]:
        tag, M, N, K = spec["tag"], spec["M"], spec["N"], spec["K"]
        phase = spec["phase"]
        block_M = 64
        M_pad = max(_pad_to(M, block_M), block_M)
        print(f"== FP8 GEMM {tag} {M}x{N}x{K} (TileLang compiled M={M_pad})")
        t0 = time.time()
        kernel = compile_fp8_blockwise(M_pad, N, K, block_M=block_M)
        compile_s = time.time() - t0
        source = kernel.get_kernel_source()
        isa = hopper_isa_markers(source)
        (out / f"sglang_fp8_{tag}.cu.txt").write_text(source)

        a_bf16 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        b_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        a_fp8, a_scale = per_token_cast_to_fp8(a_bf16)
        b_fp8, b_scale = per_block_cast_to_fp8(b_bf16)
        if M_pad != M:
            a_pad = torch.zeros(M_pad, K, device="cuda", dtype=a_fp8.dtype)
            a_scale_pad = torch.ones(M_pad, K // 128, device="cuda", dtype=torch.float32)
            a_pad[:M] = a_fp8
            a_scale_pad[:M] = a_scale
        else:
            a_pad, a_scale_pad = a_fp8, a_scale

        tl_full = kernel(a_pad, b_fp8, a_scale_pad, b_scale)
        tl_out = tl_full[:M]
        ref = ref_fp8_blockwise(a_fp8, b_fp8, a_scale, b_scale, torch.bfloat16)
        torch.cuda.synchronize()
        diff = _cosine_diff(tl_out, ref)
        if diff >= 1e-2:
            raise AssertionError(f"FP8 GEMM {tag} cosine diff {diff} >= 1e-2")

        def _tl():
            return kernel(a_pad, b_fp8, a_scale_pad, b_scale)

        tl_ms = _bench(_tl)
        dg_ms = None
        if deepgemm is not None:
            c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

            def _dg():
                return deepgemm(a_fp8, a_scale, b_fp8, b_scale, c)

            try:
                _dg()
                torch.cuda.synchronize()
                dg_ms = _bench(_dg)
            except Exception as exc:  # noqa: BLE001
                print(f"  DeepGEMM skipped: {exc}")
        fi_ms = None
        if fi_fp8 is not None and M < 32:
            c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

            def _fi():
                return fi_fp8(a_fp8, a_scale, b_fp8, b_scale, c)

            try:
                _fi()
                torch.cuda.synchronize()
                fi_ms = _bench(_fi)
            except Exception as exc:  # noqa: BLE001
                print(f"  flashinfer FP8 skipped: {exc}")
        sgl_ms = None
        if sgl_tl is not None:
            try:
                sgl_tl(a_fp8, b_fp8, a_scale, b_scale)
                torch.cuda.synchronize()
                sgl_ms = _bench(lambda: sgl_tl(a_fp8, b_fp8, a_scale, b_scale))
            except Exception as exc:  # noqa: BLE001
                print(f"  SGLang TileLang wrapper skipped: {exc}")

        flops = 2.0 * M * N * K
        row = {
            "op": "fp8_gemm",
            "sglang_backend": "deep_gemm|flashinfer_deepgemm",
            "contract": "blockwise_fp8_1d2d",
            "tag": tag,
            "phase": phase,
            "shape": f"{M}x{N}x{K}",
            "M": M,
            "N": N,
            "K": K,
            "tilelang_M_pad": M_pad,
            "compile_s": compile_s,
            "tilelang_ms": tl_ms,
            "deepgemm_ms": dg_ms,
            "flashinfer_fp8_ms": fi_ms,
            "sglang_tilelang_ms": sgl_ms,
            "tilelang_tflops": _tflops(flops, tl_ms),
            "deepgemm_tflops": _tflops(flops, dg_ms),
            "vs_deepgemm": _ratio(dg_ms, tl_ms),
            "vs_flashinfer_fp8": _ratio(fi_ms, tl_ms),
            "vs_sglang_tilelang": _ratio(sgl_ms, tl_ms),
            "cosine_diff": diff,
            "isa": isa,
            "correct": True,
        }
        print(
            f"  tl={_fmt(row['tilelang_tflops'])}  deepgemm={_fmt(row['deepgemm_tflops'])} TFLOP/s  "
            f"vs_dg={_fmt(row['vs_deepgemm'])}  padM={M_pad}  isa={isa}"
        )
        rows.append(row)
    return rows


def _cosine_diff(x, y):
    x64, y64 = x.double(), y.double()
    denom = (x64 * x64 + y64 * y64).sum()
    if float(denom) == 0:
        return 0.0
    sim = 2 * (x64 * y64).sum() / denom
    return float(1 - sim)


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "—" if value is None else str(value)


def run_sglang_hotpath(torch, *, preset: str, out: Path, ops: tuple[str, ...]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    backends = detect_sglang_backends()
    (out / "sglang_backends.json").write_text(json.dumps(backends, indent=2) + "\n")
    print("SGLang-dispatch libraries:")
    for name, meta in backends.items():
        flag = "yes" if meta.get("available") else "no"
        extra = meta.get("version") or meta.get("detail") or ""
        print(f"  {name:24s} {flag}  {extra}")

    runners = {
        "fa3-prefill": lambda: run_fa3_prefill(torch, preset, out),
        "fa3-decode": lambda: run_fa3_decode(torch, preset, out),
        "mla": lambda: run_mla_paged(torch, preset, out),
        "fp8": lambda: run_fp8_gemm(torch, preset, out),
    }
    results = []
    errors = []
    for name in ops:
        if name not in runners:
            raise ValueError(f"unknown op {name}; choose from {sorted(runners)}")
        try:
            results.extend(runners[name]())
        except Exception as exc:  # noqa: BLE001
            print(f"{name} failed: {exc}", file=sys.stderr)
            errors.append({"op": name, "error": str(exc)})
    payload = {
        "preset": preset,
        "ops": list(ops),
        "backends": backends,
        "unmatched": list(UNMATCHED),
        "results": results,
        "errors": errors,
    }
    (out / "sglang_hotpath.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    _write_sglang_markdown(out, payload)
    return payload


def _write_sglang_markdown(out: Path, payload: dict) -> None:
    lines = [
        "# SGLang hot-path comparison",
        "",
        "Ratios are `baseline_ms / tilelang_ms` (>1 means TileLang is faster).",
        "This suite calls the libraries SGLang dispatches on H20, not an sglang server.",
        "",
        "## Installed backends",
        "",
        "| library | available | detail |",
        "| --- | --- | --- |",
    ]
    for name, meta in payload.get("backends", {}).items():
        lines.append(
            f"| {name} | {meta.get('available')} | {meta.get('version') or meta.get('detail') or ''} |"
        )
    lines += [
        "",
        "## Still not matched",
        "",
        *[f"- {item}" for item in payload.get("unmatched", [])],
        "",
    ]
    groups = {}
    for row in payload.get("results", []):
        groups.setdefault(row.get("op", "other"), []).append(row)
    keys_by_op = {
        "fa3_prefill": (
            "tag",
            "shape",
            "tilelang_tflops",
            "fa3_tflops",
            "vs_fa3",
            "fa3_name",
        ),
        "fa3_decode": (
            "tag",
            "shape",
            "tilelang_gbps",
            "fa3_gbps",
            "vs_fa3",
            "fa3_name",
        ),
        "mla_paged": (
            "tag",
            "shape",
            "tilelang_tflops",
            "flash_mla_tflops",
            "flashinfer_tflops",
            "vs_flash_mla",
            "vs_flashinfer",
        ),
        "fp8_gemm": (
            "tag",
            "shape",
            "tilelang_tflops",
            "deepgemm_tflops",
            "vs_deepgemm",
            "vs_flashinfer_fp8",
            "tilelang_M_pad",
        ),
    }
    for op, rows in groups.items():
        keys = keys_by_op.get(op, ("tag", "shape", "tilelang_ms"))
        lines += [f"## {op}", "", "| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
        for row in rows:
            lines.append("| " + " | ".join(_fmt(row.get(k)) for k in keys) + " |")
        lines.append("")
    if payload.get("errors"):
        lines += ["## Errors", ""]
        for err in payload["errors"]:
            lines.append(f"- `{err['op']}`: {err['error']}")
        lines.append("")
    (out / "sglang_hotpath.md").write_text("\n".join(lines) + "\n")


def dry_run(preset: str = "smoke") -> dict:
    """Print shapes and importable backends. Safe without a GPU."""
    backends = detect_sglang_backends()
    summary = {
        "preset": preset,
        "backends": backends,
        "fa3_prefill": FA3_PREFILL_PRESETS[preset],
        "fa3_decode": FA3_DECODE_PRESETS[preset],
        "mla_paged": MLA_PAGED_PRESETS[preset],
        "fp8_gemm": FP8_GEMM_PRESETS[preset],
        "unmatched": list(UNMATCHED),
    }
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preset", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args.preset)
    else:
        raise SystemExit("Use: python benchmark/h20/run_h20_eval.py sglang --preset smoke")
