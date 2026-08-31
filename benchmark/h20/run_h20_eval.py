#!/usr/bin/env python3
"""H20 / Hopper evaluation harness for TileLang.

See docs/developer_guide/architecture_h20_eval.md for the full plan.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = Path(__file__).resolve().parent
for path in (HARNESS_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Datasheet peaks for H20 (export-limited). Probe also measures cuBLAS peak.
H20_DATASHEET = {
    "sm_count": 78,
    "memory_gb": 96,
    "bandwidth_tbs": 4.0,
    "l2_mb": 60,
    "fp16_tflops": 148.0,
    "fp8_tflops": 296.0,
    "tdp_w": 400,
}

CORRECTNESS_SUITES = {
    "hopper": [
        "testing/python/language/test_tilelang_language_tma_copy.py",
        "testing/python/language/test_tilelang_language_tma_1d.py",
        "testing/python/language/test_tilelang_language_tma_store.py",
        "testing/python/language/test_tilelang_language_tma_gather_scatter.py",
        "testing/python/language/test_tilelang_language_wgmma_gemm.py",
        "testing/python/language/test_tilelang_language_cluster.py",
        "testing/python/language/test_tilelang_language_pipeline.py",
        "testing/python/cuda/test_tma_multicast_demo.py",
        "testing/python/cuda/test_tma_dsmem.py",
        "testing/python/kernel/test_tilelang_kernel_gemm.py",
        "testing/python/kernel/test_tilelang_kernel_gemm_batched.py",
        "testing/python/kernel/test_tilelang_kernel_gemm_with_stride.py",
        "testing/python/runtime/test_tilelang_runtime_tma_validation.py",
        "testing/python/target/test_tilelang_alloc_barrier_target_guard.py",
        "testing/python/quantize/test_tilelang_quantize_fp8.py",
        "testing/python/tilelibrary/test_tilelang_tilelibrary_gemm_sp.py",
    ],
    "examples": [
        "examples/gemm/test_example_gemm.py",
        "examples/flash_attention/regression_example_flash_attention.py",
        "examples/deepseek_mla/test_example_mla_decode.py",
        "examples/deepseek_v32/test_tilelang_example_deepseek_v32.py",
        "examples/deepseek_nsa/test_example_tilelang_nsa.py",
        "examples/dequantize_gemm/test_example_dequantize_gemm.py",
        "examples/deepseek_deepgemm/test_example_deepgemm_fp8_2xAcc.py",
        "examples/convolution/test_example_convolution.py",
        "examples/blocksparse_gemm/test_example_blocksparse_gemm.py",
    ],
}

GEMM_PRESETS = {
    "smoke": [
        {"tag": "micro", "M": 256, "N": 256, "K": 256, "trans_B": False},
        {"tag": "mid", "M": 1024, "N": 1024, "K": 1024, "trans_B": False},
        {"tag": "mid-nt", "M": 1024, "N": 1024, "K": 1024, "trans_B": True},
    ],
    "ncu": [
        {"tag": "mid-nt", "M": 1024, "N": 1024, "K": 1024, "trans_B": True},
    ],
    "full": [
        {"tag": "micro", "M": 256, "N": 256, "K": 256, "trans_B": False},
        {"tag": "mid", "M": 1024, "N": 1024, "K": 1024, "trans_B": False},
        {"tag": "mid-nt", "M": 1024, "N": 1024, "K": 1024, "trans_B": True},
        {"tag": "large", "M": 4096, "N": 4096, "K": 4096, "trans_B": False},
        {"tag": "large-nt", "M": 4096, "N": 4096, "K": 4096, "trans_B": True},
        {"tag": "llm-o", "M": 4096, "N": 4096, "K": 4096, "trans_B": True},
        {"tag": "skinny-m", "M": 64, "N": 4096, "K": 4096, "trans_B": True},
        {"tag": "k256", "M": 8192, "N": 8192, "K": 256, "trans_B": True},
        {"tag": "k1024", "M": 8192, "N": 8192, "K": 1024, "trans_B": True},
        {"tag": "square8k", "M": 8192, "N": 8192, "K": 8192, "trans_B": True},
    ],
}

ATTN_PRESETS = {
    "smoke": [
        {"tag": "prefill-1k", "batch": 2, "heads": 16, "seq_len": 1024, "dim": 128, "causal": True},
    ],
    "full": [
        {"tag": "prefill-1k", "batch": 2, "heads": 16, "seq_len": 1024, "dim": 128, "causal": True},
        {"tag": "prefill-2k", "batch": 4, "heads": 32, "seq_len": 2048, "dim": 128, "causal": True},
        {"tag": "prefill-2k-nc", "batch": 4, "heads": 32, "seq_len": 2048, "dim": 128, "causal": False},
        {"tag": "prefill-4k", "batch": 2, "heads": 32, "seq_len": 4096, "dim": 128, "causal": True},
    ],
}

MLA_PRESETS = {
    "smoke": [
        {"tag": "mla-b16-2k", "batch": 16, "heads": 128, "kv_ctx": 2048, "dim": 512, "pe_dim": 64},
    ],
    "full": [
        {"tag": "mla-b16-1k", "batch": 16, "heads": 128, "kv_ctx": 1024, "dim": 512, "pe_dim": 64},
        {"tag": "mla-b16-2k", "batch": 16, "heads": 128, "kv_ctx": 2048, "dim": 512, "pe_dim": 64},
        {"tag": "mla-b32-4k", "batch": 32, "heads": 128, "kv_ctx": 4096, "dim": 512, "pe_dim": 64},
        {"tag": "mla-b64-8k", "batch": 64, "heads": 128, "kv_ctx": 8192, "dim": 512, "pe_dim": 64},
    ],
}


def _ensure_out(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _try_import_torch():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this harness must run on a GPU.")
    return torch


def probe_device(torch) -> dict:
    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    info = {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "is_hopper": cap[0] == 9,
        "is_h20_name": "H20" in torch.cuda.get_device_name(0).upper(),
        "sm_count": int(props.multi_processor_count),
        "total_memory_gb": round(props.total_memory / (1024**3), 2),
        "l2_cache_mb": round(getattr(props, "L2_cache_size", 0) / (1024**2), 2),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "datasheet_h20": H20_DATASHEET,
    }
    try:
        import tilelang

        info["tilelang_version"] = getattr(tilelang, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        info["tilelang_version"] = f"unavailable: {exc}"
    return info


def _bench(fn: Callable, *, warmup: float = 25, rep: float = 100) -> float:
    from tilelang.profiler import do_bench

    return float(do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))


def measure_cublas_peak(torch, *, n: int = 8192) -> dict:
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    torch.matmul(a, b)
    torch.cuda.synchronize()
    ms = _bench(lambda: torch.matmul(a, b), warmup=50, rep=150)
    tflops = 2.0 * n * n * n / (ms * 1e-3) * 1e-12
    return {"shape": [n, n, n], "latency_ms": ms, "tflops": tflops}


def cmd_probe(args: argparse.Namespace) -> int:
    torch = _try_import_torch()
    out = _ensure_out(args.out)
    info = probe_device(torch)
    print(json.dumps(info, indent=2))
    if not info["is_hopper"]:
        print(
            f"WARNING: compute capability {info['compute_capability']} is not SM90. "
            "Hopper TMA/WGMMA will not be selected.",
            file=sys.stderr,
        )
    if info["is_hopper"] and info["sm_count"] != H20_DATASHEET["sm_count"]:
        print(
            f"NOTE: SM count is {info['sm_count']}, H20 datasheet is "
            f"{H20_DATASHEET['sm_count']}. Record the SKU in the report.",
            file=sys.stderr,
        )
    try:
        info["cublas_fp16_8192"] = measure_cublas_peak(torch)
        print("cuBLAS fp16 8192^3:", json.dumps(info["cublas_fp16_8192"], indent=2))
    except Exception as exc:  # noqa: BLE001
        info["cublas_fp16_8192"] = {"error": str(exc)}
        print(f"cuBLAS peak probe failed: {exc}", file=sys.stderr)
    _write_json(out / "probe.json", info)
    return 0 if info["is_hopper"] else 2


def cmd_correctness(args: argparse.Namespace) -> int:
    out = _ensure_out(args.out)
    suite = args.suite
    paths = CORRECTNESS_SUITES[suite]
    existing = [p for p in paths if (REPO_ROOT / p).exists()]
    missing = [p for p in paths if p not in existing]
    env = os.environ.copy()
    env.setdefault("TILELANG_DEFAULT_TARGET", json.dumps({"kind": "cuda", "arch": "sm_90"}))
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", *existing]
    print("Running:", " ".join(cmd))
    started = time.time()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    payload = {
        "suite": suite,
        "returncode": proc.returncode,
        "seconds": time.time() - started,
        "ran": existing,
        "missing": missing,
    }
    _write_json(out / f"correctness_{suite}.json", payload)
    if missing:
        print("Missing test files (skipped):", *missing, sep="\n  ")
    return proc.returncode


def _gemm_flops(M: int, N: int, K: int) -> float:
    return 2.0 * M * N * K


def cmd_gemm(args: argparse.Namespace) -> int:
    torch = _try_import_torch()
    from tilelang.utils.tensor import torch_assert_close

    from kernels import compile_gemm, hopper_isa_markers

    out = _ensure_out(args.out)
    shapes = GEMM_PRESETS[args.preset]
    rows = []
    for spec in shapes:
        M, N, K = spec["M"], spec["N"], spec["K"]
        trans_B = spec["trans_B"]
        tag = spec["tag"]
        print(f"== GEMM {tag} {M}x{N}x{K} trans_B={trans_B}")
        compile_t0 = time.time()
        kernel = compile_gemm(M, N, K, trans_B=trans_B)
        compile_s = time.time() - compile_t0
        source = kernel.get_kernel_source()
        isa = hopper_isa_markers(source)
        (out / f"gemm_{tag}.cu.txt").write_text(source)

        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b_shape = (N, K) if trans_B else (K, N)
        b = torch.randn(*b_shape, device="cuda", dtype=torch.float16)
        c_ref = a @ b.T if trans_B else a @ b
        c = kernel(a, b)
        torch.cuda.synchronize()
        torch_assert_close(c, c_ref, atol=1e-2, rtol=1e-2)

        def _tl():
            return kernel(a, b)

        def _cublas():
            return a @ b.T if trans_B else a @ b

        tl_ms = _bench(_tl)
        cublas_ms = _bench(_cublas)
        from baselines import try_triton_matmul

        triton_fn = try_triton_matmul(a, b, trans_B=trans_B)
        triton_ms = None
        if triton_fn is not None:
            triton_fn()
            torch.cuda.synchronize()
            triton_ms = _bench(triton_fn)
        flops = _gemm_flops(M, N, K)
        row = {
            "op": "gemm",
            "tag": tag,
            "shape": f"{M}x{N}x{K}{' NT' if trans_B else ' NN'}",
            "M": M,
            "N": N,
            "K": K,
            "trans_B": trans_B,
            "compile_s": compile_s,
            "tilelang_ms": tl_ms,
            "cublas_ms": cublas_ms,
            "triton_ms": triton_ms,
            "tilelang_tflops": flops / (tl_ms * 1e-3) * 1e-12,
            "cublas_tflops": flops / (cublas_ms * 1e-3) * 1e-12,
            "triton_tflops": None if triton_ms is None else flops / (triton_ms * 1e-3) * 1e-12,
            "vs_cublas": cublas_ms / tl_ms,
            "vs_triton": None if triton_ms is None else triton_ms / tl_ms,
            "isa": isa,
            "correct": True,
        }
        print(
            f"  tl={row['tilelang_tflops']:.1f}  "
            f"cublas={row['cublas_tflops']:.1f}  "
            f"triton={_fmt(row['triton_tflops'])} TFLOP/s  "
            f"vs_cublas={row['vs_cublas']:.3f}  isa={isa}"
        )
        rows.append(row)

    payload = {"preset": args.preset, "results": rows}
    _write_json(out / "gemm.json", payload)
    _append_report(
        out,
        "# GEMM (TileLang vs cuBLAS vs Triton)\n",
        rows,
        keys=("tag", "shape", "tilelang_tflops", "cublas_tflops", "triton_tflops", "vs_cublas", "vs_triton"),
    )
    return 0


def cmd_attention(args: argparse.Namespace) -> int:
    torch = _try_import_torch()
    import torch.nn.functional as F
    from tilelang.utils.tensor import torch_assert_close

    from kernels import compile_flashattn, hopper_isa_markers

    out = _ensure_out(args.out)
    rows = []
    for spec in ATTN_PRESETS[args.preset]:
        tag = spec["tag"]
        B, H, S, D = spec["batch"], spec["heads"], spec["seq_len"], spec["dim"]
        causal = spec["causal"]
        print(f"== Attention {tag} B={B} H={H} S={S} D={D} causal={causal}")
        compile_t0 = time.time()
        kernel = compile_flashattn(B, H, S, D, is_causal=causal)
        compile_s = time.time() - compile_t0
        source = kernel.get_kernel_source()
        isa = hopper_isa_markers(source)
        (out / f"attn_{tag}.cu.txt").write_text(source)

        q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
        # SDPA wants BHSD
        q_bhsd, k_bhsd, v_bhsd = (t.transpose(1, 2) for t in (q, k, v))
        ref = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal)
        ref = ref.transpose(1, 2).contiguous()
        out_tl = kernel(q, k, v)
        torch.cuda.synchronize()
        torch_assert_close(out_tl, ref, atol=1e-2, rtol=1e-2)

        def _tl():
            return kernel(q, k, v)

        def _sdpa():
            return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal)

        tl_ms = _bench(_tl)
        sdpa_ms = _bench(_sdpa)
        fa_ms = None
        try:
            from flash_attn import flash_attn_func

            def _fa():
                return flash_attn_func(q, k, v, causal=causal)

            _fa()
            torch.cuda.synchronize()
            fa_ms = _bench(_fa)
        except Exception:  # noqa: BLE001
            fa_ms = None

        flops = 4.0 * B * H * S * S * D
        if causal:
            flops *= 0.5
        row = {
            "tag": tag,
            "batch": B,
            "heads": H,
            "seq_len": S,
            "dim": D,
            "causal": causal,
            "compile_s": compile_s,
            "tilelang_ms": tl_ms,
            "sdpa_ms": sdpa_ms,
            "flash_attn_ms": fa_ms,
            "tilelang_tflops": flops / (tl_ms * 1e-3) * 1e-12,
            "sdpa_tflops": flops / (sdpa_ms * 1e-3) * 1e-12,
            "vs_sdpa": sdpa_ms / tl_ms,
            "isa": isa,
            "correct": True,
        }
        if fa_ms is not None:
            row["flash_attn_tflops"] = flops / (fa_ms * 1e-3) * 1e-12
            row["vs_flash_attn"] = fa_ms / tl_ms
        row["op"] = "attention"
        row["shape"] = f"B{B} H{H} S{S} D{D} causal={int(causal)}"
        print(
            f"  tl={row['tilelang_tflops']:.1f}  "
            f"sdpa={row['sdpa_tflops']:.1f}  "
            f"fa={_fmt(row.get('flash_attn_tflops'))} TFLOP/s  "
            f"vs_sdpa={row['vs_sdpa']:.3f}  isa={isa}"
        )
        rows.append(row)

    payload = {"preset": args.preset, "results": rows}
    _write_json(out / "attention.json", payload)
    _append_report(
        out,
        "# Attention (TileLang vs SDPA vs FlashAttention)\n",
        rows,
        keys=("tag", "shape", "tilelang_tflops", "sdpa_tflops", "flash_attn_tflops", "vs_sdpa", "vs_flash_attn"),
    )
    return 0


def cmd_mla(args: argparse.Namespace) -> int:
    """TileLang MLA decode vs the in-repo torch reference (and FlashMLA if installed)."""
    torch = _try_import_torch()
    sys.path.insert(0, str(REPO_ROOT / "examples" / "deepseek_mla"))
    from example_mla_decode import flashattn, ref_program  # type: ignore

    from kernels import hopper_isa_markers

    out = _ensure_out(args.out)
    rows = []
    for spec in MLA_PRESETS[args.preset]:
        tag = spec["tag"]
        batch, heads, kv_ctx = spec["batch"], spec["heads"], spec["kv_ctx"]
        dim, pe_dim = spec["dim"], spec["pe_dim"]
        kv_heads = 1
        block_n = 64
        block_h = min(64, heads // kv_heads)
        num_split = 1
        softmax_scale = (dim + pe_dim) ** -0.5
        print(f"== MLA {tag} B={batch} H={heads} kv={kv_ctx}")
        compile_t0 = time.time()
        kernel = flashattn(batch, heads, kv_heads, kv_ctx, dim, pe_dim, block_n, block_h, num_split, softmax_scale)
        compile_s = time.time() - compile_t0
        source = kernel.get_kernel_source()
        isa = hopper_isa_markers(source)
        (out / f"mla_{tag}.cu.txt").write_text(source)

        profiler = kernel.get_profiler()
        profiler.assert_allclose(ref_program, rtol=1e-2, atol=1e-2)
        tl_ms = float(profiler.do_bench(warmup=25, rep=100))
        ref_ms = float(profiler.do_bench(ref_program, warmup=25, rep=100))
        flops = 2 * batch * heads * kv_ctx * (dim + pe_dim) + 2 * batch * heads * kv_ctx * dim
        row = {
            "op": "mla",
            "tag": tag,
            "shape": f"B{batch} H{heads} kv{kv_ctx} D{dim}+{pe_dim}",
            "compile_s": compile_s,
            "tilelang_ms": tl_ms,
            "torch_ref_ms": ref_ms,
            "flash_mla_ms": None,
            "tilelang_tflops": flops / (tl_ms * 1e-3) * 1e-12,
            "torch_ref_tflops": flops / (ref_ms * 1e-3) * 1e-12,
            "vs_torch_ref": ref_ms / tl_ms,
            "isa": isa,
            "correct": True,
        }
        print(
            f"  tl={row['tilelang_tflops']:.1f}  "
            f"torch={row['torch_ref_tflops']:.1f} TFLOP/s  "
            f"vs_torch={row['vs_torch_ref']:.3f}  isa={isa}"
        )
        rows.append(row)

    payload = {"preset": args.preset, "results": rows}
    _write_json(out / "mla.json", payload)
    _append_report(
        out,
        "# MLA decode (TileLang vs torch reference)\n",
        rows,
        keys=("tag", "shape", "tilelang_tflops", "torch_ref_tflops", "vs_torch_ref"),
    )
    return 0


def _append_report(out: Path, heading: str, rows: list[dict], keys: tuple[str, ...]) -> None:
    report = out / "report.md"
    lines = [heading, "", "| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(k)) for k in keys) + " |")
    lines.append("")
    with report.open("a") as f:
        f.write("\n".join(lines) + "\n")


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "—" if value is None else str(value)


def cmd_sglang(args: argparse.Namespace) -> int:
    """TileLang vs the libraries SGLang actually dispatches on H20."""
    torch = _try_import_torch()
    from sglang_hotpath import run_sglang_hotpath

    out = _ensure_out(args.out)
    ops = tuple(args.ops.split(",")) if getattr(args, "ops", None) else (
        "fa3-prefill",
        "fa3-decode",
        "mla",
        "fp8",
    )
    payload = run_sglang_hotpath(torch, preset=args.preset, out=out, ops=ops)
    _append_report(
        out,
        "# SGLang hot-path (FA3 / FlashMLA / FlashInfer / DeepGEMM)\n",
        payload.get("results", []),
        keys=("op", "tag", "shape", "tilelang_ms", "vs_fa3", "vs_flash_mla", "vs_deepgemm"),
    )
    return 1 if payload.get("errors") else 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Run the operator-vs-SOTA comparison suite and write a single report."""
    out = _ensure_out(args.out)
    (out / "report.md").write_text(
        "# H20 TileLang vs SOTA operator comparison\n\n"
        "Ratio columns are `baseline_ms / tilelang_ms` (>1 means TileLang is faster).\n\n"
    )
    rc = 0
    steps = [cmd_probe, cmd_gemm, cmd_attention, cmd_mla]
    if not getattr(args, "no_sglang", False):
        steps.append(cmd_sglang)
    for fn in steps:
        try:
            step_rc = fn(args)
        except Exception as exc:  # noqa: BLE001
            print(f"{fn.__name__} failed: {exc}", file=sys.stderr)
            step_rc = 1
        if step_rc:
            rc = rc or step_rc
    _write_comparison_summary(out)
    return rc


def cmd_all(args: argparse.Namespace) -> int:
    out = _ensure_out(args.out)
    (out / "report.md").write_text("# H20 / Hopper TileLang Evaluation\n\n")
    args.suite = "hopper"
    rc = 0
    steps = [cmd_probe, cmd_correctness, cmd_gemm, cmd_attention, cmd_mla]
    if not getattr(args, "no_sglang", False):
        steps.append(cmd_sglang)
    for fn in steps:
        try:
            step_rc = fn(args)
        except Exception as exc:  # noqa: BLE001
            print(f"{fn.__name__} failed: {exc}", file=sys.stderr)
            step_rc = 1
        if step_rc:
            rc = rc or step_rc
    _write_comparison_summary(out)
    return rc


def _write_comparison_summary(out: Path) -> None:
    """Collapse per-op JSON files into one ranking table."""
    tables = []
    for name, keys in (
        ("gemm.json", ("tag", "shape", "tilelang_tflops", "cublas_tflops", "triton_tflops", "vs_cublas", "vs_triton")),
        ("attention.json", ("tag", "shape", "tilelang_tflops", "sdpa_tflops", "flash_attn_tflops", "vs_sdpa", "vs_flash_attn")),
        ("mla.json", ("tag", "shape", "tilelang_tflops", "torch_ref_tflops", "vs_torch_ref")),
        (
            "sglang_hotpath.json",
            ("op", "tag", "shape", "tilelang_ms", "vs_fa3", "vs_flash_mla", "vs_flashinfer", "vs_deepgemm"),
        ),
    ):
        path = out / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        tables.append((name, keys, payload.get("results", [])))
    if not tables:
        return
    lines = [
        "# Summary",
        "",
        "Two suites live in this report:",
        "",
        "- `gemm.json` / `attention.json` / `mla.json` — research kernels vs cuBLAS / Triton / SDPA.",
        "- `sglang_hotpath.json` — TileLang vs the libraries SGLang dispatches on H20",
        "  (FA3, FlashMLA, FlashInfer MLA, DeepGEMM). See",
        "  `docs/developer_guide/h20_operator_comparison.md` section 1.1.",
        "",
    ]
    for name, keys, rows in tables:
        lines.append(f"## {name}\n")
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("| " + " | ".join("---" for _ in keys) + " |")
        for row in rows:
            lines.append("| " + " | ".join(_fmt(row.get(k)) for k in keys) + " |")
        lines.append("")
    (out / "comparison.md").write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default="results/h20", help="Directory for JSON / source dumps")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", parents=[common], help="Device / version / cuBLAS peak")
    p_probe.set_defaults(func=cmd_probe)

    p_corr = sub.add_parser("correctness", parents=[common], help="Run curated pytest suites")
    p_corr.add_argument("--suite", choices=sorted(CORRECTNESS_SUITES), default="hopper")
    p_corr.set_defaults(func=cmd_correctness)

    p_gemm = sub.add_parser("gemm", parents=[common], help="TileLang GEMM vs cuBLAS")
    p_gemm.add_argument("--preset", choices=sorted(GEMM_PRESETS), default="smoke")
    p_gemm.set_defaults(func=cmd_gemm)

    p_attn = sub.add_parser("attention", parents=[common], help="TileLang FA vs SDPA / FlashAttention")
    p_attn.add_argument("--preset", choices=sorted(ATTN_PRESETS), default="smoke")
    p_attn.set_defaults(func=cmd_attention)

    p_mla = sub.add_parser("mla", parents=[common], help="TileLang MLA decode vs torch / FlashMLA")
    p_mla.add_argument("--preset", choices=sorted(MLA_PRESETS), default="smoke")
    p_mla.set_defaults(func=cmd_mla)

    p_sgl = sub.add_parser(
        "sglang",
        parents=[common],
        help="TileLang vs SGLang H20 hot-path (FA3, FlashMLA, FlashInfer, DeepGEMM)",
    )
    p_sgl.add_argument("--preset", choices=("smoke", "full"), default="smoke")
    p_sgl.add_argument(
        "--ops",
        default="fa3-prefill,fa3-decode,mla,fp8",
        help="Comma-separated: fa3-prefill,fa3-decode,mla,fp8",
    )
    p_sgl.set_defaults(func=cmd_sglang)

    p_cmp = sub.add_parser("compare", parents=[common], help="Research SOTA + SGLang hot-path comparison")
    p_cmp.add_argument("--preset", choices=("smoke", "full"), default="smoke")
    p_cmp.add_argument("--no-sglang", action="store_true", help="Skip the SGLang hot-path suite")
    p_cmp.add_argument(
        "--ops",
        default="fa3-prefill,fa3-decode,mla,fp8",
        help="SGLang ops when the hot-path suite runs",
    )
    p_cmp.set_defaults(func=cmd_compare)

    p_all = sub.add_parser("all", parents=[common], help="probe + hopper correctness + comparison")
    p_all.add_argument("--preset", choices=("smoke", "full"), default="smoke")
    p_all.add_argument("--no-sglang", action="store_true", help="Skip the SGLang hot-path suite")
    p_all.add_argument("--ops", default="fa3-prefill,fa3-decode,mla,fp8")
    p_all.set_defaults(func=cmd_all)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
