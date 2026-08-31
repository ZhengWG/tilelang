# H20 operator comparison

Two suites:

1. **Research kernels** — dense GEMM / compact FA / dense MLA vs cuBLAS,
   Triton, SDPA, optional `flash_attn`.
2. **SGLang hot-path** — TileLang vs the libraries SGLang actually
   dispatches on Hopper: FA3 (sgl-kernel), paged FlashMLA / FlashInfer,
   DeepGEMM FP8.

Full write-up:

- [Operator comparison plan](../../docs/developer_guide/h20_operator_comparison.md)
- [Architecture notes](../../docs/developer_guide/architecture_h20_eval.md)

```bash
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_90"}'
export CUDA_VISIBLE_DEVICES=0

python benchmark/h20/run_h20_eval.py probe --out results/h20

# SGLang hot-path only (recommended if the goal is serving)
python benchmark/h20/run_h20_eval.py sglang --preset smoke --out results/h20
python benchmark/h20/run_h20_eval.py sglang --preset full --out results/h20
python benchmark/h20/run_h20_eval.py sglang --ops fp8 --preset full --out results/h20

# Research + hot-path
python benchmark/h20/run_h20_eval.py compare --preset smoke --out results/h20

# Shapes + which libraries import (no GPU)
python benchmark/h20/sglang_hotpath.py --dry-run --preset smoke
```

`sglang` writes `sglang_hotpath.md` and `sglang_backends.json`. Missing
`sgl-kernel` / `flash-mla` / `flashinfer` / `deep_gemm` skips that column.

Still not matched: paged FA3, CUDA graphs, MoE grouped GEMM, GDN, DSA/NSA.

`--preset full` includes 4k/8k GEMM, long MLA, and DeepSeek-sized FP8;
compile and HBM cost are high. Use it on a real H20, not as CI smoke.
