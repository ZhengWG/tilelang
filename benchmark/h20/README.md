# H20 operator comparison

Compare TileLang kernels with cuBLAS, Triton, SDPA / FlashAttention, and
the in-repo MLA torch reference on Hopper (H20).

Full write-up:

- [Operator comparison plan](../../docs/developer_guide/h20_operator_comparison.md) (how to run, shapes, gates)
- [Architecture notes](../../docs/developer_guide/architecture_h20_eval.md)

```bash
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_90"}'
export CUDA_VISIBLE_DEVICES=0

python benchmark/h20/run_h20_eval.py probe --out results/h20
python benchmark/h20/run_h20_eval.py compare --preset smoke --out results/h20
python benchmark/h20/run_h20_eval.py compare --preset full --out results/h20
```

`compare` runs GEMM + Attention + MLA and writes `results/h20/comparison.md`.
Optional baselines (`triton`, `flash-attn`, `flash-mla`) are used when importable
and skipped otherwise.

These are dense research kernels. They do **not** match SGLang's serving
dispatch (FA3, paged FlashMLA/FlashInfer, DeepGEMM FP8, CUDA graphs). See
the SGLang section in the comparison plan before treating numbers as
"vs SGLang".

`--preset full` includes 4k/8k GEMM and long MLA decode; compile and HBM cost
are high. Use it on a real H20, not as CI smoke.
