# H20 / Hopper Evaluation Harness

Runnable counterpart of
[`docs/developer_guide/architecture_h20_eval.md`](../../docs/developer_guide/architecture_h20_eval.md).

Pin the Hopper target and run on a single SM90 GPU (H20, H100, H800, H200):

```bash
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_90"}'
export CUDA_VISIBLE_DEVICES=0

python benchmark/h20/run_h20_eval.py probe --out results/h20
python benchmark/h20/run_h20_eval.py correctness --suite hopper --out results/h20
python benchmark/h20/run_h20_eval.py gemm --preset smoke --out results/h20
python benchmark/h20/run_h20_eval.py attention --preset smoke --out results/h20

# or
python benchmark/h20/run_h20_eval.py all --out results/h20
```

`--preset full` adds 4k/8k GEMM and longer FA prefills. Those need tens of GB
and a long compile; use them on the real H20, not as a CI smoke.

Artifacts:

| File | Contents |
| ---- | -------- |
| `probe.json` | Device name, SM count, versions, cuBLAS 8192³ peak |
| `correctness_*.json` | pytest return code and file list |
| `gemm.json` / `attention.json` | Latency, TFLOP/s, vs-baseline ratio, ISA scan |
| `*.cu.txt` | Dumped CUDA for WGMMA/TMA inspection |
| `report.md` | Markdown tables |

MLA decode, FP8, and Hopper dequant are **not** inlined here. Drive them with
the existing scripts listed in the evaluation document after this harness is
green.

Optional baselines (imported if present):

- `flash_attn.flash_attn_func` for attention
- Triton / CUTLASS / FlashMLA / DeepGEMM via the example and `benchmark/` scripts
