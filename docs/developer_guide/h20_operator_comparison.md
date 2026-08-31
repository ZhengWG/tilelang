# H20 上 TileLang 与其他 SOTA 算子的性能对比方案

在 H20（Hopper SM90）上，把 TileLang 实现的算子和同形状的库/DSL 基线放在同一套 timing 里比。
可执行入口是 `benchmark/h20/run_h20_eval.py compare`。

架构背景见 [architecture_h20_eval.md](architecture_h20_eval.md)。

## 1. 对比什么

| 算子 | TileLang 实现 | 基线 | 为什么在 H20 上要比 |
| --- | --- | --- | --- |
| Dense GEMM fp16 | `T.copy` + `T.Pipelined` + `T.gemm` → TMA+WGMMA | **cuBLAS**（`torch.matmul`）、**Triton** `tl.dot`（固定 128³/stage=3） | 算力被卡在 ~148 TFLOP/s，大方阵最容易露出调度差距 |
| Flash Attention prefill | `examples` 同构的 BSHD FA | **cuDNN/SDPA**、**FlashAttention-2/3**（若已装） | 融合算子是 TileLang 的主场 |
| MLA decode | `examples/deepseek_mla/example_mla_decode.py` | **torch 参考**、**FlashMLA**（若已装） | H20 是推理卡；decode 受带宽限制，相对 H100 更好看 |

可选、不在 `compare` 默认路径（装好依赖后用原脚本）：

| 算子 | TileLang | 基线 | 命令 |
| --- | --- | --- | --- |
| FP8 GEMM | `examples/gemm_fp8/example_tilelang_gemm_fp8.py` | `torch._scaled_mm` / DeepGEMM | 见第 5 节 |
| Hopper dequant | `examples/dequantize_gemm/*hopper.py` | BitBLAS / Marlin / 反量化再 GEMM | 见第 5 节 |
| 2:4 sparse GEMM | `benchmark/matmul/benchmark_matmul_sp.py` | cuSPARSELt / CUTLASS sparse | 见第 5 节 |

第一轮只跑表里的三行。缺 FlashAttention / FlashMLA / Triton 时 harness 会跳过该列，不中断。

## 1.1 和 SGLang 线上算子能不能对上

**算子数学能对上，线上调用合同对不上。** 当前 `compare` 测的是 dense / 连续 KV 的研究 kernel，不是 SGLang serving 路径。

H20 上 SGLang 的默认栈（`--attention-backend` 不指定时）：

| 场景 | SGLang 默认 | TileLang 仓库里有没有 | `compare` 现在比的是 | 匹配程度 |
| --- | --- | --- | --- | --- |
| MHA prefill/decode | **FA3**（CUDA 12.3+） | 有 dense FA，无 paged / CUDA Graph metadata | SDPA、可选 `flash_attn`（经常是 FA2） | 数学同构；缺 page、extend、decode 分路径 |
| MLA | **FA3**；可选 `flashmla` / `flashinfer` / `cutlass_mla` | `examples/deepseek_mla` 是 dense decode | torch 参考、可选 FlashMLA | 数学同构；缺 page_size=64/128、paged KV、FP8 KV |
| Dense fp16 GEMM | 几乎不走这条；linear 多是量化 GEMM | `T.gemm` dense | cuBLAS / Triton | 能比，但 **不是 SGLang 热路径** |
| FP8 blockwise GEMM | **DeepGEMM**；`flashinfer_deepgemm`（M&lt;32 swapAB）；可选 `--fp8-gemm-backend tilelang` | `examples/gemm_fp8`、`examples/deepseek_deepgemm` | 不在 `compare` 里 | SGLang **已经接了 TileLang** 做这路；要对就比 DeepGEMM，不要比 cuBLAS |
| MoE grouped GEMM | DeepGEMM / CUTLASS / Triton `fused_moe` | 无对等 serving kernel | 无 | 不匹配 |
| DSA / NSA (V3.2) | `flashmla_sparse` / `fa3`；`tilelang` 是 **ROCm 默认** | `examples/deepseek_nsa`、`examples/deepseek_v32` | 无 | 数学有例子；CUDA 线上默认不是 TileLang |
| GDN (Qwen3.5 / Next) | Triton；SM90 上 FlashInfer | `examples/gdn` | 无 | 数学有例子；serving 合同不同 |
| RMSNorm / RoPE / sampling | sgl-kernel / Triton | 无 | 无 | 不匹配 |

SGLang 已经把 TileLang 当成一等后端的地方：

- `--fp8-gemm-backend tilelang`：blockwise FP8 GEMM，含 decode `swapAB`（M≤32）。公开数字：H20 上 1×4096×1024 相对 DeepGEMM 约 **1.42×**。
- `--attention-backend dsa` 的 `tilelang` 子后端：主要是 AMD。

要对齐 SGLang，基线必须换成它真正 dispatch 的库，并且带上 **paged KV、page_size、CUDA Graph、block-scale、swapAB、varlen**。建议的第二套对比：

| 要对的 SGLang 后端 | 怎么接 | 形状从哪来 |
| --- | --- | --- |
| FA3 | `sgl-kernel` / `flash_attn` Hopper API，或 `sglang` `FlashAttentionBackend` | Llama/Qwen：B、H、S、D、page_size |
| FlashMLA | `flash_mla`，`page_size=64` | DeepSeek decode：s_q=1，kv paged |
| FlashInfer MLA | `flashinfer.mla.BatchMLAPagedAttentionWrapper`（仓库 `examples/deepseek_mla/benchmark_mla.py` 已接） | 同上 |
| DeepGEMM FP8 | `deep_gemm` 1d2d / swapAB | 模型 weight 的 (N,K) + decode M=1..64 |
| SGLang 自带 TileLang FP8 | `python/sglang/srt/layers/tilelang_gemm_wrapper/` | 同一组 (M,N,K)，用来确认本仓库 kernel 是否落后于 SGLang 已调好的变体 |

没有装 `sglang` / `sgl-kernel` / `flashinfer` / `deep_gemm` 时，不要把 cuBLAS/SDPA 的数字说成「对上了 SGLang」。

## 2. 公平性规则

1. **同一张卡、同一进程、同一 dtype、同一 layout。** GEMM 同时报 NN 和 NT（NT 更接近 WGMMA / cuBLAS 常用路径）。
2. **先比默认 schedule，再比两边都 autotune。** `compare` 用固定 tile（GEMM 128×128×64、threads=128、stages=3；Triton 同样）。autotune 用 `benchmark/matmul/benchmark_matmul.py`，不要把 H800 README 数字搬过来。
3. **计时：** `tilelang.profiler.do_bench`，L2 flush，median，warmup 25 ms / rep 100 ms。
4. **正确性先于性能：** 每个 shape 先对基线 `atol=rtol=1e-2`（MLA 对 `ref_program`）。
5. **必须检查 ISA：** dump 的 CUDA 里要有 `wgmma` 和 TMA。只有 `mma.sync` 说明 Hopper 路径没选中，数字作废。
6. **Roofline 用本卡 cuBLAS 8192³ 实测峰值**，规格书 148 TFLOP/s 只作下限。`probe` 会写进 `probe.json`。
7. **Ratio = baseline_ms / tilelang_ms。** >1 表示 TileLang 更快。

## 3. 形状矩阵

### GEMM fp16

| tag | M | N | K | layout | 意图 |
| --- | - | - | - | --- | --- |
| micro | 256 | 256 | 256 | NN | 靠近 H20 ridge（~37 FLOP/byte） |
| mid / mid-nt | 1024 | 1024 | 1024 | NN / NT | 默认例子 |
| large / large-nt | 4096 | 4096 | 4096 | NN / NT | 算力受限 |
| skinny-m | 64 | 4096 | 4096 | NT | WGMMA M 下限 |
| k256 / k1024 | 8192 | 8192 | 256 / 1024 | NT | 带宽 → 算力过渡 |
| square8k | 8192 | 8192 | 8192 | NT | 对 cuBLAS 峰值 |

`--preset smoke` = micro + mid + mid-nt。`--preset full` = 上表全部。

### Attention prefill

| tag | B | H | S | D | causal |
| --- | - | - | - | - | --- |
| prefill-1k | 2 | 16 | 1024 | 128 | Y |
| prefill-2k | 4 | 32 | 2048 | 128 | Y |
| prefill-2k-nc | 4 | 32 | 2048 | 128 | N |
| prefill-4k | 2 | 32 | 4096 | 128 | Y |

### MLA decode（H20 必跑）

| tag | B | H | kv | D / PE |
| --- | - | - | -- | --- |
| mla-b16-1k | 16 | 128 | 1024 | 512+64 |
| mla-b16-2k | 16 | 128 | 2048 | 512+64 |
| mla-b32-4k | 32 | 128 | 4096 | 512+64 |
| mla-b64-8k | 64 | 128 | 8192 | 512+64 |

## 4. 怎么跑

机器：H20（或任意 SM90）。CUDA 12.4+，PyTorch CUDA 12.x。可选：`triton`、`flash-attn`、`flash-mla`。

```bash
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_90"}'
export CUDA_VISIBLE_DEVICES=0

# 0. 确认是 SM90，并测 cuBLAS 峰值
python benchmark/h20/run_h20_eval.py probe --out results/h20

# 1. 性能对比（推荐入口）
python benchmark/h20/run_h20_eval.py compare --preset smoke --out results/h20

# 2. 完整矩阵（4k/8k，编译和显存都更重）
python benchmark/h20/run_h20_eval.py compare --preset full --out results/h20
```

分项：

```bash
python benchmark/h20/run_h20_eval.py gemm --preset full --out results/h20
python benchmark/h20/run_h20_eval.py attention --preset full --out results/h20
python benchmark/h20/run_h20_eval.py mla --preset full --out results/h20
```

产物：

| 文件 | 内容 |
| --- | --- |
| `probe.json` | 设备名、SM 数、cuBLAS 8192³ 实测 |
| `gemm.json` / `attention.json` / `mla.json` | 延迟、TFLOP/s、vs 基线 |
| `*.cu.txt` | 用来确认 WGMMA/TMA |
| `comparison.md` / `report.md` | 汇总表 |

## 5. 第二轮（可选脚本）

```bash
# FP8 GEMM
python examples/gemm_fp8/example_tilelang_gemm_fp8.py

# Hopper FP4 / MXFP4 dequant
python examples/dequantize_gemm/example_dequant_gemm_fp4_hopper.py
python examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py

# 带 FlashMLA / FlashInfer / Triton 的完整 MLA bench
python examples/deepseek_mla/benchmark_mla.py

# Autotune GEMM（不要用 H800 README 里的 758 TFLOP/s）
python benchmark/matmul/benchmark_matmul.py
```

## 6. 怎么读结果

`vs_* > 1`：TileLang 更快。

| 场景 | 预期（默认 schedule，未 autotune） | 低于此值要查 |
| --- | --- | --- |
| GEMM 4096³ / 8192³ vs cuBLAS | ≥ 0.90 | 0.80：查是否 WGMMA、occupancy、pipeline |
| GEMM 1024³ vs Triton（同 tile） | ≥ 1.00 | Triton 不该系统性地更快 |
| FA prefill vs 最好的 {FA3, FA2, SDPA} | ≥ 0.80 | dump 是否 TMA+WGMMA；WS 是否打开 |
| MLA decode vs FlashMLA | ≥ 0.85 | 带宽是否打满；`FullCol` 是否生效 |
| MLA decode vs torch softmax | ≫ 1 | 否则实现错了 |

H20 上 decode / 瘦 GEMM 接近基线、大方阵略落后，比大方阵赢、decode 输更合理：ridge 在 37 FLOP/byte。

## 7. 落后时看什么

```bash
ncu --set full -o results/h20/ncu_gemm \
    python benchmark/h20/run_h20_eval.py gemm --preset ncu --out results/h20
```

| 计数器 | 含义 |
| --- | --- |
| WGMMA pipe busy | 没发 WGMMA，或被拷贝饿死 |
| DRAM throughput % | decode/MLA 应接近饱和 |
| registers / dynamic smem | 78 SM 上 occupancy |
| mbarrier / short scoreboard stall | WS / pipeline 同步过重 |

同时打开 `results/h20/gemm_*.cu.txt`，确认 `wgmma` 和 TMA。
