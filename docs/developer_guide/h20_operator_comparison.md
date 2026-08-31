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

## 1.1 SGLang 热路径对比

入口：`python benchmark/h20/run_h20_eval.py sglang`。`compare` 默认也会跑这一套（`--no-sglang` 可关）。

不启 sglang server，直接调它在 H20 上 dispatch 的同一批库。缺库就跳过该列，不把 cuBLAS/SDPA 写成「对上了 SGLang」。

H20 默认栈（`--attention-backend` 不指定，CUDA 12.3+）：MHA/MLA → **FA3**；linear → **DeepGEMM**（`--fp8-gemm-backend auto`）；小 M decode 可走 `flashinfer_deepgemm` swapAB。MLA 可选 `flashmla`（`page_size=64`）/ `flashinfer` / `cutlass_mla`。

| 场景 | SGLang 热路径 | TileLang | 基线 | 合同 |
| --- | --- | --- | --- | --- |
| MHA/GQA prefill | FA3 `flash_attn_varlen_func`（sgl-kernel，`ver=3`） | `compile_gqa`（等长 BSHD GQA） | sgl-kernel varlen，否则 `flash_attn_func` | **匹配计算**：等长 batch 的 varlen ≡ dense。缺 ragged / page |
| MHA/GQA decode | FA3 `flash_attn_with_kvcache`（paged） | `compile_gqa_decode`（compact KV，`block_H=groups`） | sgl-kernel kvcache | **数学同构，合同弱一档**：无 page table。groups&lt;64 时 WGMMA 通常不着 |
| MLA decode | FA3 默认；可选 FlashMLA / FlashInfer | `examples/deepseek_mla/example_mla_decode_paged.py` | FlashMLA、`BatchMLAPagedAttentionWrapper` | **匹配**：`page_size=64`，DeepSeek-V3 头维 512+64 |
| FP8 linear | DeepGEMM 1d2d；M&lt;32 可 swapAB | `compile_fp8_blockwise`（decode 把 M pad 到 64） | `deep_gemm.fp8_gemm_nt`、flashinfer SM90、SGLang 自带 TileLang wrapper | **匹配量化合同**：1d2d block 128。pad 会写进结果 |
| MoE / GDN / DSA / RMSNorm | DeepGEMM grouped、Triton、FlashInfer、sgl-kernel | 无对等 serving kernel | — | **不比**，写在 `unmatched` |

SGLang 已经把 TileLang 当一等后端的地方：

- `--fp8-gemm-backend tilelang`：blockwise FP8，含 decode `swapAB`（M≤32）。公开数字：H20 上 1×4096×1024 相对 DeepGEMM 约 **1.42×**。本套件用同一 shape（`decode-m1-4k-1k`）复现。
- `--attention-backend dsa` 的 `tilelang` 子后端：主要是 AMD，这里不跑。

```bash
# 只跑热路径（推荐）
python benchmark/h20/run_h20_eval.py sglang --preset smoke --out results/h20
python benchmark/h20/run_h20_eval.py sglang --preset full --out results/h20

# 只跑其中一类
python benchmark/h20/run_h20_eval.py sglang --ops fp8 --preset full --out results/h20
python benchmark/h20/run_h20_eval.py sglang --ops fa3-prefill,mla --preset smoke --out results/h20

# 不启 GPU、只看形状和已装库
python benchmark/h20/sglang_hotpath.py --dry-run --preset smoke
```

产物：`sglang_backends.json`、`sglang_hotpath.json`、`sglang_hotpath.md`、`sglang_*.cu.txt`。

### 热路径形状

**FA3 prefill（Llama / Qwen GQA）**

| tag | B | Hq / Hkv | S | D |
| --- | - | --- | - | - |
| llama8b-prefill-1k | 2 | 32 / 8 | 1024 | 128 |
| llama8b-prefill-4k | 2 | 32 / 8 | 4096 | 128 |
| qwen7b-prefill-2k | 2 | 28 / 4 | 2048 | 128 |
| llama70b-tp8-prefill-2k | 2 | 8 / 1 | 2048 | 128 |

**FA3 decode（compact KV；SGLang 线上是 paged）**

| tag | B | Hq / Hkv | Sk | D |
| --- | - | --- | -- | - |
| llama8b-decode-b16-2k | 16 | 32 / 8 | 2048 | 128 |
| llama8b-decode-b64-4k | 64 | 32 / 8 | 4096 | 128 |
| llama70b-tp8-decode-b32-4k | 32 | 8 / 1 | 4096 | 128 |

**MLA paged（DeepSeek-V3，`page_size=64`）**

| tag | B | H | kv | D / PE |
| --- | - | - | -- | --- |
| dsv3-mla-b16-2k | 16 | 128 | 2048 | 512+64 |
| dsv3-mla-b32-4k | 32 | 128 | 4096 | 512+64 |
| dsv3-mla-b64-4k | 64 | 128 | 4096 | 512+64 |

**FP8 GEMM（block 128，decode 热路径是小 M）**

| tag | M | N | K | 意图 |
| --- | - | - | - | --- |
| decode-m1-4k-1k | 1 | 4096 | 1024 | SGLang 公开 1.42× 那组 |
| decode-m8-4k-4k | 8 | 4096 | 4096 | 小 batch |
| decode-m16-7k-7k | 16 | 7168 | 7168 | DeepSeek-V3 hidden |
| decode-m32-4k-14k | 32 | 4096 | 14336 | Llama-8B down，swapAB 边界 |
| decode-m64-14k-4k | 64 | 14336 | 4096 | Llama-8B gate/up |
| prefill-m1k-4k-4k | 1024 | 4096 | 4096 | prefill 方阵 |
| prefill-m2k-7k-7k | 2048 | 7168 | 7168 | DeepSeek prefill |
| prefill-m4k-4k-14k | 4096 | 4096 | 14336 | Llama-8B down prefill |

可选依赖（有就比，没有就跳过）：`sgl-kernel`、`flash-attn`（Hopper FA3）、`flash-mla`、`flashinfer-python`、`deep_gemm`、完整 `sglang`（用来比它自带的 TileLang wrapper）。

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

机器：H20（或任意 SM90）。CUDA 12.4+，PyTorch CUDA 12.x。可选：`triton`、`flash-attn` / `sgl-kernel`（FA3）、`flash-mla`、`flashinfer-python`、`deep_gemm`。

```bash
export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_90"}'
export CUDA_VISIBLE_DEVICES=0

# 0. 确认是 SM90，并测 cuBLAS 峰值
python benchmark/h20/run_h20_eval.py probe --out results/h20

# 1. SGLang 热路径（FA3 / FlashMLA / FlashInfer / DeepGEMM）
python benchmark/h20/run_h20_eval.py sglang --preset smoke --out results/h20

# 2. 研究 kernel + 热路径
python benchmark/h20/run_h20_eval.py compare --preset smoke --out results/h20

# 3. 完整矩阵（4k/8k，编译和显存都更重）
python benchmark/h20/run_h20_eval.py compare --preset full --out results/h20
```

分项：

```bash
python benchmark/h20/run_h20_eval.py gemm --preset full --out results/h20
python benchmark/h20/run_h20_eval.py attention --preset full --out results/h20
python benchmark/h20/run_h20_eval.py mla --preset full --out results/h20
python benchmark/h20/run_h20_eval.py sglang --ops fp8 --preset full --out results/h20
```

产物：

| 文件 | 内容 |
| --- | --- |
| `probe.json` | 设备名、SM 数、cuBLAS 8192³ 实测 |
| `gemm.json` / `attention.json` / `mla.json` | 研究 kernel：延迟、TFLOP/s、vs 基线 |
| `sglang_hotpath.json` / `sglang_hotpath.md` | 热路径：vs FA3 / FlashMLA / FlashInfer / DeepGEMM |
| `sglang_backends.json` | 本机装了哪些 SGLang 依赖库 |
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
| FA3 prefill vs sgl-kernel varlen | ≥ 0.80 | dump 是否 TMA+WGMMA |
| FA3 decode vs sgl-kernel kvcache | 记录即可 | compact vs paged，groups&lt;64 往往没有 WGMMA |
| paged MLA vs FlashMLA / FlashInfer | ≥ 0.85 | `page_size` 必须是 64 |
| FP8 decode M=1 4k×1k vs DeepGEMM | 对标公开 1.42× | TileLang pad 到 64；SGLang wrapper 有 swapAB |
| FP8 prefill 4k vs DeepGEMM | ≥ 0.85 | 查 1d2d scale 和 WGMMA |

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
