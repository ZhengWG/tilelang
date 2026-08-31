# TileLang Architecture and H20 (Hopper) Evaluation Plan

This document explains how TileLang is implemented, how that implementation
maps onto Hopper, how it compares with other SOTA operator stacks, and how to
run a complete H20 evaluation. The executable harness lives in
`benchmark/h20/`. For the operator-vs-SOTA runbook (shapes, baselines, gates)
see [h20_operator_comparison.md](h20_operator_comparison.md).

## 1. What This Repository Is

TileLang is a Python DSL plus a TVM-based compiler for high-performance GPU
kernels. The user writes tile-level programs (`T.copy`, `T.gemm`,
`T.Pipelined`, `T.alloc_shared` / `T.alloc_fragment`). The compiler lowers
those programs onto target-specific instructions: Hopper WGMMA and TMA on
SM90, Ampere `mma.sync` / `cp.async` on SM80, Blackwell TCGEN05 / TMEM on
SM100, MFMA on AMD, and SIMD-group paths on Metal.

The design goal is the middle of three programming levels:

| Level | Audience | What the user controls | Analog |
| ----- | -------- | ---------------------- | ------ |
| 1 | Hardware-unaware | Compute only | High-level TVM / JAX |
| 2 | Hardware-aware tile programmer | Tiles, memory scopes, pipeline depth, warp policy | Triton + explicit memory |
| 3 | Expert | Thread primitives, PTX-like builtins, layouts | CUTLASS / raw CUDA |

Level 2 is the production surface. Level 3 is available in the same kernel
(`T.tma_copy`, `T.wgmma_gemm`, `T.warpgroup_arrive`, inline CUDA via
`T.CUDASourceCodeKernel`). Level 1 is documented but not fully implemented.

The repo is organized as:

```text
tilelang/          Python DSL, JIT, autotune, Carver, profilers
src/               C++ compiler: tile ops, layout, transforms, backends
src/cuda/          Hopper / Ampere / Blackwell lowering and codegen
src/tl_templates/  Device runtime templates (TMA, WGMMA, barriers)
testing/python/    Correctness tests, gated by compute capability
examples/          Production-shaped kernels (GEMM, FA, MLA, dequant, NSA)
benchmark/         Throughput scripts (matmul, fp8, attention, mamba)
```

## 2. End-to-End Compilation Architecture

```text
Python kernel (eager @tilelang.jit  or  @T.prim_func)
        │
        ▼
   TIRX PrimFunc
   tile ops: tl.tileop.copy / gemm / reduce / fill / scan / ...
        │
        ▼
   PreLowerSemanticCheck
        │
        ▼
   Target pipeline  (tilelang/cuda/pipeline.py for CUDA)
        │
        ├─ MaterializeKernelLaunch
        ├─ ProducerConsumerWarpSpecialized     # Hopper+, tile-op IR
        ├─ PipelinePlanning + InjectSoftwarePipeline
        ├─ LayoutInference                     # fragment + smem swizzle
        ├─ LowerTileOp                         # TMA / WGMMA / MMA / SIMT
        ├─ LowerSharedBarrier / FuseMBarrier
        ├─ LowerHopperIntrin                   # TMA tensor-map descriptors
        ├─ InjectFenceProxy                    # generic → async proxy
        ├─ ThreadSync / MergeSharedMemory
        └─ PersistThreadblock / SplitHostDevice
        │
        ▼
   Host IR  +  Device IR  +  CUDA / CuTeDSL / HIP / Metal source
        │
        ▼
   NVCC / NVRTC / hipcc  →  cubin / fatbin
        │
        ▼
   JIT adapter (tvm_ffi / cython / nvrtc / cutedsl)
        │
        ▼
   PyTorch-callable kernel + Profiler
```

Entry points:

- `tilelang.jit` / `tilelang.compile` in `tilelang/jit/`
- `tilelang.engine.lower` in `tilelang/engine/lower.py`
- Target pipeline registry in `tilelang/backend/pass_pipeline/`
- CUDA body in `tilelang/cuda/pipeline.py` (`CUDAPassPipelineBody`)

Device compile is NVCC (`tilelang_callback_cuda_compile`) with C++20, CUTLASS
headers, and `tl_templates`. Optional backends: NVRTC (faster cute-template
iteration) and CuTeDSL (emit CUTLASS CuTe DSL instead of CUDA C++).

## 3. Frontend and IR

Two frontend styles coexist and lower to the same TIRX:

1. **Eager / v2** (`tilelang/language/eager/`): a Python function decorated
   with `@tilelang.jit` uses `T.const`, annotated `T.Tensor`, and `T.empty`
   outputs. Shapes become compile-time symbols. This is the current
   recommended style (`examples/gemm/example_gemm.py`).
2. **Classic T.prim_func**: explicit `T.Tensor((M, K), dtype)` parameters and
   an output buffer. Still used by most tests and FlashAttention examples.

Both emit TileLang tile operators rather than raw TIR loops. A tile operator
is a TVM `Op` (`tl.tileop.*`) plus a `TileOperatorNode` that implements:

- `InferLayout` — fragment / shared layouts for the current target
- `Lower` — expansion to TIR / PTX intrinsics
- `GetAccessRegions` — read/write regions for pipeline and race analysis
- `Clone`

Registration is target-specific. `tl.gemm` does not contain `if hopper`
branches in the common op; CUDA / ROCm / Metal / CPU register a `GemmImpl`
(`SelectInst`, `ComputeWarpPartition`) in `src/*/op/gemm.cc`.

Important Python-facing ops (`tilelang/language/`):

| Op | Role |
| -- | ---- |
| `T.copy` | Sync tile copy; compiler may emit TMA / cp.async / SIMT |
| `T.async_copy` | Explicit `cp.async` (no auto wait) |
| `T.tma_copy` | Force TMA; fatal if it cannot lower |
| `T.copy_cluster` | Multicast TMA or SM-to-SM DSMEM copy |
| `T.gemm` | Auto-select MMA / WGMMA / TCGEN05 |
| `T.wgmma_gemm` | Require Hopper WGMMA |
| `T.gemm_sp` | 2:4 sparse tensor core |
| `T.Pipelined` | Software pipeline (`num_stages` or manual `stage`/`order`) |
| `T.Parallel` | Thread-mapped loop; layout inference owns the mapping |
| `T.alloc_shared` / `T.alloc_fragment` | SMEM / register-tile |
| `T.alloc_barrier` | Hopper mbarrier |
| `T.ClusterKernel` | Thread-block cluster launch |

## 4. The CUDA / Hopper Lowering Pipeline

`CUDAPassPipelineBody` is the architecture document in code. The Hopper-
relevant stages, in order:

### 4.1 Warp specialization (before layout)

`ProducerConsumerWarpSpecialized` (`src/cuda/transform/producer_consumer_ws.cc`)
runs on **tile-op IR**, not on expanded PTX. It classifies `T.copy` as
TMA / cp.async / sync, splits eligible pipelines into producer and consumer
warp groups, multi-versions shared buffers, and inserts mbarrier arrive/wait.
Current limits (v1): pure TMA pipelines, one pipelined loop per block, no
mixed TMA+cp.async, no guarded phase counters.

This is the same pattern FlashAttention-3 and CUTLASS 3.x warp-specialized
GEMM use, except TileLang infers it from `T.Pipelined` + `T.copy` instead of
requiring the user to write producer/consumer roles.

### 4.2 Software pipeline

`PipelinePlanning` + `InjectSoftwarePipeline` rewrite `T.Pipelined` into
prologue / steady-state / epilogue. Users can either set `num_stages` and let
the compiler infer copy-then-compute, or pass explicit `stage` / `order`
arrays. Replayable scalar `Bind` statements are not scheduled; they are
replayed at each consumer so a single `base = ko * BK` is valid in both a
prefetch iteration and a compute iteration.

### 4.3 Layout inference

`LayoutInference` (`src/transform/layout_inference.cc`) is the compiler's
most important analysis. It solves:

- **Fragment layout**: which thread owns which accumulator element. This is
  how `T.alloc_fragment((block_M, block_N))` becomes per-thread registers.
- **Shared swizzle**: 128B / 64B / 32B / linear, required by WGMMA and TMA.
- **Propagation**: a `T.gemm` constraint on `C_local` flows into later
  `T.Parallel` stores and `T.copy` of that fragment.

WGMMA swizzle selection (`tilelang/cuda/op/gemm/gemm_wgmma.py`):

```text
continuity % (vec * 8) == 0  →  128B (full bank)
continuity % (vec * 4) == 0  →   64B
continuity % (vec * 2) == 0  →   32B
else                         →  linear
```

`vec = 128 / dtype.bits` (8 for fp16, 16 for fp8). This matches the CUDA
tensor-memory descriptor swizzle atoms.

FlashMLA is the motivating example: two warpgroups split `acc_o` along the
head dimension (`GemmWarpPolicy.FullCol`) while exchanging half of `acc_s`
through shared memory. The user writes `T.gemm(..., policy=FullCol)`; layout
inference materializes the register split.

### 4.4 Tile-op lowering

`LowerTileOp` expands each tile op with the current `layout_map`, thread
bounds, and mbarrier phase.

**GEMM instruction selection** (`src/cuda/op/gemm.cc`):

```text
T.wgmma_gemm / is_wgmma     →  cuda.wgmma   (or fatal)
T.tcgen05_gemm              →  cuda.tcgen05 (or fatal)
else if SM100 + TMEM        →  cuda.tcgen05
else if AllowWgmma          →  cuda.wgmma
else                        →  cuda.mma
```

`AllowWgmma` requires all of:

- `TargetIsHopper` (`arch >= 90 && arch < 100`)
- `tl.disable_wgmma` not set
- `M >= 64`
- `num_warps % 4 == 0` (threads multiple of 128)
- dtype / K alignment (`CheckWgmma`):
  - fp16/bf16 → fp32/fp16 accum: `K % 16 == 0`
  - fp8 → fp32/fp16 accum: `!transA && transB && K % 32 == 0`
  - tf32: `!transA && transB && K % 8 == 0`
  - int8: `!transA && transB && K % 32 == 0`
- B in `shared` / `shared.dyn`
- SS or RS combinations only (no SR/RR WGMMA)

Warp partition for WGMMA is in groups of 4 warps. `FullRow` / `FullCol` /
`Square` policies still apply, but `m_warp` stays a multiple of 4.

**Copy instruction selection** (`src/cuda/op/copy.cc`):

```text
T.tma_copy / is_tma_copy     →  TMA bulk, fatal on fallback
T.async_copy                 →  cp.async, fatal on fallback
T.copy  (default)            →  TMA if Hopper + legal layout/dtype
                                 else cp.async if Ampere+
                                 else SIMT / ldmatrix
T.copy_cluster               →  multicast TMA or tma_store_cluster / SIMT
```

TMA lowering builds a `CUtensorMap` descriptor (swizzle, L2 128B promotion,
dtype including unpacked fp4), emits `tl_shuffle_elect` so one thread issues
the bulk copy, and reports smem base alignment so
`MergeSharedMemoryAllocations` does not shift the swizzle phase. Illegal
global swizzles or non-CuTe shared layouts fall back to SIMT unless the user
forced `T.tma_copy`.

### 4.5 Hopper runtime legalization

After tile ops become TIR:

- `LowerSharedBarrier` — `T.alloc_barrier` → CUTLASS `Barrier` / mbarrier.
  Rejected on pre-Hopper targets with a clear error.
- `FuseMBarrierArriveExpectTx` — fuse arrive + expected transaction bytes.
- `LowerHopperIntrin` — materialize TMA descriptors as `grid_constant`
  tensor maps, host-side init, and `prefetch_tma_descriptor`. Also applies
  L2 persistent-cache stream policy windows.
- `InjectFenceProxy` — insert `fence.proxy.async` on generic→async proxy
  transitions (shared store / ldmatrix / cp.async → WGMMA / TMA / bulk).
- `AnnotateWarpGroupRegAlloc` — `setmaxnreg` for producer/consumer.
- `PersistThreadblock` — optional persistent CTA loop.

Codegen (`src/cuda/codegen/codegen_cuda.cc`) emits CUDA C++ against
`src/tl_templates` and CUTLASS headers, then NVCC compiles to cubin.

## 5. Runtime, JIT, and Autotune

JIT adapters (`tilelang/jit/adapter/`):

| Backend | Role |
| ------- | ---- |
| `tvm_ffi` | Default; apache-tvm-ffi, low CPU launch overhead |
| `cython` | Generated host wrapper |
| `nvrtc` | Skip NVCC; faster cute-template iteration |
| `cutedsl` | Compile through CUTLASS CuTe DSL |
| `torch` / Metal | Non-CUDA paths |

`JITKernel.get_profiler()` wraps `tilelang.profiler.do_bench`: L2 flush,
CUDA-event / CUPTI / CUDA-graph timing, auto warmup/repeat.

Autotune (`tilelang/autotuner/` + `tilelang/carver/`):

- User marks `@autotune(configs=...)` over tile sizes, stages, threads,
  warp policy, rasterization.
- Carver (`MatmulTemplate`, `FlashAttentionTemplate`, ...) emits
  architecture-aware hints (block, warp, rstep, pipeline).
- Parallel compile + bench picks the winner.

Carver's CUDA model currently exposes generic MMA/WMMA shapes more completely
than Hopper-specific WGMMA constraints. On H20, treat Carver as a search-space
generator, then validate that surviving configs satisfy `AllowWgmma` (M≥64,
threads%128==0, K alignment). Prefer on-device autotune over H100-transferred
configs: H20's compute/bandwidth ratio is very different (Section 7).

## 6. Comparison with Other SOTA Stacks

### 6.1 Programming model

| | TileLang | Triton | CUTLASS 3 / CuTe | ThunderKittens | FA3 / FlashMLA | cuBLAS / cuDNN |
| --- | --- | --- | --- | --- | --- | --- |
| User abstraction | Tile + optional thread | Blocked tile | Hierarchical CuTe layouts | Warp tiles, C++ | Fixed library API | Library |
| Hopper TMA | Auto from `T.copy`, or explicit | Compiler | Manual | Yes | Yes | Yes |
| Hopper WGMMA | Auto, or `T.wgmma_gemm` | Compiler | Manual | Yes | Yes | Yes |
| Warp specialization | Compiler pass | Limited / experimental | Manual | Manual | Yes | Yes |
| Cluster / multicast | `T.ClusterKernel` + `T.copy_cluster` | Limited | Yes | Partial | Yes | Yes |
| Fusion (FA / MLA) | Natural (one kernel) | Natural | Manual epilogue | Manual | Fixed patterns | Limited |
| Layout control | Infer + `T.annotate_layout` | Implicit | First-class | First-class | Hidden | Hidden |
| Autotune | Carver + search | Triton autotune | Heuristics | Manual | N/A | N/A |
| Peak for supported ops | Near library when tuned | Often 70–95% | Peak reference | Peak for its ops | Peak attention | Peak GEMM |
| New fused op time | Hours–days | Hours–days | Days–weeks | Days | N/A | N/A |

TileLang's bet: **library-class Hopper codegen** (TMA descriptors, WGMMA
swizzle, mbarrier WS, proxy fences) behind a **Triton-like tile program**.
That is why MLA decode can be ~80 lines and still sit next to FlashMLA on
H100 in the published figures.

### 6.2 Operator-by-operator SOTA on Hopper

Use these as H20 baselines, not as abstract names.

**Dense GEMM**

- Peak reference: cuBLAS / cuBLASLt (PyTorch `torch.matmul`,
  `torch._scaled_mm` for FP8).
- Template peak: CUTLASS 3.x CuTe (SM90 `collective::` TMA+WGMMA WS GEMM).
- DSL: Triton `tl.dot`, ThunderKittens `TK::MMA`.
- TileLang path: `T.copy` + `T.Pipelined` + `T.gemm` → TMA + WGMMA.
- Published in-repo: H800 SXM FP16 8192³ ≈ 758 TFLOP/s
  (`benchmark/matmul/README.md`); FP8 8192³ ≈ 1507 TFLOP/s
  (`benchmark/matmul_fp8/README.md`). Those numbers are **not** transferable
  to H20 (Section 7).

**Flash Attention**

- Peak: FlashAttention-3 (Hopper TMA + WGMMA + WS).
- Also: FlashAttention-2, cuDNN SDPA, FlashInfer, Triton FA.
- TileLang: `examples/flash_attention/` (MHA/GQA fwd/bwd, varlen, TMA reduce).
- H100 figures in the README claim parity with FA-class kernels when tuned.

**MLA decode**

- Peak: DeepSeek FlashMLA (CUTLASS).
- Also: FlashInfer MLA, Triton MLA.
- TileLang: `examples/deepseek_mla/` including warp-specialized
  (`example_mla_decode_ws.py`) and persistent variants.
- Published: parity with FlashMLA on H100 at bs=64/128 fp16.

**FP8 / FP4 / dequant GEMM**

- Peak: DeepGEMM (DeepSeek), CUTLASS block-scaled, cuBLASLt FP8,
  Marlin / BitBLAS for W4A16.
- TileLang: `examples/gemm_fp8/`, `examples/deepseek_deepgemm/`,
  `examples/dequantize_gemm/*hopper.py`.

**2:4 sparse GEMM**

- Peak: CUTLASS sparse, cuSPARSELt.
- TileLang: `T.gemm_sp` / `examples` + `benchmark/matmul/benchmark_matmul_sp.py`.

**Sparse attention / NSA / DSA**

- Peak: vendor or paper kernels (FlashMLA sparse, nsa-cuda, DSA).
- TileLang: `examples/deepseek_nsa/`, `examples/deepseek_v32/`,
  `examples/dsa_hisa/`, `examples/blocksparse_attention/`.

### 6.3 Where TileLang is strong vs. where it is not

Strong:

- Fused Hopper kernels that are painful in CUTLASS (FA, MLA, dequant+GEMM).
- Explicit memory hierarchy without writing PTX.
- Same program portable to Ampere / Hopper / Blackwell / AMD with different
  `SelectInst`.
- Research kernels (NSA, DSA, GDN, KDA) where no library exists.

Weaker / needs measurement on H20:

- Large square GEMM vs cuBLASLt (library epilogues, split-K, persistent
  scheduling, heuristic cache).
- Decode attention vs FlashAttention-3 / FlashMLA (hand WS + register
  allocation).
- FP8 block-scaled vs DeepGEMM on Hopper (DeepGEMM is specialized).
- Carver cost model is not H20-calibrated.
- Warp-specialization pass is TMA-only and single-loop.

The H20 plan below is designed to quantify these gaps on the actual SKU,
not to assume H100/H800 numbers.

## 7. H20 Hardware Profile

H20 is Hopper (SM90), not a different ISA. `TargetIsHopper` is
`90 <= arch < 100`, so H20, H100, H200, and H800 share the same TileLang
Hopper path: TMA, WGMMA, mbarrier, clusters, FP8, 2:4 sparse.

What **does** change is the roofline.

| | H20 (typical SXM) | H100 SXM 80GB | Why it matters |
| --- | --- | --- | --- |
| Arch | Hopper SM90 | Hopper SM90 | Same TileLang pipeline |
| SMs | 78 | 132 | Occupancy, persistent grid, wave quantization |
| HBM | 96 GB HBM3 | 80 GB HBM3 | Fits larger KV / weights |
| Bandwidth | ~4.0 TB/s | ~3.35 TB/s | H20 is relatively bandwidth-rich |
| L2 | ~60 MB | 50 MB | Rasterization / persistent cache |
| FP16/BF16 tensor (datasheet) | 148 TFLOP/s | ~989 TFLOP/s | Compute is export-limited |
| FP8 tensor (datasheet) | 296 TFLOP/s | ~1979 TFLOP/s | Same ratio |
| TF32 tensor | 74 TFLOP/s | ~495 TFLOP/s | |
| TDP | 400 W | 700 W | Clock / throttle behavior |
| NVLink | up to 900 GB/s (SKU-dependent) | 900 GB/s | Multi-GPU later; single-GPU first |

Datasheet tensor peaks are the official export-compliance numbers. Some
deployments measure higher achieved tensor throughput than 148 TFLOP/s.
**Do not hard-code 148 as the only peak.** Phase 0 of the harness measures
achieved GEMM peak with cuBLAS on that card and uses *that* as the roofline
ceiling, with the datasheet as a lower-bound reference.

Arithmetic intensity ridge (FLOP/byte) using datasheet peaks:

```text
H20  FP16 ridge ≈ 148e12 / 4.0e12  ≈  37 FLOP/byte
H100 FP16 ridge ≈ 989e12 / 3.35e12 ≈ 295 FLOP/byte
```

For `C[M,N] = A[M,K] @ B[K,N]` in fp16, `AI ≈ MNK / (MK + KN + MN)`.

| Shape | AI (FLOP/byte) | H20 | H100 |
| ----- | -------------- | --- | ---- |
| 8192³ | ~2730 | Compute-bound | Compute-bound |
| 2048³ | ~683 | Compute-bound | Compute-bound |
| 256³ | ~85 | Compute-bound | Compute-bound |
| 128³ | ~43 | Near ridge | Compute-bound |
| 64³ | ~21 | Memory-bound | Compute-bound |
| GEMV M=1, N=K=4096 | ~0.5 | Memory-bound | Memory-bound |
| FA decode, long KV | ≪ ridge | Memory-bound | Memory-bound |

Consequences for testing and tuning:

1. **Do not copy H100 tile sizes blindly.** H100 wants large WGMMA tiles to
   hide latency behind compute. H20 saturates tensor cores sooner; extra SMEM
   stages can hurt if they reduce occupancy on 78 SMs.
2. **Memory-bound kernels look relatively better on H20.** MLA decode, GQA
   decode, dequant GEMV, and skinny GEMM should be closer to FlashMLA /
   cuBLAS than large 8192³ GEMM will be to H100-relative peaks.
3. **Wave quantization is harsher.** Grid sizes that are multiples of 132
   waste SMs on 78. Persistent kernels (`examples/gemm/example_gemm_persistent.py`,
   MLA persistent) deserve extra attention.
4. **Autotune on the H20.** Transferring H800 configs from
   `benchmark/matmul/README.md` is a useful *baseline*, not the answer.
5. **Power / clock.** 400 W vs 700 W: report clocks (`nvidia-smi -q -d CLOCK`)
   and whether the card throttled. Otherwise TFLOP/s is not comparable across
   runs.

Variants: H20-3e / NVL SKUs may differ in bandwidth or TDP. The probe script
records the exact `torch.cuda.get_device_name` and SM count so reports are
not mixed across SKUs.

## 8. Complete H20 Test Plan

Goals, in order:

1. Prove the Hopper path is actually selected (TMA + WGMMA, not Ampere MMA).
2. Pass correctness on the in-repo Hopper suite.
3. Measure TileLang vs SOTA on GEMM, FA, MLA, FP8, dequant.
4. Explain gaps with roofline + Nsight Compute, not just "slower".
5. Produce a reproducible JSON/markdown report.

### 8.1 Environment

```bash
# Hardware
nvidia-smi
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"

# Expected: compile capability (9, 0), name contains H20 (or Hopper SM90)

# Software (pin in the report)
# CUDA 12.4+ (12.8 preferred), driver matching
# PyTorch with CUDA 12.x, cuBLASLt
# tilelang: this checkout, target={"kind":"cuda","arch":"sm_90"}
# Optional SOTA: flash-attn>=2.6 (FA3 if available), flash-mla, triton,
#                nvidia-cutlass-dsl, deep_gemm

export TILELANG_DEFAULT_TARGET='{"kind":"cuda","arch":"sm_90"}'
export CUDA_VISIBLE_DEVICES=0
```

Build (see `.agents/skills/tilelang-build/SKILL.md`):

```bash
pip install -r requirements-dev.txt
pip install -e . -v --no-build-isolation
# or: cmake -S . -B build && cmake --build build -j$(nproc)
#      export PYTHONPATH=$(pwd):$PYTHONPATH
```

Lock clocks if the machine allows it (`nvidia-smi -lgc`), and note persistence
mode. Disable other jobs on the GPU.

### 8.2 Phase 0 — Probe and roofline

```bash
python benchmark/h20/run_h20_eval.py probe --out results/h20
```

Records: device name, SM count, memory, L2, compute capability, CUDA / PyTorch
/ tilelang versions, clocks, datasheet vs measured cuBLAS FP16/FP8 peak on
8192³.

Pass criteria: SM90, SM count ≈ 78 for H20, probe finishes, measured peak is
stored as `achieved_peak_fp16_tflops`.

### 8.3 Phase 1 — Hopper micro-correctness (ISA path)

These tests exist. The harness runs them as a suite.

| Area | Tests |
| ---- | ----- |
| TMA load/store | `testing/python/language/test_tilelang_language_tma_copy.py`, `tma_1d.py`, `tma_store.py`, `tma_gather_scatter.py` |
| TMA cluster | `testing/python/cuda/test_tma_multicast_demo.py`, `test_tma_dsmem.py`, `testing/python/language/test_tilelang_language_cluster.py` |
| WGMMA | `testing/python/language/test_tilelang_language_wgmma_gemm.py` |
| GEMM | `testing/python/kernel/test_tilelang_kernel_gemm.py`, `test_tilelang_kernel_gemm_batched.py`, `test_tilelang_kernel_gemm_with_stride.py` |
| Pipeline / WS | `testing/python/language/test_tilelang_language_pipeline.py`, transform pipeline tests |
| Barriers | `testing/python/target/test_tilelang_alloc_barrier_target_guard.py` |
| Runtime TMA | `testing/python/runtime/test_tilelang_runtime_tma_validation.py` |
| FP8 | `testing/python/quantize/test_tilelang_quantize_fp8.py` |
| Sparse GEMM | `testing/python/tilelibrary/test_tilelang_tilelibrary_gemm_sp.py` |

```bash
python benchmark/h20/run_h20_eval.py correctness --suite hopper --out results/h20
```

**Source check (mandatory, not optional):** for one GEMM and one FA kernel,
dump `kernel.get_kernel_source()` and assert the SASS/CUDA contains
`wgmma.mma_async` (or the TileLang WGMMA template) and TMA / `cp.async.bulk`.
If you only see `mma.sync` / `ld.global`, the Hopper path did not fire
(usually `threads` not multiple of 128, `M < 64`, or `disable_tma`).

Pass criteria: suite green; Hopper ISA present in dumped source.

### 8.4 Phase 2 — Operator correctness (examples)

| Operator | Tests |
| -------- | ----- |
| GEMM | `examples/gemm/test_example_gemm.py` |
| Flash Attention | `examples/flash_attention/regression_example_flash_attention.py` and per-file tests |
| MLA | `examples/deepseek_mla/test_example_mla_decode.py` |
| DeepSeek V3.2 sparse MLA | `examples/deepseek_v32/test_tilelang_example_deepseek_v32.py` |
| NSA | `examples/deepseek_nsa/test_example_tilelang_nsa.py` |
| Dequant Hopper | `examples/dequantize_gemm/test_example_dequantize_gemm.py` |
| FP8 DeepGEMM-style | `examples/deepseek_deepgemm/test_example_deepgemm_fp8_2xAcc.py` |
| Convolution | `examples/convolution/test_example_convolution.py` |
| Block-sparse GEMM | `examples/blocksparse_gemm/test_example_blocksparse_gemm.py` |

```bash
python benchmark/h20/run_h20_eval.py correctness --suite examples --out results/h20
```

Tolerances: fp16/bf16 GEMM `atol=rtol=1e-2` (existing repo convention);
attention vs fp32 reference with the same; FP8/FP4 use the example's own
policy (do not tighten blindly).

### 8.5 Phase 3 — Performance vs SOTA

The harness implements GEMM and a compact FA comparison. Larger kernels reuse
in-repo scripts. Always report **latency, TFLOP/s or GB/s, % of measured
cuBLAS/FA peak, % of datasheet peak**.

#### 3A. Dense GEMM (primary)

Shapes (cover ridge, compute-bound, skinny, LLM-like):

| Tag | M | N | K | Notes |
| --- | - | - | - | ----- |
| micro | 256 | 256 | 256 | Near H20 ridge |
| mid | 1024 | 1024 | 1024 | Default example |
| large | 4096 | 4096 | 4096 | Compute-bound |
| square8k | 8192 | 8192 | 8192 | cuBLAS peak probe |
| k-sweep | 8192 | 8192 | 256…16384 | Matches `benchmark/matmul` |
| llm-qkv | 4096 | 12288 | 4096 | Hidden × 3H |
| llm-o | 4096 | 4096 | 4096 | Output proj |
| skinny-m | 64 | 4096 | 4096 | WGMMA M minimum |
| gemv | 1 | 4096 | 4096 | Memory-bound; MMA fallback likely |
| batched | B=8, 1024³ | | | `test_tilelang_kernel_gemm_batched.py` |

Dtypes: fp16, bf16, fp8e4m3 (if baseline available). Layouts: NN and NT
(NT is the WGMMA-friendly / cuBLAS common case).

Baselines:

1. `torch.matmul` / `torch.nn.functional.linear` (cuBLASLt)
2. Triton `tl.dot` if `triton` imports
3. CUTLASS via `nvidia-cutlass-dsl` or a CUTLASS profiler binary, if present
4. TileLang default config (128×128×64, threads=128, stages=3)
5. TileLang autotune (`benchmark/matmul/benchmark_matmul.py`) — overnight,
   not in the smoke run

```bash
python benchmark/h20/run_h20_eval.py gemm --out results/h20
python benchmark/h20/run_h20_eval.py gemm --preset full --out results/h20
```

Full autotune (separate, long):

```bash
cd benchmark/matmul
python benchmark_matmul.py   # records best config; do not use H800 README numbers
```

#### 3B. Flash Attention

Configs:

| Tag | B | H | S | D | Causal | Notes |
| --- | - | - | - | - | ------ | ----- |
| prefill-2k | 4 | 32 | 2048 | 128 | Y/N | Compute-ish |
| prefill-4k | 2 | 32 | 4096 | 128 | Y | |
| prefill-8k | 1 | 32 | 8192 | 128 | Y | |
| gqa | 4 | q=32,kv=8 | 2048 | 128 | Y | `example_gqa_fwd_bshd.py` |
| decode | 32 | 32 | q=1, kv=2048/8192 | 128 | Y | Memory-bound |
| varlen | mixed S | 32 | — | 128 | Y | `example_mha_fwd_varlen.py` |

Baselines: `torch.nn.functional.scaled_dot_product_attention`, FlashAttention-2
(`flash_attn`), FlashAttention-3 if installed, cuDNN SDPA (often the torch
backend).

```bash
python benchmark/h20/run_h20_eval.py attention --out results/h20
# full in-repo examples
python examples/flash_attention/example_mha_fwd_bshd.py
```

#### 3C. MLA decode (must-run on H20)

H20 is an inference SKU; MLA is the kernel that should look *best* relative
to H100.

Use `examples/deepseek_mla/benchmark_mla.py` and
`example_mla_decode.py` / `example_mla_decode_ws.py`.

| B | s_q | kv_len | h_q | d / dv |
| - | --- | ------ | --- | ------ |
| 16/32/64/128 | 1 | 1024, 2048, 4096, 8192 | 16 or 128 | 576 / 512 |

Baselines: FlashMLA (`flash_mla`), FlashInfer MLA, Triton MLA
(`benchmark_mla.py` already wires several).

#### 3D. SGLang hot-path (must-run if the goal is serving)

`python benchmark/h20/run_h20_eval.py sglang` times in-repo TileLang kernels
against the libraries SGLang dispatches on H20: FA3 (`sgl_kernel.flash_attn`),
paged FlashMLA / FlashInfer MLA (`page_size=64`), and DeepGEMM blockwise FP8
(plus flashinfer swapAB when M < 32). Shapes are Llama-3.1 / Qwen / DeepSeek-V3
serving sizes, including the published H20 `1×4096×1024` FP8 decode point.

This is not an sglang server and does not cover paged FA3, CUDA graphs, MoE,
GDN, or DSA. See [h20_operator_comparison.md](h20_operator_comparison.md) §1.1.

#### 3E. FP8 GEMM and Hopper dequant

- `benchmark/matmul_fp8/benchmark_matmul.py` vs `torch._scaled_mm` / DeepGEMM
- `examples/dequantize_gemm/example_dequant_gemm_fp4_hopper.py`
- `examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py`
- `examples/deepseek_deepgemm/example_deepgemm_fp8_2xAcc.py`

#### 3F. Optional / secondary

Sparse 2:4 GEMM, NSA, DSA/HISA, convolution, Mamba2
(`benchmark/mamba2/`). Run after 3A–3D; do not block the first report.

### 8.6 Phase 4 — Nsight Compute (explain the gaps)

For every kernel that is >10% behind its SOTA baseline, take one NCU report
on the **same** shape.

```bash
ncu --set full --target-processes all \
    --kernel-name-base demangled \
    -o results/h20/ncu_gemm_4096 \
    python benchmark/h20/run_h20_eval.py gemm --preset ncu --out results/h20
```

Minimum counters:

| Counter | What it tells you on H20 |
| ------- | ------------------------ |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | Compute saturation vs 78 SMs |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | HBM saturation (should be high on decode) |
| `gpu__compute_memory_throughput.avg.pct_of_peak` | Overall roofline position |
| WGMMA issue / pipe busy | Did WGMMA actually run, and is it starved? |
| TMA / `l1tex__data_pipe_ls_wavefronts` | TMA vs SIMT fallback |
| `launch__registers_per_thread`, `launch__shared_mem_per_block_dynamic` | Occupancy |
| `smsp__warps_issue_stalled_*` | Barrier / mbarrier / short scoreboard |
| `lts__t_sectors_srcunit_tex_lookup_hit` | L2 hit (rasterization) |

Interpret against Section 7: a large GEMM that is compute-bound but far below
measured cuBLAS peak is a TileLang codegen/schedule problem. A decode kernel
that is memory-bound and close to FlashMLA is a success even if TFLOP/s looks
"low" versus H100 blogs.

### 8.7 Phase 5 — Autotune transfer study

This is H20-specific and easy to skip; do not skip it.

1. Take the published H800 winning configs from `benchmark/matmul/README.md`
   (and any H100 FA/MLA configs in examples).
2. Run them unchanged on H20.
3. Autotune the same search space on H20.
4. Report `H800_config_on_H20 / H20_autotuned` for each shape.

Expected: H800 configs are decent for large compute-bound GEMM and poor for
small / skinny / decode. That validates the ridge-point argument.

Search space to start from (`benchmark/matmul/benchmark_matmul.py`):

```text
block_M, block_N ∈ {64, 128, 256}
block_K ∈ {32, 64}
num_stages ∈ {0, 1, 2, 3}
thread_num ∈ {128, 256}          # 128 required for single-WG WGMMA
policy = Square
enable_rasteration ∈ {True, False}
```

Add `thread_num=384` (3 warpgroups) only if register pressure allows; H20's
lower compute makes extra warps less free than on H100.

### 8.8 Phase 6 — Numerical policy

| Kernel | Reference | atol / rtol |
| ------ | --------- | ----------- |
| fp16/bf16 GEMM | `torch.matmul` fp32 accum or fp16 | 1e-2 / 1e-2 |
| fp8 GEMM | fp32 reference, per-tensor scale | example-local |
| FA | fp32 SDPA | 1e-2 / 1e-2, or max-rel on output |
| MLA | fp32 reference in `torch_refs.py` | example-local |
| Dequant | dequant-then-matmul fp32 | example-local |

Also run one **bitwise / determinism** check: same inputs twice, same kernel,
`torch.equal` after warmup (FA softmax is not bitwise vs PyTorch; GEMM vs
itself should be).

### 8.9 Phase 7 — Smoke vs nightly

| Cadence | What | Time (order of) |
| ------- | ---- | --------------- |
| Smoke (every commit on H20 CI, if any) | `probe` + `correctness --suite hopper` + `gemm --preset smoke` + `attention --preset smoke` | minutes |
| Nightly | smoke + examples suite + gemm/attention full + `sglang --preset full` | tens of minutes |
| Weekly | autotune GEMM/FA + NCU on regressions + dequant/FP8 + Phase 5 | hours |

### 8.10 Pass / fail gates

A run is **green** when:

1. Probe is SM90; Hopper ISA is in dumped GEMM/FA source.
2. Hopper + examples correctness suites pass.
3. TileLang fp16 GEMM ≥ **90%** of cuBLAS on 4096³ and 8192³
   (compute-bound). Below 80% is a P0 performance bug.
4. TileLang FA prefill ≥ **80%** of the best available of {FA3, FA2, cuDNN}.
5. TileLang MLA decode ≥ **85%** of FlashMLA when FlashMLA is installed;
   otherwise beat FlashInfer / Triton and record the gap.
6. `sglang` suite: FA3 prefill ≥ **80%** of sgl-kernel varlen; paged MLA ≥
   **85%** of FlashMLA/FlashInfer; FP8 prefill ≥ **85%** of DeepGEMM. Decode
   FP8 `1×4096×1024` is recorded against the public 1.42× TileLang-vs-DeepGEMM
   figure (this repo pads M to 64; SGLang's wrapper has swapAB).
7. No correctness regression vs the previous nightly JSON.

These percentages are **starting gates** for H20, not H100 slogans. Adjust
after the first measured cuBLAS peak is known. If measured peak is far above
the 148 TFLOP/s datasheet, quote both.

## 9. How to Run the Harness

```bash
# 0. environment
python benchmark/h20/run_h20_eval.py probe --out results/h20

# 1. correctness (pytest subsets)
python benchmark/h20/run_h20_eval.py correctness --suite hopper --out results/h20
python benchmark/h20/run_h20_eval.py correctness --suite examples --out results/h20

# 2. SOTA comparisons implemented in the harness
python benchmark/h20/run_h20_eval.py gemm --preset full --out results/h20
python benchmark/h20/run_h20_eval.py attention --preset full --out results/h20

# 2b. SGLang hot-path (FA3 / FlashMLA / FlashInfer / DeepGEMM)
python benchmark/h20/run_h20_eval.py sglang --preset full --out results/h20

# 3. one-shot
python benchmark/h20/run_h20_eval.py all --out results/h20
```

Outputs under `--out`:

```text
results/h20/probe.json
results/h20/correctness_hopper.json
results/h20/gemm.json
results/h20/attention.json
results/h20/sglang_hotpath.json
results/h20/sglang_backends.json
results/h20/report.md
```

`report.md` is the artifact to attach to a PR or nightly.

## 10. Mapping: plan → existing repo assets

| Plan item | Already in tree |
| --------- | --------------- |
| Hopper TMA/WGMMA tests | `testing/python/language/test_tilelang_language_tma_*.py`, `*_wgmma_gemm.py` |
| Cluster / DSMEM | `testing/python/cuda/test_tma_multicast_demo.py`, `test_tma_dsmem.py` |
| GEMM correctness | `testing/python/kernel/test_tilelang_kernel_gemm*.py` |
| GEMM bench + autotune | `benchmark/matmul/`, `examples/gemm/example_gemm_autotune.py` |
| FP8 bench | `benchmark/matmul_fp8/` |
| FA kernels | `examples/flash_attention/` |
| MLA + FlashMLA bench | `examples/deepseek_mla/benchmark_mla.py` |
| Profiler | `tilelang/profiler/do_bench` (event / cupti / cudagraph) |
| Target gate | `tilelang.testing.requires_cuda_compute_version_ge(9, 0)` |

The harness does not replace those scripts. It standardizes **H20 probe +
SOTA tables + a single report**, and points at the existing suites for
breadth.

## 11. Implementation Notes for Readers of the Code

- Hopper detection: `src/cuda/target_utils.cc` `TargetIsHopper` and Python
  `tilelang.contrib.nvcc` compute version. Tests use
  `requires_cuda_compute_version_ge(9, 0)`.
- WGMMA can be disabled with pass config `tl.disable_wgmma` — do not leave
  this on during H20 perf runs.
- Warp specialization can be disabled with `tl.disable_warp_specialized`.
  A/B this on H20; WS is not always a win when compute is scarce.
- `T.copy(..., disable_tma=True)` forces the Ampere-style path; use it only
  as a control experiment.
- Compile with `target={"kind": "cuda", "arch": "sm_90"}`. A bare `"cuda"`
  target should auto-detect from PyTorch, but pinning avoids silent
  `sm_80` fatbins.

## 12. References in This Repo

- Compilation overview: `docs/get_started/overview.md`
- GEMM level-2 tutorial: `docs/deeplearning_operators/matmul.md`
- Hopper MLA writeup: `docs/deeplearning_operators/deepseek_mla.md`
- Cluster TMA: `docs/programming_guides/cluster_tma.md`
- Pipeline annotations: `docs/programming_guides/software_pipeline.md`
- Fence proxy: `docs/compiler_internals/inject_fence_proxy.md`
- CUDA pipeline: `tilelang/cuda/pipeline.py`
- WGMMA select: `src/cuda/op/gemm.cc`, `tilelang/cuda/op/gemm/gemm_wgmma.py`
- TMA lower: `src/cuda/op/copy.cc`
- WS pass: `src/cuda/transform/producer_consumer_ws.cc`
