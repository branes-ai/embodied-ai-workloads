---
status: draft
---
# Plan: the embodied AI workload suite

## Goal

Measure the linear algebra that autonomous robots run on the hardware they run it on, and say which machine and backend runs each workload best at its loop rate: fastest, at the lowest energy, and in the smallest memory.

The suite covers four workloads. Each is implemented once on [MTL5](https://github.com/stillwater-sc/mtl5) and run on every machine and backend MTL5 supports. The results are meant for people building embodied AI systems. They should answer questions like "can this board run a 1 kHz MPC loop, and at what power?" or "does a ViT encoder block run faster on this GPU than on its CPU at batch size 1?".

## What this plan does not do

- **Mission capability.** No workload closes a control loop or scores a mission. That is [mission-capability](https://github.com/branes-ai/mission-capability)'s job; it can use a latency distribution measured here as an input.
- **Comparison with inference engines.** TensorRT, MLX, ONNX Runtime and llama.cpp are not benchmarked. Where a vendor stack runs the same transformer block, its time is recorded as the machine's ceiling, so a reader can see how far the MTL5 implementation is from it.
- **Hardware models.** [graphs](https://github.com/branes-ai/graphs) models how a workload maps onto hardware. This suite provides the measurements its models are checked against.

## The workloads

Every workload runs at batch size 1. The sizes below are where real systems sit, not a fixed set. Each size parameter is swept on its own, with the others held at their middle value, and past the point where the workload misses its loop rate or its accuracy target. That shows what failure looks like, and where it starts, on each machine: a missed deadline, a p99 that grows faster than the median, or an error that leaves its tolerance.

| Workload | Sizes | Loop rate | Linear algebra |
|---|---|---|---|
| **MPC step** | quadrotor model (12 states, 4 inputs), horizon N = 10, 20, 50; condensed QP (40–200 unknowns) and Riccati recursion | 100 Hz–1 kHz | small dense LU and Cholesky, gemv, triangular solves |
| **State estimation** | error-state EKF (15 states); MSCKF-style VIO update with a window of 10 poses (75 states) and 50–200 feature measurements | 100–400 Hz | small dense Cholesky and QR, Schur complement, gemm |
| **Transformer block** | encoder block at d_model = 256, 384, 768 (heads 4, 6, 12; FFN 4·d_model), sequence 64 to 197 (ViT at 224², 16² patches, plus the class token); decoder step with a KV cache of 64 to 512 tokens | 10–30 Hz | gemm (encoder, prefill), gemv (decode step), batched gemm per head, softmax, layer norm, GELU |
| **Pose-graph solve** | 6-DoF pose graphs of 1k, 5k and 10k poses, one Gauss-Newton step | 1–10 Hz | sparse Cholesky (supernodal), sparse matrix assembly |

The MPC and estimation workloads already run on every MTL5 backend, since they need only dense LU, Cholesky, gemm and gemv. The transformer needs device operations MTL5 does not have yet (see [Prerequisites in MTL5](#prerequisites-in-mtl5)). The pose-graph solve runs on the CPU only, since MTL5 has no sparse factorization on a device.

## The machines and backends

| Machine | CPU | Accelerator | MTL5 backends |
|---|---|---|---|
| i7-12700K | Alder Lake, 8P + 4E | — | CPU (native, native-fast, BLAS) |
| Jetson Orin | 6× Cortex-A78AE | Ampere GPU | CPU, CUDA |
| Mac mini M2 | 4P + 4E | Apple GPU (no f64) | CPU, Metal |
| Arduino Ventuno Q, IQ-8275 EVK | QCS8300 | Adreno 623 (no f64) | CPU, Vulkan |
| Ryzen 9 8945HS | Zen 4, 8 cores | Radeon 780M | CPU (Windows); HIP when ROCm supports the part |
| a cloud NVIDIA or AMD server | | discrete GPU | CUDA, HIP |
| the KPU | | | once MTL5's `domain_flow` runtime exists |

Every workload is run in each memory space the backend offers (host, device, shared, and host with copies), as MTL5's `mtl5_bench` does for its kernels. On unified-memory parts, the shared space is the realistic one.

## What is measured

| Metric | How | Notes |
|---|---|---|
| **Latency** | p50, p90, p99 and max per update, after warm-up, over a fixed and recorded number of updates | wall clock, including any copies the memory space needs |
| **Energy** | joules per update, and average power at the loop rate | see [Energy](#energy) |
| **Memory** | working set (operands, workspace, KV cache), peak device allocation | from the allocator, not the OS |
| **On-chip occupancy and reuse** | only where the backend lets MTL5 control or observe it: MTL5's own Vulkan shaders, and the KPU | the vendor libraries (cuBLAS, MPS, rocBLAS) choose their own tiling and do not report it; for them, graphs' model is the estimate |
| **Precision** | error of the result against a long-double or double-double reference, per number format | f64, f32, f16 and bf16 where the backend has them; posits and other formats on the CPU builds |

Every result records the machine, backend, memory space, power mode, clocks and governor, compiler and flags, library and driver versions, number format, the MTL5 commit, this repo's commit, and the command that produced it.

### Energy

One update takes well under a millisecond for most of these workloads, and a board's power monitors sample every few milliseconds. So energy per update is measured as average power over a long run at a fixed rate, divided by the number of updates, with the idle power measured the same way and subtracted. Per-layer energy inside a transformer block is not measurable this way; graphs' model estimates it.

| Machine | Power source |
|---|---|
| Jetson Orin | on-module INA3221 monitors (mission-capability's `bench/power.py` already reads them) |
| x86 | Intel RAPL or AMD's equivalent: package power only, not the board |
| Mac mini M2 | `powermetrics`, which needs root |
| Adreno boards | to be determined; no root on either board today |
| any | an external USB-C or DC power meter, for board-level numbers: not bought for now |

## The result format

Results are JSON, one file per run, using `embodied_schemas.benchmarks` from [embodied-ai-schemas](https://github.com/branes-ai/embodied-ai-schemas), the stack's one place for shared data formats, so every repo marshals results the same way: `LatencyMetrics` (it has the percentiles), `PowerMetrics`, `MemoryMetrics`, `BenchmarkConditions` and `Reproducibility`. Two things it does not have yet are added there, not extended locally:
- **the error per number format,** since `AccuracyMetrics` is shaped for a dataset accuracy;
- **the backend and memory space,** as fields rather than free text.

mission-capability's harness reads the same schemas, so a card can cite a result from here directly.

## The repository

```text
embodied-ai-workloads/
  workloads/        one folder per workload: the C++ implementation on MTL5, its reference, its sizes
  runner/           the C++ driver: warm-up, timing, the memory spaces, the result JSON
  power/            power sampling (adapted from mission-capability's bench/power.py)
  results/          published results, one folder per machine and session
  docs/             the documentation site, and this plan
```

- **MTL5** comes in through CMake `FetchContent` at a pinned commit, so a result names exactly the library it measured. The build options pick the backends (`MTL5_WITH_CUDA`, `MTL5_WITH_METAL`, `MTL5_WITH_VULKAN`, `MTL5_WITH_HIP`).
- **Number formats beyond IEEE** (posits and others) come from [Universal](https://github.com/stillwater-sc/universal), in this repo only. MTL5 stays free of Universal, as it is today.
- **The reference** for each workload is computed in a higher precision on the host, as MTL5's own tests do.

## Prerequisites in MTL5

The transformer block needs these on each device backend. Each is a general linear algebra operation, so it belongs in MTL5 and is filed there as an issue:

1. **Batched and strided gemm:** one call for all heads of an attention layer. Without it, every head is a separate small call, and launch overhead dominates at d_head = 64.
2. **Row-wise softmax,** with the max subtracted, in f32 and f16.
3. **Layer norm and RMS norm.**
4. **Fused element-wise operations:** bias add, GELU or SiLU, and the residual add, applied to a gemm's result on the device.
5. **Device reductions:** the row max and the row sum the above need.

Without these, a transformer block on a GPU would run its softmax and normalization on the host, with a synchronization and often a copy for each. The numbers would then measure MTL5's missing kernels, not the hardware.

## Phases

| Phase | What | Done when |
|---|---|---|
| **0. The harness** | the runner, MTL5 through FetchContent, the result JSON, power sampling on the Jetson and on x86 | a trivial workload (one gemm) produces a valid result file on two machines |
| **1. Estimation, then MPC** | state estimation first, then the MPC step, on every machine and backend available | the results page shows latency and energy for both, on at least the i7, the Jetson, the Mac mini and one Adreno board |
| **2. MTL5 device operations** | the prerequisites above, in MTL5 | each is in MTL5 with its tests, on CUDA, Metal and Vulkan at least |
| **3. The transformer block** | the encoder block, then the decoder step with a KV cache | the results page shows both, against each machine's vendor-stack ceiling where one exists |
| **4. The pose-graph solve** | the sparse workload, CPU builds only | results on the CPU of every machine |
| **5. Comparison with graphs** | graphs' workload-level validation (its Hierarchy B) reads these results | graphs shows its estimate beside each measurement |

Phase 1 comes first because its workloads run on today's backends, and state estimation leads it because it builds on existing work (mp-dsp's EKF benchmark, stillwater-sc/mp-dsp#227), so the first results can be published before any MTL5 work. The expected finding is that small dense problems run fastest on the CPU, and its size tells robot builders when offloading stops paying. Phases 2 and 3 can overlap: the encoder block's gemms can be measured as soon as batched gemm lands.

## Risks

- **The GPU loses at these sizes.** MTL5's own results already show the Adreno 623 slower than four CPU cores on dense factorizations. That is a useful result here, not a failure, but the pages must say clearly which side won and why.
- **No f64 on the Apple and Adreno GPUs.** The estimation workloads are often written in double. They run there in f32 or in mixed precision, and the precision column shows what that costs.
- **Power measurement is uneven.** Only the Jetson has board-level monitors. No external meter is planned for now, so the x86 and Mac numbers are package-level only, the Adreno boards may have none, and every energy number is labelled with its source.
- **Prerequisites take longer than expected.** Phase 3 depends on MTL5 work; phase 1 and phase 4 do not, so the suite publishes results meanwhile.

## Decisions

Made on 2026-12-12:

1. **The first workload is state estimation,** then the MPC step.
2. **No external power meter for now.** Energy comes from each machine's own monitors, labelled with its source.
3. **Sizes are swept independently,** each past the point of failure, to measure what failure looks like.
4. **embodied-ai-schemas stays the one place for result formats.** The fields this suite needs are added there, so every repo and component marshals results the same way.
