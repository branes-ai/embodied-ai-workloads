---
status: in-progress
---
# Plan: the embodied AI workload suite

## Goal

Measure the linear algebra that autonomous robots run on the hardware they run it on, and say which machine and backend runs each workload best at its loop rate: fastest, at the lowest energy, and in the smallest memory.

The suite covers four workloads. Three are implemented here on [MTL5](https://github.com/stillwater-sc/mtl5). The transformer comes from [synapse](https://github.com/branes-ai/synapse), the stack's tensor-graph engine. Each is run on every machine and backend MTL5 supports. The results are meant for people building embodied AI systems. They should answer questions like "can this board run a 1 kHz MPC loop, and at what power?" or "does a ViT encoder block run faster on this GPU than on its CPU at batch size 1?".

## What this plan does not do

- **Mission capability.** No workload closes a control loop or scores a mission. That is [mission-capability](https://github.com/branes-ai/mission-capability)'s job; it can use a latency distribution measured here as an input. The pipeline view (phase 7) lays the workloads out as a drone's pipeline, but it scores no mission either: it publishes each stage's latency and energy, which mission-capability's energy and endurance model reads, with its stage names and rates.
- **Comparison with inference engines.** TensorRT, MLX, ONNX Runtime and llama.cpp are not benchmarked. Where a vendor stack runs the same transformer block, its time is recorded as the machine's ceiling, so a reader can see how far the MTL5 implementation is from it.
- **Transformer stages.** The reusable transformer stage, its kernels and its quantization schemes live in synapse, where the mission stacks already get them. This suite builds on synapse and runs the experiments: the quantization sweeps, the scheme comparisons and the design-space exploration. See [The transformer: synapse](#the-transformer-synapse).
- **Hardware models.** graphs (a private repository) models how a workload maps onto hardware. This suite provides the measurements its models are checked against.

## The workloads

Every workload runs at batch size 1. The sizes below are where real systems sit, not a fixed set. Each size parameter is swept on its own, with the others held at their middle value, and past the point where the workload misses its loop rate or its accuracy target. That shows what failure looks like, and where it starts, on each machine: a missed deadline, a p99 that grows faster than the median, or an error that leaves its tolerance.

| Workload | Sizes | Loop rate | Linear algebra |
|---|---|---|---|
| **MPC step** | quadrotor model (12 states, 4 inputs), horizon N = 10, 20, 50; condensed QP (40–200 unknowns) and Riccati recursion | 100 Hz–1 kHz | small dense LU and Cholesky, gemv, triangular solves |
| **State estimation** | error-state EKF (15 states); MSCKF-style VIO update with a window of 10 poses (75 states) and 50–200 feature measurements | 100–400 Hz | small dense Cholesky and QR, Schur complement, gemm |
| **Transformer stage** | synapse's ViT encoder block at d_model = 256, 384, 768 (heads 4, 6, 12; FFN 4·d_model), sequence 64 to 197 (ViT at 224², 16² patches, plus the class token); its decoder step with a KV cache of 64 to 512 tokens; each in every quantization scheme synapse has | 10–30 Hz | quantized gemm (encoder, prefill), quantized gemv (decode step), attention per head, softmax, layer norm, GELU |
| **Pose-graph solve** | 6-DoF pose graphs of 1k, 5k and 10k poses, one Gauss-Newton step | 1–10 Hz | sparse Cholesky (supernodal), sparse matrix assembly |

The MPC and estimation workloads already run on every MTL5 backend, since they need only dense LU, Cholesky, gemm and gemv. The transformer runs on the CPU today, since synapse does; on a GPU it needs device operations in MTL5 and synapse's dispatch onto them (see [Prerequisites](#prerequisites)). The pose-graph solve runs on the CPU only, since MTL5 has no sparse factorization on a device.

## The transformer: synapse

[synapse](https://github.com/branes-ai/synapse) is the Branes.AI tensor-graph engine. It is header-only, built on MTL5, and it already has the parts a transformer stage is made of:
- **Models:** a llama decoder (decode, and batched prefill) with grouped-query attention over an F16 KV cache (`models/llama.hpp`), and a SigLIP ViT image encoder (`models/clip.hpp`), both loaded from GGUF files.
- **Kernels:** fused quantized gemv and gemm that unpack the weight blocks in-register through MTL5's `block_matrix_view`, attention, layer norm, RMS norm and the element-wise operations.
- **Quantization schemes:** F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K.
- **A static memory planner:** every activation and scratch tensor gets a fixed offset in one arena before the first run, so a graph's whole working set is known exactly.

The work divides this way:

| | synapse | this suite |
|---|---|---|---|
| **Owns** | the transformer stage, its kernels, its quantization schemes, the memory planner | the experiments, the measurements and the results |
| **Adds** | new quantization schemes; dispatch onto MTL5's device operations; arena placement in a backend's memory spaces | quantization sweeps (a scheme per weight class, the KV-cache format), scheme comparisons, and the design-space sweeps of d_model, heads, sequence length, scheme, backend and memory space |
| **Used by** | the mission stacks, through the platform tier | robot builders reading the results, graphs, mission-capability |

So an improvement made for the experiments, such as a new scheme or a faster kernel, lands in synapse, and the mission stacks get it without depending on this suite.

**The models.** Latency, energy and memory depend on the shapes, not the weights, so the design-space sweeps use synthetic GGUF files with random weights at each shape, written with GGUF's own writer (synapse's reader is validated against it). The precision of each scheme is measured on released models, such as SmolVLM's SigLIP encoder, against the same model in F32: cosine similarity of the encoder's embeddings, and the KL divergence of the decoder's next-token distribution.

## The machines and backends

| Machine | CPU | Accelerator | MTL5 backends |
|---|---|---|---|
| i7-12700K | Alder Lake, 8P + 4E | — | CPU (native, native-fast, BLAS) |
| Jetson Orin | 6× Cortex-A78AE | Ampere GPU | CPU, CUDA |
| Mac mini M2 | 4P + 4E | Apple GPU (no f64) | CPU, Metal |
| Arduino Ventuno Q, IQ-8275 EVK | Dragonwing IQ-8275 (QCS8275) | Adreno 623 (no f64) | CPU, Vulkan |
| Ryzen 9 8945HS | Zen 4, 8 cores | Radeon 780M | CPU (Windows); HIP when ROCm supports the part |
| a cloud NVIDIA or AMD server | | discrete GPU | CUDA, HIP |
| the KPU | | | once MTL5's `domain_flow` runtime exists |

Every workload is run in each memory space the backend offers (host, device, shared, and host with copies), as MTL5's `mtl5_bench` does for its kernels. On unified-memory parts, the shared space is the realistic one.

## What is measured

| Metric | How | Notes |
|---|---|---|---|
| **Latency** | p50, p90, p99 and max per update, after warm-up, over a fixed and recorded number of updates | wall clock, including any copies the memory space needs |
| **Energy** | joules per update, and average power at the loop rate | see [Energy](#energy) |
| **Memory** | working set (operands, workspace, KV cache), peak device allocation | from the allocator, not the OS; for the transformer, synapse's arena size, plus the weights in their scheme |
| **On-chip occupancy and reuse** | only where the backend lets MTL5 control or observe it: MTL5's own Vulkan shaders, and the KPU | the vendor libraries (cuBLAS, MPS, rocBLAS) choose their own tiling and do not report it; for them, graphs' model is the estimate |
| **Precision** | error of the result against a long-double or double-double reference, per number format; for the transformer, per quantization scheme against F32 | f64 and f32; f16 and bf16 on the CPU builds whose compiler has them (no MTL5 device backend computes in them); posits and other formats on the CPU builds; synapse's schemes for the transformer; no integer formats for state estimation and control (decision 10) |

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
  workloads/        one folder per workload: the C++ implementation on MTL5 (on synapse for the transformer), its reference, its sizes
  models/           the scripts that write the synthetic GGUF files for the transformer sweeps
  runner/           the C++ driver: warm-up, timing, the memory spaces, the result JSON
  power/            power sampling (adapted from mission-capability's bench/power.py)
  results/          published results, one folder per machine and session
  docs/             the documentation site, and this plan
```

- **MTL5 and synapse** come in through CMake `FetchContent` at pinned commits, as synapse itself takes MTL5, so a result names exactly the libraries it measured. The build options pick the backends (`MTL5_WITH_CUDA`, `MTL5_WITH_METAL`, `MTL5_WITH_VULKAN`, `MTL5_WITH_HIP`).
- **Number formats beyond IEEE** (posits and others) come from [Universal](https://github.com/stillwater-sc/universal), in this repo only. MTL5 stays free of Universal, as it is today.
- **The reference** for each workload is computed in a higher precision on the host, as MTL5's own tests do.

## Prerequisites

For the transformer on a GPU, two pieces of work come first, in two repositories.

**In MTL5,** these operations on each device backend. Each is a general linear algebra operation, so it belongs in MTL5 and is filed there as an issue:

1. **Batched and strided gemm:** one call for all heads of an attention layer. Without it, every head is a separate small call, and launch overhead dominates at d_head = 64.
2. **Row-wise softmax,** with the max subtracted, in f32 and f16.
3. **Layer norm and RMS norm.**
4. **Fused element-wise operations:** bias add, GELU or SiLU, and the residual add, applied to a gemm's result on the device.
5. **Device reductions:** the row max and the row sum the above need.
6. **Quantized gemv and gemm on the device:** the `block_matrix_view` products synapse uses on the CPU, with the block unpacking in the device kernel.

**In synapse,** filed there as issues:
1. **Dispatch onto MTL5's device operations:** a graph session that runs its nodes on a backend, not only on the host.
2. **Arena placement:** the memory planner's arena in the backend's device or shared memory, so a whole stage runs without a copy between nodes.

Without these, a transformer stage on a GPU would run its softmax and normalization on the host, with a synchronization and often a copy for each. The numbers would then measure the missing kernels, not the hardware.

## Phases

| Phase | What | Done when | Issue |
|---|---|---|---|
| **0. The harness** | the runner, MTL5 through FetchContent, the result JSON, power sampling on the Jetson and on x86 | a trivial workload (one gemm) produces a valid result file on two machines | [#3](https://github.com/branes-ai/embodied-ai-workloads/issues/3) |
| **1. Estimation, then MPC** | state estimation first, then the MPC step, on every machine and backend available | the results page shows latency and energy for both, on at least the i7, the Jetson, the Mac mini and one Adreno board | [#4](https://github.com/branes-ai/embodied-ai-workloads/issues/4) |
| **2. The transformer on the CPU** | synapse's encoder block and decoder step; the quantization sweeps and the design-space sweeps, on every machine's CPU | the results page shows latency, energy, memory and precision for every scheme, on the CPU of every machine | [#5](https://github.com/branes-ai/embodied-ai-workloads/issues/5) |
| **3. Device operations** | the prerequisites above, in MTL5 and synapse | each is merged with its tests, on CUDA, Metal and Vulkan at least | [#6](https://github.com/branes-ai/embodied-ai-workloads/issues/6) |
| **4. The transformer on the GPUs** | phase 2's sweeps on every device backend and memory space | the results page shows both sides, against each machine's vendor-stack ceiling where one exists | [#7](https://github.com/branes-ai/embodied-ai-workloads/issues/7) |
| **5. The pose-graph solve** | the sparse workload, CPU builds only | results on the CPU of every machine | [#8](https://github.com/branes-ai/embodied-ai-workloads/issues/8) |
| **6. Comparison with graphs** | graphs' workload-level validation (its Hierarchy B) reads these results | graphs shows its estimate beside each measurement | [#9](https://github.com/branes-ai/embodied-ai-workloads/issues/9) |
| **7. The pipeline view** | a drone autonomy pipeline (ISR first), stage by stage at its loop rates: each stage's latency against its deadline, its compute time per second and its power at the mission rate, per machine and placement; composed from the stages' own results first, then measured with all stages running at once | the pipeline pages show every stage's latency and energy, and the concurrent run beside the composed totals, on the phase 1 machines | [#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47) |

Phase 1 comes first because its workloads run on today's backends, and state estimation leads it because it builds on existing work (mp-dsp's EKF benchmark, stillwater-sc/mp-dsp#227), so the first results can be published before any MTL5 work. The expected finding is that small dense problems run fastest on the CPU, and its size tells robot builders when offloading stops paying. Phase 2 needs no new work in MTL5 or synapse either, since synapse runs on the CPU today, so the quantization results come early. Phases 3 and 4 can overlap: the encoder block's gemms can be measured on a GPU as soon as batched and quantized gemm land.

## Risks

- **The GPU loses at these sizes.** MTL5's own results already show the Adreno 623 slower than four CPU cores on dense factorizations. That is a useful result here, not a failure, but the pages must say clearly which side won and why.
- **No f64 on the Apple and Adreno GPUs.** The estimation workloads are often written in double. They run there in f32 or in mixed precision, and the precision column shows what that costs.
- **Power measurement is uneven.** Only the Jetson has board-level monitors. No external meter is planned for now, so the x86 and Mac numbers are package-level only, the Adreno boards may have none, and every energy number is labelled with its source.
- **Prerequisites take longer than expected.** Phase 4 depends on work in MTL5 and synapse; phases 1, 2 and 5 do not, so the suite publishes results meanwhile.
- **synapse is young.** Its encoder handles one projector type (idefics3), and its quantized kernels are still being tuned. The suite pins a synapse commit per session, and a result names it, so a later synapse speed-up shows as a new session, not a changed old one.

## Decisions

Made on 2026-12-12:

1. **The first workload is state estimation,** then the MPC step.
2. **No external power meter for now.** Energy comes from each machine's own monitors, labelled with its source.
3. **Sizes are swept independently,** each past the point of failure, to measure what failure looks like.
4. **embodied-ai-schemas stays the one place for result formats.** The fields this suite needs are added there, so every repo and component marshals results the same way.
5. **The transformer stage lives in synapse,** not in this suite. Its kernels, quantization schemes and memory planner stay reusable by the mission stacks. This suite depends on synapse and owns the experiments and their results.

Made on 2026-12-15, for the pipeline view ([#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)):

6. **The ISR pipeline comes first,** since energy dominates its endurance and its stages are mostly this suite's workloads. Scout's first stages are not linear algebra, and already run in mission-capability.
7. **This suite publishes each stage's latency and energy,** and mission-capability's energy and endurance model reads them; the stage names and rates match its pipeline definitions.
8. **The record of a pipeline result** (its stages, rates, sizes and the results it is composed from) goes in embodied-ai-schemas. The composed view needs none: it is computed from the stage results when the pages are written.

Made on 2026-12-18, with the half formats ([#4](https://github.com/branes-ai/embodied-ai-workloads/issues/4)):

9. **f16 and bf16 run on the host only,** in builds whose compiler has C++23's `std::float16_t` and `std::bfloat16_t` (GCC 13 or later): no MTL5 device backend computes in them. A run that fails its check in a half format writes no result; what flies is in [Running the workloads](../../getting-started/running.md#number-formats). The covariance filters (ESKF and MSCKF) fail in both formats, tracking's stacked form in f16 for range (its gate squares absolute coordinates); the MPC step's Riccati recursion flies at every horizon.
10. **State estimation and control get no integer format and no NPU placement.** The NPU runtimes here (Core ML on the Neural Engine, QNN on the Hexagon) run network graphs, in FP16 or in int8 with per-tensor scales fixed ahead of time, and have no Cholesky, triangular solve or QR in either; the filters already fail in 16-bit floating point, and int8 has less range and precision still. An int8 NPU could run only a control law with offline gains (a 4 × 12 product per step), and one invocation (213 to 350 µs) costs more than the product on the CPU. NPUs serve the perception stages.
11. **Each summary page opens with one figure that ranks the machines** ([#72](https://github.com/branes-ai/embodied-ai-workloads/issues/72)): for a pipeline stage, the largest size each f32 configuration holds within its budget against the power that takes at the stage's rate, with each machine's Pareto front highlighted and the ISR drone's size as the line below which a configuration is not viable; for GEMM, throughput against energy per FLOP, with what networks need at 60 Hz. The budget is the stage's share of its period, recorded per stage in the ISR pipeline in embodied-ai-schemas (`PipelineStage.share`), since an operator does not have the machine to itself; a selector shows 100%, 50%, 25% and 10% too. The shares are estimates until a concurrent run of the pipeline measures the contention a time share leaves out.
