# Introduction

Embodied AI Workloads measures the linear algebra that autonomous robots run, on real hardware, across CPU and accelerator backends.

## The workloads

| Workload | What it is | Typical rate | Linear algebra |
|---|---|---|---|
| Policy and perception inference | a transformer encoder block, and a decoder step with a KV cache | 10–30 Hz | gemm (encoder, prefill), gemv (decode), softmax, normalization |
| Model predictive control | one QP or Riccati step per control cycle | 100 Hz–1 kHz | small dense LU and Cholesky |
| State estimation | an EKF/UKF update, or a VIO sliding-window update | 100–400 Hz | small dense Cholesky and QR, Schur complements |
| Pose-graph optimization | one SLAM back-end solve | 1–10 Hz | sparse Cholesky |

Each workload is sized as embodied AI uses it: batch size 1, small to medium matrices, and a latency budget set by its loop rate.

## What is measured

- **Latency:** p50, p99 and max per update, after warm-up, over a fixed and recorded number of updates.
- **Energy:** joules per update, and average power at the workload's rate, from the board's power monitors or an external meter.
- **Memory:** the working set, and where the hardware exposes it, on-chip memory occupancy and reuse.
- **Precision:** the error against a high-precision reference, for each number format tried.

Every result records the machine, backend, power mode, clocks, compiler and flags, library versions, number formats, and the commit and command that produced it.

## Where it fits

These are operator-level workloads, not mission capability measurements: they close no control loop and score no mission.

| Repository | Role |
|---|---|
| [MTL5](https://github.com/stillwater-sc/mtl5) | The linear algebra library and its backends. The device operations these workloads need are added there. |
| [synapse](https://github.com/branes-ai/synapse) | The tensor-graph engine on MTL5: the transformer stage, its kernels, its quantization schemes and its memory planner. The mission stacks use it directly; this suite runs its transformer experiments on it. |
| Embodied AI Workloads | The workloads, the runner, the measurements and the results. |
| [graphs](https://github.com/branes-ai/graphs) | Models how a network maps onto hardware. Its workload-level validation compares its predictions with the measurements here. |
| [mission-capability](https://github.com/branes-ai/mission-capability) | Mission capability cards. A measured latency distribution from here can be one input to a card. |
