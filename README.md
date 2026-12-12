# embodied-ai-workloads

The linear-algebra workloads of embodied AI, measured on real hardware across CPU and accelerator backends.

An autonomous robot runs a few kinds of linear algebra, each at a rate its loop sets:

| Workload | What it is | Typical rate | Linear algebra |
|---|---|---|---|
| Policy and perception inference | a transformer encoder block, and a decoder step with a KV cache | 10–30 Hz | gemm (encoder, prefill), gemv (decode), softmax, normalization |
| Model predictive control | one QP or Riccati step per control cycle | 100 Hz–1 kHz | small dense LU and Cholesky |
| State estimation | an EKF/UKF update, or a VIO sliding-window update | 100–400 Hz | small dense Cholesky and QR, Schur complements |
| Pose-graph optimization | one SLAM back-end solve | 1–10 Hz | sparse Cholesky |

This repository implements each workload once, on [MTL5](https://github.com/stillwater-sc/mtl5) (the transformer on [synapse](https://github.com/branes-ai/synapse), which is built on MTL5), and runs it on every machine and backend MTL5 supports: the CPU builds, CUDA, HIP, Metal, Vulkan, and the KPU. For each run it reports:

- **latency:** p50, p99 and max per update, after warm-up;
- **energy:** joules per update, and average power at the workload's rate;
- **memory:** the working set, and where the hardware exposes it, on-chip memory occupancy and reuse;
- **precision:** the error against a high-precision reference, for each number format tried.

## What this repository is, and is not

These are **operator-level workloads**, sized as embodied AI uses them: batch size 1, small to medium matrices, and a latency budget. They are not mission capability measurements. They close no control loop and score no mission. The table below shows how they relate to the other repositories.

| Repository | Role |
|---|---|
| [MTL5](https://github.com/stillwater-sc/mtl5) | The linear algebra library and its backends. The device operations these workloads need, such as batched gemm, softmax and normalization, are added there. |
| [synapse](https://github.com/branes-ai/synapse) | The tensor-graph engine on MTL5: the transformer stage, its kernels, its quantization schemes and its memory planner. The mission stacks use it directly; this suite runs its transformer experiments on it. |
| **embodied-ai-workloads** | The workloads, the runner, the measurements and the results. |
| graphs (private) | Models how a network maps onto hardware. Its workload-level validation compares its predictions with the measurements here. |
| [mission-capability](https://github.com/branes-ai/mission-capability) | Mission capability cards. A measured latency distribution from here can be one input to a card. |

## Layout

| Folder | Contents |
|---|---|
| [`runner/`](runner) | the C++ runner every workload uses: warm-up, timing, the memory spaces, the result JSON |
| [`workloads/`](workloads) | one folder per workload, each building `eaw-<workload>` |
| [`power/`](power) | power sampling, and `run.py`, which runs a workload and saves its result |
| [`results/`](results) | published results, one folder per machine and session |
| [`scripts/`](scripts) | `results_page.py`, which validates the results and writes the results page |
| [`docs/`](docs) | the documentation site, the [plan](docs/plan/workload-suite/README.md), and [how to run the workloads](docs/getting-started/running.md) |

## Status

Phase 0, the harness ([#3](https://github.com/branes-ai/embodied-ai-workloads/issues/3)): one workload, `eaw-gemm`, to prove the pipeline from a run to the published page. The [plan](docs/plan/workload-suite/README.md) lists the phases.

## License

MIT, see [LICENSE](LICENSE).
