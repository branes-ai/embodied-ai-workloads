# 2026-12-15: the ISR pipeline view, and multi-target tracking as its third stage

## What was done

| PR | What |
|---|---|
| #46 | The MSCKF pages in the documentation map, so the sidebar orders them like the other classes |
| #48 | The ISR drone pipeline view: the ESKF and the MSCKF composed per machine and placement |
| #49 | The multi-target tracking workload (`eaw-mtt`), loop and stacked batching |
| #50 | `eaw-mtt` fails a run on the fraction of tracks off target, not on the RMSE |
| #51 | Data session `2026-12-15-mtt`: 900 results on all five machines |
| #52 | Tracking as the ISR pipeline's third measured stage |

Issue #47 tracks the pipeline view. The sweeps, their commits and their findings are
in [the session's log](2026-12-15-mtt.md).

## Decisions

- **Issue #47 (2026-12-15):**
  - The ISR pipeline first.
  - This suite publishes per-stage latency and energy. mission-capability's energy and
    endurance model reads them, with matching stage names and rates.
  - The pipeline record goes in embodied-ai-schemas.
- **The pipeline is composed, not run.** Each stage's runs are the stand-alone
  results at its size. Duty is the mean × the rate, the deadline is 1 / rate, and
  power is the energy above idle × the rate. The latency view picks the least p50,
  the energy view the least energy, and both only from runs with a p50 and a p99.
  A placement is not reachable when a stage's p99 misses its deadline, or the CPU or
  the device is busy more than 1000 ms a second.
- **The VIO stage flies schur only in f64**: schur in f32 can stop with P no longer
  positive definite.
- **The tracking workload** (the user's choices):
  - 3D constant velocity, 6 states per track.
  - Both batchings, selectable.
  - Gating plus greedy global nearest neighbour.
  - Targets swept, nominal 32.
- **Tracking was measured only after its data landed.** A measured stage without
  results leaves the pipeline with no placement, so #49 listed the stage as not
  measured, #51 published the data, and #52 made the stage measured.
- **#50's fix was rerun at 1024 targets only.** The 1024-target results are from
  d06b1d0, every other size from 08c2afb. The two commits differ only in the
  pass/fail check.
- CodeRabbit spend, on-demand reviews after the included allowance ran out:
  - #46: $0.50.
  - #48: $1.75.
  - #49: $2.50.
  - #50 and #52: included reviews, no findings.
  - #51: `@coderabbitai ignore`, at 900 files.

## Findings

- **The CPUs fly the three measured stages with room to spare.** Compute per second of
  flight and power at the mission rates:

  | Machine | Compute | Power |
  |---|---|---|
  | i7 | 37 ms | 1.16 W |
  | Mac mini | 43 ms | 0.18 W |
  | Ventuno | 115 ms | 0.27 W |
  | EVK | 116 ms | no monitor |
  | Jetson | 126 ms | 0.13 W |

- **No device placement keeps the IMU's 200 Hz**: an ESKF step on a device takes
  longer than its 5 ms period, since each of its small products is a device call. The Jetson's device
  placement needs 3539 ms a second of the device.
- **Tracking is call-bound on the GPUs:** 15.7 to 74 ms a frame at 32 targets,
  against 0.018 to 0.082 ms on the CPUs.

## Still open (issue #47)

- The pipeline record in embodied-ai-schemas, and mission-capability reading it.
- The detection, mapping and control stages, from their phases' workloads.
- In MTL5: a batched gemm, which would stack tracking's per-track updates and the
  IMU's small products.
