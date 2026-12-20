---
sidebar:
  label: "Summary"
  group: "Pipeline: ISR drone"
---
# Pipeline: ISR drone

An intelligence, surveillance and reconnaissance (ISR) quadrotor's autonomy pipeline, stage by stage at its loop rates. Its endurance depends on the compute power: on a 2 kg airframe at about 300 W of flight power, going from 10 W to 40 W of compute costs flight time ([mission-capability](https://github.com/branes-ai/mission-capability)'s energy and endurance model). This view shows which stage takes the time and the power, and where each stage runs best (issue [#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)).

## The stages

| Stage | Rate | Deadline | Workload and size | Results |
|---|---|---|---|---|
| IMU propagation and update | 200 Hz | 5 ms | ESKF, 15 states, 32 landmarks | measured: [eskf](../eskf/README.md) |
| VIO update | 20 Hz | 50 ms | MSCKF, a window of 10 poses (75 states), 100 features | measured: [msckf](../msckf/README.md); qr in any format, schur in f64 only: schur in f32 can stop with P no longer positive definite |
| Detection | 10–30 Hz | 33.3–100 ms | synapse's ViT encoder block | not measured yet: phase 2 ([#5](https://github.com/branes-ai/embodied-ai-workloads/issues/5)), on the GPUs in phase 4 ([#7](https://github.com/branes-ai/embodied-ai-workloads/issues/7)) |
| Multi-target tracking | 20 Hz | 50 ms | 32 tracks, a 6-state constant-velocity KF each, Mahalanobis gating, greedy GNN | measured: [mtt](../mtt/README.md) |
| Mapping and loop closure | 1 Hz | 1000 ms | a pose-graph Gauss-Newton step | not measured yet: phase 5 ([#8](https://github.com/branes-ai/embodied-ai-workloads/issues/8)) |
| Control | 100 Hz | 10 ms | MPC step, 12 states and 4 inputs, horizon 20, condensed QP or Riccati recursion | measured: [mpc](../mpc/README.md) |

The stages before these (image capture, the ISP, feature detection and KLT tracking) are not linear algebra and are not measured here. A stage not measured yet adds nothing to the totals: every total on these pages is of the measured stages only (IMU, VIO, Track, Control).

## How the view is composed

- **The stages run stand-alone.** Each measured stage comes from its own workload's results at the stage's size: the newest run of each configuration (backend, CPU build, memory space, number format), in f64 or f32. The half formats are left out: the estimators fail in them, and whether control may run in f16 while the rest runs in f32 is a design choice not yet made. A run of the whole pipeline at once, with the stages contending for memory bandwidth, caches and clocks, is not measured yet ([#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)).
- **Placements.** `CPU`: each stage on its best CPU run. `device`: each stage on its best device run (a GPU backend; the host glue of a hybrid run is in its time). `best per stage`: each stage where it does best, shown only where it differs from both. The latency pages pick each stage's run of least median latency, the energy page its run of least energy, so the two can pick different runs.
- **The deadline** of a stage is its period, 1 / rate. A stage meets it when its p99 latency is within it.
- **Compute time per second** is each stage's mean latency times its rate: the time its executor is busy each second. Stages on one executor add up, so a total above 1000 ms per second cannot keep up on it.
- **Power at the mission rate** is each stage's energy per update above idle times its rate: what running it costs above standing still. It takes the energy of an update as independent of the rate, which a stand-alone run at full pace measures; idle time between updates, and the clocks a governor picks at a lower duty, can change it. It is labelled with its monitor's scope: `package`, `module` or `board`.
- **Copies between stages** on different executors are not counted: the state handed from stage to stage is a few hundred bytes.
- **The data:** every placement on these pages, with the runs it is composed from, is in [`results/pipelines/isr_quadrotor.json`](https://github.com/branes-ai/embodied-ai-workloads/blob/main/results/pipelines/isr_quadrotor.json), as embodied-ai-schemas `PipelineResult` records. The stages, their rates and their sizes are that repository's `isr_quadrotor` pipeline, and CI checks that they match.

## At a glance

Per machine and placement: the compute time per second and the deadlines missed with each stage on its fastest run, and the power at the mission rate with each stage on its run of least energy. [Latency](latency.md) and [Energy](energy.md) break them down by stage.

| Machine | Placement | Compute time per second | Deadlines missed | Power at the mission rate |
|---|---|---|---|---|
| IQ-8275 EVK | CPU | 122 ms | none | — |
| IQ-8275 EVK | device | 13661 ms | IMU, VIO, Track, Control | — |
| Jetson Orin Nano | CPU | 137 ms | none | 0.13 W (module) |
| Jetson Orin Nano | device | 2543 ms | IMU | 1.3 W (module), not reachable: IMU and VIO miss their deadlines; the stages need 3853 ms a second of the device |
| Jetson Orin Nano (fixed clocks) | CPU | 132 ms | none | 0.124 W (module) |
| Jetson Orin Nano (fixed clocks) | device | 1549 ms | none | 1.16 W (module), not reachable: the stages need 1549 ms a second of the device |
| Mac mini M2 | CPU | 46 ms | none | 0.191 W (package) |
| Mac mini M2 | device | 5353 ms | IMU, Control | 9.7 W (package), not reachable: IMU and Control miss their deadlines; the stages need 5353 ms a second of the device |
| Ventuno Q | CPU | 121 ms | none | 0.277 W (board) |
| Ventuno Q | device | 4543 ms | IMU, Track, Control | 4.16 W (board), not reachable: IMU and Track and Control miss their deadlines; the stages need 4652 ms a second of the device |
| Ventuno Q MCU | CPU | 71293 ms | IMU, VIO, Control | — |
| i7-12700K | CPU | 39.1 ms | none | 1.23 W (package) |

No power monitor was read on IQ-8275 EVK, so it has no power here.

Ventuno Q MCU has no power here: the board's only power monitor, the INA232 on its supply input, cannot resolve the microcontroller's draw (on a 20 s gemm the board read 8.52 W, against 8.66 W idle), so its results carry no power.

<!-- generated by scripts/results_page.py from results/: edit the script, not this page -->
