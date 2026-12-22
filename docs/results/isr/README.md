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
| Detection | 30 Hz (of 10–30) | 33.3 ms | SmolVLM-256M's image encoder, 12 blocks of d_model 768 over 1024 patches, f32 | measured: [encoder](../encoder/README.md); f32 only: a quantized scheme changes the model's weights |
| Multi-target tracking | 20 Hz | 50 ms | 32 tracks, a 6-state constant-velocity KF each, Mahalanobis gating, greedy GNN | measured: [mtt](../mtt/README.md) |
| Mapping and loop closure | 1 Hz | 1000 ms | a pose-graph Gauss-Newton step, 5000 poses | measured: [posegraph](../posegraph/README.md) |
| Control | 100 Hz | 10 ms | MPC step, 12 states and 4 inputs, horizon 20, condensed QP or Riccati recursion | measured: [mpc](../mpc/README.md) |

The stages before these (image capture, the ISP, feature detection and KLT tracking) are not linear algebra and are not measured here. A stage not measured yet adds nothing to the totals: every total on these pages is of the measured stages only (IMU, VIO, Detect, Track, Map, Control).

## How the view is composed

- **The stages run stand-alone.** Each measured stage comes from its own workload's results at the stage's size: the newest run of each configuration (backend, CPU build, memory space, number format), in f64 or f32. The half formats are left out: the estimators fail in them, and whether control may run in f16 while the rest runs in f32 is a design choice not yet made. A run of the whole pipeline at once, with the stages contending for memory bandwidth, caches and clocks, is not measured yet ([#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)).
- **Placements.** `CPU`: each stage on its best CPU run. `device`: each stage on its best device run (a GPU backend; the host glue of a hybrid run is in its time, and so are the host nodes of a shared-memory run), or on its CPU run where its workload has no device run on the machine (the pose graph runs on the CPU only). `best per stage`: each stage where it does best, shown only where it differs from both. The latency pages pick each stage's run of least median latency, the energy page its run of least energy, so the two can pick different runs.
- **The deadline** of a stage is its period, 1 / rate. A stage meets it when its p99 latency is within it.
- **Compute time per second** is each stage's mean latency times its rate: the time its executor is busy each second. Stages on one executor add up, so a total above 1000 ms per second cannot keep up on it.
- **Power at the mission rate** is each stage's energy per update above idle times its rate: what running it costs above standing still. It takes the energy of an update as independent of the rate, which a stand-alone run at full pace measures; idle time between updates, and the clocks a governor picks at a lower duty, can change it. It is labelled with its monitor's scope: `package`, `module` or `board`.
- **Copies between stages** on different executors are not counted: the state handed from stage to stage is a few hundred bytes.
- **The data:** every placement on these pages, with the runs it is composed from, is in [`results/pipelines/isr_quadrotor.json`](https://github.com/branes-ai/embodied-ai-workloads/blob/main/results/pipelines/isr_quadrotor.json), as embodied-ai-schemas `PipelineResult` records. The stages, their rates and their sizes are that repository's `isr_quadrotor` pipeline, and CI checks that they match.

## At a glance

Per machine and placement: the compute time per second and the deadlines missed with each stage on its fastest run, and the power at the mission rate with each stage on its run of least energy. [Latency](latency.md) and [Energy](energy.md) break them down by stage.

| Machine | Placement | Compute time per second | Deadlines missed | Power at the mission rate |
|---|---|---|---|---|
| IQ-8275 EVK | CPU | 775305 ms | Detect | — |
| IQ-8275 EVK | device | 788844 ms | IMU, VIO, Detect, Track, Control | — |
| Jetson Orin Nano | CPU | 717084 ms | Detect, Map | 2438 W (module), not reachable: Detect and Map miss their deadlines; the stages need 717171 ms a second of the CPU |
| Jetson Orin Nano | device | 62370 ms | IMU, Detect, Map | 183 W (module), not reachable: IMU and VIO and Detect and Map miss their deadlines; the stages need 1071 ms a second of the CPU; the stages need 62609 ms a second of the device |
| Jetson Orin Nano | best per stage | 59964 ms | Detect, Map | 182 W (module), not reachable: Detect and Map miss their deadlines; the stages need 1294 ms a second of the CPU; the stages need 58756 ms a second of the device |
| Mac mini M2 | CPU | 74067 ms | Detect | 1792 W (package), not reachable: Detect misses its deadline; the stages need 74070 ms a second of the CPU |
| Mac mini M2 | device | 17691 ms | IMU, Detect, Control | 210 W (package), not reachable: IMU and Detect and Control miss their deadlines; the stages need 17414 ms a second of the device |
| Mac mini M2 | best per stage | 12384 ms | Detect | 200 W (package), not reachable: Detect misses its deadline; the stages need 12061 ms a second of the device |
| Ventuno Q | CPU | 851173 ms | Detect | 5023 W (board), not reachable: Detect misses its deadline; the stages need 851190 ms a second of the CPU |
| Ventuno Q | device | 183779 ms | IMU, Detect, Track, Control | 556 W (board), not reachable: IMU and Detect and Track and Control miss their deadlines; the stages need 183709 ms a second of the device |
| Ventuno Q | best per stage | 179357 ms | Detect | 552 W (board), not reachable: Detect misses its deadline; the stages need 179057 ms a second of the device |
| i7-12700K | CPU | 41959 ms | Detect | 5791 W (package), not reachable: Detect misses its deadline; the stages need 41959 ms a second of the CPU |

## Detection across its rate range

Detection runs at 10–30 Hz; the totals above take 30 Hz. Per machine, each encoder's fastest run in f32, on the CPU or the GPU (a shared-memory GPU run counts), and the compute time per second it needs at each rate. A rate is held where the p99 fits in the period, and in the stage's share where it fits in 30% of it (embodied-ai-schemas' `isr_quadrotor`).

SmolVLM's vision tower is SigLIP-based: a vision-language encoder, not a detection model, so the stage is the cost of a detection-class backbone, without a detection head; how well it detects depends on the downstream task. The synthetic encoders are one block of the ViT-S/16 and ViT-B/16 sizes, as measured; their rate columns take 12 blocks, the depth of both, at 12 times the block's time: an estimate, not a run of the whole encoder.

| Machine | Encoder | Run | p50 | p99 | At 10 Hz | At 20 Hz | At 30 Hz | Highest rate held | In its share |
|---|---|---|---|---|---|---|---|---|---|
| IQ-8275 EVK | SmolVLM-256M image encoder (the stage) | cpu simd ×8 · host, f32 | 25849 ms | 25861 ms | 258222 ms (over 1000) | 516444 ms (over 1000) | 774665 ms (over 1000) | below 10 Hz | below 10 Hz |
| IQ-8275 EVK | ViT-S/16 size, the baseline: d_model 384, seq 197 | cpu simd ×8 · host, f32 | 50.6 ms | 62 ms | 6199 ms (over 1000) | 12397 ms (over 1000) | 18596 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| IQ-8275 EVK | ViT-B/16 size, the scaling experiment: d_model 768, seq 197 | cpu simd ×8 · host, f32 | 312 ms | 338 ms | 37658 ms (over 1000) | 75317 ms (over 1000) | 112975 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| Jetson Orin Nano | SmolVLM-256M image encoder (the stage) | cuda · shared, f32 | 1967 ms | 1971 ms | 19585 ms (over 1000) | 39171 ms (over 1000) | 58756 ms (over 1000) | below 10 Hz | below 10 Hz |
| Jetson Orin Nano | ViT-S/16 size, the baseline: d_model 384, seq 197 | cuda · shared, f32 | 12.7 ms | 22.8 ms | 1571 ms (over 1000) | 3143 ms (over 1000) | 4714 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| Jetson Orin Nano | ViT-B/16 size, the scaling experiment: d_model 768, seq 197 | cuda · shared, f32 | 26.1 ms | 28.1 ms | 3118 ms (over 1000) | 6237 ms (over 1000) | 9355 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| Mac mini M2 | SmolVLM-256M image encoder (the stage) | metal · shared, f32 | 402 ms | 404 ms | 4020 ms (over 1000) | 8041 ms (over 1000) | 12061 ms (over 1000) | below 10 Hz | below 10 Hz |
| Mac mini M2 | ViT-S/16 size, the baseline: d_model 384, seq 197 | metal · shared, f32 | 10.1 ms | 12.9 ms | 1221 ms (over 1000) | 2441 ms (over 1000) | 3662 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| Mac mini M2 | ViT-B/16 size, the scaling experiment: d_model 768, seq 197 | metal · shared, f32 | 14.1 ms | 16.9 ms | 1681 ms (over 1000) | 3362 ms (over 1000) | 5043 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| Ventuno Q | SmolVLM-256M image encoder (the stage) | vulkan · shared, f32 | 5951 ms | 6007 ms | 59686 ms (over 1000) | 119371 ms (over 1000) | 179057 ms (over 1000) | below 10 Hz | below 10 Hz |
| Ventuno Q | ViT-S/16 size, the baseline: d_model 384, seq 197 | cpu simd ×8 · host, f32 | 48.4 ms | 60.5 ms | 5939 ms (over 1000) | 11878 ms (over 1000) | 17817 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| Ventuno Q | ViT-B/16 size, the scaling experiment: d_model 768, seq 197 | vulkan · shared, f32 | 122 ms | 129 ms | 14504 ms (over 1000) | 29008 ms (over 1000) | 43512 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| i7-12700K | SmolVLM-256M image encoder (the stage) | cpu simd ×12 · host, f32 | 1388 ms | 1412 ms | 13957 ms (over 1000) | 27914 ms (over 1000) | 41871 ms (over 1000) | below 10 Hz | below 10 Hz |
| i7-12700K | ViT-S/16 size, the baseline: d_model 384, seq 197 | cpu simd ×12 · host, f32 | 3.48 ms | 3.97 ms | 426 ms | 853 ms | 1279 ms (over 1000) | 21 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |
| i7-12700K | ViT-B/16 size, the scaling experiment: d_model 768, seq 197 | cpu simd ×12 · host, f32 | 13.3 ms | 14.4 ms | 1592 ms (over 1000) | 3185 ms (over 1000) | 4777 ms (over 1000) | below 10 Hz (12 blocks, estimated) | below 10 Hz (12 blocks, estimated) |

Jetson Orin Nano (fixed clocks) has no placement here: it has runs of IMU, VIO, Track and Control at the stages' sizes, but none of Detect and Map.

Ventuno Q MCU has no placement here: it has runs of IMU, VIO, Track and Control at the stages' sizes, but none of Detect and Map.

No power monitor was read on IQ-8275 EVK, so it has no power here.

<!-- generated by scripts/results_page.py from results/: edit the script, not this page -->
