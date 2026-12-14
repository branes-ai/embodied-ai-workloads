# 2026-12-13: micro-benchmarks, the matrix server, ESKF at larger sizes, dispatch latency

## What was done

| PR | What |
|---|---|
| #29 | `micro-benchmarks/` started, with `vulkan-fma-peak`: Adreno 623 at 877 MHz, 348.3 GFLOP/s (Ventuno Q, Turnip) and 329.5 (IQ-8275 EVK, Qualcomm driver) |
| #30 | Data session `2026-12-13-xue`: 825 results on all five machines |
| #31 | The `matrix` server: Apple's AMX units with their own measured peak (`amx-fma-peak`, M2 1758.2 f32 / 440.2 f64 GFLOP/s); E above 105% refuses the pages |
| embodied-ai-schemas #162 | `Server.MATRIX`, requiring `server_units`; schema 0.49.0, pinned here |
| #32 | `micro-benchmarks/dispatch-latency`; data session `2026-12-13-eskf-gpu` (ESKF at k = 256 and 512 on the GPUs) |
| #33 | The IQ-8275's Hexagon NPU added to the dispatch-latency results |
| #34 | This log, and the CHANGELOG started |
| #35 | The dispatch-latency findings as phase-timeline charts, each followed by its explanation (2026-12-14) |

## Findings

**The Mac's 226% efficiency was a wrong peak, not a fast machine.** Accelerate's
sgemm runs on the AMX matrix units, not on the cores' NEON pipes whose peak it was
divided by. The AMX units are their own server with their own peak, so E is now
measured against that peak, and no result can exceed 100% without the pages failing.

**ESKF on the GPUs at k = 256 and 512** (GFLOP/s, device space, f32):

| Machine | GPU k = 512 | CPU (BLAS) k = 512 |
|---|---|---|
| Jetson Orin Nano | 25.8 (f64 10.5) | 10.1 (f64 7.2) |
| Mac mini M2 | 1.2 | 35.7 (Accelerate, on AMX) |
| Ventuno Q | 4.4 | 10.9 |
| IQ-8275 EVK | 3.0 | 11.3 |

Only the Jetson's GPU overtakes its CPU, about even at k = 256 and 2.5 times faster
at k = 512. The Qualcomm GPUs show low U: they wait on the host.

**Dispatch latency** explains it:

| Machine | API | Round trip | Chained, per op |
|---|---|---|---|
| Jetson Orin Nano | CUDA | 31 µs | 4.9 µs (4.0 in a graph) |
| Ventuno Q | Vulkan (Turnip) | 98 µs | 0.75 µs |
| IQ-8275 EVK | Vulkan (Qualcomm) | 108 µs, p99 3.5 ms | 3.0 µs |
| Mac mini M2 | Metal | 149 µs | 1.09 µs |
| Mac mini M2 | Core ML, Neural Engine | 213 µs (fit) | 1.37 µs per add |
| Ventuno Q | Hexagon (QNN 2.49) | 331 µs | 0.28 µs |
| IQ-8275 EVK | Hexagon (QNN 2.50) | 348 µs | 0.30 µs (from minima) |

The ESKF at k = 32 takes as long per update as 50 to 500 round trips: on these GPUs
it is bound by dispatch, not arithmetic.

## Decisions

- **The nominal ESKF size stays k = 32,** the application's size. k = 256 and 512
  are on the XUE-across-sizes page only.
- **Each kind of unit is its own XUE server:** `cpu` (scalar and SIMD pipes),
  `matrix` (AMX), `gpu`. E above 100% means the wrong server, never a fast machine;
  the pages allow 5% slack for measured peaks being lower bounds.
- **Core ML has no Neural-Engine-only setting.** dispatch-coreml reports the device
  Core ML planned for each add, and fits a line per device. It keeps chains up to 32
  adds on the CPU.
- **Two CodeRabbit findings on #32 were rejected:** restricting the Core ML fit to
  the Neural Engine (the docs compare it with the CPU fit), and moving the Vulkan
  host-read barrier out of the timed submission (it changed no measured figure, and
  a round trip the host reads needs it).

- **The findings are phase timelines, not bullets** (asked for on 2026-12-14): each
  transaction from its start to its end, its phases as colored segments labelled
  with their durations. A phase keeps its color in every chart: blue the host
  recording, orange the driver's or runtime's overhead, aqua the work on the
  device. The "how the NPUs were run" notes describe no transaction and stay a
  paragraph.
- **The timeline's axis is cumulative duration, not a measured clock.** The driver's
  work before the GPU runs (submit, schedule) and after it (signal, wake) is measured
  only as one sum, so it is drawn as one block before the GPU's run, and the
  paragraph says so.
- **A chained op splits into its device-clock time and the driver's share.** The host
  clock is the bar's total. The Jetson's device clock in a chain includes the GPU
  waiting for each launch, because its stream is launched op by op; Vulkan and Metal
  record the chain in one command buffer.

## How the NPUs were reached

- Qualcomm's QAIRT SDK is no longer a public download, so there is no QNN C program.
  The Hexagon runs through TFLite's `benchmark_model` with the QNN TFLite delegate.
- The Ventuno Q has the delegate but no `benchmark_model`. The IQ-8275's
  `benchmark_model` needs glibc 2.43 (the Ventuno has 2.39), so it ran under the
  IQ-8275's own loader and libraries, copied beside it (`DL_LOADER` in
  `qnn_tflite.sh`).
- The IQ-8275's `/dev/fastrpc-cdsp` belongs to the `fastrpc` group; its NPU ran once
  the benchmark account was added to that group.

## Review cost

#32 took four CodeRabbit rounds. Three were paid on-demand reviews, at $1.25, $0.25
and $0.50 ($2.00), each under the $2 limit. One round of fixes was pushed without the
local review that the allowance permitted.

#35 had three local CodeRabbit rounds, all fixed before the push: the chain bars
plotted host-clock time as GPU time, the Jetson's chain includes launch waits, and
the test checked segment order but not positions. Its GitHub review found nothing.

## Still open

- **The IQ-8275's Hexagon runs a chain at two speeds:** minimum steady at about
  925 µs per 2000 ops, mean 1450 to 1790 µs. Probably DSP clock scaling; not
  investigated.
- **Scratch builds on the remotes:** `~/dispatch` on all four GPU machines, `~/tflite`
  on the Ventuno Q, and `~/amxpeak` and `~/vkpeak` on the Mac and Ventuno Q.
- **embodied-ai-schemas:** `test_memory_rate_limits` fails on main, independently of
  #162, and there is a pre-existing ruff I001.
- **No NPU on the Jetson Orin Nano or the i7-12700K:** the Orin Nano has no DLA.
