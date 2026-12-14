# Changelog

Notable changes to the embodied AI workloads: workloads, harness, results and
their pages, and micro-benchmarks. Entries cite the pull request that made them.

## Unreleased

### Added

- **Micro-benchmarks** (`micro-benchmarks/`, documented on the site's
  Micro-benchmarks page): characterization benchmarks that measure what a server
  can do, to validate the XUE statistics on each machine (#29).
  - `vulkan-fma-peak`: the peak FP32 FMA throughput of a Vulkan GPU. Measured on the
    Adreno 623 at 877 MHz: 348.3 GFLOP/s under Mesa Turnip (Ventuno Q), 329.5 under
    Qualcomm's driver (IQ-8275 EVK) (#29).
  - `amx-fma-peak`: the peak FP32 and FP64 FMA throughput of Apple's AMX matrix
    units, from threads on the P and E clusters. M2: 1758.2 GFLOP/s f32, 440.2 f64
    (#31).
  - `dispatch-latency`: the cost of one operation on a GPU or NPU, as a host round
    trip and as one link of a chain of 1000 dependent operations. Back ends: Vulkan,
    CUDA (with a CUDA-graph chain), Metal, Core ML on the Apple Neural Engine, and the
    Qualcomm Hexagon through the QNN TFLite delegate (#32, #33).
- **The `matrix` server** (#31): a CPU's matrix units (Apple AMX) are an XUE server
  of their own, with their own measured peak, beside `cpu` (the cores' scalar and
  SIMD pipes) and `gpu`. The runner records Accelerate host runs as `matrix`, one
  unit per CPU cluster. Needs embodied-ai-schemas 0.49.0 (`Server.MATRIX`).
- **Results**
  - Session `2026-12-13-xue`: 825 results on all five machines (#30).
  - Session `2026-12-13-eskf-gpu`: the ESKF at k = 256 and 512 on the four GPU
    machines, in the device and shared spaces, with the BLAS host build at k = 512
    as the CPU reference; 25 results (#32).
  - Session `2026-12-14-eskf-rapl`: the i7's ESKF host sweeps again with RAPL
    package energy (generic x1, SIMD x1 and x12, OpenBLAS x12; k = 1..256, plus
    OpenBLAS at 512); 74 results, the i7's first with energy (#37).
- **An energy page per operator class** (`energy.md`): energy per update above idle
  at the nominal size, then against the size, with each machine labelled by its
  monitor's scope (package, module, board) and machines without a monitor named
  (#38).

### Changed

- **XUE charts on two log axes** (#38): X (GFLOP/s) on the left, U and E on the
  right, spanning as many decades so one grid serves both. The ESKF's efficiency,
  under 1% on most runs and down to 1e-4 % on the GPUs, read as zero on the old
  linear axes, and X had no chart. The summary draws a column per run (X a bar, U
  and E dots), one chart for the CPU builds and one for the devices, and its table
  gains an energy column; XUE across sizes draws a panel per run configuration.

- The results pages refuse to build when a result's efficiency E exceeds 105% of its
  server's peak, and warn between 100% and 105% (#31). The Mac's 32 Accelerate
  results, which read 226% against the cores' peak, were re-recorded as
  `matrix` results.
- The results method text notes that powermetrics' GPU residency reads near 100%
  for small, host-synchronized dispatches, which do little work (#32).
- The micro-benchmarks page shows each dispatch-latency finding as a phase-timeline
  chart followed by its explanation, instead of a list of dense bullets (#35).
  Each bar is one transaction, its phases as colored segments labelled with their
  durations: a GPU op's recording, driver and GPU time, and the same op inside a
  chain; Core ML's per-prediction overhead and adds, CPU against Neural Engine; a
  Hexagon invocation and its chain. `timeline_chart` in `scripts/charts.py` draws
  them, `scripts/micro_benchmarks_page.py` generates the section from the measured
  values, and CI checks that it is current.
