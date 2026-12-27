# Changelog

Notable changes to the embodied AI workloads: workloads, harness, results and
their pages, and micro-benchmarks. Entries cite the pull request that made them.

## Unreleased

### Added

- **The vendor build** (#101, stillwater-sc/mtl5#1113): the `mkl` and `aocl` presets, each CPU
  vendor's own BLAS and LAPACK beside OpenBLAS, the `blas` build every machine runs. The pages draw
  a result over `mkl` or `aocl` as its own CPU kind, "the CPU vendor's BLAS", in violet. The `aocl`
  build refuses an MTL5 pin that names AOCL-BLAS `blis`, and needs CMake 3.27.
- **MTL5 pinned at e8851f8a** (#102), whose `blas_vendor()` names AOCL-BLAS `aocl`.
- **Data session `2026-12-27-mkl`**: 145 results on the i7-12700K, MKL 2026.1 on every configuration
  its OpenBLAS build has published, 12 threads each. Most are 1.1 to 1.2 times faster on MKL, and the
  MSCKF's QR elimination up to 4.6 times; a band of mid-sized problems is about 2 times slower,
  because 12 threads include the 4 E-cores. Two f32 MSCKF configurations lost positive definiteness
  on MKL. The ISR pipeline now composes MKL for the i7's Track and Control stages. Session log:
  `docs/sessions/2026-12-27-mkl.md`.
- **The results overview links graphs' estimates** (issue #9): a section "Estimates" on
  `docs/results/README.md` links graphs' comparison report (branes-ai/graphs#438), which puts
  graphs' estimate beside each gemm, encoder and decoder run on the i7-12700K's CPU and the
  Jetson Orin Nano's GPU. graphs is private, so the report opens only for its members.
- **The ISR pipeline measures all six stages** (issue #98):
  - **Detection** is SmolVLM-256M's image encoder in f32, at a 30 Hz target. It takes the faster of the host run and the shared-memory GPU run. A section shows it across its 10–30 Hz range, beside the synthetic ViT-S/16-size encoder (the baseline) and the ViT-B/16 size (the scaling experiment); their rate columns take 12 blocks, an estimate. The pages give the caveat: SmolVLM's vision tower is SigLIP-based, so the stage is the cost of a detection-class backbone, with no detection head.
  - **Mapping** is the pose graph at 5000 poses, at 1 Hz.
  - **The device placement** keeps a stage on the CPU when its workload has no device run on the machine (the pose graph). The record names that stage in `cpu_fallback` (embodied-ai-schemas 0.72.0).
  - **The charts:** detection takes far more than the rest, so the latency page also draws the other stages without it. Six stages take six colours, checked as a set in both modes, and the timeline's legend wraps when it is too wide. Large axis ticks are written out in full.
  - **The results:** detection misses its deadline on every machine at 30 Hz, and at 10 Hz. The ViT-S/16-size baseline at 12 blocks would hold about 21 Hz on the i7, an estimate from one block's p99. On the Jetson, the pose graph alone also misses its 1 s period on the CPU.
- **Data session `2026-12-22-transformer-gpu`** (issue #7): 362 results, 107 on each of the Jetson,
  the Mac mini M2 and the Ventuno Q (host, shared memory, and the vendor ceiling) and 41 on the
  i7 (host), all from 67c7042. The image encoder is 5 to 12 times faster on the GPU path in f32;
  a decoder token is slower there than on the host on every machine, since each node waits for
  the GPU. Session log: `docs/sessions/2026-12-22-transformer-gpu.md`.
- **The transformer's pages draw the vendor ceiling and the GPU time by kernel** (#96, issue #7):
  a `--part gemms` result is its own series ("ceiling (the products alone)"), never a device run,
  and no pipeline stage or summary figure places it; the class summary has a "GPU time by
  kernel" table from the runs that timed their own dispatches.
- **The encoder and decoder on the GPUs** (#95, issue #7): `--space shared` runs synapse's session
  in the backend's shared memory (the nodes MTL5 has GPU operations for on the GPU, the rest on
  the host); `--part gemms --space device` times the same products alone in the device's library,
  the vendor ceiling. On Vulkan the result's utilization is the GPU's own time by shader
  (`gpu_timestamps`, embodied-ai-schemas 0.71.0), which `power/run.py` now keeps. Pins MTL5
  v5.30.0 and synapse `adb0591`.
- **Data session `2026-12-19-transformer`** (issue #5): 1670 results, 334 on each of the
  five machines at one commit. They cover SmolVLM-256M's text model and image encoder in
  every scheme against F32, and the synthetic encoder and decoder sweeps. The encoder and
  decoder classes get their pages, and each released model a table of its schemes. The
  running guide's SmolVLM timings now come from the session; the ones #78 quoted were
  measured on a loaded i7.
- **The transformer on a released model, SmolVLM-256M-Instruct** (issue #5): its text
  model in `eaw-decoder` and its image encoder in `eaw-encoder`, in every scheme.
  - **Model files:** `models/released.py` fetches the release pinned to its Hugging Face
    revision and SHA-256, and writes it in each scheme from its F16, keeping the rest of
    the release and recording it (`eaw.released.*`; the result's
    `reproducibility.dependencies.model`).
  - **`--reference FILE`:** the precision against another file of the model, its F32,
    run by synapse on the same input: the weights' error as well as the arithmetic's.
  - **Image encoder:** an mmproj file runs synapse's whole `load_clip` encoder (the patch
    embedding, the blocks, the projector) on one image, with its projector a weight class
    of its own (`proj`).
  - **Pages:** each released model is a slice of its class, and the summary page has a
    table of its schemes: latency, energy, weights and precision.
- **The transformer's quantization schemes** (issue #5): the encoder and decoder run in
  every scheme synapse has, F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K, a scheme per
  weight class (attention, FFN, embeddings).
  - **Quantizers:** gguf-py writes F16 to Q8_0; `models/kquants.py`, a numpy port of
    ggml's `quantize_row_q4_K_ref` and `quantize_row_q6_K_ref`, writes Q4_K and Q6_K with
    ggml's bytes, bit for bit (checked against ggml's own output in the tests). A
    K-quant falls back where rows are not whole 256-value blocks, as llama-quantize does
    (Q4_K to Q5_0, Q6_K to Q8_0).
  - **Synthetic models:** `models/synthetic.py` takes `--scheme` and one scheme per class
    (`--attn`, `--ffn-scheme`, `--embd`), and records each class's in `eaw.quant.<class>`.
    The sweep writes every shape in every scheme, and each class alone at d_model 256.
  - **Variants:** `q4_k`, `q4_k (q5_0 fallback)`, or `attn q4_k, ffn f32, embd f32`; a
    weight that does not match its file's keys is refused.
  - **KV cache:** the decoder records its format, `kv_cache`, F16 (synapse's only one),
    and the results page draws each format apart.
- **The transformer's decoder step, on synapse** (`eaw-decoder`, issue #5): one token
  through a Llama model (synapse's `load_llama`, as llama.cpp's `llm_build_llama`) with P
  tokens in its F16 KV cache, P from 64 to 512, on the CPU.
  - **Synthetic models:** `models/synthetic.py decoder` writes Llama files at the
    encoder's widths (as many KV heads, a SwiGLU FFN of 768, 1024 and 2048, a vocabulary
    of 1024); `sweep` writes both kinds.
  - **Precision:** the step's logits against the same model in double over the whole
    sequence, with the KL divergence of the next-token distributions
    (`precision.kl_divergence`).
  - **Pages:** the decoder has its class, drawn as a sweep over the cache's length per
    model shape.
  - The workloads share `eaw/synapse.hpp`: the model file, its tensors, the memory and
    the comparison with a double reference.
- **The transformer's encoder block, on synapse** (`eaw-encoder`, issue #5): one run of a
  ViT encoder block (SigLIP's, as llama.cpp's clip.cpp runs it) over N tokens, on the CPU,
  from a GGUF model file. synapse comes in through `FetchContent` at a pinned commit
  (`EAW_SYNAPSE_COMMIT`), headers only, on the workloads' own MTL5, and each result names
  it in `reproducibility.dependencies`.
  - **Synthetic models:** `models/synthetic.py` writes random-weight encoder files with
    GGUF's own writer (`gguf` 0.19.0) at the sweep's shapes, d_model 256, 384 and 768.
  - **Memory:** each result has synapse's arena and states (`memory.allocated_mb`) and the
    weights in their scheme (`memory.model_mb`).
  - **Precision:** the output against the same blocks in double, normwise, with the
    cosine similarity (`precision.cosine_similarity`).
- **A summary figure opens each operator class's summary page** (#72), right after its
  first paragraph, so the page's answer is on its first screen. For the ISR pipeline's
  stages (ESKF, MSCKF, tracking, MPC), each f32 run configuration is a point: up, the
  largest size it holds within its budget; left, the power that takes at the stage's
  rate. A dashed line marks the ISR drone's own size, and each machine's best viable
  configurations (its Pareto front) are large and filled, the rest faint. For GEMM, the
  throughput at the largest n against energy per FLOP, with lines of what MobileNetV2,
  ResNet-50, ViT-B/16 and ViT-L/16 need at 60 Hz.
  - **The budget is the stage's share of its period**, from the ISR pipeline in
    embodied-ai-schemas 0.68.0 (`PipelineStage.share`, branes-ai/embodied-ai-schemas#190):
    an operator shares the machine with the other stages. A selector shows 100%, 50%, 25%
    and 10% as well; the GEMM demand lines rise as detection's share of the frame falls.
  - Each machine has a colour and a shape, with a legend; a machine without a power
    reading is drawn at a stand-in power that errs high (the i7's 125 W TDP for GEMM, and
    16 W for the IQ-8275 EVK, the Ventuno Q's peak board power with the same SoC).
  - The MPC page says what the controller does and what the largest horizon held means.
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
- **The MSCKF-style VIO update** (`workloads/msckf`, #41): one 20 Hz camera frame of a
  multi-state constraint Kalman filter, the 15-state IMU and a window of W cloned
  poses (15 + 6W states), updated from L features seen in every clone. Each feature
  is eliminated by a QR null-space projection (`--eliminate qr`) or a Schur
  complement in square-root information form (`--eliminate schur`). The QR and the
  per-feature algebra stay on the host in the device and shared spaces (hybrid);
  the work count X covers the device-capable operations only. f32 needs a small
  stabilizing noise on P each frame and a converged start; `qr` stays within 0.2%
  of the long-double reference, `schur` is a normal-equations form and can fail in
  f32 (#44).
  - Session `2026-12-14-msckf`: L = 25..800 at W = 10 and W = 5..40 at L = 100, both
    eliminations, f32 and f64, on all five machines at one commit; 840 results of 900
    runs, every failure schur in f32 (#44).
- **Slices** (#43): a workload with several size parameters is drawn as slices,
  each sweeping one parameter with the others at their nominal values (`SLICES` in
  `scripts/results_page.py`). The MSCKF has four: features and window, per
  elimination.
- **The ISR drone pipeline view** (`docs/results/isr/`, #48): a scout or ISR drone's
  stages composed from their stand-alone results, as compute time per second of
  flight and power at the mission rates (summary, latency and energy pages), per
  machine and placement: CPU, device, and the best per stage. A placement keeps
  its rates when every stage's p99 meets its deadline and no executor is busy more
  than 1000 ms a second. The measured stages are the IMU (ESKF, 32 landmarks,
  200 Hz), VIO (MSCKF, 100 features, window 10, 20 Hz; schur only in f64) and, from
  #52, tracking (32 targets, 20 Hz); detection, mapping and control are listed as
  not measured yet. Every CPU keeps all three: 37 ms a second (i7) to 126 ms
  (Jetson), at 0.13 to 1.16 W. No device placement keeps the IMU's 200 Hz.
- **Multi-target tracking** (`workloads/mtt`, #49): one 20 Hz frame of N
  constant-velocity Kalman filters (6 states each) measured as geolocated
  positions, Mahalanobis gating of every track against every detection (90% of the
  targets plus N / 4 clutter), greedy global nearest neighbour on the host, and a
  Joseph-form update. `--batch loop` runs one small filter per track, `--batch
  stacked` the predict, H P Hᵀ and the gating as a few products over all tracks.
  Its class pages draw the two batchings as slices over the targets (nominal 32).
  - Session `2026-12-15-mtt`: 4 to 1024 targets, both batchings, on all five
    machines; 900 results (#51). The CPUs take 0.018 to 0.082 ms a frame at 32
    targets, the GPUs 15.7 to 74 ms; stacked beats loop everywhere, by up to 4x on
    the GPUs.
- **The ISR view as embodied-ai-schemas pipeline records** (#54, schema 0.60.0 from
  branes-ai/embodied-ai-schemas#175).
  - The view names its definition in that repository's catalog, `isr_quadrotor`, and
    `results_page.py` fails when a stage's key, order, name, rate, size or coverage
    differs from it, or a measured stage's workload or parameters do.
  - `results/pipelines/isr_quadrotor.json` holds every composed placement as a
    `PipelineResult`, per machine, placement and pick (latency, energy): 16 records,
    each naming the runs it is composed from, for mission-capability's energy and
    endurance model. `--check` covers it, and a record no view writes any more is
    deleted.
- **An energy page per operator class** (`energy.md`): energy per update above idle
  at the nominal size, then against the size, with each machine labelled by its
  monitor's scope (package, module, board) and machines without a monitor named
  (#38).
- **The MPC step** (`workloads/mpc`, #67): one step of a linear time-varying model
  predictive controller for a quadrotor (12 states, 4 inputs) along the
  figure-eight, with no constraints. Each 10 ms stage's model is linearized at the
  flat thrust, attitude and body rates (Euler-rate kinematics and the gyroscopic
  term included). `--method condensed` factors the 4N × 4N Hessian (work as N³);
  `--method riccati` runs the backward recursion (work as N). Every run also flies
  the other method in double and fails if the two disagree by more than 1e-8. Its
  class pages draw the methods as slices over the horizon (nominal 20), with the
  1 ms line of the plan's fastest control loop.
  - Session `2026-12-18-mpc`: horizons 10 to 200, both methods, on all five
    machines; 500 results, none failed (#68). On the CPUs `riccati` holds 1 kHz at
    every horizon (0.21 to 0.74 ms p99 at N = 200; 1.04 ms on the Jetson), and
    `condensed` only to N = 20 to 100. On the GPUs neither does: `condensed` takes
    1.9 ms or more and `riccati`, about 20 small device calls a stage, 27 ms to 7 s.
  - Session `2026-12-18-mpc-clocks`: the control stage (horizon 20, both methods)
    on the Jetson under `jetson_clocks`, 24 runs, so the ISR pipeline's fixed-clock
    Jetson records compose again. #69 had made control a measured stage, and with no
    fixed-clock control run, those 4 of the 20 records had dropped out (#70).
- **Half formats** (#71): every workload takes `--format f16|bf16` where the compiler
  has C++23's `std::float16_t` and `std::bfloat16_t` (GCC 13 or later; the build is
  then C++23), on the host only. A half run's reference is double, and it gets no
  XUE peak. The run guide says what flies in 16 bits, and why the state-estimation
  and control stages get no integer format and no NPU placement (plan decisions 9
  and 10).
  - Session `2026-12-18-half`: the MPC step at every horizon, tracking at 4 to 1024
    targets, and the ESKF and the MSCKF at their nominal sizes, in f16 and bf16 on
    every CPU build of the i7, the Ventuno Q, the IQ-8275 EVK and the Jetson (GCC
    15.2 there); 227 results. The boundaries are the same on all four, but for two
    marginal runs: the ESKF and the MSCKF fail at every size; tracking flies in f16 one filter per track to 64
    targets; `riccati` flies at every horizon in both formats, and `condensed` to
    N = 50 (f16) or 20 (bf16). On the Cortex-A78s f16 runs as fast as f32 and bf16
    about 30 times slower; on the i7, 5 and 50 times slower.
  - A bf16 run first checks that its build loads a bf16 constant right, and stops
    with the reason if not: GCC 13 on AArch64 with `+fp16` in `-march` loads bf16 1.5
    as 0.125, which failed every bf16 SIMD run on the Arm boards by orders of
    magnitude.
  - The ISR pipeline composes f64 and f32 runs only.
- **Results:** session `2026-12-18-ext`, the extended f32 sweeps for the summary
  figure (#72, PR to follow). Each configuration that held the largest size tested
  before went on upward, stopping at the first size whose p99 missed the loop rate:
  ESKF to 384 landmarks, MSCKF to 3200 features, tracking to 8192 targets, MPC
  (`riccati`) to horizon 1000, on all five machines at 0732ecc; 201 results. The
  Mac (Accelerate) and the i7 (OpenBLAS) hold MPC horizon 500 and tracking 4096
  targets, the workloads' limits, and MSCKF 3200 features by QR. The MSCKF's Schur
  elimination fails in f32 between 150 and 3200 features, by build.

### Fixed

- The MSCKF summary and the multi-target tracking summary and latency pages render
  on the site (#56). Each chart's `<svg>` opened a line, which CommonMark does not
  treat as an HTML block, so the site parsed every chart as a paragraph and ran its
  labels through remark-smartypants. Its sentence parser overflowed its stack on
  the pages with the most chart text, which rendered empty while the docs build
  still passed. Every chart is now wrapped in `<div class="eaw-figure">`, and a
  test checks that every chart in `docs/` opens its own HTML block.
- The MSCKF pages are listed in the documentation map, so the sidebar orders them
  Summary, Latency, Energy like the other classes; a test checks every class (#46).
- `eaw-mtt` fails a run on the fraction of tracks off target (more than 1% over
  10 m), not on the position RMSE: at 1024 targets, 2 lost tracks coasting away
  failed runs whose median error was 1.6 m (#50).

### Changed

- **The ISR pipeline composes its control stage** (schema 0.67.0 from
  branes-ai/embodied-ai-schemas#186): the MPC step at horizon 20, 100 Hz, on each
  placement's fastest or least-energy method, so a placement now needs a run of the
  IMU, VIO, tracking and control stages. Every CPU placement still keeps the rates.
  On the GPUs, control misses its 10 ms at p99 on the Mac and the two Adreno boards; on
  the Jetson it holds. The stacked charts gain a fourth stage color (the sweeps'
  amber, validated with the other three in both modes). Only detection and mapping
  are not measured now.
- **XUE as size sweeps** (#40): U and E on a linear 0 to 100% right axis, X on a
  logarithmic left one. The summary draws a panel per run configuration against the
  size, with the nominal size marked, then the table at the nominal size; the
  separate XUE-across-sizes page is gone.
- The XUE axis titles wear their series' colors: GFLOP/s blue, U orange, E green,
  darkened in the light theme to 4.5:1 contrast (#42).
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
