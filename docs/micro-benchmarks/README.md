# Micro-benchmarks

The workloads' XUE analysis divides each run's throughput by its server's peak, the server's throughput at 100% utilization. A peak taken from a datasheet is only as good as the datasheet: some vendors do not publish the ALU count, and a clock or a pipe count can be wrong for the part that is actually on the board. The micro-benchmarks characterize each machine's servers directly, so the XUE statistics can be checked against what the hardware delivers, on each machine and in each environment (driver, power mode, clock policy).

They live in [`micro-benchmarks/`](https://github.com/branes-ai/embodied-ai-workloads/tree/main/micro-benchmarks), one folder each, outside the workloads' build.

## Servers

E is only meaningful against the peak of the server the run's operator actually executed on. A CPU-based machine can have more than one server for the FMA, each with its own peak:

| Server | The units | Example |
|---|---|---|
| `cpu` | the FP and vector pipes of all the cores | the i7's 8 P-cores × two 256-bit FMA ports, plus its E-cores |
| `matrix` | matrix units, separate hardware beside the cores | Apple's AMX, one unit per CPU cluster; Arm SME; Intel AMX |
| `gpu` | the GPU's ALUs | the Adreno 623 |

**Scalar and vector code share a server.** On every CPU here, scalar floating point executes on the same pipes as SIMD, one lane wide. A scalar or partly vectorized build is measured against the pipes' full peak. Its low E is how little of their width it uses, not a wrong peak. The generic build's gemm on the i7, for instance, is SSE code (4 lanes, multiply and add without FMA) on pipes 8 lanes wide that fuse them.

**A matrix unit is a server of its own.** The first XUE pages measured the Mac's Accelerate gemm against its cores' NEON peak, 604 GFLOP/s. They showed an efficiency of 226%, which no server can reach. Accelerate's BLAS does not run on the NEON pipes but on the AMX units. Measured against their peak, 1758 GFLOP/s, its gemm at n = 512 has an efficiency of 78%.

The results pages now record such a run on the `matrix` server. `scripts/results_page.py` checks every E:

- **Above 105%,** it refuses to generate the pages. No measurement noise reaches that far, so the run's server, or that server's peak, is wrong.
- **Between 100% and 105%,** it warns. A measured peak is a lower bound: a run that beats it means the micro-benchmark should be improved and run again.

## Method

A characterization micro-benchmark:

1. **Isolates one resource.** It runs one operator on one server: FP32 FMA on the GPU's ALUs, for instance. It removes every other limit: enough independent work to hide the operator's latency, and no memory traffic inside the timed loop.
2. **Sweeps its own parameters, and reports the best.** The independent chains per thread and the workgroup size are swept, since the best setting differs between machines. The best variant is the measured peak, and the others show how sensitive it is.
3. **Times on the server's own clock.** GPU timestamps on the GPU, for instance, not the host's wall time around a submit.
4. **Records the environment.** The device, the driver and its version, and the clock while it ran. A peak measured at one clock or under one driver does not hold at another.
5. **Is compared with the datasheet peak, where there is one.** Where the datasheet's units × lanes × clock exists, the measured peak checks it. Where it does not exist, the measured peak replaces it in `scripts/peaks.py`, marked as measured, with the run that produced it.

A measured peak is a lower bound of the hardware's true peak: a better kernel could go higher. E computed against it is then an upper bound of the true efficiency, and the derivation says so.

## The benchmarks

| Benchmark | Server | Measures |
|---|---|---|
| [`vulkan-fma-peak`](https://github.com/branes-ai/embodied-ai-workloads/tree/main/micro-benchmarks/vulkan-fma-peak) | a Vulkan GPU | peak FP32 FMA throughput: 4, 8, 16 or 32 independent vec4 FMA chains per invocation, workgroups of 64, 128 or 256, timed with GPU timestamps |
| [`amx-fma-peak`](https://github.com/branes-ai/embodied-ai-workloads/tree/main/micro-benchmarks/amx-fma-peak) | Apple's AMX matrix units | peak FP32 and FP64 FMA throughput: outer products into independent accumulator tiles, from threads on the P and E clusters |
| [`dispatch-latency`](https://github.com/branes-ai/embodied-ai-workloads/tree/main/micro-benchmarks/dispatch-latency) | GPUs and NPUs | the cost of one operation: a round trip from the host, and one link of a chain of dependent operations in one submission; Vulkan, CUDA, Metal, Core ML (Neural Engine), QNN (Hexagon) |

### vulkan-fma-peak

```bash
cmake -S micro-benchmarks/vulkan-fma-peak -B build/vkpeak
cmake --build build/vkpeak
./build/vkpeak/vkpeak --seconds 1
```

It needs the Vulkan headers and loader and `glslc`. It prints each variant's throughput with the GPU clock that devfreq reports after it, and the best with its clock. Each variant runs at least 3 dispatches, and until `--seconds` of GPU time is measured.

| Machine | GPU, driver | Clock | Measured peak, FP32 | Best variant |
|---|---|---|---|---|
| Arduino Ventuno Q | Adreno 623, Mesa Turnip (Vulkan 1.3) | 877 MHz (its maximum) | 348.3 GFLOP/s | 16 chains; every workgroup size the same |
| Qualcomm IQ-8275 EVK | Adreno 623, Qualcomm's driver 0877.3 (Vulkan 1.3) | 877 MHz (its maximum) | 329.5 GFLOP/s | 32 chains; every workgroup size the same |

Each repeated to within 0.1%.

- **The Ventuno Q:** at 877 MHz, 348.3 GFLOP/s is 199 FMA results per clock. More independent chains do not help: 32 chains per invocation run at 297 GFLOP/s, presumably from register pressure.
- **The EVK:** the same GPU at the same clock, but Qualcomm's shader compiler gives a different pattern. 4 chains reach 264 GFLOP/s, 8 and 16 only 174, and 32 chains 329.5, 5% below Turnip's best.

The driver is part of the environment: each machine's peak in `scripts/peaks.py` is the one measured on its own driver.

### amx-fma-peak

```bash
cmake -S micro-benchmarks/amx-fma-peak -B build/amxpeak
cmake --build build/amxpeak
./build/amxpeak/amxpeak --seconds 2 --sgemm
```

Apple silicon only. Apple does not document AMX, so the benchmark issues the instructions with the encoding that [corsix/amx](https://github.com/corsix/amx) reverse-engineered.

- **The operation.** In matrix mode, an `fma32` is a 16 × 16 outer product, 256 FMAs (512 flops). An `fma64` is 8 × 8, 64 FMAs (128 flops). Each thread rotates over the accumulator tiles, 4 for f32 and 8 for f64, so the FMAs are independent.
- **The units.** There is one AMX unit per CPU cluster, shared by the cluster's cores. The benchmark runs threads at the user-interactive QoS class (for the P cluster) and the background class (for the E cluster). QoS is a hint, not a pin, so each thread then times a chain of dependent integer adds to get its core's clock. That clock tells which cluster, and so which unit, it ran on.
- **The cross-check.** `--sgemm` also times Accelerate's `cblas_sgemm`, a real kernel on the same units.

| Machine | Unit | FP32 | FP64 |
|---|---|---|---|
| Mac mini M2 | P cluster (one thread, 3.46 GHz) | 1639 GFLOP/s | 410 GFLOP/s |
| Mac mini M2 | E cluster (~2 GHz) | 120 GFLOP/s | 30 GFLOP/s |
| Mac mini M2 | **both, the `matrix` server's peak** | **1758 GFLOP/s** | **440 GFLOP/s** |

Each repeated to within 0.2%.

- **The cores of a cluster share its unit.** Two threads on the P cluster reach the same 1640 GFLOP/s as one, and four reach only 1395. One unit per cluster is the right count.
- **The P unit runs about 474 flops per core clock** at 3.46 GHz, 93% of one 512-flop outer product per clock.
- **The E unit is small.** It adds 7% to the P unit, from any number of E threads.
- **Accelerate's sgemm reaches 1373 GFLOP/s at n = 512 and 1377 to 1397 at n = 1024,** 78% of the peak, the same as the workload's gemm. At n = 4096 it falls to between 974 and 1099 from run to run.

### dispatch-latency

```bash
cmake -S micro-benchmarks/dispatch-latency -B build/dispatch
cmake --build build/dispatch
./build/dispatch/dispatch-vulkan        # or dispatch-cuda, dispatch-metal
```

**Why it exists.** A peak says what a server can do when it is kept busy. The ESKF at its nominal size (k = 32) does not keep a GPU busy. An update is about 1 MFLOP, in a chain of small dependent operations, each one synchronized with the host. It takes 7.5 ms on the Ventuno Q's GPU, 5.7 ms on the Jetson's, 21.5 ms on the Mac's and 56 ms on the IQ-8275's, as long as 50 to 500 GPU round trips. At k = 512 the Mac's, the Ventuno Q's and the IQ-8275's GPUs still deliver less than the CPU of the same machine; only the Jetson's overtakes its CPU there, by about 2.5 times. The cost that bounds such a workload is the cost of one operation, and this benchmark measures it.

**The operation.** One invocation adds 1 to one 32-bit word: the smallest dispatch that does visible work. Chained, each dispatch depends on the one before. Every back end checks at the end that the word counts every dispatch. Each reports:

| Row | What it measures |
|---|---|
| round trip | record (or encode), submit and wait for one dispatch, on the host clock: the cost of an operation the host waits for |
| pre-recorded round trip (Vulkan) | the same, submitting a command buffer recorded once |
| one dispatch on the device clock | GPU timestamps (Vulkan), events (CUDA) or the command buffer's GPU times (Metal) around one dispatch |
| chained, per dispatch | 1000 dependent dispatches in one submission (barriers between them; one stream for CUDA, one serial encoder for Metal), divided by 1000: the cost of an operation the host does not wait for |
| chained in a CUDA graph (CUDA) | the same chain, captured once and launched as one graph |

Medians over 2000 samples, after 200 warm-up, with the 10th and 99th percentiles.

**The NPUs** run an ML runtime's smallest graph rather than a kernel, since neither exposes a kernel interface:

- **The Apple Neural Engine,** through Core ML. `coreml_models.py` (coremltools) writes models that chain 1, 2, 4, … 1000 dependent fp16 adds of 65,536 elements. `dispatch-coreml` times one prediction of each, and reports the device Core ML's compute plan chose for every add. Core ML picks the device by cost and has no Neural-Engine-only setting: it keeps a lone add, and even a chain of 32, on the CPU. A least-squares line through the models planned on the Neural Engine separates its round trip from its per-add cost.
- **The Qualcomm Hexagon NPU,** through TFLite's `benchmark_model` with Qualcomm's QNN TFLite delegate on the HTP backend (`qnn_tflite.sh`). `tflite_models.py` writes one float32 add of 16 elements, and a chain of 1000 add-multiply pairs, 2000 ops; it refuses a model whose chain the converter folded. The script refuses a run that the delegate did not take whole.

#### Results

| Machine | API, device | Round trip (median) | Pre-recorded | One dispatch, device clock | Chained, per op |
|---|---|---|---|---|---|
| Ventuno Q | Vulkan, Adreno 623 (Mesa Turnip) | 98 µs (p99 938) | 96 µs | 1.6 µs | 0.75 µs host, 0.64 device |
| IQ-8275 EVK | Vulkan, Adreno 623 (Qualcomm driver) | 108 µs (p99 3548) | 75 µs | 2.9 µs | 3.0 µs host, 1.0 device |
| Mac mini M2 | Metal, M2 GPU | 149 µs (p99 207) | — | 4.0 µs | 1.09 µs host, 0.81 GPU |
| Jetson Orin Nano | CUDA 12.6, Orin GPU | 31 µs (p99 38) | — | 13 µs (events, their own cost included) | 4.9 µs on a stream; 4.0 in a CUDA graph |
| Mac mini M2 | Core ML, Neural Engine | 213 µs (fit) | — | — | 1.37 µs per add of 65,536 fp16 |
| Ventuno Q | QNN TFLite delegate, Hexagon HTP | 331 µs mean (min 248) | — | — | 0.28 µs per op of 16 floats |
| IQ-8275 EVK | QNN TFLite delegate, Hexagon HTP (QNN 2.50) | 348 µs mean (min 321 to 330) | — | — | 0.30 µs per op from the minima; 0.55 to 0.72 from the means |

- **The round trip is one to two orders of magnitude above the operation itself.** A dispatch the host waits for costs 31 µs on the Jetson and 98 to 149 µs on the other GPUs. Inside a chain it costs 0.6 to 1.1 µs on the Adreno (Turnip) and the M2, 3 µs on the Adreno under Qualcomm's driver, and 4 to 5 µs on the Jetson, whose chain is bound by the launch rate of its CPU cores. An NPU's round trip is longer still, 213 to 350 µs. A workload made of small dependent operations, each one waited for, is bound by the round trip, whatever the server's peak.
- **The Neural Engine is not cheaper per small op than the CPU.** Through Core ML, a chain on the CPU costs 33 µs per prediction plus 1.50 µs per add of the same size, against the Neural Engine's 213 + 1.37.
- **The IQ-8275's Hexagon runs a chain at two speeds.** Over three runs its round trip held at 345 to 352 µs. The 2000-op chain's minimum held at 922 to 930 µs, but its mean moved between 1453 and 1789 µs (standard deviation about 700 µs): some invocations run at the Ventuno Q's speed and others at about half of it, most likely the DSP's clock scaling between them. The per-op figure from the minima, (925 − 325) / 1999 ≈ 0.30 µs, matches the Ventuno Q's 0.28. Its device node `/dev/fastrpc-cdsp` is readable by the `fastrpc` group only, so the account that runs it must be in that group. The Jetson Orin Nano has no DLA, and the i7-12700K no NPU.
- **How the Ventuno ran `benchmark_model`.** The Ventuno Q has QNN 2.49 and its TFLite delegate, but no TFLite. The IQ-8275's `benchmark_model` needs glibc 2.43, against the Ventuno's 2.39. It ran under the IQ-8275's own dynamic loader and C libraries, copied beside it (`DL_LOADER` in `qnn_tflite.sh`), with the Ventuno's own QNN libraries and delegate. Qualcomm's QAIRT SDK, whose headers a direct QNN program would need, is no longer a public download.
