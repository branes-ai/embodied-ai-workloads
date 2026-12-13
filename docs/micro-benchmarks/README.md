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
