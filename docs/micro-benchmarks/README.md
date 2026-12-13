# Micro-benchmarks

The workloads' XUE analysis divides each run's throughput by its server's peak, the server's throughput at 100% utilization. A peak taken from a datasheet is only as good as the datasheet: some vendors do not publish the ALU count, and a clock or a pipe count can be wrong for the part that is actually on the board. The micro-benchmarks characterize each machine's servers directly, so the XUE statistics can be checked against what the hardware delivers, on each machine and in each environment (driver, power mode, clock policy).

They live in [`micro-benchmarks/`](https://github.com/branes-ai/embodied-ai-workloads/tree/main/micro-benchmarks), one folder each, outside the workloads' build.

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
