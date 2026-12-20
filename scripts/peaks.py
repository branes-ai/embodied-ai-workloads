"""The peak FMA throughput of each machine's servers: the denominator of the
efficiency E in the results pages' XUE analysis.

A server is the set of ALUs that executes the workloads' bottleneck operator,
the FMA. Each kind of unit that can execute it is a server of its own, with its
own peak:

- cpu: the FP and vector pipes of all of a machine's CPU cores (every kind,
  whatever number a run used). Scalar and SIMD floating point execute on the
  same pipes, so code that uses one lane of them is measured against the same
  peak, and shows a low E;
- matrix: the CPU's matrix units, separate hardware beside the cores' pipes.
  Apple's AMX units (one per CPU cluster) run Accelerate's BLAS;
- gpu: the GPU.

A run's server is the one its operator ran on: a run that executes on one server
measured against another's peak gives an E that means nothing, and can pass 100%.

A server's peak is its throughput at 100% utilization, from the datasheet and the
microarchitecture:

    peak = units x FMA lanes per unit per clock x 2 flops x the maximum sustained clock

with the CPUs at their all-core turbo clock and the GPUs at their maximum clock
(the clocks of the power mode the machine ran in), or measured with
micro-benchmarks/ where the vendor publishes no unit count or no architecture
(the Adreno 623, Apple's AMX). A peak neither published nor measured is None,
and E is not shown.

PEAKS[hardware_id][server][format] = (GFLOP/s, derivation). A machine whose clocks
depend on a power mode holds the peaks of one mode, POWER_MODES[hardware_id]; a run
recorded in another mode gets no peak, rather than a wrong one.
"""

# Flops per clock per core of an FMA pipe set, by core: f32, f64.
# Golden Cove: two 256-bit FMA ports (AVX2; AVX-512 is fused off on Alder Lake).
# Gracemont: two 128-bit FMA pipes. Avalanche (M2 P): four 128-bit pipes.
# Blizzard (M2 E): two 128-bit pipes. Cortex-A78 / A78AE / A78C: two 128-bit
# pipes. Cortex-A55: one 128-bit FMLA per clock (a third-party measurement; Arm's
# Software Optimization Guide is the authority).
CORE = {
    # Cortex-M33 (the STM32H5F5): one single-precision FMA per clock, and no FP64
    # hardware: f64 is a software routine, so it has no peak (None).
    "cortex_m33": (2, None),
    "golden_cove": (32, 16),
    "gracemont": (16, 8),
    "avalanche": (32, 16),
    "blizzard": (16, 8),
    "cortex_a78": (16, 8),
    "cortex_a55": (8, 4),
}


def _cpu(clusters):
    """clusters: [(core, count, GHz)] -> {format: (GFLOP/s, derivation)}."""
    out = {}
    for i, fmt in enumerate(("f32", "f64")):
        if any(CORE[core][i] is None for core, _, _ in clusters):
            out[fmt] = (None, "no %s hardware on the %s: it runs in software"
                        % (fmt, ", ".join(core.replace("_", "-") for core, _, _ in clusters)))
            continue
        total = sum(n * CORE[core][i] * ghz for core, n, ghz in clusters)
        how = " + ".join("%d %s x %d flops/clk x %.4g GHz" % (n, core.replace("_", "-"), CORE[core][i], ghz)
                         for core, n, ghz in clusters)
        out[fmt] = (round(total, 3) if total < 10 else round(total, 1), how)
    return out


QCS8300_CPU = _cpu([("cortex_a78", 2, 2.112), ("cortex_a78", 2, 2.3616), ("cortex_a55", 4, 1.9584)])
ADRENO_623_F64 = (None, "Adreno 623: no FP64 in Vulkan on these drivers")

PEAKS = {
    "intel_core_i7_12700k": {
        # All-core turbo: 4.7 GHz on the P-cores, 3.6 GHz on the E-cores.
        "cpu": _cpu([("golden_cove", 8, 4.7), ("gracemont", 4, 3.6)]),
    },
    "apple_mac_mini_m2": {
        # 3.504 GHz P-cores, 2.424 GHz E-cores.
        "cpu": {fmt: (gf, how + "; the cores' NEON pipes: Accelerate's BLAS runs on the "
                      "matrix units, a server of their own")
                for fmt, (gf, how) in _cpu([("avalanche", 4, 3.504), ("blizzard", 4, 2.424)]).items()},
        # Apple publishes nothing on AMX: measured with micro-benchmarks/amx-fma-peak,
        # both units fed at once (one thread on each cluster).
        "matrix": {
            "f32": (1758.2, "measured, micro-benchmarks/amx-fma-peak: the 2 AMX units, fma32 "
                            "(16 x 16 outer product, 4 tiles); P-cluster unit 1639 at 3.46 GHz + "
                            "E-cluster unit 120; a lower bound of the true peak, so E is an "
                            "upper bound"),
            "f64": (440.2, "measured, micro-benchmarks/amx-fma-peak: the 2 AMX units, fma64 "
                           "(8 x 8 outer product, 8 tiles); P-cluster unit 410 + E-cluster unit "
                           "30; a lower bound of the true peak, so E is an upper bound"),
        },
        # 10 cores x 128 ALUs at 1.398 GHz. Apple's GPUs have no FP64.
        "gpu": {"f32": (round(1280 * 2 * 1.398, 1), "1280 ALUs x 2 flops x 1.398 GHz"),
                "f64": (None, "no FP64 on Apple GPUs")},
    },
    "nvidia_jetson_orin_nano_8gb": {
        # The 25 W mode: CPU at 1.728 GHz, GPU at 918 MHz.
        "cpu": _cpu([("cortex_a78", 6, 1.728)]),
        # 8 SMs x 128 FP32 lanes. FP64: 2 results per clock per SM, as on compute
        # capability 8.6 and 8.9 (8.7, Orin's, is not in NVIDIA's table).
        "gpu": {"f32": (round(1024 * 2 * 0.918, 1), "1024 CUDA cores x 2 flops x 0.918 GHz"),
                "f64": (round(8 * 2 * 2 * 0.918, 1),
                        "8 SMs x 2 FP64 FMA/clk (as compute capability 8.6) x 2 flops x 0.918 GHz")},
    },
    # Qualcomm does not publish the Adreno 623's ALU count: its peak is measured with
    # micro-benchmarks/vulkan-fma-peak, on each machine's own driver.
    "arduino_ventuno_q": {"cpu": QCS8300_CPU, "gpu": {
        "f32": (348.3, "measured, micro-benchmarks/vulkan-fma-peak: Adreno 623 at 877 MHz, Mesa "
                       "Turnip, 16 vec4 FMA chains per invocation (199 FMA/clk); a lower bound of "
                       "the true peak, so E is an upper bound"),
        "f64": ADRENO_623_F64}},
    # The Ventuno Q's microcontroller, an STM32H5F5, at ST's 250 MHz maximum (the
    # datasheet clock, as for the CPUs; Arduino's Zephyr core runs it at 240 MHz).
    "arduino_ventuno_q_mcu": {"cpu": _cpu([("cortex_m33", 1, 0.25)])},
    "qualcomm_iq8275_evk": {"cpu": QCS8300_CPU, "gpu": {
        "f32": (329.5, "measured, micro-benchmarks/vulkan-fma-peak: Adreno 623 at 877 MHz, "
                       "Qualcomm's driver (0877.3), 32 vec4 FMA chains per invocation; Mesa "
                       "Turnip reaches 348.3 on the same GPU (Ventuno Q). A lower bound of the "
                       "true peak, so E is an upper bound"),
        "f64": ADRENO_623_F64}},
}


# The power mode whose clocks a machine's peaks use, as run.py records it
# (conditions.power_mode).
POWER_MODES = {"nvidia_jetson_orin_nano_8gb": "25W"}


# The half formats run on the host only, and how a build executes their arithmetic
# (native FP16 pipes, as the Cortex-A78 has, or conversion through f32, as on the i7)
# has not been established, so they have no peak: E is not shown for them.
HALF_FORMATS = ("f16", "bf16")
HALF_NO_PEAK = ("no peak: whether the build's f16/bf16 arithmetic runs on native half-precision "
                "pipes or through f32 is not established")


def peak(hardware_id, server, fmt, power_mode=None):
    """(GFLOP/s or None, derivation) of a server, or (None, None) if the machine or
    server is not in the table, or the run's power mode is not the table's."""
    mode = POWER_MODES.get(hardware_id)
    if mode is not None and power_mode != mode:
        return None, None
    if fmt in HALF_FORMATS and server in PEAKS.get(hardware_id, {}):
        return None, HALF_NO_PEAK
    return PEAKS.get(hardware_id, {}).get(server, {}).get(fmt, (None, None))
