# 2026-12-22: the transformer on the GPUs (issue 7)

## What was done

| PR | What |
|---|---|
| branes-ai/embodied-ai-schemas#211 | 0.71.0: a GPU's busy time from its own timestamps (`gpu_timestamps`), split by kernel (`busy_by_kernel`) |
| #95 | `--space shared` and `--part gemms` on `eaw-encoder` and `eaw-decoder`. Pins MTL5 v5.30.0, synapse `adb0591` (session GPU nodes, synapse #100) and the schemas 0.71.0 |
| #96 | The pages: the vendor ceiling as its own series, and a "GPU time by kernel" table |
| this PR | Data session `2026-12-22-transformer-gpu`: 362 results |

The session was built from 67c7042 (#95) on every machine:

- **The Jetson Orin Nano (CUDA), the Mac mini M2 (Metal) and the Ventuno Q (Vulkan, Adreno 623):** 107 runs each.
  - Every configuration on the host and in shared memory.
  - The ceiling (`--part gemms --space device`) once per shape. The decoder's ceiling runs at every context, although its products do not depend on it, so it draws as a line.
- **The i7:** 41 host runs, gated on the other processes' CPU.
- **Configurations:**
  - The synthetic f32 encoders (d_model 256, 384 and 768) at seq 64, 128 and 197.
  - The synthetic f32 decoders at contexts 64, 128, 256 and 512.
  - SmolVLM-256M's text model and image encoder in the schemes the GPU computes: f32, q8_0, q6_k and q4_k. The others need stillwater-sc/mtl5#1138.
- **Timing:** 5 warm-up updates and then 10 s, as in #5. The image encoder had 1 warm-up and 3 updates.
- **Builds:** the device builds have MTL5's SIMD kernels on (Highway, the native fast GEMM, `-march=native`), as the `simd` preset does. So the host rows, and the host nodes of a shared run, use the best CPU kernels. The i7 used the `simd` preset.

## Results

p50 latency in ms: host, shared (the GPU path), and the ceiling (the products alone in the device's library).

| | i7 host | M2 host / shared / ceiling | Jetson host / shared / ceiling | Ventuno host / shared / ceiling |
|---|---|---|---|---|
| encoder d256, seq 197 | 2.16 | 5.05 / 8.42 / 1.68 | 16.0 / 8.43 / 1.46 | 26.2 / 49.7 / 16.3 |
| encoder d768, seq 197 | 13.3 | 34.0 / 14.1 / 3.06 | 235 / 26.1 / 3.76 | 314 / 122 / 86.0 |
| decoder d768, P 256 | 0.312 | 0.656 / 10.9 / 4.36 | 1.61 / 5.53 / 1.90 | 2.12 / 36.3 / 31.0 |
| SmolVLM text f32, P 256 | 10.8 | 15.9 / 256 / 105 | 33.5 / 364 / 39.4 | 48.6 / 1390 / 1490 |
| SmolVLM image f32 | 1390 | 2460 / 402 / — | 23800 / 1970 / — | 28400 / 5950 / — |
| SmolVLM image q4_k | 422 | 884 / 866 / — | 5380 / 2990 / — | 4940 / 11300 / — |

- **The image encoder is where the GPU path pays.**
  - In f32 it is 6 times faster than the host on the M2, 12 on the Jetson and 4.8 on the Ventuno.
  - In the quantized schemes it is level with the host on the M2, or up to 1.4 times faster, and 1.6 to 1.9 times faster on the Jetson.
  - On the Ventuno it is slower: about twice the host's time, with the GPU 83–86% busy, nearly all of it in `sblockgemm`. So Adreno's block-gemm shader is the cost, not waiting.
- **A token of the decoder is slower on the GPU path than on the host, on every machine.**
  - Each node waits for the GPU before the next: hundreds of waits a token for SmolVLM.
  - Even the step's products alone in the vendor library are slower than the CPU with one column: 39 ms in cuBLAS and 105 ms in MPS, against the host's 34 and 16.
  - The ceiling is a bound on the GPU path, not on the workload. Asynchronous operations on a stream (stillwater-sc/mtl5#1136) are what would close the gap.
- **The synthetic encoders** gain on the Jetson at every width, and on the M2 from d384. At d768 the GPU path takes 4.6 times its ceiling on the M2, 6.9 on the Jetson and 1.4 on the Ventuno: the attention runs on the host, and each node waits.
- **On the Adreno, MTL5's own shader is the ceiling.**
  - It reaches 32 GFLOP/s on the d768 encoder's products, above AI Hub's QNN GPU FP32 (6–12 GFLOP/s, stillwater-sc/mtl5#1078 and #1081).
  - The decoder's single-column products use the same gemm shader, `sgemm_staged`, at 0.2–0.5 GFLOP/s, not the gemv shader.
- **GPU time by kernel (Ventuno):**
  - The GPU is busy 40–71% of the encoder's window (52–90% for its ceiling), and 29–60% of the decoder's. The rest is the host's nodes and its waits.
  - In the encoders the epilogue (bias, GELU, residual) takes 12–26% of the GPU's time. In the decoders the products take almost all of it.
- **Precision:** the GPU's f32 is within 1e-7 of double for the encoders. The decoders equal the host (about 2e-4), which is set by the F16 KV cache.

## Problems, and what was done about them

- **The device builds first ran without MTL5's SIMD kernels.**
  - Their host rows would have been slower than #5's `simd` rows. The three sessions were stopped after a few minutes and their results deleted; the logs are kept as `*.highway-off` on each machine.
  - The builds were reconfigured with the `simd` options, checked in both spaces, and restarted.
- **The untracked results of the posegraph session** (#8, since merged in #94) blocked the checkout of 67c7042. They were moved to `~/eaw-results-moved/before-tgpu` on each machine.
- **The Mac's launch over ssh did not return.** The session had started; `ssh -n -f` launches it now.
- **One unreproduced failure.** In a smoke test on the Jetson before the session, an f32 SmolVLM run once printed its usage. It did not happen again, and the session had no failed run.

## Decisions

- **Shared memory only** (the user, for #7):
  - Device and copy are refused for the transformer graphs until MTL5 has GPU operations for the attention, RoPE, the embedding and the element-wise product (stillwater-sc/mtl5#1137).
  - The vendor ceiling is the blocks' products alone, in f32, in cuBLAS or MPS; on the Adreno it is MTL5's shader, with AI Hub's QNN numbers as the reference.
  - The on-chip measure is the GPU's own timestamps, kernel by kernel, on Vulkan.
- **The schema change** (the user): `gpu_timestamps` and `busy_by_kernel` in embodied-ai-schemas 0.71.0, rather than notes.
- **A workload's own GPU timestamps are kept** over the driver's device-wide reading, which goes to the notes (`power/run.py`, #95).

## Still open

- stillwater-sc/mtl5#1136 (operations on a stream), #1137 (the remaining nodes on the GPU, then device memory) and #1138 (Q4_0, Q5_0, F16 and BF16 on the GPU).
- The decoder's single-column products on Vulkan use the gemm shader, not gemv: an MTL5 issue to file.
- The ISR pipeline's detection stage is still not wired to a workload: its status names #5 and #7.
- The IQ-8275 EVK (the same Adreno 623) has no GPU rows.
- HIP awaits the cloud AMD GPU.
