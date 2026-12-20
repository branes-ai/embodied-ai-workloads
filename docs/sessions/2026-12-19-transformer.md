# 2026-12-19: the transformer (issue 5), its quantization sweeps and SmolVLM on five machines

## What was done

| PR | What |
|---|---|
| #75 | The encoder block (`eaw-encoder`) on synapse: a ViT encoder block (SigLIP's) over N tokens |
| #76 | The decoder step (`eaw-decoder`): one token through a Llama model with a KV cache of P tokens |
| #77 | Quantization: every synapse scheme per weight class, ggml's Q4_K and Q6_K quantizers ported bit for bit (`models/kquants.py`) |
| #78 | A released model, SmolVLM-256M-Instruct (text model and image encoder) in every scheme, with `--reference` to measure each against its F32 |
| #81 | The schemes table puts Q6_K after Q8_0, in bit order |
| this PR | Data session `2026-12-19-transformer`: 1670 results, 334 on each of the five machines |

The session, on the i7, the Jetson Orin Nano, the Mac mini M2, the Ventuno Q and the IQ-8275 EVK, all built from 3a524e7 (#78):

- **SmolVLM's image encoder:** every scheme against its F32, 1 warm-up and 3 updates.
- **SmolVLM's text model:** every scheme at contexts 64, 128, 256 and 512, against its F32.
- **Synthetic sweep:** all 83 files, the encoder at seq 64, 128 and 197 and the decoder at contexts 64 to 512. 5 warm-up updates, then 10 s timed.
- **Threads:** the workloads' default, the physical cores, on the CPU only (synapse has no device backend).
- **Model files:** written on the i7 (`models/released.py schemes`, `models/synthetic.py sweep`) and copied to the other machines, since none of them has gguf-py. The SHA-256s were checked after the copy.

## Results, SmolVLM

Text model at P = 256 (p50 per token), image encoder per image (p50); KL and cosine against F32:

| machine | text F32 | text Q8_0 | text Q4_K | Q4_K KL | image F32 | image Q8_0 | image Q4_K | image Q4_K cosine |
|---|---|---|---|---|---|---|---|---|
| i7-12700K | 10.7 ms | 8.2 ms | 8.1 ms | 0.29 | 1.4 s | 0.5 s | 0.4 s | 0.952 |
| Mac mini M2 | 15.5 ms | 11.9 ms | 13.0 ms | 0.22 | 2.5 s | 0.9 s | 0.9 s | 0.958 |
| Jetson Orin Nano | 35.1 ms | 28.8 ms | 37.9 ms | 0.29 | 24.8 s | 5.6 s | 5.5 s | 0.953 |
| IQ-8275 EVK | 41.0 ms | 36.5 ms | 45.5 ms | 0.29 | 25.8 s | 5.4 s | 5.1 s | 0.953 |
| Ventuno Q | 46.2 ms | 40.4 ms | 49.1 ms | 0.29 | 26.7 s | 5.2 s | 4.9 s | 0.953 |

- **Q4_K on the Arm boards** (the Q5_0 fallback for most of the text model's products, since d_model 576 is not whole 256-value blocks) is slower than Q8_0: its smaller weights do not make up for the unpacking. On the i7 the two are level.
- **Q8_0** costs little: KL 0.006–0.008, image cosine 0.9993.
- **F16 and BF16 equal F32 exactly** on every machine, text and image. SmolVLM's checkpoint is BF16, and the F16 release holds it exactly, so the three files hold the same values (see the running guide).
- **The image encoder** at 25–27 s an image in F32 on the Arm boards is far from any camera rate. In Q4_K it is 5 s.

## Problems, and what was done about them

- **Wrong timings in PR #78's text.** The running guide quoted 99 ms a token and 11 s an image on the i7, from runs made while another session's build loaded it (a load of 48). This session measures 10.7 ms and 1.4 s, and the guide now quotes the session.
- **The i7's gate counted our own workload.** `others-cpu.sh` excluded the earlier workloads by name but not `eaw-encoder` and `eaw-decoder`, so the first runs were reported as disturbed and retried. They were added to the exclusion list, and the running session picked that up.
- **A variable clobbered on a retry.** The session script's cleanup after a disturbed run reused the outer loop's `f`, so the rest of that model file's sizes ran with a results file as `--model`, and failed. Six runs on the i7 failed this way; failed runs write no result, so no wrong data. The variable was renamed, and the six were rerun with `ONLY=` (the expected labels minus the completed ones). The other machines are not gated and never retried.
- **`arduino-cli` on the Ventuno during its session.** Looking for the Ventuno's MCU (#79) ran `arduino-cli`, which downloaded its tools during seven decoder runs. Their medians were unchanged but their maxima up to 9 ms against 4–5 ms; the seven were rerun on the quiet board, and the reruns replace them.
- **The EVK has no git.** A `git` shim on its PATH printed 3a524e7, the commit its binaries (built on the Ventuno) and scripts come from, so its results record it.

## Decisions

- **Every scheme of SmolVLM, against F32 with `--reference`:** SmolVLM is not plain Llama, so the double reference cannot compute it, and the image encoder has none (#78).
- **K-quant fallback as llama-quantize does it** (Q4_K → Q5_0, Q6_K → Q8_0 for rows that are not whole 256-value blocks), the variant saying so (#77, the user's choice).
- **The MCU and AOCL work is separate:** low-end MCUs on the pages (#79, plan in #80) and AOCL as an MTL5 CPU backend (stillwater-sc/mtl5#1113).

## Still open

- The transformer on a device: synapse has no GPU backend, so every result here is CPU.
- The wrap-up of #72–#77 that the earlier sessions left (CHANGELOG entries are in place; this log covers #75–#78).
