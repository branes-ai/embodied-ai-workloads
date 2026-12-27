# Running the workloads

How to build the workloads, run one, measure its energy, and publish a session of results.

## Build

The workloads are C++20, built with CMake 3.22 or newer. Where the compiler has C++23's `<stdfloat>` (GCC 13 or later; not Apple clang or Clang's libc++ yet), the build is C++23 and the workloads also compute in `f16` and `bf16` ([Number formats](#number-formats)); the configure step prints which (`EAW_HALF_FORMATS`). MTL5 comes in through `FetchContent` at the commit `CMakeLists.txt` pins (`EAW_MTL5_COMMIT`), so every result names the MTL5 it measured. synapse, the transformer stage, comes in the same way after it (`EAW_SYNAPSE_COMMIT`), headers only, so it builds on that same MTL5; a machine without network access points `-DFETCHCONTENT_SOURCE_DIR_SYNAPSE` (and `FETCHCONTENT_SOURCE_DIR_MTL5`) at checkouts of the pins.

```bash
cmake --preset gcc            # or clang; Release, in build/gcc
cmake --build build/gcc -j4
```

A device backend is one of MTL5's own options, set at configure time: `-DMTL5_WITH_CUDA=ON`, `-DMTL5_WITH_METAL=ON`, `-DMTL5_WITH_VULKAN=ON` or `-DMTL5_WITH_HIP=ON`. A build with a device backend can run every memory space; one without runs only `host`.

The `host` space has four kinds of CPU build, each a preset:

| Preset | Host path | Threads |
|---|---|---|
| `gcc` / `clang` | MTL5's generic kernels | one |
| `simd` | MTL5's native SIMD kernels over Highway (`MTL5_WITH_HIGHWAY`, `MTL5_NATIVE_FAST_GEMM`, `MTL5_NATIVE_ARCH`) | `MTL5_NUM_THREADS`, default one |
| `blas` | the system BLAS and LAPACK (`MTL5_WITH_BLAS`, `MTL5_WITH_LAPACK`) | the BLAS's own setting, such as `OPENBLAS_NUM_THREADS` |
| `mkl` / `aocl` | the CPU vendor's own BLAS and LAPACK: Intel's MKL (`BLA_VENDOR=Intel10_64lp`), AMD's AOCL (`BLA_VENDOR=AOCL_mt`, CMake 3.27 or newer) | `MKL_NUM_THREADS`, `BLIS_NUM_THREADS` |

A result records which one ran in `conditions.runtime_version` ("MTL5 generic", "MTL5 native SIMD", "MTL5 over openblas", "MTL5 over mkl") and its host threads in `conditions.threads`, and the results pages draw a line for each. On Apple clang, pass `-DMTL5_NATIVE_ARCH_FLAGS=-mcpu=native` to the `simd` configure; on a core GCC does not recognise for `-march=native`, give its flags the same way (the Arduino Ventuno Q: `-march=armv8.2-a+dotprod+fp16+rcpc -mtune=cortex-a78c`). Accelerate reports no thread count, so a Mac's BLAS results have none.

The vendor build is each CPU vendor's own library, beside OpenBLAS, which every machine runs as its `blas` build (stillwater-sc/mtl5#1113): MKL on Intel, AOCL on AMD, and the pages draw it as its own kind. The `aocl` build needs an MTL5 pin whose `blas_vendor()` names AOCL (stillwater-sc/mtl5#1198), since an older one calls it `blis`; configure stops on an older pin. Source MKL's environment before configuring `mkl` (`source /opt/intel/oneapi/setvars.sh`); configure `aocl` with CMake 3.27 or newer, whose FindBLAS is the first to know AOCL (the other presets keep the 3.22 minimum), and `-DCMAKE_PREFIX_PATH=<AOCL install>` and run with `LD_LIBRARY_PATH=<AOCL install>/lib` (MTL5's `tools/build_aocl.sh` builds AOCL from AMD's sources).

The Python side (power sampling, validation and the results page) needs Python 3.10 or newer and the result format:

```bash
python3 -m pip install -r requirements.txt
```

## Run one workload

Each workload is one executable, `eaw-<workload>`, that writes one result to standard output:

```bash
build/gcc/workloads/gemm/eaw-gemm --machine intel_core_i7_12700k --n 256 --format f64 --space host
```

| Option | Meaning |
|---|---|
| `--machine ID` | the hardware id: the embodied-ai-schemas catalog id where the machine has one, such as `intel_core_i7_12700k` or `nvidia_jetson_orin_nano_8gb` |
| `--format` | the number format: `f64`, `f32`, and `f16` or `bf16` where the build has them ([Number formats](#number-formats)) |
| `--space` | `host`, `device`, `shared` or `copy` (see below) |
| `--warmup W` | untimed updates first (100) |
| `--updates U` | timed updates (1000) |
| `--duration S` | time updates for S seconds instead, for an energy measurement |
| `--rate HZ` | pace the updates to a loop rate; the result counts the deadlines missed |
| `--out FILE` | write the result there instead of standard output |

Each workload adds its own size options:

| Workload | Size option | One update |
|---|---|---|
| `eaw-gemm` | `--n N` | C = A B for n x n matrices |
| `eaw-eskf` | `--landmarks K` | one predict and one update of a 15-state error-state EKF, with K landmarks (3K measurement rows) |
| `eaw-msckf` | `--features L`, `--window W`, `--eliminate qr\|schur` | one camera frame of an MSCKF-style visual-inertial filter: the IMU and W cloned poses (15 + 6W states), updated from L features seen in every clone (2W rows each) |
| `eaw-mtt` | `--targets N`, `--batch loop\|stacked` | one frame of a multi-target tracker: N constant-velocity Kalman filters (6 states each), gated against every detection and associated by greedy nearest neighbour |
| `eaw-mpc` | `--horizon N`, `--method condensed\|riccati` | one step of a linear time-varying MPC for a quadrotor (12 states, 4 inputs): the input over a horizon of N 10 ms stages, with no constraints |
| `eaw-posegraph` | `--poses N`, `--factor supernodal\|simplicial\|cholmod` | one Gauss-Newton step of a 6-DoF pose graph of N poses (a SLAM back end's solve): the sparse normal equations of its 6(N − 1) unknowns assembled, factored and solved; the host only |
| `eaw-encoder` | `--model FILE`, `--seq N`, `--threads T` | one run of a model file's ViT encoder blocks (synapse) over N tokens |
| `eaw-decoder` | `--model FILE`, `--context P`, `--threads T` | one decoder step of a model file's Llama blocks (synapse): one token, with P tokens in the KV cache |

`eaw-encoder` is the transformer stage's encoder, on [synapse](https://github.com/branes-ai/synapse) (issue [#5](https://github.com/branes-ai/embodied-ai-workloads/issues/5)). One update runs the model's L blocks over N tokens of d_model floats, as llama.cpp's clip.cpp runs a SigLIP encoder: LayerNorm, the Q, K and V projections, bidirectional attention over all N tokens, the output projection and the residual; then LayerNorm, the FFN up projection, GELU, the down projection and the residual. The activations are f32, as synapse computes; the weights are in the file's schemes, which name the result's variant (below). It runs on a team of `--threads` threads of MTL5's pool (default: the physical cores), and has no `--format` or `--space`: it runs on the host. Its precision is the output's error against the same blocks in double with the same weights (dequantized) and GELU's tanh form, which ggml and synapse compute (synapse's goes through binary16, as ggml's table does), normwise, with the cosine similarity of the two. With quantized weights that is the arithmetic's error, not the weights': synapse quantizes the activations to Q8_0 or Q8_K for its integer dot products, and the reference has exact activations. The weights' own error against F32 is measured with `--reference` (below), on released models. Its memory is synapse's: the weights in their scheme (`memory.model_mb`) and the session's arena and states (`memory.allocated_mb`), in MB of 10⁶ bytes.

`eaw-decoder` is the transformer stage's decoder step, on the same synapse. Its model file is a Llama model, which synapse's `load_llama` builds as llama.cpp's `llm_build_llama` does: per block RMSNorm, the Q, K and V projections with RoPE, attention over the KV cache, the output projection and the residual; RMSNorm, a SwiGLU FFN and the residual; then the logits, through the token embeddings (tied). Before the timed updates it decodes P random tokens one by one, filling the cache with P positions; each update then decodes the next token at position P, over P + 1 positions, overwriting its own K and V, so every update does the same work. The KV cache is F16, synapse's only format, which the result records as the parameter `kv_cache` (the results page draws each format apart). Its precision compares the step's logits with the same model in double over the whole sequence (K and V unrounded): normwise, with the cosine similarity and the KL divergence of the reference's next-token distribution from the step's (`precision.kl_divergence`, in nats). Its memory counts the KV cache of P + 1 positions in `memory.allocated_mb`.

The model files are synthetic, written with GGUF's own writer (`gguf`, in `requirements.txt`) by `models/synthetic.py`, since latency, energy and memory depend on the shapes and not on the weights: random weights, the same for one seed, under the tensor names of a llama.cpp mmproj file. The files go to `models/cache/`, which git ignores; each result's notes name its file, the seed and the writer's version.

**Schemes.** A file's product weights are in classes, each in its own scheme: attention (`attn`: the Q, K, V and output projections), FFN (`ffn`) and, in a decoder, the embeddings (`embd`: the token embeddings, which the logits are projected with). The schemes are synapse's: `f32`, `f16`, `bf16`, `q4_0`, `q5_0`, `q8_0`, `q4_k` and `q6_k`; the norm weights and biases stay f32, as llama-quantize keeps them. gguf-py quantizes F16 to Q8_0; `models/kquants.py`, a numpy port of ggml's reference quantizers that gives ggml's bytes bit for bit, quantizes Q4_K and Q6_K. A K-quant needs rows of whole 256-value blocks, so a weight whose rows are not (every weight with d_model 384 inputs) falls back as llama-quantize falls it back, Q4_K to Q5_0 and Q6_K to Q8_0. The file records the scheme asked for each class (`eaw.quant.attn`, ...), and the workloads name the result's variant from it, checking every weight against it: `q4_k` when every class is in one scheme, `q4_k (q5_0 fallback)` when some weights fell back, `attn q4_k, ffn f32, embd f32` when the classes differ. A file without those keys, such as a released model, is named by its weights' one scheme, or `mixed`.

The sweep writes every shape in every scheme (`decoder-d768-q4_k.gguf`, ...) and, at d_model 256, each class alone in each quantized scheme with the rest in f32 (`decoder-d256-ffn_q4_k.gguf`, ...), which measures each class on its own: 83 files, about 330 MB.

```bash
python3 models/synthetic.py sweep      # models/cache/encoder-d256.gguf, -d384, -d768 (heads 4, 6, 12; FFN 4 d_model)
                                       # and decoder-d256.gguf, ... (as many KV heads; FFN 768, 1024, 2048; vocabulary 1024),
                                       # each in every scheme
python3 models/synthetic.py decoder --d-model 768 --heads 12 --scheme q4_k --embd q6_k \
    --out models/cache/decoder-d768-attn_q4_k-ffn_q4_k-embd_q6_k.gguf   # attention and FFN Q4_K, embeddings Q6_K
build/gcc/workloads/encoder/eaw-encoder --machine intel_core_i7_12700k \
    --model models/cache/encoder-d768-q8_0.gguf --seq 197
build/gcc/workloads/decoder/eaw-decoder --machine intel_core_i7_12700k \
    --model models/cache/decoder-d768-q4_k.gguf --context 512
```

**Released models.** `models/released.py` fetches a released model, pinned to a Hugging Face revision and checked against its SHA-256: SmolVLM-256M-Instruct's text model (Llama, d_model 576, 30 layers, 9 heads and 3 KV heads, vocabulary 49280) and its image encoder (an mmproj file: SigLIP, d_model 768, 12 layers, a 512 × 512 image in 16 × 16 patches, 1024 tokens, and the idefics3 projector to 64 tokens of 576). It then writes each in every scheme, from the released F16 widened to F32: the classes are as above, and the encoder's projector (`mm.model.fc`) is a class of its own, `proj`. Every other key and tensor of the release is kept as released, and the file records the release it came from (`eaw.released.repo`, `revision`, `file`, `sha256`), which the result records in `reproducibility.dependencies.model` and its notes, with the model's name in the parameter `model`. The two files are 518 MB; copy `models/cache/` to a machine without access to Hugging Face, and `check` it there.

`--reference FILE` measures a run against another file of the same model, its F32 one: synapse runs both on the same input (the same tokens, or the same image), and the precision is the run's against that run (`precision.reference_format` names its scheme), so with quantized weights it is the weights' error as well as the arithmetic's. A released model's precision is measured this way: SmolVLM's text model is not one the double reference computes (it is not plain Llama, as `eaw-decoder` checks), and the image encoder has no double reference. An mmproj file runs synapse's whole image encoder (`load_clip`): one update is the patch embedding, the 12 blocks and the projector over one image tile of random normalized pixels, and the file needs `--reference`. The summary page has a table of a released model's schemes, with each one's latency, energy, weights and precision.

```bash
python3 models/released.py fetch        # models/cache/SmolVLM-256M-Instruct-f16.gguf and its mmproj
python3 models/released.py schemes      # smolvlm-256m-f32.gguf, -f16, ..., smolvlm-256m-mmproj-f32.gguf, ...
python3 models/released.py check        # on a machine they were copied to
build/gcc/workloads/decoder/eaw-decoder --machine intel_core_i7_12700k --context 256 \
    --model models/cache/smolvlm-256m-q4_k.gguf --reference models/cache/smolvlm-256m-f32.gguf
build/gcc/workloads/encoder/eaw-encoder --machine intel_core_i7_12700k --seq 1024 \
    --model models/cache/smolvlm-256m-mmproj-q4_k.gguf --reference models/cache/smolvlm-256m-mmproj-f32.gguf
```

In session 2026-12-19-transformer (all five machines at one commit, the workloads' default threads, the physical cores), SmolVLM's text model at P = 256 took 10.7 ms a token in F32 on the i7, 8.1 ms in Q4_K (Q5_0 fallback, since d_model 576 is not whole 256-value blocks for most products), and 35–46 ms in F32 on the Jetson, the Ventuno Q and the EVK. On the Arm boards Q4_K is slower than Q8_0: its smaller weights do not make up for the dearer unpacking. The image encoder took 1.4 s an image in F32 on the i7 and 25–27 s on the Arm boards, 0.4 s and 5 s in Q4_K. Against F32, Q4_K's KL divergence is 0.29 nats (0.22 on the Mac) and its image embeddings' cosine 0.95; Q8_0's are 0.006–0.008 and 0.9993. The summary pages' scheme tables have every scheme on every machine.

**F16 and BF16 equal F32 here.** SmolVLM's checkpoint is BF16, and the F16 release holds those values exactly (F16 has more mantissa bits). So the F32 file is the BF16 weights widened, and the F16 and BF16 files hold the same values: their error against F32 is synapse's arithmetic alone, which leaves the outputs unchanged on every machine (a relative error of 0, text and image). Another model released in F16 from F32 weights would show BF16's rounding.

`eaw-encoder` and `eaw-decoder` run on a device backend with `--space shared`. In the backend's shared memory, synapse runs each node MTL5 has a GPU operation for on the GPU: the products, the norms, the biases, the activations and the residual adds. The rest runs on the host: the attention, RoPE, the embedding and the FFN's element-wise product. Every operation waits for the GPU before the next. `device` and `copy` are refused until MTL5 has GPU operations for every node (stillwater-sc/mtl5#1137). `--part gemms --space device` is the vendor ceiling: the same products alone, in f32 in device memory, in cuBLAS, MPS, or MTL5's own shader on Vulkan. On Vulkan a run records the GPU's own time by shader as its utilization. In session 2026-12-22-transformer-gpu the GPU path made SmolVLM's image encoder 5 to 12 times faster in f32, but a decoder token was slower than on the host on every machine (the session log has the tables).

`eaw-eskf` runs on a device backend as a hybrid, since MTL5's device path has products, Cholesky and single right-hand-side solves but no additions or transposes: those operations run on the device, and the additions, transposes and Jacobians on the host. In `device` space each step copies what the host side needs; in `shared` space the host works on the same buffers. It has no `copy` space, which would time the same copies. Where the factorization runs is MTL5's own policy: a build with LAPACK linked has Metal and Vulkan factor matrices below their GPU crossover orders on the host (Metal from order 6144; Vulkan never, by default). The device builds here link no LAPACK, so every backend factors on its device. Its precision is the same filter run in a wider type (double for `f32`, long double for `f64`): one period of the trajectory (2000 steps) up to 96 measurement rows, and above that 2000 × (96 / rows)³ steps, never fewer than 20; the result says how many. A run fails if the filter does not track the trajectory.

`eaw-msckf` is the multi-state constraint Kalman filter of Mourikis and Roumeliotis (2007). One step is one camera frame at 20 Hz: ten IMU samples propagate the state and the covariance, L features (each seen by all W clones) update it, and the current pose is cloned in place of the oldest. Each feature's 3D position is eliminated from its rows by `--eliminate`:
- **`qr`** (the default): the classic MSCKF. A Householder QR of the feature's 2W × 3 Jacobian projects its rows onto the left null space; the L(2W − 3) stacked rows are compressed by a second QR to 6W rows; S = H P Hᵀ + R is factored by Cholesky, and P is updated in Joseph form.
- **`schur`**: information form. Each feature is marginalized by a Schur complement, and the sum Y updates P in square-root information form: P = L Lᵀ and I + Lᵀ Y L by Cholesky, then P⁺ = L (I + Lᵀ Y L)⁻¹ Lᵀ.

The two give the same filter in exact arithmetic (in `f64` they agree to 1e-9), with different kernels: `qr` is QR-heavy, and `schur` is gemm-heavy and factors two N × N matrices. They differ in `f32`. The Schur complement is a normal-equations form, which squares the conditioning: `schur` in `f32` leaves P 10–40% from the reference, and it can fail: the run exits with an error when P or I + LᵀYL is no longer positive definite in `f32`. Where it fails depends on the arithmetic (the build, its thread count and the device), not only on the size. In the 2026-12-14 sessions, every machine had failed runs at 800 features and at a window of 40, most had them from 200 to 400 features, and a few runs failed at 25 features or at 100 features with a window of 5 or 10. No `qr` run failed, and `qr` stays within about 0.2%. Both filters add a small stabilizing noise to P each frame, (0.3 mm)². Without it, P's condition number reaches about 4e9 (each new clone is an exact copy of the IMU pose, and the global position and yaw are unobservable), and in `f32` P turns indefinite within a few frames.

Every run starts from a converged state: a host double filter that has filled its window and run 2W updates. The first update of a fresh filter, after W − 1 frames without one, is not a step a running filter takes. The state is rounded to the run's format, and the filter and its reference both start from it. The device spaces are the same hybrid as `eaw-eskf`'s: MTL5 has no QR on a device, so in `qr` the QRs run on the host. The precision is the same filter in a wider type: one period (200 frames) while the reference's work stays under 2 GFLOP, fewer above it, never fewer than 10. A run fails if the filter does not track the trajectory: a position RMSE of 0.5 m or more over that replay, which starts from the same state as the timed run. As for `eaw-eskf`, the work per update counts what MTL5 can run on a device (the products, the factorizations and the solves) in every space; the QRs, the per-feature algebra and the IMU integration run on the host and are not counted.

`eaw-mtt` is the ISR pipeline's tracking stage ([#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)). One step is one frame at 20 Hz for N targets, each a 6-state constant-velocity Kalman filter measured as a geolocated 3D position (2 m noise). The frame predicts every track, forms each track's innovation covariance S = H P Hᵀ + R and its inverse, gates every track against every detection by its Mahalanobis distance, assigns the gated pairs by increasing distance (greedy global nearest neighbour, on the host), and updates each assigned track in Joseph form. Each frame has 90% of the targets detected plus N / 4 clutter points, so the products keep one shape; the targets fly circles at a constant density, so the association is as hard at every N. The tracks start on the targets and are neither created nor deleted. `--batch` says how the N filters run:
- **`loop`** (the default): one small filter per track, as tracker code is usually written: per track, two products for the predict, two for H P Hᵀ, a 3 × 3 Cholesky and three solves for S⁻¹, and one 3 × 3 by 3 × M product for its gating. On a device every one is a call.
- **`stacked`**: where every track shares the model, a few large products: the predict and H P Hᵀ as products over the stack of covariances (6N × 6), with a block transpose on the host between them, and the gating as one N × 12 by 12 × M product, from d² = zᵀAz − 2(Ah)ᵀz + hᵀAh. The 3 × 3 inverses run on the host, since MTL5 has no batched factorization.

Both modes update each assigned track with its own small products; a batched gemm (the plan's first device prerequisite) would stack those too. The device spaces are the same hybrid as `eaw-eskf`'s. The work per update counts what ran on the device side, the products and in `loop` the factorizations and solves, averaged over the timed frames, since the number of tracks updated varies by frame. The precision is the same tracker in a wider type: one period (1000 frames) up to 64 targets, then 1000 × (64 / N)² frames, never fewer than 20; the result says how many track-frames the two associated differently. A run fails if the tracks do not follow the targets: more than 1% of the track-frames of the precision replay more than 10 m from their targets, or more than 1% of the tracks at the timed run's last frame. A track that loses its target is neither deleted nor restarted, so it coasts away, and one such track would dominate an RMSE: at 1024 targets, 2 of the 1024 tracks lose their targets after the scenario's first period.

`eaw-mpc` is the control step: a linear time-varying model predictive controller for a quadrotor (12 states: position, velocity, roll, pitch and yaw, body rates; 4 inputs: the collective thrust and three torques). The reference is eaw-eskf's figure-eight. Each 10 ms stage's thrust, attitude and body rates, by differential flatness, give that stage's linear model: the translational dynamics, the ZYX Euler-rate kinematics and the rigid body's gyroscopic term, linearized there and discretized by the series of exp(A dt) to convergence. One step solves for the inputs over a horizon of N stages that minimize the quadratic cost of the deviation from the reference and of the inputs, with the hover model's infinite-horizon cost as the terminal cost and no constraints. It applies the first input, and moves the plant (the same linear model plus a random disturbance) on by one stage. `--method` says how the problem is solved:
- **`condensed`** (the default): the states eliminated. The 12N × 4N prediction matrix is built by one 12 × 12 by 12 × 4N product a stage; the Hessian H = WᵀW + R (4N × 4N, W the weighted prediction matrix) is one product, factored by Cholesky, and solved for the 4N inputs. Its work grows as N³.
- **`riccati`**: the backward Riccati recursion, N stages of 12 × 12 and 4 × 4 products, a 4 × 4 Cholesky and 12 solves each. Its work grows as N.

The two give the same input in exact arithmetic; the precision check flies the other method too, on the host in double, and fails the run if its inputs differ by more than 1e-8 of the largest. It flies only as many of the replay's steps as its own 2 GFLOP budget allows, so the agreement covers a prefix of the replay: for a `riccati` run at N = 200, the first 5 steps, since `condensed` costs about 3 GFLOP a step there. They differ in `f32`: the condensed Hessian's conditioning grows with N, so at N = 200 its inputs are 0.1% to 0.5% from the reference (session 2026-12-18-mpc), where `riccati` stays below 5e-7 at every horizon. The device spaces are the same hybrid as `eaw-eskf`'s; the transposes, the additions, the free response and the plant run on the host. The precision is the closed loop in a wider type (double for `f32`, long double for `f64`; on Apple silicon long double is double, and the result's reference format says `f64`, as for `eaw-eskf`): one period (2000 steps) while the reference's work stays under 2 GFLOP, fewer above it, never fewer than 5, and at most about a minute of the timed run's steps (a device `riccati` step is dispatch-bound: 150 ms at N = 50 on the Jetson's GPU). At N = 200 `condensed` is about 3 GFLOP a step, so a long double reference takes minutes where long double is a software f128 (AArch64 Linux). A run fails if the closed loop does not track the reference: a position RMSE of 5 cm or more. The loop starts on the reference, and the disturbance moves it off.

`eaw-posegraph` is the sparse workload, a SLAM back end's solve. Its graph is synthetic and seeded: a robot walks a lattice of 1 m cells on 4 floors, like a parking garage (forward, a turn 20% of the time, a ramp 10%), in a box of S × S cells a floor with S = max(4, ⌈√(N / 8)⌉), so each cell is visited about twice. Each true pose is its cell and heading, jittered by 5 cm and 0.05 rad on each axis. The edges are the odometry between consecutive poses and, at each pose, a loop closure to the earliest and to the latest earlier pose more than 10 back in the same cell, each measured with 2 cm and 0.002 rad of noise; 1000 poses have 1771 edges, 772 of them loop closures. The start estimate is the odometry composed from the first pose, so it drifts. Pose 0 is fixed, and the unknowns are the other poses' 6 (N − 1) perturbations on SO(3) × R³, with the residuals' Jacobians at the first order of the right Jacobian. One timed update is one Gauss-Newton step from the start: every edge linearized, H = Σ JᵀΩJ and b assembled into H's fixed pattern (6 × 6 blocks), factored, solved, and every pose retracted. The fill-reducing ordering (AMD's, or nested dissection's from MTL5's multilevel separators, whichever leaves the factorization less work: AMD at 1000 poses, nested dissection from 5000, and at 10000 it halves the work) and the symbolic analysis are made once, before the warm-up, as a back end does while its graph's edges stay the same. `--factor` picks the factorization:

- **`supernodal`** (the default): MTL5's supernodal LDLᵀ, on one core; its triangular solves use MTL5's threads.
- **`simplicial`**: MTL5's up-looking LLᵀ, column by column, on one core.
- **`cholmod`**: CHOLMOD's supernodal LLᵀ, the vendor row, in `f64` only, with its own ordering; it needs the `blas` preset configured with `-DMTL5_WITH_SUITESPARSE_CHOLMOD=ON` (SuiteSparse installed), since CHOLMOD runs on the BLAS and only that build's result records the BLAS and its threads. The result's `reproducibility.dependencies` names CHOLMOD's version.

The work of a step (`utilization.work_per_update`) is the factorization's and the solves' at the chosen ordering, Σ c_j (c_j − 1) + 4 nnz(L) for L's column counts c_j; the linearization and the assembly are not counted, and a `cholmod` run's work is counted at MTL5's ordering, not CHOLMOD's. The precision is the timed update's: the first step's solution in the run's format against the same step in a wider format (double for `f32`, long double for `f64`, as for `eaw-mpc`) with the `supernodal` factorization, relative to its largest entry. The reference is one factorization, so where long double is a software f128 (AArch64 Linux) it takes minutes past 10000 poses. A run fails if 3 steps in its own format do not bring the cost per edge under 20 (a converged estimate's is 6 (1 − (N − 1) / E), 2.5 to 3 here), and a `simplicial` or `cholmod` run fails if its first step in double differs from the `supernodal` one's by more than 1e-8 of the largest entry. In `f32` the step's error grows with N, from 4e-4 at 1000 poses to 2e-2 at 10000 (the i7), as H's conditioning grows, yet the steps converge to the same cost: Gauss-Newton corrects each step's error at the next.

The memory spaces are those of MTL5's `mtl5_bench`. Each one says what the time includes:

| Space | Operands | What is timed |
|---|---|---|
| `host` | host memory | the host path |
| `device` | device memory | the device operation only |
| `shared` | shared (managed) memory | the device operation, with any page migration |
| `copy` | host memory | copy to the device, the operation, and copy back |

### Number formats

`--format` takes `f64` and `f32` everywhere, and `f16` (IEEE binary16) and `bf16` (bfloat16) in a build with C++23's `std::float16_t` and `std::bfloat16_t`: GCC 13 or later, which the i7, the Ventuno Q and the IQ-8275 EVK have, and the Mac's Apple clang does not. The Jetson's own GCC 11 lacks them; its half builds use `g++-13` from the ubuntu-toolchain-r PPA (`-DCMAKE_CXX_COMPILER=g++-13`, in build directories of their own). The half formats run in the `host` space only: no MTL5 device backend computes in them, so a device run says so and stops. On the `blas` build a half run calls no BLAS (the BLAS has no half routines for MTL5 to dispatch to), so it is MTL5's generic code under that build's label; the sessions run half formats on the generic and SIMD builds. Their reference is double, as for `f32`. A half run has no peak in the XUE analysis, so no E: whether the build's half arithmetic runs on native half-precision pipes (the Cortex-A78 has them) or through f32 (the i7) has not been established.

**GCC 13 on AArch64 gets bf16 constants wrong with `+fp16`.** With FP16 in `-march` (the SIMD builds' `-march=armv8.2-a+fp16…`, or `-march=native` on a Cortex-A78), GCC 13.3 and 13.4 load a bf16 constant that fits FMOV's immediate with the f16 encoding: `bf16(1.5)` arrives as 0.125, the bf16 value of f16 1.5's bits. Every `T(1.5)` or `T(2)` in a workload is then wrong, and the run fails by orders of magnitude where the generic build flies. GCC 15 is right, and f16 is unaffected. A bf16 run checks for this first and stops with the reason (`eaw::bf16_arithmetic_ok`), so on the Arm boards bf16 is measured on the generic builds only.

**What flies in 16 bits.** A run that fails its check writes no result, so the results pages show only the runs that fly. Measured on the i7, the Ventuno Q, the IQ-8275 EVK and the Jetson (session 2026-12-18-half, every CPU build), with the same boundaries on all four but two marginal runs: tracking in `f16` (`loop`) flew at 1024 targets on the i7's generic build, and in `bf16` (`stacked`) at 4 targets on the Jetson's SIMD builds. The errors are from the i7's generic build:

| Workload | `f16` | `bf16` |
|---|---|---|
| `eaw-eskf` | fails at every size from 1 landmark: S is not positive definite | fails likewise |
| `eaw-msckf` | fails at every size from a window of 2 and 10 features: S (`qr`) or a feature's HᵀH (`schur`) is not positive definite | fails likewise |
| `eaw-mtt` | `--batch loop` flies at 1 to 64 targets (within 0.2% to 5%), and fails from 128, where the targets are up to about 800 m out and f16's spacing there is 0.5 m; `stacked` flies at 4 and fails from 8 targets: its gate forms products of absolute coordinates (z zᵀ), and a coordinate past 256 m squares past f16's largest value, 65504 | flies at 1 or 2 targets, within 6.5%; fails from 4 (the stacked form at 4 is marginal: it lost one track late in some runs) |
| `eaw-mpc` | `riccati` flies at every horizon to 200, within 0.4%; `condensed` to N = 50 (2.6%), and fails from 100: the Hessian is not positive definite | `riccati` flies at every horizon, within 3%; `condensed` to N = 20 (9%), and fails from 50 |

The covariance filters fail in 16 bits because a covariance spans many orders of magnitude and each update subtracts nearly equal numbers (P − KHP, and S = HPHᵀ + R from it), which leaves P or S indefinite after a few steps; a 6-state filter per track holds in `f16`. The stacked tracker fails in `f16` for range, not precision: its gate expands (z − h)ᵀA(z − h) into terms in z zᵀ to make it one product over all tracks, and the scenario's coordinates grow with the number of targets (about 310 m at 8), past what squares within f16's range; the loop form subtracts first. The MPC step has no covariance: `riccati` works on well-scaled 12 × 12 and 4 × 4 matrices and holds; the condensed Hessian's conditioning grows with the horizon, as it does in `f32` (0.1% to 0.5% at N = 200).

**Integer formats and NPUs.** The workloads have no integer format, and the NPUs on these machines (the Apple Neural Engine through Core ML, the Hexagon through QNN) cannot run them:
- The NPU runtimes execute neural-network graphs (convolutions, products, activations), in FP16 (the bench's detector runs on the Hexagon in FP16) or in int8 with a quantization scale fixed per tensor ahead of time. Their operator sets have no Cholesky, triangular solve or QR, which the filters and the Riccati recursion need every step, in either format.
- In int8, a fixed scale gives about two significant digits over one range, against the orders of magnitude a covariance spans; the covariance filters already fail in `f16` and `bf16`, with 11 and 8 significant bits and a floating exponent.
- What an int8 NPU could run is a control law with its gains computed offline (an LQR, or an explicit MPC): a 4 × 12 product per step, 48 multiply-adds. One NPU invocation costs 213 µs on the Neural Engine and 330 to 350 µs on the Hexagon ([micro-benchmarks](../micro-benchmarks/README.md), `dispatch-latency`), so that product is faster on the CPU. It is also another controller: the MPC step here linearizes along the trajectory and solves for its gains every step.

So the state-estimation and control stages are placed on the CPU or the GPU, and an NPU serves the perception stages (detection) that are made of network graphs.

## Measure energy and save the result

`power/run.py` runs a workload, samples the machine's power, completes the result, validates it and saves it under `results/<machine>/<session>/`:

```bash
python3 power/run.py --machine nvidia_jetson_orin_nano_8gb --session 2026-12-12 --power jetson \
    -- build/gcc/workloads/gemm/eaw-gemm --n 256 --duration 20
```

It measures the idle power first (`--idle`, 10 s), then samples throughout the run. The workload prints a marker before and after its timed updates, and only the samples between them count. The energy per update is the mean power over that window, minus the idle power, times the window, divided by the number of updates. One update usually takes far less than the monitors' sampling period, so energy needs a long run: use `--duration` with 10 s or more. With fewer than 10 samples in the window, no power is recorded, and the result's notes say why.

| `--power` | Machine | What it measures | Access |
|---|---|---|---|
| `jetson` | Jetson | the INA3221 monitors; the module's input rail (`VDD_IN`) is the total | any user |
| `rapl` | Intel x86 | the CPU package only, not the board | root (`energy_uj` is root-only on recent kernels) |
| `ina232` | Arduino Ventuno Q | the INA232 on the board's 20 V USB-C input: the whole board | any user |
| `powermetrics` | Mac (Apple silicon) | the SoC's CPU + GPU + ANE power (`Combined Power`), not the memory or the board; one sample per 100 ms | root, through `sudo -n`: allow the one command without a password (below) |
| `file:PATH[:SCALE]` | any | a sysfs file that reports power, scaled to watts (default 1e-6) | depends on the file |
| `none` | any | nothing; latency and precision only | |

For `powermetrics`, add a sudoers rule on the Mac once, with `sudo visudo -f /etc/sudoers.d/powermetrics`. It allows exactly the command the backend runs, and no other arguments (an open rule would let `powermetrics -o` write any file as root). The comma is escaped, as sudoers requires:

```text
USER ALL=(root) NOPASSWD: /usr/bin/powermetrics --samplers cpu_power\,gpu_power -i 100
```

Replace `USER` with the account that runs the workloads.

Check it with `sudo -n -l /usr/bin/powermetrics --samplers cpu_power,gpu_power -i 100`: it prints the command when the rule allows it, and fails with "a password is required" otherwise.

It also records the OS, the CPU governor, the power mode (`nvpmodel` on a Jetson, or `--power-mode`) and this repository's commit, with `-dirty` when the tree has uncommitted changes. Publish only results from a clean tree.

### The clock setting

Each result also records `clocks`: `fixed` when every CPU's and the GPU's clock floor equals its ceiling, as `jetson_clocks` leaves a Jetson, and `dvfs` when a governor may scale any of them. It is read from sysfs (`scaling_min_freq` and `scaling_max_freq` of each CPU, `min_freq` and `max_freq` of the GPU's devfreq node), so it needs no root; the memory clock can be read only by root and is left out. On macOS there is no cpufreq, so nothing is recorded; `--clocks fixed|dvfs` sets it by hand.

A run with fixed clocks is its own machine on the results pages and in the pipeline records: "Jetson Orin Nano (fixed clocks)", next to the Jetson under its governors, so it never replaces the governors' run as the newest. A run from before `clocks` was recorded counts as the governors'. To run a Jetson session at fixed clocks:

```sh
sudo jetson_clocks --store ~/jetson_clocks.conf   # the governors' setting, to put back
sudo jetson_clocks                                 # pin CPU, GPU and memory at the power mode's maximum
# ... the session ...
sudo jetson_clocks --restore ~/jetson_clocks.conf
```

## Utilization, for the XUE analysis

Each result records what the results pages' XUE analysis needs (`utilization`, embodied-ai-schemas 0.45.0; the `matrix` server 0.49.0): the FMA work per update in flops, the server, the timed window and the server's busy time over it. The pages compute X = work × updates / window, U = busy / (window × units) and E = X / the server's peak in `scripts/peaks.py`.

| Run | Server | Busy time | Where it is read |
|---|---|---|---|
| a host build (`--space host`) | `cpu`: the FP and vector pipes of all the machine's physical CPU cores, whatever number the run used | the process's CPU time | the workload itself (`getrusage`, or `GetProcessTimes` on Windows) |
| a host build over Accelerate, on Apple silicon | `matrix`: the AMX units, one per CPU cluster (they, not the cores' pipes, run Accelerate's BLAS) | the process's CPU time, capped at the window times the units: the cores that feed the units, an upper bound of the units' busy time | the workload itself (`getrusage`) |
| a device space on the Ventuno Q | the GPU | the DRM engine time | `/proc/<pid>/fdinfo` (`drm-engine-*`), between the markers |
| a device space on the IQ-8275 EVK | the GPU | the busy fraction, sampled every 0.2 s | `/sys/class/kgsl/kgsl-3d0/gpubusy` |
| a device space on a Jetson | the GPU | the load, sampled every 50 ms | the GPU's `load` file in sysfs (0-1000) |
| a device space on a Mac | the GPU | the active residency | `powermetrics`, with `--power powermetrics` (the sudoers rule above) |

A device run whose GPU busy time cannot be read records no utilization; its notes keep the host's CPU time.

## Publish a session

A session is one machine's runs, at one commit of this repository and of MTL5.

1. Run the workloads on the machine with `power/run.py --session <date>[-label]`. Lab machines are run by hand, not on a schedule, since they are powered on for the session.
2. Regenerate the pages and the index: `python3 scripts/results_page.py`. It writes a page of charts per operator class (`docs/results/<class>.md`, the classes listed in the script's `CLASSES`), the [Results](../results/README.md) overview that links them, the [Results data](../results/data/README.md) page (every row, to filter and sort), `results/index.csv` and `results/index.json` (the same rows, for tools and language models), and, for each pipeline view, its composed placements in `results/pipelines/<id>.json` as embodied-ai-schemas `PipelineResult` records. It fails if a pipeline view's stages, rates or sizes differ from the embodied-ai-schemas pipeline of that id. A new workload gets a class page of its own until `CLASSES` places it; a class page no workload needs any more is deleted.
3. Open a pull request with the new `results/<machine>/<session>/` folder and the generated files. CI validates every result against embodied_schemas, checks that each file's `hardware_id` is its machine folder, and checks that the pages and the index match the files.
4. On merge, the site redeploys with the new results.

The charts are on the class pages listed on [Results](../results/README.md), and every number on the [Results data](../results/data/README.md) page.
