# 2026-12-17: the Jetson clock setting, recorded and measured, and every board at board scope

## What was done

| PR | What |
|---|---|
| branes-ai/embodied-ai-schemas#180 | `PipelineResult.power_mode` and `PipelineResult.clocks`: the run conditions a record's stages share (0.64.0) |
| #62 | Each run records its clock setting, read from sysfs; fixed-clock results count as their own machine; schema pin 0.64.0 |
| #63 | The ISR stages on the Jetson under the default scaling and under `jetson_clocks`, 120 runs (`2026-12-17-clocks`) |
| branes-ai/mission-capability#20 | Each Jetson board takes the stages measured at its clock setting |
| branes-ai/mission-capability#21 | Every board at board scope: the Jetson's module reading through an estimate of its carrier |
| branes-ai/mission-capability#22 | Board masses come from datasheets, not a scale: the cards, the docs and the bench's mass record |

## The question

- **The request:** what is the Jetson clock policy, and do we need to record it?
- **The answer:** the policy is the nvpmodel mode (25 W) plus either the default DVFS scaling or
  `jetson_clocks`, which pins the CPU, GPU and memory clocks at their maximum. This repository
  recorded the mode and the CPU governor, not `jetson_clocks`. So mission-capability's max-clocks
  Jetson card borrowed the default board's stages. The effect on the cards was expected to be
  small, but the gap was a correctness problem.
- **The decisions (the user's):** measure the stages again under both settings at one commit,
  and show fixed clocks as a machine of its own, "Jetson Orin Nano (fixed clocks)".

## The clock setting (#62, embodied-ai-schemas#180)

- `power/run.py` `clocks()`: `fixed` when every online CPU's `scaling_min_freq` equals its
  `scaling_max_freq` and the GPU devfreq node's `min_freq` equals its `max_freq`; else `dvfs`.
  A 0 limit counts as unset. An unreadable active node, or a folder that can't be listed, gives
  no value rather than a guess. GPU nodes are found by a name ending in `gpu`, or by the Jetson
  names ga10b, gv11b, gp10b and gm20b. `--clocks` overrides the reading.
- **On the pages,** a fixed-clocks result counts as the machine `<hardware_id>+fixed-clocks`.
  Results that name no setting count as the default scaling's.
- **The pipeline records** keep the catalog `hardware_id`. Their ids gain `/fixed-clocks/`, and
  they carry the `power_mode` and `clocks` that all their stage runs share.
- `docs/getting-started/running.md` gives the `jetson_clocks --store` / `--restore` recipe.
- **Review:** four local CodeRabbit findings (the older GPU node names, 0 limits, the data page's
  column, unlistable folders) and one on GitHub (an unreadable active node), all fixed. One
  on-demand review, $0.50, found nothing more.

## The measurements (#63)

- **The session:** commit 08076a6, nvpmodel 25 W. The stored setting is saved, then two passes
  run: the default scaling, then `jetson_clocks` after 30 s to settle. Each pass checks that sysfs
  reads the setting it expects, and the stored setting is restored at the end (it read `dvfs`).
- **The stages:** ESKF with 32 landmarks; MSCKF with 100 features, a window of 10, and
  `--eliminate qr|schur`; tracking with 32 targets and `--batch loop|stacked`. Each in f32 and f64,
  on simd x1, simd x6, blas x6, dev-host x1, and the CUDA device and shared spaces. 60 runs a pass,
  no failures.
- **The result:**

  | Placement (energy pick) | Default scaling | Fixed clocks |
  |---|---|---|
  | CPU, power above idle | 0.125 W | 0.119 W |
  | Device, power above idle | 1.09 W (misses the rates) | 0.98 W (misses the rates) |

  The stage latencies are about the same (the ESKF's mean is 0.314 ms under both), so the
  default governor seems to reach the top CPU clock under these loads. The power above idle is lower under fixed clocks, since pinned clocks raise
  the idle itself.
- The Jetson's default records now carry `clocks: "dvfs"`, since every run they pick is from this
  session.

## mission-capability (mission-capability#20)

- `pipeline_records.stage_power(records, hardware_id, clocks)` takes only the records of the
  board's setting. A record that names no setting counts as the default scaling's, as here. An
  unknown setting is refused.
- `boards.json`: `orin-nano-gpu` is `dvfs`, and `orin-nano-gpu-maxclk` is `fixed`. The placeholder
  for the borrowed stages is gone. `compute.json`'s Jetson ISR option is `dvfs`.
- The record copy is at b69dc92 (0.64.0). The measured stages are 0.12 W on both Jetson cards. The
  shares don't move at the precision shown.
- **Review:** the local CodeRabbit review found nothing. The GitHub review found one valid point: the
  repository's rule is that a PR that replaces a placeholder updates mission-capability#8. With the
  user's OK, #8's max-clocks item is now checked, with a note that #20 resolves it.

## Every board at board scope (mission-capability#21)

- **The request:** unify the power scope on both boards.
- **Why they differ:** the Jetson's INA3221 reads `VDD_IN`, the module's input. The bench's board
  reads it at 5.01 V, so it is the output of the carrier's converter from the 19 V jack, and it
  leaves out the converter's loss and the carrier's own parts. The Ventuno's INA232 reads its
  board input. Neither board has a sensor at the other's point. So a common scope needs either a
  meter on the Jetson's board input or an estimate of its carrier.
- **The decision (the user's):** estimate the carrier, as a placeholder, rather than calibrate
  with a meter or log one on every run. The scope is the board input, since a battery feeds it.
- **The model** (`models/carrier_power.py`, `models/data/carrier_power.json`):
  board = module / efficiency + the carrier's loads. Power above idle (the stand-ins and the
  measured stages) is divided by the efficiency only. Each value has a low, nominal and high end,
  and a basis.
- **The P3768 estimate:**
  - converter efficiency 90% (85–93%), assumed;
  - the carrier's base, 0.18 W, from a third party's Joulescope check: 2.6 W at the carrier
    input against 2.18 W `VDD_IN`, on a carrier with its PCIe devices, Wi-Fi and NVMe removed;
  - the bench's own peripherals, from lsblk, lspci, lsusb and the fan state, all assumed: NVMe SSD
    0.50 W, Wi-Fi 0.30 W, Ethernet with no link 0.10 W, USB hubs and a mouse 0.20 W, fan 0.25 W;
  - loads 1.53 W in all (0.50–3.70 W).
- **Sources:** the NVIDIA forums give only the one stripped-carrier measurement and no wall or
  carrier figure from NVIDIA. The forum answer that the module runs on 5 V is not from staff, so
  the estimate cites the bench's own 5.01 V reading.
- **Where it applies:** both Jetson boards name the carrier, and so does `compute.json`'s
  `jetson-orin-nano-isr`. That option keeps its module readings in `module_baseline_w`, and a test
  checks that its `baseline_w` is them converted. The Ventuno, already at board scope, is unchanged.
- **The result:**

  | Board | Before (module) | Board input, nominal | Over the carrier range |
  |---|---|---|---|
  | Jetson Orin Nano, GPU | 9.41 W | 11.98 W | 10.6–14.8 W |
  | Jetson Orin Nano, GPU, max clocks | 11.32 W | 14.11 W | 12.7–17.0 W |
  | Ventuno Q, NPU | 13.43 W | 13.43 W | measured |

  At the nominal the Jetson still costs the least: 56% of the nano airframe's endurance, up from
  53%. Its range holds the Ventuno's power, so the cards gain a finding: a meter on the board
  input, as well as the scale, comes before ranking the boards on power. In the ISR mission the
  Jetson is 11.98 W and 41.5 min on station, down from 41.9.
- **Review:** the local and GitHub CodeRabbit reviews found nothing. 95 model tests pass, and the
  docs site checks 549 links with none broken.
- **mission-capability#8,** with the user's OK:
  - the "Power rails differ in scope" item names the estimate, and stays open;
  - a new item lists the carrier estimate's assumed values;
  - "The measured stages' power is in two scopes" is checked, resolved by #21;
  - the record-snapshot item names b69dc92, the copy since #20.
- **A slip:** one CodeRabbit watcher was started with a shell `&`. It was stopped at once and
  restarted as a background task.

## Still open

- The board masses from datasheets (mission-capability#22). The boards are built into their
  computers and won't be weighed, since that would mean taking the computers apart.
- A meter on the Jetson's board input to replace the carrier estimate.
- The concurrent run, and the detection, mapping and control stages (#47).
