# 2026-12-14: i7 energy, XUE on two axes, energy pages

## What was done

| PR | What |
|---|---|
| #37 | Data session `2026-12-14-eskf-rapl`: the i7's ESKF host sweeps with RAPL energy, 74 results |
| #38 | XUE charts with X on the left axis and U and E on the right, both logarithmic; an energy page per class |

## Decisions

- **RAPL on the i7 is readable by a group, not by everyone.** The kernel made
  `energy_uj` root-only (CVE-2020-8694, a power side channel), and the i7 is shared.
  A udev rule (`/etc/udev/rules.d/99-rapl.rules`) gives it to group `rapl` at every
  boot. A process has the group only if its login shell started after the change
  (`newgrp rapl` or a new login).
- **The i7 runs are gated on other processes' CPU**, as before: wait for under 30%
  three times, rerun a run they push over one core. None needed a rerun.
- **Two Y-axes, as asked, made readable:** both axes logarithmic and padded to the
  same number of decades, so their gridlines coincide; X is a bar or a solid line,
  U and E dots or dashed lines, and each legend entry names its axis.
- **Energy is compared within a machine.** Monitors measure different things (the
  i7 and Mac a package, the Jetson its module, the Ventuno its board), so every
  label carries the scope. A reading at or below idle is still a reading (one
  Ventuno result); only the log charts leave it out.

## Findings

- **i7 ESKF energy, f64** (mJ per update above idle): k = 32: generic 3.9,
  OpenBLAS x12 2.7, SIMD x12 14.9; k = 256: SIMD x1 1011, OpenBLAS x12 1119.
  Twelve threads cost more energy per update than one at these sizes: at k = 32
  SIMD x12 is slower and five times as costly, and at k = 256 OpenBLAS is three
  times faster than one SIMD thread but uses slightly more energy.
- Latency matched the 2026-12-13 session within 6% (single-thread, BLAS) and 14%
  (12-thread SIMD).

## Still open (issue #4)

- The MSCKF-style VIO update, the second state-estimation workload.
- f16/bf16 where a backend has them; deferred until both phase-1 workloads exist.
- The IQ-8275 EVK has no power monitor, so no energy.
- Then the MPC step.
