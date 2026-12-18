# 2026-12-16: the pipeline record, the ISR records in mission-capability, and the empty results pages

## What was done

| PR | What |
|---|---|
| branes-ai/embodied-ai-schemas#175 | The pipeline record (0.60.0): `PipelineEntry` and the `isr_quadrotor` catalog entry, `PipelineResult`, `check_against` |
| #54 | The ISR view checked against `isr_quadrotor`, and its composed placements written to `results/pipelines/isr_quadrotor.json`; schema pin 0.60.0 |
| #56 | Every chart wrapped in a `<div>` HTML block: the MSCKF and tracking summaries and the tracking latency page rendered empty on the site |
| branes-ai/mission-capability#14 | The ISR mission reads the records: each board's compute power is its baseline plus the measured stages |
| branes-ai/mission-capability#16 | Capability cards: speed, endurance and distance per board on four reference airframes (mission-capability#15) |
| branes-ai/mission-capability#17 | The capability cards run the ISR pipeline from this repository's pipeline record (mission-capability#15) |
| branes-ai/mission-capability#18 | Board mass estimates from the boards' parts, published as a table (mission-capability#15) |
| branes-ai/mission-capability#19 | The capability cards compute at each board's estimated mass, with the mass range as the band (mission-capability#15) |

Issue #47 tracks the pipeline view; its checklist decided that the pipeline record goes in
embodied-ai-schemas (plan decision 8).

## The record

- **A definition** (`PipelineEntry`, catalog data in embodied-ai-schemas):
  - each stage has a key, a rate (or a range of rates, for detection's 10–30 Hz) and a
    coverage: `measured`, `planned` or `not_covered`;
  - a measured stage also names its workload (the results' `model_id`) and its size (the
    workload's parameters).
- **A result** (`PipelineResult`): one machine in one placement (`cpu`, `device`,
  `best_per_stage`, `mixed`).
  - Either `composed` from each stage's stand-alone runs, with the pick (`latency` or
    `energy`) and each stage's `result_ids`.
  - Or measured `concurrent`ly, with the whole run's `measured_power`. No producer
    writes these yet.
  - Stages without a result are listed in `not_measured`.
- **The derived numbers are computed fields**, so they cannot disagree with the
  measurements:
  - per stage: deadline, whether its p99 meets it, compute time per second, power at the
    mission rate;
  - per result: the busy time per executor, the total power and `keeps_rates`.

## Decisions

- **The definition is catalog data, not only a schema,** so this suite and
  mission-capability share one list of stage names, rates and sizes. This suite's view
  must match it, and CI fails when it does not.
- **A stage result may carry more parameters than its definition** (a run's `eliminate`
  or `batch`). Only the definition's keys and values must be there.
- **`keeps_rates` takes an executor's stages to run one at a time,** as the composed view
  does. Its False is the safe answer, not a proof that no core assignment keeps the rates.
- **Stage measurements must be finite, and latency not negative.** A negative mean
  would cancel another stage's busy time, and a NaN compares False with the budget.
  Negative finite energy stays valid; it clamps to 0 W.
- **The records are written beside the index** (`results/pipelines/`), not under
  `docs/`: they are data for tools, like `index.json`. Every file there is generated.
- CodeRabbit spend: embodied-ai-schemas#175, $0.75 for an on-demand review. #54, #56 and
  mission-capability#14 used included reviews; #56's on-demand offer ($4.50) was over
  budget, so it waited for the included one.

## The empty results pages (#56)

- **Symptom:** the user reported that the MSCKF and multi-target tracking summaries were empty on the site. The tracking latency page was too. The title rendered, the body didn't.
- **Cause:**
  - Each chart's `<svg>` opened a line. That is not a tag that starts a CommonMark HTML block, so Markdown parsed every chart as a paragraph, with its labels and titles as text.
  - Starlight's remark-smartypants runs that text through parse-latin's sentence parser, which overflowed its stack (`RangeError: Maximum call stack size exceeded`) on the three pages with the most chart text.
  - Astro logged the error, rendered the page empty, and the build exited 0, so the docs check passed.
- **Fix:** every chart is wrapped in `<div class="eaw-figure">`, an HTML block of type 6, and a test checks it on every page in `docs/`. The deployed pages now show 16, 8 and 44 charts.
- **Still open:** docs-kit's check passes a build that failed to render a page. That is a docs-kit change, not filed.
- **Not changed:** CodeRabbit's local review found two problems in the chart content, which were the same on main:
  - the MSCKF Mac schur f32 sweep's CPU baseline covers only 25 and 50 features;
  - the tracking energy charts move some end labels away from their lines without a leader line.

## mission-capability reads the records (mission-capability#14)

The user's decisions (2026-12-16):
- **Power:** a board's compute power is a baseline plus the measured stages' power above idle.
  - The baseline is the measured idle (eaw's: 5.28 W Jetson module, 8.41 W Ventuno board), plus a stand-in for the front end and detection. The stand-in is the bench's heavier racing run above idle on the accelerator: 4.00 W and 4.63 W.
  - The stages' power is the least-power placement that keeps every rate. On every board that is all three stages on the CPU.
- **Airframe:** a placeholder `isr-2kg`, sized to the README's example of about 300 W of flight power. A 10-inch propeller gives 304 W of electrical hover power.
- **Boards:** one compute option per flyable measured board (Jetson Orin Nano, Ventuno Q, IQ-8275 EVK). These options pair only with the `isr` mission, so the other missions' estimates are unchanged.

The results:

| Board | Compute power | Measured stages | Time on station | Stages cost |
|---|---|---|---|---|
| Jetson Orin Nano | 9.41 W | 0.13 W | 41.9 min | 0.02 min |
| Ventuno Q | 13.31 W | 0.27 W | 43.7 min | 0.04 min |
| IQ-8275 EVK | — | no power reading | not scored | — |

Estimation and tracking are 1 to 2% of the compute power. On this airframe a watt costs about 0.15 min and 100 g about 2.8 min, so the unweighed masses decide the ranking.

The placeholders are listed in mission-capability#14. They are not yet in that repository's tracking issue, mission-capability#8, which waits for the user's OK.

## Capability cards in mission-capability (mission-capability#15, #16)

- **Why:** the user pointed out that the repo's pitch is mission capability instead of TOPS and TDP, but its site reported only rate, latency and watts. The user had mission-capability#8 updated with the ISR placeholders, and filed #15: simple, universally useful metrics for speed, endurance and distance.
- **The user's decisions (2026-12-16):**
  - four reference airframes: nano 0.25 kg, 5-inch 0.97 kg (`rp1`), ISR 2 kg, heavy 6.1 kg;
  - unweighed boards shown as a band over a plausible mass range;
  - each metric's share measured against a no-compute baseline. I took that as power 0 and mass 0 with the latency unchanged, and the PR says so.
- **What it does:**
  - **Metrics:** speed is the highest safe speed of one reference profile (stop within 20 m, hold a 10 m turn); endurance and distance are at the energy-optimal speeds.
  - **Boards:** each board's power and latency come from its Phase 2 runs with all three pipelines going at once, at their mission rates.
  - **Page:** `models/capability.py --page` writes the page, and the site's landing page leads with it.
- **The result:** compute's share of endurance is 46 to 71% on the nano airframe, 7 to 19% on the 2 kg one and 3 to 7% on the heavy one. On the nano airframe each board's mass band is wider than the spread between boards, so the boards must be weighed before they can be ranked.
- **Review:**
  - CodeRabbit found five problems, four of them valid and fixed with tests: a partial set of runs, a partial load, a run at another rate, and a run with no frames.
  - The fifth, figures missing from the repository, was wrong.
  - Two on-demand reviews, $0.50 each.
- **Placeholders:** with the user's OK, mission-capability#8 got a section "The capability cards (#15, #16)": the nano airframe, the reference profile, the boards' mass ranges (Jetson 60–250 g, Ventuno 40–200 g), the no-compute baseline, the stand-in inputs and the heavy airframe's top speed.

## The cards read the pipeline record (mission-capability#17)

- **The request:** wire the pipeline records into the capability cards.
- **The decision (the user's):** each board's card runs the ISR stack, composed as the ISR mission composes it (mission-capability#14), rather than adding the record's stages to the three stand-ins or showing both:
  - the measured stages (IMU, VIO, tracking) from `isr_quadrotor.json` on the board's `hardware_id`, on the least-power placement that keeps every rate (the CPU on every board);
  - the stand-ins for the stages not measured yet: the full-load racing run's idle plus its power above idle;
  - the latency: the inspection stand-in's p99 under full load.
- **The numbers:** Jetson GPU 9.41 W (5.28 + 4.00 + 0.13), max clocks 11.33 W, Ventuno NPU 13.43 W (8.52 + 4.63 + 0.27). The measured stages are 1–2% of the power today. The Jetson's latency drops from 41.4 to 36.3 ms, since it no longer takes the scouting pipeline's p99. The Jetson card matches the ISR mission's Jetson option exactly, and a test checks it. The Ventuno card is 0.12 W above its ISR option because it takes the bench run's own idle.
- **Review:** CodeRabbit's one finding (the agreement test compared only the baseline) was valid and fixed. One on-demand review, $0.25.
- **Still open:** the max-clocks Jetson reuses the record's Jetson stages, since this repository records the nvpmodel mode and the CPU governor but not `jetson_clocks`. With the user's OK it is now in mission-capability#8. Resolved on 2026-12-17 ([the clock setting](2026-12-17-clock-policy.md)).

## Board mass estimates (mission-capability#18)

- **The request:** instead of weighing the boards, estimate each one's mass as PCB + SoC + memory + 15% of SoC and memory for other components + heat sink, assert a nominal mass per board, and publish the table as a ballpark.
- **The model** (`models/board_mass.py`): PCB = area × (thickness × FR-4 + layers × copper × coverage), for the module or SoM and its carrier; a package = its envelope × 2.0 g/cm³; a heat sink = its envelope × fill × aluminium, plus the fan.
- **The result:** Jetson Orin Nano developer kit 97 g (66 g without the carrier); Ventuno Q 129 g (61 g). The PCBs and heat sinks are nearly all of it, and the 15% allowance is under 1 g.
- **Checks:** the Orin Nano kit weighs 176 g and the Orin NX module 28 g, both about 1.8× the estimate. The connectors aren't in the formula, so the page calls the nominal a floor.
- **Sources:** the Ventuno's board (160 × 100 mm), SoM (57.5 mm) and memory (2 × 8 GB LPDDR5) are from Arduino's ABX00181 datasheet; the QCS8275 package (25 × 25 × 2.76 mm) from Qualcomm. NVIDIA doesn't publish the Orin package or memory sizes, so those are assumed, as are the layer counts and the heat sinks.
- **The cards** list the estimate beside each unweighed board's mass range; the bands are unchanged.
- **Review:** the local CodeRabbit review found the Ventuno's SoC named QCS8300 (the datasheet says QCS8275; the device tree reports the qcs8300 family) and that a weighed board would still show the estimate. Both were fixed. The GitHub review found nothing.
- **Placeholders:** with the user's OK, the assumed sizes are now in mission-capability#8.

## The cards compute at the estimated mass (mission-capability#19)

- **The request:** make the cards compute at the nominal estimated mass.
- **The change:** each card computes at the board's estimate (97 g Jetson, 129 g Ventuno), or at its weighing once its range is a point. A board with a range and no estimate is refused. The range stays as the band, and the figures mark the nominal with a dot.
- **The result:** compute costs 53–61% of the endurance on the nano airframe at the estimated masses (46–71% over the bands), and 3–5% on the heavy one. At the estimated masses the Jetson at default clocks costs the least on every airframe. The bands are still wider than the spread between the boards on the nano airframe, so the page keeps "weigh before ranking".
- **Review:** the local CodeRabbit review found that the Limits bullet named passives as missing, though the 15% allowance covers them, and that two tests would fail once a board is weighed. Both were fixed. The GitHub review found nothing.
- **Followed up:** with the user's OK, the #8 item added for #18 now says the shortfall is "mostly connectors and mechanical parts", not "connectors and passives".

## Findings

- The records reproduce the published ISR view. The CPU placement uses 37 ms of compute a
  second at 1.16 W on the i7, 43 ms at 0.18 W on the Mac, 115 ms on the Ventuno, 116 ms on
  the EVK (no monitor) and 126 ms on the Jetson. Every device placement has
  `keeps_rates: false`.
- embodied-ai-schemas 0.49.0 to 0.60.0 changed nothing this suite reads: the 133 existing
  tests and the results check passed on 0.60.0 before any other change.

## Still open (#47)

- mission-capability: the board masses from datasheets (they decide the capability cards'
  ranking), and one power scope on both boards. Followed up in
  [2026-12-17-clock-policy.md](2026-12-17-clock-policy.md): the boards won't be weighed, and
  both boards are at board scope (mission-capability#21).
- The concurrent run: a pipeline driver in `runner/`, written as `concurrent` records.
- The detection, mapping and control stages.
- A batched gemm in MTL5.
