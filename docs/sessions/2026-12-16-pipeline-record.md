# 2026-12-16: the pipeline record in embodied-ai-schemas, and the ISR view's records

## What was done

| PR | What |
|---|---|
| branes-ai/embodied-ai-schemas#175 | The pipeline record (0.60.0): `PipelineEntry` and the `isr_quadrotor` catalog entry, `PipelineResult`, `check_against` |
| #54 | The ISR view checked against `isr_quadrotor`, and its composed placements written to `results/pipelines/isr_quadrotor.json`; schema pin 0.60.0 |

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
- CodeRabbit spend: embodied-ai-schemas#175, $0.75 for an on-demand review; #54, an
  included review with no findings.

## Findings

- The records reproduce the published ISR view. The CPU placement uses 37 ms of compute a
  second at 1.16 W on the i7, 43 ms at 0.18 W on the Mac, 115 ms on the Ventuno, 116 ms on
  the EVK (no monitor) and 126 ms on the Jetson. Every device placement has
  `keeps_rates: false`.
- embodied-ai-schemas 0.49.0 to 0.60.0 changed nothing this suite reads: the 133 existing
  tests and the results check passed on 0.60.0 before any other change.

## Still open (#47)

- mission-capability reading `results/pipelines/isr_quadrotor.json` into its energy and
  endurance model.
- The concurrent run: a pipeline driver in `runner/`, written as `concurrent` records.
- The detection, mapping and control stages.
- A batched gemm in MTL5.
