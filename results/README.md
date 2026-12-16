# Results

One folder per machine, named by its hardware id (the embodied-ai-schemas
catalog id where it has one), and in it one folder per session:

    results/<machine>/<session>/<workload>_<backend>_<space>_<format>_<parameters>_<time>.json

Each file is one run, an embodied_schemas `BenchmarkResult`, written by
`power/run.py`. Do not edit them by hand. They are the source of truth.

`scripts/results_page.py` writes from them, and CI checks:

- `index.csv` and `index.json` here: one row per result file (workload,
  machine, session, backend, memory space, format, each size parameter,
  latency, energy, precision, commits, and the file), for tools and language
  models;
- `pipelines/<id>.json`: each pipeline view's composed placements per machine
  (`docs/results/<pipeline>/`), as embodied_schemas `PipelineResult` records
  naming the runs they are composed from, for mission-capability's energy and
  endurance model and other tools. `<id>` is the pipeline's id in the
  embodied-ai-schemas catalog (`isr_quadrotor`), whose stages, rates and sizes
  the view must match. Every file in `pipelines/` is generated: one no view
  writes any more is deleted, and reported by `--check`;
- `docs/results/<class>.md`, a page of charts per operator class;
  `docs/results/README.md`, the overview that links them; and
  `docs/results/data/README.md`, the same rows in a table to filter and sort.

See `docs/getting-started/running.md`.
