# Results

One folder per machine, named by its hardware id (the embodied-ai-schemas
catalog id where it has one), and in it one folder per session:

    results/<machine>/<session>/<workload>_<backend>_<space>_<format>_<parameters>_<time>.json

Each file is one run, an embodied_schemas `BenchmarkResult`, written by
`power/run.py`. Do not edit them by hand. `scripts/results_page.py` writes
`docs/results/README.md` from them, and CI checks both. See
`docs/getting-started/running.md`.
