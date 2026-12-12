# Results

Every number on this page comes from a result file under [`results/`](https://github.com/branes-ai/embodied-ai-workloads/tree/main/results), one per run, in the [embodied-ai-schemas](https://github.com/branes-ai/embodied-ai-schemas) `BenchmarkResult` format. `scripts/results_page.py` writes this page from them, and CI fails if the page and the files disagree.

- **Latency:** wall time per update after warm-up, in milliseconds, including any copies the memory space needs.
- **Energy:** joules per update, from the average power over the timed window with the idle power subtracted, in millijoules. Its source and scope follow it: a Jetson's INA3221 monitors measure the module's input, RAPL only the CPU package. A dash means no power monitor was read.
- **Error:** the largest error against a reference computed in a wider format, as each workload defines it.

How to run and publish a session: [Running the workloads](../getting-started/running.md).

No sessions have been published yet.
