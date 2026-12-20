# Documentation map

These documents are published at <https://branes-ai.github.io/embodied-ai-workloads/>. The site is generated from this folder on every merge to main: edit the documents here, never the site. [`index.mdx`](index.mdx) is the site's landing page, and this file is its documentation map.

| Folder | Contents |
|---|---|
| [getting-started/](getting-started/introduction.md) | [Introduction](getting-started/introduction.md), [Running the workloads](getting-started/running.md) |
| [micro-benchmarks/](micro-benchmarks/README.md) | [Micro-benchmarks](micro-benchmarks/README.md): characterization benchmarks that measure each server's peak, to validate the XUE statistics |
| [results/](results/README.md) | [Results](results/README.md): per operator class, an XUE summary (throughput, utilization and efficiency across the sizes, and at the nominal size) with its latency and energy pages (gemm: [summary](results/gemm/README.md), [latency](results/gemm/latency.md), [energy](results/gemm/energy.md); ESKF: [summary](results/eskf/README.md), [latency](results/eskf/latency.md), [energy](results/eskf/energy.md); MSCKF: [summary](results/msckf/README.md), [latency](results/msckf/latency.md), [energy](results/msckf/energy.md); multi-target tracking: [summary](results/mtt/README.md), [latency](results/mtt/latency.md), [energy](results/mtt/energy.md); the MPC step: [summary](results/mpc/README.md), [latency](results/mpc/latency.md), [energy](results/mpc/energy.md); the transformer's encoder: [summary](results/encoder/README.md), [latency](results/encoder/latency.md), [energy](results/encoder/energy.md); its decoder step: [summary](results/decoder/README.md), [latency](results/decoder/latency.md), [energy](results/decoder/energy.md)), the ISR drone pipeline composed from them ([summary](results/isr/README.md), [latency](results/isr/latency.md), [energy](results/isr/energy.md)), then the [Results data](results/data/README.md) table, generated from `results/` by `scripts/results_page.py`; do not edit |
| [plan/](plan/workload-suite/README.md) | [The embodied AI workload suite](plan/workload-suite/README.md), [MCU targets](plan/mcu-targets/README.md) (published on the architecture site) |
| sessions/ | Dated session records (`YYYY-MM-DD-short-topic.md`), not published |

A plan (`plan/`) or an architecture decision (`adr/`) is published on the [architecture site](https://branes-ai.github.io/architecture/), alongside every other repo's plans and decisions and their status, rather than here.
