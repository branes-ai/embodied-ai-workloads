# Micro-benchmarks

Characterization micro-benchmarks: each isolates one resource of a machine (one operator on one server) and measures its peak, to validate the XUE statistics of the workloads on different machines and environments. A measured peak checks the datasheet peak in `scripts/peaks.py`, or replaces it where the vendor publishes none.

The method, and each benchmark's results: [docs/micro-benchmarks](../docs/micro-benchmarks/README.md).

| Folder | Measures |
|---|---|
| [`vulkan-fma-peak/`](vulkan-fma-peak/) | a Vulkan GPU's peak FP32 FMA throughput |
| [`amx-fma-peak/`](amx-fma-peak/) | the peak FP32 and FP64 FMA throughput of Apple's AMX matrix units |
| [`dispatch-latency/`](dispatch-latency/) | the cost of one operation on a GPU or NPU: a host round trip, and one link of a chain |

Each folder builds on its own, outside the workloads' build.
