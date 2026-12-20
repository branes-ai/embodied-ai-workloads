// eaw_mcu: the workloads the firmware runs (issue 79). Each runs one size and
// format on a schedule and reports it (bench.hpp); false for a format it does
// not offer.
#pragma once

#include "bench.hpp"

#include <cstddef>

namespace eaw_mcu {

bool gemm(const char* format, std::size_t n, const schedule& sched, samples& s);
bool eskf(const char* format, std::size_t landmarks, const schedule& sched, samples& s);
bool mpc(const char* format, std::size_t horizon, const char* method, const schedule& sched,
         samples& s);
bool mtt(const char* format, std::size_t targets, const char* batch, const schedule& sched, samples& s);

/// Run one command line, "run <workload> <format> <size> <warmup> <min_updates>
/// <duration_s> [<variant>]" (the variant: mpc's method, mtt's batch), and report it;
/// anything else gets an "eaw_mcu error" line.
void command(const char* line, samples& s);

} // namespace eaw_mcu
