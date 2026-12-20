// eaw_mcu: the command line the host sends (see workloads.hpp).
#include "workloads.hpp"

#include <cstdio>
#include <cstring>

namespace eaw_mcu {

void command(const char* line, samples& s) {
    char workload[16], format[8], variant[16] = "";
    unsigned size = 0, warmup = 0, min_updates = 0, size2 = 10;
    double duration = 0;
    if (std::sscanf(line, "run %15s %7s %u %u %u %lf %15s %u", workload, format, &size, &warmup,
                    &min_updates, &duration, variant, &size2) < 6) {
        writef("eaw_mcu error unrecognized command: %s\n", line);
        return;
    }
    // The host workloads' own limits on the size, and sane ones on the schedule:
    // sscanf's %u takes "-1" as 4294967295.
    unsigned max_size = 0;
    if (std::strcmp(workload, "gemm") == 0) max_size = 1024;
    else if (std::strcmp(workload, "eskf") == 0) max_size = 4096;
    else if (std::strcmp(workload, "mpc") == 0) max_size = 500;
    else if (std::strcmp(workload, "mtt") == 0) max_size = 4096;
    else if (std::strcmp(workload, "msckf") == 0) max_size = 4096;
    if (size < 1 || size > max_size || size2 < 2 || size2 > 64 || warmup > 1000000u || min_updates > 100000000u ||
        !(duration >= 0.0 && duration <= 86400.0)) {
        writef("eaw_mcu error out of range: %s\n", line);
        return;
    }
    schedule sched;
    sched.warmup = warmup;
    sched.min_updates = min_updates < 1 ? 1 : min_updates;
    sched.duration_s = duration;
    bool ok = false;
    if (std::strcmp(workload, "gemm") == 0) ok = gemm(format, size, sched, s);
    else if (std::strcmp(workload, "eskf") == 0) ok = eskf(format, size, sched, s);
    else if (std::strcmp(workload, "mpc") == 0) ok = mpc(format, size, variant, sched, s);
    else if (std::strcmp(workload, "mtt") == 0) ok = mtt(format, size, variant, sched, s);
    else if (std::strcmp(workload, "msckf") == 0) ok = msckf(format, size, size2, variant, sched, s);
    if (!ok) writef("eaw_mcu error no such workload or format: %s %s\n", workload, format);
}

} // namespace eaw_mcu
