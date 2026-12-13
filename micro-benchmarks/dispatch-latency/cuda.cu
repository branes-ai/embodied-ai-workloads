// dispatch-latency, CUDA: the cost of one kernel launch, as a round trip from the
// host, as one link of a chain of dependent launches on a stream, and as one node
// of a CUDA graph of the same chain.
#include "common.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

#define CU(x)                                                                              \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess)                                                             \
            throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_));     \
    } while (0)

__global__ void add_one(unsigned* v) { v[0] += 1u; }

int main(int argc, char** argv) {
    const dl::options o = dl::parse(argc, argv);
    try {
        cudaDeviceProp p;
        CU(cudaGetDeviceProperties(&p, 0));
        int rt = 0, drv = 0;
        CU(cudaRuntimeGetVersion(&rt));
        CU(cudaDriverGetVersion(&drv));
        char name[300];
        std::snprintf(name, sizeof name, "%s (compute %d.%d, runtime %d, driver %d)", p.name, p.major,
                      p.minor, rt, drv);
        dl::header("CUDA", name, o);

        unsigned* v = nullptr;
        CU(cudaMalloc(&v, sizeof(unsigned)));
        cudaStream_t s;
        CU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        // On s, finished before the first launch: a non-blocking stream does not wait
        // for the default stream, where a plain cudaMemset may still be running.
        CU(cudaMemsetAsync(v, 0, sizeof(unsigned), s));
        CU(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1;
        CU(cudaEventCreate(&e0));
        CU(cudaEventCreate(&e1));
        unsigned long long expected = 0;

        // 1. Launch one kernel and wait for it.
        std::vector<double> host, devt;
        for (int i = 0; i < o.warmup + o.samples; ++i) {
            const double t0 = dl::now_us();
            CU(cudaEventRecord(e0, s));
            add_one<<<1, 1, 0, s>>>(v);
            CU(cudaGetLastError());
            CU(cudaEventRecord(e1, s));
            CU(cudaStreamSynchronize(s));
            const double t1 = dl::now_us();
            ++expected;
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= o.warmup) { host.push_back(t1 - t0); devt.push_back(ms * 1e3); }
        }
        dl::row("round trip: launch + synchronize", dl::summarize(host));
        dl::row("one launch on the device clock (events)", dl::summarize(devt));

        // 2. A chain of launches on one stream: each waits for the one before.
        host.clear();
        devt.clear();
        for (int i = 0; i < 2 + o.chains; ++i) {
            const double t0 = dl::now_us();
            CU(cudaEventRecord(e0, s));
            for (int k = 0; k < o.chain; ++k) add_one<<<1, 1, 0, s>>>(v);
            CU(cudaGetLastError());
            CU(cudaEventRecord(e1, s));
            CU(cudaStreamSynchronize(s));
            const double t1 = dl::now_us();
            expected += o.chain;
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= 2) { host.push_back((t1 - t0) / o.chain); devt.push_back(ms * 1e3 / o.chain); }
        }
        dl::row("chained on a stream: per launch, host clock", dl::summarize(host));
        dl::row("chained on a stream: per launch, device clock", dl::summarize(devt));

        // 3. The same chain captured once into a CUDA graph and launched whole.
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int k = 0; k < o.chain; ++k) add_one<<<1, 1, 0, s>>>(v);
        CU(cudaStreamEndCapture(s, &g));
        CU(cudaGraphInstantiate(&ge, g, 0));
        host.clear();
        devt.clear();
        for (int i = 0; i < 2 + o.chains; ++i) {
            const double t0 = dl::now_us();
            CU(cudaEventRecord(e0, s));
            CU(cudaGraphLaunch(ge, s));
            CU(cudaEventRecord(e1, s));
            CU(cudaStreamSynchronize(s));
            const double t1 = dl::now_us();
            expected += o.chain;
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= 2) { host.push_back((t1 - t0) / o.chain); devt.push_back(ms * 1e3 / o.chain); }
        }
        dl::row("chained in a CUDA graph: per node, host clock", dl::summarize(host));
        dl::row("chained in a CUDA graph: per node, device clock", dl::summarize(devt));

        unsigned got = 0;
        CU(cudaMemcpy(&got, v, sizeof got, cudaMemcpyDeviceToHost));
        const bool ok = got == unsigned(expected);
        std::printf("check: the word is %u, %s %llu launches\n", got, ok ? "matching" : "NOT matching",
                    expected);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(s);
        cudaFree(v);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "dispatch-latency: %s\n", e.what());
        return 1;
    }
}
