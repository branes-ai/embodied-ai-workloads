// dispatch-latency, Metal: the cost of one compute dispatch, as a round trip from
// the host (one command buffer each) and as one link of a chain of dependent
// dispatches in one command buffer.
#include "common.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString* const kSource =
    @"#include <metal_stdlib>\n"
     "kernel void add_one(device uint* v [[buffer(0)]]) { v[0] += 1u; }\n";

int main(int argc, char** argv) {
    @autoreleasepool {
        const dl::options o = dl::parse(argc, argv);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "dispatch-latency: no Metal device\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:nil error:&err];
        if (!lib) { std::fprintf(stderr, "dispatch-latency: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"add_one"] error:&err];
        if (!pso) { std::fprintf(stderr, "dispatch-latency: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        auto* word = static_cast<uint32_t*>(buf.contents);
        *word = 0;
        dl::header("Metal", dev.name.UTF8String, o);
        uint64_t expected = 0;

        // n dependent dispatches in one command buffer: a serial compute encoder runs
        // them in order, each seeing the one before's write (the buffer is tracked).
        auto run = [&](int n, double* gpu_us) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            for (int i = 0; i < n; ++i)
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "dispatch-latency: command buffer failed\n");
                std::exit(1);
            }
            *gpu_us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        };

        std::vector<double> host, devt;
        for (int i = 0; i < o.warmup + o.samples; ++i) {
            @autoreleasepool {
                double g = 0;
                const double t0 = dl::now_us();
                run(1, &g);
                const double t1 = dl::now_us();
                ++expected;
                if (i >= o.warmup) { host.push_back(t1 - t0); devt.push_back(g); }
            }
        }
        dl::row("round trip: encode + commit + wait", dl::summarize(host));
        dl::row("one command buffer on the GPU clock", dl::summarize(devt));

        host.clear();
        devt.clear();
        for (int i = 0; i < 2 + o.chains; ++i) {
            @autoreleasepool {
                double g = 0;
                const double t0 = dl::now_us();
                run(o.chain, &g);
                const double t1 = dl::now_us();
                expected += uint64_t(o.chain);
                if (i >= 2) { host.push_back((t1 - t0) / o.chain); devt.push_back(g / o.chain); }
            }
        }
        dl::row("chained: per dispatch, host clock", dl::summarize(host));
        dl::row("chained: per dispatch, GPU clock", dl::summarize(devt));

        const bool ok = *word == uint32_t(expected);
        std::printf("check: the word is %u, %s %llu dispatches\n", *word, ok ? "matching" : "NOT matching",
                    static_cast<unsigned long long>(expected));
        return ok ? 0 : 1;
    }
}
