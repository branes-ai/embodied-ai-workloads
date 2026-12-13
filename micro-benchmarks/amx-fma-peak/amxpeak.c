// amxpeak: measures the peak FP32 FMA throughput of Apple's AMX matrix units, the
// server that Accelerate's BLAS runs on, for the XUE efficiency of those runs.
//
// Apple does not document AMX. The instructions are issued with the encoding that
// https://github.com/corsix/amx reverse-engineered: .word 0x00201000 | op << 5 | Xn.
// Each fma32 in matrix mode is a 16 x 16 outer product, 256 FMAs (512 flops), into
// one of four f32 accumulator tiles of the Z register file; the loop rotates over
// the four tiles, so the FMAs carry no dependence on each other.
//
// An Apple silicon chip has one AMX unit per CPU cluster, shared by the cluster's
// cores. The program runs N threads at a QoS class that places them on the P or the
// E cluster, and reports the throughput of each placement, so the per-unit peaks and
// their sum can be read off. With --sgemm it also times Accelerate's cblas_sgemm,
// a real kernel on the same units, as a cross-check.
//
//   amxpeak [--seconds S] [--sgemm]
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#ifdef AMXPEAK_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

// "0%1" turns the register name x<N> into the literal 0x<N>; the subtraction turns
// that hexadecimal reading back into N (corsix/amx, aarch64.h).
#define AMX_OP_GPR(op, gpr)                                                             \
    __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))"           \
                     : : "i"(op), "r"((uint64_t)(gpr)) : "memory")
#define AMX_SET() __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 0)" : : : "memory")
#define AMX_CLR() __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 1)" : : : "memory")
#define AMX_LDX(p) AMX_OP_GPR(0, p)
#define AMX_LDY(p) AMX_OP_GPR(1, p)
#define AMX_FMA64(operand) AMX_OP_GPR(10, operand)
#define AMX_FMA32(operand) AMX_OP_GPR(12, operand)

// fma32/fma64 operand, matrix mode: Z row in bits 20-25, whose low bits pick the
// accumulator tile (two bits for f32's 4 tiles, three for f64's 8), X and Y offsets 0.
#define TILE(t) ((uint64_t)(t) << 20)

static const uint64_t BLOCK = 1u << 16;  // fma32 per timing block
#define MAX_THREADS 64
#define CLOCKS 1024   // per-thread "GFLOP/s@GHz" list

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

struct job {
    int f64;          // 0: fma32, 16 x 16 = 256 FMAs; 1: fma64, 8 x 8 = 64 FMAs
    qos_class_t qos;
    double seconds;
    _Atomic int* ready;   // threads at the start line
    _Atomic int* start;
    uint64_t ops;     // fma32 issued in the timed window
    double t0, t1;
    double ghz;       // the clock of the core it ran on, timed after the window
};

// The calling thread's core clock in GHz: a chain of dependent integer adds, one per
// clock, timed. It tells a P core (3.49 GHz on the M2) from an E core (2.42 GHz).
static double core_ghz(void) {
    const uint64_t iters = 5000000;  // x 8 adds
    uint64_t x = 0, n = iters;
    double t0 = now();
    __asm__ volatile(
        "1:\n"
        "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
        "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
        "subs %1, %1, #1\n b.ne 1b\n"
        : "+r"(x), "+r"(n));
    return iters * 8.0 / (now() - t0) / 1e9;
}

static void* worker(void* arg) {
    struct job* j = arg;
    // 64 bytes of small values, as 16 floats or 8 doubles: X and Y registers.
    static const float f32[16] __attribute__((aligned(64))) = {
        1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f,
        1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f, 1e-3f};
    static const double f64[8] __attribute__((aligned(64))) = {
        1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3};
    atomic_fetch_add(j->ready, 1);
    while (!atomic_load(j->start)) {}
    AMX_SET();
    if (j->f64) { AMX_LDX(f64); AMX_LDY(f64); } else { AMX_LDX(f32); AMX_LDY(f32); }
    uint64_t ops = 0;
    double t0 = now(), t;
    do {
        if (j->f64) {
            for (uint64_t i = 0; i < BLOCK; i += 8) {
                AMX_FMA64(TILE(0)); AMX_FMA64(TILE(1)); AMX_FMA64(TILE(2)); AMX_FMA64(TILE(3));
                AMX_FMA64(TILE(4)); AMX_FMA64(TILE(5)); AMX_FMA64(TILE(6)); AMX_FMA64(TILE(7));
            }
        } else {
            for (uint64_t i = 0; i < BLOCK; i += 8) {
                AMX_FMA32(TILE(0)); AMX_FMA32(TILE(1)); AMX_FMA32(TILE(2)); AMX_FMA32(TILE(3));
                AMX_FMA32(TILE(0)); AMX_FMA32(TILE(1)); AMX_FMA32(TILE(2)); AMX_FMA32(TILE(3));
            }
        }
        ops += BLOCK;
        t = now();
    } while (t - t0 < j->seconds);
    AMX_CLR();
    j->ghz = core_ghz();
    j->ops = ops;
    j->t0 = t0;
    j->t1 = t;
    return NULL;
}

// GFLOP/s of n_p threads at the P cluster's QoS and n_e at the E cluster's, run
// together: every thread waits at a start line until all are there, and the flops
// of all of them are divided by the window from the first start to the last end.
// clocks gets each thread's "GFLOP/s@GHz". -1 if a thread cannot be created.
static double run(int f64, int n_p, int n_e, double seconds, char clocks[CLOCKS]) {
    const double flops_per_op = f64 ? 128.0 : 512.0;
    int n = n_p + n_e, made = 0;
    pthread_t th[MAX_THREADS];
    struct job jobs[MAX_THREADS];
    _Atomic int ready = 0, start = 0;
    if (n > MAX_THREADS) return -1;
    for (int i = 0; i < n; ++i, ++made) {
        jobs[i] = (struct job){f64, i < n_p ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND,
                               seconds, &ready, &start, 0, 0, 0, 0.0};
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, jobs[i].qos, 0);
        const int rc = pthread_create(&th[i], &attr, worker, &jobs[i]);
        pthread_attr_destroy(&attr);
        if (rc != 0) break;
    }
    while (atomic_load(&ready) < made) {}
    atomic_store(&start, 1);
    for (int i = 0; i < made; ++i) pthread_join(th[i], NULL);
    if (made < n) {
        fprintf(stderr, "amxpeak: could not create thread %d of %d\n", made + 1, n);
        return -1;
    }
    double flops = 0, t0 = jobs[0].t0, t1 = jobs[0].t1;
    size_t len = 0;
    clocks[0] = 0;
    for (int i = 0; i < n; ++i) {
        flops += jobs[i].ops * flops_per_op;
        if (jobs[i].t0 < t0) t0 = jobs[i].t0;
        if (jobs[i].t1 > t1) t1 = jobs[i].t1;
        const double g = jobs[i].ops * flops_per_op / (jobs[i].t1 - jobs[i].t0) / 1e9;
        if (len < CLOCKS) {
            const int w = snprintf(clocks + len, CLOCKS - len, "%s%.0f@%.2f", i ? ", " : "", g,
                                   jobs[i].ghz);
            len = w < 0 ? CLOCKS : len + (size_t)w;   // past the end: stop appending
        }
    }
    return flops / (t1 - t0) / 1e9;
}

static int sysctl_int(const char* name) {
    int v = 0;
    size_t len = sizeof v;
    return sysctlbyname(name, &v, &len, NULL, 0) == 0 ? v : 0;
}

int main(int argc, char** argv) {
    double seconds = 2.0;
    int sgemm = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--seconds") && i + 1 < argc) {
            char* end = NULL;
            seconds = strtod(argv[++i], &end);
            if (end == argv[i] || *end || !isfinite(seconds) || seconds <= 0 || seconds > 3600) {
                fprintf(stderr, "amxpeak: --seconds takes a number of seconds, above 0 and at "
                                "most 3600\n");
                return 2;
            }
        }
        else if (!strcmp(argv[i], "--sgemm")) sgemm = 1;
        else {
            fprintf(stderr, "usage: amxpeak [--seconds S] [--sgemm]\n");
            return 2;
        }
    }
    char brand[128] = "?";
    size_t len = sizeof brand;
    sysctlbyname("machdep.cpu.brand_string", brand, &len, NULL, 0);
    int p = sysctl_int("hw.perflevel0.physicalcpu"), e = sysctl_int("hw.perflevel1.physicalcpu");
    printf("cpu: %s, %d P + %d E cores\n", brand, p, e);
    printf("threads at user-interactive QoS (P) + background QoS (E); each thread's clock,\n"
           "timed after its window, tells which cluster, so which AMX unit, it ran on\n");

    // QoS is a placement hint, not a pin: read the per-thread clocks, not the labels.
    const int cfg[][2] = {{1, 0}, {2, 0}, {p, 0}, {0, 1}, {0, 2}, {0, e}, {1, 1}, {1, e - 1}, {p, e}};
    for (int f64 = 0; f64 <= 1; ++f64) {
        printf("%s: %s outer product, %d accumulator tiles\n", f64 ? "fma64" : "fma32",
               f64 ? "8 x 8 = 64 FMAs (128 flops)" : "16 x 16 = 256 FMAs (512 flops)", f64 ? 8 : 4);
        double best = 0;
        char best_clocks[CLOCKS] = "";
        for (size_t k = 0; k < sizeof cfg / sizeof cfg[0]; ++k) {
            if (cfg[k][0] > p || cfg[k][1] > e || cfg[k][1] < 0) continue;
            char clocks[CLOCKS] = "";
            double gf = run(f64, cfg[k][0], cfg[k][1], seconds, clocks);
            if (gf < 0) return 1;
            printf("  %d P + %d E threads: %8.1f GFLOP/s  (per thread, GFLOP/s@GHz: %s)\n",
                   cfg[k][0], cfg[k][1], gf, clocks);
            if (gf > best) { best = gf; memcpy(best_clocks, clocks, CLOCKS); }
        }
        printf("peak: %.1f GFLOP/s %s FMA, all AMX units (per thread: %s)\n", best,
               f64 ? "FP64" : "FP32", best_clocks);
    }

#ifdef AMXPEAK_ACCELERATE
    if (sgemm) {
        for (int n = 512; n <= 4096; n *= 2) {
            float* a = malloc(sizeof(float) * n * n);
            float* b = malloc(sizeof(float) * n * n);
            float* c = malloc(sizeof(float) * n * n);
            if (!a || !b || !c) {
                free(a); free(b); free(c);
                fprintf(stderr, "amxpeak: out of memory for sgemm n = %d\n", n);
                return 1;
            }
            for (long i = 0; i < (long)n * n; ++i) { a[i] = 1e-3f; b[i] = 1e-3f; c[i] = 0; }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, a, n, b, n, 0, c, n);
            double bestg = 0;
            double t_end = now() + seconds;
            while (now() < t_end) {
                double t0 = now();
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, a, n, b, n, 0, c, n);
                double g = 2.0 * n * n * n / (now() - t0) / 1e9;
                if (g > bestg) bestg = g;
            }
            printf("  Accelerate cblas_sgemm n = %4d: %8.1f GFLOP/s\n", n, bestg);
            free(a); free(b); free(c);
        }
    }
#else
    if (sgemm) fprintf(stderr, "amxpeak: built without Accelerate\n");
#endif
    return 0;
}
