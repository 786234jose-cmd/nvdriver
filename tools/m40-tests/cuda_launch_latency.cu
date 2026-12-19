// SPDX-License-Identifier: MIT
// Tesla M40 (GM200, sm_52) empty-kernel launch latency and enqueue-rate test.
//
// Measures three distinct views so enqueue overhead is never confused with
// round-trip completion latency:
//   1. Batch host enqueue time and amortized end-to-end time (launch loop + final sync).
//   2. Batch GPU-side elapsed time via CUDA events.
//   3. Serialized round-trip latency (per-launch host wall-clock and CUDA event).
//
// NOTE: Written on a Mac without nvcc/GPU; NOT compiled or run here.
// Build on Linux tower:
//   nvcc -O2 -std=c++17 -arch=sm_52 -o cuda_launch_latency cuda_launch_latency.cu
//
// Exit codes:
//   0 = pass
//   2 = CUDA or argument error

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    uint64_t warmup = 500;
    uint64_t batches = 5;
    uint64_t iters = 10000;
    uint64_t sync_iters = 2000;
    bool default_stream = false;
};

__global__ void empty_kernel() {}

static bool check_cuda(cudaError_t err, const char *expr, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d (%s): %s (%d)\n",
                line, expr, cudaGetErrorString(err), static_cast<int>(err));
        return false;
    }
    return true;
}

#define CHECK_CUDA(expr)                                                       \
    do {                                                                       \
        if (!check_cuda((expr), #expr, __LINE__)) {                            \
            exit_code = 2;                                                     \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

static bool parse_u64(const char *s, uint64_t min_val, uint64_t max_val,
                      uint64_t *out) {
    if (!s || !*s || *s == '-' || *s == '+') return false;
    errno = 0;
    char *end = nullptr;
    unsigned long long val = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    if (val < min_val || val > max_val) return false;
    *out = static_cast<uint64_t>(val);
    return true;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --warmup N        Warmup empty-kernel launches (default: 500)\n"
            "  --batches N       Number of async batch repetitions (default: 5)\n"
            "  --iters N         Launches per async batch (default: 10000)\n"
            "  --sync-iters N    Serialized launch+sync samples (default: 2000)\n"
            "  --default-stream  Use legacy default stream 0 instead of non-blocking stream\n"
            "  --help            Show this help\n",
            prog);
}

static bool parse_args(int argc, char **argv, Options *opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](uint64_t lo, uint64_t hi, uint64_t *dst) -> bool {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", arg.c_str());
                return false;
            }
            if (!parse_u64(argv[++i], lo, hi, dst)) {
                fprintf(stderr, "Invalid value for %s: %s\n", arg.c_str(), argv[i]);
                return false;
            }
            return true;
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            exit(0);
        } else if (arg == "--warmup") {
            if (!need_val(0, 1000000, &opts->warmup)) return false;
        } else if (arg == "--batches") {
            if (!need_val(1, 1000, &opts->batches)) return false;
        } else if (arg == "--iters") {
            if (!need_val(1, 1000000, &opts->iters)) return false;
        } else if (arg == "--sync-iters") {
            if (!need_val(1, 1000000, &opts->sync_iters)) return false;
        } else if (arg == "--default-stream") {
            opts->default_stream = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

static double us_between(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

static double percentile(const std::vector<double> &sorted, double p) {
    if (sorted.empty()) return 0.0;
    const size_t n = sorted.size();
    const double raw = std::ceil(p * static_cast<double>(n));
    size_t idx = (raw <= 1.0) ? 0 : static_cast<size_t>(raw) - 1;
    if (idx >= n) idx = n - 1;
    return sorted[idx];
}

static void print_dist(const char *label, std::vector<double> samples) {
    if (samples.empty()) return;
    std::sort(samples.begin(), samples.end());
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    const double mean = sum / static_cast<double>(samples.size());
    printf("%-28s n=%zu min=%.3f p50=%.3f mean=%.3f p95=%.3f p99=%.3f max=%.3f us\n",
           label,
           samples.size(),
           samples.front(),
           percentile(samples, 0.50),
           mean,
           percentile(samples, 0.95),
           percentile(samples, 0.99),
           samples.back());
    fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
    Options opts;
    if (!parse_args(argc, argv, &opts)) {
        print_usage(argv[0]);
        return 2;
    }

    int exit_code = 0;
    int device = 0;
    int driver_ver = 0;
    int runtime_ver = 0;
    cudaDeviceProp props{};
    char pci_bdf[32] = {};
    cudaStream_t stream = nullptr;
    bool owns_stream = false;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    std::vector<double> batch_enqueue_us;
    std::vector<double> batch_e2e_us;
    std::vector<double> batch_event_us;
    std::vector<double> sync_host_us;
    std::vector<double> sync_event_us;

    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDriverGetVersion(&driver_ver));
    CHECK_CUDA(cudaRuntimeGetVersion(&runtime_ver));
    CHECK_CUDA(cudaGetDeviceProperties(&props, device));
    CHECK_CUDA(cudaDeviceGetPCIBusId(pci_bdf, sizeof(pci_bdf), device));

    printf("device=%s pci_bdf=%s cc=%d.%d driver_api=%d runtime_api=%d stream=%s\n",
           props.name, pci_bdf, props.major, props.minor,
           driver_ver, runtime_ver,
           opts.default_stream ? "default" : "non-blocking");
    if (props.major != 5 || props.minor != 2) {
        fprintf(stderr, "WARNING: expected sm_52 (Tesla M40), got sm_%d%d\n",
                props.major, props.minor);
    }
    printf("warmup=%llu batches=%llu iters=%llu sync_iters=%llu\n",
           static_cast<unsigned long long>(opts.warmup),
           static_cast<unsigned long long>(opts.batches),
           static_cast<unsigned long long>(opts.iters),
           static_cast<unsigned long long>(opts.sync_iters));

    if (!opts.default_stream) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        owns_stream = true;
    }
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    // Warmup.
    for (uint64_t i = 0; i < opts.warmup; ++i) {
        empty_kernel<<<1, 1, 0, stream>>>();
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(stream));

    batch_enqueue_us.reserve(static_cast<size_t>(opts.batches));
    batch_e2e_us.reserve(static_cast<size_t>(opts.batches));
    batch_event_us.reserve(static_cast<size_t>(opts.batches));
    sync_host_us.reserve(static_cast<size_t>(opts.sync_iters));
    sync_event_us.reserve(static_cast<size_t>(opts.sync_iters));

    // Phase 1a: pure host enqueue + amortized end-to-end (no event calls in timed loop).
    for (uint64_t b = 0; b < opts.batches; ++b) {
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const Clock::time_point t0 = Clock::now();
        for (uint64_t i = 0; i < opts.iters; ++i) {
            empty_kernel<<<1, 1, 0, stream>>>();
        }
        const Clock::time_point t1 = Clock::now();
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const Clock::time_point t2 = Clock::now();

        batch_enqueue_us.push_back(us_between(t0, t1) / static_cast<double>(opts.iters));
        batch_e2e_us.push_back(us_between(t0, t2) / static_cast<double>(opts.iters));
    }

    // Phase 1b: GPU-side CUDA event elapsed time across the batch.
    for (uint64_t b = 0; b < opts.batches; ++b) {
        float ms = 0.0f;
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        for (uint64_t i = 0; i < opts.iters; ++i) {
            empty_kernel<<<1, 1, 0, stream>>>();
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        batch_event_us.push_back(
            (static_cast<double>(ms) * 1000.0) / static_cast<double>(opts.iters));
    }

    // Phase 2a: serialized host round-trip (launch + stream sync).
    for (uint64_t i = 0; i < opts.sync_iters; ++i) {
        const Clock::time_point t0 = Clock::now();
        empty_kernel<<<1, 1, 0, stream>>>();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const Clock::time_point t1 = Clock::now();
        sync_host_us.push_back(us_between(t0, t1));
    }
    CHECK_CUDA(cudaGetLastError());

    // Phase 2b: serialized single-kernel GPU event duration.
    for (uint64_t i = 0; i < opts.sync_iters; ++i) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        empty_kernel<<<1, 1, 0, stream>>>();
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        sync_event_us.push_back(static_cast<double>(ms) * 1000.0);
    }
    CHECK_CUDA(cudaGetLastError());

    print_dist("batch_host_enqueue", batch_enqueue_us);
    print_dist("batch_amortized_e2e", batch_e2e_us);
    print_dist("batch_gpu_event_per_launch", batch_event_us);
    print_dist("sync_host_roundtrip", sync_host_us);
    print_dist("sync_gpu_event_single", sync_event_us);
    printf("RESULT PASS\n");

cleanup:
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (ev_start) cudaEventDestroy(ev_start);
    if (owns_stream && stream) cudaStreamDestroy(stream);
    return exit_code;
}
