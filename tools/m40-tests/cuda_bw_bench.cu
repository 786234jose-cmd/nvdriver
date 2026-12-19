// SPDX-License-Identifier: MIT
// Tesla M40 (GM200, sm_52) device read, write, and copy bandwidth benchmark.
//
// Uses coalesced 128-bit (uint4) grid-stride kernels over buffers larger than
// GM200's 3 MiB L2 cache (default 512 MiB). Verification runs outside the
// timed region by default so silent data corruption cannot pass unnoticed.
//
// NOTE: Written on a Mac without nvcc/GPU; NOT compiled or run here.
// Build on Linux tower: nvcc -O2 -std=c++17 -arch=sm_52 -o cuda_bw_bench cuda_bw_bench.cu
//
// Exit codes:
//   0 = pass
//   1 = verification mismatch
//   2 = CUDA, allocation, or argument error

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr int kBlockThreads = 256;
constexpr int kMaxBlocks = 65535;

struct Options {
    uint64_t mib = 512;
    uint64_t warmup = 5;
    uint64_t iters = 20;
    bool verify = true;
    bool host_transfers = false;
};

struct Stats {
    double min_ms = 0.0;
    double median_ms = 0.0;
    double mean_ms = 0.0;
    double max_ms = 0.0;
};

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
            "  --mib N        Buffer size per array in MiB (default: 512)\n"
            "  --warmup N     Warmup iterations per benchmark (default: 5)\n"
            "  --iters N      Timed iterations per benchmark (default: 20)\n"
            "  --host         Also benchmark pinned H2D and D2H cudaMemcpyAsync\n"
            "  --no-verify    Skip correctness verification outside timed loops\n"
            "  --help         Show this help\n",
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
        } else if (arg == "--mib") {
            if (!need_val(1, 16384, &opts->mib)) return false;
        } else if (arg == "--warmup") {
            if (!need_val(0, 10000, &opts->warmup)) return false;
        } else if (arg == "--iters") {
            if (!need_val(1, 10000, &opts->iters)) return false;
        } else if (arg == "--host") {
            opts->host_transfers = true;
        } else if (arg == "--no-verify") {
            opts->verify = false;
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

static Stats compute_stats(std::vector<double> samples) {
    Stats s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    s.min_ms = samples.front();
    s.max_ms = samples.back();
    const size_t n = samples.size();
    s.median_ms = (n % 2 == 1)
                      ? samples[n / 2]
                      : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean_ms = sum / static_cast<double>(n);
    return s;
}

static double gbs_decimal(uint64_t bytes, double ms) {
    if (ms <= 0.0) return 0.0;
    return static_cast<double>(bytes) / (ms * 1e-3) / 1e9;
}

static double gibs_binary(uint64_t bytes, double ms) {
    if (ms <= 0.0) return 0.0;
    return static_cast<double>(bytes) / (ms * 1e-3) / (1024.0 * 1024.0 * 1024.0);
}

static void print_bw(const char *label, uint64_t bytes_moved,
                     const std::vector<double> &ms_samples) {
    const Stats s = compute_stats(ms_samples);
    // Fastest time corresponds to peak bandwidth; slowest time is minimum bandwidth.
    printf("%-8s bytes=%llu median_ms=%.3f mean_ms=%.3f "
           "GB/s(min/med/mean/max)=%.2f/%.2f/%.2f/%.2f "
           "GiB/s(med)=%.2f\n",
           label,
           static_cast<unsigned long long>(bytes_moved),
           s.median_ms,
           s.mean_ms,
           gbs_decimal(bytes_moved, s.max_ms),
           gbs_decimal(bytes_moved, s.median_ms),
           gbs_decimal(bytes_moved, s.mean_ms),
           gbs_decimal(bytes_moved, s.min_ms),
           gibs_binary(bytes_moved, s.median_ms));
    fflush(stdout);
}

__global__ void write_kernel(uint4 *dst, uint64_t nvec, uint4 val) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < nvec; i += stride) {
        dst[i] = val;
    }
}

__global__ void read_kernel(const uint4 *src, uint64_t nvec,
                            uint64_t *block_sums) {
    __shared__ uint64_t sdata[kBlockThreads];
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t acc = 0;
    for (uint64_t i = tid; i < nvec; i += stride) {
        const uint4 v = src[i];
        acc += static_cast<uint64_t>(v.x) + static_cast<uint64_t>(v.y) +
               static_cast<uint64_t>(v.z) + static_cast<uint64_t>(v.w);
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int s = kBlockThreads / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_sums[blockIdx.x] = sdata[0];
    }
}

__global__ void copy_kernel(const uint4 *src, uint4 *dst, uint64_t nvec) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < nvec; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void verify_uint4_kernel(const uint4 *buf, uint64_t nvec, uint4 expected,
                                    unsigned long long *mismatches) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < nvec; i += stride) {
        const uint4 v = buf[i];
        if (v.x != expected.x || v.y != expected.y ||
            v.z != expected.z || v.w != expected.w) {
            atomicAdd(mismatches, 1ULL);
        }
    }
}

static int grid_blocks_for(uint64_t nvec, int sm_count) {
    uint64_t blocks = (nvec + kBlockThreads - 1) / kBlockThreads;
    const uint64_t cap = static_cast<uint64_t>(std::max(1, sm_count) * 32);
    blocks = std::min(blocks, cap);
    blocks = std::min(blocks, static_cast<uint64_t>(kMaxBlocks));
    if (blocks == 0) blocks = 1;
    return static_cast<int>(blocks);
}

static uint4 make_pat(uint32_t tag) {
    uint4 v;
    v.x = 0x11223344u ^ tag;
    v.y = 0x55667788u ^ (tag * 0x9E3779B1u);
    v.z = 0x99AABBCBu ^ (tag * 0x85EBCA6Bu);
    v.w = 0xDDEEFF01u ^ (tag * 0xC2B2AE35u);
    return v;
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
    size_t free_mem = 0;
    size_t total_mem = 0;
    const uint64_t bytes = opts.mib * kMiB;
    const uint64_t nvec = bytes / sizeof(uint4);
    int blocks = 1;

    uint4 *d_src = nullptr;
    uint4 *d_dst = nullptr;
    uint64_t *d_block_sums = nullptr;
    unsigned long long *d_mismatches = nullptr;
    uint4 *h_pinned = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    std::vector<uint64_t> h_block_sums;
    std::vector<double> write_ms;
    std::vector<double> read_ms;
    std::vector<double> copy_ms;
    std::vector<double> h2d_ms;
    std::vector<double> d2h_ms;

    uint4 src_pat = make_pat(1u);
    uint4 write_pat = make_pat(2u);
    uint4 host_pat = make_pat(3u);

    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDriverGetVersion(&driver_ver));
    CHECK_CUDA(cudaRuntimeGetVersion(&runtime_ver));
    CHECK_CUDA(cudaGetDeviceProperties(&props, device));
    CHECK_CUDA(cudaDeviceGetPCIBusId(pci_bdf, sizeof(pci_bdf), device));
    CHECK_CUDA(cudaMemGetInfo(&free_mem, &total_mem));

    blocks = grid_blocks_for(nvec, props.multiProcessorCount);
    printf("device=%s pci_bdf=%s cc=%d.%d sms=%d driver_api=%d runtime_api=%d\n",
           props.name, pci_bdf, props.major, props.minor,
           props.multiProcessorCount, driver_ver, runtime_ver);
    if (props.major != 5 || props.minor != 2) {
        fprintf(stderr, "WARNING: expected sm_52 (Tesla M40), got sm_%d%d\n",
                props.major, props.minor);
    }
    printf("vram_total_mib=%.2f vram_free_mib=%.2f buffer_mib=%llu "
           "blocks=%d threads=%d warmup=%llu iters=%llu verify=%d\n",
           static_cast<double>(total_mem) / static_cast<double>(kMiB),
           static_cast<double>(free_mem) / static_cast<double>(kMiB),
           static_cast<unsigned long long>(opts.mib),
           blocks, kBlockThreads,
           static_cast<unsigned long long>(opts.warmup),
           static_cast<unsigned long long>(opts.iters),
           opts.verify ? 1 : 0);

    CHECK_CUDA(cudaMalloc(&d_src, static_cast<size_t>(bytes)));
    CHECK_CUDA(cudaMalloc(&d_dst, static_cast<size_t>(bytes)));
    CHECK_CUDA(cudaMalloc(&d_block_sums, static_cast<size_t>(blocks) * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_mismatches, sizeof(unsigned long long)));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    h_block_sums.resize(static_cast<size_t>(blocks));
    write_ms.reserve(static_cast<size_t>(opts.iters));
    read_ms.reserve(static_cast<size_t>(opts.iters));
    copy_ms.reserve(static_cast<size_t>(opts.iters));

    // --- Device WRITE ---
    for (uint64_t i = 0; i < opts.warmup; ++i) {
        write_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_dst, nvec, write_pat);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (uint64_t i = 0; i < opts.iters; ++i) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        write_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_dst, nvec, write_pat);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        write_ms.push_back(static_cast<double>(ms));
    }
    if (opts.verify) {
        unsigned long long mismatches = 0;
        CHECK_CUDA(cudaMemsetAsync(d_mismatches, 0, sizeof(unsigned long long), stream));
        verify_uint4_kernel<<<blocks, kBlockThreads, 0, stream>>>(
            d_dst, nvec, write_pat, d_mismatches);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(&mismatches, d_mismatches,
                                   sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (mismatches != 0) {
            fprintf(stderr, "FAIL verify write: mismatches=%llu\n", mismatches);
            exit_code = 1;
        }
    }
    print_bw("write", bytes, write_ms);

    // --- Device READ ---
    write_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_src, nvec, src_pat);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (uint64_t i = 0; i < opts.warmup; ++i) {
        read_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_src, nvec, d_block_sums);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (uint64_t i = 0; i < opts.iters; ++i) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        read_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_src, nvec, d_block_sums);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        read_ms.push_back(static_cast<double>(ms));
    }
    if (opts.verify) {
        CHECK_CUDA(cudaMemcpyAsync(h_block_sums.data(), d_block_sums,
                                   static_cast<size_t>(blocks) * sizeof(uint64_t),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        uint64_t got_sum = 0;
        for (uint64_t v : h_block_sums) got_sum += v;
        const uint64_t per_vec =
            static_cast<uint64_t>(src_pat.x) + static_cast<uint64_t>(src_pat.y) +
            static_cast<uint64_t>(src_pat.z) + static_cast<uint64_t>(src_pat.w);
        const uint64_t expected_sum = nvec * per_vec;
        if (got_sum != expected_sum) {
            fprintf(stderr, "FAIL verify read: expected_sum=0x%016llx got_sum=0x%016llx\n",
                    static_cast<unsigned long long>(expected_sum),
                    static_cast<unsigned long long>(got_sum));
            exit_code = 1;
        }
    }
    print_bw("read", bytes, read_ms);

    // --- Device COPY ---
    CHECK_CUDA(cudaMemsetAsync(d_dst, 0, static_cast<size_t>(bytes), stream));
    for (uint64_t i = 0; i < opts.warmup; ++i) {
        copy_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_src, d_dst, nvec);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (uint64_t i = 0; i < opts.iters; ++i) {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        copy_kernel<<<blocks, kBlockThreads, 0, stream>>>(d_src, d_dst, nvec);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        copy_ms.push_back(static_cast<double>(ms));
    }
    if (opts.verify) {
        unsigned long long mismatches = 0;
        CHECK_CUDA(cudaMemsetAsync(d_mismatches, 0, sizeof(unsigned long long), stream));
        verify_uint4_kernel<<<blocks, kBlockThreads, 0, stream>>>(
            d_dst, nvec, src_pat, d_mismatches);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(&mismatches, d_mismatches,
                                   sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (mismatches != 0) {
            fprintf(stderr, "FAIL verify copy: mismatches=%llu\n", mismatches);
            exit_code = 1;
        }
    }
    print_bw("copy", bytes * 2ULL, copy_ms);

    // --- Optional pinned H2D / D2H ---
    if (opts.host_transfers) {
        CHECK_CUDA(cudaHostAlloc(&h_pinned, static_cast<size_t>(bytes),
                                 cudaHostAllocDefault));
        for (uint64_t i = 0; i < nvec; ++i) {
            h_pinned[i] = host_pat;
        }
        h2d_ms.reserve(static_cast<size_t>(opts.iters));
        d2h_ms.reserve(static_cast<size_t>(opts.iters));

        for (uint64_t i = 0; i < opts.warmup; ++i) {
            CHECK_CUDA(cudaMemcpyAsync(d_dst, h_pinned, static_cast<size_t>(bytes),
                                       cudaMemcpyHostToDevice, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (uint64_t i = 0; i < opts.iters; ++i) {
            float ms = 0.0f;
            CHECK_CUDA(cudaEventRecord(ev_start, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dst, h_pinned, static_cast<size_t>(bytes),
                                       cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaEventRecord(ev_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(ev_stop));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            h2d_ms.push_back(static_cast<double>(ms));
        }
        print_bw("h2d", bytes, h2d_ms);

        for (uint64_t i = 0; i < nvec; ++i) {
            h_pinned[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (uint64_t i = 0; i < opts.warmup; ++i) {
            CHECK_CUDA(cudaMemcpyAsync(h_pinned, d_dst, static_cast<size_t>(bytes),
                                       cudaMemcpyDeviceToHost, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (uint64_t i = 0; i < opts.iters; ++i) {
            float ms = 0.0f;
            CHECK_CUDA(cudaEventRecord(ev_start, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_pinned, d_dst, static_cast<size_t>(bytes),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaEventRecord(ev_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(ev_stop));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            d2h_ms.push_back(static_cast<double>(ms));
        }
        if (opts.verify) {
            uint64_t bad = 0;
            for (uint64_t i = 0; i < nvec; ++i) {
                const uint4 &v = h_pinned[i];
                if (v.x != host_pat.x || v.y != host_pat.y ||
                    v.z != host_pat.z || v.w != host_pat.w) {
                    ++bad;
                }
            }
            if (bad != 0) {
                fprintf(stderr, "FAIL verify h2d/d2h: mismatches=%llu\n",
                        static_cast<unsigned long long>(bad));
                exit_code = 1;
            }
        }
        print_bw("d2h", bytes, d2h_ms);
    }

    printf("RESULT %s\n", exit_code == 0 ? "PASS" : "FAIL");

cleanup:
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (ev_start) cudaEventDestroy(ev_start);
    if (stream) cudaStreamDestroy(stream);
    if (h_pinned) cudaFreeHost(h_pinned);
    if (d_mismatches) cudaFree(d_mismatches);
    if (d_block_sums) cudaFree(d_block_sums);
    if (d_dst) cudaFree(d_dst);
    if (d_src) cudaFree(d_src);
    return exit_code;
}
