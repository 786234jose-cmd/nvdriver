// SPDX-License-Identifier: MIT
// Tesla M40 (GM200, sm_52) full free-VRAM pattern check.
//
// Writes deterministic 64-bit patterns across all free GPU memory (allocated in
// chunks after reserving a small error buffer and configurable headroom),
// synchronizes, verifies every word and trailing byte, and reports the exact
// GPU virtual address of every recorded mismatch.
//
// NOTE: Written on a Mac without nvcc/GPU; NOT compiled or run here.
// Build on Linux tower: nvcc -O2 -std=c++17 -arch=sm_52 -o cuda_memcheck cuda_memcheck.cu
//
// Exit codes:
//   0 = all checked bytes matched across all patterns and passes
//   1 = one or more memory mismatches detected
//   2 = CUDA, allocation, or argument error

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr int kBlockThreads = 256;
constexpr int kMaxBlocks = 65535;
constexpr uint64_t kAddrMix = 0x9E3779B97F4A7C15ULL;

struct ErrorRecord {
    uint64_t addr;
    uint64_t offset;
    uint64_t expected;
    uint64_t actual;
    uint32_t chunk_idx;
    uint32_t tail_bytes; // 0 for full 64-bit word, >0 for tail byte mismatch (low byte used)
};

struct Chunk {
    uint8_t *ptr = nullptr;
    size_t bytes = 0;
};

enum PatternKind : uint32_t {
    PAT_ALL_ZERO = 0,
    PAT_ALL_ONE = 1,
    PAT_CHECKER_55 = 2,
    PAT_CHECKER_AA = 3,
    PAT_ADDR_XOR = 4,
    PAT_ADDR_INV = 5,
    PAT_SPLITMIX64 = 6,
    PAT_WALKING_1 = 7,
    PAT_WALKING_0 = 8,
};

struct PatternSpec {
    PatternKind kind;
    uint32_t bit;
    std::string name;
};

struct Options {
    uint64_t reserve_mib = 256;
    uint64_t fixed_mib = 0;       // 0 = allocate all free memory minus reserve
    uint64_t chunk_mib = 1024;    // max single allocation size
    uint64_t min_chunk_mib = 1;
    uint64_t max_errors = 1024;
    uint64_t passes = 1;
    uint64_t delay_ms = 0;
    bool walking = false;
    bool single_alloc = false;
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
    if (!s || !*s || *s == '-' || *s == '+') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    unsigned long long val = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        return false;
    }
    if (val < min_val || val > max_val) {
        return false;
    }
    *out = static_cast<uint64_t>(val);
    return true;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --reserve-mib N    Free VRAM headroom to leave unallocated (default: 256)\n"
            "  --mib N            Test fixed N MiB instead of all free memory\n"
            "  --chunk-mib N      Maximum allocation chunk size in MiB (default: 1024)\n"
            "  --min-chunk-mib N  Smallest allocation chunk size in MiB (default: 1)\n"
            "  --single-alloc     Allocate one contiguous chunk instead of chunking\n"
            "  --max-errors N     Max mismatch records stored per pattern (default: 1024)\n"
            "  --passes N         Number of full pattern passes (default: 1)\n"
            "  --delay-ms N       Sleep N ms between write and verify (default: 0)\n"
            "  --walking          Include 64 walking-1 and 64 walking-0 patterns\n"
            "  --help             Show this help\n",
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
        } else if (arg == "--reserve-mib") {
            if (!need_val(0, 1024ULL * 1024ULL, &opts->reserve_mib)) return false;
        } else if (arg == "--mib") {
            if (!need_val(1, 1024ULL * 1024ULL, &opts->fixed_mib)) return false;
        } else if (arg == "--chunk-mib") {
            if (!need_val(1, 1024ULL * 1024ULL, &opts->chunk_mib)) return false;
        } else if (arg == "--min-chunk-mib") {
            if (!need_val(1, 1024ULL * 1024ULL, &opts->min_chunk_mib)) return false;
        } else if (arg == "--max-errors") {
            if (!need_val(1, 1000000ULL, &opts->max_errors)) return false;
        } else if (arg == "--passes") {
            if (!need_val(1, 1000000ULL, &opts->passes)) return false;
        } else if (arg == "--delay-ms") {
            if (!need_val(0, 3600ULL * 1000ULL, &opts->delay_ms)) return false;
        } else if (arg == "--walking") {
            opts->walking = true;
        } else if (arg == "--single-alloc") {
            opts->single_alloc = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    if (opts->min_chunk_mib > opts->chunk_mib) {
        fprintf(stderr, "--min-chunk-mib must be <= --chunk-mib\n");
        return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t make_pattern_word(uint32_t kind,
                                                      uint32_t bit,
                                                      uint64_t pass_seed,
                                                      uint64_t addr) {
    switch (kind) {
    case PAT_ALL_ZERO:
        return 0x0000000000000000ULL;
    case PAT_ALL_ONE:
        return 0xFFFFFFFFFFFFFFFFULL;
    case PAT_CHECKER_55:
        return 0x5555555555555555ULL;
    case PAT_CHECKER_AA:
        return 0xAAAAAAAAAAAAAAAAULL;
    case PAT_ADDR_XOR:
        return addr ^ kAddrMix ^ pass_seed;
    case PAT_ADDR_INV:
        return ~(addr ^ kAddrMix ^ pass_seed);
    case PAT_SPLITMIX64:
        return splitmix64(addr ^ pass_seed);
    case PAT_WALKING_1:
        return 1ULL << (bit & 63u);
    case PAT_WALKING_0:
        return ~(1ULL << (bit & 63u));
    default:
        return addr ^ pass_seed;
    }
}

__global__ void write_pattern_kernel(uint8_t *base, uint64_t bytes,
                                     uint32_t kind, uint32_t bit,
                                     uint64_t pass_seed) {
    const uint64_t nwords = bytes / sizeof(uint64_t);
    uint64_t *words = reinterpret_cast<uint64_t *>(base);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base));

    for (uint64_t i = tid; i < nwords; i += stride) {
        const uint64_t addr = base_addr + i * sizeof(uint64_t);
        words[i] = make_pattern_word(kind, bit, pass_seed, addr);
    }

    if (tid == 0) {
        const uint64_t tail_start = nwords * sizeof(uint64_t);
        if (tail_start < bytes) {
            const uint64_t tail_word =
                make_pattern_word(kind, bit, pass_seed, base_addr + tail_start);
            for (uint64_t off = tail_start; off < bytes; ++off) {
                const uint64_t shift = (off - tail_start) * 8u;
                base[off] = static_cast<uint8_t>((tail_word >> shift) & 0xFFu);
            }
        }
    }
}

__global__ void verify_pattern_kernel(const uint8_t *base, uint64_t bytes,
                                      uint32_t chunk_idx, uint32_t kind,
                                      uint32_t bit, uint64_t pass_seed,
                                      unsigned long long *error_count,
                                      ErrorRecord *errors, uint64_t max_errors) {
    const uint64_t nwords = bytes / sizeof(uint64_t);
    const uint64_t *words = reinterpret_cast<const uint64_t *>(base);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base));

    for (uint64_t i = tid; i < nwords; i += stride) {
        const uint64_t offset = i * sizeof(uint64_t);
        const uint64_t addr = base_addr + offset;
        const uint64_t expected = make_pattern_word(kind, bit, pass_seed, addr);
        const uint64_t actual = words[i];
        if (actual != expected) {
            const unsigned long long slot = atomicAdd(error_count, 1ULL);
            if (slot < max_errors) {
                errors[slot].addr = addr;
                errors[slot].offset = offset;
                errors[slot].expected = expected;
                errors[slot].actual = actual;
                errors[slot].chunk_idx = chunk_idx;
                errors[slot].tail_bytes = 0;
            }
        }
    }

    if (tid == 0) {
        const uint64_t tail_start = nwords * sizeof(uint64_t);
        if (tail_start < bytes) {
            const uint64_t tail_word =
                make_pattern_word(kind, bit, pass_seed, base_addr + tail_start);
            for (uint64_t off = tail_start; off < bytes; ++off) {
                const uint64_t shift = (off - tail_start) * 8u;
                const uint64_t expected = (tail_word >> shift) & 0xFFu;
                const uint64_t actual = base[off];
                if (actual != expected) {
                    const unsigned long long slot = atomicAdd(error_count, 1ULL);
                    if (slot < max_errors) {
                        errors[slot].addr = base_addr + off;
                        errors[slot].offset = off;
                        errors[slot].expected = expected;
                        errors[slot].actual = actual;
                        errors[slot].chunk_idx = chunk_idx;
                        errors[slot].tail_bytes = 1;
                    }
                }
            }
        }
    }
}

static int grid_blocks_for(uint64_t bytes, int sm_count) {
    const uint64_t nwords = (bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t);
    uint64_t blocks = (nwords + kBlockThreads - 1) / kBlockThreads;
    const uint64_t cap = static_cast<uint64_t>(std::max(1, sm_count) * 32);
    blocks = std::min(blocks, cap);
    blocks = std::min(blocks, static_cast<uint64_t>(kMaxBlocks));
    if (blocks == 0) {
        blocks = 1;
    }
    return static_cast<int>(blocks);
}

static std::vector<PatternSpec> build_patterns(bool walking) {
    std::vector<PatternSpec> pats;
    pats.push_back({PAT_ALL_ZERO, 0, "all-0"});
    pats.push_back({PAT_ALL_ONE, 0, "all-1"});
    pats.push_back({PAT_CHECKER_55, 0, "checker-55"});
    pats.push_back({PAT_CHECKER_AA, 0, "checker-AA"});
    pats.push_back({PAT_ADDR_XOR, 0, "addr-xor"});
    pats.push_back({PAT_ADDR_INV, 0, "addr-inv"});
    pats.push_back({PAT_SPLITMIX64, 0, "splitmix64"});
    if (walking) {
        for (uint32_t b = 0; b < 64; ++b) {
            pats.push_back({PAT_WALKING_1, b, "walk1-bit" + std::to_string(b)});
        }
        for (uint32_t b = 0; b < 64; ++b) {
            pats.push_back({PAT_WALKING_0, b, "walk0-bit" + std::to_string(b)});
        }
    }
    return pats;
}

static bool allocate_chunks(const Options &opts, std::vector<Chunk> *chunks,
                            uint64_t *total_allocated) {
    *total_allocated = 0;
    const uint64_t reserve_bytes = opts.reserve_mib * kMiB;
    const uint64_t max_chunk_bytes = opts.chunk_mib * kMiB;
    const uint64_t min_chunk_bytes = opts.min_chunk_mib * kMiB;

    if (opts.fixed_mib > 0) {
        uint64_t remaining = opts.fixed_mib * kMiB;
        while (remaining > 0) {
            uint64_t want = opts.single_alloc
                                ? remaining
                                : std::min(remaining, max_chunk_bytes);
            if (want == 0) break;
            void *p = nullptr;
            cudaError_t err = cudaMalloc(&p, static_cast<size_t>(want));
            if (err == cudaSuccess) {
                chunks->push_back({static_cast<uint8_t *>(p), static_cast<size_t>(want)});
                *total_allocated += want;
                remaining -= want;
                continue;
            }
            (void)cudaGetLastError();
            if (opts.single_alloc) {
                fprintf(stderr, "Failed single allocation of %.2f MiB: %s\n",
                        static_cast<double>(want) / static_cast<double>(kMiB),
                        cudaGetErrorString(err));
                return false;
            }
            fprintf(stderr, "Failed fixed allocation at %.2f MiB remaining: %s\n",
                    static_cast<double>(remaining) / static_cast<double>(kMiB),
                    cudaGetErrorString(err));
            return false;
        }
        return !chunks->empty();
    }

    size_t free_b = 0;
    size_t total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemGetInfo failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    if (static_cast<uint64_t>(free_b) <= reserve_bytes) {
        fprintf(stderr, "Free VRAM (%.2f MiB) <= reserve (%.2f MiB)\n",
                static_cast<double>(free_b) / static_cast<double>(kMiB),
                static_cast<double>(reserve_bytes) / static_cast<double>(kMiB));
        return false;
    }

    const uint64_t avail_bytes = static_cast<uint64_t>(free_b) - reserve_bytes;
    uint64_t try_size = std::min(avail_bytes,
                                 opts.single_alloc ? avail_bytes : max_chunk_bytes);
    // Align down to 1 MiB.
    try_size = (try_size / kMiB) * kMiB;
    if (try_size < min_chunk_bytes) {
        fprintf(stderr,
                "Usable free VRAM after reserve (%.2f MiB) < --min-chunk-mib (%.2f MiB)\n",
                static_cast<double>(avail_bytes) / static_cast<double>(kMiB),
                static_cast<double>(min_chunk_bytes) / static_cast<double>(kMiB));
        return false;
    }
    const uint64_t initial_try_size = try_size;

    while (try_size >= min_chunk_bytes) {
        err = cudaMemGetInfo(&free_b, &total_b);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaMemGetInfo failed: %s\n", cudaGetErrorString(err));
            return false;
        }
        if (static_cast<uint64_t>(free_b) <= reserve_bytes) {
            break;
        }
        const uint64_t budget =
            ((static_cast<uint64_t>(free_b) - reserve_bytes) / kMiB) * kMiB;
        if (budget < min_chunk_bytes) {
            break;
        }
        if (try_size > budget) {
            try_size = budget;
        }

        void *p = nullptr;
        err = cudaMalloc(&p, static_cast<size_t>(try_size));
        if (err == cudaSuccess) {
            if (opts.single_alloc && try_size < initial_try_size) {
                fprintf(stderr,
                        "WARNING: --single-alloc shrank from %.2f MiB to %.2f MiB\n",
                        static_cast<double>(initial_try_size) / static_cast<double>(kMiB),
                        static_cast<double>(try_size) / static_cast<double>(kMiB));
            }
            chunks->push_back({static_cast<uint8_t *>(p), static_cast<size_t>(try_size)});
            *total_allocated += try_size;
            if (opts.single_alloc) {
                break;
            }
            continue;
        }
        if (err != cudaErrorMemoryAllocation) {
            fprintf(stderr, "cudaMalloc(%.2f MiB) failed: %s (%d)\n",
                    static_cast<double>(try_size) / static_cast<double>(kMiB),
                    cudaGetErrorString(err), static_cast<int>(err));
            return false;
        }
        (void)cudaGetLastError();
        if (try_size == min_chunk_bytes) {
            break;
        }
        uint64_t next_size = ((try_size / 2) / kMiB) * kMiB;
        if (next_size < min_chunk_bytes) {
            next_size = min_chunk_bytes;
        }
        if (opts.single_alloc) {
            fprintf(stderr,
                    "WARNING: --single-alloc failed at %.2f MiB (OOM), retrying %.2f MiB\n",
                    static_cast<double>(try_size) / static_cast<double>(kMiB),
                    static_cast<double>(next_size) / static_cast<double>(kMiB));
        }
        try_size = next_size;
    }

    return !chunks->empty();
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
    size_t free_before = 0;
    size_t total_mem = 0;
    size_t free_after_alloc = 0;
    unsigned long long *d_error_count = nullptr;
    ErrorRecord *d_errors = nullptr;
    std::vector<Chunk> chunks;
    std::vector<ErrorRecord> h_errors;
    std::vector<PatternSpec> patterns = build_patterns(opts.walking);
    uint64_t allocated_bytes = 0;
    uint64_t grand_total_errors = 0;

    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDriverGetVersion(&driver_ver));
    CHECK_CUDA(cudaRuntimeGetVersion(&runtime_ver));
    CHECK_CUDA(cudaGetDeviceProperties(&props, device));
    CHECK_CUDA(cudaDeviceGetPCIBusId(pci_bdf, sizeof(pci_bdf), device));
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_mem));

    printf("device=%s pci_bdf=%s cc=%d.%d sms=%d driver_api=%d runtime_api=%d\n",
           props.name, pci_bdf, props.major, props.minor,
           props.multiProcessorCount, driver_ver, runtime_ver);
    if (props.major != 5 || props.minor != 2) {
        fprintf(stderr, "WARNING: expected sm_52 (Tesla M40), got sm_%d%d\n",
                props.major, props.minor);
    }
    printf("vram_total_mib=%.2f vram_free_before_mib=%.2f reserve_mib=%llu\n",
           static_cast<double>(total_mem) / static_cast<double>(kMiB),
           static_cast<double>(free_before) / static_cast<double>(kMiB),
           static_cast<unsigned long long>(opts.reserve_mib));

    // Allocate device error tracking buffers before claiming free VRAM.
    CHECK_CUDA(cudaMalloc(&d_error_count, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_errors,
                          static_cast<size_t>(opts.max_errors) * sizeof(ErrorRecord)));

    if (!allocate_chunks(opts, &chunks, &allocated_bytes)) {
        fprintf(stderr, "ERROR: unable to allocate VRAM chunks to test\n");
        exit_code = 2;
        goto cleanup;
    }

    CHECK_CUDA(cudaMemGetInfo(&free_after_alloc, &total_mem));
    printf("allocated_chunks=%zu allocated_bytes=%llu (%.2f MiB) free_remaining_mib=%.2f\n",
           chunks.size(),
           static_cast<unsigned long long>(allocated_bytes),
           static_cast<double>(allocated_bytes) / static_cast<double>(kMiB),
           static_cast<double>(free_after_alloc) / static_cast<double>(kMiB));
    for (size_t c = 0; c < chunks.size(); ++c) {
        printf("  chunk[%zu]: base=0x%016llx size=%zu (%.2f MiB)\n",
               c,
               static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(chunks[c].ptr)),
               chunks[c].bytes,
               static_cast<double>(chunks[c].bytes) / static_cast<double>(kMiB));
    }
    printf("passes=%llu patterns_per_pass=%zu delay_ms=%llu max_errors_per_pattern=%llu\n",
           static_cast<unsigned long long>(opts.passes),
           patterns.size(),
           static_cast<unsigned long long>(opts.delay_ms),
           static_cast<unsigned long long>(opts.max_errors));
    fflush(stdout);

    h_errors.resize(static_cast<size_t>(opts.max_errors));

    for (uint64_t pass = 0; pass < opts.passes; ++pass) {
        const uint64_t pass_seed = (pass + 1ULL) * 0xD1B54A32D192ED03ULL;
        for (size_t p_idx = 0; p_idx < patterns.size(); ++p_idx) {
            const PatternSpec &pat = patterns[p_idx];
            CHECK_CUDA(cudaMemset(d_error_count, 0, sizeof(unsigned long long)));

            // Write all chunks first so retention and aliasing faults across chunks are exposed.
            for (size_t c = 0; c < chunks.size(); ++c) {
                const int blocks = grid_blocks_for(chunks[c].bytes, props.multiProcessorCount);
                write_pattern_kernel<<<blocks, kBlockThreads>>>(
                    chunks[c].ptr, chunks[c].bytes, pat.kind, pat.bit, pass_seed);
                CHECK_CUDA(cudaGetLastError());
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            if (opts.delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(opts.delay_ms));
            }

            // Verify every chunk.
            for (size_t c = 0; c < chunks.size(); ++c) {
                const int blocks = grid_blocks_for(chunks[c].bytes, props.multiProcessorCount);
                verify_pattern_kernel<<<blocks, kBlockThreads>>>(
                    chunks[c].ptr, chunks[c].bytes, static_cast<uint32_t>(c),
                    pat.kind, pat.bit, pass_seed,
                    d_error_count, d_errors, opts.max_errors);
                CHECK_CUDA(cudaGetLastError());
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            unsigned long long pat_errors = 0;
            CHECK_CUDA(cudaMemcpy(&pat_errors, d_error_count,
                                  sizeof(unsigned long long), cudaMemcpyDeviceToHost));

            if (pat_errors == 0) {
                printf("PASS pass=%llu/%llu pattern=%s errors=0\n",
                       static_cast<unsigned long long>(pass + 1),
                       static_cast<unsigned long long>(opts.passes),
                       pat.name.c_str());
                fflush(stdout);
                continue;
            }

            grand_total_errors += pat_errors;
            exit_code = 1;
            const uint64_t copy_count = std::min<uint64_t>(pat_errors, opts.max_errors);
            CHECK_CUDA(cudaMemcpy(h_errors.data(), d_errors,
                                  static_cast<size_t>(copy_count) * sizeof(ErrorRecord),
                                  cudaMemcpyDeviceToHost));
            std::sort(h_errors.begin(),
                      h_errors.begin() + static_cast<std::ptrdiff_t>(copy_count),
                      [](const ErrorRecord &a, const ErrorRecord &b) {
                          if (a.chunk_idx != b.chunk_idx) return a.chunk_idx < b.chunk_idx;
                          return a.offset < b.offset;
                      });

            printf("FAIL pass=%llu/%llu pattern=%s errors=%llu recorded=%llu\n",
                   static_cast<unsigned long long>(pass + 1),
                   static_cast<unsigned long long>(opts.passes),
                   pat.name.c_str(),
                   pat_errors,
                   static_cast<unsigned long long>(copy_count));
            for (uint64_t e = 0; e < copy_count; ++e) {
                const ErrorRecord &rec = h_errors[static_cast<size_t>(e)];
                const uint64_t diff = rec.expected ^ rec.actual;
                if (rec.tail_bytes == 0) {
                    printf("  ERR chunk=%u addr=0x%016llx offset=0x%012llx "
                           "expected=0x%016llx actual=0x%016llx xor=0x%016llx\n",
                           rec.chunk_idx,
                           static_cast<unsigned long long>(rec.addr),
                           static_cast<unsigned long long>(rec.offset),
                           static_cast<unsigned long long>(rec.expected),
                           static_cast<unsigned long long>(rec.actual),
                           static_cast<unsigned long long>(diff));
                } else {
                    printf("  ERR chunk=%u addr=0x%016llx offset=0x%012llx "
                           "byte_expected=0x%02llx byte_actual=0x%02llx xor=0x%02llx\n",
                           rec.chunk_idx,
                           static_cast<unsigned long long>(rec.addr),
                           static_cast<unsigned long long>(rec.offset),
                           static_cast<unsigned long long>(rec.expected & 0xFFu),
                           static_cast<unsigned long long>(rec.actual & 0xFFu),
                           static_cast<unsigned long long>(diff & 0xFFu));
                }
            }
            if (pat_errors > copy_count) {
                printf("  ... truncated (%llu additional errors not stored; raise --max-errors)\n",
                       pat_errors - copy_count);
            }
            fflush(stdout);
        }
    }

    printf("RESULT %s total_errors=%llu checked_mib=%.2f\n",
           grand_total_errors == 0 ? "PASS" : "FAIL",
           static_cast<unsigned long long>(grand_total_errors),
           static_cast<double>(allocated_bytes) / static_cast<double>(kMiB));

cleanup:
    for (Chunk &c : chunks) {
        if (c.ptr) {
            cudaFree(c.ptr);
            c.ptr = nullptr;
        }
    }
    if (d_errors) cudaFree(d_errors);
    if (d_error_count) cudaFree(d_error_count);
    return exit_code;
}
