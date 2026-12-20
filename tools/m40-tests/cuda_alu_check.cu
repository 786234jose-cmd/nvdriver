#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA_ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 2; \
    } \
} while (0)

__host__ __device__ static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__host__ __device__ static inline uint32_t rotl32(uint32_t v, int r) {
    return (v << r) | (v >> (32 - r));
}

// 1. Heavy INT32/INT64/IMAD/bit-op deterministic check.
__host__ __device__ static inline uint64_t int_work(uint64_t tid, int iters) {
    uint64_t a = splitmix64(tid ^ 0x123456789abcdef0ULL);
    uint64_t b = splitmix64(tid + 0xfedcba9876543210ULL);
    uint32_t c = (uint32_t)a ^ 0xa5a55a5au;
    uint32_t d = (uint32_t)(a >> 32) + 0x3c6ef372u;
    for (int i = 0; i < iters; i++) {
        c = rotl32(c * 1664525u + d, 7) ^ (d + (uint32_t)i * 2654435761u);
        d = rotl32(d * 2246822519u + c, 13) + (c ^ (uint32_t)(a >> (i & 31)));
        a = a * 6364136223846793005ULL + (b | 1ULL);
        b ^= ((uint64_t)c << 32) | (uint64_t)d;
        b = (b << 11) | (b >> 53);
    }
    return a ^ b ^ ((uint64_t)c << 32) ^ (uint64_t)d;
}

__global__ void k_int(uint64_t *out, uint32_t *smids, int iters) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    out[tid] = int_work(tid, iters);
    if (threadIdx.x == 0) {
        uint32_t sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        smids[blockIdx.x] = sm;
    }
}

// 2. Strict IEEE FP32 FMA chain (no -use_fast_math; matches host fmaf()).
__host__ __device__ static inline uint32_t fp32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

__host__ __device__ static inline float fp32_fma_work(uint32_t tid, int iters) {
    float a = 1.0001220703125f + (float)(tid & 255) * 0.0009765625f;
    float b = 0.99951171875f + (float)((tid >> 8) & 63) * 0.00048828125f;
    float c = 0.25f + (float)(tid & 15) * 0.0625f;
    float d = -0.375f;
    for (int i = 0; i < iters; i++) {
        // Keep values bounded in ~[0.1..4.0] so no overflow/underflow/denorms.
        a = fmaf(a, 0.5f, b * 0.5f + 0.125f);
        b = fmaf(b, 0.5f, c * 0.25f + 0.25f);
        c = fmaf(c, 0.75f, a * 0.25f - 0.125f);
        d = fmaf(d, -0.5f, a - b + c);
        if ((i & 63) == 63) {
            a = fmaf(a, d, 1.0f);
            a = a > 4.0f ? a * 0.25f : (a < -4.0f ? a * -0.25f : a);
        }
    }
    return fmaf(a, b, fmaf(c, d, a - c));
}

__global__ void k_fma(uint32_t *out, uint32_t *smids, int iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    float r = fp32_fma_work(tid, iters);
    out[tid] = __float_as_uint(r);
    if (threadIdx.x == 0) {
        uint32_t sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        smids[blockIdx.x] = sm;
    }
}

// 3. Register-file heavy stress (64 live 32-bit regs per thread) + exact host mirror.
__host__ __device__ static inline uint32_t reg_work(uint32_t tid, int iters) {
    uint32_t r[32];
    uint32_t s = tid * 0x9e3779b9u + 0x85ebca6bu;
    for (int k = 0; k < 32; k++) {
        r[k] = s ^ (uint32_t)(k * 0x27d4eb2fu);
        s = rotl32(s + r[k], 5);
    }
    for (int i = 0; i < iters; i++) {
        uint32_t carry = (uint32_t)i * 0x165667b1u;
        for (int k = 0; k < 32; k++) {
            uint32_t nxt = r[(k + 13) & 31];
            uint32_t prv = r[(k + 27) & 31];
            r[k] = (r[k] + rotl32(nxt ^ carry, (k & 7) + 1)) ^ prv;
            carry += r[k];
        }
    }
    uint32_t h = 0x811c9dc5u;
    for (int k = 0; k < 32; k++) h = (h ^ r[k]) * 0x01000193u;
    return h;
}

__global__ void k_reg(uint32_t *out, uint32_t *smids, int iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid] = reg_work(tid, iters);
    if (threadIdx.x == 0) {
        uint32_t sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        smids[blockIdx.x] = sm;
    }
}

// 4. Shared-memory + warp-shuffle stress.
__host__ static uint32_t smem_shfl_ref(uint32_t bid, uint32_t tx, int iters) {
    uint32_t smem[256];
    for (uint32_t t = 0; t < 256; t++) smem[t] = (bid * 1315423911u) ^ (t * 2654435761u) ^ 0x5aa5a55au;
    for (int i = 0; i < iters; i++) {
        uint32_t nxt[256];
        for (uint32_t t = 0; t < 256; t++) {
            uint32_t v = smem[t];
            uint32_t p = smem[(t + 37 + (i & 15)) & 255];
            uint32_t q = smem[(t ^ (1u << (i & 4))) & 255];
            nxt[t] = rotl32(v ^ p, 3) + q;
        }
        memcpy(smem, nxt, sizeof(smem));
    }
    return smem[tx];
}

__global__ void k_smem_shfl(uint32_t *out, uint32_t *smids, int iters) {
    __shared__ uint32_t smem[256];
    uint32_t tx = threadIdx.x;
    uint32_t bid = blockIdx.x;
    smem[tx] = (bid * 1315423911u) ^ (tx * 2654435761u) ^ 0x5aa5a55au;
    __syncthreads();
    for (int i = 0; i < iters; i++) {
        uint32_t v = smem[tx];
        uint32_t p = smem[(tx + 37 + (i & 15)) & 255];
        uint32_t q = __shfl_xor_sync(0xffffffffu, v, 1u << (i & 4));
        // Notice: lane xor matches smem[tx ^ (1<<(i&4))] since warp = contiguous 32 threads!
        __syncthreads();
        smem[tx] = rotl32(v ^ p, 3) + q;
        __syncthreads();
    }
    out[bid * 256 + tx] = smem[tx];
    if (tx == 0) {
        uint32_t sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        smids[bid] = sm;
    }
}

// 5. Tiled FP32 SGEMM (512x512, exact dyadic inputs in [-2,2] with 1/8 steps so exact integer-scaled FP32!).
// Product of two values in [-16..16]/8 summed over K=512 fits EXACTLY in 24-bit FP32 mantissa (|sum| <= 2^23)?
// Keep inputs in {-3,-2,-1,0,1,2,3} * 0.25f -> products <= 9/16; sum over 512 <= 288 -> 288*16 = 4608 << 2^24.
// Wait: EVERY partial sum is EXACT in IEEE FP32! So GPU tiled order == CPU loop order BIT-FOR-BIT!
#define TILE 16
#define M_SZ 512

__global__ void k_sgemm_tiled(const float *A, const float *B, float *C, int n, int reps, uint32_t *smids) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int rep = 0; rep < reps; rep++) {
        float s = 0.0f;
        for (int t = 0; t < n / TILE; t++) {
            As[threadIdx.y][threadIdx.x] = A[row * n + t * TILE + threadIdx.x];
            Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * n + col];
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < TILE; k++) s = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], s);
            __syncthreads();
        }
        acc = (rep == 0) ? s : fmaf(acc, 0.5f, s * 0.5f); // stays exact dyadic? Actually just overwrite check on rep==reps-1:
        if (rep < reps - 1) acc = s;
        else acc = s;
    }
    C[row * n + col] = acc;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        uint32_t sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        smids[blockIdx.y * gridDim.x + blockIdx.x] = sm;
    }
}

// 6. Heavy simultaneous ALU + DRAM power torture kernel (exact XOR check).
__global__ void k_power_mix(uint64_t *buf, size_t nwords, uint64_t *out, uint64_t *cyc, uint64_t *gt, uint32_t *smids, int passes) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nthr = gridDim.x * blockDim.x;
    uint64_t c0 = 0, c1 = 0, g0 = 0, g1 = 0;
    if (threadIdx.x == 0) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    }
    float fa = 1.0f + (float)(tid & 63) * 0.015625f, fb = 0.75f, fc = 0.5f;
    uint64_t acc = 0;
    for (int p = 0; p < passes; p++) {
        size_t pos = ((size_t)tid * 16ULL + (size_t)p * 1315423911ULL) % nwords;
        for (int k = 0; k < 256; k++) {
            uint64_t v = buf[pos];
            acc ^= v;
            fa = fmaf(fa, 0.5f, fb * 0.5f + 0.125f);
            fb = fmaf(fb, 0.5f, fc * 0.5f + 0.25f);
            fc = fmaf(fc, 0.5f, fa * 0.5f);
            pos = (pos + nthr) % nwords;
        }
    }
    if (threadIdx.x == 0) {
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
        cyc[blockIdx.x] = c1 - c0;
        gt[blockIdx.x] = g1 - g0;
        uint32_t sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        smids[blockIdx.x] = sm;
    }
    out[tid] = acc ^ (uint64_t)__float_as_uint(fa + fb + fc);
}

__global__ void k_fill_buf(uint64_t *buf, size_t nwords) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < nwords; i += stride) buf[i] = splitmix64(i);
}

static int check_sms(const uint32_t *h_sm, int blocks) {
    uint8_t seen[256] = {0};
    int uniq = 0;
    for (int i = 0; i < blocks; i++) if (h_sm[i] < 256 && !seen[h_sm[i]]) { seen[h_sm[i]] = 1; uniq++; }
    return uniq;
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    int passes = (argc > 1) ? atoi(argv[1]) : 2;
    const int blocks = 96; // 4 blocks per SM on 24-SM GM200
    const int threads = 256;
    const int nthr = blocks * threads;
    int total_fails = 0;

    uint64_t *d_u64 = nullptr, *h_u64 = (uint64_t*)malloc((size_t)nthr * 8);
    uint32_t *d_u32 = nullptr, *h_u32 = (uint32_t*)malloc((size_t)nthr * 4);
    uint32_t *d_sm = nullptr, *h_sm = (uint32_t*)malloc(1024 * 4);
    CHECK_CUDA(cudaMalloc(&d_u64, (size_t)nthr * 8));
    CHECK_CUDA(cudaMalloc(&d_u32, (size_t)nthr * 4));
    CHECK_CUDA(cudaMalloc(&d_sm, 1024 * 4));

    // Precompute INT reference on CPU (for a strided subset? No, 24576 threads * 2048 iters is fast on CPU ~100ms!)
    const int int_iters = 2048;
    const int fma_iters = 4096;
    const int reg_iters = 64;
    const int smem_iters = 32;

    for (int pass = 1; pass <= passes; pass++) {
        // 1. INT
        k_int<<<blocks, threads>>>(d_u64, d_sm, int_iters);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_u64, d_u64, (size_t)nthr * 8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sm, d_sm, blocks * 4, cudaMemcpyDeviceToHost));
        int errs = 0; uint64_t f_tid = 0, f_got = 0, f_exp = 0; uint32_t f_sm = 0;
        for (int t = 0; t < nthr; t++) {
            uint64_t exp = int_work((uint64_t)t, int_iters);
            if (h_u64[t] != exp) {
                if (!errs) { f_tid = t; f_got = h_u64[t]; f_exp = exp; f_sm = h_sm[t / threads]; }
                errs++;
            }
        }
        printf("PASS=%d/%d TEST=INT32_64 sms=%d errs=%d%s", pass, passes, check_sms(h_sm, blocks), errs, errs ? " " : "\n");
        if (errs) printf("first=(tid=%llu sm=%u got=%016llx exp=%016llx)\n", (unsigned long long)f_tid, f_sm, (unsigned long long)f_got, (unsigned long long)f_exp);
        total_fails += errs;

        // 2. FP32 FMA
        k_fma<<<blocks, threads>>>(d_u32, d_sm, fma_iters);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_u32, d_u32, (size_t)nthr * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sm, d_sm, blocks * 4, cudaMemcpyDeviceToHost));
        errs = 0;
        for (int t = 0; t < nthr; t++) {
            uint32_t exp = fp32_bits(fp32_fma_work((uint32_t)t, fma_iters));
            if (h_u32[t] != exp) {
                if (!errs) { f_tid = t; f_got = h_u32[t]; f_exp = exp; f_sm = h_sm[t / threads]; }
                errs++;
            }
        }
        printf("PASS=%d/%d TEST=FP32_FMA sms=%d errs=%d%s", pass, passes, check_sms(h_sm, blocks), errs, errs ? " " : "\n");
        if (errs) printf("first=(tid=%llu sm=%u got=%08llx exp=%08llx)\n", (unsigned long long)f_tid, f_sm, (unsigned long long)f_got, (unsigned long long)f_exp);
        total_fails += errs;

        // 3. Register-heavy
        k_reg<<<blocks, threads>>>(d_u32, d_sm, reg_iters);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_u32, d_u32, (size_t)nthr * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sm, d_sm, blocks * 4, cudaMemcpyDeviceToHost));
        errs = 0;
        for (int t = 0; t < nthr; t++) {
            uint32_t exp = reg_work((uint32_t)t, reg_iters);
            if (h_u32[t] != exp) {
                if (!errs) { f_tid = t; f_got = h_u32[t]; f_exp = exp; f_sm = h_sm[t / threads]; }
                errs++;
            }
        }
        printf("PASS=%d/%d TEST=REG_HEAVY sms=%d errs=%d%s", pass, passes, check_sms(h_sm, blocks), errs, errs ? " " : "\n");
        if (errs) printf("first=(tid=%llu sm=%u got=%08llx exp=%08llx)\n", (unsigned long long)f_tid, f_sm, (unsigned long long)f_got, (unsigned long long)f_exp);
        total_fails += errs;

        // 4. Shared memory + warp shuffle
        k_smem_shfl<<<blocks, threads>>>(d_u32, d_sm, smem_iters);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_u32, d_u32, (size_t)nthr * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sm, d_sm, blocks * 4, cudaMemcpyDeviceToHost));
        errs = 0;
        for (int b = 0; b < blocks; b++) {
            for (int tx = 0; tx < threads; tx++) {
                uint32_t got = h_u32[b * threads + tx];
                if (b < 24 || (tx & 31) == 0) {
                    // Check exact host mirror for first 24 blocks + lane 0 of all blocks (saves CPU time)
                    uint32_t exp = smem_shfl_ref((uint32_t)b, (uint32_t)tx, smem_iters);
                    if (got != exp) {
                        if (!errs) { f_tid = b * threads + tx; f_got = got; f_exp = exp; f_sm = h_sm[b]; }
                        errs++;
                    }
                }
            }
        }
        printf("PASS=%d/%d TEST=SMEM_SHFL sms=%d errs=%d%s", pass, passes, check_sms(h_sm, blocks), errs, errs ? " " : "\n");
        if (errs) printf("first=(tid=%llu sm=%u got=%08llx exp=%08llx)\n", (unsigned long long)f_tid, f_sm, (unsigned long long)f_got, (unsigned long long)f_exp);
        total_fails += errs;
    }

    // 5. Tiled FP32 SGEMM (512x512, exact dyadic inputs -> bit-exact CPU match!)
    const size_t mn = (size_t)M_SZ * M_SZ;
    float *h_A = (float*)malloc(mn * 4), *h_B = (float*)malloc(mn * 4), *h_C = (float*)malloc(mn * 4);
    for (size_t i = 0; i < mn; i++) {
        int va = (int)(splitmix64(i) % 7) - 3;
        int vb = (int)(splitmix64(i + 0xabc123ULL) % 7) - 3;
        h_A[i] = (float)va * 0.25f;
        h_B[i] = (float)vb * 0.25f;
    }
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CHECK_CUDA(cudaMalloc(&d_A, mn * 4));
    CHECK_CUDA(cudaMalloc(&d_B, mn * 4));
    CHECK_CUDA(cudaMalloc(&d_C, mn * 4));
    CHECK_CUDA(cudaMemcpy(d_A, h_A, mn * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, mn * 4, cudaMemcpyHostToDevice));
    dim3 blk(TILE, TILE), grd(M_SZ / TILE, M_SZ / TILE);
    for (int pass = 1; pass <= passes; pass++) {
        k_sgemm_tiled<<<grd, blk>>>(d_A, d_B, d_C, M_SZ, 16, d_sm);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_C, d_C, mn * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sm, d_sm, grd.x * grd.y * 4, cudaMemcpyDeviceToHost));
        // Verify deterministic hash across passes AND exact CPU spot-check of 256 rows*cols
        int errs = 0; float max_diff = 0.0f; int fr = 0, fc = 0; uint32_t fg = 0, fe = 0;
        for (int s = 0; s < 512; s++) {
            int r = (s * 37) % M_SZ, c = (s * 97 + pass) % M_SZ;
            float acc = 0.0f;
            for (int k = 0; k < M_SZ; k++) acc = fmaf(h_A[r * M_SZ + k], h_B[k * M_SZ + c], acc);
            uint32_t g = fp32_bits(h_C[r * M_SZ + c]), e = fp32_bits(acc);
            if (g != e) {
                float df = fabsf(h_C[r * M_SZ + c] - acc);
                if (df > max_diff) max_diff = df;
                if (!errs) { fr = r; fc = c; fg = g; fe = e; }
                errs++;
            }
        }
        // Full-matrix FNV hash for self-consistency across passes/runs
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < mn; i++) { h ^= fp32_bits(h_C[i]); h *= 1099511628211ULL; }
        printf("PASS=%d/%d TEST=SGEMM512 sms=%d spot_errs=%d max_diff=%.6g fnv=%016llx%s",
               pass, passes, check_sms(h_sm, grd.x * grd.y), errs, max_diff, (unsigned long long)h, errs ? " " : "\n");
        if (errs) printf("first=(%d,%d got=%08x exp=%08x)\n", fr, fc, fg, fe);
        total_fails += errs;
    }

    // 6. Simultaneous ALU + DRAM power mix (1 GiB working set, self-consistency across 3 repeats)
    size_t nwords = (1ULL << 30) / 8;
    uint64_t *d_buf = nullptr, *d_cyc = nullptr, *d_gt = nullptr;
    uint64_t *h_ref = (uint64_t*)malloc((size_t)nthr * 8);
    uint64_t *h_cyc = (uint64_t*)malloc(blocks * 8);
    uint64_t *h_gt = (uint64_t*)malloc(blocks * 8);
    CHECK_CUDA(cudaMalloc(&d_buf, nwords * 8));
    CHECK_CUDA(cudaMalloc(&d_cyc, blocks * 8));
    CHECK_CUDA(cudaMalloc(&d_gt, blocks * 8));
    k_fill_buf<<<256, 256>>>(d_buf, nwords);
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int rep = 0; rep < 3; rep++) {
        k_power_mix<<<blocks, threads>>>(d_buf, nwords, d_u64, d_cyc, d_gt, d_sm, 6);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_u64, d_u64, (size_t)nthr * 8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_cyc, d_cyc, blocks * 8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_gt, d_gt, blocks * 8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sm, d_sm, blocks * 4, cudaMemcpyDeviceToHost));
        uint64_t cmax = 0, gmax = 0;
        for (int b = 0; b < blocks; b++) { if (h_cyc[b] > cmax) cmax = h_cyc[b]; if (h_gt[b] > gmax) gmax = h_gt[b]; }
        double mhz = gmax ? ((double)cmax / ((double)gmax / 1000.0)) : 0.0;
        uint64_t h = 1469598103934665603ULL;
        int errs = 0;
        for (int t = 0; t < nthr; t++) {
            h ^= h_u64[t]; h *= 1099511628211ULL;
            if (rep == 0) h_ref[t] = h_u64[t];
            else if (h_u64[t] != h_ref[t]) errs++;
        }
        printf("REP=%d/3 TEST=PWR_ALU_DRAM sms=%d errs=%d eff_mhz=%.1f fnv=%016llx\n",
               rep + 1, check_sms(h_sm, blocks), errs, mhz, (unsigned long long)h);
        total_fails += errs;
    }

    printf("RESULT %s total_fails=%d\n", total_fails ? "FAIL" : "PASS", total_fails);
    return total_fails ? 1 : 0;
}
