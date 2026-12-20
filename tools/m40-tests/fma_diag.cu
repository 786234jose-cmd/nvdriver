#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

__global__ void fma_loop(float *out, uint64_t *cyc, uint64_t *gt, uint32_t *smids, int iters) {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    float a = 1.0001f + (float)threadIdx.x * 1e-6f;
    float b = 1.0002f, c = 0.9999f;
    uint64_t g0, g1, c0, c1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    for (int i = 0; i < iters; i++) {
        a = fmaf(a, b, c);
        b = fmaf(b, c, a);
        c = fmaf(c, a, b);
    }
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
    if (threadIdx.x == 0) {
        out[blockIdx.x] = a + b + c;
        cyc[blockIdx.x] = c1 - c0;
        gt[blockIdx.x] = g1 - g0;
        smids[blockIdx.x] = sm;
    }
}

__global__ void scatter_rw(uint64_t *buf, size_t nwords, size_t stride_words, int passes, uint64_t *sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t nthr = (size_t)gridDim.x * blockDim.x;
    uint64_t acc = 0;
    for (int p = 0; p < passes; p++) {
        size_t pos = ((idx * stride_words) + (size_t)p * 1315423911ULL) % nwords;
        for (int k = 0; k < 256; k++) {
            acc ^= buf[pos];
            pos = (pos + stride_words) % nwords;
        }
    }
    if (idx < nthr && acc == 0xdeadbeefULL) *sink = acc;
}

static void measure(const char *tag, float *d_out, uint64_t *d_cyc, uint64_t *d_gt, uint32_t *d_sm, int blocks, int iters) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    fma_loop<<<blocks, 32>>>(d_out, d_cyc, d_gt, d_sm, iters);
    cudaEventRecord(e1);
    cudaError_t err = cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    if (err != cudaSuccess) {
        printf("%-24s ERR=%s\n", tag, cudaGetErrorString(err));
        return;
    }
    uint64_t h_cyc[64], h_gt[64];
    uint32_t h_sm[64], seen[256] = {0};
    cudaMemcpy(h_cyc, d_cyc, blocks * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gt, d_gt, blocks * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sm, d_sm, blocks * 4, cudaMemcpyDeviceToHost);
    uint64_t cmin = ~0ULL, cmax = 0, gmin = ~0ULL, gmax = 0;
    int uniq = 0;
    uint32_t max_b = 0;
    for (int i = 0; i < blocks; i++) {
        if (h_cyc[i] < cmin) cmin = h_cyc[i];
        if (h_cyc[i] > cmax) cmax = h_cyc[i];
        if (h_gt[i] < gmin) gmin = h_gt[i];
        if (h_gt[i] > gmax) gmax = h_gt[i];
        if (h_sm[i] < 256) {
            if (!seen[h_sm[i]]) uniq++;
            seen[h_sm[i]]++;
            if (seen[h_sm[i]] > max_b) max_b = seen[h_sm[i]];
        }
    }
    double gmax_us = (double)gmax / 1000.0;
    double eff_mhz = (gmax > 0) ? ((double)cmax / gmax_us) : 0.0;
    printf("%-24s ev=%7.3f ms uniq_sms=%d max_b=%u cyc=[%llu..%llu] gt_us=[%llu..%llu] eff_mhz=%.1f\n",
           tag, ms, uniq, max_b,
           (unsigned long long)cmin, (unsigned long long)cmax,
           (unsigned long long)(gmin/1000), (unsigned long long)(gmax/1000),
           eff_mhz);
}

int main(void) {
    setbuf(stdout, NULL);
    const int blocks = 24, iters = 150000;
    float *d_out; uint64_t *d_cyc, *d_gt, *d_sink; uint32_t *d_sm;
    cudaMalloc(&d_out, blocks * 4);
    cudaMalloc(&d_cyc, blocks * 8);
    cudaMalloc(&d_gt, blocks * 8);
    cudaMalloc(&d_sm, blocks * 4);
    cudaMalloc(&d_sink, 8);
    measure("0_warmup", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    measure("1_baseline", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    void *big = NULL;
    size_t sz = 16ULL << 30;
    if (cudaMalloc(&big, sz) != cudaSuccess) { printf("ERR malloc 16G\n"); return 1; }
    measure("2_after_malloc16G", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    cudaMemset(big, 0x5a, sz); cudaDeviceSynchronize();
    measure("3_after_memset16G", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    cudaMemset(big, 0xa5, 4ULL << 30); cudaDeviceSynchronize();
    measure("4_after_seq4G", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    scatter_rw<<<256, 256>>>((uint64_t*)big, sz / 8, 512 / 8, 4, d_sink); cudaDeviceSynchronize();
    measure("5_after_sc16G_4K_512B", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    scatter_rw<<<256, 256>>>((uint64_t*)big, sz / 8, 4096 / 8, 4, d_sink); cudaDeviceSynchronize();
    measure("6_after_sc16G_64K_4K", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    scatter_rw<<<256, 256>>>((uint64_t*)big, sz / 8, 4096 / 8, 4, d_sink); cudaDeviceSynchronize();
    measure("7_after_sc16G_4K_4K", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    scatter_rw<<<256, 256>>>((uint64_t*)big, (256ULL<<20) / 8, 4096 / 8, 4, d_sink); cudaDeviceSynchronize();
    measure("8_after_sc256M_4K_4K", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    sleep(1);
    measure("9_after_1s_sleep", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    cudaFree(big);
    measure("10_after_free16G", d_out, d_cyc, d_gt, d_sm, blocks, iters);
    return 0;
}
