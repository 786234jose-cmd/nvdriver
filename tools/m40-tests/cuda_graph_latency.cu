// SPDX-License-Identifier: MIT
// Tesla M40 (GM200, sm_52) CUDA Graph replay vs ordinary launch latency benchmark.
//
// Measures ordinary empty-kernel launches and single-node / N-node CUDA Graph replay
// separately so graph overhead and ordinary enqueue latency stay clearly distinguished.
// Build on Linux tower:
//   nvcc -O2 -std=c++17 -arch=sm_52 -o cuda_graph_latency cuda_graph_latency.cu

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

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
    printf("%-30s n=%zu min=%.3f p50=%.3f mean=%.3f p95=%.3f p99=%.3f max=%.3f us\n",
           label, samples.size(), samples.front(), percentile(samples, 0.50),
           mean, percentile(samples, 0.95), percentile(samples, 0.99), samples.back());
    fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
    uint64_t warmup = 200;
    uint64_t batches = 5;
    uint64_t iters = 2000;
    uint64_t graph_nodes = 16;
    uint64_t sync_iters = 1000;
    std::vector<uint64_t> node_sweep;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto take = [&](uint64_t *dst) {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); exit(2); }
            *dst = strtoull(argv[++i], nullptr, 10);
        };
        if (a == "--warmup") take(&warmup);
        else if (a == "--batches") take(&batches);
        else if (a == "--iters") take(&iters);
        else if (a == "--nodes") take(&graph_nodes);
        else if (a == "--sync-iters") take(&sync_iters);
        else if (a == "--sweep") {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for --sweep\n"); exit(2); }
            std::string list = argv[++i];
            size_t pos = 0;
            while (pos < list.size()) {
                size_t comma = list.find(',', pos);
                std::string tok = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) node_sweep.push_back(strtoull(tok.c_str(), nullptr, 10));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else { fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 2; }
    }
    if (node_sweep.empty()) node_sweep.push_back(graph_nodes);

    int exit_code = 0;
    cudaDeviceProp props{};
    char pci_bdf[32] = {};
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    cudaGraph_t graph1 = nullptr, graphN = nullptr;
    cudaGraphExec_t exec1 = nullptr, execN = nullptr;
    std::vector<double> ord_enq, ord_e2e, ord_sync;
    std::vector<double> g1_enq, g1_e2e, g1_sync;
    std::vector<double> gN_enq, gN_sync_wait, gN_e2e, gN_evt;

    CHECK_CUDA(cudaGetDeviceProperties(&props, 0));
    CHECK_CUDA(cudaDeviceGetPCIBusId(pci_bdf, sizeof(pci_bdf), 0));
    printf("device=%s pci_bdf=%s cc=%d.%d warmup=%llu batches=%llu iters=%llu nodes=%llu sync_iters=%llu\n",
           props.name, pci_bdf, props.major, props.minor,
           static_cast<unsigned long long>(warmup), static_cast<unsigned long long>(batches),
           static_cast<unsigned long long>(iters), static_cast<unsigned long long>(graph_nodes),
           static_cast<unsigned long long>(sync_iters));

    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    empty_kernel<<<1, 1, 0, stream>>>();
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph1));
    CHECK_CUDA(cudaGraphInstantiate(&exec1, graph1, nullptr, nullptr, 0));

    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (uint64_t n = 0; n < graph_nodes; ++n) empty_kernel<<<1, 1, 0, stream>>>();
    CHECK_CUDA(cudaStreamEndCapture(stream, &graphN));
    CHECK_CUDA(cudaGraphInstantiate(&execN, graphN, nullptr, nullptr, 0));

    for (uint64_t i = 0; i < warmup; ++i) {
        empty_kernel<<<1, 1, 0, stream>>>();
        CHECK_CUDA(cudaGraphLaunch(exec1, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    for (uint64_t b = 0; b < batches; ++b) {
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto t0 = Clock::now();
        for (uint64_t i = 0; i < iters; ++i) empty_kernel<<<1, 1, 0, stream>>>();
        auto t1 = Clock::now();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto t2 = Clock::now();
        ord_enq.push_back(us_between(t0, t1) / static_cast<double>(iters));
        ord_e2e.push_back(us_between(t0, t2) / static_cast<double>(iters));

        t0 = Clock::now();
        for (uint64_t i = 0; i < iters; ++i) CHECK_CUDA(cudaGraphLaunch(exec1, stream));
        t1 = Clock::now();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        t2 = Clock::now();
        g1_enq.push_back(us_between(t0, t1) / static_cast<double>(iters));
        g1_e2e.push_back(us_between(t0, t2) / static_cast<double>(iters));
    }

    for (uint64_t i = 0; i < sync_iters; ++i) {
        auto t0 = Clock::now();
        empty_kernel<<<1, 1, 0, stream>>>();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        ord_sync.push_back(us_between(t0, Clock::now()));

        t0 = Clock::now();
        CHECK_CUDA(cudaGraphLaunch(exec1, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        g1_sync.push_back(us_between(t0, Clock::now()));
    }

    print_dist("ordinary_batch_enqueue", ord_enq);
    print_dist("ordinary_batch_e2e", ord_e2e);
    print_dist("ordinary_sync_roundtrip", ord_sync);
    print_dist("graph1_batch_enqueue", g1_enq);
    print_dist("graph1_batch_e2e", g1_e2e);
    print_dist("graph1_sync_roundtrip", g1_sync);

    for (uint64_t nodes : node_sweep) {
        if (execN) { cudaGraphExecDestroy(execN); execN = nullptr; }
        if (graphN) { cudaGraphDestroy(graphN); graphN = nullptr; }
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (uint64_t n = 0; n < nodes; ++n) empty_kernel<<<1, 1, 0, stream>>>();
        CHECK_CUDA(cudaStreamEndCapture(stream, &graphN));
        CHECK_CUDA(cudaGraphInstantiate(&execN, graphN, nullptr, nullptr, 0));

        // Keep large graphs fast while preserving enough samples for percentiles.
        uint64_t reps = std::max<uint64_t>(8, std::min<uint64_t>(iters, 16000 / std::max<uint64_t>(nodes, 1)));
        for (uint64_t w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(execN, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        gN_enq.clear(); gN_sync_wait.clear(); gN_e2e.clear(); gN_evt.clear();
        for (uint64_t b = 0; b < batches; ++b) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaEventRecord(ev_start, stream));
            auto t0 = Clock::now();
            for (uint64_t i = 0; i < reps; ++i) CHECK_CUDA(cudaGraphLaunch(execN, stream));
            auto t1 = Clock::now();
            CHECK_CUDA(cudaEventRecord(ev_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(ev_stop));
            auto t2 = Clock::now();
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            double total_launches = static_cast<double>(reps * nodes);
            gN_enq.push_back(us_between(t0, t1) / static_cast<double>(reps));
            gN_sync_wait.push_back(us_between(t1, t2) / static_cast<double>(reps));
            gN_e2e.push_back(us_between(t0, t2) / total_launches);
            gN_evt.push_back(static_cast<double>(ms) * 1000.0 / total_launches);
        }
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "g%llu_cpu_submit_per_rep", static_cast<unsigned long long>(nodes));
        print_dist(lbl, gN_enq);
        snprintf(lbl, sizeof(lbl), "g%llu_sync_wait_per_rep", static_cast<unsigned long long>(nodes));
        print_dist(lbl, gN_sync_wait);
        snprintf(lbl, sizeof(lbl), "g%llu_e2e_per_node", static_cast<unsigned long long>(nodes));
        print_dist(lbl, gN_e2e);
        snprintf(lbl, sizeof(lbl), "g%llu_gpu_exec_per_node", static_cast<unsigned long long>(nodes));
        print_dist(lbl, gN_evt);
    }
    printf("RESULT PASS\n");

cleanup:
    if (execN) cudaGraphExecDestroy(execN);
    if (exec1) cudaGraphExecDestroy(exec1);
    if (graphN) cudaGraphDestroy(graphN);
    if (graph1) cudaGraphDestroy(graph1);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (ev_start) cudaEventDestroy(ev_start);
    if (stream) cudaStreamDestroy(stream);
    return exit_code;
}
