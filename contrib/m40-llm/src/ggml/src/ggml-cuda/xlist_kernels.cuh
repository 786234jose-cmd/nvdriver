// xlist_kernels.cuh -- sm_52-native capture-safe grouping-list builder for MoE expert dedup.
// Derived from work/xexp/xlist_kernels.cuh with Volta-only __match_any_sync replaced by
// deterministic shared-memory atomicOr(wmask) + __popc.
//
// Contract:
//   ids      int32 [n_used rows x T tokens]: expert(slot, tok) = ids[slot + tok*ids_s1]
//   n_pairs  = n_used * T <= 64, n_used in 1..8, ids_s1 >= n_used
//   Output   xlist::scratch (836 B, caller pool-allocated -- capture-safe):
//     ids[u]          expert id (0..255), ascending order (u = 0..count-1); -1 for u >= count
//     pcnt[u]         pair count per expert (<= XL_TMAX=8); 0 for u >= count
//     pairs[u*8 + i]  packed p = slot + n_used*tok, ascending p within expert
//     count           |U| = number of distinct experts
//   Determinism: bitmap atomicOr and per-warp rank mask atomicOr are associative/commutative,
//   and ranks/positions derive purely from popcounts => byte-identical across replays.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace xlist {

constexpr int XL_TMAX      = 8;   // max tokens per call (MMVQ_MAX_BATCH_SIZE)
constexpr int XL_NUSED_MAX = 8;   // max top-k slots per token
constexpr int XL_UMAX      = XL_TMAX * XL_NUSED_MAX;              // 64: pairs == distinct bound
constexpr int XL_NEXP      = 256;                                 // expert id space (0..255)

struct scratch {
    int32_t ids[XL_UMAX];                    // 256 B  union list, ascending expert id
    uint8_t pcnt[XL_UMAX];                   //  64 B  pair count per union slot
    uint8_t pairs[XL_UMAX * XL_TMAX];        // 512 B  packed p = slot + n_used*tok
    int32_t count;                           //   4 B  |U|
};                                           // total 836 B (<= 1 KB)
static_assert(sizeof(scratch) <= 1024, "xlist scratch grew past 1 KB");

static __global__ void __launch_bounds__(64) k_xlist_group(
        const int32_t * __restrict__ ids, const int n_pairs, const int n_used,
        const int64_t ids_s1, scratch * __restrict__ out) {
    __shared__ uint32_t bm[XL_NEXP / 32];     //  32 B  presence bitmap
    __shared__ int32_t  erank[XL_NEXP];       // 1 KB   expert -> union rank (-1 if absent)
    __shared__ int32_t  es[XL_UMAX];          // 256 B  cached expert of pair p (phase 1 -> 3)
    __shared__ uint32_t wmask[2][XL_UMAX];    // 512 B  per-warp lane masks indexed by union rank

    const int tid = threadIdx.x;              // thread tid owns pair p == tid (n_pairs <= 64)

    if (tid < XL_NEXP / 32) { bm[tid] = 0u; }
    wmask[0][tid] = 0u;
    wmask[1][tid] = 0u;
    __syncthreads();

    // ---- phase 1: cache experts + presence bitmap -------------------------------------
    if (tid < n_pairs) {
        const int p = tid;
        const int e = ids[(p % n_used) + (int64_t)(p / n_used) * ids_s1];
        es[tid]     = e;
        if (e >= 0 && e < XL_NEXP) {
            atomicOr(&bm[e >> 5], 1u << (e & 31));
        }
    } else {
        es[tid] = -1;                         // sentinel: never matches a real expert (ids >= 0)
    }
    __syncthreads();

    // ---- phase 2: union rank = #set bits below e (ascending expert id, no sort) -------
    for (int e = tid; e < XL_NEXP; e += 64) {
        const int w = e >> 5;
        uint32_t below = 0u;
#pragma unroll
        for (int i = 0; i < XL_NEXP / 32; ++i) {
            if (i < w)       below += __popc(bm[i]);
            else if (i == w) below += __popc(bm[w] & ((1u << (e & 31)) - 1u));
        }
        erank[e] = ((bm[w] >> (e & 31)) & 1u) ? (int32_t)below : -1;
    }
    __syncthreads();

    // ---- phase 3: sm_52-native deterministic pair attach (atomicOr + __popc) ----------
    const int p    = tid;
    const int e    = es[tid];
    const int lane = tid & 31;
    const int w    = tid >> 5;
    int r = -1;
    if (e >= 0 && e < XL_NEXP) {
        r = erank[e];                         // >= 0 guaranteed: every valid e set its bitmap bit
        atomicOr(&wmask[w][r], 1u << lane);   // OR is commutative => order-independent, deterministic
    }
    __syncthreads();

    if (r >= 0) {
        const uint32_t m0 = wmask[0][r];
        const uint32_t m1 = wmask[1][r];
        const uint32_t m  = (w == 0) ? m0 : m1;
        const int pos_in_warp = __popc(m & ((1u << lane) - 1u));
        const int pos = pos_in_warp + ((w == 1) ? __popc(m0) : 0);
        if (pos < XL_TMAX) { out->pairs[r * XL_TMAX + pos] = (uint8_t)p; }
    }

    // ---- publish: union list + counts + dead-slot sentinels ----------------------------
    int count = 0;
#pragma unroll
    for (int i = 0; i < XL_NEXP / 32; ++i) { count += __popc(bm[i]); }   // identical on all threads

    for (int e2 = tid; e2 < XL_NEXP; e2 += 64) {
        const int r2 = erank[e2];
        if (r2 >= 0) {                        // ranks are 0..count-1, distinct => each slot written once
            out->ids[r2]  = e2;
            const int c   = __popc(wmask[0][r2]) + __popc(wmask[1][r2]);
            out->pcnt[r2] = (uint8_t)(c < XL_TMAX ? c : XL_TMAX);
        }
    }
    if (tid >= count) {                       // dead slots: defined values, disjoint from ranks above
        out->ids[tid]  = -1;
        out->pcnt[tid] = 0;
    }
    if (tid == 0) { out->count = count; }
}

// Fail-closed launcher: false => caller runs today's path.
static inline bool xlist_group_launch(const int32_t * ids, int n_pairs, int n_used,
                                      int64_t ids_s1, scratch * scr, cudaStream_t stream) {
    if (!ids || !scr) return false;
    if (n_pairs < 0 || n_pairs > XL_UMAX || n_used < 1 || n_used > XL_NUSED_MAX
            || ids_s1 < n_used) return false;
    k_xlist_group<<<1, 64, 0, stream>>>(ids, n_pairs, n_used, ids_s1, scr);
    return true;
}

} // namespace xlist
