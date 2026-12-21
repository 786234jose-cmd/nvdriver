#pragma once
// Output of a delta-net layer in one launch: rms norm * weight, * sigmoid(z), and the q8_1 rows the next matmul reads.
// One warp per head row of 128 values, 4 values per lane, as rms_norm_f32<float, 32, 1, true, true>. block_q8_1 i of the row
// belongs to lanes 8i to 8i + 7. The float result is written too, so a matmul that wants floats still finds them.
template <int width>
static __device__ __forceinline__ float gdn_post_max(float x) {
#pragma unroll
    for (int o = width/2; o > 0; o >>= 1) { x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, width)); }
    return x;
}

template <bool WRITE_Q8 = true>
static __global__ void k_gdn_post(const float * x, const float * w, const float * z, const int64_t z1, const int64_t z2, float * out, block_q8_1 * q8,
        const int H, const int nrows, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y, lane = threadIdx.x;
    if (row >= nrows) { return; }
    const float4 v = ((const float4 *) x)[row*32 + lane];
    const float4 m = ((const float4 *) w)[lane];
    const float4 g = ((const float4 *) (z + (row/H)*z2 + (row%H)*z1))[lane];
    float tmp = 0.0f;
    tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = warp_reduce_sum(tmp);
    const float scale = rsqrtf(tmp / ncols + eps);
    float4 r = make_float4(scale*v.x, scale*v.y, scale*v.z, scale*v.w);
    r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
    r.x = __fmul_rn(r.x, 1.0f / (1.0f + expf(-g.x)));
    r.y = __fmul_rn(r.y, 1.0f / (1.0f + expf(-g.y)));
    r.z = __fmul_rn(r.z, 1.0f / (1.0f + expf(-g.z)));
    r.w = __fmul_rn(r.w, 1.0f / (1.0f + expf(-g.w)));
    ((float4 *) out)[row*32 + lane] = r;

    if constexpr (WRITE_Q8) {
        // = quantize_q8_1
        const float amax = gdn_post_max<8>(fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
        const float d    = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : roundf(r.x / d), q1 = amax == 0.0f ? 0 : roundf(r.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : roundf(r.z / d), q3 = amax == 0.0f ? 0 : roundf(r.w / d);
        int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, o, 8); }
        block_q8_1 * b = q8 + row*4 + lane/8;
        ((uint32_t *) b->qs)[lane%8] = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) | ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
        if (lane%8 == 0) { b->ds = make_half2(d, d * sum); }
    }
}
