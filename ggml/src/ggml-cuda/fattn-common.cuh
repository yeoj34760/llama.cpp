#pragma once

#include "common.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "vecdotq.cuh"

#include <cstdint>

#define FATTN_KQ_STRIDE       256
#define HALF_MAX_HALF         __float2half(65504.0f/2) // Use neg. of this instead of -INFINITY to initialize KQ max vals to avoid NaN upon subtraction.
#define SOFTMAX_FTZ_THRESHOLD -20.0f                   // Softmax exp. of values smaller than this are flushed to zero to avoid NaNs.

// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range representable
//     by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
// However, as the output from FlashAttention will usually be used as an input for a matrix multiplication this should be negligible.
// Still, the value range should be shifted as much as necessary but as little as possible.
// The macro on the following line shifts it by a factor of 2**3=8, as was needed to fix https://github.com/ggml-org/llama.cpp/issues/18606 .
#define FATTN_KQ_MAX_OFFSET (3.0f*0.6931f)

struct fattn_indexed_bias {
    const float   * table;
    const int32_t * indices;
    int64_t n_bins;
    int64_t n_keys;
    int64_t query_stride;
    const int32_t * causal_q_pos;
    const int32_t * causal_k_pos;
    float2        * chunk_meta;  // per-(seq, q, head) (max, rowsum) for chunked online merge
    int32_t         chunk_flags; // bit 0: first chunk, bit 1: last chunk
    // in-kernel k_eq_v_rope (DKQ=512, DV=512, n_rot=128) to avoid F16 scratch copy
    const int32_t * k_eq_v_pos;
    const float   * k_eq_v_norm_r;
    int64_t         k_eq_v_pos_s1;
    float           k_eq_v_freq_base;
    float           k_eq_v_freq_scale;
    int32_t         k_eq_v_n_dims;
    int32_t         k_eq_v_type;

    __device__ fattn_indexed_bias for_head(int64_t first_query, int head) const {
        return {table + first_query*query_stride + head*n_bins, indices + first_query*n_keys, n_bins, n_keys, query_stride, causal_q_pos, causal_k_pos, chunk_meta, chunk_flags, k_eq_v_pos, k_eq_v_norm_r, k_eq_v_pos_s1, k_eq_v_freq_base, k_eq_v_freq_scale, k_eq_v_n_dims, k_eq_v_type};
    }

    __device__ float add(float mask, int query, int key) const {
        const int bin = indices[query*n_keys + key];
        return bin >= 0 && bin < n_bins ? mask + table[query*query_stride + bin] : mask;
    }
};

// ggml-cpu returns zero for the 0/0 of a fully masked query.
static __device__ __forceinline__ float fattn_normalize(float value, float rowsum) {
    return value == 0.0f && rowsum == 0.0f ? 0.0f : value/rowsum;
}

using fattn_kernel_t = void (*)(
        const float2 * __restrict__ Q,
        const char   * __restrict__ K,
        const char   * __restrict__ V,
        const half   * __restrict__ mask,
        const float  * __restrict__ sinks,
        const int    * __restrict__ KV_max,
        const int    * __restrict__ KV_rows,
        float        * __restrict__ dst,
        float2       * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_indexed_bias bias);

typedef float (*vec_dot_KQ_t)(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds);

template <typename T_src, typename T_dst>
using fattn_load_tile_t = void (*)(
    const T_src * __restrict__ KV, T_dst * __restrict__ tile_KV, const int D2, const int stride_KV,
    const int k_VKQ_0, const int i_sup, const int32_t * __restrict__ indices);

struct ggml_cuda_flash_attn_ext_f16_extra_data {
    uintptr_t K;
    uintptr_t V;
    uintptr_t end;
};

// per-device shared F16 scratch for FA K/V dequantization (avoids static duplication across contexts and layers)
half * ggml_cuda_fattn_get_f16_scratch(int device, size_t nbytes, cudaStream_t stream);

struct ggml_cuda_flash_attn_ext_kv_overlap {
    bool    valid       = false;
    int64_t delta_elems = 0;
    int64_t union_ne0   = 0;
};

// detect overlapping K/V views on the same buffer (e.g. Gemma 4 compact K=V [k_R | v_U | v_R])
static inline ggml_cuda_flash_attn_ext_kv_overlap ggml_cuda_flash_attn_ext_get_kv_overlap(
        const ggml_tensor * K, const ggml_tensor * V) {
    ggml_cuda_flash_attn_ext_kv_overlap res;
    if (!K || !V || K->type != V->type || !K->view_src || K->view_src != V->view_src) {
        return res;
    }
    if (V->view_offs <= K->view_offs) {
        return res;
    }
    if (K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2] || K->ne[3] != V->ne[3]) {
        return res;
    }
    if (K->nb[1] != V->nb[1] || K->nb[2] != V->nb[2] || K->nb[3] != V->nb[3]) {
        return res;
    }
    const size_t bs = ggml_blck_size(K->type);
    const size_t ts = ggml_type_size(K->type);
    const size_t delta_bytes = V->view_offs - K->view_offs;
    if (delta_bytes % ts != 0) {
        return res;
    }
    const int64_t delta_elems = (int64_t) (delta_bytes / ts) * (int64_t) bs;
    const int64_t union_ne0   = delta_elems + V->ne[0];
    if (delta_elems >= K->ne[0] || union_ne0 <= K->ne[0]) {
        return res;
    }
    if (ggml_row_size(K->type, union_ne0) > K->nb[2]) {
        return res;
    }
    if ((delta_elems * sizeof(half)) % 16 != 0 || (union_ne0 * sizeof(half)) % 16 != 0) {
        return res;
    }
    res.valid       = true;
    res.delta_elems = delta_elems;
    res.union_ne0   = union_ne0;
    return res;
}

static inline ggml_cuda_flash_attn_ext_f16_extra_data ggml_cuda_flash_attn_ext_get_f16_extra_data(
        const ggml_tensor * dst, const bool need_f16_K, const bool need_f16_V) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED_VARS(need_f16_K, need_f16_V);

    // all F16 K/V scratch is allocated on demand from the per-device shared scratch buffer
    ggml_cuda_flash_attn_ext_f16_extra_data data = {};
    data.end = (uintptr_t) dst->data + ggml_nbytes(dst);
    return data;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8 , const void * __restrict__ Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f8_e4m3(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const uint8_t * K_f8 = (const uint8_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
#ifdef V_DOT2_F32_F16_AVAILABLE
        uint16_t tmp16[2];
        ggml_cuda_memcpy_1<sizeof(tmp16)>(tmp16, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
        const half2 * Q_h2 = (const half2 *) Q_v + k_KQ_0/(2*nthreads);
        const float2 p0 = __half22float2(__hmul2(ggml_cuda_f8_e4m3x2_to_half2(tmp16[0]), Q_h2[0]));
        const float2 p1 = __half22float2(__hmul2(ggml_cuda_f8_e4m3x2_to_half2(tmp16[1]), Q_h2[1]));
        sum += (p0.x + p0.y) + (p1.x + p1.y);
#else
        uint8_t tmp[4];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < 4; ++k_KQ_1) {
            const float k = ggml_cuda_f8_e4m3_to_fp32(tmp[k_KQ_1]);
            sum += k * ((const float *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
        }
#endif // V_DOT2_F32_F16_AVAILABLE
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * __restrict__ x, const float scale, int * __restrict__ yq32, void * __restrict__ yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, 32));
        sum +=             ggml_cuda_shfl_xor(sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

typedef void (*dequantize_V_t)(const void *, void *, const int64_t);

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f8_e4m3(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);

#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const int64_t ib    =  i0          /  QK4_0;
    const int     iqs   =  i0          % (QK4_0/2);
    const int     shift = (i0 % QK4_0) / (QK4_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
#if defined(GGML_USE_HIP)
    // Keep this VMEM read close to its packed-byte dequantization. Hoisting it too far
    // increases VGPR pressure substantially in some FlashAttention vector kernels.
    __builtin_amdgcn_sched_group_barrier(0x20, 1, 0);
#endif // defined(GGML_USE_HIP)
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsub4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsub4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q8_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const int64_t ib  = i0 / QK8_0;
    const int     iqs = i0 % QK8_0;

    static_assert(ne % 2 == 0, "bad ne");
    int8_t qs[ne];
    ggml_cuda_memcpy_1<ne, 2>(qs, x[ib].qs + iqs);

    if constexpr (std::is_same<T, half>::value) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same<T, float>::value) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <int warp_size, int nwarps, int I, int J, int stride_tile,
              bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle,
              typename T_src, typename T_dst>
struct flash_attn_load_tile_impl;

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, true, oob_check, use_sparse, KV_indirection, use_swizzle, half2, half2> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(warp_size == 32, "bad warp_size");
        static_assert(!oob_check || use_sparse, "OOB check not compatible with cp_async");
        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                constexpr int preload = 64;
                const unsigned int tile_KV_32 = ggml_cuda_cvta_generic_to_shared(tile_KV);

                int64_t i_KV;
                if constexpr (use_sparse) {
                    // padded slots gather row 0, the -inf mask removes their contribution
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : 0;
                    i_KV = index >= 0 ? index : 0;
                } else if constexpr (KV_indirection) {
                    // K/V rows given per mask column, negative rows are padding
                    i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                } else {
                    i_KV = k_VKQ_0 + i;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);
                    uint32_t offset = i*stride_tile*sizeof(half2) + k*cpy_nb;
                    if constexpr (use_swizzle) {
                        offset = ggml_cuda_mma::swizzle<stride_tile*sizeof(half2), char>(offset, i);
                    }

                    cp_async_cg_16<preload>(tile_KV_32 + offset, KV + i_KV*stride_KV + k*cpy_ne);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, use_swizzle, half2, half2> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;

        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert((J/2) % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / cpy_ne;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                const __align__(16) half2 zero[cpy_ne] = {{0.0f, 0.0f}};
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                        src = index >= 0 ? KV + int64_t(index)*stride_KV + k*cpy_ne : zero;
                    } else if (!oob_check || i < i_sup) {
                        if constexpr (KV_indirection) {
                            const int64_t i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
                            src = KV + i_KV*stride_KV + k*cpy_ne;
                        } else {
                            src = KV + int64_t(k_VKQ_0 + i)*stride_KV + k*cpy_ne;
                        }
                    } else {
                        src = zero;
                    }

                    half2 * dst;
                    if constexpr (use_swizzle) {
                        dst = ggml_cuda_mma::swizzle<stride_tile>(tile_KV, i*stride_tile + k*cpy_ne, i);
                    } else {
                        dst = tile_KV + i*stride_tile + k*cpy_ne;
                    }

                    ggml_cuda_memcpy_1<cpy_nb>(dst, src);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, use_sparse, KV_indirection, false, half2, float> {
    static __device__ __forceinline__ void load(
            const half2 * const __restrict__ KV, float * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        constexpr int cpy_nb = 16;
        constexpr int cpy_ne = cpy_nb / 4;
        constexpr int h2_per_chunk = cpy_ne / 2;

        static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
        static_assert(J % 8 == 0, "bad J");
        static_assert(J % cpy_ne == 0, "bad J");
        GGML_UNUSED(indices);

        // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
        const int chunks_per_row = D2 / h2_per_chunk;
        const half2 * const __restrict__ KV_0 = use_sparse || (KV_indirection && indices) ? KV : KV + int64_t(k_VKQ_0)*stride_KV;

        auto load_step = [&] __device__ (const int n) {
            const int stride_k = warp_size >> n;
            if (stride_k == 0) {
                return;
            }

            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > I && i >= I) {
                    break;
                }

                const __align__(16) half2 zero[h2_per_chunk] = {{0.0f, 0.0f}};
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                        src = index >= 0 ? KV + int64_t(index)*stride_KV + k*h2_per_chunk : zero;
                    } else if (!oob_check || i < i_sup) {
                        if constexpr (KV_indirection) {
                            if (indices) {
                                const int64_t i_KV = max(indices[k_VKQ_0 + i], 0);
                                src = KV_0 + i_KV*stride_KV + k*h2_per_chunk;
                            } else {
                                src = KV_0 + i*stride_KV + k*h2_per_chunk;
                            }
                        } else {
                            src = KV_0 + i*stride_KV + k*h2_per_chunk;
                        }
                    } else {
                        src = zero;
                    }

                    __align__(16) half2 tmp_h2[h2_per_chunk];
                    ggml_cuda_memcpy_1<sizeof(tmp_h2)>(tmp_h2, src);

                    __align__(16) float2 tmp_f2[h2_per_chunk];
#pragma unroll
                    for (int l = 0; l < h2_per_chunk; ++l) {
                        tmp_f2[l] = __half22float2(tmp_h2[l]);
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp_f2)>(tile_KV + i*stride_tile + k*cpy_ne, tmp_f2);
                }
            }
        };
        ggml_cuda_unroll<7>{}(load_step);
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, typename T_src, typename T_dst>
static __device__ __forceinline__ void flash_attn_load_tile(
        const T_src * const __restrict__ KV, T_dst * const __restrict__ tile_KV, const int D2, const int stride_KV,
        const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
    flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, T_src, T_dst>::load(
        KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices);
}

// Helper function to get a C++ type for calculating pointer offsets from a ggml type:
template <ggml_type type>
static __host__ __device__ auto ggml_cuda_fattn_kv_dtype() {
    if constexpr (type == GGML_TYPE_F16) {
        return half2{};
    } else {
        static_assert(type == -1, "bad type");
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
        return vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else if constexpr (type_V == GGML_TYPE_F8_E4M3) {
        return dequantize_V_f8_e4m3<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += sequence*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream);

template<int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_j,
        float * acc_dst_ptr,
        float2 * acc_meta_ptr,
        const int32_t chunk_flags) {
    constexpr int ncols = ncols1*ncols2;
    ggml_cuda_pdl_lc();
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;

    const int tile_idx = blockIdx.x; // One block per output tile.
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    // nblocks_stream_k is a multiple of ntiles_dst (== gridDim.x), so each tile gets the same number of blocks.
    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    ggml_cuda_pdl_sync();
    // Load the partial result that needs a fixup
    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Combine with all previous blocks in this tile.
    for (int bidx = b_last - 1; bidx >= b_first; --bidx) {
        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(nblocks_stream_k + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;
    }

    // Write back final result:
    if (acc_meta_ptr != nullptr) {
        const bool is_first = (chunk_flags & 1) != 0;
        const bool is_last  = (chunk_flags & 2) != 0;
        const size_t dst_off  = (size_t) sequence*ne02*ne01*D + (size_t) jt*ne02*(ncols1*D) + (size_t) zt_Q*D + (size_t) (j*ne02 + c)*D + tid;
        const size_t meta_idx = ((size_t) sequence*ne01 + (size_t) (jt*ncols1 + j))*ne02 + (size_t) (zt_Q + c);

        float merged_val    = dst_val;
        float merged_max    = max_val;
        float merged_rowsum = rowsum;
        if (!is_first) {
            const float2 old_meta = acc_meta_ptr[meta_idx];
            const float  old_val  = acc_dst_ptr[dst_off];
            if (merged_rowsum == 0.0f) {
                merged_val    = old_val;
                merged_max    = old_meta.x;
                merged_rowsum = old_meta.y;
            } else if (old_meta.y > 0.0f) {
                const float max_new   = fmaxf(old_meta.x, merged_max);
                const float diff_old  = old_meta.x - max_new;
                const float diff_cur  = merged_max - max_new;
                const float scale_old = diff_old >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_old) : 0.0f;
                const float scale_cur = diff_cur >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_cur) : 0.0f;
                merged_val    = scale_old*old_val + scale_cur*merged_val;
                merged_rowsum = scale_old*old_meta.y + scale_cur*merged_rowsum;
                merged_max    = max_new;
            }
        }
        acc_dst_ptr[dst_off] = is_last ? fattn_normalize(merged_val, merged_rowsum) : merged_val;
        __syncthreads();
        if (!is_last && tid == 0) {
            acc_meta_ptr[meta_idx] = make_float2(merged_max, merged_rowsum);
        }
    } else {
        *dst = fattn_normalize(dst_val, rowsum);
    }
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_j,
        const uint3 fd_iter_k,
        float * acc_dst_ptr,
        float2 * acc_meta_ptr,
        const int32_t chunk_flags) {
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(kbc0, fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_j);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup:
    float dst_val = 0.0f;
    float max_val = 0.0f;
    float rowsum  = 0.0f;
    ggml_cuda_pdl_sync();
    {
        dst_val = *dst;

        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Iterate over previous blocks and compute the combined results.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        // Scale the current and new value accumulators depending on the max. values.
        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < tile_kbc0) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    // Write back final result:
    if (acc_meta_ptr != nullptr) {
        const bool is_first = (chunk_flags & 1) != 0;
        const bool is_last  = (chunk_flags & 2) != 0;
        const size_t dst_off  = (size_t) sequence*ne02*ne01*D + (size_t) jt*ne02*(ncols1*D) + (size_t) zt_Q*D + (size_t) (j*ne02 + c)*D + tid;
        const size_t meta_idx = ((size_t) sequence*ne01 + (size_t) (jt*ncols1 + j))*ne02 + (size_t) (zt_Q + c);

        float merged_val    = dst_val;
        float merged_max    = max_val;
        float merged_rowsum = rowsum;
        if (!is_first) {
            const float2 old_meta = acc_meta_ptr[meta_idx];
            const float  old_val  = acc_dst_ptr[dst_off];
            if (merged_rowsum == 0.0f) {
                merged_val    = old_val;
                merged_max    = old_meta.x;
                merged_rowsum = old_meta.y;
            } else if (old_meta.y > 0.0f) {
                const float max_new   = fmaxf(old_meta.x, merged_max);
                const float diff_old  = old_meta.x - max_new;
                const float diff_cur  = merged_max - max_new;
                const float scale_old = diff_old >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_old) : 0.0f;
                const float scale_cur = diff_cur >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_cur) : 0.0f;
                merged_val    = scale_old*old_val + scale_cur*merged_val;
                merged_rowsum = scale_old*old_meta.y + scale_cur*merged_rowsum;
                merged_max    = max_new;
            }
        }
        acc_dst_ptr[dst_off] = is_last ? fattn_normalize(merged_val, merged_rowsum) : merged_val;
        __syncthreads();
        if (!is_last && tid == 0) {
            acc_meta_ptr[meta_idx] = make_float2(merged_max, merged_rowsum);
        }
    } else {
        *dst = fattn_normalize(dst_val, rowsum);
    }
}

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

// compute k_R = RoPE(pos, w_R * v_R) in-place into [0..n_rot) of each [k_R | v_U | v_R] F16 row
static __global__ void flash_attn_ext_k_eq_v_rope_f16(
        half * __restrict__ KV_f16,
        const int32_t * __restrict__ kv_pos,
        const float * __restrict__ k_norm_r,
        const int64_t n_head_dim,
        const int64_t n_kv,
        const int64_t n_head_kv,
        const int64_t ns,
        const int64_t kv_pos_s1,
        const int32_t n_rot,
        const int32_t n_dims,
        const float freq_base,
        const float freq_scale) {
    const int32_t n_rot_half = n_rot / 2;
    const int64_t union_ne0  = n_head_dim + n_rot;
    const int32_t pair_i     = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_i >= n_rot_half) {
        return;
    }

    const float inv_freq = powf(freq_base, -2.0f * (float) pair_i / (float) n_dims) * freq_scale;
    const float w0 = k_norm_r[pair_i];
    const float w1 = k_norm_r[n_rot_half + pair_i];

    for (int64_t tok = blockIdx.y; tok < n_kv; tok += gridDim.y) {
        for (int64_t hs = blockIdx.z; hs < n_head_kv * ns; hs += gridDim.z) {
            const int64_t s = hs / n_head_kv;
            const int32_t pos = kv_pos[s * kv_pos_s1 + tok];

            float sin_t, cos_t;
            sincosf((float) pos * inv_freq, &sin_t, &cos_t);

            const int64_t row_base = (hs * n_kv + tok) * union_ne0;
            const int64_t v_r_base = row_base + n_head_dim;

            const float v0 = __half2float(KV_f16[v_r_base + pair_i]) * w0;
            const float v1 = __half2float(KV_f16[v_r_base + n_rot_half + pair_i]) * w1;

            KV_f16[row_base + pair_i]              = __float2half(v0 * cos_t - v1 * sin_t);
            KV_f16[row_base + n_rot_half + pair_i] = __float2half(v0 * sin_t + v1 * cos_t);
        }
    }
}

template <int DV, int ncols1, int ncols2, typename T_K_stride, typename T_V_stride>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel,
    const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int warp_size = WARP_SIZE, const bool async_kv_preload = false
) {
    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool has_bias = ggml_flash_attn_ext_has_indexed_bias(dst);
    const ggml_tensor * bias_table   = has_bias ? dst->src[6] : nullptr;
    const ggml_tensor * bias_indices = has_bias ? dst->src[7] : nullptr;

    const bool has_kv_stage = ggml_flash_attn_ext_has_kv_stage(dst);
    const ggml_tensor * K_stage = has_kv_stage ? dst->src[8] : nullptr;
    const ggml_tensor * V_stage = has_kv_stage ? dst->src[9] : nullptr;
    const int64_t total_ne1 = has_kv_stage ? (K->ne[1] + K_stage->ne[1]) : K->ne[1];

    GGML_ASSERT(!kv_rows || !use_sparse);

    ggml_tensor * KQV = dst;

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    // Declaration order matches allocation order so LIFO pool_vmm frees in reverse.
    ggml_cuda_pool_alloc<float2> chunk_meta(pool);
    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);
    ggml_cuda_pool_alloc<float>  chunk_dst(pool);
    size_t dst_tmp_meta_cap = 0;

    const bool has_k_eq_v_rope = ggml_flash_attn_ext_has_k_eq_v_rope(KQV);
    const bool inline_k_eq_v_type =
            K->type == GGML_TYPE_F16  || K->type == GGML_TYPE_F8_E4M3 ||
            K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q5_1 ||
            K->type == GGML_TYPE_Q5_0 || K->type == GGML_TYPE_Q4_1 ||
            K->type == GGML_TYPE_Q4_0;
    const bool inline_k_eq_v_rope = has_k_eq_v_rope &&
            inline_k_eq_v_type && K->type == V->type &&
            (K->type == GGML_TYPE_F16 || Q->ne[1] <= 8) &&
            K->ne[0] == 512 && V->ne[0] == 512 &&
            K->nb[1] % sizeof(half2) == 0 && K->nb[2] % sizeof(half2) == 0 && K->nb[3] % sizeof(half2) == 0 &&
            ggml_get_op_params_i32(KQV, 6) == 128 &&
            ampere_mma_available(cc) && stream_k && !use_sparse && !kv_rows;

    const auto kv_overlap = (!has_k_eq_v_rope && need_f16_K && need_f16_V && K->type != GGML_TYPE_F16 && !V_is_K_view)
            ? ggml_cuda_flash_attn_ext_get_kv_overlap(K, V)
            : ggml_cuda_flash_attn_ext_kv_overlap{};

    // Cap per-device F16 scratch by chunking along n_kv with online softmax merge.
    constexpr size_t FATTN_SCRATCH_TARGET_BYTES = 16ULL * 1024 * 1024;
    size_t scratch_bytes_per_row = 0;
    if (has_k_eq_v_rope && !inline_k_eq_v_rope) {
        const int32_t n_rot = ggml_get_op_params_i32(KQV, 6);
        scratch_bytes_per_row = (size_t) (K->ne[0] + n_rot) * K->ne[2] * K->ne[3] * sizeof(half);
    } else if (kv_overlap.valid) {
        scratch_bytes_per_row = (size_t) kv_overlap.union_ne0 * K->ne[2] * K->ne[3] * sizeof(half);
    } else if (!has_kv_stage) {
        if (need_f16_K && K->type != GGML_TYPE_F16) {
            scratch_bytes_per_row += (size_t) K->ne[0] * K->ne[2] * K->ne[3] * sizeof(half);
        }
        if (need_f16_V && V->type != GGML_TYPE_F16 && !V_is_K_view) {
            scratch_bytes_per_row += (size_t) V->ne[0] * V->ne[2] * V->ne[3] * sizeof(half);
        }
    }

    const bool can_chunk = stream_k && !has_kv_stage && !use_sparse && !kv_rows && !has_bias && total_ne1 > FATTN_KQ_STRIDE;
    int64_t chunk_kv = total_ne1;
    if (can_chunk && scratch_bytes_per_row > 0 && scratch_bytes_per_row * (size_t) total_ne1 > FATTN_SCRATCH_TARGET_BYTES) {
        chunk_kv = (int64_t) (FATTN_SCRATCH_TARGET_BYTES / scratch_bytes_per_row);
        chunk_kv = (chunk_kv / FATTN_KQ_STRIDE) * FATTN_KQ_STRIDE;
        if (chunk_kv < FATTN_KQ_STRIDE) {
            chunk_kv = FATTN_KQ_STRIDE;
        }
        if (chunk_kv > total_ne1) {
            chunk_kv = total_ne1;
        }
    }
    const bool use_chunked = chunk_kv < total_ne1;
    if (use_chunked) {
        chunk_meta.alloc((size_t) Q->ne[1] * Q->ne[2] * Q->ne[3]);
    }

    const int ntiles_x     = ((Q->ne[1] + ncols1 - 1) / ncols1);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // TODO other tensor dimensions after removal of WMMA kernel:
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    GGML_ASSERT(block_dim.x % warp_size == 0);

    // sparse: a query tile of ncols1 queries shares one index list, the union of the queries' visible columns
    int32_t n_kv_max = 0;
    if (use_sparse) {
        GGML_ASSERT(mask != nullptr);
        const int32_t n_kv_max_query = ggml_get_op_params_i32(KQV, 4);
        GGML_ASSERT(n_kv_max_query > 0);
        n_kv_max = std::min<int64_t>(K->ne[1], int64_t(ncols1)*n_kv_max_query);

        const size_t n_lists = size_t(ntiles_x) * mask->ne[3];

        KV_max.alloc(size_t(n_kv_max)*n_lists + n_lists);
        ggml_cuda_flash_attn_ext_compact_mask(mask, KV_max.ptr, KV_max.ptr + size_t(n_kv_max)*n_lists, Q->ne[1], ncols1, n_kv_max, main_stream);
    }

    const bool has_causal_pos = ggml_flash_attn_ext_has_causal_pos(KQV);

    for (int64_t k_off = 0; k_off < total_ne1; k_off += chunk_kv) {
        const int64_t cur_ne1   = std::min<int64_t>(chunk_kv, total_ne1 - k_off);
        const int64_t cur_n_kv_cols = kv_rows ? kv_rows->ne[0] : cur_ne1;
        const bool is_first_chunk = (k_off == 0);
        const bool is_last_chunk  = (k_off + cur_ne1 >= total_ne1);
        const int32_t chunk_flags = use_chunked ? ((is_first_chunk ? 1 : 0) | (is_last_chunk ? 2 : 0)) : 0;

        const char * K_data = (const char *) K->data + (size_t) k_off * K->nb[1];
        size_t nb11 = K->nb[1];
        size_t nb12 = K->nb[2];
        size_t nb13 = K->nb[3];

        const char * V_data = (const char *) V->data + (size_t) k_off * V->nb[1];
        size_t nb21 = V->nb[1];
        size_t nb22 = V->nb[2];
        size_t nb23 = V->nb[3];

        if (inline_k_eq_v_rope) {
            // Read F16 [v_U | v_R] directly in kernel and compute k_R = RoPE(pos, w_R * v_R) on the fly.
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else if (has_k_eq_v_rope) {
            const int32_t n_rot      = ggml_get_op_params_i32(KQV, 6);
            const int32_t n_dims     = ggml_get_op_params_i32(KQV, 7);
            const float   freq_base  = ggml_get_op_params_f32(KQV, 8);
            const float   freq_scale = ggml_get_op_params_f32(KQV, 9);
            const ggml_tensor * kv_pos   = KQV->src[8];
            const ggml_tensor * k_norm_r = KQV->src[9];

            const int64_t union_ne0 = K->ne[0] + n_rot;
            const size_t  ts        = ggml_type_size(K->type);

            GGML_ASSERT(K->nb[0] == ts);
            const size_t scratch_bytes = (size_t) union_ne0 * cur_ne1 * K->ne[2] * K->ne[3] * sizeof(half);
            half * KV_f16 = ggml_cuda_fattn_get_f16_scratch(id, scratch_bytes, main_stream);

            to_fp16_strided_cuda_t to_fp16_strided = ggml_get_to_fp16_strided_cuda(K->type);
            GGML_ASSERT(to_fp16_strided != nullptr);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            to_fp16_strided(K_data, KV_f16 + n_rot, K->ne[0], cur_ne1, K->ne[2], K->ne[3], s01, s02, s03, union_ne0, main_stream);

            const int32_t n_rot_half = n_rot / 2;
            const int32_t threads_x  = n_rot_half < 128 ? n_rot_half : 128;
            const dim3 rope_blocks(
                (n_rot_half + threads_x - 1) / threads_x,
                (int) std::min<int64_t>(cur_ne1, 65535),
                (int) std::min<int64_t>(K->ne[2] * K->ne[3], 65535));
            const int64_t kv_pos_s1 = kv_pos->nb[1] / sizeof(int32_t);
            flash_attn_ext_k_eq_v_rope_f16<<<rope_blocks, threads_x, 0, main_stream>>>(
                KV_f16,
                (const int32_t *) kv_pos->data + k_off,
                (const float *) k_norm_r->data,
                K->ne[0], cur_ne1, K->ne[2], K->ne[3],
                kv_pos_s1, n_rot, n_dims, freq_base, freq_scale);
            CUDA_CHECK(cudaGetLastError());

            nb11   = union_ne0 * sizeof(half);
            nb12   = cur_ne1 * nb11;
            nb13   = K->ne[2] * nb12;
            K_data = (char *) KV_f16;
            V_data = (char *) (KV_f16 + n_rot);
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else if (kv_overlap.valid) {
            const size_t bs = ggml_blck_size(K->type);
            const size_t ts = ggml_type_size(K->type);
            const size_t row_bytes = ggml_row_size(K->type, kv_overlap.union_ne0);

            const size_t scratch_bytes = (size_t) kv_overlap.union_ne0 * cur_ne1 * K->ne[2] * K->ne[3] * sizeof(half);
            half * KV_f16 = ggml_cuda_fattn_get_f16_scratch(id, scratch_bytes, main_stream);

            const bool is_union_contig =
                    !use_chunked &&
                    K->nb[0] == ts &&
                    K->nb[2] == row_bytes &&
                    K->nb[1] == (size_t) K->ne[2] * row_bytes &&
                    (K->ne[3] == 1 || K->nb[3] == (size_t) K->ne[1] * K->nb[1]);

            if (is_union_contig) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
                to_fp16(K_data, KV_f16, kv_overlap.union_ne0 * cur_ne1 * K->ne[2] * K->ne[3], main_stream);

                nb11 = nb11 * bs * sizeof(half) / ts;
                nb12 = nb12 * bs * sizeof(half) / ts;
                nb13 = nb13 * bs * sizeof(half) / ts;
            } else {
                GGML_ASSERT(K->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
                const int64_t s01 = nb11 / ts;
                const int64_t s02 = nb12 / ts;
                const int64_t s03 = nb13 / ts;
                to_fp16(K_data, KV_f16, kv_overlap.union_ne0, cur_ne1, K->ne[2], K->ne[3], s01, s02, s03, main_stream);

                nb11 = kv_overlap.union_ne0 * sizeof(half);
                nb12 = cur_ne1 * nb11;
                nb13 = K->ne[2] * nb12;
            }

            K_data = (char *) KV_f16;
            V_data = (char *) (KV_f16 + kv_overlap.delta_elems);
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else if (has_kv_stage) {
            GGML_ASSERT(K->ne[3] == 1 && V->ne[3] == 1 && !V_is_K_view);
            GGML_ASSERT(ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(K_stage));
            GGML_ASSERT(ggml_is_contiguously_allocated(V) && ggml_is_contiguously_allocated(V_stage));

            const size_t n_elem_K_ring  = (size_t) ggml_nelements(K);
            const size_t n_elem_K_stage = (size_t) ggml_nelements(K_stage);
            const size_t n_elem_V_ring  = (size_t) ggml_nelements(V);
            const size_t n_elem_V_stage = (size_t) ggml_nelements(V_stage);

            const size_t bytes_K = (n_elem_K_ring + n_elem_K_stage) * sizeof(half);
            const size_t bytes_V = (n_elem_V_ring + n_elem_V_stage) * sizeof(half);
            const size_t off_V   = GGML_PAD(bytes_K, 128);
            char * scratch_base  = (char *) ggml_cuda_fattn_get_f16_scratch(id, off_V + bytes_V, main_stream);

            half * K_f16 = (half *) scratch_base;
            if (K->type == GGML_TYPE_F16) {
                CUDA_CHECK(cudaMemcpyAsync(K_f16,                 K_data,        n_elem_K_ring  * sizeof(half), cudaMemcpyDeviceToDevice, main_stream));
                CUDA_CHECK(cudaMemcpyAsync(K_f16 + n_elem_K_ring, K_stage->data, n_elem_K_stage * sizeof(half), cudaMemcpyDeviceToDevice, main_stream));
            } else {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
                to_fp16(K_data,        K_f16,                 n_elem_K_ring,  main_stream);
                to_fp16(K_stage->data, K_f16 + n_elem_K_ring, n_elem_K_stage, main_stream);
                const size_t bs = ggml_blck_size(K->type);
                const size_t ts = ggml_type_size(K->type);
                nb11 = nb11 * bs * sizeof(half) / ts;
                nb12 = nb12 * bs * sizeof(half) / ts;
            }
            nb13   = total_ne1 * nb11;
            K_data = (char *) K_f16;

            half * V_f16 = (half *) (scratch_base + off_V);
            if (V->type == GGML_TYPE_F16) {
                CUDA_CHECK(cudaMemcpyAsync(V_f16,                 V_data,        n_elem_V_ring  * sizeof(half), cudaMemcpyDeviceToDevice, main_stream));
                CUDA_CHECK(cudaMemcpyAsync(V_f16 + n_elem_V_ring, V_stage->data, n_elem_V_stage * sizeof(half), cudaMemcpyDeviceToDevice, main_stream));
            } else {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                to_fp16(V_data,        V_f16,                 n_elem_V_ring,  main_stream);
                to_fp16(V_stage->data, V_f16 + n_elem_V_ring, n_elem_V_stage, main_stream);
                const size_t bs = ggml_blck_size(V->type);
                const size_t ts = ggml_type_size(V->type);
                nb21 = nb21 * bs * sizeof(half) / ts;
                nb22 = nb22 * bs * sizeof(half) / ts;
            }
            nb23   = total_ne1 * nb21;
            V_data = (char *) V_f16;
        } else {
            const size_t nelem_K = (size_t) K->ne[0] * cur_ne1 * K->ne[2] * K->ne[3];
            const size_t nelem_V = (size_t) V->ne[0] * cur_ne1 * V->ne[2] * V->ne[3];
            const size_t bytes_K = (need_f16_K && K->type != GGML_TYPE_F16) ? nelem_K * sizeof(half) : 0;
            const size_t bytes_V = (need_f16_V && V->type != GGML_TYPE_F16 && !V_is_K_view) ? nelem_V * sizeof(half) : 0;
            const size_t off_V   = GGML_PAD(bytes_K, 128);
            const size_t total   = off_V + bytes_V;
            char * scratch_base  = total > 0 ? (char *) ggml_cuda_fattn_get_f16_scratch(id, total, main_stream) : nullptr;

            if (bytes_K > 0) {
                const size_t bs = ggml_blck_size(K->type);
                const size_t ts = ggml_type_size(K->type);

                half * K_f16 = (half *) scratch_base;
                if (!use_chunked && ggml_is_contiguously_allocated(K)) {
                    to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
                    to_fp16(K_data, K_f16, nelem_K, main_stream);

                    nb11 = nb11*bs*sizeof(half)/ts;
                    nb12 = nb12*bs*sizeof(half)/ts;
                    nb13 = nb13*bs*sizeof(half)/ts;
                } else {
                    GGML_ASSERT(K->nb[0] == ts);
                    to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
                    const int64_t s01 = nb11 / ts;
                    const int64_t s02 = nb12 / ts;
                    const int64_t s03 = nb13 / ts;
                    to_fp16(K_data, K_f16, K->ne[0], cur_ne1, K->ne[2], K->ne[3], s01, s02, s03, main_stream);

                    nb11 = K->ne[0] * sizeof(half);
                    nb12 = cur_ne1 * nb11;
                    nb13 = K->ne[2] * nb12;
                }
                K_data = (char *) K_f16;
            }

            if (need_f16_V && V->type != GGML_TYPE_F16) {
                if (V_is_K_view) {
                    V_data = K_data;
                    nb21   = nb11;
                    nb22   = nb12;
                    nb23   = nb13;
                } else {
                    const size_t bs = ggml_blck_size(V->type);
                    const size_t ts = ggml_type_size(V->type);

                    half * V_f16 = (half *) (scratch_base + off_V);
                    if (!use_chunked && ggml_is_contiguously_allocated(V)) {
                        to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                        to_fp16(V_data, V_f16, nelem_V, main_stream);
                        V_data = (char *) V_f16;

                        nb21 = nb21*bs*sizeof(half)/ts;
                        nb22 = nb22*bs*sizeof(half)/ts;
                        nb23 = nb23*bs*sizeof(half)/ts;
                    } else {
                        GGML_ASSERT(V->nb[0] == ts);
                        to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                        const int64_t s01 = nb21 / ts;
                        const int64_t s02 = nb22 / ts;
                        const int64_t s03 = nb23 / ts;
                        to_fp16(V_data, V_f16, V->ne[0], cur_ne1, V->ne[2], V->ne[3], s01, s02, s03, main_stream);

                        nb21 = V->ne[0] * sizeof(half);
                        nb22 = cur_ne1 * nb21;
                        nb23 = V->ne[2] * nb22;
                    }
                    V_data = (char *) V_f16;
                }
            }
        }

        GGML_ASSERT(nb11 % sizeof(T_K_stride) == 0);
        GGML_ASSERT(nb12 % sizeof(T_K_stride) == 0);
        GGML_ASSERT(nb13 % sizeof(T_K_stride) == 0);

        GGML_ASSERT(nb21 % sizeof(T_V_stride) == 0);
        GGML_ASSERT(nb22 % sizeof(T_V_stride) == 0);
        GGML_ASSERT(nb23 % sizeof(T_V_stride) == 0);

        const half * mask_chunk = mask ? ((const half *) mask->data + k_off) : nullptr;

        // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
        const bool scan_mask = !has_bias && !use_sparse && mask && mask->ne[2] == 1 && mask->ne[1]/ncols1 >= ntiles_x &&
            cur_n_kv_cols % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1 || kv_rows);
        if (scan_mask) {
            const int64_t s31 = mask->nb[1] / sizeof(half2);
            const int64_t s33 = mask->nb[3] / sizeof(half2);

            const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
            const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

            const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
            const int iter_k = cur_n_kv_cols / FATTN_KQ_STRIDE;

            if (!KV_max.ptr) {
                KV_max.alloc(ne_KV_max);
            }
            ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, launch_params,
                (const half2 *) mask_chunk, KV_max.ptr, iter_k, s31, s33);
            CUDA_CHECK(cudaGetLastError());
        }

        // K/V are shared by all slices when read through kv_rows
        if (kv_rows) {
            nb13 = 0;
            nb23 = 0;
        }

        int parallel_blocks = max_blocks_per_sm;

        const int64_t n_kv = use_sparse ? n_kv_max : cur_n_kv_cols;
        const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

        dim3 blocks_num;
        bool chunk_needs_fixup = false;
        if (stream_k) {
            // Stream-K splits the work before the mask scan is applied, so skipped KV tiles make the blocks uneven.
            const bool prefer_whole_tiles = GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10 && async_kv_preload && scan_mask;

            auto should_use_stream_k = [prefer_whole_tiles](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
                const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
                const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

                if (prefer_whole_tiles && tiles_efficiency_percent >= 75) {
                    return false;
                }
                if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return true;
                }
                if (amd_wmma_available(cc) && DKQ == 64) {
                    return true; // TODO better configuration
                }
                return tiles_efficiency_percent < 75;
            };

            const int  max_blocks   = max_blocks_per_sm*nsm;
            const bool use_stream_k = should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);

            blocks_num.x = ntiles_dst;
            blocks_num.y = 1;
            blocks_num.z = 1;

            if (use_stream_k) {
                const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
                const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
                const int max_efficiency_loss_percent = 5;
                const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                    ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                    : 100;
                const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
                    ? nblocks_stream_k_rounded
                    : nblocks_stream_k_raw;

                blocks_num.x = nblocks_stream_k;
            }

            // In chunked mode, every tile must take the same merge path: either all whole tiles
            // (in-place merge in fattn_kernel) or all split tiles (blocks_num.x >= 2*ntiles_dst,
            // merged in fixup). Never mix whole and split tiles in the same chunk.
            if (use_chunked && (int) blocks_num.x != ntiles_dst && (int) blocks_num.x < 2 * ntiles_dst) {
                blocks_num.x = ntiles_dst;
            }

            if (ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
                chunk_needs_fixup = true;
                const size_t need_meta = (size_t(blocks_num.x) * ncols * (2 + DV/2));
                if (need_meta > dst_tmp_meta_cap) {
                    dst_tmp_meta.alloc(need_meta);
                    dst_tmp_meta_cap = need_meta;
                }
            }
        } else {
            parallel_blocks = std::min(parallel_blocks, ntiles_KV);

            const int blocks_per_wave = nsm * max_blocks_per_sm;
            int nwaves_best = 0;
            int efficiency_percent_best = 0;
            for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
                const int nblocks_total = ntiles_dst * parallel_blocks_test;
                const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
                const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

                if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                    break;
                }

                if (efficiency_percent > efficiency_percent_best) {
                    nwaves_best = nwaves;
                    efficiency_percent_best = efficiency_percent;
                    parallel_blocks = parallel_blocks_test;
                }
            }

            blocks_num.x = ntiles_x;
            blocks_num.y = parallel_blocks;
            blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

            if (parallel_blocks > 1) {
                dst_tmp.alloc(parallel_blocks*ggml_nelements(KQV));
                dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(KQV));
            }
        }

        if (use_chunked && chunk_needs_fixup && !chunk_dst.ptr) {
            chunk_dst.alloc(ggml_nelements(KQV));
        }

        float * kernel_dst = (!stream_k && parallel_blocks > 1) ? dst_tmp.ptr :
                             (use_chunked && chunk_needs_fixup) ? chunk_dst.ptr :
                             (float *) KQV->data;
        float2 * kernel_chunk_meta = (use_chunked && !chunk_needs_fixup) ? chunk_meta.ptr : nullptr;
        const int32_t kernel_chunk_flags = (use_chunked && !chunk_needs_fixup) ? chunk_flags : 0;

        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
        ggml_cuda_kernel_launch(fattn_kernel, launch_params,
            (const float2 *) Q->data,
            (const char *) K_data,
            (const char *) V_data,
            mask_chunk,
            (sinks && is_first_chunk) ? ((const float *) sinks->data) : nullptr,
            KV_max.ptr,
            kv_rows ? (const int *) kv_rows->data : nullptr,
            kernel_dst, dst_tmp_meta.ptr,
            scale, max_bias, m0, m1, n_head_log2, logit_softcap,
            Q->ne[0], ne01, Q->ne[2], Q->ne[3],
            int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
            K->ne[0], n_kv, K->ne[2], K->ne[3],
            int32_t(nb11 / sizeof(T_K_stride)), int32_t(nb12 / sizeof(T_K_stride)), int64_t(nb13 / sizeof(T_K_stride)),
            int32_t(nb21 / sizeof(T_V_stride)), int32_t(nb22 / sizeof(T_V_stride)), int64_t(nb23 / sizeof(T_V_stride)),
            mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
            mask ? int32_t(mask->nb[1] / sizeof(half)) : 0,
            mask ? int64_t(mask->nb[2] / sizeof(half)) : 0,
            mask ? int64_t(mask->nb[3] / sizeof(half)) : 0,
            fattn_indexed_bias{has_bias ? (const float   *) bias_table->data : nullptr,
                               has_bias ? (const int32_t *) bias_indices->data : nullptr,
                               has_bias ? bias_table->ne[0] : 0,
                               has_bias ? bias_indices->ne[0] : 0,
                               has_bias ? bias_table->ne[0]*bias_table->ne[1] : 0,
                               has_causal_pos ? (const int32_t *) KQV->src[6]->data : nullptr,
                               has_causal_pos ? ((const int32_t *) KQV->src[8]->data + k_off) : nullptr,
                               kernel_chunk_meta,
                               kernel_chunk_flags,
                               inline_k_eq_v_rope ? ((const int32_t *) KQV->src[8]->data + k_off) : nullptr,
                               inline_k_eq_v_rope ? (const float *) KQV->src[9]->data : nullptr,
                               inline_k_eq_v_rope ? (int64_t) (KQV->src[8]->nb[1] / sizeof(int32_t)) : 0,
                               inline_k_eq_v_rope ? ggml_get_op_params_f32(KQV, 8) : 0.0f,
                               inline_k_eq_v_rope ? ggml_get_op_params_f32(KQV, 9) : 0.0f,
                               inline_k_eq_v_rope ? ggml_get_op_params_i32(KQV, 7) : 0,
                               inline_k_eq_v_rope ? (int32_t) K->type : (int32_t) GGML_TYPE_F16}
        );
        CUDA_CHECK(cudaGetLastError());

        if (stream_k) {
            float * acc_dst  = use_chunked ? (float *) KQV->data : nullptr;
            float2 * acc_meta = use_chunked ? chunk_meta.ptr : nullptr;
            if ((int)blocks_num.x % ntiles_dst == 0 && (int)blocks_num.x > ntiles_dst) {
                // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
                const int nblocks_sk  = (int)blocks_num.x;
                const int bpt         = nblocks_sk / ntiles_dst;

                const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
                const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
                const uint3 fd2 = init_fastdiv_values(ntiles_x);

                const dim3 block_dim_combine(DV, 1, 1);
                const dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};

                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
                ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>, launch_params,
                    kernel_dst, dst_tmp_meta.ptr,
                     Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                     gqa_ratio, bpt, fd0, fd1, fd2,
                     acc_dst, acc_meta, chunk_flags);
            } else if (ntiles_dst % blocks_num.x != 0) {
                // General fixup for the cases where nblocks_stream_k < ntiles_dst.
                const int total_work = ntiles_KV * ntiles_dst;

                const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
                const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
                const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
                const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

                const dim3 block_dim_combine(DV, 1, 1);
                const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
                ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>, launch_params,
                    kernel_dst, dst_tmp_meta.ptr,
                     Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                     fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k,
                     acc_dst, acc_meta, chunk_flags);
            }
        } else if (parallel_blocks > 1) {
            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
            const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
            ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, launch_params,
                dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}
