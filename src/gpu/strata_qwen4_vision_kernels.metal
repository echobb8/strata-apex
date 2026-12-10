#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// Inlined by src/model/strata_qwen4_vision.mm at runtime from include/strata_qwen4_vision.h:
// @@STRATA_QWEN4_VISION_HEADER@@
#ifndef STRATA_QWEN4_VISION_H
#include "../../include/strata_qwen4_vision.h"
#endif

using namespace metal;
#if defined(__HAVE_TENSOR__)
using namespace mpp::tensor_ops;
#endif

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
template <typename T>
using sq4v_strip_as = metal::remove_addrspace_t<T>;
#else
template <typename T>
using sq4v_strip_as = T;
#endif

// ============================================================================
// 1. Numerically Exact Helpers (gelu_pytorch_tanh, exact erf GELU, FP16 clamp)
// ============================================================================

inline half sq4v_clamp_f16(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

// PyTorch F.gelu(x, approximate="tanh"): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// Clamp |x| >= 8.0f where tanh(inner) saturates to +-1.0f (< 0.5 FP32 ULP) to prevent x^3 overflow.
inline float sq4v_gelu_tanh(float x) {
    if (x >= 8.0f) return x;
    if (x <= -8.0f) return 0.0f;
    const float inner = 0.7978845608028654f * fma(0.044715f, x * x * x, x);
    return 0.5f * x * (1.0f + tanh(inner));
}

// Abramowitz & Stegun 7.1.26: |err| < 1.5e-7 across all x in (-inf, +inf)
inline float sq4v_erf_f32(float x) {
    const float ax = fabs(x);
    const float t  = 1.0f / (1.0f + 0.3275911f * ax);
    const float p  = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                      - 0.284496736f) * t + 0.254829592f) * t;
    const float e  = 1.0f - p * exp(-ax * ax);
    return (x >= 0.0f) ? e : -e;
}

// Exact nn.GELU() (approximate="none"): used in PatchMerger
inline float sq4v_gelu_erf(float x) {
    return 0.5f * x * (1.0f + sq4v_erf_f32(x * 0.7071067811865475244f));
}

inline float sq4v_apply_act(float v, uint act_mode) {
    if (act_mode == STRATA_QWEN4_VISION_ACT_GELU_TANH) return sq4v_gelu_tanh(v);
    if (act_mode == STRATA_QWEN4_VISION_ACT_GELU_ERF)  return sq4v_gelu_erf(v);
    return v;
}

// ============================================================================
// 2. Metal 4.1 NAX FP16 GEMM (`Y = X @ W^T [+ bias] [-> gelu_tanh | gelu_erf]`)
//    Handles non-64/128-aligned N=4304 and K=4304 cleanly via bounds-checked slicing.
//    Zero TG staging, zero register spills (maxTG == 1024).
// ============================================================================

#if defined(__HAVE_TENSOR__)
template <int BM, int BN, int SG>
inline void sq4v_f16_gemm_nax_impl(
    device const half*       w_f16,
    device const half*       x_f16,
    device const float*      bias_f32,
    device half*             y_f16,
    device float*            y_f32,
    constant Sq4vGemmParams& p,
    uint2                    tgid
) {
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (m0 >= p.M_padded || n0 >= p.N) return;

    tensor<device half, dextents<int, 2>, tensor_inline> tX(
        const_cast<device half*>(x_f16), dextents<int, 2>(int(p.K), int(p.M_padded)));
    tensor<device half, dextents<int, 2>, tensor_inline> tW(
        const_cast<device half*>(w_f16), dextents<int, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;

    auto sX = tX.template slice<dynamic_extent, BM>(0, int(m0));
    auto sW = tW.template slice<dynamic_extent, dynamic_extent>(0, int(n0));

    auto cT = op.template get_destination_cooperative_tensor<
        sq4v_strip_as<decltype(sX)>, sq4v_strip_as<decltype(sW)>, float>();
    op.run(sX, sW, cT);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx      = cT.get_multidimensional_index(i);
            const uint mg = m0 + uint(idx[1]);
            const uint ng = n0 + uint(idx[0]);
            if (mg < p.M_padded && ng < p.N) {
                const ulong out_idx = ulong(mg) * ulong(p.N) + ulong(ng);
                if (mg < p.M_valid) {
                    float val = cT[i];
                    if (p.has_bias != 0u) val += bias_f32[ng];
                    if (p.act_mode != STRATA_QWEN4_VISION_ACT_NONE) {
                        val = sq4v_apply_act(val, p.act_mode);
                    }
                    if (p.out_f16 != 0u) y_f16[out_idx] = sq4v_clamp_f16(val);
                    else                 y_f32[out_idx] = val;
                } else {
                    if (p.out_f16 != 0u) y_f16[out_idx] = 0.0h;
                    else                 y_f32[out_idx] = 0.0f;
                }
            }
        }
    }
}
#endif

kernel void sq4v_f16_gemm_nax_64x128_sg4(
    device const half*       w_f16    [[buffer(0)]],
    device const half*       x_f16    [[buffer(1)]],
    device const float*      bias_f32 [[buffer(2)]],
    device half*             y_f16    [[buffer(3)]],
    device float*            y_f32    [[buffer(4)]],
    constant Sq4vGemmParams& p        [[buffer(5)]],
    uint2                    tgid     [[threadgroup_position_in_grid]]
) {
#if defined(__HAVE_TENSOR__)
    sq4v_f16_gemm_nax_impl<64, 128, 4>(w_f16, x_f16, bias_f32, y_f16, y_f32, p, tgid);
#else
    (void)w_f16; (void)x_f16; (void)bias_f32; (void)y_f16; (void)y_f32; (void)p; (void)tgid;
#endif
}

kernel void sq4v_f16_gemm_nax_32x64_sg2(
    device const half*       w_f16    [[buffer(0)]],
    device const half*       x_f16    [[buffer(1)]],
    device const float*      bias_f32 [[buffer(2)]],
    device half*             y_f16    [[buffer(3)]],
    device float*            y_f32    [[buffer(4)]],
    constant Sq4vGemmParams& p        [[buffer(5)]],
    uint2                    tgid     [[threadgroup_position_in_grid]]
) {
#if defined(__HAVE_TENSOR__)
    sq4v_f16_gemm_nax_impl<32, 64, 2>(w_f16, x_f16, bias_f32, y_f16, y_f32, p, tgid);
#else
    (void)w_f16; (void)x_f16; (void)bias_f32; (void)y_f16; (void)y_f32; (void)p; (void)tgid;
#endif
}

// Fallback GEMM for non-NAX hardware (or unaligned tails if needed)
kernel void sq4v_f16_gemm_fallback(
    device const half*       w_f16    [[buffer(0)]],
    device const half*       x_f16    [[buffer(1)]],
    device const float*      bias_f32 [[buffer(2)]],
    device half*             y_f16    [[buffer(3)]],
    device float*            y_f32    [[buffer(4)]],
    constant Sq4vGemmParams& p        [[buffer(5)]],
    uint2                    gid      [[thread_position_in_grid]]
) {
    const uint ng = gid.x;
    const uint mg = gid.y;
    if (mg >= p.M_padded || ng >= p.N) return;
    const ulong out_idx = ulong(mg) * ulong(p.N) + ulong(ng);
    if (mg >= p.M_valid) {
        if (p.out_f16 != 0u) y_f16[out_idx] = 0.0h;
        else                 y_f32[out_idx] = 0.0f;
        return;
    }
    device const half* xrow = x_f16 + ulong(mg) * ulong(p.K);
    device const half* wrow = w_f16 + ulong(ng) * ulong(p.K);
    float acc = 0.0f;
    uint k = 0u;
    for (; k + 4u <= p.K; k += 4u) {
        acc += float(xrow[k + 0u]) * float(wrow[k + 0u])
             + float(xrow[k + 1u]) * float(wrow[k + 1u])
             + float(xrow[k + 2u]) * float(wrow[k + 2u])
             + float(xrow[k + 3u]) * float(wrow[k + 3u]);
    }
    for (; k < p.K; ++k) {
        acc += float(xrow[k]) * float(wrow[k]);
    }
    if (p.has_bias != 0u) acc += bias_f32[ng];
    if (p.act_mode != STRATA_QWEN4_VISION_ACT_NONE) {
        acc = sq4v_apply_act(acc, p.act_mode);
    }
    if (p.out_f16 != 0u) y_f16[out_idx] = sq4v_clamp_f16(acc);
    else                 y_f32[out_idx] = acc;
}

// ============================================================================
// 3. Learned 48x48 Bilinear `pos_embed` Add (`align_corners=True`, FP32)
//    + Optional Block 0 `norm1` (`F32 -> F16`)
//    1 threadgroup (256 threads = 8 simdgroups) per patch row `s in [0 .. S_padded-1]`.
//    Supports D <= 1280 (Qwen4 D = 1152 -> 5 elements/thread, 0 register spills).
// ============================================================================

kernel void sq4v_add_pos_embed_ln(
    device const float*          patch_emb_f32 [[buffer(0)]], // [S_padded, D]
    device const float*          pos_embed_f32 [[buffer(1)]], // [48*48, D]
    device const float*          ln_w          [[buffer(2)]], // [D] (used if do_ln)
    device const float*          ln_b          [[buffer(3)]], // [D] (used if do_ln)
    device float*                x_f32         [[buffer(4)]], // [S_padded, D] (FP32 residual)
    device half*                 x_ln_f16      [[buffer(5)]], // [S_padded, D] (used if do_ln)
    constant Sq4vPosEmbedLnParams& p           [[buffer(6)]],
    uint                         tgid          [[threadgroup_position_in_grid]],
    uint                         tid           [[thread_index_in_threadgroup]],
    uint                         sgid          [[simdgroup_index_in_threadgroup]],
    uint                         lane          [[thread_index_in_simdgroup]]
) {
    const uint s = tgid;
    if (s >= p.S_padded) return;

    device float* x_row = x_f32 + ulong(s) * ulong(p.D);
    if (s >= p.S) {
        for (uint c = tid; c < p.D; c += 256u) {
            x_row[c] = 0.0f;
            if (p.do_ln != 0u) {
                x_ln_f16[ulong(s) * ulong(p.D) + ulong(c)] = 0.0h;
            }
        }
        return;
    }

    // Decode 2x2 merge-block index `s` -> raster patch coordinates (row, col)
    const uint blocks_w  = p.grid_w >> 1u;
    const uint in_col    = s & 1u;
    const uint in_row    = (s >> 1u) & 1u;
    const uint blk       = s >> 2u;
    const uint block_row = blk / blocks_w;
    const uint block_col = blk - block_row * blocks_w;
    const uint row       = block_row * 2u + in_row;
    const uint col       = block_col * 2u + in_col;

    // Bilinear align_corners=True on side x side (48 x 48) grid, border-clamped
    const uint  side    = p.pos_grid_size;
    const float max_idx = float(side - 1u);
    const float h_denom = float((p.grid_h > 1u) ? (p.grid_h - 1u) : 1u);
    const float w_denom = float((p.grid_w > 1u) ? (p.grid_w - 1u) : 1u);
    const float src_h   = float(row) * max_idx / h_denom;
    const float src_w   = float(col) * max_idx / w_denom;

    const float fh = floor(src_h);
    const float fw = floor(src_w);
    const int   h0 = clamp(int(fh), 0, int(side) - 1);
    const int   h1 = clamp(int(fh) + 1, 0, int(side) - 1);
    const int   w0 = clamp(int(fw), 0, int(side) - 1);
    const int   w1 = clamp(int(fw) + 1, 0, int(side) - 1);

    const float dh  = src_h - fh;
    const float dw  = src_w - fw;
    const float wh0 = 1.0f - dh;
    const float wh1 = dh;
    const float ww0 = 1.0f - dw;
    const float ww1 = dw;

    const ulong base0 = ulong(uint(h0) * side + uint(w0)) * ulong(p.D);
    const ulong base1 = ulong(uint(h0) * side + uint(w1)) * ulong(p.D);
    const ulong base2 = ulong(uint(h1) * side + uint(w0)) * ulong(p.D);
    const ulong base3 = ulong(uint(h1) * side + uint(w1)) * ulong(p.D);
    const float wt0   = wh0 * ww0;
    const float wt1   = wh0 * ww1;
    const float wt2   = wh1 * ww0;
    const float wt3   = wh1 * ww1;

    device const float* pe_in = patch_emb_f32 + ulong(s) * ulong(p.D);

    float local_vals[5];
    float sum_v = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        float v = 0.0f;
        if (c < p.D) {
            const float pe = wt0 * pos_embed_f32[base0 + c]
                           + wt1 * pos_embed_f32[base1 + c]
                           + wt2 * pos_embed_f32[base2 + c]
                           + wt3 * pos_embed_f32[base3 + c];
            v = pe_in[c] + pe;
            x_row[c] = v;
            sum_v += v;
        }
        local_vals[k] = v;
    }

    if (p.do_ln == 0u) return;

    threadgroup float tg_red[8];
    threadgroup float tg_mean;
    threadgroup float tg_inv_std;
    const float sg_sum = simd_sum(sum_v);
    if (lane == 0u) tg_red[sgid] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float x = (lane < 8u) ? tg_red[lane] : 0.0f;
        const float total = simd_sum(x);
        if (lane == 0u) tg_mean = total / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_mean;

    float sum_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        if (c < p.D) {
            const float d = local_vals[k] - mean;
            sum_sq = fma(d, d, sum_sq);
        }
    }
    const float sg_sq = simd_sum(sum_sq);
    if (lane == 0u) tg_red[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float x = (lane < 8u) ? tg_red[lane] : 0.0f;
        const float total_sq = simd_sum(x);
        if (lane == 0u) tg_inv_std = rsqrt(total_sq / float(p.D) + p.ln_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_inv_std;

    device half* ln_row = x_ln_f16 + ulong(s) * ulong(p.D);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        if (c < p.D) {
            const float normed = (local_vals[k] - mean) * inv_std * ln_w[c] + ln_b[c];
            ln_row[c] = sq4v_clamp_f16(normed);
        }
    }
}

// ============================================================================
// 4. Standalone FP32 LayerNorm -> F16 (`eps = 1e-6`, 256 threads/row)
//    Used for `merger.norm` (pre-2x2-concat LN over D=1152 directly into
//    `b_merged_f16 [N_vis_padded, 4608]` with rows >= S zero-filled!).
// ============================================================================

kernel void sq4v_layernorm_f32_to_f16(
    device const float*           x_f32   [[buffer(0)]],
    device const float*           ln_w    [[buffer(1)]],
    device const float*           ln_b    [[buffer(2)]],
    device half*                  out_f16 [[buffer(3)]],
    constant Sq4vLayerNormParams& p       [[buffer(4)]],
    uint                          tgid    [[threadgroup_position_in_grid]],
    uint                          tid     [[thread_index_in_threadgroup]],
    uint                          sgid    [[simdgroup_index_in_threadgroup]],
    uint                          lane    [[thread_index_in_simdgroup]]
) {
    const uint s = tgid;
    if (s >= p.S_padded) return;

    device half* out_row = out_f16 + ulong(s) * ulong(p.D);
    if (s >= p.S) {
        for (uint c = tid; c < p.D; c += 256u) {
            out_row[c] = 0.0h;
        }
        return;
    }

    device const float* in_row = x_f32 + ulong(s) * ulong(p.D);
    float local_vals[5];
    float sum_v = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        const float v = (c < p.D) ? in_row[c] : 0.0f;
        local_vals[k] = v;
        sum_v += v;
    }

    threadgroup float tg_red[8];
    threadgroup float tg_mean;
    threadgroup float tg_inv_std;
    const float sg_sum = simd_sum(sum_v);
    if (lane == 0u) tg_red[sgid] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float x = (lane < 8u) ? tg_red[lane] : 0.0f;
        const float total = simd_sum(x);
        if (lane == 0u) tg_mean = total / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_mean;

    float sum_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        if (c < p.D) {
            const float d = local_vals[k] - mean;
            sum_sq = fma(d, d, sum_sq);
        }
    }
    const float sg_sq = simd_sum(sum_sq);
    if (lane == 0u) tg_red[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float x = (lane < 8u) ? tg_red[lane] : 0.0f;
        const float total_sq = simd_sum(x);
        if (lane == 0u) tg_inv_std = rsqrt(total_sq / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_inv_std;

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        if (c < p.D) {
            const float normed = (local_vals[k] - mean) * inv_std * ln_w[c] + ln_b[c];
            out_row[c] = sq4v_clamp_f16(normed);
        }
    }
}

// ============================================================================
// 5. QKV Split (`[S, 3, 16, 72]`) + 2D Axial Vision NeoX Half-Split RoPE (FP32)
//    - 0-indexed (h_pos, w_pos) in 2x2 merge-block order (NO CLS token)
//    - Pair j in [0..35] rotates dims (j, j + 36):
//        * j in [0..17]:  H-axis -> h_pos * theta^(-2*j / 36)
//        * j in [18..35]: W-axis -> w_pos * theta^(-2*(j-18) / 36)
//    - Pre-scales Q by 1/sqrt(72); zero-pads dims [72 .. head_dim_padded-1].
// ============================================================================

kernel void sq4v_qkv_split_rope_f16(
    device const float*       qkv_f32 [[buffer(0)]], // [S_padded, 3 * D]
    device half*              q_f16   [[buffer(1)]], // [num_heads, S_padded, head_dim_padded]
    device half*              k_f16   [[buffer(2)]], // [num_heads, S_padded, head_dim_padded]
    device half*              v_f16   [[buffer(3)]], // [num_heads, S_padded, head_dim_padded]
    constant Sq4vQkvRopeParams& p     [[buffer(4)]],
    uint2                     gid     [[thread_position_in_grid]]
) {
    // gid.x in [0 .. num_heads * (head_dim_padded/2) - 1], gid.y = s in [0 .. S_padded - 1]
    const uint half_hd     = p.head_dim >> 1u;        // 36
    const uint half_hd_pad = p.head_dim_padded >> 1u; // e.g. 40 (for 80) or 36 (for 72)
    const uint total_pairs = p.num_heads * half_hd_pad;
    if (gid.x >= total_pairs || gid.y >= p.S_padded) return;

    const uint s = gid.y;
    const uint h = gid.x / half_hd_pad;
    const uint j = gid.x - h * half_hd_pad;

    const ulong dst = (ulong(h) * ulong(p.S_padded) + ulong(s)) * ulong(p.head_dim_padded);

    // Zero-fill padded head dimensions [head_dim .. head_dim_padded - 1]
    if (j >= half_hd) {
        const uint p0 = p.head_dim + (j - half_hd) * 2u;
        const uint p1 = p0 + 1u;
        if (p0 < p.head_dim_padded) {
            q_f16[dst + p0] = 0.0h;
            k_f16[dst + p0] = 0.0h;
            v_f16[dst + p0] = 0.0h;
        }
        if (p1 < p.head_dim_padded) {
            q_f16[dst + p1] = 0.0h;
            k_f16[dst + p1] = 0.0h;
            v_f16[dst + p1] = 0.0h;
        }
        return;
    }

    const uint d0 = j;
    const uint d1 = j + half_hd; // NeoX half-split: (j, j + 36)

    if (s >= p.S) {
        q_f16[dst + d0] = 0.0h;
        q_f16[dst + d1] = 0.0h;
        k_f16[dst + d0] = 0.0h;
        k_f16[dst + d1] = 0.0h;
        v_f16[dst + d0] = 0.0h;
        v_f16[dst + d1] = 0.0h;
        return;
    }

    const uint in_col  = s & 1u;
    const uint in_row  = (s >> 1u) & 1u;
    const uint blk     = s >> 2u;
    const uint blk_row = blk / p.merged_w;
    const uint blk_col = blk - blk_row * p.merged_w;
    const uint h_pos   = blk_row * 2u + in_row;
    const uint w_pos   = blk_col * 2u + in_col;

    const uint spatial_half = half_hd >> 1u; // 18
    const uint freq_idx     = (j < spatial_half) ? j : (j - spatial_half);
    const float coord       = (j < spatial_half) ? float(h_pos) : float(w_pos);
    const float inv_freq    = pow(p.rope_theta, -float(2u * freq_idx) / float(half_hd));
    const float angle       = coord * inv_freq;
    const float cs          = cos(angle);
    const float sn          = sin(angle);
    const float q_scale     = rsqrt(float(p.head_dim));

    // Layout [S, 3, 16, 72]: Q = [0..D-1], K = [D..2D-1], V = [2D..3D-1]
    const ulong row_base = ulong(s) * ulong(3u * p.D);
    const ulong q_off    = row_base + ulong(h * p.head_dim);
    const ulong k_off    = row_base + ulong(p.D + h * p.head_dim);
    const ulong v_off    = row_base + ulong(2u * p.D + h * p.head_dim);

    const float q0 = qkv_f32[q_off + d0];
    const float q1 = qkv_f32[q_off + d1];
    const float k0 = qkv_f32[k_off + d0];
    const float k1 = qkv_f32[k_off + d1];
    const float v0 = qkv_f32[v_off + d0];
    const float v1 = qkv_f32[v_off + d1];

    q_f16[dst + d0] = sq4v_clamp_f16((q0 * cs - q1 * sn) * q_scale);
    q_f16[dst + d1] = sq4v_clamp_f16((q1 * cs + q0 * sn) * q_scale);
    k_f16[dst + d0] = sq4v_clamp_f16(k0 * cs - k1 * sn);
    k_f16[dst + d1] = sq4v_clamp_f16(k1 * cs + k0 * sn);
    v_f16[dst + d0] = sq4v_clamp_f16(v0);
    v_f16[dst + d1] = sq4v_clamp_f16(v1);
}

// ============================================================================
// 6a. Metal 4.1 NAX Tensor-Core Bidirectional FlashAttention (`HEAD_DIM = 72`, `HD_PAD = 80`)
//     4 independent simdgroups (128 threads) per TG -> 64 query rows x 1 head, BK = 32.
//     Loads sQ directly from L1 cache (no persistent qCT registers) -> 0 register spills!
// ============================================================================

kernel void sq4v_flash_attn_hd72_nax(
    device const half*       q_f16   [[buffer(0)]], // [H, S_padded, 80] (pre-scaled by 1/sqrt(72), dims 72..79 = 0)
    device const half*       k_f16   [[buffer(1)]], // [H, S_padded, 80]
    device const half*       v_f16   [[buffer(2)]], // [H, S_padded, 80]
    device half*             out_f16 [[buffer(3)]], // [S_padded, H * 72]
    constant Sq4vAttnParams& p       [[buffer(4)]],
    uint2                    tgid    [[threadgroup_position_in_grid]],
    uint                     sgid    [[simdgroup_index_in_threadgroup]],
    uint                     lane    [[thread_index_in_simdgroup]]
) {
#if defined(__HAVE_TENSOR__)
    constexpr int HD_PAD = 80;
    const uint head = tgid.y;
    const uint m0   = tgid.x * 64u + sgid * 16u;
    if (head >= p.num_heads || m0 >= p.S_padded) return;

    if (m0 >= p.S) {
        const uint rows = min(16u, p.S_padded - m0);
        for (uint r = 0u; r < rows; ++r) {
            const ulong dst = ulong(m0 + r) * ulong(p.num_heads * p.head_dim) + ulong(head * p.head_dim);
            for (uint c = lane; c < p.head_dim; c += 32u) {
                out_f16[dst + c] = 0.0h;
            }
        }
        return;
    }

    threadgroup float S_tg[4][16][32];
    threadgroup half  P_tg[4][16][32];
    threadgroup float M_tg[4][16];
    threadgroup float L_tg[4][16];
    threadgroup float A_tg[4][16];

    if (lane < 16u) {
        M_tg[sgid][lane] = -INFINITY;
        L_tg[sgid][lane] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const ulong head_base = ulong(head) * ulong(p.S_padded) * ulong(HD_PAD);
    device half* qh = const_cast<device half*>(q_f16) + head_base;
    device half* kh = const_cast<device half*>(k_f16) + head_base;
    device half* vh = const_cast<device half*>(v_f16) + head_base;

    tensor<device half, dextents<int, 2>, tensor_inline> tQ(qh, dextents<int, 2>(HD_PAD, int(p.S_padded)));
    tensor<device half, dextents<int, 2>, tensor_inline> tK(kh, dextents<int, 2>(HD_PAD, int(p.S_padded)));
    tensor<device half, dextents<int, 2>, tensor_inline> tV(vh, dextents<int, 2>(HD_PAD, int(p.S_padded)));
    tensor<threadgroup float, extents<int, 32, 16>, tensor_inline> tS(&S_tg[sgid][0][0], extents<int, 32, 16>());
    tensor<threadgroup half,  extents<int, 32, 16>, tensor_inline> tP(&P_tg[sgid][0][0], extents<int, 32, 16>());

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, HD_PAD, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(
        16, HD_PAD, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto sQ = tQ.slice<HD_PAD, 16>(0, int(m0));
    auto sV_init = tV.slice<HD_PAD, 32>(0, 0);
    auto oCT = op_pv.get_destination_cooperative_tensor<
        sq4v_strip_as<decltype(tP)>, sq4v_strip_as<decltype(sV_init)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oCT.get_capacity(); ++i) {
        if (oCT.is_valid_element(i)) oCT[i] = 0.0f;
    }

    for (uint kb = 0u; kb < p.S; kb += 32u) {
        auto sK  = tK.slice<HD_PAD, 32>(0, int(kb));
        auto sCT = op_qk.get_destination_cooperative_tensor<
            sq4v_strip_as<decltype(sQ)>, sq4v_strip_as<decltype(sK)>, float>();
        op_qk.run(sQ, sK, sCT);
        sCT.store(tS);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const bool valid_k = (kb + lane) < p.S;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) {
            const float sc   = valid_k ? S_tg[sgid][r][lane] : -INFINITY;
            const float rmax = simd_max(sc);
            const float mp   = M_tg[sgid][r];
            const float mn   = max(mp, rmax);
            const float al   = (mp == -INFINITY) ? 0.0f : exp(mp - mn);
            const float pv   = valid_k ? exp(sc - mn) : 0.0f;
            const float ps   = simd_sum(pv);
            P_tg[sgid][r][lane] = half(pv);
            if (lane == 0u) {
                M_tg[sgid][r] = mn;
                L_tg[sgid][r] = fma(L_tg[sgid][r], al, ps);
                A_tg[sgid][r] = al;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (ushort i = 0; i < oCT.get_capacity(); ++i) {
            if (oCT.is_valid_element(i)) {
                auto idx = oCT.get_multidimensional_index(i);
                oCT[i] *= A_tg[sgid][uint(idx[1])];
            }
        }
        auto sV = tV.slice<HD_PAD, 32>(0, int(kb));
        op_pv.run(tP, sV, oCT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oCT.get_capacity(); ++i) {
        if (oCT.is_valid_element(i)) {
            auto idx      = oCT.get_multidimensional_index(i);
            const uint r  = uint(idx[1]);
            const uint c  = uint(idx[0]);
            const uint mg = m0 + r;
            if (c < p.head_dim && mg < p.S_padded) {
                const ulong dst = ulong(mg) * ulong(p.num_heads * p.head_dim)
                                + ulong(head * p.head_dim) + ulong(c);
                if (mg < p.S) {
                    const float inv_l = (L_tg[sgid][r] > 0.0f) ? (1.0f / L_tg[sgid][r]) : 0.0f;
                    out_f16[dst] = sq4v_clamp_f16(oCT[i] * inv_l);
                } else {
                    out_f16[dst] = 0.0h;
                }
            }
        }
    }
#else
    (void)q_f16; (void)k_f16; (void)v_f16; (void)out_f16; (void)p; (void)tgid; (void)sgid; (void)lane;
#endif
}

// ============================================================================
// 6b. Fallback Bidirectional Tiled FlashAttention (`HEAD_DIM = 72`, non-NAX)
//     4 simdgroups (128 threads) per TG -> 4 query rows x 1 head, BK = 32.
//     Each lane holds dims (lane, lane+32, and lane+64 for lane < 8).
// ============================================================================

kernel void sq4v_flash_attn_hd72(
    device const half*       q_f16   [[buffer(0)]], // [H, S_padded, head_dim_padded]
    device const half*       k_f16   [[buffer(1)]], // [H, S_padded, head_dim_padded]
    device const half*       v_f16   [[buffer(2)]], // [H, S_padded, head_dim_padded]
    device half*             out_f16 [[buffer(3)]], // [S_padded, H * 72]
    constant Sq4vAttnParams& p       [[buffer(4)]],
    uint2                    tgid    [[threadgroup_position_in_grid]],
    uint                     tid     [[thread_index_in_threadgroup]],
    uint                     sgid    [[simdgroup_index_in_threadgroup]],
    uint                     lane    [[thread_index_in_simdgroup]]
) {
    const uint head  = tgid.y;
    const uint q_idx = tgid.x * 4u + sgid;
    if (head >= p.num_heads) return;

    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const bool has_d2 = (d2 < p.head_dim); // lane < 8 for head_dim == 72

    const ulong hd_stride = ulong(p.head_dim_padded);
    const ulong head_base = ulong(head) * ulong(p.S_padded) * hd_stride;
    const bool  valid_q   = (q_idx < p.S);

    float q0 = 0.0f;
    float q1 = 0.0f;
    float q2 = 0.0f;
    if (valid_q) {
        const ulong q_off = head_base + ulong(q_idx) * hd_stride;
        q0 = float(q_f16[q_off + d0]);
        q1 = float(q_f16[q_off + d1]);
        if (has_d2) q2 = float(q_f16[q_off + d2]);
    }

    float o0  = 0.0f;
    float o1  = 0.0f;
    float o2  = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    threadgroup half K_tile[32][72];
    threadgroup half V_tile[32][72];

    for (uint kv0 = 0u; kv0 < p.S; kv0 += 32u) {
        const uint tile_len = min(32u, p.S - kv0);

        const uint load_row = tid >> 2u;        // 0..31
        const uint load_col = (tid & 3u) * 18u; // 0, 18, 36, 54 (4 * 18 = 72)
        if (load_row < tile_len) {
            const ulong kv_off = head_base + ulong(kv0 + load_row) * hd_stride + ulong(load_col);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 18u; ++i) {
                K_tile[load_row][load_col + i] = k_f16[kv_off + i];
                V_tile[load_row][load_col + i] = v_f16[kv_off + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            float s_lane = -INFINITY;
            for (uint k = 0u; k < tile_len; ++k) {
                float prod = q0 * float(K_tile[k][d0]) + q1 * float(K_tile[k][d1]);
                if (has_d2) prod = fma(q2, float(K_tile[k][d2]), prod);
                const float sc = simd_sum(prod);
                if (lane == k) s_lane = sc;
            }

            const float m_tile = simd_max(s_lane);
            const float m_new  = max(m_i, m_tile);
            const float alpha  = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            const float w_lane = (lane < tile_len) ? exp(s_lane - m_new) : 0.0f;
            const float l_tile = simd_sum(w_lane);

            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            l_i = fma(l_i, alpha, l_tile);
            m_i = m_new;

            for (uint k = 0u; k < tile_len; ++k) {
                const float wk = simd_broadcast(w_lane, ushort(k));
                o0 = fma(wk, float(V_tile[k][d0]), o0);
                o1 = fma(wk, float(V_tile[k][d1]), o1);
                if (has_d2) o2 = fma(wk, float(V_tile[k][d2]), o2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_idx < p.S_padded) {
        const ulong dst = ulong(q_idx) * ulong(p.num_heads * p.head_dim) + ulong(head * p.head_dim);
        if (valid_q) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            out_f16[dst + d0] = sq4v_clamp_f16(o0 * inv_l);
            out_f16[dst + d1] = sq4v_clamp_f16(o1 * inv_l);
            if (has_d2) out_f16[dst + d2] = sq4v_clamp_f16(o2 * inv_l);
        } else {
            out_f16[dst + d0] = 0.0h;
            out_f16[dst + d1] = 0.0h;
            if (has_d2) out_f16[dst + d2] = 0.0h;
        }
    }
}

// ============================================================================
// 7. Fused FP32 Residual Add + Optional Next LayerNorm (`F32 -> F16`)
//    `x_f32[s, c] += y_f32[s, c]` (strictly FP32 to prevent blocks.26 +9536 overflow);
//    if `do_ln`: emit FP32-reduced `LN(x_f32, eps=1e-6)` to `out_f16`.
// ============================================================================

kernel void sq4v_res_add_ln(
    device float*           x_f32    [[buffer(0)]], // [S_padded, D] (in/out FP32 residual)
    device const float*     y_f32    [[buffer(1)]], // [S_padded, D]
    device const float*     next_lnw [[buffer(2)]], // [D] (used if do_ln)
    device const float*     next_lnb [[buffer(3)]], // [D] (used if do_ln)
    device half*            out_f16  [[buffer(4)]], // [S_padded, D] (used if do_ln)
    constant Sq4vResLnParams& p      [[buffer(5)]],
    uint                    tgid     [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]],
    uint                    sgid     [[simdgroup_index_in_threadgroup]],
    uint                    lane     [[thread_index_in_simdgroup]]
) {
    const uint s = tgid;
    if (s >= p.S_padded) return;

    if (s >= p.S) {
        if (p.do_ln != 0u) {
            device half* out_row = out_f16 + ulong(s) * ulong(p.D);
            for (uint c = tid; c < p.D; c += 256u) {
                out_row[c] = 0.0h;
            }
        }
        return;
    }

    device float*       x_row = x_f32 + ulong(s) * ulong(p.D);
    device const float* y_row = y_f32 + ulong(s) * ulong(p.D);

    float local_vals[5];
    float sum_v = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        float v = 0.0f;
        if (c < p.D) {
            v = x_row[c] + y_row[c];
            x_row[c] = v;
            sum_v += v;
        }
        local_vals[k] = v;
    }

    if (p.do_ln == 0u) return;

    threadgroup float tg_red[8];
    threadgroup float tg_mean;
    threadgroup float tg_inv_std;
    const float sg_sum = simd_sum(sum_v);
    if (lane == 0u) tg_red[sgid] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float x = (lane < 8u) ? tg_red[lane] : 0.0f;
        const float total = simd_sum(x);
        if (lane == 0u) tg_mean = total / float(p.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_mean;

    float sum_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        if (c < p.D) {
            const float d = local_vals[k] - mean;
            sum_sq = fma(d, d, sum_sq);
        }
    }
    const float sg_sq = simd_sum(sum_sq);
    if (lane == 0u) tg_red[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        const float x = (lane < 8u) ? tg_red[lane] : 0.0f;
        const float total_sq = simd_sum(x);
        if (lane == 0u) tg_inv_std = rsqrt(total_sq / float(p.D) + p.ln_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_inv_std;

    device half* out_row = out_f16 + ulong(s) * ulong(p.D);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 5u; ++k) {
        const uint c = tid + k * 256u;
        if (c < p.D) {
            const float normed = (local_vals[k] - mean) * inv_std * next_lnw[c] + next_lnb[c];
            out_row[c] = sq4v_clamp_f16(normed);
        }
    }
}
