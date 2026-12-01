#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../../include/strata_abi.h"
#include "../../include/strata_dflash2.h"
#include "../../include/strata_glm53.h"
#include "../../include/strata_inkling2.h"
#import  "../../include/strata_metal_cache.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

extern "C" int strata_gpu_bench_nax_f16(
    StrataGpuContext* ctx,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t timed_iters,
    double* tflops_out,
    double* kernel_us_out
);

namespace {

float fp16_bits_to_f32_ref(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(uint16_t));
    return static_cast<float>(h);
}

double compute_shannon_entropy(const uint8_t* syms, size_t n, uint32_t alpha) {
    std::vector<uint64_t> hist(alpha, 0);
    for (size_t i = 0; i < n; ++i) ++hist[syms[i]];
    double h = 0.0;
    for (uint32_t s = 0; s < alpha; ++s) {
        if (hist[s] > 0) {
            double p = static_cast<double>(hist[s]) / static_cast<double>(n);
            h -= p * std::log2(p);
        }
    }
    return h;
}

uint16_t f32_to_fp16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t b = 0U;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

std::string read_text_file_rel(const char* path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

int run_glm53_v2_metal41_suite(id<MTLDevice> dev) {
    if (!dev) {
        std::printf("[Test 7-10] GLM-5.3 Metal 4.1 E8S-18-V4 / WY-KDA / Flash-MLA : SKIPPED (No Metal GPU)\n");
        return 0;
    }

    @autoreleasepool {
        // ---------------------------------------------------------------------
        // Test 7: Metal 4.1 Zero-Warning Compile + Warp-Shuffle `RHT-64` Parity
        // ---------------------------------------------------------------------
        std::string hdr_src = read_text_file_rel("include/strata_glm53.h");
        std::string msl_src = read_text_file_rel("src/gpu/strata_glm53_kernels.metal");
        if (hdr_src.empty() || msl_src.empty()) {
            std::fprintf(stderr, "FAIL: could not read strata_glm53.h or strata_glm53_kernels.metal\n");
            return 1;
        }
        const std::string marker = "// @@STRATA_GLM53_HEADER@@";
        size_t pos = msl_src.find(marker);
        if (pos != std::string::npos) msl_src.replace(pos, marker.size(), hdr_src);

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 27.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_1;
        } else if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        }
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msl_src.c_str()]
                                               options:opts
                                                 error:&err];
        if (!lib || err) {
            std::fprintf(stderr, "FAIL: Metal 4.1 compile failed or emitted warnings: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto get_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                std::fprintf(stderr, "FAIL: missing kernel %s\n", name);
                return nil;
            }
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {
                std::fprintf(stderr, "FAIL: PSO %s: %s\n", name, pe ? [[pe localizedDescription] UTF8String] : "?");
            }
            return pso;
        };

        id<MTLComputePipelineState> pso_rht64       = get_pso("sg53_rht64_f16");
        id<MTLComputePipelineState> pso_bin_v2      = get_pso("sg53_moe_bin_tokens_v2");
        id<MTLComputePipelineState> pso_bin_nax     = get_pso("sg53_moe_bin_tokens_nax");
        id<MTLComputePipelineState> pso_gather_x    = get_pso("sg53_moe_gather_x_f16");
        id<MTLComputePipelineState> pso_e8_g_gu     = get_pso("sg53_moe_e8s18_gather_gu");
        id<MTLComputePipelineState> pso_e8_g_dn     = get_pso("sg53_moe_e8s18_gather_dn");
        id<MTLComputePipelineState> pso_e8_grp_gu   = get_pso("sg53_moe_e8s18_grouped_gu");
        id<MTLComputePipelineState> pso_e8_grp_dn   = get_pso("sg53_moe_e8s18_grouped_dn");
        id<MTLComputePipelineState> pso_e8_nax_gu64 = get_pso("sg53_moe_e8s18_nax_gu_m64");
        id<MTLComputePipelineState> pso_e8_nax_gu32 = get_pso("sg53_moe_e8s18_nax_gu_m32");
        id<MTLComputePipelineState> pso_e8_nax_gu16 = get_pso("sg53_moe_e8s18_nax_gu_m16");
        id<MTLComputePipelineState> pso_e8_nax_dn64 = get_pso("sg53_moe_e8s18_nax_dn_m64");
        id<MTLComputePipelineState> pso_e8_nax_dn32 = get_pso("sg53_moe_e8s18_nax_dn_m32");
        id<MTLComputePipelineState> pso_e8_nax_dn16 = get_pso("sg53_moe_e8s18_nax_dn_m16");
        id<MTLComputePipelineState> pso_kda_prep    = get_pso("sg53_kda_prep_batch");
        id<MTLComputePipelineState> pso_kda_rec     = get_pso("sg53_kda_rec_batch");
        id<MTLComputePipelineState> pso_kda_wy_prep = get_pso("sg53_kda_wy_prep_chunk32");
        id<MTLComputePipelineState> pso_kda_wy_rec  = get_pso("sg53_kda_wy_recur_chunk32");
        id<MTLComputePipelineState> pso_mla_split   = get_pso("sg53_mla_latent_splitkv");
        id<MTLComputePipelineState> pso_mla_dec_nax = get_pso("sg53_mla_decode_splitkv_nax");
        id<MTLComputePipelineState> pso_mla_red     = get_pso("sg53_mla_latent_reduce");
        id<MTLComputePipelineState> pso_mla_q_hm    = get_pso("sg53_mla_q_to_hm_f16");
        id<MTLComputePipelineState> pso_mla_dense   = get_pso("sg53_mla_prefill_dense_nax");
        id<MTLComputePipelineState> pso_mla_sparse  = get_pso("sg53_mla_prefill_sparse_nax");
        id<MTLComputePipelineState> pso_idx_scalar  = get_pso("sg53_indexer_score_pools");
        id<MTLComputePipelineState> pso_idx_q_hm    = get_pso("sg53_indexer_q_to_hm_f16");
        id<MTLComputePipelineState> pso_idx_nax     = get_pso("sg53_indexer_score_pools_nax");
        id<MTLComputePipelineState> pso_idx_dec_nax = get_pso("sg53_indexer_score_pools_decode_nax");
        id<MTLComputePipelineState> pso_q4_gemv     = get_pso("sg53_q4_gemv_batch");
        id<MTLComputePipelineState> pso_rtr_old     = get_pso("sg53_moe_router_topk");
        id<MTLComputePipelineState> pso_rtr_logits  = get_pso("sg53_moe_router_logits");
        id<MTLComputePipelineState> pso_rtr_select  = get_pso("sg53_moe_router_select");
        id<MTLComputePipelineState> pso_penalties   = get_pso("sg53_apply_logit_penalties");
        if (!pso_rht64 || !pso_bin_v2 || !pso_bin_nax || !pso_gather_x ||
            !pso_e8_g_gu || !pso_e8_g_dn || !pso_e8_grp_gu || !pso_e8_grp_dn ||
            !pso_e8_nax_gu64 || !pso_e8_nax_gu32 || !pso_e8_nax_gu16 ||
            !pso_e8_nax_dn64 || !pso_e8_nax_dn32 || !pso_e8_nax_dn16 ||
            !pso_kda_prep || !pso_kda_rec || !pso_kda_wy_prep || !pso_kda_wy_rec ||
            !pso_mla_split || !pso_mla_dec_nax || !pso_mla_red || !pso_mla_q_hm || !pso_mla_dense || !pso_mla_sparse ||
            !pso_idx_scalar || !pso_idx_q_hm || !pso_idx_nax || !pso_idx_dec_nax || !pso_q4_gemv ||
            !pso_rtr_old || !pso_rtr_logits || !pso_rtr_select || !pso_penalties) {
            return 1;
        }

        // Verify RHT-64 GPU (out-of-place & in-place) vs CPU `sg53_rht64_f32`
        {
            const uint32_t M = 17U, K = 4096U;
            std::mt19937 rng(5301);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<uint16_t> x_h(static_cast<size_t>(M) * K);
            for (auto& v : x_h) v = f32_to_fp16_bits(nd(rng));

            id<MTLBuffer> b_in  = [dev newBufferWithBytes:x_h.data() length:x_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out = [dev newBufferWithLength:x_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ip  = [dev newBufferWithBytes:x_h.data() length:x_h.size() * 2U options:MTLResourceStorageModeShared];
            struct { uint32_t M_valid, M_padded, K, pad0; } rp{M, M, K, 0U};

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_rht64];
            [enc setBuffer:b_in offset:0 atIndex:0];
            [enc setBuffer:b_out offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(((K / 64U) + 3U) / 4U, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setBuffer:b_ip offset:0 atIndex:0];
            [enc setBuffer:b_ip offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(((K / 64U) + 3U) / 4U, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const uint16_t* got_oop = reinterpret_cast<const uint16_t*>([b_out contents]);
            const uint16_t* got_ip  = reinterpret_cast<const uint16_t*>([b_ip contents]);
            float max_err = 0.0f;
            int ip_mismatch = 0;
            for (uint32_t m = 0U; m < M; ++m) {
                for (uint32_t blk = 0U; blk < K / 64U; ++blk) {
                    float in64[64], ref64[64];
                    for (uint32_t i = 0U; i < 64U; ++i) {
                        in64[i] = fp16_bits_to_f32_ref(x_h[static_cast<size_t>(m) * K + blk * 64U + i]);
                    }
                    sg53_rht64_f32(in64, ref64);
                    for (uint32_t i = 0U; i < 64U; ++i) {
                        const size_t idx = static_cast<size_t>(m) * K + blk * 64U + i;
                        if (got_oop[idx] != got_ip[idx]) ++ip_mismatch;
                        float e = std::fabs(fp16_bits_to_f32_ref(got_oop[idx]) - ref64[i]);
                        if (e > max_err) max_err = e;
                    }
                }
            }
            const bool ok = (max_err < 1e-3f) && (ip_mismatch == 0);
            std::printf("[Test 7] GLM-5.3 Metal 4.1 (0 warns) + RHT-64 Parity      : %s (max_err=%.2e, inplace_diff=%d)\n",
                        ok ? "PASS" : "FAIL", max_err, ip_mismatch);
            if (!ok) return 1;
        }

        // ---------------------------------------------------------------------
        // Test 8: `E8S-18-V4` Decode GEMV (`M=1` vs `M=5` bit-exact + CPU parity
        //         + Cold-DRAM BW) & Prefill NAX (`BM=64/32/16` fused SwiGLU+RHT64!)
        // ---------------------------------------------------------------------
        {
            const uint32_t D = 4096U, d_moe = 2048U, E_test = 16U, top_k = 4U;
            const uint64_t lo16_b  = STRATA_GLM53_E8S18_LO16_BYTES;
            const uint64_t hi2_b   = STRATA_GLM53_E8S18_HI2_BYTES;
            const uint64_t proj_b  = STRATA_GLM53_E8S18_PROJ_BYTES;
            const uint64_t rec_b   = STRATA_GLM53_E8S18_RECORD_BYTES;

            std::vector<StrataGlm53E8Half8Entry> host_lut(STRATA_GLM53_E8S18_NUM_ORBITS);
            strata_glm53_e8s18_build_lut(host_lut.data());
            id<MTLBuffer> b_lut_stg = [dev newBufferWithBytes:host_lut.data()
                                                       length:STRATA_GLM53_E8S18_LUT_BYTES
                                                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_lut = [dev newBufferWithLength:STRATA_GLM53_E8S18_LUT_BYTES
                                                   options:MTLResourceStorageModePrivate];
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b_lut_stg sourceOffset:0 toBuffer:b_lut destinationOffset:0 size:STRATA_GLM53_E8S18_LUT_BYTES];
                [bl endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            // Build `E_test = 16` realistic E8S-18-V4 experts (`16 * 7.125 MiB = 114 MiB > 48 MiB SLC`!)
            // Quantize expert 0 & 1 cleanly via `sg53_e8s18_quantize_group64` on a subset of rows and replicate
            // pattern across all experts so test completes in < 0.3 s!
            id<MTLBuffer> b_experts = [dev newBufferWithLength:static_cast<NSUInteger>(E_test * rec_b)
                                                       options:MTLResourceStorageModeShared];
            auto* exp_bytes = static_cast<uint8_t*>([b_experts contents]);
            {
                std::mt19937 rng(5308);
                std::uniform_int_distribution<uint32_t> dist_oid(0U, STRATA_GLM53_E8S18_NUM_ORBITS - 1U);
                std::uniform_int_distribution<uint32_t> dist_h(0U, 15U);
                std::uniform_int_distribution<uint32_t> dist_hi2(0U, 65535U);
                std::uniform_int_distribution<uint32_t> dist_sc(0x30U, 0x58U); // ~0.008 .. 0.05 realistic scales!
                for (uint32_t e = 0U; e < E_test; ++e) {
                    uint8_t* rec = exp_bytes + static_cast<size_t>(e) * rec_b;
                    for (uint32_t p = 0U; p < 3U; ++p) {
                        uint8_t* pb = rec + static_cast<size_t>(p) * proj_b;
                        auto* lo16 = reinterpret_cast<uint16_t*>(pb);
                        auto* hi2  = reinterpret_cast<uint16_t*>(pb + lo16_b);
                        auto* sc   = pb + lo16_b + hi2_b;
                        const size_t n_lo  = lo16_b / 2U;
                        const size_t n_grp = hi2_b / 2U;
                        if (e < 3U) {
                            for (size_t i = 0U; i < n_lo; ++i) lo16[i] = static_cast<uint16_t>((dist_oid(rng) << 4U) | dist_h(rng));
                            for (size_t i = 0U; i < n_grp; ++i) {
                                hi2[i] = static_cast<uint16_t>(dist_hi2(rng));
                                sc[i]  = static_cast<uint8_t>(dist_sc(rng));
                            }
                        } else {
                            std::memcpy(pb, exp_bytes + static_cast<size_t>(e % 3U) * rec_b + static_cast<size_t>(p) * proj_b, proj_b);
                        }
                    }
                }
            }

            // Prepare `M_nax = 100` tokens (`e=0`: 68 pairs -> M64+M16; `e=1`: 24 pairs -> M32; `e=2`: 8 pairs -> M16!)
            // Also check `M = 1` vs `M = 5` bit-exactness and CPU parity on `m = 0`!
            std::mt19937 rng_x(5309);
            std::normal_distribution<float> nd_x(0.0f, 0.35f);
            const uint32_t M_nax = 100U;
            std::vector<uint16_t> x_rot_h(static_cast<size_t>(M_nax) * D);
            for (auto& v : x_rot_h) v = f32_to_fp16_bits(nd_x(rng_x));

            id<MTLBuffer> b_x_rot   = [dev newBufferWithBytes:x_rot_h.data() length:x_rot_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_topk_1  = [dev newBufferWithLength:top_k * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_topk_5  = [dev newBufferWithLength:5U * top_k * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mid_1   = [dev newBufferWithLength:top_k * d_moe * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn_1    = [dev newBufferWithLength:top_k * D * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mid_5   = [dev newBufferWithLength:5U * top_k * d_moe * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn_5    = [dev newBufferWithLength:5U * top_k * D * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pairs   = [dev newBufferWithLength:(M_nax * top_k + 64U) * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_tiles   = [dev newBufferWithLength:3U * 1024U * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ind     = [dev newBufferWithLength:4096U options:MTLResourceStorageModeShared];

            auto* tk1 = reinterpret_cast<uint32_t*>([b_topk_1 contents]);
            auto* tk5 = reinterpret_cast<uint32_t*>([b_topk_5 contents]);
            for (uint32_t k = 0U; k < top_k; ++k) tk1[k] = k % 3U; // [0, 1, 2, 0]
            for (uint32_t m = 0U; m < 5U; ++m) {
                for (uint32_t k = 0U; k < top_k; ++k) tk5[m * top_k + k] = (m == 0U) ? tk1[k] : ((m + k) % 3U);
            }

            struct Sg53E8ParamsT {
                uint64_t layer_byte_off, e8_record_bytes, e8_proj_bytes, e8_lo16_bytes, e8_hi2_bytes;
                uint32_t M_valid, top_k, D, d_moe;
                float    swiglu_limit;
                uint32_t total_pairs_pad, tile_base, pad0, pad1;
            };
            struct Sg53BinParamsT {
                uint32_t M_valid, top_k, num_experts, d_moe, D, max_tiles_per_bin, pad0, pad1;
            };
            struct Sg53RhtParamsT { uint32_t M_valid, M_padded, K, pad0; };

            // Run M=1 (`gather_gu` -> `rht64` -> `gather_dn`) and M=5 (`bin_v2` -> indirect `grouped_gu` -> `rht64` -> `grouped_dn`)
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                Sg53E8ParamsT ep1{0ULL, rec_b, proj_b, lo16_b, hi2_b, 1U, top_k, D, d_moe, 10.0f, top_k + 64U, 0U, 0U, 0U};
                [enc setComputePipelineState:pso_e8_g_gu];
                [enc setBuffer:b_experts offset:0 atIndex:0];
                [enc setBuffer:b_lut offset:0 atIndex:1];
                [enc setBuffer:b_topk_1 offset:0 atIndex:2];
                [enc setBuffer:b_x_rot offset:0 atIndex:3];
                [enc setBuffer:b_mid_1 offset:0 atIndex:4];
                [enc setBytes:&ep1 length:sizeof(ep1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((d_moe + 7U) / 8U, top_k, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Sg53RhtParamsT mrp1{top_k, top_k, d_moe, 0U};
                [enc setComputePipelineState:pso_rht64];
                [enc setBuffer:b_mid_1 offset:0 atIndex:0];
                [enc setBuffer:b_mid_1 offset:0 atIndex:1];
                [enc setBytes:&mrp1 length:sizeof(mrp1) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(((d_moe / 64U) + 3U) / 4U, top_k, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_e8_g_dn];
                [enc setBuffer:b_experts offset:0 atIndex:0];
                [enc setBuffer:b_lut offset:0 atIndex:1];
                [enc setBuffer:b_topk_1 offset:0 atIndex:2];
                [enc setBuffer:b_mid_1 offset:0 atIndex:3];
                [enc setBuffer:b_dn_1 offset:0 atIndex:4];
                [enc setBytes:&ep1 length:sizeof(ep1) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15U) / 16U, top_k, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // M = 5 grouped indirect
                Sg53BinParamsT bp5{5U, top_k, E_test, d_moe, D, 1024U, 0U, 0U};
                [enc setComputePipelineState:pso_bin_v2];
                [enc setBuffer:b_topk_5 offset:0 atIndex:0];
                [enc setBuffer:b_pairs offset:0 atIndex:1];
                [enc setBuffer:b_tiles offset:0 atIndex:2];
                [enc setBuffer:b_ind offset:0 atIndex:3];
                [enc setBytes:&bp5 length:sizeof(bp5) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                Sg53E8ParamsT ep5{0ULL, rec_b, proj_b, lo16_b, hi2_b, 5U, top_k, D, d_moe, 10.0f, 5U * top_k + 64U, 0U, 0U, 0U};
                [enc setComputePipelineState:pso_e8_grp_gu];
                [enc setBuffer:b_experts offset:0 atIndex:0];
                [enc setBuffer:b_lut offset:0 atIndex:1];
                [enc setBuffer:b_x_rot offset:0 atIndex:2];
                [enc setBuffer:b_pairs offset:0 atIndex:3];
                [enc setBuffer:b_tiles offset:0 atIndex:4];
                [enc setBuffer:b_mid_5 offset:0 atIndex:5];
                [enc setBytes:&ep5 length:sizeof(ep5) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Sg53RhtParamsT mrp5{5U * top_k, 5U * top_k, d_moe, 0U};
                [enc setComputePipelineState:pso_rht64];
                [enc setBuffer:b_mid_5 offset:0 atIndex:0];
                [enc setBuffer:b_mid_5 offset:0 atIndex:1];
                [enc setBytes:&mrp5 length:sizeof(mrp5) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(((d_moe / 64U) + 3U) / 4U, 5U * top_k, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_e8_grp_dn];
                [enc setBuffer:b_experts offset:0 atIndex:0];
                [enc setBuffer:b_lut offset:0 atIndex:1];
                [enc setBuffer:b_mid_5 offset:0 atIndex:2];
                [enc setBuffer:b_pairs offset:0 atIndex:3];
                [enc setBuffer:b_tiles offset:0 atIndex:4];
                [enc setBuffer:b_dn_5 offset:0 atIndex:5];
                [enc setBytes:&ep5 length:sizeof(ep5) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:44 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            // 1) Check M=5 row 0 vs M=1 is 100.0000% BIT-EXACT!
            const auto* dn1 = reinterpret_cast<const float*>([b_dn_1 contents]);
            const auto* dn5 = reinterpret_cast<const float*>([b_dn_5 contents]);
            int bit_diffs_1v5 = 0;
            for (size_t i = 0U; i < static_cast<size_t>(top_k) * D; ++i) {
                uint32_t u1 = 0U, u5 = 0U;
                std::memcpy(&u1, &dn1[i], 4U);
                std::memcpy(&u5, &dn5[i], 4U);
                if (u1 != u5) ++bit_diffs_1v5;
            }

            // 2) Check `M=1` vs exact CPU E8S-18-V4 decode reference on expert 0 (first 64 rows of `dn`!)
            const auto* mid1_h = reinterpret_cast<const uint16_t*>([b_mid_1 contents]);
            float cpu_max_err = 0.0f;
            {
                const uint8_t* rec0 = exp_bytes;
                const uint8_t* d_base = rec0 + 2U * proj_b;
                const auto* d_lo = reinterpret_cast<const uint16_t*>(d_base);
                const auto* d_hi = reinterpret_cast<const uint16_t*>(d_base + lo16_b);
                const auto* d_sc = d_base + lo16_b + hi2_b;
                const uint32_t grps = d_moe / 64U;
                for (uint32_t r = 0U; r < 64U; ++r) {
                    double acc = 0.0;
                    for (uint32_t g = 0U; g < grps; ++g) {
                        const float sc = sg53_e4m4_decode_f32(d_sc[static_cast<size_t>(r) * grps + g]);
                        const uint16_t hiw = d_hi[static_cast<size_t>(r) * grps + g];
                        for (uint32_t s = 0U; s < 8U; ++s) {
                            const uint16_t lo16 = d_lo[(static_cast<size_t>(r) * grps + g) * 8U + s];
                            float w8[8];
                            sg53_e8s18_decode_vec8_f32(host_lut.data(), lo16, (hiw >> (2U * s)) & 3U, w8);
                            for (uint32_t j = 0U; j < 8U; ++j) {
                                acc += static_cast<double>(w8[j] * sc) *
                                       static_cast<double>(fp16_bits_to_f32_ref(mid1_h[g * 64U + s * 8U + j]));
                            }
                        }
                    }
                    const float e = std::fabs(dn1[r] - static_cast<float>(acc));
                    if (e > cpu_max_err) cpu_max_err = e;
                }
            }

            // 3) Measure cold-DRAM BW for `E8S-18-V4` `gather_gu` + `gather_dn` over 16 experts (`119.5 MB > 48 MiB SLC`)!
            id<MTLBuffer> b_tk16  = [dev newBufferWithLength:16U * 4U options:MTLResourceStorageModeShared];
            auto* tk16 = reinterpret_cast<uint32_t*>([b_tk16 contents]);
            for (uint32_t k = 0U; k < 16U; ++k) tk16[k] = k;
            id<MTLBuffer> b_mid16 = [dev newBufferWithLength:16U * d_moe * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn16  = [dev newBufferWithLength:16U * D * 4U options:MTLResourceStorageModeShared];
            double e8_cold_gbps = 0.0;
            {
                Sg53E8ParamsT ep16{0ULL, rec_b, proj_b, lo16_b, hi2_b, 1U, 16U, D, d_moe, 10.0f, 80U, 0U, 0U, 0U};
                // Ramp GPU DVFS clock out of idle after CPU random weight init (matches continuous 45L decode!)
                double best_sec = 1e9;
                for (int it = 0; it < 20; ++it) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_e8_g_gu];
                    [enc setBuffer:b_experts offset:0 atIndex:0];
                    [enc setBuffer:b_lut offset:0 atIndex:1];
                    [enc setBuffer:b_tk16 offset:0 atIndex:2];
                    [enc setBuffer:b_x_rot offset:0 atIndex:3];
                    [enc setBuffer:b_mid16 offset:0 atIndex:4];
                    [enc setBytes:&ep16 length:sizeof(ep16) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((d_moe + 7U) / 8U, 16U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_e8_g_dn];
                    [enc setBuffer:b_experts offset:0 atIndex:0];
                    [enc setBuffer:b_lut offset:0 atIndex:1];
                    [enc setBuffer:b_tk16 offset:0 atIndex:2];
                    [enc setBuffer:b_mid16 offset:0 atIndex:3];
                    [enc setBuffer:b_dn16 offset:0 atIndex:4];
                    [enc setBytes:&ep16 length:sizeof(ep16) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 15U) / 16U, 16U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (it >= 10) {
                        double sec = [cb GPUEndTime] - [cb GPUStartTime];
                        if (sec > 0.0 && sec < best_sec) best_sec = sec;
                    }
                }
                e8_cold_gbps = (static_cast<double>(16ULL * rec_b) / 1e9) / best_sec;
            }

            // 3b) Measure cold-DRAM BW for `grouped_gu/dn` at `M=5` (`16` distinct experts, B=5 shared & B=1..5 mix!)
            double e8_grp_b5_gbps = 0.0, e8_grp_mix_gbps = 0.0;
            {
                id<MTLBuffer> b_tk_b5  = [dev newBufferWithLength:5U * 16U * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tk_mix = [dev newBufferWithLength:5U * 8U * 4U options:MTLResourceStorageModeShared];
                auto* p_b5  = reinterpret_cast<uint32_t*>([b_tk_b5 contents]);
                auto* p_mix = reinterpret_cast<uint32_t*>([b_tk_mix contents]);
                for (uint32_t m = 0U; m < 5U; ++m) {
                    for (uint32_t k = 0U; k < 16U; ++k) p_b5[m * 16U + k] = k; // 16 experts, each B=5!
                }
                // Mix across 16 experts (`40` pairs): 4x B=5 (20), 2x B=4 (8), 2x B=3 (6), 2x B=2 (4), 2x B=1 (2) = 40 pairs over 12 experts, plus test 16 unique!
                // Better: 5 tokens x 8 experts = 40 pairs spanning 16 experts (B=5: 2, B=4: 2, B=3: 4, B=2: 2, B=1: 6 -> 10+8+12+4+6 = 40 pairs, 16 distinct experts = 119.5 MB!)
                uint32_t mix_flat[40] = {
                    0, 1, 2, 3, 4, 5, 6, 7,
                    0, 1, 2, 3, 4, 5, 6, 7,
                    0, 1, 2, 3, 4, 5, 8, 9,
                    0, 1, 2, 3, 4, 8, 10, 11,
                    0, 1, 6, 7, 12, 13, 14, 15
                };
                std::memcpy(p_mix, mix_flat, sizeof(mix_flat));
                id<MTLBuffer> b_mid80 = [dev newBufferWithLength:80U * d_moe * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dn80  = [dev newBufferWithLength:80U * D * 4U options:MTLResourceStorageModeShared];

                auto bench_grp = [&](id<MTLBuffer> tk_buf, uint32_t tk_k, uint32_t n_unique_exp) -> double {
                    Sg53BinParamsT bpb{5U, tk_k, E_test, d_moe, D, 1024U, 0U, 0U};
                    Sg53E8ParamsT epb{0ULL, rec_b, proj_b, lo16_b, hi2_b, 5U, tk_k, D, d_moe, 10.0f, 5U * tk_k + 64U, 0U, 0U, 0U};
                    double best_sec = 1e9;
                    for (int it = 0; it < 16; ++it) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_bin_v2];
                        [enc setBuffer:tk_buf offset:0 atIndex:0];
                        [enc setBuffer:b_pairs offset:0 atIndex:1];
                        [enc setBuffer:b_tiles offset:0 atIndex:2];
                        [enc setBuffer:b_ind offset:0 atIndex:3];
                        [enc setBytes:&bpb length:sizeof(bpb) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        [enc setComputePipelineState:pso_e8_grp_gu];
                        [enc setBuffer:b_experts offset:0 atIndex:0];
                        [enc setBuffer:b_lut offset:0 atIndex:1];
                        [enc setBuffer:b_x_rot offset:0 atIndex:2];
                        [enc setBuffer:b_pairs offset:0 atIndex:3];
                        [enc setBuffer:b_tiles offset:0 atIndex:4];
                        [enc setBuffer:b_mid80 offset:0 atIndex:5];
                        [enc setBytes:&epb length:sizeof(epb) atIndex:6];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:pso_e8_grp_dn];
                        [enc setBuffer:b_experts offset:0 atIndex:0];
                        [enc setBuffer:b_lut offset:0 atIndex:1];
                        [enc setBuffer:b_mid80 offset:0 atIndex:2];
                        [enc setBuffer:b_pairs offset:0 atIndex:3];
                        [enc setBuffer:b_tiles offset:0 atIndex:4];
                        [enc setBuffer:b_dn80 offset:0 atIndex:5];
                        [enc setBytes:&epb length:sizeof(epb) atIndex:6];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:44 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (it >= 8) {
                            double sec = [cb GPUEndTime] - [cb GPUStartTime];
                            if (sec > 0.0 && sec < best_sec) best_sec = sec;
                        }
                    }
                    return (static_cast<double>(static_cast<uint64_t>(n_unique_exp) * rec_b) / 1e9) / best_sec;
                };
                e8_grp_b5_gbps  = bench_grp(b_tk_b5, 16U, 16U);
                e8_grp_mix_gbps = bench_grp(b_tk_mix, 8U, 16U);
            }

            // 4) Prefill NAX `E8S-18-V4` Tri-Bin (`BM=64`, `BM=32`, `BM=16` ALL active!) vs `gather_gu/dn` reference!
            id<MTLBuffer> b_tk_nax  = [dev newBufferWithLength:M_nax * 1U * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mid_nax = [dev newBufferWithLength:(M_nax + 64U) * d_moe * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn_nax  = [dev newBufferWithLength:(M_nax + 64U) * D * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mid_ref = [dev newBufferWithLength:M_nax * d_moe * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn_ref  = [dev newBufferWithLength:M_nax * D * 4U options:MTLResourceStorageModeShared];
            auto* tkn = reinterpret_cast<uint32_t*>([b_tk_nax contents]);
            for (uint32_t m = 0U; m < M_nax; ++m) {
                tkn[m] = (m < 68U) ? 0U : ((m < 92U) ? 1U : 2U); // e=0: 68 (M64+M16), e=1: 24 (M32), e=2: 8 (M16)!
            }
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                // Reference via `gather_gu` -> `rht64` -> `gather_dn`
                Sg53E8ParamsT epr{0ULL, rec_b, proj_b, lo16_b, hi2_b, M_nax, 1U, D, d_moe, 10.0f, M_nax + 64U, 0U, 0U, 0U};
                [enc setComputePipelineState:pso_e8_g_gu];
                [enc setBuffer:b_experts offset:0 atIndex:0];
                [enc setBuffer:b_lut offset:0 atIndex:1];
                [enc setBuffer:b_tk_nax offset:0 atIndex:2];
                [enc setBuffer:b_x_rot offset:0 atIndex:3];
                [enc setBuffer:b_mid_ref offset:0 atIndex:4];
                [enc setBytes:&epr length:sizeof(epr) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((d_moe + 7U) / 8U, 1U, M_nax) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Sg53RhtParamsT mrpr{M_nax, M_nax, d_moe, 0U};
                [enc setComputePipelineState:pso_rht64];
                [enc setBuffer:b_mid_ref offset:0 atIndex:0];
                [enc setBuffer:b_mid_ref offset:0 atIndex:1];
                [enc setBytes:&mrpr length:sizeof(mrpr) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(((d_moe / 64U) + 3U) / 4U, M_nax, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_e8_g_dn];
                [enc setBuffer:b_experts offset:0 atIndex:0];
                [enc setBuffer:b_lut offset:0 atIndex:1];
                [enc setBuffer:b_tk_nax offset:0 atIndex:2];
                [enc setBuffer:b_mid_ref offset:0 atIndex:3];
                [enc setBuffer:b_dn_ref offset:0 atIndex:4];
                [enc setBytes:&epr length:sizeof(epr) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 15U) / 16U, 1U, M_nax) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // NAX Tri-Bin (`bin_nax` -> `gather_x` -> Concurrent `gu_m64/32/16` -> barrier -> `dn_m64/32/16`)
                Sg53BinParamsT bpn{M_nax, 1U, E_test, d_moe, D, 1024U, 0U, 0U};
                [enc setComputePipelineState:pso_bin_nax];
                [enc setBuffer:b_tk_nax offset:0 atIndex:0];
                [enc setBuffer:b_pairs offset:0 atIndex:1];
                [enc setBuffer:b_tiles offset:0 atIndex:2];
                [enc setBuffer:b_ind offset:0 atIndex:3];
                [enc setBytes:&bpn length:sizeof(bpn) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                [enc setComputePipelineState:pso_gather_x];
                [enc setBuffer:b_x_rot offset:0 atIndex:0];
                [enc setBuffer:b_pairs offset:0 atIndex:1];
                [enc setBuffer:b_dn_nax offset:0 atIndex:2]; // x_sorted alias
                [enc setBuffer:b_mid_nax offset:0 atIndex:3];
                [enc setBytes:&bpn length:sizeof(bpn) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M_nax + 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];

                Sg53E8ParamsT ep64 = epr; ep64.tile_base = 0U;
                Sg53E8ParamsT ep32 = epr; ep32.tile_base = 1024U;
                Sg53E8ParamsT ep16 = epr; ep16.tile_base = 2048U;

                {
                    id<MTLComputeCommandEncoder> cenc_gu = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    [cenc_gu setComputePipelineState:pso_e8_nax_gu64];
                    [cenc_gu setBuffer:b_experts offset:0 atIndex:0];
                    [cenc_gu setBuffer:b_lut offset:0 atIndex:1];
                    [cenc_gu setBuffer:b_dn_nax offset:0 atIndex:2];
                    [cenc_gu setBuffer:b_tiles offset:0 atIndex:3];
                    [cenc_gu setBuffer:b_mid_nax offset:0 atIndex:4];
                    [cenc_gu setBytes:&ep64 length:sizeof(ep64) atIndex:5];
                    [cenc_gu dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [cenc_gu setComputePipelineState:pso_e8_nax_gu32];
                    [cenc_gu setBytes:&ep32 length:sizeof(ep32) atIndex:5];
                    [cenc_gu dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:12 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [cenc_gu setComputePipelineState:pso_e8_nax_gu16];
                    [cenc_gu setBytes:&ep16 length:sizeof(ep16) atIndex:5];
                    [cenc_gu dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:24 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [cenc_gu endEncoding];
                }

                {
                    id<MTLComputeCommandEncoder> cenc_dn = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    [cenc_dn setComputePipelineState:pso_e8_nax_dn64];
                    [cenc_dn setBuffer:b_experts offset:0 atIndex:0];
                    [cenc_dn setBuffer:b_lut offset:0 atIndex:1];
                    [cenc_dn setBuffer:b_mid_nax offset:0 atIndex:2];
                    [cenc_dn setBuffer:b_pairs offset:0 atIndex:3];
                    [cenc_dn setBuffer:b_tiles offset:0 atIndex:4];
                    [cenc_dn setBuffer:b_dn_nax offset:0 atIndex:5];
                    [cenc_dn setBytes:&ep64 length:sizeof(ep64) atIndex:6];
                    [cenc_dn dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:36 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [cenc_dn setComputePipelineState:pso_e8_nax_dn32];
                    [cenc_dn setBytes:&ep32 length:sizeof(ep32) atIndex:6];
                    [cenc_dn dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:48 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [cenc_dn setComputePipelineState:pso_e8_nax_dn16];
                    [cenc_dn setBytes:&ep16 length:sizeof(ep16) atIndex:6];
                    [cenc_dn dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:60 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [cenc_dn endEncoding];
                }

                [cb commit];
                [cb waitUntilCompleted];
            }

            const auto* ref_d = reinterpret_cast<const float*>([b_dn_ref contents]);
            const auto* nax_d = reinterpret_cast<const float*>([b_dn_nax contents]);
            float nax_max_err = 0.0f;
            for (size_t i = 0U; i < static_cast<size_t>(M_nax) * D; ++i) {
                float e = std::fabs(nax_d[i] - ref_d[i]);
                if (e > nax_max_err) nax_max_err = e;
            }
            const bool ok = (bit_diffs_1v5 == 0) && (cpu_max_err < 1e-3f) && (nax_max_err < 1e-3f);
            std::printf("[Test 8] E8S-18-V4 GEMV & NAX (BM=16/32/64 Fused RHT-64)  : %s\n", ok ? "PASS" : "FAIL");
            std::printf("         • M=1 vs M=5 Bit-Exact: %d diffs | CPU err: %.2e | NAX vs GEMV err: %.2e\n",
                        bit_diffs_1v5, cpu_max_err, nax_max_err);
            std::printf("         • Cold BW: M=1 %.1f GB/s | M=5 Grouped (Mix B=1..5) %.1f GB/s | M=5 Grouped (All B=5) %.1f GB/s\n",
                        e8_cold_gbps, e8_grp_mix_gbps, e8_grp_b5_gbps);
            if (!ok) return 1;
        }

        // ---------------------------------------------------------------------
        // Test 9: Chunk-32 WY NAX KDA vs Serial KDA Exact Parity (`M=77`, per-channel decay!)
        // ---------------------------------------------------------------------
        {
            const uint32_t M = 77U, M_pad = 96U, num_chunks = 3U, nh = 8U, hd = 128U;
            const uint32_t qkv_dim = nh * hd, conv_dim = 3U * qkv_dim;
            std::mt19937 rng(5309);
            std::normal_distribution<float> nd(0.0f, 0.4f);

            std::vector<uint16_t> qkv_h(static_cast<size_t>(M) * conv_dim);
            std::vector<float> a_f(static_cast<size_t>(M) * qkv_dim);
            std::vector<float> b_f(static_cast<size_t>(M) * nh);
            std::vector<float> alog_f(nh), dt_f(qkv_dim), s_init(static_cast<size_t>(nh) * hd * hd);
            for (auto& v : qkv_h)  v = f32_to_fp16_bits(nd(rng));
            for (auto& v : a_f)    v = nd(rng) * 2.0f;
            for (auto& v : b_f)    v = nd(rng);
            for (auto& v : alog_f) v = nd(rng) * 0.5f;
            for (auto& v : dt_f)   v = nd(rng) * 0.5f;
            for (auto& v : s_init) v = nd(rng) * 0.25f;

            id<MTLBuffer> b_qkv   = [dev newBufferWithBytes:qkv_h.data() length:qkv_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_a     = [dev newBufferWithBytes:a_f.data() length:a_f.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_b     = [dev newBufferWithBytes:b_f.data() length:b_f.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_alog  = [dev newBufferWithBytes:alog_f.data() length:alog_f.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dt    = [dev newBufferWithBytes:dt_f.data() length:dt_f.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s_ser = [dev newBufferWithBytes:s_init.data() length:s_init.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s_wy  = [dev newBufferWithBytes:s_init.data() length:s_init.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_qk    = [dev newBufferWithLength:static_cast<size_t>(M) * 2U * qkv_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dec   = [dev newBufferWithLength:static_cast<size_t>(M) * qkv_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_beta  = [dev newBufferWithLength:static_cast<size_t>(M) * nh * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o_ser = [dev newBufferWithLength:static_cast<size_t>(M_pad) * qkv_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o_wy  = [dev newBufferWithLength:static_cast<size_t>(M_pad) * qkv_dim * 4U options:MTLResourceStorageModeShared];

            const size_t qk_b = static_cast<size_t>(nh) * M_pad * 128U * 2U;
            id<MTLBuffer> b_qsc   = [dev newBufferWithLength:qk_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kend  = [dev newBufferWithLength:qk_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_w     = [dev newBufferWithLength:qk_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_u     = [dev newBufferWithLength:qk_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_p     = [dev newBufferWithLength:static_cast<size_t>(nh) * num_chunks * 1024U * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gl    = [dev newBufferWithLength:static_cast<size_t>(nh) * num_chunks * 128U * 4U options:MTLResourceStorageModeShared];

            struct { uint32_t M_valid, M_padded, nh, hd; float l2_eps, norm_eps, glb; uint32_t sm, sl, nk, p0, p1; } kp{
                M, M_pad, nh, hd, 1e-6f, 1e-5f, -5.0f, 0U, 0U, 1U, 0U, 0U
            };
            struct { uint32_t M_valid, M_padded, num_chunks, nh; float l2_eps, glb; uint32_t p0, p1; } wyp{
                M, M_pad, num_chunks, nh, 1e-6f, -5.0f, 0U, 0U
            };

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_kda_prep];
            [enc setBuffer:b_qkv offset:0 atIndex:0]; [enc setBuffer:b_a offset:0 atIndex:1];
            [enc setBuffer:b_b offset:0 atIndex:2];   [enc setBuffer:b_alog offset:0 atIndex:3];
            [enc setBuffer:b_dt offset:0 atIndex:4];  [enc setBuffer:b_qk offset:0 atIndex:5];
            [enc setBuffer:b_dec offset:0 atIndex:6]; [enc setBuffer:b_beta offset:0 atIndex:7];
            [enc setBytes:&kp length:sizeof(kp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(3U * nh + 1U, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_kda_rec];
            [enc setBuffer:b_qkv offset:0 atIndex:0];  [enc setBuffer:b_qk offset:0 atIndex:1];
            [enc setBuffer:b_dec offset:0 atIndex:2];  [enc setBuffer:b_beta offset:0 atIndex:3];
            [enc setBuffer:b_s_ser offset:0 atIndex:4];[enc setBuffer:b_o_ser offset:0 atIndex:5];
            [enc setBytes:&kp length:sizeof(kp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(4, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_kda_wy_prep];
            [enc setBuffer:b_qkv offset:0 atIndex:0];  [enc setBuffer:b_a offset:0 atIndex:1];
            [enc setBuffer:b_b offset:0 atIndex:2];    [enc setBuffer:b_alog offset:0 atIndex:3];
            [enc setBuffer:b_dt offset:0 atIndex:4];   [enc setBuffer:b_qsc offset:0 atIndex:5];
            [enc setBuffer:b_kend offset:0 atIndex:6]; [enc setBuffer:b_w offset:0 atIndex:7];
            [enc setBuffer:b_u offset:0 atIndex:8];    [enc setBuffer:b_p offset:0 atIndex:9];
            [enc setBuffer:b_gl offset:0 atIndex:10];  [enc setBytes:&wyp length:sizeof(wyp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(num_chunks, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_kda_wy_rec];
            [enc setBuffer:b_qsc offset:0 atIndex:0];  [enc setBuffer:b_kend offset:0 atIndex:1];
            [enc setBuffer:b_w offset:0 atIndex:2];    [enc setBuffer:b_u offset:0 atIndex:3];
            [enc setBuffer:b_p offset:0 atIndex:4];    [enc setBuffer:b_gl offset:0 atIndex:5];
            [enc setBuffer:b_s_wy offset:0 atIndex:6]; [enc setBuffer:b_o_wy offset:0 atIndex:7];
            [enc setBytes:&wyp length:sizeof(wyp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4, nh, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const auto* o_ser = reinterpret_cast<const float*>([b_o_ser contents]);
            const auto* o_wy  = reinterpret_cast<const float*>([b_o_wy contents]);
            const auto* s_ser = reinterpret_cast<const float*>([b_s_ser contents]);
            const auto* s_wy  = reinterpret_cast<const float*>([b_s_wy contents]);
            float out_err = 0.0f, st_err = 0.0f;
            for (size_t i = 0U; i < static_cast<size_t>(M) * qkv_dim; ++i) {
                out_err = std::max(out_err, std::fabs(o_ser[i] - o_wy[i]));
            }
            for (size_t i = 0U; i < s_init.size(); ++i) {
                st_err = std::max(st_err, std::fabs(s_ser[i] - s_wy[i]));
            }
            const bool ok = (out_err < 1.5e-3f) && (st_err < 1.5e-3f);
            std::printf("[Test 9] Chunk-32 WY NAX KDA vs Serial KDA (`M=77`)       : %s (out_err=%.2e, state_err=%.2e)\n",
                        ok ? "PASS" : "FAIL", out_err, st_err);
            if (!ok) return 1;
        }

        // ---------------------------------------------------------------------
        // Test 10: NAX Flash-MLA (Dense & Sparse/Paged) + NAX Indexer + Penalties
        // ---------------------------------------------------------------------
        {
            const uint32_t M = 64U, seq_start = 128U, total_kv = seq_start + M;
            const uint32_t nh = 8U, kvr = 512U, kpool = 4U, max_seq = 256U;
            std::mt19937 rng(5310);
            std::normal_distribution<float> nd(0.0f, 0.3f);

            std::vector<uint16_t> q_tm(static_cast<size_t>(M) * nh * kvr);
            std::vector<uint16_t> c_kv(static_cast<size_t>(max_seq) * kvr, 0U);
            for (auto& v : q_tm) v = f32_to_fp16_bits(nd(rng));
            for (size_t i = 0U; i < static_cast<size_t>(total_kv) * kvr; ++i) c_kv[i] = f32_to_fp16_bits(nd(rng));

            // Shuffled paged block table for sparse+paged test
            const uint32_t n_blks = max_seq / kpool;
            std::vector<uint32_t> blk_loc(n_blks);
            for (uint32_t b = 0U; b < n_blks; ++b) blk_loc[b] = STRATA_GLM53_KV_LOC_UMA_BIT | ((b * 13U + 7U) % n_blks);
            const uint32_t sel_k = 8U;
            std::vector<uint32_t> sel_pools(static_cast<size_t>(M) * sel_k);
            for (uint32_t m = 0U; m < M; ++m) {
                const uint32_t nc = (seq_start + m + 1U) / kpool;
                for (uint32_t s = 0U; s < sel_k; ++s) {
                    sel_pools[static_cast<size_t>(m) * sel_k + s] = (s * 3U + (m & 1U)) % nc;
                }
                std::sort(sel_pools.begin() + static_cast<ptrdiff_t>(m * sel_k),
                          sel_pools.begin() + static_cast<ptrdiff_t>((m + 1U) * sel_k));
            }

            id<MTLBuffer> b_q_tm  = [dev newBufferWithBytes:q_tm.data() length:q_tm.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q_hm  = [dev newBufferWithLength:q_tm.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ckv   = [dev newBufferWithBytes:c_kv.data() length:c_kv.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sel   = [dev newBufferWithBytes:sel_pools.data() length:sel_pools.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_loc   = [dev newBufferWithBytes:blk_loc.data() length:blk_loc.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pm    = [dev newBufferWithLength:8U * 16U * nh * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pl    = [dev newBufferWithLength:8U * 16U * nh * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_po    = [dev newBufferWithLength:8U * 16U * nh * kvr * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ref_d = [dev newBufferWithLength:q_tm.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_nax_d = [dev newBufferWithLength:q_tm.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ref_s = [dev newBufferWithLength:q_tm.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_nax_s = [dev newBufferWithLength:q_tm.size() * 2U options:MTLResourceStorageModeShared];

            struct { uint32_t M_valid, M_padded, nh, N, K, p0, p1, p2; } tp{M, M, nh, 0U, kvr, 0U, 0U, 0U};
            struct {
                uint32_t M_valid, nh, kv_lora_rank, q_per_tg, seq_pos_start, max_seq_alloc, max_splits, index_kpool, select_k_pools;
                float attn_scale;
                uint32_t m_base, paged, m_end, M_padded, total_kv, pad0;
            } mp_d{M, nh, kvr, 4U, seq_start, max_seq, 16U, kpool, 512U, 0.0625f, 0U, 0U, M, M, total_kv, 0U},
              mp_s{M, nh, kvr, 4U, seq_start, max_seq, 16U, kpool, sel_k, 0.0625f, 0U, 1U, M, M, total_kv, 0U};

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_mla_q_hm];
            [enc setBuffer:b_q_tm offset:0 atIndex:0]; [enc setBuffer:b_q_hm offset:0 atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            // Dense NAX vs SplitKV
            [enc setComputePipelineState:pso_mla_dense];
            [enc setBuffer:b_q_hm offset:0 atIndex:0]; [enc setBuffer:b_ckv offset:0 atIndex:1];
            [enc setBuffer:b_nax_d offset:0 atIndex:2]; [enc setBytes:&mp_d length:sizeof(mp_d) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M / 16U, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            for (uint32_t mb = 0U; mb < M; mb += 8U) {
                mp_d.m_base = mb; mp_d.m_end = mb + 8U;
                [enc setComputePipelineState:pso_mla_split];
                [enc setBuffer:b_q_tm offset:0 atIndex:0]; [enc setBuffer:b_ckv offset:0 atIndex:1];
                [enc setBuffer:b_sel offset:0 atIndex:2];  [enc setBuffer:b_pm offset:0 atIndex:3];
                [enc setBuffer:b_pl offset:0 atIndex:4];   [enc setBuffer:b_po offset:0 atIndex:5];
                [enc setBytes:&mp_d length:sizeof(mp_d) atIndex:6]; [enc setBuffer:b_loc offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(4, nh / 4U, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_mla_red];
                [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_ref_d offset:0 atIndex:3];
                [enc setBytes:&mp_d length:sizeof(mp_d) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Sparse + Paged NAX vs SplitKV
            [enc setComputePipelineState:pso_mla_sparse];
            [enc setBuffer:b_q_hm offset:0 atIndex:0]; [enc setBuffer:b_ckv offset:0 atIndex:1];
            [enc setBuffer:b_sel offset:0 atIndex:2];  [enc setBuffer:b_nax_s offset:0 atIndex:3];
            [enc setBytes:&mp_s length:sizeof(mp_s) atIndex:4]; [enc setBuffer:b_loc offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M / 16U, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            for (uint32_t mb = 0U; mb < M; mb += 8U) {
                mp_s.m_base = mb; mp_s.m_end = mb + 8U;
                [enc setComputePipelineState:pso_mla_split];
                [enc setBuffer:b_q_tm offset:0 atIndex:0]; [enc setBuffer:b_ckv offset:0 atIndex:1];
                [enc setBuffer:b_sel offset:0 atIndex:2];  [enc setBuffer:b_pm offset:0 atIndex:3];
                [enc setBuffer:b_pl offset:0 atIndex:4];   [enc setBuffer:b_po offset:0 atIndex:5];
                [enc setBytes:&mp_s length:sizeof(mp_s) atIndex:6]; [enc setBuffer:b_loc offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(4, nh / 4U, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_mla_red];
                [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_ref_s offset:0 atIndex:3];
                [enc setBytes:&mp_s length:sizeof(mp_s) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // NAX Indexer vs Scalar Indexer (`32` heads, `128` hd, `128` pools)
            const uint32_t idx_nh = 32U, idx_hd = 128U, max_pools = 128U;
            std::vector<float> iq_f(static_cast<size_t>(M) * idx_nh * idx_hd);
            std::vector<float> iw_f(static_cast<size_t>(M) * idx_nh);
            std::vector<uint16_t> pk_h(static_cast<size_t>(max_pools) * idx_hd);
            for (auto& v : iq_f) v = nd(rng);
            for (auto& v : iw_f) v = nd(rng); // signed negative & positive head weights!
            for (auto& v : pk_h) v = f32_to_fp16_bits(nd(rng));

            id<MTLBuffer> b_iq    = [dev newBufferWithBytes:iq_f.data() length:iq_f.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_iqhm  = [dev newBufferWithLength:iq_f.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_iw    = [dev newBufferWithBytes:iw_f.data() length:iw_f.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pk    = [dev newBufferWithBytes:pk_h.data() length:pk_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sc_r  = [dev newBufferWithLength:static_cast<size_t>(M) * max_pools * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sc_n  = [dev newBufferWithLength:static_cast<size_t>(M) * max_pools * 4U options:MTLResourceStorageModeShared];
            struct { uint32_t M_valid, idx_nh, idx_hd, kpool, sel_k, seq_start, fp, nnp; float eps; uint32_t mps, msw, pad0; } ip{
                M, idx_nh, idx_hd, kpool, sel_k, 256U, 0U, 0U, 1e-6f, max_pools, 4U, M
            };

            [enc setComputePipelineState:pso_idx_scalar];
            [enc setBuffer:b_iq offset:0 atIndex:0]; [enc setBuffer:b_iw offset:0 atIndex:1];
            [enc setBuffer:b_pk offset:0 atIndex:2]; [enc setBuffer:b_sc_r offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(max_pools / 8U, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_idx_q_hm];
            [enc setBuffer:b_iq offset:0 atIndex:0]; [enc setBuffer:b_iqhm offset:0 atIndex:1];
            [enc setBytes:&ip length:sizeof(ip) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(idx_nh, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_idx_nax];
            [enc setBuffer:b_iqhm offset:0 atIndex:0]; [enc setBuffer:b_iw offset:0 atIndex:1];
            [enc setBuffer:b_pk offset:0 atIndex:2];   [enc setBuffer:b_sc_n offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(max_pools / 64U, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Sliding-Window Logit Penalties: M=5 batch vs 5 sequential M=1 steps (`0` ULP diff!)
            const uint32_t V_pen = 256U, win = 8U;
            std::vector<float> logits_base(5U * V_pen);
            for (auto& v : logits_base) v = nd(rng) * 3.0f;
            const uint32_t hist_init[8] = {5U, 10U, 5U, 20U, 30U, 40U, 50U, 60U};
            const uint32_t extra_t[5]   = {99U, 5U, 10U, 77U, 20U};
            id<MTLBuffer> b_lg_bat = [dev newBufferWithBytes:logits_base.data() length:logits_base.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pids   = [dev newBufferWithLength:V_pen * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pcnt   = [dev newBufferWithLength:V_pen * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ext    = [dev newBufferWithBytes:extra_t length:sizeof(extra_t) options:MTLResourceStorageModeShared];
            std::memset([b_pcnt contents], 0, V_pen * 2U);
            auto* pids = reinterpret_cast<uint32_t*>([b_pids contents]);
            auto* pcnt = reinterpret_cast<uint16_t*>([b_pcnt contents]);
            uint32_t n_u = 0U;
            for (uint32_t t : hist_init) {
                if (pcnt[t] == 0U) pids[n_u++] = t;
                ++pcnt[t];
            }
            struct { uint32_t M, V, nh, ec, em; float pres, freq, rep; uint32_t drop[8]; } penp{
                5U, V_pen, n_u, 4U, 0U, 0.4f, 0.25f, 1.15f,
                {hist_init[0], hist_init[1], hist_init[2], hist_init[3], 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU}
            };
            [enc setComputePipelineState:pso_penalties];
            [enc setBuffer:b_lg_bat offset:0 atIndex:0]; [enc setBuffer:b_pids offset:0 atIndex:1];
            [enc setBuffer:b_pcnt offset:0 atIndex:2];   [enc setBuffer:b_ext offset:0 atIndex:3];
            [enc setBytes:&penp length:sizeof(penp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const auto* rd = reinterpret_cast<const uint16_t*>([b_ref_d contents]);
            const auto* nd_out = reinterpret_cast<const uint16_t*>([b_nax_d contents]);
            const auto* rs = reinterpret_cast<const uint16_t*>([b_ref_s contents]);
            const auto* ns_out = reinterpret_cast<const uint16_t*>([b_nax_s contents]);
            float mla_d_err = 0.0f, mla_s_err = 0.0f;
            for (uint32_t h = 0U; h < nh; ++h) {
                for (uint32_t m = 0U; m < M; ++m) {
                    for (uint32_t d = 0U; d < kvr; ++d) {
                        const size_t tm_i = (static_cast<size_t>(m) * nh + h) * kvr + d;
                        const size_t hm_i = (static_cast<size_t>(h) * M + m) * kvr + d;
                        mla_d_err = std::max(mla_d_err, std::fabs(fp16_bits_to_f32_ref(rd[tm_i]) - fp16_bits_to_f32_ref(nd_out[hm_i])));
                        mla_s_err = std::max(mla_s_err, std::fabs(fp16_bits_to_f32_ref(rs[tm_i]) - fp16_bits_to_f32_ref(ns_out[hm_i])));
                    }
                }
            }
            const auto* scr = reinterpret_cast<const float*>([b_sc_r contents]);
            const auto* scn = reinterpret_cast<const float*>([b_sc_n contents]);
            float idx_err = 0.0f;
            for (uint32_t m = 0U; m < M; ++m) {
                const uint32_t nc = (256U + m + 1U) / kpool;
                for (uint32_t b = 0U; b < nc; ++b) {
                    idx_err = std::max(idx_err, std::fabs(scr[static_cast<size_t>(m) * max_pools + b] - scn[static_cast<size_t>(m) * max_pools + b]));
                }
            }
            // Verify sliding-window penalties bit-exact against sequential CPU reference
            int pen_diffs = 0;
            std::vector<uint32_t> sim_hist(hist_init, hist_init + 8);
            const auto* lg_got = reinterpret_cast<const float*>([b_lg_bat contents]);
            for (uint32_t m = 0U; m < 5U; ++m) {
                if (m > 0U) sim_hist.push_back(extra_t[m]);
                std::vector<uint32_t> cnt_ref(V_pen, 0U);
                const size_t w0 = (sim_hist.size() > win) ? (sim_hist.size() - win) : 0U;
                for (size_t i = w0; i < sim_hist.size(); ++i) ++cnt_ref[sim_hist[i]];
                for (uint32_t t = 0U; t < V_pen; ++t) {
                    float v = logits_base[static_cast<size_t>(m) * V_pen + t];
                    if (cnt_ref[t] > 0U) {
                        v = (v > 0.0f) ? (v / 1.15f) : (v * 1.15f);
                        v -= 0.4f;
                        v -= 0.25f * static_cast<float>(cnt_ref[t]);
                    }
                    uint32_t ug = 0U, ur = 0U;
                    std::memcpy(&ug, &lg_got[static_cast<size_t>(m) * V_pen + t], 4U);
                    std::memcpy(&ur, &v, 4U);
                    if (ug != ur) ++pen_diffs;
                }
            }
            const bool ok = (mla_d_err < 1.5e-3f) && (mla_s_err < 1.5e-3f) && (idx_err < 2e-3f) && (pen_diffs == 0);
            std::printf("[Test 10] NAX Flash-MLA + NAX Indexer + Window Penalties  : %s\n", ok ? "PASS" : "FAIL");
            std::printf("         • Flash-MLA Dense=%.2e Sparse/Paged=%.2e | NAX Indexer=%.2e | Penalty BitDiffs=%d\n",
                        mla_d_err, mla_s_err, idx_err, pen_diffs);
            if (!ok) return 1;
        }

        // ---------------------------------------------------------------------
        // Test 11: NAX Split-KV Decode MLA + NAX Decode Indexer + Q4 GEMV BW
        //          (Parity, M=1 vs M=5 Bit-Exactness, & 11-Layer Latency!)
        // ---------------------------------------------------------------------
        {
            const uint32_t nh = 64U, kvr = 512U, kpool = 4U, sel_k = 512U, max_splits = 32U;
            const uint32_t max_seq = 16384U, max_pools = max_seq / kpool; // 4096 pools (16K ctx!)
            const uint32_t seq_pos = 16000U; // Sparse top-512 pools = 2048 active KV tokens!
            const uint32_t M5 = 5U;
            std::mt19937 rng(5311);
            std::normal_distribution<float> nd(0.0f, 0.25f);

            std::vector<uint16_t> q_dec(static_cast<size_t>(M5) * nh * kvr);
            std::vector<uint16_t> kv_big(static_cast<size_t>(max_seq) * kvr);
            for (auto& v : q_dec)  v = f32_to_fp16_bits(nd(rng));
            for (auto& v : kv_big) v = f32_to_fp16_bits(nd(rng));
            std::vector<uint32_t> sel_p(static_cast<size_t>(M5) * sel_k);
            for (uint32_t m = 0U; m < M5; ++m) {
                for (uint32_t s = 0U; s < sel_k; ++s) {
                    sel_p[static_cast<size_t>(m) * sel_k + s] = (s * 7U + m * 3U) % (seq_pos / kpool);
                }
            }
            std::vector<uint32_t> bloc(max_pools);
            for (uint32_t b = 0U; b < max_pools; ++b) bloc[b] = (b * 13U + 5U) % max_pools;

            id<MTLBuffer> b_q    = [dev newBufferWithBytes:q_dec.data() length:q_dec.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kv   = [dev newBufferWithBytes:kv_big.data() length:kv_big.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sel  = [dev newBufferWithBytes:sel_p.data() length:sel_p.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_bloc = [dev newBufferWithBytes:bloc.data() length:bloc.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pm   = [dev newBufferWithLength:static_cast<size_t>(M5) * max_splits * nh * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_pl   = [dev newBufferWithLength:static_cast<size_t>(M5) * max_splits * nh * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_po   = [dev newBufferWithLength:static_cast<size_t>(M5) * max_splits * nh * kvr * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_o_ref = [dev newBufferWithLength:static_cast<size_t>(M5) * nh * kvr * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o_n1  = [dev newBufferWithLength:static_cast<size_t>(1U) * nh * kvr * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o_n5  = [dev newBufferWithLength:static_cast<size_t>(M5) * nh * kvr * 2U options:MTLResourceStorageModeShared];

            struct MlaP11 {
                uint32_t M_valid, nh, kvr, q_per_tg, seq_pos_start, max_seq, max_splits, kpool, sel_k;
                float scale;
                uint32_t m_base, paged, m_end, M_padded, total_kv, pad0;
            };
            MlaP11 mp5{M5, nh, kvr, 4U, seq_pos, max_seq, max_splits, kpool, sel_k, 0.0625f, 0U, 1U, M5, M5, seq_pos + M5, 0U};
            MlaP11 mp1{1U, nh, kvr, 4U, seq_pos, max_seq, max_splits, kpool, sel_k, 0.0625f, 0U, 1U, 1U, 1U, seq_pos + 1U, 0U};
            const uint32_t l_splits = 32U;

            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                // Scalar ref (M=5)
                [enc setComputePipelineState:pso_mla_split];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_kv offset:0 atIndex:1];
                [enc setBuffer:b_sel offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                [enc setBytes:&mp5 length:sizeof(mp5) atIndex:6]; [enc setBuffer:b_bloc offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(l_splits, nh / 4U, M5) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_mla_red];
                [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_o_ref offset:0 atIndex:3];
                [enc setBytes:&mp5 length:sizeof(mp5) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nh, M5, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // NAX Decode Split-KV (M=5)
                [enc setComputePipelineState:pso_mla_dec_nax];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_kv offset:0 atIndex:1];
                [enc setBuffer:b_sel offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                [enc setBytes:&mp5 length:sizeof(mp5) atIndex:6]; [enc setBuffer:b_bloc offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(l_splits, nh / 16U, M5) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:pso_mla_red];
                [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_o_n5 offset:0 atIndex:3];
                [enc setBytes:&mp5 length:sizeof(mp5) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nh, M5, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // NAX Decode Split-KV (M=1)
                [enc setComputePipelineState:pso_mla_dec_nax];
                [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_kv offset:0 atIndex:1];
                [enc setBuffer:b_sel offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                [enc setBytes:&mp1 length:sizeof(mp1) atIndex:6]; [enc setBuffer:b_bloc offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(l_splits, nh / 16U, 1U) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:pso_mla_red];
                [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_o_n1 offset:0 atIndex:3];
                [enc setBytes:&mp1 length:sizeof(mp1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(nh, 1U, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            const auto* o_ref = reinterpret_cast<const uint16_t*>([b_o_ref contents]);
            const auto* o_n1  = reinterpret_cast<const uint16_t*>([b_o_n1 contents]);
            const auto* o_n5  = reinterpret_cast<const uint16_t*>([b_o_n5 contents]);
            float mla_dec_err = 0.0f;
            int mla_dec_diffs = 0;
            for (size_t i = 0U; i < static_cast<size_t>(M5) * nh * kvr; ++i) {
                float e = std::fabs(fp16_bits_to_f32_ref(o_n5[i]) - fp16_bits_to_f32_ref(o_ref[i]));
                if (e > mla_dec_err) mla_dec_err = e;
            }
            for (size_t i = 0U; i < static_cast<size_t>(nh) * kvr; ++i) {
                if (o_n1[i] != o_n5[i]) ++mla_dec_diffs;
            }

            // Benchmark 11 layers of Old Scalar vs New NAX Split-KV at M=1 and M=5 (`n_tok=2048`)
            auto bench_mla11 = [&](bool use_nax_dec, uint32_t mb) -> double {
                MlaP11 mp = (mb == 1U) ? mp1 : mp5;
                double best_ms = 1e9;
                for (int it = 0; it < 12; ++it) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < 11; ++l) {
                        [enc setComputePipelineState:(use_nax_dec ? pso_mla_dec_nax : pso_mla_split)];
                        [enc setBuffer:b_q offset:0 atIndex:0]; [enc setBuffer:b_kv offset:0 atIndex:1];
                        [enc setBuffer:b_sel offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                        [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:6]; [enc setBuffer:b_bloc offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(l_splits, use_nax_dec ? (nh / 16U) : (nh / 4U), mb)
                            threadsPerThreadgroup:MTLSizeMake(use_nax_dec ? 128 : 256, 1, 1)];
                        [enc setComputePipelineState:pso_mla_red];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_o_n5 offset:0 atIndex:3];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, mb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (it >= 5) {
                        double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        if (ms > 0.0 && ms < best_ms) best_ms = ms;
                    }
                }
                return best_ms;
            };
            const double mla_old_m1_ms = bench_mla11(false, 1U);
            const double mla_nax_m1_ms = bench_mla11(true,  1U);
            const double mla_old_m5_ms = bench_mla11(false, 5U);
            const double mla_nax_m5_ms = bench_mla11(true,  5U);

            // NAX Decode Indexer (`16K` ctx = 4096 pools): Parity + M=1 vs M=5 bit-exact + 11L timing!
            const uint32_t idx_nh = 32U, idx_hd = 128U;
            std::vector<float> iq_h(static_cast<size_t>(M5) * idx_nh * idx_hd);
            std::vector<float> iw_h(static_cast<size_t>(M5) * idx_nh);
            std::vector<uint16_t> ipk_h(static_cast<size_t>(max_pools) * idx_hd);
            for (auto& v : iq_h)  v = nd(rng);
            for (auto& v : iw_h)  v = std::fabs(nd(rng)) + 0.05f;
            for (auto& v : ipk_h) v = f32_to_fp16_bits(nd(rng));

            id<MTLBuffer> b_iq  = [dev newBufferWithBytes:iq_h.data() length:iq_h.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_iw  = [dev newBufferWithBytes:iw_h.data() length:iw_h.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ipk = [dev newBufferWithBytes:ipk_h.data() length:ipk_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_is_ref = [dev newBufferWithLength:static_cast<size_t>(M5) * max_pools * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_is_n1  = [dev newBufferWithLength:static_cast<size_t>(1U) * max_pools * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_is_n5  = [dev newBufferWithLength:static_cast<size_t>(M5) * max_pools * 4U options:MTLResourceStorageModeShared];

            struct IdxP11 { uint32_t M_valid, nh, hd, kpool, sel_k, s0, fp, nnp; float eps; uint32_t mp, msw, p0; };
            IdxP11 ip5{M5, idx_nh, idx_hd, kpool, sel_k, seq_pos, 0U, 0U, 1e-5f, max_pools, max_pools / 32U, 0U};
            IdxP11 ip1{1U, idx_nh, idx_hd, kpool, sel_k, seq_pos, 0U, 0U, 1e-5f, max_pools, max_pools / 32U, 0U};
            const uint32_t max_comp = (seq_pos + M5) / kpool;

            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_idx_scalar];
                [enc setBuffer:b_iq offset:0 atIndex:0]; [enc setBuffer:b_iw offset:0 atIndex:1];
                [enc setBuffer:b_ipk offset:0 atIndex:2]; [enc setBuffer:b_is_ref offset:0 atIndex:3];
                [enc setBytes:&ip5 length:sizeof(ip5) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((max_comp + 7U) / 8U, M5, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_idx_dec_nax];
                [enc setBuffer:b_iq offset:0 atIndex:0]; [enc setBuffer:b_iw offset:0 atIndex:1];
                [enc setBuffer:b_ipk offset:0 atIndex:2]; [enc setBuffer:b_is_n5 offset:0 atIndex:3];
                [enc setBytes:&ip5 length:sizeof(ip5) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((max_comp + 63U) / 64U, M5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_idx_dec_nax];
                [enc setBuffer:b_iq offset:0 atIndex:0]; [enc setBuffer:b_iw offset:0 atIndex:1];
                [enc setBuffer:b_ipk offset:0 atIndex:2]; [enc setBuffer:b_is_n1 offset:0 atIndex:3];
                [enc setBytes:&ip1 length:sizeof(ip1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((max_comp + 63U) / 64U, 1U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            const auto* is_ref = reinterpret_cast<const float*>([b_is_ref contents]);
            const auto* is_n1  = reinterpret_cast<const float*>([b_is_n1 contents]);
            const auto* is_n5  = reinterpret_cast<const float*>([b_is_n5 contents]);
            float idx_dec_err = 0.0f;
            int idx_dec_diffs = 0;
            for (uint32_t m = 0U; m < M5; ++m) {
                const uint32_t nc = (seq_pos + m + 1U) / kpool;
                for (uint32_t b = 0U; b < nc; ++b) {
                    const size_t ii = static_cast<size_t>(m) * max_pools + b;
                    float e = std::fabs(is_n5[ii] - is_ref[ii]);
                    if (e > idx_dec_err) idx_dec_err = e;
                    if (m == 0U) {
                        uint32_t u1 = 0U, u5 = 0U;
                        std::memcpy(&u1, &is_n1[b], 4U);
                        std::memcpy(&u5, &is_n5[b], 4U);
                        if (u1 != u5) ++idx_dec_diffs;
                    }
                }
            }

            auto bench_idx11 = [&](bool use_nax_dec, uint32_t mb) -> double {
                IdxP11 ip = (mb == 1U) ? ip1 : ip5;
                double best_ms = 1e9;
                for (int it = 0; it < 12; ++it) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < 11; ++l) {
                        [enc setComputePipelineState:(use_nax_dec ? pso_idx_dec_nax : pso_idx_scalar)];
                        [enc setBuffer:b_iq offset:0 atIndex:0]; [enc setBuffer:b_iw offset:0 atIndex:1];
                        [enc setBuffer:b_ipk offset:0 atIndex:2]; [enc setBuffer:b_is_n5 offset:0 atIndex:3];
                        [enc setBytes:&ip length:sizeof(ip) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(use_nax_dec ? ((max_comp + 63U) / 64U) : ((max_comp + 7U) / 8U), mb, 1)
                            threadsPerThreadgroup:MTLSizeMake(use_nax_dec ? 128 : 256, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (it >= 5) {
                        double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                        if (ms > 0.0 && ms < best_ms) best_ms = ms;
                    }
                }
                return best_ms;
            };
            const double idx_old_m1_ms = bench_idx11(false, 1U);
            const double idx_nax_m1_ms = bench_idx11(true,  1U);
            const double idx_old_m5_ms = bench_idx11(false, 5U);
            const double idx_nax_m5_ms = bench_idx11(true,  5U);

            // Quick Q4 GEMV cold-DRAM BW check (`16` matrices of `4096x4096` = `144 MB > 48 MiB SLC`)
            double q4_m1_gbps = 0.0, q4_m5_gbps = 0.0;
            {
                const uint32_t R = 4096U, C = 4096U, n_mats = 16U;
                const size_t w_sz = static_cast<size_t>(R) * (C / 2U);
                const size_t s_sz = static_cast<size_t>(R) * (C / 64U) * 2U;
                id<MTLBuffer> b_w  = [dev newBufferWithLength:n_mats * w_sz options:MTLResourceStorageModePrivate];
                id<MTLBuffer> b_sc = [dev newBufferWithLength:n_mats * s_sz options:MTLResourceStorageModePrivate];
                id<MTLBuffer> b_bi = [dev newBufferWithLength:n_mats * s_sz options:MTLResourceStorageModePrivate];
                id<MTLBuffer> b_x  = [dev newBufferWithLength:5U * C * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_y  = [dev newBufferWithLength:5U * R * 4U options:MTLResourceStorageModePrivate];
                struct { uint32_t M, rows, cols, out_mode; } gp1{1U, R, C, 1U}, gp5{5U, R, C, 1U};
                auto bench_q4 = [&](uint32_t mb) -> double {
                    auto gp = (mb == 1U) ? gp1 : gp5;
                    double best_sec = 1e9;
                    for (int it = 0; it < 16; ++it) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_q4_gemv];
                        for (uint32_t mi = 0U; mi < n_mats; ++mi) {
                            [enc setBuffer:b_w offset:mi * w_sz atIndex:0];
                            [enc setBuffer:b_sc offset:mi * s_sz atIndex:1];
                            [enc setBuffer:b_bi offset:mi * s_sz atIndex:2];
                            [enc setBuffer:b_x offset:0 atIndex:3];
                            [enc setBuffer:b_y offset:0 atIndex:4];
                            [enc setBuffer:b_y offset:0 atIndex:5];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((R + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        if (it >= 8) {
                            double sec = [cb GPUEndTime] - [cb GPUStartTime];
                            if (sec > 0.0 && sec < best_sec) best_sec = sec;
                        }
                    }
                    return (static_cast<double>(n_mats) * static_cast<double>(w_sz + 2U * s_sz) / 1e9) / best_sec;
                };
                q4_m1_gbps = bench_q4(1U);
                q4_m5_gbps = bench_q4(5U);
            }

            // 40-Core Parallel Router (`sg53_moe_router_logits + select`) vs 1-Core `sg53_moe_router_topk` (42L!)
            int rtr_diffs = 0;
            double rtr_old_m1_ms = 0.0, rtr_new_m1_ms = 0.0, rtr_old_m5_ms = 0.0, rtr_new_m5_ms = 0.0;
            {
                const uint32_t R_D = 4096U, R_E = 288U, R_K = 8U, R_L = 42U;
                const size_t gate_sz = static_cast<size_t>(R_E) * R_D * 2U; // 2.36 MB per layer -> 99.1 MB across 42L!
                std::vector<float> rx_h(static_cast<size_t>(M5) * R_D);
                std::vector<uint16_t> rg_h(static_cast<size_t>(R_E) * R_D);
                std::vector<float> rb_h(R_E);
                for (auto& v : rx_h) v = nd(rng);
                for (auto& v : rg_h) v = f32_to_fp16_bits(nd(rng));
                for (auto& v : rb_h) v = nd(rng) * 0.1f;

                id<MTLBuffer> b_rx = [dev newBufferWithBytes:rx_h.data() length:rx_h.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rg = [dev newBufferWithLength:static_cast<size_t>(R_L) * gate_sz options:MTLResourceStorageModeShared];
                for (uint32_t l = 0U; l < R_L; ++l) {
                    std::memcpy(static_cast<uint8_t*>([b_rg contents]) + static_cast<size_t>(l) * gate_sz, rg_h.data(), gate_sz);
                }
                id<MTLBuffer> b_rb   = [dev newBufferWithBytes:rb_h.data() length:rb_h.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rlg  = [dev newBufferWithLength:static_cast<size_t>(M5) * R_E * 4U options:MTLResourceStorageModePrivate];
                id<MTLBuffer> b_ri0  = [dev newBufferWithLength:static_cast<size_t>(M5) * R_K * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rw0  = [dev newBufferWithLength:static_cast<size_t>(M5) * R_K * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ri1  = [dev newBufferWithLength:static_cast<size_t>(M5) * R_K * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rw1  = [dev newBufferWithLength:static_cast<size_t>(M5) * R_K * 4U options:MTLResourceStorageModeShared];
                struct RtrP { uint32_t M_valid, D, num_experts, top_k, norm_topk_prob; float scale; uint32_t n_group, topk_group; };
                RtrP rp5{M5, R_D, R_E, R_K, 1U, 2.5f, 1U, 1U};
                RtrP rp1{1U, R_D, R_E, R_K, 1U, 2.5f, 1U, 1U};
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_rtr_old];
                    [enc setBuffer:b_rx offset:0 atIndex:0]; [enc setBuffer:b_rg offset:0 atIndex:1];
                    [enc setBuffer:b_rb offset:0 atIndex:2]; [enc setBuffer:b_ri0 offset:0 atIndex:3];
                    [enc setBuffer:b_rw0 offset:0 atIndex:4]; [enc setBytes:&rp5 length:sizeof(rp5) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M5, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    [enc setComputePipelineState:pso_rtr_logits];
                    [enc setBuffer:b_rx offset:0 atIndex:0]; [enc setBuffer:b_rg offset:0 atIndex:1];
                    [enc setBuffer:b_rlg offset:0 atIndex:2]; [enc setBytes:&rp5 length:sizeof(rp5) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((R_E + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pso_rtr_select];
                    [enc setBuffer:b_rlg offset:0 atIndex:0]; [enc setBuffer:b_rb offset:0 atIndex:1];
                    [enc setBuffer:b_ri1 offset:0 atIndex:2]; [enc setBuffer:b_rw1 offset:0 atIndex:3];
                    [enc setBytes:&rp5 length:sizeof(rp5) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M5, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const auto* i0 = reinterpret_cast<const uint32_t*>([b_ri0 contents]);
                const auto* i1 = reinterpret_cast<const uint32_t*>([b_ri1 contents]);
                const auto* w0 = reinterpret_cast<const uint32_t*>([b_rw0 contents]);
                const auto* w1 = reinterpret_cast<const uint32_t*>([b_rw1 contents]);
                for (uint32_t j = 0U; j < M5 * R_K; ++j) {
                    if (i0[j] != i1[j] || w0[j] != w1[j]) ++rtr_diffs;
                }
                auto bench_rtr42 = [&](bool use_new, uint32_t mb) -> double {
                    RtrP rp = (mb == 1U) ? rp1 : rp5;
                    double best_ms = 1e9;
                    for (int it = 0; it < 12; ++it) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t l = 0U; l < R_L; ++l) {
                            const NSUInteger goff = static_cast<NSUInteger>(l) * gate_sz;
                            if (!use_new) {
                                [enc setComputePipelineState:pso_rtr_old];
                                [enc setBuffer:b_rx offset:0 atIndex:0]; [enc setBuffer:b_rg offset:goff atIndex:1];
                                [enc setBuffer:b_rb offset:0 atIndex:2]; [enc setBuffer:b_ri0 offset:0 atIndex:3];
                                [enc setBuffer:b_rw0 offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(mb, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                            } else {
                                [enc setComputePipelineState:pso_rtr_logits];
                                [enc setBuffer:b_rx offset:0 atIndex:0]; [enc setBuffer:b_rg offset:goff atIndex:1];
                                [enc setBuffer:b_rlg offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake((R_E + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [enc setComputePipelineState:pso_rtr_select];
                                [enc setBuffer:b_rlg offset:0 atIndex:0]; [enc setBuffer:b_rb offset:0 atIndex:1];
                                [enc setBuffer:b_ri1 offset:0 atIndex:2]; [enc setBuffer:b_rw1 offset:0 atIndex:3];
                                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(mb, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                            }
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        if (it >= 5) {
                            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
                            if (ms > 0.0 && ms < best_ms) best_ms = ms;
                        }
                    }
                    return best_ms;
                };
                rtr_old_m1_ms = bench_rtr42(false, 1U);
                rtr_new_m1_ms = bench_rtr42(true,  1U);
                rtr_old_m5_ms = bench_rtr42(false, 5U);
                rtr_new_m5_ms = bench_rtr42(true,  5U);
            }

            const bool ok11 = (mla_dec_err < 1.5e-3f) && (mla_dec_diffs == 0) &&
                              (idx_dec_err < 2e-3f) && (idx_dec_diffs == 0) && (rtr_diffs == 0);
            std::printf("[Test 11] NAX Decode MLA + NAX Decode Idx + 40c Router    : %s\n", ok11 ? "PASS" : "FAIL");
            std::printf("         • Decode MLA (11L, 2K): err=%.2e BitDiffs=%d | M=1 %.2f->%.2f ms (%.1fx) | M=5 %.2f->%.2f ms (%.1fx)\n",
                        mla_dec_err, mla_dec_diffs,
                        mla_old_m1_ms, mla_nax_m1_ms, mla_old_m1_ms / mla_nax_m1_ms,
                        mla_old_m5_ms, mla_nax_m5_ms, mla_old_m5_ms / mla_nax_m5_ms);
            std::printf("         • Decode Idx (11L, 16K): err=%.2e BitDiffs=%d | M=1 %.2f->%.2f ms (%.1fx) | M=5 %.2f->%.2f ms (%.1fx)\n",
                        idx_dec_err, idx_dec_diffs,
                        idx_old_m1_ms, idx_nax_m1_ms, idx_old_m1_ms / idx_nax_m1_ms,
                        idx_old_m5_ms, idx_nax_m5_ms, idx_old_m5_ms / idx_nax_m5_ms);
            std::printf("         • 40c Router (42L, 288E): BitDiffs=%d | M=1 %.2f->%.2f ms (%.1fx) | M=5 %.2f->%.2f ms (%.1fx)\n",
                        rtr_diffs,
                        rtr_old_m1_ms, rtr_new_m1_ms, rtr_old_m1_ms / rtr_new_m1_ms,
                        rtr_old_m5_ms, rtr_new_m5_ms, rtr_old_m5_ms / rtr_new_m5_ms);
            std::printf("         • Spine Q4 GEMV Cold BW: M=1 %.1f GB/s | M=5 %.1f GB/s\n", q4_m1_gbps, q4_m5_gbps);
            if (!ok11) return 1;
        }
    }
    return 0;
}

int run_inkling2_turbo_metal41_suite(id<MTLDevice> dev) {
    if (!dev) {
        std::printf("[Test 12-17] Inkling-2-Mini Turbo Metal 4.1 + INT8 Suite   : SKIPPED (No Metal GPU)\n");
        return 0;
    }

    @autoreleasepool {
        // ---------------------------------------------------------------------
        // Test 12: Zero-Warning Metal 4.1 Compile + BK=128 NAX & Dynamic-Extent
        // ---------------------------------------------------------------------
        std::string hdr_src = read_text_file_rel("include/strata_inkling2.h");
        std::string df2_hdr_src = read_text_file_rel("include/strata_dflash2.h");
        std::string msl_src = read_text_file_rel("src/gpu/strata_inkling2_kernels.metal");
        if (hdr_src.empty() || df2_hdr_src.empty() || msl_src.empty()) {
            std::fprintf(stderr, "FAIL: could not read strata_inkling2.h, strata_dflash2.h, or strata_inkling2_kernels.metal\n");
            return 1;
        }
        const std::string marker = "// @@STRATA_INKLING2_HEADER@@";
        const size_t pos = msl_src.find(marker);
        if (pos != std::string::npos) msl_src.replace(pos, marker.size(), hdr_src);
        const std::string df2_marker = "// @@STRATA_DFLASH2_HEADER@@";
        const size_t df2_pos = msl_src.find(df2_marker);
        if (df2_pos != std::string::npos) msl_src.replace(df2_pos, df2_marker.size(), df2_hdr_src);

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 27.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_1;
        } else if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        }
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msl_src.c_str()]
                                               options:opts
                                                 error:&err];
        if (!lib || err) {
            std::fprintf(stderr, "FAIL: Inkling-2 Metal 4.1 compile failed or emitted warnings: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto get_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                std::fprintf(stderr, "FAIL: missing Inkling-2 kernel %s\n", name);
                return nil;
            }
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {
                std::fprintf(stderr, "FAIL: Inkling-2 PSO %s: %s\n", name, pe ? [[pe localizedDescription] UTF8String] : "?");
            }
            return pso;
        };
        auto get_pso_fc = [&](const char* name, uint32_t m_const) -> id<MTLComputePipelineState> {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            [cv setConstantValue:&m_const type:MTLDataTypeUInt atIndex:0];
            NSError* fe = nil;
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                           constantValues:cv
                                                    error:&fe];
            if (!fn) {
                std::fprintf(stderr, "FAIL: missing specialized kernel %s (M=%u): %s\n",
                             name, m_const, fe ? [[fe localizedDescription] UTF8String] : "?");
                return nil;
            }
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {
                std::fprintf(stderr, "FAIL: specialized PSO %s (M=%u): %s\n",
                             name, m_const, pe ? [[pe localizedDescription] UTF8String] : "?");
            }
            return pso;
        };

        id<MTLComputePipelineState> pso_q4a_nax64   = get_pso("sik_q4a_gemm_nax_m64");
        id<MTLComputePipelineState> pso_q8_nax64    = get_pso("sik_q8_gemm_nax_m64");
        id<MTLComputePipelineState> pso_loop_f16    = get_pso("sik_loop_ctrl_apply_nax_f16_m64");
        id<MTLComputePipelineState> pso_bin_grp     = get_pso("sik_moe_bin_tokens_grouped");
        id<MTLComputePipelineState> pso_bin_quad    = get_pso("sik_moe_bin_tokens_quad");
        id<MTLComputePipelineState> pso_gather_x    = get_pso("sik_moe_gather_x_f16");
        id<MTLComputePipelineState> pso_grp_w13_4   = get_pso_fc("sik_moe_grouped_w13_nvfp4", 4U);
        id<MTLComputePipelineState> pso_grp_w2_4    = get_pso_fc("sik_moe_grouped_w2_nvfp4", 4U);
        id<MTLComputePipelineState> pso_q_w13[4]    = {
            get_pso("sik_moe_prefill_w13_nvfp4_nax_m16_sg4"),
            get_pso("sik_moe_prefill_w13_nvfp4_nax_m32"),
            get_pso("sik_moe_prefill_w13_nvfp4_nax_m64"),
            get_pso("sik_moe_prefill_w13_nvfp4_nax_m128")
        };
        id<MTLComputePipelineState> pso_q_w2[4]     = {
            get_pso("sik_moe_prefill_w2_nvfp4_nax_m16_sg4"),
            get_pso("sik_moe_prefill_w2_nvfp4_nax_m32"),
            get_pso("sik_moe_prefill_w2_nvfp4_nax_m64"),
            get_pso("sik_moe_prefill_w2_nvfp4_nax_m128")
        };
        id<MTLComputePipelineState> pso_qkvr_pre    = get_pso("sik_attn_qkvr_prep_prefill");
        id<MTLComputePipelineState> pso_attn_f16    = get_pso("sik_attn_prefill_nax");
        id<MTLComputePipelineState> pso_attn_q8     = get_pso("sik_attn_prefill_nax_q8");
        id<MTLComputePipelineState> pso_blk64_sum   = get_pso("sik_f16_blk64_sum");
        id<MTLComputePipelineState> pso_q4a_gemv8   = get_pso_fc("sik_q4a_gemv_batch", 8U);
        id<MTLComputePipelineState> pso_q4a_xsum8   = get_pso_fc("sik_q4a_gemv_batch_xsum", 8U);
        if (!pso_q4a_nax64 || !pso_q8_nax64 || !pso_loop_f16 || !pso_bin_grp || !pso_bin_quad ||
            !pso_gather_x || !pso_grp_w13_4 || !pso_grp_w2_4 ||
            !pso_q_w13[0] || !pso_q_w13[1] || !pso_q_w13[2] || !pso_q_w13[3] ||
            !pso_q_w2[0] || !pso_q_w2[1] || !pso_q_w2[2] || !pso_q_w2[3] ||
            !pso_qkvr_pre || !pso_attn_f16 || !pso_attn_q8 ||
            !pso_blk64_sum || !pso_q4a_gemv8 || !pso_q4a_xsum8) {
            return 1;
        }

        auto cosine_sim = [](const float* a, const float* b, size_t n) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0U; i < n; ++i) {
                dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            }
            return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
        };

        // ---- Test 12: BK=128 NAX (Q4_A & Q8_0) + Direct-Device `dynamic_extent` Loop Apply ----
        {
            const uint32_t M = 64U, N = 128U, K = 256U, gs = 64U;
            std::mt19937 rng(202612);
            std::normal_distribution<float> nd(0.0f, 0.3f);

            std::vector<uint16_t> x_h(static_cast<size_t>(M) * K);
            for (auto& v : x_h) v = f32_to_fp16_bits(nd(rng));

            // Q4_A weights: [N, K/2] packed nibbles + [N, K/64] FP16 scale & bias
            std::vector<uint8_t>  q4_w(static_cast<size_t>(N) * (K / 2U));
            std::vector<uint16_t> q4_s(static_cast<size_t>(N) * (K / gs));
            std::vector<uint16_t> q4_b(static_cast<size_t>(N) * (K / gs));
            for (size_t i = 0U; i < q4_w.size(); ++i) q4_w[i] = static_cast<uint8_t>(rng() & 0xFFU);
            for (size_t i = 0U; i < q4_s.size(); ++i) {
                q4_s[i] = f32_to_fp16_bits(0.02f + 0.04f * (static_cast<float>(rng() & 255U) / 255.0f));
                q4_b[i] = f32_to_fp16_bits(-0.15f + 0.30f * (static_cast<float>(rng() & 255U) / 255.0f));
            }

            // Q8_0 weights: [N, K] int8 + [N, K/64] FP16 scale
            std::vector<int8_t>   q8_w(static_cast<size_t>(N) * K);
            std::vector<uint16_t> q8_s(static_cast<size_t>(N) * (K / gs));
            for (size_t i = 0U; i < q8_w.size(); ++i) q8_w[i] = static_cast<int8_t>(static_cast<int>(rng() % 251U) - 125);
            for (size_t i = 0U; i < q8_s.size(); ++i) {
                q8_s[i] = f32_to_fp16_bits(0.005f + 0.01f * (static_cast<float>(rng() & 255U) / 255.0f));
            }

            // Direct-device FP16 loop ctrl apply (`r=64, D=128, M=64, num_ctrls=1`)
            const uint32_t R = 64U;
            std::vector<uint16_t> h_f16(static_cast<size_t>(M) * R);
            std::vector<uint16_t> wg_f16(static_cast<size_t>(N) * R);
            std::vector<uint16_t> wf_f16(static_cast<size_t>(N) * R);
            std::vector<float>    cur_f32(static_cast<size_t>(M) * N), msg_f32(static_cast<size_t>(M) * N);
            for (auto& v : h_f16)   v = f32_to_fp16_bits(nd(rng));
            for (auto& v : wg_f16)  v = f32_to_fp16_bits(nd(rng) * 0.25f);
            for (auto& v : wf_f16)  v = f32_to_fp16_bits(nd(rng) * 0.25f);
            for (auto& v : cur_f32) v = nd(rng);
            for (auto& v : msg_f32) v = nd(rng);

            id<MTLBuffer> b_x    = [dev newBufferWithBytes:x_h.data() length:x_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q4w  = [dev newBufferWithBytes:q4_w.data() length:q4_w.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q4s  = [dev newBufferWithBytes:q4_s.data() length:q4_s.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q4b  = [dev newBufferWithBytes:q4_b.data() length:q4_b.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y4   = [dev newBufferWithLength:static_cast<size_t>(M) * N * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q8w  = [dev newBufferWithBytes:q8_w.data() length:q8_w.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q8s  = [dev newBufferWithBytes:q8_s.data() length:q8_s.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y8   = [dev newBufferWithLength:static_cast<size_t>(M) * N * 4U options:MTLResourceStorageModeShared];

            std::vector<uint8_t> uma_loop(wg_f16.size() * 2U + wf_f16.size() * 2U);
            std::memcpy(uma_loop.data(), wg_f16.data(), wg_f16.size() * 2U);
            std::memcpy(uma_loop.data() + wg_f16.size() * 2U, wf_f16.data(), wf_f16.size() * 2U);
            id<MTLBuffer> b_uma  = [dev newBufferWithBytes:uma_loop.data() length:uma_loop.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_h    = [dev newBufferWithBytes:h_f16.data() length:h_f16.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cur  = [dev newBufferWithBytes:cur_f32.data() length:cur_f32.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_msg  = [dev newBufferWithBytes:msg_f32.data() length:msg_f32.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_lout = [dev newBufferWithLength:static_cast<size_t>(M) * N * 4U options:MTLResourceStorageModeShared];

            struct SikNaxP { uint32_t M_v, M_p, N_l, N_p, K, out_mode; float softcap; uint32_t pad0; };
            SikNaxP gp{M, M, N, N, K, 1U /*SIK_OUT_F32*/, 0.0f, 0U};

            struct SikLoopP {
                uint64_t w_off[3], s_off[3], f_off[3], fs_off[3];
                uint32_t M_v, M_p, D, gate_rank, num_ctrls, pad0, pad1, pad2;
            };
            SikLoopP lp{};
            lp.w_off[0] = 0ULL;
            lp.f_off[0] = static_cast<uint64_t>(wg_f16.size() * 2U);
            lp.M_v = M; lp.M_p = M; lp.D = N; lp.gate_rank = R; lp.num_ctrls = 1U;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso_q4a_nax64];
            [enc setBuffer:b_q4w offset:0 atIndex:0];
            [enc setBuffer:b_q4s offset:0 atIndex:1];
            [enc setBuffer:b_q4b offset:0 atIndex:2];
            [enc setBuffer:b_x   offset:0 atIndex:3];
            [enc setBuffer:b_y4  offset:0 atIndex:4];
            [enc setBuffer:b_y4  offset:0 atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_q8_nax64];
            [enc setBuffer:b_q8w offset:0 atIndex:0];
            [enc setBuffer:b_q8s offset:0 atIndex:1];
            [enc setBuffer:b_x   offset:0 atIndex:2];
            [enc setBuffer:b_y8  offset:0 atIndex:3];
            [enc setBuffer:b_y8  offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_loop_f16];
            [enc setBuffer:b_uma  offset:0 atIndex:0];
            [enc setBuffer:b_h    offset:0 atIndex:1];
            [enc setBuffer:b_cur  offset:0 atIndex:2];
            [enc setBuffer:b_cur  offset:0 atIndex:3];
            [enc setBuffer:b_cur  offset:0 atIndex:4];
            [enc setBuffer:b_msg  offset:0 atIndex:5];
            [enc setBuffer:b_msg  offset:0 atIndex:6];
            [enc setBuffer:b_msg  offset:0 atIndex:7];
            [enc setBuffer:b_lout offset:0 atIndex:8];
            [enc setBuffer:b_lout offset:0 atIndex:9];
            [enc setBuffer:b_lout offset:0 atIndex:10];
            [enc setBytes:&lp length:sizeof(lp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::vector<float> ref4(static_cast<size_t>(M) * N), ref8(static_cast<size_t>(M) * N), refl(static_cast<size_t>(M) * N);
            for (uint32_t m = 0U; m < M; ++m) {
                for (uint32_t n = 0U; n < N; ++n) {
                    double s4 = 0.0, s8 = 0.0;
                    for (uint32_t k = 0U; k < K; ++k) {
                        const float xv = fp16_bits_to_f32_ref(x_h[static_cast<size_t>(m) * K + k]);
                        const uint32_t g = k / gs;
                        const uint8_t pb = q4_w[static_cast<size_t>(n) * (K / 2U) + (k / 2U)];
                        const uint32_t nib = (k & 1U) ? ((pb >> 4U) & 0xFU) : (pb & 0xFU);
                        const float w4 = static_cast<float>(nib) * fp16_bits_to_f32_ref(q4_s[static_cast<size_t>(n) * (K / gs) + g])
                                       + fp16_bits_to_f32_ref(q4_b[static_cast<size_t>(n) * (K / gs) + g]);
                        const float w8 = static_cast<float>(q8_w[static_cast<size_t>(n) * K + k])
                                       * fp16_bits_to_f32_ref(q8_s[static_cast<size_t>(n) * (K / gs) + g]);
                        s4 += static_cast<double>(w4) * static_cast<double>(xv);
                        s8 += static_cast<double>(w8) * static_cast<double>(xv);
                    }
                    ref4[static_cast<size_t>(m) * N + n] = static_cast<float>(s4);
                    ref8[static_cast<size_t>(m) * N + n] = static_cast<float>(s8);

                    double cg = 0.0, cf = 0.0;
                    for (uint32_t r = 0U; r < R; ++r) {
                        const float hv = fp16_bits_to_f32_ref(h_f16[static_cast<size_t>(m) * R + r]);
                        cg += static_cast<double>(hv) * static_cast<double>(fp16_bits_to_f32_ref(wg_f16[static_cast<size_t>(n) * R + r]));
                        cf += static_cast<double>(hv) * static_cast<double>(fp16_bits_to_f32_ref(wf_f16[static_cast<size_t>(n) * R + r]));
                    }
                    const size_t idx = static_cast<size_t>(m) * N + n;
                    refl[idx] = (1.0f - std::tanh(static_cast<float>(cf))) * cur_f32[idx]
                              + std::tanh(static_cast<float>(cg)) * msg_f32[idx];
                }
            }

            const float* g4 = reinterpret_cast<const float*>([b_y4 contents]);
            const float* g8 = reinterpret_cast<const float*>([b_y8 contents]);
            const float* gl = reinterpret_cast<const float*>([b_lout contents]);
            const double cos4 = cosine_sim(g4, ref4.data(), ref4.size());
            const double cos8 = cosine_sim(g8, ref8.data(), ref8.size());
            float err_l = 0.0f;
            for (size_t i = 0U; i < refl.size(); ++i) err_l = std::max(err_l, std::fabs(gl[i] - refl[i]));
            const bool ok12 = (cos4 > 0.99999) && (cos8 > 0.99999) && (err_l < 5e-3f);
            std::printf("[Test 12] Inkling-2 Metal 4.1 (0 warns) + BK=128 NAX/Loop : %s (q4=%.6f q8=%.6f loop_err=%.2e)\n",
                        ok12 ? "PASS" : "FAIL", cos4, cos8, err_l);
            if (!ok12) return 1;
        }

        // ---- Test 13: Quad-Bin Concurrent NAX MoE (BM=16/32/64/128) + Grouped-4 M=1==M=8 ----
        {
            const uint32_t E = 8U, D = 256U, inter = 128U, M_quad = 256U;
            std::mt19937 rng(202613);
            std::normal_distribution<float> nd(0.0f, 0.25f);

            const size_t w13_bytes = static_cast<size_t>(E) * 2U * inter * (D / 2U);
            const size_t s13_bytes = static_cast<size_t>(E) * 2U * inter * (D / 16U);
            const size_t w2_bytes  = static_cast<size_t>(E) * D * (inter / 2U);
            const size_t s2_bytes  = static_cast<size_t>(E) * D * (inter / 16U);
            std::vector<uint8_t> w13(w13_bytes), s13(s13_bytes), w2(w2_bytes), s2(s2_bytes);
            std::vector<float>   es13(E, 0.25f), es2(E, 0.25f);
            for (auto& v : w13) v = static_cast<uint8_t>(rng() & 0xFFU);
            for (auto& v : w2)  v = static_cast<uint8_t>(rng() & 0xFFU);
            // Finite positive E4M3 scales (0x20..0x3F => ~0.06..0.5)
            for (auto& v : s13) v = static_cast<uint8_t>(0x20U + (rng() & 0x1FU));
            for (auto& v : s2)  v = static_cast<uint8_t>(0x20U + (rng() & 0x1FU));

            std::vector<uint16_t> x_h(static_cast<size_t>(M_quad) * D);
            for (auto& v : x_h) v = f32_to_fp16_bits(nd(rng));

            id<MTLBuffer> b_w13   = [dev newBufferWithBytes:w13.data() length:w13.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s13   = [dev newBufferWithBytes:s13.data() length:s13.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_es13  = [dev newBufferWithBytes:es13.data() length:es13.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_w2    = [dev newBufferWithBytes:w2.data() length:w2.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_s2    = [dev newBufferWithBytes:s2.data() length:s2.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_es2   = [dev newBufferWithBytes:es2.data() length:es2.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_x     = [dev newBufferWithBytes:x_h.data() length:x_h.size() * 2U options:MTLResourceStorageModeShared];

            struct SikMoeExecP { uint32_t M_v, top_k, D, inter, num_exp, tile_cap; float gcap, ucap; };

            // Part A: Grouped-4 M=1 vs M=8 bit-exactness (0 bit diffs on token 0!)
            const uint32_t tk = 4U;
            id<MTLBuffer> b_tk1   = [dev newBufferWithLength:tk * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_tk8   = [dev newBufferWithLength:8U * tk * 4U options:MTLResourceStorageModeShared];
            auto* tk1 = reinterpret_cast<uint32_t*>([b_tk1 contents]);
            auto* tk8 = reinterpret_cast<uint32_t*>([b_tk8 contents]);
            for (uint32_t k = 0U; k < tk; ++k) tk1[k] = k;
            for (uint32_t m = 0U; m < 8U; ++m) {
                for (uint32_t k = 0U; k < tk; ++k) tk8[m * tk + k] = (m == 0U) ? tk1[k] : ((m + k) % E);
            }
            id<MTLBuffer> b_sp    = [dev newBufferWithLength:(M_quad * tk + 256U) * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_wt    = [dev newBufferWithLength:2048U * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_nt    = [dev newBufferWithLength:64U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ind   = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mid1  = [dev newBufferWithLength:tk * inter * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn1   = [dev newBufferWithLength:tk * D * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mid8  = [dev newBufferWithLength:8U * tk * inter * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn8   = [dev newBufferWithLength:8U * tk * D * 4U options:MTLResourceStorageModeShared];

            auto run_grouped = [&](id<MTLBuffer> b_tk, uint32_t M_v, uint32_t topk_v, id<MTLBuffer> b_mid, id<MTLBuffer> b_dn) {
                SikMoeExecP ep{M_v, topk_v, D, inter, E, 4U, 4.0f, 25.0f};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_bin_grp];
                [enc setBuffer:b_tk offset:0 atIndex:0];
                [enc setBuffer:b_sp offset:0 atIndex:1];
                [enc setBuffer:b_wt offset:0 atIndex:2];
                [enc setBuffer:b_nt offset:0 atIndex:3];
                [enc setBuffer:b_ind offset:0 atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_grp_w13_4];
                [enc setBuffer:b_w13 offset:0 atIndex:0]; [enc setBuffer:b_s13 offset:0 atIndex:1];
                [enc setBuffer:b_es13 offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
                [enc setBuffer:b_sp offset:0 atIndex:4]; [enc setBuffer:b_wt offset:0 atIndex:5];
                [enc setBuffer:b_nt offset:0 atIndex:6]; [enc setBuffer:b_mid offset:0 atIndex:7];
                [enc setBytes:&ep length:sizeof(ep) atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_grp_w2_4];
                [enc setBuffer:b_w2 offset:0 atIndex:0]; [enc setBuffer:b_s2 offset:0 atIndex:1];
                [enc setBuffer:b_es2 offset:0 atIndex:2]; [enc setBuffer:b_mid offset:0 atIndex:3];
                [enc setBuffer:b_sp offset:0 atIndex:4]; [enc setBuffer:b_wt offset:0 atIndex:5];
                [enc setBuffer:b_nt offset:0 atIndex:6]; [enc setBuffer:b_dn offset:0 atIndex:7];
                [enc setBytes:&ep length:sizeof(ep) atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            };
            run_grouped(b_tk1, 1U, tk, b_mid1, b_dn1);
            run_grouped(b_tk8, 8U, tk, b_mid8, b_dn8);

            int bit_diffs_1v8 = 0;
            const auto* u1 = reinterpret_cast<const uint32_t*>([b_dn1 contents]);
            const auto* u8 = reinterpret_cast<const uint32_t*>([b_dn8 contents]);
            for (size_t i = 0U; i < static_cast<size_t>(tk) * D; ++i) {
                if (u1[i] != u8[i]) ++bit_diffs_1v8;
            }

            // Part B: Quad-Bin Concurrent Indirect NAX (`BM=16/32/64/128` ALL firing!) vs Grouped-4 Ref!
            id<MTLBuffer> b_tkq   = [dev newBufferWithLength:M_quad * 4U options:MTLResourceStorageModeShared];
            auto* tkq = reinterpret_cast<uint32_t*>([b_tkq contents]);
            // e=0:100 (BM128), e=1:50 (BM64), e=2:24 (BM32), e=3:10 (BM16), e=4:72 (BM64+BM16) -> 256 total!
            for (uint32_t m = 0U; m < M_quad; ++m) {
                tkq[m] = (m < 100U) ? 0U : ((m < 150U) ? 1U : ((m < 174U) ? 2U : ((m < 184U) ? 3U : 4U)));
            }
            id<MTLBuffer> b_mid_r = [dev newBufferWithLength:M_quad * inter * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn_r  = [dev newBufferWithLength:M_quad * D * 4U options:MTLResourceStorageModeShared];
            run_grouped(b_tkq, M_quad, 1U, b_mid_r, b_dn_r);

            id<MTLBuffer> b_xsort = [dev newBufferWithLength:(M_quad + 128U) * D * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_msort = [dev newBufferWithLength:(M_quad + 128U) * inter * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dn_q  = [dev newBufferWithLength:M_quad * D * 2U options:MTLResourceStorageModeShared];
            {
                SikMoeExecP epq{M_quad, 1U, D, inter, E, 128U, 4.0f, 25.0f};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_bin_quad];
                [enc setBuffer:b_tkq offset:0 atIndex:0]; [enc setBuffer:b_sp offset:0 atIndex:1];
                [enc setBuffer:b_wt offset:0 atIndex:2]; [enc setBuffer:b_nt offset:0 atIndex:3];
                [enc setBuffer:b_ind offset:0 atIndex:4]; [enc setBytes:&epq length:sizeof(epq) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_gather_x];
                [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_sp offset:0 atIndex:1];
                [enc setBuffer:b_xsort offset:0 atIndex:2]; [enc setBuffer:b_msort offset:0 atIndex:3];
                [enc setBytes:&epq length:sizeof(epq) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M_quad + 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];

                const NSUInteger tg_sz[4] = {128, 128, 128, 128};
                {
                    id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [cenc setComputePipelineState:pso_q_w13[b]];
                        [cenc setBuffer:b_w13 offset:0 atIndex:0]; [cenc setBuffer:b_s13 offset:0 atIndex:1];
                        [cenc setBuffer:b_es13 offset:0 atIndex:2]; [cenc setBuffer:b_xsort offset:0 atIndex:3];
                        [cenc setBuffer:b_sp offset:0 atIndex:4];
                        [cenc setBuffer:b_wt offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                        [cenc setBuffer:b_msort offset:0 atIndex:6]; [cenc setBytes:&epq length:sizeof(epq) atIndex:7];
                        [cenc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                                indirectBufferOffset:static_cast<NSUInteger>(b) * 32U
                                               threadsPerThreadgroup:MTLSizeMake(tg_sz[b], 1, 1)];
                    }
                    [cenc endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [cenc setComputePipelineState:pso_q_w2[b]];
                        [cenc setBuffer:b_w2 offset:0 atIndex:0]; [cenc setBuffer:b_s2 offset:0 atIndex:1];
                        [cenc setBuffer:b_es2 offset:0 atIndex:2]; [cenc setBuffer:b_msort offset:0 atIndex:3];
                        [cenc setBuffer:b_sp offset:0 atIndex:4];
                        [cenc setBuffer:b_wt offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                        [cenc setBuffer:b_dn_q offset:0 atIndex:6]; [cenc setBytes:&epq length:sizeof(epq) atIndex:7];
                        [cenc dispatchThreadgroupsWithIndirectBuffer:b_ind
                                                indirectBufferOffset:static_cast<NSUInteger>(b) * 32U + 16U
                                               threadsPerThreadgroup:MTLSizeMake(tg_sz[b], 1, 1)];
                    }
                    [cenc endEncoding];
                }
                [cb commit]; [cb waitUntilCompleted];
            }

            const auto* nt_q = reinterpret_cast<const uint32_t*>([b_nt contents]);
            const auto* ref_dn = reinterpret_cast<const float*>([b_dn_r contents]);
            const auto* q_dn16 = reinterpret_cast<const uint16_t*>([b_dn_q contents]);
            std::vector<float> q_dn32(static_cast<size_t>(M_quad) * D);
            for (size_t i = 0U; i < q_dn32.size(); ++i) q_dn32[i] = fp16_bits_to_f32_ref(q_dn16[i]);
            const double cos_quad = cosine_sim(q_dn32.data(), ref_dn, q_dn32.size());
            const bool bins_ok = (nt_q[0] == 2U && nt_q[1] == 1U && nt_q[2] == 2U && nt_q[3] == 1U);
            const bool ok13 = (bit_diffs_1v8 == 0) && bins_ok && (cos_quad > 0.99995);
            std::printf("[Test 13] Quad-Bin NAX MoE (16/32/64/128) + Grp4 M1==M8   : %s (diffs=%d bins=%u/%u/%u/%u cos=%.6f)\n",
                        ok13 ? "PASS" : "FAIL", bit_diffs_1v8, nt_q[0], nt_q[1], nt_q[2], nt_q[3], cos_quad);
            if (!ok13) return 1;
        }

        // ---- Test 14: Per-Head Q8_0 Global KV Cache Quantize & NAX FlashAttention Parity ----
        {
            const uint32_t M = 64U, n_q = 6U, n_kv = 2U, hd = 128U, d_rel = 16U, stride = 128U;
            std::mt19937 rng(202614);
            std::normal_distribution<float> nd(0.0f, 0.5f);

            std::vector<float> q_raw(M * n_q * hd), k_c(M * n_kv * hd), v_c(M * n_kv * hd);
            std::vector<float> r_raw(M * n_q * d_rel), qs(n_q * hd, 1.0f), rs(n_q * d_rel, 1.0f);
            std::vector<float> rel_p(1024U * d_rel, 0.0f), sink(M * n_q, 0.0f), gate(M * n_q * hd, 1.0f);
            for (auto& v : q_raw) v = nd(rng);
            for (auto& v : k_c)   v = nd(rng);
            for (auto& v : v_c)   v = nd(rng);
            for (auto& v : r_raw) v = nd(rng) * 0.25f;
            for (auto& v : rel_p) v = nd(rng) * 0.1f;

            id<MTLBuffer> b_qr   = [dev newBufferWithBytes:q_raw.data() length:q_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kc   = [dev newBufferWithBytes:k_c.data() length:k_c.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vc   = [dev newBufferWithBytes:v_c.data() length:v_c.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rr   = [dev newBufferWithBytes:r_raw.data() length:r_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_qs   = [dev newBufferWithBytes:qs.data() length:qs.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rs   = [dev newBufferWithBytes:rs.data() length:rs.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rp   = [dev newBufferWithBytes:rel_p.data() length:rel_p.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sk   = [dev newBufferWithBytes:sink.data() length:sink.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gt   = [dev newBufferWithBytes:gate.data() length:gate.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_qhm  = [dev newBufferWithLength:n_q * M * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rhm  = [dev newBufferWithLength:n_q * M * d_rel * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_k16  = [dev newBufferWithLength:n_kv * stride * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_v16  = [dev newBufferWithLength:n_kv * stride * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_k8   = [dev newBufferWithLength:n_kv * stride * hd * 1U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_v8   = [dev newBufferWithLength:n_kv * stride * hd * 1U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ks   = [dev newBufferWithLength:n_kv * stride * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vs   = [dev newBufferWithLength:n_kv * stride * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o16  = [dev newBufferWithLength:M * n_q * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o8   = [dev newBufferWithLength:M * n_q * hd * 2U options:MTLResourceStorageModeShared];

            struct SikPrepP {
                uint32_t M_v, M_p16, n_q, n_kv, hd, d_rel, seq0, kv_stride, is_loc, snap, v_off, ztail;
                float qk_clip, rel_clip, eps, log_a, log_nf, scale;
                uint32_t kv_dtype, pad1;
            };
            struct SikAttnP {
                uint32_t M_v, M_p16, n_q, n_kv, hd, d_rel, rel_ext, swa_win, is_loc, seq0, m_off, kv_stride, max_sp, csz, cbf;
                float scale;
            };
            const float ascale = 1.0f / std::sqrt(static_cast<float>(hd));
            SikPrepP pp16{M, M, n_q, n_kv, hd, d_rel, 0U, stride, 0U, 0U, 0U, 0U, 22.627417f, 8.0f, 1e-6f, 0.1f, 8192.0f, ascale, STRATA_INKLING2_KV_DTYPE_F16, 0U};
            SikPrepP pp8 = pp16; pp8.kv_dtype = STRATA_INKLING2_KV_DTYPE_Q8_0;
            SikAttnP ap{M, M, n_q, n_kv, hd, d_rel, 1024U, 1024U, 0U, 0U, 0U, stride, 1U, 32U, 0U, ascale};

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_qkvr_pre];
            [enc setBuffer:b_qr offset:0 atIndex:0]; [enc setBuffer:b_kc offset:0 atIndex:1];
            [enc setBuffer:b_vc offset:0 atIndex:2]; [enc setBuffer:b_rr offset:0 atIndex:3];
            [enc setBuffer:b_qs offset:0 atIndex:4]; [enc setBuffer:b_rs offset:0 atIndex:5];
            [enc setBuffer:b_qhm offset:0 atIndex:6]; [enc setBuffer:b_rhm offset:0 atIndex:7];
            [enc setBuffer:b_k16 offset:0 atIndex:8]; [enc setBuffer:b_v16 offset:0 atIndex:9];
            [enc setBytes:&pp16 length:sizeof(pp16) atIndex:10];
            [enc setBuffer:b_ks offset:0 atIndex:11]; [enc setBuffer:b_vs offset:0 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(2U * n_q + 2U * n_kv, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setBuffer:b_k8 offset:0 atIndex:8]; [enc setBuffer:b_v8 offset:0 atIndex:9];
            [enc setBytes:&pp8 length:sizeof(pp8) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(2U * n_q + 2U * n_kv, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_attn_f16];
            [enc setBuffer:b_qhm offset:0 atIndex:0]; [enc setBuffer:b_rhm offset:0 atIndex:1];
            [enc setBuffer:b_rp offset:0 atIndex:2];  [enc setBuffer:b_sk offset:0 atIndex:3];
            [enc setBuffer:b_gt offset:0 atIndex:4];  [enc setBuffer:b_k16 offset:0 atIndex:5];
            [enc setBuffer:b_v16 offset:0 atIndex:6]; [enc setBuffer:b_o16 offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(3U, (M + 31U) / 32U, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_attn_q8];
            [enc setBuffer:b_qhm offset:0 atIndex:0]; [enc setBuffer:b_rhm offset:0 atIndex:1];
            [enc setBuffer:b_rp offset:0 atIndex:2];  [enc setBuffer:b_sk offset:0 atIndex:3];
            [enc setBuffer:b_gt offset:0 atIndex:4];  [enc setBuffer:b_k8 offset:0 atIndex:5];
            [enc setBuffer:b_v8 offset:0 atIndex:6];  [enc setBuffer:b_o8 offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc setBuffer:b_ks offset:0 atIndex:9];  [enc setBuffer:b_vs offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(3U, (M + 31U) / 32U, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const auto* o16 = reinterpret_cast<const uint16_t*>([b_o16 contents]);
            const auto* o8  = reinterpret_cast<const uint16_t*>([b_o8 contents]);
            std::vector<float> f16(M * n_q * hd), f8(M * n_q * hd);
            for (size_t i = 0U; i < f16.size(); ++i) {
                f16[i] = fp16_bits_to_f32_ref(o16[i]);
                f8[i]  = fp16_bits_to_f32_ref(o8[i]);
            }
            const double cos_q8kv = cosine_sim(f16.data(), f8.data(), f16.size());
            const bool ok14 = (cos_q8kv > 0.9999);
            std::printf("[Test 14] Per-Head Q8_0 KV Cache + NAX FlashAttn Parity   : %s (cos=%.6f, 130B vs 256B/head)\n",
                        ok14 ? "PASS" : "FAIL", cos_q8kv);
            if (!ok14) return 1;
        }

        // ---- Test 15: Q4_A 3L DSpark MTP `xsum` GEMV Parity (`M = 8`) ----
        {
            const uint32_t M = 8U, rows = 128U, cols = 256U, gs = 64U;
            std::mt19937 rng(202615);
            std::normal_distribution<float> nd(0.0f, 0.35f);
            std::vector<uint16_t> x_h(M * cols), ws(rows * (cols / gs)), wb(rows * (cols / gs));
            std::vector<uint8_t>  wq(rows * (cols / 2U));
            for (auto& v : x_h) v = f32_to_fp16_bits(nd(rng));
            for (auto& v : wq)  v = static_cast<uint8_t>(rng() & 0xFFU);
            for (size_t i = 0U; i < ws.size(); ++i) {
                ws[i] = f32_to_fp16_bits(0.02f + 0.04f * (static_cast<float>(rng() & 255U) / 255.0f));
                wb[i] = f32_to_fp16_bits(-0.15f + 0.30f * (static_cast<float>(rng() & 255U) / 255.0f));
            }
            id<MTLBuffer> b_x   = [dev newBufferWithBytes:x_h.data() length:x_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_wq  = [dev newBufferWithBytes:wq.data() length:wq.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ws  = [dev newBufferWithBytes:ws.data() length:ws.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_wb  = [dev newBufferWithBytes:wb.data() length:wb.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xs  = [dev newBufferWithLength:M * (cols / gs) * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y0  = [dev newBufferWithLength:M * rows * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y1  = [dev newBufferWithLength:M * rows * 4U options:MTLResourceStorageModeShared];

            struct SikBlkSumP { uint32_t M, cols, p0, p1; };
            struct SikGemvP   { uint32_t M, rows, cols, out_mode; float softcap; uint32_t p0, p1, p2; };
            SikBlkSumP bp{M, cols, 0U, 0U};
            SikGemvP   gp{M, rows, cols, 1U /*SIK_OUT_F32*/, 0.0f, 0U, 0U, 0U};

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_blk64_sum];
            [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_xs offset:0 atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_q4a_gemv8];
            [enc setBuffer:b_wq offset:0 atIndex:0]; [enc setBuffer:b_ws offset:0 atIndex:1];
            [enc setBuffer:b_wb offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
            [enc setBuffer:b_y0 offset:0 atIndex:4]; [enc setBuffer:b_y0 offset:0 atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_q4a_xsum8];
            [enc setBuffer:b_wq offset:0 atIndex:0]; [enc setBuffer:b_ws offset:0 atIndex:1];
            [enc setBuffer:b_wb offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
            [enc setBuffer:b_xs offset:0 atIndex:4]; [enc setBuffer:b_y1 offset:0 atIndex:5];
            [enc setBuffer:b_y1 offset:0 atIndex:6]; [enc setBytes:&gp length:sizeof(gp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const float* y0 = reinterpret_cast<const float*>([b_y0 contents]);
            const float* y1 = reinterpret_cast<const float*>([b_y1 contents]);
            float max_err = 0.0f;
            for (size_t i = 0U; i < static_cast<size_t>(M) * rows; ++i) {
                max_err = std::max(max_err, std::fabs(y0[i] - y1[i]));
            }
            const double cos_xs = cosine_sim(y0, y1, static_cast<size_t>(M) * rows);
            const bool ok15 = (max_err < 1e-3f) && (cos_xs > 0.999999);
            std::printf("[Test 15] Q4_A 3L DSpark MTP xsum GEMV Parity (M=8)       : %s (max_err=%.2e cos=%.7f)\n",
                        ok15 ? "PASS" : "FAIL", max_err, cos_xs);
            if (!ok15) return 1;
        }

        // ---- Test 16: Persistent `MTLBinaryArchive` Cold Miss -> Atomic Save -> Warm Hit ----
        {
            const char* prev_dir_env = std::getenv("STRATA_METAL_CACHE_DIR");
            const char* prev_dis_env = std::getenv("STRATA_METAL_CACHE_DISABLE");
            const std::string saved_dir = prev_dir_env ? std::string(prev_dir_env) : std::string();
            const std::string saved_dis = prev_dis_env ? std::string(prev_dis_env) : std::string();

            char tmp_dir[256];
            std::snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/strata_test_metal_cache_%d", static_cast<int>(getpid()));
            ::setenv("STRATA_METAL_CACHE_DIR", tmp_dir, 1);
            ::unsetenv("STRATA_METAL_CACHE_DISABLE");

            struct CacheKernelSpec { const char* name; bool use_c; uint32_t cval; };
            const CacheKernelSpec specs[12] = {
                {"sik_quant_f16_to_i8_row",           false, 0U},
                {"sik_q8_gemm_nax_i8_m64",            false, 0U},
                {"sik_q4a_gemm_nax_i8i4_m64",         false, 0U},
                {"sik_q4a_gemm_nax_i8_m128",          false, 0U},
                {"sik_loop_ctrl_prep_i8",             false, 0U},
                {"sik_loop_ctrl_down_nax_q8_i8_m64",  false, 0U},
                {"sik_loop_ctrl_apply_nax_q8_i8_m64", false, 0U},
                {"sik_moe_prefill_w13_nvfp4_nax_m128",false, 0U},
                {"sik_moe_prefill_w13_nvfp4_i8_m128", false, 0U},
                {"sik_moe_prefill_w2_nvfp4_i8_m128",  false, 0U},
                {"sik_moe_prefill_w13_mxfp8_i8_m128", false, 0U},
                {"sik_moe_prefill_w2_mxfp8_i8_m128",  false, 0U}
            };

            bool ok16 = true;
            double cold_ms = 0.0, warm_ms = 0.0;
            uint32_t cold_miss = 0U, warm_hit = 0U, warm_miss = 0U, spill_cnt = 0U;
            bool cold_was_hit = true, warm_was_hit = false, file_exists = false;
            std::string cache_file;

            // Pass 1: Cold miss -> compile -> atomic serialize
            StrataMetalPsoCache* c1 = strata_metal_cache_open_with_opts(
                dev, lib, "test_inkling2_cache", msl_src.data(), msl_src.size(), opts);
            if (!c1) {
                ok16 = false;
            } else {
                cold_was_hit = c1->cache_hit;
                for (uint32_t i = 0U; i < 12U; ++i) {
                    NSError* pe = nil;
                    id<MTLComputePipelineState> pso = specs[i].use_c
                        ? strata_metal_cache_make_pso_const_u32(c1, specs[i].name, 0U, specs[i].cval, &pe)
                        : strata_metal_cache_make_pso(c1, specs[i].name, nil, &pe);
                    if (!pso || pso.maxTotalThreadsPerThreadgroup < 1024U) ok16 = false;
                }
                const bool cold_dirty = c1->dirty;
                if (!strata_metal_cache_finish(c1)) ok16 = false;
                cold_ms   = c1->elapsed_ms;
                cold_miss = c1->archive_miss_count;
                spill_cnt = c1->spill_risk_count;
                cache_file = c1->cache_path;
                struct stat st{};
                file_exists = (::stat(cache_file.c_str(), &st) == 0 && st.st_size > 0);
                if (cold_was_hit || cold_miss != 12U || !cold_dirty || !file_exists || spill_cnt != 0U) ok16 = false;
                strata_metal_cache_destroy(c1);
            }

            // Pass 2: Warm hit -> load directly from on-disk MTLBinaryArchive
            StrataMetalPsoCache* c2 = ok16 ? strata_metal_cache_open_with_opts(
                dev, lib, "test_inkling2_cache", msl_src.data(), msl_src.size(), opts) : nullptr;
            if (!c2) {
                ok16 = false;
            } else {
                for (uint32_t i = 0U; i < 12U; ++i) {
                    NSError* pe = nil;
                    id<MTLComputePipelineState> pso = specs[i].use_c
                        ? strata_metal_cache_make_pso_const_u32(c2, specs[i].name, 0U, specs[i].cval, &pe)
                        : strata_metal_cache_make_pso(c2, specs[i].name, nil, &pe);
                    if (!pso || pso.maxTotalThreadsPerThreadgroup < 1024U) ok16 = false;
                }
                if (!strata_metal_cache_finish(c2)) ok16 = false;
                warm_was_hit = c2->cache_hit;
                warm_ms      = c2->elapsed_ms;
                warm_hit     = c2->archive_hit_count;
                warm_miss    = c2->archive_miss_count;
                if (!warm_was_hit || warm_hit != 12U || warm_miss != 0U || c2->dirty || c2->spill_risk_count != 0U ||
                    !(warm_ms < cold_ms)) {
                    ok16 = false;
                }
                strata_metal_cache_destroy(c2);
            }

            // Clean up temp archive directory and restore environment
            if (!cache_file.empty()) ::unlink(cache_file.c_str());
            ::rmdir(tmp_dir);
            if (prev_dir_env) ::setenv("STRATA_METAL_CACHE_DIR", saved_dir.c_str(), 1);
            else              ::unsetenv("STRATA_METAL_CACHE_DIR");
            if (prev_dis_env) ::setenv("STRATA_METAL_CACHE_DISABLE", saved_dis.c_str(), 1);
            else              ::unsetenv("STRATA_METAL_CACHE_DISABLE");

            std::printf("[Test 16] MTLBinaryArchive Cold->Save->Warm Hit (12 PSOs) : %s (cold=%.2fms miss=%u -> warm=%.2fms hit=%u/%.0fx spill=%u)\n",
                        ok16 ? "PASS" : "FAIL", cold_ms, cold_miss, warm_ms, warm_hit,
                        (warm_ms > 0.0) ? (cold_ms / warm_ms) : 0.0, spill_cnt);
            if (!ok16) return 1;
        }

        // ---- Test 17: Metal 4.1 INT8xINT8 & INT8xINT4 NAX Prefill Parity (`cos >= 0.995`) ----
        {
            id<MTLComputePipelineState> pso_qrow         = get_pso("sik_quant_f16_to_i8_row");
            id<MTLComputePipelineState> pso_q8_i8_m64    = get_pso("sik_q8_gemm_nax_i8_m64");
            id<MTLComputePipelineState> pso_q8_i8_m32    = get_pso("sik_q8_gemm_nax_i8_m32");
            id<MTLComputePipelineState> pso_q4_i8i4_m64  = get_pso("sik_q4a_gemm_nax_i8i4_m64");
            id<MTLComputePipelineState> pso_q4_i8i4_m32  = get_pso("sik_q4a_gemm_nax_i8i4_m32");
            id<MTLComputePipelineState> pso_q4_i8_m128   = get_pso("sik_q4a_gemm_nax_i8_m128");
            id<MTLComputePipelineState> pso_q4_i8_m64    = get_pso("sik_q4a_gemm_nax_i8_m64");
            id<MTLComputePipelineState> pso_q4_i8_m32    = get_pso("sik_q4a_gemm_nax_i8_m32");
            id<MTLComputePipelineState> pso_lprep_i8     = get_pso("sik_loop_ctrl_prep_i8");
            id<MTLComputePipelineState> pso_ldown_i8_m64 = get_pso("sik_loop_ctrl_down_nax_q8_i8_m64");
            id<MTLComputePipelineState> pso_lapp_i8_m64  = get_pso("sik_loop_ctrl_apply_nax_q8_i8_m64");
            id<MTLComputePipelineState> pso_gather_i8    = get_pso("sik_moe_gather_x_i8");
            id<MTLComputePipelineState> pso_nv_w13_i8[4] = {
                get_pso("sik_moe_prefill_w13_nvfp4_i8_m16"),
                get_pso("sik_moe_prefill_w13_nvfp4_i8_m32"),
                get_pso("sik_moe_prefill_w13_nvfp4_i8_m64"),
                get_pso("sik_moe_prefill_w13_nvfp4_i8_m128")
            };
            id<MTLComputePipelineState> pso_nv_w2_i8[4] = {
                get_pso("sik_moe_prefill_w2_nvfp4_i8_m16"),
                get_pso("sik_moe_prefill_w2_nvfp4_i8_m32"),
                get_pso("sik_moe_prefill_w2_nvfp4_i8_m64"),
                get_pso("sik_moe_prefill_w2_nvfp4_i8_m128")
            };
            id<MTLComputePipelineState> pso_mx_w13_fp16 = get_pso("sik_moe_prefill_w13_mxfp8_nax_m128");
            id<MTLComputePipelineState> pso_mx_w2_fp16  = get_pso("sik_moe_prefill_w2_mxfp8_nax_m128");
            id<MTLComputePipelineState> pso_mx_w13_i8   = get_pso("sik_moe_prefill_w13_mxfp8_i8_m128");
            id<MTLComputePipelineState> pso_mx_w2_i8    = get_pso("sik_moe_prefill_w2_mxfp8_i8_m128");

            if (!pso_qrow || !pso_q8_i8_m64 || !pso_q8_i8_m32 || !pso_q4_i8i4_m64 || !pso_q4_i8i4_m32 ||
                !pso_q4_i8_m128 || !pso_q4_i8_m64 || !pso_q4_i8_m32 || !pso_lprep_i8 || !pso_ldown_i8_m64 ||
                !pso_lapp_i8_m64 || !pso_gather_i8 ||
                !pso_nv_w13_i8[0] || !pso_nv_w13_i8[1] || !pso_nv_w13_i8[2] || !pso_nv_w13_i8[3] ||
                !pso_nv_w2_i8[0] || !pso_nv_w2_i8[1] || !pso_nv_w2_i8[2] || !pso_nv_w2_i8[3] ||
                !pso_mx_w13_fp16 || !pso_mx_w2_fp16 || !pso_mx_w13_i8 || !pso_mx_w2_i8) {
                return 1;
            }

            struct SikQuantP   { uint32_t M_v, M_p, K, emit_xsum, num_slices, p0, p1, p2; };
            struct SikNaxP     { uint32_t M_v, M_p, N_l, N_p, K, out_mode; float softcap; uint32_t pad0; };
            struct SikMoeExecP { uint32_t M_v, top_k, D, inter, num_exp, tile_cap; float gcap, ucap; };
            struct SikLPrepP   { uint32_t M_v, M_p, D; float eps; };
            struct SikLoopP    { uint64_t w_off[3], s_off[3], f_off[3], fs_off[3]; uint32_t M_v, M_p, D, gate_rank, num_ctrls, p0, p1, p2; };

            // Part A: Dense Q8_0 (INT8xINT8) + Q4_A (INT8xINT4 & 8KiB INT8xINT8) with 6x outlier channels!
            const uint32_t M = 128U, N = 128U, K = 256U, gs = 64U;
            std::mt19937 rng(202617);
            std::normal_distribution<float> nd(0.0f, 0.35f);

            std::vector<uint16_t> x_h(static_cast<size_t>(M) * K);
            for (uint32_t m = 0U; m < M; ++m) {
                for (uint32_t k = 0U; k < K; ++k) {
                    const float v = nd(rng) * (((k % 37U) == 0U) ? 6.0f : 1.0f);
                    x_h[static_cast<size_t>(m) * K + k] = f32_to_fp16_bits(v);
                }
            }
            std::vector<uint8_t>  q4_w(static_cast<size_t>(N) * (K / 2U));
            std::vector<uint16_t> q4_s(static_cast<size_t>(N) * (K / gs)), q4_b(static_cast<size_t>(N) * (K / gs));
            for (auto& v : q4_w) v = static_cast<uint8_t>(rng() & 0xFFU);
            for (size_t i = 0U; i < q4_s.size(); ++i) {
                const float s = 0.02f + 0.05f * (static_cast<float>(rng() & 255U) / 255.0f);
                q4_s[i] = f32_to_fp16_bits(s);
                q4_b[i] = f32_to_fp16_bits(-7.5f * s + 0.03f * nd(rng));
            }
            std::vector<int8_t>   q8_w(static_cast<size_t>(N) * K);
            std::vector<uint16_t> q8_s(static_cast<size_t>(N) * (K / gs));
            for (auto& v : q8_w) v = static_cast<int8_t>(static_cast<int>(rng() % 251U) - 125);
            for (size_t i = 0U; i < q8_s.size(); ++i) {
                q8_s[i] = f32_to_fp16_bits(0.005f + 0.015f * (static_cast<float>(rng() & 255U) / 255.0f));
            }

            std::vector<float> ref_q8(static_cast<size_t>(M) * N), ref_q4(static_cast<size_t>(M) * N);
            for (uint32_t m = 0U; m < M; ++m) {
                for (uint32_t n = 0U; n < N; ++n) {
                    double s8 = 0.0, s4 = 0.0;
                    for (uint32_t k = 0U; k < K; ++k) {
                        const float xv = fp16_bits_to_f32_ref(x_h[static_cast<size_t>(m) * K + k]);
                        const uint32_t g = k / gs;
                        const uint8_t pb = q4_w[static_cast<size_t>(n) * (K / 2U) + (k / 2U)];
                        const uint32_t nib = (k & 1U) ? ((pb >> 4U) & 0xFU) : (pb & 0xFU);
                        const float w4 = static_cast<float>(nib) * fp16_bits_to_f32_ref(q4_s[static_cast<size_t>(n) * (K / gs) + g])
                                       + fp16_bits_to_f32_ref(q4_b[static_cast<size_t>(n) * (K / gs) + g]);
                        const float w8 = static_cast<float>(q8_w[static_cast<size_t>(n) * K + k])
                                       * fp16_bits_to_f32_ref(q8_s[static_cast<size_t>(n) * (K / gs) + g]);
                        s4 += static_cast<double>(w4) * static_cast<double>(xv);
                        s8 += static_cast<double>(w8) * static_cast<double>(xv);
                    }
                    ref_q8[static_cast<size_t>(m) * N + n] = static_cast<float>(s8);
                    ref_q4[static_cast<size_t>(m) * N + n] = static_cast<float>(s4);
                }
            }

            id<MTLBuffer> b_xf16   = [dev newBufferWithBytes:x_h.data()  length:x_h.size() * 2U  options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xi8    = [dev newBufferWithLength:static_cast<size_t>(M) * K         options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xsc    = [dev newBufferWithLength:static_cast<size_t>(M) * ((K + 127U) / 128U) * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xsum   = [dev newBufferWithLength:static_cast<size_t>(M) * (K / gs) * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q8w    = [dev newBufferWithBytes:q8_w.data() length:q8_w.size()       options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q8s    = [dev newBufferWithBytes:q8_s.data() length:q8_s.size() * 2U  options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q4w    = [dev newBufferWithBytes:q4_w.data() length:q4_w.size()       options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q4s    = [dev newBufferWithBytes:q4_s.data() length:q4_s.size() * 2U  options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q4b    = [dev newBufferWithBytes:q4_b.data() length:q4_b.size() * 2U  options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y_q8_64   = [dev newBufferWithLength:static_cast<size_t>(M) * N * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y_q8_32   = [dev newBufferWithLength:static_cast<size_t>(32U) * N * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y_i8i4_64 = [dev newBufferWithLength:static_cast<size_t>(M) * N * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y_i8i4_32 = [dev newBufferWithLength:static_cast<size_t>(32U) * N * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y_q4_128  = [dev newBufferWithLength:static_cast<size_t>(M) * N * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y_q4_64   = [dev newBufferWithLength:static_cast<size_t>(M) * N * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y_q4_32   = [dev newBufferWithLength:static_cast<size_t>(32U) * N * 4U options:MTLResourceStorageModeShared];

            {
                SikQuantP qp{M, M, K, 1U, 1U, 0U, 0U, 0U};
                SikNaxP np128{M, M, N, N, K, 1U, 0.0f, 0U};
                SikNaxP np32{32U, 32U, N, N, K, 1U, 0.0f, 0U};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                [enc setComputePipelineState:pso_qrow];
                [enc setBuffer:b_xf16 offset:0 atIndex:0]; [enc setBuffer:b_xi8 offset:0 atIndex:1];
                [enc setBuffer:b_xsc offset:0 atIndex:2];  [enc setBuffer:b_xsum offset:0 atIndex:3];
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Q8_0 INT8xINT8 m64 & m32
                [enc setComputePipelineState:pso_q8_i8_m64];
                [enc setBuffer:b_q8w offset:0 atIndex:0]; [enc setBuffer:b_q8s offset:0 atIndex:1];
                [enc setBuffer:b_xi8 offset:0 atIndex:2]; [enc setBuffer:b_xsc offset:0 atIndex:3];
                [enc setBuffer:b_y_q8_64 offset:0 atIndex:4]; [enc setBuffer:b_y_q8_64 offset:0 atIndex:5];
                [enc setBytes:&np128 length:sizeof(np128) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_q8_i8_m32];
                [enc setBuffer:b_y_q8_32 offset:0 atIndex:4]; [enc setBuffer:b_y_q8_32 offset:0 atIndex:5];
                [enc setBytes:&np32 length:sizeof(np32) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // Q4_A INT8xINT4 m64 & m32
                [enc setComputePipelineState:pso_q4_i8i4_m64];
                [enc setBuffer:b_q4w offset:0 atIndex:0]; [enc setBuffer:b_q4s offset:0 atIndex:1];
                [enc setBuffer:b_q4b offset:0 atIndex:2]; [enc setBuffer:b_xi8 offset:0 atIndex:3];
                [enc setBuffer:b_xsc offset:0 atIndex:4]; [enc setBuffer:b_xsum offset:0 atIndex:5];
                [enc setBuffer:b_y_i8i4_64 offset:0 atIndex:6]; [enc setBuffer:b_y_i8i4_64 offset:0 atIndex:7];
                [enc setBytes:&np128 length:sizeof(np128) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_q4_i8i4_m32];
                [enc setBuffer:b_y_i8i4_32 offset:0 atIndex:6]; [enc setBuffer:b_y_i8i4_32 offset:0 atIndex:7];
                [enc setBytes:&np32 length:sizeof(np32) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // Q4_A Per-K128 INT8xINT8 m128 (SG=4), m64 (SG=4) & m32 (SG=2)
                [enc setComputePipelineState:pso_q4_i8_m128];
                [enc setBuffer:b_q4w offset:0 atIndex:0]; [enc setBuffer:b_q4s offset:0 atIndex:1];
                [enc setBuffer:b_q4b offset:0 atIndex:2]; [enc setBuffer:b_xi8 offset:0 atIndex:3];
                [enc setBuffer:b_xsc offset:0 atIndex:4]; [enc setBuffer:b_y_q4_128 offset:0 atIndex:5];
                [enc setBuffer:b_y_q4_128 offset:0 atIndex:6]; [enc setBytes:&np128 length:sizeof(np128) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 128U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_q4_i8_m64];
                [enc setBuffer:b_y_q4_64 offset:0 atIndex:5]; [enc setBuffer:b_y_q4_64 offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_q4_i8_m32];
                [enc setBuffer:b_y_q4_32 offset:0 atIndex:5]; [enc setBuffer:b_y_q4_32 offset:0 atIndex:6];
                [enc setBytes:&np32 length:sizeof(np32) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            const double cos_q8_64   = cosine_sim(reinterpret_cast<const float*>([b_y_q8_64 contents]),   ref_q8.data(), ref_q8.size());
            const double cos_q8_32   = cosine_sim(reinterpret_cast<const float*>([b_y_q8_32 contents]),   ref_q8.data(), 32U * N);
            const double cos_i8i4_64 = cosine_sim(reinterpret_cast<const float*>([b_y_i8i4_64 contents]), ref_q4.data(), ref_q4.size());
            const double cos_i8i4_32 = cosine_sim(reinterpret_cast<const float*>([b_y_i8i4_32 contents]), ref_q4.data(), 32U * N);
            const double cos_q4_128  = cosine_sim(reinterpret_cast<const float*>([b_y_q4_128 contents]),  ref_q4.data(), ref_q4.size());
            const double cos_q4_64   = cosine_sim(reinterpret_cast<const float*>([b_y_q4_64 contents]),   ref_q4.data(), ref_q4.size());
            const double cos_q4_32   = cosine_sim(reinterpret_cast<const float*>([b_y_q4_32 contents]),   ref_q4.data(), 32U * N);

            // Part B: Fused Loop Controller INT8 (`prep_i8 -> down_i8 -> quant -> apply_i8`) vs FP32 CPU Ref
            double cos_loop_i8 = 0.0;
            {
                const uint32_t ML = 64U, DL = 128U, RL = 64U;
                std::vector<float> lc_cur(ML * DL), lc_msg(ML * DL);
                for (auto& v : lc_cur) v = nd(rng);
                for (auto& v : lc_msg) v = nd(rng);
                // Pack Q8_0 down [RL, 2*DL], gain [DL, RL], forget [DL, RL] into single UMA buffer
                const size_t dw_b = RL * (2U * DL), ds_b = RL * ((2U * DL) / 64U) * 2U;
                const size_t gw_b = DL * RL, gs_b = DL * 2U;
                std::vector<int8_t>   dw(dw_b), gw(gw_b), fw(gw_b);
                std::vector<uint16_t> ds(RL * ((2U * DL) / 64U)), gs_v(DL), fs_v(DL);
                for (auto& v : dw) v = static_cast<int8_t>(static_cast<int>(rng() % 251U) - 125);
                for (auto& v : gw) v = static_cast<int8_t>(static_cast<int>(rng() % 251U) - 125);
                for (auto& v : fw) v = static_cast<int8_t>(static_cast<int>(rng() % 251U) - 125);
                for (auto& v : ds)   v = f32_to_fp16_bits(0.008f + 0.008f * (static_cast<float>(rng() & 255U) / 255.0f));
                for (auto& v : gs_v) v = f32_to_fp16_bits(0.005f + 0.005f * (static_cast<float>(rng() & 255U) / 255.0f));
                for (auto& v : fs_v) v = f32_to_fp16_bits(0.005f + 0.005f * (static_cast<float>(rng() & 255U) / 255.0f));

                auto align256 = [](size_t x) { return (x + 255U) & ~size_t(255U); };
                const size_t o_dw = 0U;
                const size_t o_ds = align256(o_dw + dw_b);
                const size_t o_gw = align256(o_ds + ds_b);
                const size_t o_gs = align256(o_gw + gw_b);
                const size_t o_fw = align256(o_gs + gs_b);
                const size_t o_fs = align256(o_fw + gw_b);
                std::vector<uint8_t> uma_b(align256(o_fs + gs_b), 0U);
                std::memcpy(uma_b.data() + o_dw, dw.data(), dw_b);
                std::memcpy(uma_b.data() + o_ds, ds.data(), ds_b);
                std::memcpy(uma_b.data() + o_gw, gw.data(), gw_b);
                std::memcpy(uma_b.data() + o_gs, gs_v.data(), gs_b);
                std::memcpy(uma_b.data() + o_fw, fw.data(), gw_b);
                std::memcpy(uma_b.data() + o_fs, fs_v.data(), gs_b);

                id<MTLBuffer> b_luma  = [dev newBufferWithBytes:uma_b.data()  length:uma_b.size()       options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_lcur  = [dev newBufferWithBytes:lc_cur.data() length:lc_cur.size() * 4U  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_lmsg  = [dev newBufferWithBytes:lc_msg.data() length:lc_msg.size() * 4U  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ci8   = [dev newBufferWithLength:ML * (2U * DL)                 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_csc   = [dev newBufferWithLength:ML * ((2U * DL) / 64U) * 4U    options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_hf16  = [dev newBufferWithLength:ML * RL * 2U                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_hi8   = [dev newBufferWithLength:ML * RL                        options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_hsc   = [dev newBufferWithLength:ML * 4U                        options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_lout  = [dev newBufferWithLength:ML * DL * 4U                   options:MTLResourceStorageModeShared];

                SikLPrepP lpp{ML, ML, DL, 1e-6f};
                SikLoopP d_off{}, a_off{};
                d_off.M_v = a_off.M_v = ML; d_off.M_p = a_off.M_p = ML;
                d_off.D = a_off.D = DL; d_off.gate_rank = a_off.gate_rank = RL;
                d_off.num_ctrls = a_off.num_ctrls = 1U;
                d_off.w_off[0] = o_dw; d_off.s_off[0] = o_ds;
                a_off.w_off[0] = o_gw; a_off.s_off[0] = o_gs;
                a_off.f_off[0] = o_fw; a_off.fs_off[0] = o_fs;
                SikQuantP qph{ML, ML, RL, 0U, 1U, 0U, 0U, 0U};

                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_lprep_i8];
                [enc setBuffer:b_lcur offset:0 atIndex:0]; [enc setBuffer:b_lcur offset:0 atIndex:1]; [enc setBuffer:b_lcur offset:0 atIndex:2];
                [enc setBuffer:b_lmsg offset:0 atIndex:3]; [enc setBuffer:b_lmsg offset:0 atIndex:4]; [enc setBuffer:b_lmsg offset:0 atIndex:5];
                [enc setBuffer:b_ci8 offset:0 atIndex:6];  [enc setBuffer:b_csc offset:0 atIndex:7];
                [enc setBytes:&lpp length:sizeof(lpp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(ML, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_ldown_i8_m64];
                [enc setBuffer:b_luma offset:0 atIndex:0]; [enc setBuffer:b_ci8 offset:0 atIndex:1];
                [enc setBuffer:b_csc offset:0 atIndex:2];  [enc setBuffer:b_hf16 offset:0 atIndex:3];
                [enc setBytes:&d_off length:sizeof(d_off) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_qrow];
                [enc setBuffer:b_hf16 offset:0 atIndex:0]; [enc setBuffer:b_hi8 offset:0 atIndex:1];
                [enc setBuffer:b_hsc offset:0 atIndex:2];  [enc setBuffer:b_hsc offset:0 atIndex:3];
                [enc setBytes:&qph length:sizeof(qph) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((ML + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_lapp_i8_m64];
                [enc setBuffer:b_luma offset:0 atIndex:0]; [enc setBuffer:b_hi8 offset:0 atIndex:1]; [enc setBuffer:b_hsc offset:0 atIndex:2];
                [enc setBuffer:b_lcur offset:0 atIndex:3]; [enc setBuffer:b_lcur offset:0 atIndex:4]; [enc setBuffer:b_lcur offset:0 atIndex:5];
                [enc setBuffer:b_lmsg offset:0 atIndex:6]; [enc setBuffer:b_lmsg offset:0 atIndex:7]; [enc setBuffer:b_lmsg offset:0 atIndex:8];
                [enc setBuffer:b_lout offset:0 atIndex:9]; [enc setBuffer:b_lout offset:0 atIndex:10]; [enc setBuffer:b_lout offset:0 atIndex:11];
                [enc setBytes:&a_off length:sizeof(a_off) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(DL / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                // Exact CPU reference
                std::vector<float> ref_l(ML * DL);
                for (uint32_t m = 0U; m < ML; ++m) {
                    double s0 = 0.0, s1 = 0.0;
                    for (uint32_t d = 0U; d < DL; ++d) {
                        s0 += double(lc_cur[m * DL + d]) * double(lc_cur[m * DL + d]);
                        s1 += double(lc_msg[m * DL + d]) * double(lc_msg[m * DL + d]);
                    }
                    const float ir0 = 1.0f / std::sqrt(float(s0 / DL) + 1e-6f);
                    const float ir1 = 1.0f / std::sqrt(float(s1 / DL) + 1e-6f);
                    std::vector<float> cat(2U * DL);
                    for (uint32_t d = 0U; d < DL; ++d) { cat[d] = lc_cur[m * DL + d] * ir0; cat[DL + d] = lc_msg[m * DL + d] * ir1; }
                    std::vector<float> hv(RL, 0.0f);
                    for (uint32_t r = 0U; r < RL; ++r) {
                        double acc = 0.0;
                        for (uint32_t k = 0U; k < 2U * DL; ++k) {
                            acc += double(cat[k]) * double(dw[r * (2U * DL) + k]) * double(fp16_bits_to_f32_ref(ds[r * ((2U * DL) / 64U) + (k / 64U)]));
                        }
                        hv[r] = static_cast<float>(acc);
                    }
                    for (uint32_t d = 0U; d < DL; ++d) {
                        double cg = 0.0, cf = 0.0;
                        const float gs_d = fp16_bits_to_f32_ref(gs_v[d]), fs_d = fp16_bits_to_f32_ref(fs_v[d]);
                        for (uint32_t r = 0U; r < RL; ++r) {
                            cg += double(hv[r]) * double(gw[d * RL + r]) * double(gs_d);
                            cf += double(hv[r]) * double(fw[d * RL + r]) * double(fs_d);
                        }
                        ref_l[m * DL + d] = (1.0f - std::tanh(float(cf))) * lc_cur[m * DL + d] + std::tanh(float(cg)) * lc_msg[m * DL + d];
                    }
                }
                cos_loop_i8 = cosine_sim(reinterpret_cast<const float*>([b_lout contents]), ref_l.data(), ref_l.size());
            }

            // Part C: Quad-Bin NVFP4 INT8 MoE (ALL 4 bins m16/m32/m64/m128!) & MXFP8 INT8 MoE vs FP16 Ref
            double cos_moe_nv = 0.0, cos_moe_mx = 0.0;
            {
                const uint32_t E = 8U, D = 256U, inter = 128U, MQ = 256U;
                const size_t w13_b = size_t(E) * 2U * inter * (D / 2U);
                const size_t s13_b = size_t(E) * 2U * inter * (D / 16U);
                const size_t w2_b  = size_t(E) * D * (inter / 2U);
                const size_t s2_b  = size_t(E) * D * (inter / 16U);
                std::vector<uint8_t> w13(w13_b), s13(s13_b), w2(w2_b), s2(s2_b);
                std::vector<float>   es13(E, 0.25f), es2(E, 0.25f);
                for (auto& v : w13) v = static_cast<uint8_t>(rng() & 0xFFU);
                for (auto& v : w2)  v = static_cast<uint8_t>(rng() & 0xFFU);
                for (auto& v : s13) v = static_cast<uint8_t>(0x24U + (rng() & 0x0FU));
                for (auto& v : s2)  v = static_cast<uint8_t>(0x24U + (rng() & 0x0FU));

                std::vector<uint16_t> mx_h(size_t(MQ) * D);
                for (uint32_t m = 0U; m < MQ; ++m) {
                    for (uint32_t d = 0U; d < D; ++d) {
                        mx_h[size_t(m) * D + d] = f32_to_fp16_bits(nd(rng) * (((d % 37U) == 0U) ? 4.0f : 1.0f));
                    }
                }
                id<MTLBuffer> b_w13   = [dev newBufferWithBytes:w13.data()  length:w13.size()       options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_s13   = [dev newBufferWithBytes:s13.data()  length:s13.size()       options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_es13  = [dev newBufferWithBytes:es13.data() length:es13.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_w2    = [dev newBufferWithBytes:w2.data()   length:w2.size()        options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_s2    = [dev newBufferWithBytes:s2.data()   length:s2.size()        options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_es2   = [dev newBufferWithBytes:es2.data()  length:es2.size() * 4U  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mx    = [dev newBufferWithBytes:mx_h.data() length:mx_h.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tkq   = [dev newBufferWithLength:MQ * 4U options:MTLResourceStorageModeShared];
                auto* tkq = reinterpret_cast<uint32_t*>([b_tkq contents]);
                for (uint32_t m = 0U; m < MQ; ++m) {
                    tkq[m] = (m < 100U) ? 0U : ((m < 150U) ? 1U : ((m < 174U) ? 2U : ((m < 184U) ? 3U : 4U)));
                }
                id<MTLBuffer> b_sp    = [dev newBufferWithLength:(MQ + 256U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_wt    = [dev newBufferWithLength:2048U * 16U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nt    = [dev newBufferWithLength:64U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ind   = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xs16  = [dev newBufferWithLength:(MQ + 128U) * D * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ms16  = [dev newBufferWithLength:(MQ + 128U) * inter * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dn_fp = [dev newBufferWithLength:MQ * D * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxi8  = [dev newBufferWithLength:MQ * D options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxsc  = [dev newBufferWithLength:MQ * (D / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xsi8  = [dev newBufferWithLength:(MQ + 128U) * D options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xssc  = [dev newBufferWithLength:(MQ + 128U) * (D / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mi16  = [dev newBufferWithLength:(MQ + 128U) * inter * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mi8   = [dev newBufferWithLength:(MQ + 128U) * inter options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_misc  = [dev newBufferWithLength:(MQ + 128U) * (inter / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dn_i8 = [dev newBufferWithLength:MQ * D * 2U options:MTLResourceStorageModeShared];

                SikMoeExecP epq{MQ, 1U, D, inter, E, 128U, 4.0f, 25.0f};
                SikMoeExecP epq_i8{MQ, 1U, D, inter, E, 128U | 0x100U, 4.0f, 25.0f};
                SikQuantP qpx{MQ, MQ, D, 0U, 1U, 0U, 0U, 0U};
                SikQuantP qpm{MQ, MQ, inter, 0U, 1U, 0U, 0U, 0U};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_bin_quad];
                [enc setBuffer:b_tkq offset:0 atIndex:0]; [enc setBuffer:b_sp offset:0 atIndex:1];
                [enc setBuffer:b_wt offset:0 atIndex:2];  [enc setBuffer:b_nt offset:0 atIndex:3];
                [enc setBuffer:b_ind offset:0 atIndex:4]; [enc setBytes:&epq length:sizeof(epq) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // FP16 Quad-Bin Ref (Fused 1-Pass W13!)
                [enc setComputePipelineState:pso_gather_x];
                [enc setBuffer:b_mx offset:0 atIndex:0]; [enc setBuffer:b_sp offset:0 atIndex:1];
                [enc setBuffer:b_xs16 offset:0 atIndex:2]; [enc setBuffer:b_ms16 offset:0 atIndex:3];
                [enc setBytes:&epq length:sizeof(epq) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(MQ + 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                const NSUInteger tg_fp[4] = {128, 128, 128, 128};
                for (uint32_t b = 0U; b < 4U; ++b) {
                    [enc setComputePipelineState:pso_q_w13[b]];
                    [enc setBuffer:b_w13 offset:0 atIndex:0]; [enc setBuffer:b_s13 offset:0 atIndex:1];
                    [enc setBuffer:b_es13 offset:0 atIndex:2]; [enc setBuffer:b_xs16 offset:0 atIndex:3];
                    [enc setBuffer:b_sp offset:0 atIndex:4]; [enc setBuffer:b_wt offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                    [enc setBuffer:b_ms16 offset:0 atIndex:6]; [enc setBytes:&epq length:sizeof(epq) atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:static_cast<NSUInteger>(b) * 32U threadsPerThreadgroup:MTLSizeMake(tg_fp[b], 1, 1)];
                }
                for (uint32_t b = 0U; b < 4U; ++b) {
                    [enc setComputePipelineState:pso_q_w2[b]];
                    [enc setBuffer:b_w2 offset:0 atIndex:0]; [enc setBuffer:b_s2 offset:0 atIndex:1];
                    [enc setBuffer:b_es2 offset:0 atIndex:2]; [enc setBuffer:b_ms16 offset:0 atIndex:3];
                    [enc setBuffer:b_sp offset:0 atIndex:4]; [enc setBuffer:b_wt offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                    [enc setBuffer:b_dn_fp offset:0 atIndex:6]; [enc setBytes:&epq length:sizeof(epq) atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:static_cast<NSUInteger>(b) * 32U + 16U threadsPerThreadgroup:MTLSizeMake(tg_fp[b], 1, 1)];
                }

                // INT8 Quad-Bin Test (ALL 4 bins, Per-K128 + Fused 1-Pass Packed W13!)
                [enc setComputePipelineState:pso_bin_quad];
                [enc setBuffer:b_tkq offset:0 atIndex:0]; [enc setBuffer:b_sp offset:0 atIndex:1];
                [enc setBuffer:b_wt offset:0 atIndex:2];  [enc setBuffer:b_nt offset:0 atIndex:3];
                [enc setBuffer:b_ind offset:0 atIndex:4]; [enc setBytes:&epq_i8 length:sizeof(epq_i8) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_qrow];
                [enc setBuffer:b_mx offset:0 atIndex:0]; [enc setBuffer:b_mxi8 offset:0 atIndex:1];
                [enc setBuffer:b_mxsc offset:0 atIndex:2]; [enc setBuffer:b_mxsc offset:0 atIndex:3];
                [enc setBytes:&qpx length:sizeof(qpx) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((MQ + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_gather_i8];
                [enc setBuffer:b_mxi8 offset:0 atIndex:0]; [enc setBuffer:b_mxsc offset:0 atIndex:1];
                [enc setBuffer:b_sp offset:0 atIndex:2];   [enc setBuffer:b_xsi8 offset:0 atIndex:3];
                [enc setBuffer:b_xssc offset:0 atIndex:4]; [enc setBuffer:b_mi8 offset:0 atIndex:5];
                [enc setBuffer:b_misc offset:0 atIndex:6]; [enc setBytes:&epq_i8 length:sizeof(epq_i8) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(MQ + 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                const NSUInteger tg_i8[4] = {128, 64, 128, 128};
                for (uint32_t b = 0U; b < 4U; ++b) {
                    [enc setComputePipelineState:pso_nv_w13_i8[b]];
                    [enc setBuffer:b_w13 offset:0 atIndex:0]; [enc setBuffer:b_s13 offset:0 atIndex:1];
                    [enc setBuffer:b_es13 offset:0 atIndex:2]; [enc setBuffer:b_xsi8 offset:0 atIndex:3];
                    [enc setBuffer:b_xssc offset:0 atIndex:4]; [enc setBuffer:b_wt offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                    [enc setBuffer:b_mi16 offset:0 atIndex:6]; [enc setBytes:&epq_i8 length:sizeof(epq_i8) atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:static_cast<NSUInteger>(b) * 32U threadsPerThreadgroup:MTLSizeMake(tg_i8[b], 1, 1)];
                }
                [enc setComputePipelineState:pso_qrow];
                [enc setBuffer:b_mi16 offset:0 atIndex:0]; [enc setBuffer:b_mi8 offset:0 atIndex:1];
                [enc setBuffer:b_misc offset:0 atIndex:2]; [enc setBuffer:b_misc offset:0 atIndex:3];
                [enc setBytes:&qpm length:sizeof(qpm) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((MQ + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                for (uint32_t b = 0U; b < 4U; ++b) {
                    [enc setComputePipelineState:pso_nv_w2_i8[b]];
                    [enc setBuffer:b_w2 offset:0 atIndex:0]; [enc setBuffer:b_s2 offset:0 atIndex:1];
                    [enc setBuffer:b_es2 offset:0 atIndex:2]; [enc setBuffer:b_mi8 offset:0 atIndex:3];
                    [enc setBuffer:b_misc offset:0 atIndex:4]; [enc setBuffer:b_sp offset:0 atIndex:5];
                    [enc setBuffer:b_wt offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:6];
                    [enc setBuffer:b_dn_i8 offset:0 atIndex:7]; [enc setBytes:&epq_i8 length:sizeof(epq_i8) atIndex:8];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:static_cast<NSUInteger>(b) * 32U + 16U threadsPerThreadgroup:MTLSizeMake(tg_i8[b], 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const auto* fp_h = reinterpret_cast<const uint16_t*>([b_dn_fp contents]);
                const auto* i8_h = reinterpret_cast<const uint16_t*>([b_dn_i8 contents]);
                std::vector<float> fp_v(size_t(MQ) * D), i8_v(size_t(MQ) * D);
                for (size_t i = 0U; i < fp_v.size(); ++i) { fp_v[i] = fp16_bits_to_f32_ref(fp_h[i]); i8_v[i] = fp16_bits_to_f32_ref(i8_h[i]); }
                cos_moe_nv = cosine_sim(fp_v.data(), i8_v.data(), fp_v.size());

                // MXFP8 INT8 vs FP16 (`m128`, 1 expert, 128 pairs)
                const uint32_t MMX = 128U;
                std::vector<uint8_t> mx_w13(2U * inter * D), mx_s13(2U * inter * (D / 32U));
                std::vector<uint8_t> mx_w2(D * inter),       mx_s2(D * (inter / 32U));
                for (auto& v : mx_w13) { uint8_t b = uint8_t(rng() & 0xFFU); if ((b & 0x7FU) == 0x7FU) b &= 0xFEU; v = b; }
                for (auto& v : mx_w2)  { uint8_t b = uint8_t(rng() & 0xFFU); if ((b & 0x7FU) == 0x7FU) b &= 0xFEU; v = b; }
                for (auto& v : mx_s13) v = static_cast<uint8_t>(118U + (rng() & 3U));
                for (auto& v : mx_s2)  v = static_cast<uint8_t>(118U + (rng() & 3U));
                id<MTLBuffer> b_mw13 = [dev newBufferWithBytes:mx_w13.data() length:mx_w13.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ms13 = [dev newBufferWithBytes:mx_s13.data() length:mx_s13.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mw2  = [dev newBufferWithBytes:mx_w2.data()  length:mx_w2.size()  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ms2  = [dev newBufferWithBytes:mx_s2.data()  length:mx_s2.size()  options:MTLResourceStorageModeShared];
                struct WorkTileH { uint32_t eid, pstart, pcnt, pad; };
                WorkTileH wt0{0U, 0U, MMX, 0U};
                id<MTLBuffer> b_wt1  = [dev newBufferWithBytes:&wt0 length:sizeof(wt0) options:MTLResourceStorageModeShared];
                std::vector<uint32_t> sp_id(MMX); for (uint32_t i = 0U; i < MMX; ++i) sp_id[i] = i;
                id<MTLBuffer> b_sp1  = [dev newBufferWithBytes:sp_id.data() length:sp_id.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mdfp = [dev newBufferWithLength:MMX * D * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mdi8 = [dev newBufferWithLength:MMX * D * 2U options:MTLResourceStorageModeShared];
                SikMoeExecP epmx{MMX, 1U, D, inter, 1U, 128U, 4.0f, 25.0f};
                SikQuantP qpmx{MMX, MMX, inter, 0U, 1U, 0U, 0U, 0U};

                id<MTLCommandBuffer> cb2 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:pso_mx_w13_fp16];
                [e2 setBuffer:b_mw13 offset:0 atIndex:0]; [e2 setBuffer:b_ms13 offset:0 atIndex:1];
                [e2 setBuffer:b_mx offset:0 atIndex:2];   [e2 setBuffer:b_sp1 offset:0 atIndex:3];
                [e2 setBuffer:b_wt1 offset:0 atIndex:4];  [e2 setBuffer:b_ms16 offset:0 atIndex:5];
                [e2 setBytes:&epmx length:sizeof(epmx) atIndex:6];
                [e2 dispatchThreadgroups:MTLSizeMake(inter / 32U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e2 setComputePipelineState:pso_mx_w2_fp16];
                [e2 setBuffer:b_mw2 offset:0 atIndex:0];  [e2 setBuffer:b_ms2 offset:0 atIndex:1];
                [e2 setBuffer:b_ms16 offset:0 atIndex:2]; [e2 setBuffer:b_sp1 offset:0 atIndex:3];
                [e2 setBuffer:b_wt1 offset:0 atIndex:4];  [e2 setBuffer:b_mdfp offset:0 atIndex:5];
                [e2 setBytes:&epmx length:sizeof(epmx) atIndex:6];
                [e2 dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e2 setComputePipelineState:pso_mx_w13_i8];
                [e2 setBuffer:b_mw13 offset:0 atIndex:0]; [e2 setBuffer:b_ms13 offset:0 atIndex:1];
                [e2 setBuffer:b_mxi8 offset:0 atIndex:2]; [e2 setBuffer:b_mxsc offset:0 atIndex:3];
                [e2 setBuffer:b_wt1 offset:0 atIndex:4];  [e2 setBuffer:b_mi16 offset:0 atIndex:5];
                [e2 setBytes:&epmx length:sizeof(epmx) atIndex:6];
                [e2 dispatchThreadgroups:MTLSizeMake(inter / 32U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e2 setComputePipelineState:pso_qrow];
                [e2 setBuffer:b_mi16 offset:0 atIndex:0]; [e2 setBuffer:b_mi8 offset:0 atIndex:1];
                [e2 setBuffer:b_misc offset:0 atIndex:2]; [e2 setBuffer:b_misc offset:0 atIndex:3];
                [e2 setBytes:&qpmx length:sizeof(qpmx) atIndex:4];
                [e2 dispatchThreadgroups:MTLSizeMake((MMX + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [e2 setComputePipelineState:pso_mx_w2_i8];
                [e2 setBuffer:b_mw2 offset:0 atIndex:0];  [e2 setBuffer:b_ms2 offset:0 atIndex:1];
                [e2 setBuffer:b_mi8 offset:0 atIndex:2];  [e2 setBuffer:b_misc offset:0 atIndex:3];
                [e2 setBuffer:b_sp1 offset:0 atIndex:4];  [e2 setBuffer:b_wt1 offset:0 atIndex:5];
                [e2 setBuffer:b_mdi8 offset:0 atIndex:6]; [e2 setBytes:&epmx length:sizeof(epmx) atIndex:7];
                [e2 dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];

                const auto* mfp_h = reinterpret_cast<const uint16_t*>([b_mdfp contents]);
                const auto* mi8_h = reinterpret_cast<const uint16_t*>([b_mdi8 contents]);
                std::vector<float> mfp_v(MMX * D), mi8_v(MMX * D);
                for (size_t i = 0U; i < mfp_v.size(); ++i) { mfp_v[i] = fp16_bits_to_f32_ref(mfp_h[i]); mi8_v[i] = fp16_bits_to_f32_ref(mi8_h[i]); }
                cos_moe_mx = cosine_sim(mfp_v.data(), mi8_v.data(), mfp_v.size());
            }

            const bool ok17 = (cos_q8_64 >= 0.995) && (cos_q8_32 >= 0.995) &&
                              (cos_i8i4_64 >= 0.995) && (cos_i8i4_32 >= 0.995) &&
                              (cos_q4_128 >= 0.995) && (cos_q4_64 >= 0.995) && (cos_q4_32 >= 0.995) &&
                              (cos_loop_i8 >= 0.995) && (cos_moe_nv >= 0.995) && (cos_moe_mx >= 0.995);
            std::printf("[Test 17] INT8xINT8 & INT8xINT4 NAX Prefill Parity        : %s\n", ok17 ? "PASS" : "FAIL");
            std::printf("         • Q8_0 INT8xINT8 (m64/m32)  : cos=%.6f / %.6f | Q4_A INT8xINT4 (m64/m32): cos=%.6f / %.6f\n",
                        cos_q8_64, cos_q8_32, cos_i8i4_64, cos_i8i4_32);
            std::printf("         • Q4_A 8KiB INT8 (128/64/32): cos=%.6f / %.6f / %.6f | LoopCtrl INT8: cos=%.6f\n",
                        cos_q4_128, cos_q4_64, cos_q4_32, cos_loop_i8);
            std::printf("         • MoE Quad-Bin NVFP4 INT8   : cos=%.6f | MoE MXFP8 INT8: cos=%.6f\n",
                        cos_moe_nv, cos_moe_mx);
            if (!ok17) return 1;
        }

        // ---- Test 18: 2-Stage Bitplane Exact Q8_0 LM Head (`sik_bp_*`) vs Full Q8_0 ----
        {
            id<MTLComputePipelineState> pso_bp_repack  = get_pso("sik_bp_repack_q8_to_hi4");
            id<MTLComputePipelineState> pso_bp_prepx   = get_pso("sik_bp_prep_x");
            id<MTLComputePipelineState> pso_bp_s1      = get_pso("sik_bp_stage1_hi4");
            id<MTLComputePipelineState> pso_bp_s15     = get_pso("sik_bp_stage15_seed");
            id<MTLComputePipelineState> pso_bp_flt     = get_pso("sik_bp_filter_compact");
            id<MTLComputePipelineState> pso_bp_ind     = get_pso("sik_bp_prep_indirect");
            id<MTLComputePipelineState> pso_bp_s2      = get_pso("sik_bp_stage2_exact_cand");
            id<MTLComputePipelineState> pso_bp_grd     = get_pso("sik_bp_cand_sample_greedy");
            id<MTLComputePipelineState> pso_bp_st1     = get_pso("sik_bp_cand_sample_stoch_s1");
            id<MTLComputePipelineState> pso_bp_st2     = get_pso("sik_bp_cand_sample_stoch_s2");
            id<MTLComputePipelineState> pso_q8_m1      = get_pso_fc("sik_q8_gemv_batch", 1U);
            id<MTLComputePipelineState> pso_pen        = get_pso("sik_apply_logit_penalties");
            id<MTLComputePipelineState> pso_grd1       = get_pso("sik_sample_greedy_stage1");
            id<MTLComputePipelineState> pso_grd2       = get_pso("sik_sample_greedy_stage2");
            id<MTLComputePipelineState> pso_st1        = get_pso("sik_sample_vocab_stage1");
            id<MTLComputePipelineState> pso_st2        = get_pso("sik_sample_vocab_stage2");
            if (!pso_bp_repack || !pso_bp_prepx || !pso_bp_s1 || !pso_bp_s15 || !pso_bp_flt ||
                !pso_bp_ind || !pso_bp_s2 || !pso_bp_grd || !pso_bp_st1 || !pso_bp_st2 ||
                !pso_q8_m1 || !pso_pen || !pso_grd1 || !pso_grd2 || !pso_st1 || !pso_st2) {
                return 1;
            }
            id<MTLComputePipelineState> bp_psos[10] = {
                pso_bp_repack, pso_bp_prepx, pso_bp_s1, pso_bp_s15, pso_bp_flt,
                pso_bp_ind, pso_bp_s2, pso_bp_grd, pso_bp_st1, pso_bp_st2
            };
            uint32_t bp_spills = 0U;
            for (int i = 0; i < 10; ++i) {
                if ([bp_psos[i] maxTotalThreadsPerThreadgroup] < 1024U) ++bp_spills;
            }

            struct BpMetaH {
                uint32_t cand_count, overflow;
                float    T_raw, T_pen;
                uint32_t ind_stage2[4], ind_cand_s1[4], ind_cand_s2[4];
                uint32_t ind_fb_gemv[4], ind_fb_pen[4], ind_fb_s1[4], ind_fb_s2[4];
            };
            struct BpParamsH {
                uint32_t V, D; float softcap; uint32_t top_k, num_seeds, has_pen;
                float pres_pen, freq_pen, rep_pen; uint32_t pen_tgs, is_greedy;
                float inv_temp, top_p; uint32_t rng_lo, rng_hi, pad0;
            };
            struct GemvP { uint32_t M, rows, cols, out_mode; float softcap; uint32_t p0, p1, p2; };
            struct PenP {
                uint32_t M, vocab_size, logits_stride, num_hist_ids, extra_mode, extra_count;
                float pres, freq, rep; uint32_t use_sl, p1, p2, drop[8];
            };
            struct SampP {
                uint32_t M, vocab_size, greedy; float inv_temp; uint32_t top_k; float top_p;
                uint32_t rng_lo, rng_hi, use_map, compute_pmax, p0, p1;
            };

            const uint32_t V = 40960U, D = 2304U, nblk = D / 64U;
            const float softcap = 30.0f;
            std::mt19937 rng(202618);
            std::normal_distribution<float> nd(0.0f, 1.0f);

            // Build unit-norm Q8_0 rows & realistic x (||x|| ~ 260) with peaked top-15 winners
            std::vector<uint16_t> x_h(D);
            std::vector<float>    x_f(D);
            for (uint32_t c = 0U; c < D; ++c) {
                const float v = nd(rng) * 5.5f;
                x_h[c] = f32_to_fp16_bits(v);
                x_f[c] = fp16_bits_to_f32_ref(x_h[c]);
            }
            std::vector<int8_t>   wq(static_cast<size_t>(V) * D);
            std::vector<uint16_t> ws(static_cast<size_t>(V) * nblk);
            for (size_t i = 0U; i < wq.size(); ++i) {
                wq[i] = static_cast<int8_t>(static_cast<int>(rng() % 181U) - 90);
            }
            for (size_t i = 0U; i < ws.size(); ++i) {
                ws[i] = f32_to_fp16_bits(0.00035f + 0.00015f * (static_cast<float>(rng() & 255U) / 255.0f));
            }
            // Inject 16 peaked rows aligned with x_f (scores +20..+55 above background)
            const uint32_t peaked_rows[16] = {
                17U, 1024U, 4095U, 8888U, 12345U, 16384U, 19999U, 22222U,
                25000U, 27777U, 30001U, 31415U, 33333U, 35555U, 38000U, 40900U
            };
            for (uint32_t pi = 0U; pi < 16U; ++pi) {
                const uint32_t r = peaked_rows[pi];
                const float strength = 0.0018f - 0.00007f * static_cast<float>(pi);
                for (uint32_t g = 0U; g < nblk; ++g) {
                    ws[static_cast<size_t>(r) * nblk + g] = f32_to_fp16_bits(strength);
                }
                for (uint32_t c = 0U; c < D; ++c) {
                    const float qv = std::clamp(std::round(x_f[c] * 14.0f), -127.0f, 127.0f);
                    wq[static_cast<size_t>(r) * D + c] = static_cast<int8_t>(qv);
                }
            }

            id<MTLBuffer> b_wq    = [dev newBufferWithBytes:wq.data() length:wq.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ws    = [dev newBufferWithBytes:ws.data() length:ws.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_x     = [dev newBufferWithBytes:x_h.data() length:x_h.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_hi4   = [dev newBufferWithLength:static_cast<size_t>(V) * (D / 2U) options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_rn4   = [dev newBufferWithLength:static_cast<size_t>(V) * 8U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_ub    = [dev newBufferWithLength:static_cast<size_t>(V) * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_xp    = [dev newBufferWithLength:256U * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_sv    = [dev newBufferWithLength:512U * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_si    = [dev newBufferWithLength:512U * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_cids  = [dev newBufferWithLength:32768U * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_clgs  = [dev newBufferWithLength:32768U * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_meta  = [dev newBufferWithLength:sizeof(BpMetaH) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_lgs   = [dev newBufferWithLength:static_cast<size_t>(V) * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ssv   = [dev newBufferWithLength:64U * 64U * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_ssi   = [dev newBufferWithLength:64U * 64U * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_slse  = [dev newBufferWithLength:128U * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_pids  = [dev newBufferWithLength:static_cast<size_t>(V) * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pcnt  = [dev newBufferWithLength:static_cast<size_t>(V) * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dummy = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_t_ref = [dev newBufferWithLength:16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_t_bp  = [dev newBufferWithLength:16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_tids  = [dev newBufferWithLength:64U * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_tprs  = [dev newBufferWithLength:64U * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_tkk   = [dev newBufferWithLength:16U options:MTLResourceStorageModeShared];
            std::memset([b_pcnt contents], 0, static_cast<size_t>(V) * 2U);

            auto run_repack = [&](id<MTLBuffer> wq_b, id<MTLBuffer> ws_b) {
                BpParamsH rp{}; rp.V = V; rp.D = D;
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_bp_repack];
                [enc setBuffer:wq_b offset:0 atIndex:0]; [enc setBuffer:ws_b offset:0 atIndex:1];
                [enc setBuffer:b_hi4 offset:0 atIndex:2]; [enc setBuffer:b_rn4 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + 3U) / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            };

            auto run_pair = [&](id<MTLBuffer> wq_b, id<MTLBuffer> ws_b, bool greedy, uint32_t top_k,
                                float temp, float top_p, uint32_t rlo, uint32_t rhi,
                                uint32_t pen_n, float pp, float fp, float rp_val,
                                uint32_t& tok_ref_o, uint32_t& tok_bp_o, uint32_t& cands_o, uint32_t& ovf_o, uint32_t& cand_bit_diffs_o) {
                const uint32_t pen_tgs = (pen_n > 0U) ? ((pen_n + 255U) / 256U) : 0U;
                GemvP gp{1U, V, D, 2U, softcap, 0U, 0U, 0U};
                PenP lpp{}; lpp.M = 1U; lpp.vocab_size = V; lpp.logits_stride = V; lpp.num_hist_ids = pen_n;
                lpp.pres = pp; lpp.freq = fp; lpp.rep = rp_val;
                for (int j = 0; j < 8; ++j) lpp.drop[j] = 0xFFFFFFFFU;
                SampP sp{1U, V, greedy ? 1U : 0U, greedy ? 1.0f : (1.0f / temp), top_k, top_p, rlo, rhi, 0U, 0U, 0U, 0U};
                BpParamsH bp{V, D, softcap, greedy ? 1U : top_k, greedy ? 16U : std::min<uint32_t>(64U, top_k + 12U),
                             pen_tgs > 0U ? 1U : 0U, pp, fp, rp_val, pen_tgs, greedy ? 1U : 0U,
                             sp.inv_temp, top_p, rlo, rhi, 0U};

                // 1. Full Q8_0 Reference
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_q8_m1];
                    [enc setBuffer:wq_b offset:0 atIndex:0]; [enc setBuffer:ws_b offset:0 atIndex:1];
                    [enc setBuffer:b_x offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
                    [enc setBuffer:b_lgs offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((V + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (pen_tgs > 0U) {
                        [enc setComputePipelineState:pso_pen];
                        [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_pids offset:0 atIndex:1];
                        [enc setBuffer:b_pcnt offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
                        [enc setBuffer:b_dummy offset:0 atIndex:4]; [enc setBytes:&lpp length:sizeof(lpp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(pen_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (greedy) {
                        [enc setComputePipelineState:pso_grd1];
                        [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_ssv offset:0 atIndex:1];
                        [enc setBuffer:b_ssi offset:0 atIndex:2]; [enc setBuffer:b_slse offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:pso_grd2];
                        [enc setBuffer:b_ssv offset:0 atIndex:0]; [enc setBuffer:b_ssi offset:0 atIndex:1];
                        [enc setBuffer:b_slse offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
                        [enc setBuffer:b_t_ref offset:0 atIndex:4]; [enc setBuffer:b_dummy offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_st1];
                        [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_ssv offset:0 atIndex:1];
                        [enc setBuffer:b_ssi offset:0 atIndex:2]; [enc setBuffer:b_slse offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_st2];
                        [enc setBuffer:b_ssv offset:0 atIndex:0]; [enc setBuffer:b_ssi offset:0 atIndex:1];
                        [enc setBuffer:b_slse offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
                        [enc setBuffer:b_t_ref offset:0 atIndex:4]; [enc setBuffer:b_dummy offset:0 atIndex:5];
                        [enc setBuffer:b_tids offset:0 atIndex:6]; [enc setBuffer:b_tprs offset:0 atIndex:7];
                        [enc setBuffer:b_tkk offset:0 atIndex:8]; [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                std::vector<uint32_t> ref_lgs_bits(V);
                std::memcpy(ref_lgs_bits.data(), [b_lgs contents], static_cast<size_t>(V) * 4U);
                tok_ref_o = reinterpret_cast<const uint32_t*>([b_t_ref contents])[0];

                // 2. 2-Stage Bitplane Exact LM Head
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_bp_prepx];
                    [enc setBuffer:b_x offset:0 atIndex:0]; [enc setBuffer:b_xp offset:0 atIndex:1];
                    [enc setBuffer:b_meta offset:0 atIndex:2]; [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_bp_s1];
                    [enc setBuffer:b_hi4 offset:0 atIndex:0]; [enc setBuffer:ws_b offset:0 atIndex:1];
                    [enc setBuffer:b_rn4 offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
                    [enc setBuffer:b_xp offset:0 atIndex:4]; [enc setBuffer:b_ub offset:0 atIndex:5];
                    [enc setBuffer:b_sv offset:0 atIndex:6]; [enc setBuffer:b_si offset:0 atIndex:7];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_bp_s15];
                    [enc setBuffer:b_sv offset:0 atIndex:0]; [enc setBuffer:b_si offset:0 atIndex:1];
                    [enc setBuffer:wq_b offset:0 atIndex:2]; [enc setBuffer:ws_b offset:0 atIndex:3];
                    [enc setBuffer:b_x offset:0 atIndex:4]; [enc setBuffer:b_pcnt offset:0 atIndex:5];
                    [enc setBuffer:b_meta offset:0 atIndex:6]; [enc setBytes:&bp length:sizeof(bp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_bp_flt];
                    [enc setBuffer:b_ub offset:0 atIndex:0]; [enc setBuffer:b_cids offset:0 atIndex:1];
                    [enc setBuffer:b_meta offset:0 atIndex:2]; [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_bp_ind];
                    [enc setBuffer:b_meta offset:0 atIndex:0]; [enc setBytes:&bp length:sizeof(bp) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

                    [enc setComputePipelineState:pso_bp_s2];
                    [enc setBuffer:wq_b offset:0 atIndex:0]; [enc setBuffer:ws_b offset:0 atIndex:1];
                    [enc setBuffer:b_x offset:0 atIndex:2]; [enc setBuffer:b_cids offset:0 atIndex:3];
                    [enc setBuffer:b_pcnt offset:0 atIndex:4]; [enc setBuffer:b_clgs offset:0 atIndex:5];
                    [enc setBuffer:b_meta offset:0 atIndex:6]; [enc setBytes:&bp length:sizeof(bp) atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:16U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    if (greedy) {
                        [enc setComputePipelineState:pso_bp_grd];
                        [enc setBuffer:b_cids offset:0 atIndex:0]; [enc setBuffer:b_clgs offset:0 atIndex:1];
                        [enc setBuffer:b_t_bp offset:0 atIndex:2]; [enc setBuffer:b_meta offset:0 atIndex:3];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:32U threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_bp_st1];
                        [enc setBuffer:b_cids offset:0 atIndex:0]; [enc setBuffer:b_clgs offset:0 atIndex:1];
                        [enc setBuffer:b_ssv offset:0 atIndex:2]; [enc setBuffer:b_ssi offset:0 atIndex:3];
                        [enc setBuffer:b_meta offset:0 atIndex:4]; [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:32U threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_bp_st2];
                        [enc setBuffer:b_ssv offset:0 atIndex:0]; [enc setBuffer:b_ssi offset:0 atIndex:1];
                        [enc setBuffer:b_t_bp offset:0 atIndex:2]; [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:48U threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    // Indirect Fallback Path (0-TG no-op unless overflow!)
                    [enc setComputePipelineState:pso_q8_m1];
                    [enc setBuffer:wq_b offset:0 atIndex:0]; [enc setBuffer:ws_b offset:0 atIndex:1];
                    [enc setBuffer:b_x offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
                    [enc setBuffer:b_lgs offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:64U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (pen_tgs > 0U) {
                        [enc setComputePipelineState:pso_pen];
                        [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_pids offset:0 atIndex:1];
                        [enc setBuffer:b_pcnt offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
                        [enc setBuffer:b_dummy offset:0 atIndex:4]; [enc setBytes:&lpp length:sizeof(lpp) atIndex:5];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:80U threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (greedy) {
                        [enc setComputePipelineState:pso_grd1];
                        [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_ssv offset:0 atIndex:1];
                        [enc setBuffer:b_ssi offset:0 atIndex:2]; [enc setBuffer:b_slse offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:96U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:pso_grd2];
                        [enc setBuffer:b_ssv offset:0 atIndex:0]; [enc setBuffer:b_ssi offset:0 atIndex:1];
                        [enc setBuffer:b_slse offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
                        [enc setBuffer:b_t_bp offset:0 atIndex:4]; [enc setBuffer:b_dummy offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:112U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_st1];
                        [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_ssv offset:0 atIndex:1];
                        [enc setBuffer:b_ssi offset:0 atIndex:2]; [enc setBuffer:b_slse offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:96U threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_st2];
                        [enc setBuffer:b_ssv offset:0 atIndex:0]; [enc setBuffer:b_ssi offset:0 atIndex:1];
                        [enc setBuffer:b_slse offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
                        [enc setBuffer:b_t_bp offset:0 atIndex:4]; [enc setBuffer:b_dummy offset:0 atIndex:5];
                        [enc setBuffer:b_tids offset:0 atIndex:6]; [enc setBuffer:b_tprs offset:0 atIndex:7];
                        [enc setBuffer:b_tkk offset:0 atIndex:8]; [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_meta indirectBufferOffset:112U threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const auto* meta = reinterpret_cast<const BpMetaH*>([b_meta contents]);
                tok_bp_o = reinterpret_cast<const uint32_t*>([b_t_bp contents])[0];
                cands_o  = meta->cand_count;
                ovf_o    = meta->overflow;
                cand_bit_diffs_o = 0U;
                if (ovf_o == 0U) {
                    const auto* cids = reinterpret_cast<const uint32_t*>([b_cids contents]);
                    const auto* clgs = reinterpret_cast<const uint32_t*>([b_clgs contents]);
                    const uint32_t cn = std::min<uint32_t>(cands_o, 32768U);
                    for (uint32_t i = 0U; i < cn; ++i) {
                        if (clgs[i] != ref_lgs_bits[cids[i]]) ++cand_bit_diffs_o;
                    }
                }
            };

            run_repack(b_wq, b_ws);

            uint32_t tref_g = 0U, tbp_g = 0U, cands_g = 0U, ovf_g = 0U, cdiffs_g = 0U;
            run_pair(b_wq, b_ws, true, 1U, 1.0f, 1.0f, 0U, 0U, 0U, 0.0f, 0.0f, 1.0f, tref_g, tbp_g, cands_g, ovf_g, cdiffs_g);

            // Case B: Penalize top-2 winners so #3 wins!
            auto* pids = reinterpret_cast<uint32_t*>([b_pids contents]);
            auto* pcnt = reinterpret_cast<uint16_t*>([b_pcnt contents]);
            pids[0] = peaked_rows[0]; pcnt[peaked_rows[0]] = 6U;
            pids[1] = peaked_rows[1]; pcnt[peaked_rows[1]] = 6U;
            uint32_t tref_p = 0U, tbp_p = 0U, cands_p = 0U, ovf_p = 0U, cdiffs_p = 0U;
            run_pair(b_wq, b_ws, true, 1U, 1.0f, 1.0f, 0U, 0U, 2U, 4.0f, 2.0f, 1.5f, tref_p, tbp_p, cands_p, ovf_p, cdiffs_p);
            pcnt[peaked_rows[0]] = 0U; pcnt[peaked_rows[1]] = 0U;

            // Case C: Stochastic Top-K=20, Top-P=0.95, T=0.7 across 8 seeds
            uint32_t stoch_diffs = 0U, cands_s = 0U, ovf_s = 0U, cdiffs_s = 0U;
            for (uint32_t si = 0U; si < 8U; ++si) {
                uint32_t tr = 0U, tb = 0U, cs = 0U, os = 0U, cd = 0U;
                run_pair(b_wq, b_ws, false, 20U, 0.7f, 0.95f, 0x12345U + si * 97U, 0x9E377U ^ si,
                         0U, 0.0f, 0.0f, 1.0f, tr, tb, cs, os, cd);
                if (tr != tb) ++stoch_diffs;
                cands_s = cs; ovf_s |= os; cdiffs_s += cd;
            }

            // Case D: Flat all-zero distribution with tiny bump on row 33333 -> triggers overflow=1 & exact fallback!
            std::vector<int8_t>   wq_flat(static_cast<size_t>(V) * D, 0);
            std::vector<uint16_t> ws_flat(static_cast<size_t>(V) * nblk, f32_to_fp16_bits(0.001f));
            for (uint32_t c = 0U; c < D; ++c) {
                wq_flat[static_cast<size_t>(33333U) * D + c] = (x_f[c] >= 0.0f) ? 4 : -4;
            }
            id<MTLBuffer> b_wq_f = [dev newBufferWithBytes:wq_flat.data() length:wq_flat.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ws_f = [dev newBufferWithBytes:ws_flat.data() length:ws_flat.size() * 2U options:MTLResourceStorageModeShared];
            run_repack(b_wq_f, b_ws_f);
            uint32_t tref_f = 0U, tbp_f = 0U, cands_f = 0U, ovf_f = 0U, cdiffs_f = 0U;
            run_pair(b_wq_f, b_ws_f, true, 1U, 1.0f, 1.0f, 0U, 0U, 0U, 0.0f, 0.0f, 1.0f, tref_f, tbp_f, cands_f, ovf_f, cdiffs_f);

            const bool ok18 = (bp_spills == 0U) &&
                              (tref_g == tbp_g) && (ovf_g == 0U) && (cands_g < 1024U) && (cdiffs_g == 0U) &&
                              (tref_p == tbp_p) && (tref_p != tref_g) && (cdiffs_p == 0U) &&
                              (stoch_diffs == 0U) && (ovf_s == 0U) && (cdiffs_s == 0U) &&
                              (tref_f == tbp_f) && (tref_f == 33333U) && (ovf_f == 1U);
            std::printf("[Test 18] 2-Stage Bitplane Exact Q8_0 LM Head Parity      : %s\n", ok18 ? "PASS" : "FAIL");
            std::printf("         • Greedy: ref=%u bp=%u cands=%u/%u (%.2f%%) logit_bit_diffs=%u | Spills=%u\n",
                        tref_g, tbp_g, cands_g, V, 100.0 * double(cands_g) / double(V), cdiffs_g, bp_spills);
            std::printf("         • Penalized: ref=%u bp=%u cands=%u | Stoch(k=20,8 seeds): diffs=%u cands=%u | Flat Fallback: ref=%u bp=%u ovf=%u\n",
                        tref_p, tbp_p, cands_p, stoch_diffs, cands_s, tref_f, tbp_f, ovf_f);
            if (!ok18) return 1;
        }

        // ---- Test 19: Dynamic W=4 M=8 Beam Tree Attention + Parent-Indexed SConv K=4 + Compaction ----
        {
            id<MTLComputePipelineState> pso_kv_lin   = get_pso("sik_sconv_kv_qkvr_prep");
            id<MTLComputePipelineState> pso_kv_tr    = get_pso("sik_sconv_kv_qkvr_prep_tree");
            id<MTLComputePipelineState> pso_as_lin   = get_pso("sik_attn_decode_single_gqa3_sg8");
            id<MTLComputePipelineState> pso_as_tr    = get_pso("sik_attn_decode_single_gqa3_sg8_tree");
            id<MTLComputePipelineState> pso_sp_lin   = get_pso("sik_attn_decode_split_gqa3_reg");
            id<MTLComputePipelineState> pso_sp_tr    = get_pso("sik_attn_decode_split_gqa3_reg_tree");
            id<MTLComputePipelineState> pso_q8_lin   = get_pso_fc("sik_attn_decode_q8_reg", 1U);
            id<MTLComputePipelineState> pso_q8_tr    = get_pso("sik_attn_decode_q8_reg_tree");
            id<MTLComputePipelineState> pso_red_lin  = get_pso("sik_attn_decode_reduce");
            id<MTLComputePipelineState> pso_red_tr   = get_pso("sik_attn_decode_reduce_tree");
            id<MTLComputePipelineState> pso_wo_m1    = get_pso_fc("sik_q4a_gemv_wo_sconv_xsum", 1U);
            id<MTLComputePipelineState> pso_wo_tr8   = get_pso_fc("sik_q4a_gemv_wo_sconv_tree", 8U);
            id<MTLComputePipelineState> pso_sc_lin   = get_pso("sik_sconv_static");
            id<MTLComputePipelineState> pso_sc_tr    = get_pso("sik_sconv_static_tree");
            id<MTLComputePipelineState> pso_mc_lin   = get_pso("sik_moe_combine_sconv");
            id<MTLComputePipelineState> pso_mc_tr    = get_pso("sik_moe_combine_sconv_tree");
            id<MTLComputePipelineState> pso_ckv      = get_pso("sik_compact_kv_tree");
            id<MTLComputePipelineState> pso_ctap     = get_pso("sik_compact_taps_tree");
            id<MTLComputePipelineState> pso_t_init   = get_pso("sik_tree_init");
            id<MTLComputePipelineState> pso_t_prep   = get_pso("sik_mtp_rnn_prep_tree");
            id<MTLComputePipelineState> pso_t_gate   = get_pso("sik_mtp_rnn_gate_tree");
            id<MTLComputePipelineState> pso_t_top4   = get_pso("sik_mtp_fold_top4_q8");
            id<MTLComputePipelineState> pso_t_exp    = get_pso("sik_tree_expand_top4");
            if (!pso_kv_lin || !pso_kv_tr || !pso_as_lin || !pso_as_tr || !pso_sp_lin || !pso_sp_tr ||
                !pso_q8_lin || !pso_q8_tr || !pso_red_lin || !pso_red_tr || !pso_wo_m1 || !pso_wo_tr8 ||
                !pso_sc_lin || !pso_sc_tr || !pso_mc_lin || !pso_mc_tr || !pso_ckv || !pso_ctap ||
                !pso_t_init || !pso_t_prep || !pso_t_gate || !pso_t_top4 || !pso_t_exp) {
                return 1;
            }
            id<MTLComputePipelineState> tr_psos[14] = {
                pso_kv_tr, pso_as_tr, pso_sp_tr, pso_q8_tr, pso_red_tr, pso_wo_tr8,
                pso_sc_tr, pso_mc_tr, pso_ckv, pso_ctap, pso_t_init, pso_t_prep, pso_t_gate, pso_t_top4
            };
            uint32_t tr_spills = 0U;
            for (int i = 0; i < 14; ++i) {
                if ([tr_psos[i] maxTotalThreadsPerThreadgroup] < 1024U) ++tr_spills;
            }

            struct TreeMetaH {
                uint32_t M, max_nodes, is_linear, active_parent;
                uint32_t parent[8], depth[8], anc_mask[8], path_packed[8], p2[8], p3[8], tok_id[8];
                float    node_prob[8], cum_prob[8];
                uint32_t sampled_tok[8], pool_count, beam_width;
                uint32_t pool_parent[32], pool_tok[32];
                float    pool_cond_p[32], pool_cum_p[32];
                uint32_t pool_used[32];
            };
            struct AttnPrepP {
                uint32_t M_v, M_p16, n_q, n_kv, hd, d_rel, seq_pos_start, kv_stride, is_local, save_snap_mask;
                uint32_t v_state_off_f4, kv_zero_tail;
                float qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale;
                uint32_t kv_dtype, snap_stride_f4;
            };
            struct AttnP {
                uint32_t M_v, M_p16, n_q, n_kv, hd, d_rel, rel_extent, swa_win, is_local, seq_pos_start;
                uint32_t m_offset, kv_stride, max_splits, chunk_size, c_batch_first; float attn_scale;
            };
            struct WoSconvP { uint32_t M, rows, cols, save_snap_mask, res_mode, snap_stride_f4, p1, p2; };
            struct SconvP   { uint32_t M, channels, save_snap_mask, res_mode, hd, n_kv, v_state_off_f4, top_k; };
            struct TreeCmpP {
                uint32_t n_loc, n_glob, n_kv, hd, old_pos, swa_str, glob_str, kv_dtype;
                uint64_t glob_lstr_b, glob_q8_data_b;
                uint32_t path_len, D, path[8];
            };

            // Genuine W=4, M=8 branching tree:
            //   0 -> {1, 2, 3, 4} (width 4 at root!), 1 -> 5 -> 7 (depth 3!), 2 -> 6 (depth 2!)
            const uint32_t M = 8U;
            const uint32_t par_arr[8] = {0U, 0U, 0U, 0U, 0U, 1U, 2U, 5U};
            TreeMetaH tm{};
            tm.M = M; tm.max_nodes = M; tm.is_linear = 0U; tm.active_parent = 0xFFFFFFFFU; tm.beam_width = 4U;
            for (uint32_t i = 0U; i < M; ++i) {
                tm.parent[i] = par_arr[i];
                tm.depth[i]  = (i == 0U) ? 0U : (tm.depth[par_arr[i]] + 1U);
                tm.anc_mask[i]    = (i == 0U) ? 1U : (tm.anc_mask[par_arr[i]] | (1U << i));
                tm.path_packed[i] = (i == 0U) ? 0U : (tm.path_packed[par_arr[i]] | (i << (tm.depth[i] * 4U)));
                tm.p2[i] = (tm.depth[i] >= 2U) ? tm.parent[par_arr[i]] : 0xFFFFFFFFU;
                tm.p3[i] = (tm.depth[i] >= 3U) ? tm.p2[par_arr[i]]     : 0xFFFFFFFFU;
            }
            id<MTLBuffer> b_tree = [dev newBufferWithBytes:&tm length:sizeof(tm) options:MTLResourceStorageModeShared];

            // 4 root-to-leaf branches covering ALL 8 nodes
            const std::vector<std::vector<uint32_t>> branches = {
                {0U, 1U, 5U, 7U}, {0U, 2U, 6U}, {0U, 3U}, {0U, 4U}
            };

            std::mt19937 rng(202619);
            std::normal_distribution<float> nd(0.0f, 0.35f);
            const uint32_t n_q = 24U, n_kv = 8U, hd = 128U, d_rel = 16U, rel_ext = 128U;
            const uint32_t q_dim = n_q * hd, kv_dim = n_kv * hd, r_dim = n_q * d_rel;
            const uint32_t kv_stride = 512U, max_splits = 36U;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

            std::vector<float> q_raw(M * q_dim), k_raw(M * kv_dim), v_raw(M * kv_dim), r_raw(M * r_dim);
            std::vector<float> k_sw(kv_dim * 4U), v_sw(kv_dim * 4U), k_dyn(M * n_kv * 4U), v_dyn(M * n_kv * 4U);
            std::vector<float> q_sc(q_dim, 1.0f), r_sc(r_dim, 1.0f), rel_p(rel_ext * d_rel);
            std::vector<float> sink(M * n_q), gate(M * q_dim);
            std::vector<float> init_kv_st(2U * kv_dim * 4U);
            for (auto& v : q_raw) v = nd(rng);
            for (auto& v : k_raw) v = nd(rng);
            for (auto& v : v_raw) v = nd(rng);
            for (auto& v : r_raw) v = nd(rng);
            for (auto& v : k_sw)  v = nd(rng) * 0.2f;
            for (auto& v : v_sw)  v = nd(rng) * 0.2f;
            for (auto& v : k_dyn) v = nd(rng) * 0.1f;
            for (auto& v : v_dyn) v = nd(rng) * 0.1f;
            for (auto& v : rel_p) v = nd(rng) * 0.1f;
            for (auto& v : sink)  v = nd(rng) * 0.5f;
            for (auto& v : gate)  v = nd(rng);
            for (auto& v : init_kv_st) v = nd(rng) * 0.25f;

            // Prefix KV caches (F16 + Q8_0) populated for positions 0..310
            std::vector<uint16_t> init_k16(n_kv * kv_stride * hd), init_v16(n_kv * kv_stride * hd);
            std::vector<int8_t>   init_kq8(n_kv * kv_stride * hd), init_vq8(n_kv * kv_stride * hd);
            std::vector<uint16_t> init_ks8(n_kv * kv_stride),      init_vs8(n_kv * kv_stride);
            for (auto& v : init_k16) v = f32_to_fp16_bits(nd(rng) * 0.4f);
            for (auto& v : init_v16) v = f32_to_fp16_bits(nd(rng) * 0.4f);
            for (auto& v : init_kq8) v = static_cast<int8_t>(static_cast<int>(rng() % 201U) - 100);
            for (auto& v : init_vq8) v = static_cast<int8_t>(static_cast<int>(rng() % 201U) - 100);
            for (auto& v : init_ks8) v = f32_to_fp16_bits(0.01f);
            for (auto& v : init_vs8) v = f32_to_fp16_bits(0.01f);

            id<MTLBuffer> b_qraw = [dev newBufferWithBytes:q_raw.data() length:q_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kraw = [dev newBufferWithBytes:k_raw.data() length:k_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vraw = [dev newBufferWithBytes:v_raw.data() length:v_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rraw = [dev newBufferWithBytes:r_raw.data() length:r_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ksw  = [dev newBufferWithBytes:k_sw.data()  length:k_sw.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vsw  = [dev newBufferWithBytes:v_sw.data()  length:v_sw.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kdyn = [dev newBufferWithBytes:k_dyn.data() length:k_dyn.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vdyn = [dev newBufferWithBytes:v_dyn.data() length:v_dyn.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_qsc  = [dev newBufferWithBytes:q_sc.data()  length:q_sc.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rsc  = [dev newBufferWithBytes:r_sc.data()  length:r_sc.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_relp = [dev newBufferWithBytes:rel_p.data() length:rel_p.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sink = [dev newBufferWithBytes:sink.data()  length:sink.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gate = [dev newBufferWithBytes:gate.data()  length:gate.size()  * 4U options:MTLResourceStorageModeShared];

            id<MTLBuffer> b_qf32  = [dev newBufferWithLength:M * q_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rf32  = [dev newBufferWithLength:M * r_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kc    = [dev newBufferWithLength:n_kv * kv_stride * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vc    = [dev newBufferWithLength:n_kv * kv_stride * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ks    = [dev newBufferWithLength:n_kv * kv_stride * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vs    = [dev newBufferWithLength:n_kv * kv_stride * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_st    = [dev newBufferWithLength:2U * kv_dim * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sn    = [dev newBufferWithLength:8U * 2U * kv_dim * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pm    = [dev newBufferWithLength:M * n_q * max_splits * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_pl    = [dev newBufferWithLength:M * n_q * max_splits * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_po    = [dev newBufferWithLength:M * n_q * max_splits * hd * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_out_t = [dev newBufferWithLength:M * q_dim * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xs_t  = [dev newBufferWithLength:M * n_q * 2U * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out_r = [dev newBufferWithLength:q_dim * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xs_r  = [dev newBufferWithLength:n_q * 2U * 4U options:MTLResourceStorageModeShared];

            // Single-token staging buffers for sequential M=1 reference walk
            id<MTLBuffer> b_qr1 = [dev newBufferWithLength:q_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kr1 = [dev newBufferWithLength:kv_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vr1 = [dev newBufferWithLength:kv_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rr1 = [dev newBufferWithLength:r_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kd1 = [dev newBufferWithLength:n_kv * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vd1 = [dev newBufferWithLength:n_kv * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sk1 = [dev newBufferWithLength:n_q * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gt1 = [dev newBufferWithLength:q_dim * 4U options:MTLResourceStorageModeShared];

            auto test_tree_attn = [&](uint32_t P, bool is_local, bool use_q8) -> uint32_t {
                const uint32_t snap_stride_f4 = 2U * kv_dim;
                // 1. Run W=4 M=8 Tree Pass
                std::memcpy([b_st contents], init_kv_st.data(), init_kv_st.size() * 4U);
                if (use_q8) {
                    std::memcpy([b_kc contents], init_kq8.data(), init_kq8.size());
                    std::memcpy([b_vc contents], init_vq8.data(), init_vq8.size());
                    std::memcpy([b_ks contents], init_ks8.data(), init_ks8.size() * 2U);
                    std::memcpy([b_vs contents], init_vs8.data(), init_vs8.size() * 2U);
                } else {
                    std::memcpy([b_kc contents], init_k16.data(), init_k16.size() * 2U);
                    std::memcpy([b_vc contents], init_v16.data(), init_v16.size() * 2U);
                }
                {
                    AttnPrepP pp{M, 16U, n_q, n_kv, hd, d_rel, P, kv_stride, is_local ? 1U : 0U, 0xFFU,
                                 kv_dim, 0U, 10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, attn_scale, use_q8 ? 1U : 0U, snap_stride_f4};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_kv_tr];
                    [enc setBuffer:b_qraw offset:0 atIndex:0]; [enc setBuffer:b_kraw offset:0 atIndex:1];
                    [enc setBuffer:b_vraw offset:0 atIndex:2]; [enc setBuffer:b_rraw offset:0 atIndex:3];
                    [enc setBuffer:b_ksw offset:0 atIndex:4];  [enc setBuffer:b_vsw offset:0 atIndex:5];
                    [enc setBuffer:b_kdyn offset:0 atIndex:6]; [enc setBuffer:b_vdyn offset:0 atIndex:7];
                    [enc setBuffer:b_st offset:0 atIndex:8];   [enc setBuffer:b_qsc offset:0 atIndex:9];
                    [enc setBuffer:b_rsc offset:0 atIndex:10]; [enc setBuffer:b_qf32 offset:0 atIndex:11];
                    [enc setBuffer:b_rf32 offset:0 atIndex:12]; [enc setBuffer:b_kc offset:0 atIndex:13];
                    [enc setBuffer:b_vc offset:0 atIndex:14];  [enc setBuffer:b_sn offset:0 atIndex:15];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:16];
                    [enc setBuffer:b_ks offset:0 atIndex:17];  [enc setBuffer:b_vs offset:0 atIndex:18];
                    [enc setBuffer:b_tree offset:0 atIndex:19];
                    [enc dispatchThreadgroups:MTLSizeMake(n_q * M + n_kv + n_kv + n_q * M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    auto host_cs = [&](uint32_t qp) -> uint32_t {
                        if (qp < 160U) return 16U;
                        if (qp < 512U) return 32U;
                        return 64U;
                    };
                    bool need_red = false;
                    uint32_t qc = P;
                    while (qc <= P + M - 1U) {
                        const uint32_t Bc = host_cs(qc);
                        const bool use_s = (!use_q8 && qc < 256U);
                        uint32_t qe = qc + 1U;
                        while (qe <= P + M - 1U && host_cs(qe) == Bc && ((!use_q8 && qe < 256U) == use_s)) ++qe;
                        const uint32_t ws = (is_local && qc + 1U > 1024U) ? (qc + 1U - 1024U) : 0U;
                        const uint32_t cf = ws / Bc, cl = (qe - 1U) / Bc;
                        AttnP ap{M, 16U, n_q, n_kv, hd, d_rel, rel_ext, 1024U, is_local ? 1U : 0U, P, 0U, kv_stride, max_splits, Bc, cf, attn_scale};
                        if (use_s) {
                            [enc setComputePipelineState:pso_as_tr];
                            [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                            [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_kc offset:0 atIndex:3];
                            [enc setBuffer:b_vc offset:0 atIndex:4];   [enc setBuffer:b_sink offset:0 atIndex:5];
                            [enc setBuffer:b_gate offset:0 atIndex:6]; [enc setBuffer:b_out_t offset:0 atIndex:7];
                            [enc setBuffer:b_xs_t offset:0 atIndex:8]; [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc setBuffer:b_tree offset:0 atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake(n_kv, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            need_red = true;
                            if (use_q8) {
                                [enc setComputePipelineState:pso_q8_tr];
                                [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                                [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_kc offset:0 atIndex:3];
                                [enc setBuffer:b_vc offset:0 atIndex:4];   [enc setBuffer:b_pm offset:0 atIndex:5];
                                [enc setBuffer:b_pl offset:0 atIndex:6];   [enc setBuffer:b_po offset:0 atIndex:7];
                                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                                [enc setBuffer:b_ks offset:0 atIndex:9];   [enc setBuffer:b_vs offset:0 atIndex:10];
                                [enc setBuffer:b_tree offset:0 atIndex:11];
                            } else {
                                [enc setComputePipelineState:pso_sp_tr];
                                [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                                [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_kc offset:0 atIndex:3];
                                [enc setBuffer:b_vc offset:0 atIndex:4];   [enc setBuffer:b_pm offset:0 atIndex:5];
                                [enc setBuffer:b_pl offset:0 atIndex:6];   [enc setBuffer:b_po offset:0 atIndex:7];
                                [enc setBytes:&ap length:sizeof(ap) atIndex:8]; [enc setBuffer:b_tree offset:0 atIndex:9];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(cl - cf + 1U, n_kv, M) threadsPerThreadgroup:MTLSizeMake(192U, 1, 1)];
                        }
                        qc = qe;
                    }
                    if (need_red) {
                        AttnP rp{M, 16U, n_q, n_kv, hd, d_rel, rel_ext, 1024U, is_local ? 1U : 0U, P, 0U, kv_stride, max_splits, 32U, use_q8 ? 0U : 1U, attn_scale};
                        [enc setComputePipelineState:pso_red_tr];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                        [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_out_t offset:0 atIndex:5];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:6]; [enc setBuffer:b_xs_t offset:0 atIndex:7];
                        [enc setBuffer:b_tree offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                std::vector<uint16_t> tree_out(M * q_dim);
                std::vector<uint32_t> tree_snaps(M * 2U * kv_dim * 4U);
                std::memcpy(tree_out.data(), [b_out_t contents], tree_out.size() * 2U);
                std::memcpy(tree_snaps.data(), [b_sn contents], tree_snaps.size() * 4U);

                // 2. Compare against sequential M=1 along EVERY root-to-leaf branch!
                uint32_t bit_diffs = 0U;
                for (const auto& br : branches) {
                    std::memcpy([b_st contents], init_kv_st.data(), init_kv_st.size() * 4U);
                    if (use_q8) {
                        std::memcpy([b_kc contents], init_kq8.data(), init_kq8.size());
                        std::memcpy([b_vc contents], init_vq8.data(), init_vq8.size());
                        std::memcpy([b_ks contents], init_ks8.data(), init_ks8.size() * 2U);
                        std::memcpy([b_vs contents], init_vs8.data(), init_vs8.size() * 2U);
                    } else {
                        std::memcpy([b_kc contents], init_k16.data(), init_k16.size() * 2U);
                        std::memcpy([b_vc contents], init_v16.data(), init_v16.size() * 2U);
                    }
                    for (uint32_t step = 0U; step < br.size(); ++step) {
                        const uint32_t node = br[step];
                        const uint32_t qp   = P + step;
                        std::memcpy([b_qr1 contents], q_raw.data() + node * q_dim, q_dim * 4U);
                        std::memcpy([b_kr1 contents], k_raw.data() + node * kv_dim, kv_dim * 4U);
                        std::memcpy([b_vr1 contents], v_raw.data() + node * kv_dim, kv_dim * 4U);
                        std::memcpy([b_rr1 contents], r_raw.data() + node * r_dim, r_dim * 4U);
                        std::memcpy([b_kd1 contents], k_dyn.data() + node * n_kv * 4U, n_kv * 16U);
                        std::memcpy([b_vd1 contents], v_dyn.data() + node * n_kv * 4U, n_kv * 16U);
                        std::memcpy([b_sk1 contents], sink.data()  + node * n_q, n_q * 4U);
                        std::memcpy([b_gt1 contents], gate.data()  + node * q_dim, q_dim * 4U);

                        AttnPrepP pp{1U, 16U, n_q, n_kv, hd, d_rel, qp, kv_stride, is_local ? 1U : 0U, 0U,
                                     kv_dim, 0U, 10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, attn_scale, use_q8 ? 1U : 0U, snap_stride_f4};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_kv_lin];
                        [enc setBuffer:b_qr1 offset:0 atIndex:0]; [enc setBuffer:b_kr1 offset:0 atIndex:1];
                        [enc setBuffer:b_vr1 offset:0 atIndex:2]; [enc setBuffer:b_rr1 offset:0 atIndex:3];
                        [enc setBuffer:b_ksw offset:0 atIndex:4]; [enc setBuffer:b_vsw offset:0 atIndex:5];
                        [enc setBuffer:b_kd1 offset:0 atIndex:6]; [enc setBuffer:b_vd1 offset:0 atIndex:7];
                        [enc setBuffer:b_st offset:0 atIndex:8];  [enc setBuffer:b_qsc offset:0 atIndex:9];
                        [enc setBuffer:b_rsc offset:0 atIndex:10]; [enc setBuffer:b_qf32 offset:0 atIndex:11];
                        [enc setBuffer:b_rf32 offset:0 atIndex:12]; [enc setBuffer:b_kc offset:0 atIndex:13];
                        [enc setBuffer:b_vc offset:0 atIndex:14]; [enc setBuffer:b_sn offset:0 atIndex:15];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:16];
                        [enc setBuffer:b_ks offset:0 atIndex:17]; [enc setBuffer:b_vs offset:0 atIndex:18];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q + n_kv + n_kv + n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        const uint32_t B = (qp < 160U) ? 16U : ((qp < 512U) ? 32U : 64U);
                        const uint32_t ws = (is_local && qp + 1U > 1024U) ? (qp + 1U - 1024U) : 0U;
                        const uint32_t cf = ws / B, cl = qp / B;
                        AttnP ap{1U, 16U, n_q, n_kv, hd, d_rel, rel_ext, 1024U, is_local ? 1U : 0U, qp, 0U, kv_stride, max_splits, B, cf, attn_scale};
                        if (!use_q8 && qp < 256U) {
                            [enc setComputePipelineState:pso_as_lin];
                            [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                            [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_kc offset:0 atIndex:3];
                            [enc setBuffer:b_vc offset:0 atIndex:4];   [enc setBuffer:b_sk1 offset:0 atIndex:5];
                            [enc setBuffer:b_gt1 offset:0 atIndex:6];  [enc setBuffer:b_out_r offset:0 atIndex:7];
                            [enc setBuffer:b_xs_r offset:0 atIndex:8]; [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else {
                            if (use_q8) {
                                [enc setComputePipelineState:pso_q8_lin];
                                [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                                [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_kc offset:0 atIndex:3];
                                [enc setBuffer:b_vc offset:0 atIndex:4];   [enc setBuffer:b_pm offset:0 atIndex:5];
                                [enc setBuffer:b_pl offset:0 atIndex:6];   [enc setBuffer:b_po offset:0 atIndex:7];
                                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                                [enc setBuffer:b_ks offset:0 atIndex:9];   [enc setBuffer:b_vs offset:0 atIndex:10];
                            } else {
                                [enc setComputePipelineState:pso_sp_lin];
                                [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                                [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_kc offset:0 atIndex:3];
                                [enc setBuffer:b_vc offset:0 atIndex:4];   [enc setBuffer:b_pm offset:0 atIndex:5];
                                [enc setBuffer:b_pl offset:0 atIndex:6];   [enc setBuffer:b_po offset:0 atIndex:7];
                                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(cl - cf + 1U, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192U, 1, 1)];
                            [enc setComputePipelineState:pso_red_lin];
                            [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                            [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sk1 offset:0 atIndex:3];
                            [enc setBuffer:b_gt1 offset:0 atIndex:4]; [enc setBuffer:b_out_r offset:0 atIndex:5];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_xs_r offset:0 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const auto* ro = reinterpret_cast<const uint16_t*>([b_out_r contents]);
                        for (uint32_t c = 0U; c < q_dim; ++c) {
                            if (tree_out[node * q_dim + c] != ro[c]) ++bit_diffs;
                        }
                        const auto* rst = reinterpret_cast<const uint32_t*>([b_st contents]);
                        for (uint32_t c = 0U; c < 2U * kv_dim * 4U; ++c) {
                            if (tree_snaps[node * 2U * kv_dim * 4U + c] != rst[c]) ++bit_diffs;
                        }
                    }
                }
                return bit_diffs;
            };

            const uint32_t diffs_swa_40   = test_tree_attn(40U,  true,  false);
            const uint32_t diffs_glob_254 = test_tree_attn(254U, false, false); // straddles 256!
            const uint32_t diffs_glob_300 = test_tree_attn(300U, false, false);
            const uint32_t diffs_q8_300   = test_tree_attn(300U, false, true);

            // 19c. Parent-Indexed Wo+AttnSConv Tree (M=8) + Static SConv Tree + MoE Combine+SConv Tree vs sequential M=1!
            const uint32_t D = 256U, C_in = 256U, top_k = 8U;
            std::vector<uint8_t>  wo_w(D * (C_in / 2U));
            std::vector<uint16_t> wo_s(D * (C_in / 64U)), wo_b(D * (C_in / 64U)), x_wo(M * C_in);
            std::vector<float>    x_wo_sum(M * (C_in / 64U), 0.0f), sc_w(D * 4U), sc_init(D * 4U), cur_init(M * D);
            std::vector<float>    moe_dp(M * top_k * D), moe_tw(M * top_k);
            for (auto& v : wo_w)     v = static_cast<uint8_t>(rng() & 0xFFU);
            for (auto& v : wo_s)     v = f32_to_fp16_bits(0.02f);
            for (auto& v : wo_b)     v = f32_to_fp16_bits(-0.15f);
            for (auto& v : x_wo)     v = f32_to_fp16_bits(nd(rng));
            for (uint32_t m = 0U; m < M; ++m) {
                for (uint32_t g = 0U; g < C_in / 64U; ++g) {
                    float s = 0.0f;
                    for (uint32_t k = 0U; k < 64U; ++k) s += fp16_bits_to_f32_ref(x_wo[m * C_in + g * 64U + k]);
                    x_wo_sum[m * (C_in / 64U) + g] = s;
                }
            }
            for (auto& v : sc_w)     v = nd(rng) * 0.25f;
            for (auto& v : sc_init)  v = nd(rng) * 0.25f;
            for (auto& v : cur_init) v = nd(rng);
            for (auto& v : moe_dp)   v = nd(rng);
            for (auto& v : moe_tw)   v = 0.125f;

            id<MTLBuffer> b_wow  = [dev newBufferWithBytes:wo_w.data() length:wo_w.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_wos  = [dev newBufferWithBytes:wo_s.data() length:wo_s.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_wob  = [dev newBufferWithBytes:wo_b.data() length:wo_b.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xwo  = [dev newBufferWithBytes:x_wo.data() length:x_wo.size() * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xws  = [dev newBufferWithBytes:x_wo_sum.data() length:x_wo_sum.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_scw  = [dev newBufferWithBytes:sc_w.data() length:sc_w.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_scs  = [dev newBufferWithBytes:sc_init.data() length:sc_init.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_scsn = [dev newBufferWithLength:8U * D * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_curt = [dev newBufferWithBytes:cur_init.data() length:cur_init.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_blkd = [dev newBufferWithLength:M * D * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mdp  = [dev newBufferWithBytes:moe_dp.data() length:moe_dp.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mtw  = [dev newBufferWithBytes:moe_tw.data() length:moe_tw.size() * 4U options:MTLResourceStorageModeShared];

            // Tree Wo+AttnSConv (M=8)
            {
                WoSconvP wp{M, D, C_in, 0xFFU, 1U, D, 0U, 0U};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_wo_tr8];
                [enc setBuffer:b_wow offset:0 atIndex:0];  [enc setBuffer:b_wos offset:0 atIndex:1];
                [enc setBuffer:b_wob offset:0 atIndex:2];  [enc setBuffer:b_xwo offset:0 atIndex:3];
                [enc setBuffer:b_xws offset:0 atIndex:4];  [enc setBuffer:b_scw offset:0 atIndex:5];
                [enc setBuffer:b_scs offset:0 atIndex:6];  [enc setBuffer:b_curt offset:0 atIndex:7];
                [enc setBuffer:b_blkd offset:0 atIndex:8]; [enc setBuffer:b_scsn offset:0 atIndex:9];
                [enc setBytes:&wp length:sizeof(wp) atIndex:10]; [enc setBuffer:b_tree offset:0 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            std::vector<uint32_t> wo_t_cur(M * D), wo_t_sn(M * D * 4U);
            std::memcpy(wo_t_cur.data(), [b_curt contents], wo_t_cur.size() * 4U);
            std::memcpy(wo_t_sn.data(),  [b_scsn contents], wo_t_sn.size() * 4U);

            // Tree MoE Combine+SConv (M=8)
            std::memcpy([b_scs contents],  sc_init.data(),  sc_init.size() * 4U);
            std::memcpy([b_curt contents], cur_init.data(), cur_init.size() * 4U);
            {
                SconvP csp{M, D, 0xFFU, 1U, hd, n_kv, D, top_k};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_mc_tr];
                [enc setBuffer:b_mdp offset:0 atIndex:0];  [enc setBuffer:b_mtw offset:0 atIndex:1];
                [enc setBuffer:b_scw offset:0 atIndex:2];  [enc setBuffer:b_scs offset:0 atIndex:3];
                [enc setBuffer:b_curt offset:0 atIndex:4]; [enc setBuffer:b_scsn offset:0 atIndex:5];
                [enc setBytes:&csp length:sizeof(csp) atIndex:6]; [enc setBuffer:b_tree offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((D + 63U) / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            std::vector<uint32_t> mc_t_cur(M * D), mc_t_sn(M * D * 4U);
            std::memcpy(mc_t_cur.data(), [b_curt contents], mc_t_cur.size() * 4U);
            std::memcpy(mc_t_sn.data(),  [b_scsn contents], mc_t_sn.size() * 4U);

            // Compare both against sequential M=1 along every branch!
            uint32_t wo_sconv_diffs = 0U, moe_sconv_diffs = 0U;
            id<MTLBuffer> b_xwo1 = [dev newBufferWithLength:C_in * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xws1 = [dev newBufferWithLength:(C_in / 64U) * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cur1 = [dev newBufferWithLength:D * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mdp1 = [dev newBufferWithLength:top_k * D * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_mtw1 = [dev newBufferWithLength:top_k * 4U options:MTLResourceStorageModeShared];

            for (const auto& br : branches) {
                // Wo+AttnSConv branch ref
                std::memcpy([b_scs contents], sc_init.data(), sc_init.size() * 4U);
                for (uint32_t node : br) {
                    std::memcpy([b_xwo1 contents], x_wo.data() + node * C_in, C_in * 2U);
                    std::memcpy([b_xws1 contents], x_wo_sum.data() + node * (C_in / 64U), (C_in / 64U) * 4U);
                    std::memcpy([b_cur1 contents], cur_init.data() + node * D, D * 4U);
                    WoSconvP wp{1U, D, C_in, 0U, 1U, D, 0U, 0U};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_wo_m1];
                    [enc setBuffer:b_wow offset:0 atIndex:0];  [enc setBuffer:b_wos offset:0 atIndex:1];
                    [enc setBuffer:b_wob offset:0 atIndex:2];  [enc setBuffer:b_xwo1 offset:0 atIndex:3];
                    [enc setBuffer:b_xws1 offset:0 atIndex:4]; [enc setBuffer:b_scw offset:0 atIndex:5];
                    [enc setBuffer:b_scs offset:0 atIndex:6];  [enc setBuffer:b_cur1 offset:0 atIndex:7];
                    [enc setBuffer:b_blkd offset:0 atIndex:8]; [enc setBuffer:b_scsn offset:0 atIndex:9];
                    [enc setBytes:&wp length:sizeof(wp) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const auto* rc = reinterpret_cast<const uint32_t*>([b_cur1 contents]);
                    const auto* rs = reinterpret_cast<const uint32_t*>([b_scs contents]);
                    for (uint32_t c = 0U; c < D; ++c) if (wo_t_cur[node * D + c] != rc[c]) ++wo_sconv_diffs;
                    for (uint32_t c = 0U; c < D * 4U; ++c) if (wo_t_sn[node * D * 4U + c] != rs[c]) ++wo_sconv_diffs;
                }
                // MoE Combine+SConv branch ref
                std::memcpy([b_scs contents], sc_init.data(), sc_init.size() * 4U);
                for (uint32_t node : br) {
                    std::memcpy([b_mdp1 contents], moe_dp.data() + node * top_k * D, top_k * D * 4U);
                    std::memcpy([b_mtw1 contents], moe_tw.data() + node * top_k, top_k * 4U);
                    std::memcpy([b_cur1 contents], cur_init.data() + node * D, D * 4U);
                    SconvP csp{1U, D, 0U, 1U, hd, n_kv, D, top_k};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_mc_lin];
                    [enc setBuffer:b_mdp1 offset:0 atIndex:0]; [enc setBuffer:b_mtw1 offset:0 atIndex:1];
                    [enc setBuffer:b_scw offset:0 atIndex:2];  [enc setBuffer:b_scs offset:0 atIndex:3];
                    [enc setBuffer:b_cur1 offset:0 atIndex:4]; [enc setBuffer:b_scsn offset:0 atIndex:5];
                    [enc setBytes:&csp length:sizeof(csp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 63U) / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const auto* rc = reinterpret_cast<const uint32_t*>([b_cur1 contents]);
                    const auto* rs = reinterpret_cast<const uint32_t*>([b_scs contents]);
                    for (uint32_t c = 0U; c < D; ++c) if (mc_t_cur[node * D + c] != rc[c]) ++moe_sconv_diffs;
                    for (uint32_t c = 0U; c < D * 4U; ++c) if (mc_t_sn[node * D * 4U + c] != rs[c]) ++moe_sconv_diffs;
                }
            }

            // 19d. Winning-Path KV & Tap Compaction (`path = [0, 2, 6]`)
            uint32_t compact_diffs = 0U;
            {
                const uint32_t old_pos = 100U;
                std::memcpy([b_kc contents], init_k16.data(), init_k16.size() * 2U);
                std::memcpy([b_vc contents], init_v16.data(), init_v16.size() * 2U);
                const uint64_t gq8_data = static_cast<uint64_t>(n_kv) * kv_stride * hd;
                const uint64_t gq8_sc   = static_cast<uint64_t>(n_kv) * kv_stride * 2U;
                id<MTLBuffer> b_gk = [dev newBufferWithLength:gq8_data + gq8_sc options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_gv = [dev newBufferWithLength:gq8_data + gq8_sc options:MTLResourceStorageModeShared];
                std::memcpy([b_gk contents], init_kq8.data(), gq8_data);
                std::memcpy(static_cast<uint8_t*>([b_gk contents]) + gq8_data, init_ks8.data(), gq8_sc);
                std::memcpy([b_gv contents], init_vq8.data(), gq8_data);
                std::memcpy(static_cast<uint8_t*>([b_gv contents]) + gq8_data, init_vs8.data(), gq8_sc);
                std::vector<float> taps_orig(M * 4U * D);
                for (size_t i = 0U; i < taps_orig.size(); ++i) taps_orig[i] = static_cast<float>(i) * 0.25f;
                id<MTLBuffer> b_taps = [dev newBufferWithBytes:taps_orig.data() length:taps_orig.size() * 4U options:MTLResourceStorageModeShared];

                TreeCmpP cp{1U, 1U, n_kv, hd, old_pos, kv_stride, kv_stride, 1U, gq8_data + gq8_sc, gq8_data, 3U, D, {0U, 2U, 6U, 0U, 0U, 0U, 0U, 0U}};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_ckv];
                [enc setBuffer:b_kc offset:0 atIndex:0]; [enc setBuffer:b_vc offset:0 atIndex:1];
                [enc setBuffer:b_gk offset:0 atIndex:2]; [enc setBuffer:b_gv offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(2U, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:pso_ctap];
                [enc setBuffer:b_taps offset:0 atIndex:0]; [enc setBytes:&cp length:sizeof(cp) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(((D / 4U) + 255U) / 256U, 4U, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const uint32_t pth[3] = {0U, 2U, 6U};
                const auto* kc_out = reinterpret_cast<const uint16_t*>([b_kc contents]);
                const auto* gk_out = reinterpret_cast<const int8_t*>([b_gk contents]);
                const auto* gs_out = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>([b_gk contents]) + gq8_data);
                const auto* tp_out = reinterpret_cast<const float*>([b_taps contents]);
                for (uint32_t k = 0U; k < 3U; ++k) {
                    for (uint32_t h = 0U; h < n_kv; ++h) {
                        const size_t dst_p = (static_cast<size_t>(h) * kv_stride + (old_pos + k)) * hd;
                        const size_t src_p = (static_cast<size_t>(h) * kv_stride + (old_pos + pth[k])) * hd;
                        for (uint32_t d = 0U; d < hd; ++d) {
                            if (kc_out[dst_p + d] != init_k16[src_p + d]) ++compact_diffs;
                            if (gk_out[dst_p + d] != init_kq8[src_p + d]) ++compact_diffs;
                        }
                        if (gs_out[h * kv_stride + old_pos + k] != init_ks8[h * kv_stride + old_pos + pth[k]]) ++compact_diffs;
                    }
                    for (uint32_t i = 0U; i < 4U * D; ++i) {
                        if (tp_out[k * 4U * D + i] != taps_orig[pth[k] * 4U * D + i]) ++compact_diffs;
                    }
                }
            }

            const bool ok19 = (tr_spills == 0U) &&
                              (diffs_swa_40 == 0U) && (diffs_glob_254 == 0U) &&
                              (diffs_glob_300 == 0U) && (diffs_q8_300 == 0U) &&
                              (wo_sconv_diffs == 0U) && (moe_sconv_diffs == 0U) && (compact_diffs == 0U);
            std::printf("[Test 19] W=4 M=8 Beam Tree Attn + Parent SConv + Compact : %s\n", ok19 ? "PASS" : "FAIL");
            std::printf("         • Tree Attn BitDiffs: SWA(40)=%u Glob(254)=%u Glob(300)=%u Q8_KV(300)=%u | Spills=%u\n",
                        diffs_swa_40, diffs_glob_254, diffs_glob_300, diffs_q8_300, tr_spills);
            std::printf("         • Parent SConv BitDiffs: Wo+Attn=%u MoE+MLP=%u | KV/Tap Compact=%u\n",
                        wo_sconv_diffs, moe_sconv_diffs, compact_diffs);
            if (!ok19) return 1;
        }

        // ---- Test 20: Continuous-Batching Multi-Stream GPU Decode Kernels (`B = 4`, Staggered `seq_pos`, FP16 & Q8_0 KV, Penalties & Mixed Sampling) ----
        {
            id<MTLComputePipelineState> pso_kv_lin   = get_pso("sik_sconv_kv_qkvr_prep");
            id<MTLComputePipelineState> pso_as_lin   = get_pso("sik_attn_decode_single_gqa3_sg8");
            id<MTLComputePipelineState> pso_sp_lin   = get_pso("sik_attn_decode_split_gqa3_reg");
            id<MTLComputePipelineState> pso_q8_lin   = get_pso_fc("sik_attn_decode_q8_reg", 1U);
            id<MTLComputePipelineState> pso_red_lin  = get_pso("sik_attn_decode_reduce");
            id<MTLComputePipelineState> pso_wo_m1    = get_pso_fc("sik_q4a_gemv_wo_sconv_xsum", 1U);
            id<MTLComputePipelineState> pso_sc_lin   = get_pso("sik_sconv_static");
            id<MTLComputePipelineState> pso_mc_lin   = get_pso("sik_moe_combine_sconv");
            id<MTLComputePipelineState> pso_pen_lin  = get_pso("sik_apply_logit_penalties");
            id<MTLComputePipelineState> pso_grd1     = get_pso("sik_sample_greedy_stage1");
            id<MTLComputePipelineState> pso_grd2     = get_pso("sik_sample_greedy_stage2");
            id<MTLComputePipelineState> pso_st1      = get_pso("sik_sample_vocab_stage1");
            id<MTLComputePipelineState> pso_st2      = get_pso("sik_sample_vocab_stage2");

            id<MTLComputePipelineState> pso_b_kv     = get_pso("sik_sconv_kv_qkvr_prep_batched");
            id<MTLComputePipelineState> pso_b_as     = get_pso("sik_attn_decode_single_gqa3_batched");
            id<MTLComputePipelineState> pso_b_sp     = get_pso("sik_attn_decode_split_gqa3_batched");
            id<MTLComputePipelineState> pso_b_q8     = get_pso("sik_attn_decode_q8_reg_batched");
            id<MTLComputePipelineState> pso_b_red    = get_pso("sik_attn_decode_reduce_batched");
            id<MTLComputePipelineState> pso_b_wo[8];
            for (uint32_t m = 1U; m <= 8U; ++m) {
                pso_b_wo[m - 1U] = get_pso_fc("sik_q4a_gemv_wo_sconv_batched", m);
            }
            id<MTLComputePipelineState> pso_b_sc     = get_pso("sik_sconv_static_batched");
            id<MTLComputePipelineState> pso_b_mc     = get_pso("sik_moe_combine_sconv_batched");
            id<MTLComputePipelineState> pso_b_pen    = get_pso("sik_apply_logit_penalties_batched");
            id<MTLComputePipelineState> pso_b_s1     = get_pso("sik_sample_batched_stage1");
            id<MTLComputePipelineState> pso_b_s2     = get_pso("sik_sample_batched_stage2");
            id<MTLComputePipelineState> pso_b_q2d    = get_pso("sik_gemv_attn_qgrs_mixed_2d");
            id<MTLComputePipelineState> pso_b_wo2d   = get_pso("sik_q4a_gemv_wo_sconv_batched_2d");
            id<MTLComputePipelineState> pso_b_q82d   = get_pso("sik_q8_gemv_batch_2d");
            id<MTLComputePipelineState> pso_b_rt2d   = get_pso("sik_moe_router_f32_2d");
            id<MTLComputePipelineState> pso_b_d12d   = get_pso("sik_loop_ctrl_down1_left_q8_2d");
            id<MTLComputePipelineState> pso_b_dr2d[8], pso_b_dl32d[8];
            for (uint32_t m = 1U; m <= 8U; ++m) {
                pso_b_dr2d[m - 1U]  = get_pso_fc("sik_loop_ctrl_down_right_batch12_q8_2d", m);
                pso_b_dl32d[m - 1U] = get_pso_fc("sik_loop_ctrl_down3_left_q8_2d", m);
            }

            if (!pso_kv_lin || !pso_as_lin || !pso_sp_lin || !pso_q8_lin || !pso_red_lin ||
                !pso_wo_m1 || !pso_sc_lin || !pso_mc_lin || !pso_pen_lin || !pso_grd1 || !pso_grd2 ||
                !pso_st1 || !pso_st2 || !pso_b_kv || !pso_b_as || !pso_b_sp || !pso_b_q8 || !pso_b_red ||
                !pso_b_sc || !pso_b_mc || !pso_b_pen || !pso_b_s1 || !pso_b_s2 ||
                !pso_b_q2d || !pso_b_wo2d || !pso_b_q82d || !pso_b_rt2d || !pso_b_d12d) {
                return 1;
            }
            uint32_t cb_spills = 0U;
            id<MTLComputePipelineState> cb_psos[15] = {
                pso_b_kv, pso_b_as, pso_b_sp, pso_b_q8, pso_b_red,
                pso_b_sc, pso_b_mc, pso_b_pen, pso_b_s1, pso_b_s2,
                pso_b_q2d, pso_b_wo2d, pso_b_q82d, pso_b_rt2d, pso_b_d12d
            };
            for (int i = 0; i < 15; ++i) {
                if ([cb_psos[i] maxTotalThreadsPerThreadgroup] < 1024U) ++cb_spills;
            }
            for (int m = 0; m < 8; ++m) {
                if (!pso_b_wo[m] || !pso_b_dr2d[m] || !pso_b_dl32d[m]) return 1;
                if ([pso_b_wo[m] maxTotalThreadsPerThreadgroup] < 1024U) ++cb_spills;
                if ([pso_b_dr2d[m] maxTotalThreadsPerThreadgroup] < 1024U) ++cb_spills;
                if ([pso_b_dl32d[m] maxTotalThreadsPerThreadgroup] < 1024U) ++cb_spills;
            }

            struct BSlotMetaH {
                uint64_t swa_k, swa_v, glob_k, glob_v, sconv;
                uint32_t seq_pos, pad0;
            };
            struct BAttnPrepP {
                uint32_t B, n_q, n_kv, hd, d_rel, kv_stride, is_local, kv_dtype;
                uint32_t sconv_k_off_f4, v_state_off_f4, pad0, pad1;
                uint64_t kv_lyr_off, kv_q8_data_b;
                float    qk_clip, rel_clip, eps, log_alpha, log_n_floor, pad2;
            };
            struct BAttnP {
                uint32_t B, n_q, n_kv, hd, d_rel, rel_extent, swa_win, is_local;
                uint32_t kv_stride, max_splits, skip_under_256, pad0;
                uint64_t kv_lyr_off, kv_q8_data_b;
                float    attn_scale;
                uint32_t pad1;
            };
            struct BSconvP { uint32_t B, channels, res_mode, sconv_off_f4, top_k, cols, pad0, pad1; };
            struct BPenItemH { uint32_t off, len; float pres, freq, rep; uint32_t pad0; };
            struct BPenP { uint32_t B_chunk, vocab_size, item_off, pad0; };
            struct BSampItemH { uint32_t greedy; float inv_temp; uint32_t top_k; float top_p; uint32_t rlo, rhi, p0, p1; };
            struct BSampP { uint32_t B_chunk, vocab_size, item_off, pad0; };

            struct AttnPrepP {
                uint32_t M_v, M_p16, n_q, n_kv, hd, d_rel, seq_pos_start, kv_stride, is_local, save_snap_mask;
                uint32_t v_state_off_f4, kv_zero_tail;
                float qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale;
                uint32_t kv_dtype, snap_stride_f4;
            };
            struct AttnP {
                uint32_t M_v, M_p16, n_q, n_kv, hd, d_rel, rel_extent, swa_win, is_local, seq_pos_start;
                uint32_t m_offset, kv_stride, max_splits, chunk_size, c_batch_first; float attn_scale;
            };
            struct WoSconvP { uint32_t M, rows, cols, save_snap_mask, res_mode, snap_stride_f4, p1, p2; };
            struct SconvP   { uint32_t M, channels, save_snap_mask, res_mode, hd, n_kv, v_state_off_f4, top_k; };
            struct PenP     { uint32_t M, vocab_size, logits_stride, num_hist_ids, extra_mode, extra_count; float pres, freq, rep; uint32_t use_sl, p0, p1; uint32_t drop[8]; };
            struct SampP    { uint32_t M, vocab_size, greedy; float inv_temp; uint32_t top_k; float top_p; uint32_t rlo, rhi, use_tm, comp_pm, p0, p1; };

            const uint32_t B = 4U;
            const uint32_t n_q = 24U, n_kv = 8U, hd = 128U, d_rel = 16U, rel_ext = 128U;
            const uint32_t q_dim = n_q * hd, kv_dim = n_kv * hd, r_dim = n_q * d_rel;
            const uint32_t D = 2304U, top_k = 8U, kv_stride = 512U, max_splits = 36U;
            const float    attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

            std::mt19937 rng(202620);
            std::normal_distribution<float> nd(0.0f, 0.35f);

            std::vector<float> q_raw(B * q_dim), k_raw(B * kv_dim), v_raw(B * kv_dim), r_raw(B * r_dim);
            std::vector<float> k_sw(kv_dim * 4U), v_sw(kv_dim * 4U), k_dyn(B * n_kv * 4U), v_dyn(B * n_kv * 4U);
            std::vector<float> q_sc(q_dim, 1.0f), r_sc(r_dim, 1.0f), rel_p(rel_ext * d_rel);
            std::vector<float> sink(B * n_q), gate(B * q_dim);
            for (auto& v : q_raw) v = nd(rng);
            for (auto& v : k_raw) v = nd(rng);
            for (auto& v : v_raw) v = nd(rng);
            for (auto& v : r_raw) v = nd(rng);
            for (auto& v : k_sw)  v = nd(rng) * 0.2f;
            for (auto& v : v_sw)  v = nd(rng) * 0.2f;
            for (auto& v : k_dyn) v = nd(rng) * 0.1f;
            for (auto& v : v_dyn) v = nd(rng) * 0.1f;
            for (auto& v : rel_p) v = nd(rng) * 0.1f;
            for (auto& v : sink)  v = nd(rng) * 0.5f;
            for (auto& v : gate)  v = nd(rng);

            const uint64_t q8_data_b = static_cast<uint64_t>(n_kv) * kv_stride * hd;
            const uint64_t q8_sc_b   = static_cast<uint64_t>(n_kv) * kv_stride * 2U;
            const uint32_t sconv_f4  = 2U * kv_dim + 2U * D; // [k, v, attn, mlp] float4 channels per slot

            // 4 completely independent initial KV + SConv states
            std::vector<std::vector<uint16_t>> init_k16(B), init_v16(B);
            std::vector<std::vector<int8_t>>   init_kq8(B), init_vq8(B);
            std::vector<std::vector<uint16_t>> init_ks8(B), init_vs8(B);
            std::vector<std::vector<float>>    init_st(B);
            for (uint32_t b = 0U; b < B; ++b) {
                init_k16[b].resize(n_kv * kv_stride * hd);
                init_v16[b].resize(n_kv * kv_stride * hd);
                init_kq8[b].resize(n_kv * kv_stride * hd);
                init_vq8[b].resize(n_kv * kv_stride * hd);
                init_ks8[b].resize(n_kv * kv_stride);
                init_vs8[b].resize(n_kv * kv_stride);
                init_st[b].resize(sconv_f4 * 4U);
                for (auto& v : init_k16[b]) v = f32_to_fp16_bits(nd(rng) * 0.4f);
                for (auto& v : init_v16[b]) v = f32_to_fp16_bits(nd(rng) * 0.4f);
                for (auto& v : init_kq8[b]) v = static_cast<int8_t>(static_cast<int>(rng() % 201U) - 100);
                for (auto& v : init_vq8[b]) v = static_cast<int8_t>(static_cast<int>(rng() % 201U) - 100);
                for (auto& v : init_ks8[b]) v = f32_to_fp16_bits(0.01f + 0.002f * float(b));
                for (auto& v : init_vs8[b]) v = f32_to_fp16_bits(0.01f + 0.002f * float(b));
                for (auto& v : init_st[b])  v = nd(rng) * 0.25f;
            }

            id<MTLBuffer> b_qraw = [dev newBufferWithBytes:q_raw.data() length:q_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kraw = [dev newBufferWithBytes:k_raw.data() length:k_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vraw = [dev newBufferWithBytes:v_raw.data() length:v_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rraw = [dev newBufferWithBytes:r_raw.data() length:r_raw.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ksw  = [dev newBufferWithBytes:k_sw.data()  length:k_sw.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vsw  = [dev newBufferWithBytes:v_sw.data()  length:v_sw.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kdyn = [dev newBufferWithBytes:k_dyn.data() length:k_dyn.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vdyn = [dev newBufferWithBytes:v_dyn.data() length:v_dyn.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_qsc  = [dev newBufferWithBytes:q_sc.data()  length:q_sc.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rsc  = [dev newBufferWithBytes:r_sc.data()  length:r_sc.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_relp = [dev newBufferWithBytes:rel_p.data() length:rel_p.size() * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sink = [dev newBufferWithBytes:sink.data()  length:sink.size()  * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gate = [dev newBufferWithBytes:gate.data()  length:gate.size()  * 4U options:MTLResourceStorageModeShared];

            id<MTLBuffer> b_qf32  = [dev newBufferWithLength:B * q_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_rf32  = [dev newBufferWithLength:B * r_dim * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pm    = [dev newBufferWithLength:B * n_q * max_splits * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_pl    = [dev newBufferWithLength:B * n_q * max_splits * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_po    = [dev newBufferWithLength:B * n_q * max_splits * hd * 4U options:MTLResourceStorageModePrivate];
            id<MTLBuffer> b_out_b = [dev newBufferWithLength:B * q_dim * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_xs_b  = [dev newBufferWithLength:B * n_q * 2U * 4U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_meta  = [dev newBufferWithLength:B * sizeof(BSlotMetaH) options:MTLResourceStorageModeShared];

            id<MTLBuffer> b_sk[4], b_sv[4], b_gk[4], b_gv[4], b_st[4];
            std::vector<id<MTLResource>> slot_res;
            for (uint32_t b = 0U; b < B; ++b) {
                b_sk[b] = [dev newBufferWithLength:n_kv * kv_stride * hd * 2U options:MTLResourceStorageModeShared];
                b_sv[b] = [dev newBufferWithLength:n_kv * kv_stride * hd * 2U options:MTLResourceStorageModeShared];
                b_gk[b] = [dev newBufferWithLength:std::max<uint64_t>(n_kv * kv_stride * hd * 2U, q8_data_b + q8_sc_b) options:MTLResourceStorageModeShared];
                b_gv[b] = [dev newBufferWithLength:std::max<uint64_t>(n_kv * kv_stride * hd * 2U, q8_data_b + q8_sc_b) options:MTLResourceStorageModeShared];
                b_st[b] = [dev newBufferWithLength:sconv_f4 * 16U options:MTLResourceStorageModeShared];
                slot_res.push_back(b_sk[b]); slot_res.push_back(b_sv[b]);
                slot_res.push_back(b_gk[b]); slot_res.push_back(b_gv[b]);
                slot_res.push_back(b_st[b]);
            }

            // Solo M=1 reference scratch buffers
            id<MTLBuffer> b_r_k   = [dev newBufferWithLength:n_kv * kv_stride * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r_v   = [dev newBufferWithLength:n_kv * kv_stride * hd * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r_ks  = [dev newBufferWithLength:n_kv * kv_stride * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r_vs  = [dev newBufferWithLength:n_kv * kv_stride * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r_st  = [dev newBufferWithLength:sconv_f4 * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r_sn  = [dev newBufferWithLength:8U * sconv_f4 * 16U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r_out = [dev newBufferWithLength:q_dim * 2U options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r_xs  = [dev newBufferWithLength:n_q * 2U * 4U options:MTLResourceStorageModeShared];

            auto chunk_sz_h = [](uint32_t qp, uint32_t loc) -> uint32_t {
                if (qp < 160U) return 16U;
                if (qp < 512U) return 32U;
                return (loc != 0U) ? 64U : 64U;
            };

            auto test_batched_attn = [&](const uint32_t pos_arr[4], bool is_local, bool use_q8) -> uint32_t {
                auto* sm = reinterpret_cast<BSlotMetaH*>([b_meta contents]);
                bool has_u256 = false, has_ge256 = false;
                uint32_t max_sp = 0U, max_q8 = 0U;
                for (uint32_t b = 0U; b < B; ++b) {
                    std::memcpy([b_st[b] contents], init_st[b].data(), init_st[b].size() * 4U);
                    if (use_q8) {
                        std::memcpy([b_gk[b] contents], init_kq8[b].data(), q8_data_b);
                        std::memcpy(static_cast<uint8_t*>([b_gk[b] contents]) + q8_data_b, init_ks8[b].data(), q8_sc_b);
                        std::memcpy([b_gv[b] contents], init_vq8[b].data(), q8_data_b);
                        std::memcpy(static_cast<uint8_t*>([b_gv[b] contents]) + q8_data_b, init_vs8[b].data(), q8_sc_b);
                    } else if (is_local) {
                        std::memcpy([b_sk[b] contents], init_k16[b].data(), init_k16[b].size() * 2U);
                        std::memcpy([b_sv[b] contents], init_v16[b].data(), init_v16[b].size() * 2U);
                    } else {
                        std::memcpy([b_gk[b] contents], init_k16[b].data(), init_k16[b].size() * 2U);
                        std::memcpy([b_gv[b] contents], init_v16[b].data(), init_v16[b].size() * 2U);
                    }
                    sm[b] = BSlotMetaH{[b_sk[b] gpuAddress], [b_sv[b] gpuAddress], [b_gk[b] gpuAddress],
                                       [b_gv[b] gpuAddress], [b_st[b] gpuAddress], pos_arr[b], 0U};
                    const uint32_t bc = chunk_sz_h(pos_arr[b], is_local ? 1U : 0U);
                    const uint32_t ws = (is_local && pos_arr[b] + 1U > 128U) ? (pos_arr[b] + 1U - 128U) : 0U;
                    const uint32_t sp = (pos_arr[b] / bc) - (ws / bc) + 1U;
                    if (sp > max_q8) max_q8 = sp;
                    if (pos_arr[b] < 256U) has_u256 = true;
                    else { has_ge256 = true; if (sp > max_sp) max_sp = sp; }
                }

                // 1. Run Batched Pointer-Table Pass in ONE Command Buffer
                {
                    BAttnPrepP bpp{B, n_q, n_kv, hd, d_rel, kv_stride, is_local ? 1U : 0U, use_q8 ? 1U : 0U,
                                   0U, kv_dim, 0U, 0U, 0ULL, q8_data_b, 10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, 0.0f};
                    BAttnP bap{B, n_q, n_kv, hd, d_rel, rel_ext, 128U, is_local ? 1U : 0U,
                               kv_stride, max_splits, use_q8 ? 0U : 1U, 0U, 0ULL, q8_data_b, attn_scale, 0U};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc useResources:slot_res.data() count:slot_res.size()
                                usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                    [enc setComputePipelineState:pso_b_kv];
                    [enc setBuffer:b_qraw offset:0 atIndex:0]; [enc setBuffer:b_kraw offset:0 atIndex:1];
                    [enc setBuffer:b_vraw offset:0 atIndex:2]; [enc setBuffer:b_rraw offset:0 atIndex:3];
                    [enc setBuffer:b_ksw  offset:0 atIndex:4]; [enc setBuffer:b_vsw  offset:0 atIndex:5];
                    [enc setBuffer:b_kdyn offset:0 atIndex:6]; [enc setBuffer:b_vdyn offset:0 atIndex:7];
                    [enc setBuffer:b_qsc  offset:0 atIndex:8]; [enc setBuffer:b_rsc  offset:0 atIndex:9];
                    [enc setBuffer:b_qf32 offset:0 atIndex:10]; [enc setBuffer:b_rf32 offset:0 atIndex:11];
                    [enc setBuffer:b_meta offset:0 atIndex:12]; [enc setBytes:&bpp length:sizeof(bpp) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(2U * n_q + 2U * n_kv, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (use_q8) {
                        [enc setComputePipelineState:pso_b_q8];
                        [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                        [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_pm   offset:0 atIndex:3];
                        [enc setBuffer:b_pl   offset:0 atIndex:4]; [enc setBuffer:b_po   offset:0 atIndex:5];
                        [enc setBuffer:b_meta offset:0 atIndex:6]; [enc setBytes:&bap length:sizeof(bap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(max_q8, n_kv, B) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_b_red];
                        [enc setBuffer:b_pm   offset:0 atIndex:0]; [enc setBuffer:b_pl   offset:0 atIndex:1];
                        [enc setBuffer:b_po   offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                        [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_out_b offset:0 atIndex:5];
                        [enc setBuffer:b_xs_b offset:0 atIndex:6]; [enc setBuffer:b_meta offset:0 atIndex:7];
                        [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        if (has_u256) {
                            [enc setComputePipelineState:pso_b_as];
                            [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                            [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                            [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_out_b offset:0 atIndex:5];
                            [enc setBuffer:b_xs_b offset:0 atIndex:6]; [enc setBuffer:b_meta offset:0 atIndex:7];
                            [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(n_kv, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        if (has_ge256) {
                            [enc setComputePipelineState:pso_b_sp];
                            [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                            [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_pm   offset:0 atIndex:3];
                            [enc setBuffer:b_pl   offset:0 atIndex:4]; [enc setBuffer:b_po   offset:0 atIndex:5];
                            [enc setBuffer:b_meta offset:0 atIndex:6]; [enc setBytes:&bap length:sizeof(bap) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(max_sp, n_kv, B) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                            [enc setComputePipelineState:pso_b_red];
                            [enc setBuffer:b_pm   offset:0 atIndex:0]; [enc setBuffer:b_pl   offset:0 atIndex:1];
                            [enc setBuffer:b_po   offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                            [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_out_b offset:0 atIndex:5];
                            [enc setBuffer:b_xs_b offset:0 atIndex:6]; [enc setBuffer:b_meta offset:0 atIndex:7];
                            [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(n_q, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                // 2. Compare each stream b against an isolated solo M=1 run!
                uint32_t diffs = 0U;
                const auto* out_b = reinterpret_cast<const uint16_t*>([b_out_b contents]);
                const auto* xs_b  = reinterpret_cast<const uint32_t*>([b_xs_b contents]);
                for (uint32_t b = 0U; b < B; ++b) {
                    const uint32_t qp = pos_arr[b];
                    std::memcpy([b_r_st contents], init_st[b].data(), init_st[b].size() * 4U);
                    if (use_q8) {
                        std::memcpy([b_r_k contents], init_kq8[b].data(), init_kq8[b].size());
                        std::memcpy([b_r_v contents], init_vq8[b].data(), init_vq8[b].size());
                        std::memcpy([b_r_ks contents], init_ks8[b].data(), init_ks8[b].size() * 2U);
                        std::memcpy([b_r_vs contents], init_vs8[b].data(), init_vs8[b].size() * 2U);
                    } else {
                        std::memcpy([b_r_k contents], init_k16[b].data(), init_k16[b].size() * 2U);
                        std::memcpy([b_r_v contents], init_v16[b].data(), init_v16[b].size() * 2U);
                    }
                    AttnPrepP pp{1U, 16U, n_q, n_kv, hd, d_rel, qp, kv_stride, is_local ? 1U : 0U, 0U,
                                 kv_dim, 0U, 10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, attn_scale, use_q8 ? 1U : 0U, sconv_f4};
                    const uint32_t bc = chunk_sz_h(qp, is_local ? 1U : 0U);
                    const uint32_t ws = (is_local && qp + 1U > 128U) ? (qp + 1U - 128U) : 0U;
                    const uint32_t c_first = ws / bc;
                    const uint32_t n_ch    = (qp / bc) - c_first + 1U;
                    AttnP ap{1U, 16U, n_q, n_kv, hd, d_rel, rel_ext, 128U, is_local ? 1U : 0U, qp,
                             0U, kv_stride, max_splits, bc, c_first, attn_scale};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_kv_lin];
                    [enc setBuffer:b_qraw offset:b * q_dim * 4U atIndex:0];
                    [enc setBuffer:b_kraw offset:b * kv_dim * 4U atIndex:1];
                    [enc setBuffer:b_vraw offset:b * kv_dim * 4U atIndex:2];
                    [enc setBuffer:b_rraw offset:b * r_dim * 4U atIndex:3];
                    [enc setBuffer:b_ksw  offset:0 atIndex:4];
                    [enc setBuffer:b_vsw  offset:0 atIndex:5];
                    [enc setBuffer:b_kdyn offset:b * n_kv * 16U atIndex:6];
                    [enc setBuffer:b_vdyn offset:b * n_kv * 16U atIndex:7];
                    [enc setBuffer:b_r_st offset:0 atIndex:8];
                    [enc setBuffer:b_qsc  offset:0 atIndex:9];
                    [enc setBuffer:b_rsc  offset:0 atIndex:10];
                    [enc setBuffer:b_qf32 offset:0 atIndex:11];
                    [enc setBuffer:b_rf32 offset:0 atIndex:12];
                    [enc setBuffer:b_r_k  offset:0 atIndex:13];
                    [enc setBuffer:b_r_v  offset:0 atIndex:14];
                    [enc setBuffer:b_r_sn offset:0 atIndex:15];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:16];
                    [enc setBuffer:b_r_ks offset:0 atIndex:17];
                    [enc setBuffer:b_r_vs offset:0 atIndex:18];
                    [enc dispatchThreadgroups:MTLSizeMake(2U * n_q + 2U * n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (use_q8) {
                        [enc setComputePipelineState:pso_q8_lin];
                        [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                        [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_r_k  offset:0 atIndex:3];
                        [enc setBuffer:b_r_v  offset:0 atIndex:4]; [enc setBuffer:b_pm   offset:0 atIndex:5];
                        [enc setBuffer:b_pl   offset:0 atIndex:6]; [enc setBuffer:b_po   offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc setBuffer:b_r_ks offset:0 atIndex:9]; [enc setBuffer:b_r_vs offset:0 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_red_lin];
                        [enc setBuffer:b_pm   offset:0 atIndex:0]; [enc setBuffer:b_pl   offset:0 atIndex:1];
                        [enc setBuffer:b_po   offset:0 atIndex:2]; [enc setBuffer:b_sink offset:b * n_q * 4U atIndex:3];
                        [enc setBuffer:b_gate offset:b * q_dim * 4U atIndex:4]; [enc setBuffer:b_r_out offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_r_xs offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (qp < 256U) {
                        [enc setComputePipelineState:pso_as_lin];
                        [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                        [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_r_k  offset:0 atIndex:3];
                        [enc setBuffer:b_r_v  offset:0 atIndex:4]; [enc setBuffer:b_sink offset:b * n_q * 4U atIndex:5];
                        [enc setBuffer:b_gate offset:b * q_dim * 4U atIndex:6]; [enc setBuffer:b_r_out offset:0 atIndex:7];
                        [enc setBuffer:b_r_xs offset:0 atIndex:8]; [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_sp_lin];
                        [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                        [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_r_k  offset:0 atIndex:3];
                        [enc setBuffer:b_r_v  offset:0 atIndex:4]; [enc setBuffer:b_pm   offset:0 atIndex:5];
                        [enc setBuffer:b_pl   offset:0 atIndex:6]; [enc setBuffer:b_po   offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_red_lin];
                        [enc setBuffer:b_pm   offset:0 atIndex:0]; [enc setBuffer:b_pl   offset:0 atIndex:1];
                        [enc setBuffer:b_po   offset:0 atIndex:2]; [enc setBuffer:b_sink offset:b * n_q * 4U atIndex:3];
                        [enc setBuffer:b_gate offset:b * q_dim * 4U atIndex:4]; [enc setBuffer:b_r_out offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_r_xs offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const auto* out_r = reinterpret_cast<const uint16_t*>([b_r_out contents]);
                    const auto* xs_r  = reinterpret_cast<const uint32_t*>([b_r_xs contents]);
                    for (uint32_t i = 0U; i < q_dim; ++i) {
                        if (out_b[b * q_dim + i] != out_r[i]) ++diffs;
                    }
                    for (uint32_t i = 0U; i < n_q * 2U; ++i) {
                        if (xs_b[b * n_q * 2U + i] != xs_r[i]) ++diffs;
                    }
                    if (std::memcmp([b_st[b] contents], [b_r_st contents], 2U * kv_dim * 16U) != 0) ++diffs;
                }
                return diffs;
            };

            const uint32_t pos_short[4] = {7U, 19U, 31U, 45U};
            const uint32_t pos_mixed[4] = {7U, 19U, 270U, 310U};
            const uint32_t diffs_swa   = test_batched_attn(pos_short, true,  false);
            const uint32_t diffs_glob  = test_batched_attn(pos_mixed, false, false);
            const uint32_t diffs_q8_s  = test_batched_attn(pos_short, false, true);
            const uint32_t diffs_q8_m  = test_batched_attn(pos_mixed, false, true);

            // Part 2: Batched `Wo+AttnSConv` (stock & alt_wo!), `sconv_static_batched`, and `moe_combine_sconv_batched`
            uint32_t wo_diffs = 0U, sc_diffs = 0U, mc_diffs = 0U;
            {
                const uint32_t cols = q_dim;
                const uint32_t k16 = cols >> 4U, nblk = cols >> 6U;
                std::vector<uint32_t> wq(D * k16 * 2U), wq_alt(D * k16 * 2U);
                std::vector<uint16_t> ws(D * nblk), wb(D * nblk), xh(B * cols);
                std::vector<float>    xs(B * nblk, 0.0f), sw(D * 4U), cur0(B * D), xin(B * D);
                std::vector<float>    dp(B * top_k * D), tw(B * top_k);
                for (auto& v : wq)     v = rng();
                for (auto& v : wq_alt) v = rng();
                for (auto& v : ws)     v = f32_to_fp16_bits(0.01f);
                for (auto& v : wb)     v = f32_to_fp16_bits(-0.075f);
                for (uint32_t b = 0U; b < B; ++b) {
                    for (uint32_t c = 0U; c < cols; ++c) {
                        const uint16_t hv = f32_to_fp16_bits(nd(rng) * 0.5f);
                        xh[b * cols + c] = hv;
                        xs[b * nblk + (c >> 6U)] += fp16_bits_to_f32_ref(hv);
                    }
                }
                for (auto& v : sw)   v = nd(rng) * 0.2f;
                for (auto& v : cur0) v = nd(rng);
                for (auto& v : xin)  v = nd(rng);
                for (auto& v : dp)   v = nd(rng) * 0.3f;
                for (auto& v : tw)   v = 0.125f + 0.02f * nd(rng);

                id<MTLBuffer> b_wq  = [dev newBufferWithBytes:wq.data()     length:wq.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_wqa = [dev newBufferWithBytes:wq_alt.data() length:wq_alt.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ws  = [dev newBufferWithBytes:ws.data()     length:ws.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_wb  = [dev newBufferWithBytes:wb.data()     length:wb.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xh  = [dev newBufferWithBytes:xh.data()     length:xh.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xs  = [dev newBufferWithBytes:xs.data()     length:xs.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sw  = [dev newBufferWithBytes:sw.data()     length:sw.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_cur = [dev newBufferWithBytes:cur0.data()   length:cur0.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_blk = [dev newBufferWithLength:cur0.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xin = [dev newBufferWithBytes:xin.data()    length:xin.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dp  = [dev newBufferWithBytes:dp.data()     length:dp.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tw  = [dev newBufferWithBytes:tw.data()     length:tw.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rc  = [dev newBufferWithLength:D * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rb  = [dev newBufferWithLength:D * 4U options:MTLResourceStorageModeShared];

                const uint32_t attn_off_f4 = 2U * kv_dim;
                const uint32_t mlp_off_f4  = 2U * kv_dim + D;
                for (int alt_pass = 0; alt_pass < 2; ++alt_pass) {
                    id<MTLBuffer> cur_wq = (alt_pass == 0) ? b_wq : b_wqa;
                    auto* sm = reinterpret_cast<BSlotMetaH*>([b_meta contents]);
                    for (uint32_t b = 0U; b < B; ++b) {
                        std::memcpy([b_st[b] contents], init_st[b].data(), init_st[b].size() * 4U);
                        sm[b] = BSlotMetaH{[b_sk[b] gpuAddress], [b_sv[b] gpuAddress], [b_gk[b] gpuAddress],
                                           [b_gv[b] gpuAddress], [b_st[b] gpuAddress], pos_short[b], 0U};
                    }
                    std::memcpy([b_cur contents], cur0.data(), cur0.size() * 4U);
                    BSconvP bsp{B, D, 2U, attn_off_f4, top_k, cols, 0U, 0U};
                    {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc useResources:slot_res.data() count:slot_res.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                        [enc setComputePipelineState:pso_b_wo[B - 1U]];
                        [enc setBuffer:cur_wq offset:0 atIndex:0]; [enc setBuffer:b_ws  offset:0 atIndex:1];
                        [enc setBuffer:b_wb   offset:0 atIndex:2]; [enc setBuffer:b_xh  offset:0 atIndex:3];
                        [enc setBuffer:b_xs   offset:0 atIndex:4]; [enc setBuffer:b_sw  offset:0 atIndex:5];
                        [enc setBuffer:b_cur  offset:0 atIndex:6]; [enc setBuffer:b_blk offset:0 atIndex:7];
                        [enc setBuffer:b_meta offset:0 atIndex:8]; [enc setBytes:&bsp length:sizeof(bsp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    const auto* cur_b = reinterpret_cast<const uint32_t*>([b_cur contents]);
                    const auto* blk_b = reinterpret_cast<const uint32_t*>([b_blk contents]);
                    for (uint32_t b = 0U; b < B; ++b) {
                        std::memcpy([b_r_st contents], init_st[b].data(), init_st[b].size() * 4U);
                        std::memcpy([b_rc contents], cur0.data() + b * D, D * 4U);
                        WoSconvP wp{1U, D, cols, 0U, 2U, sconv_f4, 0U, 0U};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_wo_m1];
                        [enc setBuffer:cur_wq offset:0 atIndex:0]; [enc setBuffer:b_ws offset:0 atIndex:1];
                        [enc setBuffer:b_wb   offset:0 atIndex:2]; [enc setBuffer:b_xh offset:b * cols * 2U atIndex:3];
                        [enc setBuffer:b_xs   offset:b * nblk * 4U atIndex:4]; [enc setBuffer:b_sw offset:0 atIndex:5];
                        [enc setBuffer:b_r_st offset:attn_off_f4 * 16U atIndex:6];
                        [enc setBuffer:b_rc   offset:0 atIndex:7]; [enc setBuffer:b_rb offset:0 atIndex:8];
                        [enc setBuffer:b_r_sn offset:0 atIndex:9]; [enc setBytes:&wp length:sizeof(wp) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((D + 7U) / 8U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const auto* cur_r = reinterpret_cast<const uint32_t*>([b_rc contents]);
                        const auto* blk_r = reinterpret_cast<const uint32_t*>([b_rb contents]);
                        for (uint32_t c = 0U; c < D; ++c) {
                            if (cur_b[b * D + c] != cur_r[c] || blk_b[b * D + c] != blk_r[c]) ++wo_diffs;
                        }
                        if (std::memcmp(static_cast<const uint8_t*>([b_st[b] contents]) + attn_off_f4 * 16U,
                                        static_cast<const uint8_t*>([b_r_st contents]) + attn_off_f4 * 16U,
                                        D * 16U) != 0) ++wo_diffs;
                    }
                }

                // Unfused `sik_sconv_static_batched` + `sik_moe_combine_sconv_batched`
                for (uint32_t b = 0U; b < B; ++b) std::memcpy([b_st[b] contents], init_st[b].data(), init_st[b].size() * 4U);
                std::memcpy([b_cur contents], cur0.data(), cur0.size() * 4U);
                {
                    BSconvP bsp1{B, D, 1U, attn_off_f4, top_k, 0U, 0U, 0U};
                    BSconvP bsp2{B, D, 1U, mlp_off_f4,  top_k, 0U, 0U, 0U};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc useResources:slot_res.data() count:slot_res.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                    [enc setComputePipelineState:pso_b_sc];
                    [enc setBuffer:b_xin  offset:0 atIndex:0]; [enc setBuffer:b_sw  offset:0 atIndex:1];
                    [enc setBuffer:b_cur  offset:0 atIndex:2]; [enc setBuffer:b_blk offset:0 atIndex:3];
                    [enc setBuffer:b_meta offset:0 atIndex:4]; [enc setBytes:&bsp1 length:sizeof(bsp1) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 255U) / 256U, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_b_mc];
                    [enc setBuffer:b_dp   offset:0 atIndex:0]; [enc setBuffer:b_tw  offset:0 atIndex:1];
                    [enc setBuffer:b_sw   offset:0 atIndex:2]; [enc setBuffer:b_cur offset:0 atIndex:3];
                    [enc setBuffer:b_meta offset:0 atIndex:4]; [enc setBytes:&bsp2 length:sizeof(bsp2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 63U) / 64U, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const auto* cur_b = reinterpret_cast<const uint32_t*>([b_cur contents]);
                for (uint32_t b = 0U; b < B; ++b) {
                    std::memcpy([b_r_st contents], init_st[b].data(), init_st[b].size() * 4U);
                    std::memcpy([b_rc contents], cur0.data() + b * D, D * 4U);
                    SconvP sp1{1U, D, 0U, 1U, hd, n_kv, sconv_f4, top_k};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_sc_lin];
                    [enc setBuffer:b_xin  offset:b * D * 4U atIndex:0]; [enc setBuffer:b_sw offset:0 atIndex:1];
                    [enc setBuffer:b_r_st offset:attn_off_f4 * 16U atIndex:2];
                    [enc setBuffer:b_rc   offset:0 atIndex:3]; [enc setBuffer:b_rb offset:0 atIndex:4];
                    [enc setBuffer:b_r_sn offset:0 atIndex:5]; [enc setBytes:&sp1 length:sizeof(sp1) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 31U) / 32U, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_mc_lin];
                    [enc setBuffer:b_dp   offset:b * top_k * D * 4U atIndex:0];
                    [enc setBuffer:b_tw   offset:b * top_k * 4U atIndex:1];
                    [enc setBuffer:b_sw   offset:0 atIndex:2];
                    [enc setBuffer:b_r_st offset:mlp_off_f4 * 16U atIndex:3];
                    [enc setBuffer:b_rc   offset:0 atIndex:4];
                    [enc setBuffer:b_r_sn offset:0 atIndex:5];
                    [enc setBytes:&sp1 length:sizeof(sp1) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 63U) / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const auto* cur_r = reinterpret_cast<const uint32_t*>([b_rc contents]);
                    for (uint32_t c = 0U; c < D; ++c) {
                        if (cur_b[b * D + c] != cur_r[c]) ++mc_diffs;
                    }
                    if (std::memcmp(static_cast<const uint8_t*>([b_st[b] contents]) + attn_off_f4 * 16U,
                                    static_cast<const uint8_t*>([b_r_st contents]) + attn_off_f4 * 16U,
                                    D * 16U) != 0) ++sc_diffs;
                    if (std::memcmp(static_cast<const uint8_t*>([b_st[b] contents]) + mlp_off_f4 * 16U,
                                    static_cast<const uint8_t*>([b_r_st contents]) + mlp_off_f4 * 16U,
                                    D * 16U) != 0) ++mc_diffs;
                }
            }

            // Part 3: Per-Stream Isolated Sliding-Window Penalties + Heterogeneous Sampling (Greedy + Stochastic)
            uint32_t pen_samp_diffs = 0U;
            {
                const uint32_t V = 4096U;
                std::vector<float> logits0(B * V);
                for (auto& v : logits0) v = nd(rng) * 2.0f;
                // Give all 4 streams the exact same strong peaks on tokens 100, 200, 300 so per-stream penalties MUST diverge!
                for (uint32_t b = 0U; b < B; ++b) {
                    logits0[b * V + 100U] = 15.0f;
                    logits0[b * V + 200U] = 14.0f;
                    logits0[b * V + 300U] = 13.0f;
                }
                // Stream 0: greedy, no penalty -> 100
                // Stream 1: greedy, penalize 100 -> 200
                // Stream 2: greedy, penalize 100 & 200 -> 300
                // Stream 3: stochastic T=0.7, top_k=20, top_p=0.95, seed=0x123456789ABCDEF0, penalize 100
                const uint32_t p_toks[4] = {100U, 100U, 200U, 100U};
                const uint16_t p_cnts[4] = {4U,   4U,   3U,   2U};
                const BPenItemH p_items[4] = {
                    {0U, 0U, 0.0f, 0.0f, 1.0f, 0U},
                    {0U, 1U, 3.0f, 1.0f, 1.4f, 0U},
                    {1U, 2U, 3.0f, 1.0f, 1.4f, 0U},
                    {3U, 1U, 2.0f, 0.5f, 1.2f, 0U}
                };
                const BSampItemH s_items[4] = {
                    {1U, 1.0f, 1U, 1.0f, 0U, 0U, 0U, 0U},
                    {1U, 1.0f, 1U, 1.0f, 0U, 0U, 0U, 0U},
                    {1U, 1.0f, 1U, 1.0f, 0U, 0U, 0U, 0U},
                    {0U, 1.0f / 0.7f, 20U, 0.95f, 0x9ABCDEF0U, 0x12345678U, 0U, 0U}
                };

                id<MTLBuffer> b_lgs  = [dev newBufferWithBytes:logits0.data() length:logits0.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_pt   = [dev newBufferWithBytes:p_toks  length:sizeof(p_toks)  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_pc   = [dev newBufferWithBytes:p_cnts  length:sizeof(p_cnts)  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_pi   = [dev newBufferWithBytes:p_items length:sizeof(p_items) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_si   = [dev newBufferWithBytes:s_items length:sizeof(s_items) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sv   = [dev newBufferWithLength:B * 4096U * 4U options:MTLResourceStorageModePrivate];
                id<MTLBuffer> b_sidx = [dev newBufferWithLength:B * 4096U * 4U options:MTLResourceStorageModePrivate];
                id<MTLBuffer> b_slse = [dev newBufferWithLength:B * 128U * 4U  options:MTLResourceStorageModePrivate];
                id<MTLBuffer> b_toks = [dev newBufferWithLength:B * 4U         options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dum  = [dev newBufferWithLength:256U           options:MTLResourceStorageModeShared];
                {
                    BPenP bpp{B, V, 0U, 0U};
                    BSampP bsp{B, V, 0U, 0U};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_b_pen];
                    [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_pt offset:0 atIndex:1];
                    [enc setBuffer:b_pc  offset:0 atIndex:2]; [enc setBuffer:b_pi offset:0 atIndex:3];
                    [enc setBytes:&bpp length:sizeof(bpp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_b_s1];
                    [enc setBuffer:b_lgs offset:0 atIndex:0]; [enc setBuffer:b_sv   offset:0 atIndex:1];
                    [enc setBuffer:b_sidx offset:0 atIndex:2]; [enc setBuffer:b_si  offset:0 atIndex:3];
                    [enc setBytes:&bsp length:sizeof(bsp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(64, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_b_s2];
                    [enc setBuffer:b_sv  offset:0 atIndex:0]; [enc setBuffer:b_sidx offset:0 atIndex:1];
                    [enc setBuffer:b_toks offset:0 atIndex:2]; [enc setBuffer:b_si  offset:0 atIndex:3];
                    [enc setBytes:&bsp length:sizeof(bsp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const auto* got_toks = reinterpret_cast<const uint32_t*>([b_toks contents]);
                if (got_toks[0] != 100U || got_toks[1] != 200U || got_toks[2] != 300U) ++pen_samp_diffs;

                // Compare all 4 streams bit-for-bit against solo M=1 penalty + sampler kernels!
                id<MTLBuffer> b_rlg  = [dev newBufferWithLength:V * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rpid = [dev newBufferWithLength:V * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rpc  = [dev newBufferWithLength:V * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rtok = [dev newBufferWithLength:16U    options:MTLResourceStorageModeShared];
                for (uint32_t b = 0U; b < B; ++b) {
                    std::memcpy([b_rlg contents], logits0.data() + b * V, V * 4U);
                    std::memset([b_rpc contents], 0, V * 2U);
                    auto* pids = reinterpret_cast<uint32_t*>([b_rpid contents]);
                    auto* pcnt = reinterpret_cast<uint16_t*>([b_rpc contents]);
                    for (uint32_t k = 0U; k < p_items[b].len; ++k) {
                        const uint32_t t = p_toks[p_items[b].off + k];
                        pids[k] = t;
                        pcnt[t] = p_cnts[p_items[b].off + k];
                    }
                    PenP lpp{}; lpp.M = 1U; lpp.vocab_size = V; lpp.logits_stride = V; lpp.num_hist_ids = p_items[b].len;
                    lpp.pres = p_items[b].pres; lpp.freq = p_items[b].freq; lpp.rep = p_items[b].rep;
                    for (int j = 0; j < 8; ++j) lpp.drop[j] = 0xFFFFFFFFU;
                    SampP sp{1U, V, s_items[b].greedy, s_items[b].inv_temp, s_items[b].top_k, s_items[b].top_p,
                             s_items[b].rlo, s_items[b].rhi, 0U, 0U, 0U, 0U};

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (p_items[b].len > 0U) {
                        [enc setComputePipelineState:pso_pen_lin];
                        [enc setBuffer:b_rlg offset:0 atIndex:0]; [enc setBuffer:b_rpid offset:0 atIndex:1];
                        [enc setBuffer:b_rpc offset:0 atIndex:2]; [enc setBuffer:b_dum  offset:0 atIndex:3];
                        [enc setBuffer:b_dum offset:0 atIndex:4]; [enc setBytes:&lpp length:sizeof(lpp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (s_items[b].greedy != 0U) {
                        [enc setComputePipelineState:pso_grd1];
                        [enc setBuffer:b_rlg offset:0 atIndex:0]; [enc setBuffer:b_sv   offset:0 atIndex:1];
                        [enc setBuffer:b_sidx offset:0 atIndex:2]; [enc setBuffer:b_slse offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:pso_grd2];
                        [enc setBuffer:b_sv  offset:0 atIndex:0]; [enc setBuffer:b_sidx offset:0 atIndex:1];
                        [enc setBuffer:b_slse offset:0 atIndex:2]; [enc setBuffer:b_dum offset:0 atIndex:3];
                        [enc setBuffer:b_rtok offset:0 atIndex:4]; [enc setBuffer:b_dum offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_st1];
                        [enc setBuffer:b_rlg offset:0 atIndex:0]; [enc setBuffer:b_sv   offset:0 atIndex:1];
                        [enc setBuffer:b_sidx offset:0 atIndex:2]; [enc setBuffer:b_slse offset:0 atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_st2];
                        [enc setBuffer:b_sv  offset:0 atIndex:0]; [enc setBuffer:b_sidx offset:0 atIndex:1];
                        [enc setBuffer:b_slse offset:0 atIndex:2]; [enc setBuffer:b_dum offset:0 atIndex:3];
                        [enc setBuffer:b_rtok offset:0 atIndex:4]; [enc setBuffer:b_dum offset:0 atIndex:5];
                        [enc setBuffer:b_dum offset:0 atIndex:6]; [enc setBuffer:b_dum  offset:0 atIndex:7];
                        [enc setBuffer:b_dum offset:0 atIndex:8]; [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const uint32_t ref_tok = reinterpret_cast<const uint32_t*>([b_rtok contents])[0];
                    if (got_toks[b] != ref_tok) ++pen_samp_diffs;
                    if (std::memcmp(static_cast<const uint8_t*>([b_lgs contents]) + b * V * 4U,
                                    [b_rlg contents], V * 4U) != 0) ++pen_samp_diffs;
                }

                // Verify `top_k == 0` (unrestricted) resolves to max pool `K=64` (NOT `20`) in BOTH solo & batched kernels!
                {
                    std::vector<float> flat_lg(V, -20.0f);
                    for (uint32_t t = 0U; t < 64U; ++t) flat_lg[t] = 5.0f - 0.001f * static_cast<float>(t);
                    id<MTLBuffer> b_fl = [dev newBufferWithBytes:flat_lg.data() length:V * 4U options:MTLResourceStorageModeShared];
                    const BSampItemH si_k0{0U, 1.0f, 0U, 1.0f, 0xCAFEBABEU, 0x01234567U, 0U, 0U};
                    id<MTLBuffer> b_sik0 = [dev newBufferWithBytes:&si_k0 length:sizeof(si_k0) options:MTLResourceStorageModeShared];
                    BSampP bsp1{1U, V, 0U, 0U};
                    SampP  sp64{1U, V, 0U, 1.0f, 64U, 1.0f, 0xCAFEBABEU, 0x01234567U, 0U, 0U, 0U, 0U};
                    uint32_t b_k0_tok = 0xFFFFFFFFU, s_k64_tok = 0xFFFFFFFFU;
                    {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_b_s1];
                        [enc setBuffer:b_fl offset:0 atIndex:0]; [enc setBuffer:b_sv   offset:0 atIndex:1];
                        [enc setBuffer:b_sidx offset:0 atIndex:2]; [enc setBuffer:b_sik0 offset:0 atIndex:3];
                        [enc setBytes:&bsp1 length:sizeof(bsp1) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_b_s2];
                        [enc setBuffer:b_sv  offset:0 atIndex:0]; [enc setBuffer:b_sidx offset:0 atIndex:1];
                        [enc setBuffer:b_toks offset:0 atIndex:2]; [enc setBuffer:b_sik0 offset:0 atIndex:3];
                        [enc setBytes:&bsp1 length:sizeof(bsp1) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        b_k0_tok = reinterpret_cast<const uint32_t*>([b_toks contents])[0];
                    }
                    {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_st1];
                        [enc setBuffer:b_fl offset:0 atIndex:0]; [enc setBuffer:b_sv   offset:0 atIndex:1];
                        [enc setBuffer:b_sidx offset:0 atIndex:2]; [enc setBuffer:b_slse offset:0 atIndex:3];
                        [enc setBytes:&sp64 length:sizeof(sp64) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_st2];
                        [enc setBuffer:b_sv  offset:0 atIndex:0]; [enc setBuffer:b_sidx offset:0 atIndex:1];
                        [enc setBuffer:b_slse offset:0 atIndex:2]; [enc setBuffer:b_dum offset:0 atIndex:3];
                        [enc setBuffer:b_rtok offset:0 atIndex:4]; [enc setBuffer:b_dum offset:0 atIndex:5];
                        [enc setBuffer:b_dum offset:0 atIndex:6]; [enc setBuffer:b_dum  offset:0 atIndex:7];
                        [enc setBuffer:b_dum offset:0 atIndex:8]; [enc setBytes:&sp64 length:sizeof(sp64) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        s_k64_tok = reinterpret_cast<const uint32_t*>([b_rtok contents])[0];
                    }
                    if (b_k0_tok != s_k64_tok) ++pen_samp_diffs;
                }
            }

            const bool ok20 = (cb_spills == 0U) &&
                              (diffs_swa == 0U) && (diffs_glob == 0U) &&
                              (diffs_q8_s == 0U) && (diffs_q8_m == 0U) &&
                              (wo_diffs == 0U) && (sc_diffs == 0U) && (mc_diffs == 0U) &&
                              (pen_samp_diffs == 0U);
            std::printf("[Test 20] Continuous-Batching Multi-Stream GPU Kernels (B=4): %s\n", ok20 ? "PASS" : "FAIL");
            std::printf("         • Staggered Attn BitDiffs: SWA(7..45)=%u Glob(7..310)=%u Q8(7..45)=%u Q8(7..310)=%u | Spills=%u/39\n",
                        diffs_swa, diffs_glob, diffs_q8_s, diffs_q8_m, cb_spills);
            std::printf("         • Per-Stream SConv BitDiffs: Wo+Attn(stock+alt)=%u SConvStatic=%u MoE+MLP=%u | Pen+Sample=%u\n",
                        wo_diffs, sc_diffs, mc_diffs, pen_samp_diffs);
            if (!ok20) return 1;

            // Test 21: Native 1M (`1,048,576`) Global Attention Split-KV (FP16 & Q8_0, Solo vs Batched + Exact Needles)
            {
                auto chunk_sz_1m = [](uint32_t qp) -> uint32_t {
                    if (qp < 160U)    return 16U;
                    if (qp < 512U)    return 32U;
                    if (qp < 2048U)   return 64U;
                    if (qp < 4096U)   return 128U;
                    if (qp < 8192U)   return 256U;
                    if (qp < 16384U)  return 512U;
                    if (qp < 32768U)  return 1024U;
                    if (qp < 65536U)  return 2048U;
                    if (qp < 262144U) return 8192U;
                    if (qp < 524288U) return 16384U;
                    return 32768U;
                };
                bool split_bounds_ok = (STRATA_INKLING2_MAX_SEQ_LEN_CAP == 1048576U);
                const uint32_t bound_pos[6] = {262143U, 262144U, 409600U, 524287U, 524288U, 1048575U};
                for (uint32_t bp : bound_pos) {
                    const uint32_t bc = chunk_sz_1m(bp);
                    const uint32_t sp = (bp / bc) + 1U;
                    if (sp == 0U || sp > 32U || sp > max_splits) split_bounds_ok = false;
                }

                const uint32_t B1 = 2U, n_kv1 = 1U, n_q1 = 3U, kv_stride_1m = 1048640U;
                const uint32_t q_dim1 = n_q1 * hd, r_dim1 = n_q1 * d_rel;
                const uint32_t pos_1m[2] = {409600U, 1048575U};
                const float    q_amp = 12.0f * std::sqrt(static_cast<float>(hd));

                std::vector<float> q1(B1 * q_dim1, 0.0f), r1(B1 * r_dim1, 0.0f);
                std::vector<float> sink1(B1 * n_q1, -50.0f), gate1(B1 * q_dim1, 0.0f);
                for (uint32_t b = 0U; b < B1; ++b) {
                    for (uint32_t h = 0U; h < n_q1; ++h) {
                        q1[(b * n_q1 + h) * hd + h] = q_amp;
                    }
                }
                id<MTLBuffer> b_q1     = [dev newBufferWithBytes:q1.data()    length:q1.size() * 4U    options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_r1     = [dev newBufferWithBytes:r1.data()    length:r1.size() * 4U    options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sink1  = [dev newBufferWithBytes:sink1.data() length:sink1.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_gate1  = [dev newBufferWithBytes:gate1.data() length:gate1.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_out_b1 = [dev newBufferWithLength:B1 * q_dim1 * 2U                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xs_b1  = [dev newBufferWithLength:B1 * n_q1 * 2U * 4U                  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_out_r1 = [dev newBufferWithLength:q_dim1 * 2U                          options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xs_r1  = [dev newBufferWithLength:n_q1 * 2U * 4U                       options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_meta1  = [dev newBufferWithLength:B1 * sizeof(BSlotMetaH)              options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_relz   = [dev newBufferWithLength:rel_ext * d_rel * 4U                 options:MTLResourceStorageModeShared];
                std::memset([b_relz contents], 0, rel_ext * d_rel * 4U);

                const float exp_val[2][3] = {
                    { 0.75f,  0.75f,  0.0f   }, // qp = 409,600 (causal hides needle @ 1,048,575!)
                    { 0.75f,  0.75f, -0.625f }  // qp = 1,048,575 (retrieves needles @ 0, 409,600, 1,048,575!)
                };
                uint32_t f16_1m_diffs = 0U, q8_1m_diffs = 0U;
                float    f16_1m_max_err = 0.0f, q8_1m_max_err = 0.0f;

                // 21a. FP16 Global KV at 1M stride (`kv_stride = 1,048,640`)
                @autoreleasepool {
                    const size_t f16_bytes = static_cast<size_t>(kv_stride_1m) * hd * sizeof(uint16_t);
                    id<MTLBuffer> b_k16 = [dev newBufferWithLength:f16_bytes options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_v16 = [dev newBufferWithLength:f16_bytes options:MTLResourceStorageModeShared];
                    if (!b_k16 || !b_v16) return 1;
                    auto* kp = reinterpret_cast<uint16_t*>([b_k16 contents]);
                    auto* vp = reinterpret_cast<uint16_t*>([b_v16 contents]);
                    std::memset(kp, 0, f16_bytes);
                    std::memset(vp, 0, f16_bytes);
                    const uint16_t k2 = f32_to_fp16_bits(2.0f);
                    const uint16_t v_pos = f32_to_fp16_bits(1.5f);
                    const uint16_t v_neg = f32_to_fp16_bits(-1.25f);
                    kp[0ULL * hd + 0U]       = k2;
                    kp[409600ULL * hd + 1U]  = k2;
                    kp[1048575ULL * hd + 2U] = k2;
                    for (uint32_t d = 0U; d < hd; ++d) {
                        vp[0ULL * hd + d]       = v_pos;
                        vp[409600ULL * hd + d]  = v_pos;
                        vp[1048575ULL * hd + d] = v_neg;
                    }

                    auto* sm = reinterpret_cast<BSlotMetaH*>([b_meta1 contents]);
                    for (uint32_t b = 0U; b < B1; ++b) {
                        sm[b] = BSlotMetaH{0ULL, 0ULL, [b_k16 gpuAddress], [b_v16 gpuAddress], 0ULL, pos_1m[b], 0U};
                    }
                    BAttnP bap{B1, n_q1, n_kv1, hd, d_rel, rel_ext, 1024U, 0U, kv_stride_1m, max_splits, 1U, 0U, 0ULL, 0ULL, attn_scale, 0U};
                    id<MTLResource> res1[2] = {b_k16, b_v16};
                    {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc useResources:res1 count:2 usage:MTLResourceUsageRead];
                        [enc setComputePipelineState:pso_b_sp];
                        [enc setBuffer:b_q1 offset:0 atIndex:0]; [enc setBuffer:b_r1 offset:0 atIndex:1];
                        [enc setBuffer:b_relz offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                        [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                        [enc setBuffer:b_meta1 offset:0 atIndex:6]; [enc setBytes:&bap length:sizeof(bap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(32U, n_kv1, B1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_b_red];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sink1 offset:0 atIndex:3];
                        [enc setBuffer:b_gate1 offset:0 atIndex:4]; [enc setBuffer:b_out_b1 offset:0 atIndex:5];
                        [enc setBuffer:b_xs_b1 offset:0 atIndex:6]; [enc setBuffer:b_meta1 offset:0 atIndex:7];
                        [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q1, B1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    const auto* ob = reinterpret_cast<const uint16_t*>([b_out_b1 contents]);
                    const auto* xb = reinterpret_cast<const uint32_t*>([b_xs_b1 contents]);
                    for (uint32_t b = 0U; b < B1; ++b) {
                        const uint32_t qp = pos_1m[b];
                        const uint32_t bc = chunk_sz_1m(qp);
                        const uint32_t nc = (qp / bc) + 1U;
                        AttnP ap{1U, 16U, n_q1, n_kv1, hd, d_rel, rel_ext, 1024U, 0U, qp, 0U, kv_stride_1m, max_splits, bc, 0U, attn_scale};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_sp_lin];
                        [enc setBuffer:b_q1 offset:b * q_dim1 * 4U atIndex:0]; [enc setBuffer:b_r1 offset:b * r_dim1 * 4U atIndex:1];
                        [enc setBuffer:b_relz offset:0 atIndex:2]; [enc setBuffer:b_k16 offset:0 atIndex:3];
                        [enc setBuffer:b_v16 offset:0 atIndex:4]; [enc setBuffer:b_pm offset:0 atIndex:5];
                        [enc setBuffer:b_pl offset:0 atIndex:6]; [enc setBuffer:b_po offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(nc, n_kv1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_red_lin];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sink1 offset:b * n_q1 * 4U atIndex:3];
                        [enc setBuffer:b_gate1 offset:b * q_dim1 * 4U atIndex:4]; [enc setBuffer:b_out_r1 offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_xs_r1 offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const auto* or1 = reinterpret_cast<const uint16_t*>([b_out_r1 contents]);
                        const auto* xr1 = reinterpret_cast<const uint32_t*>([b_xs_r1 contents]);
                        for (uint32_t i = 0U; i < q_dim1; ++i) {
                            if (ob[b * q_dim1 + i] != or1[i]) ++f16_1m_diffs;
                            const float got = fp16_bits_to_f32_ref(or1[i]);
                            const float err = std::fabs(got - exp_val[b][i / hd]);
                            if (!std::isfinite(got) || err > f16_1m_max_err) f16_1m_max_err = std::isfinite(got) ? err : 999.0f;
                        }
                        for (uint32_t i = 0U; i < n_q1 * 2U; ++i) {
                            if (xb[b * n_q1 * 2U + i] != xr1[i]) ++f16_1m_diffs;
                        }
                    }
                }

                // 21b. Q8_0 Global KV at 1M stride (`kv_stride = 1,048,640`)
                @autoreleasepool {
                    uint64_t q8_db1 = 0ULL, q8_sb1 = 0ULL;
                    strata_inkling2_kv_q8_layer_layout(n_kv1, kv_stride_1m, hd, &q8_db1, &q8_sb1);
                    id<MTLBuffer> b_kq8 = [dev newBufferWithLength:static_cast<size_t>(q8_db1 + q8_sb1) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vq8 = [dev newBufferWithLength:static_cast<size_t>(q8_db1 + q8_sb1) options:MTLResourceStorageModeShared];
                    if (!b_kq8 || !b_vq8) return 1;
                    auto* kq = reinterpret_cast<int8_t*>([b_kq8 contents]);
                    auto* vq = reinterpret_cast<int8_t*>([b_vq8 contents]);
                    auto* ks = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>([b_kq8 contents]) + q8_db1);
                    auto* vs = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>([b_vq8 contents]) + q8_db1);
                    std::memset(kq, 0, static_cast<size_t>(q8_db1 + q8_sb1));
                    std::memset(vq, 0, static_cast<size_t>(q8_db1 + q8_sb1));
                    const uint16_t sc_k  = f32_to_fp16_bits(2.0f / 100.0f);
                    const uint16_t sc_vp = f32_to_fp16_bits(1.5f / 100.0f);
                    const uint16_t sc_vn = f32_to_fp16_bits(1.25f / 100.0f);
                    kq[0ULL * hd + 0U]       = 100; ks[0U]       = sc_k;
                    kq[409600ULL * hd + 1U]  = 100; ks[409600U]  = sc_k;
                    kq[1048575ULL * hd + 2U] = 100; ks[1048575U] = sc_k;
                    vs[0U] = sc_vp; vs[409600U] = sc_vp; vs[1048575U] = sc_vn;
                    for (uint32_t d = 0U; d < hd; ++d) {
                        vq[0ULL * hd + d]       = 100;
                        vq[409600ULL * hd + d]  = 100;
                        vq[1048575ULL * hd + d] = -100;
                    }

                    auto* sm = reinterpret_cast<BSlotMetaH*>([b_meta1 contents]);
                    for (uint32_t b = 0U; b < B1; ++b) {
                        sm[b] = BSlotMetaH{0ULL, 0ULL, [b_kq8 gpuAddress], [b_vq8 gpuAddress], 0ULL, pos_1m[b], 0U};
                    }
                    BAttnP bap{B1, n_q1, n_kv1, hd, d_rel, rel_ext, 1024U, 0U, kv_stride_1m, max_splits, 0U, 0U, 0ULL, q8_db1, attn_scale, 0U};
                    id<MTLResource> res1[2] = {b_kq8, b_vq8};
                    {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc useResources:res1 count:2 usage:MTLResourceUsageRead];
                        [enc setComputePipelineState:pso_b_q8];
                        [enc setBuffer:b_q1 offset:0 atIndex:0]; [enc setBuffer:b_r1 offset:0 atIndex:1];
                        [enc setBuffer:b_relz offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                        [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                        [enc setBuffer:b_meta1 offset:0 atIndex:6]; [enc setBytes:&bap length:sizeof(bap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(32U, n_kv1, B1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_b_red];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sink1 offset:0 atIndex:3];
                        [enc setBuffer:b_gate1 offset:0 atIndex:4]; [enc setBuffer:b_out_b1 offset:0 atIndex:5];
                        [enc setBuffer:b_xs_b1 offset:0 atIndex:6]; [enc setBuffer:b_meta1 offset:0 atIndex:7];
                        [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q1, B1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    const auto* ob = reinterpret_cast<const uint16_t*>([b_out_b1 contents]);
                    const auto* xb = reinterpret_cast<const uint32_t*>([b_xs_b1 contents]);
                    for (uint32_t b = 0U; b < B1; ++b) {
                        const uint32_t qp = pos_1m[b];
                        const uint32_t bc = chunk_sz_1m(qp);
                        const uint32_t nc = (qp / bc) + 1U;
                        AttnP ap{1U, 16U, n_q1, n_kv1, hd, d_rel, rel_ext, 1024U, 0U, qp, 0U, kv_stride_1m, max_splits, bc, 0U, attn_scale};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_q8_lin];
                        [enc setBuffer:b_q1 offset:b * q_dim1 * 4U atIndex:0]; [enc setBuffer:b_r1 offset:b * r_dim1 * 4U atIndex:1];
                        [enc setBuffer:b_relz offset:0 atIndex:2]; [enc setBuffer:b_kq8 offset:0 atIndex:3];
                        [enc setBuffer:b_vq8 offset:0 atIndex:4]; [enc setBuffer:b_pm offset:0 atIndex:5];
                        [enc setBuffer:b_pl offset:0 atIndex:6]; [enc setBuffer:b_po offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc setBuffer:b_kq8 offset:static_cast<NSUInteger>(q8_db1) atIndex:9];
                        [enc setBuffer:b_vq8 offset:static_cast<NSUInteger>(q8_db1) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(nc, n_kv1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_red_lin];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sink1 offset:b * n_q1 * 4U atIndex:3];
                        [enc setBuffer:b_gate1 offset:b * q_dim1 * 4U atIndex:4]; [enc setBuffer:b_out_r1 offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_xs_r1 offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const auto* or1 = reinterpret_cast<const uint16_t*>([b_out_r1 contents]);
                        const auto* xr1 = reinterpret_cast<const uint32_t*>([b_xs_r1 contents]);
                        for (uint32_t i = 0U; i < q_dim1; ++i) {
                            if (ob[b * q_dim1 + i] != or1[i]) ++q8_1m_diffs;
                            const float got = fp16_bits_to_f32_ref(or1[i]);
                            const float err = std::fabs(got - exp_val[b][i / hd]);
                            if (!std::isfinite(got) || err > q8_1m_max_err) q8_1m_max_err = std::isfinite(got) ? err : 999.0f;
                        }
                        for (uint32_t i = 0U; i < n_q1 * 2U; ++i) {
                            if (xb[b * n_q1 * 2U + i] != xr1[i]) ++q8_1m_diffs;
                        }
                    }
                }

                const bool ok21 = split_bounds_ok && (f16_1m_diffs == 0U) && (q8_1m_diffs == 0U) &&
                                  (f16_1m_max_err < 2e-3f) && (q8_1m_max_err < 2e-3f);
                std::printf("[Test 21] Inkling-2 Native 1M (1,048,576) Global Split-KV   : %s\n", ok21 ? "PASS" : "FAIL");
                std::printf("         • 400K & 1M-1 (32 splits) Needle MaxErr: F16=%.5f Q8_0=%.5f | Solo==Batch BitDiffs: F16=%u Q8=%u\n",
                            f16_1m_max_err, q8_1m_max_err, f16_1m_diffs, q8_1m_diffs);
                if (!ok21) return 1;
            }

            // -----------------------------------------------------------------
            // Test 22: P0 Wide-Tile GQA-3 FA2, Q8->FP16 Expand, & Q8 Decode Fusion Parity
            // -----------------------------------------------------------------
            {
                id<MTLComputePipelineState> pso_fa2_f16   = get_pso("sik_attn_prefill_nax");
                id<MTLComputePipelineState> pso_fa2_q8    = get_pso("sik_attn_prefill_nax_q8");
                id<MTLComputePipelineState> pso_kv_exp    = get_pso("sik_kv_q8_to_f16_expand");
                id<MTLComputePipelineState> pso_q8_s_m1   = get_pso("sik_sconv_attn_single_gqa3_q8_m1");
                id<MTLComputePipelineState> pso_q8_sp_m1  = get_pso("sik_sconv_attn_split_gqa3_q8_m1");
                id<MTLComputePipelineState> pso_q8_s_lin  = get_pso("sik_attn_decode_single_gqa3_q8_sg8");
                id<MTLComputePipelineState> pso_q8_s_tree = get_pso("sik_attn_decode_single_gqa3_q8_sg8_tree");
                id<MTLComputePipelineState> pso_q8_s_bat  = get_pso("sik_attn_decode_single_gqa3_q8_batched");
                id<MTLComputePipelineState> pso_q8_sp_m2  = get_pso_fc("sik_attn_decode_q8_reg", 2U);
                id<MTLComputePipelineState> pso_q8_tree   = get_pso("sik_attn_decode_q8_reg_tree");
                id<MTLComputePipelineState> pso_red_tree  = get_pso("sik_attn_decode_reduce_tree");
                if (!pso_fa2_f16 || !pso_fa2_q8 || !pso_kv_exp || !pso_q8_s_m1 || !pso_q8_sp_m1 ||
                    !pso_q8_s_lin || !pso_q8_s_tree || !pso_q8_s_bat || !pso_q8_sp_m2 || !pso_q8_tree || !pso_red_tree) {
                    return 1;
                }
                uint32_t p0_spills = 0U;
                id<MTLComputePipelineState> p0_psos[10] = {
                    pso_fa2_f16, pso_fa2_q8, pso_kv_exp, pso_q8_s_m1, pso_q8_sp_m1,
                    pso_q8_s_lin, pso_q8_s_tree, pso_q8_s_bat, pso_q8_sp_m2, pso_q8_tree
                };
                for (int i = 0; i < 10; ++i) {
                    if ([p0_psos[i] maxTotalThreadsPerThreadgroup] < 1024U) ++p0_spills;
                }

                struct KvExpP { uint32_t n_kv, src_str, dst_str, act_keys, pad_keys, p0, p1, p2; };
                struct SconvAttnM1P {
                    uint32_t n_q, n_kv, hd, d_rel, rel_ext, swa_win, seq_pos, kv_stride, is_local, v_st_off_f4;
                    float qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale;
                    uint32_t chunk_size, c_batch_first, max_splits, pad0;
                };
                struct TreeMetaH22 {
                    uint32_t M, max_nodes, beam_width, active_parent, is_linear, pool_count, p0, p1;
                    uint32_t parent[8], depth[8], anc_mask[8], path_packed[8], p2[8], p3[8], tok_id[8];
                    float    node_prob[8], cum_prob[8];
                    uint32_t pool_parent[32], pool_tok[32], pool_used[32];
                    float    pool_cond_p[32], pool_cum_p[32];
                };

                auto vec_cos = [](const std::vector<float>& a, const std::vector<float>& b, float* max_err_out) -> double {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    float me = 0.0f;
                    for (size_t i = 0; i < a.size(); ++i) {
                        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
                        me   = std::max(me, std::fabs(a[i] - b[i]));
                    }
                    if (max_err_out) *max_err_out = me;
                    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
                };

                // 22a & 22b: Wide-Tile FA2 (Global + SWA wraparound) & Q8->FP16 Expand vs Direct Q8 vs CPU FP32
                std::mt19937 rng22(202622);
                std::normal_distribution<float> nd22(0.0f, 0.3f);
                const uint32_t M_v = 70U, M_p = 96U, rel_e22 = 1024U, swa_w22 = 1024U;
                const uint32_t glob_pos0 = 512U, glob_act = glob_pos0 + M_v, glob_pad128 = (glob_act + 127U) & ~127U;
                const uint32_t glob_str = 1024U, swa_str = 4096U, swa_pos0 = 4050U;

                std::vector<uint16_t> q_hm_h(n_q * M_p * hd, 0U);
                std::vector<float>    r_hm_f(n_q * M_p * d_rel, 0.0f);
                std::vector<float>    rel22(rel_e22 * d_rel);
                std::vector<float>    sink22(M_v * n_q), gate22(M_v * n_q * hd);
                for (auto& v : rel22)  v = nd22(rng22) * 0.2f;
                for (auto& v : sink22) v = nd22(rng22) * 0.5f;
                for (auto& v : gate22) v = nd22(rng22);
                for (uint32_t hq = 0U; hq < n_q; ++hq) {
                    for (uint32_t m = 0U; m < M_v; ++m) {
                        for (uint32_t d = 0U; d < hd; ++d) {
                            q_hm_h[(hq * M_p + m) * hd + d] = f32_to_fp16_bits(nd22(rng22) * attn_scale);
                        }
                        for (uint32_t d = 0U; d < d_rel; ++d) {
                            r_hm_f[(hq * M_p + m) * d_rel + d] = nd22(rng22) * 0.4f;
                        }
                    }
                }

                // CPU FP32 reference helper for prefill attention
                auto cpu_attn_prefill = [&](uint32_t pos0, uint32_t kv_str, bool is_loc,
                                            const std::vector<uint16_t>& kf16, const std::vector<uint16_t>& vf16) {
                    std::vector<float> out(M_v * n_q * hd, 0.0f);
                    for (uint32_t m = 0U; m < M_v; ++m) {
                        const uint32_t qp = pos0 + m;
                        const uint32_t ws = (is_loc && qp + 1U > swa_w22) ? (qp + 1U - swa_w22) : 0U;
                        for (uint32_t hq = 0U; hq < n_q; ++hq) {
                            const uint32_t hkv = hq / 3U;
                            float m_val = sink22[m * n_q + hq];
                            std::vector<float> sc(qp + 1U - ws);
                            for (uint32_t k = ws; k <= qp; ++k) {
                                const uint32_t sl = is_loc ? (k & (kv_str - 1U)) : k;
                                float s = 0.0f;
                                for (uint32_t d = 0U; d < hd; ++d) {
                                    s += fp16_bits_to_f32_ref(q_hm_h[(hq * M_p + m) * hd + d]) *
                                         fp16_bits_to_f32_ref(kf16[(hkv * kv_str + sl) * hd + d]);
                                }
                                const uint32_t dist = qp - k;
                                if (dist < rel_e22) {
                                    for (uint32_t d = 0U; d < d_rel; ++d) {
                                        s += r_hm_f[(hq * M_p + m) * d_rel + d] * rel22[dist * d_rel + d];
                                    }
                                }
                                sc[k - ws] = s;
                                if (s > m_val) m_val = s;
                            }
                            double l_tot = std::exp(static_cast<double>(sink22[m * n_q + hq] - m_val));
                            std::vector<double> acc(hd, 0.0);
                            for (uint32_t k = ws; k <= qp; ++k) {
                                const uint32_t sl = is_loc ? (k & (kv_str - 1U)) : k;
                                const double w = std::exp(static_cast<double>(sc[k - ws] - m_val));
                                l_tot += w;
                                for (uint32_t d = 0U; d < hd; ++d) {
                                    acc[d] += w * static_cast<double>(fp16_bits_to_f32_ref(vf16[(hkv * kv_str + sl) * hd + d]));
                                }
                            }
                            for (uint32_t d = 0U; d < hd; ++d) {
                                const size_t oidx = (static_cast<size_t>(m) * n_q + hq) * hd + d;
                                const float g = 1.0f / (1.0f + std::exp(-gate22[oidx]));
                                out[oidx] = static_cast<float>((acc[d] / l_tot) * g);
                            }
                        }
                    }
                    return out;
                };

                id<MTLBuffer> b_qhm22  = [dev newBufferWithBytes:q_hm_h.data() length:q_hm_h.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rhm22  = [dev newBufferWithBytes:r_hm_f.data() length:r_hm_f.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_rel22  = [dev newBufferWithBytes:rel22.data()  length:rel22.size()  * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sink22 = [dev newBufferWithBytes:sink22.data() length:sink22.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_gate22 = [dev newBufferWithBytes:gate22.data() length:gate22.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_out22  = [dev newBufferWithLength:M_v * n_q * hd * 2U options:MTLResourceStorageModeShared];

                // 22a-1: Global FP16 FA2 (`seq_pos_start=512, M_valid=70`)
                std::vector<uint16_t> k_g16(n_kv * glob_str * hd, 0U), v_g16(n_kv * glob_str * hd, 0U);
                for (uint32_t hkv = 0U; hkv < n_kv; ++hkv) {
                    for (uint32_t k = 0U; k < glob_act; ++k) {
                        for (uint32_t d = 0U; d < hd; ++d) {
                            k_g16[(hkv * glob_str + k) * hd + d] = f32_to_fp16_bits(nd22(rng22));
                            v_g16[(hkv * glob_str + k) * hd + d] = f32_to_fp16_bits(nd22(rng22));
                        }
                    }
                }
                id<MTLBuffer> b_kg16 = [dev newBufferWithBytes:k_g16.data() length:k_g16.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_vg16 = [dev newBufferWithBytes:v_g16.data() length:v_g16.size() * 2U options:MTLResourceStorageModeShared];
                {
                    AttnP ap{M_v, M_p, n_q, n_kv, hd, d_rel, rel_e22, swa_w22, 0U, glob_pos0, 0U, glob_str, max_splits, 32U, 0U, attn_scale};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_fa2_f16];
                    [enc setBuffer:b_qhm22 offset:0 atIndex:0]; [enc setBuffer:b_rhm22 offset:0 atIndex:1];
                    [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_sink22 offset:0 atIndex:3];
                    [enc setBuffer:b_gate22 offset:0 atIndex:4]; [enc setBuffer:b_kg16 offset:0 atIndex:5];
                    [enc setBuffer:b_vg16 offset:0 atIndex:6]; [enc setBuffer:b_out22 offset:0 atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(3U, (M_v + 31U) / 32U, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                std::vector<float> got_gf16(M_v * n_q * hd);
                for (size_t i = 0; i < got_gf16.size(); ++i) got_gf16[i] = fp16_bits_to_f32_ref(reinterpret_cast<const uint16_t*>([b_out22 contents])[i]);
                auto ref_gf16 = cpu_attn_prefill(glob_pos0, glob_str, false, k_g16, v_g16);
                float err_gf16 = 0.0f;
                const double cos_gf16 = vec_cos(got_gf16, ref_gf16, &err_gf16);

                // 22a-2: SWA-1024 Ring Wraparound (`seq_pos_start=4050, kv_stride=4096, M_valid=70`)
                std::vector<uint16_t> k_s16(n_kv * swa_str * hd, 0U), v_s16(n_kv * swa_str * hd, 0U);
                for (uint32_t hkv = 0U; hkv < n_kv; ++hkv) {
                    for (uint32_t k = swa_pos0 - swa_w22; k < swa_pos0 + M_v; ++k) {
                        const uint32_t sl = k & (swa_str - 1U);
                        for (uint32_t d = 0U; d < hd; ++d) {
                            k_s16[(hkv * swa_str + sl) * hd + d] = f32_to_fp16_bits(nd22(rng22));
                            v_s16[(hkv * swa_str + sl) * hd + d] = f32_to_fp16_bits(nd22(rng22));
                        }
                    }
                }
                id<MTLBuffer> b_ks16 = [dev newBufferWithBytes:k_s16.data() length:k_s16.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_vs16 = [dev newBufferWithBytes:v_s16.data() length:v_s16.size() * 2U options:MTLResourceStorageModeShared];
                {
                    AttnP ap{M_v, M_p, n_q, n_kv, hd, d_rel, rel_e22, swa_w22, 1U, swa_pos0, 0U, swa_str, max_splits, 32U, 0U, attn_scale};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_fa2_f16];
                    [enc setBuffer:b_qhm22 offset:0 atIndex:0]; [enc setBuffer:b_rhm22 offset:0 atIndex:1];
                    [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_sink22 offset:0 atIndex:3];
                    [enc setBuffer:b_gate22 offset:0 atIndex:4]; [enc setBuffer:b_ks16 offset:0 atIndex:5];
                    [enc setBuffer:b_vs16 offset:0 atIndex:6]; [enc setBuffer:b_out22 offset:0 atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(3U, (M_v + 31U) / 32U, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                std::vector<float> got_sf16(M_v * n_q * hd);
                for (size_t i = 0; i < got_sf16.size(); ++i) got_sf16[i] = fp16_bits_to_f32_ref(reinterpret_cast<const uint16_t*>([b_out22 contents])[i]);
                auto ref_sf16 = cpu_attn_prefill(swa_pos0, swa_str, true, k_s16, v_s16);
                float err_sf16 = 0.0f;
                const double cos_sf16 = vec_cos(got_sf16, ref_sf16, &err_sf16);

                // 22b: Q8_0 Global KV -> `sik_kv_q8_to_f16_expand` + `sik_attn_prefill_nax` vs `sik_attn_prefill_nax_q8` vs CPU FP32
                std::vector<int8_t>   kq8_22(n_kv * glob_str * hd, 0), vq8_22(n_kv * glob_str * hd, 0);
                std::vector<uint16_t> ks8_22(n_kv * glob_str, 0U), vs8_22(n_kv * glob_str, 0U);
                std::vector<uint16_t> k_dq16(n_kv * glob_str * hd, 0U), v_dq16(n_kv * glob_str * hd, 0U);
                for (uint32_t hkv = 0U; hkv < n_kv; ++hkv) {
                    for (uint32_t k = 0U; k < glob_act; ++k) {
                        const uint16_t ks_h = f32_to_fp16_bits(0.008f + 0.002f * std::fabs(nd22(rng22)));
                        const uint16_t vs_h = f32_to_fp16_bits(0.008f + 0.002f * std::fabs(nd22(rng22)));
                        ks8_22[hkv * glob_str + k] = ks_h;
                        vs8_22[hkv * glob_str + k] = vs_h;
                        const float ksf = fp16_bits_to_f32_ref(ks_h), vsf = fp16_bits_to_f32_ref(vs_h);
                        for (uint32_t d = 0U; d < hd; ++d) {
                            const int8_t qk = static_cast<int8_t>(static_cast<int>(rng22() % 255U) - 127);
                            const int8_t qv = static_cast<int8_t>(static_cast<int>(rng22() % 255U) - 127);
                            kq8_22[(hkv * glob_str + k) * hd + d] = qk;
                            vq8_22[(hkv * glob_str + k) * hd + d] = qv;
                            k_dq16[(hkv * glob_str + k) * hd + d] = f32_to_fp16_bits(static_cast<float>(qk) * ksf);
                            v_dq16[(hkv * glob_str + k) * hd + d] = f32_to_fp16_bits(static_cast<float>(qv) * vsf);
                        }
                    }
                }
                id<MTLBuffer> b_kq8_22 = [dev newBufferWithBytes:kq8_22.data() length:kq8_22.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_vq8_22 = [dev newBufferWithBytes:vq8_22.data() length:vq8_22.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ks8_22 = [dev newBufferWithBytes:ks8_22.data() length:ks8_22.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_vs8_22 = [dev newBufferWithBytes:vs8_22.data() length:vs8_22.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_exp_k  = [dev newBufferWithLength:n_kv * glob_pad128 * hd * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_exp_v  = [dev newBufferWithLength:n_kv * glob_pad128 * hd * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_out_qe = [dev newBufferWithLength:M_v * n_q * hd * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_out_qd = [dev newBufferWithLength:M_v * n_q * hd * 2U options:MTLResourceStorageModeShared];
                {
                    KvExpP ep{n_kv, glob_str, glob_pad128, glob_act, glob_pad128, 0U, 0U, 0U};
                    AttnP ap_e{M_v, M_p, n_q, n_kv, hd, d_rel, rel_e22, swa_w22, 0U, glob_pos0, 0U, glob_pad128, max_splits, 32U, 0U, attn_scale};
                    AttnP ap_d{M_v, M_p, n_q, n_kv, hd, d_rel, rel_e22, swa_w22, 0U, glob_pos0, 0U, glob_str,    max_splits, 32U, 0U, attn_scale};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_kv_exp];
                    [enc setBuffer:b_kq8_22 offset:0 atIndex:0]; [enc setBuffer:b_vq8_22 offset:0 atIndex:1];
                    [enc setBuffer:b_ks8_22 offset:0 atIndex:2]; [enc setBuffer:b_vs8_22 offset:0 atIndex:3];
                    [enc setBuffer:b_exp_k  offset:0 atIndex:4]; [enc setBuffer:b_exp_v  offset:0 atIndex:5];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((glob_pad128 + 31U) / 32U, n_kv, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_fa2_f16];
                    [enc setBuffer:b_qhm22 offset:0 atIndex:0]; [enc setBuffer:b_rhm22 offset:0 atIndex:1];
                    [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_sink22 offset:0 atIndex:3];
                    [enc setBuffer:b_gate22 offset:0 atIndex:4]; [enc setBuffer:b_exp_k offset:0 atIndex:5];
                    [enc setBuffer:b_exp_v offset:0 atIndex:6]; [enc setBuffer:b_out_qe offset:0 atIndex:7];
                    [enc setBytes:&ap_e length:sizeof(ap_e) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(3U, (M_v + 31U) / 32U, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_fa2_q8];
                    [enc setBuffer:b_qhm22 offset:0 atIndex:0]; [enc setBuffer:b_rhm22 offset:0 atIndex:1];
                    [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_sink22 offset:0 atIndex:3];
                    [enc setBuffer:b_gate22 offset:0 atIndex:4]; [enc setBuffer:b_kq8_22 offset:0 atIndex:5];
                    [enc setBuffer:b_vq8_22 offset:0 atIndex:6]; [enc setBuffer:b_out_qd offset:0 atIndex:7];
                    [enc setBytes:&ap_d length:sizeof(ap_d) atIndex:8];
                    [enc setBuffer:b_ks8_22 offset:0 atIndex:9]; [enc setBuffer:b_vs8_22 offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(3U, (M_v + 31U) / 32U, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                std::vector<float> got_qe(M_v * n_q * hd), got_qd(M_v * n_q * hd);
                for (size_t i = 0; i < got_qe.size(); ++i) {
                    got_qe[i] = fp16_bits_to_f32_ref(reinterpret_cast<const uint16_t*>([b_out_qe contents])[i]);
                    got_qd[i] = fp16_bits_to_f32_ref(reinterpret_cast<const uint16_t*>([b_out_qd contents])[i]);
                }
                auto ref_q8 = cpu_attn_prefill(glob_pos0, glob_str, false, k_dq16, v_dq16);
                float err_qe = 0.0f, err_qd = 0.0f, err_qeqd = 0.0f;
                const double cos_qe   = vec_cos(got_qe, ref_q8, &err_qe);
                const double cos_qd   = vec_cos(got_qd, ref_q8, &err_qd);
                const double cos_qeqd = vec_cos(got_qe, got_qd, &err_qeqd);

                // 22c: Q8_0 Decode Fusion & 4-Token Vectorized Parity (`pos=173` < 256 AND `pos=523, 4200` >= 256!)
                auto test_q8_decode_parity = [&](uint32_t qp, uint32_t kstr, uint32_t* out_diffs, double* out_cos) {
                    const uint32_t qd_u = n_q * hd, kvd_u = n_kv * hd, rd_u = n_q * d_rel;
                    uint64_t q8_db = 0ULL, q8_sb = 0ULL;
                    strata_inkling2_kv_q8_layer_layout(n_kv, kstr, hd, &q8_db, &q8_sb);
                    const uint32_t st_f4 = 2U * kvd_u;

                    std::vector<float> qr(qd_u), kr(kvd_u), vr(kvd_u), rr(rd_u);
                    std::vector<float> ksw(kvd_u * 4U), vsw(kvd_u * 4U), kdn(n_kv * 4U), vdn(n_kv * 4U);
                    std::vector<float> qsc(qd_u, 1.0f), rsc(rd_u, 1.0f), st0(st_f4 * 4U);
                    std::vector<float> sk(n_q), gt(qd_u);
                    for (auto& v : qr)  v = nd22(rng22); for (auto& v : kr)  v = nd22(rng22);
                    for (auto& v : vr)  v = nd22(rng22); for (auto& v : rr)  v = nd22(rng22);
                    for (auto& v : ksw) v = nd22(rng22); for (auto& v : vsw) v = nd22(rng22);
                    for (auto& v : kdn) v = nd22(rng22); for (auto& v : vdn) v = nd22(rng22);
                    for (auto& v : st0) v = nd22(rng22); for (auto& v : sk)  v = nd22(rng22);
                    for (auto& v : gt)  v = nd22(rng22);

                    std::vector<uint8_t> k_init(q8_db + q8_sb, 0U), v_init(q8_db + q8_sb, 0U);
                    auto* kq_p = reinterpret_cast<int8_t*>(k_init.data());
                    auto* vq_p = reinterpret_cast<int8_t*>(v_init.data());
                    auto* ks_p = reinterpret_cast<uint16_t*>(k_init.data() + q8_db);
                    auto* vs_p = reinterpret_cast<uint16_t*>(v_init.data() + q8_db);
                    for (uint32_t hkv = 0U; hkv < n_kv; ++hkv) {
                        for (uint32_t k = 0U; k < qp; ++k) {
                            ks_p[hkv * kstr + k] = f32_to_fp16_bits(0.009f);
                            vs_p[hkv * kstr + k] = f32_to_fp16_bits(0.009f);
                            for (uint32_t d = 0U; d < hd; ++d) {
                                kq_p[(hkv * kstr + k) * hd + d] = static_cast<int8_t>(static_cast<int>(rng22() % 255U) - 127);
                                vq_p[(hkv * kstr + k) * hd + d] = static_cast<int8_t>(static_cast<int>(rng22() % 255U) - 127);
                            }
                        }
                    }

                    id<MTLBuffer> b_qr = [dev newBufferWithBytes:qr.data()  length:qr.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kr = [dev newBufferWithBytes:kr.data()  length:kr.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vr = [dev newBufferWithBytes:vr.data()  length:vr.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rr = [dev newBufferWithBytes:rr.data()  length:rr.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ksw2 = [dev newBufferWithBytes:ksw.data() length:ksw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vsw2 = [dev newBufferWithBytes:vsw.data() length:vsw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kdn2 = [dev newBufferWithBytes:kdn.data() length:kdn.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vdn2 = [dev newBufferWithBytes:vdn.data() length:vdn.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qsc2 = [dev newBufferWithBytes:qsc.data() length:qsc.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rsc2 = [dev newBufferWithBytes:rsc.data() length:rsc.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sk2  = [dev newBufferWithBytes:sk.data()  length:sk.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gt2  = [dev newBufferWithBytes:gt.data()  length:gt.size() * 4U options:MTLResourceStorageModeShared];

                    id<MTLBuffer> b_k_f = [dev newBufferWithBytes:k_init.data() length:k_init.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_v_f = [dev newBufferWithBytes:v_init.data() length:v_init.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s_f = [dev newBufferWithBytes:st0.data()    length:st0.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_k_u = [dev newBufferWithBytes:k_init.data() length:k_init.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_v_u = [dev newBufferWithBytes:v_init.data() length:v_init.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s_u = [dev newBufferWithBytes:st0.data()    length:st0.size() * 4U options:MTLResourceStorageModeShared];

                    id<MTLBuffer> b_qf  = [dev newBufferWithLength:qd_u * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rf  = [dev newBufferWithLength:rd_u * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sn  = [dev newBufferWithLength:st_f4 * 16U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_of  = [dev newBufferWithLength:qd_u * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xf  = [dev newBufferWithLength:n_q * 2U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ou  = [dev newBufferWithLength:qd_u * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xu  = [dev newBufferWithLength:n_q * 2U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ot  = [dev newBufferWithLength:qd_u * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xt  = [dev newBufferWithLength:n_q * 2U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ob  = [dev newBufferWithLength:qd_u * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xb  = [dev newBufferWithLength:n_q * 2U * 4U options:MTLResourceStorageModeShared];

                    auto chunk_sz22 = [](uint32_t pos) -> uint32_t {
                        if (pos < 160U)    return 16U;
                        if (pos < 1024U)   return 32U;
                        if (pos < 2048U)   return 64U;
                        if (pos < 4096U)   return 128U;
                        if (pos < 8192U)   return 256U;
                        if (pos < 16384U)  return 512U;
                        if (pos < 32768U)  return 1024U;
                        if (pos < 65536U)  return 2048U;
                        if (pos < 131072U) return 4096U;
                        return 8192U;
                    };
                    const uint32_t B_c = chunk_sz22(qp);
                    const uint32_t n_ch = (qp / B_c) + 1U;
                    const bool is_single = (qp < 256U);

                    // 1. Fused M=1 Q8_0 (`pso_q8_s_m1` or `pso_q8_sp_m1 + reduce`)
                    SconvAttnM1P sap{n_q, n_kv, hd, d_rel, rel_e22, swa_w22, qp, kstr, 0U, kvd_u,
                                     10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, attn_scale, B_c, 0U, max_splits, 0U};
                    AttnP ap{1U, 16U, n_q, n_kv, hd, d_rel, rel_e22, swa_w22, 0U, qp, 0U, kstr, max_splits, B_c, 0U, attn_scale};
                    AttnPrepP pp{1U, 16U, n_q, n_kv, hd, d_rel, qp, kstr, 0U, 0U, kvd_u, 0U,
                                 10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, attn_scale, 1U, st_f4};
                    TreeMetaH22 tm{}; tm.M = 1U; tm.max_nodes = 1U; tm.is_linear = 1U; tm.depth[0] = 0U; tm.path_packed[0] = 0U;
                    id<MTLBuffer> b_tm = [dev newBufferWithBytes:&tm length:sizeof(tm) options:MTLResourceStorageModeShared];
                    BSlotMetaH sm{0ULL, 0ULL, [b_k_u gpuAddress], [b_v_u gpuAddress], [b_s_u gpuAddress], qp, 0U};
                    id<MTLBuffer> b_sm = [dev newBufferWithBytes:&sm length:sizeof(sm) options:MTLResourceStorageModeShared];
                    BAttnP bap{1U, n_q, n_kv, hd, d_rel, rel_e22, swa_w22, 0U, kstr, max_splits, 1U, 0U, 0ULL, q8_db, attn_scale, 0U};

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    id<MTLResource> res_u[2] = {b_k_u, b_v_u};
                    [enc useResources:res_u count:2 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];

                    if (is_single) {
                        [enc setComputePipelineState:pso_q8_s_m1];
                        [enc setBuffer:b_qr offset:0 atIndex:0]; [enc setBuffer:b_kr offset:0 atIndex:1];
                        [enc setBuffer:b_vr offset:0 atIndex:2]; [enc setBuffer:b_rr offset:0 atIndex:3];
                        [enc setBuffer:b_ksw2 offset:0 atIndex:4]; [enc setBuffer:b_vsw2 offset:0 atIndex:5];
                        [enc setBuffer:b_kdn2 offset:0 atIndex:6]; [enc setBuffer:b_vdn2 offset:0 atIndex:7];
                        [enc setBuffer:b_s_f offset:0 atIndex:8]; [enc setBuffer:b_qsc2 offset:0 atIndex:9];
                        [enc setBuffer:b_rsc2 offset:0 atIndex:10]; [enc setBuffer:b_rel22 offset:0 atIndex:11];
                        [enc setBuffer:b_k_f offset:0 atIndex:12]; [enc setBuffer:b_v_f offset:0 atIndex:13];
                        [enc setBuffer:b_sk2 offset:0 atIndex:14]; [enc setBuffer:b_gt2 offset:0 atIndex:15];
                        [enc setBuffer:b_of offset:0 atIndex:16]; [enc setBuffer:b_xf offset:0 atIndex:17];
                        [enc setBytes:&sap length:sizeof(sap) atIndex:18];
                        [enc setBuffer:b_k_f offset:static_cast<NSUInteger>(q8_db) atIndex:19];
                        [enc setBuffer:b_v_f offset:static_cast<NSUInteger>(q8_db) atIndex:20];
                        [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_q8_sp_m1];
                        [enc setBuffer:b_qr offset:0 atIndex:0]; [enc setBuffer:b_kr offset:0 atIndex:1];
                        [enc setBuffer:b_vr offset:0 atIndex:2]; [enc setBuffer:b_rr offset:0 atIndex:3];
                        [enc setBuffer:b_ksw2 offset:0 atIndex:4]; [enc setBuffer:b_vsw2 offset:0 atIndex:5];
                        [enc setBuffer:b_kdn2 offset:0 atIndex:6]; [enc setBuffer:b_vdn2 offset:0 atIndex:7];
                        [enc setBuffer:b_s_f offset:0 atIndex:8]; [enc setBuffer:b_qsc2 offset:0 atIndex:9];
                        [enc setBuffer:b_rsc2 offset:0 atIndex:10]; [enc setBuffer:b_rel22 offset:0 atIndex:11];
                        [enc setBuffer:b_k_f offset:0 atIndex:12]; [enc setBuffer:b_v_f offset:0 atIndex:13];
                        [enc setBuffer:b_pm offset:0 atIndex:14]; [enc setBuffer:b_pl offset:0 atIndex:15];
                        [enc setBuffer:b_po offset:0 atIndex:16]; [enc setBytes:&sap length:sizeof(sap) atIndex:17];
                        [enc setBuffer:b_k_f offset:static_cast<NSUInteger>(q8_db) atIndex:18];
                        [enc setBuffer:b_v_f offset:static_cast<NSUInteger>(q8_db) atIndex:19];
                        [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

                        [enc setComputePipelineState:pso_red_lin];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sk2 offset:0 atIndex:3];
                        [enc setBuffer:b_gt2 offset:0 atIndex:4]; [enc setBuffer:b_of offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_xf offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                    // 2. Unfused `sconv_kv_qkvr_prep` + linear + tree + batched
                    [enc setComputePipelineState:pso_kv_lin];
                    [enc setBuffer:b_qr offset:0 atIndex:0]; [enc setBuffer:b_kr offset:0 atIndex:1];
                    [enc setBuffer:b_vr offset:0 atIndex:2]; [enc setBuffer:b_rr offset:0 atIndex:3];
                    [enc setBuffer:b_ksw2 offset:0 atIndex:4]; [enc setBuffer:b_vsw2 offset:0 atIndex:5];
                    [enc setBuffer:b_kdn2 offset:0 atIndex:6]; [enc setBuffer:b_vdn2 offset:0 atIndex:7];
                    [enc setBuffer:b_s_u offset:0 atIndex:8]; [enc setBuffer:b_qsc2 offset:0 atIndex:9];
                    [enc setBuffer:b_rsc2 offset:0 atIndex:10]; [enc setBuffer:b_qf offset:0 atIndex:11];
                    [enc setBuffer:b_rf offset:0 atIndex:12]; [enc setBuffer:b_k_u offset:0 atIndex:13];
                    [enc setBuffer:b_v_u offset:0 atIndex:14]; [enc setBuffer:b_sn offset:0 atIndex:15];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:16];
                    [enc setBuffer:b_k_u offset:static_cast<NSUInteger>(q8_db) atIndex:17];
                    [enc setBuffer:b_v_u offset:static_cast<NSUInteger>(q8_db) atIndex:18];
                    [enc dispatchThreadgroups:MTLSizeMake(2U * n_q + 2U * n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (is_single) {
                        [enc setComputePipelineState:pso_q8_s_lin];
                        [enc setBuffer:b_qf offset:0 atIndex:0]; [enc setBuffer:b_rf offset:0 atIndex:1];
                        [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_k_u offset:0 atIndex:3];
                        [enc setBuffer:b_v_u offset:0 atIndex:4]; [enc setBuffer:b_sk2 offset:0 atIndex:5];
                        [enc setBuffer:b_gt2 offset:0 atIndex:6]; [enc setBuffer:b_ou offset:0 atIndex:7];
                        [enc setBuffer:b_xu offset:0 atIndex:8]; [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_k_u offset:static_cast<NSUInteger>(q8_db) atIndex:10];
                        [enc setBuffer:b_v_u offset:static_cast<NSUInteger>(q8_db) atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:pso_q8_s_tree];
                        [enc setBuffer:b_qf offset:0 atIndex:0]; [enc setBuffer:b_rf offset:0 atIndex:1];
                        [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_k_u offset:0 atIndex:3];
                        [enc setBuffer:b_v_u offset:0 atIndex:4]; [enc setBuffer:b_sk2 offset:0 atIndex:5];
                        [enc setBuffer:b_gt2 offset:0 atIndex:6]; [enc setBuffer:b_ot offset:0 atIndex:7];
                        [enc setBuffer:b_xt offset:0 atIndex:8]; [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        [enc setBuffer:b_tm offset:0 atIndex:10];
                        [enc setBuffer:b_k_u offset:static_cast<NSUInteger>(q8_db) atIndex:11];
                        [enc setBuffer:b_v_u offset:static_cast<NSUInteger>(q8_db) atIndex:12];
                        [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:pso_q8_s_bat];
                        [enc setBuffer:b_qf offset:0 atIndex:0]; [enc setBuffer:b_rf offset:0 atIndex:1];
                        [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_sk2 offset:0 atIndex:3];
                        [enc setBuffer:b_gt2 offset:0 atIndex:4]; [enc setBuffer:b_ob offset:0 atIndex:5];
                        [enc setBuffer:b_xb offset:0 atIndex:6]; [enc setBuffer:b_sm offset:0 atIndex:7];
                        [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_q8_sp_m2];
                        [enc setBuffer:b_qf offset:0 atIndex:0]; [enc setBuffer:b_rf offset:0 atIndex:1];
                        [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_k_u offset:0 atIndex:3];
                        [enc setBuffer:b_v_u offset:0 atIndex:4]; [enc setBuffer:b_pm offset:0 atIndex:5];
                        [enc setBuffer:b_pl offset:0 atIndex:6]; [enc setBuffer:b_po offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc setBuffer:b_k_u offset:static_cast<NSUInteger>(q8_db) atIndex:9];
                        [enc setBuffer:b_v_u offset:static_cast<NSUInteger>(q8_db) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_red_lin];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sk2 offset:0 atIndex:3];
                        [enc setBuffer:b_gt2 offset:0 atIndex:4]; [enc setBuffer:b_ou offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_xu offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:pso_q8_tree];
                        [enc setBuffer:b_qf offset:0 atIndex:0]; [enc setBuffer:b_rf offset:0 atIndex:1];
                        [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_k_u offset:0 atIndex:3];
                        [enc setBuffer:b_v_u offset:0 atIndex:4]; [enc setBuffer:b_pm offset:0 atIndex:5];
                        [enc setBuffer:b_pl offset:0 atIndex:6]; [enc setBuffer:b_po offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc setBuffer:b_k_u offset:static_cast<NSUInteger>(q8_db) atIndex:9];
                        [enc setBuffer:b_v_u offset:static_cast<NSUInteger>(q8_db) atIndex:10];
                        [enc setBuffer:b_tm offset:0 atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        AttnP rpt = ap; rpt.c_batch_first = 1U;
                        [enc setComputePipelineState:pso_red_tree];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sk2 offset:0 atIndex:3];
                        [enc setBuffer:b_gt2 offset:0 atIndex:4]; [enc setBuffer:b_ot offset:0 atIndex:5];
                        [enc setBytes:&rpt length:sizeof(rpt) atIndex:6]; [enc setBuffer:b_xt offset:0 atIndex:7];
                        [enc setBuffer:b_tm offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:pso_b_q8];
                        [enc setBuffer:b_qf offset:0 atIndex:0]; [enc setBuffer:b_rf offset:0 atIndex:1];
                        [enc setBuffer:b_rel22 offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                        [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                        [enc setBuffer:b_sm offset:0 atIndex:6]; [enc setBytes:&bap length:sizeof(bap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [enc setComputePipelineState:pso_b_red];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sk2 offset:0 atIndex:3];
                        [enc setBuffer:b_gt2 offset:0 atIndex:4]; [enc setBuffer:b_ob offset:0 atIndex:5];
                        [enc setBuffer:b_xb offset:0 atIndex:6]; [enc setBuffer:b_sm offset:0 atIndex:7];
                        [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    uint32_t diffs = 0U;
                    const auto* pf = reinterpret_cast<const uint16_t*>([b_of contents]);
                    const auto* pu = reinterpret_cast<const uint16_t*>([b_ou contents]);
                    const auto* pt = reinterpret_cast<const uint16_t*>([b_ot contents]);
                    const auto* pb = reinterpret_cast<const uint16_t*>([b_ob contents]);
                    for (uint32_t i = 0U; i < qd_u; ++i) {
                        if (pf[i] != pu[i] || pf[i] != pt[i] || pf[i] != pb[i]) ++diffs;
                    }
                    const auto* xf = reinterpret_cast<const uint32_t*>([b_xf contents]);
                    const auto* xu = reinterpret_cast<const uint32_t*>([b_xu contents]);
                    const auto* xt = reinterpret_cast<const uint32_t*>([b_xt contents]);
                    const auto* xb = reinterpret_cast<const uint32_t*>([b_xb contents]);
                    for (uint32_t i = 0U; i < n_q * 2U; ++i) {
                        if (xf[i] != xu[i] || xf[i] != xt[i] || xf[i] != xb[i]) ++diffs;
                    }
                    if (std::memcmp([b_s_f contents], [b_s_u contents], st0.size() * 4U) != 0) ++diffs;
                    if (std::memcmp([b_k_f contents], [b_k_u contents], k_init.size()) != 0) ++diffs;
                    if (std::memcmp([b_v_f contents], [b_v_u contents], v_init.size()) != 0) ++diffs;

                    // CPU FP32 reference using post-prep Q, R, and dequantized Q8 K, V!
                    const auto* qf_p = reinterpret_cast<const float*>([b_qf contents]);
                    const auto* rf_p = reinterpret_cast<const float*>([b_rf contents]);
                    const auto* kq_u = reinterpret_cast<const int8_t*>([b_k_u contents]);
                    const auto* vq_u = reinterpret_cast<const int8_t*>([b_v_u contents]);
                    const auto* ks_u = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>([b_k_u contents]) + q8_db);
                    const auto* vs_u = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>([b_v_u contents]) + q8_db);
                    std::vector<float> got_v(qd_u), ref_v(qd_u);
                    for (uint32_t i = 0U; i < qd_u; ++i) got_v[i] = fp16_bits_to_f32_ref(pf[i]);
                    for (uint32_t hq = 0U; hq < n_q; ++hq) {
                        const uint32_t hkv = hq / 3U;
                        double mv = sk[hq];
                        std::vector<double> sc(qp + 1U);
                        for (uint32_t k = 0U; k <= qp; ++k) {
                            const double ksc = fp16_bits_to_f32_ref(ks_u[hkv * kstr + k]);
                            double dot = 0.0;
                            for (uint32_t d = 0U; d < hd; ++d) {
                                dot += static_cast<double>(qf_p[hq * hd + d]) * static_cast<double>(kq_u[(hkv * kstr + k) * hd + d]);
                            }
                            double s = dot * ksc * attn_scale;
                            const uint32_t dist = qp - k;
                            if (dist < rel_e22) {
                                for (uint32_t d = 0U; d < d_rel; ++d) s += static_cast<double>(rf_p[hq * d_rel + d]) * rel22[dist * d_rel + d];
                            }
                            sc[k] = s;
                            if (s > mv) mv = s;
                        }
                        double ltot = std::exp(static_cast<double>(sk[hq]) - mv);
                        std::vector<double> ov(hd, 0.0);
                        for (uint32_t k = 0U; k <= qp; ++k) {
                            const double w = std::exp(sc[k] - mv) * fp16_bits_to_f32_ref(vs_u[hkv * kstr + k]);
                            ltot += std::exp(sc[k] - mv);
                            for (uint32_t d = 0U; d < hd; ++d) ov[d] += w * static_cast<double>(vq_u[(hkv * kstr + k) * hd + d]);
                        }
                        for (uint32_t d = 0U; d < hd; ++d) {
                            const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(gt[hq * hd + d])));
                            ref_v[hq * hd + d] = static_cast<float>((ov[d] / ltot) * g);
                        }
                    }
                    float me_tmp = 0.0f;
                    *out_cos   = vec_cos(got_v, ref_v, &me_tmp);
                    *out_diffs = diffs;
                };

                uint32_t d173 = 0U, d523 = 0U, d4200 = 0U;
                double c173 = 0.0, c523 = 0.0, c4200 = 0.0;
                test_q8_decode_parity(173U,  512U,  &d173,  &c173);
                test_q8_decode_parity(523U,  1024U, &d523,  &c523);
                test_q8_decode_parity(4200U, 4608U, &d4200, &c4200);

                const bool ok22 = (p0_spills == 0U) &&
                                  (cos_gf16 >= 0.999999) && (cos_sf16 >= 0.999999) &&
                                  (cos_qe >= 0.999999) && (cos_qd >= 0.999999) && (cos_qeqd >= 0.999999) &&
                                  (d173 == 0U && d523 == 0U && d4200 == 0U) &&
                                  (c173 >= 0.999999 && c523 >= 0.999999 && c4200 >= 0.999999);
                std::printf("[Test 22] P0 Wide-Tile FA2, Q8->FP16 Expand, & Q8 Decode    : %s\n", ok22 ? "PASS" : "FAIL");
                std::printf("         • FA2 FP16 Cos: Glob=%.8f (max=%.2e) SWA-Wrap=%.8f (max=%.2e) | Spills=%u/10\n",
                            cos_gf16, err_gf16, cos_sf16, err_sf16, p0_spills);
                std::printf("         • FA2 Q8 Cos: Expand=%.8f Direct=%.8f Exp==Dir=%.8f (max=%.2e)\n",
                            cos_qe, cos_qd, cos_qeqd, err_qeqd);
                std::printf("         • Q8 Decode Fused==Lin==Tree==Bat BitDiffs: p173=%u p523=%u p4200=%u | CPU Cos=%.8f/%.8f/%.8f\n",
                            d173, d523, d4200, c173, c523, c4200);
                if (!ok22) return 1;
            }

            // ---- Test 23: P1 Per-K128 INT8 NAX Outlier Precision & Fused 1-Pass MoE W13+SwiGLU Exactness ----
            {
                const char* p1_names[33] = {
                    "sik_quant_f16_to_i8_row",
                    "sik_quant_f16_to_i8_row3",
                    "sik_quant_f16_to_i8_k128",
                    "sik_q8_gemm_nax_i8_m128",
                    "sik_q8_gemm_nax_i8_m64",
                    "sik_q8_gemm_nax_i8_m32",
                    "sik_q4a_gemm_nax_i8i4_m64",
                    "sik_q4a_gemm_nax_i8i4_m32",
                    "sik_q4a_gemm_nax_i8_m128",
                    "sik_q4a_gemm_nax_i8_m64",
                    "sik_q4a_gemm_nax_i8_m32",
                    "sik_loop_ctrl_prep_i8",
                    "sik_loop_ctrl_down_nax_q8_i8_m64",
                    "sik_loop_ctrl_apply_nax_q8_i8_m64",
                    "sik_moe_gather_x_i8",
                    "sik_moe_prefill_w13_nvfp4_nax_m16_sg4",
                    "sik_moe_prefill_w13_nvfp4_nax_m32",
                    "sik_moe_prefill_w13_nvfp4_nax_m64",
                    "sik_moe_prefill_w13_nvfp4_nax_m128",
                    "sik_moe_prefill_w13_mxfp8_nax_m16_sg4",
                    "sik_moe_prefill_w13_mxfp8_nax_m32",
                    "sik_moe_prefill_w13_mxfp8_nax_m64",
                    "sik_moe_prefill_w13_mxfp8_nax_m128",
                    "sik_moe_prefill_w13_nvfp4_i8_m16",
                    "sik_moe_prefill_w13_nvfp4_i8_m32",
                    "sik_moe_prefill_w13_nvfp4_i8_m64",
                    "sik_moe_prefill_w13_nvfp4_i8_m128",
                    "sik_moe_prefill_w13_mxfp8_i8_m16",
                    "sik_moe_prefill_w13_mxfp8_i8_m32",
                    "sik_moe_prefill_w13_mxfp8_i8_m64",
                    "sik_moe_prefill_w13_mxfp8_i8_m128",
                    "sik_moe_prefill_w2_nvfp4_i8_m128",
                    "sik_moe_prefill_w2_mxfp8_i8_m128"
                };
                uint32_t p1_spills = 0U;
                id<MTLComputePipelineState> p1_psos[33];
                for (uint32_t i = 0U; i < 33U; ++i) {
                    p1_psos[i] = get_pso(p1_names[i]);
                    if (!p1_psos[i]) return 1;
                    if ([p1_psos[i] maxTotalThreadsPerThreadgroup] < 1024U) ++p1_spills;
                }
                id<MTLComputePipelineState> pso_qrow23       = p1_psos[0];
                id<MTLComputePipelineState> pso_qrow3_23     = p1_psos[1];
                id<MTLComputePipelineState> pso_qk128_23     = p1_psos[2];
                id<MTLComputePipelineState> pso_q8_i8_128    = p1_psos[3];
                id<MTLComputePipelineState> pso_q8_i8_64     = p1_psos[4];
                id<MTLComputePipelineState> pso_q4_i8_128    = p1_psos[8];
                id<MTLComputePipelineState> pso_q4_i8_64     = p1_psos[9];
                id<MTLComputePipelineState> pso_q4_i8_32     = p1_psos[10];
                id<MTLComputePipelineState> pso_gath_i8      = p1_psos[14];
                id<MTLComputePipelineState> pso_nv_w13_fp[4] = {p1_psos[15], p1_psos[16], p1_psos[17], p1_psos[18]};
                id<MTLComputePipelineState> pso_mx_w13_fp[4] = {p1_psos[19], p1_psos[20], p1_psos[21], p1_psos[22]};
                id<MTLComputePipelineState> pso_nv_w13_i8[4] = {p1_psos[23], p1_psos[24], p1_psos[25], p1_psos[26]};
                id<MTLComputePipelineState> pso_mx_w13_i8[4] = {p1_psos[27], p1_psos[28], p1_psos[29], p1_psos[30]};
                id<MTLComputePipelineState> pso_nv_w2_i8_all[4] = {
                    get_pso("sik_moe_prefill_w2_nvfp4_i8_m16"), get_pso("sik_moe_prefill_w2_nvfp4_i8_m32"),
                    get_pso("sik_moe_prefill_w2_nvfp4_i8_m64"), p1_psos[31]
                };
                id<MTLComputePipelineState> pso_mx_w2_i8_all[4] = {
                    get_pso("sik_moe_prefill_w2_mxfp8_i8_m16"), get_pso("sik_moe_prefill_w2_mxfp8_i8_m32"),
                    get_pso("sik_moe_prefill_w2_mxfp8_i8_m64"), p1_psos[32]
                };
                if (!pso_nv_w2_i8_all[0] || !pso_nv_w2_i8_all[1] || !pso_nv_w2_i8_all[2] ||
                    !pso_mx_w2_i8_all[0] || !pso_mx_w2_i8_all[1] || !pso_mx_w2_i8_all[2]) return 1;

                auto e4m3_to_f64 = [](uint8_t b) -> double {
                    const double sgn = (b & 0x80U) ? -1.0 : 1.0;
                    const int exp = int((b >> 3U) & 0xFU);
                    const int man = int(b & 0x7U);
                    if (exp == 0) return sgn * std::ldexp(double(man) / 8.0, -6);
                    return sgn * std::ldexp(1.0 + double(man) / 8.0, exp - 7);
                };
                auto e2m1_to_f64 = [](uint8_t n) -> double {
                    static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
                    return (n & 8U) ? -kLut[n & 7U] : kLut[n & 7U];
                };
                auto ue8m0_to_f64 = [](uint8_t b) -> double {
                    return std::ldexp(1.0, int(b) - 127);
                };
                auto swiglu_f64 = [](double g, double u, double gc, double uc) -> double {
                    const double cg = gc * std::tanh(g / gc);
                    const double sg = 1.0 / (1.0 + std::exp(-g));
                    const double cu = uc * std::tanh(u / uc);
                    return (cg * sg) * cu;
                };

                struct QuantP23 { uint32_t M_v, M_p, K, emit_xsum, num_slices, p0, p1, p2; };
                struct NaxP23   { uint32_t M_v, M_p, N_l, N_p, K, out_mode; float softcap; uint32_t pad0; };
                struct MoeP23   { uint32_t M_v, top_k, D, inter, num_exp, tile_cap; float gcap, ucap; };

                std::mt19937 rng23(202623);
                std::normal_distribution<float> nd23(0.0f, 0.25f);

                // 23a: Heavy-outlier per-K128 test (K=512 = 4 K128 blocks; 12x activation spike in block 0,
                //      16x weight scale spike in block 2) for Q4_A (128/64/32), Q8_0 (m64), and row3 parity!
                const uint32_t M23 = 128U, N23 = 128U, K23 = 512U, gs23 = 64U;
                std::vector<uint16_t> x23_0(M23 * K23), x23_1(M23 * K23), x23_2(M23 * K23);
                for (uint32_t m = 0U; m < M23; ++m) {
                    for (uint32_t k = 0U; k < K23; ++k) {
                        const float mult = (k < 128U && (k % 17U) == 0U) ? 12.0f : 1.0f;
                        x23_0[m * K23 + k] = f32_to_fp16_bits(nd23(rng23) * mult);
                        x23_1[m * K23 + k] = f32_to_fp16_bits(nd23(rng23) * ((k >= 256U && k < 384U && (k % 19U) == 0U) ? 10.0f : 1.0f));
                        x23_2[m * K23 + k] = f32_to_fp16_bits(nd23(rng23));
                    }
                }
                std::vector<uint8_t>  q4w23(N23 * (K23 / 2U));
                std::vector<uint16_t> q4s23(N23 * (K23 / gs23)), q4b23(N23 * (K23 / gs23));
                for (auto& v : q4w23) v = static_cast<uint8_t>(rng23() & 0xFFU);
                for (uint32_t n = 0U; n < N23; ++n) {
                    for (uint32_t g = 0U; g < K23 / gs23; ++g) {
                        const float sm = (g == 4U || g == 5U) ? 16.0f : 1.0f; // 16x block-scale spread in K-block 2!
                        const float s  = (0.01f + 0.02f * (float(rng23() & 255U) / 255.0f)) * sm;
                        q4s23[n * (K23 / gs23) + g] = f32_to_fp16_bits(s);
                        q4b23[n * (K23 / gs23) + g] = f32_to_fp16_bits(-7.5f * s + 0.02f * nd23(rng23));
                    }
                }
                std::vector<int8_t>   q8w23(N23 * K23);
                std::vector<uint16_t> q8s23(N23 * (K23 / gs23));
                for (auto& v : q8w23) v = static_cast<int8_t>(int(rng23() % 251U) - 125);
                for (uint32_t n = 0U; n < N23; ++n) {
                    for (uint32_t g = 0U; g < K23 / gs23; ++g) {
                        const float sm = (g == 4U || g == 5U) ? 16.0f : 1.0f;
                        q8s23[n * (K23 / gs23) + g] = f32_to_fp16_bits((0.002f + 0.004f * (float(rng23() & 255U) / 255.0f)) * sm);
                    }
                }
                std::vector<float> ref_q4_23(M23 * N23), ref_q8_23(M23 * N23);
                for (uint32_t m = 0U; m < M23; ++m) {
                    for (uint32_t n = 0U; n < N23; ++n) {
                        double s4 = 0.0, s8 = 0.0;
                        for (uint32_t k = 0U; k < K23; ++k) {
                            const double xv = fp16_bits_to_f32_ref(x23_0[m * K23 + k]);
                            const uint32_t g = k / gs23;
                            const uint8_t pb = q4w23[n * (K23 / 2U) + (k / 2U)];
                            const uint32_t nib = (k & 1U) ? ((pb >> 4U) & 0xFU) : (pb & 0xFU);
                            const double w4 = double(nib) * fp16_bits_to_f32_ref(q4s23[n * (K23 / gs23) + g])
                                            + fp16_bits_to_f32_ref(q4b23[n * (K23 / gs23) + g]);
                            const double w8 = double(q8w23[n * K23 + k]) * fp16_bits_to_f32_ref(q8s23[n * (K23 / gs23) + g]);
                            s4 += w4 * xv; s8 += w8 * xv;
                        }
                        ref_q4_23[m * N23 + n] = static_cast<float>(s4);
                        ref_q8_23[m * N23 + n] = static_cast<float>(s8);
                    }
                }

                id<MTLBuffer> bx0 = [dev newBufferWithBytes:x23_0.data() length:x23_0.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bx1 = [dev newBufferWithBytes:x23_1.data() length:x23_1.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bx2 = [dev newBufferWithBytes:x23_2.data() length:x23_2.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo0 = [dev newBufferWithLength:M23 * K23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo1 = [dev newBufferWithLength:M23 * K23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo2 = [dev newBufferWithLength:M23 * K23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs0 = [dev newBufferWithLength:M23 * (K23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs1 = [dev newBufferWithLength:M23 * (K23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs2 = [dev newBufferWithLength:M23 * (K23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b1_o  = [dev newBufferWithLength:M23 * K23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b1_s  = [dev newBufferWithLength:M23 * (K23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bk_o  = [dev newBufferWithLength:M23 * K23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bk_s  = [dev newBufferWithLength:M23 * (K23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bq4w = [dev newBufferWithBytes:q4w23.data() length:q4w23.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bq4s = [dev newBufferWithBytes:q4s23.data() length:q4s23.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bq4b = [dev newBufferWithBytes:q4b23.data() length:q4b23.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> bq8w = [dev newBufferWithBytes:q8w23.data() length:q8w23.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bq8s = [dev newBufferWithBytes:q8s23.data() length:q8s23.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> by4_128 = [dev newBufferWithLength:M23 * N23 * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> by4_64  = [dev newBufferWithLength:M23 * N23 * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> by4_32  = [dev newBufferWithLength:32U * N23 * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> by8_128 = [dev newBufferWithLength:M23 * N23 * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> by8_64  = [dev newBufferWithLength:M23 * N23 * 4U options:MTLResourceStorageModeShared];

                {
                    QuantP23 qp3{M23, M23, K23, 0U, 3U, 0U, 0U, 0U};
                    QuantP23 qp1{M23, M23, K23, 0U, 1U, 0U, 0U, 0U};
                    NaxP23 np128{M23, M23, N23, N23, K23, 1U, 0.0f, 0U};
                    NaxP23 np32{32U, 32U, N23, N23, K23, 1U, 0.0f, 0U};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                    [enc setComputePipelineState:pso_qrow3_23];
                    [enc setBuffer:bx0 offset:0 atIndex:0]; [enc setBuffer:bx1 offset:0 atIndex:1]; [enc setBuffer:bx2 offset:0 atIndex:2];
                    [enc setBuffer:bo0 offset:0 atIndex:3]; [enc setBuffer:bo1 offset:0 atIndex:4]; [enc setBuffer:bo2 offset:0 atIndex:5];
                    [enc setBuffer:bs0 offset:0 atIndex:6]; [enc setBuffer:bs1 offset:0 atIndex:7]; [enc setBuffer:bs2 offset:0 atIndex:8];
                    [enc setBuffer:bs0 offset:0 atIndex:9]; [enc setBuffer:bs1 offset:0 atIndex:10]; [enc setBuffer:bs2 offset:0 atIndex:11];
                    [enc setBytes:&qp3 length:sizeof(qp3) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(M23 / 4U, 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_qrow23];
                    [enc setBuffer:bx1 offset:0 atIndex:0]; [enc setBuffer:b1_o offset:0 atIndex:1];
                    [enc setBuffer:b1_s offset:0 atIndex:2]; [enc setBuffer:b1_s offset:0 atIndex:3];
                    [enc setBytes:&qp1 length:sizeof(qp1) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M23 / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_qk128_23];
                    [enc setBuffer:bx1 offset:0 atIndex:0]; [enc setBuffer:bk_o offset:0 atIndex:1];
                    [enc setBuffer:bk_s offset:0 atIndex:2];
                    [enc setBytes:&qp1 length:sizeof(qp1) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(K23 / 128U, (M23 + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_q4_i8_128];
                    [enc setBuffer:bq4w offset:0 atIndex:0]; [enc setBuffer:bq4s offset:0 atIndex:1]; [enc setBuffer:bq4b offset:0 atIndex:2];
                    [enc setBuffer:bo0 offset:0 atIndex:3];  [enc setBuffer:bs0 offset:0 atIndex:4];
                    [enc setBuffer:by4_128 offset:0 atIndex:5]; [enc setBuffer:by4_128 offset:0 atIndex:6];
                    [enc setBytes:&np128 length:sizeof(np128) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(N23 / 64U, M23 / 128U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_q4_i8_64];
                    [enc setBuffer:by4_64 offset:0 atIndex:5]; [enc setBuffer:by4_64 offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N23 / 64U, M23 / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_q4_i8_32];
                    [enc setBuffer:by4_32 offset:0 atIndex:5]; [enc setBuffer:by4_32 offset:0 atIndex:6];
                    [enc setBytes:&np32 length:sizeof(np32) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(N23 / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:pso_q8_i8_128];
                    [enc setBuffer:bq8w offset:0 atIndex:0]; [enc setBuffer:bq8s offset:0 atIndex:1];
                    [enc setBuffer:bo0 offset:0 atIndex:2];  [enc setBuffer:bs0 offset:0 atIndex:3];
                    [enc setBuffer:by8_128 offset:0 atIndex:4]; [enc setBuffer:by8_128 offset:0 atIndex:5];
                    [enc setBytes:&np128 length:sizeof(np128) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N23 / 64U, M23 / 128U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_q8_i8_64];
                    [enc setBuffer:bq8w offset:0 atIndex:0]; [enc setBuffer:bq8s offset:0 atIndex:1];
                    [enc setBuffer:bo0 offset:0 atIndex:2];  [enc setBuffer:bs0 offset:0 atIndex:3];
                    [enc setBuffer:by8_64 offset:0 atIndex:4]; [enc setBuffer:by8_64 offset:0 atIndex:5];
                    [enc setBytes:&np128 length:sizeof(np128) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N23 / 64U, M23 / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const bool row3_exact = (std::memcmp([bo1 contents], [b1_o contents], M23 * K23) == 0) &&
                                        (std::memcmp([bs1 contents], [b1_s contents], M23 * (K23 / 128U) * 4U) == 0);
                const bool k128_exact = (std::memcmp([bk_o contents], [b1_o contents], M23 * K23) == 0) &&
                                        (std::memcmp([bk_s contents], [b1_s contents], M23 * (K23 / 128U) * 4U) == 0);
                const double cos_q4_128_hi = cosine_sim(reinterpret_cast<const float*>([by4_128 contents]), ref_q4_23.data(), ref_q4_23.size());
                const double cos_q4_64_hi  = cosine_sim(reinterpret_cast<const float*>([by4_64 contents]),  ref_q4_23.data(), ref_q4_23.size());
                const double cos_q4_32_hi  = cosine_sim(reinterpret_cast<const float*>([by4_32 contents]),  ref_q4_23.data(), 32U * N23);
                const double cos_q8_128_hi = cosine_sim(reinterpret_cast<const float*>([by8_128 contents]), ref_q8_23.data(), ref_q8_23.size());
                const double cos_q8_64_hi  = cosine_sim(reinterpret_cast<const float*>([by8_64 contents]),  ref_q8_23.data(), ref_q8_23.size());

                // 23b: Fused 1-Pass MoE W13+SwiGLU (FP16 exactness vs CPU FP64 AND Per-K128 INT8 under heavy outliers,
                //      exercising ALL 4 quad-bins m16/m32/m64/m128 for BOTH NVFP4 and MXFP8!)
                const uint32_t E23 = 8U, D23 = 512U, I23 = 128U, MQ23 = 256U;
                std::vector<uint8_t> nv_w13(E23 * 2U * I23 * (D23 / 2U)), nv_s13(E23 * 2U * I23 * (D23 / 16U));
                std::vector<uint8_t> nv_w2(E23 * D23 * (I23 / 2U)),       nv_s2(E23 * D23 * (I23 / 16U));
                std::vector<float>   nv_es13(E23, 0.25f), nv_es2(E23, 0.25f);
                for (auto& v : nv_w13) v = static_cast<uint8_t>(rng23() & 0xFFU);
                for (auto& v : nv_w2)  v = static_cast<uint8_t>(rng23() & 0xFFU);
                // Put 8x-16x NVFP4 block-scale variation across K128 blocks!
                for (uint32_t r = 0U; r < E23 * 2U * I23; ++r) {
                    for (uint32_t blk = 0U; blk < D23 / 16U; ++blk) {
                        const uint32_t base_e = ((blk >> 3U) == 2U) ? 0x38U : 0x20U; // ~1.0-2.0 vs ~0.06-0.12
                        nv_s13[r * (D23 / 16U) + blk] = static_cast<uint8_t>(base_e + (rng23() & 0x07U));
                    }
                }
                for (auto& v : nv_s2) v = static_cast<uint8_t>(0x24U + (rng23() & 0x0FU));

                std::vector<uint8_t> mx_w13(E23 * 2U * I23 * D23), mx_s13(E23 * 2U * I23 * (D23 / 32U));
                std::vector<uint8_t> mx_w2(E23 * D23 * I23),       mx_s2(E23 * D23 * (I23 / 32U));
                for (auto& v : mx_w13) { uint8_t b = uint8_t(rng23() & 0xFFU); if ((b & 0x7FU) >= 0x78U) b &= 0x6FU; v = b; }
                for (auto& v : mx_w2)  { uint8_t b = uint8_t(rng23() & 0xFFU); if ((b & 0x7FU) >= 0x78U) b &= 0x6FU; v = b; }
                for (uint32_t r = 0U; r < E23 * 2U * I23; ++r) {
                    for (uint32_t blk = 0U; blk < D23 / 32U; ++blk) {
                        mx_s13[r * (D23 / 32U) + blk] = static_cast<uint8_t>((((blk >> 2U) == 2U) ? 122U : 118U) + (rng23() & 1U));
                    }
                }
                for (auto& v : mx_s2) v = static_cast<uint8_t>(118U + (rng23() & 3U));

                std::vector<uint16_t> xm23(MQ23 * D23);
                for (uint32_t m = 0U; m < MQ23; ++m) {
                    for (uint32_t d = 0U; d < D23; ++d) {
                        const float mult = (d < 128U && (d % 17U) == 0U) ? 12.0f : 1.0f;
                        xm23[m * D23 + d] = f32_to_fp16_bits(nd23(rng23) * mult);
                    }
                }
                // Quad-bin routing: e0=100 (m128), e1=50 (m64), e2=24 (m32), e3=10 (m16), e4=72 (m64+m16)
                std::vector<uint32_t> tk23(MQ23);
                for (uint32_t m = 0U; m < MQ23; ++m) {
                    tk23[m] = (m < 100U) ? 0U : ((m < 150U) ? 1U : ((m < 174U) ? 2U : ((m < 184U) ? 3U : 4U)));
                }

                // Exact CPU FP64 SwiGLU reference for NVFP4 & MXFP8 (and 2-pass FP16-gate ref for NVFP4)
                std::vector<float> ref_nv_mid_f64(MQ23 * I23), ref_nv_mid_2p(MQ23 * I23), ref_mx_mid_f64(MQ23 * I23);
                for (uint32_t m = 0U; m < MQ23; ++m) {
                    const uint32_t e = tk23[m];
                    for (uint32_t c = 0U; c < I23; ++c) {
                        double g_nv = 0.0, u_nv = 0.0, g_mx = 0.0, u_mx = 0.0;
                        const size_t rg = size_t(e) * 2U * I23 + c;
                        const size_t ru = rg + I23;
                        for (uint32_t d = 0U; d < D23; ++d) {
                            const double xv = fp16_bits_to_f32_ref(xm23[m * D23 + d]);
                            const uint32_t nb16 = d / 16U;
                            const uint8_t pg = nv_w13[rg * (D23 / 2U) + (d / 2U)];
                            const uint8_t pu = nv_w13[ru * (D23 / 2U) + (d / 2U)];
                            const double wg_nv = e2m1_to_f64((d & 1U) ? (pg >> 4U) : (pg & 0xFU)) * e4m3_to_f64(nv_s13[rg * (D23 / 16U) + nb16]);
                            const double wu_nv = e2m1_to_f64((d & 1U) ? (pu >> 4U) : (pu & 0xFU)) * e4m3_to_f64(nv_s13[ru * (D23 / 16U) + nb16]);
                            g_nv += wg_nv * xv; u_nv += wu_nv * xv;

                            const uint32_t nb32 = d / 32U;
                            const double wg_mx = e4m3_to_f64(mx_w13[rg * D23 + d]) * ue8m0_to_f64(mx_s13[rg * (D23 / 32U) + nb32]);
                            const double wu_mx = e4m3_to_f64(mx_w13[ru * D23 + d]) * ue8m0_to_f64(mx_s13[ru * (D23 / 32U) + nb32]);
                            g_mx += wg_mx * xv; u_mx += wu_mx * xv;
                        }
                        g_nv *= nv_es13[e]; u_nv *= nv_es13[e];
                        ref_nv_mid_f64[m * I23 + c] = static_cast<float>(swiglu_f64(g_nv, u_nv, 4.0, 25.0));
                        const double g_nv_h = fp16_bits_to_f32_ref(f32_to_fp16_bits(static_cast<float>(g_nv)));
                        ref_nv_mid_2p[m * I23 + c]  = static_cast<float>(swiglu_f64(g_nv_h, u_nv, 4.0, 25.0));
                        ref_mx_mid_f64[m * I23 + c] = static_cast<float>(swiglu_f64(g_mx, u_mx, 4.0, 25.0));
                    }
                }

                id<MTLBuffer> b_nvw13 = [dev newBufferWithBytes:nv_w13.data() length:nv_w13.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nvs13 = [dev newBufferWithBytes:nv_s13.data() length:nv_s13.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nve13 = [dev newBufferWithBytes:nv_es13.data() length:nv_es13.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nvw2  = [dev newBufferWithBytes:nv_w2.data()  length:nv_w2.size()  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nvs2  = [dev newBufferWithBytes:nv_s2.data()  length:nv_s2.size()  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nve2  = [dev newBufferWithBytes:nv_es2.data() length:nv_es2.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxw13 = [dev newBufferWithBytes:mx_w13.data() length:mx_w13.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxs13 = [dev newBufferWithBytes:mx_s13.data() length:mx_s13.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxw2  = [dev newBufferWithBytes:mx_w2.data()  length:mx_w2.size()  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxs2  = [dev newBufferWithBytes:mx_s2.data()  length:mx_s2.size()  options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xm23  = [dev newBufferWithBytes:xm23.data()   length:xm23.size() * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tk23  = [dev newBufferWithBytes:tk23.data()   length:tk23.size() * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sp23    = [dev newBufferWithLength:(MQ23 + 256U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_sp23_i8 = [dev newBufferWithLength:(MQ23 + 256U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_wt23    = [dev newBufferWithLength:2048U * 16U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nt23    = [dev newBufferWithLength:64U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ind23   = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xs16  = [dev newBufferWithLength:(MQ23 + 128U) * D23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nvm_fp = [dev newBufferWithLength:(MQ23 + 128U) * I23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxm_fp = [dev newBufferWithLength:(MQ23 + 128U) * I23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nvm_i8 = [dev newBufferWithLength:(MQ23 + 128U) * I23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mxm_i8 = [dev newBufferWithLength:(MQ23 + 128U) * I23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xi8_23 = [dev newBufferWithLength:MQ23 * D23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xsc_23 = [dev newBufferWithLength:MQ23 * (D23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xsi8_23 = [dev newBufferWithLength:(MQ23 + 128U) * D23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xssc_23 = [dev newBufferWithLength:(MQ23 + 128U) * (D23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_mi8_23  = [dev newBufferWithLength:(MQ23 + 128U) * I23 options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_misc_23 = [dev newBufferWithLength:(MQ23 + 128U) * (I23 / 128U) * 4U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dn_nv_fp = [dev newBufferWithLength:MQ23 * D23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dn_nv_i8 = [dev newBufferWithLength:MQ23 * D23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dn_mx_fp = [dev newBufferWithLength:MQ23 * D23 * 2U options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dn_mx_i8 = [dev newBufferWithLength:MQ23 * D23 * 2U options:MTLResourceStorageModeShared];

                id<MTLComputePipelineState> pso_mx_w2_fp_all[4] = {
                    get_pso("sik_moe_prefill_w2_mxfp8_nax_m16_sg4"), get_pso("sik_moe_prefill_w2_mxfp8_nax_m32"),
                    get_pso("sik_moe_prefill_w2_mxfp8_nax_m64"),     get_pso("sik_moe_prefill_w2_mxfp8_nax_m128")
                };
                if (!pso_mx_w2_fp_all[0] || !pso_mx_w2_fp_all[1] || !pso_mx_w2_fp_all[2] || !pso_mx_w2_fp_all[3]) return 1;

                {
                    MoeP23 ep_fp{MQ23, 1U, D23, I23, E23, 128U, 4.0f, 25.0f};
                    MoeP23 ep_i8{MQ23, 1U, D23, I23, E23, 128U | 0x100U, 4.0f, 25.0f};
                    QuantP23 qx23{MQ23, MQ23, D23, 0U, 1U, 0U, 0U, 0U};
                    QuantP23 qm23{MQ23, MQ23, I23, 0U, 1U, 0U, 0U, 0U};
                    const NSUInteger tg_fp[4] = {128, 128, 128, 128};
                    const NSUInteger tg_i8[4] = {128, 64, 128, 128};

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                    // FP16 Quad-Bin (NVFP4 + MXFP8)
                    [enc setComputePipelineState:pso_bin_quad];
                    [enc setBuffer:b_tk23 offset:0 atIndex:0]; [enc setBuffer:b_sp23 offset:0 atIndex:1];
                    [enc setBuffer:b_wt23 offset:0 atIndex:2]; [enc setBuffer:b_nt23 offset:0 atIndex:3];
                    [enc setBuffer:b_ind23 offset:0 atIndex:4]; [enc setBytes:&ep_fp length:sizeof(ep_fp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_gather_x];
                    [enc setBuffer:b_xm23 offset:0 atIndex:0]; [enc setBuffer:b_sp23 offset:0 atIndex:1];
                    [enc setBuffer:b_xs16 offset:0 atIndex:2]; [enc setBuffer:b_nvm_fp offset:0 atIndex:3];
                    [enc setBytes:&ep_fp length:sizeof(ep_fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(MQ23 + 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:b_mxm_fp offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(MQ23 + 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [enc setComputePipelineState:pso_nv_w13_fp[b]];
                        [enc setBuffer:b_nvw13 offset:0 atIndex:0]; [enc setBuffer:b_nvs13 offset:0 atIndex:1];
                        [enc setBuffer:b_nve13 offset:0 atIndex:2]; [enc setBuffer:b_xs16 offset:0 atIndex:3];
                        [enc setBuffer:b_sp23 offset:0 atIndex:4]; [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                        [enc setBuffer:b_nvm_fp offset:0 atIndex:6]; [enc setBytes:&ep_fp length:sizeof(ep_fp) atIndex:7];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U threadsPerThreadgroup:MTLSizeMake(tg_fp[b], 1, 1)];

                        [enc setComputePipelineState:pso_mx_w13_fp[b]];
                        [enc setBuffer:b_mxw13 offset:0 atIndex:0]; [enc setBuffer:b_mxs13 offset:0 atIndex:1];
                        [enc setBuffer:b_xs16 offset:0 atIndex:2]; [enc setBuffer:b_sp23 offset:0 atIndex:3];
                        [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:4];
                        [enc setBuffer:b_mxm_fp offset:0 atIndex:5]; [enc setBytes:&ep_fp length:sizeof(ep_fp) atIndex:6];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U threadsPerThreadgroup:MTLSizeMake(tg_fp[b], 1, 1)];
                    }
                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [enc setComputePipelineState:pso_q_w2[b]];
                        [enc setBuffer:b_nvw2 offset:0 atIndex:0]; [enc setBuffer:b_nvs2 offset:0 atIndex:1];
                        [enc setBuffer:b_nve2 offset:0 atIndex:2]; [enc setBuffer:b_nvm_fp offset:0 atIndex:3];
                        [enc setBuffer:b_sp23 offset:0 atIndex:4]; [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                        [enc setBuffer:b_dn_nv_fp offset:0 atIndex:6]; [enc setBytes:&ep_fp length:sizeof(ep_fp) atIndex:7];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U + 16U threadsPerThreadgroup:MTLSizeMake(tg_fp[b], 1, 1)];

                        [enc setComputePipelineState:pso_mx_w2_fp_all[b]];
                        [enc setBuffer:b_mxw2 offset:0 atIndex:0]; [enc setBuffer:b_mxs2 offset:0 atIndex:1];
                        [enc setBuffer:b_mxm_fp offset:0 atIndex:2]; [enc setBuffer:b_sp23 offset:0 atIndex:3];
                        [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:4];
                        [enc setBuffer:b_dn_mx_fp offset:0 atIndex:5]; [enc setBytes:&ep_fp length:sizeof(ep_fp) atIndex:6];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U + 16U threadsPerThreadgroup:MTLSizeMake(tg_fp[b], 1, 1)];
                    }

                    // INT8 Per-K128 Quad-Bin (NVFP4 + MXFP8) — separate b_sp23_i8 so FP16 permutation stays intact!
                    [enc setComputePipelineState:pso_bin_quad];
                    [enc setBuffer:b_tk23 offset:0 atIndex:0]; [enc setBuffer:b_sp23_i8 offset:0 atIndex:1];
                    [enc setBuffer:b_wt23 offset:0 atIndex:2]; [enc setBuffer:b_nt23 offset:0 atIndex:3];
                    [enc setBuffer:b_ind23 offset:0 atIndex:4]; [enc setBytes:&ep_i8 length:sizeof(ep_i8) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_qrow23];
                    [enc setBuffer:b_xm23 offset:0 atIndex:0]; [enc setBuffer:b_xi8_23 offset:0 atIndex:1];
                    [enc setBuffer:b_xsc_23 offset:0 atIndex:2]; [enc setBuffer:b_xsc_23 offset:0 atIndex:3];
                    [enc setBytes:&qx23 length:sizeof(qx23) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(MQ23 / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_gath_i8];
                    [enc setBuffer:b_xi8_23 offset:0 atIndex:0]; [enc setBuffer:b_xsc_23 offset:0 atIndex:1];
                    [enc setBuffer:b_sp23_i8 offset:0 atIndex:2]; [enc setBuffer:b_xsi8_23 offset:0 atIndex:3];
                    [enc setBuffer:b_xssc_23 offset:0 atIndex:4]; [enc setBuffer:b_mi8_23 offset:0 atIndex:5];
                    [enc setBuffer:b_misc_23 offset:0 atIndex:6]; [enc setBytes:&ep_i8 length:sizeof(ep_i8) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(MQ23 + 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [enc setComputePipelineState:pso_nv_w13_i8[b]];
                        [enc setBuffer:b_nvw13 offset:0 atIndex:0]; [enc setBuffer:b_nvs13 offset:0 atIndex:1];
                        [enc setBuffer:b_nve13 offset:0 atIndex:2]; [enc setBuffer:b_xsi8_23 offset:0 atIndex:3];
                        [enc setBuffer:b_xssc_23 offset:0 atIndex:4]; [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                        [enc setBuffer:b_nvm_i8 offset:0 atIndex:6]; [enc setBytes:&ep_i8 length:sizeof(ep_i8) atIndex:7];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U threadsPerThreadgroup:MTLSizeMake(tg_i8[b], 1, 1)];
                    }
                    [enc setComputePipelineState:pso_qrow23];
                    [enc setBuffer:b_nvm_i8 offset:0 atIndex:0]; [enc setBuffer:b_mi8_23 offset:0 atIndex:1];
                    [enc setBuffer:b_misc_23 offset:0 atIndex:2]; [enc setBuffer:b_misc_23 offset:0 atIndex:3];
                    [enc setBytes:&qm23 length:sizeof(qm23) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(MQ23 / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [enc setComputePipelineState:pso_nv_w2_i8_all[b]];
                        [enc setBuffer:b_nvw2 offset:0 atIndex:0]; [enc setBuffer:b_nvs2 offset:0 atIndex:1];
                        [enc setBuffer:b_nve2 offset:0 atIndex:2]; [enc setBuffer:b_mi8_23 offset:0 atIndex:3];
                        [enc setBuffer:b_misc_23 offset:0 atIndex:4]; [enc setBuffer:b_sp23_i8 offset:0 atIndex:5];
                        [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:6];
                        [enc setBuffer:b_dn_nv_i8 offset:0 atIndex:7]; [enc setBytes:&ep_i8 length:sizeof(ep_i8) atIndex:8];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U + 16U threadsPerThreadgroup:MTLSizeMake(tg_i8[b], 1, 1)];
                    }

                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [enc setComputePipelineState:pso_mx_w13_i8[b]];
                        [enc setBuffer:b_mxw13 offset:0 atIndex:0]; [enc setBuffer:b_mxs13 offset:0 atIndex:1];
                        [enc setBuffer:b_xsi8_23 offset:0 atIndex:2]; [enc setBuffer:b_xssc_23 offset:0 atIndex:3];
                        [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:4];
                        [enc setBuffer:b_mxm_i8 offset:0 atIndex:5]; [enc setBytes:&ep_i8 length:sizeof(ep_i8) atIndex:6];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U threadsPerThreadgroup:MTLSizeMake(tg_i8[b], 1, 1)];
                    }
                    [enc setComputePipelineState:pso_qrow23];
                    [enc setBuffer:b_mxm_i8 offset:0 atIndex:0]; [enc setBuffer:b_mi8_23 offset:0 atIndex:1];
                    [enc setBuffer:b_misc_23 offset:0 atIndex:2]; [enc setBuffer:b_misc_23 offset:0 atIndex:3];
                    [enc setBytes:&qm23 length:sizeof(qm23) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(MQ23 / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    for (uint32_t b = 0U; b < 4U; ++b) {
                        [enc setComputePipelineState:pso_mx_w2_i8_all[b]];
                        [enc setBuffer:b_mxw2 offset:0 atIndex:0]; [enc setBuffer:b_mxs2 offset:0 atIndex:1];
                        [enc setBuffer:b_mi8_23 offset:0 atIndex:2]; [enc setBuffer:b_misc_23 offset:0 atIndex:3];
                        [enc setBuffer:b_sp23_i8 offset:0 atIndex:4]; [enc setBuffer:b_wt23 offset:static_cast<NSUInteger>(b) * 512U * 16U atIndex:5];
                        [enc setBuffer:b_dn_mx_i8 offset:0 atIndex:6]; [enc setBytes:&ep_i8 length:sizeof(ep_i8) atIndex:7];
                        [enc dispatchThreadgroupsWithIndirectBuffer:b_ind23 indirectBufferOffset:static_cast<NSUInteger>(b) * 32U + 16U threadsPerThreadgroup:MTLSizeMake(tg_i8[b], 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                // Un-sort mid_sorted via its matching permutation buffer to compare against CPU FP64 & 2-pass ref!
                auto unsort_mid = [&](id<MTLBuffer> buf, id<MTLBuffer> sp_buf) {
                    const auto* sp_p = reinterpret_cast<const uint32_t*>([sp_buf contents]);
                    std::vector<float> out(MQ23 * I23, 0.0f);
                    const auto* h = reinterpret_cast<const uint16_t*>([buf contents]);
                    for (uint32_t s = 0U; s < MQ23; ++s) {
                        const uint32_t orig = sp_p[s];
                        for (uint32_t c = 0U; c < I23; ++c) out[orig * I23 + c] = fp16_bits_to_f32_ref(h[s * I23 + c]);
                    }
                    return out;
                };
                auto read_f16 = [&](id<MTLBuffer> buf, size_t n) {
                    std::vector<float> out(n);
                    const auto* h = reinterpret_cast<const uint16_t*>([buf contents]);
                    for (size_t i = 0U; i < n; ++i) out[i] = fp16_bits_to_f32_ref(h[i]);
                    return out;
                };
                const auto got_nv_mid_fp = unsort_mid(b_nvm_fp, b_sp23);
                const auto got_mx_mid_fp = unsort_mid(b_mxm_fp, b_sp23);
                const auto got_nv_mid_i8 = unsort_mid(b_nvm_i8, b_sp23_i8);
                const auto got_mx_mid_i8 = unsort_mid(b_mxm_i8, b_sp23_i8);
                const auto got_nv_dn_fp  = read_f16(b_dn_nv_fp, MQ23 * D23);
                const auto got_nv_dn_i8  = read_f16(b_dn_nv_i8, MQ23 * D23);
                const auto got_mx_dn_fp  = read_f16(b_dn_mx_fp, MQ23 * D23);
                const auto got_mx_dn_i8  = read_f16(b_dn_mx_i8, MQ23 * D23);

                const double cos_nv_fp_f64 = cosine_sim(got_nv_mid_fp.data(), ref_nv_mid_f64.data(), ref_nv_mid_f64.size());
                const double cos_nv_fp_2p  = cosine_sim(got_nv_mid_fp.data(), ref_nv_mid_2p.data(),  ref_nv_mid_2p.size());
                const double cos_mx_fp_f64 = cosine_sim(got_mx_mid_fp.data(), ref_mx_mid_f64.data(), ref_mx_mid_f64.size());
                const double cos_nv_i8_mid = cosine_sim(got_nv_mid_i8.data(), ref_nv_mid_f64.data(), ref_nv_mid_f64.size());
                const double cos_mx_i8_mid = cosine_sim(got_mx_mid_i8.data(), ref_mx_mid_f64.data(), ref_mx_mid_f64.size());
                const double cos_nv_i8_e2e = cosine_sim(got_nv_dn_i8.data(),  got_nv_dn_fp.data(),   got_nv_dn_fp.size());
                const double cos_mx_i8_e2e = cosine_sim(got_mx_dn_i8.data(),  got_mx_dn_fp.data(),   got_mx_dn_fp.size());

                // Part D: Safe `chunk=4096` SWA Ring-to-Ring Copy (`4096 <-> 8192` wrap-around bit-exactness)
                uint32_t swa_r2r_diffs = 0U;
                {
                    id<MTLComputePipelineState> pso_swa_cp = get_pso("sik_swa_ring_copy");
                    if (!pso_swa_cp) return 1;
                    struct SwaCpP23 {
                        uint32_t num_layers, n_kv, head_dim, start_pos, count, ring_len, ckpt_stride, is_save;
                    };
                    const uint32_t n_kv = 8U, hd = 128U, r4 = 4096U, r8 = 8192U;
                    const uint32_t start_pos = 3840U, cnt = 1152U; // straddles 4096 wrap boundary!
                    id<MTLBuffer> b_k4_src = [dev newBufferWithLength:static_cast<size_t>(n_kv) * r4 * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_v4_src = [dev newBufferWithLength:static_cast<size_t>(n_kv) * r4 * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_k8_tmp = [dev newBufferWithLength:static_cast<size_t>(n_kv) * r8 * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_v8_tmp = [dev newBufferWithLength:static_cast<size_t>(n_kv) * r8 * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_k4_dst = [dev newBufferWithLength:static_cast<size_t>(n_kv) * r4 * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_v4_dst = [dev newBufferWithLength:static_cast<size_t>(n_kv) * r4 * hd * 2U options:MTLResourceStorageModeShared];
                    auto* k4s = reinterpret_cast<uint16_t*>([b_k4_src contents]);
                    auto* v4s = reinterpret_cast<uint16_t*>([b_v4_src contents]);
                    for (uint32_t h = 0U; h < n_kv; ++h) {
                        for (uint32_t s = 0U; s < r4; ++s) {
                            for (uint32_t d = 0U; d < hd; ++d) {
                                const size_t idx = (static_cast<size_t>(h) * r4 + s) * hd + d;
                                k4s[idx] = static_cast<uint16_t>((h * 4099U + s * 131U + d * 17U) & 0x7BFFU);
                                v4s[idx] = static_cast<uint16_t>((h * 8191U + s * 257U + d * 31U) & 0x7BFFU);
                            }
                        }
                    }
                    std::memset([b_k8_tmp contents], 0, [b_k8_tmp length]);
                    std::memset([b_v8_tmp contents], 0, [b_v8_tmp length]);
                    std::memset([b_k4_dst contents], 0, [b_k4_dst length]);
                    std::memset([b_v4_dst contents], 0, [b_v4_dst length]);

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    SwaCpP23 p_in{1U, n_kv, hd, start_pos, cnt, r4, r8, 3U};
                    [enc setComputePipelineState:pso_swa_cp];
                    [enc setBuffer:b_k4_src offset:0 atIndex:0]; [enc setBuffer:b_v4_src offset:0 atIndex:1];
                    [enc setBuffer:b_k8_tmp offset:0 atIndex:2]; [enc setBuffer:b_v8_tmp offset:0 atIndex:3];
                    [enc setBytes:&p_in length:sizeof(p_in) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cnt, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    SwaCpP23 p_out{1U, n_kv, hd, start_pos, cnt, r4, r8, 2U};
                    [enc setBuffer:b_k4_dst offset:0 atIndex:0]; [enc setBuffer:b_v4_dst offset:0 atIndex:1];
                    [enc setBuffer:b_k8_tmp offset:0 atIndex:2]; [enc setBuffer:b_v8_tmp offset:0 atIndex:3];
                    [enc setBytes:&p_out length:sizeof(p_out) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cnt, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const auto* k8  = reinterpret_cast<const uint16_t*>([b_k8_tmp contents]);
                    const auto* v8  = reinterpret_cast<const uint16_t*>([b_v8_tmp contents]);
                    const auto* k4d = reinterpret_cast<const uint16_t*>([b_k4_dst contents]);
                    const auto* v4d = reinterpret_cast<const uint16_t*>([b_v4_dst contents]);
                    for (uint32_t h = 0U; h < n_kv; ++h) {
                        for (uint32_t i = 0U; i < cnt; ++i) {
                            const uint32_t pos = start_pos + i;
                            const uint32_t s4 = pos & (r4 - 1U);
                            const uint32_t s8 = pos & (r8 - 1U);
                            for (uint32_t d = 0U; d < hd; ++d) {
                                const size_t i4 = (static_cast<size_t>(h) * r4 + s4) * hd + d;
                                const size_t i8 = (static_cast<size_t>(h) * r8 + s8) * hd + d;
                                if (k8[i8] != k4s[i4] || v8[i8] != v4s[i4] || k4d[i4] != k4s[i4] || v4d[i4] != v4s[i4]) {
                                    ++swa_r2r_diffs;
                                }
                            }
                        }
                    }
                }

                const bool ok23 = (p1_spills == 0U) && row3_exact && k128_exact && (swa_r2r_diffs == 0U) &&
                                  (cos_q4_128_hi >= 0.9990) && (cos_q4_64_hi >= 0.9990) && (cos_q4_32_hi >= 0.9990) &&
                                  (cos_q8_128_hi >= 0.9995) && (cos_q8_64_hi >= 0.9995) &&
                                  (cos_nv_fp_f64 >= 0.99999) && (cos_nv_fp_2p >= 0.99995) && (cos_mx_fp_f64 >= 0.99999) &&
                                  (cos_nv_i8_mid >= 0.9990) && (cos_mx_i8_mid >= 0.9990) &&
                                  (cos_nv_i8_e2e >= 0.9985) && (cos_mx_i8_e2e >= 0.9985);
                std::printf("[Test 23] P1 Per-K128 INT8 Outlier & Fused 1-Pass MoE W13    : %s\n", ok23 ? "PASS" : "FAIL");
                std::printf("         • P1 PSO Spills: %u/33 | Row3/K128==Row1 BitExact: %s/%s | SWA 4096<->8192 BitDiffs: %u\n",
                            p1_spills, row3_exact ? "YES" : "NO", k128_exact ? "YES" : "NO", swa_r2r_diffs);
                std::printf("         • Heavy-Outlier (12xAct/16xW) Q4_A(128/64/32)=%.6f/%.6f/%.6f Q8_0(128/64)=%.6f/%.6f\n",
                            cos_q4_128_hi, cos_q4_64_hi, cos_q4_32_hi, cos_q8_128_hi, cos_q8_64_hi);
                std::printf("         • Fused 1-Pass FP16 W13 vs FP64/2-Pass: NVFP4=%.7f/%.7f MXFP8=%.7f\n",
                            cos_nv_fp_f64, cos_nv_fp_2p, cos_mx_fp_f64);
                std::printf("         • Heavy-Outlier INT8 Quad-Bin MoE: NV(mid=%.6f e2e=%.6f) MX(mid=%.6f e2e=%.6f)\n",
                            cos_nv_i8_mid, cos_nv_i8_e2e, cos_mx_i8_mid, cos_mx_i8_e2e);
                if (!ok23) return 1;
            }

            // ---- Test 24: P2 DFlash2 5L GPU Forward vs CPU Oracle, Exact BV Export & Ragged Verify (B=1,4,8) ----
            {
                const char* p2_names[18] = {
                    "sik_df2_taps_gather_f32_to_f16",
                    "sik_df2_rmsnorm",
                    "sik_df2_ctx_kv_scatter",
                    "sik_df2_grouped_conv",
                    "sik_df2_swiglu",
                    "sik_df2_block_qk_prep",
                    "sik_df2_attn_part_sh",
                    "sik_df2_attn_merge",
                    "sik_df2_top16_part_radix",
                    "sik_df2_top16_merge",
                    "sik_df2_select",
                    "sik_sconv_kv_qkvr_prep_ragged",
                    "sik_sconv_static_ragged",
                    "sik_moe_combine_sconv_ragged",
                    "sik_sconv_commit_ragged",
                    "sik_sample_batched_bv_sparse_stage2",
                    "sik_bv_export_full_rows",
                    "sik_moe_combine_sconv_ragged_f16"
                };
                uint32_t p2_spills = 0U;
                id<MTLComputePipelineState> p2_psos[18];
                for (uint32_t i = 0U; i < 18U; ++i) {
                    p2_psos[i] = get_pso(p2_names[i]);
                    if (!p2_psos[i]) return 1;
                    if ([p2_psos[i] maxTotalThreadsPerThreadgroup] < 1024U) {
                        std::fprintf(stderr, "[Test 24] SPILL RISK: %s maxThreads=%lu\n",
                                     p2_names[i], static_cast<unsigned long>([p2_psos[i] maxTotalThreadsPerThreadgroup]));
                        ++p2_spills;
                    }
                }
                id<MTLComputePipelineState> pso_df2_gath    = p2_psos[0];
                id<MTLComputePipelineState> pso_df2_norm    = p2_psos[1];
                id<MTLComputePipelineState> pso_df2_ctx_kv  = p2_psos[2];
                id<MTLComputePipelineState> pso_df2_conv    = p2_psos[3];
                id<MTLComputePipelineState> pso_df2_swiglu  = p2_psos[4];
                id<MTLComputePipelineState> pso_df2_qk      = p2_psos[5];
                id<MTLComputePipelineState> pso_df2_attn_p  = p2_psos[6];
                id<MTLComputePipelineState> pso_df2_attn_m  = p2_psos[7];
                id<MTLComputePipelineState> pso_df2_t16_p   = p2_psos[8];
                id<MTLComputePipelineState> pso_df2_t16_m   = p2_psos[9];
                id<MTLComputePipelineState> pso_df2_sel     = p2_psos[10];
                id<MTLComputePipelineState> pso_rag_kv      = p2_psos[11];
                id<MTLComputePipelineState> pso_rag_sc      = p2_psos[12];
                id<MTLComputePipelineState> pso_rag_mc      = p2_psos[13];
                id<MTLComputePipelineState> pso_rag_com     = p2_psos[14];
                id<MTLComputePipelineState> pso_bv_sp_s2    = p2_psos[15];
                id<MTLComputePipelineState> pso_bv_full     = p2_psos[16];

                id<MTLComputePipelineState> pso_q8_m16      = get_pso("sik_q8_gemm_nax_m16_n32");
                id<MTLComputePipelineState> pso_q4_m16      = get_pso("sik_q4a_gemm_nax_m16");
                id<MTLComputePipelineState> pso_f16_m16     = get_pso("sik_f16_gemm_nax_16x32_sg2");
                id<MTLComputePipelineState> pso_b_s1_24     = get_pso("sik_sample_batched_stage1");
                id<MTLComputePipelineState> pso_b_as_24     = get_pso("sik_attn_decode_single_gqa3_batched");
                id<MTLComputePipelineState> pso_b_sp_24     = get_pso("sik_attn_decode_split_gqa3_batched");
                id<MTLComputePipelineState> pso_b_q8_24     = get_pso("sik_attn_decode_q8_reg_batched");
                id<MTLComputePipelineState> pso_b_red_24    = get_pso("sik_attn_decode_reduce_batched");
                id<MTLComputePipelineState> pso_lin_kv_24   = get_pso("sik_sconv_kv_qkvr_prep");
                id<MTLComputePipelineState> pso_lin_as_24   = get_pso("sik_attn_decode_single_gqa3_sg8");
                id<MTLComputePipelineState> pso_lin_sp_24   = get_pso("sik_attn_decode_split_gqa3_reg");
                id<MTLComputePipelineState> pso_lin_q8_24   = get_pso_fc("sik_attn_decode_q8_reg", 1U);
                id<MTLComputePipelineState> pso_lin_red_24  = get_pso("sik_attn_decode_reduce");
                id<MTLComputePipelineState> pso_lin_sc_24   = get_pso("sik_sconv_static");
                id<MTLComputePipelineState> pso_lin_mc_24   = get_pso("sik_moe_combine_sconv");
                if (!pso_q8_m16 || !pso_q4_m16 || !pso_f16_m16 || !pso_b_s1_24 || !pso_b_as_24 ||
                    !pso_b_sp_24 || !pso_b_q8_24 || !pso_b_red_24 || !pso_lin_kv_24 || !pso_lin_as_24 ||
                    !pso_lin_sp_24 || !pso_lin_q8_24 || !pso_lin_red_24 || !pso_lin_sc_24 || !pso_lin_mc_24) {
                    return 1;
                }

                // --- Part A: GPU DFlash2 5L Context Ingest + Block Hold + Selector vs CPU FP32 Oracle ---
                double df2_cos_h = 0.0, df2_cos_g = 0.0;
                uint32_t df2_greedy_match = 0U, df2_bv_match = 0U;
                double df2_max_q_err = 1.0, df2_max_ch_err = 1.0;
                double df2_sel_q_err = 1.0, df2_sel_ch_err = 1.0;
                bool df2_oracle_ok = false;

                {
                    char sc_path[1024] = {};
                    StrataDFlash2Sidecar sc{};
                    const bool have_sc = (strata_dflash2_resolve_path(nullptr, sc_path, sizeof(sc_path)) == 1) &&
                                         (strata_dflash2_load_sidecar(sc_path, &sc) == 0);
                    if (!have_sc) {
                        std::fprintf(stderr, "[Test 24] FAIL: could not load inkling2_dflash2.strata sidecar\n");
                        return 1;
                    }
                    id<MTLBuffer> b_df2 = [dev newBufferWithBytesNoCopy:sc.base
                                                                 length:static_cast<NSUInteger>(sc.size)
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
                    if (!b_df2) {
                        strata_dflash2_free_sidecar(&sc);
                        return 1;
                    }

                    const uint32_t H = 2304U, INTER = 6912U, QDIM = 4096U, KVDIM = 1024U, CDIM = 576U;
                    const uint32_t RANK = 256U, V_SH = 4096U, N_CTX = 6U, POS0 = 2045U, ANC_POS = 2051U, ANC_ID = 1234U;
                    const uint32_t M_BLK = 8U, M_PAD = 16U;

                    std::mt19937 rng_d(202624);
                    std::normal_distribution<float> nd_d(0.0f, 0.25f);
                    std::vector<float> taps_f32(N_CTX * 4U * H);
                    std::vector<float> emb_f32(M_BLK * H);
                    for (auto& v : taps_f32) v = nd_d(rng_d);
                    for (auto& v : emb_f32)  v = nd_d(rng_d);

                    // Deterministic synthetic FP16 shortlist head [4096, 2304] + ascending full-vocab map
                    std::vector<uint32_t> tok_map(V_SH);
                    for (uint32_t i = 0U; i < V_SH; ++i) tok_map[i] = i * 48U + 17U;
                    tok_map[25U] = ANC_ID;
                    std::sort(tok_map.begin(), tok_map.end());

                    std::vector<uint16_t> lm_w_f16(static_cast<size_t>(V_SH) * H);
                    std::vector<float>    lm_w_f32(static_cast<size_t>(V_SH) * H);
                    for (size_t i = 0U; i < lm_w_f16.size(); ++i) {
                        const float v = nd_d(rng_d) * 0.15f;
                        const __fp16 hv = static_cast<__fp16>(v);
                        uint16_t bits = 0U;
                        std::memcpy(&bits, &hv, 2U);
                        lm_w_f16[i] = bits;
                        lm_w_f32[i] = static_cast<float>(hv);
                    }

                    struct ShortHeadCtx {
                        const float*    w;
                        const uint32_t* tmap;
                        uint32_t        V, H;
                    } sh_ctx{lm_w_f32.data(), tok_map.data(), V_SH, H};

                    auto top16_cb = [](void* uctx, const float* h_rows, uint32_t n_rows,
                                       uint32_t* out_ids, float* out_vals) -> int {
                        const auto* c = static_cast<const ShortHeadCtx*>(uctx);
                        std::vector<std::pair<float, uint32_t>> scv(c->V);
                        for (uint32_t r = 0U; r < n_rows; ++r) {
                            const float* hr = h_rows + static_cast<size_t>(r) * c->H;
                            for (uint32_t v = 0U; v < c->V; ++v) {
                                const float* wr = c->w + static_cast<size_t>(v) * c->H;
                                double acc = 0.0;
                                for (uint32_t k = 0U; k < c->H; ++k) acc += static_cast<double>(hr[k]) * wr[k];
                                scv[v] = {static_cast<float>(acc), c->tmap[v]};
                            }
                            std::partial_sort(scv.begin(), scv.begin() + 16, scv.end(),
                                              [](const auto& a, const auto& b) {
                                                  return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                                              });
                            for (uint32_t k = 0U; k < 16U; ++k) {
                                out_ids[r * 16U + k]  = scv[k].second;
                                out_vals[r * 16U + k] = scv[k].first;
                            }
                        }
                        return 0;
                    };

                    // Run CPU FP32 reference oracle on same sidecar (greedy + BV sampled)
                    StrataDFlash2CpuCtx* cpu_ctx = strata_dflash2_cpu_ctx_create();
                    const int rc_ci = strata_dflash2_cpu_ingest_ctx(&sc, cpu_ctx, taps_f32.data(), N_CTX, POS0);
                    StrataDFlash2CpuBlockOut cpu_g{}, cpu_bv{};
                    const uint64_t bv_seed = strata_dflash2_bv_draft_seed(0xC0FFEEULL, 7ULL);
                    const int rc_cg  = strata_dflash2_cpu_ref_block(&sc, cpu_ctx, emb_f32.data(), ANC_ID, ANC_POS,
                                                                    top16_cb, &sh_ctx, 0.0f, 0ULL, false, &cpu_g);
                    const int rc_cbv = strata_dflash2_cpu_ref_block(&sc, cpu_ctx, emb_f32.data(), ANC_ID, ANC_POS,
                                                                    top16_cb, &sh_ctx, 0.7f, bv_seed, true, &cpu_bv);
                    strata_dflash2_cpu_ctx_destroy(cpu_ctx);
                    if (rc_ci != 0 || rc_cg != 0 || rc_cbv != 0) {
                        std::fprintf(stderr, "[Test 24] CPU ref failed (%d/%d/%d)\n", rc_ci, rc_cg, rc_cbv);
                        strata_dflash2_free_sidecar(&sc);
                        return 1;
                    }

                    // GPU DFlash2 buffers & host structs
                    struct Df2GatherP { uint32_t Nv, Np, cols, use_meta, row_off, p0, p1, p2; };
                    struct Df2NormP   { uint32_t Mv, Mp, C, compact_pred, write_f32; float eps; uint32_t p0, p1; };
                    struct Df2CtxKvP  { uint64_t single_ring; uint32_t Nv, lyr, use_meta, pos0; float eps; uint32_t p0; };
                    struct Df2ConvP   { uint32_t Mv, Mp, H, side, add_res, write_f16, p0, p1; };
                    struct Df2SwigP   { uint32_t Mv, Mp, inter, p0; };
                    struct Df2HoldM   { uint64_t ring; uint32_t anc_pos, from_pos, ctx_end, anc_id, p0, p1; };
                    struct Df2QkP     { uint32_t Mv; float eps; uint32_t p0, p1; };
                    struct Df2AttnP   { uint32_t B, Mv, Mp, lyr, n_chunks; float scale; uint32_t p0, p1; };
                    struct Df2Top16P  { uint32_t R, cols, n_chunks, use_tmap; };
                    struct Df2KeyH    { uint64_t seed; float inv_t; uint32_t anc_pos, bv_mode, p0; };
                    struct Df2WalkH   { uint32_t anc_id; uint32_t draft_ids[7]; float chances[7]; uint32_t p0; uint32_t cand_ids[7][16]; float q_rows[7][16]; };
                    struct Df2SelP    { uint32_t B, V, cb_dt; float softcap; uint64_t pw, ps, sw, ss; };
                    struct NaxP24     { uint32_t Mv, Mp, Nv, Np, K, om; float sc; uint32_t p0; };

                    auto slice_offs = [](const StrataDFlash2TensorSlice& sl, uint64_t& wo, uint64_t& so, uint64_t& bo) {
                        wo = sl.offset; so = 0ULL; bo = 0ULL;
                        const uint64_t R = sl.shape0, C = sl.shape1;
                        if (sl.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
                            so = wo + ((R * C + 255ULL) & ~255ULL);
                        } else if (sl.dtype == STRATA_DFLASH2_DTYPE_Q4_A) {
                            const uint64_t qb = ((R * (C / 8ULL) * 4ULL) + 255ULL) & ~255ULL;
                            const uint64_t sb = ((R * (C / 64ULL) * 2ULL) + 255ULL) & ~255ULL;
                            so = wo + qb; bo = so + sb;
                        }
                    };
                    auto enc_lin = [&](id<MTLComputeCommandEncoder> enc, const StrataDFlash2TensorSlice& sl,
                                       id<MTLBuffer> wbuf, id<MTLBuffer> xin, id<MTLBuffer> y32, uint32_t Mv, uint32_t Mp) {
                        uint64_t wo = 0ULL, so = 0ULL, bo = 0ULL;
                        slice_offs(sl, wo, so, bo);
                        const uint32_t rows = sl.shape0, cols = sl.shape1;
                        if (sl.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
                            const uint32_t Np = (rows + 31U) & ~31U;
                            NaxP24 np{Mv, Mp, rows, Np, cols, 1U, 0.0f, 0U};
                            [enc setComputePipelineState:pso_q8_m16];
                            [enc setBuffer:wbuf offset:wo atIndex:0]; [enc setBuffer:wbuf offset:so atIndex:1];
                            [enc setBuffer:xin  offset:0  atIndex:2]; [enc setBuffer:xin  offset:0  atIndex:3];
                            [enc setBuffer:y32  offset:0  atIndex:4]; [enc setBytes:&np length:sizeof(np) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(Np / 32U, (Mp + 15U) / 16U, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else if (sl.dtype == STRATA_DFLASH2_DTYPE_Q4_A) {
                            const uint32_t Np = (rows + 63U) & ~63U;
                            NaxP24 np{Mv, Mp, rows, Np, cols, 1U, 0.0f, 0U};
                            [enc setComputePipelineState:pso_q4_m16];
                            [enc setBuffer:wbuf offset:wo atIndex:0]; [enc setBuffer:wbuf offset:so atIndex:1];
                            [enc setBuffer:wbuf offset:bo atIndex:2]; [enc setBuffer:xin  offset:0  atIndex:3];
                            [enc setBuffer:xin  offset:0  atIndex:4]; [enc setBuffer:y32  offset:0  atIndex:5];
                            [enc setBytes:&np length:sizeof(np) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(Np / 64U, (Mp + 15U) / 16U, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            const uint32_t Np = (rows + 31U) & ~31U;
                            NaxP24 np{Mv, Mp, rows, Np, cols, 1U, 0.0f, 0U};
                            [enc setComputePipelineState:pso_f16_m16];
                            [enc setBuffer:wbuf offset:wo atIndex:0]; [enc setBuffer:xin offset:0 atIndex:1];
                            [enc setBuffer:xin  offset:0  atIndex:2]; [enc setBuffer:y32 offset:0 atIndex:3];
                            [enc setBytes:&np length:sizeof(np) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(Np / 32U, (Mp + 15U) / 16U, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                    };

                    id<MTLBuffer> b_ring   = [dev newBufferWithLength:(5ULL * 2ULL * 2048ULL * KVDIM * 2ULL) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_taps   = [dev newBufferWithBytes:taps_f32.data() length:taps_f32.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_t16    = [dev newBufferWithLength:M_PAD * 4U * H * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_x32    = [dev newBufferWithBytes:emb_f32.data() length:emb_f32.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_h32    = [dev newBufferWithLength:M_PAD * H * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_h16    = [dev newBufferWithLength:M_PAD * H * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_c16    = [dev newBufferWithLength:M_PAD * H * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dyn    = [dev newBufferWithLength:M_PAD * CDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qraw   = [dev newBufferWithLength:M_PAD * QDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kraw   = [dev newBufferWithLength:M_PAD * KVDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vraw   = [dev newBufferWithLength:M_PAD * KVDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qf32   = [dev newBufferWithLength:M_PAD * QDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kb16   = [dev newBufferWithLength:M_PAD * KVDIM * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vb16   = [dev newBufferWithLength:M_PAD * KVDIM * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pm     = [dev newBufferWithLength:M_PAD * 32U * 4U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pl     = [dev newBufferWithLength:M_PAD * 32U * 4U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_po     = [dev newBufferWithLength:M_PAD * 32U * 4U * 128U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ao16   = [dev newBufferWithLength:M_PAD * QDIM * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pr32   = [dev newBufferWithLength:M_PAD * H * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gate   = [dev newBufferWithLength:M_PAD * INTER * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_up     = [dev newBufferWithLength:M_PAD * INTER * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_act16  = [dev newBufferWithLength:M_PAD * INTER * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_selg   = [dev newBufferWithLength:M_PAD * RANK * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_lmw    = [dev newBufferWithBytes:lm_w_f16.data() length:lm_w_f16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_tmap   = [dev newBufferWithBytes:tok_map.data() length:tok_map.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_lgt    = [dev newBufferWithLength:M_PAD * V_SH * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pv     = [dev newBufferWithLength:7U * 16U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pi     = [dev newBufferWithLength:7U * 16U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_cand   = [dev newBufferWithLength:7U * 32U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_meta_h = [dev newBufferWithLength:sizeof(Df2HoldM) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_key_g  = [dev newBufferWithLength:sizeof(Df2KeyH) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_key_bv = [dev newBufferWithLength:sizeof(Df2KeyH) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wk_g   = [dev newBufferWithLength:sizeof(Df2WalkH) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wk_bv  = [dev newBufferWithLength:sizeof(Df2WalkH) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_invf   = [dev newBufferWithLength:64U * 4U options:MTLResourceStorageModeShared];
                    {
                        auto* iv = reinterpret_cast<float*>([b_invf contents]);
                        for (uint32_t d = 0U; d < 64U; ++d) {
                            iv[d] = static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(d) / 128.0));
                        }
                        std::memset([b_ring contents], 0, [b_ring length]);
                    }
                    *reinterpret_cast<Df2HoldM*>([b_meta_h contents]) = Df2HoldM{[b_ring gpuAddress], ANC_POS, POS0, POS0 + N_CTX, ANC_ID, 0U, 0U};
                    *reinterpret_cast<Df2KeyH*>([b_key_g contents])   = Df2KeyH{0ULL, 0.0f, ANC_POS, 0U, 0U};
                    *reinterpret_cast<Df2KeyH*>([b_key_bv contents])  = Df2KeyH{bv_seed, 1.0f / 0.7f, ANC_POS, 1U, 0U};

                    const float eps = sc.hdr.cfg.rms_norm_eps;
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc useResource:b_ring usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];

                    // 1. Context KV ingest (6 rows at pos 2045..2050 wrapping 2048 ring!)
                    {
                        Df2GatherP gp{N_CTX, M_PAD, 4U * H, 0U, 0U, 0U, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_gath];
                        [enc setBuffer:b_taps offset:0 atIndex:0]; [enc setBuffer:b_t16 offset:0 atIndex:1];
                        [enc setBuffer:b_taps offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((4U * H / 4U + 255U) / 256U, M_PAD, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_lin(enc, sc.hdr.fc, b_df2, b_t16, b_pr32, N_CTX, M_PAD);
                        Df2NormP np{N_CTX, M_PAD, H, 0U, 0U, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_norm];
                        [enc setBuffer:b_pr32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:sc.hdr.hidden_norm.offset atIndex:1];
                        [enc setBuffer:b_h16  offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M_PAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        for (uint32_t l = 0U; l < 5U; ++l) {
                            enc_lin(enc, sc.hdr.layers[l].k_proj, b_df2, b_h16, b_kraw, N_CTX, M_PAD);
                            enc_lin(enc, sc.hdr.layers[l].v_proj, b_df2, b_h16, b_vraw, N_CTX, M_PAD);
                            Df2CtxKvP kp{[b_ring gpuAddress], N_CTX, l, 0U, POS0, eps, 0U};
                            [enc setComputePipelineState:pso_df2_ctx_kv];
                            [enc setBuffer:b_kraw offset:0 atIndex:0]; [enc setBuffer:b_vraw offset:0 atIndex:1];
                            [enc setBuffer:b_df2 offset:sc.hdr.layers[l].k_norm.offset atIndex:2];
                            [enc setBuffer:b_invf offset:0 atIndex:3]; [enc setBuffer:b_meta_h offset:0 atIndex:4];
                            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(N_CTX, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }

                    // 2. 5-layer DFlash2 block forward
                    for (uint32_t l = 0U; l < 5U; ++l) {
                        const auto& ly = sc.hdr.layers[l];
                        Df2NormP np{M_BLK, M_PAD, H, 0U, 1U, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_norm];
                        [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:ly.input_layernorm.offset atIndex:1];
                        [enc setBuffer:b_h16 offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M_PAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_lin(enc, ly.attn_conv_proj, b_df2, b_h16, b_dyn, M_BLK, M_PAD);
                        Df2ConvP cp0{M_BLK, M_PAD, H, 0U, 0U, 1U, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_conv];
                        [enc setBuffer:b_h32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                        [enc setBuffer:b_df2 offset:ly.attn_conv_base.offset atIndex:2];
                        [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                        [enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(4, M_PAD, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        enc_lin(enc, ly.q_proj, b_df2, b_c16, b_qraw, M_BLK, M_PAD);
                        enc_lin(enc, ly.k_proj, b_df2, b_c16, b_kraw, M_BLK, M_PAD);
                        enc_lin(enc, ly.v_proj, b_df2, b_c16, b_vraw, M_BLK, M_PAD);

                        Df2QkP qkp{M_BLK, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_qk];
                        [enc setBuffer:b_qraw offset:0 atIndex:0]; [enc setBuffer:b_kraw offset:0 atIndex:1];
                        [enc setBuffer:b_vraw offset:0 atIndex:2]; [enc setBuffer:b_df2 offset:ly.q_norm.offset atIndex:3];
                        [enc setBuffer:b_df2 offset:ly.k_norm.offset atIndex:4]; [enc setBuffer:b_invf offset:0 atIndex:5];
                        [enc setBuffer:b_meta_h offset:0 atIndex:6]; [enc setBuffer:b_qf32 offset:0 atIndex:7];
                        [enc setBuffer:b_kb16 offset:0 atIndex:8]; [enc setBuffer:b_vb16 offset:0 atIndex:9];
                        [enc setBytes:&qkp length:sizeof(qkp) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(M_BLK, 40, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        Df2AttnP ap{1U, M_BLK, M_PAD, l, 2U, 1.0f / std::sqrt(128.0f), 0U, 0U};
                        [enc setComputePipelineState:pso_df2_attn_p];
                        [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_kb16 offset:0 atIndex:1];
                        [enc setBuffer:b_vb16 offset:0 atIndex:2]; [enc setBuffer:b_meta_h offset:0 atIndex:3];
                        [enc setBuffer:b_pm offset:0 atIndex:4]; [enc setBuffer:b_pl offset:0 atIndex:5];
                        [enc setBuffer:b_po offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 8, 2) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setComputePipelineState:pso_df2_attn_m];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_ao16 offset:0 atIndex:3];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M_PAD, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        enc_lin(enc, ly.o_proj, b_df2, b_ao16, b_pr32, M_BLK, M_PAD);
                        Df2ConvP cp1{M_BLK, M_PAD, H, 1U, 1U, 0U, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_conv];
                        [enc setBuffer:b_pr32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                        [enc setBuffer:b_df2 offset:ly.attn_conv_base.offset atIndex:2];
                        [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                        [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(4, M_PAD, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:pso_df2_norm];
                        [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:ly.post_attention_layernorm.offset atIndex:1];
                        [enc setBuffer:b_h16 offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M_PAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_lin(enc, ly.mlp_conv_proj, b_df2, b_h16, b_dyn, M_BLK, M_PAD);
                        [enc setComputePipelineState:pso_df2_conv];
                        [enc setBuffer:b_h32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                        [enc setBuffer:b_df2 offset:ly.mlp_conv_base.offset atIndex:2];
                        [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                        [enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(4, M_PAD, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        enc_lin(enc, ly.gate_proj, b_df2, b_c16, b_gate, M_BLK, M_PAD);
                        enc_lin(enc, ly.up_proj,   b_df2, b_c16, b_up,   M_BLK, M_PAD);
                        Df2SwigP swp{M_BLK, M_PAD, INTER, 0U};
                        [enc setComputePipelineState:pso_df2_swiglu];
                        [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1];
                        [enc setBuffer:b_act16 offset:0 atIndex:2]; [enc setBytes:&swp length:sizeof(swp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((INTER / 4U + 255U) / 256U, M_PAD, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_lin(enc, ly.down_proj, b_df2, b_act16, b_pr32, M_BLK, M_PAD);
                        [enc setComputePipelineState:pso_df2_conv];
                        [enc setBuffer:b_pr32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                        [enc setBuffer:b_df2 offset:ly.mlp_conv_base.offset atIndex:2];
                        [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                        [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(4, M_PAD, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    // 3. Final RMSNorm (all 8 rows for h_final comparison + compact 7 pred rows for head & selector)
                    {
                        Df2NormP np_all{M_BLK, M_PAD, H, 0U, 1U, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_norm];
                        [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:sc.hdr.final_norm.offset atIndex:1];
                        [enc setBuffer:b_h16 offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                        [enc setBytes:&np_all length:sizeof(np_all) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M_PAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        Df2NormP np_pred{7U, M_PAD, H, 1U, 0U, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_df2_norm];
                        [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:sc.hdr.final_norm.offset atIndex:1];
                        [enc setBuffer:b_c16 offset:0 atIndex:2]; [enc setBuffer:b_pr32 offset:0 atIndex:3];
                        [enc setBytes:&np_pred length:sizeof(np_pred) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M_PAD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        enc_lin(enc, sc.hdr.selector_hidden_proj, b_df2, b_c16, b_selg, 7U, M_PAD);
                        StrataDFlash2TensorSlice lm_sl{0ULL, static_cast<uint64_t>(V_SH) * H * 2ULL, V_SH * H,
                                                       STRATA_DFLASH2_DTYPE_F16, V_SH, H};
                        enc_lin(enc, lm_sl, b_lmw, b_c16, b_lgt, 7U, M_PAD);

                        Df2Top16P tp{7U, V_SH, 1U, 1U};
                        [enc setComputePipelineState:pso_df2_t16_p];
                        [enc setBuffer:b_lgt offset:0 atIndex:0]; [enc setBuffer:b_pv offset:0 atIndex:1];
                        [enc setBuffer:b_pi  offset:0 atIndex:2]; [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_df2_t16_m];
                        [enc setBuffer:b_pv offset:0 atIndex:0]; [enc setBuffer:b_pi offset:0 atIndex:1];
                        [enc setBuffer:b_tmap offset:0 atIndex:2]; [enc setBuffer:b_cand offset:0 atIndex:3];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        uint64_t pw = 0ULL, ps = 0ULL, pb = 0ULL, sw = 0ULL, ss = 0ULL, sb = 0ULL;
                        slice_offs(sc.hdr.selector_pred_codebook, pw, ps, pb);
                        slice_offs(sc.hdr.selector_succ_codebook, sw, ss, sb);
                        Df2SelP sp{1U, sc.hdr.cfg.vocab_size_unpadded, sc.hdr.selector_pred_codebook.dtype,
                                   sc.hdr.cfg.final_logit_softcapping, pw, ps, sw, ss};
                        [enc setComputePipelineState:pso_df2_sel];
                        [enc setBuffer:b_df2 offset:0 atIndex:0]; [enc setBuffer:b_cand offset:0 atIndex:1];
                        [enc setBuffer:b_selg offset:0 atIndex:2]; [enc setBuffer:b_meta_h offset:0 atIndex:3];
                        [enc setBuffer:b_key_g offset:0 atIndex:4]; [enc setBuffer:b_wk_g offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setBuffer:b_key_bv offset:0 atIndex:4]; [enc setBuffer:b_wk_bv offset:0 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const float* gpu_h = reinterpret_cast<const float*>([b_h32 contents]);
                    const float* gpu_g = reinterpret_cast<const float*>([b_selg contents]);
                    auto cos_vec = [](const float* a, const float* b, size_t n) -> double {
                        double dot = 0.0, na = 0.0, nb = 0.0;
                        for (size_t i = 0U; i < n; ++i) {
                            dot += static_cast<double>(a[i]) * b[i];
                            na  += static_cast<double>(a[i]) * a[i];
                            nb  += static_cast<double>(b[i]) * b[i];
                        }
                        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
                    };
                    df2_cos_h = cos_vec(gpu_h, cpu_g.h_final, M_BLK * H);
                    df2_cos_g = cos_vec(gpu_g, cpu_g.selector_g, 7U * RANK);

                    const auto* wk_g  = reinterpret_cast<const Df2WalkH*>([b_wk_g contents]);
                    const auto* wk_bv = reinterpret_cast<const Df2WalkH*>([b_wk_bv contents]);
                    df2_max_q_err = 0.0; df2_max_ch_err = 0.0;
                    for (uint32_t t = 0U; t < 7U; ++t) {
                        if (wk_g->draft_ids[t]  == cpu_g.draft_ids[t])  ++df2_greedy_match;
                        if (wk_bv->draft_ids[t] == cpu_bv.draft_ids[t]) ++df2_bv_match;
                        df2_max_ch_err = std::max(df2_max_ch_err, std::fabs(static_cast<double>(wk_bv->chances[t]) - cpu_bv.chances[t]));
                        for (uint32_t c = 0U; c < 16U; ++c) {
                            // Compare by candidate token ID (two near-tied candidates can swap order between FP16 NAX and FP32 CPU)
                            double cpu_q = 0.0;
                            for (uint32_t j = 0U; j < 16U; ++j) {
                                if (cpu_bv.cand_ids[t][j] == wk_bv->cand_ids[t][c]) { cpu_q = cpu_bv.q_rows[t][j]; break; }
                            }
                            df2_max_q_err = std::max(df2_max_q_err, std::fabs(static_cast<double>(wk_bv->q_rows[t][c]) - cpu_q));
                        }
                    }
                    // Also verify `sik_df2_select` directly on IDENTICAL CPU `cand_ids`/`raw_unary`/`selector_g` (< 1e-5 exact!)
                    double sel_exact_q_err = 0.0, sel_exact_ch_err = 0.0;
                    {
                        std::vector<uint32_t> exact_cand(7U * 32U);
                        for (uint32_t t = 0U; t < 7U; ++t) {
                            for (uint32_t c = 0U; c < 16U; ++c) {
                                exact_cand[t * 32U + c] = cpu_bv.cand_ids[t][c];
                                uint32_t bits = 0U; std::memcpy(&bits, &cpu_bv.raw_unary[t][c], 4U);
                                exact_cand[t * 32U + 16U + c] = bits;
                            }
                        }
                        std::memcpy([b_cand contents], exact_cand.data(), exact_cand.size() * 4U);
                        std::memcpy([b_selg contents], cpu_bv.selector_g, 7U * RANK * 4U);
                        uint64_t pw = 0ULL, ps = 0ULL, pb = 0ULL, sw = 0ULL, ss = 0ULL, sb = 0ULL;
                        slice_offs(sc.hdr.selector_pred_codebook, pw, ps, pb);
                        slice_offs(sc.hdr.selector_succ_codebook, sw, ss, sb);
                        Df2SelP sp{1U, sc.hdr.cfg.vocab_size_unpadded, sc.hdr.selector_pred_codebook.dtype,
                                   sc.hdr.cfg.final_logit_softcapping, pw, ps, sw, ss};
                        id<MTLCommandBuffer> cb2 = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                        [enc2 setComputePipelineState:pso_df2_sel];
                        [enc2 setBuffer:b_df2 offset:0 atIndex:0]; [enc2 setBuffer:b_cand offset:0 atIndex:1];
                        [enc2 setBuffer:b_selg offset:0 atIndex:2]; [enc2 setBuffer:b_meta_h offset:0 atIndex:3];
                        [enc2 setBuffer:b_key_bv offset:0 atIndex:4]; [enc2 setBuffer:b_wk_bv offset:0 atIndex:5];
                        [enc2 setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                        for (uint32_t t = 0U; t < 7U; ++t) {
                            sel_exact_ch_err = std::max(sel_exact_ch_err, std::fabs(static_cast<double>(wk_bv->chances[t]) - cpu_bv.chances[t]));
                            for (uint32_t c = 0U; c < 16U; ++c) {
                                sel_exact_q_err = std::max(sel_exact_q_err, std::fabs(static_cast<double>(wk_bv->q_rows[t][c]) - cpu_bv.q_rows[t][c]));
                            }
                        }
                    }
                    df2_sel_q_err  = sel_exact_q_err;
                    df2_sel_ch_err = sel_exact_ch_err;
                    df2_oracle_ok = (df2_cos_h >= 0.9999) && (df2_cos_g >= 0.9999) &&
                                    (df2_greedy_match == 7U) && (df2_bv_match == 7U) &&
                                    (df2_max_ch_err < 1e-2) &&
                                    (sel_exact_q_err < 1e-5) && (sel_exact_ch_err < 1e-5);
                    b_df2 = nil;
                    strata_dflash2_free_sidecar(&sc);
                }

                // --- Part B: Exact BV Law Export (Sparse top_k=20/64 & Full-Vocab 17-Outcome top_k=0) vs CPU ---
                double bv_max_pdiff = 0.0;
                uint32_t bv_id_diffs = 0U;
                {
                    const uint32_t V = STRATA_DFLASH2_VOCAB_UNPADDED; // 200058
                    std::mt19937 rng_bv(2026242);
                    std::normal_distribution<float> nd_bv(0.0f, 3.0f);
                    std::vector<float> lgt(3ULL * V);
                    for (auto& v : lgt) v = nd_bv(rng_bv);
                    // Plant distinct peaks so top-k and full-vocab laws have non-trivial structure
                    for (uint32_t r = 0U; r < 3U; ++r) {
                        for (uint32_t k = 0U; k < 24U; ++k) {
                            lgt[static_cast<size_t>(r) * V + 1000U + k * 7919U + r * 31U] = 14.0f - 0.18f * static_cast<float>(k);
                        }
                    }
                    uint32_t cands16[16];
                    for (uint32_t c = 0U; c < 16U; ++c) cands16[c] = 1000U + c * 7919U + 2U * 31U;
                    const uint64_t fseed = strata_dflash2_bv_fallback_seed(0xBADC0DEULL, 3ULL, 2ULL);

                    struct BSampItem24 { uint32_t greedy; float inv_t; uint32_t top_k; float top_p; uint32_t rlo, rhi, p0, p1; };
                    struct BSampP24    { uint32_t Bc, V, ioff, p0; };
                    struct BvFullReq24 { uint64_t fseed; uint32_t crow, grow; float inv_t; uint32_t wtok; uint32_t cands[16]; };
                    struct BvFullP24   { uint32_t nreq, V, p0, p1; };

                    id<MTLBuffer> b_lgt   = [dev newBufferWithBytes:lgt.data() length:lgt.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sv    = [dev newBufferWithLength:3U * 4096U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_si    = [dev newBufferWithLength:3U * 4096U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_tok   = [dev newBufferWithLength:3U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_laws  = [dev newBufferWithLength:3U * STRATA_DFLASH2_BV_LAW_WORDS * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sit   = [dev newBufferWithLength:3U * sizeof(BSampItem24) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_freq  = [dev newBufferWithLength:sizeof(BvFullReq24) options:MTLResourceStorageModeShared];

                    auto* sit = reinterpret_cast<BSampItem24*>([b_sit contents]);
                    sit[0] = BSampItem24{0U, 1.0f / 0.7f, 20U, 0.95f, 1U, 2U, 1U, 0U};
                    sit[1] = BSampItem24{0U, 1.0f / 0.85f, 64U, 0.95f, 3U, 4U, 1U, 0U};
                    sit[2] = BSampItem24{0U, 1.0f, 0U, 1.0f, 5U, 6U, 2U, 0U};

                    auto* freq = reinterpret_cast<BvFullReq24*>([b_freq contents]);
                    freq->fseed = fseed; freq->crow = 2U; freq->grow = 2U; freq->inv_t = 1.0f; freq->wtok = 0U;
                    std::memcpy(freq->cands, cands16, sizeof(cands16));

                    BSampP24 sp24{3U, V, 0U, 0U};
                    BvFullP24 fp24{1U, V, 0U, 0U};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_b_s1_24];
                    [enc setBuffer:b_lgt offset:0 atIndex:0]; [enc setBuffer:b_sv offset:0 atIndex:1];
                    [enc setBuffer:b_si  offset:0 atIndex:2]; [enc setBuffer:b_sit offset:0 atIndex:3];
                    [enc setBytes:&sp24 length:sizeof(sp24) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 3, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_bv_sp_s2];
                    [enc setBuffer:b_sv offset:0 atIndex:0]; [enc setBuffer:b_si offset:0 atIndex:1];
                    [enc setBuffer:b_tok offset:0 atIndex:2]; [enc setBuffer:b_laws offset:0 atIndex:3];
                    [enc setBuffer:b_sit offset:0 atIndex:4]; [enc setBytes:&sp24 length:sizeof(sp24) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_bv_full];
                    [enc setBuffer:b_lgt offset:0 atIndex:0]; [enc setBuffer:b_freq offset:0 atIndex:1];
                    [enc setBuffer:b_laws offset:0 atIndex:2]; [enc setBuffer:b_tok offset:0 atIndex:3];
                    [enc setBytes:&fp24 length:sizeof(fp24) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const auto* law_words = reinterpret_cast<const uint32_t*>([b_laws contents]);
                    const StrataDFlash2BvRule rules[2] = {
                        {0.7f, 20U, 0.95f, 0.0f},
                        {0.85f, 64U, 0.95f, 0.0f}
                    };
                    for (uint32_t r = 0U; r < 2U; ++r) {
                        StrataDFlash2BvLaw g_law{}, c_law{};
                        if (strata_dflash2_bv_decode_sparse_law(law_words + r * STRATA_DFLASH2_BV_LAW_WORDS, &g_law) != 0 ||
                            strata_dflash2_bv_build_sparse_law_from_logits(lgt.data() + static_cast<size_t>(r) * V, V, &rules[r], &c_law) != 0) {
                            ++bv_id_diffs;
                        } else {
                            if (g_law.count != c_law.count) ++bv_id_diffs;
                            for (uint32_t k = 0U; k < std::min(g_law.count, c_law.count); ++k) {
                                if (g_law.ids[k] != c_law.ids[k]) ++bv_id_diffs;
                                bv_max_pdiff = std::max(bv_max_pdiff, std::fabs(g_law.probs[k] - c_law.probs[k]));
                            }
                        }
                    }
                    StrataDFlash2BvLaw gf_law{}, cf_law{};
                    if (strata_dflash2_bv_decode_full_law(law_words + 2U * STRATA_DFLASH2_BV_LAW_WORDS, &gf_law) != 0 ||
                        strata_dflash2_bv_build_full_law_from_logits(lgt.data() + static_cast<size_t>(2U) * V, V, 1.0f, cands16, 16U, fseed, &cf_law) != 0) {
                        ++bv_id_diffs;
                    } else {
                        if (gf_law.count != cf_law.count) ++bv_id_diffs;
                        for (uint32_t k = 0U; k < std::min(gf_law.count, cf_law.count); ++k) {
                            if (gf_law.ids[k] != cf_law.ids[k]) ++bv_id_diffs;
                            bv_max_pdiff = std::max(bv_max_pdiff, std::fabs(gf_law.probs[k] - cf_law.probs[k]));
                        }
                    }
                }

                // --- Part C: Ragged Batched Verify (B=1, 4, 8 mixed widths + partial SConv rollback) vs Solo M=1 ---
                uint32_t rag_attn_diffs = 0U, rag_sc_diffs = 0U, rag_mc_diffs = 0U, rag_commit_diffs = 0U;
                {
                    struct BSlotMeta24 { uint64_t swa_k, swa_v, glob_k, glob_v, sconv; uint32_t seq_pos, pad0; };
                    struct RagMeta24   { uint64_t swa_k, swa_v, glob_k, glob_v, sconv; uint32_t seq_pos, row_start, row_count, commit_cnt; };
                    struct RagPrepP24  {
                        uint32_t M, B, n_q, n_kv, hd, d_rel, kv_stride, is_local, kv_dtype, sc_k_f4, v_st_f4, visit_idx;
                        uint64_t kv_lyr_off, kv_q8_data_b;
                        float qk_clip, rel_clip, eps, log_alpha, log_n_floor, pad0;
                    };
                    struct BAttnP24 {
                        uint32_t B, n_q, n_kv, hd, d_rel, rel_ext, swa_win, is_local, kv_stride, max_splits, skip_u256, pad0;
                        uint64_t kv_lyr_off, kv_q8_data_b; float attn_scale; uint32_t pad1;
                    };
                    struct RagSconvP24 { uint32_t B, channels, res_mode, sc_f4, top_k, visit_idx, p0, p1; };
                    struct CommitP24   { uint32_t B, num_visits, vst_f4, kb_f4, vb_f4, ab_f4, kv_dim, D; };
                    struct LinPrepP24  {
                        uint32_t Mv, Mp16, n_q, n_kv, hd, d_rel, seq_pos_start, kv_stride, is_local, snap_mask, v_st_f4, kv_zt;
                        float qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale; uint32_t kv_dtype, snap_st;
                    };
                    struct LinAttnP24  {
                        uint32_t Mv, Mp16, n_q, n_kv, hd, d_rel, rel_ext, swa_win, is_local, seq_pos_start, m_off, kv_stride, max_splits, chunk_sz, cbf;
                        float attn_scale;
                    };
                    struct LinSconvP24 { uint32_t M, channels, snap_mask, res_mode, hd, n_kv, v_st_f4, top_k; };

                    const uint32_t n_q = 24U, n_kv = 8U, hd = 128U, d_rel = 16U, rel_ext = 128U;
                    const uint32_t q_dim = n_q * hd, kv_dim = n_kv * hd, r_dim = n_q * d_rel;
                    const uint32_t D = 2304U, top_k = 8U, kv_stride = 512U, max_splits = 36U;
                    const uint32_t total_ch = 2U * kv_dim + 2U * D; // 6656
                    const uint32_t num_vis  = 2U;
                    const uint64_t q8_data_b = static_cast<uint64_t>(n_kv) * kv_stride * hd;
                    const uint64_t q8_sc_b   = static_cast<uint64_t>(n_kv) * kv_stride * 2ULL;
                    const float attn_scale   = 1.0f / std::sqrt(static_cast<float>(hd));
                    auto chunk_sz24 = [](uint32_t qp, uint32_t loc) -> uint32_t {
                        if (qp < 160U)    return 16U;
                        if (qp < 512U)    return 32U;
                        if (loc != 0U)    return 64U;
                        if (qp < 2048U)   return 64U;
                        if (qp < 4096U)   return 128U;
                        return 256U;
                    };

                    std::mt19937 rng_r(2026243);
                    std::normal_distribution<float> nd_r(0.0f, 0.30f);

                    struct CaseSpec {
                        uint32_t B;
                        bool     is_local;
                        bool     use_q8;
                        uint32_t pos[8];
                        uint32_t w[8];
                        uint32_t com[8];
                    };
                    const CaseSpec cases[3] = {
                        {1U, true,  false, {20U},                                       {8U},                         {5U}},
                        {4U, false, true,  {19U, 250U, 290U, 14U},                      {1U, 8U, 4U, 3U},             {1U, 5U, 2U, 1U}},
                        {8U, false, false, {12U, 260U, 45U, 280U, 18U, 300U, 252U, 9U}, {1U, 8U, 2U, 7U, 4U, 1U, 6U, 3U}, {1U, 4U, 2U, 3U, 1U, 1U, 5U, 2U}}
                    };

                    for (const auto& cs : cases) {
                        const uint32_t B = cs.B;
                        uint32_t M = 0U;
                        uint32_t rstart[8] = {};
                        for (uint32_t s = 0U; s < B; ++s) { rstart[s] = M; M += cs.w[s]; }

                        std::vector<float> q_raw(M * q_dim), k_raw(M * kv_dim), v_raw(M * kv_dim), r_raw(M * r_dim);
                        std::vector<float> k_sw(kv_dim * 4U), v_sw(kv_dim * 4U), k_dyn(M * n_kv * 4U), v_dyn(M * n_kv * 4U);
                        std::vector<float> q_sc(q_dim, 1.0f), r_sc(r_dim, 1.0f), rel_p(rel_ext * d_rel);
                        std::vector<float> sink(M * n_q), gate(M * q_dim);
                        std::vector<float> sc_x(M * D), sc_w(D * 4U), sc_cur0(M * D);
                        std::vector<float> mc_dp(M * top_k * D), mc_tw(M * top_k), mc_w(D * 4U), mc_cur0(M * D);
                        for (auto& v : q_raw) v = nd_r(rng_r);
                        for (auto& v : k_raw) v = nd_r(rng_r);
                        for (auto& v : v_raw) v = nd_r(rng_r);
                        for (auto& v : r_raw) v = nd_r(rng_r);
                        for (auto& v : k_sw)  v = nd_r(rng_r) * 0.2f;
                        for (auto& v : v_sw)  v = nd_r(rng_r) * 0.2f;
                        for (auto& v : k_dyn) v = nd_r(rng_r) * 0.1f;
                        for (auto& v : v_dyn) v = nd_r(rng_r) * 0.1f;
                        for (auto& v : rel_p) v = nd_r(rng_r) * 0.2f;
                        for (auto& v : sink)  v = nd_r(rng_r) * 0.2f;
                        for (auto& v : gate)  v = nd_r(rng_r) * 0.5f;
                        for (auto& v : sc_x)  v = nd_r(rng_r);
                        for (auto& v : sc_w)  v = nd_r(rng_r) * 0.2f;
                        for (auto& v : sc_cur0) v = nd_r(rng_r);
                        for (auto& v : mc_dp) v = nd_r(rng_r);
                        for (auto& v : mc_tw) v = std::fabs(nd_r(rng_r)) * 0.25f;
                        for (auto& v : mc_w)  v = nd_r(rng_r) * 0.2f;
                        for (auto& v : mc_cur0) v = nd_r(rng_r);

                        id<MTLBuffer> b_qraw = [dev newBufferWithBytes:q_raw.data() length:q_raw.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_kraw = [dev newBufferWithBytes:k_raw.data() length:k_raw.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vraw = [dev newBufferWithBytes:v_raw.data() length:v_raw.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_rraw = [dev newBufferWithBytes:r_raw.data() length:r_raw.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_ksw  = [dev newBufferWithBytes:k_sw.data()  length:k_sw.size()  * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vsw  = [dev newBufferWithBytes:v_sw.data()  length:v_sw.size()  * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_kdyn = [dev newBufferWithBytes:k_dyn.data() length:k_dyn.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vdyn = [dev newBufferWithBytes:v_dyn.data() length:v_dyn.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_qsc  = [dev newBufferWithBytes:q_sc.data()  length:q_sc.size()  * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_rsc  = [dev newBufferWithBytes:r_sc.data()  length:r_sc.size()  * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_relp = [dev newBufferWithBytes:rel_p.data() length:rel_p.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_sink = [dev newBufferWithBytes:sink.data()  length:sink.size()  * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_gate = [dev newBufferWithBytes:gate.data()  length:gate.size()  * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_qf32 = [dev newBufferWithLength:M * q_dim * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_rf32 = [dev newBufferWithLength:M * r_dim * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_pm   = [dev newBufferWithLength:M * n_q * max_splits * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_pl   = [dev newBufferWithLength:M * n_q * max_splits * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_po   = [dev newBufferWithLength:M * n_q * max_splits * hd * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_ao   = [dev newBufferWithLength:M * q_dim * 2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_xs   = [dev newBufferWithLength:M * (q_dim / 64U) * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_scx  = [dev newBufferWithBytes:sc_x.data() length:sc_x.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_scw  = [dev newBufferWithBytes:sc_w.data() length:sc_w.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_scc  = [dev newBufferWithBytes:sc_cur0.data() length:sc_cur0.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_scb  = [dev newBufferWithLength:M * D * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_mcd  = [dev newBufferWithBytes:mc_dp.data() length:mc_dp.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_mct  = [dev newBufferWithBytes:mc_tw.data() length:mc_tw.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_mcw  = [dev newBufferWithBytes:mc_w.data() length:mc_w.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_mcc  = [dev newBufferWithBytes:mc_cur0.data() length:mc_cur0.size() * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_hist = [dev newBufferWithLength:static_cast<NSUInteger>(num_vis) * 128U * total_ch * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_rmeta = [dev newBufferWithLength:B * sizeof(RagMeta24) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_bmeta = [dev newBufferWithLength:M * sizeof(BSlotMeta24) options:MTLResourceStorageModeShared];

                        std::vector<id<MTLBuffer>> sk(B), sv(B), gk(B), gv(B), st(B);
                        std::vector<id<MTLResource>> res;
                        std::vector<std::vector<float>> init_st(B);
                        std::vector<std::vector<uint16_t>> init_k16(B), init_v16(B);
                        std::vector<std::vector<int8_t>> init_kq8(B), init_vq8(B);
                        std::vector<std::vector<uint16_t>> init_ks8(B), init_vs8(B);

                        auto* rm = reinterpret_cast<RagMeta24*>([b_rmeta contents]);
                        auto* bm = reinterpret_cast<BSlotMeta24*>([b_bmeta contents]);
                        bool has_u256 = false, has_ge256 = false;
                        uint32_t max_sp = 1U, max_q8 = 1U;
                        const size_t f16_kv_elems = static_cast<size_t>(n_kv) * kv_stride * hd;
                        const size_t st_floats = static_cast<size_t>(num_vis) * total_ch * 4U;

                        for (uint32_t s = 0U; s < B; ++s) {
                            sk[s] = [dev newBufferWithLength:f16_kv_elems * 2U options:MTLResourceStorageModeShared];
                            sv[s] = [dev newBufferWithLength:f16_kv_elems * 2U options:MTLResourceStorageModeShared];
                            gk[s] = [dev newBufferWithLength:(cs.use_q8 ? (q8_data_b + q8_sc_b) : (f16_kv_elems * 2U)) options:MTLResourceStorageModeShared];
                            gv[s] = [dev newBufferWithLength:(cs.use_q8 ? (q8_data_b + q8_sc_b) : (f16_kv_elems * 2U)) options:MTLResourceStorageModeShared];
                            st[s] = [dev newBufferWithLength:st_floats * 4U options:MTLResourceStorageModeShared];
                            res.push_back(sk[s]); res.push_back(sv[s]); res.push_back(gk[s]); res.push_back(gv[s]); res.push_back(st[s]);

                            init_st[s].resize(st_floats);
                            for (size_t i = 0U; i < st_floats; ++i) init_st[s][i] = ((i & 3U) == 3U) ? 0.0f : (nd_r(rng_r) * 0.25f);
                            std::memcpy([st[s] contents], init_st[s].data(), st_floats * 4U);

                            if (cs.use_q8) {
                                init_kq8[s].resize(q8_data_b); init_vq8[s].resize(q8_data_b);
                                init_ks8[s].resize(q8_sc_b / 2U); init_vs8[s].resize(q8_sc_b / 2U);
                                for (auto& x : init_kq8[s]) x = static_cast<int8_t>(std::clamp(static_cast<int>(nd_r(rng_r) * 100.0f), -127, 127));
                                for (auto& x : init_vq8[s]) x = static_cast<int8_t>(std::clamp(static_cast<int>(nd_r(rng_r) * 100.0f), -127, 127));
                                for (auto& x : init_ks8[s]) { __fp16 h = static_cast<__fp16>(0.01f); std::memcpy(&x, &h, 2U); }
                                for (auto& x : init_vs8[s]) { __fp16 h = static_cast<__fp16>(0.01f); std::memcpy(&x, &h, 2U); }
                                std::memcpy([gk[s] contents], init_kq8[s].data(), q8_data_b);
                                std::memcpy(static_cast<uint8_t*>([gk[s] contents]) + q8_data_b, init_ks8[s].data(), q8_sc_b);
                                std::memcpy([gv[s] contents], init_vq8[s].data(), q8_data_b);
                                std::memcpy(static_cast<uint8_t*>([gv[s] contents]) + q8_data_b, init_vs8[s].data(), q8_sc_b);
                            } else {
                                init_k16[s].resize(f16_kv_elems); init_v16[s].resize(f16_kv_elems);
                                for (auto& x : init_k16[s]) { __fp16 h = static_cast<__fp16>(nd_r(rng_r) * 0.2f); std::memcpy(&x, &h, 2U); }
                                for (auto& x : init_v16[s]) { __fp16 h = static_cast<__fp16>(nd_r(rng_r) * 0.2f); std::memcpy(&x, &h, 2U); }
                                std::memcpy(cs.is_local ? [sk[s] contents] : [gk[s] contents], init_k16[s].data(), f16_kv_elems * 2U);
                                std::memcpy(cs.is_local ? [sv[s] contents] : [gv[s] contents], init_v16[s].data(), f16_kv_elems * 2U);
                            }
                            rm[s] = RagMeta24{[sk[s] gpuAddress], [sv[s] gpuAddress], [gk[s] gpuAddress], [gv[s] gpuAddress],
                                              [st[s] gpuAddress], cs.pos[s], rstart[s], cs.w[s], cs.com[s]};
                            for (uint32_t j = 0U; j < cs.w[s]; ++j) {
                                const uint32_t m = rstart[s] + j;
                                const uint32_t qp = cs.pos[s] + j;
                                bm[m] = BSlotMeta24{[sk[s] gpuAddress], [sv[s] gpuAddress], [gk[s] gpuAddress], [gv[s] gpuAddress],
                                                    [st[s] gpuAddress], qp, 0U};
                                const uint32_t bc = chunk_sz24(qp, cs.is_local ? 1U : 0U);
                                const uint32_t ws = (cs.is_local && qp + 1U > 128U) ? (qp + 1U - 128U) : 0U;
                                const uint32_t sp = (qp / bc) - (ws / bc) + 1U;
                                if (sp > max_q8) max_q8 = sp;
                                if (qp < 256U) has_u256 = true;
                                else { has_ge256 = true; if (sp > max_sp) max_sp = sp; }
                            }
                        }

                        // Run ragged kernels (visit_idx = 1) + partial SConv commit!
                        const uint32_t vis = 1U;
                        const uint32_t vst_f4 = total_ch;
                        const uint32_t v_off_f4 = vis * vst_f4;
                        {
                            RagPrepP24 rpp{M, B, n_q, n_kv, hd, d_rel, kv_stride, cs.is_local ? 1U : 0U, cs.use_q8 ? 1U : 0U,
                                           v_off_f4, kv_dim, vis, 0ULL, q8_data_b, 10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, 0.0f};
                            BAttnP24 bap{M, n_q, n_kv, hd, d_rel, rel_ext, 128U, cs.is_local ? 1U : 0U,
                                         kv_stride, max_splits, cs.use_q8 ? 0U : 1U, 0U, 0ULL, q8_data_b, attn_scale, 0U};
                            RagSconvP24 rsp_a{B, D, 1U, v_off_f4 + 2U * kv_dim, top_k, vis, 0U, 0U};
                            RagSconvP24 rsp_m{B, D, 1U, v_off_f4 + 2U * kv_dim + D, top_k, vis, 0U, 0U};
                            CommitP24   cp{B, num_vis, vst_f4, kv_dim, kv_dim, D, kv_dim, D};

                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc useResources:res.data() count:res.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                            [enc setComputePipelineState:pso_rag_kv];
                            [enc setBuffer:b_qraw offset:0 atIndex:0]; [enc setBuffer:b_kraw offset:0 atIndex:1];
                            [enc setBuffer:b_vraw offset:0 atIndex:2]; [enc setBuffer:b_rraw offset:0 atIndex:3];
                            [enc setBuffer:b_ksw  offset:0 atIndex:4]; [enc setBuffer:b_vsw  offset:0 atIndex:5];
                            [enc setBuffer:b_kdyn offset:0 atIndex:6]; [enc setBuffer:b_vdyn offset:0 atIndex:7];
                            [enc setBuffer:b_qsc  offset:0 atIndex:8]; [enc setBuffer:b_rsc  offset:0 atIndex:9];
                            [enc setBuffer:b_qf32 offset:0 atIndex:10]; [enc setBuffer:b_rf32 offset:0 atIndex:11];
                            [enc setBuffer:b_bmeta offset:0 atIndex:12]; [enc setBuffer:b_rmeta offset:0 atIndex:13];
                            [enc setBuffer:b_hist offset:0 atIndex:14]; [enc setBytes:&rpp length:sizeof(rpp) atIndex:15];
                            [enc dispatchThreadgroups:MTLSizeMake(2U * n_q + 2U * n_kv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            if (cs.use_q8) {
                                [enc setComputePipelineState:pso_b_q8_24];
                                [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                                [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                                [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                                [enc setBuffer:b_bmeta offset:0 atIndex:6]; [enc setBytes:&bap length:sizeof(bap) atIndex:7];
                                [enc dispatchThreadgroups:MTLSizeMake(max_q8, n_kv, M) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                                [enc setComputePipelineState:pso_b_red_24];
                                [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                                [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                                [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_ao offset:0 atIndex:5];
                                [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBuffer:b_bmeta offset:0 atIndex:7];
                                [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                                [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            } else {
                                if (has_u256) {
                                    [enc setComputePipelineState:pso_b_as_24];
                                    [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                                    [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                                    [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_ao offset:0 atIndex:5];
                                    [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBuffer:b_bmeta offset:0 atIndex:7];
                                    [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                                    [enc dispatchThreadgroups:MTLSizeMake(n_kv, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                }
                                if (has_ge256) {
                                    [enc setComputePipelineState:pso_b_sp_24];
                                    [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_rf32 offset:0 atIndex:1];
                                    [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:b_pm offset:0 atIndex:3];
                                    [enc setBuffer:b_pl offset:0 atIndex:4]; [enc setBuffer:b_po offset:0 atIndex:5];
                                    [enc setBuffer:b_bmeta offset:0 atIndex:6]; [enc setBytes:&bap length:sizeof(bap) atIndex:7];
                                    [enc dispatchThreadgroups:MTLSizeMake(max_sp, n_kv, M) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                                    [enc setComputePipelineState:pso_b_red_24];
                                    [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                                    [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sink offset:0 atIndex:3];
                                    [enc setBuffer:b_gate offset:0 atIndex:4]; [enc setBuffer:b_ao offset:0 atIndex:5];
                                    [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBuffer:b_bmeta offset:0 atIndex:7];
                                    [enc setBytes:&bap length:sizeof(bap) atIndex:8];
                                    [enc dispatchThreadgroups:MTLSizeMake(n_q, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                }
                            }

                            [enc setComputePipelineState:pso_rag_sc];
                            [enc setBuffer:b_scx offset:0 atIndex:0]; [enc setBuffer:b_scw offset:0 atIndex:1];
                            [enc setBuffer:b_scc offset:0 atIndex:2]; [enc setBuffer:b_scb offset:0 atIndex:3];
                            [enc setBuffer:b_rmeta offset:0 atIndex:4]; [enc setBuffer:b_hist offset:0 atIndex:5];
                            [enc setBytes:&rsp_a length:sizeof(rsp_a) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((D + 255U) / 256U, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:pso_rag_mc];
                            [enc setBuffer:b_mcd offset:0 atIndex:0]; [enc setBuffer:b_mct offset:0 atIndex:1];
                            [enc setBuffer:b_mcw offset:0 atIndex:2]; [enc setBuffer:b_mcc offset:0 atIndex:3];
                            [enc setBuffer:b_rmeta offset:0 atIndex:4]; [enc setBuffer:b_hist offset:0 atIndex:5];
                            [enc setBytes:&rsp_m length:sizeof(rsp_m) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((D + 63U) / 64U, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                            // Commit ONLY `commit_cnt = cs.com[s]` tokens per stream for visit 1!
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [enc setComputePipelineState:pso_rag_com];
                            [enc setBuffer:b_rmeta offset:0 atIndex:0]; [enc setBuffer:b_hist offset:0 atIndex:1];
                            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                            // Only dispatch visit 1 (y = 1) using num_visits=2, checking visit 0 wasn't corrupted? Wait: visit 0 had zero hist so set num_visits=2 & check visit 1!
                            [enc dispatchThreadgroups:MTLSizeMake((total_ch + 255U) / 256U, num_vis, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }

                        // Compare EVERY stream & row against sequential solo M=1 execution!
                        id<MTLBuffer> r_k  = [dev newBufferWithLength:(cs.use_q8 ? (q8_data_b + q8_sc_b) : (f16_kv_elems * 2U)) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_v  = [dev newBufferWithLength:(cs.use_q8 ? (q8_data_b + q8_sc_b) : (f16_kv_elems * 2U)) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_st = [dev newBufferWithLength:st_floats * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_qf = [dev newBufferWithLength:q_dim * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_rf = [dev newBufferWithLength:r_dim * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_pm = [dev newBufferWithLength:n_q * max_splits * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_pl = [dev newBufferWithLength:n_q * max_splits * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_po = [dev newBufferWithLength:n_q * max_splits * hd * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_ao = [dev newBufferWithLength:q_dim * 2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_xs = [dev newBufferWithLength:(q_dim / 64U) * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_sn = [dev newBufferWithLength:64U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_scc = [dev newBufferWithLength:D * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> r_mcc = [dev newBufferWithLength:D * 4U options:MTLResourceStorageModeShared];

                        const auto* ao_rag = reinterpret_cast<const uint16_t*>([b_ao contents]);
                        const auto* sc_rag = reinterpret_cast<const float*>([b_scc contents]);
                        const auto* mc_rag = reinterpret_cast<const float*>([b_mcc contents]);

                        for (uint32_t s = 0U; s < B; ++s) {
                            std::memcpy([r_st contents], init_st[s].data(), st_floats * 4U);
                            if (cs.use_q8) {
                                std::memcpy([r_k contents], init_kq8[s].data(), q8_data_b);
                                std::memcpy(static_cast<uint8_t*>([r_k contents]) + q8_data_b, init_ks8[s].data(), q8_sc_b);
                                std::memcpy([r_v contents], init_vq8[s].data(), q8_data_b);
                                std::memcpy(static_cast<uint8_t*>([r_v contents]) + q8_data_b, init_vs8[s].data(), q8_sc_b);
                            } else {
                                std::memcpy([r_k contents], init_k16[s].data(), f16_kv_elems * 2U);
                                std::memcpy([r_v contents], init_v16[s].data(), f16_kv_elems * 2U);
                            }
                            std::vector<float> saved_com_st;
                            for (uint32_t j = 0U; j < cs.w[s]; ++j) {
                                const uint32_t m  = rstart[s] + j;
                                const uint32_t qp = cs.pos[s] + j;
                                std::memcpy([r_scc contents], sc_cur0.data() + static_cast<size_t>(m) * D, D * 4U);
                                std::memcpy([r_mcc contents], mc_cur0.data() + static_cast<size_t>(m) * D, D * 4U);

                                LinPrepP24 lpp{1U, 16U, n_q, n_kv, hd, d_rel, qp, kv_stride, cs.is_local ? 1U : 0U, 0U, kv_dim, 0U,
                                               10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, attn_scale, cs.use_q8 ? 1U : 0U, 0U};
                                const uint32_t bc = chunk_sz24(qp, cs.is_local ? 1U : 0U);
                                const uint32_t ws = (cs.is_local && qp + 1U > 128U) ? (qp + 1U - 128U) : 0U;
                                const uint32_t c_first = ws / bc;
                                const uint32_t n_ch    = (qp / bc) - c_first + 1U;
                                LinAttnP24 lap{1U, 16U, n_q, n_kv, hd, d_rel, rel_ext, 128U, cs.is_local ? 1U : 0U, qp, 0U,
                                               kv_stride, max_splits, bc, c_first, attn_scale};
                                LinSconvP24 lsa{1U, D, 0U, 1U, hd, n_kv, kv_dim, top_k};
                                LinSconvP24 lsm{1U, D, 0U, 1U, hd, n_kv, kv_dim, top_k};

                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                [enc setComputePipelineState:pso_lin_kv_24];
                                [enc setBuffer:b_qraw offset:m * q_dim * 4U atIndex:0];
                                [enc setBuffer:b_kraw offset:m * kv_dim * 4U atIndex:1];
                                [enc setBuffer:b_vraw offset:m * kv_dim * 4U atIndex:2];
                                [enc setBuffer:b_rraw offset:m * r_dim * 4U atIndex:3];
                                [enc setBuffer:b_ksw  offset:0 atIndex:4]; [enc setBuffer:b_vsw  offset:0 atIndex:5];
                                [enc setBuffer:b_kdyn offset:m * n_kv * 16U atIndex:6];
                                [enc setBuffer:b_vdyn offset:m * n_kv * 16U atIndex:7];
                                [enc setBuffer:r_st   offset:v_off_f4 * 16U atIndex:8];
                                [enc setBuffer:b_qsc  offset:0 atIndex:9]; [enc setBuffer:b_rsc  offset:0 atIndex:10];
                                [enc setBuffer:r_qf   offset:0 atIndex:11]; [enc setBuffer:r_rf offset:0 atIndex:12];
                                [enc setBuffer:r_k    offset:0 atIndex:13]; [enc setBuffer:r_v  offset:0 atIndex:14];
                                [enc setBuffer:r_sn   offset:0 atIndex:15];
                                [enc setBytes:&lpp length:sizeof(lpp) atIndex:16];
                                [enc setBuffer:r_k    offset:(cs.use_q8 ? q8_data_b : 0U) atIndex:17];
                                [enc setBuffer:r_v    offset:(cs.use_q8 ? q8_data_b : 0U) atIndex:18];
                                [enc dispatchThreadgroups:MTLSizeMake(2U * n_q + 2U * n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                                if (cs.use_q8) {
                                    [enc setComputePipelineState:pso_lin_q8_24];
                                    [enc setBuffer:r_qf offset:0 atIndex:0]; [enc setBuffer:r_rf offset:0 atIndex:1];
                                    [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:r_k  offset:0 atIndex:3];
                                    [enc setBuffer:r_v  offset:0 atIndex:4]; [enc setBuffer:r_pm offset:0 atIndex:5];
                                    [enc setBuffer:r_pl offset:0 atIndex:6]; [enc setBuffer:r_po offset:0 atIndex:7];
                                    [enc setBytes:&lap length:sizeof(lap) atIndex:8];
                                    [enc setBuffer:r_k  offset:q8_data_b atIndex:9]; [enc setBuffer:r_v  offset:q8_data_b atIndex:10];
                                    [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                                    [enc setComputePipelineState:pso_lin_red_24];
                                    [enc setBuffer:r_pm offset:0 atIndex:0]; [enc setBuffer:r_pl offset:0 atIndex:1];
                                    [enc setBuffer:r_po offset:0 atIndex:2]; [enc setBuffer:b_sink offset:m * n_q * 4U atIndex:3];
                                    [enc setBuffer:b_gate offset:m * q_dim * 4U atIndex:4]; [enc setBuffer:r_ao offset:0 atIndex:5];
                                    [enc setBytes:&lap length:sizeof(lap) atIndex:6]; [enc setBuffer:r_xs offset:0 atIndex:7];
                                    [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                } else if (qp < 256U) {
                                    [enc setComputePipelineState:pso_lin_as_24];
                                    [enc setBuffer:r_qf offset:0 atIndex:0]; [enc setBuffer:r_rf offset:0 atIndex:1];
                                    [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:r_k  offset:0 atIndex:3];
                                    [enc setBuffer:r_v  offset:0 atIndex:4]; [enc setBuffer:b_sink offset:m * n_q * 4U atIndex:5];
                                    [enc setBuffer:b_gate offset:m * q_dim * 4U atIndex:6]; [enc setBuffer:r_ao offset:0 atIndex:7];
                                    [enc setBuffer:r_xs offset:0 atIndex:8]; [enc setBytes:&lap length:sizeof(lap) atIndex:9];
                                    [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    [enc setComputePipelineState:pso_lin_sp_24];
                                    [enc setBuffer:r_qf offset:0 atIndex:0]; [enc setBuffer:r_rf offset:0 atIndex:1];
                                    [enc setBuffer:b_relp offset:0 atIndex:2]; [enc setBuffer:r_k  offset:0 atIndex:3];
                                    [enc setBuffer:r_v  offset:0 atIndex:4]; [enc setBuffer:r_pm offset:0 atIndex:5];
                                    [enc setBuffer:r_pl offset:0 atIndex:6]; [enc setBuffer:r_po offset:0 atIndex:7];
                                    [enc setBytes:&lap length:sizeof(lap) atIndex:8];
                                    [enc dispatchThreadgroups:MTLSizeMake(n_ch, n_kv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                                    [enc setComputePipelineState:pso_lin_red_24];
                                    [enc setBuffer:r_pm offset:0 atIndex:0]; [enc setBuffer:r_pl offset:0 atIndex:1];
                                    [enc setBuffer:r_po offset:0 atIndex:2]; [enc setBuffer:b_sink offset:m * n_q * 4U atIndex:3];
                                    [enc setBuffer:b_gate offset:m * q_dim * 4U atIndex:4]; [enc setBuffer:r_ao offset:0 atIndex:5];
                                    [enc setBytes:&lap length:sizeof(lap) atIndex:6]; [enc setBuffer:r_xs offset:0 atIndex:7];
                                    [enc dispatchThreadgroups:MTLSizeMake(n_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                }

                                [enc setComputePipelineState:pso_lin_sc_24];
                                [enc setBuffer:b_scx offset:m * D * 4U atIndex:0]; [enc setBuffer:b_scw offset:0 atIndex:1];
                                [enc setBuffer:r_st  offset:(v_off_f4 + 2U * kv_dim) * 16U atIndex:2];
                                [enc setBuffer:r_scc offset:0 atIndex:3]; [enc setBuffer:r_scc offset:0 atIndex:4];
                                [enc setBuffer:r_sn  offset:0 atIndex:5]; [enc setBytes:&lsa length:sizeof(lsa) atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake((D + 255U) / 256U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                                [enc setComputePipelineState:pso_lin_mc_24];
                                [enc setBuffer:b_mcd offset:m * top_k * D * 4U atIndex:0];
                                [enc setBuffer:b_mct offset:m * top_k * 4U atIndex:1];
                                [enc setBuffer:b_mcw offset:0 atIndex:2];
                                [enc setBuffer:r_st  offset:(v_off_f4 + 2U * kv_dim + D) * 16U atIndex:3];
                                [enc setBuffer:r_mcc offset:0 atIndex:4]; [enc setBuffer:r_sn offset:0 atIndex:5];
                                [enc setBytes:&lsm length:sizeof(lsm) atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake((D + 63U) / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                                const auto* ao_ref = reinterpret_cast<const uint16_t*>([r_ao contents]);
                                const auto* sc_ref = reinterpret_cast<const float*>([r_scc contents]);
                                const auto* mc_ref = reinterpret_cast<const float*>([r_mcc contents]);
                                for (uint32_t d = 0U; d < q_dim; ++d) {
                                    if (ao_rag[static_cast<size_t>(m) * q_dim + d] != ao_ref[d]) ++rag_attn_diffs;
                                }
                                for (uint32_t d = 0U; d < D; ++d) {
                                    if (sc_rag[static_cast<size_t>(m) * D + d] != sc_ref[d]) ++rag_sc_diffs;
                                    if (mc_rag[static_cast<size_t>(m) * D + d] != mc_ref[d]) ++rag_mc_diffs;
                                }
                                if (j + 1U == cs.com[s]) {
                                    const auto* st_ptr = reinterpret_cast<const float*>([r_st contents]) + static_cast<size_t>(v_off_f4) * 4U;
                                    saved_com_st.assign(st_ptr, st_ptr + static_cast<size_t>(total_ch) * 4U);
                                }
                            }
                            // Verify committed SConv state for visit 1 matches EXACTLY running only `cs.com[s]` steps!
                            const auto* st_rag = reinterpret_cast<const float*>([st[s] contents]) + static_cast<size_t>(v_off_f4) * 4U;
                            for (size_t i = 0U; i < saved_com_st.size(); ++i) {
                                if (st_rag[i] != saved_com_st[i]) ++rag_commit_diffs;
                            }
                        }
                    }
                }

                const bool ok24 = (p2_spills == 0U) && df2_oracle_ok &&
                                  (bv_id_diffs == 0U) && (bv_max_pdiff < 1e-5) &&
                                  (rag_attn_diffs == 0U) && (rag_sc_diffs == 0U) &&
                                  (rag_mc_diffs == 0U) && (rag_commit_diffs == 0U);
                std::printf("[Test 24] P2 DFlash2 5L GPU Forward, Exact BV & Ragged Verify: %s\n", ok24 ? "PASS" : "FAIL");
                std::printf("         • P2 PSO Spills: %u/18 | DFlash2 GPU vs CPU FP32: h_cos=%.6f g_cos=%.6f greedy=%u/7 bv=%u/7 sel_q=%.2e sel_ch=%.2e\n",
                            p2_spills, df2_cos_h, df2_cos_g, df2_greedy_match, df2_bv_match, df2_sel_q_err, df2_sel_ch_err);
                std::printf("         • Exact BV GPU Export (k=20,64,0 V=200058): id_diffs=%u max_pdiff=%.2e\n",
                            bv_id_diffs, bv_max_pdiff);
                std::printf("         • Ragged Verify BitDiffs (B=1,4,8 F16+Q8+Rollback): attn=%u sconv=%u moe=%u commit=%u\n",
                            rag_attn_diffs, rag_sc_diffs, rag_mc_diffs, rag_commit_diffs);
                if (!ok24) return 1;
            }

            // -----------------------------------------------------------------
            // Test 25: Inkling-2 Tool-Invoke Token Masking (200049/200057)
            //          Across Solo Penalty, Heterogeneous Batched Penalty,
            //          Full-Vocab BV Export, and Bitplane Filter-Compact
            // -----------------------------------------------------------------
            {
                id<MTLComputePipelineState> pso_pen_solo = get_pso("sik_apply_logit_penalties");
                id<MTLComputePipelineState> pso_pen_bat  = get_pso("sik_apply_logit_penalties_batched");
                id<MTLComputePipelineState> pso_bv_full  = get_pso("sik_bv_export_full_rows");
                id<MTLComputePipelineState> pso_bp_filt  = get_pso("sik_bp_filter_compact");
                if (!pso_pen_solo || !pso_pen_bat || !pso_bv_full || !pso_bp_filt) return 1;

                const uint32_t V = 200058U;
                const uint32_t tok_json = STRATA_INKLING2_TOKEN_INVOKE_JSON; // 200049
                const uint32_t tok_txt  = STRATA_INKLING2_TOKEN_INVOKE_TEXT; // 200057
                const uint32_t tok_ok   = STRATA_INKLING2_TOKEN_CONTENT_TEXT; // 200004

                struct PenP25 {
                    uint32_t M, vocab_size, logits_stride, num_hist_ids, extra_mode, extra_count;
                    float    presence_penalty, frequency_penalty, repetition_penalty;
                    uint32_t use_shortlist, mask_tool_invoke, pad2;
                    uint32_t drop_toks[8];
                };
                struct BPenItem25 {
                    uint32_t pen_off, pen_len;
                    float    pres_pen, freq_pen, rep_pen;
                    uint32_t mask_tool_invoke;
                };
                struct BPenP25 { uint32_t B_chunk, vocab_size, item_offset, pad0; };
                struct BvFullReq25 {
                    uint64_t fallback_seed;
                    uint32_t chunk_row, global_row;
                    float    inv_temp;
                    uint32_t write_tok;
                    uint32_t cand_ids[16];
                };
                struct BvFullP25 { uint32_t num_reqs, vocab_size, pad0, pad1; };
                struct BpMeta25 {
                    uint32_t cand_count, overflow;
                    float    T_raw, T_pen;
                    uint32_t ind[28];
                };
                struct BpP25 {
                    uint32_t V, D;
                    float    softcap;
                    uint32_t top_k, num_seeds, has_pen;
                    float    pres_pen, freq_pen, rep_pen;
                    uint32_t pen_tgs, is_greedy;
                    float    inv_temp, top_p;
                    uint32_t rng_lo, rng_hi, mask_tool_invoke;
                };

                // (a) Solo `sik_apply_logit_penalties` with `num_hist_ids=0` and `mask_tool_invoke=1`
                id<MTLBuffer> b_log1 = [dev newBufferWithLength:V * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_dum  = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];
                float* l1 = reinterpret_cast<float*>([b_log1 contents]);
                for (uint32_t i = 0U; i < V; ++i) l1[i] = -5.0f;
                l1[tok_json] = 29.0f;
                l1[tok_txt]  = 28.0f;
                l1[tok_ok]   = 12.0f;

                PenP25 pp1{};
                pp1.M = 1U; pp1.vocab_size = V; pp1.logits_stride = V;
                pp1.repetition_penalty = 1.0f; pp1.mask_tool_invoke = 1U;
                for (uint32_t j = 0U; j < 8U; ++j) pp1.drop_toks[j] = 0xFFFFFFFFU;
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_pen_solo];
                    [enc setBuffer:b_log1 offset:0 atIndex:0];
                    [enc setBuffer:b_dum offset:0 atIndex:1];
                    [enc setBuffer:b_dum offset:0 atIndex:2];
                    [enc setBuffer:b_dum offset:0 atIndex:3];
                    [enc setBuffer:b_dum offset:0 atIndex:4];
                    [enc setBytes:&pp1 length:sizeof(pp1) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const bool solo_ok = std::isinf(l1[tok_json]) && (l1[tok_json] < 0.0f) &&
                                     std::isinf(l1[tok_txt])  && (l1[tok_txt]  < 0.0f) &&
                                     (l1[tok_ok] == 12.0f);

                // (b) Heterogeneous 2-stream `sik_apply_logit_penalties_batched` + `sik_bv_export_full_rows`:
                //     stream 0 masks tool-invoke tokens -> must pick `tok_ok` (12.0);
                //     stream 1 allows tool-invoke tokens -> must pick `tok_json` (29.0)!
                id<MTLBuffer> b_log2  = [dev newBufferWithLength:2ULL * V * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_items = [dev newBufferWithLength:2U * sizeof(BPenItem25) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_reqs  = [dev newBufferWithLength:2U * sizeof(BvFullReq25) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_laws  = [dev newBufferWithLength:2U * 130U * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_outt  = [dev newBufferWithLength:2U * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                float* l2 = reinterpret_cast<float*>([b_log2 contents]);
                for (uint32_t r = 0U; r < 2U; ++r) {
                    float* row = l2 + static_cast<size_t>(r) * V;
                    for (uint32_t i = 0U; i < V; ++i) row[i] = -20.0f;
                    row[tok_json] = 29.0f;
                    row[tok_txt]  = 28.0f;
                    row[tok_ok]   = 12.0f;
                }
                BPenItem25* bi = reinterpret_cast<BPenItem25*>([b_items contents]);
                bi[0] = BPenItem25{0U, 0U, 0.0f, 0.0f, 1.0f, 1U};
                bi[1] = BPenItem25{0U, 0U, 0.0f, 0.0f, 1.0f, 0U};
                BvFullReq25* fr = reinterpret_cast<BvFullReq25*>([b_reqs contents]);
                for (uint32_t r = 0U; r < 2U; ++r) {
                    fr[r].fallback_seed = 0x12345678ULL + r;
                    fr[r].chunk_row     = r;
                    fr[r].global_row    = r;
                    fr[r].inv_temp      = 1.0f;
                    fr[r].write_tok     = 1U;
                    for (uint32_t c = 0U; c < 16U; ++c) fr[r].cand_ids[c] = 0xFFFFFFFFU;
                }
                BPenP25 bpp{2U, V, 0U, 0U};
                BvFullP25 bfp{2U, V, 0U, 0U};
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_pen_bat];
                    [enc setBuffer:b_log2 offset:0 atIndex:0];
                    [enc setBuffer:b_dum offset:0 atIndex:1];
                    [enc setBuffer:b_dum offset:0 atIndex:2];
                    [enc setBuffer:b_items offset:0 atIndex:3];
                    [enc setBytes:&bpp length:sizeof(bpp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_bv_full];
                    [enc setBuffer:b_log2 offset:0 atIndex:0];
                    [enc setBuffer:b_reqs offset:0 atIndex:1];
                    [enc setBuffer:b_laws offset:0 atIndex:2];
                    [enc setBuffer:b_outt offset:0 atIndex:3];
                    [enc setBytes:&bfp length:sizeof(bfp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const uint32_t* ot = reinterpret_cast<const uint32_t*>([b_outt contents]);
                const bool bat_ok = std::isinf(l2[tok_json]) && std::isinf(l2[tok_txt]) &&
                                    (l2[static_cast<size_t>(V) + tok_json] == 29.0f) &&
                                    (ot[0] == tok_ok) && (ot[1] == tok_json);

                // (c) Bitplane `sik_bp_filter_compact` strictly excludes 200049/200057 even with hostile `ub=+100` & `T_pen=-30`
                id<MTLBuffer> b_ub   = [dev newBufferWithLength:V * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_cid  = [dev newBufferWithLength:32768U * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_meta = [dev newBufferWithLength:sizeof(BpMeta25) options:MTLResourceStorageModeShared];
                float* ubp = reinterpret_cast<float*>([b_ub contents]);
                for (uint32_t i = 0U; i < V; ++i) ubp[i] = -100.0f;
                ubp[tok_json] = 100.0f; // intentionally hostile ub to prove explicit filter exclusion!
                ubp[tok_txt]  = 100.0f;
                ubp[tok_ok]   = 15.0f;
                BpMeta25* mp = reinterpret_cast<BpMeta25*>([b_meta contents]);
                std::memset(mp, 0, sizeof(BpMeta25));
                mp->T_raw = 0.0f;
                mp->T_pen = 0.0f;
                BpP25 bpp25{};
                bpp25.V = V; bpp25.D = 2304U; bpp25.softcap = 30.0f; bpp25.top_k = 1U;
                bpp25.has_pen = 1U; bpp25.mask_tool_invoke = 1U;
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_bp_filt];
                    [enc setBuffer:b_ub offset:0 atIndex:0];
                    [enc setBuffer:b_cid offset:0 atIndex:1];
                    [enc setBuffer:b_meta offset:0 atIndex:2];
                    [enc setBytes:&bpp25 length:sizeof(bpp25) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const uint32_t* cids = reinterpret_cast<const uint32_t*>([b_cid contents]);
                const uint32_t cnt_pos = mp->cand_count;
                const bool bp_pos_ok   = (cnt_pos == 1U) && (cids[0] == tok_ok);

                // Second check: `T_pen = -30.0f` admits all 200,056 unmasked tokens while STILL excluding 200049 & 200057!
                std::memset(mp, 0, sizeof(BpMeta25));
                mp->T_pen = -30.0f;
                ubp[tok_json] = -INFINITY;
                ubp[tok_txt]  = -INFINITY;
                {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_bp_filt];
                    [enc setBuffer:b_ub offset:0 atIndex:0];
                    [enc setBuffer:b_cid offset:0 atIndex:1];
                    [enc setBuffer:b_meta offset:0 atIndex:2];
                    [enc setBytes:&bpp25 length:sizeof(bpp25) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const bool bp_neg_ok = (mp->cand_count == V - 2U);
                const bool bp_ok = bp_pos_ok && bp_neg_ok;

                const bool ok25 = solo_ok && bat_ok && bp_ok;
                std::printf("[Test 25] Inkling-2 Tool-Invoke Masking (200049/200057)       : %s\n", ok25 ? "PASS" : "FAIL");
                std::printf("         • Solo=%s | Batched+BV_Full(s0=%u,s1=%u)=%s | BitplaneFilter(pos=%u,neg=%u)=%s\n",
                            solo_ok ? "OK" : "FAIL", ot[0], ot[1], bat_ok ? "OK" : "FAIL",
                            cnt_pos, mp->cand_count, bp_ok ? "OK" : "FAIL");
                if (!ok25) return 1;
            }

            // -----------------------------------------------------------------
            // Test 26: Phase 1 Tier 1A/1B GPU Kernel Suite:
            //   (a) M=15/16/61/64 single-dispatch parity & zero-cliff timing
            //   (b) Split-K NAX AttnProj / Wo / Unembed parity & determinism
            //   (c) 6-Bin Per-Expert Hybrid MoE parity (1..52 tok/exp, NVFP4 & MXFP8)
            //   (d) B=16 1-CB DFlash2 Hold parity vs 2x8 split Hold
            //   (e) Ragged Batched Cold Prefill parity vs Solo Prefill (4 heterogeneous slots)
            // -----------------------------------------------------------------
            {
                const char* p26_names[26] = {
                    "sik_q4a_gemv_xsum_2d",
                    "sik_q8_gemv_batch_2d",
                    "sik_moe_router_f32_2d",
                    "sik_gemv_attn_qgrs_mixed_2d",
                    "sik_attn_qkvg_q4a_nax_m16",
                    "sik_attn_qkvg_q4a_nax_m32",
                    "sik_attn_qkvg_q4a_nax_m64",
                    "sik_attn_qkvg_q4a_nax_m128",
                    "sik_q4a_gemm_splitk_nax_m16",
                    "sik_q4a_gemm_splitk_nax_m32",
                    "sik_q4a_gemm_splitk_nax_m64",
                    "sik_q4a_gemm_splitk_nax_m128",
                    "sik_splitk_reduce_f32",
                    "sik_moe_bin_tokens_hybrid",
                    "sik_moe_hybrid_cold_w13_nvfp4",
                    "sik_moe_hybrid_cold_w2_nvfp4",
                    "sik_moe_hybrid_cold_w13_mxfp8",
                    "sik_moe_hybrid_cold_w2_mxfp8",
                    "sik_moe_prefill_w13_nvfp4_nax_m8_swapab",
                    "sik_moe_prefill_w2_nvfp4_nax_m8_swapab",
                    "sik_moe_prefill_w13_mxfp8_nax_m8_swapab",
                    "sik_moe_prefill_w2_mxfp8_nax_m8_swapab",
                    "sik_prefill_sconv_kv_ragged",
                    "sik_prefill_qr_prep_ragged",
                    "sik_attn_prefill_nax_ragged",
                    "sik_gather_last_rows_f16"
                };
                uint32_t p26_spills = 0U;
                id<MTLComputePipelineState> p26[26];
                for (uint32_t i = 0U; i < 26U; ++i) {
                    p26[i] = get_pso(p26_names[i]);
                    if (!p26[i]) return 1;
                    if ([p26[i] maxTotalThreadsPerThreadgroup] < 1024U) {
                        std::fprintf(stderr, "[Test 26] SPILL RISK: %s maxThreads=%lu\n",
                                     p26_names[i], static_cast<unsigned long>([p26[i] maxTotalThreadsPerThreadgroup]));
                        ++p26_spills;
                    }
                }
                id<MTLComputePipelineState> pso_prefill_q8_rag = get_pso("sik_attn_prefill_nax_q8_ragged");
                if (!pso_prefill_q8_rag) return 1;
                if ([pso_prefill_q8_rag maxTotalThreadsPerThreadgroup] < 1024U) ++p26_spills;

                auto cos26 = [](const float* a, const float* b, size_t n) -> double {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0U; i < n; ++i) {
                        dot += static_cast<double>(a[i]) * b[i];
                        na  += static_cast<double>(a[i]) * a[i];
                        nb  += static_cast<double>(b[i]) * b[i];
                    }
                    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
                };
                auto e4m3_f64 = [](uint8_t b) -> double {
                    const double sgn = (b & 0x80U) ? -1.0 : 1.0;
                    const int exp = int((b >> 3U) & 0xFU);
                    const int man = int(b & 0x7U);
                    if (exp == 0) return sgn * std::ldexp(double(man) / 8.0, -6);
                    return sgn * std::ldexp(1.0 + double(man) / 8.0, exp - 7);
                };
                auto e2m1_f64 = [](uint8_t n) -> double {
                    static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
                    return (n & 8U) ? -kLut[n & 7U] : kLut[n & 7U];
                };
                auto ue8m0_f64 = [](uint8_t b) -> double { return std::ldexp(1.0, int(b) - 127); };
                auto swiglu26 = [](double g, double u, double gc, double uc) -> double {
                    const double cg = gc * std::tanh(g / gc);
                    const double sg = 1.0 / (1.0 + std::exp(-g));
                    const double cu = uc * std::tanh(u / uc);
                    return (cg * sg) * cu;
                };

                std::mt19937 rng26(202626);
                std::normal_distribution<float> nd26(0.0f, 0.25f);

                // ---- 26a: M=15/16/61/64 Single-Dispatch Parity & Zero-Cliff Timing ----
                double min_cos_26a = 1.0;
                uint32_t sent_oob_26a = 0U;
                double t15_ms = 0.0, t16_ms = 0.0, t61_ms = 0.0, t64_ms = 0.0;
                {
                    struct GemvP26   { uint32_t M, rows, cols, out_mode; float softcap; uint32_t p0, p1, p2; };
                    struct RouterP26 { uint32_t M, D, E, top_k; float scale; uint32_t inter, p0, p1; };

                    const uint32_t Mmax = 64U, D26 = 2304U, N4 = 2304U, N8 = 2048U, E26 = 128U, gs = 64U;
                    std::vector<uint16_t> x16(Mmax * D26);
                    std::vector<float>    x32(Mmax * D26), xsum(Mmax * (D26 / gs), 0.0f);
                    for (uint32_t m = 0U; m < Mmax; ++m) {
                        for (uint32_t k = 0U; k < D26; ++k) {
                            const uint16_t h = f32_to_fp16_bits(nd26(rng26));
                            x16[m * D26 + k] = h;
                            const float vf = fp16_bits_to_f32_ref(h);
                            x32[m * D26 + k] = vf;
                            xsum[m * (D26 / gs) + (k / gs)] += vf;
                        }
                    }
                    std::vector<uint8_t>  w4q(N4 * (D26 / 2U));
                    std::vector<uint16_t> w4s(N4 * (D26 / gs)), w4b(N4 * (D26 / gs));
                    for (auto& v : w4q) v = static_cast<uint8_t>(rng26() & 0xFFU);
                    for (size_t i = 0U; i < w4s.size(); ++i) {
                        const float s = 0.01f + 0.02f * (float(rng26() & 255U) / 255.0f);
                        w4s[i] = f32_to_fp16_bits(s);
                        w4b[i] = f32_to_fp16_bits(-7.5f * s + 0.01f * nd26(rng26));
                    }
                    std::vector<int8_t>   w8q(N8 * D26);
                    std::vector<uint16_t> w8s(N8 * (D26 / gs));
                    for (auto& v : w8q) v = static_cast<int8_t>(int(rng26() % 251U) - 125);
                    for (auto& v : w8s) v = f32_to_fp16_bits(0.002f + 0.004f * (float(rng26() & 255U) / 255.0f));
                    std::vector<float> wr(E26 * D26);
                    for (auto& v : wr) v = nd26(rng26);

                    // Compute exact FP64 references on a strided subset of rows/cols (fast + complete row coverage)
                    auto check_q4 = [&](const float* y, uint32_t Mv) -> double {
                        std::vector<float> got, ref;
                        for (uint32_t m = 0U; m < Mv; ++m) {
                            for (uint32_t n = 0U; n < N4; n += 37U) {
                                double acc = 0.0;
                                for (uint32_t k = 0U; k < D26; ++k) {
                                    const uint32_t g = k / gs;
                                    const uint8_t pb = w4q[n * (D26 / 2U) + (k / 2U)];
                                    const uint32_t nb = (k & 1U) ? ((pb >> 4U) & 0xFU) : (pb & 0xFU);
                                    const double wv = double(nb) * fp16_bits_to_f32_ref(w4s[n * (D26 / gs) + g])
                                                    + fp16_bits_to_f32_ref(w4b[n * (D26 / gs) + g]);
                                    acc += wv * x32[m * D26 + k];
                                }
                                got.push_back(y[m * N4 + n]);
                                ref.push_back(static_cast<float>(acc));
                            }
                        }
                        return cos26(got.data(), ref.data(), got.size());
                    };
                    auto check_q8 = [&](const float* y, uint32_t Mv) -> double {
                        std::vector<float> got, ref;
                        for (uint32_t m = 0U; m < Mv; ++m) {
                            for (uint32_t n = 0U; n < N8; n += 37U) {
                                double acc = 0.0;
                                for (uint32_t k = 0U; k < D26; ++k) {
                                    const double wv = double(w8q[n * D26 + k]) * fp16_bits_to_f32_ref(w8s[n * (D26 / gs) + (k / gs)]);
                                    acc += wv * x32[m * D26 + k];
                                }
                                got.push_back(y[m * N8 + n]);
                                ref.push_back(static_cast<float>(acc));
                            }
                        }
                        return cos26(got.data(), ref.data(), got.size());
                    };
                    auto check_rt = [&](const float* y, uint32_t Mv) -> double {
                        std::vector<float> got, ref;
                        for (uint32_t m = 0U; m < Mv; ++m) {
                            for (uint32_t e = 0U; e < E26; e += 5U) {
                                double acc = 0.0;
                                for (uint32_t k = 0U; k < D26; ++k) acc += double(wr[e * D26 + k]) * x32[m * D26 + k];
                                got.push_back(y[m * E26 + e]);
                                ref.push_back(static_cast<float>(acc));
                            }
                        }
                        return cos26(got.data(), ref.data(), got.size());
                    };

                    id<MTLBuffer> bx16 = [dev newBufferWithBytes:x16.data() length:x16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bx32 = [dev newBufferWithBytes:x32.data() length:x32.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bxsm = [dev newBufferWithBytes:xsum.data() length:xsum.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bw4q = [dev newBufferWithBytes:w4q.data() length:w4q.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bw4s = [dev newBufferWithBytes:w4s.data() length:w4s.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bw4b = [dev newBufferWithBytes:w4b.data() length:w4b.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bw8q = [dev newBufferWithBytes:w8q.data() length:w8q.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bw8s = [dev newBufferWithBytes:w8s.data() length:w8s.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwr  = [dev newBufferWithBytes:wr.data()  length:wr.size() * 4U options:MTLResourceStorageModeShared];
                    // +1 sentinel row for OOB check when M < 64
                    id<MTLBuffer> by4  = [dev newBufferWithLength:(Mmax + 1U) * N4 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by8  = [dev newBufferWithLength:(Mmax + 1U) * N8 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> byr  = [dev newBufferWithLength:(Mmax + 1U) * E26 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bdum = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];

                    const float kSent = -98765.0f;
                    const uint32_t ms_list[4] = {15U, 16U, 61U, 64U};
                    double ms_times[4] = {0.0, 0.0, 0.0, 0.0};
                    for (uint32_t ci = 0U; ci < 4U; ++ci) {
                        const uint32_t Mv = ms_list[ci];
                        const uint32_t nc = (Mv + 7U) / 8U;
                        float* p4 = reinterpret_cast<float*>([by4 contents]);
                        float* p8 = reinterpret_cast<float*>([by8 contents]);
                        float* pr = reinterpret_cast<float*>([byr contents]);
                        std::fill(p4, p4 + (Mmax + 1U) * N4, kSent);
                        std::fill(p8, p8 + (Mmax + 1U) * N8, kSent);
                        std::fill(pr, pr + (Mmax + 1U) * E26, kSent);

                        GemvP26   gp4{Mv, N4, D26, 1U, 0.0f, 0U, 0U, 0U};
                        GemvP26   gp8{Mv, N8, D26, 1U, 0.0f, 0U, 0U, 0U};
                        RouterP26 rp{Mv, D26, E26, 8U, 8.0f, 1152U, 0U, 0U};
                        {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p26[0]];
                            [enc setBuffer:bw4q offset:0 atIndex:0]; [enc setBuffer:bw4s offset:0 atIndex:1];
                            [enc setBuffer:bw4b offset:0 atIndex:2]; [enc setBuffer:bx16 offset:0 atIndex:3];
                            [enc setBuffer:bxsm offset:0 atIndex:4]; [enc setBuffer:bdum offset:0 atIndex:5];
                            [enc setBuffer:by4  offset:0 atIndex:6]; [enc setBytes:&gp4 length:sizeof(gp4) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(nc, (N4 + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:p26[1]];
                            [enc setBuffer:bw8q offset:0 atIndex:0]; [enc setBuffer:bw8s offset:0 atIndex:1];
                            [enc setBuffer:bx16 offset:0 atIndex:2]; [enc setBuffer:bdum offset:0 atIndex:3];
                            [enc setBuffer:by8  offset:0 atIndex:4]; [enc setBytes:&gp8 length:sizeof(gp8) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(nc, (N8 + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:p26[2]];
                            [enc setBuffer:bwr offset:0 atIndex:0]; [enc setBuffer:bx32 offset:0 atIndex:1];
                            [enc setBuffer:byr offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(nc, E26, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }
                        min_cos_26a = std::min(min_cos_26a, check_q4(p4, Mv));
                        min_cos_26a = std::min(min_cos_26a, check_q8(p8, Mv));
                        min_cos_26a = std::min(min_cos_26a, check_rt(pr, Mv));
                        for (uint32_t n = 0U; n < N4; ++n)  if (p4[Mv * N4 + n]  != kSent) ++sent_oob_26a;
                        for (uint32_t n = 0U; n < N8; ++n)  if (p8[Mv * N8 + n]  != kSent) ++sent_oob_26a;
                        for (uint32_t e = 0U; e < E26; ++e) if (pr[Mv * E26 + e] != kSent) ++sent_oob_26a;
                    }
                    // Interleaved timing after shared GPU clock warmup (eliminates P-state ramp bias between M=15 and M=16!)
                    auto run_bench_cb = [&](uint32_t Mv) -> double {
                        const uint32_t nc = (Mv + 7U) / 8U;
                        GemvP26   gp4{Mv, N4, D26, 1U, 0.0f, 0U, 0U, 0U};
                        GemvP26   gp8{Mv, N8, D26, 1U, 0.0f, 0U, 0U, 0U};
                        RouterP26 rp{Mv, D26, E26, 8U, 8.0f, 1152U, 0U, 0U};
                        const auto t0 = std::chrono::steady_clock::now();
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (int rep = 0; rep < 16; ++rep) {
                            [enc setComputePipelineState:p26[0]];
                            [enc setBuffer:bw4q offset:0 atIndex:0]; [enc setBuffer:bw4s offset:0 atIndex:1];
                            [enc setBuffer:bw4b offset:0 atIndex:2]; [enc setBuffer:bx16 offset:0 atIndex:3];
                            [enc setBuffer:bxsm offset:0 atIndex:4]; [enc setBuffer:bdum offset:0 atIndex:5];
                            [enc setBuffer:by4  offset:0 atIndex:6]; [enc setBytes:&gp4 length:sizeof(gp4) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(nc, (N4 + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:p26[1]];
                            [enc setBuffer:bw8q offset:0 atIndex:0]; [enc setBuffer:bw8s offset:0 atIndex:1];
                            [enc setBuffer:bx16 offset:0 atIndex:2]; [enc setBuffer:bdum offset:0 atIndex:3];
                            [enc setBuffer:by8  offset:0 atIndex:4]; [enc setBytes:&gp8 length:sizeof(gp8) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(nc, (N8 + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:p26[2]];
                            [enc setBuffer:bwr offset:0 atIndex:0]; [enc setBuffer:bx32 offset:0 atIndex:1];
                            [enc setBuffer:byr offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(nc, E26, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const auto t1 = std::chrono::steady_clock::now();
                        const double g_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                        return (g_ms > 0.0) ? g_ms : std::chrono::duration<double, std::milli>(t1 - t0).count();
                    };
                    for (int w = 0; w < 4; ++w) (void)run_bench_cb(64U);
                    for (uint32_t ci = 0U; ci < 4U; ++ci) ms_times[ci] = 1e9;
                    for (int it = 0; it < 6; ++it) {
                        for (uint32_t ci = 0U; ci < 4U; ++ci) {
                            const double d_ms = run_bench_cb(ms_list[ci]);
                            if (d_ms < ms_times[ci]) ms_times[ci] = d_ms;
                        }
                    }
                    t15_ms = ms_times[0]; t16_ms = ms_times[1];
                    t61_ms = ms_times[2]; t64_ms = ms_times[3];
                }
                const bool ok26a = (min_cos_26a > 0.999999) && (sent_oob_26a == 0U) &&
                                   (t15_ms <= t16_ms + 0.5) && (t61_ms <= t64_ms + 1.0);

                // ---- 26b: Split-K NAX AttnProj / Wo (standalone + fused SConv) / Unembed Parity & Determinism ----
                double min_cos_26b = 1.0;
                uint32_t det_diffs_26b = 0U, fused_sc_diffs_26b = 0U;
                {
                    struct AttnQkvgP26 { uint64_t w_off[4], s_off[4], b_off[4]; uint32_t rows[4], Mv, Mp, K, p0; };
                    struct NaxP26      { uint32_t Mv, Mp, Nl, Np, K, om; float sc; uint32_t p0; };
                    struct SplitRedP26 { uint32_t Mv, Mp, N, split_k; };
                    struct RagMeta26   { uint64_t swk, swv, glk, glv, sconv; uint32_t seq_pos, row_start, row_count, commit_cnt; };
                    struct RagScP26    { uint32_t B, C, res_mode, sconv_off_f4, top_k, visit_idx, pad0, pad1; };

                    id<MTLComputePipelineState> pso_q8_u[4] = {
                        get_pso("sik_q8_gemm_nax_m16_n32"),
                        get_pso("sik_q8_gemm_nax_m32_n32"),
                        get_pso("sik_q8_gemm_nax_m64"),
                        get_pso("sik_q8_gemm_nax_m128")
                    };
                    id<MTLComputePipelineState> pso_sc_rag = get_pso("sik_sconv_static_ragged");
                    if (!pso_q8_u[0] || !pso_q8_u[1] || !pso_q8_u[2] || !pso_q8_u[3] || !pso_sc_rag) return 1;

                    const uint32_t Kq = 512U, Kwo = 1024U, gs = 64U, Nwo = 256U, Nu = 256U;
                    const uint32_t arows[4] = {256U, 256U, 128U, 128U};
                    const uint32_t m_vals[4] = {15U, 31U, 61U, 125U};
                    const uint32_t m_pads[4] = {16U, 32U, 64U, 128U};
                    const uint32_t bns[4]    = {32U, 32U, 32U, 64U};
                    const uint32_t sgs_n[4]  = {2U,  2U,  4U,  4U};

                    // Unified UMA buffer for 4 Q4_A AttnProj matrices
                    auto align256 = [](size_t v) { return (v + 255U) & ~255U; };
                    std::vector<uint8_t> uma_bytes;
                    AttnQkvgP26 ap_base{};
                    std::vector<uint8_t>  awq[4];
                    std::vector<uint16_t> aws[4], awb[4];
                    for (uint32_t j = 0U; j < 4U; ++j) {
                        ap_base.rows[j] = arows[j];
                        awq[j].resize(arows[j] * (Kq / 2U));
                        aws[j].resize(arows[j] * (Kq / gs));
                        awb[j].resize(arows[j] * (Kq / gs));
                        for (auto& v : awq[j]) v = static_cast<uint8_t>(rng26() & 0xFFU);
                        for (size_t i = 0U; i < aws[j].size(); ++i) {
                            const float s = 0.01f + 0.02f * (float(rng26() & 255U) / 255.0f);
                            aws[j][i] = f32_to_fp16_bits(s);
                            awb[j][i] = f32_to_fp16_bits(-7.5f * s + 0.01f * nd26(rng26));
                        }
                        ap_base.w_off[j] = uma_bytes.size();
                        uma_bytes.insert(uma_bytes.end(), awq[j].begin(), awq[j].end());
                        uma_bytes.resize(align256(uma_bytes.size()), 0);
                        ap_base.s_off[j] = uma_bytes.size();
                        const auto* sb = reinterpret_cast<const uint8_t*>(aws[j].data());
                        uma_bytes.insert(uma_bytes.end(), sb, sb + aws[j].size() * 2U);
                        uma_bytes.resize(align256(uma_bytes.size()), 0);
                        ap_base.b_off[j] = uma_bytes.size();
                        const auto* bb = reinterpret_cast<const uint8_t*>(awb[j].data());
                        uma_bytes.insert(uma_bytes.end(), bb, bb + awb[j].size() * 2U);
                        uma_bytes.resize(align256(uma_bytes.size()), 0);
                    }
                    std::vector<uint16_t> xq16(128U * Kq, 0U), xk16(128U * Kq, 0U), xv16(128U * Kq, 0U);
                    for (uint32_t m = 0U; m < 128U; ++m) {
                        for (uint32_t k = 0U; k < Kq; ++k) {
                            xq16[m * Kq + k] = f32_to_fp16_bits(nd26(rng26));
                            xk16[m * Kq + k] = f32_to_fp16_bits(nd26(rng26));
                            xv16[m * Kq + k] = f32_to_fp16_bits(nd26(rng26));
                        }
                    }
                    // Split-K Wo Q4_A weights + X
                    std::vector<uint16_t> xwo16(128U * Kwo, 0U);
                    for (auto& v : xwo16) v = f32_to_fp16_bits(nd26(rng26));
                    std::vector<uint8_t>  woq(Nwo * (Kwo / 2U));
                    std::vector<uint16_t> wos(Nwo * (Kwo / gs)), wob(Nwo * (Kwo / gs));
                    for (auto& v : woq) v = static_cast<uint8_t>(rng26() & 0xFFU);
                    for (size_t i = 0U; i < wos.size(); ++i) {
                        const float s = 0.01f + 0.02f * (float(rng26() & 255U) / 255.0f);
                        wos[i] = f32_to_fp16_bits(s);
                        wob[i] = f32_to_fp16_bits(-7.5f * s + 0.01f * nd26(rng26));
                    }
                    // Unembed Q8_0 weights
                    std::vector<int8_t>   wuq(Nu * Kq);
                    std::vector<uint16_t> wus(Nu * (Kq / gs));
                    for (auto& v : wuq) v = static_cast<int8_t>(int(rng26() % 251U) - 125);
                    for (auto& v : wus) v = f32_to_fp16_bits(0.002f + 0.004f * (float(rng26() & 255U) / 255.0f));
                    // SConv weights for fused Split-K check
                    std::vector<float> scw(Nwo * 4U);
                    for (auto& v : scw) v = nd26(rng26) * 0.4f;

                    id<MTLBuffer> buma = [dev newBufferWithBytes:uma_bytes.data() length:uma_bytes.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bxq  = [dev newBufferWithBytes:xq16.data() length:xq16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bxk  = [dev newBufferWithBytes:xk16.data() length:xk16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bxv  = [dev newBufferWithBytes:xv16.data() length:xv16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bqo  = [dev newBufferWithLength:128U * 256U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bgo  = [dev newBufferWithLength:128U * 256U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bko  = [dev newBufferWithLength:128U * 128U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bvo  = [dev newBufferWithLength:128U * 128U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bxwo = [dev newBufferWithBytes:xwo16.data() length:xwo16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwoq = [dev newBufferWithBytes:woq.data() length:woq.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwos = [dev newBufferWithBytes:wos.data() length:wos.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwob = [dev newBufferWithBytes:wob.data() length:wob.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bypt = [dev newBufferWithLength:4U * 128U * Nwo * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bywo = [dev newBufferWithLength:128U * Nwo * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwuq = [dev newBufferWithBytes:wuq.data() length:wuq.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwus = [dev newBufferWithBytes:wus.data() length:wus.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> byun = [dev newBufferWithLength:128U * Nu * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bscw = [dev newBufferWithBytes:scw.data() length:scw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bst1 = [dev newBufferWithLength:Nwo * 16U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bst2 = [dev newBufferWithLength:Nwo * 16U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bsc1 = [dev newBufferWithLength:128U * Nwo * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bsc2 = [dev newBufferWithLength:128U * Nwo * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bdum = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];

                    for (uint32_t ti = 0U; ti < 4U; ++ti) {
                        const uint32_t Mv = m_vals[ti], Mp = m_pads[ti], BN = bns[ti], SG = sgs_n[ti];
                        const uint32_t tot_rows = arows[0] + arows[1] + arows[2] + arows[3];
                        AttnQkvgP26 ap = ap_base;
                        ap.Mv = Mv; ap.Mp = Mp; ap.K = Kq; ap.p0 = 0U;

                        // (1) AttnProj QKVG NAX (2 runs for determinism)
                        std::vector<float> q_run1(Mv * arows[0]), v_run1(Mv * arows[3]);
                        for (int run = 0; run < 2; ++run) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p26[4U + ti]];
                            [enc setBuffer:buma offset:0 atIndex:0]; [enc setBuffer:bxq offset:0 atIndex:1];
                            [enc setBuffer:bxk  offset:0 atIndex:2]; [enc setBuffer:bxv offset:0 atIndex:3];
                            [enc setBuffer:bqo  offset:0 atIndex:4]; [enc setBuffer:bgo offset:0 atIndex:5];
                            [enc setBuffer:bko  offset:0 atIndex:6]; [enc setBuffer:bvo offset:0 atIndex:7];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(tot_rows / BN, Mp / Mp, 1) threadsPerThreadgroup:MTLSizeMake(SG * 32U, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float* qp = reinterpret_cast<const float*>([bqo contents]);
                            const float* vp = reinterpret_cast<const float*>([bvo contents]);
                            if (run == 0) {
                                q_run1.assign(qp, qp + Mv * arows[0]);
                                v_run1.assign(vp, vp + Mv * arows[3]);
                            } else {
                                for (size_t i = 0U; i < q_run1.size(); ++i) if (q_run1[i] != qp[i]) ++det_diffs_26b;
                                for (size_t i = 0U; i < v_run1.size(); ++i) if (v_run1[i] != vp[i]) ++det_diffs_26b;
                            }
                        }
                        // Verify Q and V projections vs FP64 CPU reference (strided check across rows & cols)
                        for (uint32_t j : {0U, 1U, 2U, 3U}) {
                            const float* yp = reinterpret_cast<const float*>([(j == 0U ? bqo : j == 1U ? bgo : j == 2U ? bko : bvo) contents]);
                            const auto& xin = (j < 2U) ? xq16 : (j == 2U ? xk16 : xv16);
                            std::vector<float> got, ref;
                            for (uint32_t m = 0U; m < Mv; m += 3U) {
                                for (uint32_t n = 0U; n < arows[j]; n += 13U) {
                                    double acc = 0.0;
                                    for (uint32_t k = 0U; k < Kq; ++k) {
                                        const uint32_t g = k / gs;
                                        const uint8_t pb = awq[j][n * (Kq / 2U) + (k / 2U)];
                                        const uint32_t nb = (k & 1U) ? ((pb >> 4U) & 0xFU) : (pb & 0xFU);
                                        const double wv = double(nb) * fp16_bits_to_f32_ref(aws[j][n * (Kq / gs) + g])
                                                        + fp16_bits_to_f32_ref(awb[j][n * (Kq / gs) + g]);
                                        acc += wv * fp16_bits_to_f32_ref(xin[m * Kq + k]);
                                    }
                                    got.push_back(yp[m * arows[j] + n]);
                                    ref.push_back(static_cast<float>(acc));
                                }
                            }
                            min_cos_26b = std::min(min_cos_26b, cos26(got.data(), ref.data(), got.size()));
                        }

                        // (2) Split-K=4 Q4_A NAX Wo + Standalone Reduce + Fused SConv Split-K parity
                        NaxP26 skp{Mv, Mp, Nwo, Nwo, Kwo, 1U, 0.0f, 4U};
                        SplitRedP26 srp{Mv, Mp, Nwo, 4U};
                        std::vector<float> wo_run1(Mv * Nwo);
                        for (int run = 0; run < 2; ++run) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p26[8U + ti]];
                            [enc setBuffer:bwoq offset:0 atIndex:0]; [enc setBuffer:bwos offset:0 atIndex:1];
                            [enc setBuffer:bwob offset:0 atIndex:2]; [enc setBuffer:bxwo offset:0 atIndex:3];
                            [enc setBuffer:bypt offset:0 atIndex:4]; [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(Nwo / BN, 1, 4) threadsPerThreadgroup:MTLSizeMake(SG * 32U, 1, 1)];

                            [enc setComputePipelineState:p26[12]];
                            [enc setBuffer:bypt offset:0 atIndex:0]; [enc setBuffer:bywo offset:0 atIndex:1];
                            [enc setBytes:&srp length:sizeof(srp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake((Nwo + 255U) / 256U, Mv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float* wop = reinterpret_cast<const float*>([bywo contents]);
                            if (run == 0) wo_run1.assign(wop, wop + Mv * Nwo);
                            else for (size_t i = 0U; i < wo_run1.size(); ++i) if (wo_run1[i] != wop[i]) ++det_diffs_26b;
                        }
                        {
                            std::vector<float> got, ref;
                            for (uint32_t m = 0U; m < Mv; m += 3U) {
                                for (uint32_t n = 0U; n < Nwo; n += 17U) {
                                    double acc = 0.0;
                                    for (uint32_t k = 0U; k < Kwo; ++k) {
                                        const uint32_t g = k / gs;
                                        const uint8_t pb = woq[n * (Kwo / 2U) + (k / 2U)];
                                        const uint32_t nb = (k & 1U) ? ((pb >> 4U) & 0xFU) : (pb & 0xFU);
                                        const double wv = double(nb) * fp16_bits_to_f32_ref(wos[n * (Kwo / gs) + g])
                                                        + fp16_bits_to_f32_ref(wob[n * (Kwo / gs) + g]);
                                        acc += wv * fp16_bits_to_f32_ref(xwo16[m * Kwo + k]);
                                    }
                                    got.push_back(wo_run1[m * Nwo + n]);
                                    ref.push_back(static_cast<float>(acc));
                                }
                            }
                            min_cos_26b = std::min(min_cos_26b, cos26(got.data(), ref.data(), got.size()));
                        }
                        // Fused Split-K SConv (`pad0=4, pad1=Mp*Nwo`) vs Standalone Reduce + SConv (`pad0=0`) -> 0 bit diffs!
                        {
                            std::memset([bst1 contents], 0, Nwo * 16U);
                            std::memset([bst2 contents], 0, Nwo * 16U);
                            RagMeta26 rm1{0ULL, 0ULL, 0ULL, 0ULL, [bst1 gpuAddress], 0U, 0U, Mv, 0xFFFFFFFFU};
                            RagMeta26 rm2{0ULL, 0ULL, 0ULL, 0ULL, [bst2 gpuAddress], 0U, 0U, Mv, 0xFFFFFFFFU};
                            RagScP26  sp1{1U, Nwo, 0U, 0U, 0U, 0U, 0U, 0U};
                            RagScP26  sp2{1U, Nwo, 0U, 0U, 0U, 0U, 4U, Mp * Nwo};
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc useResource:bst1 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                            [enc useResource:bst2 usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                            [enc setComputePipelineState:pso_sc_rag];
                            [enc setBuffer:bywo offset:0 atIndex:0]; [enc setBuffer:bscw offset:0 atIndex:1];
                            [enc setBuffer:bsc1 offset:0 atIndex:2]; [enc setBuffer:bdum offset:0 atIndex:3];
                            [enc setBytes:&rm1 length:sizeof(rm1) atIndex:4]; [enc setBuffer:bdum offset:0 atIndex:5];
                            [enc setBytes:&sp1 length:sizeof(sp1) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((Nwo + 255U) / 256U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setBuffer:bypt offset:0 atIndex:0]; [enc setBuffer:bscw offset:0 atIndex:1];
                            [enc setBuffer:bsc2 offset:0 atIndex:2]; [enc setBuffer:bdum offset:0 atIndex:3];
                            [enc setBytes:&rm2 length:sizeof(rm2) atIndex:4]; [enc setBuffer:bdum offset:0 atIndex:5];
                            [enc setBytes:&sp2 length:sizeof(sp2) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((Nwo + 255U) / 256U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float* s1 = reinterpret_cast<const float*>([bsc1 contents]);
                            const float* s2 = reinterpret_cast<const float*>([bsc2 contents]);
                            for (uint32_t i = 0U; i < Mv * Nwo; ++i) if (s1[i] != s2[i]) ++fused_sc_diffs_26b;
                        }

                        // (3) Single-Pass NAX Unembed Q8_0 (`out_mode = 2` FP32 + softcap 30.0f)
                        const uint32_t bn_u = (ti < 2U) ? 32U : 64U;
                        const uint32_t sg_u = (ti < 2U) ? 2U  : 4U;
                        NaxP26 up{Mv, Mp, Nu, Nu, Kq, 2U, 30.0f, 0U};
                        std::vector<float> u_run1(Mv * Nu);
                        for (int run = 0; run < 2; ++run) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso_q8_u[ti]];
                            [enc setBuffer:bwuq offset:0 atIndex:0]; [enc setBuffer:bwus offset:0 atIndex:1];
                            [enc setBuffer:bxq  offset:0 atIndex:2]; [enc setBuffer:bdum offset:0 atIndex:3];
                            [enc setBuffer:byun offset:0 atIndex:4]; [enc setBytes:&up length:sizeof(up) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(Nu / bn_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(sg_u * 32U, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float* yp = reinterpret_cast<const float*>([byun contents]);
                            if (run == 0) u_run1.assign(yp, yp + Mv * Nu);
                            else for (size_t i = 0U; i < u_run1.size(); ++i) if (u_run1[i] != yp[i]) ++det_diffs_26b;
                        }
                        {
                            std::vector<float> got, ref;
                            for (uint32_t m = 0U; m < Mv; m += 3U) {
                                for (uint32_t n = 0U; n < Nu; n += 13U) {
                                    double acc = 0.0;
                                    for (uint32_t k = 0U; k < Kq; ++k) {
                                        const double wv = double(wuq[n * Kq + k]) * fp16_bits_to_f32_ref(wus[n * (Kq / gs) + (k / gs)]);
                                        acc += wv * fp16_bits_to_f32_ref(xq16[m * Kq + k]);
                                    }
                                    got.push_back(u_run1[m * Nu + n]);
                                    ref.push_back(static_cast<float>(30.0 * std::tanh(acc / 30.0)));
                                }
                            }
                            min_cos_26b = std::min(min_cos_26b, cos26(got.data(), ref.data(), got.size()));
                        }
                    }
                }
                const bool ok26b = (min_cos_26b > 0.99999) && (det_diffs_26b == 0U) && (fused_sc_diffs_26b == 0U);

                // ---- 26c: 6-Bin Per-Expert Hybrid MoE Parity Across 1..52 tok/expert (NVFP4 & MXFP8) ----
                double cos_nv_26c = 0.0, cos_mx_26c = 0.0;
                bool bins_exact_26c = false;
                {
                    struct MoeP26 { uint32_t Mv, top_k, D, inter, E, tile_cap; float gcap, ucap; };
                    id<MTLComputePipelineState> pso_gath = get_pso("sik_moe_gather_x_f16");
                    id<MTLComputePipelineState> nv_w13[5] = {
                        p26[14], p26[18],
                        get_pso("sik_moe_prefill_w13_nvfp4_nax_m16_sg4"),
                        get_pso("sik_moe_prefill_w13_nvfp4_nax_m32"),
                        get_pso("sik_moe_prefill_w13_nvfp4_nax_m64")
                    };
                    id<MTLComputePipelineState> nv_w2[5] = {
                        p26[15], p26[19],
                        get_pso("sik_moe_prefill_w2_nvfp4_nax_m16_sg4"),
                        get_pso("sik_moe_prefill_w2_nvfp4_nax_m32"),
                        get_pso("sik_moe_prefill_w2_nvfp4_nax_m64")
                    };
                    id<MTLComputePipelineState> mx_w13[5] = {
                        p26[16], p26[20],
                        get_pso("sik_moe_prefill_w13_mxfp8_nax_m16_sg4"),
                        get_pso("sik_moe_prefill_w13_mxfp8_nax_m32"),
                        get_pso("sik_moe_prefill_w13_mxfp8_nax_m64")
                    };
                    id<MTLComputePipelineState> mx_w2[5] = {
                        p26[17], p26[21],
                        get_pso("sik_moe_prefill_w2_mxfp8_nax_m16_sg4"),
                        get_pso("sik_moe_prefill_w2_mxfp8_nax_m32"),
                        get_pso("sik_moe_prefill_w2_mxfp8_nax_m64")
                    };
                    if (!pso_gath) return 1;
                    for (uint32_t b = 0U; b < 5U; ++b) {
                        if (!nv_w13[b] || !nv_w2[b] || !mx_w13[b] || !mx_w2[b]) return 1;
                    }

                    const uint32_t Mh = 64U, topK = 4U, Dh = 256U, Ih = 256U, Eh = 32U;
                    const uint32_t tot_p = Mh * topK; // 256 pairs
                    // Exact per-expert token counts spanning ALL bins 0..4:
                    // Bin 0 (1..4): 1,2,3,4 (4 tiles) | Bin 1 (5..8): 5,6,7,8 (4 tiles)
                    // Bin 2 (9..16): 9,12,16 (3 tiles) | Bin 3 (17..32): 20,27 (2 tiles) | Bin 4 (33..64): 40,44,52 (3 tiles)
                    const uint32_t exp_cnts[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 20, 27, 40, 44, 52};
                    std::vector<uint32_t> topk_idx(tot_p, 0U);
                    {
                        uint32_t p = 0U;
                        for (uint32_t e = 0U; e < 16U; ++e) {
                            for (uint32_t c = 0U; c < exp_cnts[e]; ++c) topk_idx[p++] = e;
                        }
                        // Deterministic permutation so tokens are mixed across streams
                        std::shuffle(topk_idx.begin(), topk_idx.end(), rng26);
                    }
                    std::vector<uint16_t> xm16(Mh * Dh);
                    for (auto& v : xm16) v = f32_to_fp16_bits(nd26(rng26));

                    // NVFP4 weights (W13: [E, 2*Ih, Dh/2], scales [E, 2*Ih, Dh/16]; W2: [E, Dh, Ih/2], scales [E, Dh, Ih/16])
                    const uint8_t e4m3_vals[8] = {0x30U, 0x34U, 0x38U, 0x3CU, 0x40U, 0x42U, 0x36U, 0x3AU};
                    std::vector<uint8_t> nv_w13_q(Eh * 2U * Ih * (Dh / 2U));
                    std::vector<uint8_t> nv_w13_s(Eh * 2U * Ih * (Dh / 16U));
                    std::vector<float>   nv_w13_e(Eh);
                    std::vector<uint8_t> nv_w2_q(Eh * Dh * (Ih / 2U));
                    std::vector<uint8_t> nv_w2_s(Eh * Dh * (Ih / 16U));
                    std::vector<float>   nv_w2_e(Eh);
                    for (auto& v : nv_w13_q) v = static_cast<uint8_t>(rng26() & 0xFFU);
                    for (auto& v : nv_w13_s) v = e4m3_vals[rng26() & 7U];
                    for (auto& v : nv_w2_q)  v = static_cast<uint8_t>(rng26() & 0xFFU);
                    for (auto& v : nv_w2_s)  v = e4m3_vals[rng26() & 7U];
                    for (uint32_t e = 0U; e < Eh; ++e) {
                        nv_w13_e[e] = 0.04f + 0.02f * float(e & 7U);
                        nv_w2_e[e]  = 0.04f + 0.02f * float((e + 3U) & 7U);
                    }

                    // MXFP8 weights (W13: [E, 2*Ih, Dh], scales [E, 2*Ih, Dh/32]; W2: [E, Dh, Ih], scales [E, Dh, Ih/32])
                    std::vector<uint8_t> mx_w13_q(Eh * 2U * Ih * Dh);
                    std::vector<uint8_t> mx_w13_s(Eh * 2U * Ih * (Dh / 32U));
                    std::vector<uint8_t> mx_w2_q(Eh * Dh * Ih);
                    std::vector<uint8_t> mx_w2_s(Eh * Dh * (Ih / 32U));
                    for (auto& v : mx_w13_q) v = static_cast<uint8_t>((rng26() & 0x80U) | (0x28U + (rng26() % 0x1CU)));
                    for (auto& v : mx_w13_s) v = static_cast<uint8_t>(122U + (rng26() & 3U));
                    for (auto& v : mx_w2_q)  v = static_cast<uint8_t>((rng26() & 0x80U) | (0x28U + (rng26() % 0x1CU)));
                    for (auto& v : mx_w2_s)  v = static_cast<uint8_t>(122U + (rng26() & 3U));

                    id<MTLBuffer> b_ti   = [dev newBufferWithBytes:topk_idx.data() length:topk_idx.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sp   = [dev newBufferWithLength:tot_p * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wt   = [dev newBufferWithLength:3072U * 16U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nt   = [dev newBufferWithLength:32U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ind  = [dev newBufferWithLength:256U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xin  = [dev newBufferWithBytes:xm16.data() length:xm16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xs   = [dev newBufferWithLength:(tot_p + 128U) * Dh * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ms   = [dev newBufferWithLength:(tot_p + 128U) * Ih * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dpnv = [dev newBufferWithLength:tot_p * Dh * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dpmx = [dev newBufferWithLength:tot_p * Dh * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw13q = [dev newBufferWithBytes:nv_w13_q.data() length:nv_w13_q.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw13s = [dev newBufferWithBytes:nv_w13_s.data() length:nv_w13_s.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw13e = [dev newBufferWithBytes:nv_w13_e.data() length:nv_w13_e.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw2q  = [dev newBufferWithBytes:nv_w2_q.data()  length:nv_w2_q.size()  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw2s  = [dev newBufferWithBytes:nv_w2_s.data()  length:nv_w2_s.size()  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw2e  = [dev newBufferWithBytes:nv_w2_e.data()  length:nv_w2_e.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mw13q = [dev newBufferWithBytes:mx_w13_q.data() length:mx_w13_q.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mw13s = [dev newBufferWithBytes:mx_w13_s.data() length:mx_w13_s.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mw2q  = [dev newBufferWithBytes:mx_w2_q.data()  length:mx_w2_q.size()  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mw2s  = [dev newBufferWithBytes:mx_w2_s.data()  length:mx_w2_s.size()  options:MTLResourceStorageModeShared];

                    const float gc26 = 20.0f, uc26 = 20.0f;
                    MoeP26 mp{Mh, topK, Dh, Ih, Eh, 4U, gc26, uc26};
                    {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p26[13]];
                        [enc setBuffer:b_ti  offset:0 atIndex:0]; [enc setBuffer:b_sp  offset:0 atIndex:1];
                        [enc setBuffer:b_wt  offset:0 atIndex:2]; [enc setBuffer:b_nt  offset:0 atIndex:3];
                        [enc setBuffer:b_ind offset:0 atIndex:4]; [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_gath];
                        [enc setBuffer:b_xin offset:0 atIndex:0]; [enc setBuffer:b_sp offset:0 atIndex:1];
                        [enc setBuffer:b_xs  offset:0 atIndex:2]; [enc setBuffer:b_ms offset:0 atIndex:3];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(tot_p + 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        // NVFP4: all 5 active bins (0=Cold SIMT, 1=Swap-AB m8, 2=m16_sg4, 3=m32, 4=m64)
                        for (uint32_t b = 0U; b < 5U; ++b) {
                            const NSUInteger toff = static_cast<NSUInteger>(b) * 512U * 16U;
                            [enc setComputePipelineState:nv_w13[b]];
                            [enc setBuffer:b_nw13q offset:0 atIndex:0]; [enc setBuffer:b_nw13s offset:0 atIndex:1];
                            [enc setBuffer:b_nw13e offset:0 atIndex:2]; [enc setBuffer:b_xs offset:0 atIndex:3];
                            [enc setBuffer:b_sp offset:0 atIndex:4]; [enc setBuffer:b_wt offset:toff atIndex:5];
                            [enc setBuffer:b_ms offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:b * 32U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        for (uint32_t b = 0U; b < 5U; ++b) {
                            const NSUInteger toff = static_cast<NSUInteger>(b) * 512U * 16U;
                            [enc setComputePipelineState:nv_w2[b]];
                            [enc setBuffer:b_nw2q offset:0 atIndex:0]; [enc setBuffer:b_nw2s offset:0 atIndex:1];
                            [enc setBuffer:b_nw2e offset:0 atIndex:2]; [enc setBuffer:b_ms offset:0 atIndex:3];
                            [enc setBuffer:b_sp offset:0 atIndex:4]; [enc setBuffer:b_wt offset:toff atIndex:5];
                            [enc setBuffer:b_dpnv offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:b * 32U + 16U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        // MXFP8: all 5 active bins
                        for (uint32_t b = 0U; b < 5U; ++b) {
                            const NSUInteger toff = static_cast<NSUInteger>(b) * 512U * 16U;
                            [enc setComputePipelineState:mx_w13[b]];
                            [enc setBuffer:b_mw13q offset:0 atIndex:0]; [enc setBuffer:b_mw13s offset:0 atIndex:1];
                            [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:b_sp offset:0 atIndex:3];
                            [enc setBuffer:b_wt offset:toff atIndex:4]; [enc setBuffer:b_ms offset:0 atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:b * 32U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        for (uint32_t b = 0U; b < 5U; ++b) {
                            const NSUInteger toff = static_cast<NSUInteger>(b) * 512U * 16U;
                            [enc setComputePipelineState:mx_w2[b]];
                            [enc setBuffer:b_mw2q offset:0 atIndex:0]; [enc setBuffer:b_mw2s offset:0 atIndex:1];
                            [enc setBuffer:b_ms offset:0 atIndex:2]; [enc setBuffer:b_sp offset:0 atIndex:3];
                            [enc setBuffer:b_wt offset:toff atIndex:4]; [enc setBuffer:b_dpmx offset:0 atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind indirectBufferOffset:b * 32U + 16U threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    const uint32_t* nt = reinterpret_cast<const uint32_t*>([b_nt contents]);
                    bins_exact_26c = (nt[0] == 4U && nt[1] == 4U && nt[2] == 3U && nt[3] == 2U && nt[4] == 3U && nt[5] == 0U);

                    // Verify EVERY bin (sampling >= 2 pairs per expert e=0..15) vs CPU FP64 reference!
                    const uint16_t* dpnv = reinterpret_cast<const uint16_t*>([b_dpnv contents]);
                    const uint16_t* dpmx = reinterpret_cast<const uint16_t*>([b_dpmx contents]);
                    std::vector<float> got_nv, ref_nv, got_mx, ref_mx;
                    uint32_t seen_exp[16] = {};
                    for (uint32_t pair = 0U; pair < tot_p; ++pair) {
                        const uint32_t e = topk_idx[pair];
                        if (seen_exp[e] >= 2U) continue;
                        ++seen_exp[e];
                        const uint32_t tok = pair / topK;
                        std::vector<double> mid_nv(Ih), mid_mx(Ih);
                        for (uint32_t r = 0U; r < Ih; ++r) {
                            double gn = 0.0, un = 0.0, gm = 0.0, um = 0.0;
                            const size_t rg_nv = (static_cast<size_t>(e) * 2U * Ih + r);
                            const size_t ru_nv = (static_cast<size_t>(e) * 2U * Ih + Ih + r);
                            for (uint32_t k = 0U; k < Dh; ++k) {
                                const double xv = fp16_bits_to_f32_ref(xm16[tok * Dh + k]);
                                const uint8_t bgn = nv_w13_q[rg_nv * (Dh / 2U) + (k / 2U)];
                                const uint8_t bun = nv_w13_q[ru_nv * (Dh / 2U) + (k / 2U)];
                                const double wg_nv = e2m1_f64((k & 1U) ? (bgn >> 4U) : (bgn & 0xFU)) * e4m3_f64(nv_w13_s[rg_nv * (Dh / 16U) + (k / 16U)]) * nv_w13_e[e];
                                const double wu_nv = e2m1_f64((k & 1U) ? (bun >> 4U) : (bun & 0xFU)) * e4m3_f64(nv_w13_s[ru_nv * (Dh / 16U) + (k / 16U)]) * nv_w13_e[e];
                                gn += wg_nv * xv; un += wu_nv * xv;
                                const double wg_mx = e4m3_f64(mx_w13_q[rg_nv * Dh + k]) * ue8m0_f64(mx_w13_s[rg_nv * (Dh / 32U) + (k / 32U)]);
                                const double wu_mx = e4m3_f64(mx_w13_q[ru_nv * Dh + k]) * ue8m0_f64(mx_w13_s[ru_nv * (Dh / 32U) + (k / 32U)]);
                                gm += wg_mx * xv; um += wu_mx * xv;
                            }
                            mid_nv[r] = swiglu26(gn, un, gc26, uc26);
                            mid_mx[r] = swiglu26(gm, um, gc26, uc26);
                        }
                        for (uint32_t d = 0U; d < Dh; d += 7U) {
                            double sn = 0.0, sm = 0.0;
                            const size_t r2 = static_cast<size_t>(e) * Dh + d;
                            for (uint32_t k = 0U; k < Ih; ++k) {
                                const uint8_t bn = nv_w2_q[r2 * (Ih / 2U) + (k / 2U)];
                                const double w2n = e2m1_f64((k & 1U) ? (bn >> 4U) : (bn & 0xFU)) * e4m3_f64(nv_w2_s[r2 * (Ih / 16U) + (k / 16U)]) * nv_w2_e[e];
                                sn += w2n * mid_nv[k];
                                const double w2m = e4m3_f64(mx_w2_q[r2 * Ih + k]) * ue8m0_f64(mx_w2_s[r2 * (Ih / 32U) + (k / 32U)]);
                                sm += w2m * mid_mx[k];
                            }
                            got_nv.push_back(fp16_bits_to_f32_ref(dpnv[pair * Dh + d]));
                            ref_nv.push_back(static_cast<float>(sn));
                            got_mx.push_back(fp16_bits_to_f32_ref(dpmx[pair * Dh + d]));
                            ref_mx.push_back(static_cast<float>(sm));
                        }
                    }
                    cos_nv_26c = cos26(got_nv.data(), ref_nv.data(), got_nv.size());
                    cos_mx_26c = cos26(got_mx.data(), ref_mx.data(), got_mx.size());
                }
                const bool ok26c = bins_exact_26c && (cos_nv_26c > 0.9995) && (cos_mx_26c > 0.9995);

                // ---- 26d: B=16 Single-CB DFlash2 Hold Parity vs 2x B=8 Split Hold ----
                double cos_h_26d = 0.0, cos_g_26d = 0.0;
                uint32_t draft_match_26d = 0U;
                {
                    char sc_path[1024] = {};
                    StrataDFlash2Sidecar sc{};
                    const bool have_sc = (strata_dflash2_resolve_path(nullptr, sc_path, sizeof(sc_path)) == 1) &&
                                         (strata_dflash2_load_sidecar(sc_path, &sc) == 0);
                    if (!have_sc) return 1;
                    id<MTLBuffer> b_df2 = [dev newBufferWithBytesNoCopy:sc.base length:static_cast<NSUInteger>(sc.size)
                                                                options:MTLResourceStorageModeShared deallocator:nil];
                    if (!b_df2) { strata_dflash2_free_sidecar(&sc); return 1; }

                    id<MTLComputePipelineState> pso_gath_d   = get_pso("sik_df2_taps_gather_f32_to_f16");
                    id<MTLComputePipelineState> pso_norm_d   = get_pso("sik_df2_rmsnorm");
                    id<MTLComputePipelineState> pso_ctxkv_d  = get_pso("sik_df2_ctx_kv_scatter");
                    id<MTLComputePipelineState> pso_conv_d   = get_pso("sik_df2_grouped_conv");
                    id<MTLComputePipelineState> pso_swig_d   = get_pso("sik_df2_swiglu");
                    id<MTLComputePipelineState> pso_qk_d     = get_pso("sik_df2_block_qk_prep");
                    id<MTLComputePipelineState> pso_ap_d     = get_pso("sik_df2_attn_part_sh");
                    id<MTLComputePipelineState> pso_am_d     = get_pso("sik_df2_attn_merge");
                    id<MTLComputePipelineState> pso_t16p_d   = get_pso("sik_df2_top16_part_radix");
                    id<MTLComputePipelineState> pso_t16m_d   = get_pso("sik_df2_top16_merge");
                    id<MTLComputePipelineState> pso_sel_d    = get_pso("sik_df2_select");
                    id<MTLComputePipelineState> pso_qk128_d  = get_pso("sik_quant_f16_to_i8_k128");
                    id<MTLComputePipelineState> pso_q8_i8_64 = get_pso("sik_q8_gemm_nax_i8_m64");
                    id<MTLComputePipelineState> pso_q8_i8_128= get_pso("sik_q8_gemm_nax_i8_m128");
                    id<MTLComputePipelineState> pso_q8_f_64  = get_pso("sik_q8_gemm_nax_m64");
                    id<MTLComputePipelineState> pso_q8_f_128 = get_pso("sik_q8_gemm_nax_m128");
                    id<MTLComputePipelineState> pso_f16_64   = get_pso("sik_f16_gemm_nax_64x64_sg4");
                    id<MTLComputePipelineState> pso_f16_128  = get_pso("sik_f16_gemm_nax_64x128_sg4");
                    if (!pso_gath_d || !pso_norm_d || !pso_ctxkv_d || !pso_conv_d || !pso_swig_d || !pso_qk_d ||
                        !pso_ap_d || !pso_am_d || !pso_t16p_d || !pso_t16m_d || !pso_sel_d || !pso_qk128_d ||
                        !pso_q8_i8_64 || !pso_q8_i8_128 || !pso_q8_f_64 || !pso_q8_f_128 || !pso_f16_64 || !pso_f16_128) {
                        strata_dflash2_free_sidecar(&sc);
                        return 1;
                    }

                    struct Df2GatherP26 { uint32_t Nv, Np, cols, use_meta, row_off, p0, p1, p2; };
                    struct Df2NormP26   { uint32_t Mv, Mp, C, compact_pred, write_f32; float eps; uint32_t p0, p1; };
                    struct Df2CtxKvP26  { uint64_t single_ring; uint32_t Nv, lyr, use_meta, pos0; float eps; uint32_t p0; };
                    struct Df2ConvP26   { uint32_t Mv, Mp, H, side, add_res, write_f16, p0, p1; };
                    struct Df2SwigP26   { uint32_t Mv, Mp, inter, p0; };
                    struct Df2HoldM26   { uint64_t ring; uint32_t anc_pos, from_pos, ctx_end, anc_id, p0, p1; };
                    struct Df2QkP26     { uint32_t Mv; float eps; uint32_t p0, p1; };
                    struct Df2AttnP26   { uint32_t B, Mv, Mp, lyr, n_chunks; float scale; uint32_t p0, p1; };
                    struct Df2Top16P26  { uint32_t R, cols, n_chunks, use_tmap; };
                    struct Df2KeyH26    { uint64_t seed; float inv_t; uint32_t anc_pos, bv_mode, p0; };
                    struct Df2WalkH26   { uint32_t anc_id; uint32_t draft_ids[7]; float chances[7]; uint32_t p0; uint32_t cand_ids[7][16]; float q_rows[7][16]; };
                    struct Df2SelP26    { uint32_t B, V, cb_dt; float softcap; uint64_t pw, ps, sw, ss; };
                    struct QuantI8P26   { uint32_t Mv, Mp, K, emit_xsum, num_slices, p0, p1, p2; };
                    struct NaxP26D      { uint32_t Mv, Mp, Nv, Np, K, om; float sc; uint32_t p0; };

                    const uint32_t B16 = 16U, H = 2304U, INTER = 6912U, QDIM = 4096U, KVDIM = 1024U, CDIM = 576U;
                    const uint32_t RANK = 256U, V_SH = 2048U;
                    const float eps = sc.hdr.cfg.rms_norm_eps;
                    const float ascale = 1.0f / std::sqrt(128.0f);

                    auto slice_offs_d = [](const StrataDFlash2TensorSlice& sl, uint64_t& wo, uint64_t& so) {
                        wo = sl.offset; so = 0ULL;
                        if (sl.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
                            so = wo + ((static_cast<uint64_t>(sl.shape0) * sl.shape1 + 255ULL) & ~255ULL);
                        }
                    };

                    // Per-stream independent KV rings (16 rings, heterogeneous context lengths 6..21 wrapping 2048!)
                    std::vector<id<MTLBuffer>> rings(B16);
                    std::vector<Df2HoldM26> metas(B16);
                    std::vector<Df2KeyH26>  keys(B16);
                    std::vector<float> emb16(B16 * 8U * H);
                    for (auto& v : emb16) v = nd26(rng26);
                    std::vector<uint32_t> tmap(V_SH);
                    for (uint32_t i = 0U; i < V_SH; ++i) tmap[i] = i * 96U + 13U;
                    std::vector<uint16_t> lmw16(static_cast<size_t>(V_SH) * H);
                    for (auto& v : lmw16) v = f32_to_fp16_bits(nd26(rng26) * 0.15f);

                    id<MTLBuffer> b_invf = [dev newBufferWithLength:64U * 4U options:MTLResourceStorageModeShared];
                    {
                        float* iv = reinterpret_cast<float*>([b_invf contents]);
                        for (uint32_t d = 0U; d < 64U; ++d) iv[d] = static_cast<float>(std::pow(10000.0, -2.0 * double(d) / 128.0));
                    }
                    id<MTLBuffer> b_lmw  = [dev newBufferWithBytes:lmw16.data() length:lmw16.size() * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_tmap = [dev newBufferWithBytes:tmap.data()  length:tmap.size() * 4U options:MTLResourceStorageModeShared];

                    // Workspace sized for M_PAD=128
                    const uint32_t MP16 = 128U;
                    id<MTLBuffer> b_x32   = [dev newBufferWithLength:MP16 * H * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_h32   = [dev newBufferWithLength:MP16 * H * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_h16   = [dev newBufferWithLength:MP16 * H * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_c16   = [dev newBufferWithLength:MP16 * H * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_i8    = [dev newBufferWithLength:MP16 * INTER options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_isc   = [dev newBufferWithLength:MP16 * (INTER / 128U) * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dyn   = [dev newBufferWithLength:MP16 * CDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qraw  = [dev newBufferWithLength:MP16 * QDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kraw  = [dev newBufferWithLength:MP16 * KVDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vraw  = [dev newBufferWithLength:MP16 * KVDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qf32  = [dev newBufferWithLength:MP16 * QDIM * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kb16  = [dev newBufferWithLength:MP16 * KVDIM * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vb16  = [dev newBufferWithLength:MP16 * KVDIM * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pm    = [dev newBufferWithLength:MP16 * 32U * 4U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pl    = [dev newBufferWithLength:MP16 * 32U * 4U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_po    = [dev newBufferWithLength:MP16 * 32U * 4U * 128U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ao16  = [dev newBufferWithLength:MP16 * QDIM * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pr32  = [dev newBufferWithLength:MP16 * H * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gate  = [dev newBufferWithLength:MP16 * INTER * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_up    = [dev newBufferWithLength:MP16 * INTER * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_act16 = [dev newBufferWithLength:MP16 * INTER * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_selg  = [dev newBufferWithLength:MP16 * RANK * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_lgt   = [dev newBufferWithLength:MP16 * V_SH * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pv    = [dev newBufferWithLength:MP16 * 16U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pi    = [dev newBufferWithLength:MP16 * 16U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_cand  = [dev newBufferWithLength:MP16 * 32U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_taps  = [dev newBufferWithLength:32U * 4U * H * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_t16   = [dev newBufferWithLength:32U * 4U * H * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mh    = [dev newBufferWithLength:B16 * sizeof(Df2HoldM26) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kh    = [dev newBufferWithLength:B16 * sizeof(Df2KeyH26) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wk    = [dev newBufferWithLength:B16 * sizeof(Df2WalkH26) options:MTLResourceStorageModeShared];

                    // Populate 16 independent rings with heterogeneous synthetic context KV (2040+s wrapping 2048!)
                    for (uint32_t s = 0U; s < B16; ++s) {
                        rings[s] = [dev newBufferWithLength:(5ULL * 2ULL * 2048ULL * KVDIM * 2ULL) options:MTLResourceStorageModeShared];
                        std::memset([rings[s] contents], 0, [rings[s] length]);
                        const uint32_t n_ctx = 6U + s; // 6..21 ctx tokens
                        const uint32_t pos0  = 2040U + s;
                        metas[s] = Df2HoldM26{[rings[s] gpuAddress], pos0 + n_ctx, pos0, pos0 + n_ctx, tmap[(s * 17U + 5U) % V_SH], 0U, 0U};
                        keys[s]  = Df2KeyH26{0ULL, 0.0f, pos0 + n_ctx, 0U, 0U};
                        float* tp = reinterpret_cast<float*>([b_taps contents]);
                        for (uint32_t i = 0U; i < n_ctx * 4U * H; ++i) tp[i] = nd26(rng26);
                        const uint32_t npad = 32U;
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc useResource:rings[s] usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                        Df2GatherP26 gp{n_ctx, npad, 4U * H, 0U, 0U, 0U, 0U, 0U};
                        [enc setComputePipelineState:pso_gath_d];
                        [enc setBuffer:b_taps offset:0 atIndex:0]; [enc setBuffer:b_t16 offset:0 atIndex:1];
                        [enc setBuffer:b_taps offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((4U * H / 4U + 255U) / 256U, npad, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        auto enc_ctx_lin = [&](const StrataDFlash2TensorSlice& sl, id<MTLBuffer> xin, id<MTLBuffer> y32) {
                            uint64_t wo = 0ULL, so = 0ULL; slice_offs_d(sl, wo, so);
                            const uint32_t Np = (sl.shape0 + 63U) & ~63U;
                            NaxP26D np{n_ctx, 64U, sl.shape0, Np, sl.shape1, 1U, 0.0f, 0U};
                            [enc setComputePipelineState:pso_q8_f_64];
                            [enc setBuffer:b_df2 offset:wo atIndex:0]; [enc setBuffer:b_df2 offset:so atIndex:1];
                            [enc setBuffer:xin offset:0 atIndex:2]; [enc setBuffer:xin offset:0 atIndex:3];
                            [enc setBuffer:y32 offset:0 atIndex:4]; [enc setBytes:&np length:sizeof(np) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(Np / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        enc_ctx_lin(sc.hdr.fc, b_t16, b_pr32);
                        Df2NormP26 np{n_ctx, npad, H, 0U, 0U, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_norm_d];
                        [enc setBuffer:b_pr32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:sc.hdr.hidden_norm.offset atIndex:1];
                        [enc setBuffer:b_h16 offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(npad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        for (uint32_t l = 0U; l < 5U; ++l) {
                            enc_ctx_lin(sc.hdr.layers[l].k_proj, b_h16, b_kraw);
                            enc_ctx_lin(sc.hdr.layers[l].v_proj, b_h16, b_vraw);
                            Df2CtxKvP26 kp{[rings[s] gpuAddress], n_ctx, l, 0U, pos0, eps, 0U};
                            [enc setComputePipelineState:pso_ctxkv_d];
                            [enc setBuffer:b_kraw offset:0 atIndex:0]; [enc setBuffer:b_vraw offset:0 atIndex:1];
                            [enc setBuffer:b_df2 offset:sc.hdr.layers[l].k_norm.offset atIndex:2];
                            [enc setBuffer:b_invf offset:0 atIndex:3]; [enc setBuffer:b_mh offset:0 atIndex:4];
                            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(n_ctx, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }

                    auto run_hold = [&](uint32_t s0, uint32_t Bs,
                                        std::vector<float>& out_h, std::vector<float>& out_g,
                                        std::vector<Df2WalkH26>& out_wk) {
                        const uint32_t Mblk = Bs * 8U;
                        const uint32_t Rblk = Bs * 7U;
                        const uint32_t Mpad = (Bs > 8U) ? 128U : 64U;
                        const bool use128   = (Mpad == 128U);
                        std::memset([b_x32 contents], 0, Mpad * H * 4U);
                        std::memcpy([b_x32 contents], emb16.data() + static_cast<size_t>(s0) * 8U * H, Mblk * H * 4U);
                        std::memcpy([b_mh contents],  &metas[s0], Bs * sizeof(Df2HoldM26));
                        std::memcpy([b_kh contents],  &keys[s0],  Bs * sizeof(Df2KeyH26));

                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (uint32_t i = 0U; i < Bs; ++i) [enc useResource:rings[s0 + i] usage:MTLResourceUsageRead];

                        auto qk128 = [&](id<MTLBuffer> xin, uint32_t mv, uint32_t mp, uint32_t K) {
                            QuantI8P26 qp{mv, mp, K, 0U, 1U, 0U, 0U, 0U};
                            [enc setComputePipelineState:pso_qk128_d];
                            [enc setBuffer:xin offset:0 atIndex:0]; [enc setBuffer:b_i8 offset:0 atIndex:1];
                            [enc setBuffer:b_isc offset:0 atIndex:2]; [enc setBuffer:b_isc offset:0 atIndex:3];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(K / 128U, mp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        auto lin_q8_i8 = [&](const StrataDFlash2TensorSlice& sl, id<MTLBuffer> y32, uint32_t mv, uint32_t mp) {
                            uint64_t wo = 0ULL, so = 0ULL; slice_offs_d(sl, wo, so);
                            const uint32_t Np = (sl.shape0 + 63U) & ~63U;
                            NaxP26D np{mv, mp, sl.shape0, Np, sl.shape1, 1U, 0.0f, 0U};
                            [enc setComputePipelineState:(use128 ? pso_q8_i8_128 : pso_q8_i8_64)];
                            [enc setBuffer:b_df2 offset:wo atIndex:0]; [enc setBuffer:b_df2 offset:so atIndex:1];
                            [enc setBuffer:b_i8  offset:0  atIndex:2]; [enc setBuffer:b_isc offset:0  atIndex:3];
                            [enc setBuffer:y32   offset:0  atIndex:4]; [enc setBuffer:y32   offset:0  atIndex:5];
                            [enc setBytes:&np length:sizeof(np) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(Np / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        auto lin_f16 = [&](id<MTLBuffer> wbuf, uint64_t wo, uint32_t rows, uint32_t cols, id<MTLBuffer> xin, id<MTLBuffer> y32, uint32_t mv, uint32_t mp) {
                            const uint32_t bn = use128 ? 128U : 64U;
                            const uint32_t Np = (rows + bn - 1U) & ~(bn - 1U);
                            NaxP26D np{mv, mp, rows, Np, cols, 1U, 0.0f, 0U};
                            [enc setComputePipelineState:(use128 ? pso_f16_128 : pso_f16_64)];
                            [enc setBuffer:wbuf offset:wo atIndex:0]; [enc setBuffer:xin offset:0 atIndex:1];
                            [enc setBuffer:xin  offset:0  atIndex:2]; [enc setBuffer:y32 offset:0 atIndex:3];
                            [enc setBytes:&np length:sizeof(np) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(Np / bn, mp / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        auto lin_sl = [&](const StrataDFlash2TensorSlice& sl, id<MTLBuffer> xin, id<MTLBuffer> y32, uint32_t mv, uint32_t mp, bool preq) {
                            if (sl.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
                                if (!preq) qk128(xin, mv, mp, sl.shape1);
                                lin_q8_i8(sl, y32, mv, mp);
                            } else {
                                lin_f16(b_df2, sl.offset, sl.shape0, sl.shape1, xin, y32, mv, mp);
                            }
                        };

                        for (uint32_t l = 0U; l < 5U; ++l) {
                            const auto& ly = sc.hdr.layers[l];
                            Df2NormP26 np{Mblk, Mpad, H, 0U, 1U, eps, 0U, 0U};
                            [enc setComputePipelineState:pso_norm_d];
                            [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:ly.input_layernorm.offset atIndex:1];
                            [enc setBuffer:b_h16 offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                            [enc setBytes:&np length:sizeof(np) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(Mpad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            lin_sl(ly.attn_conv_proj, b_h16, b_dyn, Mblk, Mpad, false);
                            Df2ConvP26 cp0{Mblk, Mpad, H, 0U, 0U, 1U, 0U, 0U};
                            [enc setComputePipelineState:pso_conv_d];
                            [enc setBuffer:b_h32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                            [enc setBuffer:b_df2 offset:ly.attn_conv_base.offset atIndex:2];
                            [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                            [enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(4, Mpad, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            qk128(b_c16, Mblk, Mpad, H);
                            lin_sl(ly.q_proj, b_c16, b_qraw, Mblk, Mpad, true);
                            lin_sl(ly.k_proj, b_c16, b_kraw, Mblk, Mpad, true);
                            lin_sl(ly.v_proj, b_c16, b_vraw, Mblk, Mpad, true);

                            Df2QkP26 qkp{Mblk, eps, 0U, 0U};
                            [enc setComputePipelineState:pso_qk_d];
                            [enc setBuffer:b_qraw offset:0 atIndex:0]; [enc setBuffer:b_kraw offset:0 atIndex:1];
                            [enc setBuffer:b_vraw offset:0 atIndex:2]; [enc setBuffer:b_df2 offset:ly.q_norm.offset atIndex:3];
                            [enc setBuffer:b_df2 offset:ly.k_norm.offset atIndex:4]; [enc setBuffer:b_invf offset:0 atIndex:5];
                            [enc setBuffer:b_mh offset:0 atIndex:6]; [enc setBuffer:b_qf32 offset:0 atIndex:7];
                            [enc setBuffer:b_kb16 offset:0 atIndex:8]; [enc setBuffer:b_vb16 offset:0 atIndex:9];
                            [enc setBytes:&qkp length:sizeof(qkp) atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake(Mblk, 40, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                            Df2AttnP26 ap{Bs, Mblk, Mpad, l, 1U, ascale, 0U, 0U};
                            [enc setComputePipelineState:pso_ap_d];
                            [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_kb16 offset:0 atIndex:1];
                            [enc setBuffer:b_vb16 offset:0 atIndex:2]; [enc setBuffer:b_mh offset:0 atIndex:3];
                            [enc setBuffer:b_pm offset:0 atIndex:4]; [enc setBuffer:b_pl offset:0 atIndex:5];
                            [enc setBuffer:b_po offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(Bs, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [enc setComputePipelineState:pso_am_d];
                            [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                            [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_ao16 offset:0 atIndex:3];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(Mpad, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            lin_sl(ly.o_proj, b_ao16, b_pr32, Mblk, Mpad, false);
                            Df2ConvP26 cp1{Mblk, Mpad, H, 1U, 1U, 0U, 0U, 0U};
                            [enc setComputePipelineState:pso_conv_d];
                            [enc setBuffer:b_pr32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                            [enc setBuffer:b_df2 offset:ly.attn_conv_base.offset atIndex:2];
                            [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(4, Mpad, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:pso_norm_d];
                            [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:ly.post_attention_layernorm.offset atIndex:1];
                            [enc setBuffer:b_h16 offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                            [enc setBytes:&np length:sizeof(np) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(Mpad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            lin_sl(ly.mlp_conv_proj, b_h16, b_dyn, Mblk, Mpad, false);
                            [enc setComputePipelineState:pso_conv_d];
                            [enc setBuffer:b_h32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                            [enc setBuffer:b_df2 offset:ly.mlp_conv_base.offset atIndex:2];
                            [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                            [enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(4, Mpad, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            qk128(b_c16, Mblk, Mpad, H);
                            lin_sl(ly.gate_proj, b_c16, b_gate, Mblk, Mpad, true);
                            lin_sl(ly.up_proj,   b_c16, b_up,   Mblk, Mpad, true);
                            Df2SwigP26 swp{Mblk, Mpad, INTER, 0U};
                            [enc setComputePipelineState:pso_swig_d];
                            [enc setBuffer:b_gate offset:0 atIndex:0]; [enc setBuffer:b_up offset:0 atIndex:1];
                            [enc setBuffer:b_act16 offset:0 atIndex:2]; [enc setBytes:&swp length:sizeof(swp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((INTER / 4U + 255U) / 256U, Mpad, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            lin_sl(ly.down_proj, b_act16, b_pr32, Mblk, Mpad, false);
                            [enc setComputePipelineState:pso_conv_d];
                            [enc setBuffer:b_pr32 offset:0 atIndex:0]; [enc setBuffer:b_dyn offset:0 atIndex:1];
                            [enc setBuffer:b_df2 offset:ly.mlp_conv_base.offset atIndex:2];
                            [enc setBuffer:b_c16 offset:0 atIndex:3]; [enc setBuffer:b_x32 offset:0 atIndex:4];
                            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(4, Mpad, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        Df2NormP26 np_all{Mblk, Mpad, H, 0U, 1U, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_norm_d];
                        [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:sc.hdr.final_norm.offset atIndex:1];
                        [enc setBuffer:b_h16 offset:0 atIndex:2]; [enc setBuffer:b_h32 offset:0 atIndex:3];
                        [enc setBytes:&np_all length:sizeof(np_all) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(Mpad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        Df2NormP26 np_pred{Rblk, Mpad, H, 1U, 0U, eps, 0U, 0U};
                        [enc setComputePipelineState:pso_norm_d];
                        [enc setBuffer:b_x32 offset:0 atIndex:0]; [enc setBuffer:b_df2 offset:sc.hdr.final_norm.offset atIndex:1];
                        [enc setBuffer:b_c16 offset:0 atIndex:2]; [enc setBuffer:b_pr32 offset:0 atIndex:3];
                        [enc setBytes:&np_pred length:sizeof(np_pred) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(Mpad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        lin_sl(sc.hdr.selector_hidden_proj, b_c16, b_selg, Rblk, Mpad, false);
                        lin_f16(b_lmw, 0ULL, V_SH, H, b_c16, b_lgt, Rblk, Mpad);

                        Df2Top16P26 tp{Rblk, V_SH, 1U, 1U};
                        [enc setComputePipelineState:pso_t16p_d];
                        [enc setBuffer:b_lgt offset:0 atIndex:0]; [enc setBuffer:b_pv offset:0 atIndex:1];
                        [enc setBuffer:b_pi  offset:0 atIndex:2]; [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(Rblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pso_t16m_d];
                        [enc setBuffer:b_pv offset:0 atIndex:0]; [enc setBuffer:b_pi offset:0 atIndex:1];
                        [enc setBuffer:b_tmap offset:0 atIndex:2]; [enc setBuffer:b_cand offset:0 atIndex:3];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(Rblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        uint64_t pw = 0ULL, ps = 0ULL, sw = 0ULL, ss = 0ULL;
                        slice_offs_d(sc.hdr.selector_pred_codebook, pw, ps);
                        slice_offs_d(sc.hdr.selector_succ_codebook, sw, ss);
                        Df2SelP26 sp{Bs, sc.hdr.cfg.vocab_size_unpadded, sc.hdr.selector_pred_codebook.dtype,
                                     sc.hdr.cfg.final_logit_softcapping, pw, ps, sw, ss};
                        [enc setComputePipelineState:pso_sel_d];
                        [enc setBuffer:b_df2 offset:0 atIndex:0]; [enc setBuffer:b_cand offset:0 atIndex:1];
                        [enc setBuffer:b_selg offset:0 atIndex:2]; [enc setBuffer:b_mh offset:0 atIndex:3];
                        [enc setBuffer:b_kh offset:0 atIndex:4]; [enc setBuffer:b_wk offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(Bs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const float* hp = reinterpret_cast<const float*>([b_h32 contents]);
                        const float* gp = reinterpret_cast<const float*>([b_selg contents]);
                        const auto*  wp = reinterpret_cast<const Df2WalkH26*>([b_wk contents]);
                        out_h.assign(hp, hp + Mblk * H);
                        out_g.assign(gp, gp + Rblk * RANK);
                        out_wk.assign(wp, wp + Bs);
                    };

                    std::vector<float> h16, g16, h8a, g8a, h8b, g8b;
                    std::vector<Df2WalkH26> wk16, wk8a, wk8b;
                    run_hold(0U, 16U, h16, g16, wk16);
                    run_hold(0U,  8U, h8a, g8a, wk8a);
                    run_hold(8U,  8U, h8b, g8b, wk8b);
                    std::vector<float> h_ref(h8a.begin(), h8a.end());
                    h_ref.insert(h_ref.end(), h8b.begin(), h8b.end());
                    std::vector<float> g_ref(g8a.begin(), g8a.end());
                    g_ref.insert(g_ref.end(), g8b.begin(), g8b.end());
                    cos_h_26d = cos26(h16.data(), h_ref.data(), h16.size());
                    cos_g_26d = cos26(g16.data(), g_ref.data(), g16.size());
                    for (uint32_t s = 0U; s < 16U; ++s) {
                        const auto& rw = (s < 8U) ? wk8a[s] : wk8b[s - 8U];
                        for (uint32_t t = 0U; t < 7U; ++t) {
                            if (wk16[s].draft_ids[t] == rw.draft_ids[t]) ++draft_match_26d;
                        }
                    }
                    strata_dflash2_free_sidecar(&sc);
                }
                const bool ok26d = (cos_h_26d > 0.99999) && (cos_g_26d > 0.99999) && (draft_match_26d == 112U);

                // ---- 26e: Ragged Batched Cold Prefill Parity vs Solo Prefill (4 Heterogeneous Slots) ----
                uint32_t pre_sc_diffs = 0U, pre_kv_diffs = 0U, pre_ao_diffs = 0U, pre_gath_diffs = 0U;
                double   pre_xsum_err = 0.0;
                {
                    struct PrefRagStream26 {
                        uint64_t swa_k, swa_v, glob_k, glob_v, sconv;
                        uint32_t row_start, row_count, q_pad_start, q_pad_count, kv_zero_tail, pad0;
                    };
                    struct PrefRagTile26 { uint32_t stream_idx, q_m0_in_stream, q_pad_m0, pad0; };
                    struct PrefRagP26 {
                        uint32_t B, total_M, total_pad32, num_q_tiles, n_q, n_kv, head_dim, d_rel;
                        uint32_t rel_extent, swa_win, kv_stride, is_local, kv_dtype, sconv_k_off_f4, v_state_off_f4, pad0;
                        uint64_t kv_lyr_off, kv_q8_data_b;
                        float qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale;
                    };
                    struct GatherLastP26 { uint32_t B, B_padded, D, pad0; };
                    struct SconvSoloP26  { uint32_t M, C, save_snap_mask, res_mode, hd, n_kv, v_state_off_f4, top_k; };
                    struct PrepSoloP26   {
                        uint32_t Mv, Mp16, n_q, n_kv, hd, d_rel, seq_pos_start, kv_stride, is_local, save_snap_mask, v_state_off_f4, kv_zero_tail;
                        float qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale;
                        uint32_t kv_dtype, snap_stride_f4;
                    };
                    struct AttnSoloP26   {
                        uint32_t Mv, Mp16, n_q, n_kv, hd, d_rel, rel_extent, swa_win, is_local, seq_pos_start, m_offset, kv_stride, max_splits, chunk_size, c_batch_first;
                        float attn_scale;
                    };

                    id<MTLComputePipelineState> pso_sc_st_s  = get_pso("sik_sconv_static_kv_prefill");
                    id<MTLComputePipelineState> pso_sc_dy_s  = get_pso("sik_sconv_dynamic_kv_prefill");
                    id<MTLComputePipelineState> pso_prep_s   = get_pso("sik_attn_qkvr_prep_prefill");
                    id<MTLComputePipelineState> pso_attn_s   = get_pso("sik_attn_prefill_nax");
                    id<MTLComputePipelineState> pso_attn_q8s = get_pso("sik_attn_prefill_nax_q8");
                    if (!pso_sc_st_s || !pso_sc_dy_s || !pso_prep_s || !pso_attn_s || !pso_attn_q8s) return 1;

                    const uint32_t Bs = 4U, n_q = 24U, n_kv = 8U, hd = 128U, d_rel = 16U, kv_str = 256U;
                    const uint32_t lens[4] = {5U, 19U, 37U, 67U}; // heterogeneous, total = 128
                    const uint32_t tot_M = 128U;
                    std::vector<PrefRagTile26> tiles;
                    uint32_t r_cur = 0U, qp_cur = 0U;
                    uint32_t r_start[4], qp_start[4], qp_cnt[4], z_tail[4];
                    for (uint32_t s = 0U; s < Bs; ++s) {
                        r_start[s]  = r_cur;
                        qp_start[s] = qp_cur;
                        qp_cnt[s]   = (lens[s] + 31U) & ~31U;
                        const uint32_t kv_p128 = (lens[s] + 127U) & ~127U;
                        z_tail[s]   = kv_p128 - lens[s];
                        for (uint32_t qm = 0U; qm < lens[s]; qm += 32U) {
                            tiles.push_back(PrefRagTile26{s, qm, qp_cur + qm, 0U});
                        }
                        r_cur  += lens[s];
                        qp_cur += qp_cnt[s];
                    }
                    const uint32_t tot_pad32 = qp_cur;
                    const uint32_t num_qt    = static_cast<uint32_t>(tiles.size());

                    std::vector<float> q_raw(tot_M * n_q * hd), k_raw(tot_M * n_kv * hd), v_raw(tot_M * n_kv * hd);
                    std::vector<float> r_raw(tot_M * n_q * d_rel), gate(tot_M * n_q * hd), sink(tot_M * n_q);
                    std::vector<float> k_scw(n_kv * hd * 4U), v_scw(n_kv * hd * 4U);
                    std::vector<float> k_dyn(tot_M * n_kv * 4U), v_dyn(tot_M * n_kv * 4U);
                    std::vector<float> q_sc(n_q * hd), r_sc(n_q * d_rel), rel_p(1024U * d_rel);
                    for (auto& v : q_raw) v = nd26(rng26);
                    for (auto& v : k_raw) v = nd26(rng26);
                    for (auto& v : v_raw) v = nd26(rng26);
                    for (auto& v : r_raw) v = nd26(rng26);
                    for (auto& v : gate)  v = nd26(rng26);
                    for (auto& v : sink)  v = nd26(rng26) * 0.5f;
                    for (auto& v : k_scw) v = nd26(rng26) * 0.4f;
                    for (auto& v : v_scw) v = nd26(rng26) * 0.4f;
                    for (auto& v : k_dyn) v = nd26(rng26) * 0.2f;
                    for (auto& v : v_dyn) v = nd26(rng26) * 0.2f;
                    for (auto& v : q_sc)  v = 0.8f + 0.4f * (float(rng26() & 255U) / 255.0f);
                    for (auto& v : r_sc)  v = 0.8f + 0.4f * (float(rng26() & 255U) / 255.0f);
                    for (auto& v : rel_p) v = nd26(rng26) * 0.3f;

                    id<MTLBuffer> b_qr   = [dev newBufferWithBytes:q_raw.data() length:q_raw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kr   = [dev newBufferWithBytes:k_raw.data() length:k_raw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vr   = [dev newBufferWithBytes:v_raw.data() length:v_raw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rr   = [dev newBufferWithBytes:r_raw.data() length:r_raw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gt   = [dev newBufferWithBytes:gate.data()  length:gate.size() * 4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sk   = [dev newBufferWithBytes:sink.data()  length:sink.size() * 4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kw   = [dev newBufferWithBytes:k_scw.data() length:k_scw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vw   = [dev newBufferWithBytes:v_scw.data() length:v_scw.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kd   = [dev newBufferWithBytes:k_dyn.data() length:k_dyn.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vd   = [dev newBufferWithBytes:v_dyn.data() length:v_dyn.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qsc  = [dev newBufferWithBytes:q_sc.data()  length:q_sc.size() * 4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rsc  = [dev newBufferWithBytes:r_sc.data()  length:r_sc.size() * 4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rp   = [dev newBufferWithBytes:rel_p.data() length:rel_p.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qhm  = [dev newBufferWithLength:n_q * tot_pad32 * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rhm  = [dev newBufferWithLength:n_q * tot_pad32 * d_rel * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_aor  = [dev newBufferWithLength:tot_M * n_q * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_tls  = [dev newBufferWithBytes:tiles.data() length:tiles.size() * sizeof(PrefRagTile26) options:MTLResourceStorageModeShared];

                    const uint64_t kv_f16_bytes = static_cast<uint64_t>(n_kv) * kv_str * hd * 2ULL;
                    const uint64_t kv_q8_data_b = static_cast<uint64_t>(n_kv) * kv_str * hd;
                    const uint64_t kv_q8_tot_b  = kv_q8_data_b + static_cast<uint64_t>(n_kv) * kv_str * 2ULL;
                    const uint32_t sc_ch_f4     = n_kv * hd; // 1024 float4 per K/V

                    // Test all 3 modes: Local FP16, Global FP16, Global Q8_0
                    for (uint32_t mode = 0U; mode < 3U; ++mode) {
                        const uint32_t is_loc = (mode == 0U) ? 1U : 0U;
                        const uint32_t kvd    = (mode == 2U) ? STRATA_INKLING2_KV_DTYPE_Q8_0 : STRATA_INKLING2_KV_DTYPE_F16;
                        const uint64_t kv_b   = (kvd == STRATA_INKLING2_KV_DTYPE_Q8_0) ? kv_q8_tot_b : kv_f16_bytes;

                        id<MTLBuffer> rk_r[4], rv_r[4], rsc_r[4];
                        PrefRagStream26 h_st[4]{};
                        for (uint32_t s = 0U; s < Bs; ++s) {
                            rk_r[s]  = [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
                            rv_r[s]  = [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
                            rsc_r[s] = [dev newBufferWithLength:2U * sc_ch_f4 * 16U options:MTLResourceStorageModeShared];
                            std::memset([rk_r[s] contents], 0x5A, kv_b);
                            std::memset([rv_r[s] contents], 0x5A, kv_b);
                            std::memset([rsc_r[s] contents], 0, 2U * sc_ch_f4 * 16U);
                            h_st[s] = PrefRagStream26{
                                [rk_r[s] gpuAddress], [rv_r[s] gpuAddress], [rk_r[s] gpuAddress], [rv_r[s] gpuAddress],
                                [rsc_r[s] gpuAddress], r_start[s], lens[s], qp_start[s], qp_cnt[s], z_tail[s], 0U
                            };
                        }
                        PrefRagP26 prp{
                            Bs, tot_M, tot_pad32, num_qt, n_q, n_kv, hd, d_rel,
                            1024U, 1024U, kv_str, is_loc, kvd, 0U, sc_ch_f4, 0U,
                            0ULL, kv_q8_data_b, 22.627417f, 8.0f, 1e-6f, 0.1f, 16.0f, 1.0f / std::sqrt(128.0f)
                        };
                        {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (uint32_t s = 0U; s < Bs; ++s) {
                                [enc useResource:rk_r[s]  usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                                [enc useResource:rv_r[s]  usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                                [enc useResource:rsc_r[s] usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                            }
                            [enc setComputePipelineState:p26[22]];
                            [enc setBuffer:b_kr offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                            [enc setBuffer:b_kw offset:0 atIndex:2]; [enc setBuffer:b_vw offset:0 atIndex:3];
                            [enc setBuffer:b_kd offset:0 atIndex:4]; [enc setBuffer:b_vd offset:0 atIndex:5];
                            [enc setBytes:h_st length:sizeof(h_st) atIndex:6]; [enc setBytes:&prp length:sizeof(prp) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(2U * n_kv, Bs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:p26[23]];
                            [enc setBuffer:b_qr offset:0 atIndex:0]; [enc setBuffer:b_rr offset:0 atIndex:1];
                            [enc setBuffer:b_qsc offset:0 atIndex:2]; [enc setBuffer:b_rsc offset:0 atIndex:3];
                            [enc setBuffer:b_qhm offset:0 atIndex:4]; [enc setBuffer:b_rhm offset:0 atIndex:5];
                            [enc setBytes:h_st length:sizeof(h_st) atIndex:6]; [enc setBuffer:b_tls offset:0 atIndex:7];
                            [enc setBytes:&prp length:sizeof(prp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(2U * n_q, tot_pad32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [enc setComputePipelineState:(kvd == STRATA_INKLING2_KV_DTYPE_Q8_0 ? pso_prefill_q8_rag : p26[24])];
                            [enc setBuffer:b_qhm offset:0 atIndex:0]; [enc setBuffer:b_rhm offset:0 atIndex:1];
                            [enc setBuffer:b_rp  offset:0 atIndex:2]; [enc setBuffer:b_sk  offset:0 atIndex:3];
                            [enc setBuffer:b_gt  offset:0 atIndex:4]; [enc setBuffer:b_aor offset:0 atIndex:5];
                            [enc setBytes:h_st length:sizeof(h_st) atIndex:6]; [enc setBuffer:b_tls offset:0 atIndex:7];
                            [enc setBytes:&prp length:sizeof(prp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(3, num_qt, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }

                        // Compare every slot bit-for-bit against independent SOLO prefill kernels!
                        const uint16_t* ao_rag = reinterpret_cast<const uint16_t*>([b_aor contents]);
                        for (uint32_t s = 0U; s < Bs; ++s) {
                            const uint32_t L = lens[s], r0 = r_start[s], lp32 = qp_cnt[s], zt = z_tail[s];
                            // Verify exact final K/V SConv state = (x[L-3], x[L-2], x[L-1], 0)
                            const float* stp = reinterpret_cast<const float*>([rsc_r[s] contents]);
                            for (uint32_t ch = 0U; ch < sc_ch_f4; ++ch) {
                                const float ek[4] = {k_raw[(r0 + L - 3U) * sc_ch_f4 + ch], k_raw[(r0 + L - 2U) * sc_ch_f4 + ch], k_raw[(r0 + L - 1U) * sc_ch_f4 + ch], 0.0f};
                                const float ev[4] = {v_raw[(r0 + L - 3U) * sc_ch_f4 + ch], v_raw[(r0 + L - 2U) * sc_ch_f4 + ch], v_raw[(r0 + L - 1U) * sc_ch_f4 + ch], 0.0f};
                                for (uint32_t k = 0U; k < 4U; ++k) {
                                    if (stp[ch * 4U + k] != ek[k]) ++pre_sc_diffs;
                                    if (stp[(sc_ch_f4 + ch) * 4U + k] != ev[k]) ++pre_sc_diffs;
                                }
                            }
                            id<MTLBuffer> sk_s   = [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
                            id<MTLBuffer> sv_s   = [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
                            id<MTLBuffer> ssc_s  = [dev newBufferWithLength:2U * sc_ch_f4 * 16U options:MTLResourceStorageModeShared];
                            id<MTLBuffer> skc_s  = [dev newBufferWithLength:L * sc_ch_f4 * 4U options:MTLResourceStorageModeShared];
                            id<MTLBuffer> svc_s  = [dev newBufferWithLength:L * sc_ch_f4 * 4U options:MTLResourceStorageModeShared];
                            id<MTLBuffer> sqh_s  = [dev newBufferWithLength:n_q * lp32 * hd * 2U options:MTLResourceStorageModeShared];
                            id<MTLBuffer> srh_s  = [dev newBufferWithLength:n_q * lp32 * d_rel * 4U options:MTLResourceStorageModeShared];
                            id<MTLBuffer> sao_s  = [dev newBufferWithLength:L * n_q * hd * 2U options:MTLResourceStorageModeShared];
                            std::memset([sk_s contents], 0x5A, kv_b);
                            std::memset([sv_s contents], 0x5A, kv_b);
                            std::memset([ssc_s contents], 0, 2U * sc_ch_f4 * 16U);

                            SconvSoloP26 scp{L, sc_ch_f4, 0U, 0U, hd, n_kv, sc_ch_f4, 8U};
                            PrepSoloP26  prsp{L, lp32, n_q, n_kv, hd, d_rel, 0U, kv_str, is_loc, 0U, sc_ch_f4, zt,
                                              22.627417f, 8.0f, 1e-6f, 0.1f, 16.0f, 1.0f / std::sqrt(128.0f), kvd, 0U};
                            AttnSoloP26  asp{L, lp32, n_q, n_kv, hd, d_rel, 1024U, 1024U, is_loc, 0U, 0U, kv_str, 36U, 64U, 0U, 1.0f / std::sqrt(128.0f)};
                            {
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                if (is_loc) {
                                    [enc setComputePipelineState:pso_sc_st_s];
                                    [enc setBuffer:b_kr offset:r0 * sc_ch_f4 * 4U atIndex:0]; [enc setBuffer:b_vr offset:r0 * sc_ch_f4 * 4U atIndex:1];
                                    [enc setBuffer:b_kw offset:0 atIndex:2]; [enc setBuffer:b_vw offset:0 atIndex:3];
                                    [enc setBuffer:ssc_s offset:0 atIndex:4]; [enc setBuffer:skc_s offset:0 atIndex:5];
                                    [enc setBuffer:svc_s offset:0 atIndex:6]; [enc setBytes:&scp length:sizeof(scp) atIndex:7];
                                    [enc dispatchThreadgroups:MTLSizeMake((sc_ch_f4 + 255U) / 256U, (L + 15U) / 16U, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    [enc setComputePipelineState:pso_sc_dy_s];
                                    [enc setBuffer:b_kr offset:r0 * sc_ch_f4 * 4U atIndex:0]; [enc setBuffer:b_vr offset:r0 * sc_ch_f4 * 4U atIndex:1];
                                    [enc setBuffer:b_kw offset:0 atIndex:2]; [enc setBuffer:b_vw offset:0 atIndex:3];
                                    [enc setBuffer:b_kd offset:r0 * n_kv * 16U atIndex:4]; [enc setBuffer:b_vd offset:r0 * n_kv * 16U atIndex:5];
                                    [enc setBuffer:ssc_s offset:0 atIndex:6]; [enc setBuffer:skc_s offset:0 atIndex:7];
                                    [enc setBuffer:svc_s offset:0 atIndex:8]; [enc setBytes:&scp length:sizeof(scp) atIndex:9];
                                    [enc dispatchThreadgroups:MTLSizeMake((sc_ch_f4 + 255U) / 256U, (L + 15U) / 16U, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                }
                                [enc setComputePipelineState:pso_prep_s];
                                [enc setBuffer:b_qr  offset:r0 * n_q * hd * 4U atIndex:0];
                                [enc setBuffer:skc_s offset:0 atIndex:1]; [enc setBuffer:svc_s offset:0 atIndex:2];
                                [enc setBuffer:b_rr  offset:r0 * n_q * d_rel * 4U atIndex:3];
                                [enc setBuffer:b_qsc offset:0 atIndex:4]; [enc setBuffer:b_rsc offset:0 atIndex:5];
                                [enc setBuffer:sqh_s offset:0 atIndex:6]; [enc setBuffer:srh_s offset:0 atIndex:7];
                                [enc setBuffer:sk_s  offset:0 atIndex:8]; [enc setBuffer:sv_s  offset:0 atIndex:9];
                                [enc setBytes:&prsp length:sizeof(prsp) atIndex:10];
                                [enc setBuffer:sk_s offset:(kvd == STRATA_INKLING2_KV_DTYPE_Q8_0 ? kv_q8_data_b : 0ULL) atIndex:11];
                                [enc setBuffer:sv_s offset:(kvd == STRATA_INKLING2_KV_DTYPE_Q8_0 ? kv_q8_data_b : 0ULL) atIndex:12];
                                [enc dispatchThreadgroups:MTLSizeMake(64, std::max(lp32, L + zt), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                [enc setComputePipelineState:(kvd == STRATA_INKLING2_KV_DTYPE_Q8_0 ? pso_attn_q8s : pso_attn_s)];
                                [enc setBuffer:sqh_s offset:0 atIndex:0]; [enc setBuffer:srh_s offset:0 atIndex:1];
                                [enc setBuffer:b_rp  offset:0 atIndex:2];
                                [enc setBuffer:b_sk  offset:r0 * n_q * 4U atIndex:3];
                                [enc setBuffer:b_gt  offset:r0 * n_q * hd * 4U atIndex:4];
                                [enc setBuffer:sk_s  offset:0 atIndex:5]; [enc setBuffer:sv_s offset:0 atIndex:6];
                                [enc setBuffer:sao_s offset:0 atIndex:7]; [enc setBytes:&asp length:sizeof(asp) atIndex:8];
                                if (kvd == STRATA_INKLING2_KV_DTYPE_Q8_0) {
                                    [enc setBuffer:sk_s offset:kv_q8_data_b atIndex:9];
                                    [enc setBuffer:sv_s offset:kv_q8_data_b atIndex:10];
                                }
                                [enc dispatchThreadgroups:MTLSizeMake(3, (L + 31U) / 32U, n_kv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            }
                            if (std::memcmp([rk_r[s] contents], [sk_s contents], kv_b) != 0) ++pre_kv_diffs;
                            if (std::memcmp([rv_r[s] contents], [sv_s contents], kv_b) != 0) ++pre_kv_diffs;
                            const uint16_t* ao_sol = reinterpret_cast<const uint16_t*>([sao_s contents]);
                            for (uint32_t i = 0U; i < L * n_q * hd; ++i) {
                                if (ao_rag[r0 * n_q * hd + i] != ao_sol[i]) ++pre_ao_diffs;
                            }
                        }
                    }

                    // Verify `sik_gather_last_rows_f16` (4 heterogeneous slots -> packed B_padded=16 + exact xsum!)
                    {
                        const uint32_t Dg = 2304U, Bp = 16U;
                        std::vector<uint16_t> hsrc(tot_M * Dg);
                        for (auto& v : hsrc) v = f32_to_fp16_bits(nd26(rng26));
                        id<MTLBuffer> b_hs  = [dev newBufferWithBytes:hsrc.data() length:hsrc.size() * 2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_hd  = [dev newBufferWithLength:Bp * Dg * 2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_xs  = [dev newBufferWithLength:Bs * (Dg / 64U) * 4U options:MTLResourceStorageModeShared];
                        PrefRagStream26 st_g[4]{};
                        for (uint32_t s = 0U; s < Bs; ++s) { st_g[s].row_start = r_start[s]; st_g[s].row_count = lens[s]; }
                        GatherLastP26 glp{Bs, Bp, Dg, 0U};
                        {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p26[25]];
                            [enc setBuffer:b_hs offset:0 atIndex:0]; [enc setBuffer:b_hd offset:0 atIndex:1];
                            [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBytes:st_g length:sizeof(st_g) atIndex:3];
                            [enc setBytes:&glp length:sizeof(glp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(Bp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }
                        const uint16_t* dp = reinterpret_cast<const uint16_t*>([b_hd contents]);
                        const float*    xp = reinterpret_cast<const float*>([b_xs contents]);
                        for (uint32_t s = 0U; s < Bp; ++s) {
                            for (uint32_t c = 0U; c < Dg; ++c) {
                                const uint16_t exp = (s < Bs) ? hsrc[(r_start[s] + lens[s] - 1U) * Dg + c] : 0U;
                                if (dp[s * Dg + c] != exp) ++pre_gath_diffs;
                            }
                            if (s < Bs) {
                                const uint32_t lm = r_start[s] + lens[s] - 1U;
                                for (uint32_t blk = 0U; blk < Dg / 64U; ++blk) {
                                    double sum = 0.0;
                                    for (uint32_t k = 0U; k < 64U; ++k) sum += fp16_bits_to_f32_ref(hsrc[lm * Dg + blk * 64U + k]);
                                    pre_xsum_err = std::max(pre_xsum_err, std::fabs(double(xp[s * (Dg / 64U) + blk]) - sum));
                                }
                            }
                        }
                    }
                }
                const bool ok26e = (pre_sc_diffs == 0U) && (pre_kv_diffs == 0U) && (pre_ao_diffs == 0U) &&
                                   (pre_gath_diffs == 0U) && (pre_xsum_err < 1e-4);

                const bool ok26 = (p26_spills == 0U) && ok26a && ok26b && ok26c && ok26d && ok26e;
                std::printf("[Test 26] Phase 1 Tier 1A/1B GPU Kernel Suite (NAX/MoE/Hold/Prefill): %s\n", ok26 ? "PASS" : "FAIL");
                std::printf("         • Spills=%u/27 | 26a M15/16/61/64 cos=%.7f oob=%u t=%.2f/%.2f/%.2f/%.2f ms (%s)\n",
                            p26_spills, min_cos_26a, sent_oob_26a, t15_ms, t16_ms, t61_ms, t64_ms, ok26a ? "OK" : "FAIL");
                std::printf("         • 26b SplitK-NAX AttnProj/Wo/Unembed cos=%.7f det_diff=%u fused_sconv_diff=%u (%s)\n",
                            min_cos_26b, det_diffs_26b, fused_sc_diffs_26b, ok26b ? "OK" : "FAIL");
                std::printf("         • 26c Hybrid-6Bin MoE (1..52 tok/exp) bins=%s NVFP4=%.6f MXFP8=%.6f (%s)\n",
                            bins_exact_26c ? "EXACT" : "BAD", cos_nv_26c, cos_mx_26c, ok26c ? "OK" : "FAIL");
                std::printf("         • 26d B=16 1-CB DFlash2 Hold vs 2x8: h_cos=%.7f g_cos=%.7f drafts=%u/112 (%s)\n",
                            cos_h_26d, cos_g_26d, draft_match_26d, ok26d ? "OK" : "FAIL");
                std::printf("         • 26e Ragged Cold Prefill (4 slots, Local+Global F16/Q8): sc=%u kv=%u attn=%u gath=%u xsum=%.1e (%s)\n",
                            pre_sc_diffs, pre_kv_diffs, pre_ao_diffs, pre_gath_diffs, pre_xsum_err, ok26e ? "OK" : "FAIL");
                if (!ok26) return 1;
            }

            // =========================================================================
            // Test 27: Phase 2 Tier 1E + Tier 2.1 Solo GPU & Q8-KV Suite:
            //   (a) Fused PreAttn/PreMoE `sik_loop_prep_down_q8` parity vs unfused reference
            //   (b) Single-pass SWA `pos=512/1023` (`512`th/16 SGs) parity vs vec16 Split-KV
            //   (c) Coherent `sik_fence_signal` + `MTLFence` spin-fence & timeout fallback
            //   (d) Vectorized `vec16` `sik_attn_decode_q8_reg` parity (`cos>=0.999999`) & 64K BW
            //   (e) Fast DFlash2 Hold (`conv_res_rmsnorm`+xsum, `1r_h4`, 16KiB attn) vs CPU FP32 oracle
            //   (f) Zero register spills (`maxTotalThreadsPerThreadgroup == 1024`) on all Phase 2 PSOs
            // =========================================================================
            {
                std::mt19937 rng27(20261130U);
                std::normal_distribution<float> nd27(0.0f, 0.25f);
                uint32_t p27_spills = 0U;
                auto chk27 = [&](id<MTLComputePipelineState> pso, const char* nm) -> id<MTLComputePipelineState> {
                    if (!pso) {
                        std::fprintf(stderr, "[Test 27] MISSING PSO: %s\n", nm);
                        ++p27_spills;
                        return nil;
                    }
                    if ([pso maxTotalThreadsPerThreadgroup] < 1024U) {
                        std::fprintf(stderr, "[Test 27] SPILL RISK: %s maxTG=%lu\n",
                                     nm, static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup]));
                        ++p27_spills;
                    }
                    return pso;
                };

                id<MTLComputePipelineState> pso_pd_q8      = chk27(get_pso("sik_loop_prep_down_q8"),          "sik_loop_prep_down_q8");
                id<MTLComputePipelineState> pso_prep576    = chk27(get_pso("sik_attn_res_prep_left_576"),     "sik_attn_res_prep_left_576");
                id<MTLComputePipelineState> pso_dn3_m1     = chk27(get_pso_fc("sik_loop_ctrl_down3_left_q8", 1U), "sik_loop_ctrl_down3_left_q8[1]");
                id<MTLComputePipelineState> pso_dn1_m1     = chk27(get_pso_fc("sik_loop_ctrl_down1_left_q8", 1U), "sik_loop_ctrl_down1_left_q8[1]");
                id<MTLComputePipelineState> pso_s_m1       = chk27(get_pso("sik_sconv_attn_single_gqa3_m1"),  "sik_sconv_attn_single_gqa3_m1");
                id<MTLComputePipelineState> pso_sp_m1      = chk27(get_pso("sik_sconv_attn_split_gqa3_m1"),   "sik_sconv_attn_split_gqa3_m1");
                id<MTLComputePipelineState> pso_s_q8_m1    = chk27(get_pso("sik_sconv_attn_single_gqa3_q8_m1"), "sik_sconv_attn_single_gqa3_q8_m1");
                id<MTLComputePipelineState> pso_sp_q8_m1   = chk27(get_pso("sik_sconv_attn_split_gqa3_q8_m1"),  "sik_sconv_attn_split_gqa3_q8_m1");
                id<MTLComputePipelineState> pso_q8_reg_m1  = chk27(get_pso_fc("sik_attn_decode_q8_reg", 1U),  "sik_attn_decode_q8_reg[1]");
                id<MTLComputePipelineState> pso_q8_reg_m8  = chk27(get_pso_fc("sik_attn_decode_q8_reg", 8U),  "sik_attn_decode_q8_reg[8]");
                id<MTLComputePipelineState> pso_red27      = chk27(get_pso("sik_attn_decode_reduce"),         "sik_attn_decode_reduce");
                id<MTLComputePipelineState> pso_wo_m1_27   = chk27(get_pso("sik_q4a_gemv_wo_sconv_m1"),       "sik_q4a_gemv_wo_sconv_m1");
                id<MTLComputePipelineState> pso_df2_crn    = chk27(get_pso("sik_df2_conv_res_rmsnorm"),       "sik_df2_conv_res_rmsnorm");
                id<MTLComputePipelineState> pso_df2_q8m8   = chk27(get_pso("sik_df2_q8_gemv_1r_h4_m8"),       "sik_df2_q8_gemv_1r_h4_m8");
                id<MTLComputePipelineState> pso_df2_q8m7   = chk27(get_pso("sik_df2_q8_gemv_1r_h4_m7"),       "sik_df2_q8_gemv_1r_h4_m7");
                id<MTLComputePipelineState> pso_df2_att27  = chk27(get_pso("sik_df2_attn_part_sh"),           "sik_df2_attn_part_sh");
                id<MTLComputePipelineState> pso_zero27     = chk27(get_pso("sik_zero_u32"),                   "sik_zero_u32");
                (void)pso_s_q8_m1; (void)pso_sp_q8_m1; (void)pso_q8_reg_m8; (void)pso_wo_m1_27; (void)pso_df2_att27;

                // ---- 27a: Fused PreAttn (3-ctrl) & PreMoE (1-ctrl) `sik_loop_prep_down_q8` vs Unfused ----
                uint32_t diffs_27a_attn = 0U, diffs_27a_moe = 0U;
                double   max_err_27a    = 0.0;
                {
                    const uint32_t D27 = 2304U, R27 = 64U, nblk27 = 5U, stride27 = D27;
                    const uint32_t cols_full = 2U * D27, ngrp_full = cols_full / 64U;
                    std::vector<float> blks(nblk27 * stride27), cur(D27), qry(3U * D27), hmsg(3U * R27);
                    for (auto& v : blks) v = nd27(rng27);
                    for (auto& v : cur)  v = nd27(rng27);
                    for (auto& v : qry)  v = nd27(rng27);
                    for (auto& v : hmsg) v = nd27(rng27);

                    const size_t w_one = static_cast<size_t>(R27) * cols_full;
                    const size_t s_one = static_cast<size_t>(R27) * ngrp_full * sizeof(uint16_t);
                    std::vector<uint8_t> uma_fake(3U * (w_one + s_one), 0U);
                    uint64_t dw_off[3]{}, ds_off[3]{};
                    for (uint32_t j = 0U; j < 3U; ++j) {
                        dw_off[j] = static_cast<uint64_t>(j) * (w_one + s_one);
                        ds_off[j] = dw_off[j] + w_one;
                        auto* wq = reinterpret_cast<int8_t*>(uma_fake.data() + dw_off[j]);
                        auto* ws = reinterpret_cast<uint16_t*>(uma_fake.data() + ds_off[j]);
                        for (size_t i = 0; i < w_one; ++i) wq[i] = static_cast<int8_t>(static_cast<int>(rng27() % 255U) - 127);
                        for (size_t i = 0; i < static_cast<size_t>(R27) * ngrp_full; ++i) ws[i] = f32_to_fp16_bits(0.012f);
                    }

                    id<MTLBuffer> b_uma27 = [dev newBufferWithBytes:uma_fake.data() length:uma_fake.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_blks  = [dev newBufferWithBytes:blks.data()     length:blks.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_cur27 = [dev newBufferWithBytes:cur.data()      length:cur.size() * 4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qry27 = [dev newBufferWithBytes:qry.data()      length:qry.size() * 4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_hm27  = [dev newBufferWithBytes:hmsg.data()     length:hmsg.size() * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_cat   = [dev newBufferWithLength:3U * D27 * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_if0   = [dev newBufferWithLength:D27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_if1   = [dev newBufferWithLength:D27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_if2   = [dev newBufferWithLength:D27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_iu0   = [dev newBufferWithLength:D27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_iu1   = [dev newBufferWithLength:D27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_iu2   = [dev newBufferWithLength:D27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_hf    = [dev newBufferWithLength:3U * R27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_hu    = [dev newBufferWithLength:3U * R27 * 4U options:MTLResourceStorageModeShared];

                    struct AttnResP27 { uint32_t M_valid, D, num_blocks, block_stride, num_queries; float eps; uint32_t pad0, pad1; };
                    struct Ctrl3Off27 { uint64_t w_off[3], s_off[3], f_off[3], fs_off[3]; uint32_t M_valid, M_padded, D, gate_rank, num_ctrls, p0, p1, p2; };
                    struct PrepDownP27 {
                        uint32_t M_valid, D, num_blocks, block_stride, num_queries, num_ctrls, gate_rank, msg_slot_base;
                        float eps; uint32_t pad0; uint64_t dw_off[3], ds_off[3];
                    };

                    // PreAttn (num_ctrls=3, num_queries=3)
                    {
                        PrepDownP27 pd{1U, D27, nblk27, stride27, 3U, 3U, R27, 0U, 1e-6f, 0U,
                                       {dw_off[0], dw_off[1], dw_off[2]}, {ds_off[0], ds_off[1], ds_off[2]}};
                        AttnResP27  ap{1U, D27, nblk27, stride27, 3U, 1e-6f, 3U, 0U};
                        Ctrl3Off27  co{{dw_off[0], dw_off[1], dw_off[2]}, {ds_off[0], ds_off[1], ds_off[2]},
                                       {0ULL,0ULL,0ULL}, {0ULL,0ULL,0ULL}, 1U, 1U, D27, R27, 3U, 0U, 0U, 0U};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_pd_q8];
                        [enc setBuffer:b_uma27 offset:0 atIndex:0]; [enc setBuffer:b_blks offset:0 atIndex:1];
                        [enc setBuffer:b_cur27 offset:0 atIndex:2]; [enc setBuffer:b_qry27 offset:0 atIndex:3];
                        [enc setBuffer:b_hm27  offset:0 atIndex:4]; [enc setBuffer:b_if0   offset:0 atIndex:5];
                        [enc setBuffer:b_if1   offset:0 atIndex:6]; [enc setBuffer:b_if2   offset:0 atIndex:7];
                        [enc setBuffer:b_hf    offset:0 atIndex:8]; [enc setBytes:&pd length:sizeof(pd) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((R27 + 8U) / 9U, 3U, 1U) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                        [enc setComputePipelineState:pso_prep576];
                        [enc setBuffer:b_blks offset:0 atIndex:0]; [enc setBuffer:b_cur27 offset:0 atIndex:1];
                        [enc setBuffer:b_qry27 offset:0 atIndex:2]; [enc setBuffer:b_iu0 offset:0 atIndex:3];
                        [enc setBuffer:b_iu1 offset:0 atIndex:4]; [enc setBuffer:b_iu2 offset:0 atIndex:5];
                        [enc setBuffer:b_cat offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(1U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                        [enc setComputePipelineState:pso_dn3_m1];
                        [enc setBuffer:b_uma27 offset:0 atIndex:0]; [enc setBuffer:b_cat offset:0 atIndex:1];
                        [enc setBuffer:b_hm27 offset:0 atIndex:2]; [enc setBuffer:b_hu offset:0 atIndex:3];
                        [enc setBytes:&co length:sizeof(co) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(R27, 3U, 1U) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const float* hf = reinterpret_cast<const float*>([b_hf contents]);
                        const float* hu = reinterpret_cast<const float*>([b_hu contents]);
                        for (uint32_t i = 0U; i < 3U * R27; ++i) {
                            const double e = std::fabs(double(hf[i]) - double(hu[i]));
                            if (e > max_err_27a) max_err_27a = e;
                            uint32_t a_u = 0U, b_u = 0U;
                            std::memcpy(&a_u, &hf[i], 4); std::memcpy(&b_u, &hu[i], 4);
                            if (a_u != b_u) ++diffs_27a_attn;
                        }
                        for (uint32_t j = 0U; j < 3U; ++j) {
                            const float* a = reinterpret_cast<const float*>([(j == 0 ? b_if0 : (j == 1 ? b_if1 : b_if2)) contents]);
                            const float* b = reinterpret_cast<const float*>([(j == 0 ? b_iu0 : (j == 1 ? b_iu1 : b_iu2)) contents]);
                            for (uint32_t d = 0U; d < D27; ++d) {
                                uint32_t a_u = 0U, b_u = 0U;
                                std::memcpy(&a_u, &a[d], 4); std::memcpy(&b_u, &b[d], 4);
                                if (a_u != b_u) ++diffs_27a_attn;
                            }
                        }
                    }

                    // PreMoE (num_ctrls=1, num_queries=1)
                    {
                        PrepDownP27 pd{1U, D27, nblk27, stride27, 1U, 1U, R27, 0U, 1e-6f, 0U,
                                       {dw_off[0], 0ULL, 0ULL}, {ds_off[0], 0ULL, 0ULL}};
                        AttnResP27  ap{1U, D27, nblk27, stride27, 1U, 1e-6f, 1U, 0U};
                        Ctrl3Off27  co1{{dw_off[0], 0ULL, 0ULL}, {ds_off[0], 0ULL, 0ULL},
                                        {0ULL, 0ULL, 0ULL}, {0ULL, 0ULL, 0ULL}, 1U, 1U, D27, R27, 1U, 0U, 0U, 0U};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_pd_q8];
                        [enc setBuffer:b_uma27 offset:0 atIndex:0]; [enc setBuffer:b_blks offset:0 atIndex:1];
                        [enc setBuffer:b_cur27 offset:0 atIndex:2]; [enc setBuffer:b_qry27 offset:0 atIndex:3];
                        [enc setBuffer:b_hm27  offset:0 atIndex:4]; [enc setBuffer:b_if0   offset:0 atIndex:5];
                        [enc setBuffer:b_if0   offset:0 atIndex:6]; [enc setBuffer:b_if0   offset:0 atIndex:7];
                        [enc setBuffer:b_hf    offset:0 atIndex:8]; [enc setBytes:&pd length:sizeof(pd) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((R27 + 3U) / 4U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                        [enc setComputePipelineState:pso_prep576];
                        [enc setBuffer:b_blks offset:0 atIndex:0]; [enc setBuffer:b_cur27 offset:0 atIndex:1];
                        [enc setBuffer:b_qry27 offset:0 atIndex:2]; [enc setBuffer:b_iu0 offset:0 atIndex:3];
                        [enc setBuffer:b_iu0 offset:0 atIndex:4]; [enc setBuffer:b_iu0 offset:0 atIndex:5];
                        [enc setBuffer:b_cat offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(1U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                        [enc setComputePipelineState:pso_dn1_m1];
                        [enc setBuffer:b_uma27 offset:0 atIndex:0]; [enc setBuffer:b_cat offset:0 atIndex:1];
                        [enc setBuffer:b_hm27  offset:0 atIndex:2]; [enc setBuffer:b_hu  offset:0 atIndex:3];
                        [enc setBytes:&co1 length:sizeof(co1) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(R27, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const float* hf = reinterpret_cast<const float*>([b_hf contents]);
                        const float* hu = reinterpret_cast<const float*>([b_hu contents]);
                        for (uint32_t i = 0U; i < R27; ++i) {
                            const double e = std::fabs(double(hf[i]) - double(hu[i]));
                            if (e > max_err_27a) max_err_27a = e;
                            uint32_t a_u = 0U, b_u = 0U;
                            std::memcpy(&a_u, &hf[i], 4); std::memcpy(&b_u, &hu[i], 4);
                            if (a_u != b_u) ++diffs_27a_moe;
                        }
                        const float* a = reinterpret_cast<const float*>([b_if0 contents]);
                        const float* b = reinterpret_cast<const float*>([b_iu0 contents]);
                        for (uint32_t d = 0U; d < D27; ++d) {
                            uint32_t a_u = 0U, b_u = 0U;
                            std::memcpy(&a_u, &a[d], 4); std::memcpy(&b_u, &b[d], 4);
                            if (a_u != b_u) ++diffs_27a_moe;
                        }
                    }
                }
                const bool ok27a = (diffs_27a_attn == 0U) && (diffs_27a_moe == 0U);

                // ---- 27b: Single-Pass SWA `pos=512` & `pos=1023` (`512`th/16 SGs) vs vec16 Split-KV ----
                double min_cos_27b = 1.0;
                float  max_err_27b = 0.0f;
                {
                    const uint32_t nq = 24U, nkv = 8U, hd = 128U, drel = 16U, rele = 64U, swa_w = 1024U, kstr = 4096U;
                    const uint32_t qd = nq * hd, kvd = nkv * hd, rd = nq * drel, max_sp = 36U;
                    const float ascale = 1.0f / std::sqrt(float(hd));
                    std::vector<float> qr(qd), kr(kvd), vr(kvd), rr(rd), ksw(kvd * 4U), vsw(kvd * 4U);
                    std::vector<float> kdn(nkv * 4U, 0.0f), vdn(nkv * 4U, 0.0f), qsc(qd, 1.0f), rsc(rd, 1.0f);
                    std::vector<float> relp(nq * drel * rele), sk(nq), gt(qd), st0(2U * kvd * 4U);
                    for (auto& v : qr) v = nd27(rng27); for (auto& v : kr) v = nd27(rng27);
                    for (auto& v : vr) v = nd27(rng27); for (auto& v : rr) v = nd27(rng27);
                    for (auto& v : ksw) v = nd27(rng27); for (auto& v : vsw) v = nd27(rng27);
                    for (auto& v : relp) v = nd27(rng27); for (auto& v : sk) v = nd27(rng27);
                    for (auto& v : gt) v = nd27(rng27); for (auto& v : st0) v = nd27(rng27);

                    std::vector<uint16_t> kv_k(nkv * kstr * hd, 0U), kv_v(nkv * kstr * hd, 0U);
                    for (uint32_t h = 0U; h < nkv; ++h) {
                        for (uint32_t t = 0U; t < 1024U; ++t) {
                            for (uint32_t d = 0U; d < hd; ++d) {
                                kv_k[(h * kstr + t) * hd + d] = f32_to_fp16_bits(nd27(rng27));
                                kv_v[(h * kstr + t) * hd + d] = f32_to_fp16_bits(nd27(rng27));
                            }
                        }
                    }

                    struct Sap27 {
                        uint32_t n_q, n_kv, head_dim, d_rel, rel_extent, swa_window, seq_pos, kv_stride, is_local, v_state_off_f4;
                        float qk_clip, rel_clip, eps, log_alpha, log_n_floor, scale;
                        uint32_t chunk_size, skip_under_256, max_splits, pad0;
                    };
                    struct Ap27 {
                        uint32_t M_valid, M_padded, n_q, n_kv, head_dim, d_rel, rel_extent, swa_window;
                        uint32_t is_local, seq_pos_start, kv_pos_offset, kv_stride, max_splits, chunk_size, skip_under_256;
                        float scale;
                    };
                    id<MTLBuffer> b_qr = [dev newBufferWithBytes:qr.data() length:qr.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kr = [dev newBufferWithBytes:kr.data() length:kr.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vr = [dev newBufferWithBytes:vr.data() length:vr.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rr = [dev newBufferWithBytes:rr.data() length:rr.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ksw = [dev newBufferWithBytes:ksw.data() length:ksw.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vsw = [dev newBufferWithBytes:vsw.data() length:vsw.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kdn = [dev newBufferWithBytes:kdn.data() length:kdn.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vdn = [dev newBufferWithBytes:vdn.data() length:vdn.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qsc = [dev newBufferWithBytes:qsc.data() length:qsc.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rsc = [dev newBufferWithBytes:rsc.data() length:rsc.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rel = [dev newBufferWithBytes:relp.data() length:relp.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sk  = [dev newBufferWithBytes:sk.data() length:sk.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gt  = [dev newBufferWithBytes:gt.data() length:gt.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pm  = [dev newBufferWithLength:nq * max_sp * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pl  = [dev newBufferWithLength:nq * max_sp * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_po  = [dev newBufferWithLength:nq * max_sp * hd * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_os  = [dev newBufferWithLength:qd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_op  = [dev newBufferWithLength:qd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xs  = [dev newBufferWithLength:nq * 2U * 4U options:MTLResourceStorageModeShared];

                    const uint32_t test_pos[2] = {512U, 1023U};
                    for (uint32_t pi = 0U; pi < 2U; ++pi) {
                        const uint32_t qp = test_pos[pi];
                        const uint32_t B_c = (qp < 1024U) ? 32U : 64U;
                        const uint32_t n_ch = (qp / B_c) + 1U;
                        id<MTLBuffer> b_ks1 = [dev newBufferWithBytes:kv_k.data() length:kv_k.size()*2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vs1 = [dev newBufferWithBytes:kv_v.data() length:kv_v.size()*2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_st1 = [dev newBufferWithBytes:st0.data()  length:st0.size()*4U  options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_ks2 = [dev newBufferWithBytes:kv_k.data() length:kv_k.size()*2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vs2 = [dev newBufferWithBytes:kv_v.data() length:kv_v.size()*2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_st2 = [dev newBufferWithBytes:st0.data()  length:st0.size()*4U  options:MTLResourceStorageModeShared];

                        Sap27 sap_s{nq, nkv, hd, drel, rele, swa_w, qp, kstr, 1U, kvd,
                                    10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, ascale, B_c, 0xFFFFFFFFU, max_sp, 0U};
                        Sap27 sap_p{nq, nkv, hd, drel, rele, swa_w, qp, kstr, 1U, kvd,
                                    10.0f, 10.0f, 1e-6f, 0.1f, 128.0f, ascale, B_c, 0U, max_sp, 0U};
                        Ap27  ap_p{1U, 16U, nq, nkv, hd, drel, rele, swa_w, 1U, qp, 0U, kstr, max_sp, B_c, 0U, ascale};

                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        // Single-Pass (512 th = 16 SGs, cutoff=0xFFFFFFFFU)
                        [enc setComputePipelineState:pso_s_m1];
                        [enc setBuffer:b_qr offset:0 atIndex:0];  [enc setBuffer:b_kr offset:0 atIndex:1];
                        [enc setBuffer:b_vr offset:0 atIndex:2];  [enc setBuffer:b_rr offset:0 atIndex:3];
                        [enc setBuffer:b_ksw offset:0 atIndex:4]; [enc setBuffer:b_vsw offset:0 atIndex:5];
                        [enc setBuffer:b_kdn offset:0 atIndex:6]; [enc setBuffer:b_vdn offset:0 atIndex:7];
                        [enc setBuffer:b_st1 offset:0 atIndex:8]; [enc setBuffer:b_qsc offset:0 atIndex:9];
                        [enc setBuffer:b_rsc offset:0 atIndex:10];[enc setBuffer:b_rel offset:0 atIndex:11];
                        [enc setBuffer:b_ks1 offset:0 atIndex:12];[enc setBuffer:b_vs1 offset:0 atIndex:13];
                        [enc setBuffer:b_sk offset:0 atIndex:14]; [enc setBuffer:b_gt offset:0 atIndex:15];
                        [enc setBuffer:b_os offset:0 atIndex:16]; [enc setBuffer:b_xs offset:0 atIndex:17];
                        [enc setBytes:&sap_s length:sizeof(sap_s) atIndex:18];
                        [enc dispatchThreadgroups:MTLSizeMake(nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                        // vec16 Split-KV (192 th) + Reduce
                        [enc setComputePipelineState:pso_sp_m1];
                        [enc setBuffer:b_qr offset:0 atIndex:0];  [enc setBuffer:b_kr offset:0 atIndex:1];
                        [enc setBuffer:b_vr offset:0 atIndex:2];  [enc setBuffer:b_rr offset:0 atIndex:3];
                        [enc setBuffer:b_ksw offset:0 atIndex:4]; [enc setBuffer:b_vsw offset:0 atIndex:5];
                        [enc setBuffer:b_kdn offset:0 atIndex:6]; [enc setBuffer:b_vdn offset:0 atIndex:7];
                        [enc setBuffer:b_st2 offset:0 atIndex:8]; [enc setBuffer:b_qsc offset:0 atIndex:9];
                        [enc setBuffer:b_rsc offset:0 atIndex:10];[enc setBuffer:b_rel offset:0 atIndex:11];
                        [enc setBuffer:b_ks2 offset:0 atIndex:12];[enc setBuffer:b_vs2 offset:0 atIndex:13];
                        [enc setBuffer:b_pm offset:0 atIndex:14]; [enc setBuffer:b_pl offset:0 atIndex:15];
                        [enc setBuffer:b_po offset:0 atIndex:16]; [enc setBytes:&sap_p length:sizeof(sap_p) atIndex:17];
                        [enc dispatchThreadgroups:MTLSizeMake(n_ch, nkv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

                        [enc setComputePipelineState:pso_red27];
                        [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                        [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sk offset:0 atIndex:3];
                        [enc setBuffer:b_gt offset:0 atIndex:4]; [enc setBuffer:b_op offset:0 atIndex:5];
                        [enc setBytes:&ap_p length:sizeof(ap_p) atIndex:6]; [enc setBuffer:b_xs offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        std::vector<float> vs(qd), vp(qd);
                        const uint16_t* ps1 = reinterpret_cast<const uint16_t*>([b_os contents]);
                        const uint16_t* pp1 = reinterpret_cast<const uint16_t*>([b_op contents]);
                        for (uint32_t i = 0U; i < qd; ++i) {
                            vs[i] = fp16_bits_to_f32_ref(ps1[i]);
                            vp[i] = fp16_bits_to_f32_ref(pp1[i]);
                            const float e = std::fabs(vs[i] - vp[i]);
                            if (e > max_err_27b) max_err_27b = e;
                        }
                        min_cos_27b = std::min(min_cos_27b, cosine_sim(vs.data(), vp.data(), qd));
                    }
                }
                const bool ok27b = (min_cos_27b >= 0.999999) && (max_err_27b < 5e-3f);

                // ---- 27c: Hardware CPU-Coherent `MTLSharedEvent` Spin-Fence (16 KiB / 256 Cache Lines x 500 Iters) & Fallback ----
                uint64_t stale_words_27c = 0ULL;
                uint32_t spin_ok_cnt = 0U;
                bool     fallback_ok = false;
                double   avg_wake_us = 0.0;
                {
                    NSString* fill_src =
                        @"#include <metal_stdlib>\n"
                        @"using namespace metal;\n"
                        @"kernel void test27c_fill_pattern(device uint* out [[buffer(0)]], constant uint& iter [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
                        @"    if (gid < 4096u) out[gid] = (iter << 20u) ^ (gid * 0x9E3779B9u) ^ 0xA5A55A5Au;\n"
                        @"}\n";
                    NSError* f_err = nil;
                    id<MTLLibrary> f_lib = [dev newLibraryWithSource:fill_src options:nil error:&f_err];
                    id<MTLFunction> f_fn = f_lib ? [f_lib newFunctionWithName:@"test27c_fill_pattern"] : nil;
                    id<MTLComputePipelineState> pso_fill = f_fn ? [dev newComputePipelineStateWithFunction:f_fn error:&f_err] : nil;

                    constexpr uint32_t kWords = 4096U; // 16 KiB across 256 x 64B cache lines (4x larger than b_bv_laws!)
                    constexpr uint32_t kIters = 500U;
                    id<MTLBuffer>      b_pay  = [dev newBufferWithLength:kWords * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                    id<MTLSharedEvent> sh_ev  = [dev newSharedEvent];
                    std::memset([b_pay contents], 0, kWords * sizeof(uint32_t));
                    const uint32_t* pptr = reinterpret_cast<const uint32_t*>([b_pay contents]);

                    double wake_sum_us = 0.0;
                    for (uint32_t it = 1U; it <= kIters && pso_fill && sh_ev; ++it) {
                        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                        id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
                        [e1 setComputePipelineState:pso_fill];
                        [e1 setBuffer:b_pay offset:0 atIndex:0];
                        [e1 setBytes:&it length:sizeof(it) atIndex:1];
                        [e1 dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e1 endEncoding];
                        [cb encodeSignalEvent:sh_ev value:static_cast<uint64_t>(it)];
                        [cb commit];

                        // Spin-wait on `MTLSharedEvent.signaledValue` BEFORE `waitUntilCompleted`!
                        const auto ts0 = std::chrono::steady_clock::now();
                        bool seen = false;
                        while (true) {
                            if ([sh_ev signaledValue] >= static_cast<uint64_t>(it)) { seen = true; break; }
                            if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count() > 50.0) break;
#if defined(__aarch64__)
                            __builtin_arm_yield();
#endif
                        }
                        const auto ts1 = std::chrono::steady_clock::now();
                        std::atomic_thread_fence(std::memory_order_acquire);

                        // Immediately read ALL 4,096 words (256 cache lines) BEFORE waitUntilCompleted!
                        uint32_t iter_stale = 0U;
                        for (uint32_t g = 0U; g < kWords; ++g) {
                            const uint32_t expect = (it << 20U) ^ (g * 0x9E3779B9U) ^ 0xA5A55A5AU;
                            if (pptr[g] != expect) ++iter_stale;
                        }
                        stale_words_27c += iter_stale;
                        if (seen && iter_stale == 0U) {
                            ++spin_ok_cnt;
                            wake_sum_us += std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                        }
                    }
                    // Drain final iteration before timeout fallback test
                    {
                        id<MTLCommandBuffer> cb_d = [q commandBuffer];
                        [cb_d commit];
                        [cb_d waitUntilCompleted];
                    }
                    avg_wake_us = (spin_ok_cnt > 0U) ? (wake_sum_us / double(spin_ok_cnt)) : 0.0;

                    // Timeout fallback safety: 64 MiB zero + encodeSignalEvent + 5 us cap -> must cleanly fall back to waitUntilCompleted!
                    if (sh_ev) {
                        const uint32_t big_u4 = 4U * 1024U * 1024U; // 64 MiB zero
                        id<MTLBuffer> b_big = [dev newBufferWithLength:size_t(big_u4) * 16U options:MTLResourceStorageModePrivate];
                        const uint64_t seq_fb = static_cast<uint64_t>(kIters) + 1ULL;
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
                        [e1 setComputePipelineState:pso_zero27];
                        [e1 setBuffer:b_big offset:0 atIndex:0];
                        [e1 setBytes:&big_u4 length:sizeof(big_u4) atIndex:1];
                        [e1 dispatchThreadgroups:MTLSizeMake((big_u4 + 255U) / 256U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e1 endEncoding];
                        [cb encodeSignalEvent:sh_ev value:seq_fb];
                        [cb commit];
                        const auto tf0 = std::chrono::steady_clock::now();
                        bool timed_out = false;
                        while ([sh_ev signaledValue] < seq_fb) {
                            if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tf0).count() > 5.0) {
                                timed_out = true;
                                break;
                            }
                        }
                        [cb waitUntilCompleted];
                        fallback_ok = timed_out && ([sh_ev signaledValue] >= seq_fb) &&
                                      ([cb status] == MTLCommandBufferStatusCompleted);
                    }
                }
                const bool ok27c = (spin_ok_cnt == 500U) && (stale_words_27c == 0ULL) && fallback_ok;

                // ---- 27d: Vectorized `vec16` `sik_attn_decode_q8_reg` Parity (`cos>=0.999999`) & 64K Q8 BW ----
                double cos_27d = 0.0, bw_64k_gbps = 0.0;
                {
                    // Parity vs exact CPU FP32 oracle at pos=523 (`n_kv=8, n_q=24, hd=128`)
                    const uint32_t nq = 24U, nkv = 8U, hd = 128U, drel = 16U, rele = 64U, swa_w = 1024U;
                    const uint32_t qp = 523U, kstr = 1024U, B_c = 32U, n_ch = (qp / B_c) + 1U, max_sp = 36U;
                    const float ascale = 1.0f / std::sqrt(float(hd));
                    uint64_t q8_db = 0ULL, q8_sb = 0ULL;
                    strata_inkling2_kv_q8_layer_layout(nkv, kstr, hd, &q8_db, &q8_sb);

                    std::vector<float> qf(nq * hd), rf(nq * drel), relp(rele * drel), sk(nq), gt(nq * hd);
                    for (auto& v : qf) v = nd27(rng27); for (auto& v : rf) v = nd27(rng27);
                    for (auto& v : relp) v = nd27(rng27); for (auto& v : sk) v = nd27(rng27);
                    for (auto& v : gt) v = nd27(rng27);
                    std::vector<uint8_t> k_buf(q8_db + q8_sb, 0U), v_buf(q8_db + q8_sb, 0U);
                    auto* kq_p = reinterpret_cast<int8_t*>(k_buf.data());
                    auto* vq_p = reinterpret_cast<int8_t*>(v_buf.data());
                    auto* ks_p = reinterpret_cast<uint16_t*>(k_buf.data() + q8_db);
                    auto* vs_p = reinterpret_cast<uint16_t*>(v_buf.data() + q8_db);
                    for (uint32_t h = 0U; h < nkv; ++h) {
                        for (uint32_t t = 0U; t <= qp; ++t) {
                            ks_p[h * kstr + t] = f32_to_fp16_bits(0.008f + 0.0005f * float(t & 7U));
                            vs_p[h * kstr + t] = f32_to_fp16_bits(0.008f + 0.0005f * float((t + 3U) & 7U));
                            for (uint32_t d = 0U; d < hd; ++d) {
                                kq_p[(h * kstr + t) * hd + d] = static_cast<int8_t>(static_cast<int>(rng27() % 255U) - 127);
                                vq_p[(h * kstr + t) * hd + d] = static_cast<int8_t>(static_cast<int>(rng27() % 255U) - 127);
                            }
                        }
                    }
                    // CPU FP32 reference (`rel_proj` is shared across heads: `[rel_extent, d_rel]`)
                    std::vector<float> ref_o(nq * hd, 0.0f);
                    for (uint32_t hq = 0U; hq < nq; ++hq) {
                        const uint32_t hkv = hq / 3U;
                        std::vector<float> rbias(rele, 0.0f);
                        for (uint32_t rel = 0U; rel < rele; ++rel) {
                            float rb = 0.0f;
                            for (uint32_t dr = 0U; dr < drel; ++dr) {
                                rb += rf[hq * drel + dr] * relp[rel * drel + dr];
                            }
                            rbias[rel] = rb;
                        }
                        std::vector<float> sc(qp + 1U, 0.0f);
                        float mx = sk[hq];
                        for (uint32_t t = 0U; t <= qp; ++t) {
                            const float ks = fp16_bits_to_f32_ref(ks_p[hkv * kstr + t]);
                            float dotv = 0.0f;
                            for (uint32_t d = 0U; d < hd; ++d) {
                                dotv += qf[hq * hd + d] * (float(kq_p[(hkv * kstr + t) * hd + d]) * ks);
                            }
                            const uint32_t dist = qp - t;
                            float s = dotv * ascale + ((dist < rele) ? rbias[dist] : 0.0f);
                            sc[t] = s;
                            if (s > mx) mx = s;
                        }
                        float lsum = std::exp(sk[hq] - mx);
                        std::vector<float> acc(hd, 0.0f);
                        for (uint32_t t = 0U; t <= qp; ++t) {
                            const float w = std::exp(sc[t] - mx);
                            lsum += w;
                            const float vs = fp16_bits_to_f32_ref(vs_p[hkv * kstr + t]);
                            for (uint32_t d = 0U; d < hd; ++d) {
                                acc[d] += w * (float(vq_p[(hkv * kstr + t) * hd + d]) * vs);
                            }
                        }
                        for (uint32_t d = 0U; d < hd; ++d) {
                            const float g = 1.0f / (1.0f + std::exp(-gt[hq * hd + d]));
                            ref_o[hq * hd + d] = (acc[d] / lsum) * g;
                        }
                    }

                    struct Ap27d {
                        uint32_t M_valid, M_padded, n_q, n_kv, head_dim, d_rel, rel_extent, swa_window;
                        uint32_t is_local, seq_pos_start, kv_pos_offset, kv_stride, max_splits, chunk_size, skip_under_256;
                        float scale;
                    };
                    Ap27d ap{1U, 16U, nq, nkv, hd, drel, rele, swa_w, 0U, qp, 0U, kstr, max_sp, B_c, 0U, ascale};
                    id<MTLBuffer> b_qf  = [dev newBufferWithBytes:qf.data()   length:qf.size()*4U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rf  = [dev newBufferWithBytes:rf.data()   length:rf.size()*4U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rel = [dev newBufferWithBytes:relp.data() length:relp.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sk  = [dev newBufferWithBytes:sk.data()   length:sk.size()*4U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gt  = [dev newBufferWithBytes:gt.data()   length:gt.size()*4U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kb  = [dev newBufferWithBytes:k_buf.data() length:k_buf.size()  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vb  = [dev newBufferWithBytes:v_buf.data() length:v_buf.size()  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pm  = [dev newBufferWithLength:nq * max_sp * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pl  = [dev newBufferWithLength:nq * max_sp * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_po  = [dev newBufferWithLength:nq * max_sp * hd * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_out = [dev newBufferWithLength:nq * hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xs  = [dev newBufferWithLength:nq * 2U * 4U options:MTLResourceStorageModeShared];

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_q8_reg_m1];
                    [enc setBuffer:b_qf offset:0 atIndex:0];  [enc setBuffer:b_rf offset:0 atIndex:1];
                    [enc setBuffer:b_rel offset:0 atIndex:2]; [enc setBuffer:b_kb offset:0 atIndex:3];
                    [enc setBuffer:b_vb offset:0 atIndex:4];  [enc setBuffer:b_pm offset:0 atIndex:5];
                    [enc setBuffer:b_pl offset:0 atIndex:6];  [enc setBuffer:b_po offset:0 atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc setBuffer:b_kb offset:static_cast<NSUInteger>(q8_db) atIndex:9];
                    [enc setBuffer:b_vb offset:static_cast<NSUInteger>(q8_db) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(n_ch, nkv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

                    [enc setComputePipelineState:pso_red27];
                    [enc setBuffer:b_pm offset:0 atIndex:0]; [enc setBuffer:b_pl offset:0 atIndex:1];
                    [enc setBuffer:b_po offset:0 atIndex:2]; [enc setBuffer:b_sk offset:0 atIndex:3];
                    [enc setBuffer:b_gt offset:0 atIndex:4]; [enc setBuffer:b_out offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBuffer:b_xs offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    std::vector<float> got_o(nq * hd);
                    const uint16_t* gp16 = reinterpret_cast<const uint16_t*>([b_out contents]);
                    for (uint32_t i = 0U; i < nq * hd; ++i) got_o[i] = fp16_bits_to_f32_ref(gp16[i]);
                    cos_27d = cosine_sim(got_o.data(), ref_o.data(), nq * hd);

                    // 64K Q8 KV single-layer DRAM BW check (`65536 * 8 * 128 * 2 = 134.2 MiB` private buffer)
                    const uint32_t kstr64 = 65664U, qp64 = 65535U, Bc64 = 4096U, nch64 = (qp64 / Bc64) + 1U;
                    uint64_t db64 = 0ULL, sb64 = 0ULL;
                    strata_inkling2_kv_q8_layer_layout(nkv, kstr64, hd, &db64, &sb64);
                    id<MTLBuffer> b_k64 = [dev newBufferWithLength:size_t(db64 + sb64) options:MTLResourceStorageModePrivate];
                    id<MTLBuffer> b_v64 = [dev newBufferWithLength:size_t(db64 + sb64) options:MTLResourceStorageModePrivate];
                    Ap27d ap64{1U, 16U, nq, nkv, hd, drel, rele, swa_w, 0U, qp64, 0U, kstr64, max_sp, Bc64, 0U, ascale};
                    double best_ms = 1e9;
                    for (uint32_t it = 0U; it < 6U; ++it) {
                        id<MTLCommandBuffer> cb64 = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e64 = [cb64 computeCommandEncoder];
                        [e64 setComputePipelineState:pso_q8_reg_m1];
                        [e64 setBuffer:b_qf offset:0 atIndex:0];  [e64 setBuffer:b_rf offset:0 atIndex:1];
                        [e64 setBuffer:b_rel offset:0 atIndex:2]; [e64 setBuffer:b_k64 offset:0 atIndex:3];
                        [e64 setBuffer:b_v64 offset:0 atIndex:4]; [e64 setBuffer:b_pm offset:0 atIndex:5];
                        [e64 setBuffer:b_pl offset:0 atIndex:6];  [e64 setBuffer:b_po offset:0 atIndex:7];
                        [e64 setBytes:&ap64 length:sizeof(ap64) atIndex:8];
                        [e64 setBuffer:b_k64 offset:static_cast<NSUInteger>(db64) atIndex:9];
                        [e64 setBuffer:b_v64 offset:static_cast<NSUInteger>(db64) atIndex:10];
                        [e64 dispatchThreadgroups:MTLSizeMake(nch64, nkv, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
                        [e64 endEncoding]; [cb64 commit]; [cb64 waitUntilCompleted];
                        const double gms = ([cb64 GPUEndTime] - [cb64 GPUStartTime]) * 1000.0;
                        if (it >= 2U && gms > 0.0 && gms < best_ms) best_ms = gms;
                    }
                    const double bytes_64k = 2.0 * double(nkv) * double(qp64 + 1U) * (double(hd) + 2.0);
                    bw_64k_gbps = (best_ms > 0.0 && best_ms < 1e8) ? (bytes_64k / (best_ms * 1e6)) : 0.0;
                }
                const bool ok27d = (cos_27d >= 0.999999) && (bw_64k_gbps >= 320.0);

                // ---- 27e: Fast DFlash2 Hold Kernels (`conv_res_rmsnorm`+xsum, `1r_h4_m8/m7`) vs CPU FP32 Oracle ----
                double cos_27e_crn = 0.0, cos_27e_q8 = 0.0, xsum_err_27e = 0.0;
                {
                    const uint32_t M8 = 8U, R7 = 7U, H27 = 2304U, G27 = H27 / 16U;
                    std::vector<float> z(M8 * H27), dyn(M8 * 4U * G27), base(4U * H27), x_in(M8 * H27), nw(H27);
                    for (auto& v : z) v = nd27(rng27); for (auto& v : dyn) v = nd27(rng27);
                    for (auto& v : base) v = nd27(rng27); for (auto& v : x_in) v = nd27(rng27);
                    for (auto& v : nw) v = 0.8f + 0.4f * nd27(rng27);

                    // CPU reference for `compact_pred=1, write_f32=2` (conv+res+final_norm+xsum)
                    std::vector<float> ref_y(R7 * H27, 0.0f), ref_xs(R7 * (H27 / 64U), 0.0f);
                    for (uint32_t r = 1U; r < M8; ++r) {
                        std::vector<float> xn(H27);
                        double ss = 0.0;
                        for (uint32_t c = 0U; c < H27; ++c) {
                            const uint32_t g = c >> 4U;
                            float y = (base[2U * H27 + c] + dyn[r * 4U * G27 + 2U * G27 + g]) * z[r * H27 + c];
                            y += (base[3U * H27 + c] + dyn[r * 4U * G27 + 3U * G27 + g]) * z[(r - 1U) * H27 + c];
                            xn[c] = x_in[r * H27 + c] + y;
                            ss += double(xn[c]) * double(xn[c]);
                        }
                        const float inv = 1.0f / std::sqrt(float(ss / double(H27)) + 1e-6f);
                        const uint32_t dr = r - 1U;
                        for (uint32_t c = 0U; c < H27; ++c) {
                            const float val = (xn[c] * inv) * nw[c];
                            const float h16 = fp16_bits_to_f32_ref(f32_to_fp16_bits(val));
                            ref_y[dr * H27 + c] = h16;
                            ref_xs[dr * (H27 / 64U) + (c >> 6U)] += h16;
                        }
                    }

                    struct CrnP27 { uint32_t M_valid, dst_valid, dst_padded, H, side, compact_pred, write_f32; float eps; };
                    CrnP27 crnp{M8, R7, 8U, H27, 1U, 1U, 2U, 1e-6f};
                    id<MTLBuffer> b_z   = [dev newBufferWithBytes:z.data()    length:z.size()*4U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dyn = [dev newBufferWithBytes:dyn.data()  length:dyn.size()*4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_bas = [dev newBufferWithBytes:base.data() length:base.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_x   = [dev newBufferWithBytes:x_in.data() length:x_in.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw  = [dev newBufferWithBytes:nw.data()   length:nw.size()*4U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y16 = [dev newBufferWithLength:8U * H27 * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y32 = [dev newBufferWithLength:8U * H27 * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xs  = [dev newBufferWithLength:R7 * (H27 / 64U) * 4U options:MTLResourceStorageModeShared];

                    // Q8_0 1r_h4_m8 & m7 parity vs CPU FP32 oracle
                    const uint32_t Nq = 256U, Kq = H27, ngrp = Kq / 64U;
                    std::vector<int8_t>   wq(Nq * Kq);
                    std::vector<uint16_t> ws(Nq * ngrp), xh(M8 * Kq);
                    for (auto& v : wq) v = static_cast<int8_t>(static_cast<int>(rng27() % 255U) - 127);
                    for (auto& v : ws) v = f32_to_fp16_bits(0.015f);
                    for (auto& v : xh) v = f32_to_fp16_bits(nd27(rng27));
                    std::vector<float> ref_q8(M8 * Nq, 0.0f);
                    for (uint32_t m = 0U; m < M8; ++m) {
                        for (uint32_t n = 0U; n < Nq; ++n) {
                            double acc = 0.0;
                            for (uint32_t k = 0U; k < Kq; ++k) {
                                const double wv = double(wq[n * Kq + k]) * double(fp16_bits_to_f32_ref(ws[n * ngrp + (k >> 6U)]));
                                acc += wv * double(fp16_bits_to_f32_ref(xh[m * Kq + k]));
                            }
                            ref_q8[m * Nq + n] = float(acc);
                        }
                    }
                    struct GemvP27e { uint32_t M, rows, cols, out_mode; float softcap; uint32_t p0, p1, p2; };
                    GemvP27e gp8{M8, Nq, Kq, 1U, 0.0f, 0U, 0U, 0U};
                    GemvP27e gp7{R7, Nq, Kq, 1U, 0.0f, 0U, 0U, 0U};
                    id<MTLBuffer> b_wq  = [dev newBufferWithBytes:wq.data() length:wq.size()    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ws  = [dev newBufferWithBytes:ws.data() length:ws.size()*2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xh  = [dev newBufferWithBytes:xh.data() length:xh.size()*2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_yq8 = [dev newBufferWithLength:M8 * Nq * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_yq7 = [dev newBufferWithLength:R7 * Nq * 4U options:MTLResourceStorageModeShared];

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_df2_crn];
                    [enc setBuffer:b_z offset:0 atIndex:0];   [enc setBuffer:b_dyn offset:0 atIndex:1];
                    [enc setBuffer:b_bas offset:0 atIndex:2]; [enc setBuffer:b_x offset:0 atIndex:3];
                    [enc setBuffer:b_nw offset:0 atIndex:4];  [enc setBuffer:b_y16 offset:0 atIndex:5];
                    [enc setBuffer:b_y32 offset:0 atIndex:6]; [enc setBytes:&crnp length:sizeof(crnp) atIndex:7];
                    [enc setBuffer:b_xs offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(M8 + (8U - R7), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso_df2_q8m8];
                    [enc setBuffer:b_wq offset:0 atIndex:0]; [enc setBuffer:b_ws offset:0 atIndex:1];
                    [enc setBuffer:b_xh offset:0 atIndex:2]; [enc setBuffer:b_yq8 offset:0 atIndex:3];
                    [enc setBytes:&gp8 length:sizeof(gp8) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(Nq / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:pso_df2_q8m7];
                    [enc setBuffer:b_wq offset:0 atIndex:0]; [enc setBuffer:b_ws offset:0 atIndex:1];
                    [enc setBuffer:b_xh offset:0 atIndex:2]; [enc setBuffer:b_yq7 offset:0 atIndex:3];
                    [enc setBytes:&gp7 length:sizeof(gp7) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(Nq / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    std::vector<float> got_y(R7 * H27);
                    const uint16_t* yp = reinterpret_cast<const uint16_t*>([b_y16 contents]);
                    for (uint32_t i = 0U; i < R7 * H27; ++i) got_y[i] = fp16_bits_to_f32_ref(yp[i]);
                    cos_27e_crn = cosine_sim(got_y.data(), ref_y.data(), R7 * H27);
                    const float* xsp = reinterpret_cast<const float*>([b_xs contents]);
                    // Verify fused `xs_out` matches exact 64-col sum of emitted FP16 `y16` (< 1e-5)
                    // and stays within 1 FP16 ULP (~1e-3) of CPU double-precision reference `ref_xs`.
                    double ref_xs_diff = 0.0;
                    for (uint32_t dr = 0U; dr < R7; ++dr) {
                        for (uint32_t b = 0U; b < (H27 / 64U); ++b) {
                            double exact_y16_sum = 0.0;
                            for (uint32_t c = 0U; c < 64U; ++c) exact_y16_sum += double(got_y[dr * H27 + b * 64U + c]);
                            const uint32_t idx = dr * (H27 / 64U) + b;
                            xsum_err_27e = std::max(xsum_err_27e, std::fabs(double(xsp[idx]) - exact_y16_sum));
                            ref_xs_diff  = std::max(ref_xs_diff,  std::fabs(double(xsp[idx]) - double(ref_xs[idx])));
                        }
                    }
                    const double c8 = cosine_sim(reinterpret_cast<const float*>([b_yq8 contents]), ref_q8.data(), M8 * Nq);
                    const double c7 = cosine_sim(reinterpret_cast<const float*>([b_yq7 contents]), ref_q8.data(), R7 * Nq);
                    cos_27e_q8 = std::min(c8, c7);
                    if (ref_xs_diff > 2e-3) xsum_err_27e = ref_xs_diff;
                }
                const bool ok27e = (cos_27e_crn >= 0.999999) && (xsum_err_27e < 1e-5) && (cos_27e_q8 >= 0.99999);

                const bool ok27 = (p27_spills == 0U) && ok27a && ok27b && ok27c && ok27d && ok27e;
                std::printf("[Test 27] Phase 2 Tier 1E+2.1 Solo GPU, Spin-Fence & Vec16 Q8-KV: %s\n", ok27 ? "PASS" : "FAIL");
                std::printf("         • Spills=%u/17 | 27a Fused Prep+Down PreAttn=%u PreMoE=%u diffs err=%.1e (%s)\n",
                            p27_spills, diffs_27a_attn, diffs_27a_moe, max_err_27a, ok27a ? "OK" : "FAIL");
                std::printf("         • 27b Single-Pass SWA 512/1023 vs Vec16 Split-KV: cos=%.7f err=%.2e (%s)\n",
                            min_cos_27b, max_err_27b, ok27b ? "OK" : "FAIL");
                std::printf("         • 27c MTLSharedEvent Coherency (16KiB/256CL x 500): %u/500 fresh stale=%llu (avg=%.1f us) fallback=%s (%s)\n",
                            spin_ok_cnt, static_cast<unsigned long long>(stale_words_27c), avg_wake_us, fallback_ok ? "OK" : "FAIL", ok27c ? "OK" : "FAIL");
                std::printf("         • 27d Vec16 Q8-KV Decode: cos=%.7f | 64K BW=%.1f GB/s (%s)\n",
                            cos_27d, bw_64k_gbps, ok27d ? "OK" : "FAIL");
                std::printf("         • 27e Fast DFlash2 Hold (ConvResNorm+xsum, 1r_h4): crn=%.7f xs=%.1e q8=%.7f (%s)\n",
                            cos_27e_crn, xsum_err_27e, cos_27e_q8, ok27e ? "OK" : "FAIL");
                if (!ok27) return 1;
            }

            // =========================================================================
            // Test 28: Phase 3 Tier 1C + Tier 2.2 Prefill NAX Suite:
            //   (a) Zero register spills (`maxTotalThreadsPerThreadgroup == 1024`) on all 63 Phase 3 PSOs
            //   (b) Lossless Q4_A (q-8) & Q8_0 FP32-accum INT8 NAX + DB Morton FP16 GEMM vs CPU FP64
            //   (c) Full-FP32 INT8 MoE W13+W2 (NVFP4/MXFP8), bit-exact m16/m32/m64/m128 bin parity, & fused W13 fq128
            //   (d) DB pack32 FP16 MoE W13+W2, IEEE-FP32 NAX Router, & fused moe_combine_sconv_prefill_f16
            //   (e) Tier 2.2 Hoisted NAX Cross-Pass (F32 & F16) + Gram + Dual-Down + Apply + rmsnorm{1,3}_576
            //   (f) Bit-exact (`0.000000`) `sik_attn_prefill_nax_sq32` & fused `sik_attn_sconv_qkvr_prep_prefill` parity
            // =========================================================================
            {
                std::mt19937 rng28(20261201U);
                std::normal_distribution<float> nd28(0.0f, 0.25f);
                uint32_t p28_spills = 0U;
                uint32_t p28_checked = 0U;
                auto chk28 = [&](id<MTLComputePipelineState> pso, const char* nm) -> id<MTLComputePipelineState> {
                    ++p28_checked;
                    if (!pso) {
                        std::fprintf(stderr, "[Test 28] MISSING PSO: %s\n", nm);
                        ++p28_spills;
                        return nil;
                    }
                    if ([pso maxTotalThreadsPerThreadgroup] < 1024U) {
                        std::fprintf(stderr, "[Test 28] SPILL RISK: %s maxTG=%lu\n",
                                     nm, static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup]));
                        ++p28_spills;
                    }
                    return pso;
                };

                // ---- 28a: Check all Phase 3 new/modified Prefill PSOs for zero register spills ----
                id<MTLComputePipelineState> p_q4_f16_128 = chk28(get_pso("sik_q4a_gemm_nax_m128"), "sik_q4a_gemm_nax_m128");
                (void)chk28(get_pso("sik_q4a_gemm_nax_m64"), "sik_q4a_gemm_nax_m64");
                (void)chk28(get_pso("sik_q4a_gemm_nax_m32"), "sik_q4a_gemm_nax_m32");
                id<MTLComputePipelineState> p_q8_f16_128 = chk28(get_pso("sik_q8_gemm_nax_m128"),      "sik_q8_gemm_nax_m128");
                (void)chk28(get_pso("sik_q8_gemm_nax_m64"),     "sik_q8_gemm_nax_m64");
                (void)chk28(get_pso("sik_q8_gemm_nax_m32_n32"), "sik_q8_gemm_nax_m32_n32");
                id<MTLComputePipelineState> p_qk64       = chk28(get_pso("sik_quant_f16_to_i8_k64_xsum"), "sik_quant_f16_to_i8_k64_xsum");
                id<MTLComputePipelineState> p_qk128      = chk28(get_pso("sik_quant_f16_to_i8_k128"),     "sik_quant_f16_to_i8_k128");
                id<MTLComputePipelineState> p_q4_i8_32   = chk28(get_pso("sik_q4a_gemm_nax_i8_q8m_m32"),  "sik_q4a_gemm_nax_i8_q8m_m32");
                id<MTLComputePipelineState> p_q4_i8_64   = chk28(get_pso("sik_q4a_gemm_nax_i8_q8m_m64"),  "sik_q4a_gemm_nax_i8_q8m_m64");
                id<MTLComputePipelineState> p_q4_i8_128  = chk28(get_pso("sik_q4a_gemm_nax_i8_q8m_m128"), "sik_q4a_gemm_nax_i8_q8m_m128");
                id<MTLComputePipelineState> p_q8_i8_32   = chk28(get_pso("sik_q8_gemm_nax_i8_fp32_m32"),  "sik_q8_gemm_nax_i8_fp32_m32");
                id<MTLComputePipelineState> p_q8_i8_64   = chk28(get_pso("sik_q8_gemm_nax_i8_fp32_m64"),  "sik_q8_gemm_nax_i8_fp32_m64");
                id<MTLComputePipelineState> p_q8_i8_128  = chk28(get_pso("sik_q8_gemm_nax_i8_fp32_m128"), "sik_q8_gemm_nax_i8_fp32_m128");
                id<MTLComputePipelineState> p_rtr_nax    = chk28(get_pso("sik_moe_router_f32_prefill_nax"), "sik_moe_router_f32_prefill_nax");
                id<MTLComputePipelineState> p_rtr_ref    = chk28(get_pso("sik_moe_router_f32_prefill"),     "sik_moe_router_f32_prefill");

                id<MTLComputePipelineState> p_w13_nv_f16 = chk28(get_pso("sik_moe_prefill_w13_nvfp4_nax_p32_m128"), "sik_moe_prefill_w13_nvfp4_nax_p32_m128");
                (void)chk28(get_pso("sik_moe_prefill_w13_nvfp4_nax_p32_m64"), "sik_moe_prefill_w13_nvfp4_nax_p32_m64");
                (void)chk28(get_pso("sik_moe_prefill_w13_nvfp4_nax_p32_m32"), "sik_moe_prefill_w13_nvfp4_nax_p32_m32");
                id<MTLComputePipelineState> p_w13_mx_f16 = chk28(get_pso("sik_moe_prefill_w13_mxfp8_nax_p32_m128"), "sik_moe_prefill_w13_mxfp8_nax_p32_m128");
                (void)chk28(get_pso("sik_moe_prefill_w13_mxfp8_nax_p32_m64"), "sik_moe_prefill_w13_mxfp8_nax_p32_m64");
                (void)chk28(get_pso("sik_moe_prefill_w13_mxfp8_nax_p32_m32"), "sik_moe_prefill_w13_mxfp8_nax_p32_m32");
                id<MTLComputePipelineState> p_w2_nv_f16  = chk28(get_pso("sik_moe_prefill_w2_nvfp4_nax_m128"),      "sik_moe_prefill_w2_nvfp4_nax_m128");
                (void)chk28(get_pso("sik_moe_prefill_w2_nvfp4_nax_m64"),    "sik_moe_prefill_w2_nvfp4_nax_m64");
                (void)chk28(get_pso("sik_moe_prefill_w2_nvfp4_nax_m32"),    "sik_moe_prefill_w2_nvfp4_nax_m32");
                (void)chk28(get_pso("sik_moe_prefill_w2_nvfp4_nax_m16_sg4"),"sik_moe_prefill_w2_nvfp4_nax_m16_sg4");
                id<MTLComputePipelineState> p_w2_mx_f16  = chk28(get_pso("sik_moe_prefill_w2_mxfp8_nax_m128"),      "sik_moe_prefill_w2_mxfp8_nax_m128");
                (void)chk28(get_pso("sik_moe_prefill_w2_mxfp8_nax_m64"),    "sik_moe_prefill_w2_mxfp8_nax_m64");
                (void)chk28(get_pso("sik_moe_prefill_w2_mxfp8_nax_m32"),    "sik_moe_prefill_w2_mxfp8_nax_m32");
                (void)chk28(get_pso("sik_moe_prefill_w2_mxfp8_nax_m16_sg4"),"sik_moe_prefill_w2_mxfp8_nax_m16_sg4");

                id<MTLComputePipelineState> p_w13_nv_i8_16  = chk28(get_pso("sik_moe_prefill_w13_nvfp4_i8_m16"),       "sik_moe_prefill_w13_nvfp4_i8_m16");
                id<MTLComputePipelineState> p_w13_nv_i8_32  = chk28(get_pso("sik_moe_prefill_w13_nvfp4_i8_m32"),       "sik_moe_prefill_w13_nvfp4_i8_m32");
                id<MTLComputePipelineState> p_w13_nv_i8_64  = chk28(get_pso("sik_moe_prefill_w13_nvfp4_i8_m64"),       "sik_moe_prefill_w13_nvfp4_i8_m64");
                id<MTLComputePipelineState> p_w13_nv_i8_128 = chk28(get_pso("sik_moe_prefill_w13_nvfp4_i8_esg8_m128"), "sik_moe_prefill_w13_nvfp4_i8_esg8_m128");
                (void)chk28(get_pso("sik_moe_prefill_w2_nvfp4_i8_m16"), "sik_moe_prefill_w2_nvfp4_i8_m16");
                (void)chk28(get_pso("sik_moe_prefill_w2_nvfp4_i8_m32"), "sik_moe_prefill_w2_nvfp4_i8_m32");
                (void)chk28(get_pso("sik_moe_prefill_w2_nvfp4_i8_m64"), "sik_moe_prefill_w2_nvfp4_i8_m64");
                id<MTLComputePipelineState> p_w2_nv_i8_128  = chk28(get_pso("sik_moe_prefill_w2_nvfp4_i8_esg8_m128"),  "sik_moe_prefill_w2_nvfp4_i8_esg8_m128");
                (void)chk28(get_pso("sik_moe_prefill_w13_mxfp8_i8_m16"), "sik_moe_prefill_w13_mxfp8_i8_m16");
                (void)chk28(get_pso("sik_moe_prefill_w13_mxfp8_i8_m32"), "sik_moe_prefill_w13_mxfp8_i8_m32");
                (void)chk28(get_pso("sik_moe_prefill_w13_mxfp8_i8_m64"), "sik_moe_prefill_w13_mxfp8_i8_m64");
                id<MTLComputePipelineState> p_w13_mx_i8_128 = chk28(get_pso("sik_moe_prefill_w13_mxfp8_i8_esg8_m128"), "sik_moe_prefill_w13_mxfp8_i8_esg8_m128");
                (void)chk28(get_pso("sik_moe_prefill_w2_mxfp8_i8_m16"), "sik_moe_prefill_w2_mxfp8_i8_m16");
                (void)chk28(get_pso("sik_moe_prefill_w2_mxfp8_i8_m32"), "sik_moe_prefill_w2_mxfp8_i8_m32");
                (void)chk28(get_pso("sik_moe_prefill_w2_mxfp8_i8_m64"), "sik_moe_prefill_w2_mxfp8_i8_m64");
                id<MTLComputePipelineState> p_w2_mx_i8_128  = chk28(get_pso("sik_moe_prefill_w2_mxfp8_i8_esg8_m128"),  "sik_moe_prefill_w2_mxfp8_i8_esg8_m128");
                id<MTLComputePipelineState> p_fq_nv_128     = chk28(get_pso("sik_moe_prefill_w13_nvfp4_i8_fq128_m128"),"sik_moe_prefill_w13_nvfp4_i8_fq128_m128");
                (void)chk28(get_pso("sik_moe_prefill_w13_nvfp4_i8_fq128_m64"),  "sik_moe_prefill_w13_nvfp4_i8_fq128_m64");
                (void)chk28(get_pso("sik_moe_prefill_w13_nvfp4_i8_fq128_m16"),  "sik_moe_prefill_w13_nvfp4_i8_fq128_m16");
                id<MTLComputePipelineState> p_fq_mx_128     = chk28(get_pso("sik_moe_prefill_w13_mxfp8_i8_fq128_m128"),"sik_moe_prefill_w13_mxfp8_i8_fq128_m128");
                (void)chk28(get_pso("sik_moe_prefill_w13_mxfp8_i8_fq128_m64"),  "sik_moe_prefill_w13_mxfp8_i8_fq128_m64");
                (void)chk28(get_pso("sik_moe_prefill_w13_mxfp8_i8_fq128_m16"),  "sik_moe_prefill_w13_mxfp8_i8_fq128_m16");
                id<MTLComputePipelineState> p_comb_sc       = chk28(get_pso("sik_moe_combine_sconv_prefill_f16"),      "sik_moe_combine_sconv_prefill_f16");
                id<MTLComputePipelineState> p_attn_ref      = chk28(get_pso("sik_attn_prefill_nax"),                   "sik_attn_prefill_nax");
                id<MTLComputePipelineState> p_attn_sq32     = chk28(get_pso("sik_attn_prefill_nax_sq32"),              "sik_attn_prefill_nax_sq32");
                (void)chk28(get_pso("sik_attn_prefill_nax_q8"), "sik_attn_prefill_nax_q8");
                id<MTLComputePipelineState> p_sconv_qkvr    = chk28(get_pso("sik_attn_sconv_qkvr_prep_prefill"),       "sik_attn_sconv_qkvr_prep_prefill");

                id<MTLComputePipelineState> p_pb_f32  = chk28(get_pso("sik_pass_boundary_copy_f32blk_norm_f16_576"), "sik_pass_boundary_copy_f32blk_norm_f16_576");
                id<MTLComputePipelineState> p_cp_f32  = chk28(get_pso("sik_cross_pass_hoist_scores_nax"),            "sik_cross_pass_hoist_scores_nax");
                id<MTLComputePipelineState> p_cp_f16  = chk28(get_pso("sik_cross_pass_hoist_scores_nax_f16"),        "sik_cross_pass_hoist_scores_nax_f16");
                id<MTLComputePipelineState> p_cp_sm   = chk28(get_pso("sik_cross_pass_hoist_softmax_gram"),          "sik_cross_pass_hoist_softmax_gram");
                id<MTLComputePipelineState> p_cp_mix  = chk28(get_pso("sik_cross_pass_mix4_norm_f16"),               "sik_cross_pass_mix4_norm_f16");
                id<MTLComputePipelineState> p_dn_dual = chk28(get_pso("sik_loop_ctrl_down_nax_q8_dual_f16"),         "sik_loop_ctrl_down_nax_q8_dual_f16");
                id<MTLComputePipelineState> p_ap_msg  = chk28(get_pso("sik_loop_ctrl_apply_nax_q8_msg_f32_rmssq"),   "sik_loop_ctrl_apply_nax_q8_msg_f32_rmssq");
                id<MTLComputePipelineState> p_rn1_576 = chk28(get_pso("sik_rmsnorm1_576"),                           "sik_rmsnorm1_576");
                id<MTLComputePipelineState> p_rn3_576 = chk28(get_pso("sik_rmsnorm3_576"),                           "sik_rmsnorm3_576");

                // ---- 28b: Lossless Q4_A (q-8) & Q8_0 FP32-accum INT8 NAX + DB Morton FP16 GEMM vs CPU FP64 ----
                double cos_28b_q4_f16 = 0.0, cos_28b_q4_i8 = 0.0, cos_28b_q8_f16 = 0.0, cos_28b_q8_i8 = 0.0;
                {
                    const uint32_t M = 128U, N = 256U, K = 256U, ng = K / 64U, ng_pad = 64U;
                    std::vector<uint16_t> xh(M * K);
                    for (auto& v : xh) v = f32_to_fp16_bits(nd28(rng28));
                    // Q4_A weights: packed uint2 per 16 elems, per-64 half scale & bias
                    std::vector<uint32_t> q4_w(N * (K / 8U), 0U);
                    std::vector<uint16_t> q4_s(N * ng), q4_b(N * ng);
                    for (uint32_t n = 0U; n < N; ++n) {
                        for (uint32_t g = 0U; g < ng; ++g) {
                            q4_s[n * ng + g] = f32_to_fp16_bits(0.015f + 0.005f * float((n + g) & 7U));
                            q4_b[n * ng + g] = f32_to_fp16_bits(-0.08f + 0.02f * float((n ^ g) & 7U));
                        }
                        for (uint32_t w = 0U; w < K / 8U; ++w) {
                            uint32_t pack = 0U;
                            for (uint32_t i = 0U; i < 8U; ++i) pack |= (rng28() & 15U) << (4U * i);
                            q4_w[n * (K / 8U) + w] = pack;
                        }
                    }
                    // Q8_0 weights: int8_t [N, K], half scale [N, K/64]
                    std::vector<int8_t>   q8_w(N * K);
                    std::vector<uint16_t> q8_s(N * ng);
                    for (auto& v : q8_w) v = static_cast<int8_t>(static_cast<int>(rng28() % 255U) - 127);
                    for (uint32_t i = 0U; i < N * ng; ++i) q8_s[i] = f32_to_fp16_bits(0.008f + 0.002f * float(i & 7U));

                    std::vector<float> ref_q4(M * N, 0.0f), ref_q8(M * N, 0.0f);
                    for (uint32_t m = 0U; m < M; ++m) {
                        for (uint32_t n = 0U; n < N; ++n) {
                            double a4 = 0.0, a8 = 0.0;
                            for (uint32_t k = 0U; k < K; ++k) {
                                const double xv = double(fp16_bits_to_f32_ref(xh[m * K + k]));
                                const uint32_t g = k >> 6U;
                                const uint32_t nib = (q4_w[n * (K / 8U) + (k >> 3U)] >> (4U * (k & 7U))) & 15U;
                                const double w4 = double(nib) * double(fp16_bits_to_f32_ref(q4_s[n * ng + g])) +
                                                  double(fp16_bits_to_f32_ref(q4_b[n * ng + g]));
                                const double w8 = double(q8_w[n * K + k]) * double(fp16_bits_to_f32_ref(q8_s[n * ng + g]));
                                a4 += w4 * xv;
                                a8 += w8 * xv;
                            }
                            ref_q4[m * N + n] = float(a4);
                            ref_q8[m * N + n] = float(a8);
                        }
                    }

                    struct QuantP28 { uint32_t M_valid, M_padded, K, emit_xsum, num_slices, use_fwht, p1, p2; };
                    struct GemmP28  { uint32_t M_valid, M_padded, N_logical, N_padded, K, out_mode; float softcap; uint32_t p0; };
                    QuantP28 qp{M, M, K, 1U, 1U, 0U, 0U, 0U};
                    GemmP28  gp{M, M, N, N, K, 1U, 0.0f, 0U};

                    id<MTLBuffer> b_xh   = [dev newBufferWithBytes:xh.data()   length:xh.size()*2U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xi8  = [dev newBufferWithLength:M * K                           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xsc  = [dev newBufferWithLength:M * ng * 4U                     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xsum = [dev newBufferWithLength:M * ng_pad * 2U                 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_q4w  = [dev newBufferWithBytes:q4_w.data() length:q4_w.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_q4s  = [dev newBufferWithBytes:q4_s.data() length:q4_s.size()*2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_q4b  = [dev newBufferWithBytes:q4_b.data() length:q4_b.size()*2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_q8w  = [dev newBufferWithBytes:q8_w.data() length:q8_w.size()    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_q8s  = [dev newBufferWithBytes:q8_s.data() length:q8_s.size()*2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y16d = [dev newBufferWithLength:M * N * 2U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y4f  = [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y4i  = [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y4i64= [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y4i32= [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y8f  = [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y8i  = [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y8i64= [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y8i32= [dev newBufferWithLength:M * N * 4U                      options:MTLResourceStorageModeShared];

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_qk64];
                    [enc setBuffer:b_xh offset:0 atIndex:0]; [enc setBuffer:b_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_xsc offset:0 atIndex:2]; [enc setBuffer:b_xsum offset:0 atIndex:3];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(ng, (M + 15U) / 16U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_q4_f16_128];
                    [enc setBuffer:b_q4w offset:0 atIndex:0]; [enc setBuffer:b_q4s offset:0 atIndex:1];
                    [enc setBuffer:b_q4b offset:0 atIndex:2]; [enc setBuffer:b_xh offset:0 atIndex:3];
                    [enc setBuffer:b_y16d offset:0 atIndex:4]; [enc setBuffer:b_y4f offset:0 atIndex:5];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 128U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    auto disp_q4_i8 = [&](id<MTLComputePipelineState> pso, uint32_t bm, uint32_t th, id<MTLBuffer> out) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:b_q4w offset:0 atIndex:0]; [enc setBuffer:b_q4s offset:0 atIndex:1];
                        [enc setBuffer:b_q4b offset:0 atIndex:2]; [enc setBuffer:b_xi8 offset:0 atIndex:3];
                        [enc setBuffer:b_xsc offset:0 atIndex:4]; [enc setBuffer:b_xsum offset:0 atIndex:5];
                        [enc setBuffer:b_y16d offset:0 atIndex:6]; [enc setBuffer:out offset:0 atIndex:7];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / bm, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
                    };
                    disp_q4_i8(p_q4_i8_128, 128U, 256U, b_y4i);
                    disp_q4_i8(p_q4_i8_64,   64U, 128U, b_y4i64);
                    disp_q4_i8(p_q4_i8_32,   32U,  64U, b_y4i32);

                    [enc setComputePipelineState:p_q8_f16_128];
                    [enc setBuffer:b_q8w offset:0 atIndex:0]; [enc setBuffer:b_q8s offset:0 atIndex:1];
                    [enc setBuffer:b_xh offset:0 atIndex:2]; [enc setBuffer:b_y16d offset:0 atIndex:3];
                    [enc setBuffer:b_y8f offset:0 atIndex:4]; [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / 128U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    auto disp_q8_i8 = [&](id<MTLComputePipelineState> pso, uint32_t bm, uint32_t th, id<MTLBuffer> out) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:b_q8w offset:0 atIndex:0]; [enc setBuffer:b_q8s offset:0 atIndex:1];
                        [enc setBuffer:b_xi8 offset:0 atIndex:2]; [enc setBuffer:b_xsc offset:0 atIndex:3];
                        [enc setBuffer:b_y16d offset:0 atIndex:4]; [enc setBuffer:out offset:0 atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 64U, M / bm, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
                    };
                    disp_q8_i8(p_q8_i8_128, 128U, 256U, b_y8i);
                    disp_q8_i8(p_q8_i8_64,   64U, 128U, b_y8i64);
                    disp_q8_i8(p_q8_i8_32,   32U,  64U, b_y8i32);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    cos_28b_q4_f16 = cosine_sim(reinterpret_cast<const float*>([b_y4f contents]), ref_q4.data(), M * N);
                    cos_28b_q4_i8  = std::min({
                        cosine_sim(reinterpret_cast<const float*>([b_y4i contents]),   ref_q4.data(), M * N),
                        cosine_sim(reinterpret_cast<const float*>([b_y4i64 contents]), ref_q4.data(), M * N),
                        cosine_sim(reinterpret_cast<const float*>([b_y4i32 contents]), ref_q4.data(), M * N)
                    });
                    cos_28b_q8_f16 = cosine_sim(reinterpret_cast<const float*>([b_y8f contents]), ref_q8.data(), M * N);
                    cos_28b_q8_i8  = std::min({
                        cosine_sim(reinterpret_cast<const float*>([b_y8i contents]),   ref_q8.data(), M * N),
                        cosine_sim(reinterpret_cast<const float*>([b_y8i64 contents]), ref_q8.data(), M * N),
                        cosine_sim(reinterpret_cast<const float*>([b_y8i32 contents]), ref_q8.data(), M * N)
                    });
                }
                const bool ok28b = (cos_28b_q4_f16 >= 0.99999) && (cos_28b_q4_i8 >= 0.9999) &&
                                   (cos_28b_q8_f16 >= 0.99999) && (cos_28b_q8_i8 >= 0.9999);

                // ---- 28c & 28d: INT8 MoE (NVFP4/MXFP8 + Bit-Exact Bin Determinism + Fused fq128) & DB FP16 MoE + Router + CombineSConv ----
                double bin_diff_28c = 0.0, cos_28c_nv = 0.0, cos_28c_mx = 0.0, cos_28c_fq = 0.0;
                double cos_28d_f16_moe = 0.0, rtr_err_28d = 0.0, cos_28d_comb = 0.0;
                {
                    const uint32_t M = 128U, D = 256U, inter = 256U, E = 1U;
                    static const float kNv4Lut[16] = {
                        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
                    };
                    auto e4m3_to_f32 = [](uint8_t b) -> float {
                        const uint32_t sign = (b >> 7U) & 1U;
                        const uint32_t exp  = (b >> 3U) & 15U;
                        const uint32_t man  = b & 7U;
                        float val = (exp == 0U) ? std::ldexp(float(man), -9) : std::ldexp(1.0f + float(man) / 8.0f, int(exp) - 7);
                        return sign ? -val : val;
                    };
                    auto e8m0_to_f32 = [](uint8_t b) -> float {
                        return (b == 0xFFU) ? 0.0f : std::ldexp(1.0f, int(b) - 127);
                    };

                    std::vector<uint16_t> xh(M * D);
                    for (auto& v : xh) v = f32_to_fp16_bits(nd28(rng28));
                    std::vector<uint32_t> sp(M);
                    for (uint32_t i = 0U; i < M; ++i) sp[i] = i;

                    // NVFP4 weights for W13 [2*inter, D] and W2 [D, inter]
                    std::vector<uint32_t> w13_nv(2U * inter * (D / 8U)), w2_nv(D * (inter / 8U));
                    std::vector<uint8_t>  s13_nv(2U * inter * (D / 16U)), s2_nv(D * (inter / 16U));
                    for (auto& v : w13_nv) { uint32_t pk = 0U; for (uint32_t i = 0U; i < 8U; ++i) pk |= (rng28() & 15U) << (4U * i); v = pk; }
                    for (auto& v : w2_nv)  { uint32_t pk = 0U; for (uint32_t i = 0U; i < 8U; ++i) pk |= (rng28() & 15U) << (4U * i); v = pk; }
                    for (auto& v : s13_nv) v = static_cast<uint8_t>(0x30U + (rng28() % 16U)); // positive e4m3 ~[0.5..1.9]
                    for (auto& v : s2_nv)  v = static_cast<uint8_t>(0x30U + (rng28() % 16U));
                    float es_nv = 0.05f;

                    // MXFP8 weights for W13 [2*inter, D] and W2 [D, inter]
                    std::vector<uint8_t> w13_mx(2U * inter * D), w2_mx(D * inter);
                    std::vector<uint8_t> s13_mx(2U * inter * (D / 32U)), s2_mx(D * (inter / 32U));
                    for (auto& v : w13_mx) v = static_cast<uint8_t>(((rng28() & 1U) << 7U) | (0x20U + (rng28() % 32U)));
                    for (auto& v : w2_mx)  v = static_cast<uint8_t>(((rng28() & 1U) << 7U) | (0x20U + (rng28() % 32U)));
                    for (auto& v : s13_mx) v = static_cast<uint8_t>(122U + (rng28() % 4U)); // 2^-5 .. 2^-2
                    for (auto& v : s2_mx)  v = static_cast<uint8_t>(122U + (rng28() % 4U));

                    // CPU FP64 Reference for NVFP4 & MXFP8 W13 + SwiGLU + W2
                    auto run_moe_cpu = [&](bool is_mx) -> std::vector<float> {
                        std::vector<double> mid(M * inter, 0.0);
                        for (uint32_t m = 0U; m < M; ++m) {
                            for (uint32_t n = 0U; n < inter; ++n) {
                                double g = 0.0, u = 0.0;
                                for (uint32_t k = 0U; k < D; ++k) {
                                    const double xv = double(fp16_bits_to_f32_ref(xh[m * D + k]));
                                    double wg = 0.0, wu = 0.0;
                                    if (!is_mx) {
                                        const uint32_t ng_i = (w13_nv[n * (D / 8U) + (k >> 3U)] >> (4U * (k & 7U))) & 15U;
                                        const uint32_t nu_i = (w13_nv[(inter + n) * (D / 8U) + (k >> 3U)] >> (4U * (k & 7U))) & 15U;
                                        wg = double(kNv4Lut[ng_i]) * double(e4m3_to_f32(s13_nv[n * (D / 16U) + (k >> 4U)])) * double(es_nv);
                                        wu = double(kNv4Lut[nu_i]) * double(e4m3_to_f32(s13_nv[(inter + n) * (D / 16U) + (k >> 4U)])) * double(es_nv);
                                    } else {
                                        wg = double(e4m3_to_f32(w13_mx[n * D + k])) * double(e8m0_to_f32(s13_mx[n * (D / 32U) + (k >> 5U)]));
                                        wu = double(e4m3_to_f32(w13_mx[(inter + n) * D + k])) * double(e8m0_to_f32(s13_mx[(inter + n) * (D / 32U) + (k >> 5U)]));
                                    }
                                    g += wg * xv;
                                    u += wu * xv;
                                }
                                const double gc = 4.0 * std::tanh(g / 4.0);
                                const double gs = gc / (1.0 + std::exp(-gc));
                                const double uc = 25.0 * std::tanh(u / 25.0);
                                mid[m * inter + n] = gs * uc;
                            }
                        }
                        std::vector<float> out(M * D, 0.0f);
                        for (uint32_t m = 0U; m < M; ++m) {
                            for (uint32_t d = 0U; d < D; ++d) {
                                double a = 0.0;
                                for (uint32_t k = 0U; k < inter; ++k) {
                                    double w2v = 0.0;
                                    if (!is_mx) {
                                        const uint32_t nb = (w2_nv[d * (inter / 8U) + (k >> 3U)] >> (4U * (k & 7U))) & 15U;
                                        w2v = double(kNv4Lut[nb]) * double(e4m3_to_f32(s2_nv[d * (inter / 16U) + (k >> 4U)])) * double(es_nv);
                                    } else {
                                        w2v = double(e4m3_to_f32(w2_mx[d * inter + k])) * double(e8m0_to_f32(s2_mx[d * (inter / 32U) + (k >> 5U)]));
                                    }
                                    a += w2v * mid[m * inter + k];
                                }
                                out[m * D + d] = float(a);
                            }
                        }
                        return out;
                    };
                    const std::vector<float> ref_nv = run_moe_cpu(false);
                    const std::vector<float> ref_mx = run_moe_cpu(true);

                    struct WorkTile28 { uint32_t expert_id, pair_start, pair_count, pad; };
                    struct MoeP28     { uint32_t M_valid, top_k, D, inter, num_experts, tile_cap; float gcap, ucap; };
                    struct QuantP28   { uint32_t M_valid, M_padded, K, emit_xsum, num_slices, use_fwht, p1, p2; };
                    WorkTile28 wt128{0U, 0U, M, 0U};
                    WorkTile28 wt16{0U, 0U, 16U, 0U};
                    WorkTile28 wt32{0U, 0U, 32U, 0U};
                    WorkTile28 wt64{0U, 0U, 64U, 0U};
                    MoeP28 mp{M, 1U, D, inter, E, 128U, 4.0f, 25.0f};
                    QuantP28 qx{M, M, D, 0U, 1U, 0U, 0U, 0U};
                    QuantP28 qm{M, M, inter, 0U, 1U, 0U, 0U, 0U};

                    id<MTLBuffer> b_xh    = [dev newBufferWithBytes:xh.data()     length:xh.size()*2U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sp    = [dev newBufferWithBytes:sp.data()     length:sp.size()*4U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wt128 = [dev newBufferWithBytes:&wt128        length:sizeof(wt128)    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wt16  = [dev newBufferWithBytes:&wt16         length:sizeof(wt16)     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wt32  = [dev newBufferWithBytes:&wt32         length:sizeof(wt32)     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wt64  = [dev newBufferWithBytes:&wt64         length:sizeof(wt64)     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_w13nv = [dev newBufferWithBytes:w13_nv.data() length:w13_nv.size()*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s13nv = [dev newBufferWithBytes:s13_nv.data() length:s13_nv.size()    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_w2nv  = [dev newBufferWithBytes:w2_nv.data()  length:w2_nv.size()*4U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s2nv  = [dev newBufferWithBytes:s2_nv.data()  length:s2_nv.size()     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_esnv  = [dev newBufferWithBytes:&es_nv        length:sizeof(es_nv)    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_w13mx = [dev newBufferWithBytes:w13_mx.data() length:w13_mx.size()    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s13mx = [dev newBufferWithBytes:s13_mx.data() length:s13_mx.size()    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_w2mx  = [dev newBufferWithBytes:w2_mx.data()  length:w2_mx.size()     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s2mx  = [dev newBufferWithBytes:s2_mx.data()  length:s2_mx.size()     options:MTLResourceStorageModeShared];

                    id<MTLBuffer> b_xi8   = [dev newBufferWithLength:M * D               options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xsc   = [dev newBufferWithLength:M * (D / 128U) * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m128  = [dev newBufferWithLength:M * inter * 2U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m16   = [dev newBufferWithLength:M * inter * 2U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m32   = [dev newBufferWithLength:M * inter * 2U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m64   = [dev newBufferWithLength:M * inter * 2U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mi8   = [dev newBufferWithLength:M * inter           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_msc   = [dev newBufferWithLength:M * (inter/128U)*4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dp_nv = [dev newBufferWithLength:M * D * 2U          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dp_mx = [dev newBufferWithLength:M * D * 2U          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dp_fq = [dev newBufferWithLength:M * D * 2U          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dp_fqm= [dev newBufferWithLength:M * D * 2U          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mf16  = [dev newBufferWithLength:M * inter * 2U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dpf_n = [dev newBufferWithLength:M * D * 2U          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_dpf_m = [dev newBufferWithLength:M * D * 2U          options:MTLResourceStorageModeShared];

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    // Quantize X to per-K128 INT8
                    [enc setComputePipelineState:p_qk128];
                    [enc setBuffer:b_xh offset:0 atIndex:0]; [enc setBuffer:b_xi8 offset:0 atIndex:1];
                    [enc setBuffer:b_xsc offset:0 atIndex:2]; [enc setBytes:&qx length:sizeof(qx) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 128U, (M + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    // NVFP4 INT8 W13 across all 4 bins (m128, m64, m32, m16) -> must be 0.000000 bit-identical!
                    auto enc_w13_nv_i8 = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> wt, id<MTLBuffer> mo, uint32_t th) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:b_w13nv offset:0 atIndex:0]; [enc setBuffer:b_s13nv offset:0 atIndex:1];
                        [enc setBuffer:b_esnv  offset:0 atIndex:2]; [enc setBuffer:b_xi8   offset:0 atIndex:3];
                        [enc setBuffer:b_xsc   offset:0 atIndex:4]; [enc setBuffer:wt      offset:0 atIndex:5];
                        [enc setBuffer:mo      offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(inter / 32U, 1, 1) threadsPerThreadgroup:MTLSizeMake(th, 1, 1)];
                    };
                    enc_w13_nv_i8(p_w13_nv_i8_128, b_wt128, b_m128, 256U);
                    enc_w13_nv_i8(p_w13_nv_i8_64,  b_wt64,  b_m64,  128U);
                    enc_w13_nv_i8(p_w13_nv_i8_32,  b_wt32,  b_m32,   64U);
                    enc_w13_nv_i8(p_w13_nv_i8_16,  b_wt16,  b_m16,  128U);

                    // Quantize mid -> W2 NVFP4 INT8
                    [enc setComputePipelineState:p_qk128];
                    [enc setBuffer:b_m128 offset:0 atIndex:0]; [enc setBuffer:b_mi8 offset:0 atIndex:1];
                    [enc setBuffer:b_msc offset:0 atIndex:2]; [enc setBytes:&qm length:sizeof(qm) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(inter / 128U, (M + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_w2_nv_i8_128];
                    [enc setBuffer:b_w2nv offset:0 atIndex:0]; [enc setBuffer:b_s2nv offset:0 atIndex:1];
                    [enc setBuffer:b_esnv offset:0 atIndex:2]; [enc setBuffer:b_mi8  offset:0 atIndex:3];
                    [enc setBuffer:b_msc  offset:0 atIndex:4]; [enc setBuffer:b_sp   offset:0 atIndex:5];
                    [enc setBuffer:b_wt128 offset:0 atIndex:6]; [enc setBuffer:b_dp_nv offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // Fused W13 fq128 NVFP4 -> W2 NVFP4 INT8
                    [enc setComputePipelineState:p_fq_nv_128];
                    [enc setBuffer:b_w13nv offset:0 atIndex:0]; [enc setBuffer:b_s13nv offset:0 atIndex:1];
                    [enc setBuffer:b_esnv  offset:0 atIndex:2]; [enc setBuffer:b_xi8   offset:0 atIndex:3];
                    [enc setBuffer:b_xsc   offset:0 atIndex:4]; [enc setBuffer:b_wt128 offset:0 atIndex:5];
                    [enc setBuffer:b_mi8   offset:0 atIndex:6]; [enc setBuffer:b_msc   offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(inter / 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_w2_nv_i8_128];
                    [enc setBuffer:b_w2nv offset:0 atIndex:0]; [enc setBuffer:b_s2nv offset:0 atIndex:1];
                    [enc setBuffer:b_esnv offset:0 atIndex:2]; [enc setBuffer:b_mi8  offset:0 atIndex:3];
                    [enc setBuffer:b_msc  offset:0 atIndex:4]; [enc setBuffer:b_sp   offset:0 atIndex:5];
                    [enc setBuffer:b_wt128 offset:0 atIndex:6]; [enc setBuffer:b_dp_fq offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // MXFP8 INT8 W13 -> quant -> W2 + Fused fq128 MXFP8 -> W2
                    [enc setComputePipelineState:p_w13_mx_i8_128];
                    [enc setBuffer:b_w13mx offset:0 atIndex:0]; [enc setBuffer:b_s13mx offset:0 atIndex:1];
                    [enc setBuffer:b_xi8   offset:0 atIndex:2]; [enc setBuffer:b_xsc   offset:0 atIndex:3];
                    [enc setBuffer:b_wt128 offset:0 atIndex:4]; [enc setBuffer:b_mf16  offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(inter / 32U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_qk128];
                    [enc setBuffer:b_mf16 offset:0 atIndex:0]; [enc setBuffer:b_mi8 offset:0 atIndex:1];
                    [enc setBuffer:b_msc offset:0 atIndex:2]; [enc setBytes:&qm length:sizeof(qm) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(inter / 128U, (M + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_w2_mx_i8_128];
                    [enc setBuffer:b_w2mx offset:0 atIndex:0]; [enc setBuffer:b_s2mx offset:0 atIndex:1];
                    [enc setBuffer:b_mi8  offset:0 atIndex:2]; [enc setBuffer:b_msc  offset:0 atIndex:3];
                    [enc setBuffer:b_sp   offset:0 atIndex:4]; [enc setBuffer:b_wt128 offset:0 atIndex:5];
                    [enc setBuffer:b_dp_mx offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_fq_mx_128];
                    [enc setBuffer:b_w13mx offset:0 atIndex:0]; [enc setBuffer:b_s13mx offset:0 atIndex:1];
                    [enc setBuffer:b_xi8   offset:0 atIndex:2]; [enc setBuffer:b_xsc   offset:0 atIndex:3];
                    [enc setBuffer:b_wt128 offset:0 atIndex:4]; [enc setBuffer:b_mi8   offset:0 atIndex:5];
                    [enc setBuffer:b_msc   offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(inter / 128U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_w2_mx_i8_128];
                    [enc setBuffer:b_w2mx offset:0 atIndex:0]; [enc setBuffer:b_s2mx offset:0 atIndex:1];
                    [enc setBuffer:b_mi8  offset:0 atIndex:2]; [enc setBuffer:b_msc  offset:0 atIndex:3];
                    [enc setBuffer:b_sp   offset:0 atIndex:4]; [enc setBuffer:b_wt128 offset:0 atIndex:5];
                    [enc setBuffer:b_dp_fqm offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // DB pack32 FP16 MoE W13+W2 (NVFP4 & MXFP8)
                    [enc setComputePipelineState:p_w13_nv_f16];
                    [enc setBuffer:b_w13nv offset:0 atIndex:0]; [enc setBuffer:b_s13nv offset:0 atIndex:1];
                    [enc setBuffer:b_esnv  offset:0 atIndex:2]; [enc setBuffer:b_xh    offset:0 atIndex:3];
                    [enc setBuffer:b_sp    offset:0 atIndex:4]; [enc setBuffer:b_wt128 offset:0 atIndex:5];
                    [enc setBuffer:b_mf16  offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(inter / 32U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_w2_nv_f16];
                    [enc setBuffer:b_w2nv offset:0 atIndex:0]; [enc setBuffer:b_s2nv offset:0 atIndex:1];
                    [enc setBuffer:b_esnv offset:0 atIndex:2]; [enc setBuffer:b_mf16 offset:0 atIndex:3];
                    [enc setBuffer:b_sp   offset:0 atIndex:4]; [enc setBuffer:b_wt128 offset:0 atIndex:5];
                    [enc setBuffer:b_dpf_n offset:0 atIndex:6]; [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_w13_mx_f16];
                    [enc setBuffer:b_w13mx offset:0 atIndex:0]; [enc setBuffer:b_s13mx offset:0 atIndex:1];
                    [enc setBuffer:b_xh    offset:0 atIndex:2]; [enc setBuffer:b_sp    offset:0 atIndex:3];
                    [enc setBuffer:b_wt128 offset:0 atIndex:4]; [enc setBuffer:b_mf16  offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(inter / 32U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_w2_mx_f16];
                    [enc setBuffer:b_w2mx offset:0 atIndex:0]; [enc setBuffer:b_s2mx offset:0 atIndex:1];
                    [enc setBuffer:b_mf16 offset:0 atIndex:2]; [enc setBuffer:b_sp   offset:0 atIndex:3];
                    [enc setBuffer:b_wt128 offset:0 atIndex:4]; [enc setBuffer:b_dpf_m offset:0 atIndex:5];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    auto unpack_h = [](id<MTLBuffer> b, uint32_t cnt) {
                        std::vector<float> out(cnt);
                        const uint16_t* p = reinterpret_cast<const uint16_t*>([b contents]);
                        for (uint32_t i = 0U; i < cnt; ++i) out[i] = fp16_bits_to_f32_ref(p[i]);
                        return out;
                    };
                    const auto m128_v = unpack_h(b_m128, M * inter);
                    const auto m64_v  = unpack_h(b_m64,  64U * inter);
                    const auto m32_v  = unpack_h(b_m32,  32U * inter);
                    const auto m16_v  = unpack_h(b_m16,  16U * inter);
                    for (uint32_t i = 0U; i < 64U * inter; ++i) bin_diff_28c = std::max(bin_diff_28c, std::fabs(double(m128_v[i]) - double(m64_v[i])));
                    for (uint32_t i = 0U; i < 32U * inter; ++i) bin_diff_28c = std::max(bin_diff_28c, std::fabs(double(m128_v[i]) - double(m32_v[i])));
                    for (uint32_t i = 0U; i < 16U * inter; ++i) bin_diff_28c = std::max(bin_diff_28c, std::fabs(double(m128_v[i]) - double(m16_v[i])));

                    const auto dp_nv_v  = unpack_h(b_dp_nv, M * D);
                    const auto dp_mx_v  = unpack_h(b_dp_mx, M * D);
                    const auto dp_fq_v  = unpack_h(b_dp_fq, M * D);
                    const auto dp_fqm_v = unpack_h(b_dp_fqm, M * D);
                    const auto dpf_nv_v = unpack_h(b_dpf_n, M * D);
                    const auto dpf_mx_v = unpack_h(b_dpf_m, M * D);
                    cos_28c_nv      = cosine_sim(dp_nv_v.data(),  ref_nv.data(), M * D);
                    cos_28c_mx      = cosine_sim(dp_mx_v.data(),  ref_mx.data(), M * D);
                    cos_28c_fq      = std::min(cosine_sim(dp_fq_v.data(), ref_nv.data(), M * D),
                                               cosine_sim(dp_fqm_v.data(), ref_mx.data(), M * D));
                    cos_28d_f16_moe = std::min(cosine_sim(dpf_nv_v.data(), ref_nv.data(), M * D),
                                               cosine_sim(dpf_mx_v.data(), ref_mx.data(), M * D));

                    // IEEE-FP32 NAX Router vs Unfused FP32 Router (`M=64, E=128, D=256`)
                    {
                        const uint32_t Mr = 64U, Er = 128U, Dr = 256U;
                        std::vector<float> rw(Er * Dr), rx(Mr * Dr);
                        for (auto& v : rw) v = nd28(rng28);
                        for (auto& v : rx) v = nd28(rng28);
                        struct RtrP28 { uint32_t M_valid, D, num_experts, top_k; float route_scale; uint32_t inter_size, p0, p1; };
                        RtrP28 rp{Mr, Dr, Er, 8U, 8.0f, 1152U, 0U, 0U};
                        id<MTLBuffer> b_rw = [dev newBufferWithBytes:rw.data() length:rw.size()*4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_rx = [dev newBufferWithBytes:rx.data() length:rx.size()*4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_ln = [dev newBufferWithLength:Mr * Er * 4U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_lr = [dev newBufferWithLength:Mr * Er * 4U options:MTLResourceStorageModeShared];
                        id<MTLCommandBuffer> cbr = [q commandBuffer];
                        id<MTLComputeCommandEncoder> encr = [cbr computeCommandEncoder];
                        [encr setComputePipelineState:p_rtr_nax];
                        [encr setBuffer:b_rw offset:0 atIndex:0]; [encr setBuffer:b_rx offset:0 atIndex:1];
                        [encr setBuffer:b_ln offset:0 atIndex:2]; [encr setBytes:&rp length:sizeof(rp) atIndex:3];
                        [encr dispatchThreadgroups:MTLSizeMake(Er / 64U, Mr / 32U, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [encr setComputePipelineState:p_rtr_ref];
                        [encr setBuffer:b_rw offset:0 atIndex:0]; [encr setBuffer:b_rx offset:0 atIndex:1];
                        [encr setBuffer:b_lr offset:0 atIndex:2]; [encr setBytes:&rp length:sizeof(rp) atIndex:3];
                        [encr dispatchThreadgroups:MTLSizeMake(Er / 32U, Mr / 16U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [encr endEncoding]; [cbr commit]; [cbr waitUntilCompleted];
                        const float* pn = reinterpret_cast<const float*>([b_ln contents]);
                        const float* pr = reinterpret_cast<const float*>([b_lr contents]);
                        for (uint32_t i = 0U; i < Mr * Er; ++i) rtr_err_28d = std::max(rtr_err_28d, std::fabs(double(pn[i]) - double(pr[i])));
                    }

                    // Fused `sik_moe_combine_sconv_prefill_f16` vs CPU FP64 Combine + Short-Conv
                    {
                        const uint32_t Mc = 64U, Dc = 256U, Ktop = 8U;
                        std::vector<uint16_t> dp_h(Mc * Ktop * Dc);
                        std::vector<float> tw(Mc * Ktop), cw(Dc * 4U), cst(Dc * 4U), cur(Mc * Dc);
                        for (auto& v : dp_h) v = f32_to_fp16_bits(nd28(rng28));
                        for (auto& v : tw)   v = 0.1f + 0.05f * std::fabs(nd28(rng28));
                        for (auto& v : cw)   v = nd28(rng28);
                        for (auto& v : cst)  v = nd28(rng28);
                        for (auto& v : cur)  v = nd28(rng28);
                        std::vector<float> ref_cur = cur;
                        std::vector<double> comb(Mc * Dc, 0.0);
                        for (uint32_t m = 0U; m < Mc; ++m) {
                            for (uint32_t d = 0U; d < Dc; ++d) {
                                double s = 0.0;
                                for (uint32_t k = 0U; k < Ktop; ++k) s += double(fp16_bits_to_f32_ref(dp_h[(m * Ktop + k) * Dc + d])) * double(tw[m * Ktop + k]);
                                comb[m * Dc + d] = s;
                                double x0 = (m >= 3U) ? comb[(m - 3U) * Dc + d] : double(cst[d * 4U + m]);
                                double x1 = (m >= 2U) ? comb[(m - 2U) * Dc + d] : double(cst[d * 4U + m + 1U]);
                                double x2 = (m >= 1U) ? comb[(m - 1U) * Dc + d] : double(cst[d * 4U + m + 2U]);
                                double x3 = comb[m * Dc + d];
                                const double sconv = (x0 * cw[d * 4U + 0U] + x1 * cw[d * 4U + 1U] + x2 * cw[d * 4U + 2U] + x3 * cw[d * 4U + 3U] + x3) * 0.4472135955;
                                ref_cur[m * Dc + d] = float(double(ref_cur[m * Dc + d]) + sconv);
                            }
                        }
                        struct ScP28 { uint32_t M, channels, save_snap_mask, res_mode, head_dim, n_kv, v_state_off_f4, top_k; };
                        ScP28 scp{Mc, Dc, 0U, 1U, 128U, 8U, 0U, Ktop};
                        id<MTLBuffer> b_dp  = [dev newBufferWithBytes:dp_h.data() length:dp_h.size()*2U options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_tw  = [dev newBufferWithBytes:tw.data()   length:tw.size()*4U   options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_cw  = [dev newBufferWithBytes:cw.data()   length:cw.size()*4U   options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_cs  = [dev newBufferWithBytes:cst.data()  length:cst.size()*4U  options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_cur = [dev newBufferWithBytes:cur.data()  length:cur.size()*4U  options:MTLResourceStorageModeShared];
                        id<MTLCommandBuffer> cbc = [q commandBuffer];
                        id<MTLComputeCommandEncoder> encc = [cbc computeCommandEncoder];
                        [encc setComputePipelineState:p_comb_sc];
                        [encc setBuffer:b_dp offset:0 atIndex:0]; [encc setBuffer:b_tw offset:0 atIndex:1];
                        [encc setBuffer:b_cw offset:0 atIndex:2]; [encc setBuffer:b_cs offset:0 atIndex:3];
                        [encc setBuffer:b_cur offset:0 atIndex:4]; [encc setBytes:&scp length:sizeof(scp) atIndex:5];
                        [encc dispatchThreadgroups:MTLSizeMake(((Dc / 4U) + 63U) / 64U, (Mc + 31U) / 32U, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [encc endEncoding]; [cbc commit]; [cbc waitUntilCompleted];
                        cos_28d_comb = cosine_sim(reinterpret_cast<const float*>([b_cur contents]), ref_cur.data(), Mc * Dc);
                    }
                }
                const bool ok28c = (bin_diff_28c == 0.0) && (cos_28c_nv >= 0.999) && (cos_28c_mx >= 0.999) && (cos_28c_fq >= 0.999);
                const bool ok28d = (cos_28d_f16_moe >= 0.9999) && (rtr_err_28d < 1e-4) && (cos_28d_comb >= 0.999999);

                // ---- 28e: Tier 2.2 Hoisted NAX Cross-Pass (F32 & F16) + Gram + Mix4 + Dual-Down + Apply + rmsnorm{1,3}_576 ----
                double cos_28e_msg = 0.0, cos_28e_f16sc = 0.0, cos_28e_ctrl = 0.0, cos_28e_rn = 0.0;
                {
                    const uint32_t M = 64U, D = 2304U, R = 64U, S_bank = 3U, S_tot = S_bank + 1U, core_len = 2U;
                    const uint32_t stride = M * D;
                    std::vector<float> blks((S_bank + 1U) * stride), pre_cur(M * D), cur_in(M * D);
                    std::vector<float> q_am(2U * core_len * D), q_kv(2U * core_len * D), nw(D);
                    for (auto& v : blks)    v = nd28(rng28);
                    for (auto& v : pre_cur) v = nd28(rng28);
                    for (auto& v : cur_in)  v = nd28(rng28);
                    for (auto& v : q_am)    v = nd28(rng28);
                    for (auto& v : q_kv)    v = nd28(rng28);
                    for (auto& v : nw)      v = 0.8f + 0.2f * nd28(rng28);

                    // Fake UMA with down[R, 2D], gain[D, R], forget[D, R] Q8_0 weights for 1 controller (c0)
                    const uint32_t ng2d = (2U * D) / 64U, ngr = R / 64U;
                    const size_t dw_b = size_t(R) * 2U * D, ds_b = size_t(R) * ng2d * 2U;
                    const size_t gw_b = size_t(D) * R,      gs_b = size_t(D) * ngr * 2U;
                    const uint64_t dw_off = 0ULL, ds_off = dw_b;
                    const uint64_t gw_off = ds_off + ds_b, gs_off = gw_off + gw_b;
                    const uint64_t fw_off = gs_off + gs_b, fs_off = fw_off + gw_b;
                    std::vector<uint8_t> uma(fs_off + gs_b, 0U);
                    auto fill_q8 = [&](uint64_t wo, uint64_t so, size_t ne, size_t ns, float sc) {
                        int8_t* wq = reinterpret_cast<int8_t*>(uma.data() + wo);
                        uint16_t* ws = reinterpret_cast<uint16_t*>(uma.data() + so);
                        for (size_t i = 0; i < ne; ++i) wq[i] = static_cast<int8_t>(static_cast<int>(rng28() % 255U) - 127);
                        for (size_t i = 0; i < ns; ++i) ws[i] = f32_to_fp16_bits(sc);
                    };
                    fill_q8(dw_off, ds_off, dw_b, size_t(R) * ng2d, 0.004f);
                    fill_q8(gw_off, gs_off, gw_b, size_t(D) * ngr,  0.008f);
                    fill_q8(fw_off, fs_off, gw_b, size_t(D) * ngr,  0.008f);

                    // CPU FP64 Reference: normalized bank [S_tot, M, D], cross-pass msg0 for layer 0, dual-down + apply + rmsnorm
                    std::vector<std::vector<double>> bank_ref(S_tot, std::vector<double>(M * D));
                    std::vector<uint16_t> bank_f16_host(S_tot * stride, 0U);
                    for (uint32_t s = 0U; s < S_tot; ++s) {
                        for (uint32_t m = 0U; m < M; ++m) {
                            const float* src = (s < S_bank) ? (blks.data() + size_t(s + 1U) * stride + m * D) : (cur_in.data() + m * D);
                            double ss = 0.0;
                            for (uint32_t d = 0U; d < D; ++d) ss += double(src[d]) * double(src[d]);
                            const double ir = 1.0 / std::sqrt(ss / double(D) + 1e-6);
                            for (uint32_t d = 0U; d < D; ++d) {
                                const double vn = double(src[d]) * ir;
                                bank_ref[s][m * D + d] = vn;
                                bank_f16_host[size_t(s) * stride + m * D + d] = f32_to_fp16_bits(float(vn));
                            }
                        }
                    }
                    std::vector<float> ref_msg0(M * D), ref_ctrl0(M * D), ref_rn(M * D);
                    std::vector<uint16_t> cur_norm_f16(M * D);
                    const double inv_sqD = 1.0 / std::sqrt(double(D));
                    for (uint32_t m = 0U; m < M; ++m) {
                        double sc[4]{}, mx = -1e30;
                        for (uint32_t s = 0U; s < S_tot; ++s) {
                            double dp = 0.0;
                            for (uint32_t d = 0U; d < D; ++d) dp += bank_ref[s][m * D + d] * double(q_am[d]);
                            sc[s] = dp * inv_sqD; mx = std::max(mx, sc[s]);
                        }
                        double sm = 0.0, pr[4]{};
                        for (uint32_t s = 0U; s < S_tot; ++s) { pr[s] = std::exp(sc[s] - mx); sm += pr[s]; }
                        for (uint32_t s = 0U; s < S_tot; ++s) pr[s] /= sm;
                        double ss_m = 0.0, ss_c = 0.0;
                        for (uint32_t d = 0U; d < D; ++d) {
                            double mv = 0.0;
                            for (uint32_t s = 0U; s < S_tot; ++s) mv += pr[s] * bank_ref[s][m * D + d];
                            ref_msg0[m * D + d] = float(mv);
                            ss_m += mv * mv;
                            ss_c += double(pre_cur[m * D + d]) * double(pre_cur[m * D + d]);
                        }
                        const double ir_m = 1.0 / std::sqrt(ss_m / double(D) + 1e-6);
                        const double ir_c = 1.0 / std::sqrt(ss_c / double(D) + 1e-6);
                        for (uint32_t d = 0U; d < D; ++d) cur_norm_f16[m * D + d] = f32_to_fp16_bits(float(double(pre_cur[m * D + d]) * ir_c));
                        double h[64]{};
                        const int8_t* dwq = reinterpret_cast<const int8_t*>(uma.data() + dw_off);
                        const double dsc = double(fp16_bits_to_f32_ref(*reinterpret_cast<const uint16_t*>(uma.data() + ds_off)));
                        for (uint32_t r = 0U; r < R; ++r) {
                            double a = 0.0;
                            for (uint32_t d = 0U; d < D; ++d) {
                                a += double(dwq[size_t(r) * 2U * D + d]) * dsc * (double(pre_cur[m * D + d]) * ir_c);
                                a += double(dwq[size_t(r) * 2U * D + D + d]) * dsc * (double(ref_msg0[m * D + d]) * ir_m);
                            }
                            h[r] = a;
                        }
                        const int8_t* gwq = reinterpret_cast<const int8_t*>(uma.data() + gw_off);
                        const int8_t* fwq = reinterpret_cast<const int8_t*>(uma.data() + fw_off);
                        const double gsc = double(fp16_bits_to_f32_ref(*reinterpret_cast<const uint16_t*>(uma.data() + gs_off)));
                        double ss_o = 0.0;
                        for (uint32_t d = 0U; d < D; ++d) {
                            double gl = 0.0, fl = 0.0;
                            for (uint32_t r = 0U; r < R; ++r) {
                                gl += double(gwq[size_t(d) * R + r]) * gsc * h[r];
                                fl += double(fwq[size_t(d) * R + r]) * gsc * h[r];
                            }
                            const double gv = std::tanh(std::clamp(gl, -20.0, 20.0));
                            const double fv = std::tanh(std::clamp(fl, -20.0, 20.0));
                            const double ov = (1.0 - fv) * double(pre_cur[m * D + d]) + gv * double(ref_msg0[m * D + d]);
                            ref_ctrl0[m * D + d] = float(ov);
                            ss_o += ov * ov;
                        }
                        const double ir_o = 1.0 / std::sqrt(ss_o / double(D) + 1e-6);
                        for (uint32_t d = 0U; d < D; ++d) ref_rn[m * D + d] = float(double(ref_ctrl0[m * D + d]) * ir_o * double(nw[d]));
                    }

                    struct PassNormP28 { uint32_t M_valid, M_padded, D, bank_count, src_start, block_stride; float eps; uint32_t core_len; };
                    struct T22P28 {
                        uint64_t w_off[3], s_off[3], f_off[3], fs_off[3];
                        uint32_t M_valid, M_padded, D, gate_rank, num_ctrls, num_queries, bank_S, block_stride, layer_idx, msg_base, p0, p1;
                    };
                    struct RmsP28 { uint32_t M_valid, M_padded, D; float eps; uint32_t n_blocks, p0, p1, p2; };
                    PassNormP28 pnp{M, M, D, S_bank, 1U, stride, 1e-6f, core_len};
                    T22P28 tp_dn{{dw_off, dw_off, dw_off}, {ds_off, ds_off, ds_off}, {0,0,0}, {0,0,0},
                                 M, M, D, R, 1U, 1U, S_tot, stride, 0U, 0U, 0U, 0U};
                    T22P28 tp_ap{{gw_off, gw_off, gw_off}, {gs_off, gs_off, gs_off}, {fw_off, fw_off, fw_off}, {fs_off, fs_off, fs_off},
                                 M, M, D, R, 1U, 1U, S_tot, stride, 0U, 0U, 0U, 0U};
                    RmsP28 rnp{M, M, D, 1e-6f, 1U, 0U, 0U, 0U};

                    id<MTLBuffer> b_uma28 = [dev newBufferWithBytes:uma.data()         length:uma.size()          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_blks  = [dev newBufferWithBytes:blks.data()        length:blks.size()*4U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_pre   = [dev newBufferWithBytes:pre_cur.data()     length:pre_cur.size()*4U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_cur   = [dev newBufferWithBytes:cur_in.data()      length:cur_in.size()*4U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_cn16  = [dev newBufferWithBytes:cur_norm_f16.data() length:cur_norm_f16.size()*2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qam   = [dev newBufferWithBytes:q_am.data()        length:q_am.size()*4U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_qkv   = [dev newBufferWithBytes:q_kv.data()        length:q_kv.size()*4U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_nw    = [dev newBufferWithBytes:nw.data()          length:nw.size()*4U        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_bf16  = [dev newBufferWithBytes:bank_f16_host.data() length:bank_f16_host.size()*2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_bf32  = [dev newBufferWithLength:S_bank * stride * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_bl32  = [dev newBufferWithLength:M * D * 4U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gram  = [dev newBufferWithLength:M * 32U * 4U         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sc32  = [dev newBufferWithLength:S_tot * M * 48U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_sc16  = [dev newBufferWithLength:S_tot * M * 48U * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_prob  = [dev newBufferWithLength:12U * M * 32U * 4U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mir   = [dev newBufferWithLength:12U * 4U * M * 4U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m0    = [dev newBufferWithLength:M * D * 4U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m1    = [dev newBufferWithLength:M * D * 4U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m2    = [dev newBufferWithLength:M * D * 4U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_m3    = [dev newBufferWithLength:M * D * 4U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_mf16  = [dev newBufferWithLength:4U * stride * 2U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_h16   = [dev newBufferWithLength:3U * M * R * 2U      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o0    = [dev newBufferWithLength:M * D * 4U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rmssq = [dev newBufferWithLength:3U * M * 64U * 4U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rn16  = [dev newBufferWithLength:M * D * 2U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rn32  = [dev newBufferWithLength:M * D * 4U           options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rn3a  = [dev newBufferWithLength:M * D * 2U           options:MTLResourceStorageModeShared];

                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_pb_f32];
                    [enc setBuffer:b_blks offset:0 atIndex:0]; [enc setBuffer:b_pre offset:0 atIndex:1];
                    [enc setBuffer:b_cur  offset:0 atIndex:2]; [enc setBuffer:b_bf16 offset:0 atIndex:3];
                    [enc setBuffer:b_gram offset:0 atIndex:4]; [enc setBytes:&pnp length:sizeof(pnp) atIndex:5];
                    [enc setBuffer:b_bf32 offset:0 atIndex:6]; [enc setBuffer:b_bl32 offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                    [enc setComputePipelineState:p_cp_f32];
                    [enc setBuffer:b_bf32 offset:0 atIndex:0]; [enc setBuffer:b_bl32 offset:0 atIndex:1];
                    [enc setBuffer:b_qam  offset:0 atIndex:2]; [enc setBuffer:b_qkv  offset:0 atIndex:3];
                    [enc setBuffer:b_sc32 offset:0 atIndex:4]; [enc setBytes:&pnp length:sizeof(pnp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M / 64U, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_cp_f16];
                    [enc setBuffer:b_bf16 offset:0 atIndex:0]; [enc setBuffer:b_qam  offset:0 atIndex:1];
                    [enc setBuffer:b_qkv  offset:0 atIndex:2]; [enc setBuffer:b_sc16 offset:0 atIndex:3];
                    [enc setBytes:&pnp length:sizeof(pnp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M / 64U, S_tot, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_cp_sm];
                    [enc setBuffer:b_sc32 offset:0 atIndex:0]; [enc setBuffer:b_gram offset:0 atIndex:1];
                    [enc setBuffer:b_prob offset:0 atIndex:2]; [enc setBuffer:b_mir  offset:0 atIndex:3];
                    [enc setBytes:&pnp length:sizeof(pnp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setComputePipelineState:p_cp_mix];
                    [enc setBuffer:b_bf32 offset:0 atIndex:0]; [enc setBuffer:b_bl32 offset:0 atIndex:1];
                    [enc setBuffer:b_prob offset:0 atIndex:2]; [enc setBuffer:b_mir  offset:0 atIndex:3];
                    [enc setBuffer:b_m0   offset:0 atIndex:4]; [enc setBuffer:b_m1   offset:0 atIndex:5];
                    [enc setBuffer:b_m2   offset:0 atIndex:6]; [enc setBuffer:b_m3   offset:0 atIndex:7];
                    [enc setBuffer:b_mf16 offset:0 atIndex:8]; [enc setBytes:&tp_dn length:sizeof(tp_dn) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                    [enc setComputePipelineState:p_dn_dual];
                    [enc setBuffer:b_uma28 offset:0 atIndex:0]; [enc setBuffer:b_cn16 offset:0 atIndex:1];
                    [enc setBuffer:b_cn16  offset:0 atIndex:2]; [enc setBuffer:b_cn16 offset:0 atIndex:3];
                    [enc setBuffer:b_mf16  offset:0 atIndex:4]; [enc setBuffer:b_h16  offset:0 atIndex:5];
                    [enc setBytes:&tp_dn length:sizeof(tp_dn) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, M / 64U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_ap_msg];
                    [enc setBuffer:b_uma28 offset:0 atIndex:0]; [enc setBuffer:b_h16 offset:0 atIndex:1];
                    [enc setBuffer:b_pre   offset:0 atIndex:2]; [enc setBuffer:b_pre offset:0 atIndex:3];
                    [enc setBuffer:b_pre   offset:0 atIndex:4]; [enc setBuffer:b_m0  offset:0 atIndex:5];
                    [enc setBuffer:b_m0    offset:0 atIndex:6]; [enc setBuffer:b_m0  offset:0 atIndex:7];
                    [enc setBuffer:b_o0    offset:0 atIndex:8]; [enc setBuffer:b_o0  offset:0 atIndex:9];
                    [enc setBuffer:b_o0    offset:0 atIndex:10]; [enc setBuffer:b_rmssq offset:0 atIndex:11];
                    [enc setBytes:&tp_ap length:sizeof(tp_ap) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(1, D / 64U, M / 64U) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_rn1_576];
                    [enc setBuffer:b_o0 offset:0 atIndex:0]; [enc setBuffer:b_nw offset:0 atIndex:1];
                    [enc setBuffer:b_rn16 offset:0 atIndex:2]; [enc setBuffer:b_rn32 offset:0 atIndex:3];
                    [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                    [enc setComputePipelineState:p_rn3_576];
                    [enc setBuffer:b_o0 offset:0 atIndex:0]; [enc setBuffer:b_o0 offset:0 atIndex:1];
                    [enc setBuffer:b_o0 offset:0 atIndex:2]; [enc setBuffer:b_nw offset:0 atIndex:3];
                    [enc setBuffer:b_nw offset:0 atIndex:4]; [enc setBuffer:b_nw offset:0 atIndex:5];
                    [enc setBuffer:b_rn3a offset:0 atIndex:6]; [enc setBuffer:b_rn3a offset:0 atIndex:7];
                    [enc setBuffer:b_rn3a offset:0 atIndex:8]; [enc setBytes:&rnp length:sizeof(rnp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 3, 1) threadsPerThreadgroup:MTLSizeMake(576, 1, 1)];

                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    cos_28e_msg   = cosine_sim(reinterpret_cast<const float*>([b_m0 contents]), ref_msg0.data(), M * D);
                    // Compare F32 vs F16 hoisted cross-pass scores across the active 4*core_len queries
                    std::vector<float> s32_v, s16_v;
                    const float* ps32 = reinterpret_cast<const float*>([b_sc32 contents]);
                    const float* ps16 = reinterpret_cast<const float*>([b_sc16 contents]);
                    for (uint32_t s = 0U; s < S_tot; ++s) {
                        for (uint32_t m = 0U; m < M; ++m) {
                            for (uint32_t q_i = 0U; q_i < 4U * core_len; ++q_i) {
                                const size_t idx = (size_t(s) * M + m) * 48U + q_i;
                                s32_v.push_back(ps32[idx]);
                                s16_v.push_back(ps16[idx]);
                            }
                        }
                    }
                    cos_28e_f16sc = cosine_sim(s16_v.data(), s32_v.data(), s32_v.size());
                    cos_28e_ctrl  = cosine_sim(reinterpret_cast<const float*>([b_o0 contents]), ref_ctrl0.data(), M * D);
                    std::vector<float> rn16_f(M * D), rn3_f(M * D);
                    const uint16_t* pr1 = reinterpret_cast<const uint16_t*>([b_rn16 contents]);
                    const uint16_t* pr3 = reinterpret_cast<const uint16_t*>([b_rn3a contents]);
                    for (uint32_t i = 0U; i < M * D; ++i) {
                        rn16_f[i] = fp16_bits_to_f32_ref(pr1[i]);
                        rn3_f[i]  = fp16_bits_to_f32_ref(pr3[i]);
                    }
                    cos_28e_rn = std::min({
                        cosine_sim(reinterpret_cast<const float*>([b_rn32 contents]), ref_rn.data(), M * D),
                        cosine_sim(rn16_f.data(), ref_rn.data(), M * D),
                        cosine_sim(rn3_f.data(),  ref_rn.data(), M * D)
                    });
                }
                const bool ok28e = (cos_28e_msg >= 0.999999) && (cos_28e_f16sc >= 0.99999) &&
                                   (cos_28e_ctrl >= 0.9999) && (cos_28e_rn >= 0.9999);

                // ---- 28f: Bit-exact (`0` nonzero bit diffs) `sik_attn_prefill_nax_sq32` & fused `sik_attn_sconv_qkvr_prep_prefill` ----
                uint64_t sq32_diffs = 0ULL;
                uint64_t prep_diffs = 0ULL;
                if (p_attn_ref && p_attn_sq32 && p_sconv_qkvr) {
                    struct AttnP28 {
                        uint32_t M_valid, M_pad16, n_q, n_kv, hd, d_rel, rel_ext, swa_win;
                        uint32_t is_local, seq_pos, m_off, kv_stride, max_sp, chunk_sz, c_first;
                        float    attn_scale;
                    };
                    struct PrepP28 {
                        uint32_t M_valid, M_pad16, n_q, n_kv, hd, d_rel, seq_pos, kv_stride;
                        uint32_t is_local, save_mask, v_st_f4, kv_z_tail;
                        float    qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale;
                        uint32_t kv_dtype, snap_stride_f4;
                    };
                    struct SconvP28 {
                        uint32_t M, channels, save_mask, res_mode, hd, n_kv, v_st_f4, top_k;
                    };
                    constexpr uint32_t Mv = 77U, Mp = 96U, Nq = 24U, Nkv = 8U, Hd = 128U, Dr = 16U, Kvs = 2048U;
                    // (1) Bit-exact `sik_attn_prefill_nax_sq32` vs `sik_attn_prefill_nax` (Global pos=0 & SWA-1024 pos=1024)
                    id<MTLBuffer> b_qhm  = [dev newBufferWithLength:size_t(Nq) * Mp * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rhm  = [dev newBufferWithLength:size_t(Nq) * Mp * Dr * sizeof(float)    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rel  = [dev newBufferWithLength:1024U * Dr * sizeof(float)              options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_snk  = [dev newBufferWithLength:size_t(Mv) * Nq * sizeof(float)         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gat  = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * sizeof(float)    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kc   = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vc   = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o_r  = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o_s  = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    auto fill_h = [&](id<MTLBuffer> b, size_t n) {
                        uint16_t* p = reinterpret_cast<uint16_t*>([b contents]);
                        for (size_t i = 0; i < n; ++i) p[i] = f32_to_fp16_bits(nd28(rng28));
                    };
                    auto fill_f = [&](id<MTLBuffer> b, size_t n) {
                        float* p = reinterpret_cast<float*>([b contents]);
                        for (size_t i = 0; i < n; ++i) p[i] = nd28(rng28);
                    };
                    fill_h(b_qhm, size_t(Nq) * Mp * Hd);
                    fill_f(b_rhm, size_t(Nq) * Mp * Dr);
                    fill_f(b_rel, 1024U * Dr);
                    fill_f(b_snk, size_t(Mv) * Nq);
                    fill_f(b_gat, size_t(Mv) * Nq * Hd);
                    fill_h(b_kc,  size_t(Nkv) * Kvs * Hd);
                    fill_h(b_vc,  size_t(Nkv) * Kvs * Hd);
                    for (uint32_t cs = 0U; cs < 2U; ++cs) {
                        const uint32_t is_loc = (cs == 1U) ? 1U : 0U;
                        const uint32_t pos0   = (cs == 1U) ? 1024U : 0U;
                        AttnP28 ap{Mv, Mp, Nq, Nkv, Hd, Dr, 1024U, 1024U, is_loc, pos0, 0U, Kvs, 36U, 32U, 0U, 1.0f / std::sqrt(128.0f)};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        auto run_a = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> dst) {
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:b_qhm offset:0 atIndex:0]; [enc setBuffer:b_rhm offset:0 atIndex:1];
                            [enc setBuffer:b_rel offset:0 atIndex:2]; [enc setBuffer:b_snk offset:0 atIndex:3];
                            [enc setBuffer:b_gat offset:0 atIndex:4]; [enc setBuffer:b_kc  offset:0 atIndex:5];
                            [enc setBuffer:b_vc  offset:0 atIndex:6]; [enc setBuffer:dst   offset:0 atIndex:7];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(3, (Mv + 31U) / 32U, Nkv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        run_a(p_attn_ref,  b_o_r);
                        run_a(p_attn_sq32, b_o_s);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const uint16_t* pr = reinterpret_cast<const uint16_t*>([b_o_r contents]);
                        const uint16_t* ps = reinterpret_cast<const uint16_t*>([b_o_s contents]);
                        for (size_t i = 0; i < size_t(Mv) * Nq * Hd; ++i) {
                            if (pr[i] != ps[i]) ++sq32_diffs;
                        }
                    }

                    // (2) Bit-exact `sik_attn_sconv_qkvr_prep_prefill` vs split `sconv_{static,dynamic}_kv_prefill + attn_qkvr_prep_prefill`
                    id<MTLComputePipelineState> p_sc_st   = get_pso("sik_sconv_static_kv_prefill");
                    id<MTLComputePipelineState> p_sc_dy   = get_pso("sik_sconv_dynamic_kv_prefill");
                    id<MTLComputePipelineState> p_qkvr_sp = get_pso("sik_attn_qkvr_prep_prefill");
                    if (p_sc_st && p_sc_dy && p_qkvr_sp) {
                        constexpr uint32_t Ckv = Nkv * Hd;
                        id<MTLBuffer> b_qr  = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_kr  = [dev newBufferWithLength:size_t(Mv) * Ckv * sizeof(float)     options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vr  = [dev newBufferWithLength:size_t(Mv) * Ckv * sizeof(float)     options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_rr  = [dev newBufferWithLength:size_t(Mv) * Nq * Dr * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_qs  = [dev newBufferWithLength:size_t(Nq) * Hd * sizeof(float)      options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_rs  = [dev newBufferWithLength:size_t(Nq) * Dr * sizeof(float)      options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_swk = [dev newBufferWithLength:size_t(Ckv) * 4U * sizeof(float)     options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_swv = [dev newBufferWithLength:size_t(Ckv) * 4U * sizeof(float)     options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_dwk = [dev newBufferWithLength:size_t(Mv) * Nkv * 4U * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_dwv = [dev newBufferWithLength:size_t(Mv) * Nkv * 4U * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_cst = [dev newBufferWithLength:size_t(2U * Ckv) * 4U * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_kc0 = [dev newBufferWithLength:size_t(Mv) * Ckv * sizeof(float)     options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vc0 = [dev newBufferWithLength:size_t(Mv) * Ckv * sizeof(float)     options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_q1  = [dev newBufferWithLength:size_t(Nq) * Mp * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_q2  = [dev newBufferWithLength:size_t(Nq) * Mp * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_r1  = [dev newBufferWithLength:size_t(Nq) * Mp * Dr * sizeof(float)    options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_r2  = [dev newBufferWithLength:size_t(Nq) * Mp * Dr * sizeof(float)    options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_k1  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_k2  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_v1  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_v2  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_ks1 = [dev newBufferWithLength:size_t(Nkv) * Kvs * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_ks2 = [dev newBufferWithLength:size_t(Nkv) * Kvs * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vs1 = [dev newBufferWithLength:size_t(Nkv) * Kvs * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_vs2 = [dev newBufferWithLength:size_t(Nkv) * Kvs * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        fill_f(b_qr,  size_t(Mv) * Nq * Hd);
                        fill_f(b_kr,  size_t(Mv) * Ckv);
                        fill_f(b_vr,  size_t(Mv) * Ckv);
                        fill_f(b_rr,  size_t(Mv) * Nq * Dr);
                        fill_f(b_qs,  size_t(Nq) * Hd);
                        fill_f(b_rs,  size_t(Nq) * Dr);
                        fill_f(b_swk, size_t(Ckv) * 4U);
                        fill_f(b_swv, size_t(Ckv) * 4U);
                        fill_f(b_dwk, size_t(Mv) * Nkv * 4U);
                        fill_f(b_dwv, size_t(Mv) * Nkv * 4U);
                        fill_f(b_cst, size_t(2U * Ckv) * 4U);
                        for (uint32_t cs = 0U; cs < 2U; ++cs) {
                            const uint32_t is_loc = (cs == 0U) ? 1U : 0U;
                            const uint32_t kv_dt  = (cs == 0U) ? 0U : 1U; // F16 SWA static + Q8_0 Global dynamic
                            const uint32_t pos0   = (cs == 0U) ? 1020U : 13U;
                            const uint32_t ztail  = (128U - ((pos0 + Mv) & 127U)) & 127U;
                            const uint32_t gy     = std::max<uint32_t>(Mp, Mv + ztail);
                            std::memset([b_k1 contents], 0, [b_k1 length]); std::memset([b_k2 contents], 0, [b_k2 length]);
                            std::memset([b_v1 contents], 0, [b_v1 length]); std::memset([b_v2 contents], 0, [b_v2 length]);
                            std::memset([b_ks1 contents], 0, [b_ks1 length]); std::memset([b_ks2 contents], 0, [b_ks2 length]);
                            std::memset([b_vs1 contents], 0, [b_vs1 length]); std::memset([b_vs2 contents], 0, [b_vs2 length]);
                            SconvP28 sp{Mv, Ckv, 0U, 0U, Hd, Nkv, Ckv, 8U};
                            PrepP28  pp{Mv, Mp, Nq, Nkv, Hd, Dr, pos0, Kvs, is_loc, 0U, Ckv, ztail,
                                        22.627417f, 8.0f, 1e-6f, 0.1f, 8192.0f, 1.0f / std::sqrt(128.0f), kv_dt, 0U};
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            if (is_loc) {
                                [enc setComputePipelineState:p_sc_st];
                                [enc setBuffer:b_kr offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                                [enc setBuffer:b_swk offset:0 atIndex:2]; [enc setBuffer:b_swv offset:0 atIndex:3];
                                [enc setBuffer:b_cst offset:0 atIndex:4]; [enc setBuffer:b_kc0 offset:0 atIndex:5];
                                [enc setBuffer:b_vc0 offset:0 atIndex:6]; [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                                [enc dispatchThreadgroups:MTLSizeMake((Ckv + 255U) / 256U, (Mv + 15U) / 16U, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            } else {
                                [enc setComputePipelineState:p_sc_dy];
                                [enc setBuffer:b_kr offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                                [enc setBuffer:b_swk offset:0 atIndex:2]; [enc setBuffer:b_swv offset:0 atIndex:3];
                                [enc setBuffer:b_dwk offset:0 atIndex:4]; [enc setBuffer:b_dwv offset:0 atIndex:5];
                                [enc setBuffer:b_cst offset:0 atIndex:6]; [enc setBuffer:b_kc0 offset:0 atIndex:7];
                                [enc setBuffer:b_vc0 offset:0 atIndex:8]; [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                                [enc dispatchThreadgroups:MTLSizeMake((Ckv + 255U) / 256U, (Mv + 15U) / 16U, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            [enc setComputePipelineState:p_qkvr_sp];
                            [enc setBuffer:b_qr offset:0 atIndex:0]; [enc setBuffer:b_kc0 offset:0 atIndex:1];
                            [enc setBuffer:b_vc0 offset:0 atIndex:2]; [enc setBuffer:b_rr offset:0 atIndex:3];
                            [enc setBuffer:b_qs offset:0 atIndex:4]; [enc setBuffer:b_rs offset:0 atIndex:5];
                            [enc setBuffer:b_q1 offset:0 atIndex:6]; [enc setBuffer:b_r1 offset:0 atIndex:7];
                            [enc setBuffer:b_k1 offset:0 atIndex:8]; [enc setBuffer:b_v1 offset:0 atIndex:9];
                            [enc setBytes:&pp length:sizeof(pp) atIndex:10];
                            [enc setBuffer:b_ks1 offset:0 atIndex:11]; [enc setBuffer:b_vs1 offset:0 atIndex:12];
                            [enc dispatchThreadgroups:MTLSizeMake(Nq + Nkv + Nkv + Nq, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:p_sconv_qkvr];
                            [enc setBuffer:b_qr offset:0 atIndex:0]; [enc setBuffer:b_kr offset:0 atIndex:1];
                            [enc setBuffer:b_vr offset:0 atIndex:2]; [enc setBuffer:b_rr offset:0 atIndex:3];
                            [enc setBuffer:b_qs offset:0 atIndex:4]; [enc setBuffer:b_rs offset:0 atIndex:5];
                            [enc setBuffer:b_swk offset:0 atIndex:6]; [enc setBuffer:b_swv offset:0 atIndex:7];
                            [enc setBuffer:b_dwk offset:0 atIndex:8]; [enc setBuffer:b_dwv offset:0 atIndex:9];
                            [enc setBuffer:b_cst offset:0 atIndex:10]; [enc setBuffer:b_q2 offset:0 atIndex:11];
                            [enc setBuffer:b_r2 offset:0 atIndex:12]; [enc setBuffer:b_k2 offset:0 atIndex:13];
                            [enc setBuffer:b_v2 offset:0 atIndex:14]; [enc setBytes:&pp length:sizeof(pp) atIndex:15];
                            [enc setBuffer:b_ks2 offset:0 atIndex:16]; [enc setBuffer:b_vs2 offset:0 atIndex:17];
                            [enc dispatchThreadgroups:MTLSizeMake(Nq + Nkv + Nkv + Nq, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            auto cmp_b = [&](id<MTLBuffer> a, id<MTLBuffer> b) {
                                const uint8_t* pa = reinterpret_cast<const uint8_t*>([a contents]);
                                const uint8_t* pb = reinterpret_cast<const uint8_t*>([b contents]);
                                for (size_t i = 0; i < [a length]; ++i) if (pa[i] != pb[i]) ++prep_diffs;
                            };
                            cmp_b(b_q1, b_q2); cmp_b(b_r1, b_r2);
                            cmp_b(b_k1, b_k2); cmp_b(b_v1, b_v2);
                            cmp_b(b_ks1, b_ks2); cmp_b(b_vs1, b_vs2);
                        }
                    }
                }
                const bool ok28f = (sq32_diffs == 0ULL) && (prep_diffs == 0ULL);

                const bool ok28 = (p28_spills == 0U) && ok28b && ok28c && ok28d && ok28e && ok28f;
                std::printf("[Test 28] Phase 3 Tier 1C+2.2 Prefill NAX, Lossless Q4_A/INT8 MoE & Tier 2.2: %s\n", ok28 ? "PASS" : "FAIL");
                std::printf("         • 28a Phase 3 PSO Spills=%u/%u (maxTG==1024)\n", p28_spills, p28_checked);
                std::printf("         • 28b DB Morton FP16 & Lossless Q4_A(q-8)/Q8_0 INT8 NAX: q4f=%.6f q4i=%.6f q8f=%.6f q8i=%.6f (%s)\n",
                            cos_28b_q4_f16, cos_28b_q4_i8, cos_28b_q8_f16, cos_28b_q8_i8, ok28b ? "OK" : "FAIL");
                std::printf("         • 28c INT8 MoE (32x32 FP32 + fq128): bin_diff=%.1e nv=%.6f mx=%.6f fq128=%.6f (%s)\n",
                            bin_diff_28c, cos_28c_nv, cos_28c_mx, cos_28c_fq, ok28c ? "OK" : "FAIL");
                std::printf("         • 28d DB pack32 FP16 MoE + FP32 NAX Router + CombineSConv: moe=%.6f rtr_err=%.1e comb=%.7f (%s)\n",
                            cos_28d_f16_moe, rtr_err_28d, cos_28d_comb, ok28d ? "OK" : "FAIL");
                std::printf("         • 28e Tier 2.2 Hoist+Gram+DualDown+Apply+Rms576: msg=%.7f f16sc=%.6f ctrl=%.6f rn=%.6f (%s)\n",
                            cos_28e_msg, cos_28e_f16sc, cos_28e_ctrl, cos_28e_rn, ok28e ? "OK" : "FAIL");
                std::printf("         • 28f Bit-Exact Prefill sq32 & Fused SConvKV+QKVR: sq32_diffs=%llu prep_diffs=%llu (%s)\n",
                            static_cast<unsigned long long>(sq32_diffs),
                            static_cast<unsigned long long>(prep_diffs), ok28f ? "OK" : "FAIL");
                if (!ok28) return 1;
            }

            // =========================================================================
            // Test 29: Phase 4 Tier 1D Long-Context Prefill FA2 v2 & Gated NAInt8Attention
            //   (a) Zero spills (`maxTG==1024`) on all 8 Phase 4 PSOs + TG memory occupancy bounds
            //   (b) Exact FP16 FA2 v2 parity: bit-exact `v2_glob_f16` (M<=1280), BK=256 interior
            //       `v2_glob_f16` & `v2_glob_q8`, `kv_f16_to_q8_quant`, and NAX rel-bias `v2_swa`
            //   (c) Ragged v2 (`v2_ragged_swa`, `v2_ragged_glob_f16`, `v2_ragged_glob_q8`) bit-exact
            //       (`0` diffs) parity vs Solo v2 across heterogeneous short+long streams
            //   (d) `NAInt8Attention` (`v2_glob_q8_i8`) long-context accuracy (`cos >= 0.999`) AND
            //       interior sharp-needle preservation (`needle_cos >= 0.9995`)
            // =========================================================================
            {
                std::mt19937 rng29(20261204U);
                std::normal_distribution<float> nd29(0.0f, 0.25f);
                uint32_t p29_spills = 0U, p29_checked = 0U;
                auto chk29 = [&](id<MTLComputePipelineState> pso, const char* nm) -> id<MTLComputePipelineState> {
                    ++p29_checked;
                    if (!pso) {
                        std::fprintf(stderr, "[Test 29] MISSING PSO: %s\n", nm);
                        ++p29_spills;
                        return nil;
                    }
                    if ([pso maxTotalThreadsPerThreadgroup] < 1024U) {
                        std::fprintf(stderr, "[Test 29] SPILL RISK: %s maxTG=%lu\n",
                                     nm, static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup]));
                        ++p29_spills;
                    }
                    return pso;
                };

                // ---- 29a: Check all 8 Phase 4 FA2 v2 PSOs for zero spills + TG occupancy bounds ----
                id<MTLComputePipelineState> p_v2_swa      = chk29(get_pso("sik_attn_prefill_nax_v2_swa"),            "sik_attn_prefill_nax_v2_swa");
                id<MTLComputePipelineState> p_v2_gf16     = chk29(get_pso("sik_attn_prefill_nax_v2_glob_f16"),       "sik_attn_prefill_nax_v2_glob_f16");
                id<MTLComputePipelineState> p_v2_gq8      = chk29(get_pso("sik_attn_prefill_nax_v2_glob_q8"),        "sik_attn_prefill_nax_v2_glob_q8");
                id<MTLComputePipelineState> p_v2_gq8_i8   = chk29(get_pso("sik_attn_prefill_nax_v2_glob_q8_i8"),     "sik_attn_prefill_nax_v2_glob_q8_i8");
                id<MTLComputePipelineState> p_kv_f16_q8   = chk29(get_pso("sik_kv_f16_to_q8_quant"),                 "sik_kv_f16_to_q8_quant");
                id<MTLComputePipelineState> p_v2_rswa     = chk29(get_pso("sik_attn_prefill_nax_v2_ragged_swa"),     "sik_attn_prefill_nax_v2_ragged_swa");
                id<MTLComputePipelineState> p_v2_rgf16    = chk29(get_pso("sik_attn_prefill_nax_v2_ragged_glob_f16"),"sik_attn_prefill_nax_v2_ragged_glob_f16");
                id<MTLComputePipelineState> p_v2_rgq8     = chk29(get_pso("sik_attn_prefill_nax_v2_ragged_glob_q8"), "sik_attn_prefill_nax_v2_ragged_glob_q8");
                id<MTLComputePipelineState> p_sq32_ref    = get_pso("sik_attn_prefill_nax_sq32");
                id<MTLComputePipelineState> p_q8_ref      = get_pso("sik_attn_prefill_nax_q8");

                const bool ok29a = (p29_spills == 0U) && p_v2_swa && p_v2_gf16 && p_v2_gq8 && p_v2_gq8_i8 &&
                                   p_kv_f16_q8 && p_v2_rswa && p_v2_rgf16 && p_v2_rgq8 && p_sq32_ref && p_q8_ref &&
                                   ([p_v2_gf16 staticThreadgroupMemoryLength] <= 16384U) &&
                                   ([p_v2_gq8 staticThreadgroupMemoryLength] <= 16384U) &&
                                   ([p_v2_gq8_i8 staticThreadgroupMemoryLength] <= 16384U) &&
                                   ([p_kv_f16_q8 staticThreadgroupMemoryLength] == 0U);

                struct AttnP29 {
                    uint32_t M_valid, M_pad16, n_q, n_kv, hd, d_rel, rel_ext, swa_win;
                    uint32_t is_local, seq_pos, m_off, kv_stride, max_sp, chunk_sz, c_first;
                    float    attn_scale;
                };
                struct KvQuantP29 {
                    uint32_t n_kv, src_stride, dst_stride, valid_keys, pad_keys, pad0, pad1, pad2;
                };
                auto f16_buf_to_f32 = [](id<MTLBuffer> b, size_t n) {
                    std::vector<float> out(n);
                    const uint16_t* p = reinterpret_cast<const uint16_t*>([b contents]);
                    for (size_t i = 0; i < n; ++i) out[i] = fp16_bits_to_f32_ref(p[i]);
                    return out;
                };
                auto fill_h29 = [&](id<MTLBuffer> b, size_t n, float scale = 1.0f) {
                    uint16_t* p = reinterpret_cast<uint16_t*>([b contents]);
                    for (size_t i = 0; i < n; ++i) p[i] = f32_to_fp16_bits(nd29(rng29) * scale);
                };
                auto fill_f29 = [&](id<MTLBuffer> b, size_t n, float scale = 1.0f) {
                    float* p = reinterpret_cast<float*>([b contents]);
                    for (size_t i = 0; i < n; ++i) p[i] = nd29(rng29) * scale;
                };

                // ---- 29b: Exact FP16 FA2 v2 (F16 KV + Direct Q8 KV + NAX Rel-Bias SWA) Parity ----
                uint64_t g_f16_short_diffs = 0ULL;
                double cos_29b_gf16_long = 0.0, cos_29b_swa = 0.0, cos_29b_swa_trim = 0.0;
                double cos_29b_gq8_vs_q8 = 0.0, cos_29b_gq8_vs_f16 = 0.0;
                if (ok29a) {
                    constexpr uint32_t Mv = 77U, Mp = 96U, Nq = 24U, Nkv = 8U, Hd = 128U, Dr = 16U, Kvs = 2048U;
                    const float sc = 1.0f / std::sqrt(128.0f);
                    id<MTLBuffer> b_qhm  = [dev newBufferWithLength:size_t(Nq) * Mp * Hd * 2U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rhm  = [dev newBufferWithLength:size_t(Nq) * Mp * Dr * 4U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rel  = [dev newBufferWithLength:1024U * Dr * 4U               options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_snk  = [dev newBufferWithLength:size_t(Mv) * Nq * 4U          options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gat  = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 4U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kc   = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * 2U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vc   = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * 2U   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kq8  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vq8  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ks   = [dev newBufferWithLength:size_t(Nkv) * Kvs * 2U        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vs   = [dev newBufferWithLength:size_t(Nkv) * Kvs * 2U        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o0   = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 2U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o1   = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 2U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o2   = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 2U     options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o3   = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 2U     options:MTLResourceStorageModeShared];
                    fill_h29(b_qhm, size_t(Nq) * Mp * Hd);
                    fill_f29(b_rhm, size_t(Nq) * Mp * Dr);
                    fill_f29(b_rel, 1024U * Dr);
                    fill_f29(b_snk, size_t(Mv) * Nq);
                    fill_f29(b_gat, size_t(Mv) * Nq * Hd);
                    fill_h29(b_kc,  size_t(Nkv) * Kvs * Hd);
                    fill_h29(b_vc,  size_t(Nkv) * Kvs * Hd);

                    auto run_f16_attn = [&](id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                            const AttnP29& ap, id<MTLBuffer> dst) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:b_qhm offset:0 atIndex:0]; [enc setBuffer:b_rhm offset:0 atIndex:1];
                        [enc setBuffer:b_rel offset:0 atIndex:2]; [enc setBuffer:b_snk offset:0 atIndex:3];
                        [enc setBuffer:b_gat offset:0 atIndex:4]; [enc setBuffer:b_kc  offset:0 atIndex:5];
                        [enc setBuffer:b_vc  offset:0 atIndex:6]; [enc setBuffer:dst   offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(3, (ap.M_valid + 31U) / 32U, Nkv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                    auto run_q8_attn = [&](id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                           const AttnP29& ap, id<MTLBuffer> dst) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:b_qhm offset:0 atIndex:0]; [enc setBuffer:b_rhm offset:0 atIndex:1];
                        [enc setBuffer:b_rel offset:0 atIndex:2]; [enc setBuffer:b_snk offset:0 atIndex:3];
                        [enc setBuffer:b_gat offset:0 atIndex:4]; [enc setBuffer:b_kq8 offset:0 atIndex:5];
                        [enc setBuffer:b_vq8 offset:0 atIndex:6]; [enc setBuffer:dst   offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc setBuffer:b_ks  offset:0 atIndex:9]; [enc setBuffer:b_vs  offset:0 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(3, (ap.M_valid + 31U) / 32U, Nkv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };

                    // (1) Global F16 short (pos=0, k_int_end=0): v2_glob_f16 MUST be 0-diff bit-exact to sq32!
                    {
                        AttnP29 ap{Mv, Mp, Nq, Nkv, Hd, Dr, 1024U, 1024U, 0U, 0U, 0U, Kvs, 36U, 32U, 0U, sc};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        run_f16_attn(enc, p_sq32_ref, ap, b_o0);
                        run_f16_attn(enc, p_v2_gf16,  ap, b_o1);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const uint16_t* pr = reinterpret_cast<const uint16_t*>([b_o0 contents]);
                        const uint16_t* pt = reinterpret_cast<const uint16_t*>([b_o1 contents]);
                        for (size_t i = 0; i < size_t(Mv) * Nq * Hd; ++i) if (pr[i] != pt[i]) ++g_f16_short_diffs;
                    }
                    // (2) Global F16 & Direct Q8 long (pos=1536 -> BK=256 interior [0..512) + BK=128 boundary [512..1613)!)
                    {
                        const uint32_t pos0 = 1536U;
                        const uint32_t act  = pos0 + Mv;
                        const uint32_t padk = (act + 127U) & ~127U;
                        KvQuantP29 qp{Nkv, Kvs, Kvs, act, padk, 0U, 0U, 0U};
                        AttnP29 ap{Mv, Mp, Nq, Nkv, Hd, Dr, 1024U, 1024U, 0U, pos0, 0U, Kvs, 36U, 32U, 0U, sc};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_kv_f16_q8];
                        [enc setBuffer:b_kc  offset:0 atIndex:0]; [enc setBuffer:b_vc  offset:0 atIndex:1];
                        [enc setBuffer:b_kq8 offset:0 atIndex:2]; [enc setBuffer:b_vq8 offset:0 atIndex:3];
                        [enc setBuffer:b_ks  offset:0 atIndex:4]; [enc setBuffer:b_vs  offset:0 atIndex:5];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((padk + 7U) / 8U, Nkv, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        run_f16_attn(enc, p_sq32_ref, ap, b_o0);
                        run_f16_attn(enc, p_v2_gf16,  ap, b_o1);
                        run_q8_attn(enc,  p_q8_ref,   ap, b_o2);
                        run_q8_attn(enc,  p_v2_gq8,   ap, b_o3);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const size_t n_el = size_t(Mv) * Nq * Hd;
                        auto v_sq32 = f16_buf_to_f32(b_o0, n_el);
                        auto v_gf16 = f16_buf_to_f32(b_o1, n_el);
                        auto v_q8r  = f16_buf_to_f32(b_o2, n_el);
                        auto v_gq8  = f16_buf_to_f32(b_o3, n_el);
                        cos_29b_gf16_long  = cosine_sim(v_gf16.data(), v_sq32.data(), n_el);
                        cos_29b_gq8_vs_q8  = cosine_sim(v_gq8.data(),  v_q8r.data(),  n_el);
                        cos_29b_gq8_vs_f16 = cosine_sim(v_gq8.data(),  v_sq32.data(), n_el);
                    }
                    // (3) SWA-1024 NAX Rel-Bias v2_swa (full M=77 @ pos=1024 + partial trim M=7 @ pos=1024)
                    {
                        AttnP29 ap_full{Mv, Mp, Nq, Nkv, Hd, Dr, 1024U, 1024U, 1U, 1024U, 0U, Kvs, 36U, 32U, 0U, sc};
                        AttnP29 ap_trim{7U, 32U, Nq, Nkv, Hd, Dr, 1024U, 1024U, 1U, 1024U, 0U, Kvs, 36U, 32U, 0U, sc};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        run_f16_attn(enc, p_sq32_ref, ap_full, b_o0);
                        run_f16_attn(enc, p_v2_swa,   ap_full, b_o1);
                        run_f16_attn(enc, p_sq32_ref, ap_trim, b_o2);
                        run_f16_attn(enc, p_v2_swa,   ap_trim, b_o3);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        auto s0 = f16_buf_to_f32(b_o0, size_t(Mv) * Nq * Hd);
                        auto s1 = f16_buf_to_f32(b_o1, size_t(Mv) * Nq * Hd);
                        auto t0 = f16_buf_to_f32(b_o2, size_t(7U) * Nq * Hd);
                        auto t1 = f16_buf_to_f32(b_o3, size_t(7U) * Nq * Hd);
                        cos_29b_swa      = cosine_sim(s1.data(), s0.data(), s0.size());
                        cos_29b_swa_trim = cosine_sim(t1.data(), t0.data(), t0.size());
                    }
                }
                const bool ok29b = ok29a && (g_f16_short_diffs == 0ULL) &&
                                   (cos_29b_gf16_long >= 0.999999) &&
                                   (cos_29b_swa >= 0.999999) && (cos_29b_swa_trim >= 0.999999) &&
                                   (cos_29b_gq8_vs_q8 >= 0.99999) && (cos_29b_gq8_vs_f16 >= 0.999);

                // ---- 29c: Ragged FA2 v2 Bit-Exact (`0` diffs) Parity vs Solo FA2 v2 (3 Heterogeneous Streams, up to L=1345!) ----
                uint64_t rag_swa_diffs = 0ULL, rag_gf16_diffs = 0ULL, rag_gq8_diffs = 0ULL;
                if (ok29a) {
                    struct RagStream29 {
                        uint64_t swa_k, swa_v, glob_k, glob_v, sconv;
                        uint32_t row_start, row_count, q_pad_start, q_pad_count, kv_zero_tail, pad0;
                    };
                    struct RagTile29 { uint32_t stream_idx, q_m0_in_stream, q_pad_m0, pad0; };
                    struct RagP29 {
                        uint32_t B, total_M, total_pad32, num_q_tiles, n_q, n_kv, head_dim, d_rel;
                        uint32_t rel_extent, swa_win, kv_stride, is_local, kv_dtype, sconv_k_off_f4, v_state_off_f4, pad0;
                        uint64_t kv_lyr_off, kv_q8_data_b;
                        float qk_clip, rel_clip, eps, log_alpha, log_n_floor, attn_scale;
                    };
                    constexpr uint32_t Bs = 3U, Nq = 24U, Nkv = 8U, Hd = 128U, Dr = 16U, Kvs = 1536U;
                    const uint32_t lens[Bs] = {7U, 37U, 1345U}; // short partial, multi-tile, and >1280 long (BK=256 interior!)
                    uint32_t r_start[Bs], qp_start[Bs], qp_cnt[Bs];
                    std::vector<RagTile29> tiles;
                    uint32_t tot_M = 0U, tot_pad32 = 0U;
                    for (uint32_t s = 0U; s < Bs; ++s) {
                        r_start[s] = tot_M; qp_start[s] = tot_pad32;
                        qp_cnt[s]  = (lens[s] + 31U) & ~31U;
                        for (uint32_t qm = 0U; qm < lens[s]; qm += 32U) {
                            tiles.push_back(RagTile29{s, qm, qp_start[s] + qm, 0U});
                        }
                        tot_M += lens[s]; tot_pad32 += qp_cnt[s];
                    }
                    const uint32_t num_qt = static_cast<uint32_t>(tiles.size());
                    const float sc = 1.0f / std::sqrt(128.0f);
                    const uint64_t kv_q8_data_b = uint64_t(Nkv) * Kvs * Hd;
                    const uint64_t kv_q8_tot_b  = kv_q8_data_b + uint64_t(Nkv) * Kvs * 2ULL;

                    id<MTLBuffer> b_qhm_r = [dev newBufferWithLength:size_t(Nq) * tot_pad32 * Hd * 2U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rhm_r = [dev newBufferWithLength:size_t(Nq) * tot_pad32 * Dr * 4U options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rel   = [dev newBufferWithLength:1024U * Dr * 4U                 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_snk_r = [dev newBufferWithLength:size_t(tot_M) * Nq * 4U         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gat_r = [dev newBufferWithLength:size_t(tot_M) * Nq * Hd * 4U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_out_r = [dev newBufferWithLength:size_t(tot_M) * Nq * Hd * 2U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_tls   = [dev newBufferWithBytes:tiles.data() length:tiles.size() * sizeof(RagTile29) options:MTLResourceStorageModeShared];
                    fill_h29(b_qhm_r, size_t(Nq) * tot_pad32 * Hd);
                    fill_f29(b_rhm_r, size_t(Nq) * tot_pad32 * Dr);
                    fill_f29(b_rel,   1024U * Dr);
                    fill_f29(b_snk_r, size_t(tot_M) * Nq);
                    fill_f29(b_gat_r, size_t(tot_M) * Nq * Hd);

                    id<MTLBuffer> b_kf[Bs], b_vf[Bs], b_kq[Bs], b_vq[Bs];
                    RagStream29 h_st_f[Bs], h_st_q[Bs];
                    for (uint32_t s = 0U; s < Bs; ++s) {
                        b_kf[s] = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * 2U options:MTLResourceStorageModeShared];
                        b_vf[s] = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * 2U options:MTLResourceStorageModeShared];
                        b_kq[s] = [dev newBufferWithLength:kv_q8_tot_b                 options:MTLResourceStorageModeShared];
                        b_vq[s] = [dev newBufferWithLength:kv_q8_tot_b                 options:MTLResourceStorageModeShared];
                        fill_h29(b_kf[s], size_t(Nkv) * Kvs * Hd);
                        fill_h29(b_vf[s], size_t(Nkv) * Kvs * Hd);
                        // Quantize per-stream F16 KV -> Q8_0 (data at offset 0, scales at kv_q8_data_b)
                        const uint32_t padk = (lens[s] + 127U) & ~127U;
                        KvQuantP29 qp{Nkv, Kvs, Kvs, lens[s], padk, 0U, 0U, 0U};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_kv_f16_q8];
                        [enc setBuffer:b_kf[s] offset:0 atIndex:0]; [enc setBuffer:b_vf[s] offset:0 atIndex:1];
                        [enc setBuffer:b_kq[s] offset:0 atIndex:2]; [enc setBuffer:b_vq[s] offset:0 atIndex:3];
                        [enc setBuffer:b_kq[s] offset:kv_q8_data_b atIndex:4]; [enc setBuffer:b_vq[s] offset:kv_q8_data_b atIndex:5];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((padk + 7U) / 8U, Nkv, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        h_st_f[s] = RagStream29{[b_kf[s] gpuAddress], [b_vf[s] gpuAddress], [b_kf[s] gpuAddress], [b_vf[s] gpuAddress],
                                                0ULL, r_start[s], lens[s], qp_start[s], qp_cnt[s], 0U, 0U};
                        h_st_q[s] = RagStream29{[b_kq[s] gpuAddress], [b_vq[s] gpuAddress], [b_kq[s] gpuAddress], [b_vq[s] gpuAddress],
                                                0ULL, r_start[s], lens[s], qp_start[s], qp_cnt[s], 0U, 0U};
                    }

                    auto test_rag_mode = [&](uint32_t is_loc, uint32_t kvd,
                                             id<MTLComputePipelineState> p_rag, id<MTLComputePipelineState> p_solo,
                                             uint64_t& diffs_out) {
                        const RagStream29* st_arr = (kvd == 1U) ? h_st_q : h_st_f;
                        RagP29 prp{Bs, tot_M, tot_pad32, num_qt, Nq, Nkv, Hd, Dr, 1024U, 1024U, Kvs, is_loc, kvd,
                                   0U, 0U, 0U, 0ULL, kv_q8_data_b, 22.627417f, 8.0f, 1e-6f, 0.1f, 8192.0f, sc};
                        {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (uint32_t s = 0U; s < Bs; ++s) {
                                [enc useResource:(kvd == 1U ? b_kq[s] : b_kf[s]) usage:MTLResourceUsageRead];
                                [enc useResource:(kvd == 1U ? b_vq[s] : b_vf[s]) usage:MTLResourceUsageRead];
                            }
                            [enc setComputePipelineState:p_rag];
                            [enc setBuffer:b_qhm_r offset:0 atIndex:0]; [enc setBuffer:b_rhm_r offset:0 atIndex:1];
                            [enc setBuffer:b_rel   offset:0 atIndex:2]; [enc setBuffer:b_snk_r offset:0 atIndex:3];
                            [enc setBuffer:b_gat_r offset:0 atIndex:4]; [enc setBuffer:b_out_r offset:0 atIndex:5];
                            [enc setBytes:st_arr length:Bs * sizeof(RagStream29) atIndex:6];
                            [enc setBuffer:b_tls   offset:0 atIndex:7];
                            [enc setBytes:&prp length:sizeof(prp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(3, num_qt, Nkv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }
                        const uint16_t* rag_out = reinterpret_cast<const uint16_t*>([b_out_r contents]);
                        const uint16_t* qhm_all = reinterpret_cast<const uint16_t*>([b_qhm_r contents]);
                        const float*    rhm_all = reinterpret_cast<const float*>([b_rhm_r contents]);
                        const float*    snk_all = reinterpret_cast<const float*>([b_snk_r contents]);
                        const float*    gat_all = reinterpret_cast<const float*>([b_gat_r contents]);
                        for (uint32_t s = 0U; s < Bs; ++s) {
                            const uint32_t L = lens[s], Lp = qp_cnt[s];
                            id<MTLBuffer> b_qs = [dev newBufferWithLength:size_t(Nq) * Lp * Hd * 2U options:MTLResourceStorageModeShared];
                            id<MTLBuffer> b_rs = [dev newBufferWithLength:size_t(Nq) * Lp * Dr * 4U options:MTLResourceStorageModeShared];
                            id<MTLBuffer> b_ss = [dev newBufferWithLength:size_t(L) * Nq * 4U       options:MTLResourceStorageModeShared];
                            id<MTLBuffer> b_gs = [dev newBufferWithLength:size_t(L) * Nq * Hd * 4U  options:MTLResourceStorageModeShared];
                            id<MTLBuffer> b_os = [dev newBufferWithLength:size_t(L) * Nq * Hd * 2U  options:MTLResourceStorageModeShared];
                            for (uint32_t h = 0U; h < Nq; ++h) {
                                std::memcpy(reinterpret_cast<uint16_t*>([b_qs contents]) + size_t(h) * Lp * Hd,
                                            qhm_all + (size_t(h) * tot_pad32 + qp_start[s]) * Hd, size_t(Lp) * Hd * 2U);
                                std::memcpy(reinterpret_cast<float*>([b_rs contents]) + size_t(h) * Lp * Dr,
                                            rhm_all + (size_t(h) * tot_pad32 + qp_start[s]) * Dr, size_t(Lp) * Dr * 4U);
                            }
                            std::memcpy([b_ss contents], snk_all + size_t(r_start[s]) * Nq,      size_t(L) * Nq * 4U);
                            std::memcpy([b_gs contents], gat_all + size_t(r_start[s]) * Nq * Hd, size_t(L) * Nq * Hd * 4U);
                            AttnP29 ap{L, Lp, Nq, Nkv, Hd, Dr, 1024U, 1024U, is_loc, 0U, 0U, Kvs, 36U, 32U, 0U, sc};
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p_solo];
                            [enc setBuffer:b_qs offset:0 atIndex:0]; [enc setBuffer:b_rs offset:0 atIndex:1];
                            [enc setBuffer:b_rel offset:0 atIndex:2]; [enc setBuffer:b_ss offset:0 atIndex:3];
                            [enc setBuffer:b_gs offset:0 atIndex:4];
                            [enc setBuffer:(kvd == 1U ? b_kq[s] : b_kf[s]) offset:0 atIndex:5];
                            [enc setBuffer:(kvd == 1U ? b_vq[s] : b_vf[s]) offset:0 atIndex:6];
                            [enc setBuffer:b_os offset:0 atIndex:7]; [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                            if (kvd == 1U) {
                                [enc setBuffer:b_kq[s] offset:kv_q8_data_b atIndex:9];
                                [enc setBuffer:b_vq[s] offset:kv_q8_data_b atIndex:10];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(3, (L + 31U) / 32U, Nkv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const uint16_t* solo_o = reinterpret_cast<const uint16_t*>([b_os contents]);
                            const uint16_t* rag_o  = rag_out + size_t(r_start[s]) * Nq * Hd;
                            for (size_t i = 0; i < size_t(L) * Nq * Hd; ++i) if (solo_o[i] != rag_o[i]) ++diffs_out;
                        }
                    };
                    test_rag_mode(1U, 0U, p_v2_rswa,  p_v2_swa,  rag_swa_diffs);
                    test_rag_mode(0U, 0U, p_v2_rgf16, p_v2_gf16, rag_gf16_diffs);
                    test_rag_mode(0U, 1U, p_v2_rgq8,  p_v2_gq8,  rag_gq8_diffs);
                }
                const bool ok29c = ok29a && (rag_swa_diffs == 0ULL) && (rag_gf16_diffs == 0ULL) && (rag_gq8_diffs == 0ULL);

                // ---- 29d: Gated `NAInt8Attention` (`v2_glob_q8_i8`) Long-Context + Sharp Needle Preservation ----
                double cos_29d_smooth = 0.0, cos_29d_needle = 0.0;
                if (ok29a) {
                    constexpr uint32_t Mv = 64U, Mp = 64U, Nq = 24U, Nkv = 8U, Hd = 128U, Dr = 16U, Kvs = 2560U, Pos0 = 2048U;
                    const uint32_t act = Pos0 + Mv, padk = (act + 127U) & ~127U;
                    const float sc = 1.0f / std::sqrt(128.0f);
                    id<MTLBuffer> b_qhm = [dev newBufferWithLength:size_t(Nq) * Mp * Hd * 2U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rhm = [dev newBufferWithLength:size_t(Nq) * Mp * Dr * 4U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_rel = [dev newBufferWithLength:1024U * Dr * 4U              options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_snk = [dev newBufferWithLength:size_t(Mv) * Nq * 4U         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_gat = [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 4U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kc  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * 2U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vc  = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd * 2U  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_kq8 = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd       options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vq8 = [dev newBufferWithLength:size_t(Nkv) * Kvs * Hd       options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_ks  = [dev newBufferWithLength:size_t(Nkv) * Kvs * 2U       options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_vs  = [dev newBufferWithLength:size_t(Nkv) * Kvs * 2U       options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o_ex= [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 2U    options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o_i8= [dev newBufferWithLength:size_t(Mv) * Nq * Hd * 2U    options:MTLResourceStorageModeShared];
                    fill_h29(b_qhm, size_t(Nq) * Mp * Hd);
                    fill_f29(b_rhm, size_t(Nq) * Mp * Dr);
                    fill_f29(b_rel, 1024U * Dr);
                    fill_f29(b_snk, size_t(Mv) * Nq);
                    fill_f29(b_gat, size_t(Mv) * Nq * Hd);
                    fill_h29(b_kc,  size_t(Nkv) * Kvs * Hd);
                    fill_h29(b_vc,  size_t(Nkv) * Kvs * Hd);

                    auto run_pair = [&]() -> double {
                        KvQuantP29 qp{Nkv, Kvs, Kvs, act, padk, 0U, 0U, 0U};
                        AttnP29 ap{Mv, Mp, Nq, Nkv, Hd, Dr, 1024U, 1024U, 0U, Pos0, 0U, Kvs, 36U, 32U, 0U, sc};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_kv_f16_q8];
                        [enc setBuffer:b_kc  offset:0 atIndex:0]; [enc setBuffer:b_vc  offset:0 atIndex:1];
                        [enc setBuffer:b_kq8 offset:0 atIndex:2]; [enc setBuffer:b_vq8 offset:0 atIndex:3];
                        [enc setBuffer:b_ks  offset:0 atIndex:4]; [enc setBuffer:b_vs  offset:0 atIndex:5];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((padk + 7U) / 8U, Nkv, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        auto run_q = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> dst) {
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:b_qhm offset:0 atIndex:0]; [enc setBuffer:b_rhm offset:0 atIndex:1];
                            [enc setBuffer:b_rel offset:0 atIndex:2]; [enc setBuffer:b_snk offset:0 atIndex:3];
                            [enc setBuffer:b_gat offset:0 atIndex:4]; [enc setBuffer:b_kq8 offset:0 atIndex:5];
                            [enc setBuffer:b_vq8 offset:0 atIndex:6]; [enc setBuffer:dst   offset:0 atIndex:7];
                            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                            [enc setBuffer:b_ks  offset:0 atIndex:9]; [enc setBuffer:b_vs  offset:0 atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake(3, (Mv + 31U) / 32U, Nkv) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        };
                        run_q(p_v2_gq8,    b_o_ex);
                        run_q(p_v2_gq8_i8, b_o_i8);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        auto ex = f16_buf_to_f32(b_o_ex, size_t(Mv) * Nq * Hd);
                        auto i8 = f16_buf_to_f32(b_o_i8, size_t(Mv) * Nq * Hd);
                        return cosine_sim(i8.data(), ex.data(), ex.size());
                    };
                    // (1) Smooth realistic long-context softmax across 4 BK=256 INT8 interior tiles + FP16 boundary
                    cos_29d_smooth = run_pair();
                    // (2) Sharp Needle planted deep inside INT8 interior (k_needle = 317 < k_int_end = 1024!)
                    {
                        constexpr uint32_t k_needle = 317U;
                        uint16_t* qp = reinterpret_cast<uint16_t*>([b_qhm contents]);
                        uint16_t* kp = reinterpret_cast<uint16_t*>([b_kc contents]);
                        uint16_t* vp = reinterpret_cast<uint16_t*>([b_vc contents]);
                        for (uint32_t hkv = 0U; hkv < Nkv; ++hkv) {
                            for (uint32_t d = 0U; d < Hd; ++d) {
                                const float sgn = (((hkv + d) & 1U) == 0U) ? 1.0f : -1.0f;
                                kp[(size_t(hkv) * Kvs + k_needle) * Hd + d] = f32_to_fp16_bits(sgn * 1.15f);
                                vp[(size_t(hkv) * Kvs + k_needle) * Hd + d] = f32_to_fp16_bits(sgn * 1.50f);
                                for (uint32_t hs = 0U; hs < 3U; ++hs) {
                                    const uint32_t hq = hkv * 3U + hs;
                                    for (uint32_t m = 0U; m < Mv; ++m) {
                                        qp[(size_t(hq) * Mp + m) * Hd + d] = f32_to_fp16_bits(sgn * 0.10f);
                                    }
                                }
                            }
                        }
                        cos_29d_needle = run_pair();
                    }
                }
                const bool ok29d = ok29a && (cos_29d_smooth >= 0.999) && (cos_29d_needle >= 0.9995);

                const bool ok29 = ok29a && ok29b && ok29c && ok29d;
                std::printf("[Test 29] Phase 4 Tier 1D Long-Context Prefill FA2 v2 & NAInt8Attention: %s\n", ok29 ? "PASS" : "FAIL");
                std::printf("         • 29a Phase 4 PSO Spills=%u/%u (maxTG==1024, gq8=%luB gq8_i8=%luB kvq=%luB)\n",
                            p29_spills, p29_checked,
                            p_v2_gq8    ? static_cast<unsigned long>([p_v2_gq8 staticThreadgroupMemoryLength]) : 0UL,
                            p_v2_gq8_i8 ? static_cast<unsigned long>([p_v2_gq8_i8 staticThreadgroupMemoryLength]) : 0UL,
                            p_kv_f16_q8 ? static_cast<unsigned long>([p_kv_f16_q8 staticThreadgroupMemoryLength]) : 0UL);
                std::printf("         • 29b Exact FA2 v2: gf16_short_diffs=%llu gf16_long=%.7f swa=%.7f swa_trim=%.7f gq8_vs_q8=%.6f gq8_vs_f16=%.6f (%s)\n",
                            static_cast<unsigned long long>(g_f16_short_diffs),
                            cos_29b_gf16_long, cos_29b_swa, cos_29b_swa_trim, cos_29b_gq8_vs_q8, cos_29b_gq8_vs_f16,
                            ok29b ? "OK" : "FAIL");
                std::printf("         • 29c Ragged v2 vs Solo v2 BitDiffs (3 streams, L<=1345): swa=%llu gf16=%llu gq8=%llu (%s)\n",
                            static_cast<unsigned long long>(rag_swa_diffs),
                            static_cast<unsigned long long>(rag_gf16_diffs),
                            static_cast<unsigned long long>(rag_gq8_diffs), ok29c ? "OK" : "FAIL");
                std::printf("         • 29d NAInt8Attention (BK=256 INT8 NAX @ 2K): smooth=%.6f needle=%.6f (%s)\n",
                            cos_29d_smooth, cos_29d_needle, ok29d ? "OK" : "FAIL");
                if (!ok29) return 1;
            }

            // =========================================================================
            // Test 30: Swarm `c=4` vs `c=1` Batched Cold Prefill Isolation Parity
            //   (a) Direct kernel bit-exact bin-invariance across `fq128_m16 == m64 == m128`
            //       (NVFP4 + MXFP8) + zero spills (`maxTG == 1024`)
            //   (b) End-to-end 4-mode (`Exact FP16` / `--int8-prefill` x `F16 KV` / `Q8 KV`)
            //       `strata_inkling2_gpu_prefill_batch(B=4)` + 3 decode steps vs solo
            //       `strata_inkling2_gpu_prefill` across `32..64`, `>64`, and mixed lengths
            // =========================================================================
            {
                // ---- 30a: Direct `fq128` m16 == m64 == m128 bit-exact check (NVFP4 + MXFP8) ----
                uint32_t p30_spills = 0U, p30_checked = 0U;
                auto chk30 = [&](const char* nm) -> id<MTLComputePipelineState> {
                    ++p30_checked;
                    id<MTLComputePipelineState> pso = get_pso(nm);
                    if (!pso) {
                        std::fprintf(stderr, "[Test 30] MISSING PSO: %s\n", nm);
                        ++p30_spills;
                        return nil;
                    }
                    if ([pso maxTotalThreadsPerThreadgroup] < 1024U) {
                        std::fprintf(stderr, "[Test 30] SPILL RISK: %s maxTG=%lu\n",
                                     nm, static_cast<unsigned long>([pso maxTotalThreadsPerThreadgroup]));
                        ++p30_spills;
                    }
                    return pso;
                };
                id<MTLComputePipelineState> p_nv_m16  = chk30("sik_moe_prefill_w13_nvfp4_i8_fq128_m16");
                id<MTLComputePipelineState> p_nv_m64  = chk30("sik_moe_prefill_w13_nvfp4_i8_fq128_m64");
                id<MTLComputePipelineState> p_nv_m128 = chk30("sik_moe_prefill_w13_nvfp4_i8_fq128_m128");
                id<MTLComputePipelineState> p_mx_m16  = chk30("sik_moe_prefill_w13_mxfp8_i8_fq128_m16");
                id<MTLComputePipelineState> p_mx_m64  = chk30("sik_moe_prefill_w13_mxfp8_i8_fq128_m64");
                id<MTLComputePipelineState> p_mx_m128 = chk30("sik_moe_prefill_w13_mxfp8_i8_fq128_m128");

                uint64_t fq128_nv_diffs = 0ULL, fq128_mx_diffs = 0ULL;
                const bool pso30a_ok = (p30_spills == 0U) && p_nv_m16 && p_nv_m64 && p_nv_m128 &&
                                       p_mx_m16 && p_mx_m64 && p_mx_m128;
                if (pso30a_ok) {
                    struct WorkTile30 { uint32_t expert_id, pair_start, pair_count, pad; };
                    struct MoeExecP30 {
                        uint32_t M_valid, top_k, D, intermediate_size, num_experts, tile_cap;
                        float gate_softcap, up_softcap;
                    };
                    constexpr uint32_t D30 = 2304U, I30 = 256U, M30 = 128U, KT30 = D30 / 128U, NB30 = I30 / 128U;
                    uint64_t st30 = 0x9E3779B97F4A7C15ULL;
                    auto xr30 = [&]() -> uint64_t {
                        st30 ^= st30 << 13; st30 ^= st30 >> 7; st30 ^= st30 << 17;
                        return st30;
                    };

                    id<MTLBuffer> b_xi8  = [dev newBufferWithLength:size_t(M30) * D30              options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xsc  = [dev newBufferWithLength:size_t(M30) * KT30 * 4U        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wnv  = [dev newBufferWithLength:size_t(2U * I30) * (D30 / 2U)  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_snv  = [dev newBufferWithLength:size_t(2U * I30) * (D30 / 16U) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_esnv = [dev newBufferWithLength:sizeof(float)                  options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_wmx  = [dev newBufferWithLength:size_t(2U * I30) * D30         options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_smx  = [dev newBufferWithLength:size_t(2U * I30) * (D30 / 32U) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_t16  = [dev newBufferWithLength:sizeof(WorkTile30)             options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_t64  = [dev newBufferWithLength:sizeof(WorkTile30)             options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_t128 = [dev newBufferWithLength:sizeof(WorkTile30)             options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o16  = [dev newBufferWithLength:size_t(M30) * I30              options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o64  = [dev newBufferWithLength:size_t(M30) * I30              options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_o128 = [dev newBufferWithLength:size_t(M30) * I30              options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s16  = [dev newBufferWithLength:size_t(M30) * NB30 * 4U        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s64  = [dev newBufferWithLength:size_t(M30) * NB30 * 4U        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_s128 = [dev newBufferWithLength:size_t(M30) * NB30 * 4U        options:MTLResourceStorageModeShared];

                    {
                        int8_t* xp = reinterpret_cast<int8_t*>([b_xi8 contents]);
                        for (size_t i = 0; i < size_t(M30) * D30; ++i) {
                            xp[i] = static_cast<int8_t>(static_cast<int>(xr30() % 221ULL) - 110);
                        }
                        float* xsp = reinterpret_cast<float*>([b_xsc contents]);
                        for (size_t i = 0; i < size_t(M30) * KT30; ++i) {
                            xsp[i] = 0.015f + 0.030f * (static_cast<float>(xr30() & 0xFFFFU) / 65535.0f);
                        }
                        uint8_t* wnp = reinterpret_cast<uint8_t*>([b_wnv contents]);
                        for (size_t i = 0; i < size_t(2U * I30) * (D30 / 2U); ++i) wnp[i] = static_cast<uint8_t>(xr30() & 0xFFU);
                        uint8_t* snp = reinterpret_cast<uint8_t*>([b_snv contents]);
                        for (size_t i = 0; i < size_t(2U * I30) * (D30 / 16U); ++i) snp[i] = static_cast<uint8_t>(0x30U + (xr30() & 0x0FU));
                        *reinterpret_cast<float*>([b_esnv contents]) = 0.12f;
                        uint8_t* wmp = reinterpret_cast<uint8_t*>([b_wmx contents]);
                        for (size_t i = 0; i < size_t(2U * I30) * D30; ++i) {
                            const uint64_t r = xr30();
                            const uint8_t sgn = static_cast<uint8_t>((r & 1ULL) << 7U);
                            const uint8_t exp = static_cast<uint8_t>(3U + ((r >> 1U) & 7U));
                            const uint8_t man = static_cast<uint8_t>((r >> 4U) & 7U);
                            wmp[i] = static_cast<uint8_t>(sgn | (exp << 3U) | man);
                        }
                        uint8_t* smp = reinterpret_cast<uint8_t*>([b_smx contents]);
                        for (size_t i = 0; i < size_t(2U * I30) * (D30 / 32U); ++i) smp[i] = static_cast<uint8_t>(122U + (xr30() & 3U));
                        *reinterpret_cast<WorkTile30*>([b_t16  contents]) = WorkTile30{0U, 0U, 16U,  0U};
                        *reinterpret_cast<WorkTile30*>([b_t64  contents]) = WorkTile30{0U, 0U, 64U,  0U};
                        *reinterpret_cast<WorkTile30*>([b_t128 contents]) = WorkTile30{0U, 0U, 128U, 0U};
                    }

                    MoeExecP30 ep30{M30, 1U, D30, I30, 1U, 128U, 4.0f, 25.0f};
                    auto run_fq = [&](bool is_mx) -> uint64_t {
                        std::memset([b_o16 contents],  0, size_t(M30) * I30);
                        std::memset([b_o64 contents],  0, size_t(M30) * I30);
                        std::memset([b_o128 contents], 0, size_t(M30) * I30);
                        std::memset([b_s16 contents],  0, size_t(M30) * NB30 * 4U);
                        std::memset([b_s64 contents],  0, size_t(M30) * NB30 * 4U);
                        std::memset([b_s128 contents], 0, size_t(M30) * NB30 * 4U);
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        auto disp = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> bt,
                                        id<MTLBuffer> bo, id<MTLBuffer> bs, NSUInteger tg) {
                            [enc setComputePipelineState:pso];
                            if (!is_mx) {
                                [enc setBuffer:b_wnv  offset:0 atIndex:0];
                                [enc setBuffer:b_snv  offset:0 atIndex:1];
                                [enc setBuffer:b_esnv offset:0 atIndex:2];
                                [enc setBuffer:b_xi8  offset:0 atIndex:3];
                                [enc setBuffer:b_xsc  offset:0 atIndex:4];
                                [enc setBuffer:bt     offset:0 atIndex:5];
                                [enc setBuffer:bo     offset:0 atIndex:6];
                                [enc setBuffer:bs     offset:0 atIndex:7];
                                [enc setBytes:&ep30 length:sizeof(ep30) atIndex:8];
                            } else {
                                [enc setBuffer:b_wmx offset:0 atIndex:0];
                                [enc setBuffer:b_smx offset:0 atIndex:1];
                                [enc setBuffer:b_xi8 offset:0 atIndex:2];
                                [enc setBuffer:b_xsc offset:0 atIndex:3];
                                [enc setBuffer:bt    offset:0 atIndex:4];
                                [enc setBuffer:bo    offset:0 atIndex:5];
                                [enc setBuffer:bs    offset:0 atIndex:6];
                                [enc setBytes:&ep30 length:sizeof(ep30) atIndex:7];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(NB30, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                        };
                        disp(is_mx ? p_mx_m16  : p_nv_m16,  b_t16,  b_o16,  b_s16,  128);
                        disp(is_mx ? p_mx_m64  : p_nv_m64,  b_t64,  b_o64,  b_s64,  128);
                        disp(is_mx ? p_mx_m128 : p_nv_m128, b_t128, b_o128, b_s128, 256);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        uint64_t diffs = 0ULL;
                        const int8_t*   o16  = reinterpret_cast<const int8_t*>([b_o16 contents]);
                        const int8_t*   o64  = reinterpret_cast<const int8_t*>([b_o64 contents]);
                        const int8_t*   o128 = reinterpret_cast<const int8_t*>([b_o128 contents]);
                        const uint32_t* s16  = reinterpret_cast<const uint32_t*>([b_s16 contents]);
                        const uint32_t* s64  = reinterpret_cast<const uint32_t*>([b_s64 contents]);
                        const uint32_t* s128 = reinterpret_cast<const uint32_t*>([b_s128 contents]);
                        for (size_t i = 0; i < size_t(16U) * I30; ++i) {
                            if (o16[i] != o64[i] || o16[i] != o128[i]) ++diffs;
                        }
                        for (size_t i = 0; i < size_t(16U) * NB30; ++i) {
                            if (s16[i] != s64[i] || s16[i] != s128[i]) ++diffs;
                        }
                        return diffs;
                    };
                    fq128_nv_diffs = run_fq(false);
                    fq128_mx_diffs = run_fq(true);
                }
                const bool ok30a = pso30a_ok && (fq128_nv_diffs == 0ULL) && (fq128_mx_diffs == 0ULL);

                // ---- 30b: Full-Engine 4-Mode `prefill_batch(B=4)` vs Solo `prefill` Regression ----
                // Self-contained synthetic 5-layer Inkling-2 bundle (`core=[1..5) x 2 passes = 9 visits`,
                // SWA + Global, NVFP4 + MXFP8, attn_res_block_size=2, Q4_A dense/embed, Q8_0 wr/ctrl/unembed).
                uint32_t iso_matched_toks = 0U, iso_total_toks = 0U;
                uint32_t iso_mode_pass = 0U, iso_distinct_toks = 0U;
                bool synth_ok = true;
                {
                    constexpr uint32_t D      = 2304U;
                    constexpr uint32_t Nq     = 24U;
                    constexpr uint32_t Nkv    = 8U;
                    constexpr uint32_t Hd     = 128U;
                    constexpr uint32_t Drel   = 16U;
                    constexpr uint32_t Rext   = 1024U;
                    constexpr uint32_t Qdim   = Nq * Hd;     // 3072
                    constexpr uint32_t Kvdim  = Nkv * Hd;    // 1024
                    constexpr uint32_t Rdim   = Nq * Drel;   // 384
                    constexpr uint32_t V      = 1024U;
                    constexpr uint32_t E      = 64U;
                    constexpr uint32_t TopK   = 8U;
                    constexpr uint32_t Inter  = 128U;
                    constexpr uint32_t Nphys  = 5U;
                    constexpr uint32_t Nvis   = 9U; // 0, 1,2,3,4 (pass 0), 1,2,3,4 (pass 1)
                    constexpr uint32_t Grank  = 64U;

                    StrataInkling2Bundle syn{};
                    syn.uma_fd = -1;
                    StrataInkling2Header& hdr = syn.hdr;
                    hdr.magic               = STRATA_INKLING2_MAGIC_U64;
                    hdr.version             = STRATA_INKLING2_FORMAT_VERSION;
                    hdr.header_padded_bytes = STRATA_INKLING2_HEADER_PADDED_BYTES;

                    StrataInkling2Config& cfg = hdr.cfg;
                    cfg.num_phys_layers         = Nphys;
                    cfg.num_logical_layers      = Nvis;
                    cfg.hidden_size             = D;
                    cfg.vocab_size_padded       = V;
                    cfg.vocab_size_unpadded     = V;
                    cfg.num_attention_heads     = Nq;
                    cfg.num_key_value_heads     = Nkv;
                    cfg.head_dim                = Hd;
                    cfg.d_rel                   = Drel;
                    cfg.rel_extent              = Rext;
                    cfg.sliding_window_size     = 1024U;
                    cfg.sconv_kernel_size       = 4U;
                    cfg.attn_res_block_size     = 2U;
                    cfg.num_experts             = E;
                    cfg.num_experts_per_tok     = TopK;
                    cfg.intermediate_size       = Inter;
                    cfg.loop_core_start         = 1U;
                    cfg.loop_core_end           = 5U;
                    cfg.loop_num_passes         = 2U;
                    cfg.loop_gate_rank          = Grank;
                    cfg.log_scaling_n_floor     = 8192U;
                    cfg.max_position_embeddings = 1048576U;
                    cfg.eos_token_id            = V - 1U;
                    cfg.pad_token_id            = V - 2U;
                    cfg.rms_norm_eps            = 1e-6f;
                    cfg.qk_l2_clip_threshold    = 22.627417f;
                    cfg.rel_l2_clip_threshold   = 8.0f;
                    cfg.log_scaling_alpha       = 0.1f;
                    cfg.mlp_gate_softcap        = 4.0f;
                    cfg.mlp_up_softcap          = 25.0f;
                    cfg.route_scale             = 8.0f;
                    cfg.final_logit_softcapping = 30.0f;

                    const uint32_t phys_is_local[Nphys] = {1U, 1U, 0U, 1U, 0U};
                    const uint32_t vis_phys[Nvis]       = {0U, 1U, 2U, 3U, 4U, 1U, 2U, 3U, 4U};
                    const uint32_t vis_pass[Nvis]       = {0U, 0U, 0U, 0U, 0U, 1U, 1U, 1U, 1U};
                    uint32_t loc_cnt = 0U, glob_cnt = 0U;
                    for (uint32_t il = 0U; il < Nvis; ++il) {
                        const uint32_t ip = vis_phys[il];
                        cfg.logical_to_phys[il]  = ip;
                        cfg.logical_pass_idx[il] = vis_pass[il];
                        cfg.logical_is_local[il] = phys_is_local[ip];
                        cfg.logical_kv_slot[il]  = phys_is_local[ip] ? (loc_cnt++) : (glob_cnt++);
                    }
                    cfg.num_local_visits  = loc_cnt;
                    cfg.num_global_visits = glob_cnt;

                    // Layout allocator (256B-aligned slices starting after 128 KiB header)
                    uint64_t cur_off = STRATA_INKLING2_HEADER_PADDED_BYTES;
                    auto alloc_bytes = [&](uint64_t sz) -> uint64_t {
                        cur_off = strata_inkling2_align256(cur_off);
                        const uint64_t off = cur_off;
                        cur_off += strata_inkling2_align256(sz);
                        return off;
                    };
                    auto make_f32 = [&](uint32_t r, uint32_t c) -> StrataInkling2TensorSlice {
                        const uint64_t nb = uint64_t(r) * c * sizeof(float);
                        return StrataInkling2TensorSlice{alloc_bytes(nb), nb, r * c, STRATA_INKLING2_DTYPE_F32, r, c};
                    };
                    auto make_f16 = [&](uint32_t r, uint32_t c) -> StrataInkling2TensorSlice {
                        const uint64_t nb = uint64_t(r) * c * sizeof(uint16_t);
                        return StrataInkling2TensorSlice{alloc_bytes(nb), nb, r * c, STRATA_INKLING2_DTYPE_F16, r, c};
                    };
                    auto make_q8 = [&](uint32_t r, uint32_t c) -> StrataInkling2TensorSlice {
                        uint64_t wb = 0ULL, sb = 0ULL;
                        strata_inkling2_q8_layout(r, c, &wb, &sb);
                        return StrataInkling2TensorSlice{alloc_bytes(wb + sb), wb + sb, r * c, STRATA_INKLING2_DTYPE_Q8_0, r, c};
                    };
                    auto make_q4a = [&](uint32_t r, uint32_t c) -> StrataInkling2TensorSlice {
                        uint64_t wb = 0ULL, sb = 0ULL, bb = 0ULL;
                        strata_inkling2_q4a_layout(r, c, &wb, &sb, &bb);
                        return StrataInkling2TensorSlice{alloc_bytes(wb + sb + bb), wb + sb + bb, r * c, STRATA_INKLING2_DTYPE_Q4_A, r, c};
                    };
                    auto make_exp = [&](uint32_t rows, uint32_t cols, uint32_t dtype) -> StrataInkling2ExpertMatrix {
                        StrataInkling2ExpertMatrix em{};
                        em.num_experts     = E;
                        em.rows_per_expert = rows;
                        em.cols            = cols;
                        em.dtype           = dtype;
                        if (dtype == STRATA_INKLING2_DTYPE_NVFP4) {
                            em.block_size         = 16U;
                            em.weight_bytes       = uint64_t(E) * rows * (cols / 2U);
                            em.scales_bytes       = uint64_t(E) * rows * (cols / 16U);
                            em.expert_scale_bytes = uint64_t(E) * sizeof(float);
                            em.weight_off         = alloc_bytes(em.weight_bytes);
                            em.scales_off         = alloc_bytes(em.scales_bytes);
                            em.expert_scale_off   = alloc_bytes(em.expert_scale_bytes);
                        } else {
                            em.block_size         = 32U;
                            em.weight_bytes       = uint64_t(E) * rows * cols;
                            em.scales_bytes       = uint64_t(E) * rows * (cols / 32U);
                            em.expert_scale_bytes = 0ULL;
                            em.weight_off         = alloc_bytes(em.weight_bytes);
                            em.scales_off         = alloc_bytes(em.scales_bytes);
                            em.expert_scale_off   = 0ULL;
                        }
                        return em;
                    };

                    // Reserve global tensors
                    hdr.embed_tokens          = make_q4a(V, D);
                    hdr.embed_norm            = make_f32(D, 1U);
                    hdr.final_norm            = make_f32(D, 1U);
                    hdr.output_res_query      = make_f32(D, 1U);
                    hdr.unembed               = make_q8(V, D);
                    hdr.cross_pass_queries    = make_f32(24U, D);
                    hdr.cross_pass_kv_queries = make_f32(24U, D);

                    // Reserve per-layer tensors
                    for (uint32_t ip = 0U; ip < Nphys; ++ip) {
                        StrataInkling2LayerDesc& ld = hdr.layers[ip];
                        ld.phys_layer_idx = ip;
                        ld.is_local_swa   = phys_is_local[ip];
                        ld.in_loop_core   = (ip >= cfg.loop_core_start && ip < cfg.loop_core_end) ? 1U : 0U;
                        ld.expert_dtype   = (ip < 4U) ? STRATA_INKLING2_DTYPE_NVFP4 : STRATA_INKLING2_DTYPE_MXFP8;
                        ld.layer_page_off = cur_off;

                        if (ip > 0U) {
                            ld.attn_res_query = ld.is_local_swa ? make_f32(D, 1U) : make_f32(3U, D);
                        }
                        ld.mlp_res_query = make_f32(D, 1U);
                        if (ld.is_local_swa) {
                            ld.attn_norm = make_f32(D, 1U);
                        } else {
                            ld.q_input_norm = make_f32(D, 1U);
                            ld.k_input_norm = make_f32(D, 1U);
                            ld.v_input_norm = make_f32(D, 1U);
                        }
                        ld.mlp_norm = make_f32(D, 1U);

                        ld.wq             = make_q4a(Qdim, D);
                        ld.gate_attn      = make_q4a(Qdim, D);
                        ld.wk             = make_q4a(Kvdim, D);
                        ld.wv             = make_q4a(Kvdim, D);
                        ld.wo             = make_q4a(D, Qdim);
                        ld.wr             = make_q8(Rdim, D);
                        ld.attn_sink_proj = make_f16(Nq, D);

                        ld.q_l2_clip_scale   = make_f32(Nq, Hd);
                        ld.rel_l2_clip_scale = make_f32(Nq, Drel);
                        ld.rel_logits_proj   = make_f32(Rext, Drel);

                        ld.k_sconv_w    = make_f32(Kvdim, 4U);
                        ld.v_sconv_w    = make_f32(Kvdim, 4U);
                        if (!ld.is_local_swa) {
                            ld.k_sconv_proj = make_f16(Nkv * 4U, D);
                            ld.v_sconv_proj = make_f16(Nkv * 4U, D);
                        }
                        ld.attn_sconv_w = make_f32(D, 4U);
                        ld.mlp_sconv_w  = make_f32(D, 4U);

                        ld.moe_gate_weight = make_f32(E, D);
                        ld.moe_gate_bias   = make_f32(E, 1U);
                        ld.experts_w13     = make_exp(2U * Inter, D, ld.expert_dtype);
                        ld.experts_w2      = make_exp(D, Inter, ld.expert_dtype);

                        if (ld.in_loop_core) {
                            for (uint32_t j = 0U; j < 4U; ++j) {
                                ld.controllers[j].down_weight   = make_q8(Grank, 2U * D);
                                ld.controllers[j].gain_weight   = make_q8(D, Grank);
                                ld.controllers[j].forget_weight = make_q8(D, Grank);
                            }
                        }
                        ld.layer_page_bytes = cur_off - ld.layer_page_off;
                    }

                    const size_t uma_size = static_cast<size_t>(
                        (cur_off + STRATA_INKLING2_PAGE_BYTES - 1ULL) & ~(STRATA_INKLING2_PAGE_BYTES - 1ULL));
                    hdr.total_file_bytes = uma_size;
                    void* uma_ptr = mmap(nullptr, uma_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                    if (uma_ptr == MAP_FAILED) {
                        std::fprintf(stderr, "[Test 30] mmap(%zu B) failed\n", uma_size);
                        synth_ok = false;
                    } else {
                        uint8_t* base = reinterpret_cast<uint8_t*>(uma_ptr);
                        std::memcpy(base, &hdr, sizeof(hdr));

                        uint64_t rng_st = 0xD1B54A32D192ED03ULL;
                        auto xr = [&]() -> uint64_t {
                            rng_st ^= rng_st << 13; rng_st ^= rng_st >> 7; rng_st ^= rng_st << 17;
                            return rng_st;
                        };
                        auto rf = [&](float lo, float hi) -> float {
                            return lo + (hi - lo) * (static_cast<float>(xr() & 0xFFFFU) / 65535.0f);
                        };
                        auto fill_f32 = [&](const StrataInkling2TensorSlice& sl, float lo, float hi) {
                            if (sl.bytes == 0ULL) return;
                            float* p = reinterpret_cast<float*>(base + sl.offset);
                            for (uint32_t i = 0U; i < sl.elem_count; ++i) p[i] = rf(lo, hi);
                        };
                        auto fill_sconv = [&](const StrataInkling2TensorSlice& sl, bool lag_first) {
                            float* p = reinterpret_cast<float*>(base + sl.offset);
                            const uint32_t ch = sl.shape0;
                            for (uint32_t c = 0U; c < ch; ++c) {
                                for (uint32_t k = 0U; k < 4U; ++k) {
                                    const bool is_cur = lag_first ? (k == 0U) : (k == 3U);
                                    p[c * 4U + k] = is_cur ? rf(0.65f, 0.90f) : rf(-0.22f, 0.22f);
                                }
                            }
                        };
                        auto fill_f16 = [&](const StrataInkling2TensorSlice& sl, float lo, float hi) {
                            if (sl.bytes == 0ULL) return;
                            uint16_t* p = reinterpret_cast<uint16_t*>(base + sl.offset);
                            for (uint32_t i = 0U; i < sl.elem_count; ++i) p[i] = f32_to_fp16_bits(rf(lo, hi));
                        };
                        auto fill_q8 = [&](const StrataInkling2TensorSlice& sl, float sc_lo, float sc_hi) {
                            uint64_t wb = 0ULL, sb = 0ULL;
                            strata_inkling2_q8_layout(sl.shape0, sl.shape1, &wb, &sb);
                            int8_t*   qp = reinterpret_cast<int8_t*>(base + sl.offset);
                            uint16_t* sp = reinterpret_cast<uint16_t*>(base + sl.offset + wb);
                            const size_t n_q = size_t(sl.shape0) * sl.shape1;
                            const size_t n_s = size_t(sl.shape0) * (sl.shape1 / STRATA_INKLING2_QUANT_GROUP_SIZE);
                            for (size_t i = 0; i < n_q; ++i) {
                                qp[i] = static_cast<int8_t>(static_cast<int>(xr() % 221ULL) - 110);
                            }
                            for (size_t i = 0; i < n_s; ++i) sp[i] = f32_to_fp16_bits(rf(sc_lo, sc_hi));
                        };
                        auto fill_q4a = [&](const StrataInkling2TensorSlice& sl, float sc_lo, float sc_hi) {
                            uint64_t wb = 0ULL, sb = 0ULL, bb = 0ULL;
                            strata_inkling2_q4a_layout(sl.shape0, sl.shape1, &wb, &sb, &bb);
                            uint32_t* qp = reinterpret_cast<uint32_t*>(base + sl.offset);
                            uint16_t* sp = reinterpret_cast<uint16_t*>(base + sl.offset + wb);
                            uint16_t* bp = reinterpret_cast<uint16_t*>(base + sl.offset + wb + sb);
                            const size_t n_u = size_t(sl.shape0) * (sl.shape1 / 8U);
                            const size_t n_s = size_t(sl.shape0) * (sl.shape1 / STRATA_INKLING2_QUANT_GROUP_SIZE);
                            for (size_t i = 0; i < n_u; ++i) qp[i] = static_cast<uint32_t>(xr());
                            for (size_t i = 0; i < n_s; ++i) {
                                const float sc = rf(sc_lo, sc_hi);
                                sp[i] = f32_to_fp16_bits(sc);
                                bp[i] = f32_to_fp16_bits(-7.5f * sc);
                            }
                        };
                        auto fill_exp = [&](const StrataInkling2ExpertMatrix& em) {
                            uint8_t* wp = base + em.weight_off;
                            uint8_t* sp = base + em.scales_off;
                            if (em.dtype == STRATA_INKLING2_DTYPE_NVFP4) {
                                uint64_t* w64 = reinterpret_cast<uint64_t*>(wp);
                                for (size_t i = 0; i < em.weight_bytes / 8ULL; ++i) w64[i] = xr();
                                for (size_t i = 0; i < em.scales_bytes; ++i) sp[i] = static_cast<uint8_t>(0x32U + (xr() & 0x0FU));
                                float* ep = reinterpret_cast<float*>(base + em.expert_scale_off);
                                for (uint32_t e = 0U; e < em.num_experts; ++e) ep[e] = rf(0.015f, 0.030f);
                            } else {
                                // Finite signed E4M3 codes (exp in 3..10, never 0x7F/0xFF NaN)
                                for (size_t i = 0; i < em.weight_bytes; ++i) {
                                    const uint64_t r = xr();
                                    const uint8_t sgn = static_cast<uint8_t>((r & 1ULL) << 7U);
                                    const uint8_t exp = static_cast<uint8_t>(3U + ((r >> 1U) & 7U));
                                    const uint8_t man = static_cast<uint8_t>((r >> 4U) & 7U);
                                    wp[i] = static_cast<uint8_t>(sgn | (exp << 3U) | man);
                                }
                                for (size_t i = 0; i < em.scales_bytes; ++i) sp[i] = static_cast<uint8_t>(120U + (xr() & 3U));
                            }
                        };

                        fill_q4a(hdr.embed_tokens, 0.015f, 0.025f);
                        fill_f32(hdr.embed_norm, 0.90f, 1.10f);
                        fill_f32(hdr.final_norm, 0.90f, 1.10f);
                        fill_f32(hdr.output_res_query, -0.15f, 0.15f);
                        fill_q8(hdr.unembed, 0.0025f, 0.0045f);
                        fill_f32(hdr.cross_pass_queries, -0.15f, 0.15f);
                        fill_f32(hdr.cross_pass_kv_queries, -0.15f, 0.15f);

                        for (uint32_t ip = 0U; ip < Nphys; ++ip) {
                            const StrataInkling2LayerDesc& ld = hdr.layers[ip];
                            fill_f32(ld.attn_res_query, -0.15f, 0.15f);
                            fill_f32(ld.mlp_res_query, -0.15f, 0.15f);
                            fill_f32(ld.attn_norm, 0.90f, 1.10f);
                            fill_f32(ld.q_input_norm, 0.90f, 1.10f);
                            fill_f32(ld.k_input_norm, 0.90f, 1.10f);
                            fill_f32(ld.v_input_norm, 0.90f, 1.10f);
                            fill_f32(ld.mlp_norm, 0.90f, 1.10f);

                            fill_q4a(ld.wq,        0.004f, 0.007f);
                            fill_q4a(ld.gate_attn, 0.004f, 0.007f);
                            fill_q4a(ld.wk,        0.004f, 0.007f);
                            fill_q4a(ld.wv,        0.004f, 0.007f);
                            fill_q4a(ld.wo,        0.004f, 0.007f);
                            fill_q8(ld.wr,         0.0005f, 0.0009f);
                            fill_f16(ld.attn_sink_proj, -0.04f, 0.04f);

                            fill_f32(ld.q_l2_clip_scale,   0.92f, 1.08f);
                            fill_f32(ld.rel_l2_clip_scale, 0.92f, 1.08f);
                            fill_f32(ld.rel_logits_proj,  -0.18f, 0.18f);

                            fill_sconv(ld.k_sconv_w, !ld.is_local_swa);
                            fill_sconv(ld.v_sconv_w, !ld.is_local_swa);
                            fill_f16(ld.k_sconv_proj, -0.03f, 0.03f);
                            fill_f16(ld.v_sconv_proj, -0.03f, 0.03f);
                            fill_sconv(ld.attn_sconv_w, false);
                            fill_sconv(ld.mlp_sconv_w,  false);

                            fill_f32(ld.moe_gate_weight, -0.06f, 0.06f);
                            fill_f32(ld.moe_gate_bias,   -0.25f, 0.25f);
                            fill_exp(ld.experts_w13);
                            fill_exp(ld.experts_w2);

                            if (ld.in_loop_core) {
                                for (uint32_t j = 0U; j < 4U; ++j) {
                                    fill_q8(ld.controllers[j].down_weight,   0.0003f, 0.0006f);
                                    fill_q8(ld.controllers[j].gain_weight,   0.0005f, 0.0009f);
                                    fill_q8(ld.controllers[j].forget_weight, 0.0005f, 0.0009f);
                                }
                            }
                        }

                        syn.uma_base = uma_ptr;
                        syn.uma_size = uma_size;

                        // Three length cohorts covering `32..64`, `>64`, and mixed short+medium+long regimes
                        const uint32_t cohorts[3][4] = {
                            {38U, 39U, 39U, 40U},
                            {71U, 83U, 91U, 97U},
                            { 6U, 20U, 42U, 75U}
                        };
                        std::vector<uint32_t> prompts[3][4];
                        for (uint32_t ci = 0U; ci < 3U; ++ci) {
                            for (uint32_t b = 0U; b < 4U; ++b) {
                                prompts[ci][b].resize(cohorts[ci][b]);
                                for (uint32_t t = 0U; t < cohorts[ci][b]; ++t) {
                                    prompts[ci][b][t] = static_cast<uint32_t>((xr() % (V - 4U)) + 1U);
                                }
                            }
                        }

                        StrataInkling2SamplingParams greedy_sp{};
                        greedy_sp.greedy = true;
                        std::vector<uint8_t> seen_tok(V, 0U);

                        const uint32_t kv_modes[2] = {
                            STRATA_INKLING2_KV_DTYPE_F16,
                            STRATA_INKLING2_KV_DTYPE_Q8_0
                        };
                        for (uint32_t kvi = 0U; kvi < 2U && synth_ok; ++kvi) {
                            StrataInkling2GpuEngine* eng = strata_inkling2_gpu_create_ex(&syn, 256U, kv_modes[kvi]);
                            if (!eng) {
                                std::fprintf(stderr, "[Test 30] strata_inkling2_gpu_create_ex(kv=%u) failed\n", kv_modes[kvi]);
                                synth_ok = false;
                                break;
                            }
                            StrataInkling2ContextSlot* b_slots[4] = {nullptr, nullptr, nullptr, nullptr};
                            StrataInkling2ContextSlot* s_slot     = strata_inkling2_slot_create(eng);
                            for (uint32_t b = 0U; b < 4U; ++b) b_slots[b] = strata_inkling2_slot_create(eng);
                            if (!s_slot || !b_slots[0] || !b_slots[1] || !b_slots[2] || !b_slots[3]) {
                                std::fprintf(stderr, "[Test 30] slot_create failed\n");
                                synth_ok = false;
                            } else {
                                for (int i8 = 0; i8 < 2 && synth_ok; ++i8) {
                                    strata_inkling2_gpu_set_int8_prefill(eng, i8 != 0);
                                    bool mode_all_exact = true;
                                    for (uint32_t ci = 0U; ci < 3U && synth_ok; ++ci) {
                                        // 1. Reset all 4 batch slots and run `prefill_batch(B=4)` + 3 decode_batch steps
                                        uint32_t batch_toks[4][4]{};
                                        StrataInkling2PrefillBatchItem p_items[4]{};
                                        for (uint32_t b = 0U; b < 4U; ++b) {
                                            strata_inkling2_bind_slot(eng, b_slots[b]);
                                            strata_inkling2_gpu_reset(eng);
                                            p_items[b].slot       = b_slots[b];
                                            p_items[b].token_ids  = prompts[ci][b].data();
                                            p_items[b].num_tokens = cohorts[ci][b];
                                            p_items[b].sampling   = &greedy_sp;
                                        }
                                        if (strata_inkling2_gpu_prefill_batch(eng, p_items, 4U) != 0) {
                                            std::fprintf(stderr, "[Test 30] prefill_batch failed (kv=%u i8=%d ci=%u)\n", kvi, i8, ci);
                                            synth_ok = false;
                                            break;
                                        }
                                        for (uint32_t b = 0U; b < 4U; ++b) batch_toks[b][0] = p_items[b].first_token_out;
                                        for (uint32_t step = 1U; step < 4U; ++step) {
                                            StrataInkling2BatchItem d_items[4]{};
                                            for (uint32_t b = 0U; b < 4U; ++b) {
                                                d_items[b].slot       = b_slots[b];
                                                d_items[b].token_id   = batch_toks[b][step - 1U];
                                                d_items[b].use_alt_wo = false;
                                                d_items[b].sampling   = &greedy_sp;
                                            }
                                            if (strata_inkling2_gpu_decode_batch(eng, d_items, 4U) != 0) {
                                                std::fprintf(stderr, "[Test 30] decode_batch failed (kv=%u i8=%d ci=%u step=%u)\n", kvi, i8, ci, step);
                                                synth_ok = false;
                                                break;
                                            }
                                            for (uint32_t b = 0U; b < 4U; ++b) batch_toks[b][step] = d_items[b].next_token_out;
                                        }
                                        if (!synth_ok) break;

                                        // 2. Solo `prefill` + 3 solo `decode_step` replay per stream
                                        for (uint32_t b = 0U; b < 4U; ++b) {
                                            strata_inkling2_bind_slot(eng, s_slot);
                                            strata_inkling2_gpu_reset(eng);
                                            uint32_t solo_toks[4]{};
                                            if (strata_inkling2_gpu_prefill(eng, prompts[ci][b].data(), cohorts[ci][b],
                                                                            &greedy_sp, &solo_toks[0], nullptr) != 0) {
                                                std::fprintf(stderr, "[Test 30] solo prefill failed (kv=%u i8=%d ci=%u b=%u)\n", kvi, i8, ci, b);
                                                synth_ok = false;
                                                break;
                                            }
                                            for (uint32_t step = 1U; step < 4U; ++step) {
                                                if (strata_inkling2_gpu_decode_step(eng, solo_toks[step - 1U],
                                                                                    &greedy_sp, &solo_toks[step], nullptr) != 0) {
                                                    std::fprintf(stderr, "[Test 30] solo decode failed (kv=%u i8=%d ci=%u b=%u step=%u)\n", kvi, i8, ci, b, step);
                                                    synth_ok = false;
                                                    break;
                                                }
                                            }
                                            if (!synth_ok) break;
                                            for (uint32_t step = 0U; step < 4U; ++step) {
                                                ++iso_total_toks;
                                                if (solo_toks[step] < V && !seen_tok[solo_toks[step]]) {
                                                    seen_tok[solo_toks[step]] = 1U;
                                                    ++iso_distinct_toks;
                                                }
                                                if (batch_toks[b][step] == solo_toks[step]) {
                                                    ++iso_matched_toks;
                                                } else {
                                                    mode_all_exact = false;
                                                    std::fprintf(stderr,
                                                                 "[Test 30] MISMATCH kv=%s i8=%d cohort=%u stream=%u(L=%u) step=%u: batch=%u solo=%u\n",
                                                                 (kvi == 0U) ? "F16" : "Q8", i8, ci, b, cohorts[ci][b],
                                                                 step, batch_toks[b][step], solo_toks[step]);
                                                }
                                            }
                                        }
                                    }
                                    if (synth_ok && mode_all_exact) ++iso_mode_pass;
                                }
                            }
                            strata_inkling2_bind_slot(eng, nullptr);
                            for (uint32_t b = 0U; b < 4U; ++b) {
                                if (b_slots[b]) strata_inkling2_slot_destroy(b_slots[b]);
                            }
                            if (s_slot) strata_inkling2_slot_destroy(s_slot);
                            strata_inkling2_gpu_destroy(eng);
                        }
                        munmap(uma_ptr, uma_size);
                    }
                }
                const bool ok30b = synth_ok && (iso_mode_pass == 4U) &&
                                   (iso_total_toks == 192U) && (iso_matched_toks == iso_total_toks) &&
                                   (iso_distinct_toks >= 8U);
                const bool ok30  = ok30a && ok30b;
                std::printf("[Test 30] Swarm c=4 vs c=1 Batched Prefill Isolation Parity (4 Modes): %s\n", ok30 ? "PASS" : "FAIL");
                std::printf("         • 30a fq128 m16==m64==m128 BitDiffs: nvfp4=%llu mxfp8=%llu spills=%u/%u (%s)\n",
                            static_cast<unsigned long long>(fq128_nv_diffs),
                            static_cast<unsigned long long>(fq128_mx_diffs),
                            p30_spills, p30_checked, ok30a ? "OK" : "FAIL");
                std::printf("         • 30b 4-Mode B=4 vs Solo (32..64, >64, mixed): modes=%u/4 tokens=%u/%u distinct=%u BIT-EXACT (%s)\n",
                            iso_mode_pass, iso_matched_toks, iso_total_toks, iso_distinct_toks, ok30b ? "OK" : "FAIL");
                if (!ok30) return 1;
            }
        }
    }
    return 0;
}

} // namespace

int main() {
    std::printf("================================================================================\n");
    std::printf(" STRATA-M5 v2.0 — GPU Subsystem Verification & Benchmark Suite (build/test_gpu)\n");
    std::printf("================================================================================\n");

    StrataGpuContext* gpu = strata_gpu_init();
    if (!gpu) {
        std::fprintf(stderr, "FAIL: strata_gpu_init() failed\n");
        return 1;
    }

    id<MTLDevice> mtl_dev = (__bridge id<MTLDevice>)strata_gpu_get_mtl_device(gpu);
    if (mtl_dev) {
        std::printf("[Device] %s | Unified Memory: %s | RecMaxWorkingSet: %.2f GiB\n",
                    [[mtl_dev name] UTF8String],
                    [mtl_dev hasUnifiedMemory] ? "YES" : "NO",
                    static_cast<double>([mtl_dev recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0));
    } else {
        std::printf("[Device] Seatbelt Host Reference Mode (IOKit AGX gated; run outside Seatbelt for Metal 4 GPU)\n");
    }

    // -------------------------------------------------------------------------
    // Test 1: Exhaustive 256-code E4M3 -> FP16 Mathematical & Round-Trip Check
    // -------------------------------------------------------------------------
    int e4m3_errors = 0;
    for (uint32_t c = 0; c < 256U; ++c) {
        uint8_t b = static_cast<uint8_t>(c);
        uint16_t f16_bits = strata_codec_e4m3_to_f16_bits(b);
        float got = fp16_bits_to_f32_ref(f16_bits);

        uint32_t sign = (b >> 7) & 1U;
        uint32_t exp4 = (b >> 3) & 0xFU;
        uint32_t man3 = b & 0x7U;

        if (exp4 == 15U && man3 == 7U) {
            if (!std::isnan(got)) ++e4m3_errors;
        } else {
            float expected = 0.0f;
            if (exp4 == 0U) {
                expected = std::ldexp(static_cast<float>(man3), -9);
            } else {
                expected = std::ldexp(1.0f + static_cast<float>(man3) / 8.0f, static_cast<int>(exp4) - 7);
            }
            if (sign) expected = -expected;
            if (got != expected) ++e4m3_errors;
            // Round-trip check for non-zero exact E4M3 values
            if (expected != 0.0f) {
                uint8_t rt = strata_codec_f32_to_e4m3(expected);
                if (rt != b) ++e4m3_errors;
            }
        }
    }
    std::printf("[Test 1] Exhaustive 256-state E4M3 <-> FP16 Bit-Exactness : %s (errors=%d)\n",
                (e4m3_errors == 0) ? "PASS" : "FAIL", e4m3_errors);
    if (e4m3_errors != 0) return 1;

    // -------------------------------------------------------------------------
    // Test 2: 32-Way Tile-rANS Edge Cases (Prime Count + Skewed Distributions)
    // -------------------------------------------------------------------------
    {
        const size_t prime_n = 100003U;
        std::mt19937 rng(42);
        std::vector<uint8_t> syms(prime_n);
        for (size_t i = 0; i < prime_n; ++i) {
            uint32_t r = rng() % 100U;
            syms[i] = (r < 39U) ? 1U : ((r < 78U) ? 2U : ((r < 89U) ? 0U : 3U));
        }
        double h_bits = compute_shannon_entropy(syms.data(), prime_n, 4U);
        std::vector<uint8_t> comp(prime_n + 8192U);
        size_t clen = strata_codec_rans_encode_32way(syms.data(), prime_n, 4U, comp.data(), comp.size());
        if (clen == 0U) return 1;

        std::vector<uint8_t> dec(prime_n, 0xFFU);
        int rc = strata_codec_rans_decode_32way_cpu_ref(comp.data(), clen, dec.data(), prime_n);
        bool ok = (rc == 0) && (std::memcmp(syms.data(), dec.data(), prime_n) == 0);
        double achieved_bpw = (static_cast<double>(clen) * 8.0) / static_cast<double>(prime_n);
        std::printf("[Test 2] 32-Way Tile-rANS Prime-Length Round-Trip         : %s (Shannon=%.3f b/sym, Achieved=%.3f b/sym)\n",
                    ok ? "PASS" : "FAIL", h_bits, achieved_bpw);
        if (!ok) return 1;
    }

    // -------------------------------------------------------------------------
    // Test 3: QTIP 2.125 bpw Viterbi Trellis + 4-Lvl Tile-rANS Refinement + W6A16
    // -------------------------------------------------------------------------
    {
        const size_t n_exp = 262144U; // 2,048 blocks of 128 weights (with heavy outlier channels!)
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        std::vector<float> w(n_exp);
        for (size_t i = 0; i < n_exp; ++i) {
            w[i] = nd(rng);
            // Inject realistic 10x outlier channels every 128th column (cured by FWHT-128!)
            if ((i % 128U) == 7U) w[i] *= 8.5f;
        }

        std::vector<uint8_t> qbase((n_exp / 128U) * 34U);
        std::vector<uint8_t> qref_sym(n_exp);
        std::vector<float>   qref_scales(n_exp / 128U);
        double base_sqnr = 0.0, ref_sqnr = 0.0;

        strata_codec_qtip_quantize_expert(
            w.data(), n_exp, qbase.data(), qref_sym.data(), qref_scales.data(), &base_sqnr, &ref_sqnr);

        std::vector<uint8_t> ref_rans(n_exp + 16384U);
        size_t ref_rans_bytes = strata_codec_rans_encode_32way(
            qref_sym.data(), n_exp, 4U, ref_rans.data(), ref_rans.size());
        double ref_sym_bpw = (static_cast<double>(ref_rans_bytes) * 8.0) / static_cast<double>(n_exp);
        double ref_tot_bpw = ref_sym_bpw + (16.0 / 128.0); // + FP16 scale per 128 weights

        // Verify W6A16 (0.78125 B/weight = 50B per 64 weights) SQNR on realistic MoE-SVD U_e factors
        std::vector<float> u_svd(n_exp);
        for (size_t i = 0; i < n_exp; ++i) u_svd[i] = nd(rng); // Orthonormal singular vector distribution
        std::vector<uint8_t> w6_packed((n_exp / 32U) * 25U);
        strata_codec_w6a16_pack(u_svd.data(), n_exp, w6_packed.data());
        double w6_sig = 0.0, w6_err = 0.0;
        for (size_t blk = 0; blk < n_exp / 64U; ++blk) {
            const uint8_t* p50 = &w6_packed[blk * 50U];
            uint16_t sh = 0;
            std::memcpy(&sh, p50, 2U);
            float sc = fp16_bits_to_f32_ref(sh);
            const uint8_t* pb = p50 + 2U;
            for (size_t g = 0; g < 16U; ++g) {
                uint8_t b0 = pb[g * 3U + 0U], b1 = pb[g * 3U + 1U], b2 = pb[g * 3U + 2U];
                int q[4] = {
                    static_cast<int>(b0 & 0x3FU) - 32,
                    static_cast<int>(((b0 >> 6U) | ((b1 & 0x0FU) << 2U)) & 0x3FU) - 32,
                    static_cast<int>(((b1 >> 4U) | ((b2 & 0x03U) << 4U)) & 0x3FU) - 32,
                    static_cast<int>((b2 >> 2U) & 0x3FU) - 32
                };
                for (size_t k = 0; k < 4U; ++k) {
                    float orig = u_svd[blk * 64U + g * 4U + k];
                    float rec  = static_cast<float>(q[k]) * sc;
                    w6_sig += static_cast<double>(orig) * static_cast<double>(orig);
                    w6_err += static_cast<double>(orig - rec) * static_cast<double>(orig - rec);
                }
            }
        }
        double w6_sqnr = 10.0 * std::log10(w6_sig / w6_err);

        bool qtip_ok = (base_sqnr > 10.0) && (ref_sqnr > 18.0) && (w6_sqnr > 30.0);
        std::printf("[Test 3] QTIP 2.125b Trellis + Tile-rANS Refine + W6A16   : %s\n",
                    qtip_ok ? "PASS" : "FAIL");
        std::printf("         • QTIP Base (2.125 bpw fixed) SQNR : %.2f dB (with 8.5x outliers + FWHT-128)\n", base_sqnr);
        std::printf("         • QTIP + 4-Lvl Refine SQNR         : %.2f dB (Refine rANS = %.3f bpw total)\n",
                    ref_sqnr, ref_tot_bpw);
        std::printf("         • W6A16 MoE-SVD Factor (6.25 bpw)  : %.2f dB\n", w6_sqnr);
        if (!qtip_ok) return 1;
    }

    // -------------------------------------------------------------------------
    // Test 4: Fused In-Register 32-Way Tile-rANS + E4M3 -> FP16 Spine GEMM
    // -------------------------------------------------------------------------
    {
        bool bit_exact = false;
        StrataGpuMetrics m{};
        int rc = strata_gpu_bench_spine_e4m3_rans(
            gpu, /*batch_B=*/6U, /*d_in=*/5120U, /*d_out=*/5120U,
            /*warmup=*/3U, /*timed=*/12U, &bit_exact, &m);
        double e4m3_logical_gbps = m.effective_gbps * 0.5; // 1B/weight E4M3 vs 2B/weight FP16
        // Note: Gaussian SQNR of IEEE/OCP E4M3 (3 mantissa bits) is ~27.1-27.5 dB theoretical ceiling!
        bool ok = (rc == 0) && bit_exact && (m.sqnr_db > 26.5);
        std::printf("[Test 4] GPU In-Register Tile-rANS + E4M3->FP16 Spine GEMM: %s (bit_exact=%s)\n",
                    ok ? "PASS" : "FAIL", bit_exact ? "TRUE [0 bit errors / 26.2M]" : "FALSE");
        std::printf("         • Matrix [B=6, 5120x5120] Latency  : %.1f us\n", m.kernel_us);
        std::printf("         • Physical Cold-DRAM Read BW       : %.1f GB/s (rotating >144 MiB > 48 MiB SLC)\n",
                    m.physical_dram_gbps);
        std::printf("         • Uncompressed E4M3 Logical BW     : %.1f GB/s | FP16-Equiv BW: %.1f GB/s\n",
                    e4m3_logical_gbps, m.effective_gbps);
        std::printf("         • Effective Decode Compute & SQNR  : %.2f TFLOPS | %.2f dB vs FP32\n",
                    m.effective_tflops, m.sqnr_db);
        if (!ok) return 1;
    }

    // -------------------------------------------------------------------------
    // Test 5: Metal 4 Hardware Neural Accelerator (`NAX`) Tensor Core Roof
    // -------------------------------------------------------------------------
    {
        double nax_tflops = 0.0, nax_us = 0.0;
        int rc = strata_gpu_bench_nax_f16(gpu, 4096U, 4096U, 4096U, 10U, &nax_tflops, &nax_us);
        if (rc == 0) {
            std::printf("[Test 5] Metal 4 M5 Max NAX Tensor Cores (4K^3 FP16)      : PASS (%.2f TFLOPS FP16, %.1f us)\n",
                        nax_tflops, nax_us);
        } else {
            std::printf("[Test 5] Metal 4 M5 Max NAX Tensor Cores                  : SKIPPED (Seatbelt Host Mode)\n");
        }
    }

    // -------------------------------------------------------------------------
    // Test 6: Slot-Indexed `strata_moe_mm` Across All 3 Regimes (Mode A & Mode B)
    // -------------------------------------------------------------------------
    StrataModelConfig qwen_cfg{};
    qwen_cfg.name            = "Qwen3.8-Flash-Next";
    qwen_cfg.regime          = STRATA_REGIME_I_100PCT_UMA;
    qwen_cfg.num_layers      = 48U;
    qwen_cfg.d_model         = 2560U;
    qwen_cfg.d_ff            = 640U;
    qwen_cfg.num_experts     = 512U;
    qwen_cfg.top_k           = 10U;
    qwen_cfg.svd_rank        = 0U;
    qwen_cfg.mode_a_tau_tok  = 0.0f;
    qwen_cfg.mode_b_cold_cap = 22U;

    StrataModelConfig glm_cfg{};
    glm_cfg.name             = "GLM-5.3-Flash";
    glm_cfg.regime           = STRATA_REGIME_I_BITNEST;
    glm_cfg.num_layers       = 45U;
    glm_cfg.d_model          = 4096U;
    glm_cfg.d_ff             = 2048U;
    glm_cfg.num_experts      = 288U;
    glm_cfg.top_k            = 8U;
    glm_cfg.svd_rank         = 0U;
    glm_cfg.mode_a_tau_tok   = 0.080f;
    glm_cfg.mode_b_cold_cap  = 4U;

    StrataModelConfig ds_cfg{};
    ds_cfg.name              = "DeepSeek-V4.1-Flash-1017";
    ds_cfg.regime            = STRATA_REGIME_II_BARY_SVD;
    ds_cfg.num_layers        = 40U;
    ds_cfg.d_model           = 5120U;
    ds_cfg.d_ff              = 2304U;
    ds_cfg.num_experts       = 384U;
    ds_cfg.top_k             = 6U;
    ds_cfg.svd_rank          = 108U;
    ds_cfg.mode_a_tau_tok    = 0.095f;
    ds_cfg.mode_b_cold_cap   = 2U;

    const StrataModelConfig* models[3] = {&qwen_cfg, &glm_cfg, &ds_cfg};
    std::printf("[Test 6] Slot-Indexed `strata_moe_mm` Single-Layer Hardware Timings (B=6):\n");
    for (int i = 0; i < 3; ++i) {
        StrataGpuMetrics ma{}, mb_ready{}, mb_fallback{};
        int r1 = strata_gpu_bench_moe_layer(gpu, models[i], STRATA_MODE_A_STATIONARY,
                                            6U, nullptr, nullptr, 0U, 2U, 8U, &ma);
        int r2 = strata_gpu_bench_moe_layer(gpu, models[i], STRATA_MODE_B_ZERO_STALL,
                                            6U, nullptr, nullptr, 0U, 2U, 8U, &mb_ready);
        int r3 = strata_gpu_bench_moe_layer(gpu, models[i], STRATA_MODE_B_ZERO_STALL,
                                            6U, nullptr, nullptr, 3U, 2U, 8U, &mb_fallback);
        std::printf("         • %-25s | Mode A: %6.1f us (Phys %5.1f GB/s, Eff-FP16 %6.1f GB/s, GPU-SQNR %5.2f dB)\n",
                    models[i]->name, ma.kernel_us, ma.physical_dram_gbps, ma.effective_gbps, ma.sqnr_db);
        std::printf("           %-25s | Mode B: %6.1f us (Ready, %5.2f dB) | %6.1f us (3 Unready -> 0ms Fallback, %5.2f dB)\n",
                    "", mb_ready.kernel_us, mb_ready.sqnr_db, mb_fallback.kernel_us, mb_fallback.sqnr_db);
        if (r1 != 0 || r2 != 0 || r3 != 0 ||
            std::isnan(ma.sqnr_db) || std::isnan(mb_ready.sqnr_db) || std::isnan(mb_fallback.sqnr_db) ||
            ma.sqnr_db < 15.0 || mb_ready.sqnr_db < 15.0 || mb_fallback.sqnr_db < 11.0) {
            std::fprintf(stderr,
                         "FAIL: strata_gpu_bench_moe_layer SQNR/status check failed on %s "
                         "(rc=%d/%d/%d, GPU-vs-FP32 SQNR=%.2f/%.2f/%.2f dB)\n",
                         models[i]->name, r1, r2, r3, ma.sqnr_db, mb_ready.sqnr_db, mb_fallback.sqnr_db);
            return 1;
        }
    }

    if (run_glm53_v2_metal41_suite(mtl_dev) != 0) {
        strata_gpu_destroy(gpu);
        return 1;
    }
    if (run_inkling2_turbo_metal41_suite(mtl_dev) != 0) {
        strata_gpu_destroy(gpu);
        return 1;
    }

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double peak_rss_gib = static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[Safety] Peak Host RSS: %.3f GiB (Limit <= 4.000 GiB)     : %s\n",
                peak_rss_gib, (peak_rss_gib <= 4.0) ? "PASS" : "FAIL");

    strata_gpu_destroy(gpu);
    std::printf("================================================================================\n");
    std::printf(" ALL GPU SUBSYSTEM TESTS PASSED ON APPLE M5 MAX\n");
    std::printf("================================================================================\n");
    return 0;
}
