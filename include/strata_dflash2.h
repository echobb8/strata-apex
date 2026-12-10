#ifndef STRATA_DFLASH2_H
#define STRATA_DFLASH2_H

/*
 * STRATA-APEX — Native Apple Silicon Sidecar ABI, CPU FP32 Reference Oracle,
 * Exact Block Verification (Sun et al., ICLR 2025), and M5-Max-Calibrated VCAP Planner
 * for `incoai/Inkling-2-Mini-DFlash2` (Apache-2.0)
 *
 * Verified Checkpoint Architecture (`incoai/Inkling-2-Mini-DFlash2`, 81 BF16 tensors, 494.98M params):
 *   - Backbone: 5 Qwen3-style non-causal sliding-window layers (`is_causal = false`,
 *     `sliding_window = 2048`, `hidden_size = 2304`, `intermediate_size = 6912`,
 *     `num_attention_heads = 32`, `num_key_value_heads = 8`, `head_dim = 128`, GQA-4,
 *     per-head Q/K RMSNorm `eps = 1e-6`, NeoX rotate-half RoPE `rope_theta = 10000.0`).
 *   - Target Context Tap Fusion:
 *       * Captures identical logical layer visits `{5, 23, 41, 48}` as Inkling-2-Mini DSpark
 *         (`b_mtp_taps_chunk` layout `[M, 4, 2304]` = `[M, 9216]` FP32, visit 48 = post-final-norm).
 *       * `ctx = hidden_norm(fc(concat_taps))` -> projected into each layer's SWA-2048 ring buffer
 *         (`5 layers x 2 (K,V) x 2048 x 1024 x 2B = 40.0 MiB / stream` in FP16) using each layer's
 *         `k_proj`, `v_proj`, `k_norm`, and RoPE at committed token position `pos` (slot `pos % 2048`).
 *   - Block-Local 2-Tap Dynamic Grouped Depthwise Convolution (`DFlashGroupedConv`):
 *       * Wraps BOTH attention and MLP sublayers (`10` modules across 5 layers; `kernel_size = 2`,
 *         `group_size = 16`, `num_groups = 144`, `proj_dim = 2 * 2 * 144 = 576`).
 *       * Stateless across blocks (`t = r % 8`):
 *           `dyn = kernel_projection(h_norm)` reshaped `[2 sides (in=0, out=1), 2 taps, 144 groups]`
 *           `y[t, c] = (base[side, 0, c] + dyn[t, side, 0, c/16]) * z[t, c]`
 *                   `+ (t > 0 ? (base[side, 1, c] + dyn[t, side, 1, c/16]) * z[t-1, c] : 0)`
 *   - Shared Target Embedding & LM Head Contract (for `p2-gpu-batch`):
 *       1. Input Embeddings (`M = 8 * B`):
 *          Block row 0 = verified `anchor_token_id`; rows 1..7 = `mask_token_id` (`200056`).
 *          Embedded via target's `embed_tokens` + `embed_norm` (`RMSNorm(..., target.rms_norm_eps)`),
 *          supporting both FP16 and `Q4_A` target bundles via existing `pso_embed_rmsnorm*`.
 *       2. Draft Candidate LM Head (`M_pred = 7 * B`, rows `1..7` post-`final_norm`):
 *          Projects normalized block hidden states `h_final[1..7]` through EITHER:
 *            - Target's 32K FR-Spec `frspec.unembed_q4a` (`42.5 MiB`, pins in M5 Max 48 MiB SLC)
 *              mapping local index `i -> frspec.token_ids[i]`, OR
 *            - Optional 64K hot-vocab `Q4_A` head (`84.9 MiB`, ascending target IDs), OR
 *            - Full unpadded target `unembed` (`200058` rows; NEVER include padded `200058..201023`).
 *          CRITICAL (`selector_softcap_mode = "after_correction"`):
 *            Unary candidate logits from `lm_head` MUST remain UNCAPPED before bilinear correction!
 *            Select top-16 `(cand_ids, raw_unary)` per draft row (highest value, lowest token ID tie-break).
 *       3. Candidate Path Selector (`rank = 256`, `top_k = 16`, `softcap = 30.0`):
 *          `g[t] = hidden_projection @ h_final[t]` (`[256]`)
 *          Walk `t = 1..7` (`prev = anchor_id` at `t=1`, then `prev = draft[t-1]`):
 *            `raw[c]    = raw_unary[t, c] + dot(pred_codebook[prev] * g[t], succ_codebook[cand_ids[t, c]])`
 *            `capped[c] = 30.0f * tanhf(raw[c] / 30.0f)`   (softcap AFTER correction!)
 *          - Greedy (`T=0`): pick `argmax_c capped[c]`; `chance_raw[t] = softmax_1(capped)[best]`.
 *          - Sampled under Exact BV (`T>0`):
 *              * `q[t, c] = softmax_c(capped[c] / T)` (exported to host BV verifier).
 *              * Draw `draft[t]` from `q[t, :]` using independent per-hold `strata_dflash2_bv_draft_seed`.
 *              * CRITICAL VCAP INVARIANT (`0.00000 KL`): `chance_raw[t]` MUST be computed solely from
 *                the pre-correction unary logits `max_c softmax_1(30.0 * tanh(raw_unary[t, c] / 30.0))`
 *                so VCAP verify widths depend ONLY on context/anchor, NEVER on drawn drafts!
 *       4. Target Verification LM Head:
 *          ALWAYS runs full unpadded target `unembed` (`200058` rows) so output law is provably
 *          `0.00000 KL` regardless of draft quantization or hot-vocab shortlist.
 *
 *   - Quantized Sidecar Layout (`inkling2_dflash2.strata`, ~582 MiB default Q8_0; ~422 MiB optional Q4_A, 16 KiB UMA):
 *       * Binary-compatible `StrataDFlash2TensorSlice` (32 bytes, identical dtype IDs and planar
 *         `Q8_0`/`Q4_A` gs=64 sub-array layouts to `StrataInkling2TensorSlice` in `strata_inkling2.h`)
 *         so Metal 4 GPU dispatchers can reuse existing `Q8_0`/`Q4_A`/`FP16` NAX & GEMV pipelines directly.
 *       * Default `Q8_0` 5L backbone (`365.7 MiB` active/hold -> ~0.68 ms DRAM @ 540 GB/s M5 Max) delivers
 *         `43.99 dB` weight SNR and `>0.996` end-to-end 5L hidden cosine (vs `Q4_A`'s `0.74-0.80` due to
 *         DFlash2's 10 dynamic grouped convs + `norm.weight` up to `8.0`), matching 8-bit DFlash2 practice.
 *
 * Shared between C/C++/ObjC++ host code and Metal MSL kernels (`__METAL_VERSION__`-safe).
 */

#ifndef __METAL_VERSION__
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "strata_paths.h"
typedef uint8_t  sdf2_u8;
typedef uint16_t sdf2_u16;
typedef uint32_t sdf2_u32;
typedef uint64_t sdf2_u64;
#else
typedef uchar    sdf2_u8;
typedef ushort   sdf2_u16;
typedef uint     sdf2_u32;
typedef ulong    sdf2_u64;
#endif

/* ============================================================================
 * 1. Format & Architecture Constants
 * ============================================================================ */

#define STRATA_DFLASH2_MAGIC_U64                 0x30324644354D5453ULL /* "STM5DF20" */
#define STRATA_DFLASH2_FORMAT_VERSION            1U
#define STRATA_DFLASH2_PAGE_BYTES                16384ULL              /* 16 KiB Apple Silicon VM page */
#define STRATA_DFLASH2_HEADER_PADDED_BYTES       16384U                /* 16 KiB padded header */
#define STRATA_DFLASH2_TENSOR_ALIGN              256ULL                /* 256 B Metal buffer offset align */
#define STRATA_DFLASH2_QUANT_GROUP_SIZE          64U                   /* Matches STRATA_INKLING2_QUANT_GROUP_SIZE */

/* Tensor dtypes — numeric values match STRATA_INKLING2_DTYPE_* exactly for zero-copy reuse! */
#define STRATA_DFLASH2_DTYPE_NONE                0U
#define STRATA_DFLASH2_DTYPE_F32                 1U /* IEEE-754 float32 */
#define STRATA_DFLASH2_DTYPE_F16                 2U /* IEEE-754 float16 */
#define STRATA_DFLASH2_DTYPE_Q8_0                5U /* Planar symmetric Int8 gs=64: i8[R,C] + align256 + f16[R,C/64] */
#define STRATA_DFLASH2_DTYPE_Q4_A                6U /* Planar affine Q4 gs=64: u32[R,C/8] + align256 + f16[R,C/64] + align256 + f16[R,C/64] */

/* Canonical Inkling-2-Mini-DFlash2 architecture constants */
#define STRATA_DFLASH2_MAX_LAYERS                8U
#define STRATA_DFLASH2_NUM_LAYERS                5U
#define STRATA_DFLASH2_HIDDEN_SIZE               2304U
#define STRATA_DFLASH2_INTERMEDIATE_SIZE         6912U
#define STRATA_DFLASH2_NUM_Q_HEADS               32U
#define STRATA_DFLASH2_NUM_KV_HEADS              8U
#define STRATA_DFLASH2_HEAD_DIM                  128U
#define STRATA_DFLASH2_Q_DIM                     4096U  /* 32 * 128 */
#define STRATA_DFLASH2_KV_DIM                    1024U  /* 8 * 128 */
#define STRATA_DFLASH2_SLIDING_WINDOW            2048U
#define STRATA_DFLASH2_BLOCK_SIZE                8U
#define STRATA_DFLASH2_MAX_DRAFT_K               7U
#define STRATA_DFLASH2_MASK_TOKEN_ID             200056U
#define STRATA_DFLASH2_NUM_TAPS                  4U     /* Inkling-2-Mini default: {5, 23, 41, 48} */
#define STRATA_DFLASH2_MAX_TAPS                  8U     /* Generalized DFlash2 tap limit (Qwen4 uses 5 taps) */
#define STRATA_DFLASH2_CONV_KERNEL_SIZE          2U
#define STRATA_DFLASH2_CONV_GROUP_SIZE           16U
#define STRATA_DFLASH2_CONV_NUM_GROUPS           144U   /* 2304 / 16 */
#define STRATA_DFLASH2_CONV_PROJ_DIM             576U   /* 2 sides * 2 taps * 144 groups */
#define STRATA_DFLASH2_SELECTOR_RANK             256U
#define STRATA_DFLASH2_SELECTOR_TOP_K            16U
#define STRATA_DFLASH2_VOCAB_UNPADDED            200058U
#define STRATA_DFLASH2_VOCAB_PADDED              201024U
#define STRATA_DFLASH2_SOFTCAP                   30.0f
#define STRATA_DFLASH2_ROPE_THETA                10000.0f
#define STRATA_DFLASH2_RMS_NORM_EPS              1.0e-6f
#define STRATA_DFLASH2_SOFTCAP_BEFORE_CORRECTION 0U
#define STRATA_DFLASH2_SOFTCAP_AFTER_CORRECTION  1U

/* Exact Block Verification (0033 sparse top_k 1..64 & 0041 17-outcome full-vocab top_k=0) */
#define STRATA_DFLASH2_BV_MAX_LAW_K              64U
#define STRATA_DFLASH2_BV_LAW_WORDS              130U          /* 2 + 2 * 64 u32 words per row */
#define STRATA_DFLASH2_BV_FULL_FLAG              0x80000000U
#define STRATA_DFLASH2_BV_FULL_WORDS             36U           /* 4 + 2 * 16 u32 words per row */
#define STRATA_DFLASH2_BV_TOKEN_NONE             0xFFFFFFFFU
#define STRATA_DFLASH2_BV_FULL_NEVER_FLOOR       24.0f         /* Matches sample floor: m - 24.0 */

/* VCAP Planner limits */
#define STRATA_DFLASH2_VCAP_MAX_STREAMS          16U
#define STRATA_DFLASH2_VCAP_MAX_ROWS             128U
#define STRATA_DFLASH2_VCAP_LANDING_BINS         16U
#define STRATA_DFLASH2_VCAP_CTX_BUCKETS          4U     /* <4K, 4K-16K, 16K-64K, >=64K */
#define STRATA_DFLASH2_ACCEPT_RING_LEN           512U

#define STRATA_DFLASH2_DRAFT_COST_FIXED_BLOCK    0U     /* Fixed 8-row parallel DFlash2 block (Inkling-2) */
#define STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK   1U     /* Causal truncated DFlash2 block (verify_next + 2) */
#define STRATA_DFLASH2_DRAFT_COST_SEQUENTIAL_MTP 2U     /* Sequential K-pass MTP (cost scales with max_k) */

/* VCAP hardware/quant cost profiles (see `strata_dflash2_vcap_apply_profile`). */
#define STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4   0U     /* Legacy `-fast` NVFP4 curve (default, byte-identical) */
#define STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8     1U     /* Qwen4-35B-A3B Q8_0 bundle (M5 Max measured) */
#define STRATA_DFLASH2_VCAP_Q8_REF_BYTES_PER_TOK 3.472e9 /* Q8_0 anchors normalised to 3.472 GB/tok active */

#define STRATA_DFLASH2_FILENAME                  "inkling2_dflash2.strata"
#define STRATA_DFLASH2_QWEN4_FILENAME            "qwen4_dflash2.strata"
#ifndef __METAL_VERSION__
#define STRATA_DFLASH2_DEFAULT_HF_DIR            strata_apex_bundle_path("hf-inkling-2-mini-dflash2")
#define STRATA_DFLASH2_DEFAULT_PATH              strata_apex_bundle_path("inkling2_dflash2.strata")
#define STRATA_DFLASH2_QWEN4_DEFAULT_HF_DIR      strata_apex_bundle_path("hf-qwen4-35b-a3b-dflash2")
#define STRATA_DFLASH2_QWEN4_DEFAULT_PATH        strata_apex_bundle_path("qwen4_dflash2.strata")
#endif

/* ============================================================================
 * 2. On-Disk Sidecar Binary Descriptors (POD, Exact 8-Byte Aligned)
 * ============================================================================ */

/* Binary-identical 32-byte layout to StrataInkling2TensorSlice. */
typedef struct StrataDFlash2TensorSlice {
    sdf2_u64 offset;
    sdf2_u64 bytes;
    sdf2_u32 elem_count;
    sdf2_u32 dtype;  /* STRATA_DFLASH2_DTYPE_F32, F16, Q8_0, or Q4_A */
    sdf2_u32 shape0; /* Rows (outer dim) */
    sdf2_u32 shape1; /* Cols (inner dim, 1 for 1D) */
} StrataDFlash2TensorSlice;

typedef struct StrataDFlash2Config {
    sdf2_u32 num_layers;                                   /* 5 */
    sdf2_u32 hidden_size;                                  /* 2304 */
    sdf2_u32 intermediate_size;                            /* 6912 */
    sdf2_u32 num_attention_heads;                          /* 32 */
    sdf2_u32 num_key_value_heads;                          /* 8 */
    sdf2_u32 head_dim;                                     /* 128 */
    sdf2_u32 sliding_window;                               /* 2048 */
    sdf2_u32 block_size;                                   /* 8 */
    sdf2_u32 mask_token_id;                                /* 200056 */
    sdf2_u32 num_target_layers;                            /* 48 */
    sdf2_u32 num_taps;                                     /* 4 */
    sdf2_u32 is_causal;                                    /* 0 (non-causal block attention) */
    sdf2_u32 target_layer_ids[STRATA_DFLASH2_NUM_TAPS];    /* {5, 23, 41, 48} */
    sdf2_u32 conv_kernel_size;                             /* 2 */
    sdf2_u32 conv_group_size;                              /* 16 */
    sdf2_u32 selector_rank;                                /* 256 */
    sdf2_u32 selector_top_k;                               /* 16 */
    sdf2_u32 selector_softcap_mode;                        /* 1 = AFTER_CORRECTION */
    sdf2_u32 vocab_size_unpadded;                          /* 200058 */
    sdf2_u32 vocab_size_padded;                            /* 201024 */
    sdf2_u32 reserved0;
    float    rms_norm_eps;                                 /* 1e-6f */
    float    rope_theta;                                   /* 10000.0f */
    float    final_logit_softcapping;                      /* 30.0f */
    float    reserved1;
} StrataDFlash2Config;

typedef struct StrataDFlash2LayerDesc {
    sdf2_u32 layer_idx;
    sdf2_u32 reserved0;

    /* Norms (F32, lossless) */
    StrataDFlash2TensorSlice input_layernorm;          /* F32 [2304] */
    StrataDFlash2TensorSlice post_attention_layernorm; /* F32 [2304] */
    StrataDFlash2TensorSlice q_norm;                   /* F32 [128]  */
    StrataDFlash2TensorSlice k_norm;                   /* F32 [128]  */

    /* Self-Attention Linear Projections (Q8_0 default; Q4_A / F16 supported) */
    StrataDFlash2TensorSlice q_proj;                   /* [4096, 2304] */
    StrataDFlash2TensorSlice k_proj;                   /* [1024, 2304] */
    StrataDFlash2TensorSlice v_proj;                   /* [1024, 2304] */
    StrataDFlash2TensorSlice o_proj;                   /* [2304, 4096] */

    /* SwiGLU MLP Linear Projections (Q8_0 default; Q4_A / F16 supported) */
    StrataDFlash2TensorSlice gate_proj;                /* [6912, 2304] */
    StrataDFlash2TensorSlice up_proj;                  /* [6912, 2304] */
    StrataDFlash2TensorSlice down_proj;                /* [2304, 6912] */

    /* 2-Tap Dynamic Grouped Depthwise Convolutions (base F32 [4, 2304], proj Q8_0/F16 [576, 2304]) */
    StrataDFlash2TensorSlice attn_conv_base;           /* F32 [4, 2304] (side 0..1, tap 0..1, H) */
    StrataDFlash2TensorSlice attn_conv_proj;           /* Q8_0/F16 [576, 2304] */
    StrataDFlash2TensorSlice mlp_conv_base;            /* F32 [4, 2304] (side 0..1, tap 0..1, H) */
    StrataDFlash2TensorSlice mlp_conv_proj;            /* Q8_0/F16 [576, 2304] */
} StrataDFlash2LayerDesc;

typedef struct StrataDFlash2Header {
    sdf2_u64 magic;
    sdf2_u32 version;
    sdf2_u32 header_padded_bytes;
    sdf2_u64 total_file_bytes;
    sdf2_u64 active_bytes_per_block;   /* 5L block pass weight bytes read per hold (excl. shared LM head) */
    sdf2_u64 ctx_ingest_bytes_per_tok; /* fc + 5L k/v weight bytes read during context ingest */
    sdf2_u64 kv_ring_bytes_per_stream; /* 5 * 2 * 2048 * 1024 * 2 = 40 MiB FP16 ring per stream */
    sdf2_u32 num_tensors;              /* 81 source HF tensors converted */
    sdf2_u32 reserved0;

    StrataDFlash2Config cfg;

    /* Context Tap Fusion & Final Norm */
    StrataDFlash2TensorSlice fc;                       /* Q8_0/Q4_A/F16 [2304, 9216] */
    StrataDFlash2TensorSlice hidden_norm;              /* F32 [2304] */
    StrataDFlash2TensorSlice final_norm;               /* F32 [2304] (`norm.weight`) */

    /* Candidate Path Selector */
    StrataDFlash2TensorSlice selector_hidden_proj;     /* F16/Q8_0 [256, 2304] */
    StrataDFlash2TensorSlice selector_pred_codebook;   /* F16/Q8_0 [200058, 256] (sparse gather only) */
    StrataDFlash2TensorSlice selector_succ_codebook;   /* F16/Q8_0 [200058, 256] (sparse gather only) */

    /* 5 Decoder Layers */
    StrataDFlash2LayerDesc layers[STRATA_DFLASH2_MAX_LAYERS];

    /* Extended target_layer_ids for num_taps > 4 (zero-filled in v1 Inkling-2 sidecars; 100% ABI-compat!) */
    sdf2_u32 extra_target_layer_ids[STRATA_DFLASH2_MAX_TAPS - STRATA_DFLASH2_NUM_TAPS];
} StrataDFlash2Header;

/* ============================================================================
 * 3. Host C / C++ Public API (Excluded during Metal MSL Compilation)
 * ============================================================================ */

#ifndef __METAL_VERSION__

#ifdef __cplusplus
static_assert(sizeof(StrataDFlash2TensorSlice) == 32,
              "StrataDFlash2TensorSlice ABI size must be 32 bytes");
static_assert(sizeof(StrataDFlash2Header) <= STRATA_DFLASH2_HEADER_PADDED_BYTES,
              "StrataDFlash2Header must fit within 16 KiB padded header");
extern "C" {
#endif

static inline sdf2_u32 strata_dflash2_target_layer_id(
    const StrataDFlash2Header* hdr,
    sdf2_u32                   tap_idx
) {
    if (!hdr || tap_idx >= STRATA_DFLASH2_MAX_TAPS) return 0U;
    return (tap_idx < STRATA_DFLASH2_NUM_TAPS)
        ? hdr->cfg.target_layer_ids[tap_idx]
        : hdr->extra_target_layer_ids[tap_idx - STRATA_DFLASH2_NUM_TAPS];
}

static inline sdf2_u64 strata_dflash2_align256(sdf2_u64 v) {
    return (v + (STRATA_DFLASH2_TENSOR_ALIGN - 1ULL)) & ~(STRATA_DFLASH2_TENSOR_ALIGN - 1ULL);
}

static inline void strata_dflash2_q8_layout(
    sdf2_u32  rows,
    sdf2_u32  cols,
    sdf2_u64* w_bytes_out,
    sdf2_u64* s_bytes_out
) {
    const sdf2_u64 wb = strata_dflash2_align256((sdf2_u64)rows * (sdf2_u64)cols);
    const sdf2_u64 sb = strata_dflash2_align256(
        (sdf2_u64)rows * (sdf2_u64)(cols / STRATA_DFLASH2_QUANT_GROUP_SIZE) * 2ULL);
    if (w_bytes_out) *w_bytes_out = wb;
    if (s_bytes_out) *s_bytes_out = sb;
}

static inline void strata_dflash2_q4a_layout(
    sdf2_u32  rows,
    sdf2_u32  cols,
    sdf2_u64* w_bytes_out,
    sdf2_u64* s_bytes_out,
    sdf2_u64* b_bytes_out
) {
    const sdf2_u64 wb = strata_dflash2_align256((sdf2_u64)rows * (sdf2_u64)(cols / 8U) * 4ULL);
    const sdf2_u64 sb = strata_dflash2_align256(
        (sdf2_u64)rows * (sdf2_u64)(cols / STRATA_DFLASH2_QUANT_GROUP_SIZE) * 2ULL);
    if (w_bytes_out) *w_bytes_out = wb;
    if (s_bytes_out) *s_bytes_out = sb;
    if (b_bytes_out) *b_bytes_out = sb;
}

static inline void strata_dflash2_slice_sub_offsets(
    const StrataDFlash2TensorSlice* sl,
    sdf2_u64*                       w_off_out,
    sdf2_u64*                       s_off_out,
    sdf2_u64*                       b_off_out
) {
    sdf2_u64 w_off = sl->offset;
    sdf2_u64 s_off = 0ULL;
    sdf2_u64 b_off = 0ULL;
    if (sl->dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
        sdf2_u64 wb = 0ULL, sb = 0ULL;
        strata_dflash2_q8_layout(sl->shape0, sl->shape1, &wb, &sb);
        s_off = w_off + wb;
    } else if (sl->dtype == STRATA_DFLASH2_DTYPE_Q4_A) {
        sdf2_u64 wb = 0ULL, sb = 0ULL, bb = 0ULL;
        strata_dflash2_q4a_layout(sl->shape0, sl->shape1, &wb, &sb, &bb);
        s_off = w_off + wb;
        b_off = s_off + sb;
    }
    if (w_off_out) *w_off_out = w_off;
    if (s_off_out) *s_off_out = s_off;
    if (b_off_out) *b_off_out = b_off;
}

/* ----------------------------------------------------------------------------
 * 3a. Sidecar Converter, Zero-Copy Loader & Quantization Diagnostics
 *     (`src/model/strata_dflash2_convert.cpp`)
 * ---------------------------------------------------------------------------- */

typedef struct StrataDFlash2ConvertConfig {
    const char* hf_dir;           /* Local HF dir with config.json + model.safetensors */
    const char* out_path;         /* Output path for `inkling2_dflash2.strata` */
    uint32_t    backbone_dtype;   /* 0 or Q8_0 (default, 22.5 dB end-to-end); also supports Q4_A or F16 */
    uint32_t    fc_dtype;         /* 0 or Q8_0 (default); also supports Q4_A or F16 */
    uint32_t    conv_proj_dtype;  /* 0 or Q8_0 (default); also supports Q4_A or F16 */
    uint32_t    codebook_dtype;   /* 0 or F16 (default, lossless); also supports Q8_0 */
    uint32_t    num_threads;      /* Worker threads (0 => default 8) */
} StrataDFlash2ConvertConfig;

#define STRATA_DFLASH2_MAX_REPORT_TENSORS 96U

typedef struct StrataDFlash2TensorMetric {
    char     name[64];
    uint32_t dtype;
    uint32_t shape0;
    uint32_t shape1;
    uint64_t dst_bytes;
    double   cosine;
    double   snr_db;
    double   rmse;
    double   max_abs_err;
} StrataDFlash2TensorMetric;

typedef struct StrataDFlash2QuantReport {
    uint32_t                  num_metrics;
    uint64_t                  total_file_bytes;
    uint64_t                  active_bytes_per_block;
    double                    min_cosine;
    double                    min_snr_db;
    double                    q4a_mean_cosine;
    double                    q4a_mean_snr_db;
    double                    q8_mean_cosine;
    double                    q8_mean_snr_db;
    double                    f16_min_cosine;
    StrataDFlash2TensorMetric metrics[STRATA_DFLASH2_MAX_REPORT_TENSORS];
} StrataDFlash2QuantReport;

typedef struct StrataDFlash2Sidecar {
    char                path[512];
    int                 fd;
    void*               base;
    size_t              size;
    StrataDFlash2Header hdr;
} StrataDFlash2Sidecar;

/* Convert HF `incoai/Inkling-2-Mini-DFlash2` to page-aligned zero-copy `.strata` sidecar.
 * Validates 81 BF16 tensors, 0 NaN/Inf, exact architecture, and fills optional `report_out`.
 * Returns 0 on success, negative error code on failure. */
int strata_dflash2_convert_hf(
    const StrataDFlash2ConvertConfig* cfg,
    StrataDFlash2QuantReport*         report_out
);

/* Zero-copy mmap loader for `inkling2_dflash2.strata`. Validates header, magic, offsets, alignment. */
int strata_dflash2_load_sidecar(
    const char*           path,
    StrataDFlash2Sidecar* out_sidecar
);

void strata_dflash2_free_sidecar(StrataDFlash2Sidecar* sidecar);

/* Resolve sidecar path from optional bundle dir or cache root fallbacks. Returns 1 if found. */
int strata_dflash2_resolve_path(
    const char* bundle_dir,
    char*       out_path,
    size_t      out_cap
);

/* Resolve Qwen4 causal DFlash2 sidecar path (`qwen4_dflash2.strata`) from bundle dir or cache root. Returns 1 if found. */
int strata_dflash2_resolve_qwen4_path(
    const char* bundle_dir,
    char*       out_path,
    size_t      out_cap
);

/* ----------------------------------------------------------------------------
 * 3b. CPU FP32 Reference Forward Oracle (`src/model/strata_dflash2_convert.cpp`)
 * ---------------------------------------------------------------------------- */

typedef struct StrataDFlash2CpuCtx StrataDFlash2CpuCtx;

typedef struct StrataDFlash2CpuBlockOut {
    float    h_final[STRATA_DFLASH2_BLOCK_SIZE * STRATA_DFLASH2_HIDDEN_SIZE]; /* [8, 2304] post-norm */
    float    selector_g[STRATA_DFLASH2_MAX_DRAFT_K * STRATA_DFLASH2_SELECTOR_RANK]; /* [7, 256] */
    uint32_t cand_ids[STRATA_DFLASH2_MAX_DRAFT_K][STRATA_DFLASH2_SELECTOR_TOP_K];
    float    raw_unary[STRATA_DFLASH2_MAX_DRAFT_K][STRATA_DFLASH2_SELECTOR_TOP_K];
    float    lattice_scores[STRATA_DFLASH2_MAX_DRAFT_K][STRATA_DFLASH2_SELECTOR_TOP_K][STRATA_DFLASH2_SELECTOR_TOP_K]; /* post-softcap */
    uint32_t draft_ids[STRATA_DFLASH2_MAX_DRAFT_K];
    float    q_rows[STRATA_DFLASH2_MAX_DRAFT_K][STRATA_DFLASH2_SELECTOR_TOP_K]; /* exact proposal probs */
    float    chances[STRATA_DFLASH2_MAX_DRAFT_K]; /* context-only pre-correction max softmax(T=1) under BV */
} StrataDFlash2CpuBlockOut;

/* Callback supplying top-16 UNCAPPED candidate `(ids, raw_unary)` for `num_rows` hidden vectors [num_rows, 2304]. */
typedef int (*StrataDFlash2Top16Callback)(
    void*          user_ctx,
    const float*   h_final_rows,   /* [num_rows, 2304] post-final-norm */
    uint32_t       num_rows,       /* 7 */
    uint32_t*      out_cand_ids,   /* [num_rows * 16] */
    float*         out_raw_unary   /* [num_rows * 16], UNCAPPED! */
);

StrataDFlash2CpuCtx* strata_dflash2_cpu_ctx_create(void);
StrataDFlash2CpuCtx* strata_dflash2_cpu_ctx_create_for_cfg(const StrataDFlash2Config* cfg);
void                 strata_dflash2_cpu_ctx_destroy(StrataDFlash2CpuCtx* ctx);
void                 strata_dflash2_cpu_ctx_reset(StrataDFlash2CpuCtx* ctx);

/* Ingest `n_ctx` committed target tap rows `[n_ctx, 9216]` FP32 at positions `pos0 .. pos0+n_ctx-1`
 * from a loaded `.strata` sidecar into `ctx`'s 5-layer SWA-2048 FP32 KV ring. */
int strata_dflash2_cpu_ingest_ctx(
    const StrataDFlash2Sidecar* sidecar,
    StrataDFlash2CpuCtx*        ctx,
    const float*                taps_f32,   /* [n_ctx, 9216] */
    uint32_t                    n_ctx,
    uint32_t                    pos0
);

/* Run full CPU FP32 DFlash2 single-block forward + selector walk on a loaded `.strata` sidecar.
 * `block_embeds_f32`: `[8, 2304]` post-`embed_norm` target embeddings (`row 0 = anchor`, `1..7 = mask`).
 * If `top16_cb == NULL`, backbone runs and writes `out->h_final` & `out->selector_g` only.
 * If `temperature <= 0.0f`, runs deterministic greedy selector walk; else runs BV-compatible sampled walk
 * using independent `draft_seed` and emits context-only `out->chances` + exact `out->q_rows`. */
int strata_dflash2_cpu_ref_block(
    const StrataDFlash2Sidecar* sidecar,
    const StrataDFlash2CpuCtx*  ctx,
    const float*                block_embeds_f32, /* [block_size, H] */
    uint32_t                    anchor_id,
    uint32_t                    anchor_pos,
    StrataDFlash2Top16Callback  top16_cb,
    void*                       top16_user_ctx,
    float                       temperature,
    uint64_t                    draft_seed,
    bool                        bv_mode,
    StrataDFlash2CpuBlockOut*   out
);

/* Variable-length block forward (`block_len` in 2..cfg.block_size; causal truncation test & oracle). */
int strata_dflash2_cpu_ref_block_len(
    const StrataDFlash2Sidecar* sidecar,
    const StrataDFlash2CpuCtx*  ctx,
    const float*                block_embeds_f32, /* [block_len, H] */
    uint32_t                    block_len,
    uint32_t                    anchor_id,
    uint32_t                    anchor_pos,
    StrataDFlash2Top16Callback  top16_cb,
    void*                       top16_user_ctx,
    float                       temperature,
    uint64_t                    draft_seed,
    bool                        bv_mode,
    StrataDFlash2CpuBlockOut*   out
);

/* Exact BF16-weight CPU FP32 reference helpers reading directly from HF `model.safetensors`
 * (used to cross-verify against the independent Python `sglang_inkling_dflash2.py` oracle
 *  and to measure quantized `.strata` sidecar fidelity end-to-end). */
int strata_dflash2_cpu_ingest_ctx_hf(
    const char*          hf_dir,
    StrataDFlash2CpuCtx* ctx,
    const float*         taps_f32,
    uint32_t             n_ctx,
    uint32_t             pos0
);

int strata_dflash2_cpu_ref_block_hf(
    const char*                 hf_dir,
    const StrataDFlash2CpuCtx*  ctx,
    const float*                block_embeds_f32,
    uint32_t                    anchor_id,
    uint32_t                    anchor_pos,
    StrataDFlash2Top16Callback  top16_cb,
    void*                       top16_user_ctx,
    float                       temperature,
    uint64_t                    draft_seed,
    bool                        bv_mode,
    StrataDFlash2CpuBlockOut*   out
);

/* ----------------------------------------------------------------------------
 * 3c. Exact Block Verification (`0033` + `0041`) & Leviathan / Greedy Verify
 *     (`src/model/strata_dflash2_bv_vcap.cpp`)
 * ---------------------------------------------------------------------------- */

typedef struct StrataDFlash2BvLaw {
    uint32_t count;                                    /* 0..64 */
    uint32_t ids[STRATA_DFLASH2_BV_MAX_LAW_K];         /* distinct token IDs */
    double   probs[STRATA_DFLASH2_BV_MAX_LAW_K];       /* nonnegative, sum to 1.0 */
} StrataDFlash2BvLaw;

typedef struct StrataDFlash2BvRule {
    float    temperature; /* <= 0 => greedy */
    uint32_t top_k;       /* 0 => full vocab; 1..64 => sparse BV */
    float    top_p;       /* <= 0 or >= 1 => disabled */
    float    min_p;       /* <= 0 => disabled */
} StrataDFlash2BvRule;

typedef struct StrataDFlash2BvResult {
    uint32_t tau;                                         /* drafts accepted by BV coin walk (0..g) */
    uint32_t num_accepted;                                /* total drafts accepted incl. continuation (0..g) */
    uint32_t num_emitted;                                 /* num_accepted + 1 (1..g+1) */
    uint32_t picks[STRATA_DFLASH2_BLOCK_SIZE];            /* per-row walk tokens [0..g] */
    uint32_t emitted[STRATA_DFLASH2_BLOCK_SIZE];          /* committed tokens [0..num_emitted-1] */
} StrataDFlash2BvResult;

/* Domain-separated SplitMix64 keyed RNG helpers (guaranteed independent across draft/coin/pick/fallback). */
uint64_t strata_dflash2_bv_mix64(uint64_t v);
double   strata_dflash2_bv_uniform(uint64_t seed, uint64_t a, uint64_t b);
float    strata_dflash2_bv_race_u32(uint64_t seed, uint32_t pos, uint32_t token_id);
uint64_t strata_dflash2_bv_draft_seed(uint64_t req_seed, uint64_t hold_nonce);
uint64_t strata_dflash2_bv_fallback_seed(uint64_t req_seed, uint64_t verify_nonce, uint32_t row_idx);

/* Eligibility checks matching 0033 (sparse top_k 1..64) and 0041 (17-outcome full-vocab top_k=0). */
bool strata_dflash2_bv_sparse_eligible(const StrataDFlash2BvRule* rule);
bool strata_dflash2_bv_full_eligible(const StrataDFlash2BvRule* rule);

/* Lookup probability P(token_id) in sparse law (0.0 if absent). */
double strata_dflash2_bv_law_at(const StrataDFlash2BvLaw* law, uint32_t token_id);

/* Build/normalize laws from raw logits or GPU-exported word buffers. */
int strata_dflash2_bv_softmax_f32(const uint32_t* ids, const float* scaled_logits, uint32_t n, StrataDFlash2BvLaw* out);
int strata_dflash2_bv_normalize_f32(const uint32_t* ids, const float* probs_f32, uint32_t n, StrataDFlash2BvLaw* out);

/* Decode GPU sparse law row (`2 + 2*64` u32 words: kept, max_bits, ids[64], scaled_logits[64]). */
int strata_dflash2_bv_decode_sparse_law(const uint32_t* words, StrataDFlash2BvLaw* out);

/* Build compressed 17-outcome law from 16 candidates + outside mass z_out + masked outside draw. */
int strata_dflash2_bv_compress_full_law(
    const uint32_t*     cand_ids,
    const double*       cand_scaled_logits, /* -inf/NaN skipped */
    uint32_t            num_cand,
    double              row_max,
    double              z_out,
    uint32_t            outside_token,      /* STRATA_DFLASH2_BV_TOKEN_NONE if none */
    StrataDFlash2BvLaw* out
);

/* Decode GPU 17-outcome full-vocab law row (`FULL_FLAG|16`, max_bits, ids[16], vals[16], z_out, outside_id). */
int strata_dflash2_bv_decode_full_law(const uint32_t* words, StrataDFlash2BvLaw* out);

/* CPU builders from dense vocab logits (for testing, reference verification, and CPU fallback). */
int strata_dflash2_bv_build_sparse_law_from_logits(
    const float*               logits,
    uint32_t                   vocab_size,
    const StrataDFlash2BvRule* rule,
    StrataDFlash2BvLaw*        out
);

int strata_dflash2_bv_build_full_law_from_logits(
    const float*        logits,
    uint32_t            vocab_size,
    float               temperature,
    const uint32_t*     cand_ids,      /* NULL / num_cand=0 for bonus row */
    uint32_t            num_cand,
    uint64_t            fallback_seed, /* strata_dflash2_bv_fallback_seed(...) */
    StrataDFlash2BvLaw* out
);

/* Sun et al. (ICLR 2025, Algorithm 2) Exact Block Verification (`0.00000 KL`) using production keyed RNG. */
int strata_dflash2_bv_verify(
    const StrataDFlash2BvLaw* target_laws,  /* [num_drafts + 1] */
    const StrataDFlash2BvLaw* draft_laws,   /* [num_drafts] */
    const uint32_t*           drafts,       /* [num_drafts] */
    uint32_t                  num_drafts,   /* 0..7 */
    uint64_t                  req_seed,
    uint64_t                  verify_nonce,
    StrataDFlash2BvResult*    out
);

/* Custom-decision-oracle Exact Block Verification (for exact enumeration law proofs to < 1e-12). */
typedef struct StrataDFlash2BvOracle {
    void* ctx;
    bool     (*coin)(void* ctx, uint32_t idx, double prob_h);
    uint32_t (*pick)(void* ctx, uint32_t slot, const double* weights, uint32_t count);
} StrataDFlash2BvOracle;

int strata_dflash2_bv_verify_with_oracle(
    const StrataDFlash2BvLaw*    target_laws,
    const StrataDFlash2BvLaw*    draft_laws,
    const uint32_t*              drafts,
    uint32_t                     num_drafts,
    const StrataDFlash2BvOracle* oracle,
    StrataDFlash2BvResult*       out
);

/* Deterministic greedy verification (`T = 0`), 100% bit-exact to `K = 0`. */
int strata_dflash2_verify_greedy(
    const uint32_t*        drafts,
    uint32_t               num_drafts,
    const uint32_t*        target_argmax, /* [num_drafts + 1] */
    StrataDFlash2BvResult* out
);

/* Standard Leviathan et al. token-by-token speculative verification (for comparison & ablation). */
int strata_dflash2_verify_leviathan(
    const StrataDFlash2BvLaw* target_laws,
    const StrataDFlash2BvLaw* draft_laws,
    const uint32_t*           drafts,
    uint32_t                  num_drafts,
    uint64_t                  req_seed,
    uint64_t                  verify_nonce,
    StrataDFlash2BvResult*    out
);

/* Analytical diagnostic stats: E[accepted] for BV vs token-by-token Leviathan, and per-row coupling match. */
void strata_dflash2_bv_expected(
    const StrataDFlash2BvLaw* target_laws,
    const StrataDFlash2BvLaw* draft_laws,
    const uint32_t*           drafts,
    uint32_t                  num_drafts,
    double*                   e_block_out,
    double*                   e_chain_out
);

void strata_dflash2_bv_row_match(
    const StrataDFlash2BvLaw* target_law,
    const StrataDFlash2BvLaw* draft_law,
    double*                   keyed_match_out,
    double*                   best_coupling_out
);

/* ----------------------------------------------------------------------------
 * 3d. M5-Max-Calibrated VCAP Dynamic Verify-Width Planner (`0031` + `0046`)
 *     (`src/model/strata_dflash2_bv_vcap.cpp`)
 * ---------------------------------------------------------------------------- */

typedef struct StrataDFlash2LandingTable {
    /* 16 log-chance bins in [-4.0, 0.0], tracked separately for greedy (0) and sampled (1). */
    double hits[2][STRATA_DFLASH2_VCAP_LANDING_BINS];
    double total[2][STRATA_DFLASH2_VCAP_LANDING_BINS];
    double max_weight; /* Exponential decay cap per bin (default 200.0) for fast regime adaptation */
} StrataDFlash2LandingTable;

typedef struct StrataDFlash2VcapPlanner {
    /* Verify latency table `verify_ms[M]` for M = 1..64 total target rows (ms).
     * Initialized to measured Apple M5 Max `-fast` MoE curve (`M=1: 8.5ms, M=4: 16.4ms, M=8: 23.6ms, ...`). */
    double verify_ms[STRATA_DFLASH2_VCAP_MAX_ROWS + 1];
    /* DFlash2 fixed-block hold latency `hold_ms[B]` for B = 1..16 drafting streams (ms). */
    double hold_ms[STRATA_DFLASH2_VCAP_MAX_STREAMS + 1];
    double ema_alpha;           /* Runtime EMA update rate (default 0.15) */
    uint32_t max_total_rows;    /* Batch verify cap (default 64) */
    bool     fresh_holds;       /* Mia 0031: always hold full blocks when speculating (default true) */
    bool     use_calibration;   /* Map raw selector confidence via Landing table (default true) */
    StrataDFlash2LandingTable landing;
    /* ---- Quant-profile extensions (all-zero == legacy behaviour, byte-identical planning) ---- */
    uint32_t profile;           /* STRATA_DFLASH2_VCAP_PROFILE_* (0 = legacy -fast NVFP4) */
    /* Causal DFlash2 hold cost per block length relative to `hold_ms[B]` (block 1..8).
     * All-zero => legacy 1-pass/2-pass NAX shape {0.68..0.74, 0.94..1.00}. */
    double   hold_blk_scale[STRATA_DFLASH2_BLOCK_SIZE + 1];
    /* Causal-block headroom: if drafting the full block costs <= `blk_headroom_frac * verify_ms[1]`
     * more hold time than the planned `verify_next + 2` block, hold the full block so the post-hold
     * planner can widen on live context-only chances (proposal-only; 0 = legacy). */
    double   blk_headroom_frac;
    /* Long-run renewal-reward depth objective (Dinkelbach): when > 0, solo (B=1) final plans maximise
     * `E[tokens_d] - lambda * T_d` with `lambda` = shrunk EMA rate of past final decisions, instead
     * of the per-round ratio `E_d / T_d`. 0 = legacy per-round ratio. */
    double   lr_alpha;
    /* Fixed per-step non-GPU overhead (host spin-fence / async ingest / dispatch, ms) included in
     * renewal-reward T_d for calibrated profiles. 0 = legacy GPU-only cost. */
    double   step_overhead_ms;
} StrataDFlash2VcapPlanner;

typedef struct StrataDFlash2VcapAnchor {
    uint32_t m;   /* total verify rows */
    double   ms;  /* measured verify GPU ms (excludes draft hold) */
} StrataDFlash2VcapAnchor;

typedef struct StrataDFlash2VcapStreamInput {
    bool     eligible_to_draft; /* false if forced/paused/grammar/copy/done */
    bool     sampled;           /* true if T > 0 (uses sampled landing table) */
    uint32_t max_draft_k;       /* 0..7 held drafts available for this stream */
    /* Context-only confidence scores in (0, 1] for draft slots 0..max_draft_k-1.
     * CRITICAL BV INVARIANT: Under Exact Block Verification, `raw_chances[i]` MUST be
     * computed solely from the pre-correction unary logits (never conditioned on drawn drafts)! */
    float    raw_chances[STRATA_DFLASH2_MAX_DRAFT_K];
    bool     chances_precalibrated; /* true => treat raw_chances[i] directly as marginal P(accept_i) */
} StrataDFlash2VcapStreamInput;

typedef struct StrataDFlash2VcapPlanResult {
    uint32_t verify_drafts[STRATA_DFLASH2_VCAP_MAX_STREAMS]; /* chosen k_s in 0..max_draft_k */
    uint32_t total_rows;                                     /* B + sum_s verify_drafts[s] */
    uint32_t total_drafts;                                   /* sum_s verify_drafts[s] */
    double   expected_tokens;                                /* B + sum expected accepted drafts */
    double   estimated_ms;                                   /* verify_ms[total_rows] + hold_ms_eff */
    double   predicted_tps;                                  /* 1000.0 * expected_tokens / estimated_ms */
    double   baseline_k0_tps;                                /* 1000.0 * B / verify_ms[B] */
    double   predicted_gain_vs_k0;                           /* predicted_tps / baseline_k0_tps */
} StrataDFlash2VcapPlanResult;

/* Initialize planner with Apple M5 Max measured verify/hold tables & calibrated Landing priors. */
void strata_dflash2_vcap_init_m5_max(StrataDFlash2VcapPlanner* planner);

/* Quant-profile-aware init: legacy init + `strata_dflash2_vcap_apply_profile(profile, is_dflash2, 0)`.
 * `STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4` is byte-identical to `strata_dflash2_vcap_init_m5_max`. */
void strata_dflash2_vcap_init_m5_max_profile(StrataDFlash2VcapPlanner* planner, uint32_t profile, bool is_dflash2_drafter);

/* Convenience: Qwen4-35B-A3B Q8_0 + causal DFlash2 calibrated planner. */
void strata_dflash2_vcap_init_m5_max_q8(StrataDFlash2VcapPlanner* planner);

/* Overlay a profile's verify curve (+ causal DFlash2 B=1 hold & block shape when `is_dflash2_drafter`)
 * on an already-initialised planner; Landing / max_total_rows / MTP hold are left untouched.
 * `active_bytes_per_tok > 0` rescales the Q8 anchors by `bytes / 3.472e9` (clamped 0.75..1.25).
 * FAST_NVFP4 is a no-op. Returns 0 on success, -1 on bad args / unknown profile. */
int strata_dflash2_vcap_apply_profile(StrataDFlash2VcapPlanner* planner, uint32_t profile,
                                      bool is_dflash2_drafter, uint64_t active_bytes_per_tok);

/* Single source of truth for a profile's verify anchors (`M=1..7` re-anchor here!). Returns count. */
uint32_t strata_dflash2_vcap_profile_anchors(uint32_t profile, const StrataDFlash2VcapAnchor** anchors_out);

/* Profile auto-selection: Q8_0 MoE experts => QWEN4_Q8 unless kill-switch `env_q8_curve` is "0"/"off"/"false"
 * (pass `getenv("STRATA_VCAP_Q8_CURVE")`). Non-Q8 => FAST_NVFP4 always. */
uint32_t strata_dflash2_vcap_resolve_profile(bool moe_is_q8, const char* env_q8_curve);

/* Runtime re-anchor (e.g. `STRATA_VCAP_ANCHORS="9.6,12.2,13.8,15.3,17.2,18.5,19.9"` for M=1..n, or
 * explicit "m:ms" pairs "1:9.6,4:15.3"). Overrides the listed rows, linearly re-interpolates rows between
 * the first and last given anchors, scales rows above by the last anchor's ratio, then enforces
 * monotonicity. Returns number of anchors applied (0 = nothing / parse error, planner untouched). */
uint32_t strata_dflash2_vcap_apply_anchor_override(StrataDFlash2VcapPlanner* planner, const char* spec);

/* Landing table query & online update after each verified round. */
double strata_dflash2_vcap_landing_chance(
    const StrataDFlash2LandingTable* tbl,
    bool                             sampled,
    double                           raw_chance
);

void strata_dflash2_vcap_landing_observe(
    StrataDFlash2LandingTable* tbl,
    bool                       sampled,
    double                     raw_chance,
    bool                       accepted
);

/* Record all draft outcomes from a verified stream (`num_verified` drafts verified, `num_accepted` kept). */
void strata_dflash2_vcap_observe_round(
    StrataDFlash2VcapPlanner* planner,
    bool                      sampled,
    const float*              raw_chances,
    uint32_t                  num_verified,
    uint32_t                  num_accepted
);

/* Online EMA latency calibration hooks (maintains monotonic verify/hold curves at runtime). */
void strata_dflash2_vcap_observe_verify_ms(
    StrataDFlash2VcapPlanner* planner,
    uint32_t                  total_rows,
    double                    observed_ms
);

void strata_dflash2_vcap_observe_hold_ms(
    StrataDFlash2VcapPlanner* planner,
    uint32_t                  num_streams,
    double                    observed_ms
);

/* Globally optimal concave verify-width allocation across `num_streams` (`1..16`).
 * If `hold_already_paid == false`, `D = 0` (`K = 0` plain round) pays `0` hold cost,
 * guaranteeing `predicted_tps >= baseline_k0_tps` (zero regression on hard prose!).
 * If `hold_already_paid == true`, hold cost is included for all `D >= 0` (sunk-cost renewal-reward). */
int strata_dflash2_vcap_plan_round(
    const StrataDFlash2VcapPlanner*     planner,
    const StrataDFlash2VcapStreamInput* streams,
    uint32_t                            num_streams,
    bool                                hold_already_paid,
    StrataDFlash2VcapPlanResult*        out
);

/* ----------------------------------------------------------------------------
 * 3e. Shared-Cost Context-Bucketed VCAP Depth Controller (`omlx#6059` + Pure Metal GPU)
 *     Persistent 4-range context cost bank, sequential/causal-block draft pricing,
 *     shared + per-request `after_full` acceptance estimator, and stale-plausible re-probe.
 * ---------------------------------------------------------------------------- */

typedef struct StrataDFlash2AcceptStats {
    /* Engine-wide rolling 512-label ring per (after_full in {0,1}, pos in 0..6) */
    uint8_t  ring[2][STRATA_DFLASH2_MAX_DRAFT_K][STRATA_DFLASH2_ACCEPT_RING_LEN];
    uint16_t head[2][STRATA_DFLASH2_MAX_DRAFT_K];
    uint16_t count[2][STRATA_DFLASH2_MAX_DRAFT_K];
    uint16_t accepted[2][STRATA_DFLASH2_MAX_DRAFT_K];
    double   prior[2][STRATA_DFLASH2_MAX_DRAFT_K];
    double   prior_weight; /* Default 8.0 */
} StrataDFlash2AcceptStats;

typedef struct StrataDFlash2SlotAccept {
    /* Per-request decaying counts blended with engine-wide shared prior (`memory=0.97, prior=8.0`). */
    bool     after_full;
    double   req_acc[2][STRATA_DFLASH2_MAX_DRAFT_K];
    double   req_seen[2][STRATA_DFLASH2_MAX_DRAFT_K];
    uint32_t cycles;
    uint32_t last_probe_cycle;
} StrataDFlash2SlotAccept;

typedef struct StrataDFlash2VcapCtxBank {
    /* 4 persistent context-range verify tables: <4K, 4K-16K, 16K-64K, >=64K. */
    StrataDFlash2VcapPlanner tables[STRATA_DFLASH2_VCAP_CTX_BUCKETS];
    uint8_t                  initialized[STRATA_DFLASH2_VCAP_CTX_BUCKETS];
    uint8_t                  seen[STRATA_DFLASH2_VCAP_CTX_BUCKETS][STRATA_DFLASH2_VCAP_MAX_ROWS + 1];
    uint32_t                 samples[STRATA_DFLASH2_VCAP_CTX_BUCKETS][STRATA_DFLASH2_VCAP_MAX_ROWS + 1];
    double                   measured_at_ms[STRATA_DFLASH2_VCAP_CTX_BUCKETS][STRATA_DFLASH2_VCAP_MAX_ROWS + 1];
    double                   rollback_ms[STRATA_DFLASH2_VCAP_CTX_BUCKETS];
    /* Sequential MTP per-step draft latency `draft_step_ms[B]` (ms per drafted token). */
    double                   draft_step_ms[STRATA_DFLASH2_VCAP_MAX_STREAMS + 1];
    /* Causal truncated DFlash2 block draft latency `hold_blk_ms[B][block]` (`block` in 2..8). */
    double                   hold_blk_ms[STRATA_DFLASH2_VCAP_MAX_STREAMS + 1][STRATA_DFLASH2_BLOCK_SIZE + 1];
    double                   clock_ms;
    uint32_t                 draft_cost_mode; /* STRATA_DFLASH2_DRAFT_COST_* */
    StrataDFlash2AcceptStats accept;
    /* Long-run achieved-rate estimate for the Dinkelbach objective (`planner->lr_alpha > 0` only). */
    double                   lr_tok_ema;
    double                   lr_ms_ema;
    uint32_t                 lr_rounds;
    /* Anchored prior verify curve & per-row empirical EMA for non-compounding Bayesian online
     * verify calibration on calibrated profiles (`planner->profile != 0`); legacy untouched. */
    double                   base_verify_ms[STRATA_DFLASH2_VCAP_MAX_ROWS + 1];
    double                   obs_verify_ema[STRATA_DFLASH2_VCAP_CTX_BUCKETS][STRATA_DFLASH2_VCAP_MAX_ROWS + 1];
} StrataDFlash2VcapCtxBank;

/* Logarithmic context range bucket: <4K -> 0, <16K -> 1, <64K -> 2, >=64K -> 3. */
uint32_t strata_dflash2_vcap_ctx_bucket(uint32_t seq_pos);

/* Initialize shared-cost context bank from a calibrated base planner (seeding bucket 0 + draft curves). */
void strata_dflash2_vcap_bank_init(
    StrataDFlash2VcapCtxBank*       bank,
    const StrataDFlash2VcapPlanner* base_planner,
    uint32_t                        draft_cost_mode,
    bool                            is_dflash2_drafter
);

/* Return (and lazily seed from nearest initialized bucket) the persistent planner for `seq_pos`. */
StrataDFlash2VcapPlanner* strata_dflash2_vcap_bank_table(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  seq_pos,
    uint32_t*                 bucket_out
);

/* Hardware-GPU timing observers with outlier rejection, unseen-row ratio scaling, and staleness stamps. */
void strata_dflash2_vcap_bank_observe_verify(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  seq_pos,
    uint32_t                  total_rows,
    double                    observed_ms
);

void strata_dflash2_vcap_bank_observe_draft_seq(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  num_streams,
    uint32_t                  num_steps,
    double                    observed_ms
);

void strata_dflash2_vcap_bank_observe_hold_blk(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  num_streams,
    uint32_t                  block_len,
    double                    observed_ms
);

void strata_dflash2_vcap_bank_observe_rollback(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  seq_pos,
    double                    observed_ms
);

/* Shared + per-request `after_full` acceptance rate queries and updates (incl. free k+1 label). */
void   strata_dflash2_slot_accept_reset(StrataDFlash2SlotAccept* slot);
double strata_dflash2_accept_shared_rate(const StrataDFlash2AcceptStats* stats, bool after_full, uint32_t pos);
double strata_dflash2_accept_chance(const StrataDFlash2AcceptStats* stats, const StrataDFlash2SlotAccept* slot, uint32_t pos);
void   strata_dflash2_accept_observe_round(
    StrataDFlash2AcceptStats* stats,
    StrataDFlash2SlotAccept*  slot,
    uint32_t                  num_verified,
    uint32_t                  num_accepted,
    bool                      has_extra_label,
    bool                      extra_matched,
    bool                      is_greedy
);

/* Extended concave multi-stream planner supporting sequential-MTP, causal-block, and rollback costs. */
int strata_dflash2_vcap_plan_round_ex(
    StrataDFlash2VcapCtxBank*           bank,
    uint32_t                            seq_pos,
    const StrataDFlash2VcapStreamInput* streams,
    uint32_t                            num_streams,
    bool                                hold_already_paid,
    uint32_t                            paid_block_len,
    StrataDFlash2VcapPlanResult*        out
);

/* Pick causal truncated DFlash2 block length `min(max_block, max(1, verify_next) + 2)` before hold. */
uint32_t strata_dflash2_vcap_choose_causal_block(
    StrataDFlash2VcapCtxBank*       bank,
    uint32_t                        seq_pos,
    const StrataDFlash2SlotAccept*  slot,
    uint32_t                        max_draft_k,
    uint32_t                        max_block_size
);

/* Optimistic-floor stale-depth re-probe for solo decode (`0..max_k`, or `chosen_k` if no probe needed). */
uint32_t strata_dflash2_vcap_maybe_probe(
    StrataDFlash2VcapCtxBank*       bank,
    uint32_t                        seq_pos,
    StrataDFlash2SlotAccept*        slot,
    const float*                    chances,
    bool                            chances_precalibrated,
    bool                            sampled,
    uint32_t                        max_draft_k,
    uint32_t                        chosen_k,
    bool                            hold_already_paid
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* !__METAL_VERSION__ */

#endif /* STRATA_DFLASH2_H */
