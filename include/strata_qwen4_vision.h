#ifndef STRATA_QWEN4_VISION_H
#define STRATA_QWEN4_VISION_H

/*
 * STRATA-M5 v2.0 — Native Apple M5 Max Metal 4.1 Vision Encoder Sidecar ABI
 * for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`)
 *
 * Official Verified Architecture (`model.visual.*`, 333 BF16 tensors, 446.57M params,
 * cross-verified verbatim against `transformers==5.27.0.dev0` `modeling_qwen4_moe.py`,
 * `vision_utils.py`, `image_processing_qwen2_vl.py`, and BF16 oracle):
 *   - Image Preprocessing (`Qwen2VLImageProcessor` / `TorchvisionBackend`):
 *       * Decode PNG/JPEG/WebP/GIF/TIFF/BMP/HEIC via native macOS `ImageIO`/`CoreGraphics`
 *         with EXIF orientation applied.
 *       * RGBA / transparency composited onto SOLID WHITE `(255, 255, 255)`
 *         (`out = a * rgb + (1 - a) * 255`, NEVER drop alpha!).
 *       * `smart_resize(H, W, factor=32, min_pixels=65536, max_pixels=16777216)` using
 *         IEEE-754 banker's rounding (`llrint` half-to-even).
 *       * Separable antialiased `BICUBIC` resize (`Catmull-Rom a = -0.5`, matching `tvF.resize`),
 *         clamped/rounded to `uint8 [0..255]`.
 *       * Rescale & normalize: `x = (u - 127.5f) / 127.5f` (`[-1.0, +1.0]`).
 *       * Flatten `[C=3, T=2, py=16, px=16]` (`1536` values, static image duplicated across `T=2`)
 *         in `2x2` spatial merge-block order `(block_row, block_col, in_row[0..1], in_col[0..1])`.
 *   - Patch Embedding & Learned 48x48 Positional Embedding:
 *       * `patch_embed`: `Linear(1536 -> 1152) + bias` (algebraically identical to `Conv3d(3, 1152, (2,16,16))`).
 *       * `pos_embed` (`[2304, 1152]` = `48x48`): separable bilinear interpolation with
 *         `align_corners=True`, border clamp, emitted in `2x2` merge-block order, accumulated in FP32.
 *       * NO CLS token, NO `ln_pre`, NO LayerScale.
 *   - 27 ViT Transformer Blocks (`depth=27, hidden_size=1152, num_heads=16, head_dim=72, mlp=4304`):
 *       * CRITICAL FP32 RESIDUAL INVARIANT: ViT residual stream `x [S, 1152]` AND all
 *         `LayerNorm(1152, eps=1e-6)` reductions run in FP32 (`blocks.26` reaches `+9536.0`!).
 *         Post-LN `O(1)` activations cast to FP16 for NAX GEMMs.
 *       * `qkv`: `Linear(1152 -> 3456) + bias`, reshaped `[S, 3, 16, 72]` (Q, K, V contiguous per token).
 *       * 2D Axial Vision RoPE (`head_dim=72, spatial_dim=36, theta=10000.0`, 0-indexed `[H, W]`):
 *         NeoX half-split `[0..35]` vs `[36..71]`, `H` on `0..17`, `W` on `18..35`, FP32.
 *       * Full bidirectional SDPA (`scale = 1 / sqrt(72)`), `proj` (`1152 -> 1152 + bias`) + residual.
 *       * MLP: `norm2` -> `linear_fc1` (`1152 -> 4304 + bias`) -> **`gelu_pytorch_tanh`**
 *         -> `linear_fc2` (`4304 -> 1152 + bias`) + residual.
 *   - `PatchMerger` (`use_postshuffle_norm = False`):
 *       * Pre-concat `merger.norm`: `LayerNorm(1152, eps=1e-6)` per unmerged patch -> zero-copy
 *         reshape `[S, 1152]` -> `[N_vis, 4608]` (`N_vis = S / 4`).
 *       * `linear_fc1` (`4608 -> 4608 + bias`) -> **exact erf `nn.GELU()`**
 *         -> `linear_fc2` (`4608 -> 2048 + bias`) -> `[N_vis, 2048]` FP32.
 *   - Standalone Sidecar Format (`qwen4_vision.strata`, ~858 MiB, 16 KiB page-aligned zero-copy UMA):
 *       * Linear weight matrices: lossless IEEE FP16 (`max |w| <= 1.1875`).
 *       * Norms, biases, `pos_embed`: lossless IEEE FP32 (`max |w| <= 26.75`).
 *
 * Shared between C/C++/ObjC++ host code and Metal 4.1 MSL kernels via `// @@STRATA_QWEN4_VISION_HEADER@@`.
 */

#ifndef __METAL_VERSION__
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
typedef uint8_t  sq4v_u8;
typedef uint16_t sq4v_u16;
typedef uint32_t sq4v_u32;
typedef uint64_t sq4v_u64;
#else
typedef uchar    sq4v_u8;
typedef ushort   sq4v_u16;
typedef uint     sq4v_u32;
typedef ulong    sq4v_u64;
#endif

/* ============================================================================
 * 1. Format Constants & Official Qwen4-35B-A3B Vision Architecture Constants
 * ============================================================================ */

#define STRATA_QWEN4_VISION_MAGIC_U64               0x30563451354D5453ULL /* "STM5Q4V0" */
#define STRATA_QWEN4_VISION_FORMAT_VERSION          1U
#define STRATA_QWEN4_VISION_PAGE_BYTES              16384ULL              /* 16 KiB Apple Silicon VM page */
#define STRATA_QWEN4_VISION_HEADER_PADDED_BYTES     16384U                /* 16 KiB padded header */
#define STRATA_QWEN4_VISION_TENSOR_ALIGN            256ULL                /* 256 B Metal buffer align */
#define STRATA_QWEN4_VISION_MAX_DEPTH               32U                   /* 27 blocks in Qwen4-35B-A3B */

#define STRATA_QWEN4_VISION_DTYPE_NONE              0U
#define STRATA_QWEN4_VISION_DTYPE_F32               1U                    /* IEEE-754 float32 */
#define STRATA_QWEN4_VISION_DTYPE_F16               2U                    /* IEEE-754 float16 */

#define STRATA_QWEN4_VISION_DEPTH                   27U
#define STRATA_QWEN4_VISION_HIDDEN_SIZE             1152U
#define STRATA_QWEN4_VISION_NUM_HEADS               16U
#define STRATA_QWEN4_VISION_HEAD_DIM                72U
#define STRATA_QWEN4_VISION_INTERMEDIATE_SIZE       4304U                 /* 269 * 16 */
#define STRATA_QWEN4_VISION_PATCH_SIZE              16U
#define STRATA_QWEN4_VISION_TEMPORAL_PATCH_SIZE     2U
#define STRATA_QWEN4_VISION_MERGE_SIZE              2U
#define STRATA_QWEN4_VISION_IN_CHANNELS             3U
#define STRATA_QWEN4_VISION_PATCH_DIM               1536U                 /* 3 * 2 * 16 * 16 */
#define STRATA_QWEN4_VISION_NUM_POS_EMBEDDINGS      2304U                 /* 48 * 48 */
#define STRATA_QWEN4_VISION_POS_EMBED_GRID          48U
#define STRATA_QWEN4_VISION_MERGED_HIDDEN           4608U                 /* 2 * 2 * 1152 */
#define STRATA_QWEN4_VISION_OUT_HIDDEN_SIZE         2048U
#define STRATA_QWEN4_VISION_LN_EPS                  1.0e-6f
#define STRATA_QWEN4_VISION_ROPE_THETA              10000.0f
#define STRATA_QWEN4_VISION_SHORTEST_EDGE           65536U                /* 64 * 32 * 32 */
#define STRATA_QWEN4_VISION_LONGEST_EDGE            16777216U             /* 16384 * 32 * 32 */
#define STRATA_QWEN4_VISION_RESIZE_FACTOR           32U                   /* patch_size * merge_size */

/* Official Qwen4 Vision Special Token IDs (config.json / tokenizer_config.json) */
#define STRATA_QWEN4_TOKEN_VISION_START             248053U               /* <|vision_start|> (mm_type=0) */
#define STRATA_QWEN4_TOKEN_VISION_END               248054U               /* <|vision_end|>   (mm_type=0) */
#define STRATA_QWEN4_TOKEN_IMAGE_PAD                248056U               /* <|image_pad|>    (mm_type=1) */
#define STRATA_QWEN4_TOKEN_VIDEO_PAD                248057U               /* <|video_pad|>    (mm_type=2) */

/* GEMM fused activation selector for Sq4vGemmParams.act_mode */
#define STRATA_QWEN4_VISION_ACT_NONE                0U
#define STRATA_QWEN4_VISION_ACT_GELU_TANH           1U                    /* gelu_pytorch_tanh (27 ViT blocks) */
#define STRATA_QWEN4_VISION_ACT_GELU_ERF            2U                    /* exact nn.GELU()   (PatchMerger) */

#define STRATA_QWEN4_VISION_FILENAME                "qwen4_vision.strata"
#ifndef __METAL_VERSION__
#include "strata_paths.h"
#define STRATA_QWEN4_VISION_DEFAULT_FAST_PATH       strata_apex_bundle_path("qwen4-35b-a3b-fast/qwen4_vision.strata")
#endif

/* ============================================================================
 * 2. On-Disk Sidecar Binary Format Descriptors (POD, 8-Byte Aligned)
 * ============================================================================ */

typedef struct StrataQwen4VisionTensorSlice {
    sq4v_u64 offset;
    sq4v_u64 bytes;
    sq4v_u32 elem_count;
    sq4v_u32 dtype;   /* STRATA_QWEN4_VISION_DTYPE_F32 or F16 */
    sq4v_u32 shape0;  /* Rows (outer dim) */
    sq4v_u32 shape1;  /* Cols (inner dim, 1 for 1D) */
} StrataQwen4VisionTensorSlice;

typedef struct StrataQwen4VisionConfig {
    sq4v_u32 depth;                   /* 27 */
    sq4v_u32 hidden_size;             /* 1152 */
    sq4v_u32 num_heads;               /* 16 */
    sq4v_u32 head_dim;                /* 72 */
    sq4v_u32 intermediate_size;       /* 4304 */
    sq4v_u32 patch_size;              /* 16 */
    sq4v_u32 temporal_patch_size;     /* 2 */
    sq4v_u32 merge_size;              /* 2 */
    sq4v_u32 in_channels;             /* 3 */
    sq4v_u32 num_position_embeddings; /* 2304 (48 * 48) */
    sq4v_u32 pos_embed_grid_size;     /* 48 */
    sq4v_u32 out_hidden_size;         /* 2048 */
    float    ln_eps;                  /* 1e-6f */
    float    rope_theta;              /* 10000.0f */
    sq4v_u32 shortest_edge;           /* 65536 */
    sq4v_u32 longest_edge;            /* 16777216 */
} StrataQwen4VisionConfig;

typedef struct StrataQwen4VisionLayerDesc {
    StrataQwen4VisionTensorSlice norm1_w; /* F32 [1152] */
    StrataQwen4VisionTensorSlice norm1_b; /* F32 [1152] */
    StrataQwen4VisionTensorSlice qkv_w;   /* F16 [3456, 1152] ([S, 3, 16, 72] layout) */
    StrataQwen4VisionTensorSlice qkv_b;   /* F32 [3456] */
    StrataQwen4VisionTensorSlice proj_w;  /* F16 [1152, 1152] */
    StrataQwen4VisionTensorSlice proj_b;  /* F32 [1152] */
    StrataQwen4VisionTensorSlice norm2_w; /* F32 [1152] */
    StrataQwen4VisionTensorSlice norm2_b; /* F32 [1152] */
    StrataQwen4VisionTensorSlice fc1_w;   /* F16 [4304, 1152] */
    StrataQwen4VisionTensorSlice fc1_b;   /* F32 [4304] */
    StrataQwen4VisionTensorSlice fc2_w;   /* F16 [1152, 4304] */
    StrataQwen4VisionTensorSlice fc2_b;   /* F32 [1152] */
} StrataQwen4VisionLayerDesc;

typedef struct StrataQwen4VisionHeader {
    sq4v_u64 magic;
    sq4v_u32 format_version;
    sq4v_u32 header_bytes;
    sq4v_u64 total_file_bytes;
    sq4v_u32 num_tensors;
    sq4v_u32 reserved0;

    StrataQwen4VisionConfig cfg;

    /* Patch Embedding & Learned 48x48 Pos Embed */
    StrataQwen4VisionTensorSlice patch_embed_w; /* F16 [1152, 1536] */
    StrataQwen4VisionTensorSlice patch_embed_b; /* F32 [1152] */
    StrataQwen4VisionTensorSlice pos_embed_w;   /* F32 [2304, 1152] */

    /* PatchMerger (pre-concat norm + 4608 -> 4608 -> 2048) */
    StrataQwen4VisionTensorSlice merger_norm_w; /* F32 [1152] */
    StrataQwen4VisionTensorSlice merger_norm_b; /* F32 [1152] */
    StrataQwen4VisionTensorSlice merger_fc1_w;  /* F16 [4608, 4608] */
    StrataQwen4VisionTensorSlice merger_fc1_b;  /* F32 [4608] */
    StrataQwen4VisionTensorSlice merger_fc2_w;  /* F16 [2048, 4608] */
    StrataQwen4VisionTensorSlice merger_fc2_b;  /* F32 [2048] */

    /* 27 ViT Encoder Blocks */
    StrataQwen4VisionLayerDesc   layers[STRATA_QWEN4_VISION_MAX_DEPTH];
} StrataQwen4VisionHeader;

/* ============================================================================
 * 3. Shared Metal 4.1 Vision Kernel Parameter Structs
 * ============================================================================ */

typedef struct Sq4vGemmParams {
    sq4v_u32 M_valid;    /* Logical token rows */
    sq4v_u32 M_padded;   /* Padded token rows (multiple of 32 or 64) */
    sq4v_u32 N;          /* Output features (supports non-64-aligned N = 4304) */
    sq4v_u32 K;          /* Input features  (supports non-64-aligned K = 4304) */
    sq4v_u32 has_bias;   /* 1 if bias_f32 is enabled */
    sq4v_u32 act_mode;   /* STRATA_QWEN4_VISION_ACT_{NONE, GELU_TANH, GELU_ERF} */
    sq4v_u32 out_f16;    /* 1 to write F16 output, 0 to write F32 output */
    sq4v_u32 reserved;
} Sq4vGemmParams;

typedef struct Sq4vPosEmbedLnParams {
    sq4v_u32 S;             /* num_patches = grid_h * grid_w */
    sq4v_u32 S_padded;      /* padded sequence length */
    sq4v_u32 D;             /* 1152 */
    sq4v_u32 grid_h;        /* e.g. 18 */
    sq4v_u32 grid_w;        /* e.g. 26 */
    sq4v_u32 pos_grid_size; /* 48 */
    sq4v_u32 do_ln;         /* 1 to also emit block 0 norm1 F16 */
    float    ln_eps;        /* 1e-6f */
} Sq4vPosEmbedLnParams;

typedef struct Sq4vLayerNormParams {
    sq4v_u32 S;          /* Valid input rows */
    sq4v_u32 S_padded;   /* Total output rows (rows >= S zero-filled) */
    sq4v_u32 D;          /* 1152 */
    float    eps;        /* 1e-6f */
} Sq4vLayerNormParams;

typedef struct Sq4vQkvRopeParams {
    sq4v_u32 S;               /* num_patches */
    sq4v_u32 S_padded;        /* padded sequence length */
    sq4v_u32 D;               /* 1152 */
    sq4v_u32 num_heads;       /* 16 */
    sq4v_u32 head_dim;        /* 72 */
    sq4v_u32 head_dim_padded; /* padded head dim for NAX SDPA (e.g. 80 or 96) */
    sq4v_u32 merged_w;        /* grid_w / 2 */
    float    rope_theta;      /* 10000.0f */
} Sq4vQkvRopeParams;

typedef struct Sq4vAttnParams {
    sq4v_u32 S;               /* num_patches */
    sq4v_u32 S_padded;        /* padded sequence length */
    sq4v_u32 num_heads;       /* 16 */
    sq4v_u32 head_dim;        /* 72 */
    sq4v_u32 head_dim_padded; /* padded head dim matching Q/K/V buffer stride */
    float    scale;           /* 1.0f / sqrt(72.0f) */
    sq4v_u32 reserved0;
    sq4v_u32 reserved1;
} Sq4vAttnParams;

typedef struct Sq4vResLnParams {
    sq4v_u32 S;          /* num_patches */
    sq4v_u32 S_padded;   /* padded sequence length */
    sq4v_u32 D;          /* 1152 */
    sq4v_u32 do_ln;      /* 1 to also emit next LayerNorm F16, 0 for residual add only */
    float    ln_eps;     /* 1e-6f */
    sq4v_u32 reserved;
} Sq4vResLnParams;

/* ============================================================================
 * 4. Host C / C++ / ObjC++ API
 * ============================================================================ */

#ifndef __METAL_VERSION__

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#ifdef __cplusplus
#include <vector>
#endif

typedef struct StrataQwen4VisionBundle    StrataQwen4VisionBundle;
typedef struct StrataQwen4VisionGpuEngine StrataQwen4VisionGpuEngine;

typedef struct StrataQwen4VisionConvertStats {
    uint32_t num_source_tensors; /* 333 */
    uint32_t num_written_slices; /* 333 */
    uint64_t total_params;       /* 446,571,248 */
    uint64_t total_file_bytes;   /* ~858 MiB */
    uint64_t nan_inf_count;      /* 0 on success */
    double   elapsed_ms;
} StrataQwen4VisionConvertStats;

typedef struct StrataQwen4VisionEncodedImage {
    float*   embeddings_f32;     /* Heap array [num_vis_tokens * out_hidden_size]; free with strata_qwen4_vision_free_encoded() */
    uint32_t num_vis_tokens;     /* merged_h * merged_w */
    uint32_t grid_t;             /* 1 for static image */
    uint32_t grid_h;             /* resized_h / 16 (e.g. 18) */
    uint32_t grid_w;             /* resized_w / 16 (e.g. 26) */
    uint32_t merged_h;           /* grid_h / 2 (e.g. 9) */
    uint32_t merged_w;           /* grid_w / 2 (e.g. 13) */
    uint32_t out_hidden_size;    /* 2048 */
    uint32_t orig_w;
    uint32_t orig_h;
    uint32_t resized_w;
    uint32_t resized_h;
    double   preprocess_ms;
    double   gpu_ms;
} StrataQwen4VisionEncodedImage;

typedef struct StrataQwen4VisionInfo {
    uint32_t ready;              /* 1 if loaded and Metal pipelines ready */
    uint32_t metal_cache_hit;    /* 1 if PSOs loaded from MTLBinaryArchive cache */
    uint32_t spill_risk_count;   /* Number of PSOs with maxTotalThreadsPerThreadgroup < 1024 (target: 0) */
    double   pso_load_ms;        /* Wall-clock ms to load/compile Metal PSOs */
    uint64_t file_bytes;         /* Size of mapped `qwen4_vision.strata` in bytes */
    uint32_t depth;              /* 27 */
    uint32_t hidden_size;        /* 1152 */
    uint32_t num_heads;          /* 16 */
    uint32_t head_dim;           /* 72 */
    uint32_t intermediate_size;  /* 4304 */
    uint32_t out_hidden_size;    /* 2048 */
    uint32_t shortest_edge;      /* 65536 */
    uint32_t longest_edge;       /* active max_pixels cap (default 16777216) */
    double   last_preprocess_ms;
    double   last_gpu_ms;
    uint32_t last_num_vis_tokens;
    uint32_t last_grid_h;
    uint32_t last_grid_w;
    char     device_name[128];
    char     vision_path[512];
} StrataQwen4VisionInfo;

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Convert all 333 `model.visual.*` BF16 tensors from a HuggingFace `Qwen4-35B-A3B` directory
 * (reading `config.json`, `preprocessor_config.json`, and `model.safetensors.index.json` /
 * `*.safetensors`) into a 16 KiB page-aligned zero-copy sidecar `qwen4_vision.strata` (~858 MiB).
 * Writes atomically via `<out_path>.tmp.<pid>` + `rename()` and verifies 0 NaN/Inf.
 * `stats_out` is optional (may be NULL).
 * Returns 0 on success, negative error code on failure.
 */
int strata_qwen4_vision_convert_hf(
    const char*                    hf_dir,
    const char*                    out_path,
    StrataQwen4VisionConvertStats* stats_out
);

/*
 * Locate a valid `qwen4_vision.strata` sidecar for a bundle directory or explicit file path,
 * checking: direct path, `<bundle_dir>/qwen4_vision.strata`, sibling dir of a `.strata` file,
 * `$STRATA_QWEN4_VISION_PATH`, and `STRATA_QWEN4_VISION_DEFAULT_FAST_PATH`.
 * Returns 1 if found (writing NUL-terminated path into `out_path`), 0 if not found.
 */
int strata_qwen4_vision_resolve_path(
    const char* bundle_dir,
    char*       out_path,
    size_t      out_cap
);

/*
 * Open and validate a `qwen4_vision.strata` sidecar via read-only `mmap`.
 * Returns 0 on success (writing handle to `*bundle_out`), negative on error.
 */
int strata_qwen4_vision_open(
    const char*               path,
    StrataQwen4VisionBundle** bundle_out
);

/* Close a bundle opened with `strata_qwen4_vision_open` (refcounted; safe with NULL). */
void strata_qwen4_vision_close(
    StrataQwen4VisionBundle* bundle
);

/* Query bundle config and file size (returns NULL / 0 if `bundle` is NULL). */
const StrataQwen4VisionConfig* strata_qwen4_vision_bundle_config(
    const StrataQwen4VisionBundle* bundle
);
uint64_t strata_qwen4_vision_bundle_bytes(
    const StrataQwen4VisionBundle* bundle
);

/*
 * Create a Metal 4.1 Qwen4 Vision GPU engine from an opened bundle (retains a reference to `bundle`,
 * maps weights zero-copy via `newBufferWithBytesNoCopy`, caches PSOs via `StrataMetalPsoCache`
 * with `engine_tag = "qwen4_vis"`). Returns NULL on failure.
 */
StrataQwen4VisionGpuEngine* strata_qwen4_vision_gpu_create(
    const StrataQwen4VisionBundle* bundle
);

/* Release all GPU resources, Metal pipelines, and bundle reference (safe with NULL). */
void strata_qwen4_vision_gpu_destroy(
    StrataQwen4VisionGpuEngine* eng
);

/* Return zero-copy mapped weight + scratch GPU memory footprint in bytes (0 if NULL). */
uint64_t strata_qwen4_vision_gpu_bytes(
    const StrataQwen4VisionGpuEngine* eng
);

/* Query engine metadata, binary archive cache hit, spill audit, and last encode stats. */
int strata_qwen4_vision_gpu_get_info(
    const StrataQwen4VisionGpuEngine* eng,
    StrataQwen4VisionInfo*            out_info
);

/*
 * Optional override for `max_pixels` (`longest_edge`) used by `smart_resize` on this engine.
 * Pass `0` to restore the sidecar config default (`16777216`).
 */
void strata_qwen4_vision_gpu_set_max_pixels(
    StrataQwen4VisionGpuEngine* eng,
    uint32_t                    max_pixels
);

/* Free `img->embeddings_f32` and zero-initialize `*img` (safe with NULL). */
void strata_qwen4_vision_free_encoded(
    StrataQwen4VisionEncodedImage* img
);

/*
 * Encode an in-memory image (PNG, JPEG, WebP, GIF, TIFF, BMP, HEIC via native macOS ImageIO)
 * into `[num_vis_tokens * 2048]` FP32 Qwen4 visual embeddings ready for LLM `masked_scatter`.
 * Caller must release `*out` via `strata_qwen4_vision_free_encoded(out)`.
 * Returns 0 on success, negative error code on failure.
 */
int strata_qwen4_vision_encode_bytes(
    StrataQwen4VisionGpuEngine*    eng,
    const uint8_t*                 img_bytes,
    size_t                         img_len,
    StrataQwen4VisionEncodedImage* out
);

/*
 * Convenience wrapper loading a local image file (also strips optional `file://` prefix)
 * and calling `strata_qwen4_vision_encode_bytes`.
 */
int strata_qwen4_vision_encode_file(
    StrataQwen4VisionGpuEngine*    eng,
    const char*                    path,
    StrataQwen4VisionEncodedImage* out
);

/*
 * Encode raw interleaved RGB uint8 pixels (`[height, width, 3]`, row-major, 0..255) directly
 * (applying `smart_resize` + antialiased bicubic resize + normalize + patchify + GPU ViT).
 */
int strata_qwen4_vision_encode_rgb_u8(
    StrataQwen4VisionGpuEngine*    eng,
    const uint8_t*                 rgb_u8,
    uint32_t                       width,
    uint32_t                       height,
    StrataQwen4VisionEncodedImage* out
);

/*
 * Verbatim `Qwen2VLImageProcessor` `smart_resize` helper using IEEE-754 banker's rounding (`llrint`).
 * Returns 0 on success, negative on invalid dimensions or aspect ratio > 200.
 */
int strata_qwen4_vision_smart_resize(
    uint32_t  height,
    uint32_t  width,
    uint32_t  factor,
    uint32_t  min_pixels,
    uint32_t  max_pixels,
    uint32_t* out_h,
    uint32_t* out_w
);

/*
 * Exact Qwen4-35B-A3B 3D M-RoPE position builder matching `Qwen4MoeModel.get_rope_index` verbatim.
 *
 * Modality classification:
 *   - `token_ids[i] == 248056` (`<|image_pad|>`) -> image token (consumes next entry of `img_grid_thw`)
 *   - Everything else (including `248053` `<|vision_start|>` and `248054` `<|vision_end|>`) -> text token
 *
 * Output layout (`pos_ids_3d_out`, length `3 * num_tokens`):
 *   - Row 0 (`[0 .. num_tokens-1]`)             : T axis
 *   - Row 1 (`[num_tokens .. 2*num_tokens-1]`)  : H axis
 *   - Row 2 (`[2*num_tokens .. 3*num_tokens-1]`): W axis
 *
 * For each image `k` with `img_grid_thw[3*k + {0,1,2}] = (grid_t, grid_h, grid_w)`:
 *   - `t_g = grid_t` (`1` for static image), `h_g = grid_h / 2`, `w_g = grid_w / 2`
 *   - Expects `t_g * h_g * w_g` contiguous `<|image_pad|>` tokens in row-major `(t_i, h_i, w_i)` order:
 *     `T = cur + t_i`, `H = cur + h_i`, `W = cur + w_i`; then `cur += max(t_g, h_g, w_g)`.
 *
 * `rope_delta_out` (optional): receives `(int32_t)cur_end - (int32_t)(base_pos_offset + num_tokens)`
 *   (= sum over images in this slice of `max(t_g, h_g, w_g) - t_g * h_g * w_g <= 0`).
 *   - When `base_pos_offset == 0` (full prompt): exact total `rope_delta` (e.g. `-104` for `417x293`).
 *   - When `base_pos_offset > 0` (cached-prefix suffix): exact incremental delta to add to `cached_rope_delta`.
 *
 * Returns 0 on success, negative error code if image pad counts do not match `img_grid_thw`.
 */
int strata_qwen4_vision_compute_mrope_positions(
    const uint32_t* token_ids,
    uint32_t        num_tokens,
    const uint32_t* img_grid_thw,    /* [num_images * 3]: (grid_t, grid_h, grid_w) per image */
    uint32_t        num_images,
    uint32_t        base_pos_offset,
    uint32_t*       pos_ids_3d_out,  /* [3 * num_tokens] */
    int32_t*        rope_delta_out   /* optional */
);

#ifdef __cplusplus
} /* extern "C" */

/*
 * Decode base64 data (accepts either raw base64 or RFC 2397 `data:image/...;base64,<payload>` URI,
 * ignoring ASCII whitespace). Returns 0 on success, negative on invalid input.
 */
int strata_qwen4_vision_decode_base64(
    const char*           b64_or_data_uri,
    size_t                len,
    std::vector<uint8_t>* out_bytes
);
#endif /* __cplusplus */

#ifdef __OBJC__
/*
 * Create a Metal 4.1 Qwen4 Vision GPU engine on a caller-specified `id<MTLDevice>` (or default if nil).
 */
StrataQwen4VisionGpuEngine* strata_qwen4_vision_gpu_create_on_device(
    id<MTLDevice>                  dev_or_null,
    const StrataQwen4VisionBundle* bundle
);
#endif /* __OBJC__ */

#endif /* !__METAL_VERSION__ */

#endif /* STRATA_QWEN4_VISION_H */
