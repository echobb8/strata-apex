/*
 * STRATA-M5 v2.0 — Native Apple M5 Max Metal 4.1 Vision Encoder, Sidecar Converter,
 * Zero-Copy UMA Loader, Native ImageIO/CoreGraphics Preprocessor & M-RoPE Position Helper
 * for `Qwen/Qwen4-35B-A3B` (`qwen4_moe`)
 *
 * File: src/model/strata_qwen4_vision.mm
 *
 * Implements `include/strata_qwen4_vision.h`:
 *   1. Zero-dep HF safetensors -> 16 KiB-aligned `qwen4_vision.strata` converter (~858 MiB):
 *        - Extracts all 333 `model.visual.*` BF16 tensors via `model.safetensors.index.json`
 *          (or directory scan fallback).
 *        - Stores linear weight matrices in lossless IEEE FP16 (`max |w| <= 1.1875`),
 *          and norms/biases/`pos_embed` in lossless IEEE FP32 (`max |w| <= 26.75`).
 *        - Validates 0 NaN/Inf across all 446,571,248 params; atomic `.tmp.<pid>` -> `rename()`.
 *   2. Native macOS `ImageIO`/`CoreGraphics` decoder + exact `Qwen2VLImageProcessor` preprocessor:
 *        - EXIF orientation transpose + RGBA source-over compositing onto SOLID WHITE `(255, 255, 255)`.
 *        - Verbatim `smart_resize` (`factor=32`, banker's rounding `llrint`, `min=65536`, `max=16777216`).
 *        - Exact separable antialiased `BICUBIC` resize (`Catmull-Rom a = -0.5`, matching `tvF.resize`).
 *        - Rescale/normalize `(u - 127.5) / 127.5` + `[C=3, T=2, 16, 16]` 2x2 merge-block patchify.
 *   3. Metal 4.1 NAX Vision Encoder:
 *        - Zero-copy `mmap` + `newBufferWithBytesNoCopy` weight mapping (refcounted bundle).
 *        - All PSOs cached via `StrataMetalPsoCache` (`engine_tag = "qwen4_vis"`), 0 register spills.
 *        - FP32 residual stream & FP32 LayerNorm (`eps=1e-6`) across all 27 ViT blocks + PatchMerger.
 *        - Single `MTLCommandBuffer` from `patch_embed` through `merger.linear_fc2` `[N_vis, 2048]` FP32.
 *   4. Exact `strata_qwen4_vision_compute_mrope_positions` matching `Qwen4MoeModel.get_rope_index`.
 */

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "../../include/strata_qwen4_vision.h"
#include "../../include/strata_embedded_shaders.h"
#include "../../include/strata_metal_cache.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(sizeof(StrataQwen4VisionTensorSlice) == 32,
              "StrataQwen4VisionTensorSlice ABI size must be 32 bytes");
static_assert(sizeof(StrataQwen4VisionConfig) == 64,
              "StrataQwen4VisionConfig ABI size must be 64 bytes");
static_assert(sizeof(StrataQwen4VisionHeader) <= STRATA_QWEN4_VISION_HEADER_PADDED_BYTES,
              "StrataQwen4VisionHeader must fit within 16 KiB padded header");

namespace {

static constexpr uint32_t SQ4V_ATTN_HD_PAD = 80U; // Matches HD_PAD = 80 in sq4v_flash_attn_hd72_nax

/* ============================================================================
 * 1. Low-Level Numeric, Alignment & File Utilities
 * ============================================================================ */

static inline uint64_t sq4v_align_up_u64(uint64_t v, uint64_t align) {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

static inline uint32_t sq4v_align_up_u32(uint32_t v, uint32_t align) {
    return (v + align - 1U) & ~(align - 1U);
}

static inline float sq4v_bf16_to_f32(uint16_t bf) {
    uint32_t u = static_cast<uint32_t>(bf) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float sq4v_f16_to_f32(uint16_t h) {
    __fp16 fp;
    std::memcpy(&fp, &h, sizeof(uint16_t));
    return static_cast<float>(fp);
}

static inline uint16_t sq4v_f32_to_f16(float f) {
    const float clamped = std::max(-65504.0f, std::min(65504.0f, f));
    __fp16 fp = static_cast<__fp16>(clamped);
    uint16_t h = 0U;
    std::memcpy(&h, &fp, sizeof(uint16_t));
    return h;
}

static bool sq4v_file_exists_nonempty(const char* path) {
    if (!path || path[0] == '\0') return false;
    struct stat st;
    if (::stat(path, &st) != 0) return false;
    return S_ISREG(st.st_mode) && st.st_size >= static_cast<off_t>(STRATA_QWEN4_VISION_HEADER_PADDED_BYTES);
}

static bool sq4v_validate_sidecar_magic(const char* path) {
    if (!sq4v_file_exists_nonempty(path)) return false;
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    uint64_t magic = 0ULL;
    uint32_t ver   = 0U;
    const ssize_t r1 = ::pread(fd, &magic, sizeof(magic), 0);
    const ssize_t r2 = ::pread(fd, &ver,   sizeof(ver),   8);
    ::close(fd);
    return (r1 == static_cast<ssize_t>(sizeof(magic))) &&
           (r2 == static_cast<ssize_t>(sizeof(ver))) &&
           (magic == STRATA_QWEN4_VISION_MAGIC_U64) &&
           (ver == STRATA_QWEN4_VISION_FORMAT_VERSION);
}

static std::string sq4v_read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.good()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::string sq4v_resolve_repo_path(const char* rel_from_src_model, const char* fallback_from_cwd) {
    std::string self_file = __FILE__;
    const size_t slash = self_file.find_last_of('/');
    if (slash != std::string::npos) {
        std::string candidate = self_file.substr(0, slash + 1) + rel_from_src_model;
        std::ifstream test(candidate);
        if (test.good()) return candidate;
    }
    return std::string(fallback_from_cwd);
}

static bool sq4v_pwrite_all(int fd, const void* buf, size_t len, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

static bool sq4v_pread_all(int fd, void* buf, size_t len, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

/* ============================================================================
 * 2. Minimal Safetensors Indexer & HF Config Parser (Zero External Deps)
 * ============================================================================ */

enum class Sq4vSrcDtype : uint32_t {
    Unknown = 0,
    BF16    = 1,
    F16     = 2,
    F32     = 3,
};

struct Sq4vSrcTensor {
    std::string           file_path;
    uint64_t              file_offset = 0ULL;
    uint64_t              byte_len    = 0ULL;
    Sq4vSrcDtype          dtype       = Sq4vSrcDtype::Unknown;
    std::vector<uint64_t> shape;
};

static bool sq4v_index_safetensors_file(
    const std::string& path,
    std::unordered_map<std::string, Sq4vSrcTensor>& out_map
) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;

    uint64_t hdr_len = 0ULL;
    if (!sq4v_pread_all(fd, &hdr_len, sizeof(hdr_len), 0ULL) || hdr_len == 0ULL || hdr_len > (256ULL << 20U)) {
        ::close(fd);
        return false;
    }

    std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
    if (!sq4v_pread_all(fd, hdr_json.data(), static_cast<size_t>(hdr_len), 8ULL)) {
        ::close(fd);
        return false;
    }
    ::close(fd);

    @autoreleasepool {
        NSData* data = [NSData dataWithBytesNoCopy:const_cast<char*>(hdr_json.data())
                                            length:hdr_json.size()
                                      freeWhenDone:NO];
        NSError* err = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
            return false;
        }
        NSDictionary* dict = (NSDictionary*)obj;
        const uint64_t data_base = 8ULL + hdr_len;
        for (id key_obj in dict) {
            if (![key_obj isKindOfClass:[NSString class]]) continue;
            NSString* key_ns = (NSString*)key_obj;
            if (![key_ns hasPrefix:@"model.visual."]) continue;
            id val_obj = dict[key_ns];
            if (![val_obj isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary* info = (NSDictionary*)val_obj;
            NSString* dt_ns = info[@"dtype"];
            NSArray*  sh_ns = info[@"shape"];
            NSArray*  of_ns = info[@"data_offsets"];
            if (![dt_ns isKindOfClass:[NSString class]] ||
                ![sh_ns isKindOfClass:[NSArray class]] ||
                ![of_ns isKindOfClass:[NSArray class]] ||
                [of_ns count] != 2) {
                continue;
            }
            Sq4vSrcTensor t;
            t.file_path = path;
            const uint64_t off0 = [of_ns[0] unsignedLongLongValue];
            const uint64_t off1 = [of_ns[1] unsignedLongLongValue];
            if (off1 < off0) continue;
            t.file_offset = data_base + off0;
            t.byte_len    = off1 - off0;
            if ([dt_ns isEqualToString:@"BF16"])      t.dtype = Sq4vSrcDtype::BF16;
            else if ([dt_ns isEqualToString:@"F16"])  t.dtype = Sq4vSrcDtype::F16;
            else if ([dt_ns isEqualToString:@"F32"])  t.dtype = Sq4vSrcDtype::F32;
            else                                      t.dtype = Sq4vSrcDtype::Unknown;

            t.shape.reserve([sh_ns count]);
            for (id dim_num in sh_ns) {
                t.shape.push_back([dim_num unsignedLongLongValue]);
            }
            out_map[std::string([key_ns UTF8String])] = std::move(t);
        }
    }
    return true;
}

static bool sq4v_collect_visual_shards(
    const std::string& hf_root,
    std::vector<std::string>& out_shards
) {
    out_shards.clear();
    const std::string idx_path = hf_root + "/model.safetensors.index.json";
    const std::string idx_txt  = sq4v_read_text_file(idx_path);
    if (!idx_txt.empty()) {
        @autoreleasepool {
            NSData* data = [NSData dataWithBytesNoCopy:const_cast<char*>(idx_txt.data())
                                                length:idx_txt.size()
                                          freeWhenDone:NO];
            NSError* err = nil;
            id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
            if ([obj isKindOfClass:[NSDictionary class]]) {
                NSDictionary* wm = ((NSDictionary*)obj)[@"weight_map"];
                if ([wm isKindOfClass:[NSDictionary class]]) {
                    std::set<std::string> unique_shards;
                    for (id key_obj in wm) {
                        if (![key_obj isKindOfClass:[NSString class]]) continue;
                        NSString* key_ns = (NSString*)key_obj;
                        if (![key_ns hasPrefix:@"model.visual."]) continue;
                        id shard_obj = wm[key_ns];
                        if ([shard_obj isKindOfClass:[NSString class]]) {
                            unique_shards.insert(hf_root + "/" + std::string([(NSString*)shard_obj UTF8String]));
                        }
                    }
                    if (!unique_shards.empty()) {
                        out_shards.assign(unique_shards.begin(), unique_shards.end());
                        return true;
                    }
                }
            }
        }
    }

    // Fallback: scan all `*.safetensors` in `hf_root`
    DIR* dir = ::opendir(hf_root.c_str());
    if (!dir) return false;
    while (struct dirent* ent = ::readdir(dir)) {
        const std::string nm(ent->d_name);
        if (nm.size() > 12U && nm.compare(nm.size() - 12U, 12U, ".safetensors") == 0) {
            if (nm == "mtp.safetensors") continue;
            out_shards.push_back(hf_root + "/" + nm);
        }
    }
    ::closedir(dir);
    std::sort(out_shards.begin(), out_shards.end());
    return !out_shards.empty();
}

static bool sq4v_parse_vision_config(const std::string& hf_root, StrataQwen4VisionConfig& cfg) {
    cfg = StrataQwen4VisionConfig{};
    cfg.depth                   = STRATA_QWEN4_VISION_DEPTH;
    cfg.hidden_size             = STRATA_QWEN4_VISION_HIDDEN_SIZE;
    cfg.num_heads               = STRATA_QWEN4_VISION_NUM_HEADS;
    cfg.head_dim                = STRATA_QWEN4_VISION_HEAD_DIM;
    cfg.intermediate_size       = STRATA_QWEN4_VISION_INTERMEDIATE_SIZE;
    cfg.patch_size              = STRATA_QWEN4_VISION_PATCH_SIZE;
    cfg.temporal_patch_size     = STRATA_QWEN4_VISION_TEMPORAL_PATCH_SIZE;
    cfg.merge_size              = STRATA_QWEN4_VISION_MERGE_SIZE;
    cfg.in_channels             = STRATA_QWEN4_VISION_IN_CHANNELS;
    cfg.num_position_embeddings = STRATA_QWEN4_VISION_NUM_POS_EMBEDDINGS;
    cfg.pos_embed_grid_size     = STRATA_QWEN4_VISION_POS_EMBED_GRID;
    cfg.out_hidden_size         = STRATA_QWEN4_VISION_OUT_HIDDEN_SIZE;
    cfg.ln_eps                  = STRATA_QWEN4_VISION_LN_EPS;
    cfg.rope_theta              = STRATA_QWEN4_VISION_ROPE_THETA;
    cfg.shortest_edge           = STRATA_QWEN4_VISION_SHORTEST_EDGE;
    cfg.longest_edge            = STRATA_QWEN4_VISION_LONGEST_EDGE;

    const std::string cfg_txt = sq4v_read_text_file(hf_root + "/config.json");
    if (cfg_txt.empty()) return false;

    @autoreleasepool {
        NSData* data = [NSData dataWithBytesNoCopy:const_cast<char*>(cfg_txt.data())
                                            length:cfg_txt.size()
                                      freeWhenDone:NO];
        NSError* err = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!obj || ![obj isKindOfClass:[NSDictionary class]]) return false;
        NSDictionary* root = (NSDictionary*)obj;
        NSDictionary* vc = root[@"vision_config"];
        if (![vc isKindOfClass:[NSDictionary class]]) return false;

        auto read_u32 = [&](NSDictionary* d, NSString* k, uint32_t& dst) {
            id v = d[k];
            if ([v isKindOfClass:[NSNumber class]]) dst = [v unsignedIntValue];
        };
        read_u32(vc, @"depth",                   cfg.depth);
        read_u32(vc, @"hidden_size",             cfg.hidden_size);
        read_u32(vc, @"num_heads",               cfg.num_heads);
        read_u32(vc, @"intermediate_size",       cfg.intermediate_size);
        read_u32(vc, @"patch_size",              cfg.patch_size);
        read_u32(vc, @"temporal_patch_size",     cfg.temporal_patch_size);
        read_u32(vc, @"spatial_merge_size",      cfg.merge_size);
        read_u32(vc, @"in_channels",             cfg.in_channels);
        read_u32(vc, @"num_position_embeddings", cfg.num_position_embeddings);
        read_u32(vc, @"out_hidden_size",         cfg.out_hidden_size);

        if (cfg.num_heads > 0U) {
            cfg.head_dim = cfg.hidden_size / cfg.num_heads;
        }
        const uint32_t grid_side = static_cast<uint32_t>(std::llrint(std::sqrt(double(cfg.num_position_embeddings))));
        if (grid_side * grid_side != cfg.num_position_embeddings) return false;
        cfg.pos_embed_grid_size = grid_side;

        id ln_eps_v = vc[@"layer_norm_eps"];
        if ([ln_eps_v isKindOfClass:[NSNumber class]]) {
            cfg.ln_eps = [ln_eps_v floatValue];
        }
        id rope_params = vc[@"rope_parameters"];
        if ([rope_params isKindOfClass:[NSDictionary class]]) {
            id th = ((NSDictionary*)rope_params)[@"rope_theta"];
            if ([th isKindOfClass:[NSNumber class]]) cfg.rope_theta = [th floatValue];
        }

        // Optional `preprocessor_config.json` for shortest_edge / longest_edge
        const std::string pp_txt = sq4v_read_text_file(hf_root + "/preprocessor_config.json");
        if (!pp_txt.empty()) {
            NSData* pp_data = [NSData dataWithBytesNoCopy:const_cast<char*>(pp_txt.data())
                                                   length:pp_txt.size()
                                             freeWhenDone:NO];
            id pp_obj = [NSJSONSerialization JSONObjectWithData:pp_data options:0 error:nil];
            if ([pp_obj isKindOfClass:[NSDictionary class]]) {
                NSDictionary* pp = (NSDictionary*)pp_obj;
                NSDictionary* sz = pp[@"size"];
                if ([sz isKindOfClass:[NSDictionary class]]) {
                    read_u32(sz, @"shortest_edge", cfg.shortest_edge);
                    read_u32(sz, @"longest_edge",  cfg.longest_edge);
                }
            }
        }
    }
    return true;
}

static bool sq4v_load_tensor_f32(
    const std::unordered_map<std::string, Sq4vSrcTensor>& index,
    const std::string& name,
    uint64_t expected_elems,
    std::vector<float>& out,
    uint64_t& nan_inf_count
) {
    auto it = index.find(name);
    if (it == index.end()) {
        std::fprintf(stderr, "[strata_qwen4_vision] Missing HF tensor: %s\n", name.c_str());
        return false;
    }
    const Sq4vSrcTensor& t = it->second;
    uint64_t elems = 1ULL;
    for (uint64_t d : t.shape) elems *= d;
    if (elems != expected_elems) {
        std::fprintf(stderr, "[strata_qwen4_vision] Shape mismatch for %s: got %llu elems, expected %llu\n",
                     name.c_str(), static_cast<unsigned long long>(elems),
                     static_cast<unsigned long long>(expected_elems));
        return false;
    }

    int fd = ::open(t.file_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    std::vector<uint8_t> raw(static_cast<size_t>(t.byte_len));
    const bool ok = sq4v_pread_all(fd, raw.data(), raw.size(), t.file_offset);
    ::close(fd);
    if (!ok) return false;

    out.resize(static_cast<size_t>(elems));
    if (t.dtype == Sq4vSrcDtype::BF16) {
        if (raw.size() != elems * 2ULL) return false;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < static_cast<size_t>(elems); ++i) {
            const float f = sq4v_bf16_to_f32(src[i]);
            if (!std::isfinite(f)) ++nan_inf_count;
            out[i] = f;
        }
    } else if (t.dtype == Sq4vSrcDtype::F16) {
        if (raw.size() != elems * 2ULL) return false;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < static_cast<size_t>(elems); ++i) {
            const float f = sq4v_f16_to_f32(src[i]);
            if (!std::isfinite(f)) ++nan_inf_count;
            out[i] = f;
        }
    } else if (t.dtype == Sq4vSrcDtype::F32) {
        if (raw.size() != elems * 4ULL) return false;
        const float* src = reinterpret_cast<const float*>(raw.data());
        for (size_t i = 0; i < static_cast<size_t>(elems); ++i) {
            const float f = src[i];
            if (!std::isfinite(f)) ++nan_inf_count;
            out[i] = f;
        }
    } else {
        std::fprintf(stderr, "[strata_qwen4_vision] Unsupported dtype for %s\n", name.c_str());
        return false;
    }
    return true;
}

static bool sq4v_validate_header(const StrataQwen4VisionHeader& hdr, size_t file_bytes) {
    const auto& c = hdr.cfg;
    if (hdr.magic != STRATA_QWEN4_VISION_MAGIC_U64 ||
        hdr.format_version != STRATA_QWEN4_VISION_FORMAT_VERSION ||
        hdr.total_file_bytes != static_cast<uint64_t>(file_bytes) ||
        c.depth == 0U || c.depth > STRATA_QWEN4_VISION_MAX_DEPTH ||
        c.in_channels != 3U ||
        c.patch_size == 0U || c.patch_size > 64U ||
        c.temporal_patch_size == 0U || c.temporal_patch_size > 8U ||
        c.merge_size != 2U ||
        c.pos_embed_grid_size == 0U || c.pos_embed_grid_size > 256U ||
        c.pos_embed_grid_size * c.pos_embed_grid_size != c.num_position_embeddings ||
        c.num_heads == 0U || c.head_dim != STRATA_QWEN4_VISION_HEAD_DIM ||
        c.hidden_size == 0U || c.hidden_size > 1280U ||
        static_cast<uint64_t>(c.num_heads) * c.head_dim != c.hidden_size ||
        c.intermediate_size == 0U || c.intermediate_size > 65536U ||
        c.out_hidden_size == 0U || c.out_hidden_size > 16384U) {
        return false;
    }

    const uint64_t D         = c.hidden_size;
    const uint64_t MLP       = c.intermediate_size;
    const uint64_t OUT_D     = c.out_hidden_size;
    const uint64_t MERGED_D  = static_cast<uint64_t>(c.merge_size) * c.merge_size * D;
    const uint64_t PATCH_DIM = static_cast<uint64_t>(c.in_channels) * c.temporal_patch_size * c.patch_size * c.patch_size;
    const uint64_t N_POS     = c.num_position_embeddings;

    auto chk = [&](const StrataQwen4VisionTensorSlice& s, uint32_t exp_dtype, uint64_t exp_bytes) -> bool {
        if (s.dtype != exp_dtype) return false;
        if (s.offset < STRATA_QWEN4_VISION_HEADER_PADDED_BYTES) return false;
        if (s.bytes != exp_bytes) return false;
        if (s.offset > file_bytes || s.bytes > file_bytes - s.offset) return false;
        return true;
    };

    if (!chk(hdr.patch_embed_w, STRATA_QWEN4_VISION_DTYPE_F16, D * PATCH_DIM * 2ULL) ||
        !chk(hdr.patch_embed_b, STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
        !chk(hdr.pos_embed_w,   STRATA_QWEN4_VISION_DTYPE_F32, N_POS * D * 4ULL) ||
        !chk(hdr.merger_norm_w, STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
        !chk(hdr.merger_norm_b, STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
        !chk(hdr.merger_fc1_w,  STRATA_QWEN4_VISION_DTYPE_F16, MERGED_D * MERGED_D * 2ULL) ||
        !chk(hdr.merger_fc1_b,  STRATA_QWEN4_VISION_DTYPE_F32, MERGED_D * 4ULL) ||
        !chk(hdr.merger_fc2_w,  STRATA_QWEN4_VISION_DTYPE_F16, OUT_D * MERGED_D * 2ULL) ||
        !chk(hdr.merger_fc2_b,  STRATA_QWEN4_VISION_DTYPE_F32, OUT_D * 4ULL)) {
        return false;
    }

    for (uint32_t l = 0U; l < c.depth; ++l) {
        const auto& ly = hdr.layers[l];
        if (!chk(ly.norm1_w, STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
            !chk(ly.norm1_b, STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
            !chk(ly.qkv_w,   STRATA_QWEN4_VISION_DTYPE_F16, 3ULL * D * D * 2ULL) ||
            !chk(ly.qkv_b,   STRATA_QWEN4_VISION_DTYPE_F32, 3ULL * D * 4ULL) ||
            !chk(ly.proj_w,  STRATA_QWEN4_VISION_DTYPE_F16, D * D * 2ULL) ||
            !chk(ly.proj_b,  STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
            !chk(ly.norm2_w, STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
            !chk(ly.norm2_b, STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL) ||
            !chk(ly.fc1_w,   STRATA_QWEN4_VISION_DTYPE_F16, MLP * D * 2ULL) ||
            !chk(ly.fc1_b,   STRATA_QWEN4_VISION_DTYPE_F32, MLP * 4ULL) ||
            !chk(ly.fc2_w,   STRATA_QWEN4_VISION_DTYPE_F16, D * MLP * 2ULL) ||
            !chk(ly.fc2_b,   STRATA_QWEN4_VISION_DTYPE_F32, D * 4ULL)) {
            return false;
        }
    }
    return true;
}

struct Sq4vPsoSpec {
    __strong id<MTLComputePipelineState>* dst;
    const char*                           name;
};

} // namespace

/* ============================================================================
 * 3. Refcounted Bundle & GPU Engine Internal Structs
 * ============================================================================ */

struct StrataQwen4VisionBundle {
    mutable std::atomic<uint32_t> refcount{1U};
    void*                         mmap_base = nullptr;
    size_t                        mmap_size = 0U;
    int                           mmap_fd   = -1;
    StrataQwen4VisionHeader       hdr       = {};
    char                          path[512] = {};
};

struct StrataQwen4VisionGpuEngine {
    const StrataQwen4VisionBundle* bundle           = nullptr;
    id<MTLDevice>                  device           = nil;
    id<MTLCommandQueue>            queue            = nil;
    id<MTLLibrary>                 library          = nil;
    id<MTLBuffer>                  b_uma            = nil;

    bool                           has_nax          = false;
    uint32_t                       ready            = 0U;
    uint32_t                       metal_cache_hit  = 0U;
    uint32_t                       spill_risk_count = 0U;
    double                         pso_load_ms      = 0.0;
    uint32_t                       max_pixels       = STRATA_QWEN4_VISION_LONGEST_EDGE;
    uint64_t                       scratch_bytes    = 0ULL;

    double                         last_preprocess_ms  = 0.0;
    double                         last_gpu_ms         = 0.0;
    uint32_t                       last_num_vis_tokens = 0U;
    uint32_t                       last_grid_h         = 0U;
    uint32_t                       last_grid_w         = 0U;
    char                           device_name[128]    = {};

    /* Metal 4.1 Vision Compute Pipelines (all routed through StrataMetalPsoCache `"qwen4_vis"`) */
    id<MTLComputePipelineState>    pso_gemm_64x128     = nil;
    id<MTLComputePipelineState>    pso_gemm_32x64      = nil;
    id<MTLComputePipelineState>    pso_gemm_fallback   = nil;
    id<MTLComputePipelineState>    pso_add_pos_ln      = nil;
    id<MTLComputePipelineState>    pso_layernorm_f16   = nil;
    id<MTLComputePipelineState>    pso_qkv_split_rope  = nil;
    id<MTLComputePipelineState>    pso_flash_attn_nax  = nil;
    id<MTLComputePipelineState>    pso_flash_attn_hd72 = nil;
    id<MTLComputePipelineState>    pso_res_add_ln      = nil;

    /* Lazily grown scratch buffers (serialized by `encode_mu` for concurrent requests) */
    std::mutex                     encode_mu;
    uint32_t                       cap_s_padded        = 0U;
    uint32_t                       cap_n_vis_padded    = 0U;

    id<MTLBuffer>                  b_patches_f16       = nil; // Shared  [cap_s_padded, 1536] F16
    id<MTLBuffer>                  b_patch_emb_f32     = nil; // Private [cap_s_padded, 1152] F32
    id<MTLBuffer>                  b_x_f32             = nil; // Private [cap_s_padded, 1152] F32 (FP32 residual!)
    id<MTLBuffer>                  b_x_ln_f16          = nil; // Private [cap_s_padded, 1152] F16
    id<MTLBuffer>                  b_qkv_f32           = nil; // Private [cap_s_padded, 3456] F32
    id<MTLBuffer>                  b_q_f16             = nil; // Private [16, cap_s_padded, 80] F16
    id<MTLBuffer>                  b_k_f16             = nil; // Private [16, cap_s_padded, 80] F16
    id<MTLBuffer>                  b_v_f16             = nil; // Private [16, cap_s_padded, 80] F16
    id<MTLBuffer>                  b_attn_out_f16      = nil; // Private [cap_s_padded, 1152] F16
    id<MTLBuffer>                  b_tmp_f32           = nil; // Private [cap_s_padded, 1152] F32
    id<MTLBuffer>                  b_mlp_f16           = nil; // Private [cap_s_padded, 4304] F16
    id<MTLBuffer>                  b_merged_f16        = nil; // Private [cap_n_vis_padded, 4608] F16
    id<MTLBuffer>                  b_proj_mid_f16      = nil; // Private [cap_n_vis_padded, 4608] F16
    id<MTLBuffer>                  b_out_f32           = nil; // Shared  [cap_n_vis_padded, 2048] F32
};

namespace {

static void sq4v_bundle_retain(const StrataQwen4VisionBundle* b) {
    if (b) b->refcount.fetch_add(1U, std::memory_order_relaxed);
}

static void sq4v_bundle_release(const StrataQwen4VisionBundle* b) {
    if (!b) return;
    if (b->refcount.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
        StrataQwen4VisionBundle* mut = const_cast<StrataQwen4VisionBundle*>(b);
        if (mut->mmap_base && mut->mmap_base != MAP_FAILED && mut->mmap_size > 0U) {
            ::munmap(mut->mmap_base, mut->mmap_size);
        }
        if (mut->mmap_fd >= 0) {
            ::close(mut->mmap_fd);
        }
        delete mut;
    }
}

static bool sq4v_ensure_scratch(
    StrataQwen4VisionGpuEngine* eng,
    uint32_t s_padded,
    uint32_t n_vis_padded
) {
    if (s_padded <= eng->cap_s_padded && n_vis_padded <= eng->cap_n_vis_padded) {
        return true;
    }

    const uint32_t new_s    = std::max(eng->cap_s_padded,     s_padded);
    const uint32_t new_nvis = std::max(eng->cap_n_vis_padded, n_vis_padded);

    const auto& cfg          = eng->bundle->hdr.cfg;
    const uint32_t D         = cfg.hidden_size;       // 1152
    const uint32_t MLP       = cfg.intermediate_size; // 4304
    const uint32_t OUT_D     = cfg.out_hidden_size;   // 2048
    const uint32_t PATCH_DIM = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size; // 1536
    const uint32_t MERGED_D  = cfg.merge_size * cfg.merge_size * D; // 4608
    const uint32_t QKV_STRIDE = cfg.num_heads * SQ4V_ATTN_HD_PAD;   // 16 * 80 = 1280

    uint64_t total_alloc = 0ULL;
    auto alloc_buf = [&](size_t bytes, MTLResourceOptions opts) -> id<MTLBuffer> {
        const size_t aligned = std::max<size_t>(4096U, static_cast<size_t>(sq4v_align_up_u64(bytes, 4096ULL)));
        id<MTLBuffer> buf = [eng->device newBufferWithLength:aligned options:opts];
        if (buf) {
            total_alloc += aligned;
            if ((opts & MTLResourceStorageModePrivate) == 0U) {
                std::memset([buf contents], 0, aligned);
            }
        }
        return buf;
    };

    eng->b_patches_f16   = alloc_buf(size_t(new_s)    * PATCH_DIM  * sizeof(uint16_t), MTLResourceStorageModeShared);
    eng->b_patch_emb_f32 = alloc_buf(size_t(new_s)    * D          * sizeof(float),    MTLResourceStorageModePrivate);
    eng->b_x_f32         = alloc_buf(size_t(new_s)    * D          * sizeof(float),    MTLResourceStorageModePrivate);
    eng->b_x_ln_f16      = alloc_buf(size_t(new_s)    * D          * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_qkv_f32       = alloc_buf(size_t(new_s)    * (3U * D)   * sizeof(float),    MTLResourceStorageModePrivate);
    eng->b_q_f16         = alloc_buf(size_t(new_s)    * QKV_STRIDE * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_k_f16         = alloc_buf(size_t(new_s)    * QKV_STRIDE * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_v_f16         = alloc_buf(size_t(new_s)    * QKV_STRIDE * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_attn_out_f16  = alloc_buf(size_t(new_s)    * D          * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_tmp_f32       = alloc_buf(size_t(new_s)    * D          * sizeof(float),    MTLResourceStorageModePrivate);
    eng->b_mlp_f16       = alloc_buf(size_t(new_s)    * MLP        * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_merged_f16    = alloc_buf(size_t(new_nvis) * MERGED_D   * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_proj_mid_f16  = alloc_buf(size_t(new_nvis) * MERGED_D   * sizeof(uint16_t), MTLResourceStorageModePrivate);
    eng->b_out_f32       = alloc_buf(size_t(new_nvis) * OUT_D      * sizeof(float),    MTLResourceStorageModeShared);

    if (!eng->b_patches_f16 || !eng->b_patch_emb_f32 || !eng->b_x_f32 || !eng->b_x_ln_f16 ||
        !eng->b_qkv_f32 || !eng->b_q_f16 || !eng->b_k_f16 || !eng->b_v_f16 ||
        !eng->b_attn_out_f16 || !eng->b_tmp_f32 || !eng->b_mlp_f16 ||
        !eng->b_merged_f16 || !eng->b_proj_mid_f16 || !eng->b_out_f32) {
        std::fprintf(stderr, "[strata_qwen4_vision] Failed to allocate Metal scratch buffers (S=%u, N_vis=%u)\n",
                     new_s, new_nvis);
        return false;
    }

    eng->cap_s_padded     = new_s;
    eng->cap_n_vis_padded = new_nvis;
    eng->scratch_bytes    = total_alloc;
    return true;
}

static void sq4v_encode_gemm(
    StrataQwen4VisionGpuEngine*  eng,
    id<MTLComputeCommandEncoder> enc,
    uint64_t                     w_uma_off,
    id<MTLBuffer>                x_f16_buf,
    uint64_t                     bias_uma_off,
    bool                         has_bias,
    uint32_t                     act_mode,
    bool                         out_f16,
    id<MTLBuffer>                y_f16_buf,
    id<MTLBuffer>                y_f32_buf,
    uint32_t                     M_valid,
    uint32_t                     M_padded,
    uint32_t                     N,
    uint32_t                     K
) {
    Sq4vGemmParams p{};
    p.M_valid  = M_valid;
    p.M_padded = M_padded;
    p.N        = N;
    p.K        = K;
    p.has_bias = has_bias ? 1U : 0U;
    p.act_mode = act_mode;
    p.out_f16  = out_f16  ? 1U : 0U;
    p.reserved = 0U;

    const bool use_64x128 = eng->has_nax && eng->pso_gemm_64x128 != nil &&
                            (M_padded >= 64U) && ((M_padded % 64U) == 0U);
    const bool use_32x64  = !use_64x128 && eng->has_nax && eng->pso_gemm_32x64 != nil &&
                            ((M_padded % 32U) == 0U);

    id<MTLComputePipelineState> pso = use_64x128 ? eng->pso_gemm_64x128
                                    : (use_32x64 ? eng->pso_gemm_32x64 : eng->pso_gemm_fallback);

    [enc setComputePipelineState:pso];
    [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(w_uma_off) atIndex:0];
    [enc setBuffer:x_f16_buf  offset:0 atIndex:1];
    [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(has_bias ? bias_uma_off : 0ULL) atIndex:2];
    [enc setBuffer:(y_f16_buf ? y_f16_buf : eng->b_attn_out_f16) offset:0 atIndex:3];
    [enc setBuffer:(y_f32_buf ? y_f32_buf : eng->b_tmp_f32)      offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];

    if (use_64x128) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 127U) / 128U, M_padded / 64U, 1U)
            threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
    } else if (use_32x64) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 63U) / 64U, M_padded / 32U, 1U)
            threadsPerThreadgroup:MTLSizeMake(64U, 1U, 1U)];
    } else {
        [enc dispatchThreads:MTLSizeMake(N, M_padded, 1U)
       threadsPerThreadgroup:MTLSizeMake(16U, 16U, 1U)];
    }
}

/* ============================================================================
 * 4. Native ImageIO/CoreGraphics Decode (EXIF + Solid WHITE Alpha Composite)
 *    & Exact Separable Antialiased Bicubic Resize (Catmull-Rom a = -0.5, PyTorch/TV)
 * ============================================================================ */

static int sq4v_decode_image_bytes_to_rgb_white_bg(
    const uint8_t*        img_bytes,
    size_t                img_len,
    std::vector<uint8_t>& out_rgb,
    uint32_t&             out_w,
    uint32_t&             out_h
) {
    if (!img_bytes || img_len == 0U) return -1;

    @autoreleasepool {
        CFDataRef cf_data = CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, img_bytes, static_cast<CFIndex>(img_len), kCFAllocatorNull);
        if (!cf_data) return -2;

        CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
        CFRelease(cf_data);
        if (!src) return -3;

        // Read EXIF orientation (1..8, default 1) before decoding
        int orientation = 1;
        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
        if (props) {
            CFTypeRef orient_val = CFDictionaryGetValue(props, kCGImagePropertyOrientation);
            if (orient_val && CFGetTypeID(orient_val) == CFNumberGetTypeID()) {
                int o = 1;
                if (CFNumberGetValue((CFNumberRef)orient_val, kCFNumberIntType, &o) && o >= 1 && o <= 8) {
                    orientation = o;
                }
            }
            CFRelease(props);
        }

        CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!cg_img) return -4;

        const size_t raw_w = CGImageGetWidth(cg_img);
        const size_t raw_h = CGImageGetHeight(cg_img);
        if (raw_w == 0U || raw_h == 0U) {
            CGImageRelease(cg_img);
            return -5;
        }

        const bool swap_wh = (orientation >= 5 && orientation <= 8);
        const size_t dst_w = swap_wh ? raw_h : raw_w;
        const size_t dst_h = swap_wh ? raw_w : raw_h;

        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        if (!cs) {
            CGImageRelease(cg_img);
            return -6;
        }

        std::vector<uint8_t> rgba(dst_w * dst_h * 4U, 255U);
        const CGBitmapInfo bmi =
            static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrder32Big;
        CGContextRef ctx = CGBitmapContextCreate(
            rgba.data(), dst_w, dst_h, 8U, dst_w * 4U, cs, bmi);
        CGColorSpaceRelease(cs);
        if (!ctx) {
            CGImageRelease(cg_img);
            return -7;
        }

        // Fill solid WHITE (255, 255, 255, 255) and composite source-over (EXACT Qwen2VL/Qwen4 white background!)
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0.0, 0.0, double(dst_w), double(dst_h)));

        // Apply EXIF orientation transform (matching PIL.ImageOps.exif_transpose)
        CGAffineTransform xform = CGAffineTransformIdentity;
        switch (orientation) {
            case 2: // Flip horizontal
                xform = CGAffineTransformMake(-1.0, 0.0, 0.0, 1.0, double(dst_w), 0.0);
                break;
            case 3: // Rotate 180
                xform = CGAffineTransformMake(-1.0, 0.0, 0.0, -1.0, double(dst_w), double(dst_h));
                break;
            case 4: // Flip vertical
                xform = CGAffineTransformMake(1.0, 0.0, 0.0, -1.0, 0.0, double(dst_h));
                break;
            case 5: // Transpose (flip X + rotate 90 CCW)
                xform = CGAffineTransformMake(0.0, -1.0, -1.0, 0.0, double(dst_w), double(dst_h));
                break;
            case 6: // Rotate 90 CW (in CG Y-up coords: (x,y) -> (y, dst_h - x))
                xform = CGAffineTransformMake(0.0, -1.0, 1.0, 0.0, 0.0, double(dst_h));
                break;
            case 7: // Transverse
                xform = CGAffineTransformMake(0.0, 1.0, 1.0, 0.0, 0.0, 0.0);
                break;
            case 8: // Rotate 90 CCW
                xform = CGAffineTransformMake(0.0, 1.0, -1.0, 0.0, double(dst_w), 0.0);
                break;
            default:
                break;
        }
        CGContextConcatCTM(ctx, xform);
        CGContextSetBlendMode(ctx, kCGBlendModeNormal);
        CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
        CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, double(raw_w), double(raw_h)), cg_img);
        CGContextRelease(ctx);
        CGImageRelease(cg_img);

        out_rgb.resize(dst_w * dst_h * 3U);
        const size_t n_pix = dst_w * dst_h;
        for (size_t i = 0; i < n_pix; ++i) {
            out_rgb[i * 3U + 0U] = rgba[i * 4U + 0U];
            out_rgb[i * 3U + 1U] = rgba[i * 4U + 1U];
            out_rgb[i * 3U + 2U] = rgba[i * 4U + 2U];
        }
        out_w = static_cast<uint32_t>(dst_w);
        out_h = static_cast<uint32_t>(dst_h);
    }
    return 0;
}

static inline double sq4v_keys_cubic_weight(double x) {
    // Catmull-Rom / PIL bicubic filter (a = -0.5) matching PyTorch TorchvisionBackend
    // `tvF.resize(..., BICUBIC, antialias=True)` (`upsample_bicubic2d_aa` uses a = -0.5!).
    const double ax = std::fabs(x);
    if (ax < 1.0) {
        return (1.5 * ax - 2.5) * ax * ax + 1.0;
    }
    if (ax < 2.0) {
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    }
    return 0.0;
}

struct Sq4vResizeTapTable {
    std::vector<int32_t> xmin;
    std::vector<int32_t> ksize;
    std::vector<float>   weights;
    int32_t              max_ksize = 0;
};

static Sq4vResizeTapTable sq4v_build_bicubic_aa_table(uint32_t in_len, uint32_t out_len) {
    Sq4vResizeTapTable tbl;
    const double scale        = static_cast<double>(in_len) / static_cast<double>(out_len);
    const double filter_scale = (scale > 1.0) ? scale : 1.0;
    const double support      = 2.0 * filter_scale;
    const double inv_scale    = 1.0 / filter_scale;
    const int32_t max_k       = static_cast<int32_t>(std::ceil(support)) * 2 + 2;

    tbl.max_ksize = max_k;
    tbl.xmin.resize(out_len);
    tbl.ksize.resize(out_len);
    tbl.weights.assign(static_cast<size_t>(out_len) * static_cast<size_t>(max_k), 0.0f);

    for (uint32_t dst = 0U; dst < out_len; ++dst) {
        const double center = (static_cast<double>(dst) + 0.5) * scale;
        int32_t x0 = static_cast<int32_t>(std::floor(center - support + 0.5));
        int32_t x1 = static_cast<int32_t>(std::floor(center + support + 0.5));
        if (x0 < 0) x0 = 0;
        if (x1 > static_cast<int32_t>(in_len)) x1 = static_cast<int32_t>(in_len);
        if (x1 <= x0) {
            x0 = std::min<int32_t>(static_cast<int32_t>(in_len) - 1, std::max<int32_t>(0, x0));
            x1 = x0 + 1;
        }
        const int32_t ks = std::min<int32_t>(max_k, x1 - x0);
        tbl.xmin[dst]  = x0;
        tbl.ksize[dst] = ks;

        double sum_w = 0.0;
        float* w_dst = tbl.weights.data() + static_cast<size_t>(dst) * static_cast<size_t>(max_k);
        for (int32_t k = 0; k < ks; ++k) {
            const double dist = (static_cast<double>(x0 + k) + 0.5 - center) * inv_scale;
            const double w    = sq4v_keys_cubic_weight(dist);
            w_dst[k] = static_cast<float>(w);
            sum_w += w;
        }
        if (sum_w != 0.0) {
            const double inv_sum = 1.0 / sum_w;
            for (int32_t k = 0; k < ks; ++k) {
                w_dst[k] = static_cast<float>(static_cast<double>(w_dst[k]) * inv_sum);
            }
        }
    }
    return tbl;
}

static void sq4v_resize_rgb_bicubic_aa(
    const uint8_t*        src_rgb,
    uint32_t              src_w,
    uint32_t              src_h,
    uint32_t              dst_w,
    uint32_t              dst_h,
    std::vector<uint8_t>& out_rgb
) {
    out_rgb.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3U);
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(out_rgb.data(), src_rgb, out_rgb.size());
        return;
    }

    const Sq4vResizeTapTable h_tbl = sq4v_build_bicubic_aa_table(src_w, dst_w);
    const Sq4vResizeTapTable v_tbl = sq4v_build_bicubic_aa_table(src_h, dst_h);

    // Pass 1: Horizontal [src_h, src_w, 3] u8 -> [src_h, dst_w, 3] f32
    std::vector<float> horiz(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3U);
    for (uint32_t y = 0U; y < src_h; ++y) {
        const uint8_t* src_row = src_rgb + static_cast<size_t>(y) * static_cast<size_t>(src_w) * 3U;
        float*         dst_row = horiz.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 3U;
        for (uint32_t x = 0U; x < dst_w; ++x) {
            const int32_t x0 = h_tbl.xmin[x];
            const int32_t ks = h_tbl.ksize[x];
            const float*  wt = h_tbl.weights.data() + static_cast<size_t>(x) * static_cast<size_t>(h_tbl.max_ksize);
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t k = 0; k < ks; ++k) {
                const float w = wt[k];
                const uint8_t* p = src_row + static_cast<size_t>(x0 + k) * 3U;
                r += w * static_cast<float>(p[0]);
                g += w * static_cast<float>(p[1]);
                b += w * static_cast<float>(p[2]);
            }
            dst_row[x * 3U + 0U] = r;
            dst_row[x * 3U + 1U] = g;
            dst_row[x * 3U + 2U] = b;
        }
    }

    // Pass 2: Vertical [src_h, dst_w, 3] f32 -> [dst_h, dst_w, 3] u8 (round & clamp [0..255])
    const size_t row_stride = static_cast<size_t>(dst_w) * 3U;
    for (uint32_t y = 0U; y < dst_h; ++y) {
        const int32_t y0 = v_tbl.xmin[y];
        const int32_t ks = v_tbl.ksize[y];
        const float*  wt = v_tbl.weights.data() + static_cast<size_t>(y) * static_cast<size_t>(v_tbl.max_ksize);
        uint8_t* dst_row = out_rgb.data() + static_cast<size_t>(y) * row_stride;

        for (size_t col = 0U; col < row_stride; ++col) {
            float acc = 0.0f;
            for (int32_t k = 0; k < ks; ++k) {
                acc += wt[k] * horiz[static_cast<size_t>(y0 + k) * row_stride + col];
            }
            const long iv = std::lrint(acc);
            dst_row[col] = static_cast<uint8_t>(std::max<long>(0L, std::min<long>(255L, iv)));
        }
    }
}

} // namespace

/* ============================================================================
 * 5. Public C / C++ / ObjC++ API Implementation
 * ============================================================================ */

extern "C" int strata_qwen4_vision_smart_resize(
    uint32_t  height,
    uint32_t  width,
    uint32_t  factor,
    uint32_t  min_pixels,
    uint32_t  max_pixels,
    uint32_t* out_h,
    uint32_t* out_w
) {
    if (!out_h || !out_w || height == 0U || width == 0U || factor == 0U ||
        min_pixels == 0U || max_pixels < min_pixels) {
        return -1;
    }
    const double mx = static_cast<double>(std::max(height, width));
    const double mn = static_cast<double>(std::min(height, width));
    if (mx / mn > 200.0) {
        return -2;
    }

    const double h_d = static_cast<double>(height);
    const double w_d = static_cast<double>(width);
    const double f_d = static_cast<double>(factor);

    // IEEE-754 round-half-to-even (banker's rounding), matching Python `round()` verbatim!
    int64_t h_bar = static_cast<int64_t>(std::llrint(h_d / f_d)) * static_cast<int64_t>(factor);
    int64_t w_bar = static_cast<int64_t>(std::llrint(w_d / f_d)) * static_cast<int64_t>(factor);

    if (h_bar * w_bar > static_cast<int64_t>(max_pixels)) {
        const double beta = std::sqrt((h_d * w_d) / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(
            static_cast<int64_t>(factor),
            static_cast<int64_t>(std::floor(h_d / beta / f_d)) * static_cast<int64_t>(factor));
        w_bar = std::max<int64_t>(
            static_cast<int64_t>(factor),
            static_cast<int64_t>(std::floor(w_d / beta / f_d)) * static_cast<int64_t>(factor));
    } else if (h_bar * w_bar < static_cast<int64_t>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (h_d * w_d));
        h_bar = static_cast<int64_t>(std::ceil(h_d * beta / f_d)) * static_cast<int64_t>(factor);
        w_bar = static_cast<int64_t>(std::ceil(w_d * beta / f_d)) * static_cast<int64_t>(factor);
    }

    if (h_bar <= 0 || w_bar <= 0) return -3;
    *out_h = static_cast<uint32_t>(h_bar);
    *out_w = static_cast<uint32_t>(w_bar);
    return 0;
}

extern "C" int strata_qwen4_vision_convert_hf(
    const char*                    hf_dir,
    const char*                    out_path,
    StrataQwen4VisionConvertStats* stats_out
) {
    if (stats_out) std::memset(stats_out, 0, sizeof(*stats_out));
    if (!hf_dir || !out_path || hf_dir[0] == '\0' || out_path[0] == '\0') {
        return -1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::string hf_root(hf_dir);

    StrataQwen4VisionConfig cfg{};
    if (!sq4v_parse_vision_config(hf_root, cfg)) {
        std::fprintf(stderr, "[strata_qwen4_vision] Failed to parse vision_config in %s/config.json\n", hf_dir);
        return -2;
    }
    if (cfg.depth == 0U || cfg.depth > STRATA_QWEN4_VISION_MAX_DEPTH) {
        std::fprintf(stderr, "[strata_qwen4_vision] Unsupported depth=%u\n", cfg.depth);
        return -3;
    }

    std::vector<std::string> shard_paths;
    if (!sq4v_collect_visual_shards(hf_root, shard_paths)) {
        std::fprintf(stderr, "[strata_qwen4_vision] No visual safetensors shards found in %s\n", hf_dir);
        return -4;
    }

    std::unordered_map<std::string, Sq4vSrcTensor> index;
    for (const auto& sf : shard_paths) {
        sq4v_index_safetensors_file(sf, index);
    }
    if (index.empty()) {
        std::fprintf(stderr, "[strata_qwen4_vision] No `model.visual.*` tensors found in %s\n", hf_dir);
        return -5;
    }

    // Open temporary output file for atomic write + rename
    const std::string out_str(out_path);
    const std::string tmp_path = out_str + ".tmp." + std::to_string(::getpid());
    int out_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::fprintf(stderr, "[strata_qwen4_vision] Cannot create temp file %s (errno=%d)\n",
                     tmp_path.c_str(), errno);
        return -6;
    }

    StrataQwen4VisionHeader hdr{};
    hdr.magic          = STRATA_QWEN4_VISION_MAGIC_U64;
    hdr.format_version = STRATA_QWEN4_VISION_FORMAT_VERSION;
    hdr.header_bytes   = static_cast<uint32_t>(sizeof(StrataQwen4VisionHeader));
    hdr.cfg            = cfg;

    uint64_t cursor        = STRATA_QWEN4_VISION_HEADER_PADDED_BYTES;
    uint64_t nan_inf_count = 0ULL;
    uint64_t total_params  = 0ULL;
    uint32_t written_cnt   = 0U;

    auto write_f32_slice = [&](const std::vector<float>& vals, uint32_t s0, uint32_t s1,
                               StrataQwen4VisionTensorSlice& dst) -> bool {
        cursor = sq4v_align_up_u64(cursor, STRATA_QWEN4_VISION_TENSOR_ALIGN);
        const uint64_t bytes = uint64_t(vals.size()) * sizeof(float);
        if (!sq4v_pwrite_all(out_fd, vals.data(), static_cast<size_t>(bytes), cursor)) return false;
        dst.offset     = cursor;
        dst.bytes      = bytes;
        dst.elem_count = static_cast<uint32_t>(vals.size());
        dst.dtype      = STRATA_QWEN4_VISION_DTYPE_F32;
        dst.shape0     = s0;
        dst.shape1     = s1;
        cursor        += bytes;
        total_params  += uint64_t(vals.size());
        ++written_cnt;
        return true;
    };

    auto write_f16_slice = [&](const std::vector<float>& vals, uint32_t s0, uint32_t s1,
                               StrataQwen4VisionTensorSlice& dst) -> bool {
        cursor = sq4v_align_up_u64(cursor, STRATA_QWEN4_VISION_TENSOR_ALIGN);
        std::vector<uint16_t> f16(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            f16[i] = sq4v_f32_to_f16(vals[i]);
        }
        const uint64_t bytes = uint64_t(f16.size()) * sizeof(uint16_t);
        if (!sq4v_pwrite_all(out_fd, f16.data(), static_cast<size_t>(bytes), cursor)) return false;
        dst.offset     = cursor;
        dst.bytes      = bytes;
        dst.elem_count = static_cast<uint32_t>(f16.size());
        dst.dtype      = STRATA_QWEN4_VISION_DTYPE_F16;
        dst.shape0     = s0;
        dst.shape1     = s1;
        cursor        += bytes;
        total_params  += uint64_t(vals.size());
        ++written_cnt;
        return true;
    };

    const uint32_t D         = cfg.hidden_size;
    const uint32_t MLP       = cfg.intermediate_size;
    const uint32_t PATCH_DIM = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
    const uint32_t N_POS     = cfg.num_position_embeddings;
    const uint32_t MERGED_D  = cfg.merge_size * cfg.merge_size * D;
    const uint32_t OUT_D     = cfg.out_hidden_size;

    std::vector<float> buf;
    bool ok = true;

    // 1. Patch Embedding & Learned 48x48 Pos Embed (3 tensors)
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.patch_embed.proj.weight", uint64_t(D) * PATCH_DIM, buf, nan_inf_count)
            && write_f16_slice(buf, D, PATCH_DIM, hdr.patch_embed_w);
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.patch_embed.proj.bias", D, buf, nan_inf_count)
            && write_f32_slice(buf, D, 1U, hdr.patch_embed_b);
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.pos_embed.weight", uint64_t(N_POS) * D, buf, nan_inf_count)
            && write_f32_slice(buf, N_POS, D, hdr.pos_embed_w);

    // 2. 27 ViT Encoder Blocks (27 * 12 = 324 tensors)
    for (uint32_t l = 0U; ok && l < cfg.depth; ++l) {
        const std::string pfx = "model.visual.blocks." + std::to_string(l) + ".";
        StrataQwen4VisionLayerDesc& ld = hdr.layers[l];

        ok = ok && sq4v_load_tensor_f32(index, pfx + "norm1.weight", D, buf, nan_inf_count)
                && write_f32_slice(buf, D, 1U, ld.norm1_w);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "norm1.bias", D, buf, nan_inf_count)
                && write_f32_slice(buf, D, 1U, ld.norm1_b);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "attn.qkv.weight", 3ULL * D * D, buf, nan_inf_count)
                && write_f16_slice(buf, 3U * D, D, ld.qkv_w);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "attn.qkv.bias", 3ULL * D, buf, nan_inf_count)
                && write_f32_slice(buf, 3U * D, 1U, ld.qkv_b);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "attn.proj.weight", uint64_t(D) * D, buf, nan_inf_count)
                && write_f16_slice(buf, D, D, ld.proj_w);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "attn.proj.bias", D, buf, nan_inf_count)
                && write_f32_slice(buf, D, 1U, ld.proj_b);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "norm2.weight", D, buf, nan_inf_count)
                && write_f32_slice(buf, D, 1U, ld.norm2_w);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "norm2.bias", D, buf, nan_inf_count)
                && write_f32_slice(buf, D, 1U, ld.norm2_b);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "mlp.linear_fc1.weight", uint64_t(MLP) * D, buf, nan_inf_count)
                && write_f16_slice(buf, MLP, D, ld.fc1_w);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "mlp.linear_fc1.bias", MLP, buf, nan_inf_count)
                && write_f32_slice(buf, MLP, 1U, ld.fc1_b);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "mlp.linear_fc2.weight", uint64_t(D) * MLP, buf, nan_inf_count)
                && write_f16_slice(buf, D, MLP, ld.fc2_w);
        ok = ok && sq4v_load_tensor_f32(index, pfx + "mlp.linear_fc2.bias", D, buf, nan_inf_count)
                && write_f32_slice(buf, D, 1U, ld.fc2_b);
    }

    // 3. PatchMerger (6 tensors -> total 333 tensors)
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.merger.norm.weight", D, buf, nan_inf_count)
            && write_f32_slice(buf, D, 1U, hdr.merger_norm_w);
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.merger.norm.bias", D, buf, nan_inf_count)
            && write_f32_slice(buf, D, 1U, hdr.merger_norm_b);
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.merger.linear_fc1.weight", uint64_t(MERGED_D) * MERGED_D, buf, nan_inf_count)
            && write_f16_slice(buf, MERGED_D, MERGED_D, hdr.merger_fc1_w);
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.merger.linear_fc1.bias", MERGED_D, buf, nan_inf_count)
            && write_f32_slice(buf, MERGED_D, 1U, hdr.merger_fc1_b);
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.merger.linear_fc2.weight", uint64_t(OUT_D) * MERGED_D, buf, nan_inf_count)
            && write_f16_slice(buf, OUT_D, MERGED_D, hdr.merger_fc2_w);
    ok = ok && sq4v_load_tensor_f32(index, "model.visual.merger.linear_fc2.bias", OUT_D, buf, nan_inf_count)
            && write_f32_slice(buf, OUT_D, 1U, hdr.merger_fc2_b);

    if (!ok || nan_inf_count > 0ULL) {
        std::fprintf(stderr, "[strata_qwen4_vision] Conversion failed (ok=%d, nan_inf=%llu)\n",
                     ok ? 1 : 0, static_cast<unsigned long long>(nan_inf_count));
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        return -7;
    }

    // Pad file size to 16 KiB Apple Silicon VM page boundary for zero-copy mmap
    const uint64_t total_file_bytes = sq4v_align_up_u64(cursor, STRATA_QWEN4_VISION_PAGE_BYTES);
    if (::ftruncate(out_fd, static_cast<off_t>(total_file_bytes)) != 0) {
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        return -8;
    }

    hdr.total_file_bytes = total_file_bytes;
    hdr.num_tensors      = written_cnt;

    std::vector<uint8_t> hdr_page(STRATA_QWEN4_VISION_HEADER_PADDED_BYTES, 0U);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    if (!sq4v_pwrite_all(out_fd, hdr_page.data(), hdr_page.size(), 0ULL)) {
        ::close(out_fd);
        ::unlink(tmp_path.c_str());
        return -9;
    }
    ::fsync(out_fd);
    ::close(out_fd);

    if (::rename(tmp_path.c_str(), out_str.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return -10;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats_out) {
        stats_out->num_source_tensors = static_cast<uint32_t>(index.size());
        stats_out->num_written_slices = written_cnt;
        stats_out->total_params       = total_params;
        stats_out->total_file_bytes   = total_file_bytes;
        stats_out->nan_inf_count      = nan_inf_count;
        stats_out->elapsed_ms         = ms;
    }
    std::fprintf(stderr,
                 "[strata_qwen4_vision] Converted %zu HF tensors -> %u slices in %s (%.2f MiB, 0 NaN/Inf, %.1f ms)\n",
                 index.size(), written_cnt, out_path,
                 double(total_file_bytes) / (1024.0 * 1024.0), ms);
    return 0;
}

extern "C" int strata_qwen4_vision_resolve_path(
    const char* bundle_dir,
    char*       out_path,
    size_t      out_cap
) {
    if (!out_path || out_cap == 0U) return 0;
    out_path[0] = '\0';

    std::vector<std::string> candidates;
    if (bundle_dir && bundle_dir[0] != '\0') {
        std::string b(bundle_dir);
        while (b.size() > 1U && b.back() == '/') b.pop_back();
        candidates.push_back(b);
        candidates.push_back(b + "/" + STRATA_QWEN4_VISION_FILENAME);
        const size_t slash = b.find_last_of('/');
        if (slash != std::string::npos) {
            candidates.push_back(b.substr(0, slash) + "/" + STRATA_QWEN4_VISION_FILENAME);
        }
    }
    if (const char* env_p = std::getenv("STRATA_QWEN4_VISION_PATH"); env_p && env_p[0] != '\0') {
        candidates.push_back(std::string(env_p));
    }
    candidates.push_back(STRATA_QWEN4_VISION_DEFAULT_FAST_PATH);

    for (const auto& cand : candidates) {
        if (sq4v_validate_sidecar_magic(cand.c_str())) {
            if (cand.size() + 1U > out_cap) return 0;
            std::memcpy(out_path, cand.c_str(), cand.size() + 1U);
            return 1;
        }
    }
    return 0;
}

extern "C" int strata_qwen4_vision_open(
    const char*               path,
    StrataQwen4VisionBundle** bundle_out
) {
    if (!bundle_out) return -1;
    *bundle_out = nullptr;
    if (!path || path[0] == '\0') return -1;

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[strata_qwen4_vision] Cannot open %s (errno=%d)\n", path, errno);
        return -2;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(STRATA_QWEN4_VISION_HEADER_PADDED_BYTES)) {
        ::close(fd);
        return -3;
    }
    const size_t file_bytes = static_cast<size_t>(st.st_size);
    void* base = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        ::close(fd);
        std::fprintf(stderr, "[strata_qwen4_vision] mmap failed for %s\n", path);
        return -4;
    }
    ::madvise(base, file_bytes, MADV_WILLNEED);

    StrataQwen4VisionHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    if (!sq4v_validate_header(hdr, file_bytes)) {
        ::munmap(base, file_bytes);
        ::close(fd);
        std::fprintf(stderr, "[strata_qwen4_vision] Invalid sidecar header in %s\n", path);
        return -5;
    }

    StrataQwen4VisionBundle* b = new StrataQwen4VisionBundle();
    b->mmap_base = base;
    b->mmap_size = file_bytes;
    b->mmap_fd   = fd;
    b->hdr       = hdr;
    std::snprintf(b->path, sizeof(b->path), "%s", path);
    *bundle_out = b;
    return 0;
}

extern "C" void strata_qwen4_vision_close(StrataQwen4VisionBundle* bundle) {
    sq4v_bundle_release(bundle);
}

extern "C" const StrataQwen4VisionConfig* strata_qwen4_vision_bundle_config(
    const StrataQwen4VisionBundle* bundle
) {
    return bundle ? &bundle->hdr.cfg : nullptr;
}

extern "C" uint64_t strata_qwen4_vision_bundle_bytes(
    const StrataQwen4VisionBundle* bundle
) {
    return bundle ? bundle->hdr.total_file_bytes : 0ULL;
}

StrataQwen4VisionGpuEngine* strata_qwen4_vision_gpu_create_on_device(
    id<MTLDevice>                  dev_or_null,
    const StrataQwen4VisionBundle* bundle
) {
    if (!bundle || !bundle->mmap_base || bundle->mmap_size == 0U) return nullptr;

    @autoreleasepool {
        id<MTLDevice> dev = dev_or_null ? dev_or_null : MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return nullptr;

        const std::string msl_path = sq4v_resolve_repo_path(
            "../gpu/strata_qwen4_vision_kernels.metal",
            "src/gpu/strata_qwen4_vision_kernels.metal");
        const std::string hdr_path = sq4v_resolve_repo_path(
            "../../include/strata_qwen4_vision.h",
            "include/strata_qwen4_vision.h");
        std::string msl_src = strata_load_shader_asset("strata_qwen4_vision_kernels.metal", msl_path);
        std::string hdr_src = strata_load_shader_asset("strata_qwen4_vision.h", hdr_path);
        if (msl_src.empty() || hdr_src.empty()) {
            std::fprintf(stderr, "[strata_qwen4_vision] Failed to read MSL (%s) or header (%s)\n",
                         msl_path.c_str(), hdr_path.c_str());
            return nullptr;
        }
        const std::string marker = "// @@STRATA_QWEN4_VISION_HEADER@@";
        const size_t pos = msl_src.find(marker);
        if (pos != std::string::npos) {
            msl_src.replace(pos, marker.size(), hdr_src);
        }

        NSString* msl_ns = [NSString stringWithUTF8String:msl_src.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        bool compiled_m4 = false;
        if (@available(macOS 27.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_1;
            compiled_m4 = true;
        } else if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
            compiled_m4 = true;
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl_ns options:opts error:&err];
        if (!lib && compiled_m4) {
            if (@available(macOS 26.0, *)) {
                err = nil;
                opts.languageVersion = MTLLanguageVersion4_0;
                lib = [dev newLibraryWithSource:msl_ns options:opts error:&err];
            }
        }
        if (!lib) {
            std::fprintf(stderr, "[strata_qwen4_vision] Metal shader compile failed:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return nullptr;
        }
        if (err) {
            std::fprintf(stderr, "[strata_qwen4_vision] Metal shader warnings:\n%s\n",
                         [[err localizedDescription] UTF8String]);
        }

        StrataQwen4VisionGpuEngine* eng = new StrataQwen4VisionGpuEngine();
        sq4v_bundle_retain(bundle);
        eng->bundle     = bundle;
        eng->device     = dev;
        eng->queue      = queue;
        eng->library    = lib;
        eng->has_nax    = compiled_m4;
        eng->max_pixels = bundle->hdr.cfg.longest_edge;

        const char* dev_utf8 = [[dev name] UTF8String];
        std::snprintf(eng->device_name, sizeof(eng->device_name), "%s", dev_utf8 ? dev_utf8 : "Apple Silicon");

        std::vector<Sq4vPsoSpec> specs;
        if (compiled_m4) {
            specs.push_back(Sq4vPsoSpec{&eng->pso_gemm_64x128,    "sq4v_f16_gemm_nax_64x128_sg4"});
            specs.push_back(Sq4vPsoSpec{&eng->pso_gemm_32x64,     "sq4v_f16_gemm_nax_32x64_sg2"});
            specs.push_back(Sq4vPsoSpec{&eng->pso_flash_attn_nax, "sq4v_flash_attn_hd72_nax"});
        }
        specs.push_back(Sq4vPsoSpec{&eng->pso_gemm_fallback,   "sq4v_f16_gemm_fallback"});
        specs.push_back(Sq4vPsoSpec{&eng->pso_add_pos_ln,      "sq4v_add_pos_embed_ln"});
        specs.push_back(Sq4vPsoSpec{&eng->pso_layernorm_f16,   "sq4v_layernorm_f32_to_f16"});
        specs.push_back(Sq4vPsoSpec{&eng->pso_qkv_split_rope,  "sq4v_qkv_split_rope_f16"});
        specs.push_back(Sq4vPsoSpec{&eng->pso_flash_attn_hd72, "sq4v_flash_attn_hd72"});
        specs.push_back(Sq4vPsoSpec{&eng->pso_res_add_ln,      "sq4v_res_add_ln"});

        StrataMetalPsoCache* pso_cache = strata_metal_cache_open_with_opts(
            dev, lib, "qwen4_vis", msl_src.data(), msl_src.size(), opts);
        if (!pso_cache) {
            strata_qwen4_vision_gpu_destroy(eng);
            return nullptr;
        }

        std::atomic<bool> pso_ok{true};
        std::atomic<bool>* pso_ok_ptr = &pso_ok;
        const Sq4vPsoSpec* specs_ptr  = specs.data();
        const size_t       num_specs  = specs.size();
        dispatch_apply(num_specs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            @autoreleasepool {
                NSError* p_err = nil;
                id<MTLComputePipelineState> pso = strata_metal_cache_make_pso(
                    pso_cache, specs_ptr[idx].name, nil, &p_err);
                if (!pso) {
                    std::fprintf(stderr, "[strata_qwen4_vision] PSO failed for `%s`: %s\n",
                                 specs_ptr[idx].name,
                                 p_err ? [[p_err localizedDescription] UTF8String] : "unknown");
                    pso_ok_ptr->store(false, std::memory_order_relaxed);
                } else {
                    *(specs_ptr[idx].dst) = pso;
                }
            }
        });
        strata_metal_cache_finish(pso_cache);
        eng->metal_cache_hit  = pso_cache->cache_hit ? 1U : 0U;
        eng->spill_risk_count = pso_cache->spill_risk_count;
        eng->pso_load_ms      = pso_cache->elapsed_ms;
        strata_metal_cache_destroy(pso_cache);

        if (!pso_ok.load(std::memory_order_relaxed)) {
            strata_qwen4_vision_gpu_destroy(eng);
            return nullptr;
        }

        // Zero-Copy 16 KiB-Aligned UMA Weight Buffer
        const size_t aligned_len = static_cast<size_t>(
            sq4v_align_up_u64(bundle->mmap_size, STRATA_QWEN4_VISION_PAGE_BYTES));
        eng->b_uma = [dev newBufferWithBytesNoCopy:bundle->mmap_base
                                            length:aligned_len
                                           options:MTLResourceStorageModeShared
                                       deallocator:nil];
        if (!eng->b_uma) {
            std::fprintf(stderr, "[strata_qwen4_vision] Failed to create zero-copy UMA buffer (%zu B)\n", aligned_len);
            strata_qwen4_vision_gpu_destroy(eng);
            return nullptr;
        }

        eng->ready = 1U;
        return eng;
    }
}

extern "C" StrataQwen4VisionGpuEngine* strata_qwen4_vision_gpu_create(
    const StrataQwen4VisionBundle* bundle
) {
    return strata_qwen4_vision_gpu_create_on_device(nil, bundle);
}

extern "C" void strata_qwen4_vision_gpu_destroy(StrataQwen4VisionGpuEngine* eng) {
    if (!eng) return;
    @autoreleasepool {
        eng->b_uma = nil;
        const StrataQwen4VisionBundle* b = eng->bundle;
        eng->bundle = nullptr;
        delete eng;
        sq4v_bundle_release(b);
    }
}

extern "C" uint64_t strata_qwen4_vision_gpu_bytes(const StrataQwen4VisionGpuEngine* eng) {
    if (!eng || !eng->bundle) return 0ULL;
    return uint64_t(eng->bundle->mmap_size) + eng->scratch_bytes;
}

extern "C" int strata_qwen4_vision_gpu_get_info(
    const StrataQwen4VisionGpuEngine* eng,
    StrataQwen4VisionInfo*            out_info
) {
    if (!out_info) return -1;
    std::memset(out_info, 0, sizeof(*out_info));
    if (!eng || !eng->bundle) return -2;

    const auto& cfg = eng->bundle->hdr.cfg;
    out_info->ready               = eng->ready;
    out_info->metal_cache_hit     = eng->metal_cache_hit;
    out_info->spill_risk_count    = eng->spill_risk_count;
    out_info->pso_load_ms         = eng->pso_load_ms;
    out_info->file_bytes          = eng->bundle->hdr.total_file_bytes;
    out_info->depth               = cfg.depth;
    out_info->hidden_size         = cfg.hidden_size;
    out_info->num_heads           = cfg.num_heads;
    out_info->head_dim            = cfg.head_dim;
    out_info->intermediate_size   = cfg.intermediate_size;
    out_info->out_hidden_size     = cfg.out_hidden_size;
    out_info->shortest_edge       = cfg.shortest_edge;
    out_info->longest_edge        = eng->max_pixels;
    out_info->last_preprocess_ms  = eng->last_preprocess_ms;
    out_info->last_gpu_ms         = eng->last_gpu_ms;
    out_info->last_num_vis_tokens = eng->last_num_vis_tokens;
    out_info->last_grid_h         = eng->last_grid_h;
    out_info->last_grid_w         = eng->last_grid_w;
    std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", eng->device_name);
    std::snprintf(out_info->vision_path, sizeof(out_info->vision_path), "%s", eng->bundle->path);
    return 0;
}

extern "C" void strata_qwen4_vision_gpu_set_max_pixels(
    StrataQwen4VisionGpuEngine* eng,
    uint32_t                    max_pixels
) {
    if (!eng || !eng->bundle) return;
    std::lock_guard<std::mutex> lk(eng->encode_mu);
    eng->max_pixels = (max_pixels > 0U) ? max_pixels : eng->bundle->hdr.cfg.longest_edge;
}

extern "C" void strata_qwen4_vision_free_encoded(StrataQwen4VisionEncodedImage* img) {
    if (!img) return;
    std::free(img->embeddings_f32);
    std::memset(img, 0, sizeof(*img));
}

int strata_qwen4_vision_decode_base64(
    const char*           b64_or_data_uri,
    size_t                len,
    std::vector<uint8_t>* out_bytes
) {
    if (!b64_or_data_uri || !out_bytes) return -1;
    out_bytes->clear();

    const char* p   = b64_or_data_uri;
    const char* end = p + len;

    if (len >= 5U && std::memcmp(p, "data:", 5U) == 0) {
        const char* comma = static_cast<const char*>(std::memchr(p, ',', len));
        if (!comma) return -2;
        p = comma + 1;
    }

    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    out_bytes->reserve((static_cast<size_t>(end - p) * 3U) / 4U + 4U);
    uint32_t acc = 0U;
    int bits = 0;
    for (; p < end; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') break;
        const int8_t v = kDec[ch];
        if (v < 0) {
            out_bytes->clear();
            return -3;
        }
        acc = (acc << 6U) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out_bytes->push_back(static_cast<uint8_t>((acc >> bits) & 0xFFU));
        }
    }
    return out_bytes->empty() ? -4 : 0;
}

extern "C" int strata_qwen4_vision_encode_rgb_u8(
    StrataQwen4VisionGpuEngine*    eng,
    const uint8_t*                 rgb_u8,
    uint32_t                       width,
    uint32_t                       height,
    StrataQwen4VisionEncodedImage* out
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!eng || !eng->ready || !eng->bundle || !rgb_u8 || width == 0U || height == 0U) {
        return -1;
    }

    std::lock_guard<std::mutex> lk(eng->encode_mu);
    const auto t_pre0 = std::chrono::steady_clock::now();

    const auto& hdr        = eng->bundle->hdr;
    const auto& cfg        = hdr.cfg;
    const uint32_t patch   = cfg.patch_size;          // 16
    const uint32_t merge   = cfg.merge_size;          // 2
    const uint32_t factor  = patch * merge;           // 32
    const uint32_t D       = cfg.hidden_size;         // 1152
    const uint32_t MLP     = cfg.intermediate_size;   // 4304
    const uint32_t OUT_D   = cfg.out_hidden_size;     // 2048
    const uint32_t MERGED_D = merge * merge * D;      // 4608
    const uint32_t PATCH_DIM = cfg.in_channels * cfg.temporal_patch_size * patch * patch; // 1536

    uint32_t resized_h = 0U, resized_w = 0U;
    const uint32_t active_max_px = std::max(cfg.shortest_edge, eng->max_pixels);
    const int sr_rc = strata_qwen4_vision_smart_resize(
        height, width, factor, cfg.shortest_edge, active_max_px, &resized_h, &resized_w);
    if (sr_rc != 0) {
        std::fprintf(stderr, "[strata_qwen4_vision] smart_resize failed for %ux%u (rc=%d)\n",
                     width, height, sr_rc);
        return -2;
    }

    std::vector<uint8_t> resized_rgb;
    sq4v_resize_rgb_bicubic_aa(rgb_u8, width, height, resized_w, resized_h, resized_rgb);

    const uint32_t grid_h   = resized_h / patch;
    const uint32_t grid_w   = resized_w / patch;
    const uint32_t merged_h = grid_h / merge;
    const uint32_t merged_w = grid_w / merge;
    const uint32_t n_vis    = merged_h * merged_w;
    const uint32_t S        = grid_h * grid_w; // == 4 * n_vis

    const uint32_t s_padded     = (S >= 64U)     ? sq4v_align_up_u32(S, 64U)     : sq4v_align_up_u32(S, 32U);
    const uint32_t n_vis_padded = (n_vis >= 64U) ? sq4v_align_up_u32(n_vis, 64U) : sq4v_align_up_u32(n_vis, 32U);

    @autoreleasepool {
        if (!sq4v_ensure_scratch(eng, s_padded, n_vis_padded)) {
            return -3;
        }

        // Pack normalized `[C=3, T=2, py=16, px=16]` (`1536` F16) patches in 2x2 merge-block order
        uint16_t lut_u8_to_h16[256];
        for (int v = 0; v < 256; ++v) {
            lut_u8_to_h16[v] = sq4v_f32_to_f16((static_cast<float>(v) - 127.5f) / 127.5f);
        }

        uint16_t* dst_patches = static_cast<uint16_t*>([eng->b_patches_f16 contents]);
        const uint32_t plane_elems = patch * patch; // 256
        for (uint32_t p = 0U; p < S; ++p) {
            const uint32_t merge_idx = p >> 2U;
            const uint32_t sub_idx   = p & 3U;
            const uint32_t block_row = merge_idx / merged_w;
            const uint32_t block_col = merge_idx - block_row * merged_w;
            const uint32_t in_row    = sub_idx >> 1U;
            const uint32_t in_col    = sub_idx & 1U;
            const uint32_t patch_y0  = (block_row * 2U + in_row) * patch;
            const uint32_t patch_x0  = (block_col * 2U + in_col) * patch;

            uint16_t* row_out = dst_patches + static_cast<size_t>(p) * PATCH_DIM;
            for (uint32_t py = 0U; py < patch; ++py) {
                const uint8_t* src_line = resized_rgb.data()
                    + (static_cast<size_t>(patch_y0 + py) * resized_w + patch_x0) * 3U;
                const uint32_t row_off = py * patch;
                for (uint32_t px = 0U; px < patch; ++px) {
                    const uint16_t r_h = lut_u8_to_h16[src_line[px * 3U + 0U]];
                    const uint16_t g_h = lut_u8_to_h16[src_line[px * 3U + 1U]];
                    const uint16_t b_h = lut_u8_to_h16[src_line[px * 3U + 2U]];
                    const uint32_t idx = row_off + px;
                    // Feature index: (((c * 2 + t) * 16 + py) * 16 + px); static image duplicates t=0 & t=1
                    row_out[0U * plane_elems + idx] = r_h;
                    row_out[1U * plane_elems + idx] = r_h;
                    row_out[2U * plane_elems + idx] = g_h;
                    row_out[3U * plane_elems + idx] = g_h;
                    row_out[4U * plane_elems + idx] = b_h;
                    row_out[5U * plane_elems + idx] = b_h;
                }
            }
        }
        if (s_padded > S) {
            std::memset(dst_patches + static_cast<size_t>(S) * PATCH_DIM, 0,
                        static_cast<size_t>(s_padded - S) * PATCH_DIM * sizeof(uint16_t));
        }

        const auto t_gpu0 = std::chrono::steady_clock::now();
        const double preprocess_ms = std::chrono::duration<double, std::milli>(t_gpu0 - t_pre0).count();

        // Encode entire 27-layer ViT + PatchMerger in ONE Metal CommandBuffer
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Patch embedding linear (`[S, 1536] @ [1152, 1536]^T + bias -> [S, 1152]` F32)
        sq4v_encode_gemm(eng, enc,
                         hdr.patch_embed_w.offset, eng->b_patches_f16,
                         hdr.patch_embed_b.offset, true, STRATA_QWEN4_VISION_ACT_NONE, false,
                         nil, eng->b_patch_emb_f32,
                         S, s_padded, D, PATCH_DIM);

        // 2. Add learned 48x48 bilinear (align_corners=True) pos_embed in FP32 + fused Block 0 `norm1`
        {
            Sq4vPosEmbedLnParams ep{};
            ep.S             = S;
            ep.S_padded      = s_padded;
            ep.D             = D;
            ep.grid_h        = grid_h;
            ep.grid_w        = grid_w;
            ep.pos_grid_size = cfg.pos_embed_grid_size;
            ep.do_ln         = 1U;
            ep.ln_eps        = cfg.ln_eps;

            [enc setComputePipelineState:eng->pso_add_pos_ln];
            [enc setBuffer:eng->b_patch_emb_f32 offset:0 atIndex:0];
            [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(hdr.pos_embed_w.offset)       atIndex:1];
            [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(hdr.layers[0].norm1_w.offset) atIndex:2];
            [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(hdr.layers[0].norm1_b.offset) atIndex:3];
            [enc setBuffer:eng->b_x_f32    offset:0 atIndex:4];
            [enc setBuffer:eng->b_x_ln_f16 offset:0 atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(s_padded, 1U, 1U)
                threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        }

        // 3. 27 ViT Encoder Blocks
        for (uint32_t l = 0U; l < cfg.depth; ++l) {
            const StrataQwen4VisionLayerDesc& ld = hdr.layers[l];

            // QKV projection: `[S, 1152] @ [3456, 1152]^T + qkv_b -> b_qkv_f32 [S, 3456]`
            sq4v_encode_gemm(eng, enc,
                             ld.qkv_w.offset, eng->b_x_ln_f16,
                             ld.qkv_b.offset, true, STRATA_QWEN4_VISION_ACT_NONE, false,
                             nil, eng->b_qkv_f32,
                             S, s_padded, 3U * D, D);

            // Split `[S, 3, 16, 72]` + 2D Axial NeoX RoPE (FP32) -> `[16, S_padded, 80]` F16
            {
                Sq4vQkvRopeParams rp{};
                rp.S               = S;
                rp.S_padded        = s_padded;
                rp.D               = D;
                rp.num_heads       = cfg.num_heads;
                rp.head_dim        = cfg.head_dim;
                rp.head_dim_padded = SQ4V_ATTN_HD_PAD;
                rp.merged_w        = merged_w;
                rp.rope_theta      = cfg.rope_theta;

                const uint32_t total_pairs = cfg.num_heads * (SQ4V_ATTN_HD_PAD / 2U); // 16 * 40 = 640
                [enc setComputePipelineState:eng->pso_qkv_split_rope];
                [enc setBuffer:eng->b_qkv_f32 offset:0 atIndex:0];
                [enc setBuffer:eng->b_q_f16   offset:0 atIndex:1];
                [enc setBuffer:eng->b_k_f16   offset:0 atIndex:2];
                [enc setBuffer:eng->b_v_f16   offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(total_pairs, s_padded, 1U)
               threadsPerThreadgroup:MTLSizeMake(64U, 2U, 1U)];
            }

            // Full bidirectional FlashAttention (`scale = 1 / sqrt(72)`) -> `b_attn_out_f16 [S_padded, 1152]`
            {
                Sq4vAttnParams ap{};
                ap.S               = S;
                ap.S_padded        = s_padded;
                ap.num_heads       = cfg.num_heads;
                ap.head_dim        = cfg.head_dim;
                ap.head_dim_padded = SQ4V_ATTN_HD_PAD;
                ap.scale           = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

                if (eng->has_nax && eng->pso_flash_attn_nax != nil && ((s_padded % 32U) == 0U)) {
                    const uint32_t q_tgs = (s_padded + 63U) / 64U;
                    [enc setComputePipelineState:eng->pso_flash_attn_nax];
                    [enc setBuffer:eng->b_q_f16        offset:0 atIndex:0];
                    [enc setBuffer:eng->b_k_f16        offset:0 atIndex:1];
                    [enc setBuffer:eng->b_v_f16        offset:0 atIndex:2];
                    [enc setBuffer:eng->b_attn_out_f16 offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(q_tgs, cfg.num_heads, 1U)
                        threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
                } else {
                    const uint32_t q_tgs = (s_padded + 3U) / 4U;
                    [enc setComputePipelineState:eng->pso_flash_attn_hd72];
                    [enc setBuffer:eng->b_q_f16        offset:0 atIndex:0];
                    [enc setBuffer:eng->b_k_f16        offset:0 atIndex:1];
                    [enc setBuffer:eng->b_v_f16        offset:0 atIndex:2];
                    [enc setBuffer:eng->b_attn_out_f16 offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(q_tgs, cfg.num_heads, 1U)
                        threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
                }
            }

            // Attention output projection: `[S, 1152] @ [1152, 1152]^T + proj_b -> b_tmp_f32`
            sq4v_encode_gemm(eng, enc,
                             ld.proj_w.offset, eng->b_attn_out_f16,
                             ld.proj_b.offset, true, STRATA_QWEN4_VISION_ACT_NONE, false,
                             nil, eng->b_tmp_f32,
                             S, s_padded, D, D);

            // Fused FP32 residual add + `norm2` -> `b_x_ln_f16`
            {
                Sq4vResLnParams rlp{};
                rlp.S        = S;
                rlp.S_padded = s_padded;
                rlp.D        = D;
                rlp.do_ln    = 1U;
                rlp.ln_eps   = cfg.ln_eps;

                [enc setComputePipelineState:eng->pso_res_add_ln];
                [enc setBuffer:eng->b_x_f32   offset:0 atIndex:0];
                [enc setBuffer:eng->b_tmp_f32 offset:0 atIndex:1];
                [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(ld.norm2_w.offset) atIndex:2];
                [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(ld.norm2_b.offset) atIndex:3];
                [enc setBuffer:eng->b_x_ln_f16 offset:0 atIndex:4];
                [enc setBytes:&rlp length:sizeof(rlp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(s_padded, 1U, 1U)
                    threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
            }

            // MLP fc1 (`1152 -> 4304`) + bias + `gelu_pytorch_tanh` -> `b_mlp_f16 [S_padded, 4304]`
            sq4v_encode_gemm(eng, enc,
                             ld.fc1_w.offset, eng->b_x_ln_f16,
                             ld.fc1_b.offset, true, STRATA_QWEN4_VISION_ACT_GELU_TANH, true,
                             eng->b_mlp_f16, nil,
                             S, s_padded, MLP, D);

            // MLP fc2 (`4304 -> 1152`) + bias -> `b_tmp_f32 [S_padded, 1152]`
            sq4v_encode_gemm(eng, enc,
                             ld.fc2_w.offset, eng->b_mlp_f16,
                             ld.fc2_b.offset, true, STRATA_QWEN4_VISION_ACT_NONE, false,
                             nil, eng->b_tmp_f32,
                             S, s_padded, D, MLP);

            // Fused FP32 residual add (+ next layer's `norm1` if l + 1 < depth)
            {
                const bool has_next = (l + 1U < cfg.depth);
                Sq4vResLnParams rlp{};
                rlp.S        = S;
                rlp.S_padded = s_padded;
                rlp.D        = D;
                rlp.do_ln    = has_next ? 1U : 0U;
                rlp.ln_eps   = cfg.ln_eps;

                const uint64_t next_w = has_next ? hdr.layers[l + 1U].norm1_w.offset : ld.norm1_w.offset;
                const uint64_t next_b = has_next ? hdr.layers[l + 1U].norm1_b.offset : ld.norm1_b.offset;

                [enc setComputePipelineState:eng->pso_res_add_ln];
                [enc setBuffer:eng->b_x_f32   offset:0 atIndex:0];
                [enc setBuffer:eng->b_tmp_f32 offset:0 atIndex:1];
                [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(next_w) atIndex:2];
                [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(next_b) atIndex:3];
                [enc setBuffer:eng->b_x_ln_f16 offset:0 atIndex:4];
                [enc setBytes:&rlp length:sizeof(rlp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(s_padded, 1U, 1U)
                    threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
            }
        }

        // 4. PatchMerger: pre-concat `merger.norm` (`LayerNorm(1152, eps=1e-6)`) directly into
        //    `b_merged_f16` (`[4 * n_vis_padded, 1152]` == `[n_vis_padded, 4608]` zero-copy 2x2 concat!)
        {
            const uint32_t merged_patch_rows_padded = n_vis_padded * merge * merge;
            Sq4vLayerNormParams lp{};
            lp.S        = S;
            lp.S_padded = merged_patch_rows_padded;
            lp.D        = D;
            lp.eps      = cfg.ln_eps;

            [enc setComputePipelineState:eng->pso_layernorm_f16];
            [enc setBuffer:eng->b_x_f32 offset:0 atIndex:0];
            [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(hdr.merger_norm_w.offset) atIndex:1];
            [enc setBuffer:eng->b_uma offset:static_cast<NSUInteger>(hdr.merger_norm_b.offset) atIndex:2];
            [enc setBuffer:eng->b_merged_f16 offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(merged_patch_rows_padded, 1U, 1U)
                threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        }

        // 5. PatchMerger fc1 (`4608 -> 4608`) + bias + EXACT erf `nn.GELU()` -> `b_proj_mid_f16`
        sq4v_encode_gemm(eng, enc,
                         hdr.merger_fc1_w.offset, eng->b_merged_f16,
                         hdr.merger_fc1_b.offset, true, STRATA_QWEN4_VISION_ACT_GELU_ERF, true,
                         eng->b_proj_mid_f16, nil,
                         n_vis, n_vis_padded, MERGED_D, MERGED_D);

        // 6. PatchMerger fc2 (`4608 -> 2048`) + bias -> `b_out_f32 [n_vis, 2048]` FP32
        sq4v_encode_gemm(eng, enc,
                         hdr.merger_fc2_w.offset, eng->b_proj_mid_f16,
                         hdr.merger_fc2_b.offset, true, STRATA_QWEN4_VISION_ACT_NONE, false,
                         nil, eng->b_out_f32,
                         n_vis, n_vis_padded, OUT_D, MERGED_D);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* cb_err = [cb error];
            std::fprintf(stderr, "[strata_qwen4_vision] CommandBuffer failed: %s\n",
                         cb_err ? [[cb_err localizedDescription] UTF8String] : "unknown");
            return -4;
        }

        const double gpu_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_gpu0).count();

        const size_t total_out = static_cast<size_t>(n_vis) * static_cast<size_t>(OUT_D);
        float* emb_out = static_cast<float*>(std::malloc(total_out * sizeof(float)));
        if (!emb_out) return -5;
        std::memcpy(emb_out, [eng->b_out_f32 contents], total_out * sizeof(float));

        out->embeddings_f32  = emb_out;
        out->num_vis_tokens  = n_vis;
        out->grid_t          = 1U;
        out->grid_h          = grid_h;
        out->grid_w          = grid_w;
        out->merged_h        = merged_h;
        out->merged_w        = merged_w;
        out->out_hidden_size = OUT_D;
        out->orig_w          = width;
        out->orig_h          = height;
        out->resized_w       = resized_w;
        out->resized_h       = resized_h;
        out->preprocess_ms   = preprocess_ms;
        out->gpu_ms          = gpu_ms;

        eng->last_preprocess_ms  = preprocess_ms;
        eng->last_gpu_ms         = gpu_ms;
        eng->last_num_vis_tokens = n_vis;
        eng->last_grid_h         = grid_h;
        eng->last_grid_w         = grid_w;
    }

    return 0;
}

extern "C" int strata_qwen4_vision_encode_bytes(
    StrataQwen4VisionGpuEngine*    eng,
    const uint8_t*                 img_bytes,
    size_t                         img_len,
    StrataQwen4VisionEncodedImage* out
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!eng || !eng->ready || !img_bytes || img_len == 0U) {
        return -1;
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> rgb;
    uint32_t w = 0U, h = 0U;
    const int dec_rc = sq4v_decode_image_bytes_to_rgb_white_bg(img_bytes, img_len, rgb, w, h);
    if (dec_rc != 0) {
        std::fprintf(stderr, "[strata_qwen4_vision] Failed to decode image bytes (%zu B, rc=%d)\n",
                     img_len, dec_rc);
        return dec_rc - 10;
    }
    const double decode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_dec0).count();

    const int rc = strata_qwen4_vision_encode_rgb_u8(eng, rgb.data(), w, h, out);
    if (rc == 0) {
        out->preprocess_ms += decode_ms;
        eng->last_preprocess_ms = out->preprocess_ms;
    }
    return rc;
}

extern "C" int strata_qwen4_vision_encode_file(
    StrataQwen4VisionGpuEngine*    eng,
    const char*                    path,
    StrataQwen4VisionEncodedImage* out
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!eng || !path || path[0] == '\0') return -1;

    std::string p(path);
    if (p.rfind("file://", 0) == 0) {
        p = p.substr(7U);
    }

    std::ifstream ifs(p, std::ios::in | std::ios::binary | std::ios::ate);
    if (!ifs.good()) {
        std::fprintf(stderr, "[strata_qwen4_vision] Cannot read image file: %s\n", p.c_str());
        return -2;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > (256LL << 20U)) {
        std::fprintf(stderr, "[strata_qwen4_vision] Invalid image file size (%lld B): %s\n",
                     static_cast<long long>(sz), p.c_str());
        return -3;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        return -4;
    }

    return strata_qwen4_vision_encode_bytes(eng, bytes.data(), bytes.size(), out);
}

extern "C" int strata_qwen4_vision_compute_mrope_positions(
    const uint32_t* token_ids,
    uint32_t        num_tokens,
    const uint32_t* img_grid_thw,
    uint32_t        num_images,
    uint32_t        base_pos_offset,
    uint32_t*       pos_ids_3d_out,
    int32_t*        rope_delta_out
) {
    if (rope_delta_out) *rope_delta_out = 0;
    if (num_tokens == 0U) {
        return (num_images == 0U) ? 0 : -2;
    }
    if (!token_ids || !pos_ids_3d_out) return -1;
    if (num_images > 0U && !img_grid_thw) return -1;

    uint32_t* out_t = pos_ids_3d_out;
    uint32_t* out_h = pos_ids_3d_out + num_tokens;
    uint32_t* out_w = pos_ids_3d_out + 2U * num_tokens;

    uint32_t cur_pos = base_pos_offset;
    uint32_t img_idx = 0U;
    uint32_t i       = 0U;

    while (i < num_tokens) {
        if (token_ids[i] != STRATA_QWEN4_TOKEN_IMAGE_PAD) {
            out_t[i] = cur_pos;
            out_h[i] = cur_pos;
            out_w[i] = cur_pos;
            ++cur_pos;
            ++i;
            continue;
        }

        if (img_idx >= num_images) {
            return -3;
        }
        const uint32_t gt = img_grid_thw[img_idx * 3U + 0U];
        const uint32_t gh = img_grid_thw[img_idx * 3U + 1U];
        const uint32_t gw = img_grid_thw[img_idx * 3U + 2U];
        if (gt == 0U || gh == 0U || gw == 0U || (gh & 1U) != 0U || (gw & 1U) != 0U) {
            return -4;
        }
        const uint32_t hg    = gh >> 1U;
        const uint32_t wg    = gw >> 1U;
        const uint64_t n_vis = static_cast<uint64_t>(gt) * static_cast<uint64_t>(hg) * static_cast<uint64_t>(wg);
        if (n_vis == 0ULL || static_cast<uint64_t>(i) + n_vis > static_cast<uint64_t>(num_tokens)) {
            return -5;
        }
        for (uint64_t k = 0ULL; k < n_vis; ++k) {
            if (token_ids[i + static_cast<uint32_t>(k)] != STRATA_QWEN4_TOKEN_IMAGE_PAD) {
                return -5;
            }
        }

        uint32_t k = 0U;
        for (uint32_t ti = 0U; ti < gt; ++ti) {
            for (uint32_t hi = 0U; hi < hg; ++hi) {
                for (uint32_t wi = 0U; wi < wg; ++wi) {
                    out_t[i + k] = cur_pos + ti;
                    out_h[i + k] = cur_pos + hi;
                    out_w[i + k] = cur_pos + wi;
                    ++k;
                }
            }
        }
        cur_pos += std::max(gt, std::max(hg, wg));
        i       += static_cast<uint32_t>(n_vis);
        ++img_idx;
    }

    if (img_idx != num_images) {
        return -6;
    }

    if (rope_delta_out) {
        const int64_t delta = static_cast<int64_t>(cur_pos)
                            - static_cast<int64_t>(base_pos_offset)
                            - static_cast<int64_t>(num_tokens);
        *rope_delta_out = static_cast<int32_t>(delta);
    }
    return 0;
}
