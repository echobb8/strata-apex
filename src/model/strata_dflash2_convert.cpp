/*
 * STRATA-APEX — Native Apple Silicon Sidecar Converter, Zero-Copy UMA Loader &
 * CPU FP32 Reference Forward Oracle for `incoai/Inkling-2-Mini-DFlash2`
 *
 * File: src/model/strata_dflash2_convert.cpp
 *
 * Implements:
 *   1. Multi-threaded ARM NEON HF (`model.safetensors` + `config.json`) ->
 *      `inkling2_dflash2.strata` converter (`strata_dflash2_convert_hf`), validating all 81
 *      BF16 tensors, 0 NaN/Inf, exact architecture config, and computing per-tensor
 *      quantization cosine similarity, SNR (dB), RMSE, and max abs error vs BF16.
 *   2. Zero-copy 16 KiB page-aligned `mmap` sidecar loader (`strata_dflash2_load_sidecar`)
 *      and cache-aware path resolver (`strata_dflash2_resolve_path`).
 *   3. Exact CPU FP32 reference DFlash2 context ingest and single-block forward +
 *      Candidate Path Selector (`after_correction` softcap=30.0) on BOTH quantized `.strata`
 *      sidecars and raw HF BF16 weights (`strata_dflash2_cpu_ref_block*`).
 */

#include "../../include/strata_dflash2.h"

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

/* ============================================================================
 * 1. Low-Level IEEE-754 BF16/FP16/FP32 & Q8_0 / Q4_A Quantization Primitives
 *    (Bit-identical planar layouts to `src/model/strata_inkling2_convert.cpp`)
 * ============================================================================ */

static inline uint64_t align_up_u64(uint64_t v, uint64_t align) {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

static inline float bf16_to_f32_scalar(uint16_t bf) {
    uint32_t bits = static_cast<uint32_t>(bf) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline bool bf16_is_finite(uint16_t bf) {
    return (bf & 0x7F80u) != 0x7F80u;
}

#if !defined(__aarch64__)
static inline uint16_t f32_to_fp16_scalar(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1u << (shift - 1u);
        uint32_t m = (mant + round_bit) >> shift;
        return static_cast<uint16_t>(sign | m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t m = (mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
    if (m == 0x400u) {
        m = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (m & 0x3FFu));
}

static inline float fp16_to_f32_scalar(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}
#endif

static inline uint16_t f32_to_fp16_fast(float f) {
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
#if defined(__aarch64__)
    float16x4_t h = vcvt_f16_f32(vdupq_n_f32(f));
    return vget_lane_u16(vreinterpret_u16_f16(h), 0);
#else
    return f32_to_fp16_scalar(f);
#endif
}

static inline float fp16_to_f32_fast(uint16_t h) {
#if defined(__aarch64__)
    float16x4_t v = vreinterpret_f16_u16(vdup_n_u16(h));
    return vgetq_lane_f32(vcvt_f32_f16(v), 0);
#else
    return fp16_to_f32_scalar(h);
#endif
}

static inline void quantize_group64_f32_to_q8(
    const float* vals,
    int8_t*      dst_i8,
    uint16_t*    dst_scale
) {
    float max_abs = 0.0f;
#if defined(__aarch64__)
    float32x4_t vmax4 = vdupq_n_f32(0.0f);
    for (int k = 0; k < 16; ++k) {
        vmax4 = vmaxq_f32(vmax4, vabsq_f32(vld1q_f32(vals + k * 4)));
    }
    max_abs = vmaxvq_f32(vmax4);
#else
    for (int i = 0; i < 64; ++i) {
        float ax = std::fabs(vals[i]);
        if (ax > max_abs) max_abs = ax;
    }
#endif
    const uint16_t scale_h = f32_to_fp16_fast(max_abs * (1.0f / 127.0f));
    *dst_scale = scale_h;
    const float scale_eff = fp16_to_f32_fast(scale_h);
    if (!(scale_eff > 0.0f)) {
        std::memset(dst_i8, 0, 64);
        return;
    }
    const float inv_s = 1.0f / scale_eff;
#if defined(__aarch64__)
    const float32x4_t v_invs = vdupq_n_f32(inv_s);
    const float32x4_t v_lo   = vdupq_n_f32(-127.0f);
    const float32x4_t v_hi   = vdupq_n_f32(127.0f);
    for (int k = 0; k < 16; ++k) {
        float32x4_t qf = vrndnq_f32(vmulq_f32(vld1q_f32(vals + k * 4), v_invs));
        qf = vminq_f32(v_hi, vmaxq_f32(v_lo, qf));
        int32x4_t qi = vcvtq_s32_f32(qf);
        dst_i8[k * 4 + 0] = static_cast<int8_t>(vgetq_lane_s32(qi, 0));
        dst_i8[k * 4 + 1] = static_cast<int8_t>(vgetq_lane_s32(qi, 1));
        dst_i8[k * 4 + 2] = static_cast<int8_t>(vgetq_lane_s32(qi, 2));
        dst_i8[k * 4 + 3] = static_cast<int8_t>(vgetq_lane_s32(qi, 3));
    }
#else
    for (int i = 0; i < 64; ++i) {
        float qf = std::nearbyintf(vals[i] * inv_s);
        if (qf < -127.0f) qf = -127.0f;
        else if (qf > 127.0f) qf = 127.0f;
        dst_i8[i] = static_cast<int8_t>(qf);
    }
#endif
}

static inline void quantize_group64_f32_to_q4a(
    const float* vals,
    uint32_t*    dst_u32,
    uint16_t*    dst_scale,
    uint16_t*    dst_bias
) {
    float w_min = vals[0];
    float w_max = vals[0];
#if defined(__aarch64__)
    float32x4_t vmin4 = vld1q_f32(vals);
    float32x4_t vmax4 = vmin4;
    for (int k = 1; k < 16; ++k) {
        float32x4_t f4 = vld1q_f32(vals + k * 4);
        vmin4 = vminq_f32(vmin4, f4);
        vmax4 = vmaxq_f32(vmax4, f4);
    }
    w_min = vminvq_f32(vmin4);
    w_max = vmaxvq_f32(vmax4);
#else
    for (int i = 1; i < 64; ++i) {
        if (vals[i] < w_min) w_min = vals[i];
        if (vals[i] > w_max) w_max = vals[i];
    }
#endif
    const uint16_t bias_h  = f32_to_fp16_fast(w_min);
    const uint16_t scale_h = f32_to_fp16_fast((w_max - w_min) * (1.0f / 15.0f));
    *dst_scale = scale_h;
    *dst_bias  = bias_h;
    const float scale_eff = fp16_to_f32_fast(scale_h);
    const float bias_eff  = fp16_to_f32_fast(bias_h);
    if (!(scale_eff > 0.0f)) {
        std::memset(dst_u32, 0, 8u * sizeof(uint32_t));
        return;
    }
    const float inv_s = 1.0f / scale_eff;
#if defined(__aarch64__)
    const float32x4_t v_bias = vdupq_n_f32(bias_eff);
    const float32x4_t v_invs = vdupq_n_f32(inv_s);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_15   = vdupq_n_f32(15.0f);
    for (int u = 0; u < 8; ++u) {
        float32x4_t f0 = vrndnq_f32(vmulq_f32(vsubq_f32(vld1q_f32(vals + u * 8 + 0), v_bias), v_invs));
        float32x4_t f1 = vrndnq_f32(vmulq_f32(vsubq_f32(vld1q_f32(vals + u * 8 + 4), v_bias), v_invs));
        f0 = vminq_f32(v_15, vmaxq_f32(v_zero, f0));
        f1 = vminq_f32(v_15, vmaxq_f32(v_zero, f1));
        uint32x4_t q0 = vcvtq_u32_f32(f0);
        uint32x4_t q1 = vcvtq_u32_f32(f1);
        dst_u32[u] =
            (vgetq_lane_u32(q0, 0) << 0u)  | (vgetq_lane_u32(q0, 1) << 4u)  |
            (vgetq_lane_u32(q0, 2) << 8u)  | (vgetq_lane_u32(q0, 3) << 12u) |
            (vgetq_lane_u32(q1, 0) << 16u) | (vgetq_lane_u32(q1, 1) << 20u) |
            (vgetq_lane_u32(q1, 2) << 24u) | (vgetq_lane_u32(q1, 3) << 28u);
    }
#else
    for (int u = 0; u < 8; ++u) {
        uint32_t packed = 0u;
        for (int j = 0; j < 8; ++j) {
            float qf = std::nearbyintf((vals[u * 8 + j] - bias_eff) * inv_s);
            if (qf < 0.0f) qf = 0.0f;
            else if (qf > 15.0f) qf = 15.0f;
            packed |= (static_cast<uint32_t>(qf) & 0xFu) << (4u * j);
        }
        dst_u32[u] = packed;
    }
#endif
}

/* ============================================================================
 * 2. Minimal Zero-Dependency JSON & Safetensors Parser
 * ============================================================================ */

struct JsonVal {
    enum Kind { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } kind = J_NULL;
    bool                               b = false;
    double                             num = 0.0;
    std::string                        str;
    std::vector<JsonVal>               arr;
    std::map<std::string, JsonVal>     obj;

    const JsonVal* get(const std::string& k) const {
        if (kind != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool parse_string(std::string& out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(*p);   break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_value(JsonVal& v) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            v.kind = JsonVal::J_STR;
            return parse_string(v.str);
        }
        if (*p == '{') {
            v.kind = JsonVal::J_OBJ;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal elem;
                if (!parse_value(elem)) return false;
                v.obj[std::move(key)] = std::move(elem);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (*p == '[') {
            v.kind = JsonVal::J_ARR;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal elem;
                if (!parse_value(elem)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (*p == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            v.kind = JsonVal::J_BOOL; v.b = true; p += 4; return true;
        }
        if (*p == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            v.kind = JsonVal::J_BOOL; v.b = false; p += 5; return true;
        }
        if (*p == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            v.kind = JsonVal::J_NULL; p += 4; return true;
        }
        char* num_end = nullptr;
        v.num = std::strtod(p, &num_end);
        if (num_end == p) return false;
        v.kind = JsonVal::J_NUM;
        p = num_end;
        return true;
    }
};

static bool read_file_to_string(const std::string& path, std::string& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    long sz = std::ftell(f);
    if (sz < 0 || sz > 64 * 1024 * 1024) { std::fclose(f); return false; }
    std::rewind(f);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && std::fread(out.data(), 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    return true;
}

struct SafetensorsEntry {
    std::string           dtype;
    std::vector<uint64_t> shape;
    uint64_t              begin = 0;
    uint64_t              end   = 0;
};

struct SafetensorsFile {
    int                                              fd   = -1;
    void*                                            base = nullptr;
    size_t                                           size = 0;
    uint64_t                                         data_offset = 0;
    std::unordered_map<std::string, SafetensorsEntry> tensors;

    ~SafetensorsFile() { close(); }

    void close() {
        if (base && base != MAP_FAILED) {
            munmap(base, size);
        }
        base = nullptr;
        size = 0;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        tensors.clear();
    }

    bool open(const std::string& path) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 16) { close(); return false; }
        size = static_cast<size_t>(st.st_size);
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; close(); return false; }

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, sizeof(uint64_t));
        if (hdr_len == 0 || 8ULL + hdr_len > static_cast<uint64_t>(size)) { close(); return false; }
        data_offset = 8ULL + hdr_len;

        const char* js = static_cast<const char*>(base) + 8;
        JsonParser jp{js, js + hdr_len};
        JsonVal root;
        if (!jp.parse_value(root) || root.kind != JsonVal::J_OBJ) { close(); return false; }

        const uint64_t payload_bytes = static_cast<uint64_t>(size) - data_offset;
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            if (kv.second.kind != JsonVal::J_OBJ) { close(); return false; }
            const JsonVal* dt = kv.second.get("dtype");
            const JsonVal* sh = kv.second.get("shape");
            const JsonVal* of = kv.second.get("data_offsets");
            if (!dt || dt->kind != JsonVal::J_STR ||
                !sh || sh->kind != JsonVal::J_ARR ||
                !of || of->kind != JsonVal::J_ARR || of->arr.size() != 2) {
                close();
                return false;
            }
            SafetensorsEntry e;
            e.dtype = dt->str;
            for (const auto& d : sh->arr) {
                if (d.kind != JsonVal::J_NUM || d.num < 0.0) { close(); return false; }
                e.shape.push_back(static_cast<uint64_t>(d.num));
            }
            e.begin = static_cast<uint64_t>(of->arr[0].num);
            e.end   = static_cast<uint64_t>(of->arr[1].num);
            if (e.end < e.begin || e.end > payload_bytes) { close(); return false; }
            tensors[kv.first] = std::move(e);
        }
        return true;
    }

    const uint16_t* get_bf16(const std::string& name, const std::vector<uint64_t>& expect_shape) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return nullptr;
        const SafetensorsEntry& e = it->second;
        if (e.dtype != "BF16" || e.shape != expect_shape) return nullptr;
        uint64_t elems = 1;
        for (uint64_t d : expect_shape) elems *= d;
        if (e.end - e.begin != elems * 2ULL) return nullptr;
        return reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(base) + data_offset + e.begin);
    }
};

/* ============================================================================
 * 3. Config Validation & Slice Allocation Helpers
 * ============================================================================ */

static bool json_get_u32(const JsonVal* obj, const char* key, uint32_t& out) {
    if (!obj) return false;
    const JsonVal* v = obj->get(key);
    if (!v || v->kind != JsonVal::J_NUM || v->num < 0.0) return false;
    out = static_cast<uint32_t>(v->num + 0.5);
    return true;
}

static bool json_get_f32(const JsonVal* obj, const char* key, float& out) {
    if (!obj) return false;
    const JsonVal* v = obj->get(key);
    if (!v || v->kind != JsonVal::J_NUM) return false;
    out = static_cast<float>(v->num);
    return true;
}

static bool parse_and_validate_dflash2_config(
    const std::string&   hf_dir,
    StrataDFlash2Header& hdr_out
) {
    std::string text;
    if (!read_file_to_string(hf_dir + "/config.json", text)) {
        std::fprintf(stderr, "[dflash2] ERROR: cannot read %s/config.json\n", hf_dir.c_str());
        return false;
    }
    JsonParser jp{text.data(), text.data() + text.size()};
    JsonVal root;
    if (!jp.parse_value(root) || root.kind != JsonVal::J_OBJ) {
        std::fprintf(stderr, "[dflash2] ERROR: invalid JSON in %s/config.json\n", hf_dir.c_str());
        return false;
    }
    const JsonVal* dc = root.get("dflash_config");
    if (!dc || dc->kind != JsonVal::J_OBJ) {
        std::fprintf(stderr, "[dflash2] ERROR: missing dflash_config in %s/config.json\n", hf_dir.c_str());
        return false;
    }

    StrataDFlash2Config& cfg = hdr_out.cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    std::memset(hdr_out.extra_target_layer_ids, 0, sizeof(hdr_out.extra_target_layer_ids));

    bool ok = true;
    ok = ok && json_get_u32(&root, "num_hidden_layers", cfg.num_layers);
    ok = ok && json_get_u32(&root, "hidden_size", cfg.hidden_size);
    ok = ok && json_get_u32(&root, "intermediate_size", cfg.intermediate_size);
    ok = ok && json_get_u32(&root, "num_attention_heads", cfg.num_attention_heads);
    ok = ok && json_get_u32(&root, "num_key_value_heads", cfg.num_key_value_heads);
    ok = ok && json_get_u32(&root, "head_dim", cfg.head_dim);
    ok = ok && json_get_u32(&root, "sliding_window", cfg.sliding_window);
    ok = ok && json_get_u32(&root, "vocab_size", cfg.vocab_size_padded);
    ok = ok && json_get_f32(&root, "rms_norm_eps", cfg.rms_norm_eps);

    /* Optional `num_target_layers` (null in RadixArk/Qwen4-35B-A3B-Dflash2 -> inferred from target_layer_ids) */
    uint32_t n_tgt_layers = 0U;
    if (!json_get_u32(&root, "num_target_layers", n_tgt_layers)) {
        (void)json_get_u32(dc, "num_target_layers", n_tgt_layers);
    }

    const JsonVal* is_causal_v = root.get("is_causal");
    if (is_causal_v && is_causal_v->kind == JsonVal::J_BOOL) {
        cfg.is_causal = is_causal_v->b ? 1U : 0U;
    } else {
        cfg.is_causal = 0U;
    }

    const JsonVal* rp = root.get("rope_parameters");
    if (!(rp && rp->kind == JsonVal::J_OBJ && json_get_f32(rp, "rope_theta", cfg.rope_theta))) {
        ok = ok && json_get_f32(&root, "rope_theta", cfg.rope_theta);
    }

    if (!json_get_u32(dc, "block_size", cfg.block_size)) {
        ok = ok && json_get_u32(&root, "block_size", cfg.block_size);
    }
    ok = ok && json_get_u32(dc, "mask_token_id", cfg.mask_token_id);
    ok = ok && json_get_u32(dc, "conv_kernel_size", cfg.conv_kernel_size);
    ok = ok && json_get_u32(dc, "conv_group_size", cfg.conv_group_size);
    ok = ok && json_get_u32(dc, "selector_rank", cfg.selector_rank);
    ok = ok && json_get_u32(dc, "selector_top_k", cfg.selector_top_k);

    /* Optional `final_logit_softcapping` (30.0 on Inkling-2; null/absent => 0.0 disabled on Qwen4) */
    float softcap = 0.0f;
    if (json_get_f32(dc, "final_logit_softcapping", softcap) && softcap > 0.0f) {
        cfg.final_logit_softcapping = softcap;
        const JsonVal* scm = dc->get("selector_softcap_mode");
        cfg.selector_softcap_mode = (scm && scm->kind == JsonVal::J_STR && scm->str == "before_correction")
            ? STRATA_DFLASH2_SOFTCAP_BEFORE_CORRECTION
            : STRATA_DFLASH2_SOFTCAP_AFTER_CORRECTION;
    } else {
        cfg.final_logit_softcapping = 0.0f;
        cfg.selector_softcap_mode   = STRATA_DFLASH2_SOFTCAP_AFTER_CORRECTION;
    }

    const JsonVal* tids = dc->get("target_layer_ids");
    if (!tids || tids->kind != JsonVal::J_ARR || tids->arr.empty() ||
        tids->arr.size() > STRATA_DFLASH2_MAX_TAPS) {
        ok = false;
    } else {
        cfg.num_taps = static_cast<uint32_t>(tids->arr.size());
        uint32_t max_tid = 0U;
        for (size_t i = 0; i < tids->arr.size(); ++i) {
            if (tids->arr[i].kind != JsonVal::J_NUM) { ok = false; break; }
            const uint32_t lid = static_cast<uint32_t>(tids->arr[i].num + 0.5);
            if (lid > max_tid) max_tid = lid;
            if (i < STRATA_DFLASH2_NUM_TAPS) {
                cfg.target_layer_ids[i] = lid;
            } else {
                hdr_out.extra_target_layer_ids[i - STRATA_DFLASH2_NUM_TAPS] = lid;
            }
        }
        cfg.num_target_layers = (n_tgt_layers > 0U) ? n_tgt_layers : (max_tid + 1U);
    }

    /* Architectural sanity checks (supports Inkling-2-Mini AND Qwen4-35B-A3B DFlash2) */
    ok = ok && (cfg.num_layers >= 1U && cfg.num_layers <= STRATA_DFLASH2_MAX_LAYERS);
    ok = ok && (cfg.hidden_size >= 256U && cfg.hidden_size <= STRATA_DFLASH2_HIDDEN_SIZE && (cfg.hidden_size % 64U) == 0U);
    ok = ok && (cfg.intermediate_size >= 256U && (cfg.intermediate_size % 64U) == 0U);
    ok = ok && (cfg.head_dim == STRATA_DFLASH2_HEAD_DIM);
    ok = ok && (cfg.num_attention_heads >= 1U && cfg.num_key_value_heads >= 1U &&
                (cfg.num_attention_heads % cfg.num_key_value_heads) == 0U);
    ok = ok && (cfg.sliding_window == STRATA_DFLASH2_SLIDING_WINDOW);
    ok = ok && (cfg.block_size >= 2U && cfg.block_size <= STRATA_DFLASH2_BLOCK_SIZE);
    ok = ok && (cfg.conv_kernel_size == STRATA_DFLASH2_CONV_KERNEL_SIZE);
    ok = ok && (cfg.conv_group_size == STRATA_DFLASH2_CONV_GROUP_SIZE && (cfg.hidden_size % cfg.conv_group_size) == 0U);
    ok = ok && (cfg.selector_rank == STRATA_DFLASH2_SELECTOR_RANK);
    ok = ok && (cfg.selector_top_k == STRATA_DFLASH2_SELECTOR_TOP_K);

    /* Unpadded vocab: Inkling-2 trims padded 201024 -> 200058; Qwen4 / others use vocab_size directly. */
    if (cfg.vocab_size_padded == STRATA_DFLASH2_VOCAB_PADDED && cfg.hidden_size == STRATA_DFLASH2_HIDDEN_SIZE) {
        cfg.vocab_size_unpadded = STRATA_DFLASH2_VOCAB_UNPADDED;
    } else {
        uint32_t dv = 0U;
        cfg.vocab_size_unpadded = (json_get_u32(&root, "draft_vocab_size", dv) && dv > 0U && dv <= cfg.vocab_size_padded)
            ? dv : cfg.vocab_size_padded;
    }

    if (!ok) {
        std::fprintf(stderr, "[dflash2] ERROR: unsupported DFlash2 config.json in %s\n", hf_dir.c_str());
        return false;
    }
    return true;
}

static uint64_t tensor_slice_bytes(uint32_t dtype, uint32_t shape0, uint32_t shape1) {
    const uint64_t elems = static_cast<uint64_t>(shape0) * static_cast<uint64_t>(shape1);
    if (dtype == STRATA_DFLASH2_DTYPE_F32) return strata_dflash2_align256(elems * 4ULL);
    if (dtype == STRATA_DFLASH2_DTYPE_F16) return strata_dflash2_align256(elems * 2ULL);
    if (dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
        uint64_t wb = 0, sb = 0;
        strata_dflash2_q8_layout(shape0, shape1, &wb, &sb);
        return wb + sb;
    }
    if (dtype == STRATA_DFLASH2_DTYPE_Q4_A) {
        uint64_t wb = 0, sb = 0, bb = 0;
        strata_dflash2_q4a_layout(shape0, shape1, &wb, &sb, &bb);
        return wb + sb + bb;
    }
    return 0ULL;
}

static StrataDFlash2TensorSlice alloc_slice(uint64_t& cursor, uint32_t dtype, uint32_t shape0, uint32_t shape1) {
    cursor = strata_dflash2_align256(cursor);
    StrataDFlash2TensorSlice s{};
    s.offset     = cursor;
    s.bytes      = tensor_slice_bytes(dtype, shape0, shape1);
    s.elem_count = shape0 * shape1;
    s.dtype      = dtype;
    s.shape0     = shape0;
    s.shape1     = shape1;
    cursor += s.bytes;
    return s;
}

struct ConvertTask {
    std::string               name;
    const uint16_t*           src_bf16 = nullptr;
    StrataDFlash2TensorSlice  dst{};
    uint32_t                  src_rows = 0; /* >= dst.shape0 (allows trimming padded vocab rows) */
    uint32_t                  cols     = 0;
};

static bool convert_and_measure_task(
    const ConvertTask&         task,
    uint8_t*                   out_base,
    StrataDFlash2TensorMetric* metric_out
) {
    const uint32_t rows = task.dst.shape0;
    const uint32_t cols = task.cols;
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    uint8_t* dst_ptr = out_base + task.dst.offset;

    double dot = 0.0;
    double norm_ref2 = 0.0;
    double norm_q2 = 0.0;
    double err2 = 0.0;
    double max_abs_err = 0.0;

    if (task.dst.dtype == STRATA_DFLASH2_DTYPE_F32) {
        float* dst_f32 = reinterpret_cast<float*>(dst_ptr);
        for (uint64_t i = 0; i < total; ++i) {
            const uint16_t bf = task.src_bf16[i];
            if (!bf16_is_finite(bf)) return false;
            const float v = bf16_to_f32_scalar(bf);
            dst_f32[i] = v;
            const double dv = static_cast<double>(v);
            dot += dv * dv;
            norm_ref2 += dv * dv;
            norm_q2 += dv * dv;
        }
    } else if (task.dst.dtype == STRATA_DFLASH2_DTYPE_F16) {
        uint16_t* dst_f16 = reinterpret_cast<uint16_t*>(dst_ptr);
        for (uint64_t i = 0; i < total; ++i) {
            const uint16_t bf = task.src_bf16[i];
            if (!bf16_is_finite(bf)) return false;
            const float v = bf16_to_f32_scalar(bf);
            const uint16_t h = f32_to_fp16_fast(v);
            dst_f16[i] = h;
            const float q = fp16_to_f32_fast(h);
            const double dv = static_cast<double>(v);
            const double dq = static_cast<double>(q);
            const double de = dq - dv;
            dot += dv * dq;
            norm_ref2 += dv * dv;
            norm_q2 += dq * dq;
            err2 += de * de;
            const double ae = std::fabs(de);
            if (ae > max_abs_err) max_abs_err = ae;
        }
    } else if (task.dst.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
        if ((cols % STRATA_DFLASH2_QUANT_GROUP_SIZE) != 0U) return false;
        const uint32_t ng = cols / STRATA_DFLASH2_QUANT_GROUP_SIZE;
        uint64_t wb = 0, sb = 0;
        strata_dflash2_q8_layout(rows, cols, &wb, &sb);
        int8_t*   w_out = reinterpret_cast<int8_t*>(dst_ptr);
        uint16_t* s_out = reinterpret_cast<uint16_t*>(dst_ptr + wb);
        float grp[64];
        for (uint32_t r = 0; r < rows; ++r) {
            const uint16_t* srow = task.src_bf16 + static_cast<uint64_t>(r) * cols;
            int8_t*         wrow = w_out + static_cast<uint64_t>(r) * cols;
            uint16_t*       scrow = s_out + static_cast<uint64_t>(r) * ng;
            for (uint32_t g = 0; g < ng; ++g) {
                for (uint32_t k = 0; k < 64; ++k) {
                    const uint16_t bf = srow[g * 64 + k];
                    if (!bf16_is_finite(bf)) return false;
                    grp[k] = bf16_to_f32_scalar(bf);
                }
                quantize_group64_f32_to_q8(grp, wrow + g * 64, &scrow[g]);
                const float sc = fp16_to_f32_fast(scrow[g]);
                for (uint32_t k = 0; k < 64; ++k) {
                    const double dv = static_cast<double>(grp[k]);
                    const double dq = static_cast<double>(static_cast<float>(wrow[g * 64 + k]) * sc);
                    const double de = dq - dv;
                    dot += dv * dq;
                    norm_ref2 += dv * dv;
                    norm_q2 += dq * dq;
                    err2 += de * de;
                    const double ae = std::fabs(de);
                    if (ae > max_abs_err) max_abs_err = ae;
                }
            }
        }
    } else if (task.dst.dtype == STRATA_DFLASH2_DTYPE_Q4_A) {
        if ((cols % STRATA_DFLASH2_QUANT_GROUP_SIZE) != 0U) return false;
        const uint32_t ng = cols / STRATA_DFLASH2_QUANT_GROUP_SIZE;
        uint64_t wb = 0, sb = 0, bb = 0;
        strata_dflash2_q4a_layout(rows, cols, &wb, &sb, &bb);
        uint32_t* w_out = reinterpret_cast<uint32_t*>(dst_ptr);
        uint16_t* s_out = reinterpret_cast<uint16_t*>(dst_ptr + wb);
        uint16_t* b_out = reinterpret_cast<uint16_t*>(dst_ptr + wb + sb);
        float grp[64];
        for (uint32_t r = 0; r < rows; ++r) {
            const uint16_t* srow = task.src_bf16 + static_cast<uint64_t>(r) * cols;
            uint32_t*       wrow = w_out + static_cast<uint64_t>(r) * (cols / 8U);
            uint16_t*       scrow = s_out + static_cast<uint64_t>(r) * ng;
            uint16_t*       birow = b_out + static_cast<uint64_t>(r) * ng;
            for (uint32_t g = 0; g < ng; ++g) {
                for (uint32_t k = 0; k < 64; ++k) {
                    const uint16_t bf = srow[g * 64 + k];
                    if (!bf16_is_finite(bf)) return false;
                    grp[k] = bf16_to_f32_scalar(bf);
                }
                quantize_group64_f32_to_q4a(grp, wrow + g * 8, &scrow[g], &birow[g]);
                const float sc = fp16_to_f32_fast(scrow[g]);
                const float bi = fp16_to_f32_fast(birow[g]);
                for (uint32_t u = 0; u < 8; ++u) {
                    const uint32_t word = wrow[g * 8 + u];
                    for (uint32_t j = 0; j < 8; ++j) {
                        const uint32_t nib = (word >> (4u * j)) & 0xFu;
                        const double dv = static_cast<double>(grp[u * 8 + j]);
                        const double dq = static_cast<double>(static_cast<float>(nib) * sc + bi);
                        const double de = dq - dv;
                        dot += dv * dq;
                        norm_ref2 += dv * dv;
                        norm_q2 += dq * dq;
                        err2 += de * de;
                        const double ae = std::fabs(de);
                        if (ae > max_abs_err) max_abs_err = ae;
                    }
                }
            }
        }
    } else {
        return false;
    }

    if (metric_out) {
        std::memset(metric_out, 0, sizeof(*metric_out));
        std::snprintf(metric_out->name, sizeof(metric_out->name), "%s", task.name.c_str());
        metric_out->dtype       = task.dst.dtype;
        metric_out->shape0      = task.dst.shape0;
        metric_out->shape1      = task.dst.shape1;
        metric_out->dst_bytes   = task.dst.bytes;
        const double denom      = std::sqrt(norm_ref2 * norm_q2);
        metric_out->cosine      = (denom > 0.0) ? std::min(1.0, dot / denom) : 1.0;
        metric_out->snr_db      = (err2 > 0.0) ? (10.0 * std::log10(norm_ref2 / err2)) : 120.0;
        metric_out->rmse        = (total > 0) ? std::sqrt(err2 / static_cast<double>(total)) : 0.0;
        metric_out->max_abs_err = max_abs_err;
    }
    return true;
}

static bool valid_linear_dtype(uint32_t dt) {
    return dt == STRATA_DFLASH2_DTYPE_Q4_A ||
           dt == STRATA_DFLASH2_DTYPE_Q8_0 ||
           dt == STRATA_DFLASH2_DTYPE_F16;
}

static bool valid_codebook_dtype(uint32_t dt) {
    return dt == STRATA_DFLASH2_DTYPE_F16 || dt == STRATA_DFLASH2_DTYPE_Q8_0;
}

static bool write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        const size_t chunk = std::min<size_t>(len - off, 64ULL * 1024ULL * 1024ULL);
        ssize_t n = ::write(fd, p + off, chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

/* ============================================================================
 * 4. CPU FP32 Dequantizers & Linear Algebra Primitives (Accelerate BLAS)
 * ============================================================================ */

static void dequant_slice_to_f32(
    const uint8_t*                  base,
    const StrataDFlash2TensorSlice& sl,
    std::vector<float>&             out
) {
    const uint32_t rows = sl.shape0;
    const uint32_t cols = sl.shape1;
    out.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    const uint8_t* ptr = base + sl.offset;

    if (sl.dtype == STRATA_DFLASH2_DTYPE_F32) {
        std::memcpy(out.data(), ptr, out.size() * sizeof(float));
    } else if (sl.dtype == STRATA_DFLASH2_DTYPE_F16) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < out.size(); ++i) out[i] = fp16_to_f32_fast(h[i]);
    } else if (sl.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
        uint64_t wb = 0, sb = 0;
        strata_dflash2_q8_layout(rows, cols, &wb, &sb);
        const int8_t*   w = reinterpret_cast<const int8_t*>(ptr);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(ptr + wb);
        const uint32_t ng = cols / STRATA_DFLASH2_QUANT_GROUP_SIZE;
        for (uint32_t r = 0; r < rows; ++r) {
            const int8_t*   wrow = w + static_cast<size_t>(r) * cols;
            const uint16_t* srow = s + static_cast<size_t>(r) * ng;
            float*          orow = out.data() + static_cast<size_t>(r) * cols;
            for (uint32_t g = 0; g < ng; ++g) {
                const float sc = fp16_to_f32_fast(srow[g]);
                for (uint32_t k = 0; k < 64; ++k) {
                    orow[g * 64 + k] = static_cast<float>(wrow[g * 64 + k]) * sc;
                }
            }
        }
    } else if (sl.dtype == STRATA_DFLASH2_DTYPE_Q4_A) {
        uint64_t wb = 0, sb = 0, bb = 0;
        strata_dflash2_q4a_layout(rows, cols, &wb, &sb, &bb);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(ptr);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(ptr + wb);
        const uint16_t* b = reinterpret_cast<const uint16_t*>(ptr + wb + sb);
        const uint32_t ng = cols / STRATA_DFLASH2_QUANT_GROUP_SIZE;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t* wrow = w + static_cast<size_t>(r) * (cols / 8U);
            const uint16_t* srow = s + static_cast<size_t>(r) * ng;
            const uint16_t* brow = b + static_cast<size_t>(r) * ng;
            float*          orow = out.data() + static_cast<size_t>(r) * cols;
            for (uint32_t g = 0; g < ng; ++g) {
                const float sc = fp16_to_f32_fast(srow[g]);
                const float bi = fp16_to_f32_fast(brow[g]);
                for (uint32_t u = 0; u < 8; ++u) {
                    const uint32_t word = wrow[g * 8 + u];
                    for (uint32_t j = 0; j < 8; ++j) {
                        const uint32_t nib = (word >> (4u * j)) & 0xFu;
                        orow[g * 64 + u * 8 + j] = static_cast<float>(nib) * sc + bi;
                    }
                }
            }
        }
    }
}

static void dequant_slice_row_to_f32(
    const uint8_t*                  base,
    const StrataDFlash2TensorSlice& sl,
    uint32_t                        row_idx,
    float*                          out_row
) {
    const uint32_t cols = sl.shape1;
    const uint8_t* ptr = base + sl.offset;
    if (sl.dtype == STRATA_DFLASH2_DTYPE_F16) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(ptr) + static_cast<size_t>(row_idx) * cols;
        for (uint32_t c = 0; c < cols; ++c) out_row[c] = fp16_to_f32_fast(h[c]);
    } else if (sl.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
        uint64_t wb = 0, sb = 0;
        strata_dflash2_q8_layout(sl.shape0, cols, &wb, &sb);
        const uint32_t ng = cols / STRATA_DFLASH2_QUANT_GROUP_SIZE;
        const int8_t*   wrow = reinterpret_cast<const int8_t*>(ptr) + static_cast<size_t>(row_idx) * cols;
        const uint16_t* srow = reinterpret_cast<const uint16_t*>(ptr + wb) + static_cast<size_t>(row_idx) * ng;
        for (uint32_t g = 0; g < ng; ++g) {
            const float sc = fp16_to_f32_fast(srow[g]);
            for (uint32_t k = 0; k < 64; ++k) {
                out_row[g * 64 + k] = static_cast<float>(wrow[g * 64 + k]) * sc;
            }
        }
    } else if (sl.dtype == STRATA_DFLASH2_DTYPE_F32) {
        const float* f = reinterpret_cast<const float*>(ptr) + static_cast<size_t>(row_idx) * cols;
        std::memcpy(out_row, f, cols * sizeof(float));
    }
}

static void bf16_to_f32_vec(const uint16_t* src, size_t n, std::vector<float>& out) {
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_scalar(src[i]);
}

/* Compute Y[M, N] = X[M, K] @ W[N, K]^T in FP32. */
static void cpu_linear_f32(
    const float* X,
    const float* W,
    float*       Y,
    uint32_t     M,
    uint32_t     N,
    uint32_t     K
) {
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                1.0f, X, static_cast<int>(K),
                W, static_cast<int>(K),
                0.0f, Y, static_cast<int>(N));
#else
    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N;
        for (uint32_t n = 0; n < N; ++n) {
            const float* wn = W + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * static_cast<double>(wn[k]);
            ym[n] = static_cast<float>(acc);
        }
    }
#endif
}

static void cpu_rmsnorm_rows(
    const float* x,
    const float* w,
    float*       out,
    uint32_t     rows,
    uint32_t     dim,
    float        eps
) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float*       orow = out + static_cast<size_t>(r) * dim;
        double sum_sq = 0.0;
        for (uint32_t c = 0; c < dim; ++c) {
            const double v = static_cast<double>(xr[c]);
            sum_sq += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
        for (uint32_t c = 0; c < dim; ++c) {
            orow[c] = xr[c] * inv * w[c];
        }
    }
}

static void cpu_neox_rope_head(float* vec, uint32_t head_dim, uint32_t pos, float theta) {
    const uint32_t half = head_dim / 2U;
    for (uint32_t d = 0; d < half; ++d) {
        const double inv_freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(d) / static_cast<double>(head_dim));
        const double ang = static_cast<double>(pos) * inv_freq;
        const float c = static_cast<float>(std::cos(ang));
        const float s = static_cast<float>(std::sin(ang));
        const float a = vec[d];
        const float b = vec[d + half];
        vec[d]        = a * c - b * s;
        vec[d + half] = b * c + a * s;
    }
}

/* Block-local 2-tap dynamic grouped depthwise conv (`DFlashGroupedConv`).
 * `base` is [2 sides, 2 taps, H], `dyn` is [B, 2 sides, 2 taps, H/16]. */
static void cpu_grouped_conv_block(
    const float* z,
    const float* dyn,
    const float* base,
    uint32_t     side,
    float*       out,
    bool         add_residual,
    uint32_t     block_size,
    uint32_t     H
) {
    const uint32_t G = H / STRATA_DFLASH2_CONV_GROUP_SIZE;
    const float* base_t0 = base + static_cast<size_t>(side) * 2U * H;
    const float* base_t1 = base_t0 + H;
    for (uint32_t t = 0; t < block_size; ++t) {
        const float* dt0 = dyn + (static_cast<size_t>(t) * 4U + side * 2U) * G;
        const float* dt1 = dt0 + G;
        const float* z0  = z + static_cast<size_t>(t) * H;
        const float* z1  = (t > 0U) ? (z + static_cast<size_t>(t - 1U) * H) : nullptr;
        float*       ot  = out + static_cast<size_t>(t) * H;
        for (uint32_t c = 0; c < H; ++c) {
            const uint32_t g = c / STRATA_DFLASH2_CONV_GROUP_SIZE;
            float y = (base_t0[c] + dt0[g]) * z0[c];
            if (z1 != nullptr) {
                y += (base_t1[c] + dt1[g]) * z1[c];
            }
            ot[c] = add_residual ? (ot[c] + y) : y;
        }
    }
}

/* Abstract weight provider so the exact same FP32 forward runs on `.strata` sidecars AND raw HF BF16! */
struct CpuWeightSource {
    const StrataDFlash2Sidecar* sidecar = nullptr;
    const SafetensorsFile*      hf      = nullptr;
    StrataDFlash2Config         cfg{};

    bool load_matrix(const StrataDFlash2TensorSlice* sl, const std::string& hf_name,
                     const std::vector<uint64_t>& shape, std::vector<float>& out) const {
        if (sidecar) {
            dequant_slice_to_f32(static_cast<const uint8_t*>(sidecar->base), *sl, out);
            return true;
        }
        const uint16_t* p = hf->get_bf16(hf_name, shape);
        if (!p) return false;
        size_t n = 1;
        for (uint64_t d : shape) n *= static_cast<size_t>(d);
        bf16_to_f32_vec(p, n, out);
        return true;
    }

    bool load_codebook_row(bool is_pred, uint32_t token_id, float* out_row) const {
        if (token_id >= cfg.vocab_size_unpadded) return false;
        if (sidecar) {
            const StrataDFlash2TensorSlice& sl = is_pred ? sidecar->hdr.selector_pred_codebook
                                                         : sidecar->hdr.selector_succ_codebook;
            dequant_slice_row_to_f32(static_cast<const uint8_t*>(sidecar->base), sl, token_id, out_row);
            return true;
        }
        const std::string name = is_pred ? "candidate_selector.predecessor_codebook"
                                         : "candidate_selector.successor_codebook";
        const uint16_t* p = hf->get_bf16(name, {cfg.vocab_size_padded, cfg.selector_rank});
        if (!p) return false;
        const uint16_t* row = p + static_cast<size_t>(token_id) * cfg.selector_rank;
        for (uint32_t i = 0; i < cfg.selector_rank; ++i) out_row[i] = bf16_to_f32_scalar(row[i]);
        return true;
    }
};

static inline float apply_optional_softcap(float x, float cap) {
    return (cap > 0.0f) ? (cap * std::tanh(x / cap)) : x;
}

} /* namespace */

/* ============================================================================
 * 5. CPU Context Ring Definition & Shared Forward Implementation
 * ============================================================================ */

struct StrataDFlash2CpuCtx {
    /* Per-layer FP32 SWA-2048 ring: [num_layers][sliding_window][kv_dim] each for K and V. */
    std::vector<float> ring_k;
    std::vector<float> ring_v;
    uint32_t           num_layers     = STRATA_DFLASH2_NUM_LAYERS;
    uint32_t           sliding_window = STRATA_DFLASH2_SLIDING_WINDOW;
    uint32_t           kv_dim         = STRATA_DFLASH2_KV_DIM;
    uint32_t           from_pos       = 0U;
    uint32_t           end_pos        = 0U;
};

static void cpu_ctx_ensure_shape(StrataDFlash2CpuCtx* ctx, const StrataDFlash2Config& cfg) {
    const uint32_t nl = cfg.num_layers;
    const uint32_t win = cfg.sliding_window;
    const uint32_t kv = cfg.num_key_value_heads * cfg.head_dim;
    const size_t want = static_cast<size_t>(nl) * win * kv;
    if (ctx->num_layers != nl || ctx->sliding_window != win || ctx->kv_dim != kv || ctx->ring_k.size() != want) {
        ctx->num_layers     = nl;
        ctx->sliding_window = win;
        ctx->kv_dim         = kv;
        ctx->ring_k.assign(want, 0.0f);
        ctx->ring_v.assign(want, 0.0f);
        ctx->from_pos       = 0U;
        ctx->end_pos        = 0U;
    }
}

static int cpu_ingest_ctx_impl(
    const CpuWeightSource& ws,
    StrataDFlash2CpuCtx*   ctx,
    const float*           taps_f32,
    uint32_t               n_ctx,
    uint32_t               pos0
) {
    if (!ctx || (!taps_f32 && n_ctx > 0U)) return -1;
    if (n_ctx == 0U) return 0;

    const StrataDFlash2Config& cfg = ws.cfg;
    cpu_ctx_ensure_shape(ctx, cfg);

    const uint32_t H    = cfg.hidden_size;
    const uint32_t TNH  = cfg.num_taps * H;
    const uint32_t NKV  = cfg.num_key_value_heads;
    const uint32_t HD   = cfg.head_dim;
    const uint32_t KV   = NKV * HD;
    const uint32_t WIN  = cfg.sliding_window;

    if (pos0 > ctx->end_pos || ctx->end_pos == 0U) {
        ctx->from_pos = pos0;
    }

    const uint32_t skip = (n_ctx > WIN) ? (n_ctx - WIN) : 0U;
    const uint32_t n    = n_ctx - skip;
    const float*   src  = taps_f32 + static_cast<size_t>(skip) * TNH;
    const uint32_t p0   = pos0 + skip;

    std::vector<float> fc_w, hnorm_w;
    if (!ws.load_matrix(ws.sidecar ? &ws.sidecar->hdr.fc : nullptr, "fc.weight", {H, TNH}, fc_w)) return -2;
    if (!ws.load_matrix(ws.sidecar ? &ws.sidecar->hdr.hidden_norm : nullptr, "hidden_norm.weight", {H}, hnorm_w)) return -3;

    std::vector<float> c1(static_cast<size_t>(n) * H);
    std::vector<float> ctx_h(static_cast<size_t>(n) * H);
    cpu_linear_f32(src, fc_w.data(), c1.data(), n, H, TNH);
    cpu_rmsnorm_rows(c1.data(), hnorm_w.data(), ctx_h.data(), n, H, cfg.rms_norm_eps);

    std::vector<float> wk, wv, kn, k_raw(static_cast<size_t>(n) * KV), v_raw(static_cast<size_t>(n) * KV);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const StrataDFlash2LayerDesc* ld = ws.sidecar ? &ws.sidecar->hdr.layers[l] : nullptr;
        const std::string pfx = "layers." + std::to_string(l) + ".";
        if (!ws.load_matrix(ld ? &ld->k_proj : nullptr, pfx + "self_attn.k_proj.weight", {KV, H}, wk)) return -4;
        if (!ws.load_matrix(ld ? &ld->v_proj : nullptr, pfx + "self_attn.v_proj.weight", {KV, H}, wv)) return -5;
        if (!ws.load_matrix(ld ? &ld->k_norm : nullptr, pfx + "self_attn.k_norm.weight", {HD}, kn)) return -6;

        cpu_linear_f32(ctx_h.data(), wk.data(), k_raw.data(), n, KV, H);
        cpu_linear_f32(ctx_h.data(), wv.data(), v_raw.data(), n, KV, H);

        float* lk = ctx->ring_k.data() + static_cast<size_t>(l) * WIN * KV;
        float* lv = ctx->ring_v.data() + static_cast<size_t>(l) * WIN * KV;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pos  = p0 + i;
            const uint32_t slot = pos % WIN;
            float* dst_k = lk + static_cast<size_t>(slot) * KV;
            float* dst_v = lv + static_cast<size_t>(slot) * KV;
            const float* src_k = k_raw.data() + static_cast<size_t>(i) * KV;
            const float* src_v = v_raw.data() + static_cast<size_t>(i) * KV;
            std::memcpy(dst_v, src_v, KV * sizeof(float));
            for (uint32_t kh = 0; kh < NKV; ++kh) {
                cpu_rmsnorm_rows(src_k + kh * HD, kn.data(), dst_k + kh * HD, 1U, HD, cfg.rms_norm_eps);
                cpu_neox_rope_head(dst_k + kh * HD, HD, pos, cfg.rope_theta);
            }
        }
    }

    ctx->end_pos = pos0 + n_ctx;
    if (ctx->end_pos > WIN && ctx->from_pos < ctx->end_pos - WIN) {
        ctx->from_pos = ctx->end_pos - WIN;
    }
    return 0;
}

static int cpu_ref_block_impl(
    const CpuWeightSource&     ws,
    const StrataDFlash2CpuCtx* ctx,
    const float*               block_embeds_f32,
    uint32_t                   block_len,
    uint32_t                   anchor_id,
    uint32_t                   anchor_pos,
    StrataDFlash2Top16Callback top16_cb,
    void*                      top16_user_ctx,
    float                      temperature,
    uint64_t                   draft_seed,
    bool                       bv_mode,
    StrataDFlash2CpuBlockOut*  out
) {
    if (!block_embeds_f32 || !out) return -1;
    std::memset(out, 0, sizeof(*out));

    const StrataDFlash2Config& cfg = ws.cfg;
    const uint32_t B     = (block_len >= 2U && block_len <= cfg.block_size) ? block_len : cfg.block_size;
    const uint32_t H     = cfg.hidden_size;
    const uint32_t INTER = cfg.intermediate_size;
    const uint32_t NQ    = cfg.num_attention_heads;
    const uint32_t NKV   = cfg.num_key_value_heads;
    const uint32_t HD    = cfg.head_dim;
    const uint32_t QDIM  = NQ * HD;
    const uint32_t KVDIM = NKV * HD;
    const uint32_t WIN   = cfg.sliding_window;
    const uint32_t CDIM  = 2U * cfg.conv_kernel_size * (H / cfg.conv_group_size);
    const uint32_t RANK  = cfg.selector_rank;
    const uint32_t TOP   = cfg.selector_top_k;
    const float    eps   = cfg.rms_norm_eps;
    const float    theta = cfg.rope_theta;
    const float    scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const float    cap   = cfg.final_logit_softcapping;
    const bool     is_causal = (cfg.is_causal != 0U);

    std::vector<float> x(B * H);
    std::memcpy(x.data(), block_embeds_f32, B * H * sizeof(float));

    std::vector<float> h(B * H), h_conv(B * H), dyn(B * CDIM);
    std::vector<float> q_raw(B * QDIM), q(B * QDIM), kb_raw(B * KVDIM), kb(B * KVDIM), vb(B * KVDIM);
    std::vector<float> attn_out(B * QDIM), proj_out(B * H);
    std::vector<float> gate(B * INTER), up(B * INTER), act(B * INTER);

    std::vector<float> w_in_norm, w_post_norm, w_qn, w_kn;
    std::vector<float> w_ab, w_ap, w_mb, w_mp;
    std::vector<float> w_q, w_k, w_v, w_o, w_g, w_u, w_d;

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const StrataDFlash2LayerDesc* ld = ws.sidecar ? &ws.sidecar->hdr.layers[l] : nullptr;
        const std::string pfx = "layers." + std::to_string(l) + ".";

        if (!ws.load_matrix(ld ? &ld->input_layernorm : nullptr, pfx + "input_layernorm.weight", {H}, w_in_norm)) return -10;
        if (!ws.load_matrix(ld ? &ld->post_attention_layernorm : nullptr, pfx + "post_attention_layernorm.weight", {H}, w_post_norm)) return -11;
        if (!ws.load_matrix(ld ? &ld->q_norm : nullptr, pfx + "self_attn.q_norm.weight", {HD}, w_qn)) return -12;
        if (!ws.load_matrix(ld ? &ld->k_norm : nullptr, pfx + "self_attn.k_norm.weight", {HD}, w_kn)) return -13;
        if (!ws.load_matrix(ld ? &ld->attn_conv_base : nullptr, pfx + "attention_conv.base_kernel", {2, 2, H}, w_ab)) return -14;
        if (!ws.load_matrix(ld ? &ld->attn_conv_proj : nullptr, pfx + "attention_conv.kernel_projection.weight", {CDIM, H}, w_ap)) return -15;
        if (!ws.load_matrix(ld ? &ld->mlp_conv_base : nullptr, pfx + "mlp_conv.base_kernel", {2, 2, H}, w_mb)) return -16;
        if (!ws.load_matrix(ld ? &ld->mlp_conv_proj : nullptr, pfx + "mlp_conv.kernel_projection.weight", {CDIM, H}, w_mp)) return -17;
        if (!ws.load_matrix(ld ? &ld->q_proj : nullptr, pfx + "self_attn.q_proj.weight", {QDIM, H}, w_q)) return -18;
        if (!ws.load_matrix(ld ? &ld->k_proj : nullptr, pfx + "self_attn.k_proj.weight", {KVDIM, H}, w_k)) return -19;
        if (!ws.load_matrix(ld ? &ld->v_proj : nullptr, pfx + "self_attn.v_proj.weight", {KVDIM, H}, w_v)) return -20;
        if (!ws.load_matrix(ld ? &ld->o_proj : nullptr, pfx + "self_attn.o_proj.weight", {H, QDIM}, w_o)) return -21;
        if (!ws.load_matrix(ld ? &ld->gate_proj : nullptr, pfx + "mlp.gate_proj.weight", {INTER, H}, w_g)) return -22;
        if (!ws.load_matrix(ld ? &ld->up_proj : nullptr, pfx + "mlp.up_proj.weight", {INTER, H}, w_u)) return -23;
        if (!ws.load_matrix(ld ? &ld->down_proj : nullptr, pfx + "mlp.down_proj.weight", {H, INTER}, w_d)) return -24;

        /* 1. Pre-attention RMSNorm + 2-tap dynamic conv (side 0) */
        cpu_rmsnorm_rows(x.data(), w_in_norm.data(), h.data(), B, H, eps);
        cpu_linear_f32(h.data(), w_ap.data(), dyn.data(), B, CDIM, H);
        cpu_grouped_conv_block(h.data(), dyn.data(), w_ab.data(), 0U, h_conv.data(), false, B, H);

        /* 2. Q/K/V projections + per-head QK-norm + NeoX RoPE */
        cpu_linear_f32(h_conv.data(), w_q.data(), q_raw.data(), B, QDIM, H);
        cpu_linear_f32(h_conv.data(), w_k.data(), kb_raw.data(), B, KVDIM, H);
        cpu_linear_f32(h_conv.data(), w_v.data(), vb.data(), B, KVDIM, H);

        for (uint32_t t = 0; t < B; ++t) {
            const uint32_t pos = anchor_pos + t;
            for (uint32_t hq = 0; hq < NQ; ++hq) {
                float* qdst = q.data() + (static_cast<size_t>(t) * NQ + hq) * HD;
                const float* qsrc = q_raw.data() + (static_cast<size_t>(t) * NQ + hq) * HD;
                cpu_rmsnorm_rows(qsrc, w_qn.data(), qdst, 1U, HD, eps);
                cpu_neox_rope_head(qdst, HD, pos, theta);
            }
            for (uint32_t kh = 0; kh < NKV; ++kh) {
                float* kdst = kb.data() + (static_cast<size_t>(t) * NKV + kh) * HD;
                const float* ksrc = kb_raw.data() + (static_cast<size_t>(t) * NKV + kh) * HD;
                cpu_rmsnorm_rows(ksrc, w_kn.data(), kdst, 1U, HD, eps);
                cpu_neox_rope_head(kdst, HD, pos, theta);
            }
        }

        /* 3. Causal or Non-Causal SWA-2048 GQA Attention over [ctx_lo .. ctx_end-1] U [0 .. blk_lim-1] */
        const bool has_ctx = (ctx != nullptr && ctx->kv_dim == KVDIM && ctx->sliding_window == WIN);
        const float* lk = has_ctx ? (ctx->ring_k.data() + static_cast<size_t>(l) * WIN * KVDIM) : nullptr;
        const float* lv = has_ctx ? (ctx->ring_v.data() + static_cast<size_t>(l) * WIN * KVDIM) : nullptr;
        std::vector<double> scores_buf;
        for (uint32_t t = 0; t < B; ++t) {
            const uint32_t pos = anchor_pos + t;
            uint32_t lo = (pos >= (WIN - 1U)) ? (pos - (WIN - 1U)) : 0U;
            if (has_ctx && lo < ctx->from_pos) lo = ctx->from_pos;
            const uint32_t ctx_end = has_ctx ? std::min(anchor_pos, ctx->end_pos) : 0U;
            const uint32_t n_ctx   = (has_ctx && ctx_end > lo) ? (ctx_end - lo) : 0U;
            const uint32_t blk_lim = is_causal ? (t + 1U) : B;
            const uint32_t total_k = n_ctx + blk_lim;
            scores_buf.resize(total_k);

            for (uint32_t hq = 0; hq < NQ; ++hq) {
                const uint32_t kh = hq / (NQ / NKV);
                const float* qv = q.data() + (static_cast<size_t>(t) * NQ + hq) * HD;
                double max_s = -std::numeric_limits<double>::infinity();
                for (uint32_t n = 0; n < total_k; ++n) {
                    const float* kv = nullptr;
                    if (n < n_ctx) {
                        const uint32_t slot = (lo + n) % WIN;
                        kv = lk + static_cast<size_t>(slot) * KVDIM + kh * HD;
                    } else {
                        kv = kb.data() + static_cast<size_t>(n - n_ctx) * KVDIM + kh * HD;
                    }
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(kv[d]);
                    const double s = dot * static_cast<double>(scale);
                    scores_buf[n] = s;
                    if (s > max_s) max_s = s;
                }
                double sum_e = 0.0;
                for (uint32_t n = 0; n < total_k; ++n) {
                    scores_buf[n] = std::exp(scores_buf[n] - max_s);
                    sum_e += scores_buf[n];
                }
                const double inv_sum = 1.0 / sum_e;
                float* odst = attn_out.data() + (static_cast<size_t>(t) * NQ + hq) * HD;
                double acc[128];
                std::memset(acc, 0, sizeof(acc));
                for (uint32_t n = 0; n < total_k; ++n) {
                    const double w = scores_buf[n] * inv_sum;
                    const float* vv = nullptr;
                    if (n < n_ctx) {
                        const uint32_t slot = (lo + n) % WIN;
                        vv = lv + static_cast<size_t>(slot) * KVDIM + kh * HD;
                    } else {
                        vv = vb.data() + static_cast<size_t>(n - n_ctx) * KVDIM + kh * HD;
                    }
                    for (uint32_t d = 0; d < HD; ++d) acc[d] += w * static_cast<double>(vv[d]);
                }
                for (uint32_t d = 0; d < HD; ++d) odst[d] = static_cast<float>(acc[d]);
            }
        }

        /* 4. O-proj + attention output conv (side 1) + residual add */
        cpu_linear_f32(attn_out.data(), w_o.data(), proj_out.data(), B, H, QDIM);
        cpu_grouped_conv_block(proj_out.data(), dyn.data(), w_ab.data(), 1U, x.data(), true, B, H);

        /* 5. Post-attention RMSNorm + MLP conv (side 0) + SwiGLU + MLP conv (side 1) + residual */
        cpu_rmsnorm_rows(x.data(), w_post_norm.data(), h.data(), B, H, eps);
        cpu_linear_f32(h.data(), w_mp.data(), dyn.data(), B, CDIM, H);
        cpu_grouped_conv_block(h.data(), dyn.data(), w_mb.data(), 0U, h_conv.data(), false, B, H);
        cpu_linear_f32(h_conv.data(), w_g.data(), gate.data(), B, INTER, H);
        cpu_linear_f32(h_conv.data(), w_u.data(), up.data(), B, INTER, H);
        for (size_t i = 0; i < static_cast<size_t>(B) * INTER; ++i) {
            const float gv = gate[i];
            const float sv = gv / (1.0f + std::exp(-gv));
            act[i] = sv * up[i];
        }
        cpu_linear_f32(act.data(), w_d.data(), proj_out.data(), B, H, INTER);
        cpu_grouped_conv_block(proj_out.data(), dyn.data(), w_mb.data(), 1U, x.data(), true, B, H);
    }

    /* Final RMSNorm -> out->h_final [B, H] */
    std::vector<float> w_fnorm, w_hproj;
    if (!ws.load_matrix(ws.sidecar ? &ws.sidecar->hdr.final_norm : nullptr, "norm.weight", {H}, w_fnorm)) return -25;
    if (!ws.load_matrix(ws.sidecar ? &ws.sidecar->hdr.selector_hidden_proj : nullptr,
                        "candidate_selector.hidden_projection.weight", {RANK, H}, w_hproj)) return -26;

    cpu_rmsnorm_rows(x.data(), w_fnorm.data(), out->h_final, B, H, eps);

    /* Selector hidden projection on draft rows 1..B-1 -> [K, 256] */
    const uint32_t K = B - 1U;
    cpu_linear_f32(out->h_final + H, w_hproj.data(), out->selector_g, K, RANK, H);

    if (!top16_cb) return 0;

    /* Obtain top-16 UNCAPPED unary logits from shared target lm_head */
    uint32_t flat_ids[STRATA_DFLASH2_MAX_DRAFT_K * STRATA_DFLASH2_SELECTOR_TOP_K];
    float    flat_unary[STRATA_DFLASH2_MAX_DRAFT_K * STRATA_DFLASH2_SELECTOR_TOP_K];
    int cb_rc = top16_cb(top16_user_ctx, out->h_final + H, K, flat_ids, flat_unary);
    if (cb_rc != 0) return -30;

    for (uint32_t t = 0; t < K; ++t) {
        for (uint32_t c = 0; c < TOP; ++c) {
            out->cand_ids[t][c]  = flat_ids[t * TOP + c];
            out->raw_unary[t][c] = flat_unary[t * TOP + c];
        }
    }

    /* Build full [K, 16, 16] selector lattice (optional softcap AFTER correction; disabled when cap <= 0) */
    float pred_vec[STRATA_DFLASH2_SELECTOR_RANK];
    float succ_vecs[STRATA_DFLASH2_SELECTOR_TOP_K][STRATA_DFLASH2_SELECTOR_RANK];
    for (uint32_t t = 0; t < K; ++t) {
        const float* gt = out->selector_g + static_cast<size_t>(t) * RANK;
        for (uint32_t c = 0; c < TOP; ++c) {
            if (!ws.load_codebook_row(false, out->cand_ids[t][c], succ_vecs[c])) return -31;
        }
        for (uint32_t p = 0; p < TOP; ++p) {
            const uint32_t pred_id = (t == 0U) ? anchor_id : out->cand_ids[t - 1U][p];
            if (t == 0U && p > 0U) {
                for (uint32_t c = 0; c < TOP; ++c) {
                    out->lattice_scores[0][p][c] = out->lattice_scores[0][0][c];
                }
                continue;
            }
            if (!ws.load_codebook_row(true, pred_id, pred_vec)) return -32;
            float pg[STRATA_DFLASH2_SELECTOR_RANK];
            for (uint32_t r = 0; r < RANK; ++r) pg[r] = pred_vec[r] * gt[r];
            for (uint32_t c = 0; c < TOP; ++c) {
                double dot = 0.0;
                for (uint32_t r = 0; r < RANK; ++r) {
                    dot += static_cast<double>(pg[r]) * static_cast<double>(succ_vecs[c][r]);
                }
                const float raw_s = out->raw_unary[t][c] + static_cast<float>(dot);
                out->lattice_scores[t][p][c] = apply_optional_softcap(raw_s, cap);
            }
        }
    }

    /* Walk K steps over the lattice */
    uint32_t prev_idx = 0U;
    const bool is_sampled = (temperature > 0.0f && std::isfinite(temperature));
    const float inv_t = is_sampled ? (1.0f / temperature) : 0.0f;

    for (uint32_t t = 0; t < K; ++t) {
        const float* sc = out->lattice_scores[t][prev_idx];
        uint32_t best = 0U;
        if (is_sampled) {
            float best_race = -std::numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < TOP; ++c) {
                const float u = strata_dflash2_bv_race_u32(draft_seed, anchor_pos + 1U + t, out->cand_ids[t][c]);
                const float gumbel = -std::log(-std::log(u));
                const float v = sc[c] * inv_t + gumbel;
                if (v > best_race) {
                    best_race = v;
                    best = c;
                }
            }
            float hi = -std::numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < TOP; ++c) hi = std::max(hi, sc[c]);
            double zt = 0.0;
            for (uint32_t c = 0; c < TOP; ++c) zt += std::exp(static_cast<double>((sc[c] - hi) * inv_t));
            for (uint32_t c = 0; c < TOP; ++c) {
                out->q_rows[t][c] = static_cast<float>(std::exp(static_cast<double>((sc[c] - hi) * inv_t)) / zt);
            }
            if (bv_mode) {
                /* CRITICAL BV INVARIANT: context-only pre-correction max softmax at T=1.0! */
                float hh = -std::numeric_limits<float>::infinity();
                float u_cap[STRATA_DFLASH2_SELECTOR_TOP_K];
                for (uint32_t c = 0; c < TOP; ++c) {
                    u_cap[c] = apply_optional_softcap(out->raw_unary[t][c], cap);
                    if (u_cap[c] > hh) hh = u_cap[c];
                }
                double z1 = 0.0;
                for (uint32_t c = 0; c < TOP; ++c) z1 += std::exp(static_cast<double>(u_cap[c] - hh));
                out->chances[t] = static_cast<float>(1.0 / z1);
            } else {
                const float top_v = sc[best];
                double z1 = 0.0;
                for (uint32_t c = 0; c < TOP; ++c) z1 += std::exp(static_cast<double>(sc[c] - top_v));
                out->chances[t] = static_cast<float>(1.0 / z1);
            }
        } else {
            for (uint32_t c = 1; c < TOP; ++c) {
                if (sc[c] > sc[best]) best = c;
            }
            for (uint32_t c = 0; c < TOP; ++c) out->q_rows[t][c] = (c == best) ? 1.0f : 0.0f;
            const float top_v = sc[best];
            double z1 = 0.0;
            for (uint32_t c = 0; c < TOP; ++c) z1 += std::exp(static_cast<double>(sc[c] - top_v));
            out->chances[t] = static_cast<float>(1.0 / z1);
        }
        out->draft_ids[t] = out->cand_ids[t][best];
        prev_idx = best;
    }

    return 0;
}

/* ============================================================================
 * 6. Public C API Entrypoints
 * ============================================================================ */

extern "C" {

int strata_dflash2_convert_hf(
    const StrataDFlash2ConvertConfig* cfg_in,
    StrataDFlash2QuantReport*         report_out
) {
    if (!cfg_in || !cfg_in->hf_dir || !cfg_in->out_path) return -1;
    const std::string hf_dir(cfg_in->hf_dir);
    const std::string out_path(cfg_in->out_path);

    const uint32_t backbone_dt  = cfg_in->backbone_dtype  ? cfg_in->backbone_dtype  : STRATA_DFLASH2_DTYPE_Q8_0;
    const uint32_t fc_dt        = cfg_in->fc_dtype        ? cfg_in->fc_dtype        : STRATA_DFLASH2_DTYPE_Q8_0;
    const uint32_t conv_proj_dt = cfg_in->conv_proj_dtype ? cfg_in->conv_proj_dtype : STRATA_DFLASH2_DTYPE_Q8_0;
    const uint32_t codebook_dt  = cfg_in->codebook_dtype  ? cfg_in->codebook_dtype  : STRATA_DFLASH2_DTYPE_F16;
    const uint32_t num_threads  = cfg_in->num_threads     ? std::min(cfg_in->num_threads, 16U) : 8U;

    if (!valid_linear_dtype(backbone_dt) || !valid_linear_dtype(fc_dt) ||
        !valid_linear_dtype(conv_proj_dt) || !valid_codebook_dtype(codebook_dt)) {
        std::fprintf(stderr, "[dflash2] ERROR: unsupported quantization dtype combination\n");
        return -2;
    }

    StrataDFlash2Header hdr{};
    hdr.magic               = STRATA_DFLASH2_MAGIC_U64;
    hdr.version             = STRATA_DFLASH2_FORMAT_VERSION;
    hdr.header_padded_bytes = STRATA_DFLASH2_HEADER_PADDED_BYTES;
    if (!parse_and_validate_dflash2_config(hf_dir, hdr)) return -3;

    SafetensorsFile sf;
    if (!sf.open(hf_dir + "/model.safetensors")) {
        std::fprintf(stderr, "[dflash2] ERROR: failed to open %s/model.safetensors\n", hf_dir.c_str());
        return -4;
    }
    const uint32_t expected_tensors = 6U + 15U * hdr.cfg.num_layers;
    if (sf.tensors.size() != expected_tensors) {
        std::fprintf(stderr, "[dflash2] ERROR: expected %u tensors in model.safetensors, found %zu\n",
                     expected_tensors, sf.tensors.size());
        return -5;
    }
    hdr.num_tensors = static_cast<uint32_t>(sf.tensors.size());

    const uint32_t H     = hdr.cfg.hidden_size;
    const uint32_t INTER = hdr.cfg.intermediate_size;
    const uint32_t HD    = hdr.cfg.head_dim;
    const uint32_t QDIM  = hdr.cfg.num_attention_heads * HD;
    const uint32_t KVDIM = hdr.cfg.num_key_value_heads * HD;
    const uint32_t CDIM  = 2U * hdr.cfg.conv_kernel_size * (H / hdr.cfg.conv_group_size);
    const uint32_t RANK  = hdr.cfg.selector_rank;
    const uint32_t TNH   = hdr.cfg.num_taps * H;
    const uint32_t V_UNP = hdr.cfg.vocab_size_unpadded;
    const uint32_t V_PAD = hdr.cfg.vocab_size_padded;

    uint64_t cursor = STRATA_DFLASH2_HEADER_PADDED_BYTES;
    std::vector<ConvertTask> tasks;
    tasks.reserve(expected_tensors);

    auto add_task = [&](const std::string& hf_name,
                        const std::vector<uint64_t>& hf_shape,
                        uint32_t dst_dtype,
                        uint32_t dst_r,
                        uint32_t dst_c,
                        StrataDFlash2TensorSlice& slot) -> bool {
        const uint16_t* p = sf.get_bf16(hf_name, hf_shape);
        if (!p) {
            std::fprintf(stderr, "[dflash2] ERROR: missing or mismatched tensor '%s'\n", hf_name.c_str());
            return false;
        }
        slot = alloc_slice(cursor, dst_dtype, dst_r, dst_c);
        ConvertTask t;
        t.name     = hf_name;
        t.src_bf16 = p;
        t.dst      = slot;
        t.src_rows = static_cast<uint32_t>(hf_shape[0]);
        t.cols     = dst_c;
        tasks.push_back(std::move(t));
        return true;
    };

    /* Global tensors */
    if (!add_task("fc.weight", {H, TNH}, fc_dt, H, TNH, hdr.fc)) return -6;
    if (!add_task("hidden_norm.weight", {H}, STRATA_DFLASH2_DTYPE_F32, H, 1U, hdr.hidden_norm)) return -6;
    if (!add_task("norm.weight", {H}, STRATA_DFLASH2_DTYPE_F32, H, 1U, hdr.final_norm)) return -6;
    if (!add_task("candidate_selector.hidden_projection.weight", {RANK, H},
                  STRATA_DFLASH2_DTYPE_F16, RANK, H, hdr.selector_hidden_proj)) return -6;
    /* Trim optional padded vocab rows when V_UNP < V_PAD (Inkling-2); exact full rows on Qwen4. */
    if (!add_task("candidate_selector.predecessor_codebook", {V_PAD, RANK},
                  codebook_dt, V_UNP, RANK, hdr.selector_pred_codebook)) return -6;
    if (!add_task("candidate_selector.successor_codebook", {V_PAD, RANK},
                  codebook_dt, V_UNP, RANK, hdr.selector_succ_codebook)) return -6;

    /* Decoder layers */
    uint64_t active_block_bytes = hdr.final_norm.bytes + hdr.selector_hidden_proj.bytes;
    uint64_t ctx_ingest_bytes   = hdr.fc.bytes + hdr.hidden_norm.bytes;

    for (uint32_t l = 0; l < hdr.cfg.num_layers; ++l) {
        StrataDFlash2LayerDesc& ld = hdr.layers[l];
        ld.layer_idx = l;
        const std::string pfx = "layers." + std::to_string(l) + ".";

        if (!add_task(pfx + "input_layernorm.weight", {H}, STRATA_DFLASH2_DTYPE_F32, H, 1U, ld.input_layernorm)) return -7;
        if (!add_task(pfx + "post_attention_layernorm.weight", {H}, STRATA_DFLASH2_DTYPE_F32, H, 1U, ld.post_attention_layernorm)) return -7;
        if (!add_task(pfx + "self_attn.q_norm.weight", {HD}, STRATA_DFLASH2_DTYPE_F32, HD, 1U, ld.q_norm)) return -7;
        if (!add_task(pfx + "self_attn.k_norm.weight", {HD}, STRATA_DFLASH2_DTYPE_F32, HD, 1U, ld.k_norm)) return -7;

        if (!add_task(pfx + "self_attn.q_proj.weight", {QDIM, H}, backbone_dt, QDIM, H, ld.q_proj)) return -7;
        if (!add_task(pfx + "self_attn.k_proj.weight", {KVDIM, H}, backbone_dt, KVDIM, H, ld.k_proj)) return -7;
        if (!add_task(pfx + "self_attn.v_proj.weight", {KVDIM, H}, backbone_dt, KVDIM, H, ld.v_proj)) return -7;
        if (!add_task(pfx + "self_attn.o_proj.weight", {H, QDIM}, backbone_dt, H, QDIM, ld.o_proj)) return -7;

        if (!add_task(pfx + "mlp.gate_proj.weight", {INTER, H}, backbone_dt, INTER, H, ld.gate_proj)) return -7;
        if (!add_task(pfx + "mlp.up_proj.weight", {INTER, H}, backbone_dt, INTER, H, ld.up_proj)) return -7;
        if (!add_task(pfx + "mlp.down_proj.weight", {H, INTER}, backbone_dt, H, INTER, ld.down_proj)) return -7;

        if (!add_task(pfx + "attention_conv.base_kernel", {2, 2, H}, STRATA_DFLASH2_DTYPE_F32, 4U, H, ld.attn_conv_base)) return -7;
        if (!add_task(pfx + "attention_conv.kernel_projection.weight", {CDIM, H}, conv_proj_dt, CDIM, H, ld.attn_conv_proj)) return -7;
        if (!add_task(pfx + "mlp_conv.base_kernel", {2, 2, H}, STRATA_DFLASH2_DTYPE_F32, 4U, H, ld.mlp_conv_base)) return -7;
        if (!add_task(pfx + "mlp_conv.kernel_projection.weight", {CDIM, H}, conv_proj_dt, CDIM, H, ld.mlp_conv_proj)) return -7;

        active_block_bytes +=
            ld.input_layernorm.bytes + ld.post_attention_layernorm.bytes +
            ld.q_norm.bytes + ld.k_norm.bytes +
            ld.q_proj.bytes + ld.k_proj.bytes + ld.v_proj.bytes + ld.o_proj.bytes +
            ld.gate_proj.bytes + ld.up_proj.bytes + ld.down_proj.bytes +
            ld.attn_conv_base.bytes + ld.attn_conv_proj.bytes +
            ld.mlp_conv_base.bytes + ld.mlp_conv_proj.bytes;
        ctx_ingest_bytes += ld.k_proj.bytes + ld.v_proj.bytes + ld.k_norm.bytes;
    }

    if (tasks.size() != expected_tensors) return -8;

    /* Sparse gather ~209 rows x 256 x 2B (~107 KiB) per stream from codebooks */
    active_block_bytes += 209ULL * RANK * ((codebook_dt == STRATA_DFLASH2_DTYPE_F16) ? 2ULL : 1ULL);

    hdr.total_file_bytes         = align_up_u64(cursor, STRATA_DFLASH2_PAGE_BYTES);
    hdr.active_bytes_per_block   = active_block_bytes;
    hdr.ctx_ingest_bytes_per_tok = ctx_ingest_bytes;
    hdr.kv_ring_bytes_per_stream =
        static_cast<uint64_t>(hdr.cfg.num_layers) * 2ULL *
        hdr.cfg.sliding_window * KVDIM * 2ULL;

    std::vector<uint8_t> blob(static_cast<size_t>(hdr.total_file_bytes), 0U);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));

    std::vector<StrataDFlash2TensorMetric> metrics(tasks.size());
    std::atomic<size_t> next_idx{0};
    std::atomic<bool>   had_error{false};

    auto worker = [&]() {
        while (!had_error.load(std::memory_order_relaxed)) {
            const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= tasks.size()) break;
            if (!convert_and_measure_task(tasks[i], blob.data(), &metrics[i])) {
                had_error.store(true, std::memory_order_relaxed);
                break;
            }
        }
    };

    std::vector<std::thread> threads;
    const uint32_t nw = std::max(1U, std::min<uint32_t>(num_threads, static_cast<uint32_t>(tasks.size())));
    threads.reserve(nw);
    for (uint32_t t = 0; t < nw; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    if (had_error.load()) {
        std::fprintf(stderr, "[dflash2] ERROR: NaN/Inf or quantization failure during conversion\n");
        return -9;
    }

    /* Atomic write to out_path via temporary sibling file */
    const std::string tmp_path = out_path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        std::fprintf(stderr, "[dflash2] ERROR: cannot create %s (errno=%d)\n", tmp_path.c_str(), errno);
        return -10;
    }
    const bool wrote = write_all_fd(fd, blob.data(), blob.size());
    const int close_rc = ::close(fd);
    if (!wrote || close_rc != 0) {
        ::unlink(tmp_path.c_str());
        std::fprintf(stderr, "[dflash2] ERROR: failed writing %s\n", tmp_path.c_str());
        return -11;
    }
    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        std::fprintf(stderr, "[dflash2] ERROR: failed renaming %s -> %s\n", tmp_path.c_str(), out_path.c_str());
        return -12;
    }

    if (report_out) {
        std::memset(report_out, 0, sizeof(*report_out));
        report_out->num_metrics            = static_cast<uint32_t>(std::min<size_t>(metrics.size(), STRATA_DFLASH2_MAX_REPORT_TENSORS));
        report_out->total_file_bytes       = hdr.total_file_bytes;
        report_out->active_bytes_per_block = hdr.active_bytes_per_block;
        report_out->min_cosine             = 1.0;
        report_out->min_snr_db             = 120.0;
        report_out->f16_min_cosine         = 1.0;
        double q4_cos_sum = 0.0, q4_snr_sum = 0.0;
        double q8_cos_sum = 0.0, q8_snr_sum = 0.0;
        uint32_t n_q4 = 0U, n_q8 = 0U;
        for (uint32_t i = 0; i < report_out->num_metrics; ++i) {
            const auto& m = metrics[i];
            report_out->metrics[i] = m;
            if (m.cosine < report_out->min_cosine) report_out->min_cosine = m.cosine;
            if (m.snr_db < report_out->min_snr_db) report_out->min_snr_db = m.snr_db;
            if (m.dtype == STRATA_DFLASH2_DTYPE_Q4_A) {
                q4_cos_sum += m.cosine;
                q4_snr_sum += m.snr_db;
                ++n_q4;
            } else if (m.dtype == STRATA_DFLASH2_DTYPE_Q8_0) {
                q8_cos_sum += m.cosine;
                q8_snr_sum += m.snr_db;
                ++n_q8;
            } else if (m.dtype == STRATA_DFLASH2_DTYPE_F16) {
                if (m.cosine < report_out->f16_min_cosine) report_out->f16_min_cosine = m.cosine;
            }
        }
        report_out->q4a_mean_cosine = (n_q4 > 0U) ? (q4_cos_sum / n_q4) : 1.0;
        report_out->q4a_mean_snr_db = (n_q4 > 0U) ? (q4_snr_sum / n_q4) : 120.0;
        report_out->q8_mean_cosine  = (n_q8 > 0U) ? (q8_cos_sum / n_q8) : 1.0;
        report_out->q8_mean_snr_db  = (n_q8 > 0U) ? (q8_snr_sum / n_q8) : 120.0;
    }

    return 0;
}

static bool validate_slice(const StrataDFlash2TensorSlice& sl, uint64_t total_bytes) {
    if (sl.dtype == STRATA_DFLASH2_DTYPE_NONE) return false;
    if ((sl.offset & (STRATA_DFLASH2_TENSOR_ALIGN - 1ULL)) != 0ULL) return false;
    if (sl.offset < STRATA_DFLASH2_HEADER_PADDED_BYTES) return false;
    const uint64_t expected_bytes = tensor_slice_bytes(sl.dtype, sl.shape0, sl.shape1);
    if (expected_bytes == 0ULL || sl.bytes != expected_bytes) return false;
    if (sl.offset + sl.bytes > total_bytes) return false;
    return true;
}

int strata_dflash2_load_sidecar(
    const char*           path,
    StrataDFlash2Sidecar* out_sidecar
) {
    if (!path || !out_sidecar) return -1;
    std::memset(out_sidecar, 0, sizeof(*out_sidecar));
    out_sidecar->fd = -1;

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(STRATA_DFLASH2_HEADER_PADDED_BYTES)) {
        ::close(fd);
        return -3;
    }
    const size_t fsize = static_cast<size_t>(st.st_size);
    if ((fsize % STRATA_DFLASH2_PAGE_BYTES) != 0U) {
        ::close(fd);
        return -4;
    }
    void* base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        ::close(fd);
        return -5;
    }

    StrataDFlash2Header hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic != STRATA_DFLASH2_MAGIC_U64 ||
        hdr.version != STRATA_DFLASH2_FORMAT_VERSION ||
        hdr.header_padded_bytes != STRATA_DFLASH2_HEADER_PADDED_BYTES ||
        hdr.total_file_bytes != static_cast<uint64_t>(fsize) ||
        hdr.cfg.num_layers == 0U || hdr.cfg.num_layers > STRATA_DFLASH2_MAX_LAYERS ||
        hdr.cfg.hidden_size < 256U || hdr.cfg.hidden_size > STRATA_DFLASH2_HIDDEN_SIZE ||
        hdr.cfg.num_taps == 0U || hdr.cfg.num_taps > STRATA_DFLASH2_MAX_TAPS ||
        hdr.cfg.block_size < 2U || hdr.cfg.block_size > STRATA_DFLASH2_BLOCK_SIZE) {
        munmap(base, fsize);
        ::close(fd);
        return -6;
    }

    bool ok = true;
    ok = ok && validate_slice(hdr.fc, hdr.total_file_bytes);
    ok = ok && validate_slice(hdr.hidden_norm, hdr.total_file_bytes);
    ok = ok && validate_slice(hdr.final_norm, hdr.total_file_bytes);
    ok = ok && validate_slice(hdr.selector_hidden_proj, hdr.total_file_bytes);
    ok = ok && validate_slice(hdr.selector_pred_codebook, hdr.total_file_bytes);
    ok = ok && validate_slice(hdr.selector_succ_codebook, hdr.total_file_bytes);
    for (uint32_t l = 0; l < hdr.cfg.num_layers && ok; ++l) {
        const auto& ld = hdr.layers[l];
        ok = ok && validate_slice(ld.input_layernorm, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.post_attention_layernorm, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.q_norm, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.k_norm, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.q_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.k_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.v_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.o_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.gate_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.up_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.down_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.attn_conv_base, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.attn_conv_proj, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.mlp_conv_base, hdr.total_file_bytes);
        ok = ok && validate_slice(ld.mlp_conv_proj, hdr.total_file_bytes);
    }
    if (!ok) {
        munmap(base, fsize);
        ::close(fd);
        return -7;
    }

    std::snprintf(out_sidecar->path, sizeof(out_sidecar->path), "%s", path);
    out_sidecar->fd   = fd;
    out_sidecar->base = base;
    out_sidecar->size = fsize;
    out_sidecar->hdr  = hdr;
    return 0;
}

void strata_dflash2_free_sidecar(StrataDFlash2Sidecar* sidecar) {
    if (!sidecar) return;
    if (sidecar->base && sidecar->base != MAP_FAILED) {
        munmap(sidecar->base, sidecar->size);
    }
    if (sidecar->fd >= 0) {
        ::close(sidecar->fd);
    }
    std::memset(sidecar, 0, sizeof(*sidecar));
    sidecar->fd = -1;
}

int strata_dflash2_resolve_path(
    const char* bundle_dir,
    char*       out_path,
    size_t      out_cap
) {
    if (!out_path || out_cap < 16U) return 0;
    auto exists_file = [](const std::string& p) -> bool {
        struct stat st;
        return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
               st.st_size >= static_cast<off_t>(STRATA_DFLASH2_HEADER_PADDED_BYTES);
    };

    if (bundle_dir && bundle_dir[0] != '\0') {
        std::string b(bundle_dir);
        if (exists_file(b)) {
            std::snprintf(out_path, out_cap, "%s", b.c_str());
            return 1;
        }
        std::string candidate = b + "/" + STRATA_DFLASH2_FILENAME;
        if (exists_file(candidate)) {
            std::snprintf(out_path, out_cap, "%s", candidate.c_str());
            return 1;
        }
    }

    const char* def_path = STRATA_DFLASH2_DEFAULT_PATH;
    if (def_path && exists_file(def_path)) {
        std::snprintf(out_path, out_cap, "%s", def_path);
        return 1;
    }
    return 0;
}

int strata_dflash2_resolve_qwen4_path(
    const char* bundle_dir,
    char*       out_path,
    size_t      out_cap
) {
    if (!out_path || out_cap < 16U) return 0;
    auto exists_file = [](const std::string& p) -> bool {
        struct stat st;
        return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
               st.st_size >= static_cast<off_t>(STRATA_DFLASH2_HEADER_PADDED_BYTES);
    };

    if (bundle_dir && bundle_dir[0] != '\0') {
        std::string b(bundle_dir);
        if (exists_file(b)) {
            std::snprintf(out_path, out_cap, "%s", b.c_str());
            return 1;
        }
        std::string candidate = b + "/" + STRATA_DFLASH2_QWEN4_FILENAME;
        if (exists_file(candidate)) {
            std::snprintf(out_path, out_cap, "%s", candidate.c_str());
            return 1;
        }
    }

    const char* def_path = STRATA_DFLASH2_QWEN4_DEFAULT_PATH;
    if (def_path && exists_file(def_path)) {
        std::snprintf(out_path, out_cap, "%s", def_path);
        return 1;
    }
    return 0;
}

StrataDFlash2CpuCtx* strata_dflash2_cpu_ctx_create_for_cfg(const StrataDFlash2Config* cfg) {
    auto* ctx = new StrataDFlash2CpuCtx();
    const uint32_t nl  = cfg ? cfg->num_layers : STRATA_DFLASH2_NUM_LAYERS;
    const uint32_t win = cfg ? cfg->sliding_window : STRATA_DFLASH2_SLIDING_WINDOW;
    const uint32_t kv  = cfg ? (cfg->num_key_value_heads * cfg->head_dim) : STRATA_DFLASH2_KV_DIM;
    const size_t ring_elems = static_cast<size_t>(nl) * win * kv;
    ctx->num_layers     = nl;
    ctx->sliding_window = win;
    ctx->kv_dim         = kv;
    ctx->ring_k.assign(ring_elems, 0.0f);
    ctx->ring_v.assign(ring_elems, 0.0f);
    ctx->from_pos       = 0U;
    ctx->end_pos        = 0U;
    return ctx;
}

StrataDFlash2CpuCtx* strata_dflash2_cpu_ctx_create(void) {
    return strata_dflash2_cpu_ctx_create_for_cfg(nullptr);
}

void strata_dflash2_cpu_ctx_destroy(StrataDFlash2CpuCtx* ctx) {
    delete ctx;
}

void strata_dflash2_cpu_ctx_reset(StrataDFlash2CpuCtx* ctx) {
    if (!ctx) return;
    std::fill(ctx->ring_k.begin(), ctx->ring_k.end(), 0.0f);
    std::fill(ctx->ring_v.begin(), ctx->ring_v.end(), 0.0f);
    ctx->from_pos = 0U;
    ctx->end_pos  = 0U;
}

int strata_dflash2_cpu_ingest_ctx(
    const StrataDFlash2Sidecar* sidecar,
    StrataDFlash2CpuCtx*        ctx,
    const float*                taps_f32,
    uint32_t                    n_ctx,
    uint32_t                    pos0
) {
    if (!sidecar || !sidecar->base) return -1;
    CpuWeightSource ws{sidecar, nullptr, sidecar->hdr.cfg};
    return cpu_ingest_ctx_impl(ws, ctx, taps_f32, n_ctx, pos0);
}

int strata_dflash2_cpu_ref_block_len(
    const StrataDFlash2Sidecar* sidecar,
    const StrataDFlash2CpuCtx*  ctx,
    const float*                block_embeds_f32,
    uint32_t                    block_len,
    uint32_t                    anchor_id,
    uint32_t                    anchor_pos,
    StrataDFlash2Top16Callback  top16_cb,
    void*                       top16_user_ctx,
    float                       temperature,
    uint64_t                    draft_seed,
    bool                        bv_mode,
    StrataDFlash2CpuBlockOut*   out
) {
    if (!sidecar || !sidecar->base) return -1;
    CpuWeightSource ws{sidecar, nullptr, sidecar->hdr.cfg};
    return cpu_ref_block_impl(ws, ctx, block_embeds_f32, block_len, anchor_id, anchor_pos,
                              top16_cb, top16_user_ctx, temperature, draft_seed, bv_mode, out);
}

int strata_dflash2_cpu_ref_block(
    const StrataDFlash2Sidecar* sidecar,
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
) {
    if (!sidecar || !sidecar->base) return -1;
    return strata_dflash2_cpu_ref_block_len(sidecar, ctx, block_embeds_f32, sidecar->hdr.cfg.block_size,
                                            anchor_id, anchor_pos, top16_cb, top16_user_ctx,
                                            temperature, draft_seed, bv_mode, out);
}

int strata_dflash2_cpu_ingest_ctx_hf(
    const char*          hf_dir,
    StrataDFlash2CpuCtx* ctx,
    const float*         taps_f32,
    uint32_t             n_ctx,
    uint32_t             pos0
) {
    if (!hf_dir) return -1;
    StrataDFlash2Header hdr{};
    if (!parse_and_validate_dflash2_config(hf_dir, hdr)) return -3;
    SafetensorsFile sf;
    if (!sf.open(std::string(hf_dir) + "/model.safetensors")) return -2;
    CpuWeightSource ws{nullptr, &sf, hdr.cfg};
    return cpu_ingest_ctx_impl(ws, ctx, taps_f32, n_ctx, pos0);
}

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
) {
    if (!hf_dir) return -1;
    StrataDFlash2Header hdr{};
    if (!parse_and_validate_dflash2_config(hf_dir, hdr)) return -3;
    SafetensorsFile sf;
    if (!sf.open(std::string(hf_dir) + "/model.safetensors")) return -2;
    CpuWeightSource ws{nullptr, &sf, hdr.cfg};
    return cpu_ref_block_impl(ws, ctx, block_embeds_f32, hdr.cfg.block_size, anchor_id, anchor_pos,
                              top16_cb, top16_user_ctx, temperature, draft_seed, bv_mode, out);
}

} /* extern "C" */
