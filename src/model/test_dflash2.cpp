/*
 * STRATA-APEX — Phase P2A Verification Suite (`test_dflash2`)
 *
 * File: src/model/test_dflash2.cpp
 *
 * Comprehensive 4-part verification suite for `incoai/Inkling-2-Mini-DFlash2`:
 *   Test 1: HF -> `inkling2_dflash2.strata` conversion, header/alignment/mmap validation,
 *           corruption rejection, and per-tensor quantization SNR/cosine audit.
 *   Test 2: CPU FP32 DFlash2 single-block forward parity vs independent Python 3 + Accelerate
 *           `sglang_inkling_dflash2.py` oracle on real HF BF16 weights (incl. SWA-2048 ring
 *           wraparound, 2-tap dynamic grouped conv, QK-norm + NeoX RoPE, non-causal block
 *           attention, SwiGLU MLP, and `after_correction` softcap=30.0 candidate selector),
 *           plus `Q4_A` sidecar vs BF16 fidelity & BV context-only `chances` invariance.
 *   Test 3: Exact Block Verification analytical distribution proofs (`< 1e-12` max L-inf error)
 *           for greedy (`T=0`), sparse `top_k 1..64` (incl. `top_p < 1` & `min_p`), stopping-rule
 *           caps vs non-stopping-rule negative control, 17-outcome full-vocab `top_k=0` (incl.
 *           zero overlap, identical `q=p`, tiny `z_out`, covered `z_out=0`, unmasked negative
 *           control), BV >= Leviathan analytical dominance, and 200k-trial Monte Carlo check.
 *   Test 4: Apple M5 Max calibrated VCAP dynamic verify-width planner across `B = 1, 2, 4, 8`
 *           and ultra-hard/hard/medium/MT-Bench prose + code/math + mixed heterogeneous batches,
 *           Landing calibration convergence, and online EMA latency hooks.
 */

#include "../../include/strata_dflash2.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                      \
                         __FILE__, __LINE__, ##__VA_ARGS__);                       \
        }                                                                          \
    } while (0)

static const char* dtype_name(uint32_t dt) {
    switch (dt) {
        case STRATA_DFLASH2_DTYPE_F32:  return "F32";
        case STRATA_DFLASH2_DTYPE_F16:  return "F16";
        case STRATA_DFLASH2_DTYPE_Q8_0: return "Q8_0";
        case STRATA_DFLASH2_DTYPE_Q4_A: return "Q4_A";
        default:                        return "NONE";
    }
}

static bool file_exists(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static std::string default_hf_dir() {
    const char* env = std::getenv("STRATA_DFLASH2_HF_DIR");
    if (env && env[0] != '\0') return std::string(env);
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        std::string p = std::string(home) + "/.cache/strata/hf-inkling-2-mini-dflash2";
        if (file_exists(p + "/model.safetensors")) return p;
    }
    return std::string(STRATA_DFLASH2_DEFAULT_HF_DIR);
}

static std::string default_out_sidecar_path() {
    const char* env = std::getenv("STRATA_DFLASH2_SIDECAR");
    if (env && env[0] != '\0') return std::string(env);
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return std::string(home) + "/.cache/strata/inkling2_dflash2.strata";
    }
    return std::string(STRATA_DFLASH2_DEFAULT_PATH);
}

static void vec_metrics(
    const float* a,
    const float* b,
    size_t       n,
    double*      cos_out,
    double*      snr_db_out,
    double*      max_abs_out
) {
    double dot = 0.0, na2 = 0.0, nb2 = 0.0, err2 = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double de = va - vb;
        dot  += va * vb;
        na2  += va * va;
        nb2  += vb * vb;
        err2 += de * de;
        const double ae = std::fabs(de);
        if (ae > mx) mx = ae;
    }
    const double denom = std::sqrt(na2 * nb2);
    *cos_out     = (denom > 0.0) ? std::min(1.0, dot / denom) : 1.0;
    *snr_db_out  = (err2 > 0.0) ? (10.0 * std::log10(na2 / err2)) : 120.0;
    *max_abs_out = mx;
}

static float det_rand_f32(uint64_t seed, uint64_t idx, float scale) {
    const double u = strata_dflash2_bv_uniform(seed, idx, 0xA5A5ULL);
    return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
}

/* ============================================================================
 * TEST 1: HF -> Sidecar Conversion, Alignment/Mmap Validation & Quant SNR Audit
 * ============================================================================ */

static void run_test_1_convert_and_mmap(const std::string& hf_dir, const std::string& out_path) {
    std::printf("\n=== TEST 1: HF -> inkling2_dflash2.strata Conversion, Mmap & Per-Tensor SNR ===\n");
    CHECK(file_exists(hf_dir + "/config.json"), "HF config.json missing in %s", hf_dir.c_str());
    CHECK(file_exists(hf_dir + "/model.safetensors"), "HF model.safetensors missing in %s", hf_dir.c_str());

    const auto t0 = std::chrono::steady_clock::now();
    StrataDFlash2ConvertConfig cfg{};
    cfg.hf_dir          = hf_dir.c_str();
    cfg.out_path        = out_path.c_str();
    cfg.backbone_dtype  = STRATA_DFLASH2_DTYPE_Q8_0;
    cfg.fc_dtype        = STRATA_DFLASH2_DTYPE_Q8_0;
    cfg.conv_proj_dtype = STRATA_DFLASH2_DTYPE_Q8_0;
    cfg.codebook_dtype  = STRATA_DFLASH2_DTYPE_F16;
    cfg.num_threads     = 8U;

    StrataDFlash2QuantReport rep{};
    const int rc = strata_dflash2_convert_hf(&cfg, &rep);
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(rc == 0, "strata_dflash2_convert_hf (Q8_0 default) failed with rc=%d", rc);
    if (rc != 0) return;

    std::printf("  Converted %u tensors (Q8_0 default) in %.2f s -> %s\n", rep.num_metrics, elapsed_s, out_path.c_str());
    std::printf("  Sidecar size      : %.2f MiB (%llu bytes, 16 KiB aligned)\n",
                static_cast<double>(rep.total_file_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(rep.total_file_bytes));
    std::printf("  Active blk read   : %.2f MiB / hold (excl. shared target LM head)\n",
                static_cast<double>(rep.active_bytes_per_block) / (1024.0 * 1024.0));
    std::printf("  Quant summary     : Q8_0 mean cos=%.7f SNR=%.2f dB | F16 min cos=%.7f\n",
                rep.q8_mean_cosine, rep.q8_mean_snr_db, rep.f16_min_cosine);

    /* Find worst tensor by cosine */
    uint32_t worst_idx = 0U;
    for (uint32_t i = 1; i < rep.num_metrics; ++i) {
        if (rep.metrics[i].cosine < rep.metrics[worst_idx].cosine) worst_idx = i;
    }
    std::printf("  Worst tensor      : %s (%s [%u,%u]) cos=%.7f SNR=%.2f dB max_err=%.5f\n",
                rep.metrics[worst_idx].name, dtype_name(rep.metrics[worst_idx].dtype),
                rep.metrics[worst_idx].shape0, rep.metrics[worst_idx].shape1,
                rep.metrics[worst_idx].cosine, rep.metrics[worst_idx].snr_db,
                rep.metrics[worst_idx].max_abs_err);

    CHECK(rep.num_metrics == 81U, "Expected 81 tensor metrics, got %u", rep.num_metrics);
    CHECK((rep.total_file_bytes % STRATA_DFLASH2_PAGE_BYTES) == 0ULL, "Sidecar not 16 KiB aligned");
    CHECK(rep.f16_min_cosine >= 0.999999, "F16 min_cos=%.7f < 0.999999", rep.f16_min_cosine);
    CHECK(rep.q8_mean_cosine >= 0.99995, "Q8_0 mean_cos=%.7f < 0.99995", rep.q8_mean_cosine);
    CHECK(rep.q8_mean_snr_db >= 42.0, "Q8_0 mean_snr=%.2f dB < 42.0 dB", rep.q8_mean_snr_db);

    /* Also validate optional Q4_A conversion roundtrip + per-tensor SNR to a temporary file */
    const std::string q4_tmp = "/tmp/strata_dflash2_q4a_" + std::to_string(static_cast<long>(getpid())) + ".strata";
    StrataDFlash2ConvertConfig q4_cfg = cfg;
    q4_cfg.out_path       = q4_tmp.c_str();
    q4_cfg.backbone_dtype = STRATA_DFLASH2_DTYPE_Q4_A;
    StrataDFlash2QuantReport q4_rep{};
    CHECK(strata_dflash2_convert_hf(&q4_cfg, &q4_rep) == 0, "Q4_A sidecar conversion failed");
    std::printf("  Optional Q4_A     : %.2f MiB (active %.2f MiB) | Q4_A mean cos=%.6f SNR=%.2f dB\n",
                static_cast<double>(q4_rep.total_file_bytes) / (1024.0 * 1024.0),
                static_cast<double>(q4_rep.active_bytes_per_block) / (1024.0 * 1024.0),
                q4_rep.q4a_mean_cosine, q4_rep.q4a_mean_snr_db);
    CHECK(q4_rep.q4a_mean_cosine >= 0.995 && q4_rep.q4a_mean_snr_db >= 20.0, "Q4_A weight metrics");
    ::unlink(q4_tmp.c_str());

    /* Load sidecar via zero-copy mmap and validate every config & alignment invariant */
    StrataDFlash2Sidecar sc{};
    const int lrc = strata_dflash2_load_sidecar(out_path.c_str(), &sc);
    CHECK(lrc == 0, "strata_dflash2_load_sidecar failed with rc=%d", lrc);
    if (lrc == 0) {
        CHECK(sc.hdr.magic == STRATA_DFLASH2_MAGIC_U64, "Bad magic");
        CHECK(sc.hdr.version == STRATA_DFLASH2_FORMAT_VERSION, "Bad version");
        CHECK(sc.hdr.cfg.num_layers == 5U, "num_layers != 5");
        CHECK(sc.hdr.cfg.hidden_size == 2304U, "hidden_size != 2304");
        CHECK(sc.hdr.cfg.intermediate_size == 6912U, "intermediate_size != 6912");
        CHECK(sc.hdr.cfg.num_attention_heads == 32U && sc.hdr.cfg.num_key_value_heads == 8U && sc.hdr.cfg.head_dim == 128U,
              "Bad attention head geometry");
        CHECK(sc.hdr.cfg.sliding_window == 2048U && sc.hdr.cfg.block_size == 8U, "Bad SWA/block_size");
        CHECK(sc.hdr.cfg.mask_token_id == 200056U, "Bad mask_token_id");
        CHECK(sc.hdr.cfg.target_layer_ids[0] == 5U && sc.hdr.cfg.target_layer_ids[1] == 23U &&
              sc.hdr.cfg.target_layer_ids[2] == 41U && sc.hdr.cfg.target_layer_ids[3] == 48U,
              "Bad target_layer_ids");
        CHECK(sc.hdr.cfg.conv_kernel_size == 2U && sc.hdr.cfg.conv_group_size == 16U, "Bad conv params");
        CHECK(sc.hdr.cfg.selector_rank == 256U && sc.hdr.cfg.selector_top_k == 16U, "Bad selector params");
        CHECK(sc.hdr.cfg.selector_softcap_mode == STRATA_DFLASH2_SOFTCAP_AFTER_CORRECTION, "Bad softcap mode");
        CHECK(std::fabs(sc.hdr.cfg.final_logit_softcapping - 30.0f) < 1e-6f, "Bad softcap");
        CHECK(sc.hdr.kv_ring_bytes_per_stream == 40ULL * 1024ULL * 1024ULL,
              "Expected 40 MiB KV ring per stream, got %llu",
              static_cast<unsigned long long>(sc.hdr.kv_ring_bytes_per_stream));

        /* Verify path resolver finds our generated sidecar */
        char resolved[512];
        CHECK(strata_dflash2_resolve_path(out_path.c_str(), resolved, sizeof(resolved)) == 1,
              "strata_dflash2_resolve_path failed for explicit sidecar path");
        strata_dflash2_free_sidecar(&sc);
    }

    /* Negative test: truncated/bad-magic file must be rejected cleanly */
    const std::string bad_path = "/tmp/strata_dflash2_bad_" + std::to_string(static_cast<long>(getpid())) + ".strata";
    FILE* bf = std::fopen(bad_path.c_str(), "wb");
    if (bf) {
        std::vector<uint8_t> zeros(STRATA_DFLASH2_PAGE_BYTES, 0U);
        std::fwrite(zeros.data(), 1, zeros.size(), bf);
        std::fclose(bf);
        StrataDFlash2Sidecar bad_sc{};
        CHECK(strata_dflash2_load_sidecar(bad_path.c_str(), &bad_sc) < 0,
              "Bad-magic sidecar should be rejected");
        ::unlink(bad_path.c_str());
    }
}

/* ============================================================================
 * TEST 2: CPU FP32 Oracle vs Independent Python (`sglang_inkling_dflash2.py`)
 *         + Quantized Sidecar vs BF16 End-to-End Parity + BV Chance Invariance
 * ============================================================================ */

struct FixedTop16 {
    uint32_t ids[STRATA_DFLASH2_MAX_DRAFT_K][STRATA_DFLASH2_SELECTOR_TOP_K];
    float    unary[STRATA_DFLASH2_MAX_DRAFT_K][STRATA_DFLASH2_SELECTOR_TOP_K];
};

static int fixed_top16_cb(
    void*     user_ctx,
    const float* /*h_final_rows*/,
    uint32_t  num_rows,
    uint32_t* out_ids,
    float*    out_unary
) {
    const auto* fx = static_cast<const FixedTop16*>(user_ctx);
    for (uint32_t t = 0; t < num_rows; ++t) {
        for (uint32_t c = 0; c < STRATA_DFLASH2_SELECTOR_TOP_K; ++c) {
            out_ids[t * STRATA_DFLASH2_SELECTOR_TOP_K + c]   = fx->ids[t][c];
            out_unary[t * STRATA_DFLASH2_SELECTOR_TOP_K + c] = fx->unary[t][c];
        }
    }
    return 0;
}

static bool write_bin_file(const std::string& path, const void* data, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = (std::fwrite(data, 1, bytes, f) == bytes);
    std::fclose(f);
    return ok;
}

static bool read_bin_file(const std::string& path, void* data, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    const bool ok = (std::fread(data, 1, bytes, f) == bytes);
    std::fclose(f);
    return ok;
}

/* Independent Python 3 + Apple Accelerate `sglang_inkling_dflash2.py` verbatim oracle.
 * Uses pure Python stdlib (`struct`, `json`, `math`, `ctypes` + `Accelerate.cblas_sgemm`). */
static const char* kPythonDFlash2OracleSrc = R"PY(
import ctypes, json, math, os, struct, sys

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
cblas_sgemm = acc.cblas_sgemm
cblas_sgemm.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_float,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_float,
    ctypes.c_void_p, ctypes.c_int,
]
cblas_sgemm.restype = None

CBLAS_ROW_MAJOR = 101
CBLAS_NO_TRANS  = 111
CBLAS_TRANS     = 112

def make_f32_buf(vals):
    return (ctypes.c_float * len(vals))(*vals)

def load_bf16_as_f32_ctypes(f, data_start, entry):
    s, e = entry["data_offsets"]
    f.seek(data_start + s)
    raw = f.read(e - s)
    n = len(raw) // 2
    out = bytearray(n * 4)
    memoryview(out).cast("H")[1::2] = memoryview(raw).cast("H")
    return (ctypes.c_float * n).from_buffer(out), out

def load_bf16_row_list(f, data_start, entry, row_idx, cols):
    s, _ = entry["data_offsets"]
    f.seek(data_start + s + row_idx * cols * 2)
    raw = f.read(cols * 2)
    out = bytearray(cols * 4)
    memoryview(out).cast("H")[1::2] = memoryview(raw).cast("H")
    return list(struct.unpack(f"<{cols}f", out))

def linear(X_list, W_c, M, N, K):
    X_c = make_f32_buf(X_list)
    Y_c = (ctypes.c_float * (M * N))()
    cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                M, N, K, 1.0,
                ctypes.addressof(X_c), K,
                ctypes.addressof(W_c), K,
                0.0, ctypes.addressof(Y_c), N)
    return list(Y_c)

def rmsnorm(X, W, rows, dim, eps=1e-6):
    out = [0.0] * (rows * dim)
    for r in range(rows):
        off = r * dim
        s = 0.0
        for c in range(dim):
            v = X[off + c]
            s += v * v
        inv = 1.0 / math.sqrt(s / dim + eps)
        for c in range(dim):
            out[off + c] = X[off + c] * inv * W[c]
    return out

def rope_neox_head(vec, pos, theta=10000.0):
    hd = len(vec)
    half = hd // 2
    out = list(vec)
    for d in range(half):
        inv = theta ** (-2.0 * d / hd)
        ang = pos * inv
        c = math.cos(ang)
        s = math.sin(ang)
        a, b = vec[d], vec[d + half]
        out[d] = a * c - b * s
        out[d + half] = b * c + a * s
    return out

def grouped_conv(z, dyn, base, side, B, H, group_size=16):
    # Matches sglang_dflash.py:_grouped_conv verbatim
    G = H // group_size
    out = [0.0] * (B * H)
    b0_off = (side * 2 + 0) * H
    b1_off = (side * 2 + 1) * H
    for t in range(B):
        d0_off = (t * 4 + side * 2 + 0) * G
        d1_off = (t * 4 + side * 2 + 1) * G
        for c in range(H):
            g = c // group_size
            y = (base[b0_off + c] + dyn[d0_off + g]) * z[t * H + c]
            if t > 0:
                y += (base[b1_off + c] + dyn[d1_off + g]) * z[(t - 1) * H + c]
            out[t * H + c] = y
    return out

def main():
    hf_dir, in_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(in_path, "rb") as fin:
        n_ctx, pos0, anchor_id, anchor_pos = struct.unpack("<4I", fin.read(16))
        taps = list(struct.unpack(f"<{n_ctx * 9216}f", fin.read(n_ctx * 9216 * 4)))
        embeds = list(struct.unpack("<18432f", fin.read(8 * 2304 * 4)))
        cand_ids = list(struct.unpack("<112I", fin.read(7 * 16 * 4)))
        raw_unary = list(struct.unpack("<112f", fin.read(7 * 16 * 4)))

    st_path = os.path.join(hf_dir, "model.safetensors")
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        d0 = 8 + hlen

        H, INTER, NQ, NKV, HD = 2304, 6912, 32, 8, 128
        QDIM, KVDIM, CDIM, RANK, TOP, B, WIN = 4096, 1024, 576, 256, 16, 8, 2048
        cap = 30.0

        # 1. Context ingest: fc -> hidden_norm -> per-layer k/v + k_norm + RoPE -> SWA-2048 ring
        fc_w, _ = load_bf16_as_f32_ctypes(f, d0, hdr["fc.weight"])
        hnorm_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr["hidden_norm.weight"])
        hnorm = list(hnorm_c)
        c1 = linear(taps, fc_w, n_ctx, H, 9216)
        ctx_h = rmsnorm(c1, hnorm, n_ctx, H, 1e-6)
        del fc_w

        # Store context K/V in dict keyed by (layer, pos % WIN)
        ring_k = [{} for _ in range(5)]
        ring_v = [{} for _ in range(5)]
        from_pos = pos0
        end_pos = pos0 + n_ctx

        x = list(embeds)
        for l in range(5):
            pfx = f"layers.{l}."
            wk, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "self_attn.k_proj.weight"])
            wv, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "self_attn.v_proj.weight"])
            kn_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "self_attn.k_norm.weight"])
            kn = list(kn_c)

            # Ingest context KV for layer l
            ck_raw = linear(ctx_h, wk, n_ctx, KVDIM, H)
            cv_raw = linear(ctx_h, wv, n_ctx, KVDIM, H)
            for i in range(n_ctx):
                p = pos0 + i
                slot = p % WIN
                k_row = [0.0] * KVDIM
                for kh in range(NKV):
                    head_k = ck_raw[i * KVDIM + kh * HD : i * KVDIM + (kh + 1) * HD]
                    head_k = rmsnorm(head_k, kn, 1, HD, 1e-6)
                    head_k = rope_neox_head(head_k, p, 10000.0)
                    k_row[kh * HD : (kh + 1) * HD] = head_k
                ring_k[l][slot] = k_row
                ring_v[l][slot] = cv_raw[i * KVDIM : (i + 1) * KVDIM]

            # Block layer forward
            in_ln_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "input_layernorm.weight"])
            in_ln = list(in_ln_c)
            ab_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "attention_conv.base_kernel"])
            ab = list(ab_c)
            ap, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "attention_conv.kernel_projection.weight"])
            wq, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "self_attn.q_proj.weight"])
            wo, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "self_attn.o_proj.weight"])
            qn_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "self_attn.q_norm.weight"])
            qn = list(qn_c)

            h = rmsnorm(x, in_ln, B, H, 1e-6)
            dyn = linear(h, ap, B, CDIM, H)
            h_conv = grouped_conv(h, dyn, ab, 0, B, H, 16)
            q_raw = linear(h_conv, wq, B, QDIM, H)
            kb_raw = linear(h_conv, wk, B, KVDIM, H)
            vb = linear(h_conv, wv, B, KVDIM, H)

            q = [0.0] * (B * QDIM)
            kb = [0.0] * (B * KVDIM)
            for t in range(B):
                p = anchor_pos + t
                for hq in range(NQ):
                    off = (t * NQ + hq) * HD
                    hq_v = rmsnorm(q_raw[off : off + HD], qn, 1, HD, 1e-6)
                    q[off : off + HD] = rope_neox_head(hq_v, p, 10000.0)
                for kh in range(NKV):
                    off = (t * NKV + kh) * HD
                    hk_v = rmsnorm(kb_raw[off : off + HD], kn, 1, HD, 1e-6)
                    kb[off : off + HD] = rope_neox_head(hk_v, p, 10000.0)

            scale = 1.0 / math.sqrt(HD)
            attn_out = [0.0] * (B * QDIM)
            for t in range(B):
                p = anchor_pos + t
                lo = max(from_pos, max(0, p - (WIN - 1)))
                c_end = min(anchor_pos, end_pos)
                ctx_positions = list(range(lo, c_end)) if c_end > lo else []
                for hq in range(NQ):
                    kh = hq // 4
                    q_off = (t * NQ + hq) * HD
                    qv = q[q_off : q_off + HD]
                    keys_v = []
                    vals_v = []
                    for cp in ctx_positions:
                        sl = cp % WIN
                        keys_v.append(ring_k[l][sl][kh * HD : (kh + 1) * HD])
                        vals_v.append(ring_v[l][sl][kh * HD : (kh + 1) * HD])
                    for bt in range(B):
                        k_off = (bt * NKV + kh) * HD
                        keys_v.append(kb[k_off : k_off + HD])
                        vals_v.append(vb[k_off : k_off + HD])
                    scs = [sum(qv[d] * kv[d] for d in range(HD)) * scale for kv in keys_v]
                    ms = max(scs)
                    exps = [math.exp(s - ms) for s in scs]
                    se = sum(exps)
                    ws = [e / se for e in exps]
                    out_h = [0.0] * HD
                    for w_i, vv in zip(ws, vals_v):
                        for d in range(HD):
                            out_h[d] += w_i * vv[d]
                    attn_out[q_off : q_off + HD] = out_h

            a = linear(attn_out, wo, B, H, QDIM)
            a_conv = grouped_conv(a, dyn, ab, 1, B, H, 16)
            x = [x[i] + a_conv[i] for i in range(B * H)]

            post_ln_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "post_attention_layernorm.weight"])
            post_ln = list(post_ln_c)
            mb_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "mlp_conv.base_kernel"])
            mb = list(mb_c)
            mp, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "mlp_conv.kernel_projection.weight"])
            wg, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "mlp.gate_proj.weight"])
            wu, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "mlp.up_proj.weight"])
            wd, _ = load_bf16_as_f32_ctypes(f, d0, hdr[pfx + "mlp.down_proj.weight"])

            h = rmsnorm(x, post_ln, B, H, 1e-6)
            dyn = linear(h, mp, B, CDIM, H)
            h_conv = grouped_conv(h, dyn, mb, 0, B, H, 16)
            g_out = linear(h_conv, wg, B, INTER, H)
            u_out = linear(h_conv, wu, B, INTER, H)
            act = [(g_out[i] / (1.0 + math.exp(-g_out[i]))) * u_out[i] for i in range(B * INTER)]
            m_out = linear(act, wd, B, H, INTER)
            m_conv = grouped_conv(m_out, dyn, mb, 1, B, H, 16)
            x = [x[i] + m_conv[i] for i in range(B * H)]

        fn_c, _ = load_bf16_as_f32_ctypes(f, d0, hdr["norm.weight"])
        h_final = rmsnorm(x, list(fn_c), B, H, 1e-6)

        hproj, _ = load_bf16_as_f32_ctypes(f, d0, hdr["candidate_selector.hidden_projection.weight"])
        sel_g = linear(h_final[H:], hproj, 7, RANK, H)

        pred_ent = hdr["candidate_selector.predecessor_codebook"]
        succ_ent = hdr["candidate_selector.successor_codebook"]

        # Exact sglang_inkling_dflash2.py selector lattice: softcap AFTER correction!
        lattice = [0.0] * (7 * 16 * 16)
        for t in range(7):
            gt = sel_g[t * RANK : (t + 1) * RANK]
            succ_rows = [load_bf16_row_list(f, d0, succ_ent, cand_ids[t * 16 + c], RANK) for c in range(16)]
            for p in range(16):
                if t == 0 and p > 0:
                    for c in range(16):
                        lattice[(0 * 16 + p) * 16 + c] = lattice[(0 * 16 + 0) * 16 + c]
                    continue
                pred_id = anchor_id if t == 0 else cand_ids[(t - 1) * 16 + p]
                pv = load_bf16_row_list(f, d0, pred_ent, pred_id, RANK)
                pg = [pv[r] * gt[r] for r in range(RANK)]
                for c in range(16):
                    dot = sum(pg[r] * succ_rows[c][r] for r in range(RANK))
                    raw_s = raw_unary[t * 16 + c] + dot
                    lattice[(t * 16 + p) * 16 + c] = cap * math.tanh(raw_s / cap)

        # Greedy path walk
        prev_idx = 0
        draft_ids = []
        for t in range(7):
            sc = lattice[(t * 16 + prev_idx) * 16 : (t * 16 + prev_idx + 1) * 16]
            best = max(range(16), key=lambda c: (sc[c], -c))
            draft_ids.append(cand_ids[t * 16 + best])
            prev_idx = best

    with open(out_path, "wb") as fout:
        fout.write(struct.pack(f"<{len(h_final)}f", *h_final))
        fout.write(struct.pack(f"<{len(sel_g)}f", *sel_g))
        fout.write(struct.pack(f"<{len(lattice)}f", *lattice))
        fout.write(struct.pack("<7I", *draft_ids))

if __name__ == "__main__":
    main()
)PY";

static void run_test_2_cpu_oracle_and_sidecar_parity(const std::string& hf_dir, const std::string& sidecar_path) {
    std::printf("\n=== TEST 2: CPU FP32 Oracle vs Independent Python (sglang_inkling_dflash2.py) & Sidecar Parity ===\n");
    const uint32_t n_ctx      = 6U;
    /* Choose pos0 = 2045, n_ctx = 6 -> positions 2045..2050 wrap SWA-2048 ring (slots 2045..2047, 0..2),
     * and anchor_pos = 2051 -> block positions 2051..2058 test BOTH ring wraparound AND sliding window cutoff! */
    const uint32_t pos0       = 2045U;
    const uint32_t anchor_id  = 42U;
    const uint32_t anchor_pos = pos0 + n_ctx;

    std::vector<float> taps(static_cast<size_t>(n_ctx) * 4U * STRATA_DFLASH2_HIDDEN_SIZE);
    for (size_t i = 0; i < taps.size(); ++i) taps[i] = det_rand_f32(0x1111ULL, i, 0.35f);

    std::vector<float> embeds(STRATA_DFLASH2_BLOCK_SIZE * STRATA_DFLASH2_HIDDEN_SIZE);
    for (size_t i = 0; i < embeds.size(); ++i) embeds[i] = det_rand_f32(0x2222ULL, i, 0.40f);

    FixedTop16 fx{};
    for (uint32_t t = 0; t < STRATA_DFLASH2_MAX_DRAFT_K; ++t) {
        for (uint32_t c = 0; c < STRATA_DFLASH2_SELECTOR_TOP_K; ++c) {
            fx.ids[t][c] = 100U + t * 500U + c * 17U;
            /* Include large logits (> 30.0) so `after_correction` softcap=30.0 is thoroughly tested! */
            fx.unary[t][c] = 34.0f - static_cast<float>(c) * 1.4f + det_rand_f32(0x3333ULL, t * 16 + c, 0.7f);
        }
    }

    /* 2a. Run C++ CPU FP32 reference directly on raw HF BF16 weights */
    StrataDFlash2CpuCtx* ctx_hf = strata_dflash2_cpu_ctx_create();
    const auto t0 = std::chrono::steady_clock::now();
    int rc = strata_dflash2_cpu_ingest_ctx_hf(hf_dir.c_str(), ctx_hf, taps.data(), n_ctx, pos0);
    CHECK(rc == 0, "strata_dflash2_cpu_ingest_ctx_hf failed rc=%d", rc);
    auto out_hf = std::make_unique<StrataDFlash2CpuBlockOut>();
    rc = strata_dflash2_cpu_ref_block_hf(hf_dir.c_str(), ctx_hf, embeds.data(),
                                         anchor_id, anchor_pos, &fixed_top16_cb, &fx,
                                         0.0f, 0ULL, false, out_hf.get());
    const double cpp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(rc == 0, "strata_dflash2_cpu_ref_block_hf failed rc=%d", rc);
    std::printf("  C++ BF16 CPU ref finished in %.2f s\n", cpp_s);

    /* 2b. Run independent Python 3 + Accelerate `sglang_inkling_dflash2.py` oracle on exact same inputs */
    const std::string pid_tag  = std::to_string(static_cast<long>(getpid()));
    const std::string py_path  = "/tmp/strata_dflash2_oracle_" + pid_tag + ".py";
    const std::string in_path  = "/tmp/strata_dflash2_in_" + pid_tag + ".bin";
    const std::string out_path = "/tmp/strata_dflash2_out_" + pid_tag + ".bin";

    std::vector<uint8_t> in_blob;
    auto append_raw = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        in_blob.insert(in_blob.end(), b, b + n);
    };
    const uint32_t hdr4[4] = {n_ctx, pos0, anchor_id, anchor_pos};
    append_raw(hdr4, sizeof(hdr4));
    append_raw(taps.data(), taps.size() * sizeof(float));
    append_raw(embeds.data(), embeds.size() * sizeof(float));
    append_raw(&fx.ids[0][0], sizeof(fx.ids));
    append_raw(&fx.unary[0][0], sizeof(fx.unary));

    CHECK(write_bin_file(py_path, kPythonDFlash2OracleSrc, std::strlen(kPythonDFlash2OracleSrc)), "Write py oracle");
    CHECK(write_bin_file(in_path, in_blob.data(), in_blob.size()), "Write oracle inputs");

    const std::string cmd = "python3 \"" + py_path + "\" \"" + hf_dir + "\" \"" + in_path + "\" \"" + out_path + "\"";
    const auto tp0 = std::chrono::steady_clock::now();
    const int py_rc = std::system(cmd.c_str());
    const double py_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    CHECK(py_rc == 0, "Python oracle exited with code %d", py_rc);

    if (py_rc == 0) {
        std::vector<float> py_h(STRATA_DFLASH2_BLOCK_SIZE * STRATA_DFLASH2_HIDDEN_SIZE);
        std::vector<float> py_g(STRATA_DFLASH2_MAX_DRAFT_K * STRATA_DFLASH2_SELECTOR_RANK);
        std::vector<float> py_lat(STRATA_DFLASH2_MAX_DRAFT_K * 16U * 16U);
        uint32_t py_drafts[STRATA_DFLASH2_MAX_DRAFT_K];

        std::vector<uint8_t> py_blob(py_h.size() * 4 + py_g.size() * 4 + py_lat.size() * 4 + sizeof(py_drafts));
        CHECK(read_bin_file(out_path, py_blob.data(), py_blob.size()), "Read Python oracle output");
        size_t off = 0;
        std::memcpy(py_h.data(), py_blob.data() + off, py_h.size() * 4); off += py_h.size() * 4;
        std::memcpy(py_g.data(), py_blob.data() + off, py_g.size() * 4); off += py_g.size() * 4;
        std::memcpy(py_lat.data(), py_blob.data() + off, py_lat.size() * 4); off += py_lat.size() * 4;
        std::memcpy(py_drafts, py_blob.data() + off, sizeof(py_drafts));

        double h_cos = 0, h_snr = 0, h_max = 0;
        double g_cos = 0, g_snr = 0, g_max = 0;
        double l_cos = 0, l_snr = 0, l_max = 0;
        vec_metrics(py_h.data(), out_hf->h_final, py_h.size(), &h_cos, &h_snr, &h_max);
        vec_metrics(py_g.data(), out_hf->selector_g, py_g.size(), &g_cos, &g_snr, &g_max);
        vec_metrics(py_lat.data(), &out_hf->lattice_scores[0][0][0], py_lat.size(), &l_cos, &l_snr, &l_max);

        uint32_t match_drafts = 0U;
        for (uint32_t t = 0; t < STRATA_DFLASH2_MAX_DRAFT_K; ++t) {
            if (py_drafts[t] == out_hf->draft_ids[t]) ++match_drafts;
        }
        std::printf("  Python oracle (%.2f s) vs C++ BF16 ref:\n", py_s);
        std::printf("    h_final [8,2304]       : cos=%.9f SNR=%.2f dB max_abs=%.2e\n", h_cos, h_snr, h_max);
        std::printf("    selector_g [7,256]     : cos=%.9f SNR=%.2f dB max_abs=%.2e\n", g_cos, g_snr, g_max);
        std::printf("    lattice [7,16,16]      : cos=%.9f SNR=%.2f dB max_abs=%.2e\n", l_cos, l_snr, l_max);
        std::printf("    greedy draft tokens    : %u/7 exact match\n", match_drafts);

        CHECK(h_cos >= 0.999999, "C++ vs Python h_final cos=%.9f < 0.999999", h_cos);
        CHECK(h_snr >= 95.0, "C++ vs Python h_final SNR=%.2f dB < 95 dB", h_snr);
        CHECK(h_max < 5e-4, "C++ vs Python h_final max_abs=%.3e >= 5e-4", h_max);
        CHECK(g_cos >= 0.999999, "C++ vs Python selector_g cos=%.9f < 0.999999", g_cos);
        CHECK(l_cos >= 0.999999, "C++ vs Python lattice cos=%.9f < 0.999999", l_cos);
        CHECK(match_drafts == 7U, "C++ vs Python draft tokens mismatch (%u/7)", match_drafts);
    }
    ::unlink(py_path.c_str());
    ::unlink(in_path.c_str());
    ::unlink(out_path.c_str());

    /* 2c. Measure Quantized `.strata` Sidecar (`Q8_0` default 5L + `Q8_0` fc/conv + `F16` selector) vs BF16 */
    StrataDFlash2Sidecar sc{};
    rc = strata_dflash2_load_sidecar(sidecar_path.c_str(), &sc);
    CHECK(rc == 0, "Load sidecar for Test 2c failed rc=%d", rc);
    if (rc == 0) {
        StrataDFlash2CpuCtx* ctx_q = strata_dflash2_cpu_ctx_create();
        CHECK(strata_dflash2_cpu_ingest_ctx(&sc, ctx_q, taps.data(), n_ctx, pos0) == 0, "Sidecar ingest failed");
        auto out_q = std::make_unique<StrataDFlash2CpuBlockOut>();
        CHECK(strata_dflash2_cpu_ref_block(&sc, ctx_q, embeds.data(),
                                           anchor_id, anchor_pos, &fixed_top16_cb, &fx,
                                           0.0f, 0ULL, false, out_q.get()) == 0,
              "Sidecar ref_block failed");

        double qh_cos = 0, qh_snr = 0, qh_max = 0;
        double qg_cos = 0, qg_snr = 0, qg_max = 0;
        double ql_cos = 0, ql_snr = 0, ql_max = 0;
        vec_metrics(out_hf->h_final, out_q->h_final,
                    STRATA_DFLASH2_BLOCK_SIZE * STRATA_DFLASH2_HIDDEN_SIZE, &qh_cos, &qh_snr, &qh_max);
        vec_metrics(out_hf->selector_g, out_q->selector_g,
                    STRATA_DFLASH2_MAX_DRAFT_K * STRATA_DFLASH2_SELECTOR_RANK, &qg_cos, &qg_snr, &qg_max);
        vec_metrics(&out_hf->lattice_scores[0][0][0], &out_q->lattice_scores[0][0][0],
                    STRATA_DFLASH2_MAX_DRAFT_K * 16U * 16U, &ql_cos, &ql_snr, &ql_max);
        uint32_t q_draft_match = 0U;
        for (uint32_t t = 0; t < STRATA_DFLASH2_MAX_DRAFT_K; ++t) {
            if (out_hf->draft_ids[t] == out_q->draft_ids[t]) ++q_draft_match;
        }
        std::printf("  Default Q8_0 sidecar vs BF16 ref:\n");
        std::printf("    h_final [8,2304]       : cos=%.6f SNR=%.2f dB max_abs=%.4f\n", qh_cos, qh_snr, qh_max);
        std::printf("    selector_g [7,256]     : cos=%.6f SNR=%.2f dB max_abs=%.4f\n", qg_cos, qg_snr, qg_max);
        std::printf("    lattice [7,16,16]      : cos=%.6f SNR=%.2f dB max_abs=%.4f\n", ql_cos, ql_snr, ql_max);
        std::printf("    greedy draft tokens    : %u/7 match\n", q_draft_match);
        CHECK(qh_cos >= 0.995, "Q8_0 sidecar h_final cos=%.6f < 0.995", qh_cos);
        CHECK(qg_cos >= 0.995, "Q8_0 sidecar selector_g cos=%.6f < 0.995", qg_cos);
        CHECK(ql_cos >= 0.9995, "Q8_0 sidecar lattice cos=%.6f < 0.9995", ql_cos);
        CHECK(q_draft_match == 7U, "Q8_0 sidecar draft match=%u/7 != 7", q_draft_match);

        /* Verify `after_correction` softcap=30.0 bounds every lattice score strictly inside (-30, 30) */
        float max_abs_lat = 0.0f;
        for (uint32_t t = 0; t < 7U; ++t)
            for (uint32_t p = 0; p < 16U; ++p)
                for (uint32_t c = 0; c < 16U; ++c)
                    max_abs_lat = std::max(max_abs_lat, std::fabs(out_q->lattice_scores[t][p][c]));
        CHECK(max_abs_lat > 20.0f && max_abs_lat < 30.0f,
              "after_correction softcap=30.0 bound violated (max_abs=%.4f)", max_abs_lat);

        /* 2d. CRITICAL BV INVARIANT CHECK:
         * Sampled BV mode with two distinct draft seeds must produce BIT-IDENTICAL context-only `chances`
         * even when the drawn `draft_ids` diverge! */
        auto out_bv1 = std::make_unique<StrataDFlash2CpuBlockOut>();
        auto out_bv2 = std::make_unique<StrataDFlash2CpuBlockOut>();
        const uint64_t ds1 = strata_dflash2_bv_draft_seed(12345ULL, 1ULL);
        const uint64_t ds2 = strata_dflash2_bv_draft_seed(12345ULL, 99999ULL);
        CHECK(strata_dflash2_cpu_ref_block(&sc, ctx_q, embeds.data(), anchor_id, anchor_pos,
                                           &fixed_top16_cb, &fx, 1.0f, ds1, true, out_bv1.get()) == 0,
              "BV ref_block seed 1");
        CHECK(strata_dflash2_cpu_ref_block(&sc, ctx_q, embeds.data(), anchor_id, anchor_pos,
                                           &fixed_top16_cb, &fx, 1.0f, ds2, true, out_bv2.get()) == 0,
              "BV ref_block seed 2");
        bool chances_bit_identical = true;
        bool any_draft_diff = false;
        for (uint32_t t = 0; t < STRATA_DFLASH2_MAX_DRAFT_K; ++t) {
            if (std::memcmp(&out_bv1->chances[t], &out_bv2->chances[t], sizeof(float)) != 0) {
                chances_bit_identical = false;
            }
            if (out_bv1->draft_ids[t] != out_bv2->draft_ids[t]) any_draft_diff = true;
            /* Verify q_rows sums to 1.0 */
            double qs = 0.0;
            for (uint32_t c = 0; c < 16U; ++c) qs += out_bv1->q_rows[t][c];
            CHECK(std::fabs(qs - 1.0) < 1e-5, "q_rows[%u] sum=%.7f != 1.0", t, qs);
        }
        CHECK(chances_bit_identical, "BV context-only chances differed across draft seeds!");
        CHECK(any_draft_diff, "Distinct draft seeds at T=1.0 should draw different drafts");

        strata_dflash2_cpu_ctx_destroy(ctx_q);
        strata_dflash2_free_sidecar(&sc);
    }

    strata_dflash2_cpu_ctx_destroy(ctx_hf);
}

/* ============================================================================
 * TEST 3: Exact Block Verification Analytical Distribution Proofs (< 1e-12)
 *         (Sparse top_k 1..64, 17-outcome full-vocab top_k=0, greedy, Leviathan)
 * ============================================================================ */

struct Enumerator {
    uint32_t choice[48]{};
    uint32_t arity[48]{};
    uint32_t n      = 0U;
    double   weight = 1.0;

    void start() {
        n      = 0U;
        weight = 1.0;
    }

    uint32_t decide(const double* ws, uint32_t cnt) {
        double total = 0.0;
        uint32_t ar = 0U;
        for (uint32_t j = 0; j < cnt; ++j) {
            if (ws[j] > 0.0) { total += ws[j]; ++ar; }
        }
        const uint32_t c = choice[n];
        arity[n] = ar;
        ++n;
        uint32_t seen = 0U;
        for (uint32_t j = 0; j < cnt; ++j) {
            if (ws[j] > 0.0) {
                if (seen == c) {
                    weight *= ws[j] / total;
                    return j;
                }
                ++seen;
            }
        }
        return 0U;
    }

    bool next() {
        uint32_t k = n;
        while (k > 0U) {
            --k;
            if (choice[k] + 1U < arity[k]) {
                ++choice[k];
                for (uint32_t j = k + 1U; j < 48U; ++j) choice[j] = 0U;
                return true;
            }
        }
        return false;
    }
};

static bool enum_coin(void* ctx, uint32_t /*idx*/, double h) {
    auto* e = static_cast<Enumerator*>(ctx);
    const double ws[2] = {std::min(h, 1.0), std::max(1.0 - h, 0.0)};
    return e->decide(ws, 2U) == 0U;
}

static uint32_t enum_pick(void* ctx, uint32_t /*slot*/, const double* w, uint32_t cnt) {
    return static_cast<Enumerator*>(ctx)->decide(w, cnt);
}

static uint64_t ctx_hash(uint64_t salt, const uint32_t* ctx, uint32_t len) {
    uint64_t h = salt;
    for (uint32_t i = 0; i < len; ++i) h = strata_dflash2_bv_mix64(h ^ (static_cast<uint64_t>(ctx[i]) + 0x51ULL));
    return h;
}

static uint32_t ipow(uint32_t base, uint32_t exp) {
    uint32_t r = 1U;
    for (uint32_t i = 0; i < exp; ++i) r *= base;
    return r;
}

struct SparseToy {
    uint64_t target_salt;
    uint64_t draft_salt;
    uint32_t vocab;
    bool     target_zeros;
    bool     draft_zeros;
    bool     point;
    bool     near;
    bool     identical_qp;
    bool     disjoint_qp;

    void law_from_hash(uint64_t salt, bool zeros, const uint32_t* ctx, uint32_t len, StrataDFlash2BvLaw* out) const {
        const uint64_t h = ctx_hash(salt, ctx, len);
        uint32_t n = 0U;
        double z = 0.0;
        for (uint32_t t = 0; t < vocab; ++t) {
            const uint64_t b = strata_dflash2_bv_mix64(h ^ (static_cast<uint64_t>(t) * 0x9E37ULL));
            if (zeros && (b % 5ULL == 0ULL)) continue;
            const double x = 0.05 + static_cast<double>(b >> 40) / static_cast<double>(1ULL << 24);
            out->ids[n]   = t;
            out->probs[n] = x * x;
            z += x * x;
            ++n;
        }
        if (n == 0U) {
            out->count    = 1U;
            out->ids[0]   = static_cast<uint32_t>(h % vocab);
            out->probs[0] = 1.0;
            return;
        }
        out->count = n;
        for (uint32_t i = 0; i < n; ++i) out->probs[i] /= z;
    }

    void target(const uint32_t* ctx, uint32_t len, StrataDFlash2BvLaw* out) const {
        if (disjoint_qp) {
            /* Support strictly on lower half of vocab */
            const uint64_t h = ctx_hash(target_salt, ctx, len);
            const uint32_t half = std::max(1U, vocab / 2U);
            double z = 0.0;
            out->count = half;
            for (uint32_t t = 0; t < half; ++t) {
                const uint64_t b = strata_dflash2_bv_mix64(h ^ (static_cast<uint64_t>(t) * 0x1337ULL));
                const double x = 0.1 + static_cast<double>(b >> 40) / static_cast<double>(1ULL << 24);
                out->ids[t] = t;
                out->probs[t] = x;
                z += x;
            }
            for (uint32_t t = 0; t < half; ++t) out->probs[t] /= z;
            return;
        }
        law_from_hash(target_salt, target_zeros, ctx, len, out);
    }

    void draft(const uint32_t* ctx, uint32_t len, StrataDFlash2BvLaw* out) const {
        if (identical_qp) {
            target(ctx, len, out);
            return;
        }
        if (disjoint_qp) {
            /* Support strictly on upper half of vocab (zero overlap with target!) */
            const uint64_t h = ctx_hash(draft_salt, ctx, len);
            const uint32_t half = std::max(1U, vocab / 2U);
            double z = 0.0;
            out->count = vocab - half;
            for (uint32_t t = 0; t < out->count; ++t) {
                const uint64_t b = strata_dflash2_bv_mix64(h ^ (static_cast<uint64_t>(t) * 0x5151ULL));
                const double x = 0.1 + static_cast<double>(b >> 40) / static_cast<double>(1ULL << 24);
                out->ids[t] = half + t;
                out->probs[t] = x;
                z += x;
            }
            for (uint32_t t = 0; t < out->count; ++t) out->probs[t] /= z;
            return;
        }
        if (point) {
            const uint64_t last = (len > 0U) ? ctx[len - 1U] : 7U;
            if ((strata_dflash2_bv_mix64(draft_salt ^ len ^ last) % 3ULL) == 0ULL) {
                out->count    = 1U;
                out->ids[0]   = static_cast<uint32_t>(strata_dflash2_bv_mix64(draft_salt ^ len) % vocab);
                out->probs[0] = 1.0;
                return;
            }
        }
        if (near) {
            target(ctx, len, out);
            double z = 0.0;
            for (uint32_t i = 0; i < out->count; ++i) {
                out->probs[i] *= (1.0 + 0.3 * static_cast<double>(i % 2U));
                z += out->probs[i];
            }
            for (uint32_t i = 0; i < out->count; ++i) out->probs[i] /= z;
            return;
        }
        law_from_hash(draft_salt, draft_zeros, ctx, len, out);
    }
};

enum class CapMode { Full, Fixed, MaxQ, OwnQ };

static uint32_t apply_cap(const SparseToy& toy, CapMode mode, uint32_t fixed_n, double thresh,
                          const uint32_t* ctx, uint32_t ctx_len, const uint32_t* drafts, uint32_t gamma) {
    if (mode == CapMode::Full) return gamma;
    if (mode == CapMode::Fixed) return std::min(fixed_n, gamma);
    uint32_t buf[24];
    std::memcpy(buf, ctx, ctx_len * sizeof(uint32_t));
    for (uint32_t k = 0; k < gamma; ++k) {
        StrataDFlash2BvLaw qk{};
        toy.draft(buf, ctx_len + k, &qk);
        if (mode == CapMode::MaxQ) {
            double mq = 0.0;
            for (uint32_t j = 0; j < qk.count; ++j) mq = std::max(mq, qk.probs[j]);
            if (mq < thresh) return k;
        } else {
            /* NEGATIVE CONTROL: NOT a stopping rule! Conditions on drawn draft[k]! */
            if (strata_dflash2_bv_law_at(&qk, drafts[k]) < thresh) return k;
        }
        buf[ctx_len + k] = drafts[k];
    }
    return gamma;
}

static uint32_t seq_idx(const uint32_t* s, uint32_t len, uint32_t vocab) {
    uint32_t k = 0U;
    for (uint32_t i = 0; i < len; ++i) k = k * vocab + s[i];
    return k;
}

static void spread_sparse_at(const SparseToy& toy, uint32_t* buf, uint32_t c0, uint32_t at, uint32_t end,
                             double w, std::vector<double>& out) {
    if (w == 0.0) return;
    if (at == end) {
        out[seq_idx(buf + c0, end - c0, toy.vocab)] += w;
        return;
    }
    StrataDFlash2BvLaw pt{};
    toy.target(buf, at, &pt);
    for (uint32_t j = 0; j < pt.count; ++j) {
        buf[at] = pt.ids[j];
        spread_sparse_at(toy, buf, c0, at + 1U, end, w * pt.probs[j], out);
    }
}

static void enumerate_sparse_round_law(
    const SparseToy&     toy,
    const uint32_t*      ctx,
    uint32_t             ctx_len,
    uint32_t             gamma,
    CapMode              cap_mode,
    uint32_t             fixed_n,
    double               thresh,
    std::vector<double>& out
) {
    const uint32_t len = gamma + 1U;
    out.assign(ipow(toy.vocab, len), 0.0);
    const uint32_t total_seqs = ipow(toy.vocab, gamma);
    uint32_t drafts[STRATA_DFLASH2_MAX_DRAFT_K]{};
    uint32_t buf[24]{};

    for (uint32_t code = 0; code < total_seqs; ++code) {
        uint32_t c = code;
        for (uint32_t i = gamma; i > 0U; --i) {
            drafts[i - 1U] = c % toy.vocab;
            c /= toy.vocab;
        }
        std::memcpy(buf, ctx, ctx_len * sizeof(uint32_t));
        double wq = 1.0;
        for (uint32_t k = 0; k < gamma; ++k) {
            StrataDFlash2BvLaw qk{};
            toy.draft(buf, ctx_len + k, &qk);
            wq *= strata_dflash2_bv_law_at(&qk, drafts[k]);
            buf[ctx_len + k] = drafts[k];
        }
        if (wq == 0.0) continue;

        const uint32_t g = apply_cap(toy, cap_mode, fixed_n, thresh, ctx, ctx_len, drafts, gamma);
        StrataDFlash2BvLaw p_rows[STRATA_DFLASH2_BLOCK_SIZE]{};
        StrataDFlash2BvLaw q_rows[STRATA_DFLASH2_BLOCK_SIZE]{};
        std::memcpy(buf, ctx, ctx_len * sizeof(uint32_t));
        for (uint32_t i = 0; i <= g; ++i) {
            if (i > 0U) buf[ctx_len + i - 1U] = drafts[i - 1U];
            toy.target(buf, ctx_len + i, &p_rows[i]);
            if (i < g) toy.draft(buf, ctx_len + i, &q_rows[i]);
        }

        Enumerator en{};
        StrataDFlash2BvOracle oracle{&en, &enum_coin, &enum_pick};
        while (true) {
            en.start();
            StrataDFlash2BvResult res{};
            strata_dflash2_bv_verify_with_oracle(p_rows, q_rows, drafts, g, &oracle, &res);
            std::memcpy(buf, ctx, ctx_len * sizeof(uint32_t));
            std::memcpy(buf + ctx_len, res.emitted, res.num_emitted * sizeof(uint32_t));
            spread_sparse_at(toy, buf, ctx_len, ctx_len + res.num_emitted, ctx_len + len, wq * en.weight, out);
            if (!en.next()) break;
        }
    }
}

/* Full-vocab 17-outcome compressed BV toy (vocab fv=6, candidates fc=3, scaled from 200058/16) */
struct FullToy {
    static constexpr uint32_t FV = 6U;
    static constexpr uint32_t FC = 3U;
    uint64_t salt_p;
    uint64_t salt_q;
    bool     zeros;
    bool     covered;
    bool     tiny_z;
    bool     zero_overlap;
    bool     identical_qp;
    bool     bonus_cand;
    bool     near;
    bool     point;

    void cands(const uint32_t* ctx, uint32_t len, uint32_t ids[FC], double q[FC]) const {
        const uint64_t h = ctx_hash(salt_q, ctx, len);
        uint32_t perm[FV];
        for (uint32_t k = 0; k < FV; ++k) perm[k] = k;
        for (uint32_t k = FV; k > 1U; --k) {
            const uint32_t j = static_cast<uint32_t>(strata_dflash2_bv_mix64(h ^ (k - 1U)) % k);
            std::swap(perm[k - 1U], perm[j]);
        }
        for (uint32_t j = 0; j < FC; ++j) ids[j] = perm[j];
        if (point && (h % 3ULL) == 0ULL) {
            q[0] = 0.0; q[1] = 1.0; q[2] = 0.0;
            return;
        }
        double tp[FV]{};
        if (near || identical_qp) target(ctx, len, tp);
        double z = 0.0;
        for (uint32_t j = 0; j < FC; ++j) {
            const uint64_t b = strata_dflash2_bv_mix64(h ^ (static_cast<uint64_t>(j) * 0x77ULL));
            if (identical_qp) {
                q[j] = tp[ids[j]];
            } else if (near) {
                q[j] = tp[ids[j]] * (1.0 + 0.3 * static_cast<double>(j % 2U)) + 0.01;
            } else {
                const double u = 0.05 + static_cast<double>(b >> 40) / static_cast<double>(1ULL << 24);
                q[j] = ((b % 4ULL) == 0ULL) ? 0.0 : (u * u);
            }
            z += q[j];
        }
        if (!(z > 0.0)) {
            q[0] = 1.0; q[1] = 0.0; q[2] = 0.0;
            return;
        }
        for (uint32_t j = 0; j < FC; ++j) q[j] /= z;
    }

    void target(const uint32_t* ctx, uint32_t len, double out[FV]) const {
        const uint64_t h = ctx_hash(salt_p, ctx, len);
        uint32_t cids[FC]{};
        bool inside[FV]{};
        if (covered || tiny_z || zero_overlap || identical_qp) {
            double tmp_q[FC]{};
            FullToy u = *this;
            u.near = false;
            u.identical_qp = false;
            u.cands(ctx, len, cids, tmp_q);
            for (uint32_t j = 0; j < FC; ++j) inside[cids[j]] = true;
        }
        double z = 0.0;
        for (uint32_t v = 0; v < FV; ++v) {
            const uint64_t b = strata_dflash2_bv_mix64(h ^ (static_cast<uint64_t>(v) * 0x9E37ULL));
            const double u = 0.05 + static_cast<double>(b >> 40) / static_cast<double>(1ULL << 24);
            double w = u * u;
            if (zeros && (b % 4ULL) == 0ULL) w = 0.0;
            if ((covered && (h % 3ULL) == 0ULL && !inside[v]) || (identical_qp && !inside[v])) w = 0.0;
            if (tiny_z && !inside[v]) w *= 1e-6;
            if (zero_overlap && inside[v]) w = 0.0;
            out[v] = w;
            z += w;
        }
        if (!(z > 0.0)) {
            for (uint32_t v = 0; v < FV; ++v) out[v] = 0.0;
            out[h % FV] = 1.0;
            return;
        }
        for (uint32_t v = 0; v < FV; ++v) out[v] /= z;
    }
};

static void spread_full_at(const FullToy& toy, uint32_t* buf, uint32_t c0, uint32_t at, uint32_t end,
                           double w, std::vector<double>& out) {
    if (w == 0.0) return;
    if (at == end) {
        out[seq_idx(buf + c0, end - c0, FullToy::FV)] += w;
        return;
    }
    double p[FullToy::FV];
    toy.target(buf, at, p);
    for (uint32_t t = 0; t < FullToy::FV; ++t) {
        if (p[t] == 0.0) continue;
        buf[at] = t;
        spread_full_at(toy, buf, c0, at + 1U, end, w * p[t], out);
    }
}

static void enumerate_full_round_law(
    const FullToy&       toy,
    const uint32_t*      ctx,
    uint32_t             ctx_len,
    uint32_t             gamma,
    CapMode              cap_mode,
    uint32_t             fixed_n,
    double               thresh,
    bool                 masked_outside,
    std::vector<double>& out
) {
    const uint32_t len = gamma + 1U;
    out.assign(ipow(FullToy::FV, len), 0.0);
    const uint32_t total = ipow(FullToy::FC, gamma);
    uint32_t drafts[STRATA_DFLASH2_MAX_DRAFT_K]{};
    uint32_t digit[STRATA_DFLASH2_MAX_DRAFT_K]{};
    uint32_t buf[24]{};

    for (uint32_t code = 0; code < total; ++code) {
        uint32_t c = code;
        for (uint32_t i = gamma; i > 0U; --i) {
            digit[i - 1U] = c % FullToy::FC;
            c /= FullToy::FC;
        }
        std::memcpy(buf, ctx, ctx_len * sizeof(uint32_t));
        uint32_t cid[STRATA_DFLASH2_BLOCK_SIZE][FullToy::FC]{};
        double   cq[STRATA_DFLASH2_BLOCK_SIZE][FullToy::FC]{};
        double   wq = 1.0;
        uint32_t g  = gamma;
        for (uint32_t k = 0; k < gamma; ++k) {
            toy.cands(buf, ctx_len + k, cid[k], cq[k]);
            bool stop = false;
            if (cap_mode == CapMode::Fixed) stop = (k >= fixed_n);
            else if (cap_mode == CapMode::MaxQ) {
                const double mq = std::max({cq[k][0], cq[k][1], cq[k][2]});
                stop = (mq < thresh);
            }
            if (stop) { g = k; break; }
            drafts[k] = cid[k][digit[k]];
            wq *= cq[k][digit[k]];
            buf[ctx_len + k] = drafts[k];
        }
        bool tail_zero = true;
        for (uint32_t k = g; k < gamma; ++k) tail_zero = tail_zero && (digit[k] == 0U);
        if (!tail_zero || wq == 0.0) continue;

        double dense[STRATA_DFLASH2_BLOCK_SIZE][FullToy::FV]{};
        uint32_t ncand[STRATA_DFLASH2_BLOCK_SIZE]{};
        for (uint32_t r = 0; r <= g; ++r) {
            toy.target(buf, ctx_len + r, dense[r]);
            if (r == g) {
                if (toy.bonus_cand) toy.cands(buf, ctx_len + r, cid[r], cq[r]);
                ncand[r] = toy.bonus_cand ? FullToy::FC : 0U;
            } else {
                ncand[r] = FullToy::FC;
            }
        }

        Enumerator en{};
        StrataDFlash2BvOracle oracle{&en, &enum_coin, &enum_pick};
        while (true) {
            en.start();
            StrataDFlash2BvLaw p_rows[STRATA_DFLASH2_BLOCK_SIZE]{};
            StrataDFlash2BvLaw q_rows[STRATA_DFLASH2_BLOCK_SIZE]{};
            for (uint32_t r = 0; r <= g; ++r) {
                const uint32_t nc = ncand[r];
                double m = -std::numeric_limits<double>::infinity();
                for (uint32_t v = 0; v < FullToy::FV; ++v) {
                    if (dense[r][v] > 0.0) m = std::max(m, std::log(dense[r][v]));
                }
                double ow[FullToy::FV]{};
                double z_out = 0.0;
                double wt = 0.0;
                for (uint32_t v = 0; v < FullToy::FV; ++v) {
                    bool in = false;
                    for (uint32_t j = 0; j < nc; ++j) if (cid[r][j] == v) in = true;
                    ow[v] = (masked_outside && in) ? 0.0 : dense[r][v];
                    wt += ow[v];
                    if (!in && dense[r][v] > 0.0) z_out += std::exp(std::log(dense[r][v]) - m);
                }
                double cvals[FullToy::FC]{};
                for (uint32_t j = 0; j < nc; ++j) {
                    const double pv = dense[r][cid[r][j]];
                    cvals[j] = (pv > 0.0) ? std::log(pv) : -std::numeric_limits<double>::infinity();
                }
                uint32_t outside = STRATA_DFLASH2_BV_TOKEN_NONE;
                if (wt > 0.0) outside = en.decide(ow, FullToy::FV);
                strata_dflash2_bv_compress_full_law(cid[r], cvals, nc, m, z_out, outside, &p_rows[r]);
                if (r < g) {
                    q_rows[r].count = FullToy::FC;
                    for (uint32_t j = 0; j < FullToy::FC; ++j) {
                        q_rows[r].ids[j]   = cid[r][j];
                        q_rows[r].probs[j] = cq[r][j];
                    }
                }
            }
            StrataDFlash2BvResult res{};
            strata_dflash2_bv_verify_with_oracle(p_rows, q_rows, drafts, g, &oracle, &res);
            std::memcpy(buf, ctx, ctx_len * sizeof(uint32_t));
            std::memcpy(buf + ctx_len, res.emitted, res.num_emitted * sizeof(uint32_t));
            spread_full_at(toy, buf, ctx_len, ctx_len + res.num_emitted, ctx_len + len, wq * en.weight, out);
            if (!en.next()) break;
        }
    }
}

static double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

static void run_test_3_exact_block_verification() {
    std::printf("\n=== TEST 3: Exact Block Verification Analytical Law Proofs (< 1e-12) ===\n");

    /* 3a. Greedy verification (`T=0`, bit-exact to K=0 across block_size=2..8) */
    for (uint32_t g = 1; g <= 7; ++g) {
        const uint32_t target_arg[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        for (uint32_t accept_want = 0; accept_want <= g; ++accept_want) {
            uint32_t drafts[7]{};
            for (uint32_t j = 0; j < g; ++j) {
                drafts[j] = (j < accept_want) ? target_arg[j] : (target_arg[j] + 999U);
            }
            StrataDFlash2BvResult res{};
            CHECK(strata_dflash2_verify_greedy(drafts, g, target_arg, &res) == 0, "greedy verify failed");
            CHECK(res.num_accepted == accept_want && res.num_emitted == accept_want + 1U,
                  "greedy g=%u want=%u got=%u", g, accept_want, res.num_accepted);
            for (uint32_t j = 0; j < res.num_emitted; ++j) {
                CHECK(res.emitted[j] == target_arg[j], "greedy mismatch at %u", j);
            }
        }
    }
    std::printf("  [3a] Greedy bit-exact verification across block_size=2..8 : PASS\n");

    /* 3b. Sparse BV exact enumeration across 8 toys (incl. identical q=p & disjoint q/p) for gamma=0..4 */
    const SparseToy sparse_toys[] = {
        {1,  2,  4, false, false, false, false, false, false}, /* dense */
        {3,  4,  4, true,  false, false, false, false, false}, /* target zeros */
        {5,  6,  4, false, true,  false, false, false, false}, /* draft zeros */
        {7,  8,  4, true,  true,  false, false, false, false}, /* both zeros */
        {9,  10, 4, true,  true,  true,  false, false, false}, /* point-mass q */
        {11, 12, 4, true,  false, false, true,  false, false}, /* q near p */
        {13, 14, 4, true,  false, false, false, true,  false}, /* identical q == p */
        {15, 16, 4, false, false, false, false, false, true }, /* zero overlap q perp p */
    };
    const uint32_t ctx2[2] = {2U, 0U};
    double worst_sparse = 0.0;
    for (const auto& toy : sparse_toys) {
        for (uint32_t gamma = 0; gamma <= 4; ++gamma) {
            std::vector<double> got, want(ipow(toy.vocab, gamma + 1U), 0.0);
            enumerate_sparse_round_law(toy, ctx2, 2U, gamma, CapMode::Full, 0U, 0.0, got);
            uint32_t buf[24]{};
            std::memcpy(buf, ctx2, sizeof(ctx2));
            spread_sparse_at(toy, buf, 2U, 2U, 2U + gamma + 1U, 1.0, want);
            worst_sparse = std::max(worst_sparse, max_abs_diff(got, want));
        }
    }
    /* Also test full block_size = 6, 7, 8 (gamma = 5, 6, 7) analytically on vocab=2! */
    const SparseToy bin_toy{19, 20, 2, false, false, false, true, false, false};
    for (uint32_t gamma = 5; gamma <= 7; ++gamma) {
        std::vector<double> got, want(ipow(2U, gamma + 1U), 0.0);
        const uint32_t bctx[2] = {0U, 1U};
        enumerate_sparse_round_law(bin_toy, bctx, 2U, gamma, CapMode::Full, 0U, 0.0, got);
        uint32_t buf[24]{};
        std::memcpy(buf, bctx, sizeof(bctx));
        spread_sparse_at(bin_toy, buf, 2U, 2U, 2U + gamma + 1U, 1.0, want);
        worst_sparse = std::max(worst_sparse, max_abs_diff(got, want));
    }
    std::printf("  [3b] Sparse BV exact enumeration (8 toys, block_size=1..8): max_diff = %.3e\n", worst_sparse);
    CHECK(worst_sparse < 1e-12, "Sparse BV max_diff=%.3e >= 1e-12", worst_sparse);

    /* 3c. Stopping-rule caps (VCAP) vs non-stopping-rule negative control (`own_q`) */
    const uint32_t ctx3[3] = {1U, 3U, 3U};
    double worst_capped = 0.0;
    const struct { CapMode m; uint32_t fn; double th; } caps[] = {
        {CapMode::Fixed, 0U, 0.0}, {CapMode::Fixed, 1U, 0.0}, {CapMode::Fixed, 3U, 0.0},
        {CapMode::MaxQ,  0U, 0.30}, {CapMode::MaxQ, 0U, 0.45}, {CapMode::MaxQ, 0U, 0.60},
    };
    for (size_t ti = 0; ti < 6; ++ti) {
        for (const auto& cp : caps) {
            std::vector<double> got, want(ipow(4U, 5U), 0.0);
            enumerate_sparse_round_law(sparse_toys[ti], ctx3, 3U, 4U, cp.m, cp.fn, cp.th, got);
            uint32_t buf[24]{};
            std::memcpy(buf, ctx3, sizeof(ctx3));
            spread_sparse_at(sparse_toys[ti], buf, 3U, 3U, 3U + 5U, 1.0, want);
            worst_capped = std::max(worst_capped, max_abs_diff(got, want));
        }
    }
    double neg_own_q = 0.0;
    const uint32_t ctx1[1] = {0U};
    for (size_t ti = 0; ti < 4; ++ti) {
        std::vector<double> got, want(ipow(4U, 4U), 0.0);
        enumerate_sparse_round_law(sparse_toys[ti], ctx1, 1U, 3U, CapMode::OwnQ, 0U, 0.30, got);
        uint32_t buf[24]{};
        buf[0] = 0U;
        spread_sparse_at(sparse_toys[ti], buf, 1U, 1U, 1U + 4U, 1.0, want);
        neg_own_q = std::max(neg_own_q, max_abs_diff(got, want));
    }
    std::printf("  [3c] Stopping-rule caps max_diff = %.3e | Negative control (own_q) = %.3e\n",
                worst_capped, neg_own_q);
    CHECK(worst_capped < 1e-12, "Stopping-rule cap max_diff=%.3e >= 1e-12", worst_capped);
    CHECK(neg_own_q > 1e-3, "Negative control own_q failed to break law (%.3e)", neg_own_q);

    /* 3d. 17-Outcome Full-Vocab `top_k=0` (`0041`) exact enumeration + negative control + decoders */
    const FullToy full_toys[] = {
        {21, 22, false, false, false, false, false, false, false, false}, /* dense */
        {23, 24, true,  false, false, false, false, false, false, false}, /* zeros in/out */
        {25, 26, true,  false, false, false, false, true,  false, false}, /* bonus_cand */
        {27, 28, false, true,  false, false, false, true,  false, false}, /* covered (z_out = 0) */
        {29, 30, true,  false, false, false, false, false, true,  false}, /* near (high accept) */
        {31, 32, true,  true,  false, false, false, true,  false, true }, /* point-mass q */
        {33, 34, false, false, true,  false, false, false, false, false}, /* tiny outside mass z=1e-6 */
        {35, 36, false, false, false, true,  false, false, false, false}, /* zero overlap P(C)=0 */
        {37, 38, false, false, false, false, true,  false, false, false}, /* identical q == p */
    };
    const uint32_t fctx[2] = {4U, 1U};
    double worst_full = 0.0;
    for (const auto& toy : full_toys) {
        for (uint32_t gamma = 0; gamma <= 4; ++gamma) {
            std::vector<double> got, want(ipow(FullToy::FV, gamma + 1U), 0.0);
            enumerate_full_round_law(toy, fctx, 2U, gamma, CapMode::Full, 0U, 0.0, true, got);
            uint32_t buf[24]{};
            std::memcpy(buf, fctx, sizeof(fctx));
            spread_full_at(toy, buf, 2U, 2U, 2U + gamma + 1U, 1.0, want);
            worst_full = std::max(worst_full, max_abs_diff(got, want));
        }
    }
    /* Capped full-vocab stopping-rule caps */
    double worst_full_cap = 0.0;
    const uint32_t fctx3[3] = {2U, 5U, 0U};
    const struct { CapMode m; uint32_t fn; double th; } fcaps[] = {
        {CapMode::Fixed, 0U, 0.0}, {CapMode::Fixed, 2U, 0.0},
        {CapMode::MaxQ,  0U, 0.45}, {CapMode::MaxQ, 0U, 0.65},
    };
    for (size_t ti = 0; ti < 6; ++ti) {
        for (const auto& cp : fcaps) {
            std::vector<double> got, want(ipow(FullToy::FV, 5U), 0.0);
            enumerate_full_round_law(full_toys[ti], fctx3, 3U, 4U, cp.m, cp.fn, cp.th, true, got);
            uint32_t buf[24]{};
            std::memcpy(buf, fctx3, sizeof(fctx3));
            spread_full_at(full_toys[ti], buf, 3U, 3U, 3U + 5U, 1.0, want);
            worst_full_cap = std::max(worst_full_cap, max_abs_diff(got, want));
        }
    }
    /* Unmasked outside draw negative control */
    double neg_unmasked = 0.0;
    const uint32_t fctx1[1] = {3U};
    for (size_t ti = 0; ti < 3; ++ti) {
        std::vector<double> got, want(ipow(FullToy::FV, 4U), 0.0);
        enumerate_full_round_law(full_toys[ti], fctx1, 1U, 3U, CapMode::Full, 0U, 0.0, false, got);
        uint32_t buf[24]{};
        buf[0] = 3U;
        spread_full_at(full_toys[ti], buf, 1U, 1U, 1U + 4U, 1.0, want);
        neg_unmasked = std::max(neg_unmasked, max_abs_diff(got, want));
    }
    std::printf("  [3d] Full-vocab 17-outcome BV (9 toys): uncapped=%.3e capped=%.3e | unmasked neg=%.3e\n",
                worst_full, worst_full_cap, neg_unmasked);
    CHECK(worst_full < 1e-12, "Full-vocab BV max_diff=%.3e >= 1e-12", worst_full);
    CHECK(worst_full_cap < 1e-12, "Full-vocab capped BV max_diff=%.3e >= 1e-12", worst_full_cap);
    CHECK(neg_unmasked > 1e-3, "Full-vocab unmasked negative control failed (%.3e)", neg_unmasked);

    /* Sparse top_k / top_p / min_p logit builders & GPU 36-word / 130-word decoders */
    {
        float logits[128];
        for (uint32_t i = 0; i < 128; ++i) logits[i] = 10.0f - static_cast<float>(i) * 0.25f;
        StrataDFlash2BvRule r_sparse{0.7f, 20U, 0.90f, 0.01f};
        CHECK(strata_dflash2_bv_sparse_eligible(&r_sparse) && !strata_dflash2_bv_full_eligible(&r_sparse),
              "sparse rule eligibility");
        StrataDFlash2BvLaw ls{};
        CHECK(strata_dflash2_bv_build_sparse_law_from_logits(logits, 128U, &r_sparse, &ls) == 0,
              "build_sparse_law_from_logits failed");
        CHECK(ls.count >= 1U && ls.count <= 20U && ls.ids[0] == 0U, "sparse top_p filtered count");
        double sum_p = 0.0;
        for (uint32_t i = 0; i < ls.count; ++i) sum_p += ls.probs[i];
        CHECK(std::fabs(sum_p - 1.0) < 1e-12, "sparse law prob sum != 1");

        StrataDFlash2BvRule r_full{1.0f, 0U, 1.0f, 0.0f};
        CHECK(strata_dflash2_bv_full_eligible(&r_full) && !strata_dflash2_bv_sparse_eligible(&r_full),
              "full rule eligibility");
        uint32_t cands16[16];
        for (uint32_t i = 0; i < 16; ++i) cands16[i] = i;
        StrataDFlash2BvLaw lf{};
        CHECK(strata_dflash2_bv_build_full_law_from_logits(logits, 128U, 1.0f, cands16, 16U,
                                                           strata_dflash2_bv_fallback_seed(77ULL, 5ULL, 0U), &lf) == 0,
              "build_full_law_from_logits failed");
        CHECK(lf.count == 17U && lf.ids[16] >= 16U && lf.ids[16] < 128U,
              "full law 17 outcomes with masked outside token");

        /* GPU word decoder check (matching Mia 0041 test verbatim) */
        uint32_t words[STRATA_DFLASH2_BV_LAW_WORDS]{};
        words[0] = STRATA_DFLASH2_BV_FULL_FLAG | 16U;
        auto f2u = [](float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; };
        words[1] = f2u(2.0f);
        for (uint32_t j = 0; j < 16; ++j) {
            words[2 + j] = 100U + j;
            const float val = (j == 3U) ? -std::numeric_limits<float>::infinity()
                                        : (2.0f - static_cast<float>(j) * 0.25f);
            words[2 + 16 + j] = f2u(val);
        }
        words[2 + 5] = 100U; /* duplicate candidate id counts once */
        words[2 + 32] = f2u(1.5f);
        words[3 + 32] = 7U;
        StrataDFlash2BvLaw dec{};
        CHECK(strata_dflash2_bv_decode_full_law(words, &dec) == 0, "decode_full_law failed");
        CHECK(dec.count == 15U && strata_dflash2_bv_law_at(&dec, 103U) == 0.0, "decode_full_law dedup/-inf");
        double z_exp = 1.5;
        for (uint32_t j = 0; j < 16; ++j) if (j != 3U && j != 5U) z_exp += std::exp(-static_cast<double>(j) * 0.25);
        CHECK(std::fabs(strata_dflash2_bv_law_at(&dec, 7U) - 1.5 / z_exp) < 1e-12, "decode_full_law outside prob");
        CHECK(std::fabs(strata_dflash2_bv_law_at(&dec, 100U) - 1.0 / z_exp) < 1e-12, "decode_full_law cand0 prob");
    }

    /* 3e. Analytical BV >= Leviathan acceptance dominance across all 8 sparse toys */
    double min_bv_minus_chain = 1e9;
    double max_bv_minus_chain = -1e9;
    for (const auto& toy : sparse_toys) {
        const uint32_t gamma = 4U;
        const uint32_t total_seqs = ipow(toy.vocab, gamma);
        double e_bv = 0.0, e_ch = 0.0;
        uint32_t drafts[4], buf[24];
        for (uint32_t code = 0; code < total_seqs; ++code) {
            uint32_t c = code;
            for (uint32_t i = gamma; i > 0U; --i) { drafts[i - 1U] = c % toy.vocab; c /= toy.vocab; }
            std::memcpy(buf, ctx2, sizeof(ctx2));
            StrataDFlash2BvLaw p_rows[5], q_rows[4];
            double wq = 1.0;
            for (uint32_t k = 0; k <= gamma; ++k) {
                if (k > 0U) buf[2 + k - 1U] = drafts[k - 1U];
                toy.target(buf, 2 + k, &p_rows[k]);
                if (k < gamma) {
                    toy.draft(buf, 2 + k, &q_rows[k]);
                    wq *= strata_dflash2_bv_law_at(&q_rows[k], drafts[k]);
                }
            }
            if (wq == 0.0) continue;
            double eb = 0.0, ec = 0.0;
            strata_dflash2_bv_expected(p_rows, q_rows, drafts, gamma, &eb, &ec);
            e_bv += wq * eb;
            e_ch += wq * ec;
        }
        const double diff = e_bv - e_ch;
        min_bv_minus_chain = std::min(min_bv_minus_chain, diff);
        max_bv_minus_chain = std::max(max_bv_minus_chain, diff);
    }
    std::printf("  [3e] BV vs Leviathan dominance (8 toys): min(E_bv - E_chain)=%+.6f, max=%+.6f\n",
                min_bv_minus_chain, max_bv_minus_chain);
    CHECK(min_bv_minus_chain >= -1e-12, "BV < Leviathan! min_diff=%+.6f", min_bv_minus_chain);
    CHECK(max_bv_minus_chain > 1e-3, "Expected strictly higher BV acceptance on multi-draft blocks");

    /* 3f. Production Keyed RNG Monte Carlo (200,000 trials x 3 toys) */
    const uint32_t mc_runs = 200000U;
    const uint32_t mc_ctx[2] = {1U, 2U};
    const uint32_t mc_gamma = 3U;
    const uint32_t mc_len = mc_gamma + 1U;
    const uint32_t mc_n = ipow(4U, mc_len);
    const size_t mc_toys[3] = {1, 4, 5};
    double max_z_score = 0.0;
    for (size_t idx : mc_toys) {
        const auto& toy = sparse_toys[idx];
        std::vector<double> want(mc_n, 0.0), counts(mc_n, 0.0);
        uint32_t buf[24]{};
        std::memcpy(buf, mc_ctx, sizeof(mc_ctx));
        spread_sparse_at(toy, buf, 2U, 2U, 2U + mc_len, 1.0, want);
        for (uint32_t run = 0; run < mc_runs; ++run) {
            std::memcpy(buf, mc_ctx, sizeof(mc_ctx));
            uint32_t drafts[3]{};
            const uint64_t dseed = strata_dflash2_bv_draft_seed(77ULL, run);
            StrataDFlash2BvLaw p_rows[4], q_rows[3];
            for (uint32_t k = 0; k < mc_gamma; ++k) {
                toy.target(buf, 2U + k, &p_rows[k]);
                toy.draft(buf, 2U + k, &q_rows[k]);
                const double u = strata_dflash2_bv_uniform(dseed, run, k);
                double cum = 0.0;
                uint32_t pick = q_rows[k].ids[q_rows[k].count - 1U];
                for (uint32_t j = 0; j < q_rows[k].count; ++j) {
                    cum += q_rows[k].probs[j];
                    if (cum > u) { pick = q_rows[k].ids[j]; break; }
                }
                drafts[k] = pick;
                buf[2U + k] = pick;
            }
            toy.target(buf, 2U + mc_gamma, &p_rows[mc_gamma]);
            StrataDFlash2BvResult res{};
            strata_dflash2_bv_verify(p_rows, q_rows, drafts, mc_gamma, 1234ULL, run, &res);
            uint32_t emitted[8]{};
            std::memcpy(emitted, res.emitted, res.num_emitted * sizeof(uint32_t));
            uint32_t k = res.num_emitted;
            while (k < mc_len) {
                std::memcpy(buf + 2U, emitted, k * sizeof(uint32_t));
                StrataDFlash2BvLaw pt{};
                toy.target(buf, 2U + k, &pt);
                const double u = strata_dflash2_bv_uniform(9999ULL, static_cast<uint64_t>(run) * 16ULL + k, 0ULL);
                double cum = 0.0;
                uint32_t pick = pt.ids[pt.count - 1U];
                for (uint32_t j = 0; j < pt.count; ++j) {
                    cum += pt.probs[j];
                    if (cum > u) { pick = pt.ids[j]; break; }
                }
                emitted[k++] = pick;
            }
            counts[seq_idx(emitted, mc_len, 4U)] += 1.0;
        }
        for (uint32_t s = 0; s < mc_n; ++s) {
            const double f  = counts[s] / static_cast<double>(mc_runs);
            const double w  = want[s];
            const double se = std::sqrt(std::max(w * (1.0 - w), 1e-12) / static_cast<double>(mc_runs));
            const double z  = std::fabs(f - w) / se;
            if (w > 0.0) max_z_score = std::max(max_z_score, z);
            CHECK(std::fabs(f - w) <= 5.0 * se + 1e-9,
                  "MC toy=%zu cell=%u f=%.6f w=%.6f z=%.2f", idx, s, f, w, z);
        }
    }
    std::printf("  [3f] Keyed RNG Monte Carlo (3 x 200k trials): max |z| = %.2f (< 5.0) : PASS\n", max_z_score);
}

/* ============================================================================
 * TEST 4: Apple M5 Max Calibrated VCAP Planner (`B = 1, 2, 4, 8`)
 * ============================================================================ */

static void run_test_4_vcap_m5_max() {
    std::printf("\n=== TEST 4: M5 Max Calibrated VCAP Dynamic Verify-Width Planner (B = 1, 2, 4, 8) ===\n");
    StrataDFlash2VcapPlanner pl{};
    strata_dflash2_vcap_init_m5_max(&pl);

    /* Verify measured M5 Max anchors & monotonicity */
    CHECK(std::fabs(pl.verify_ms[1] - 8.50) < 1e-9, "M=1 anchor != 8.5 ms");
    CHECK(std::fabs(pl.verify_ms[4] - 16.40) < 1e-9, "M=4 anchor != 16.4 ms");
    CHECK(std::fabs(pl.verify_ms[8] - 23.60) < 1e-9, "M=8 anchor != 23.6 ms");
    const double cliff_ratio = pl.verify_ms[8] / pl.verify_ms[1];
    CHECK(cliff_ratio > 2.75 && cliff_ratio < 2.80, "M=8/M=1 ratio=%.3f expected ~2.776", cliff_ratio);
    for (uint32_t m = 2; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) {
        CHECK(pl.verify_ms[m] >= pl.verify_ms[m - 1], "verify_ms non-monotone at M=%u", m);
    }
    for (uint32_t b = 2; b <= STRATA_DFLASH2_VCAP_MAX_STREAMS; ++b) {
        CHECK(pl.hold_ms[b] >= pl.hold_ms[b - 1], "hold_ms non-monotone at B=%u", b);
    }

    const uint32_t batches[4] = {1U, 2U, 4U, 8U};
    const struct { const char* label; float m_accept; } regimes[] = {
        {"ultra-hard prose", 0.30f},
        {"hard prose",       0.45f},
        {"medium prose",     0.65f},
        {"MT-Bench prose",   0.78f},
        {"code / math",      0.88f},
    };

    std::printf("  %-17s | %2s | %6s | %4s | %8s | %8s | %8s | %6s\n",
                "Regime (m)", "B", "K/strm", "Rows", "K=0 tps", "Fix7 tps", "VCAP tps", "Gain");
    std::printf("  ------------------+----+--------+------+----------+----------+----------+-------\n");

    for (uint32_t B : batches) {
        for (const auto& rg : regimes) {
            StrataDFlash2VcapStreamInput ins[STRATA_DFLASH2_VCAP_MAX_STREAMS]{};
            for (uint32_t s = 0; s < B; ++s) {
                ins[s].eligible_to_draft     = true;
                ins[s].sampled               = true;
                ins[s].max_draft_k           = 7U;
                ins[s].chances_precalibrated = true;
                for (uint32_t k = 0; k < 7U; ++k) ins[s].raw_chances[k] = rg.m_accept;
            }
            StrataDFlash2VcapPlanResult res{};
            CHECK(strata_dflash2_vcap_plan_round(&pl, ins, B, false, &res) == 0, "plan_round failed");

            /* Compute naive fixed K=7 throughput for comparison */
            double e_fix7 = 0.0, cum = 1.0;
            for (uint32_t k = 0; k < 7U; ++k) { cum *= rg.m_accept; e_fix7 += cum; }
            const double fix7_tps = 1000.0 * static_cast<double>(B) * (1.0 + e_fix7) /
                                    (pl.verify_ms[B * 8U] + pl.hold_ms[B]);

            std::printf("  %-17s | %2u | %6.2f | %4u | %8.1f | %8.1f | %8.1f | %5.2fx\n",
                        rg.label, B, static_cast<double>(res.total_drafts) / static_cast<double>(B),
                        res.total_rows, res.baseline_k0_tps, fix7_tps, res.predicted_tps,
                        res.predicted_gain_vs_k0);

            /* Strictly >= K=0 break-even AND >= naive fixed K=7 everywhere! */
            CHECK(res.predicted_tps >= res.baseline_k0_tps - 1e-9,
                  "VCAP regressed below K=0 at B=%u %s", B, rg.label);
            CHECK(res.predicted_tps >= fix7_tps - 1e-9,
                  "VCAP below naive fixed K=7 at B=%u %s", B, rg.label);

            if (rg.m_accept <= 0.45f) {
                CHECK(res.total_drafts == 0U,
                      "Hard prose (m=%.2f, B=%u) should trim to K=0 to avoid M5 MoE cliff (got D=%u)",
                      rg.m_accept, B, res.total_drafts);
            }
            if (rg.m_accept == 0.65f) {
                CHECK(res.total_drafts > 0U && res.total_drafts < B * 7U,
                      "Medium prose (B=%u) should trim to intermediate width (got D=%u)", B, res.total_drafts);
                CHECK(res.predicted_tps > res.baseline_k0_tps * 1.10 && res.predicted_tps > fix7_tps * 1.10,
                      "Medium prose VCAP should beat BOTH K=0 and fixed K=7 by >10%% at B=%u", B);
            }
            if (rg.m_accept >= 0.88f) {
                CHECK(res.total_drafts >= B * 6U,
                      "Code/math (B=%u) should widen to K>=6 (got D=%u)", B, res.total_drafts);
            }
        }
    }

    /* Mixed heterogeneous B=8 batch: 4 hard prose (m=0.30) + 4 code (m=0.90) */
    {
        StrataDFlash2VcapStreamInput mix_in[8]{};
        for (uint32_t s = 0; s < 8U; ++s) {
            mix_in[s].eligible_to_draft     = true;
            mix_in[s].sampled               = true;
            mix_in[s].max_draft_k           = 7U;
            mix_in[s].chances_precalibrated = true;
            const float m = (s < 4U) ? 0.30f : 0.90f;
            for (uint32_t k = 0; k < 7U; ++k) mix_in[s].raw_chances[k] = m;
        }
        StrataDFlash2VcapPlanResult mix_res{};
        CHECK(strata_dflash2_vcap_plan_round(&pl, mix_in, 8U, false, &mix_res) == 0, "mixed plan_round failed");
        std::printf("  Mixed B=8 (4 hard + 4 code): drafts=[%u,%u,%u,%u | %u,%u,%u,%u] rows=%u tps=%.1f (%.2fx K=0)\n",
                    mix_res.verify_drafts[0], mix_res.verify_drafts[1], mix_res.verify_drafts[2], mix_res.verify_drafts[3],
                    mix_res.verify_drafts[4], mix_res.verify_drafts[5], mix_res.verify_drafts[6], mix_res.verify_drafts[7],
                    mix_res.total_rows, mix_res.predicted_tps, mix_res.predicted_gain_vs_k0);
        for (uint32_t s = 0; s < 4U; ++s) {
            CHECK(mix_res.verify_drafts[s] == 0U, "Mixed batch hard stream %u should get 0 drafts", s);
        }
        for (uint32_t s = 4U; s < 8U; ++s) {
            CHECK(mix_res.verify_drafts[s] >= 6U, "Mixed batch code stream %u should get >=6 drafts", s);
        }
    }

    /* Landing calibration convergence & separate greedy/sampled tables */
    {
        StrataDFlash2VcapPlanner cal{};
        strata_dflash2_vcap_init_m5_max(&cal);
        const float raw_c[7] = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f};
        /* Train greedy at 85% accept and sampled at 25% accept in the exact same raw bin! */
        for (int i = 0; i < 200; ++i) {
            strata_dflash2_vcap_landing_observe(&cal.landing, false, 0.50, (i % 20) < 17); /* 85% */
            strata_dflash2_vcap_landing_observe(&cal.landing, true,  0.50, (i % 4) == 0); /* 25% */
        }
        const double p_g = strata_dflash2_vcap_landing_chance(&cal.landing, false, 0.50);
        const double p_s = strata_dflash2_vcap_landing_chance(&cal.landing, true,  0.50);
        CHECK(std::fabs(p_g - 0.85) < 0.03, "Greedy landing calibration=%.4f expected ~0.85", p_g);
        CHECK(std::fabs(p_s - 0.25) < 0.03, "Sampled landing calibration=%.4f expected ~0.25", p_s);

        /* Online observe_round & EMA latency monotonicity */
        strata_dflash2_vcap_observe_round(&cal, true, raw_c, 4U, 2U);
        strata_dflash2_vcap_observe_verify_ms(&cal, 8U, 30.0); /* simulate 64K KV overhead */
        strata_dflash2_vcap_observe_hold_ms(&cal, 4U, 2.2);
        for (uint32_t m = 2; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) {
            CHECK(cal.verify_ms[m] >= cal.verify_ms[m - 1], "EMA verify_ms broke monotonicity at M=%u", m);
        }
        for (uint32_t b = 2; b <= STRATA_DFLASH2_VCAP_MAX_STREAMS; ++b) {
            CHECK(cal.hold_ms[b] >= cal.hold_ms[b - 1], "EMA hold_ms broke monotonicity at B=%u", b);
        }
    }
}

/* ============================================================================
 * TEST 5: Qwen4 Causal DFlash2 Sidecar, CPU FP32 Oracle & Causal Truncation Proof
 * ============================================================================ */

static void run_test_5_qwen4_causal_dflash2() {
    std::printf("\n=== TEST 5: Qwen4 Causal DFlash2 Sidecar & Causal Truncation (block=4 == block=8[:4]) ===\n");
    char q4_path[512] = {};
    if (strata_dflash2_resolve_qwen4_path(nullptr, q4_path, sizeof(q4_path)) != 1) {
        std::printf("  [SKIP] Qwen4 DFlash2 sidecar `%s` not found in cache\n", STRATA_DFLASH2_QWEN4_FILENAME);
        return;
    }

    StrataDFlash2Sidecar sc{};
    const int rc = strata_dflash2_load_sidecar(q4_path, &sc);
    CHECK(rc == 0, "strata_dflash2_load_sidecar(%s) failed rc=%d", q4_path, rc);
    if (rc != 0) return;

    const StrataDFlash2Config& c = sc.hdr.cfg;
    CHECK(c.is_causal == 1U, "Qwen4 DFlash2 is_causal=%u != 1", c.is_causal);
    CHECK(c.num_layers == 5U, "Qwen4 DFlash2 num_layers=%u != 5", c.num_layers);
    CHECK(c.hidden_size == 2048U, "Qwen4 DFlash2 hidden_size=%u != 2048", c.hidden_size);
    CHECK(c.intermediate_size == 6144U, "Qwen4 DFlash2 intermediate_size=%u != 6144", c.intermediate_size);
    CHECK(c.num_attention_heads == 16U && c.num_key_value_heads == 2U && c.head_dim == 128U,
          "Qwen4 DFlash2 GQA geometry mismatch (%u:%u x %u)", c.num_attention_heads, c.num_key_value_heads, c.head_dim);
    CHECK(c.num_taps == 5U, "Qwen4 DFlash2 num_taps=%u != 5", c.num_taps);
    const uint32_t want_tids[5] = {19U, 23U, 27U, 31U, 35U};
    for (uint32_t i = 0U; i < 5U; ++i) {
        const uint32_t got = strata_dflash2_target_layer_id(&sc.hdr, i);
        CHECK(got == want_tids[i], "Qwen4 target_layer_id[%u]=%u != %u", i, got, want_tids[i]);
    }
    CHECK(c.mask_token_id == 248077U, "Qwen4 mask_token_id=%u != 248077", c.mask_token_id);
    CHECK(c.vocab_size_unpadded == 248320U, "Qwen4 vocab=%u != 248320", c.vocab_size_unpadded);
    CHECK(std::fabs(c.final_logit_softcapping) < 1e-6f, "Qwen4 softcap=%.3f != 0", c.final_logit_softcapping);
    CHECK(sc.hdr.kv_ring_bytes_per_stream == 10ULL * 1024ULL * 1024ULL,
          "Qwen4 KV ring=%llu != 10 MiB", static_cast<unsigned long long>(sc.hdr.kv_ring_bytes_per_stream));

    /* CPU FP32 Causal Truncation Proof (`block_len = 4` vs `block_len = 8[:4]`, with SWA-2048 wraparound!) */
    const uint32_t n_ctx      = 6U;
    const uint32_t pos0       = 2045U;
    const uint32_t anchor_pos = pos0 + n_ctx;
    const uint32_t anchor_id  = 42U;
    const uint32_t H          = c.hidden_size;

    std::vector<float> taps(static_cast<size_t>(n_ctx) * c.num_taps * H);
    for (size_t i = 0; i < taps.size(); ++i) taps[i] = det_rand_f32(0x4444ULL, i, 0.30f);
    std::vector<float> embeds(c.block_size * H);
    for (size_t i = 0; i < embeds.size(); ++i) embeds[i] = det_rand_f32(0x5555ULL, i, 0.35f);

    FixedTop16 fx{};
    for (uint32_t t = 0U; t < STRATA_DFLASH2_MAX_DRAFT_K; ++t) {
        for (uint32_t k = 0U; k < STRATA_DFLASH2_SELECTOR_TOP_K; ++k) {
            fx.ids[t][k]   = 100U + t * 500U + k * 19U;
            fx.unary[t][k] = 16.0f - static_cast<float>(k) * 0.9f + det_rand_f32(0x6666ULL, t * 16 + k, 0.4f);
        }
    }

    StrataDFlash2CpuCtx* ctx = strata_dflash2_cpu_ctx_create_for_cfg(&c);
    CHECK(ctx != nullptr, "strata_dflash2_cpu_ctx_create_for_cfg failed");
    if (ctx) {
        CHECK(strata_dflash2_cpu_ingest_ctx(&sc, ctx, taps.data(), n_ctx, pos0) == 0, "Qwen4 CPU ingest failed");
        auto out8 = std::make_unique<StrataDFlash2CpuBlockOut>();
        auto out4 = std::make_unique<StrataDFlash2CpuBlockOut>();
        CHECK(strata_dflash2_cpu_ref_block_len(&sc, ctx, embeds.data(), 8U, anchor_id, anchor_pos,
                                               &fixed_top16_cb, &fx, 0.0f, 0ULL, false, out8.get()) == 0,
              "Qwen4 CPU ref block=8 failed");
        CHECK(strata_dflash2_cpu_ref_block_len(&sc, ctx, embeds.data(), 4U, anchor_id, anchor_pos,
                                               &fixed_top16_cb, &fx, 0.0f, 0ULL, false, out4.get()) == 0,
              "Qwen4 CPU ref block=4 failed");

        double h_cos = 0.0, h_snr = 0.0, h_max = 0.0;
        double g_cos = 0.0, g_snr = 0.0, g_max = 0.0;
        vec_metrics(out8->h_final, out4->h_final, 4U * H, &h_cos, &h_snr, &h_max);
        vec_metrics(out8->selector_g, out4->selector_g, 3U * STRATA_DFLASH2_SELECTOR_RANK, &g_cos, &g_snr, &g_max);
        uint32_t d_match = 0U;
        for (uint32_t t = 0U; t < 3U; ++t) {
            if (out8->draft_ids[t] == out4->draft_ids[t]) ++d_match;
        }
        std::printf("  Qwen4 Causal block=4 vs block=8[:4]: h_max=%.2e (cos=%.9f) | g_max=%.2e | drafts=%u/3\n",
                    h_max, h_cos, g_max, d_match);
        CHECK(h_max < 1e-5, "Causal truncation h_final max_abs=%.3e >= 1e-5", h_max);
        CHECK(g_max < 1e-5, "Causal truncation selector_g max_abs=%.3e >= 1e-5", g_max);
        CHECK(d_match == 3U, "Causal truncation draft match=%u/3 != 3", d_match);

        /* Sampled BV context-only chances invariance on Qwen4 sidecar */
        auto bv1 = std::make_unique<StrataDFlash2CpuBlockOut>();
        auto bv2 = std::make_unique<StrataDFlash2CpuBlockOut>();
        const uint64_t ds1 = strata_dflash2_bv_draft_seed(4242ULL, 1ULL);
        const uint64_t ds2 = strata_dflash2_bv_draft_seed(4242ULL, 77777ULL);
        CHECK(strata_dflash2_cpu_ref_block_len(&sc, ctx, embeds.data(), 8U, anchor_id, anchor_pos,
                                               &fixed_top16_cb, &fx, 1.0f, ds1, true, bv1.get()) == 0, "Qwen4 BV s1");
        CHECK(strata_dflash2_cpu_ref_block_len(&sc, ctx, embeds.data(), 8U, anchor_id, anchor_pos,
                                               &fixed_top16_cb, &fx, 1.0f, ds2, true, bv2.get()) == 0, "Qwen4 BV s2");
        bool chances_same = true, drafts_diff = false;
        for (uint32_t t = 0U; t < 7U; ++t) {
            if (std::memcmp(&bv1->chances[t], &bv2->chances[t], sizeof(float)) != 0) chances_same = false;
            if (bv1->draft_ids[t] != bv2->draft_ids[t]) drafts_diff = true;
        }
        CHECK(chances_same, "Qwen4 BV context-only chances differed across draft seeds!");
        CHECK(drafts_diff, "Qwen4 BV T=1.0 should draw distinct drafts across seeds");
        strata_dflash2_cpu_ctx_destroy(ctx);
    }
    strata_dflash2_free_sidecar(&sc);
}

/* ============================================================================
 * TEST 6: Shared-Cost Context-Bucketed VCAP Depth Controller (`omlx#6059` + Metal)
 * ============================================================================ */

static void run_test_6_shared_cost_vcap_bank() {
    std::printf("\n=== TEST 6: Shared-Cost Context-Bucketed VCAP Bank (4 Buckets, after_full, Counterfactual, Probe) ===\n");

    /* 6a. Context-bucket isolation (<4K vs 4K-16K vs 16K-64K vs >=64K) */
    CHECK(strata_dflash2_vcap_ctx_bucket(0U)      == 0U, "ctx 0 -> bucket 0");
    CHECK(strata_dflash2_vcap_ctx_bucket(4095U)   == 0U, "ctx 4095 -> bucket 0");
    CHECK(strata_dflash2_vcap_ctx_bucket(4096U)   == 1U, "ctx 4096 -> bucket 1");
    CHECK(strata_dflash2_vcap_ctx_bucket(16384U)  == 2U, "ctx 16384 -> bucket 2");
    CHECK(strata_dflash2_vcap_ctx_bucket(65536U)  == 3U, "ctx 65536 -> bucket 3");

    StrataDFlash2VcapCtxBank bank{};
    strata_dflash2_vcap_bank_init(&bank, nullptr, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, /*is_dflash2=*/true);
    const double b0_before = strata_dflash2_vcap_bank_table(&bank, 512U, nullptr)->verify_ms[7];
    for (int i = 0; i < 6; ++i) {
        strata_dflash2_vcap_bank_observe_verify(&bank, 32768U, 7U, 38.0); /* heavy 32K KV verify */
    }
    const double b0_after = strata_dflash2_vcap_bank_table(&bank, 512U, nullptr)->verify_ms[7];
    const double b2_after = strata_dflash2_vcap_bank_table(&bank, 32768U, nullptr)->verify_ms[7];
    CHECK(std::fabs(b0_before - b0_after) < 1e-9,
          "Bucket 0 polluted by 32K observation! before=%.3f after=%.3f", b0_before, b0_after);
    CHECK(b2_after > 34.0, "Bucket 2 did not converge toward 38 ms (got %.2f)", b2_after);
    std::printf("  [6a] Bucket isolation: b0=%.2f ms (unchanged) | b2(32K)=%.2f ms : PASS\n", b0_after, b2_after);

    /* 6b. Sequential MTP vs Causal DFlash2 draft cost & rollback pricing */
    {
        StrataDFlash2VcapCtxBank seq_bk{}, df2_bk{};
        strata_dflash2_vcap_bank_init(&seq_bk, nullptr, STRATA_DFLASH2_DRAFT_COST_SEQUENTIAL_MTP, false);
        strata_dflash2_vcap_bank_init(&df2_bk, nullptr, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        seq_bk.draft_step_ms[1] = 2.5; /* expensive sequential step -> should trim shallower than parallel block */
        df2_bk.hold_blk_ms[1][4] = 1.1;
        df2_bk.hold_blk_ms[1][8] = 1.6;
        StrataDFlash2VcapStreamInput in{};
        in.eligible_to_draft = true;
        in.sampled = false;
        in.max_draft_k = 6U;
        in.chances_precalibrated = true;
        for (uint32_t j = 0U; j < 6U; ++j) in.raw_chances[j] = 0.80f;
        StrataDFlash2VcapPlanResult r_seq{}, r_df2{};
        CHECK(strata_dflash2_vcap_plan_round_ex(&seq_bk, 256U, &in, 1U, false, 0U, &r_seq) == 0, "seq plan failed");
        CHECK(strata_dflash2_vcap_plan_round_ex(&df2_bk, 256U, &in, 1U, false, 0U, &r_df2) == 0, "df2 plan failed");
        CHECK(r_df2.verify_drafts[0] > r_seq.verify_drafts[0],
              "Parallel causal DFlash2 (K=%u) should plan deeper than expensive sequential MTP (K=%u)",
              r_df2.verify_drafts[0], r_seq.verify_drafts[0]);
        std::printf("  [6b] Cost model check: Seq-MTP K=%u vs Causal-DF2 K=%u : PASS\n",
                    r_seq.verify_drafts[0], r_df2.verify_drafts[0]);
    }

    /* 6c. `after_full` regime + free counterfactual `k+1` greedy label + sampled safety */
    {
        StrataDFlash2VcapCtxBank bk{};
        strata_dflash2_vcap_bank_init(&bk, nullptr, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        StrataDFlash2SlotAccept sl{};
        strata_dflash2_slot_accept_reset(&sl);

        const uint32_t blk_before = strata_dflash2_vcap_choose_causal_block(&bk, 100U, &sl, 6U, 8U);
        /* Full greedy accept with matching extra counterfactual token -> after_full = true AND pos k credited! */
        strata_dflash2_accept_observe_round(&bk.accept, &sl, 3U, 3U, /*has_extra=*/true, /*extra_matched=*/true, /*is_greedy=*/true);
        CHECK(sl.after_full == true, "Greedy full accept + matching extra should set after_full=true");
        CHECK(sl.req_acc[0][3] > 0.5 && sl.req_seen[0][3] > 0.5, "Counterfactual k+1 hit not recorded at pos=3");
        const uint32_t blk_after = strata_dflash2_vcap_choose_causal_block(&bk, 100U, &sl, 6U, 8U);
        CHECK(blk_after >= blk_before && blk_after == 7U,
              "after_full streak should widen causal block (before=%u, after=%u)", blk_before, blk_after);

        /* Greedy full accept with MISSED extra counterfactual token -> after_full = false AND miss recorded at pos k! */
        strata_dflash2_accept_observe_round(&bk.accept, &sl, 3U, 3U, /*has_extra=*/true, /*extra_matched=*/false, /*is_greedy=*/true);
        CHECK(sl.after_full == false, "Greedy full accept + missed extra should set after_full=false");
        CHECK(sl.req_seen[1][3] > 0.5 && sl.req_acc[1][3] < 0.01, "Counterfactual k+1 miss not recorded");

        /* Sampled full accept (`is_greedy=false`): ignores extra label (0.00000 KL safety!) and sets after_full=true */
        strata_dflash2_accept_observe_round(&bk.accept, &sl, 3U, 3U, /*has_extra=*/true, /*extra_matched=*/false, /*is_greedy=*/false);
        CHECK(sl.after_full == true, "Sampled full accept must set after_full=true without peeking at extra draft");
        std::printf("  [6c] after_full + counterfactual k+1 + BV safety: blk %u -> %u : PASS\n", blk_before, blk_after);
    }

    /* 6d. Optimistic-floor stale-plausible re-probing recovery */
    {
        StrataDFlash2VcapCtxBank bk{};
        strata_dflash2_vcap_bank_init(&bk, nullptr, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        StrataDFlash2SlotAccept sl{};
        strata_dflash2_slot_accept_reset(&sl);

        /* Record 3 fast observations for M=2..4 and a temporary slow spike at M=7, then advance clock past 4000ms */
        for (int i = 0; i < 3; ++i) {
            strata_dflash2_vcap_bank_observe_verify(&bk, 128U, 2U, 10.0);
            strata_dflash2_vcap_bank_observe_verify(&bk, 128U, 3U, 11.0);
            strata_dflash2_vcap_bank_observe_verify(&bk, 128U, 4U, 12.0);
        }
        strata_dflash2_vcap_bank_observe_verify(&bk, 128U, 7U, 26.0); /* stale slow spike at K=6 */
        bk.clock_ms += 5000.0; /* > kStaleMs (4000 ms) */
        sl.cycles = 20U;
        const float hi_chances[6] = {0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f};
        const uint32_t probed = strata_dflash2_vcap_maybe_probe(
            &bk, 128U, &sl, hi_chances, true, false, 6U, /*chosen_k=*/3U, /*hold_already_paid=*/true);
        CHECK(probed > 3U, "Stale-plausible re-probing should explore deeper than K=3 (got %u)", probed);
        /* Immediately calling again must respect kProbeGap=8 cooldown */
        const uint32_t cooled = strata_dflash2_vcap_maybe_probe(
            &bk, 128U, &sl, hi_chances, true, false, 6U, /*chosen_k=*/3U, /*hold_already_paid=*/true);
        CHECK(cooled == 3U, "Re-probe cooldown violated (expected 3, got %u)", cooled);
        std::printf("  [6d] Stale-plausible re-probe recovery: K=3 -> probe K=%u (cooldown=%u) : PASS\n", probed, cooled);
    }
}

/* ============================================================================
 * TEST 7: Quant-Profile VCAP (Qwen4-35B-A3B Q8_0 calibrated curve, kill-switch, re-anchor)
 * ============================================================================ */

static void run_test_7_vcap_quant_profiles() {
    std::printf("\n=== TEST 7: Quant-Profile VCAP (Q8_0 curve, profile selection, kill-switch, re-anchor) ===\n");

    /* 7a. Legacy -fast NVFP4 init is byte-identical through every profile-aware entry point */
    {
        StrataDFlash2VcapPlanner legacy{}, prof{}, applied{};
        strata_dflash2_vcap_init_m5_max(&legacy);
        strata_dflash2_vcap_init_m5_max_profile(&prof, STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4, true);
        CHECK(std::memcmp(&legacy, &prof, sizeof(legacy)) == 0, "FAST_NVFP4 profile init differs from legacy init");
        strata_dflash2_vcap_init_m5_max(&applied);
        CHECK(strata_dflash2_vcap_apply_profile(&applied, STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4, true, 3472000000ULL) == 0,
              "apply FAST profile should succeed");
        CHECK(std::memcmp(&legacy, &applied, sizeof(legacy)) == 0, "apply FAST profile must be a no-op");
        CHECK(legacy.profile == 0U && legacy.blk_headroom_frac == 0.0 && legacy.hold_blk_scale[8] == 0.0 &&
              legacy.lr_alpha == 0.0 && legacy.step_overhead_ms == 0.0,
              "legacy planner must carry zeroed profile extensions");
        CHECK(std::fabs(legacy.verify_ms[1] - 8.50) < 1e-12 && std::fabs(legacy.verify_ms[8] - 23.60) < 1e-12 &&
              std::fabs(legacy.hold_ms[1] - 1.50) < 1e-12, "legacy -fast anchors changed");
        CHECK(strata_dflash2_vcap_apply_profile(&applied, 99U, true, 0ULL) == -1, "unknown profile must be rejected");
        CHECK(strata_dflash2_vcap_apply_profile(nullptr, STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8, true, 0ULL) == -1,
              "null planner must be rejected");
        std::printf("  [7a] FAST_NVFP4 profile byte-identical to legacy init : PASS\n");
    }

    /* 7b. Q8_0 init matches the single anchor table, is monotone, and sets DF2 hold/block shape */
    {
        const StrataDFlash2VcapAnchor* anc = nullptr;
        const uint32_t n_anc = strata_dflash2_vcap_profile_anchors(STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8, &anc);
        CHECK(n_anc >= 8U && anc != nullptr, "Q8 anchor table missing");
        const StrataDFlash2VcapAnchor* none = reinterpret_cast<const StrataDFlash2VcapAnchor*>(0x1);
        CHECK(strata_dflash2_vcap_profile_anchors(STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4, &none) == 0U && none == nullptr,
              "FAST profile should expose no override anchors");
        StrataDFlash2VcapPlanner q8{};
        strata_dflash2_vcap_init_m5_max_q8(&q8);
        CHECK(q8.profile == STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8, "Q8 init profile tag");
        for (uint32_t i = 0U; anc && i < n_anc; ++i) {
            CHECK(std::fabs(q8.verify_ms[anc[i].m] - anc[i].ms) < 1e-9, "Q8 verify_ms[%u]=%.3f != anchor %.3f",
                  anc[i].m, q8.verify_ms[anc[i].m], anc[i].ms);
        }
        CHECK(std::fabs(q8.verify_ms[1] - 7.85) < 1e-9 && std::fabs(q8.verify_ms[7] - 16.25) < 1e-9,
              "Q8 M=1/M=7 anchors (7.85 / 16.25 ms)");
        for (uint32_t m = 2U; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) {
            CHECK(q8.verify_ms[m] >= q8.verify_ms[m - 1U], "Q8 verify_ms non-monotone at M=%u", m);
        }
        /* Post-Stage-3 Q8 marginal row cost M=4->5 is ~1.15 ms: no legacy byte-scaled 3.3 ms cliff */
        CHECK(q8.verify_ms[5] - q8.verify_ms[4] < 2.0, "Q8 M=4->5 slope %.2f ms too steep",
              q8.verify_ms[5] - q8.verify_ms[4]);
        CHECK(std::fabs(q8.hold_ms[1] - 1.65) < 1e-9, "Q8 DF2 hold B=1 = %.3f (expected 1.65)", q8.hold_ms[1]);
        for (uint32_t b = 2U; b <= STRATA_DFLASH2_VCAP_MAX_STREAMS; ++b) {
            CHECK(q8.hold_ms[b] >= q8.hold_ms[b - 1U], "Q8 hold_ms non-monotone at B=%u", b);
        }
        CHECK(q8.hold_blk_scale[8] == 1.0 && q8.hold_blk_scale[2] > 0.70 && q8.blk_headroom_frac > 0.0,
              "Q8 DF2 block shape / headroom not set");
        /* Landing priors + limits identical to legacy (curve-only overlay) */
        StrataDFlash2VcapPlanner legacy{};
        strata_dflash2_vcap_init_m5_max(&legacy);
        CHECK(std::memcmp(&legacy.landing, &q8.landing, sizeof(legacy.landing)) == 0 &&
              legacy.max_total_rows == q8.max_total_rows && legacy.ema_alpha == q8.ema_alpha,
              "Q8 overlay must not touch Landing / limits / EMA");
        /* MTP drafter (non-DF2) overlay keeps hold curve & legacy block shape */
        StrataDFlash2VcapPlanner mtp{};
        strata_dflash2_vcap_init_m5_max_profile(&mtp, STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8, false);
        CHECK(std::memcmp(mtp.hold_ms, legacy.hold_ms, sizeof(mtp.hold_ms)) == 0 && mtp.hold_blk_scale[8] == 0.0 &&
              mtp.blk_headroom_frac == 0.0 && std::fabs(mtp.verify_ms[4] - 12.60) < 1e-9,
              "Q8 MTP overlay should change verify only");
        /* Active-bytes rescale (q8-moe style bundles) + clamp */
        StrataDFlash2VcapPlanner sc{};
        strata_dflash2_vcap_init_m5_max(&sc);
        strata_dflash2_vcap_apply_profile(&sc, STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8, true, 3819200000ULL); /* x1.10 */
        CHECK(std::fabs(sc.verify_ms[1] - 7.85 * 1.10) < 1e-6, "Q8 bytes rescale x1.10 got %.4f", sc.verify_ms[1]);
        strata_dflash2_vcap_apply_profile(&sc, STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8, true, 1000000000ULL); /* clamp 0.75 */
        CHECK(std::fabs(sc.verify_ms[4] - 12.60 * 0.75) < 1e-6, "Q8 bytes rescale clamp got %.4f", sc.verify_ms[4]);
        std::printf("  [7b] Q8_0 curve M=1..7 = %.2f/%.2f/%.2f/%.2f/%.2f/%.2f/%.2f ms, hold=%.2f ms : PASS\n",
                    q8.verify_ms[1], q8.verify_ms[2], q8.verify_ms[3], q8.verify_ms[4], q8.verify_ms[5],
                    q8.verify_ms[6], q8.verify_ms[7], q8.hold_ms[1]);
    }

    /* 7c. Profile auto-selection + `STRATA_VCAP_Q8_CURVE` kill-switch */
    {
        CHECK(strata_dflash2_vcap_resolve_profile(false, nullptr) == STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4, "NVFP4 -> FAST");
        CHECK(strata_dflash2_vcap_resolve_profile(false, "1")     == STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4, "NVFP4 ignores env=1");
        CHECK(strata_dflash2_vcap_resolve_profile(true, nullptr)  == STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8,   "Q8 default -> Q8");
        CHECK(strata_dflash2_vcap_resolve_profile(true, "")       == STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8,   "Q8 empty env -> Q8");
        CHECK(strata_dflash2_vcap_resolve_profile(true, "1")      == STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8,   "Q8 env=1 -> Q8");
        const char* offs[] = {"0", "off", "OFF", "false", "No", "legacy", "fast"};
        for (const char* o : offs) {
            CHECK(strata_dflash2_vcap_resolve_profile(true, o) == STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4,
                  "kill-switch '%s' should force legacy curve", o);
        }
        std::printf("  [7c] Profile selection + STRATA_VCAP_Q8_CURVE kill-switch : PASS\n");
    }

    /* 7d. Runtime re-anchor `STRATA_VCAP_ANCHORS` */
    {
        StrataDFlash2VcapPlanner a{};
        strata_dflash2_vcap_init_m5_max_q8(&a);
        const double old_m9 = a.verify_ms[9];
        CHECK(strata_dflash2_vcap_apply_anchor_override(&a, "9.0, 11.0, 12.5") == 3U, "positional override count");
        CHECK(std::fabs(a.verify_ms[1] - 9.0) < 1e-9 && std::fabs(a.verify_ms[3] - 12.5) < 1e-9, "positional rows");
        CHECK(std::fabs(a.verify_ms[9] - old_m9 * (12.5 / 11.20)) < 1e-9, "rows above last anchor scale by its ratio");
        StrataDFlash2VcapPlanner b{};
        strata_dflash2_vcap_init_m5_max_q8(&b);
        CHECK(strata_dflash2_vcap_apply_anchor_override(&b, "1:9.0,4:15.0") == 2U, "explicit m:ms override count");
        CHECK(std::fabs(b.verify_ms[2] - 11.0) < 1e-9 && std::fabs(b.verify_ms[3] - 13.0) < 1e-9,
              "explicit anchors interpolate interior rows (got %.3f / %.3f)", b.verify_ms[2], b.verify_ms[3]);
        StrataDFlash2VcapPlanner c{}, c0{};
        strata_dflash2_vcap_init_m5_max_q8(&c);
        c0 = c;
        CHECK(strata_dflash2_vcap_apply_anchor_override(&c, "abc") == 0U, "garbage spec rejected");
        CHECK(strata_dflash2_vcap_apply_anchor_override(&c, "4:15,2:12") == 0U, "non-increasing rows rejected");
        CHECK(strata_dflash2_vcap_apply_anchor_override(&c, "9.0,-1") == 0U, "negative ms rejected");
        CHECK(strata_dflash2_vcap_apply_anchor_override(&c, nullptr) == 0U && strata_dflash2_vcap_apply_anchor_override(&c, "") == 0U,
              "null/empty spec is a no-op");
        CHECK(std::memcmp(&c, &c0, sizeof(c)) == 0, "rejected override must leave planner untouched");
        StrataDFlash2VcapPlanner d{};
        strata_dflash2_vcap_init_m5_max_q8(&d);
        CHECK(strata_dflash2_vcap_apply_anchor_override(&d, "3:30.0") == 1U, "single anchor override");
        for (uint32_t m = 2U; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) {
            CHECK(d.verify_ms[m] >= d.verify_ms[m - 1U], "override monotonicity broken at M=%u", m);
        }
        std::printf("  [7d] STRATA_VCAP_ANCHORS runtime re-anchor (positional, m:ms, rejects) : PASS\n");
    }

    /* 7e. Bank seeding: Q8 DF2 block shape is nearly flat; legacy keeps the 1-pass/2-pass NAX shape */
    {
        StrataDFlash2VcapPlanner q8{}, legacy{};
        strata_dflash2_vcap_init_m5_max_q8(&q8);
        strata_dflash2_vcap_init_m5_max(&legacy);
        StrataDFlash2VcapCtxBank bq{}, bl{}, bnull{};
        strata_dflash2_vcap_bank_init(&bq, &q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        strata_dflash2_vcap_bank_init(&bl, &legacy, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        strata_dflash2_vcap_bank_init(&bnull, nullptr, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        CHECK(std::memcmp(&bl, &bnull, sizeof(bl)) == 0, "legacy-base bank must equal default bank");
        CHECK(std::fabs(bl.hold_blk_ms[1][4] - 1.50 * 0.74) < 1e-9 && std::fabs(bl.hold_blk_ms[1][8] - 1.50) < 1e-9,
              "legacy block shape changed");
        CHECK(std::fabs(bq.hold_blk_ms[1][8] - 1.65) < 1e-9 && std::fabs(bq.hold_blk_ms[1][2] - 1.65 * 0.788) < 1e-9,
              "Q8 block shape not seeded");
        CHECK(bq.hold_blk_ms[1][7] - bq.hold_blk_ms[1][5] < 0.15, "Q8 blk5->7 hold delta should be ~0.08 ms");
        std::printf("  [7e] Bank seeding: Q8 hold blk2/4/7/8 = %.2f/%.2f/%.2f/%.2f ms (legacy blk4=%.2f) : PASS\n",
                    bq.hold_blk_ms[1][2], bq.hold_blk_ms[1][4], bq.hold_blk_ms[1][7], bq.hold_blk_ms[1][8],
                    bl.hold_blk_ms[1][4]);
    }

    /* 7f. Code-greedy under-draft fix: headroom block + Q8 marginal slope plan deeper than legacy curve */
    {
        StrataDFlash2VcapPlanner q8{}, old_q8{};
        strata_dflash2_vcap_init_m5_max_q8(&q8);
        /* Reconstruct the pre-fix effective Qwen4 Q8 curve (Q4 anchors x 3.472/2.2256) via re-anchor */
        old_q8 = q8;
        old_q8.blk_headroom_frac = 0.0;
        for (uint32_t blk = 0U; blk <= STRATA_DFLASH2_BLOCK_SIZE; ++blk) old_q8.hold_blk_scale[blk] = 0.0;
        old_q8.hold_ms[1] = 2.15;
        CHECK(strata_dflash2_vcap_apply_anchor_override(&old_q8, "11.34,15.27,16.75,17.80,21.06,22.84,23.73,25.96") == 8U,
              "legacy byte-scaled curve override");
        StrataDFlash2VcapCtxBank bq{}, bo{};
        strata_dflash2_vcap_bank_init(&bq, &q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        strata_dflash2_vcap_bank_init(&bo, &old_q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);

        /* Post-hold sunk-cost plan on code-like live chances (0.75/slot) */
        StrataDFlash2VcapStreamInput in{};
        in.eligible_to_draft = true;
        in.sampled = false;
        in.max_draft_k = 6U;
        in.chances_precalibrated = true;
        for (uint32_t j = 0U; j < 6U; ++j) in.raw_chances[j] = 0.75f;
        StrataDFlash2VcapPlanResult rq{}, ro{};
        CHECK(strata_dflash2_vcap_plan_round_ex(&bq, 300U, &in, 1U, true, 7U, &rq) == 0, "Q8 plan failed");
        CHECK(strata_dflash2_vcap_plan_round_ex(&bo, 300U, &in, 1U, true, 7U, &ro) == 0, "legacy plan failed");
        CHECK(rq.verify_drafts[0] >= 4U, "Q8 curve should cross M=4->5 cleanly at 0.75/slot (got %u)", rq.verify_drafts[0]);
        CHECK(ro.verify_drafts[0] < rq.verify_drafts[0], "legacy curve should under-draft (legacy %u vs Q8 %u)",
              ro.verify_drafts[0], rq.verify_drafts[0]);

        /* Pre-hold block choice on Prose (low accept -> vn<=2): Q8 stays compact (blk<=4, no hold bloat!) */
        StrataDFlash2SlotAccept sl_prose{};
        strata_dflash2_slot_accept_reset(&sl_prose);
        for (int i = 0; i < 12; ++i) {
            strata_dflash2_accept_observe_round(&bq.accept, &sl_prose, 4U, 1U, false, false, true);
        }
        CHECK(sl_prose.after_full == false, "partial accept rounds must clear after_full");
        const uint32_t blk_prose = strata_dflash2_vcap_choose_causal_block(&bq, 300U, &sl_prose, 6U, 8U);
        CHECK(blk_prose <= 4U, "Q8 Prose block should stay compact (got %u)", blk_prose);

        /* Pre-hold block choice on Code after a reject (vn>=3): Q8 grants full-block headroom, legacy caps it */
        StrataDFlash2VcapCtxBank bqc{}, boc{};
        strata_dflash2_vcap_bank_init(&bqc, &q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        strata_dflash2_vcap_bank_init(&boc, &old_q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        StrataDFlash2SlotAccept sl_code{};
        strata_dflash2_slot_accept_reset(&sl_code);
        for (int i = 0; i < 12; ++i) {
            strata_dflash2_accept_observe_round(&bqc.accept, &sl_code, 5U, 3U, false, false, true);
        }
        boc.accept = bqc.accept;
        CHECK(sl_code.after_full == false, "Code partial-accept rounds clear after_full");
        const uint32_t blk_q = strata_dflash2_vcap_choose_causal_block(&bqc, 300U, &sl_code, 6U, 8U);
        const uint32_t blk_o = strata_dflash2_vcap_choose_causal_block(&boc, 300U, &sl_code, 6U, 8U);
        CHECK(blk_q == 7U, "Q8 cheap-headroom on Code (vn>=3) should hold the full block (got %u)", blk_q);
        CHECK(blk_o < 7U, "legacy (no headroom) should cap the block after a reject (got %u)", blk_o);
        /* Expensive block growth disables headroom (rule is cost-gated, not unconditional) */
        StrataDFlash2VcapCtxBank bx = bqc;
        bx.hold_blk_ms[1][7] = bx.hold_blk_ms[1][4] + 2.0;
        bx.hold_blk_ms[1][8] = bx.hold_blk_ms[1][7];
        const uint32_t blk_x = strata_dflash2_vcap_choose_causal_block(&bx, 300U, &sl_code, 6U, 8U);
        CHECK(blk_x < 7U, "costly full block must not be granted (got %u)", blk_x);
        std::printf("  [7f] Under-draft fix: post-hold K Q8=%u vs legacy=%u | blk Prose=%u Code Q8=%u vs legacy=%u (costly=%u) : PASS\n",
                    rq.verify_drafts[0], ro.verify_drafts[0], blk_prose, blk_q, blk_o, blk_x);
    }

    /* 7g. Dinkelbach long-run-rate objective: deeper on above-average rounds, shallower on poor rounds */
    {
        StrataDFlash2VcapPlanner q8{};
        strata_dflash2_vcap_init_m5_max_q8(&q8);
        CHECK(q8.lr_alpha > 0.0, "Q8 profile enables long-run-rate objective");
        CHECK(strata_dflash2_vcap_apply_anchor_override(&q8, "7:17.4") == 1U, "steep M=7 override");
        StrataDFlash2VcapCtxBank bk{};
        strata_dflash2_vcap_bank_init(&bk, &q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        StrataDFlash2VcapStreamInput in{};
        in.eligible_to_draft = true;
        in.max_draft_k = 6U;
        in.chances_precalibrated = true;
        for (uint32_t j = 0U; j < 6U; ++j) in.raw_chances[j] = 0.80f;

        /* Cold (lr_rounds < warm-up): per-round ratio objective => truncates at the steep M=7 row */
        StrataDFlash2VcapCtxBank cold = bk;
        StrataDFlash2VcapPlanResult r_cold{};
        CHECK(strata_dflash2_vcap_plan_round_ex(&cold, 300U, &in, 1U, true, 7U, &r_cold) == 0, "cold plan");
        CHECK(r_cold.verify_drafts[0] == 5U, "cold ratio objective expected K=5 (got %u)", r_cold.verify_drafts[0]);
        CHECK(cold.lr_rounds == 1U && cold.lr_ms_ema > 0.0, "final (post-hold) plan must seed the rate EMA");

        /* Long-run rate 0.11 tok/ms < this round's ratio => take the M=7 row (gain 0.26 tok / 2.1 ms) */
        StrataDFlash2VcapCtxBank warm = bk;
        warm.lr_rounds = 20U; warm.lr_tok_ema = 2.2; warm.lr_ms_ema = 20.0;
        StrataDFlash2VcapPlanResult r_hi{};
        CHECK(strata_dflash2_vcap_plan_round_ex(&warm, 300U, &in, 1U, true, 7U, &r_hi) == 0, "warm plan");
        CHECK(r_hi.verify_drafts[0] == 6U, "Dinkelbach should widen to K=6 on an above-average round (got %u)",
              r_hi.verify_drafts[0]);

        /* Poor round (0.5/slot) with a high long-run rate => shallower than the per-round ratio choice */
        for (uint32_t j = 0U; j < 6U; ++j) in.raw_chances[j] = 0.50f;
        StrataDFlash2VcapCtxBank ratio_bk = bk, hi_bk = bk;
        hi_bk.lr_rounds = 20U; hi_bk.lr_tok_ema = 4.0; hi_bk.lr_ms_ema = 20.0; /* 0.20 tok/ms */
        StrataDFlash2VcapPlanResult r_ratio{}, r_lo{};
        CHECK(strata_dflash2_vcap_plan_round_ex(&ratio_bk, 300U, &in, 1U, true, 7U, &r_ratio) == 0, "ratio plan");
        CHECK(strata_dflash2_vcap_plan_round_ex(&hi_bk, 300U, &in, 1U, true, 7U, &r_lo) == 0, "lr plan");
        CHECK(r_lo.verify_drafts[0] < r_ratio.verify_drafts[0],
              "Dinkelbach should trim a poor round (lr K=%u vs ratio K=%u)", r_lo.verify_drafts[0], r_ratio.verify_drafts[0]);

        /* Pre-hold causal block sizing must NOT update the rate EMA; legacy planners never touch it */
        StrataDFlash2VcapCtxBank pre = bk;
        StrataDFlash2VcapPlanResult r_pre{};
        CHECK(strata_dflash2_vcap_plan_round_ex(&pre, 300U, &in, 1U, false, 0U, &r_pre) == 0, "pre-hold plan");
        CHECK(pre.lr_rounds == 0U && pre.lr_ms_ema == 0.0, "pre-hold plan polluted rate EMA");
        StrataDFlash2VcapCtxBank leg{};
        strata_dflash2_vcap_bank_init(&leg, nullptr, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        StrataDFlash2VcapPlanResult r_leg{};
        CHECK(strata_dflash2_vcap_plan_round_ex(&leg, 300U, &in, 1U, true, 7U, &r_leg) == 0, "legacy plan");
        CHECK(leg.lr_rounds == 0U && leg.lr_tok_ema == 0.0, "legacy planner must not track long-run rate");
        std::printf("  [7g] Dinkelbach objective: cold K=%u -> warm K=%u | poor round ratio K=%u -> lr K=%u : PASS\n",
                    r_cold.verify_drafts[0], r_hi.verify_drafts[0], r_ratio.verify_drafts[0], r_lo.verify_drafts[0]);
    }

    /* 7h. Bayesian non-compounding verify calibration & no-downward-probe guard on Q8 */
    {
        StrataDFlash2VcapPlanner q8{};
        strata_dflash2_vcap_init_m5_max_q8(&q8);
        StrataDFlash2VcapCtxBank bk{};
        strata_dflash2_vcap_bank_init(&bk, &q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);

        /* Uniform 0.90x speedup observed across M=4,5,6,7 repeatedly -> unseen M=1 MUST stay exactly 0.90x! */
        for (int rep = 0; rep < 6; ++rep) {
            for (uint32_t m = 4U; m <= 7U; ++m) {
                strata_dflash2_vcap_bank_observe_verify(&bk, 256U, m, q8.verify_ms[m] * 0.90);
            }
        }
        const StrataDFlash2VcapPlanner* p0 = strata_dflash2_vcap_bank_table(&bk, 256U, nullptr);
        CHECK(std::fabs(p0->verify_ms[1] - q8.verify_ms[1] * 0.90) < 1e-6,
              "unseen M=1 compounded instead of tracking exact 0.90x scale (got %.4f vs %.4f)",
              p0->verify_ms[1], q8.verify_ms[1] * 0.90);
        CHECK(std::fabs(p0->verify_ms[7] - q8.verify_ms[7] * 0.90) < 1e-6,
              "seen M=7 should equal 0.90x anchor (got %.4f)", p0->verify_ms[7]);

        /* Single noisy +3.0 ms MoE spike on M=7 must not blow up marginal slope V[7]-V[6] */
        StrataDFlash2VcapCtxBank bk_n{};
        strata_dflash2_vcap_bank_init(&bk_n, &q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        strata_dflash2_vcap_bank_observe_verify(&bk_n, 256U, 6U, q8.verify_ms[6]);
        strata_dflash2_vcap_bank_observe_verify(&bk_n, 256U, 7U, q8.verify_ms[7] + 3.0);
        const StrataDFlash2VcapPlanner* pn = strata_dflash2_vcap_bank_table(&bk_n, 256U, nullptr);
        const double slope67 = pn->verify_ms[7] - pn->verify_ms[6];
        const double base67  = q8.verify_ms[7] - q8.verify_ms[6];
        CHECK(slope67 < base67 + 0.90, "single noisy M=7 spike distorted slope too much (%.2f vs base %.2f)",
              slope67, base67);

        /* 32K context shift still converges immediately without polluting bucket 0 */
        for (int i = 0; i < 4; ++i) {
            strata_dflash2_vcap_bank_observe_verify(&bk, 32768U, 7U, 36.0);
        }
        const StrataDFlash2VcapPlanner* p2 = strata_dflash2_vcap_bank_table(&bk, 32768U, nullptr);
        CHECK(std::fabs(p2->verify_ms[7] - 36.0) < 0.5, "32K bucket should converge to 36 ms (got %.2f)", p2->verify_ms[7]);
        CHECK(std::fabs(p0->verify_ms[7] - q8.verify_ms[7] * 0.90) < 1e-6, "bucket 0 polluted by 32K");

        /* Q8 maybe_probe with hold_already_paid=true: NEVER probes downward from K=6, still probes UPWARD from K=3 */
        StrataDFlash2SlotAccept sl{};
        strata_dflash2_slot_accept_reset(&sl);
        sl.cycles = 20U;
        const float hi_c[6] = {0.92f, 0.91f, 0.90f, 0.89f, 0.88f, 0.87f};
        /* M=2,3,4 have 0 samples in bk, yet cur=6 must NOT be chopped down! */
        const uint32_t stay6 = strata_dflash2_vcap_maybe_probe(&bk, 256U, &sl, hi_c, true, false, 6U, 6U, true);
        CHECK(stay6 == 6U, "Q8 maybe_probe must not probe downward from K=6 (got %u)", stay6);
        /* Stale slow M=7 still triggers upward probe from cur=3 */
        StrataDFlash2VcapCtxBank bk_up{};
        strata_dflash2_vcap_bank_init(&bk_up, &q8, STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK, true);
        for (int i = 0; i < 4; ++i) {
            strata_dflash2_vcap_bank_observe_verify(&bk_up, 256U, 4U, 14.0);
            strata_dflash2_vcap_bank_observe_verify(&bk_up, 256U, 7U, 28.0);
        }
        bk_up.clock_ms += 5000.0;
        const uint32_t up = strata_dflash2_vcap_maybe_probe(&bk_up, 256U, &sl, hi_c, true, false, 6U, 3U, true);
        CHECK(up > 3U, "Q8 maybe_probe must still probe upward on stale high M (got %u)", up);
        std::printf("  [7h] Bayesian verify scale (M1=%.2f=0.9x, slope67=%.2f) + upward-only probe (K6->%u, K3->%u) : PASS\n",
                    p0->verify_ms[1], slope67, stay6, up);
    }
}

} /* namespace */

int main(int argc, char** argv) {
    std::string hf_dir   = default_hf_dir();
    std::string out_path = default_out_sidecar_path();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--hf-dir") == 0 && i + 1 < argc) {
            hf_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    run_test_1_convert_and_mmap(hf_dir, out_path);
    run_test_2_cpu_oracle_and_sidecar_parity(hf_dir, out_path);
    run_test_3_exact_block_verification();
    run_test_4_vcap_m5_max();
    run_test_5_qwen4_causal_dflash2();
    run_test_6_shared_cost_vcap_bank();
    run_test_7_vcap_quant_profiles();

    std::printf("\n============================================================\n");
    std::printf("test_dflash2 SUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    std::printf("============================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
