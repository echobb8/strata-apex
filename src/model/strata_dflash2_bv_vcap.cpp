/*
 * STRATA-APEX — Exact Block Verification (Sun et al., ICLR 2025, Algorithm 2)
 * & Apple M5 Max Calibrated VCAP Verify-Width Planner for DFlash2
 *
 * File: src/model/strata_dflash2_bv_vcap.cpp
 *
 * Implements:
 *   1. Exact Block Verification (`0.00000 KL`) for BOTH:
 *        - Sparse `top_k 1..64` target laws (with optional `top_p` / `min_p`), AND
 *        - 17-outcome compressed full-vocabulary `top_k = 0` target laws (16 drafter
 *          candidates + 1 masked Gumbel-max outside outcome carrying exact off-candidate mass `z`).
 *   2. Deterministic greedy verification (`T = 0`, 100% bit-exact to `K = 0`) and
 *      standard Leviathan token-by-token verification for comparison & ablation.
 *   3. Apple M5 Max calibrated VCAP verify-width planner (`verify_ms[1..64]` anchored to
 *      live M5 Max MoE curve `M=1: 8.5 ms, M=4: 16.4 ms, M=8: 23.6 ms` + `hold_ms[1..16]`),
 *      with 16-bin greedy/sampled Landing calibration table, runtime EMA latency hooks,
 *      and provably globally optimal concave multi-stream draft allocation.
 *
 * CRITICAL BV EXACTNESS INVARIANT:
 *   Under Exact Block Verification, VCAP verify widths depend STRICTLY on context / pre-correction
 *   unary chances (never on drawn drafts or `q(X_k)`), and draft noise uses an independent
 *   domain-separated per-hold seed (`strata_dflash2_bv_draft_seed`), preserving `0.00000 KL`.
 */

#include "../../include/strata_dflash2.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kSaltDraft = 0x6276647261667431ULL; /* "bvdraft1" */
constexpr uint64_t kSaltCoin  = 0x6276636f696e7331ULL; /* "bvcoins1" */
constexpr uint64_t kSaltPick  = 0x62767069636b7331ULL; /* "bvpicks1" */
constexpr uint64_t kSaltFall  = 0x627666616c6c7331ULL; /* "bvfalls1" */

static inline float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

struct KeyedOracleState {
    uint64_t seed;
    uint64_t nonce;
};

static bool keyed_coin(void* ctx, uint32_t idx, double prob_h) {
    const auto* st = static_cast<const KeyedOracleState*>(ctx);
    return strata_dflash2_bv_uniform(st->seed ^ kSaltCoin, st->nonce, static_cast<uint64_t>(idx)) < prob_h;
}

static uint32_t keyed_pick(void* ctx, uint32_t slot, const double* weights, uint32_t count) {
    const auto* st = static_cast<const KeyedOracleState*>(ctx);
    double total = 0.0;
    for (uint32_t j = 0; j < count; ++j) {
        if (weights[j] > 0.0) total += weights[j];
    }
    const double u = strata_dflash2_bv_uniform(st->seed ^ kSaltPick, st->nonce, static_cast<uint64_t>(slot)) * total;
    double cum = 0.0;
    uint32_t last = 0U;
    for (uint32_t j = 0; j < count; ++j) {
        if (!(weights[j] > 0.0)) continue;
        cum += weights[j];
        last = j;
        if (cum > u) return j;
    }
    return last;
}

static double bv_residual_mass(const StrataDFlash2BvLaw& p, const StrataDFlash2BvLaw& q, double w) {
    double r = 0.0;
    for (uint32_t k = 0; k < p.count; ++k) {
        const double diff = w * p.probs[k] - strata_dflash2_bv_law_at(&q, p.ids[k]);
        if (diff > 0.0) r += diff;
    }
    return r;
}

static void bv_compute_weights(
    const StrataDFlash2BvLaw* p,
    const StrataDFlash2BvLaw* q,
    const uint32_t*           drafts,
    uint32_t                  g,
    double                    pr[STRATA_DFLASH2_BLOCK_SIZE],
    double                    h[STRATA_DFLASH2_BLOCK_SIZE]
) {
    pr[0] = 1.0;
    for (uint32_t i = 1; i <= g; ++i) {
        const double qx = strata_dflash2_bv_law_at(&q[i - 1], drafts[i - 1]);
        const double px = strata_dflash2_bv_law_at(&p[i - 1], drafts[i - 1]);
        pr[i] = (qx > 0.0) ? std::min(pr[i - 1] * px / qx, 1.0) : 0.0;
    }
    h[0] = 0.0;
    for (uint32_t i = 1; i <= g; ++i) {
        if (i == g) {
            h[i] = pr[g];
            continue;
        }
        const double r = bv_residual_mass(p[i], q[i], pr[i]);
        const double den = r + 1.0 - pr[i];
        h[i] = (den > 0.0) ? std::min(r / den, 1.0) : 0.0;
    }
}

static uint32_t landing_bin_for_chance(double raw_chance) {
    const double c = std::clamp(raw_chance, 1e-9, 1.0);
    const double lc = std::log(c); /* in [-20.7, 0.0] */
    /* Map [-4.0, 0.0] uniformly onto bins [0 .. 15] */
    const double lo = -4.0;
    if (lc <= lo) return 0U;
    const double frac = (lc - lo) / (-lo); /* in [0, 1] */
    uint32_t b = static_cast<uint32_t>(frac * static_cast<double>(STRATA_DFLASH2_VCAP_LANDING_BINS));
    if (b >= STRATA_DFLASH2_VCAP_LANDING_BINS) b = STRATA_DFLASH2_VCAP_LANDING_BINS - 1U;
    return b;
}

static void enforce_monotone_nondecreasing(double* arr, uint32_t lo_idx, uint32_t hi_idx, uint32_t anchor_idx) {
    /* Propagate non-decreasing monotonicity outward from updated anchor_idx. */
    for (uint32_t i = anchor_idx; i > lo_idx; --i) {
        if (arr[i - 1] > arr[i]) arr[i - 1] = arr[i];
    }
    for (uint32_t i = anchor_idx; i < hi_idx; ++i) {
        if (arr[i + 1] < arr[i]) arr[i + 1] = arr[i];
    }
}

} /* namespace */

extern "C" {

/* ============================================================================
 * 1. Domain-Separated SplitMix64 Keyed RNG
 * ============================================================================ */

uint64_t strata_dflash2_bv_mix64(uint64_t v) {
    uint64_t x = v;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double strata_dflash2_bv_uniform(uint64_t seed, uint64_t a, uint64_t b) {
    const uint64_t x = strata_dflash2_bv_mix64(
        strata_dflash2_bv_mix64(
            strata_dflash2_bv_mix64(seed + 0x9E3779B97F4A7C15ULL) ^ (a * 0xD1B54A32D192ED03ULL)
        ) ^ b
    );
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0); /* 2^-53 */
}

float strata_dflash2_bv_race_u32(uint64_t seed, uint32_t pos, uint32_t token_id) {
    uint64_t x = strata_dflash2_bv_mix64(seed + 0x9E3779B97F4A7C15ULL);
    x = strata_dflash2_bv_mix64(x ^ (static_cast<uint64_t>(pos) * 0xD1B54A32D192ED03ULL));
    x = strata_dflash2_bv_mix64(x ^ static_cast<uint64_t>(token_id));
    const float u = (static_cast<float>(static_cast<uint32_t>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    const float kMaxOpen = bits_to_f32(0x3F7FFFFFU); /* 1.0f - 2^-24 */
    return (u < kMaxOpen) ? u : kMaxOpen;
}

uint64_t strata_dflash2_bv_draft_seed(uint64_t req_seed, uint64_t hold_nonce) {
    return strata_dflash2_bv_mix64(
        strata_dflash2_bv_mix64(req_seed ^ kSaltDraft) ^ (hold_nonce * 0xD6E8FEB86659FD93ULL)
    );
}

uint64_t strata_dflash2_bv_fallback_seed(uint64_t req_seed, uint64_t verify_nonce, uint32_t row_idx) {
    return strata_dflash2_bv_mix64(
        strata_dflash2_bv_mix64(
            strata_dflash2_bv_mix64(req_seed ^ kSaltFall) ^ (verify_nonce * 0xD6E8FEB86659FD93ULL)
        ) ^ ((static_cast<uint64_t>(row_idx) + 1ULL) * 0x9E3779B97F4A7C15ULL)
    );
}

/* ============================================================================
 * 2. Exact Block Verification Law Builders, Decoders & Core Algorithm 2
 * ============================================================================ */

bool strata_dflash2_bv_sparse_eligible(const StrataDFlash2BvRule* rule) {
    if (!rule) return false;
    return (rule->temperature > 0.0f && std::isfinite(rule->temperature) &&
            rule->top_k >= 1U && rule->top_k <= STRATA_DFLASH2_BV_MAX_LAW_K);
}

bool strata_dflash2_bv_full_eligible(const StrataDFlash2BvRule* rule) {
    if (!rule) return false;
    const bool has_top_p = (rule->top_p > 0.0f && rule->top_p < 1.0f);
    const bool has_min_p = (rule->min_p > 0.0f && std::log(static_cast<double>(rule->min_p)) > -static_cast<double>(STRATA_DFLASH2_BV_FULL_NEVER_FLOOR));
    return (rule->temperature > 0.0f && std::isfinite(rule->temperature) &&
            rule->top_k == 0U && !has_top_p && !has_min_p);
}

double strata_dflash2_bv_law_at(const StrataDFlash2BvLaw* law, uint32_t token_id) {
    if (!law) return 0.0;
    for (uint32_t i = 0; i < law->count; ++i) {
        if (law->ids[i] == token_id) return law->probs[i];
    }
    return 0.0;
}

int strata_dflash2_bv_softmax_f32(
    const uint32_t*     ids,
    const float*        scaled_logits,
    uint32_t            n,
    StrataDFlash2BvLaw* out
) {
    if (!ids || !scaled_logits || !out || n == 0U || n > STRATA_DFLASH2_BV_MAX_LAW_K) return -1;
    double m = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(scaled_logits[i]);
        if (std::isfinite(v) && v > m) m = v;
    }
    if (!std::isfinite(m)) return -2;
    double z = 0.0;
    out->count = 0U;
    for (uint32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(scaled_logits[i]);
        if (!std::isfinite(v)) continue;
        /* Deduplicate if repeated */
        bool dup = false;
        for (uint32_t j = 0; j < out->count; ++j) {
            if (out->ids[j] == ids[i]) { dup = true; break; }
        }
        if (dup) continue;
        const double e = std::exp(v - m);
        out->ids[out->count]   = ids[i];
        out->probs[out->count] = e;
        z += e;
        ++out->count;
    }
    if (!(z > 0.0) || !std::isfinite(z) || out->count == 0U) return -3;
    const double inv_z = 1.0 / z;
    for (uint32_t i = 0; i < out->count; ++i) out->probs[i] *= inv_z;
    return 0;
}

int strata_dflash2_bv_normalize_f32(
    const uint32_t*     ids,
    const float*        probs_f32,
    uint32_t            n,
    StrataDFlash2BvLaw* out
) {
    if (!ids || !probs_f32 || !out || n == 0U || n > STRATA_DFLASH2_BV_MAX_LAW_K) return -1;
    double z = 0.0;
    out->count = 0U;
    for (uint32_t i = 0; i < n; ++i) {
        const double p = (probs_f32[i] > 0.0f && std::isfinite(probs_f32[i])) ? static_cast<double>(probs_f32[i]) : 0.0;
        bool merged = false;
        for (uint32_t j = 0; j < out->count; ++j) {
            if (out->ids[j] == ids[i]) {
                out->probs[j] += p;
                z += p;
                merged = true;
                break;
            }
        }
        if (!merged) {
            out->ids[out->count]   = ids[i];
            out->probs[out->count] = p;
            z += p;
            ++out->count;
        }
    }
    if (!(z > 0.0) || !std::isfinite(z)) return -2;
    const double inv_z = 1.0 / z;
    for (uint32_t i = 0; i < out->count; ++i) out->probs[i] *= inv_z;
    return 0;
}

int strata_dflash2_bv_decode_sparse_law(const uint32_t* words, StrataDFlash2BvLaw* out) {
    if (!words || !out) return -1;
    if ((words[0] & STRATA_DFLASH2_BV_FULL_FLAG) != 0U) return -2;
    const uint32_t kept = words[0];
    if (kept == 0U || kept > STRATA_DFLASH2_BV_MAX_LAW_K) return -3;
    float vals[STRATA_DFLASH2_BV_MAX_LAW_K];
    for (uint32_t i = 0; i < kept; ++i) {
        vals[i] = bits_to_f32(words[2U + STRATA_DFLASH2_BV_MAX_LAW_K + i]);
    }
    return strata_dflash2_bv_softmax_f32(words + 2U, vals, kept, out);
}

int strata_dflash2_bv_compress_full_law(
    const uint32_t*     cand_ids,
    const double*       cand_scaled_logits,
    uint32_t            num_cand,
    double              row_max,
    double              z_out,
    uint32_t            outside_token,
    StrataDFlash2BvLaw* out
) {
    if (!out || num_cand >= STRATA_DFLASH2_BV_MAX_LAW_K) return -1;
    if (!std::isfinite(row_max)) return -2;
    uint32_t n = 0U;
    double z = 0.0;
    for (uint32_t i = 0; i < num_cand; ++i) {
        const uint32_t id = cand_ids[i];
        const double v = cand_scaled_logits[i];
        if (id == STRATA_DFLASH2_BV_TOKEN_NONE || !std::isfinite(v)) continue;
        bool dup = false;
        for (uint32_t j = 0; j < n; ++j) {
            if (out->ids[j] == id) { dup = true; break; }
        }
        if (dup) continue;
        const double e = std::exp(v - row_max);
        out->ids[n]   = id;
        out->probs[n] = e;
        z += e;
        ++n;
    }
    if (outside_token != STRATA_DFLASH2_BV_TOKEN_NONE && z_out > 0.0 && std::isfinite(z_out)) {
        bool dup = false;
        for (uint32_t j = 0; j < n; ++j) {
            if (out->ids[j] == outside_token) { dup = true; break; }
        }
        if (!dup) {
            out->ids[n]   = outside_token;
            out->probs[n] = z_out;
            z += z_out;
            ++n;
        }
    }
    if (!(z > 0.0) || !std::isfinite(z) || n == 0U) return -3;
    const double inv_z = 1.0 / z;
    for (uint32_t i = 0; i < n; ++i) out->probs[i] *= inv_z;
    out->count = n;
    return 0;
}

int strata_dflash2_bv_decode_full_law(const uint32_t* words, StrataDFlash2BvLaw* out) {
    if (!words || !out) return -1;
    const uint32_t top = STRATA_DFLASH2_SELECTOR_TOP_K;
    if (words[0] != (STRATA_DFLASH2_BV_FULL_FLAG | top)) return -2;
    const double row_max = static_cast<double>(bits_to_f32(words[1]));
    if (!std::isfinite(row_max)) return -3;
    double vals[STRATA_DFLASH2_SELECTOR_TOP_K];
    for (uint32_t j = 0; j < top; ++j) {
        vals[j] = static_cast<double>(bits_to_f32(words[2U + top + j]));
    }
    const double z_out = static_cast<double>(bits_to_f32(words[2U + 2U * top]));
    const uint32_t outside_tok = words[3U + 2U * top];
    return strata_dflash2_bv_compress_full_law(words + 2U, vals, top, row_max, z_out, outside_tok, out);
}

int strata_dflash2_bv_build_sparse_law_from_logits(
    const float*               logits,
    uint32_t                   vocab_size,
    const StrataDFlash2BvRule* rule,
    StrataDFlash2BvLaw*        out
) {
    if (!logits || vocab_size == 0U || !rule || !out) return -1;
    if (!strata_dflash2_bv_sparse_eligible(rule)) return -2;
    const double inv_t = 1.0 / static_cast<double>(rule->temperature);
    const uint32_t K = std::min(rule->top_k, vocab_size);

    /* Maintain top-K (scaled_logit, id) sorted descending, lower id preferred on tie */
    struct Entry { double val; uint32_t id; };
    std::vector<Entry> topk;
    topk.reserve(K + 1U);
    auto better = [](const Entry& a, const Entry& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };

    for (uint32_t i = 0; i < vocab_size; ++i) {
        const double v = static_cast<double>(logits[i]) * inv_t;
        if (!std::isfinite(v)) continue;
        const Entry e{v, i};
        if (topk.size() < K) {
            topk.push_back(e);
            if (topk.size() == K) std::sort(topk.begin(), topk.end(), better);
        } else if (better(e, topk.back())) {
            topk.back() = e;
            size_t pos = K - 1U;
            while (pos > 0U && better(topk[pos], topk[pos - 1U])) {
                std::swap(topk[pos], topk[pos - 1U]);
                --pos;
            }
        }
    }
    if (topk.empty()) return -3;
    if (topk.size() < K) std::sort(topk.begin(), topk.end(), better);

    const double max_v = topk[0].val;
    uint32_t keep = static_cast<uint32_t>(topk.size());

    /* Apply optional min_p cutoff (always keeping >= 1) */
    if (rule->min_p > 0.0f && rule->min_p < 1.0f) {
        const double cut = max_v + std::log(static_cast<double>(rule->min_p));
        uint32_t nk = 1U;
        while (nk < keep && topk[nk].val >= cut) ++nk;
        keep = nk;
    }

    double exps[STRATA_DFLASH2_BV_MAX_LAW_K];
    double sum_e = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        exps[i] = std::exp(topk[i].val - max_v);
        sum_e += exps[i];
    }
    if (!(sum_e > 0.0)) return -4;

    /* Apply optional top_p nucleus filter (always keeping >= 1) */
    if (rule->top_p > 0.0f && rule->top_p < 1.0f) {
        const double thresh = static_cast<double>(rule->top_p) * sum_e;
        double cum = 0.0;
        uint32_t nk = 0U;
        for (uint32_t i = 0; i < keep; ++i) {
            cum += exps[i];
            nk = i + 1U;
            if (cum >= thresh) break;
        }
        keep = std::max(1U, nk);
        sum_e = 0.0;
        for (uint32_t i = 0; i < keep; ++i) sum_e += exps[i];
    }

    const double inv_sum = 1.0 / sum_e;
    out->count = keep;
    for (uint32_t i = 0; i < keep; ++i) {
        out->ids[i]   = topk[i].id;
        out->probs[i] = exps[i] * inv_sum;
    }
    return 0;
}

int strata_dflash2_bv_build_full_law_from_logits(
    const float*        logits,
    uint32_t            vocab_size,
    float               temperature,
    const uint32_t*     cand_ids,
    uint32_t            num_cand,
    uint64_t            fallback_seed,
    StrataDFlash2BvLaw* out
) {
    if (!logits || vocab_size == 0U || !(temperature > 0.0f) || !std::isfinite(temperature) || !out) return -1;
    if (num_cand > STRATA_DFLASH2_SELECTOR_TOP_K) return -2;

    const double inv_t = 1.0 / static_cast<double>(temperature);
    double row_max = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < vocab_size; ++i) {
        const double v = static_cast<double>(logits[i]) * inv_t;
        if (std::isfinite(v) && v > row_max) row_max = v;
    }
    if (!std::isfinite(row_max)) return -3;

    const double lo = row_max - static_cast<double>(STRATA_DFLASH2_BV_FULL_NEVER_FLOOR);
    double z_out = 0.0;
    double best_score = -std::numeric_limits<double>::infinity();
    double best_val   = -std::numeric_limits<double>::infinity();
    uint32_t best_id  = STRATA_DFLASH2_BV_TOKEN_NONE;

    for (uint32_t i = 0; i < vocab_size; ++i) {
        const double v = static_cast<double>(logits[i]) * inv_t;
        if (!std::isfinite(v) || !(v >= lo)) continue;
        bool in_cand = false;
        for (uint32_t c = 0; c < num_cand; ++c) {
            if (cand_ids && cand_ids[c] == i) { in_cand = true; break; }
        }
        if (in_cand) continue;
        z_out += std::exp(v - row_max);
        const float u = strata_dflash2_bv_race_u32(fallback_seed, 0U, i);
        const double score = v - std::log(-std::log(static_cast<double>(u)));
        if (score > best_score ||
            (score == best_score && (v > best_val || (v == best_val && i < best_id)))) {
            best_score = score;
            best_val   = v;
            best_id    = i;
        }
    }

    uint32_t cids[STRATA_DFLASH2_SELECTOR_TOP_K];
    double   cvals[STRATA_DFLASH2_SELECTOR_TOP_K];
    for (uint32_t c = 0; c < num_cand; ++c) {
        const uint32_t id = cand_ids ? cand_ids[c] : STRATA_DFLASH2_BV_TOKEN_NONE;
        cids[c] = id;
        if (id < vocab_size) {
            const double v = static_cast<double>(logits[id]) * inv_t;
            cvals[c] = (std::isfinite(v) && v >= lo) ? v : -std::numeric_limits<double>::infinity();
        } else {
            cvals[c] = -std::numeric_limits<double>::infinity();
        }
    }

    return strata_dflash2_bv_compress_full_law(
        cids, cvals, num_cand, row_max,
        (best_id < vocab_size) ? z_out : 0.0,
        (best_id < vocab_size) ? best_id : STRATA_DFLASH2_BV_TOKEN_NONE,
        out
    );
}

int strata_dflash2_bv_verify_with_oracle(
    const StrataDFlash2BvLaw*    target_laws,
    const StrataDFlash2BvLaw*    draft_laws,
    const uint32_t*              drafts,
    uint32_t                     num_drafts,
    const StrataDFlash2BvOracle* oracle,
    StrataDFlash2BvResult*       out
) {
    if (!target_laws || !oracle || !oracle->coin || !oracle->pick || !out) return -1;
    if (num_drafts > STRATA_DFLASH2_MAX_DRAFT_K) return -2;
    if (num_drafts > 0U && (!draft_laws || !drafts)) return -3;
    std::memset(out, 0, sizeof(*out));

    double pr[STRATA_DFLASH2_BLOCK_SIZE];
    double h[STRATA_DFLASH2_BLOCK_SIZE];
    bv_compute_weights(target_laws, draft_laws, drafts, num_drafts, pr, h);

    /* Find largest i in 1..g whose independent coin passes (scanning downward is identical law). */
    uint32_t tau = 0U;
    for (uint32_t i = num_drafts; i >= 1U; --i) {
        if (h[i] > 0.0 && oracle->coin(oracle->ctx, i, h[i])) {
            tau = i;
            break;
        }
    }

    for (uint32_t j = 0; j < tau; ++j) {
        out->picks[j] = drafts[j];
    }

    /* Bonus (tau == g) or residual (tau < g) draw from target_laws[tau] */
    const StrataDFlash2BvLaw& row = target_laws[tau];
    if (row.count == 0U || row.count > STRATA_DFLASH2_BV_MAX_LAW_K) return -4;
    double w[STRATA_DFLASH2_BV_MAX_LAW_K];
    double total = 0.0;
    for (uint32_t k = 0; k < row.count; ++k) {
        if (tau == num_drafts) {
            w[k] = row.probs[k];
        } else {
            const double diff = pr[tau] * row.probs[k] - strata_dflash2_bv_law_at(&draft_laws[tau], row.ids[k]);
            w[k] = (diff > 0.0) ? diff : 0.0;
        }
        total += w[k];
    }
    if (!(total > 0.0)) {
        /* Measure-zero numerical fallback: draw directly from target row law */
        for (uint32_t k = 0; k < row.count; ++k) w[k] = row.probs[k];
    }
    const uint32_t chosen = oracle->pick(oracle->ctx, tau, w, row.count);
    out->picks[tau] = row.ids[(chosen < row.count) ? chosen : 0U];

    /* Exact target-law continuation draws whenever Y accidentally equals the next draft */
    uint32_t j = tau;
    while (j < num_drafts && out->picks[j] == drafts[j]) {
        ++j;
        const StrataDFlash2BvLaw& next_row = target_laws[j];
        if (next_row.count == 0U || next_row.count > STRATA_DFLASH2_BV_MAX_LAW_K) return -5;
        const uint32_t cj = oracle->pick(oracle->ctx, j, next_row.probs, next_row.count);
        out->picks[j] = next_row.ids[(cj < next_row.count) ? cj : 0U];
    }

    /* Emit committed prefix: drafts[0..k-1] followed by picks[k] */
    uint32_t k = 0U;
    while (k < num_drafts && out->picks[k] == drafts[k]) {
        out->emitted[k] = drafts[k];
        ++k;
    }
    out->emitted[k]   = out->picks[k];
    out->tau          = tau;
    out->num_accepted = k;
    out->num_emitted  = k + 1U;
    return 0;
}

int strata_dflash2_bv_verify(
    const StrataDFlash2BvLaw* target_laws,
    const StrataDFlash2BvLaw* draft_laws,
    const uint32_t*           drafts,
    uint32_t                  num_drafts,
    uint64_t                  req_seed,
    uint64_t                  verify_nonce,
    StrataDFlash2BvResult*    out
) {
    KeyedOracleState st{req_seed, verify_nonce};
    StrataDFlash2BvOracle oracle{&st, &keyed_coin, &keyed_pick};
    return strata_dflash2_bv_verify_with_oracle(target_laws, draft_laws, drafts, num_drafts, &oracle, out);
}

int strata_dflash2_verify_greedy(
    const uint32_t*        drafts,
    uint32_t               num_drafts,
    const uint32_t*        target_argmax,
    StrataDFlash2BvResult* out
) {
    if (!target_argmax || !out || num_drafts > STRATA_DFLASH2_MAX_DRAFT_K) return -1;
    if (num_drafts > 0U && !drafts) return -2;
    std::memset(out, 0, sizeof(*out));
    for (uint32_t i = 0; i <= num_drafts; ++i) out->picks[i] = target_argmax[i];
    uint32_t k = 0U;
    while (k < num_drafts && target_argmax[k] == drafts[k]) {
        out->emitted[k] = drafts[k];
        ++k;
    }
    out->emitted[k]   = target_argmax[k];
    out->tau          = k;
    out->num_accepted = k;
    out->num_emitted  = k + 1U;
    return 0;
}

int strata_dflash2_verify_leviathan(
    const StrataDFlash2BvLaw* target_laws,
    const StrataDFlash2BvLaw* draft_laws,
    const uint32_t*           drafts,
    uint32_t                  num_drafts,
    uint64_t                  req_seed,
    uint64_t                  verify_nonce,
    StrataDFlash2BvResult*    out
) {
    if (!target_laws || !out || num_drafts > STRATA_DFLASH2_MAX_DRAFT_K) return -1;
    if (num_drafts > 0U && (!draft_laws || !drafts)) return -2;
    std::memset(out, 0, sizeof(*out));
    KeyedOracleState st{req_seed, verify_nonce};

    uint32_t k = 0U;
    while (k < num_drafts) {
        const double px = strata_dflash2_bv_law_at(&target_laws[k], drafts[k]);
        const double qx = strata_dflash2_bv_law_at(&draft_laws[k], drafts[k]);
        const double alpha = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
        if (keyed_coin(&st, k + 1U, alpha)) {
            out->picks[k]   = drafts[k];
            out->emitted[k] = drafts[k];
            ++k;
        } else {
            break;
        }
    }

    const StrataDFlash2BvLaw& row = target_laws[k];
    if (row.count == 0U || row.count > STRATA_DFLASH2_BV_MAX_LAW_K) return -3;
    double w[STRATA_DFLASH2_BV_MAX_LAW_K];
    double total = 0.0;
    for (uint32_t j = 0; j < row.count; ++j) {
        if (k == num_drafts) {
            w[j] = row.probs[j];
        } else {
            const double diff = row.probs[j] - strata_dflash2_bv_law_at(&draft_laws[k], row.ids[j]);
            w[j] = (diff > 0.0) ? diff : 0.0;
        }
        total += w[j];
    }
    if (!(total > 0.0)) {
        for (uint32_t j = 0; j < row.count; ++j) w[j] = row.probs[j];
    }
    const uint32_t chosen = keyed_pick(&st, k, w, row.count);
    out->picks[k]     = row.ids[(chosen < row.count) ? chosen : 0U];
    out->emitted[k]   = out->picks[k];
    out->tau          = k;
    out->num_accepted = k;
    out->num_emitted  = k + 1U;
    return 0;
}

void strata_dflash2_bv_expected(
    const StrataDFlash2BvLaw* target_laws,
    const StrataDFlash2BvLaw* draft_laws,
    const uint32_t*           drafts,
    uint32_t                  num_drafts,
    double*                   e_block_out,
    double*                   e_chain_out
) {
    double e_block = 0.0, e_chain = 0.0;
    if (target_laws && draft_laws && drafts && num_drafts <= STRATA_DFLASH2_MAX_DRAFT_K) {
        double pr[STRATA_DFLASH2_BLOCK_SIZE];
        double h[STRATA_DFLASH2_BLOCK_SIZE];
        bv_compute_weights(target_laws, draft_laws, drafts, num_drafts, pr, h);
        double run = 1.0;
        for (uint32_t i = 1; i <= num_drafts; ++i) {
            e_block += pr[i];
            const double qx = strata_dflash2_bv_law_at(&draft_laws[i - 1], drafts[i - 1]);
            const double px = strata_dflash2_bv_law_at(&target_laws[i - 1], drafts[i - 1]);
            run *= (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
            e_chain += run;
        }
    }
    if (e_block_out) *e_block_out = e_block;
    if (e_chain_out) *e_chain_out = e_chain;
}

void strata_dflash2_bv_row_match(
    const StrataDFlash2BvLaw* target_law,
    const StrataDFlash2BvLaw* draft_law,
    double*                   keyed_match_out,
    double*                   best_coupling_out
) {
    double keyed = 0.0, best = 0.0;
    if (target_law && draft_law) {
        for (uint32_t i = 0; i < target_law->count; ++i) {
            const uint32_t x = target_law->ids[i];
            const double px = target_law->probs[i];
            const double qx = strata_dflash2_bv_law_at(draft_law, x);
            best += std::min(px, qx);
            if (!(px > 0.0) || !(qx > 0.0)) continue;
            double den = 0.0;
            for (uint32_t j = 0; j < target_law->count; ++j) {
                const double py = target_law->probs[j];
                const double qy = strata_dflash2_bv_law_at(draft_law, target_law->ids[j]);
                den += std::max(py / px, qy / qx);
            }
            for (uint32_t j = 0; j < draft_law->count; ++j) {
                if (strata_dflash2_bv_law_at(target_law, draft_law->ids[j]) == 0.0) {
                    den += draft_law->probs[j] / qx;
                }
            }
            if (den > 0.0) keyed += 1.0 / den;
        }
    }
    if (keyed_match_out)   *keyed_match_out   = keyed;
    if (best_coupling_out) *best_coupling_out = best;
}

/* ============================================================================
 * 3. Apple M5 Max Calibrated VCAP Dynamic Verify-Width Planner
 * ============================================================================ */

/* Env-gated planner trace (`STRATA_VCAP_TRACE=1`): one branch on a cached static when off. */
static bool vcap_trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_VCAP_TRACE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

/* ----------------------------------------------------------------------------
 * Quant-profile verify anchors (single source of truth -- re-anchor HERE).
 *
 * Qwen4-35B-A3B Q8_0 (`qwen4-35b-a3b-q8`, 3.472 GB/tok active) on Apple M5 Max,
 * post-Stage-3 (Native Metal 4 + 2-CB Early Split + Concurrent Waves + 1-SG HC +
 * half4 Dense Q8 GEMV + Zero-Copy DeltaNet Rollback + H256 Top-64->Exact-16 DF2 Head),
 * solo causal-DFlash2 verify GPU time (cb0 start -> verify end, EXCLUDING the draft hold),
 * anchored to measured Code-greedy `--no-vcap --no-adaptive-k` fixed K=0..6 (`M=1..7`):
 *   M=1 7.85 (K=0 8.31 ms wall / 120.3 tok/s), M=2 9.85 (11.65 ms wall), M=3 11.20 (13.08 ms),
 *   M=4 12.60 (14.51 ms), M=5 13.75 (15.78 ms), M=6 15.15 (17.25 ms),
 *   M=7 16.25 (K=6 18.38 ms wall / 235.1 tok/s), M=8 17.45 ms.
 * M>=16 scales the Qwen4 batch curve proportionally to preserve swarm batch planning.
 * ---------------------------------------------------------------------------- */
static const StrataDFlash2VcapAnchor kVcapQ8Anchors[] = {
    {   1,   7.85 }, {   2,   9.85 }, {   3,  11.20 }, {   4,  12.60 },
    {   5,  13.75 }, {   6,  15.15 }, {   7,  16.25 }, {   8,  17.45 },
    {  16,  39.70 }, {  24,  56.50 }, {  32,  70.50 }, {  40,  80.60 },
    {  48,  90.00 }, {  64, 107.00 }, {  96, 143.30 }, { 128, 179.10 }
};

/* Q8_0 causal DFlash2 hold (5L fused Q8_0 drafter + H256 3.00-bpw top-64 -> exact Q8_0 top-16 LM head),
 * B=1 at block 8, and its measured Stage 3 block-length shape (DraftGPU: blk2 1.30, blk3 1.36, blk4 1.41,
 * blk5 1.55, blk6 1.61, blk7 1.63 ms). */
static const double kVcapQ8Df2HoldB1 = 1.65;
static const double kVcapQ8Df2BlkScale[STRATA_DFLASH2_BLOCK_SIZE + 1U] = {
    0.00, 0.770, 0.788, 0.824, 0.855, 0.939, 0.976, 0.988, 1.000
};
/* Drafting the full block costs ~0.08 ms more than block 5 on Q8_0: cheap headroom on Code (`vn >= 3`). */
static const double kVcapQ8BlkHeadroomFrac = 0.04;
/* Dinkelbach long-run-rate EMA (~10-round memory) + shrinkage (winner's curse guard) + fixed step overhead (ms). */
static const double kVcapQ8LrAlpha         = 0.10;
static const double kVcapQ8LrShrink        = 0.93;
static const double kVcapQ8StepOverheadMs  = 0.50;

static void vcap_fill_from_anchors(double* verify_ms, const StrataDFlash2VcapAnchor* anc, size_t n_anc, double scale) {
    verify_ms[0] = 0.0;
    for (uint32_t m = 1; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) {
        size_t hi = 0;
        while (hi + 1 < n_anc && anc[hi].m < m) ++hi;
        if (anc[hi].m == m || hi == 0 || anc[hi].m < m) {
            verify_ms[m] = anc[hi].ms * scale;
        } else {
            const auto& a0 = anc[hi - 1];
            const auto& a1 = anc[hi];
            const double t = static_cast<double>(m - a0.m) / static_cast<double>(a1.m - a0.m);
            verify_ms[m] = (a0.ms + t * (a1.ms - a0.ms)) * scale;
        }
    }
}

void strata_dflash2_vcap_init_m5_max(StrataDFlash2VcapPlanner* planner) {
    if (!planner) return;
    std::memset(planner, 0, sizeof(*planner));

    /* Apple M5 Max `-fast` (Cfg B++, 128E top-8 MoE) post-Phase-1 measured & fitted verify
     * curve `verify_ms[M]` for M = 1..128 total rows (zero M%8!=0 remainder cliffs, Split-K NAX
     * Dense + Single-Pass NAX Unembed + Per-Expert Hybrid MoE):
     *   Baseline solo anchors preserved: M=1: 8.50 ms, M=4: 16.40 ms, M=8: 23.60 ms (2.776x).
     *   Post-Phase-1 Hybrid NAX anchors: M=16: 31.80 ms, M=32: 42.50 ms, M=64: 59.50 ms, M=128: 91.00 ms. */
    static const struct { uint32_t m; double ms; } kAnchors[] = {
        {   1,  8.50 }, {   2, 11.60 }, {   3, 14.10 }, {   4, 16.40 },
        {   5, 18.25 }, {   6, 19.95 }, {   7, 21.80 }, {   8, 23.60 },
        {  10, 26.20 }, {  12, 28.40 }, {  16, 31.80 }, {  20, 34.80 },
        {  24, 37.50 }, {  28, 40.10 }, {  32, 42.50 }, {  40, 47.20 },
        {  48, 51.50 }, {  56, 55.60 }, {  64, 59.50 }, {  80, 68.50 },
        {  96, 77.00 }, { 112, 84.50 }, { 128, 91.00 }
    };
    planner->verify_ms[0] = 0.0;
    const size_t n_anc = sizeof(kAnchors) / sizeof(kAnchors[0]);
    for (uint32_t m = 1; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) {
        size_t hi = 0;
        while (hi + 1 < n_anc && kAnchors[hi].m < m) ++hi;
        if (kAnchors[hi].m == m || hi == 0) {
            planner->verify_ms[m] = kAnchors[hi].ms;
        } else {
            const auto& a0 = kAnchors[hi - 1];
            const auto& a1 = kAnchors[hi];
            const double t = static_cast<double>(m - a0.m) / static_cast<double>(a1.m - a0.m);
            planner->verify_ms[m] = a0.ms + t * (a1.ms - a0.ms);
        }
    }

    /* Apple M5 Max single-CB DFlash2 Hold cost (`Q8_0` 5L 365.7 MiB + 32K SLC head + SWA-2048, B=1..16):
     *   Post-Phase-1 single-CB Hold curve (B=1: 1.50 ms, B=8: 3.00 ms, B=12: 3.80 ms, B=16: 4.55 ms).
     *   Automatically refined online by `strata_dflash2_vcap_observe_hold_ms` on live hardware. */
    static const double kHoldBase[STRATA_DFLASH2_VCAP_MAX_STREAMS + 1U] = {
        0.00, 1.50, 1.70, 2.05, 2.35, 2.60, 2.80, 2.92, 3.00,
        3.30, 3.60, 3.70, 3.80, 4.15, 4.45, 4.50, 4.55
    };
    for (uint32_t b = 0; b <= STRATA_DFLASH2_VCAP_MAX_STREAMS; ++b) {
        planner->hold_ms[b] = kHoldBase[b];
    }

    planner->ema_alpha       = 0.15;
    planner->max_total_rows  = STRATA_DFLASH2_VCAP_MAX_ROWS;
    planner->fresh_holds     = true;
    planner->use_calibration = true;

    /* Initialize 16-bin Landing calibration table with smooth weakly-informative priors
     * (`prior_weight = 4.0`). Under greedy (0) and sampled (1), raw T=1 top-16 softmax slightly
     * underestimates empirical landing probability; pow(c, 0.75) / pow(c, 0.85) provides a clean
     * cold-start before online observations take over within ~20-50 rounds. */
    planner->landing.max_weight = 200.0;
    const double prior_w = 4.0;
    for (uint32_t bin = 0; bin < STRATA_DFLASH2_VCAP_LANDING_BINS; ++bin) {
        const double mid_lc = -4.0 + (static_cast<double>(bin) + 0.5) * (4.0 / static_cast<double>(STRATA_DFLASH2_VCAP_LANDING_BINS));
        const double c_mid  = std::exp(mid_lc);
        const double p_greedy  = std::clamp(std::pow(c_mid, 0.75), 0.03, 0.99);
        const double p_sampled = std::clamp(std::pow(c_mid, 0.85), 0.03, 0.98);
        planner->landing.hits[0][bin]  = prior_w * p_greedy;
        planner->landing.total[0][bin] = prior_w;
        planner->landing.hits[1][bin]  = prior_w * p_sampled;
        planner->landing.total[1][bin] = prior_w;
    }
}

uint32_t strata_dflash2_vcap_profile_anchors(uint32_t profile, const StrataDFlash2VcapAnchor** anchors_out) {
    if (anchors_out) *anchors_out = nullptr;
    if (profile == STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8) {
        if (anchors_out) *anchors_out = kVcapQ8Anchors;
        return static_cast<uint32_t>(sizeof(kVcapQ8Anchors) / sizeof(kVcapQ8Anchors[0]));
    }
    return 0U;
}

int strata_dflash2_vcap_apply_profile(
    StrataDFlash2VcapPlanner* planner,
    uint32_t                  profile,
    bool                      is_dflash2_drafter,
    uint64_t                  active_bytes_per_tok
) {
    if (!planner) return -1;
    if (profile == STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4) return 0; /* legacy: untouched */
    if (profile != STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8) return -1;

    const double scale = (active_bytes_per_tok > 0ULL)
        ? std::clamp(static_cast<double>(active_bytes_per_tok) / STRATA_DFLASH2_VCAP_Q8_REF_BYTES_PER_TOK, 0.75, 1.25)
        : 1.0;
    vcap_fill_from_anchors(planner->verify_ms, kVcapQ8Anchors,
                           sizeof(kVcapQ8Anchors) / sizeof(kVcapQ8Anchors[0]), scale);
    if (is_dflash2_drafter) {
        planner->hold_ms[1] = kVcapQ8Df2HoldB1;
        enforce_monotone_nondecreasing(planner->hold_ms, 1U, STRATA_DFLASH2_VCAP_MAX_STREAMS, 1U);
        for (uint32_t blk = 0U; blk <= STRATA_DFLASH2_BLOCK_SIZE; ++blk) {
            planner->hold_blk_scale[blk] = kVcapQ8Df2BlkScale[blk];
        }
        planner->blk_headroom_frac = kVcapQ8BlkHeadroomFrac;
    }
    planner->lr_alpha         = kVcapQ8LrAlpha;
    planner->step_overhead_ms = kVcapQ8StepOverheadMs;
    /* A/B ablation switches for the Q8-profile controller fixes (default ON). */
    if (const char* e = std::getenv("STRATA_VCAP_LR"); e != nullptr && std::atoi(e) == 0) planner->lr_alpha = 0.0;
    if (const char* e = std::getenv("STRATA_VCAP_HEADROOM"); e != nullptr && std::atoi(e) == 0) planner->blk_headroom_frac = 0.0;
    planner->profile = profile;
    return 0;
}

void strata_dflash2_vcap_init_m5_max_profile(StrataDFlash2VcapPlanner* planner, uint32_t profile, bool is_dflash2_drafter) {
    if (!planner) return;
    strata_dflash2_vcap_init_m5_max(planner);
    (void)strata_dflash2_vcap_apply_profile(planner, profile, is_dflash2_drafter, 0ULL);
}

void strata_dflash2_vcap_init_m5_max_q8(StrataDFlash2VcapPlanner* planner) {
    strata_dflash2_vcap_init_m5_max_profile(planner, STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8, true);
}

uint32_t strata_dflash2_vcap_resolve_profile(bool moe_is_q8, const char* env_q8_curve) {
    if (!moe_is_q8) return STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4;
    if (env_q8_curve != nullptr && env_q8_curve[0] != '\0') {
        std::string v(env_q8_curve);
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (v == "0" || v == "off" || v == "false" || v == "no" || v == "legacy" || v == "fast") {
            return STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4;
        }
    }
    return STRATA_DFLASH2_VCAP_PROFILE_QWEN4_Q8;
}

uint32_t strata_dflash2_vcap_apply_anchor_override(StrataDFlash2VcapPlanner* planner, const char* spec) {
    if (!planner || !spec || spec[0] == '\0') return 0U;
    StrataDFlash2VcapAnchor anc[STRATA_DFLASH2_VCAP_MAX_ROWS];
    uint32_t n = 0U;
    uint32_t next_m = 1U;
    const char* p = spec;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',' || *p == ';') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const double v0 = std::strtod(p, &end);
        if (end == p) return 0U;
        p = end;
        uint32_t m = next_m;
        double   ms = v0;
        if (*p == ':') {
            ++p;
            const double v1 = std::strtod(p, &end);
            if (end == p) return 0U;
            p = end;
            if (!(v0 >= 1.0) || v0 > static_cast<double>(STRATA_DFLASH2_VCAP_MAX_ROWS) || v0 != std::floor(v0)) return 0U;
            m  = static_cast<uint32_t>(v0);
            ms = v1;
        }
        if (m == 0U || m > STRATA_DFLASH2_VCAP_MAX_ROWS || !std::isfinite(ms) || ms <= 0.0 || ms > 1000.0) return 0U;
        if (n > 0U && m <= anc[n - 1U].m) return 0U; /* strictly increasing rows */
        if (n >= STRATA_DFLASH2_VCAP_MAX_ROWS) return 0U;
        anc[n++] = StrataDFlash2VcapAnchor{m, ms};
        next_m = m + 1U;
        if (*p != '\0' && *p != ',' && *p != ';' && *p != ' ') return 0U;
    }
    if (n == 0U) return 0U;
    const uint32_t m_lo = anc[0].m;
    const uint32_t m_hi = anc[n - 1U].m;
    const double   tail_ratio = (planner->verify_ms[m_hi] > 0.0) ? (anc[n - 1U].ms / planner->verify_ms[m_hi]) : 1.0;
    double fill[STRATA_DFLASH2_VCAP_MAX_ROWS + 1U];
    vcap_fill_from_anchors(fill, anc, n, 1.0);
    for (uint32_t m = m_lo; m <= m_hi; ++m) planner->verify_ms[m] = fill[m];
    for (uint32_t m = m_hi + 1U; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) planner->verify_ms[m] *= tail_ratio;
    for (uint32_t m = m_lo; m-- > 1U; ) {
        if (planner->verify_ms[m] > planner->verify_ms[m + 1U]) planner->verify_ms[m] = planner->verify_ms[m + 1U];
    }
    for (uint32_t m = 2U; m <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++m) {
        if (planner->verify_ms[m] < planner->verify_ms[m - 1U]) planner->verify_ms[m] = planner->verify_ms[m - 1U];
    }
    return n;
}

double strata_dflash2_vcap_landing_chance(
    const StrataDFlash2LandingTable* tbl,
    bool                             sampled,
    double                           raw_chance
) {
    if (!tbl) return std::clamp(raw_chance, 0.0, 1.0);
    const uint32_t mode = sampled ? 1U : 0U;
    const uint32_t bin  = landing_bin_for_chance(raw_chance);
    const double tot = tbl->total[mode][bin];
    if (!(tot > 0.0)) return std::clamp(raw_chance, 0.0, 1.0);
    return std::clamp(tbl->hits[mode][bin] / tot, 0.0, 1.0);
}

void strata_dflash2_vcap_landing_observe(
    StrataDFlash2LandingTable* tbl,
    bool                       sampled,
    double                     raw_chance,
    bool                       accepted
) {
    if (!tbl) return;
    const uint32_t mode = sampled ? 1U : 0U;
    const uint32_t bin  = landing_bin_for_chance(raw_chance);
    const double cap = (tbl->max_weight > 1.0) ? tbl->max_weight : 200.0;
    double& h = tbl->hits[mode][bin];
    double& t = tbl->total[mode][bin];
    if (t >= cap) {
        const double decay = (cap - 1.0) / t;
        h *= decay;
        t *= decay;
    }
    if (accepted) h += 1.0;
    t += 1.0;
}

void strata_dflash2_vcap_observe_round(
    StrataDFlash2VcapPlanner* planner,
    bool                      sampled,
    const float*              raw_chances,
    uint32_t                  num_verified,
    uint32_t                  num_accepted
) {
    if (!planner || !raw_chances || num_verified == 0U) return;
    const uint32_t v = std::min(num_verified, STRATA_DFLASH2_MAX_DRAFT_K);
    const uint32_t a = std::min(num_accepted, v);
    for (uint32_t i = 0; i < a; ++i) {
        strata_dflash2_vcap_landing_observe(&planner->landing, sampled, static_cast<double>(raw_chances[i]), true);
    }
    if (a < v) {
        strata_dflash2_vcap_landing_observe(&planner->landing, sampled, static_cast<double>(raw_chances[a]), false);
    }
}

void strata_dflash2_vcap_observe_verify_ms(
    StrataDFlash2VcapPlanner* planner,
    uint32_t                  total_rows,
    double                    observed_ms
) {
    if (!planner || total_rows == 0U || total_rows > STRATA_DFLASH2_VCAP_MAX_ROWS) return;
    if (!(observed_ms > 0.0) || !std::isfinite(observed_ms)) return;
    const double a = std::clamp(planner->ema_alpha, 0.01, 0.5);
    planner->verify_ms[total_rows] = (1.0 - a) * planner->verify_ms[total_rows] + a * observed_ms;
    enforce_monotone_nondecreasing(planner->verify_ms, 1U, STRATA_DFLASH2_VCAP_MAX_ROWS, total_rows);
}

void strata_dflash2_vcap_observe_hold_ms(
    StrataDFlash2VcapPlanner* planner,
    uint32_t                  num_streams,
    double                    observed_ms
) {
    if (!planner || num_streams == 0U || num_streams > STRATA_DFLASH2_VCAP_MAX_STREAMS) return;
    if (!(observed_ms > 0.0) || !std::isfinite(observed_ms)) return;
    const double a = std::clamp(planner->ema_alpha, 0.01, 0.5);
    planner->hold_ms[num_streams] = (1.0 - a) * planner->hold_ms[num_streams] + a * observed_ms;
    enforce_monotone_nondecreasing(planner->hold_ms, 1U, STRATA_DFLASH2_VCAP_MAX_STREAMS, num_streams);
}

int strata_dflash2_vcap_plan_round(
    const StrataDFlash2VcapPlanner*     planner,
    const StrataDFlash2VcapStreamInput* streams,
    uint32_t                            num_streams,
    bool                                hold_already_paid,
    StrataDFlash2VcapPlanResult*        out
) {
    if (!planner || !streams || !out || num_streams == 0U || num_streams > STRATA_DFLASH2_VCAP_MAX_STREAMS) {
        return -1;
    }
    std::memset(out, 0, sizeof(*out));

    const uint32_t B = num_streams;
    const uint32_t row_cap = std::min(planner->max_total_rows, static_cast<uint32_t>(STRATA_DFLASH2_VCAP_MAX_ROWS));
    if (B > row_cap) return -2;

    struct CandSlot {
        double   gain;   /* Cumulative expected landing probability prod_{j<=slot} m_j */
        uint32_t stream; /* 0..B-1 */
        uint32_t slot;   /* 0..6 */
    };
    CandSlot cands[STRATA_DFLASH2_VCAP_MAX_STREAMS * STRATA_DFLASH2_MAX_DRAFT_K];
    uint32_t n_cands = 0U;
    uint32_t n_drafting = 0U;

    for (uint32_t s = 0; s < B; ++s) {
        const auto& st = streams[s];
        if (!st.eligible_to_draft || st.max_draft_k == 0U) continue;
        const uint32_t kmax = std::min(st.max_draft_k, static_cast<uint32_t>(STRATA_DFLASH2_MAX_DRAFT_K));
        ++n_drafting;
        double cum = 1.0;
        for (uint32_t i = 0; i < kmax; ++i) {
            const double raw = std::clamp(static_cast<double>(st.raw_chances[i]), 0.0, 1.0);
            const double marg = (st.chances_precalibrated || !planner->use_calibration)
                                    ? raw
                                    : strata_dflash2_vcap_landing_chance(&planner->landing, st.sampled, raw);
            cum *= std::clamp(marg, 0.0, 1.0);
            cands[n_cands++] = CandSlot{cum, s, i};
        }
    }

    /* Sort descending by marginal gain. Because cum[s][0] >= cum[s][1] >= ...,
     * breaking ties by smaller slot guarantees prefix validity for every stream! */
    std::sort(cands, cands + n_cands, [](const CandSlot& a, const CandSlot& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.slot != b.slot) return a.slot < b.slot;
        return a.stream < b.stream;
    });

    const uint32_t max_d = std::min(n_cands, row_cap - B);
    const double base_verify = planner->verify_ms[B];
    const double hold_cost   = (n_drafting > 0U) ? planner->hold_ms[n_drafting] : 0.0;
    const double base_k0_tps = (base_verify > 0.0) ? (1000.0 * static_cast<double>(B) / base_verify) : 0.0;

    uint32_t best_d   = 0U;
    double   best_exp = static_cast<double>(B);
    double   best_ms  = base_verify + (hold_already_paid ? hold_cost : 0.0);
    double   best_tps = (best_ms > 0.0) ? (1000.0 * best_exp / best_ms) : 0.0;

    double run_exp = static_cast<double>(B);
    for (uint32_t d = 1; d <= max_d; ++d) {
        run_exp += cands[d - 1U].gain;
        const double ms  = planner->verify_ms[B + d] + hold_cost;
        const double tps = (ms > 0.0) ? (1000.0 * run_exp / ms) : 0.0;
        if (tps > best_tps + 1e-9) {
            best_d   = d;
            best_exp = run_exp;
            best_ms  = ms;
            best_tps = tps;
        }
    }

    for (uint32_t j = 0; j < best_d; ++j) {
        ++out->verify_drafts[cands[j].stream];
    }

    out->total_drafts         = best_d;
    out->total_rows           = B + best_d;
    out->expected_tokens      = best_exp;
    out->estimated_ms         = best_ms;
    out->predicted_tps        = best_tps;
    out->baseline_k0_tps      = base_k0_tps;
    out->predicted_gain_vs_k0 = (base_k0_tps > 0.0) ? (best_tps / base_k0_tps) : 1.0;
    return 0;
}

/* ============================================================================
 * 4. Shared-Cost Context-Bucketed VCAP Depth Controller (`omlx#6059` + Pure Metal GPU)
 * ============================================================================ */

uint32_t strata_dflash2_vcap_ctx_bucket(uint32_t seq_pos) {
    /* 4 logarithmic context ranges matching omlx#6059 DepthStats:
     *   0: < 4K, 1: 4K..16K, 2: 16K..64K, 3: >= 64K */
    if (seq_pos < 4096U)  return 0U;
    if (seq_pos < 16384U) return 1U;
    if (seq_pos < 65536U) return 2U;
    return 3U;
}

void strata_dflash2_vcap_bank_init(
    StrataDFlash2VcapCtxBank*       bank,
    const StrataDFlash2VcapPlanner* base_planner,
    uint32_t                        draft_cost_mode,
    bool                            is_dflash2_drafter
) {
    if (!bank) return;
    std::memset(bank, 0, sizeof(*bank));
    StrataDFlash2VcapPlanner def{};
    if (base_planner) {
        def = *base_planner;
    } else {
        strata_dflash2_vcap_init_m5_max(&def);
    }
    bank->tables[0]       = def;
    bank->initialized[0]  = 1U;
    bank->draft_cost_mode = draft_cost_mode;
    bank->clock_ms        = 0.0;
    for (uint32_t r = 0U; r <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++r) {
        bank->base_verify_ms[r] = def.verify_ms[r];
    }

    /* Initialize per-step sequential MTP draft curve and causal-block hold curve smoothly from base `hold_ms[B]`. */
    for (uint32_t b = 1U; b <= STRATA_DFLASH2_VCAP_MAX_STREAMS; ++b) {
        const double h_base = (def.hold_ms[b] > 0.05) ? def.hold_ms[b] : 0.72;
        /* For sequential MTP, `hold_ms[b]` anchored a ~3-step draft -> per-step cost is ~h_base / 3.0. */
        bank->draft_step_ms[b] = std::max(0.08, h_base / 3.0);
        /* For causal DFlash2 (block 2..8): 1-pass NAX for block<=4 (~0.70..0.74*h8), 2-pass NAX for block>=5 (~0.94..1.00*h8). */
        const double h8 = is_dflash2_drafter ? h_base : std::max(0.95, h_base);
        static const double kBlkScale[STRATA_DFLASH2_BLOCK_SIZE + 1U] = {
            0.00, 0.68, 0.70, 0.72, 0.74, 0.94, 0.96, 0.98, 1.00
        };
        /* Quant profiles may supply their own measured block shape (all-zero => legacy NAX shape). */
        const bool prof_blk = is_dflash2_drafter && def.hold_blk_scale[STRATA_DFLASH2_BLOCK_SIZE] > 0.0;
        for (uint32_t blk = 1U; blk <= STRATA_DFLASH2_BLOCK_SIZE; ++blk) {
            const double sc = prof_blk ? def.hold_blk_scale[blk] : kBlkScale[blk];
            bank->hold_blk_ms[b][blk] = std::max(0.20, h8 * sc);
        }
    }

    /* Seed shared rolling acceptance priors per `(after_full in {0,1}, pos in 0..6)`. */
    static const double kDf2RejectPrior[STRATA_DFLASH2_MAX_DRAFT_K] = {0.72, 0.70, 0.68, 0.65, 0.60, 0.55, 0.50};
    static const double kDf2FullPrior[STRATA_DFLASH2_MAX_DRAFT_K]   = {0.91, 0.86, 0.82, 0.78, 0.74, 0.70, 0.66};
    static const double kMtpRejectPrior[STRATA_DFLASH2_MAX_DRAFT_K] = {0.76, 0.56, 0.36, 0.22, 0.14, 0.10, 0.08};
    static const double kMtpFullPrior[STRATA_DFLASH2_MAX_DRAFT_K]   = {0.88, 0.72, 0.54, 0.38, 0.26, 0.18, 0.12};

    bank->accept.prior_weight = 4.0;
    for (uint32_t j = 0U; j < STRATA_DFLASH2_MAX_DRAFT_K; ++j) {
        bank->accept.prior[0][j] = is_dflash2_drafter ? kDf2RejectPrior[j] : kMtpRejectPrior[j];
        bank->accept.prior[1][j] = is_dflash2_drafter ? kDf2FullPrior[j]   : kMtpFullPrior[j];
    }
}

StrataDFlash2VcapPlanner* strata_dflash2_vcap_bank_table(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  seq_pos,
    uint32_t*                 bucket_out
) {
    if (!bank) return nullptr;
    const uint32_t idx = strata_dflash2_vcap_ctx_bucket(seq_pos);
    if (bucket_out) *bucket_out = idx;
    if (!bank->initialized[idx]) {
        /* Seed lazily from the nearest already-initialized context range (never wipes learned buckets!). */
        uint32_t near = 0U;
        uint32_t best_dist = 99U;
        for (uint32_t k = 0U; k < STRATA_DFLASH2_VCAP_CTX_BUCKETS; ++k) {
            if (!bank->initialized[k]) continue;
            const uint32_t d = (k > idx) ? (k - idx) : (idx - k);
            if (d < best_dist) { best_dist = d; near = k; }
        }
        bank->tables[idx]      = bank->tables[near];
        bank->rollback_ms[idx] = bank->rollback_ms[near];
        std::memset(bank->seen[idx], 0, sizeof(bank->seen[idx]));
        std::memset(bank->samples[idx], 0, sizeof(bank->samples[idx]));
        for (uint32_t r = 0U; r <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++r) {
            bank->measured_at_ms[idx][r] = 0.0;
            bank->obs_verify_ema[idx][r] = 0.0;
        }
        bank->initialized[idx] = 1U;
    }
    return &bank->tables[idx];
}

void strata_dflash2_vcap_bank_observe_verify(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  seq_pos,
    uint32_t                  total_rows,
    double                    observed_ms
) {
    if (!bank || total_rows == 0U || total_rows > STRATA_DFLASH2_VCAP_MAX_ROWS) return;
    if (!std::isfinite(observed_ms) || observed_ms <= 0.1 || observed_ms > 500.0) return;

    uint32_t bkt = 0U;
    StrataDFlash2VcapPlanner* p = strata_dflash2_vcap_bank_table(bank, seq_pos, &bkt);
    if (!p) return;

    const double prev_m   = p->verify_ms[total_rows];
    const bool   was_seen = (bank->seen[bkt][total_rows] != 0U);
    const double max_ok   = was_seen
        ? std::max(prev_m * 2.5, prev_m + 15.0)
        : std::max(prev_m * 4.0, 120.0);
    if (observed_ms > max_ok) return;

    bank->clock_ms += observed_ms;
    const uint32_t prev_n = bank->samples[bkt][total_rows];

    if (p->profile != STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4) {
        /* Bayesian scaled-prior calibration for calibrated profiles (e.g. Qwen4 Q8_0):
         *   1) Track raw per-row empirical EMA (`obs_verify_ema`).
         *   2) Compute ONE non-compounding global bucket scale across all seen rows vs `base_verify_ms`
         *      (fixes the legacy bug where repeated per-update ratio multiplies compounded drift on unseen M=1/2/8!).
         *   3) Shrink each seen row toward `scale * base_verify_ms[r]` with prior weight `kPriorWeight=4`,
         *      so +-2 ms MoE expert-union variance never creates fake adjacent-row cliffs while still
         *      adapting immediately to global speedups or 32K/64K context shifts! */
        const double a_obs = (prev_n == 0U)
            ? 1.0
            : std::max(std::clamp(p->ema_alpha, 0.01, 0.5), 1.0 / static_cast<double>(prev_n + 1U));
        bank->obs_verify_ema[bkt][total_rows] = (prev_n == 0U)
            ? observed_ms
            : ((1.0 - a_obs) * bank->obs_verify_ema[bkt][total_rows] + a_obs * observed_ms);

        bank->seen[bkt][total_rows]           = 1U;
        bank->samples[bkt][total_rows]        = prev_n + 1U;
        bank->measured_at_ms[bkt][total_rows] = bank->clock_ms;

        double num = 0.0, den = 0.0;
        for (uint32_t r = 1U; r <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++r) {
            if (bank->seen[bkt][r] == 0U || !(bank->base_verify_ms[r] > 0.1)) continue;
            const double w = static_cast<double>(std::min<uint32_t>(bank->samples[bkt][r], 8U));
            num += w * bank->obs_verify_ema[bkt][r];
            den += w * bank->base_verify_ms[r];
        }
        const double scale = (den > 0.1) ? std::clamp(num / den, 0.45, 3.00) : 1.0;

        constexpr double kPriorWeight = 4.0;
        for (uint32_t r = 1U; r <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++r) {
            const double mu0 = bank->base_verify_ms[r] * scale;
            if (bank->seen[bkt][r] == 0U) {
                p->verify_ms[r] = mu0;
            } else {
                const double n_eff = static_cast<double>(std::min<uint32_t>(bank->samples[bkt][r], 24U));
                p->verify_ms[r] = (kPriorWeight * mu0 + n_eff * bank->obs_verify_ema[bkt][r]) /
                                  (kPriorWeight + n_eff);
            }
        }
        enforce_monotone_nondecreasing(p->verify_ms, 1U, STRATA_DFLASH2_VCAP_MAX_ROWS, total_rows);
        if (vcap_trace_on()) {
            std::fprintf(stderr, "[VCAP ver] M=%u obs=%.2f prev=%.2f new=%.2f sc=%.3f n=%u\n",
                         total_rows, observed_ms, prev_m, p->verify_ms[total_rows], scale, prev_n + 1U);
        }
        return;
    }

    const double saved_alpha = p->ema_alpha;
    /* Faster convergence on first 3 real samples in a bucket (`1/(n+1)`), then smooth EMA! */
    if (prev_n < 3U) {
        p->ema_alpha = std::max(saved_alpha, 1.0 / static_cast<double>(prev_n + 1U));
    }
    strata_dflash2_vcap_observe_verify_ms(p, total_rows, observed_ms);
    p->ema_alpha = saved_alpha;

    bank->seen[bkt][total_rows]           = 1U;
    bank->samples[bkt][total_rows]        = prev_n + 1U;
    bank->measured_at_ms[bkt][total_rows] = bank->clock_ms;
    if (vcap_trace_on()) {
        std::fprintf(stderr, "[VCAP ver] M=%u obs=%.2f prev=%.2f new=%.2f n=%u\n",
                     total_rows, observed_ms, prev_m, p->verify_ms[total_rows], prev_n + 1U);
    }

    if (prev_m > 0.5) {
        const double ratio = std::clamp(p->verify_ms[total_rows] / prev_m, 0.85, 1.15);
        if (std::fabs(ratio - 1.0) > 1e-4) {
            for (uint32_t r = 1U; r <= STRATA_DFLASH2_VCAP_MAX_ROWS; ++r) {
                if (bank->seen[bkt][r] == 0U) {
                    p->verify_ms[r] *= ratio;
                }
            }
            enforce_monotone_nondecreasing(p->verify_ms, 1U, STRATA_DFLASH2_VCAP_MAX_ROWS, total_rows);
        }
    }
}

void strata_dflash2_vcap_bank_observe_draft_seq(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  num_streams,
    uint32_t                  num_steps,
    double                    observed_ms
) {
    if (!bank || num_streams == 0U || num_streams > STRATA_DFLASH2_VCAP_MAX_STREAMS || num_steps == 0U) return;
    if (!std::isfinite(observed_ms) || observed_ms <= 0.05) return;
    const double per_step = observed_ms / static_cast<double>(num_steps);
    const double prev     = bank->draft_step_ms[num_streams];
    const double max_ok   = std::min(15.0, (prev > 0.05) ? std::max(prev * 4.0, prev + 4.0) : 10.0);
    if (per_step > max_ok) return;
    const double a = 0.18;
    bank->draft_step_ms[num_streams] = (prev > 0.0) ? ((1.0 - a) * prev + a * per_step) : per_step;
    enforce_monotone_nondecreasing(bank->draft_step_ms, 1U, STRATA_DFLASH2_VCAP_MAX_STREAMS, num_streams);
    /* Mirror representative 3-step hold_ms on initialized tables for telemetry compat */
    for (uint32_t bkt = 0U; bkt < STRATA_DFLASH2_VCAP_CTX_BUCKETS; ++bkt) {
        if (bank->initialized[bkt]) {
            bank->tables[bkt].hold_ms[num_streams] = bank->draft_step_ms[num_streams] * 3.0;
        }
    }
}

void strata_dflash2_vcap_bank_observe_hold_blk(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  num_streams,
    uint32_t                  block_len,
    double                    observed_ms
) {
    if (!bank || num_streams == 0U || num_streams > STRATA_DFLASH2_VCAP_MAX_STREAMS) return;
    if (block_len == 0U || block_len > STRATA_DFLASH2_BLOCK_SIZE) return;
    if (!std::isfinite(observed_ms) || observed_ms <= 0.05) return;
    const double prev   = bank->hold_blk_ms[num_streams][block_len];
    const double max_ok = std::min(40.0, (prev > 0.1) ? std::max(prev * 4.0, prev + 10.0) : 25.0);
    if (observed_ms > max_ok) return;
    const double a = 0.18;
    bank->hold_blk_ms[num_streams][block_len] = (prev > 0.0) ? ((1.0 - a) * prev + a * observed_ms) : observed_ms;
    enforce_monotone_nondecreasing(bank->hold_blk_ms[num_streams], 1U, STRATA_DFLASH2_BLOCK_SIZE, block_len);
    if (vcap_trace_on() && num_streams == 1U) {
        std::fprintf(stderr, "[VCAP hold] blk=%u obs=%.2f new=%.2f\n", block_len, observed_ms,
                     bank->hold_blk_ms[num_streams][block_len]);
    }
    for (uint32_t bkt = 0U; bkt < STRATA_DFLASH2_VCAP_CTX_BUCKETS; ++bkt) {
        if (bank->initialized[bkt]) {
            strata_dflash2_vcap_observe_hold_ms(&bank->tables[bkt], num_streams, observed_ms);
        }
    }
}

void strata_dflash2_vcap_bank_observe_rollback(
    StrataDFlash2VcapCtxBank* bank,
    uint32_t                  seq_pos,
    double                    observed_ms
) {
    if (!bank || !std::isfinite(observed_ms) || observed_ms < 0.0 || observed_ms > 50.0) return;
    uint32_t bkt = 0U;
    (void)strata_dflash2_vcap_bank_table(bank, seq_pos, &bkt);
    const double prev = bank->rollback_ms[bkt];
    bank->rollback_ms[bkt] = (prev > 0.0) ? (0.90 * prev + 0.10 * observed_ms) : observed_ms;
}

void strata_dflash2_slot_accept_reset(StrataDFlash2SlotAccept* slot) {
    if (!slot) return;
    std::memset(slot, 0, sizeof(*slot));
}

static inline void accept_ring_add(StrataDFlash2AcceptStats* stats, uint32_t reg, uint32_t pos, bool acc) {
    if (!stats || reg > 1U || pos >= STRATA_DFLASH2_MAX_DRAFT_K) return;
    const uint16_t h   = stats->head[reg][pos];
    const uint16_t cnt = stats->count[reg][pos];
    if (cnt >= STRATA_DFLASH2_ACCEPT_RING_LEN) {
        stats->accepted[reg][pos] -= stats->ring[reg][pos][h];
    } else {
        stats->count[reg][pos] = static_cast<uint16_t>(cnt + 1U);
    }
    const uint8_t v = acc ? 1U : 0U;
    stats->ring[reg][pos][h] = v;
    stats->accepted[reg][pos] = static_cast<uint16_t>(stats->accepted[reg][pos] + v);
    stats->head[reg][pos] = static_cast<uint16_t>((h + 1U) % STRATA_DFLASH2_ACCEPT_RING_LEN);
}

double strata_dflash2_accept_shared_rate(
    const StrataDFlash2AcceptStats* stats,
    bool                            after_full,
    uint32_t                        pos
) {
    if (!stats) return 0.5;
    const uint32_t reg = after_full ? 1U : 0U;
    const uint32_t p   = std::min<uint32_t>(pos, STRATA_DFLASH2_MAX_DRAFT_K - 1U);
    const double   pw  = (stats->prior_weight > 0.0) ? stats->prior_weight : 8.0;
    const double   num = static_cast<double>(stats->accepted[reg][p]) + pw * stats->prior[reg][p];
    const double   den = static_cast<double>(stats->count[reg][p]) + pw;
    return std::clamp(num / std::max(1e-6, den), 0.02, 0.98);
}

double strata_dflash2_accept_chance(
    const StrataDFlash2AcceptStats* stats,
    const StrataDFlash2SlotAccept*  slot,
    uint32_t                        pos
) {
    const bool af = slot ? slot->after_full : false;
    const double shared = strata_dflash2_accept_shared_rate(stats, af, pos);
    if (!slot) return shared;
    const uint32_t reg = af ? 1U : 0U;
    const uint32_t p   = std::min<uint32_t>(pos, STRATA_DFLASH2_MAX_DRAFT_K - 1U);
    constexpr double kReqPrior = 4.0;
    const double acc  = slot->req_acc[reg][p];
    const double seen = slot->req_seen[reg][p];
    return std::clamp((acc + kReqPrior * shared) / (seen + kReqPrior), 0.02, 0.98);
}

void strata_dflash2_accept_observe_round(
    StrataDFlash2AcceptStats* stats,
    StrataDFlash2SlotAccept*  slot,
    uint32_t                  num_verified,
    uint32_t                  num_accepted,
    bool                      has_extra_label,
    bool                      extra_matched,
    bool                      is_greedy
) {
    if (!slot) return;
    const uint32_t reg = slot->after_full ? 1U : 0U;
    constexpr double kReqMem = 0.97;
    auto record = [&](uint32_t pos, bool acc) {
        if (pos >= STRATA_DFLASH2_MAX_DRAFT_K) return;
        slot->req_acc[reg][pos]  = slot->req_acc[reg][pos] * kReqMem + (acc ? 1.0 : 0.0);
        slot->req_seen[reg][pos] = slot->req_seen[reg][pos] * kReqMem + 1.0;
        if (stats) accept_ring_add(stats, reg, pos, acc);
    };

    const uint32_t k = std::min<uint32_t>(num_verified, STRATA_DFLASH2_MAX_DRAFT_K);
    const uint32_t a = std::min<uint32_t>(num_accepted, k);
    const uint32_t lim = std::min<uint32_t>(k, a + 1U);
    for (uint32_t j = 0U; j < lim; ++j) {
        record(j, j < a);
    }

    bool next_full = false;
    if (k > 0U && a == k) {
        if (is_greedy && has_extra_label) {
            /* Free counterfactual label at position `k` (`tokens[k] == bonus_tok`, omlx#6059!). */
            if (k < STRATA_DFLASH2_MAX_DRAFT_K) record(k, extra_matched);
            next_full = extra_matched;
        } else {
            /* Context-only regime bit from completed previous round (0.00000 KL safe for sampled BV!). */
            next_full = true;
        }
    }
    slot->after_full = next_full;
    ++slot->cycles;
    if (vcap_trace_on()) {
        std::fprintf(stderr, "[VCAP obs] k=%u a=%u extra=%d/%d af_next=%d\n",
                     k, a, has_extra_label ? 1 : 0, extra_matched ? 1 : 0, next_full ? 1 : 0);
    }
}

int strata_dflash2_vcap_plan_round_ex(
    StrataDFlash2VcapCtxBank*           bank,
    uint32_t                            seq_pos,
    const StrataDFlash2VcapStreamInput* streams,
    uint32_t                            num_streams,
    bool                                hold_already_paid,
    uint32_t                            paid_block_len,
    StrataDFlash2VcapPlanResult*        out
) {
    if (!bank || !streams || !out || num_streams == 0U || num_streams > STRATA_DFLASH2_VCAP_MAX_STREAMS) {
        return -1;
    }
    uint32_t bkt = 0U;
    const StrataDFlash2VcapPlanner* planner = strata_dflash2_vcap_bank_table(bank, seq_pos, &bkt);
    if (!planner) return -1;
    std::memset(out, 0, sizeof(*out));

    const uint32_t B = num_streams;
    const uint32_t row_cap = std::min(planner->max_total_rows, static_cast<uint32_t>(STRATA_DFLASH2_VCAP_MAX_ROWS));
    if (B > row_cap) return -2;

    struct CandSlot {
        double   gain;
        uint32_t stream;
        uint32_t slot;
    };
    CandSlot cands[STRATA_DFLASH2_VCAP_MAX_STREAMS * STRATA_DFLASH2_MAX_DRAFT_K];
    uint32_t n_cands = 0U;
    uint32_t n_drafting = 0U;
    double   stream_cum[STRATA_DFLASH2_VCAP_MAX_STREAMS][STRATA_DFLASH2_MAX_DRAFT_K + 1U];

    for (uint32_t s = 0U; s < B; ++s) {
        stream_cum[s][0] = 1.0;
        const auto& st = streams[s];
        if (!st.eligible_to_draft || st.max_draft_k == 0U) continue;
        const uint32_t kmax = std::min(st.max_draft_k, static_cast<uint32_t>(STRATA_DFLASH2_MAX_DRAFT_K));
        ++n_drafting;
        double cum = 1.0;
        for (uint32_t i = 0U; i < kmax; ++i) {
            const double raw = std::clamp(static_cast<double>(st.raw_chances[i]), 0.0, 1.0);
            const double marg = (st.chances_precalibrated || !planner->use_calibration)
                                    ? raw
                                    : strata_dflash2_vcap_landing_chance(&planner->landing, st.sampled, raw);
            cum *= std::clamp(marg, 0.0, 1.0);
            stream_cum[s][i + 1U] = cum;
            cands[n_cands++] = CandSlot{cum, s, i};
        }
    }

    std::sort(cands, cands + n_cands, [](const CandSlot& a, const CandSlot& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.slot != b.slot) return a.slot < b.slot;
        return a.stream < b.stream;
    });

    const uint32_t max_d = std::min(n_cands, row_cap - B);
    const double base_verify = planner->verify_ms[B];
    const double rb_ms       = std::max(0.0, bank->rollback_ms[bkt]);
    const double base_k0_tps = (base_verify > 0.0) ? (1000.0 * static_cast<double>(B) / base_verify) : 0.0;

    auto draft_cost_for = [&](uint32_t n_act, uint32_t max_k) -> double {
        if (n_act == 0U || max_k == 0U) return 0.0;
        if (bank->draft_cost_mode == STRATA_DFLASH2_DRAFT_COST_SEQUENTIAL_MTP) {
            return bank->draft_step_ms[n_act] * static_cast<double>(max_k);
        }
        if (bank->draft_cost_mode == STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK) {
            const uint32_t blk = std::min<uint32_t>(STRATA_DFLASH2_BLOCK_SIZE, std::max<uint32_t>(2U, max_k + 2U));
            return bank->hold_blk_ms[n_act][blk];
        }
        return planner->hold_ms[n_act];
    };

    double sunk_hold = 0.0;
    if (hold_already_paid && n_drafting > 0U) {
        if (bank->draft_cost_mode == STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK &&
            paid_block_len >= 2U && paid_block_len <= STRATA_DFLASH2_BLOCK_SIZE) {
            sunk_hold = bank->hold_blk_ms[n_drafting][paid_block_len];
        } else {
            sunk_hold = planner->hold_ms[n_drafting];
        }
    }

    const double ov_ms = std::max(0.0, planner->step_overhead_ms);
    uint32_t best_d   = 0U;
    double   best_exp = static_cast<double>(B);
    double   best_ms  = base_verify + sunk_hold + ov_ms;
    double   best_tps = (best_ms > 0.0) ? (1000.0 * best_exp / best_ms) : 0.0;

    /* Dinkelbach long-run-rate objective for FINAL solo plans on calibrated profiles
     * (never applied to pre-hold causal block sizing where `hold_already_paid == false` would bias
     * `d=0` with zero hold against `d>=1` with hold; legacy profile keeps per-round ratio). */
    constexpr uint32_t kLrWarmRounds = 4U;
    const bool   is_final_plan = hold_already_paid ||
                                 (bank->draft_cost_mode != STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK);
    const bool   lr_on         = (planner->lr_alpha > 0.0) && (B == 1U) && is_final_plan;
    const bool   lr_use        = lr_on && bank->lr_rounds >= kLrWarmRounds && bank->lr_ms_ema > 0.0;
    const double lr_lambda     = lr_use ? (kVcapQ8LrShrink * bank->lr_tok_ema / bank->lr_ms_ema) : 0.0;
    double       best_score    = best_exp - lr_lambda * best_ms;

    uint32_t cur_k[STRATA_DFLASH2_VCAP_MAX_STREAMS] = {};
    uint32_t cur_act   = 0U;
    uint32_t cur_max_k = 0U;
    double   run_exp   = static_cast<double>(B);

    for (uint32_t d = 1U; d <= max_d; ++d) {
        const uint32_t st = cands[d - 1U].stream;
        run_exp += cands[d - 1U].gain;
        if (cur_k[st] == 0U) ++cur_act;
        ++cur_k[st];
        if (cur_k[st] > cur_max_k) cur_max_k = cur_k[st];

        const double h_cost = hold_already_paid ? sunk_hold : draft_cost_for(cur_act, cur_max_k);
        double rb_term = 0.0;
        if (rb_ms > 0.0) {
            double p_all_full = 1.0;
            for (uint32_t s = 0U; s < B; ++s) {
                if (cur_k[s] > 0U) p_all_full *= stream_cum[s][cur_k[s]];
            }
            rb_term = rb_ms * (1.0 - p_all_full);
        }
        const double ms  = planner->verify_ms[B + d] + h_cost + rb_term + ov_ms;
        const double tps = (ms > 0.0) ? (1000.0 * run_exp / ms) : 0.0;
        const bool better = lr_use ? ((run_exp - lr_lambda * ms) > best_score + 1e-12)
                                   : (tps > best_tps + 1e-9);
        if (better) {
            best_d     = d;
            best_exp   = run_exp;
            best_ms    = ms;
            best_tps   = tps;
            best_score = run_exp - lr_lambda * ms;
        }
    }

    /* Track the achieved (planned) long-run rate from FINAL decisions only: post-hold causal-DF2 plans,
     * or the single pre-draft plan of sequential/fixed drafters. Pre-hold block sizing never updates it.
     * Inputs are context-only chances of completed rounds => depth stays 0.00000 KL under exact BV. */
    if (lr_on && std::isfinite(best_exp) && std::isfinite(best_ms) && best_ms > 0.0) {
        /* Exact running mean for the first ~10 rounds (`1/(n+1)`), then `lr_alpha` EMA, so a single
         * cold-start / warmup round never drags `lr_lambda` down for 20+ steps. */
        const double a = std::max(std::clamp(planner->lr_alpha, 0.01, 0.5),
                                  1.0 / static_cast<double>(bank->lr_rounds + 1U));
        bank->lr_tok_ema = (1.0 - a) * bank->lr_tok_ema + a * best_exp;
        bank->lr_ms_ema  = (1.0 - a) * bank->lr_ms_ema  + a * best_ms;
        ++bank->lr_rounds;
    }

    for (uint32_t j = 0U; j < best_d; ++j) {
        ++out->verify_drafts[cands[j].stream];
    }

    out->total_drafts         = best_d;
    out->total_rows           = B + best_d;
    out->expected_tokens      = best_exp;
    out->estimated_ms         = best_ms;
    out->predicted_tps        = best_tps;
    out->baseline_k0_tps      = base_k0_tps;
    out->predicted_gain_vs_k0 = (base_k0_tps > 0.0) ? (best_tps / base_k0_tps) : 1.0;
    if (vcap_trace_on() && B == 1U) {
        const double t_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        std::fprintf(stderr, "[VCAP plan] t=%.3f pos=%u bkt=%u paid=%d pblk=%u sunk=%.2f n=%u ch=",
                     t_ms, seq_pos, bkt, hold_already_paid ? 1 : 0, paid_block_len, sunk_hold, n_cands);
        for (uint32_t i = 0U; i < n_cands; ++i) {
            std::fprintf(stderr, "%s%.2f", i ? "," : "", stream_cum[0][i + 1U] / std::max(1e-9, stream_cum[0][i]));
        }
        std::fprintf(stderr, " V=");
        for (uint32_t m = 1U; m <= 8U; ++m) std::fprintf(stderr, "%s%.2f", (m > 1U) ? "," : "", planner->verify_ms[m]);
        std::fprintf(stderr, " -> d=%u exp=%.2f ms=%.2f tps=%.1f lam=%.1f\n", best_d, best_exp, best_ms, best_tps,
                     1000.0 * lr_lambda);
    }
    return 0;
}

uint32_t strata_dflash2_vcap_choose_causal_block(
    StrataDFlash2VcapCtxBank*       bank,
    uint32_t                        seq_pos,
    const StrataDFlash2SlotAccept*  slot,
    uint32_t                        max_draft_k,
    uint32_t                        max_block_size
) {
    const uint32_t cap_blk = std::clamp<uint32_t>(max_block_size, 2U, STRATA_DFLASH2_BLOCK_SIZE);
    const uint32_t cap_k   = std::min<uint32_t>(max_draft_k, cap_blk - 1U);
    if (!bank || cap_k == 0U) return 2U;

    StrataDFlash2VcapStreamInput vin{};
    vin.eligible_to_draft     = true;
    vin.sampled               = false;
    vin.max_draft_k           = cap_k;
    vin.chances_precalibrated = true;
    for (uint32_t j = 0U; j < cap_k; ++j) {
        vin.raw_chances[j] = static_cast<float>(strata_dflash2_accept_chance(&bank->accept, slot, j));
    }
    StrataDFlash2VcapPlanResult plan{};
    if (strata_dflash2_vcap_plan_round_ex(bank, seq_pos, &vin, 1U, false, 0U, &plan) != 0) {
        return std::min<uint32_t>(cap_blk, cap_k + 1U);
    }
    const uint32_t verify_next = std::max<uint32_t>(1U, plan.verify_drafts[0]);
    const StrataDFlash2VcapPlanner* pl = strata_dflash2_vcap_bank_table(bank, seq_pos, nullptr);
    const bool q8_causal = (pl != nullptr && pl->blk_headroom_frac > 0.0);

    /* Draft `verify_next` proposals + anchor + 1 extra counterfactual label row (`omlx#6059` invariant!).
     * On `after_full` streaks, grant full block headroom so high-acceptance code/math widens immediately;
     * on legacy `-fast` NVFP4 (`!q8_causal`), clamp `verify_next == 3` to the fast 1-pass NAX `block=4`
     * regime (Q8_0 has no 1-pass/2-pass block=4 cliff). */
    uint32_t blk;
    if (slot && slot->after_full) {
        blk = std::min<uint32_t>(cap_blk, std::max<uint32_t>(verify_next + 2U, cap_k + 1U));
    } else if (verify_next == 3U && !q8_causal) {
        blk = std::min<uint32_t>(cap_blk, 4U);
    } else {
        blk = std::min<uint32_t>(cap_blk, verify_next + 2U);
    }

    /* Quant-profile cheap-headroom rule (proposal-only, never touches target math):
     *   - On low-acceptance Prose (`verify_next <= 2`), keep `blk = verify_next + 2` (3..4) to avoid
     *     paying extra hold time across 100+ Prose steps.
     *   - On high-acceptance Code (`verify_next >= 3`), if drafting the full block costs <=
     *     `blk_headroom_frac * verify_ms[1]` more hold time than `blk`, hold the full block so the
     *     post-hold planner can widen to K=5..6 on live context-only chances. */
    const uint32_t legacy_blk = blk;
    if (q8_causal && verify_next >= 3U) {
        const uint32_t full = std::min<uint32_t>(cap_blk, cap_k + 1U);
        if (full > blk) {
            const double extra = bank->hold_blk_ms[1][full] - bank->hold_blk_ms[1][blk];
            if (extra <= pl->blk_headroom_frac * pl->verify_ms[1]) blk = full;
        }
    }
    if (vcap_trace_on()) {
        std::fprintf(stderr, "[VCAP blk] pos=%u af=%d vn=%u legacy=%u blk=%u h[blk]=%.2f\n",
                     seq_pos, (slot && slot->after_full) ? 1 : 0, verify_next, legacy_blk, blk,
                     bank->hold_blk_ms[1][blk]);
    }
    return blk;
}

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
) {
    if (!bank || !slot || !chances || max_draft_k == 0U) return chosen_k;
    constexpr uint32_t kSettleCycles = 12U;
    constexpr uint32_t kProbeGap     = 8U;
    constexpr uint32_t kMinSamples   = 3U;
    constexpr double   kStaleMs      = 4000.0;

    if (slot->cycles < kSettleCycles || (slot->cycles - slot->last_probe_cycle) < kProbeGap) {
        return chosen_k;
    }

    uint32_t bkt = 0U;
    const StrataDFlash2VcapPlanner* p = strata_dflash2_vcap_bank_table(bank, seq_pos, &bkt);
    if (!p) return chosen_k;

    const uint32_t cap_k = std::min<uint32_t>(max_draft_k, STRATA_DFLASH2_MAX_DRAFT_K);
    const double ov_ms   = std::max(0.0, p->step_overhead_ms);
    double exp_tok[STRATA_DFLASH2_MAX_DRAFT_K + 1U];
    double cost_ms[STRATA_DFLASH2_MAX_DRAFT_K + 1U];
    exp_tok[0] = 1.0;
    const double sunk = hold_already_paid ? p->hold_ms[1] : 0.0;
    cost_ms[0] = std::max(0.5, p->verify_ms[1] + sunk + ov_ms);

    double cum = 1.0;
    for (uint32_t d = 1U; d <= cap_k; ++d) {
        const double raw = std::clamp(static_cast<double>(chances[d - 1U]), 0.0, 1.0);
        const double m   = (chances_precalibrated || !p->use_calibration)
                               ? raw
                               : strata_dflash2_vcap_landing_chance(&p->landing, sampled, raw);
        cum *= std::clamp(m, 0.0, 1.0);
        exp_tok[d] = exp_tok[d - 1U] + cum;
        double h = sunk;
        if (!hold_already_paid) {
            if (bank->draft_cost_mode == STRATA_DFLASH2_DRAFT_COST_SEQUENTIAL_MTP) {
                h = bank->draft_step_ms[1] * static_cast<double>(d);
            } else if (bank->draft_cost_mode == STRATA_DFLASH2_DRAFT_COST_CAUSAL_BLOCK) {
                h = bank->hold_blk_ms[1][std::min<uint32_t>(STRATA_DFLASH2_BLOCK_SIZE, d + 2U)];
            } else {
                h = p->hold_ms[1];
            }
        }
        cost_ms[d] = std::max(0.5, p->verify_ms[1U + d] + h + ov_ms);
    }

    const uint32_t cur = std::min<uint32_t>(chosen_k, cap_k);
    const double best_tps = exp_tok[cur] / cost_ms[cur];
    const bool q8_upward_only = (p->profile != STRATA_DFLASH2_VCAP_PROFILE_FAST_NVFP4) && hold_already_paid;

    /* Optimistic lower bound on cost[d]: `min(cost_ms[d], max_{1<=j<d} cost_ms[j])`, matching omlx#6059 `_plausible()`.
     * On calibrated profiles with sunk hold (`q8_upward_only`), never probe DOWNWARD (`d < cur`): downward
     * probing on high-confidence Code rounds (e.g. cur=6 -> probe=2/4) breaks long acceptance streaks just to
     * sample smaller M that naturally gets measured on low-confidence rounds. Upward probing (`d > cur`) stays
     * active to rescue stale slow spikes at high M. */
    uint32_t best_probe = cur;
    double   best_hope  = best_tps;
    double   running_max = cost_ms[0];
    for (uint32_t d = 0U; d <= cap_k; ++d) {
        if (d > 1U && cost_ms[d - 1U] > running_max) running_max = cost_ms[d - 1U];
        if (d == cur) continue;
        if (q8_upward_only && d < cur) continue;
        const uint32_t M = 1U + d;
        const bool need_sample =
            (bank->samples[bkt][M] < kMinSamples) ||
            ((bank->clock_ms - bank->measured_at_ms[bkt][M]) > kStaleMs);
        if (!need_sample) continue;
        const double floor_c = (d == 0U)
            ? std::min(cost_ms[0], cost_ms[1])
            : std::min(cost_ms[d], (d == 1U) ? cost_ms[0] : running_max);
        const double hope = exp_tok[d] / std::max(0.5, floor_c);
        if (hope >= best_tps * 0.99 && hope > best_hope) {
            best_hope  = hope;
            best_probe = d;
        }
    }

    if (best_probe != cur) {
        slot->last_probe_cycle = slot->cycles;
    }
    if (vcap_trace_on() && best_probe != cur) {
        std::fprintf(stderr, "[VCAP probe] pos=%u cyc=%u cur=%u -> probe=%u\n", seq_pos, slot->cycles, cur, best_probe);
    }
    return best_probe;
}

} /* extern "C" */
