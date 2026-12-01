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
#include <cstring>
#include <limits>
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

} /* extern "C" */
