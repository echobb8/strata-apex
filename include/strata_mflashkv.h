#ifndef STRATA_MFLASHKV_H
#define STRATA_MFLASHKV_H

/*
 * Strata Apex — Apple Silicon MFlashKV Global Shared Q8_0 4 KiB KV Pool & Cold-Session SSD Vault
 *
 * Adapts MiniMax-AI/MFlashKV's architectural principles to Apple Silicon Unified Memory + Gen5 NVMe:
 *   1. Single engine-wide shared global Q8_0 4 KiB KV RAM pool across ALL full-attention layers AND ALL chat slots
 *      (O(1) doubly-linked global LRU + importance/sink/local eviction, zero fixed per-layer / per-slot silos).
 *   2. Exact 4,096-byte (4 KiB) NVMe-aligned Q8_0 KV blocks (`[K_h0, K_h1, V_h0, V_h1]` int8_t) with a compact
 *      32 B/block FP16 scale mirror (0.78% RAM, zero NVMe padding waste).
 *   3. Coalesced sequential `F_NOCACHE` NVMe log-slab eviction writes (~16 GB/s) + Apple Metal 3/4
 *      `MTLIOCommandQueue` direct SSD-to-Metal `MTLBuffer` batched recall reads (~5.3 GB/s).
 *   4. First-class multi-chat Swarm (`B = 1..16`) ragged Q8_0 prefill / decode / speculative decode support.
 *   5. Persistent Cold-Session SSD Vault (`.mfsess`) with instant lazy on-demand resume (loads recurrent/Indexer/scales
 *      + pins only sink/local blocks; backs older KV blocks read-only on `.mfsess` via `MTLIOFileHandle` with CoW).
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STRATA_MFLASHKV_BLOCK_TOKENS      4U
#define STRATA_MFLASHKV_DISK_ALIGN        4096U
#define STRATA_MFLASHKV_DEFAULT_POOL_MIB  4096U
#define STRATA_MFLASHKV_MIN_POOL_BLOCKS   256U
#define STRATA_MFLASHKV_DEFAULT_DISK_GIB  32U
#define STRATA_MFLASHKV_MAX_LAYERS        16U
#define STRATA_MFLASHKV_MAX_BATCH_SLOTS   64U
#define STRATA_MFLASHKV_LOC_UMA_BIT       0x80000000U
#define STRATA_MFLASHKV_LOC_IDX_MASK      0x7FFFFFFFU

typedef struct StrataMFlashKvPool       StrataMFlashKvPool;
typedef struct StrataMFlashKvSlot       StrataMFlashKvSlot;
typedef struct StrataMFlashSessionVault StrataMFlashSessionVault;

typedef struct StrataMFlashKvConfig {
    uint64_t    pool_bytes;          /* Shared global UMA KV pool budget (0 => default 4 GiB) */
    uint32_t    n_kv_heads;          /* e.g. 2 for Qwen4-35B-A3B */
    uint32_t    head_dim;            /* e.g. 256 for Qwen4-35B-A3B */
    uint32_t    paged_layers;        /* e.g. 12 full-attention layers for Qwen4 */
    uint32_t    max_blocks_per_slot; /* max_seq_alloc / 4 */
    const char* storage_dir;         /* Optional directory for swap slab & cold sessions (NULL => ~/.cache/strata/mflashkv) */
    uint64_t    max_disk_bytes;      /* Cold-session vault disk budget (0 => default 32 GiB) */
} StrataMFlashKvConfig;

typedef struct StrataMFlashKvStats {
    uint64_t pool_bytes;
    uint32_t total_blocks;           /* Global physical block capacity G across all layers & slots */
    uint32_t used_blocks;            /* Currently resident blocks across all layers & slots */
    uint32_t active_slots;           /* Registered slots attached to this pool */
    uint32_t paged_out_blocks;       /* Total logical blocks currently residing on NVMe */
    uint64_t nvme_blocks_written;
    uint64_t nvme_blocks_recalled;
    uint64_t nvme_clean_evictions;   /* 0-byte clean re-evictions (already on NVMe) */
    uint64_t nvme_bytes_written;
    uint64_t nvme_bytes_read;
    uint64_t mtlio_read_batches;     /* Batches served via Apple MTLIOCommandQueue */
    uint64_t pread_fallback_batches; /* Batches served via F_NOCACHE pread fallback */
    uint64_t pwrite_batches;         /* Coalesced sequential F_NOCACHE pwrite batches */
    uint64_t sync_recalls;           /* Exact-check synchronous recall misses */
    uint64_t ane_prefetch_issued;
    uint64_t ane_prefetch_hits;
    double   nvme_write_ms;
    double   nvme_read_ms;
    uint32_t slab_blocks_allocated;  /* High-water mark of 4 KiB swap slab blocks on disk */
    uint32_t mtlio_active;           /* 1 if Apple MTLIOCommandQueue is active, 0 otherwise */
    char     swap_path[256];
} StrataMFlashKvStats;

/* Optional cold-session opaque metadata saved/restored alongside the Q8_0 KV blocks. */
typedef struct StrataMFlashSessionMeta {
    uint64_t model_fingerprint;
    uint32_t is_alt_wo;
    uint32_t seq_pos;
    uint32_t mtp_seq_pos;
    int32_t  rope_delta;
    uint32_t tail_blk_idx;
    uint32_t tail_blk_pos3d[3];
    uint32_t mtp_tail_blk_idx;
    uint32_t mtp_tail_blk_pos3d[3];
    uint32_t ple_prev_tokens[2];
    uint64_t sample_step;
    uint32_t df2_from_pos;
    uint32_t df2_end_pos;
    uint32_t full_slots;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t idx_hd;
    uint32_t raw_k_ring_len;
    uint32_t kv_dtype;
    uint32_t pad0;
} StrataMFlashSessionMeta;

typedef struct StrataMFlashSessionBlob {
    const void* conv_data;       uint64_t conv_bytes;
    const void* rec_data;        uint64_t rec_bytes;
    const void* ple_data;        uint64_t ple_bytes;
    const void* mtp_hc_data;     uint64_t mtp_hc_bytes;
    const void* df2_ring_data;   uint64_t df2_ring_bytes;
    const void* idx_raw_k_data;  uint64_t idx_raw_k_bytes;
    const void* idx_blk_k_data;  uint64_t idx_blk_k_bytes;
    const void* idx_blk_sc_data; uint64_t idx_blk_sc_bytes;
} StrataMFlashSessionBlob;

typedef struct StrataMFlashSessionBlobMut {
    void* conv_data;       uint64_t conv_bytes;
    void* rec_data;        uint64_t rec_bytes;
    void* ple_data;        uint64_t ple_bytes;
    void* mtp_hc_data;     uint64_t mtp_hc_bytes;
    void* df2_ring_data;   uint64_t df2_ring_bytes;
    void* idx_raw_k_data;  uint64_t idx_raw_k_bytes;
    void* idx_blk_k_data;  uint64_t idx_blk_k_bytes;
    void* idx_blk_sc_data; uint64_t idx_blk_sc_bytes;
} StrataMFlashSessionBlobMut;

typedef struct StrataMFlashVaultStats {
    uint32_t session_count;
    uint64_t total_disk_bytes;
    uint64_t max_disk_bytes;
    uint64_t saves_completed;
    uint64_t resumes_completed;
    uint64_t evictions_completed;
    double   last_save_ms;
    double   last_resume_ms;
    char     vault_dir[256];
} StrataMFlashVaultStats;

/* ---- Global Pool Lifecycle & Metal Buffer Accessors ---- */
StrataMFlashKvPool* strata_mflashkv_pool_create(void* mtl_device, const StrataMFlashKvConfig* cfg);
void                strata_mflashkv_pool_destroy(StrataMFlashKvPool* pool);

void*    strata_mflashkv_pool_k_q8_buf(const StrataMFlashKvPool* pool);
void*    strata_mflashkv_pool_v_q8_buf(const StrataMFlashKvPool* pool);
void*    strata_mflashkv_pool_k_scales_buf(const StrataMFlashKvPool* pool);
void*    strata_mflashkv_pool_v_scales_buf(const StrataMFlashKvPool* pool);
uint32_t strata_mflashkv_pool_stride_tokens(const StrataMFlashKvPool* pool);
uint32_t strata_mflashkv_pool_total_blocks(const StrataMFlashKvPool* pool);
uint64_t strata_mflashkv_pool_bytes(const StrataMFlashKvPool* pool);
uint32_t strata_mflashkv_pool_disk_block_bytes(const StrataMFlashKvPool* pool);
void     strata_mflashkv_pool_get_stats(const StrataMFlashKvPool* pool, StrataMFlashKvStats* out);
void     strata_mflashkv_pool_reset_stats(StrataMFlashKvPool* pool);

/* ---- Per-Slot Registration & Page Table Operations ---- */
StrataMFlashKvSlot* strata_mflashkv_slot_attach(StrataMFlashKvPool* pool, void* block_loc_mtl_buf, uint32_t max_blocks);
void                strata_mflashkv_slot_detach(StrataMFlashKvSlot* slot);
void                strata_mflashkv_slot_reset(StrataMFlashKvSlot* slot);
void                strata_mflashkv_slot_rewind(StrataMFlashKvSlot* slot, uint32_t seq_pos);
void                strata_mflashkv_slot_set_active(StrataMFlashKvSlot* slot, bool active, uint32_t newest_blk);
uint32_t            strata_mflashkv_slot_id(const StrataMFlashKvSlot* slot);
uint32_t            strata_mflashkv_slot_layer_paged_count(const StrataMFlashKvSlot* slot, uint32_t layer);
uint32_t            strata_mflashkv_slot_layer_resident_count(const StrataMFlashKvSlot* slot, uint32_t layer);
uint32_t            strata_mflashkv_slot_total_paged_count(const StrataMFlashKvSlot* slot);
uint32_t            strata_mflashkv_slot_total_resident_count(const StrataMFlashKvSlot* slot);
float*              strata_mflashkv_slot_layer_importance(StrataMFlashKvSlot* slot, uint32_t layer, uint32_t* len_out);
void                strata_mflashkv_slot_set_thresh(StrataMFlashKvSlot* slot, uint32_t layer, float thresh, bool valid);
bool                strata_mflashkv_slot_get_thresh(const StrataMFlashKvSlot* slot, uint32_t layer, float* thresh_out);

/* Fast-path check: true iff ALL `(slots[i], layer)` have 0 paged-out blocks and enough free global frames for writes. */
bool strata_mflashkv_layer_fast_resident_ok(
    const StrataMFlashKvPool*  pool,
    StrataMFlashKvSlot* const* slots,
    const uint32_t*            pos_starts,
    const uint32_t*            row_counts,
    uint32_t                   num_slots,
    uint32_t                   layer
);

/* Pins & ensures all requested blocks across 1..B slots for one layer are resident in the shared global pool.
 * `mark_dirty_flags` (optional, per request): if true, marks blocks dirty (GPU is about to write to them).
 * Uses coalesced `F_NOCACHE pwrite` on dirty eviction and Apple `MTLIOCommandQueue` on recall.
 * Returns 0 on success, < 0 on I/O or out-of-pool error. */
typedef struct StrataMFlashBlockReq {
    StrataMFlashKvSlot* slot;
    uint32_t            layer;
    const uint32_t*     blocks;
    uint32_t            num_blocks;
    uint32_t            newest_blk;
    bool                mark_dirty;
    bool                exact_check;
    bool                is_ane_prefetch;
    uint32_t            step_epoch;
} StrataMFlashBlockReq;

int strata_mflashkv_ensure_batch(
    StrataMFlashKvPool*         pool,
    const StrataMFlashBlockReq* reqs,
    uint32_t                    num_reqs
);

/* Convenience helper for allocating/ensuring a contiguous write range `[b0..b1]` on 1..B slots for `layer`. */
int strata_mflashkv_alloc_write_ranges(
    StrataMFlashKvPool*        pool,
    StrataMFlashKvSlot* const* slots,
    const uint32_t*            pos_starts,
    const uint32_t*            row_counts,
    uint32_t                   num_slots,
    uint32_t                   layer
);

/* Direct block read/pack helper for `state_save_fd` / `state_load_fd` compatibility (reads 4 KiB Q8 + 32 B scales). */
int strata_mflashkv_read_logical_block(
    StrataMFlashKvSlot* slot,
    uint32_t            layer,
    uint32_t            logical_blk,
    uint8_t*            data_out,      /* disk_block_bytes (4096 B for Qwen4) */
    uint16_t*           scales_out     /* 2 * n_kv * 4 half values (16 for Qwen4) */
);
int strata_mflashkv_write_logical_block_paged(
    StrataMFlashKvSlot* slot,
    uint32_t            layer,
    uint32_t            logical_blk,
    const uint8_t*      data_in,
    const uint16_t*     scales_in,
    bool                keep_resident
);

/* ---- Persistent Cold-Session SSD Vault (Instant Lazy Resume) ---- */
StrataMFlashSessionVault* strata_mflashkv_vault_open(const char* base_dir, uint64_t max_disk_bytes);
void                      strata_mflashkv_vault_close(StrataMFlashSessionVault* vault);
void                      strata_mflashkv_vault_get_stats(const StrataMFlashSessionVault* vault, StrataMFlashVaultStats* out);

/* Saves an MFlashKV slot (both UMA-resident & NVMe-paged KV blocks + recurrent/Indexer/DFlash2 blobs) to SSD vault. */
int strata_mflashkv_vault_save_session(
    StrataMFlashSessionVault*      vault,
    StrataMFlashKvSlot*            slot,
    const uint64_t*                prefix_keys,
    uint32_t                       num_keys,
    const StrataMFlashSessionMeta* meta,
    const StrataMFlashSessionBlob* blobs,
    uint64_t*                      bytes_written_out
);

/* Finds longest saved cold session whose `prefix_keys` is a strict prefix of `query_keys[0..query_len-1]`
 * (matching `model_fingerprint` and `is_alt_wo`). Returns matched key length (0 if none) and session ID. */
uint32_t strata_mflashkv_vault_find_prefix(
    const StrataMFlashSessionVault* vault,
    uint64_t                        model_fingerprint,
    uint32_t                        is_alt_wo,
    const uint64_t*                 query_keys,
    uint32_t                        query_len,
    uint64_t*                       session_id_out
);

/* Instant Lazy Resume: loads metadata + recurrent/Indexer/DFlash2 blobs + Q8 scales into `slot`,
 * backs ALL older KV blocks read-only on the `.mfsess` file via `MTLIOFileHandle` (copy-on-write on mutation),
 * and eagerly prefetches ONLY `sink_blocks` + `local_tail_blocks` into the shared global RAM pool! */
int strata_mflashkv_vault_resume_lazy(
    StrataMFlashSessionVault*         vault,
    uint64_t                          session_id,
    StrataMFlashKvSlot*               slot,
    StrataMFlashSessionMeta*          meta_out,
    const StrataMFlashSessionBlobMut* blobs_out,
    uint32_t*                         prefix_keys_count_out,
    uint64_t*                         prefix_keys_buf,   /* optional, capacity = max_keys */
    uint32_t                          max_keys,
    uint32_t                          sink_blocks,       /* e.g. 16 */
    uint32_t                          local_tail_blocks  /* e.g. 64 */
);

#ifdef __cplusplus
}
#endif

#endif /* STRATA_MFLASHKV_H */
