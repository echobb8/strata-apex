#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "strata_mflashkv.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kMFlashInvalidId    = 0xFFFFFFFFU;
constexpr uint32_t kMFlashIoStageBlks  = 1024U; /* 4 MiB staging ring for 4 KiB blocks */
constexpr uint32_t kMFlashSinkProtect  = 16U;   /* 64 sink tokens protected on active slots */
constexpr uint32_t kMFlashLocalProtect = 64U;   /* 256 recent local tokens protected on active slots */

constexpr uint8_t kBlkUnalloc  = 0U;
constexpr uint8_t kBlkResident = 1U;
constexpr uint8_t kBlkPaged    = 2U;

constexpr uint8_t kBackNone = 0U;
constexpr uint8_t kBackSwap = 1U;
constexpr uint8_t kBackCold = 2U;

constexpr uint64_t kMFlashSessMagic = 0x31534553464D5453ULL; /* "STMFSES1" */

inline uint64_t mfk_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline double mfk_ticks_ms(uint64_t dt) {
    static mach_timebase_info_data_t tb{};
    if (tb.denom == 0U) mach_timebase_info(&tb);
    return static_cast<double>(dt) * static_cast<double>(tb.numer) /
           static_cast<double>(tb.denom) / 1e6;
}

inline uint64_t mfk_hash_keys(const uint64_t* keys, uint32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0U; i < n; ++i) {
        h ^= keys[i];
        h *= 1099511628211ULL;
    }
    h ^= (h >> 33ULL);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33ULL);
    return h;
}

bool mfk_mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    size_t i = 0U;
    if (dir[0] == '/') {
        cur = "/";
        i = 1U;
    }
    while (i <= dir.size()) {
        size_t slash = dir.find('/', i);
        if (slash == std::string::npos) slash = dir.size();
        if (slash > i) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(dir, i, slash - i);
            if (::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST) {
                return false;
            }
        }
        i = slash + 1U;
    }
    struct stat st{};
    return (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}

std::string mfk_default_dir() {
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return std::string(home) + "/.cache/strata/mflashkv";
    }
    @autoreleasepool {
        NSString* tmp = NSTemporaryDirectory();
        if (tmp) return std::string([tmp UTF8String]) + "strata_mflashkv";
    }
    return "/tmp/strata_mflashkv";
}

void mfk_cleanup_stale_swaps(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return;
    struct dirent* ent = nullptr;
    while ((ent = ::readdir(d)) != nullptr) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "mflashkv_swap_", 14U) != 0) continue;
        char* ep = nullptr;
        const long pid_l = std::strtol(name + 14U, &ep, 10);
        if (pid_l <= 0 || !ep || *ep != '_') continue;
        const pid_t pid = static_cast<pid_t>(pid_l);
        if (pid == ::getpid()) continue;
        if (::kill(pid, 0) != 0 && errno == ESRCH) {
            std::string full = dir + "/" + name;
            (void)::unlink(full.c_str());
        }
    }
    ::closedir(d);
}

bool mfk_pwrite_all(int fd, const void* buf, size_t len, off_t off) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0U;
    while (done < len) {
        const ssize_t rc = ::pwrite(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        done += static_cast<size_t>(rc);
    }
    return true;
}

bool mfk_pread_all(int fd, void* buf, size_t len, off_t off) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0U;
    while (done < len) {
        const ssize_t rc = ::pread(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        done += static_cast<size_t>(rc);
    }
    return true;
}

bool mfk_write_all(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0U;
    while (done < len) {
        const ssize_t rc = ::write(fd, p + done, len - done);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        done += static_cast<size_t>(rc);
    }
    return true;
}

bool mfk_read_all(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0U;
    while (done < len) {
        const ssize_t rc = ::read(fd, p + done, len - done);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        done += static_cast<size_t>(rc);
    }
    return true;
}

id<MTLBuffer> mfk_alloc_shared_prefaulted(id<MTLDevice> dev, size_t bytes) {
    const size_t aligned = static_cast<size_t>(mfk_align_up(std::max<size_t>(4096U, bytes), 16384U));
    id<MTLBuffer> buf = [dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    if (buf) {
        std::memset([buf contents], 0, aligned);
    }
    return buf;
}

struct MFlashSlabExtent {
    uint32_t start = 0U;
    uint32_t len   = 0U;
};

struct MFlashPhysFrame {
    uint32_t slot_id     = kMFlashInvalidId;
    uint16_t layer       = 0U;
    uint16_t pad0        = 0U;
    uint32_t logical_blk = 0U;
    uint64_t pin_epoch   = 0ULL;
    uint32_t lru_prev    = kMFlashInvalidId;
    uint32_t lru_next    = kMFlashInvalidId;
};

struct MFlashColdBacking {
    int                 fd              = -1;
    id<MTLIOFileHandle> io_handle       = nil;
    uint64_t            kv_data_off     = 0ULL;
    uint32_t            disk_blk_bytes  = 4096U;
    uint32_t            layer_base[STRATA_MFLASHKV_MAX_LAYERS] = {};
    uint32_t            layer_blks[STRATA_MFLASHKV_MAX_LAYERS] = {};
    std::string         path;

    ~MFlashColdBacking() {
        io_handle = nil;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
};

struct MFlashLayerMeta {
    std::vector<uint8_t>  state;         /* kBlkUnalloc / kBlkResident / kBlkPaged */
    std::vector<uint8_t>  dirty;         /* 1 => modified since last NVMe write */
    std::vector<uint8_t>  backing_kind;  /* kBackNone / kBackSwap / kBackCold */
    std::vector<uint32_t> nvme_slot;     /* block index in swap slab OR cold backing */
    std::vector<float>    importance;    /* QSA indexer EWMA score u[b] */
    std::vector<uint32_t> pf_epoch;      /* ANE prefetch tracking */
    std::vector<uint64_t> mark_epoch;    /* O(1) batch dedup */
    std::vector<uint16_t> scales_mirror; /* lazily grown [cap_blks * scale_elems] half */
    uint32_t              resident_count = 0U;
    uint32_t              paged_count    = 0U;
    uint32_t              high_water_blk = 0U;
    float                 last_thresh    = 0.0f;
    bool                  has_thresh     = false;

    void ensure_scale_cap(uint32_t blk, uint32_t scale_elems) {
        const size_t need = static_cast<size_t>(blk + 1U) * scale_elems;
        if (scales_mirror.size() < need) {
            const uint32_t new_blks = ((blk + 256U) / 256U) * 256U;
            scales_mirror.resize(static_cast<size_t>(new_blks) * scale_elems, 0U);
        }
    }
};

struct MFlashSessFileHdr {
    uint64_t              magic;
    uint32_t              version;
    uint32_t              paged_layers;
    uint32_t              disk_block_bytes;
    uint32_t              scale_elems;
    uint32_t              num_keys;
    uint32_t              pad0;
    uint64_t              prefix_hash64;
    uint64_t              kv_data_off;
    uint64_t              conv_bytes;
    uint64_t              rec_bytes;
    uint64_t              ple_bytes;
    uint64_t              mtp_hc_bytes;
    uint64_t              df2_ring_bytes;
    uint64_t              idx_raw_k_bytes;
    uint64_t              idx_blk_k_bytes;
    uint64_t              idx_blk_sc_bytes;
    uint32_t              layer_num_blks[STRATA_MFLASHKV_MAX_LAYERS];
    StrataMFlashSessionMeta meta;
};

struct MFlashVaultEntry {
    uint64_t              session_id        = 0ULL;
    uint64_t              model_fingerprint = 0ULL;
    uint32_t              is_alt_wo         = 0U;
    uint32_t              seq_pos           = 0U;
    uint64_t              prefix_hash64     = 0ULL;
    uint64_t              file_bytes        = 0ULL;
    uint64_t              lru_tick          = 0ULL;
    std::string           path;
    std::vector<uint64_t> prefix_keys;
};

} // namespace

struct StrataMFlashKvSlot {
    StrataMFlashKvPool*                pool              = nullptr;
    uint32_t                           slot_id           = kMFlashInvalidId;
    id<MTLBuffer>                      b_block_loc       = nil; /* [paged_layers, max_blocks] uint32_t */
    uint32_t                           max_blocks        = 0U;
    bool                               active            = true;
    uint32_t                           active_newest_blk = 0U;
    std::vector<MFlashLayerMeta>       layers;
    std::shared_ptr<MFlashColdBacking> cold_backing;
};

struct StrataMFlashKvPool {
    mutable std::mutex          mtx;
    id<MTLDevice>               device           = nil;
    id<MTLIOCommandQueue>       io_queue         = nil;
    id<MTLIOFileHandle>         swap_io_handle   = nil;
    int                         swap_fd          = -1;
    std::string                 storage_dir;
    std::string                 swap_path;

    uint32_t                    n_kv             = 2U;
    uint32_t                    head_dim         = 256U;
    uint32_t                    paged_layers     = 12U;
    uint32_t                    max_blocks_cfg   = 0U;
    uint32_t                    chunk_bytes      = 1024U;
    uint32_t                    data_block_bytes = 4096U;
    uint32_t                    disk_block_bytes = 4096U;
    uint32_t                    scale_elems      = 16U;

    uint32_t                    total_blocks     = 0U;
    uint32_t                    pool_tokens      = 0U;
    uint64_t                    pool_bytes       = 0ULL;

    id<MTLBuffer>               b_k_q8           = nil; /* [n_kv, pool_tokens, head_dim] int8_t */
    id<MTLBuffer>               b_v_q8           = nil; /* [n_kv, pool_tokens, head_dim] int8_t */
    id<MTLBuffer>               b_k_scales       = nil; /* [n_kv, pool_tokens] half */
    id<MTLBuffer>               b_v_scales       = nil; /* [n_kv, pool_tokens] half */
    id<MTLBuffer>               b_io_read_stage  = nil; /* [kMFlashIoStageBlks * disk_block_bytes] Shared */
    uint8_t*                    io_write_stage   = nullptr; /* 16 KiB-aligned [kMFlashIoStageBlks * disk_block_bytes] */

    std::vector<MFlashPhysFrame>     frames;
    std::vector<uint32_t>            free_list;
    uint32_t                         used_blocks     = 0U;
    uint32_t                         lru_head        = kMFlashInvalidId; /* MRU */
    uint32_t                         lru_tail        = kMFlashInvalidId; /* LRU */
    uint64_t                         cur_pin_epoch   = 1ULL;
    uint64_t                         cur_mark_epoch  = 1ULL;

    std::vector<StrataMFlashKvSlot*> slots;          /* indexed by slot_id (NULL if detached) */
    uint32_t                         active_slots    = 0U;

    std::vector<MFlashSlabExtent>    slab_free;
    uint32_t                         slab_high_water = 0U;

    StrataMFlashKvStats              stats{};
};

struct StrataMFlashSessionVault {
    mutable std::mutex           mtx;
    std::string                  vault_dir;
    uint64_t                     max_disk_bytes = 0ULL;
    uint64_t                     total_disk_bytes = 0ULL;
    uint64_t                     next_session_id = 1ULL;
    uint64_t                     lru_clock       = 1ULL;
    std::vector<MFlashVaultEntry> entries;
    StrataMFlashVaultStats       stats{};
};

namespace {

inline uint32_t* mfk_slot_loc_row(const StrataMFlashKvSlot* s, uint32_t ls) {
    return reinterpret_cast<uint32_t*>([s->b_block_loc contents]) +
           static_cast<size_t>(ls) * s->max_blocks;
}

inline size_t mfk_kv_off(const StrataMFlashKvPool* p, uint32_t h, uint32_t phys) {
    return (static_cast<size_t>(h) * p->pool_tokens +
            static_cast<size_t>(phys) * STRATA_MFLASHKV_BLOCK_TOKENS) *
           p->head_dim;
}

inline size_t mfk_sc_idx(const StrataMFlashKvPool* p, uint32_t h, uint32_t phys) {
    return static_cast<size_t>(h) * p->pool_tokens +
           static_cast<size_t>(phys) * STRATA_MFLASHKV_BLOCK_TOKENS;
}

void mfk_zero_phys_frame(StrataMFlashKvPool* p, uint32_t phys) {
    auto* kb = static_cast<uint8_t*>([p->b_k_q8 contents]);
    auto* vb = static_cast<uint8_t*>([p->b_v_q8 contents]);
    auto* ks = static_cast<uint16_t*>([p->b_k_scales contents]);
    auto* vs = static_cast<uint16_t*>([p->b_v_scales contents]);
    for (uint32_t h = 0U; h < p->n_kv; ++h) {
        const size_t ko = mfk_kv_off(p, h, phys);
        const size_t so = mfk_sc_idx(p, h, phys);
        std::memset(kb + ko, 0, p->chunk_bytes);
        std::memset(vb + ko, 0, p->chunk_bytes);
        std::memset(ks + so, 0, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
        std::memset(vs + so, 0, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
    }
}

void mfk_pack_phys_frame(const StrataMFlashKvPool* p, uint32_t phys, uint8_t* dst_data, uint16_t* dst_scales) {
    const auto* kb = static_cast<const uint8_t*>([p->b_k_q8 contents]);
    const auto* vb = static_cast<const uint8_t*>([p->b_v_q8 contents]);
    const auto* ks = static_cast<const uint16_t*>([p->b_k_scales contents]);
    const auto* vs = static_cast<const uint16_t*>([p->b_v_scales contents]);
    const size_t cb = p->chunk_bytes;
    for (uint32_t h = 0U; h < p->n_kv; ++h) {
        const size_t ko = mfk_kv_off(p, h, phys);
        std::memcpy(dst_data + static_cast<size_t>(h) * cb, kb + ko, cb);
        std::memcpy(dst_data + static_cast<size_t>(p->n_kv + h) * cb, vb + ko, cb);
        if (dst_scales) {
            const size_t so = mfk_sc_idx(p, h, phys);
            std::memcpy(dst_scales + static_cast<size_t>(h) * STRATA_MFLASHKV_BLOCK_TOKENS,
                        ks + so, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
            std::memcpy(dst_scales + static_cast<size_t>(p->n_kv + h) * STRATA_MFLASHKV_BLOCK_TOKENS,
                        vs + so, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
        }
    }
    if (p->disk_block_bytes > p->data_block_bytes) {
        std::memset(dst_data + p->data_block_bytes, 0, p->disk_block_bytes - p->data_block_bytes);
    }
}

void mfk_unpack_phys_frame(StrataMFlashKvPool* p, uint32_t phys, const uint8_t* src_data, const uint16_t* src_scales) {
    auto* kb = static_cast<uint8_t*>([p->b_k_q8 contents]);
    auto* vb = static_cast<uint8_t*>([p->b_v_q8 contents]);
    auto* ks = static_cast<uint16_t*>([p->b_k_scales contents]);
    auto* vs = static_cast<uint16_t*>([p->b_v_scales contents]);
    const size_t cb = p->chunk_bytes;
    for (uint32_t h = 0U; h < p->n_kv; ++h) {
        const size_t ko = mfk_kv_off(p, h, phys);
        std::memcpy(kb + ko, src_data + static_cast<size_t>(h) * cb, cb);
        std::memcpy(vb + ko, src_data + static_cast<size_t>(p->n_kv + h) * cb, cb);
        const size_t so = mfk_sc_idx(p, h, phys);
        if (src_scales) {
            std::memcpy(ks + so, src_scales + static_cast<size_t>(h) * STRATA_MFLASHKV_BLOCK_TOKENS,
                        STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
            std::memcpy(vs + so, src_scales + static_cast<size_t>(p->n_kv + h) * STRATA_MFLASHKV_BLOCK_TOKENS,
                        STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
        } else {
            std::memset(ks + so, 0, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
            std::memset(vs + so, 0, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
        }
    }
}

void mfk_lru_remove(StrataMFlashKvPool* p, uint32_t phys) {
    MFlashPhysFrame& f = p->frames[phys];
    const uint32_t pr = f.lru_prev;
    const uint32_t nx = f.lru_next;
    if (pr != kMFlashInvalidId) p->frames[pr].lru_next = nx;
    else if (p->lru_head == phys) p->lru_head = nx;
    if (nx != kMFlashInvalidId) p->frames[nx].lru_prev = pr;
    else if (p->lru_tail == phys) p->lru_tail = pr;
    f.lru_prev = kMFlashInvalidId;
    f.lru_next = kMFlashInvalidId;
}

void mfk_lru_push_head(StrataMFlashKvPool* p, uint32_t phys) {
    MFlashPhysFrame& f = p->frames[phys];
    f.lru_prev = kMFlashInvalidId;
    f.lru_next = p->lru_head;
    if (p->lru_head != kMFlashInvalidId) {
        p->frames[p->lru_head].lru_prev = phys;
    } else {
        p->lru_tail = phys;
    }
    p->lru_head = phys;
}

inline void mfk_lru_touch(StrataMFlashKvPool* p, uint32_t phys) {
    if (p->lru_head == phys) return;
    mfk_lru_remove(p, phys);
    mfk_lru_push_head(p, phys);
}

uint32_t mfk_slab_alloc_run(StrataMFlashKvPool* p, uint32_t count) {
    if (count == 0U) return 0U;
    for (size_t i = 0U; i < p->slab_free.size(); ++i) {
        if (p->slab_free[i].len >= count) {
            const uint32_t st = p->slab_free[i].start;
            if (p->slab_free[i].len == count) {
                p->slab_free.erase(p->slab_free.begin() + static_cast<ptrdiff_t>(i));
            } else {
                p->slab_free[i].start += count;
                p->slab_free[i].len   -= count;
            }
            return st;
        }
    }
    const uint32_t st = p->slab_high_water;
    p->slab_high_water += count;
    p->stats.slab_blocks_allocated = p->slab_high_water;
    return st;
}

void mfk_slab_free_slots(StrataMFlashKvPool* p, std::vector<uint32_t>& freed) {
    if (freed.empty()) return;
    std::sort(freed.begin(), freed.end());
    size_t i = 0U;
    while (i < freed.size()) {
        const uint32_t st = freed[i];
        uint32_t len = 1U;
        while (i + len < freed.size() && freed[i + len] == st + len) ++len;
        p->slab_free.push_back(MFlashSlabExtent{st, len});
        i += len;
    }
    if (p->slab_free.size() > 1U) {
        std::sort(p->slab_free.begin(), p->slab_free.end(),
                  [](const MFlashSlabExtent& a, const MFlashSlabExtent& b) { return a.start < b.start; });
        size_t w = 0U;
        for (size_t r = 0U; r < p->slab_free.size(); ++r) {
            if (w > 0U && p->slab_free[w - 1U].start + p->slab_free[w - 1U].len == p->slab_free[r].start) {
                p->slab_free[w - 1U].len += p->slab_free[r].len;
            } else {
                p->slab_free[w++] = p->slab_free[r];
            }
        }
        p->slab_free.resize(w);
    }
    while (!p->slab_free.empty() &&
           p->slab_free.back().start + p->slab_free.back().len == p->slab_high_water) {
        p->slab_high_water = p->slab_free.back().start;
        p->slab_free.pop_back();
    }
    p->stats.slab_blocks_allocated = p->slab_high_water;
}

/* Evicts up to `want` frames from the global shared pool across all slots & layers.
 * Dirty frames are flushed in ONE coalesced sequential `F_NOCACHE pwrite` per batch! */
uint32_t mfk_evict_global_locked(StrataMFlashKvPool* p, uint32_t want, bool allow_protected) {
    if (want == 0U || p->used_blocks == 0U) return 0U;

    struct Cand {
        uint32_t phys;
        uint32_t slot_id;
        uint32_t layer;
        uint32_t logical_blk;
        bool     slot_active;
        bool     dirty;
        float    importance;
        uint32_t lru_rank;
    };

    const uint32_t max_scan = allow_protected
        ? p->used_blocks
        : std::min<uint32_t>(p->used_blocks, std::max<uint32_t>(want * 6U, 512U));

    std::vector<Cand> cands;
    cands.reserve(std::min<uint32_t>(max_scan, 1024U));

    uint32_t cur  = p->lru_tail;
    uint32_t rank = 0U;
    while (cur != kMFlashInvalidId && rank < max_scan) {
        const MFlashPhysFrame& f = p->frames[cur];
        const uint32_t prev = f.lru_prev;
        ++rank;
        if (f.pin_epoch != p->cur_pin_epoch &&
            f.slot_id < p->slots.size() && p->slots[f.slot_id] != nullptr) {
            StrataMFlashKvSlot* sl = p->slots[f.slot_id];
            const uint32_t ls = f.layer;
            const uint32_t b  = f.logical_blk;
            bool is_prot = false;
            if (!allow_protected && sl->active) {
                if (b < kMFlashSinkProtect) {
                    is_prot = true;
                } else if (sl->active_newest_blk >= b &&
                           (sl->active_newest_blk - b) < kMFlashLocalProtect) {
                    is_prot = true;
                }
            }
            if (!is_prot && ls < sl->layers.size() && b < sl->max_blocks) {
                const MFlashLayerMeta& L = sl->layers[ls];
                const bool is_dirty = (L.dirty[b] != 0U) || (L.backing_kind[b] == kBackNone);
                cands.push_back(Cand{cur, f.slot_id, ls, b, sl->active, is_dirty, L.importance[b], rank});
            }
        }
        cur = prev;
    }

    if (cands.empty()) return 0U;
    const size_t take = std::min<size_t>(want, cands.size());
    auto cmp = [](const Cand& a, const Cand& b) {
        if (a.slot_active != b.slot_active) return !a.slot_active; /* idle chats first! */
        if (a.dirty != b.dirty) return !a.dirty;                   /* 0-byte clean re-evictions next! */
        if (a.importance != b.importance) return a.importance < b.importance;
        return a.lru_rank < b.lru_rank;
    };
    if (take < cands.size()) {
        std::nth_element(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(take), cands.end(), cmp);
    }

    std::vector<Cand> dirty_victims;
    dirty_victims.reserve(take);
    std::vector<uint32_t> freed_swap_slots;
    for (size_t i = 0U; i < take; ++i) {
        const Cand& c = cands[i];
        if (c.dirty) {
            dirty_victims.push_back(c);
            StrataMFlashKvSlot* sl = p->slots[c.slot_id];
            MFlashLayerMeta& L     = sl->layers[c.layer];
            if (L.backing_kind[c.logical_blk] == kBackSwap) {
                freed_swap_slots.push_back(L.nvme_slot[c.logical_blk]);
                L.backing_kind[c.logical_blk] = kBackNone;
                L.nvme_slot[c.logical_blk]    = 0U;
            }
        }
    }
    if (!freed_swap_slots.empty()) {
        mfk_slab_free_slots(p, freed_swap_slots);
    }

    /* Flush all dirty victims in coalesced sequential `F_NOCACHE pwrite` chunks (~16 GB/s)! */
    if (!dirty_victims.empty()) {
        const size_t dblk = p->disk_block_bytes;
        for (size_t base = 0U; base < dirty_victims.size(); base += kMFlashIoStageBlks) {
            const uint32_t cnt = static_cast<uint32_t>(
                std::min<size_t>(kMFlashIoStageBlks, dirty_victims.size() - base));
            for (uint32_t i = 0U; i < cnt; ++i) {
                const Cand& c = dirty_victims[base + i];
                StrataMFlashKvSlot* sl = p->slots[c.slot_id];
                MFlashLayerMeta& L     = sl->layers[c.layer];
                L.ensure_scale_cap(c.logical_blk, p->scale_elems);
                uint16_t* sc_dst = L.scales_mirror.data() + static_cast<size_t>(c.logical_blk) * p->scale_elems;
                mfk_pack_phys_frame(p, c.phys, p->io_write_stage + static_cast<size_t>(i) * dblk, sc_dst);
            }
            const uint32_t run_start = mfk_slab_alloc_run(p, cnt);
            const size_t   nbytes    = static_cast<size_t>(cnt) * dblk;
            const off_t    foff      = static_cast<off_t>(static_cast<uint64_t>(run_start) * dblk);
            const uint64_t t0        = mach_absolute_time();
            const bool     ok        = mfk_pwrite_all(p->swap_fd, p->io_write_stage, nbytes, foff);
            const double   ms        = mfk_ticks_ms(mach_absolute_time() - t0);
            if (!ok) return 0U;

            for (uint32_t i = 0U; i < cnt; ++i) {
                const Cand& c = dirty_victims[base + i];
                StrataMFlashKvSlot* sl = p->slots[c.slot_id];
                MFlashLayerMeta& L     = sl->layers[c.layer];
                L.dirty[c.logical_blk]        = 0U;
                L.backing_kind[c.logical_blk] = kBackSwap;
                L.nvme_slot[c.logical_blk]    = run_start + i;
            }
            p->stats.nvme_blocks_written += cnt;
            p->stats.nvme_bytes_written  += nbytes;
            p->stats.nvme_write_ms       += ms;
            p->stats.pwrite_batches      += 1ULL;
        }
    }

    /* Detach evicted frames from their owners and return them to the global free list */
    for (size_t i = 0U; i < take; ++i) {
        const Cand& c = cands[i];
        StrataMFlashKvSlot* sl = p->slots[c.slot_id];
        MFlashLayerMeta& L     = sl->layers[c.layer];
        uint32_t* loc          = mfk_slot_loc_row(sl, c.layer);

        if (!c.dirty) {
            p->stats.nvme_clean_evictions += 1ULL;
        }
        mfk_lru_remove(p, c.phys);
        p->frames[c.phys].slot_id     = kMFlashInvalidId;
        p->frames[c.phys].layer       = 0U;
        p->frames[c.phys].logical_blk = 0U;
        p->frames[c.phys].pin_epoch   = 0ULL;
        p->free_list.push_back(c.phys);
        if (p->used_blocks > 0U) --p->used_blocks;

        if (L.resident_count > 0U) --L.resident_count;
        L.state[c.logical_blk] = kBlkPaged;
        ++L.paged_count;
        loc[c.logical_blk]     = c.logical_blk & STRATA_MFLASHKV_LOC_IDX_MASK;
    }
    return static_cast<uint32_t>(take);
}

struct MFlashReadItem {
    StrataMFlashKvSlot* slot;
    uint32_t            layer;
    uint32_t            logical_blk;
    uint32_t            phys;
    uint64_t            file_off;
    int                 fd;
    id<MTLIOFileHandle> io_handle;
};

bool mfk_recall_items_locked(StrataMFlashKvPool* p, std::vector<MFlashReadItem>& items) {
    if (items.empty()) return true;
    std::sort(items.begin(), items.end(), [](const MFlashReadItem& a, const MFlashReadItem& b) {
        if (a.fd != b.fd) return a.fd < b.fd;
        return a.file_off < b.file_off;
    });

    const size_t dblk = p->disk_block_bytes;
    uint8_t* stage_ptr = static_cast<uint8_t*>([p->b_io_read_stage contents]);

    size_t idx = 0U;
    while (idx < items.size()) {
        /* Process one backing file handle at a time in batches of up to `kMFlashIoStageBlks` (4 MiB) */
        const int cur_fd = items[idx].fd;
        id<MTLIOFileHandle> cur_fh = items[idx].io_handle;
        size_t end = idx;
        while (end < items.size() && items[end].fd == cur_fd && (end - idx) < kMFlashIoStageBlks) {
            ++end;
        }
        const uint32_t cnt = static_cast<uint32_t>(end - idx);

        struct Run { uint32_t stage_i0; uint32_t len; uint64_t foff; };
        std::vector<Run> runs;
        runs.reserve(cnt);
        uint32_t r0 = 0U;
        while (r0 < cnt) {
            uint32_t rlen = 1U;
            while (r0 + rlen < cnt &&
                   items[idx + r0 + rlen].file_off == items[idx + r0].file_off + static_cast<uint64_t>(rlen) * dblk) {
                ++rlen;
            }
            runs.push_back(Run{r0, rlen, items[idx + r0].file_off});
            r0 += rlen;
        }

        const uint64_t t0 = mach_absolute_time();
        bool io_ok = false;
        if (p->io_queue != nil && cur_fh != nil) {
            @autoreleasepool {
                id<MTLIOCommandBuffer> icb = [p->io_queue commandBuffer];
                if (icb != nil) {
                    for (const Run& r : runs) {
                        [icb loadBuffer:p->b_io_read_stage
                                 offset:static_cast<NSUInteger>(r.stage_i0) * dblk
                                   size:static_cast<NSUInteger>(r.len) * dblk
                           sourceHandle:cur_fh
                     sourceHandleOffset:static_cast<NSUInteger>(r.foff)];
                    }
                    [icb commit];
                    [icb waitUntilCompleted];
                    if ([icb status] == MTLIOStatusComplete) {
                        io_ok = true;
                        p->stats.mtlio_read_batches += 1ULL;
                    }
                }
            }
        }
        if (!io_ok) {
            std::atomic<bool> fail{false};
            std::atomic<bool>* fptr = &fail;
            const Run* rptr = runs.data();
            if (runs.size() == 1U) {
                if (!mfk_pread_all(cur_fd, stage_ptr, static_cast<size_t>(runs[0].len) * dblk,
                                   static_cast<off_t>(runs[0].foff))) {
                    fail.store(true, std::memory_order_relaxed);
                }
            } else {
                dispatch_apply(runs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ri) {
                    const size_t nb = static_cast<size_t>(rptr[ri].len) * dblk;
                    uint8_t* dst    = stage_ptr + static_cast<size_t>(rptr[ri].stage_i0) * dblk;
                    if (!mfk_pread_all(cur_fd, dst, nb, static_cast<off_t>(rptr[ri].foff))) {
                        fptr->store(true, std::memory_order_relaxed);
                    }
                });
            }
            if (fail.load(std::memory_order_relaxed)) return false;
            p->stats.pread_fallback_batches += 1ULL;
        }
        const double ms = mfk_ticks_ms(mach_absolute_time() - t0);

        for (uint32_t i = 0U; i < cnt; ++i) {
            const MFlashReadItem& it = items[idx + i];
            MFlashLayerMeta& L       = it.slot->layers[it.layer];
            const uint16_t* sc_src   = nullptr;
            const size_t sc_off      = static_cast<size_t>(it.logical_blk) * p->scale_elems;
            if (sc_off + p->scale_elems <= L.scales_mirror.size()) {
                sc_src = L.scales_mirror.data() + sc_off;
            }
            mfk_unpack_phys_frame(p, it.phys, stage_ptr + static_cast<size_t>(i) * dblk, sc_src);
        }

        p->stats.nvme_blocks_recalled += cnt;
        p->stats.nvme_bytes_read      += static_cast<uint64_t>(cnt) * dblk;
        p->stats.nvme_read_ms         += ms;
        idx = end;
    }
    return true;
}

void mfk_release_slot_blocks_locked(StrataMFlashKvSlot* s, uint32_t ls, uint32_t first_blk, uint32_t end_blk) {
    StrataMFlashKvPool* p = s->pool;
    MFlashLayerMeta& L    = s->layers[ls];
    uint32_t* loc         = mfk_slot_loc_row(s, ls);
    std::vector<uint32_t> freed_swap;
    const uint32_t lim = std::min<uint32_t>(std::min<uint32_t>(end_blk, s->max_blocks), L.high_water_blk);
    for (uint32_t b = first_blk; b < lim; ++b) {
        const uint8_t st = L.state[b];
        if (st == kBlkResident) {
            const uint32_t phys = loc[b] & STRATA_MFLASHKV_LOC_IDX_MASK;
            if (phys < p->total_blocks && p->frames[phys].slot_id == s->slot_id &&
                p->frames[phys].layer == ls && p->frames[phys].logical_blk == b) {
                mfk_lru_remove(p, phys);
                p->frames[phys].slot_id     = kMFlashInvalidId;
                p->frames[phys].layer       = 0U;
                p->frames[phys].logical_blk = 0U;
                p->frames[phys].pin_epoch   = 0ULL;
                p->free_list.push_back(phys);
                if (p->used_blocks > 0U) --p->used_blocks;
            }
            if (L.resident_count > 0U) --L.resident_count;
        } else if (st == kBlkPaged) {
            if (L.paged_count > 0U) --L.paged_count;
        }
        if (L.backing_kind[b] == kBackSwap) {
            freed_swap.push_back(L.nvme_slot[b]);
        }
        L.state[b]        = kBlkUnalloc;
        L.dirty[b]        = 0U;
        L.backing_kind[b] = kBackNone;
        L.nvme_slot[b]    = 0U;
        L.importance[b]   = 0.0f;
        L.pf_epoch[b]     = 0U;
        loc[b]            = 0U;
    }
    if (!freed_swap.empty()) {
        mfk_slab_free_slots(p, freed_swap);
    }
    if (end_blk >= L.high_water_blk && first_blk < L.high_water_blk) {
        L.high_water_blk = first_blk;
    }
}

void mfk_bump_mark_epoch(StrataMFlashKvPool* p) {
    if (++p->cur_mark_epoch == 0ULL) {
        for (StrataMFlashKvSlot* sl : p->slots) {
            if (!sl) continue;
            for (auto& L : sl->layers) std::fill(L.mark_epoch.begin(), L.mark_epoch.end(), 0ULL);
        }
        p->cur_mark_epoch = 1ULL;
    }
}

void mfk_bump_pin_epoch(StrataMFlashKvPool* p) {
    if (++p->cur_pin_epoch == 0ULL) {
        for (auto& f : p->frames) f.pin_epoch = 0ULL;
        p->cur_pin_epoch = 1ULL;
    }
}

int mfk_ensure_batch_locked(
    StrataMFlashKvPool*         p,
    const StrataMFlashBlockReq* reqs,
    uint32_t                    num_reqs
) {
    if (!p || !reqs || num_reqs == 0U) return 0;
    mfk_bump_pin_epoch(p);
    mfk_bump_mark_epoch(p);
    const uint64_t pin_ep  = p->cur_pin_epoch;
    const uint64_t mark_ep = p->cur_mark_epoch;

    struct MissingEntry {
        StrataMFlashKvSlot* slot;
        uint32_t            layer;
        uint32_t            logical_blk;
        bool                mark_dirty;
        bool                exact_check;
        bool                is_ane_pf;
        uint32_t            step_epoch;
    };
    std::vector<MissingEntry> missing;
    missing.reserve(1024U);

    for (uint32_t ri = 0U; ri < num_reqs; ++ri) {
        const StrataMFlashBlockReq& req = reqs[ri];
        StrataMFlashKvSlot* sl = req.slot;
        if (!sl || sl->pool != p || req.layer >= p->paged_layers) return -1;
        if (req.newest_blk > sl->active_newest_blk || sl->active) {
            sl->active_newest_blk = req.newest_blk;
        }
        MFlashLayerMeta& L = sl->layers[req.layer];
        uint32_t* loc      = mfk_slot_loc_row(sl, req.layer);

        for (uint32_t i = 0U; i < req.num_blocks; ++i) {
            const uint32_t b = req.blocks[i];
            if (b >= sl->max_blocks) continue;
            if (L.state[b] == kBlkResident) {
                const uint32_t phys = loc[b] & STRATA_MFLASHKV_LOC_IDX_MASK;
                if (phys < p->total_blocks) {
                    p->frames[phys].pin_epoch = pin_ep;
                    mfk_lru_touch(p, phys);
                }
                if (req.exact_check && L.pf_epoch[b] == req.step_epoch && req.step_epoch != 0U) {
                    p->stats.ane_prefetch_hits += 1ULL;
                    L.pf_epoch[b] = 0U;
                }
                if (req.mark_dirty) {
                    if (L.backing_kind[b] == kBackSwap) {
                        std::vector<uint32_t> f1 = {L.nvme_slot[b]};
                        mfk_slab_free_slots(p, f1);
                    }
                    L.dirty[b]        = 1U;
                    L.backing_kind[b] = kBackNone;
                    L.nvme_slot[b]    = 0U;
                }
            } else {
                if (L.mark_epoch[b] == mark_ep) {
                    if (req.mark_dirty) {
                        for (auto& m : missing) {
                            if (m.slot == sl && m.layer == req.layer && m.logical_blk == b) {
                                m.mark_dirty = true;
                                break;
                            }
                        }
                    }
                    continue;
                }
                L.mark_epoch[b] = mark_ep;
                missing.push_back(MissingEntry{
                    sl, req.layer, b, req.mark_dirty, req.exact_check, req.is_ane_prefetch, req.step_epoch
                });
            }
        }
    }

    if (missing.empty()) return 0;

    if (missing.size() > p->free_list.size()) {
        uint32_t want = static_cast<uint32_t>(missing.size() - p->free_list.size());
        const uint32_t headroom = (p->total_blocks >= 2048U) ? 64U : 0U;
        const uint32_t got0 = mfk_evict_global_locked(p, want + headroom, /*allow_protected=*/false);
        want = (got0 >= want) ? 0U : (want - got0);
        if (want > 0U) {
            const uint32_t got1 = mfk_evict_global_locked(p, want, /*allow_protected=*/true);
            want = (got1 >= want) ? 0U : (want - got1);
        }
        if (want > 0U || missing.size() > p->free_list.size()) {
            return -2; /* Global pool too small to hold pinned working set simultaneously */
        }
    }

    std::vector<MFlashReadItem> to_read;
    to_read.reserve(missing.size());
    uint64_t sync_recalls = 0ULL;
    uint64_t ane_issued   = 0ULL;

    for (const MissingEntry& m : missing) {
        const uint32_t phys = p->free_list.back();
        p->free_list.pop_back();
        ++p->used_blocks;

        MFlashPhysFrame& f = p->frames[phys];
        f.slot_id     = m.slot->slot_id;
        f.layer       = static_cast<uint16_t>(m.layer);
        f.logical_blk = m.logical_blk;
        f.pin_epoch   = pin_ep;
        mfk_lru_push_head(p, phys);

        MFlashLayerMeta& L = m.slot->layers[m.layer];
        uint32_t* loc      = mfk_slot_loc_row(m.slot, m.layer);

        const uint8_t prev_st = L.state[m.logical_blk];
        if (prev_st == kBlkPaged) {
            if (L.paged_count > 0U) --L.paged_count;
            if (L.backing_kind[m.logical_blk] == kBackSwap) {
                to_read.push_back(MFlashReadItem{
                    m.slot, m.layer, m.logical_blk, phys,
                    static_cast<uint64_t>(L.nvme_slot[m.logical_blk]) * p->disk_block_bytes,
                    p->swap_fd, p->swap_io_handle
                });
                if (m.exact_check) ++sync_recalls;
                if (m.is_ane_pf) { ++ane_issued; L.pf_epoch[m.logical_blk] = m.step_epoch; }
            } else if (L.backing_kind[m.logical_blk] == kBackCold && m.slot->cold_backing) {
                const auto& cb = m.slot->cold_backing;
                to_read.push_back(MFlashReadItem{
                    m.slot, m.layer, m.logical_blk, phys,
                    cb->kv_data_off + static_cast<uint64_t>(L.nvme_slot[m.logical_blk]) * cb->disk_blk_bytes,
                    cb->fd, cb->io_handle
                });
                if (m.exact_check) ++sync_recalls;
                if (m.is_ane_pf) { ++ane_issued; L.pf_epoch[m.logical_blk] = m.step_epoch; }
            } else {
                mfk_zero_phys_frame(p, phys);
                L.dirty[m.logical_blk] = 1U;
            }
        } else {
            mfk_zero_phys_frame(p, phys);
            L.dirty[m.logical_blk]        = 1U;
            L.backing_kind[m.logical_blk] = kBackNone;
            L.nvme_slot[m.logical_blk]    = 0U;
        }

        if (m.mark_dirty) {
            /* Mark dirty AFTER queueing any read of a partially-filled block (CoW on swap/cold backing!) */
            if (L.backing_kind[m.logical_blk] == kBackSwap && prev_st != kBlkPaged) {
                std::vector<uint32_t> f1 = {L.nvme_slot[m.logical_blk]};
                mfk_slab_free_slots(p, f1);
            }
            L.dirty[m.logical_blk] = 1U;
        }

        L.state[m.logical_blk] = kBlkResident;
        ++L.resident_count;
        if (m.logical_blk + 1U > L.high_water_blk) L.high_water_blk = m.logical_blk + 1U;
        loc[m.logical_blk] = STRATA_MFLASHKV_LOC_UMA_BIT | phys;
    }

    if (!to_read.empty()) {
        if (!mfk_recall_items_locked(p, to_read)) return -3;
        /* Now that any dirty partial-tail reads finished, detach old backing slots for CoW! */
        std::vector<uint32_t> cow_free;
        for (const MissingEntry& m : missing) {
            if (!m.mark_dirty) continue;
            MFlashLayerMeta& L = m.slot->layers[m.layer];
            if (L.backing_kind[m.logical_blk] == kBackSwap) {
                cow_free.push_back(L.nvme_slot[m.logical_blk]);
            }
            L.backing_kind[m.logical_blk] = kBackNone;
            L.nvme_slot[m.logical_blk]    = 0U;
        }
        if (!cow_free.empty()) mfk_slab_free_slots(p, cow_free);
    }

    p->stats.sync_recalls        += sync_recalls;
    p->stats.ane_prefetch_issued += ane_issued;
    return 0;
}

} // namespace

extern "C" {

StrataMFlashKvPool* strata_mflashkv_pool_create(void* mtl_device, const StrataMFlashKvConfig* cfg) {
    if (!mtl_device || !cfg) return nullptr;
    if (cfg->n_kv_heads == 0U || cfg->head_dim == 0U || cfg->paged_layers == 0U ||
        cfg->paged_layers > STRATA_MFLASHKV_MAX_LAYERS) {
        return nullptr;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
        auto* p = new StrataMFlashKvPool();
        p->device           = dev;
        p->n_kv             = cfg->n_kv_heads;
        p->head_dim         = cfg->head_dim;
        p->paged_layers     = cfg->paged_layers;
        p->max_blocks_cfg   = cfg->max_blocks_per_slot;
        p->chunk_bytes      = STRATA_MFLASHKV_BLOCK_TOKENS * p->head_dim; /* int8_t */
        p->data_block_bytes = 2U * p->n_kv * p->chunk_bytes;
        p->disk_block_bytes = static_cast<uint32_t>(mfk_align_up(p->data_block_bytes, STRATA_MFLASHKV_DISK_ALIGN));
        p->scale_elems      = 2U * p->n_kv * STRATA_MFLASHKV_BLOCK_TOKENS;

        const uint64_t bytes_per_blk =
            static_cast<uint64_t>(p->data_block_bytes) +
            static_cast<uint64_t>(p->scale_elems) * sizeof(uint16_t);
        const uint64_t req_bytes = (cfg->pool_bytes > 0ULL)
            ? cfg->pool_bytes
            : (static_cast<uint64_t>(STRATA_MFLASHKV_DEFAULT_POOL_MIB) << 20);
        uint32_t g_blks = static_cast<uint32_t>(req_bytes / bytes_per_blk);
        g_blks = (g_blks / 64U) * 64U;
        if (g_blks < STRATA_MFLASHKV_MIN_POOL_BLOCKS) {
            g_blks = STRATA_MFLASHKV_MIN_POOL_BLOCKS;
        }

        p->total_blocks = g_blks;
        p->pool_tokens  = g_blks * STRATA_MFLASHKV_BLOCK_TOKENS;

        const size_t kv_bytes = static_cast<size_t>(p->n_kv) * p->pool_tokens * p->head_dim;
        const size_t sc_bytes = static_cast<size_t>(p->n_kv) * p->pool_tokens * sizeof(uint16_t);
        const size_t st_bytes = static_cast<size_t>(kMFlashIoStageBlks) * p->disk_block_bytes;

        p->b_k_q8          = mfk_alloc_shared_prefaulted(dev, kv_bytes);
        p->b_v_q8          = mfk_alloc_shared_prefaulted(dev, kv_bytes);
        p->b_k_scales      = mfk_alloc_shared_prefaulted(dev, sc_bytes);
        p->b_v_scales      = mfk_alloc_shared_prefaulted(dev, sc_bytes);
        p->b_io_read_stage = mfk_alloc_shared_prefaulted(dev, st_bytes);

        void* raw_w = nullptr;
        if (posix_memalign(&raw_w, 16384U, st_bytes) == 0 && raw_w) {
            std::memset(raw_w, 0, st_bytes);
            p->io_write_stage = static_cast<uint8_t*>(raw_w);
        }

        if (!p->b_k_q8 || !p->b_v_q8 || !p->b_k_scales || !p->b_v_scales ||
            !p->b_io_read_stage || !p->io_write_stage) {
            strata_mflashkv_pool_destroy(p);
            return nullptr;
        }
        p->pool_bytes = [p->b_k_q8 length] + [p->b_v_q8 length] +
                        [p->b_k_scales length] + [p->b_v_scales length] +
                        [p->b_io_read_stage length];

        p->storage_dir = (cfg->storage_dir && cfg->storage_dir[0] != '\0')
            ? std::string(cfg->storage_dir) : mfk_default_dir();
        if (!mfk_mkdir_p(p->storage_dir)) {
            strata_mflashkv_pool_destroy(p);
            return nullptr;
        }
        mfk_cleanup_stale_swaps(p->storage_dir);

        static std::atomic<uint64_t> s_swap_nonce{1ULL};
        const uint64_t nonce = s_swap_nonce.fetch_add(1ULL, std::memory_order_relaxed);
        p->swap_path = p->storage_dir + "/mflashkv_swap_" +
                       std::to_string(static_cast<long>(::getpid())) + "_" +
                       std::to_string(nonce) + ".bin";
        p->swap_fd = ::open(p->swap_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
        if (p->swap_fd < 0) {
            std::fprintf(stderr, "[mflashkv] failed to open swap slab `%s` (errno=%d)\n",
                         p->swap_path.c_str(), errno);
            strata_mflashkv_pool_destroy(p);
            return nullptr;
        }
        (void)fcntl(p->swap_fd, F_NOCACHE, 1);

        /* Pre-seed 1 block so MTLIOFileHandle opens cleanly against a non-empty file */
        (void)mfk_pwrite_all(p->swap_fd, p->io_write_stage, p->disk_block_bytes, 0);

        NSError* io_err = nil;
        MTLIOCommandQueueDescriptor* iod = [[MTLIOCommandQueueDescriptor alloc] init];
        iod.type                  = MTLIOCommandQueueTypeConcurrent;
        iod.priority              = MTLIOPriorityHigh;
        iod.maxCommandBufferCount = 64;
        p->io_queue = [dev newIOCommandQueueWithDescriptor:iod error:&io_err];
        if (p->io_queue != nil) {
            NSURL* swap_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:p->swap_path.c_str()]];
            p->swap_io_handle = [dev newIOFileHandleWithURL:swap_url error:&io_err];
        }

        p->frames.resize(p->total_blocks);
        p->free_list.resize(p->total_blocks);
        for (uint32_t i = 0U; i < p->total_blocks; ++i) {
            p->free_list[i] = p->total_blocks - 1U - i;
        }

        p->stats.pool_bytes   = p->pool_bytes;
        p->stats.total_blocks = p->total_blocks;
        p->stats.mtlio_active = (p->io_queue != nil && p->swap_io_handle != nil) ? 1U : 0U;
        std::snprintf(p->stats.swap_path, sizeof(p->stats.swap_path), "%s", p->swap_path.c_str());
        return p;
    }
}

void strata_mflashkv_pool_destroy(StrataMFlashKvPool* pool) {
    if (!pool) return;
    @autoreleasepool {
        {
            std::lock_guard<std::mutex> lk(pool->mtx);
            for (StrataMFlashKvSlot* sl : pool->slots) {
                if (sl) {
                    sl->pool = nullptr;
                    sl->cold_backing.reset();
                }
            }
            pool->slots.clear();
            pool->swap_io_handle = nil;
            pool->io_queue       = nil;
            pool->b_k_q8         = nil;
            pool->b_v_q8         = nil;
            pool->b_k_scales     = nil;
            pool->b_v_scales     = nil;
            pool->b_io_read_stage = nil;
            if (pool->io_write_stage) {
                free(pool->io_write_stage);
                pool->io_write_stage = nullptr;
            }
            if (pool->swap_fd >= 0) {
                ::close(pool->swap_fd);
                pool->swap_fd = -1;
            }
            if (!pool->swap_path.empty()) {
                (void)::unlink(pool->swap_path.c_str());
            }
        }
        delete pool;
    }
}

void*    strata_mflashkv_pool_k_q8_buf(const StrataMFlashKvPool* p)     { return p ? (__bridge void*)p->b_k_q8 : nullptr; }
void*    strata_mflashkv_pool_v_q8_buf(const StrataMFlashKvPool* p)     { return p ? (__bridge void*)p->b_v_q8 : nullptr; }
void*    strata_mflashkv_pool_k_scales_buf(const StrataMFlashKvPool* p) { return p ? (__bridge void*)p->b_k_scales : nullptr; }
void*    strata_mflashkv_pool_v_scales_buf(const StrataMFlashKvPool* p) { return p ? (__bridge void*)p->b_v_scales : nullptr; }
uint32_t strata_mflashkv_pool_stride_tokens(const StrataMFlashKvPool* p){ return p ? p->pool_tokens : 0U; }
uint32_t strata_mflashkv_pool_total_blocks(const StrataMFlashKvPool* p) { return p ? p->total_blocks : 0U; }
uint64_t strata_mflashkv_pool_bytes(const StrataMFlashKvPool* p)        { return p ? p->pool_bytes : 0ULL; }
uint32_t strata_mflashkv_pool_disk_block_bytes(const StrataMFlashKvPool* p) { return p ? p->disk_block_bytes : 0U; }

void strata_mflashkv_pool_get_stats(const StrataMFlashKvPool* p, StrataMFlashKvStats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!p) return;
    std::lock_guard<std::mutex> lk(p->mtx);
    *out = p->stats;
    out->pool_bytes   = p->pool_bytes;
    out->total_blocks = p->total_blocks;
    out->used_blocks  = p->used_blocks;
    out->active_slots = p->active_slots;
    uint32_t paged = 0U;
    for (const StrataMFlashKvSlot* sl : p->slots) {
        if (!sl) continue;
        for (const auto& L : sl->layers) paged += L.paged_count;
    }
    out->paged_out_blocks = paged;
}

void strata_mflashkv_pool_reset_stats(StrataMFlashKvPool* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(p->mtx);
    const uint64_t pb = p->stats.pool_bytes;
    const uint32_t tb = p->stats.total_blocks;
    const uint32_t ma = p->stats.mtlio_active;
    const uint32_t sb = p->stats.slab_blocks_allocated;
    char sp[256];
    std::memcpy(sp, p->stats.swap_path, sizeof(sp));
    std::memset(&p->stats, 0, sizeof(p->stats));
    p->stats.pool_bytes            = pb;
    p->stats.total_blocks          = tb;
    p->stats.mtlio_active          = ma;
    p->stats.slab_blocks_allocated = sb;
    std::memcpy(p->stats.swap_path, sp, sizeof(sp));
}

StrataMFlashKvSlot* strata_mflashkv_slot_attach(
    StrataMFlashKvPool* pool,
    void*               block_loc_mtl_buf,
    uint32_t            max_blocks
) {
    if (!pool || !block_loc_mtl_buf || max_blocks == 0U) return nullptr;
    std::lock_guard<std::mutex> lk(pool->mtx);
    auto* s = new StrataMFlashKvSlot();
    s->pool        = pool;
    s->b_block_loc = (__bridge id<MTLBuffer>)block_loc_mtl_buf;
    s->max_blocks  = max_blocks;
    s->active      = true;
    s->layers.resize(pool->paged_layers);
    for (auto& L : s->layers) {
        L.state.assign(max_blocks, kBlkUnalloc);
        L.dirty.assign(max_blocks, 0U);
        L.backing_kind.assign(max_blocks, kBackNone);
        L.nvme_slot.assign(max_blocks, 0U);
        L.importance.assign(max_blocks, 0.0f);
        L.pf_epoch.assign(max_blocks, 0U);
        L.mark_epoch.assign(max_blocks, 0ULL);
    }
    std::memset([s->b_block_loc contents], 0,
                static_cast<size_t>(pool->paged_layers) * max_blocks * sizeof(uint32_t));

    uint32_t sid = kMFlashInvalidId;
    for (uint32_t i = 0U; i < pool->slots.size(); ++i) {
        if (pool->slots[i] == nullptr) { sid = i; pool->slots[i] = s; break; }
    }
    if (sid == kMFlashInvalidId) {
        sid = static_cast<uint32_t>(pool->slots.size());
        pool->slots.push_back(s);
    }
    s->slot_id = sid;
    ++pool->active_slots;
    return s;
}

void strata_mflashkv_slot_detach(StrataMFlashKvSlot* slot) {
    if (!slot) return;
    if (StrataMFlashKvPool* p = slot->pool) {
        std::lock_guard<std::mutex> lk(p->mtx);
        for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
            mfk_release_slot_blocks_locked(slot, ls, 0U, slot->max_blocks);
        }
        if (slot->slot_id < p->slots.size() && p->slots[slot->slot_id] == slot) {
            p->slots[slot->slot_id] = nullptr;
        }
        if (p->active_slots > 0U) --p->active_slots;
    }
    slot->cold_backing.reset();
    slot->b_block_loc = nil;
    delete slot;
}

void strata_mflashkv_slot_reset(StrataMFlashKvSlot* slot) {
    if (!slot || !slot->pool) return;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    for (uint32_t ls = 0U; ls < slot->pool->paged_layers; ++ls) {
        mfk_release_slot_blocks_locked(slot, ls, 0U, slot->max_blocks);
        slot->layers[ls].has_thresh  = false;
        slot->layers[ls].last_thresh = 0.0f;
    }
    slot->active_newest_blk = 0U;
    slot->cold_backing.reset();
}

void strata_mflashkv_slot_rewind(StrataMFlashKvSlot* slot, uint32_t seq_pos) {
    if (!slot || !slot->pool) return;
    StrataMFlashKvPool* p = slot->pool;
    std::lock_guard<std::mutex> lk(p->mtx);
    const uint32_t first_dead = (seq_pos + STRATA_MFLASHKV_BLOCK_TOKENS - 1U) / STRATA_MFLASHKV_BLOCK_TOKENS;
    const uint32_t newest_blk = (seq_pos > 0U) ? ((seq_pos - 1U) / STRATA_MFLASHKV_BLOCK_TOKENS) : 0U;
    for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
        mfk_release_slot_blocks_locked(slot, ls, first_dead, slot->max_blocks);
        slot->layers[ls].has_thresh = false;
    }
    /* Recall boundary partial block into UMA & mark dirty (CoW) so subsequent appends write cleanly */
    if ((seq_pos % STRATA_MFLASHKV_BLOCK_TOKENS) != 0U) {
        const uint32_t bb = seq_pos / STRATA_MFLASHKV_BLOCK_TOKENS;
        if (bb < slot->max_blocks) {
            std::vector<StrataMFlashBlockReq> reqs;
            reqs.reserve(p->paged_layers);
            for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
                if (slot->layers[ls].state[bb] != kBlkUnalloc) {
                    reqs.push_back(StrataMFlashBlockReq{slot, ls, &bb, 1U, newest_blk, true, false, false, 0U});
                }
            }
            if (!reqs.empty()) {
                (void)mfk_ensure_batch_locked(p, reqs.data(), static_cast<uint32_t>(reqs.size()));
            }
        }
    }
    slot->active_newest_blk = newest_blk;
}

void strata_mflashkv_slot_set_active(StrataMFlashKvSlot* slot, bool active, uint32_t newest_blk) {
    if (!slot || !slot->pool) return;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    slot->active            = active;
    slot->active_newest_blk = newest_blk;
}

uint32_t strata_mflashkv_slot_id(const StrataMFlashKvSlot* slot) {
    return slot ? slot->slot_id : kMFlashInvalidId;
}

uint32_t strata_mflashkv_slot_layer_paged_count(const StrataMFlashKvSlot* slot, uint32_t layer) {
    if (!slot || !slot->pool || layer >= slot->layers.size()) return 0U;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    return slot->layers[layer].paged_count;
}

uint32_t strata_mflashkv_slot_layer_resident_count(const StrataMFlashKvSlot* slot, uint32_t layer) {
    if (!slot || !slot->pool || layer >= slot->layers.size()) return 0U;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    return slot->layers[layer].resident_count;
}

uint32_t strata_mflashkv_slot_total_paged_count(const StrataMFlashKvSlot* slot) {
    if (!slot || !slot->pool) return 0U;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    uint32_t s = 0U;
    for (const auto& L : slot->layers) s += L.paged_count;
    return s;
}

uint32_t strata_mflashkv_slot_total_resident_count(const StrataMFlashKvSlot* slot) {
    if (!slot || !slot->pool) return 0U;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    uint32_t s = 0U;
    for (const auto& L : slot->layers) s += L.resident_count;
    return s;
}

float* strata_mflashkv_slot_layer_importance(StrataMFlashKvSlot* slot, uint32_t layer, uint32_t* len_out) {
    if (len_out) *len_out = 0U;
    if (!slot || layer >= slot->layers.size()) return nullptr;
    if (len_out) *len_out = static_cast<uint32_t>(slot->layers[layer].importance.size());
    return slot->layers[layer].importance.data();
}

void strata_mflashkv_slot_set_thresh(StrataMFlashKvSlot* slot, uint32_t layer, float thresh, bool valid) {
    if (!slot || !slot->pool || layer >= slot->layers.size()) return;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    slot->layers[layer].last_thresh = thresh;
    slot->layers[layer].has_thresh  = valid;
}

bool strata_mflashkv_slot_get_thresh(const StrataMFlashKvSlot* slot, uint32_t layer, float* thresh_out) {
    if (!slot || !slot->pool || layer >= slot->layers.size()) return false;
    std::lock_guard<std::mutex> lk(slot->pool->mtx);
    if (!slot->layers[layer].has_thresh) return false;
    if (thresh_out) *thresh_out = slot->layers[layer].last_thresh;
    return true;
}

bool strata_mflashkv_layer_fast_resident_ok(
    const StrataMFlashKvPool*  pool,
    StrataMFlashKvSlot* const* slots,
    const uint32_t*            pos_starts,
    const uint32_t*            row_counts,
    uint32_t                   num_slots,
    uint32_t                   layer
) {
    if (!pool || !slots || !pos_starts || !row_counts || num_slots == 0U || layer >= pool->paged_layers) {
        return false;
    }
    std::lock_guard<std::mutex> lk(pool->mtx);
    uint32_t need_new = 0U;
    for (uint32_t i = 0U; i < num_slots; ++i) {
        const StrataMFlashKvSlot* sl = slots[i];
        if (!sl || sl->pool != pool || row_counts[i] == 0U) return false;
        const MFlashLayerMeta& L = sl->layers[layer];
        if (L.paged_count > 0U) return false;
        const uint32_t b0 = pos_starts[i] / STRATA_MFLASHKV_BLOCK_TOKENS;
        const uint32_t b1 = (pos_starts[i] + row_counts[i] - 1U) / STRATA_MFLASHKV_BLOCK_TOKENS;
        if (b1 >= sl->max_blocks) return false;
        for (uint32_t b = b0; b <= b1; ++b) {
            if (L.state[b] != kBlkResident) ++need_new;
        }
    }
    return need_new <= pool->free_list.size();
}

int strata_mflashkv_ensure_batch(
    StrataMFlashKvPool*         pool,
    const StrataMFlashBlockReq* reqs,
    uint32_t                    num_reqs
) {
    if (!pool) return -1;
    std::lock_guard<std::mutex> lk(pool->mtx);
    return mfk_ensure_batch_locked(pool, reqs, num_reqs);
}

int strata_mflashkv_alloc_write_ranges(
    StrataMFlashKvPool*        pool,
    StrataMFlashKvSlot* const* slots,
    const uint32_t*            pos_starts,
    const uint32_t*            row_counts,
    uint32_t                   num_slots,
    uint32_t                   layer
) {
    if (!pool || !slots || !pos_starts || !row_counts || num_slots == 0U || layer >= pool->paged_layers) {
        return -1;
    }
    std::vector<std::vector<uint32_t>> blk_lists(num_slots);
    std::vector<StrataMFlashBlockReq>  reqs(num_slots);
    for (uint32_t i = 0U; i < num_slots; ++i) {
        StrataMFlashKvSlot* sl = slots[i];
        if (!sl || sl->pool != pool || row_counts[i] == 0U) return -1;
        const uint32_t b0 = pos_starts[i] / STRATA_MFLASHKV_BLOCK_TOKENS;
        const uint32_t b1 = std::min<uint32_t>(
            sl->max_blocks - 1U, (pos_starts[i] + row_counts[i] - 1U) / STRATA_MFLASHKV_BLOCK_TOKENS);
        /* For non-sparse (dense) launches where all prior blocks [0..b1] are needed by dense attention,
         * callers ensure full `[0..b1]` when `paged_count > 0`; otherwise just `[b0..b1]`! */
        const uint32_t req_start = (strata_mflashkv_slot_layer_paged_count(sl, layer) > 0U &&
                                    (b1 + 1U) <= (pool->total_blocks / std::max<uint32_t>(1U, num_slots)))
            ? 0U : b0;
        blk_lists[i].reserve(b1 - req_start + 1U);
        for (uint32_t b = req_start; b <= b1; ++b) blk_lists[i].push_back(b);
        /* Split non-write prior blocks vs write blocks so prior clean blocks aren't dirtied unnecessarily */
        reqs[i] = StrataMFlashBlockReq{
            sl, layer, blk_lists[i].data(), static_cast<uint32_t>(blk_lists[i].size()),
            b1, /*mark_dirty=*/false, false, false, 0U
        };
    }
    std::lock_guard<std::mutex> lk(pool->mtx);
    int rc = mfk_ensure_batch_locked(pool, reqs.data(), num_slots);
    if (rc != 0) return rc;
    /* Mark ONLY the actual write target range `[b0..b1]` dirty (and release stale swap slots for CoW)! */
    std::vector<uint32_t> cow_free;
    for (uint32_t i = 0U; i < num_slots; ++i) {
        StrataMFlashKvSlot* sl = slots[i];
        MFlashLayerMeta& L     = sl->layers[layer];
        const uint32_t b0 = pos_starts[i] / STRATA_MFLASHKV_BLOCK_TOKENS;
        const uint32_t b1 = std::min<uint32_t>(
            sl->max_blocks - 1U, (pos_starts[i] + row_counts[i] - 1U) / STRATA_MFLASHKV_BLOCK_TOKENS);
        for (uint32_t b = b0; b <= b1; ++b) {
            if (L.backing_kind[b] == kBackSwap) cow_free.push_back(L.nvme_slot[b]);
            L.dirty[b]        = 1U;
            L.backing_kind[b] = kBackNone;
            L.nvme_slot[b]    = 0U;
        }
    }
    if (!cow_free.empty()) mfk_slab_free_slots(pool, cow_free);
    return 0;
}

int strata_mflashkv_read_logical_block(
    StrataMFlashKvSlot* slot,
    uint32_t            layer,
    uint32_t            logical_blk,
    uint8_t*            data_out,
    uint16_t*           scales_out
) {
    if (!slot || !slot->pool || !data_out || !scales_out ||
        layer >= slot->pool->paged_layers || logical_blk >= slot->max_blocks) {
        return -1;
    }
    StrataMFlashKvPool* p = slot->pool;
    std::lock_guard<std::mutex> lk(p->mtx);
    const MFlashLayerMeta& L = slot->layers[layer];
    const uint32_t* loc      = mfk_slot_loc_row(slot, layer);
    if (L.state[logical_blk] == kBlkResident) {
        const uint32_t phys = loc[logical_blk] & STRATA_MFLASHKV_LOC_IDX_MASK;
        mfk_pack_phys_frame(p, phys, data_out, scales_out);
        return 0;
    }
    if (L.state[logical_blk] == kBlkPaged) {
        const size_t sc_off = static_cast<size_t>(logical_blk) * p->scale_elems;
        if (sc_off + p->scale_elems <= L.scales_mirror.size()) {
            std::memcpy(scales_out, L.scales_mirror.data() + sc_off, p->scale_elems * sizeof(uint16_t));
        } else {
            std::memset(scales_out, 0, p->scale_elems * sizeof(uint16_t));
        }
        if (L.backing_kind[logical_blk] == kBackSwap) {
            const off_t off = static_cast<off_t>(static_cast<uint64_t>(L.nvme_slot[logical_blk]) * p->disk_block_bytes);
            if (!mfk_pread_all(p->swap_fd, data_out, p->disk_block_bytes, off)) return -2;
            return 0;
        }
        if (L.backing_kind[logical_blk] == kBackCold && slot->cold_backing) {
            const auto& cb = slot->cold_backing;
            const off_t off = static_cast<off_t>(
                cb->kv_data_off + static_cast<uint64_t>(L.nvme_slot[logical_blk]) * cb->disk_blk_bytes);
            if (!mfk_pread_all(cb->fd, data_out, cb->disk_blk_bytes, off)) return -2;
            return 0;
        }
    }
    std::memset(data_out, 0, p->disk_block_bytes);
    std::memset(scales_out, 0, p->scale_elems * sizeof(uint16_t));
    return 0;
}

int strata_mflashkv_write_logical_block_paged(
    StrataMFlashKvSlot* slot,
    uint32_t            layer,
    uint32_t            logical_blk,
    const uint8_t*      data_in,
    const uint16_t*     scales_in,
    bool                keep_resident
) {
    if (!slot || !slot->pool || !data_in || !scales_in ||
        layer >= slot->pool->paged_layers || logical_blk >= slot->max_blocks) {
        return -1;
    }
    StrataMFlashKvPool* p = slot->pool;
    std::lock_guard<std::mutex> lk(p->mtx);
    MFlashLayerMeta& L = slot->layers[layer];
    L.ensure_scale_cap(logical_blk, p->scale_elems);
    std::memcpy(L.scales_mirror.data() + static_cast<size_t>(logical_blk) * p->scale_elems,
                scales_in, p->scale_elems * sizeof(uint16_t));

    if (keep_resident && !p->free_list.empty()) {
        StrataMFlashBlockReq req{slot, layer, &logical_blk, 1U, logical_blk, true, false, false, 0U};
        if (mfk_ensure_batch_locked(p, &req, 1U) == 0) {
            const uint32_t phys = mfk_slot_loc_row(slot, layer)[logical_blk] & STRATA_MFLASHKV_LOC_IDX_MASK;
            mfk_unpack_phys_frame(p, phys, data_in, scales_in);
            return 0;
        }
    }
    /* Write directly to swap slab as clean paged block */
    if (L.state[logical_blk] == kBlkResident) {
        mfk_release_slot_blocks_locked(slot, layer, logical_blk, logical_blk + 1U);
    }
    const uint32_t sslot = mfk_slab_alloc_run(p, 1U);
    const off_t foff     = static_cast<off_t>(static_cast<uint64_t>(sslot) * p->disk_block_bytes);
    if (!mfk_pwrite_all(p->swap_fd, data_in, p->disk_block_bytes, foff)) return -2;
    L.state[logical_blk]        = kBlkPaged;
    L.dirty[logical_blk]        = 0U;
    L.backing_kind[logical_blk] = kBackSwap;
    L.nvme_slot[logical_blk]    = sslot;
    ++L.paged_count;
    if (logical_blk + 1U > L.high_water_blk) L.high_water_blk = logical_blk + 1U;
    mfk_slot_loc_row(slot, layer)[logical_blk] = logical_blk & STRATA_MFLASHKV_LOC_IDX_MASK;
    p->stats.nvme_blocks_written += 1ULL;
    p->stats.nvme_bytes_written  += p->disk_block_bytes;
    return 0;
}

/* ============================================================================
 * Persistent Cold-Session SSD Vault (`.mfsess`, Instant Lazy On-Demand Resume)
 * ============================================================================ */

static void mfk_vault_prune_locked(StrataMFlashSessionVault* v) {
    if (!v || v->max_disk_bytes == 0ULL) return;
    while (v->total_disk_bytes > v->max_disk_bytes && v->entries.size() > 1U) {
        size_t best = 0U;
        for (size_t i = 1U; i < v->entries.size(); ++i) {
            if (v->entries[i].lru_tick < v->entries[best].lru_tick) best = i;
        }
        (void)::unlink(v->entries[best].path.c_str());
        if (v->total_disk_bytes >= v->entries[best].file_bytes) {
            v->total_disk_bytes -= v->entries[best].file_bytes;
        } else {
            v->total_disk_bytes = 0ULL;
        }
        v->entries.erase(v->entries.begin() + static_cast<ptrdiff_t>(best));
        v->stats.evictions_completed += 1ULL;
    }
}

StrataMFlashSessionVault* strata_mflashkv_vault_open(const char* base_dir, uint64_t max_disk_bytes) {
    std::string root = (base_dir && base_dir[0] != '\0') ? std::string(base_dir) : mfk_default_dir();
    std::string sdir = root + "/sessions";
    if (!mfk_mkdir_p(sdir)) return nullptr;

    auto* v = new StrataMFlashSessionVault();
    v->vault_dir      = sdir;
    v->max_disk_bytes = (max_disk_bytes > 0ULL)
        ? max_disk_bytes
        : (static_cast<uint64_t>(STRATA_MFLASHKV_DEFAULT_DISK_GIB) << 30);
    v->stats.max_disk_bytes = v->max_disk_bytes;
    std::snprintf(v->stats.vault_dir, sizeof(v->stats.vault_dir), "%s", sdir.c_str());

    /* Scan existing `.mfsess` headers & prefix keys (skips multi-GB KV bodies -> < 5 ms startup!) */
    DIR* d = ::opendir(sdir.c_str());
    if (d) {
        struct dirent* ent = nullptr;
        while ((ent = ::readdir(d)) != nullptr) {
            std::string name(ent->d_name);
            if (name.size() < 8U || name.compare(name.size() - 7U, 7U, ".mfsess") != 0) continue;
            std::string full = sdir + "/" + name;
            struct stat st{};
            if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            int fd = ::open(full.c_str(), O_RDONLY | O_NOFOLLOW);
            if (fd < 0) continue;
            MFlashSessFileHdr hdr{};
            const bool hdr_ok = mfk_read_all(fd, &hdr, sizeof(hdr));
            if (hdr_ok && hdr.magic == kMFlashSessMagic && hdr.version == 1U &&
                hdr.num_keys > 0U && hdr.num_keys <= (1U << 21) &&
                hdr.paged_layers > 0U && hdr.paged_layers <= STRATA_MFLASHKV_MAX_LAYERS) {
                MFlashVaultEntry e{};
                e.session_id        = v->next_session_id++;
                e.model_fingerprint = hdr.meta.model_fingerprint;
                e.is_alt_wo         = hdr.meta.is_alt_wo;
                e.seq_pos           = hdr.meta.seq_pos;
                e.prefix_hash64     = hdr.prefix_hash64;
                e.file_bytes        = static_cast<uint64_t>(st.st_size);
                e.lru_tick          = static_cast<uint64_t>(st.st_mtime);
                e.path              = full;
                e.prefix_keys.resize(hdr.num_keys);
                if (mfk_read_all(fd, e.prefix_keys.data(), static_cast<size_t>(hdr.num_keys) * sizeof(uint64_t))) {
                    v->total_disk_bytes += e.file_bytes;
                    v->entries.push_back(std::move(e));
                }
            }
            ::close(fd);
        }
        ::closedir(d);
    }
    mfk_vault_prune_locked(v);
    return v;
}

void strata_mflashkv_vault_close(StrataMFlashSessionVault* vault) {
    if (!vault) return;
    delete vault;
}

void strata_mflashkv_vault_get_stats(const StrataMFlashSessionVault* vault, StrataMFlashVaultStats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!vault) return;
    std::lock_guard<std::mutex> lk(vault->mtx);
    *out = vault->stats;
    out->session_count    = static_cast<uint32_t>(vault->entries.size());
    out->total_disk_bytes = vault->total_disk_bytes;
    out->max_disk_bytes   = vault->max_disk_bytes;
}

int strata_mflashkv_vault_save_session(
    StrataMFlashSessionVault*      vault,
    StrataMFlashKvSlot*            slot,
    const uint64_t*                prefix_keys,
    uint32_t                       num_keys,
    const StrataMFlashSessionMeta* meta,
    const StrataMFlashSessionBlob* blobs,
    uint64_t*                      bytes_written_out
) {
    if (!vault || !slot || !slot->pool || !prefix_keys || num_keys == 0U || !meta || !blobs) return -1;
    const uint64_t t0 = mach_absolute_time();
    StrataMFlashKvPool* p = slot->pool;

    const uint64_t phash = mfk_hash_keys(prefix_keys, num_keys);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "sess_%016llx_%u_%u.mfsess",
                  static_cast<unsigned long long>(phash), meta->is_alt_wo ? 1U : 0U, meta->seq_pos);
    const std::string final_path = vault->vault_dir + "/" + fname;
    const std::string tmp_path   = final_path + ".tmp_" + std::to_string(static_cast<long>(::getpid()));

    /* Deduplicate: if exact same `(fingerprint, alt_wo, hash, seq_pos, keys)` is already in vault, just bump LRU! */
    {
        std::lock_guard<std::mutex> vlk(vault->mtx);
        for (auto& e : vault->entries) {
            if (e.model_fingerprint == meta->model_fingerprint &&
                e.is_alt_wo == meta->is_alt_wo &&
                e.seq_pos == meta->seq_pos &&
                e.prefix_hash64 == phash &&
                e.prefix_keys.size() == num_keys &&
                std::memcmp(e.prefix_keys.data(), prefix_keys, static_cast<size_t>(num_keys) * sizeof(uint64_t)) == 0) {
                e.lru_tick = ++vault->lru_clock;
                if (bytes_written_out) *bytes_written_out = 0ULL;
                return 0;
            }
        }
    }

    int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) return -2;
    (void)fcntl(fd, F_NOCACHE, 1);

    MFlashSessFileHdr hdr{};
    hdr.magic            = kMFlashSessMagic;
    hdr.version          = 1U;
    hdr.paged_layers     = p->paged_layers;
    hdr.disk_block_bytes = p->disk_block_bytes;
    hdr.scale_elems      = p->scale_elems;
    hdr.num_keys         = num_keys;
    hdr.prefix_hash64    = phash;
    hdr.conv_bytes       = blobs->conv_bytes;
    hdr.rec_bytes        = blobs->rec_bytes;
    hdr.ple_bytes        = blobs->ple_bytes;
    hdr.mtp_hc_bytes     = blobs->mtp_hc_bytes;
    hdr.df2_ring_bytes   = blobs->df2_ring_bytes;
    hdr.idx_raw_k_bytes  = blobs->idx_raw_k_bytes;
    hdr.idx_blk_k_bytes  = blobs->idx_blk_k_bytes;
    hdr.idx_blk_sc_bytes = blobs->idx_blk_sc_bytes;
    hdr.meta             = *meta;

    const uint32_t num_blks = (meta->seq_pos + STRATA_MFLASHKV_BLOCK_TOKENS - 1U) / STRATA_MFLASHKV_BLOCK_TOKENS;
    uint64_t total_kv_blks = 0ULL;
    for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
        const uint32_t hw = slot->layers[ls].high_water_blk;
        hdr.layer_num_blks[ls] = std::min<uint32_t>(std::min<uint32_t>(num_blks, hw), slot->max_blocks);
        total_kv_blks += hdr.layer_num_blks[ls];
    }

    const uint64_t pre_kv_raw =
        sizeof(MFlashSessFileHdr) +
        static_cast<uint64_t>(num_keys) * sizeof(uint64_t) +
        blobs->conv_bytes + blobs->rec_bytes + blobs->ple_bytes + blobs->mtp_hc_bytes +
        blobs->df2_ring_bytes + blobs->idx_raw_k_bytes + blobs->idx_blk_k_bytes + blobs->idx_blk_sc_bytes +
        total_kv_blks * p->scale_elems * sizeof(uint16_t);
    hdr.kv_data_off = mfk_align_up(pre_kv_raw, STRATA_MFLASHKV_DISK_ALIGN);

    bool ok = true;
    ok = ok && mfk_write_all(fd, &hdr, sizeof(hdr));
    ok = ok && mfk_write_all(fd, prefix_keys, static_cast<size_t>(num_keys) * sizeof(uint64_t));
    if (ok && blobs->conv_bytes > 0ULL)       ok = mfk_write_all(fd, blobs->conv_data, blobs->conv_bytes);
    if (ok && blobs->rec_bytes > 0ULL)        ok = mfk_write_all(fd, blobs->rec_data, blobs->rec_bytes);
    if (ok && blobs->ple_bytes > 0ULL)        ok = mfk_write_all(fd, blobs->ple_data, blobs->ple_bytes);
    if (ok && blobs->mtp_hc_bytes > 0ULL)     ok = mfk_write_all(fd, blobs->mtp_hc_data, blobs->mtp_hc_bytes);
    if (ok && blobs->df2_ring_bytes > 0ULL)   ok = mfk_write_all(fd, blobs->df2_ring_data, blobs->df2_ring_bytes);
    if (ok && blobs->idx_raw_k_bytes > 0ULL)  ok = mfk_write_all(fd, blobs->idx_raw_k_data, blobs->idx_raw_k_bytes);
    if (ok && blobs->idx_blk_k_bytes > 0ULL)  ok = mfk_write_all(fd, blobs->idx_blk_k_data, blobs->idx_blk_k_bytes);
    if (ok && blobs->idx_blk_sc_bytes > 0ULL) ok = mfk_write_all(fd, blobs->idx_blk_sc_data, blobs->idx_blk_sc_bytes);

    /* Pack all Q8_0 scales + 4 KiB KV blocks (pulling resident blocks from RAM & paged blocks from NVMe) */
    std::vector<uint16_t> all_scales(static_cast<size_t>(total_kv_blks) * p->scale_elems, 0U);
    constexpr uint32_t kChunkBlks = 256U;
    std::vector<uint8_t> kv_stage(static_cast<size_t>(kChunkBlks) * p->disk_block_bytes);

    /* Pass A: collect & write all scales cleanly before `kv_data_off` */
    if (ok && total_kv_blks > 0ULL) {
        std::lock_guard<std::mutex> plk(p->mtx);
        size_t sc_cursor = 0U;
        for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
            const MFlashLayerMeta& L = slot->layers[ls];
            const uint32_t* loc      = mfk_slot_loc_row(slot, ls);
            const uint32_t nb        = hdr.layer_num_blks[ls];
            for (uint32_t b = 0U; b < nb; ++b) {
                uint16_t* dst = all_scales.data() + sc_cursor * p->scale_elems;
                if (L.state[b] == kBlkResident) {
                    const uint32_t phys = loc[b] & STRATA_MFLASHKV_LOC_IDX_MASK;
                    const auto* ks = static_cast<const uint16_t*>([p->b_k_scales contents]);
                    const auto* vs = static_cast<const uint16_t*>([p->b_v_scales contents]);
                    for (uint32_t h = 0U; h < p->n_kv; ++h) {
                        const size_t so = mfk_sc_idx(p, h, phys);
                        std::memcpy(dst + static_cast<size_t>(h) * STRATA_MFLASHKV_BLOCK_TOKENS,
                                    ks + so, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
                        std::memcpy(dst + static_cast<size_t>(p->n_kv + h) * STRATA_MFLASHKV_BLOCK_TOKENS,
                                    vs + so, STRATA_MFLASHKV_BLOCK_TOKENS * sizeof(uint16_t));
                    }
                } else if (L.state[b] == kBlkPaged) {
                    const size_t off = static_cast<size_t>(b) * p->scale_elems;
                    if (off + p->scale_elems <= L.scales_mirror.size()) {
                        std::memcpy(dst, L.scales_mirror.data() + off, p->scale_elems * sizeof(uint16_t));
                    }
                }
                ++sc_cursor;
            }
        }
        ok = mfk_write_all(fd, all_scales.data(), all_scales.size() * sizeof(uint16_t));
    }

    if (ok && hdr.kv_data_off > pre_kv_raw) {
        std::vector<uint8_t> pad(static_cast<size_t>(hdr.kv_data_off - pre_kv_raw), 0U);
        ok = mfk_write_all(fd, pad.data(), pad.size());
    }

    /* Pass B: stream 4 KiB-aligned Q8_0 KV blocks in 1 MiB sequential chunks */
    if (ok && total_kv_blks > 0ULL) {
        std::vector<uint16_t> dummy_sc(p->scale_elems);
        for (uint32_t ls = 0U; ls < p->paged_layers && ok; ++ls) {
            const uint32_t nb = hdr.layer_num_blks[ls];
            for (uint32_t b0 = 0U; b0 < nb && ok; b0 += kChunkBlks) {
                const uint32_t cnt = std::min<uint32_t>(kChunkBlks, nb - b0);
                for (uint32_t i = 0U; i < cnt; ++i) {
                    if (strata_mflashkv_read_logical_block(
                            slot, ls, b0 + i,
                            kv_stage.data() + static_cast<size_t>(i) * p->disk_block_bytes,
                            dummy_sc.data()) != 0) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    ok = mfk_write_all(fd, kv_stage.data(), static_cast<size_t>(cnt) * p->disk_block_bytes);
                }
            }
        }
    }

    const uint64_t total_bytes = hdr.kv_data_off + total_kv_blks * p->disk_block_bytes;
    ::close(fd);
    if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        return -3;
    }

    const double ms = mfk_ticks_ms(mach_absolute_time() - t0);
    {
        std::lock_guard<std::mutex> vlk(vault->mtx);
        /* Remove any prior entry at the exact same path before inserting */
        for (size_t i = 0U; i < vault->entries.size(); ++i) {
            if (vault->entries[i].path == final_path) {
                if (vault->total_disk_bytes >= vault->entries[i].file_bytes) {
                    vault->total_disk_bytes -= vault->entries[i].file_bytes;
                }
                vault->entries.erase(vault->entries.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
        MFlashVaultEntry e{};
        e.session_id        = vault->next_session_id++;
        e.model_fingerprint = meta->model_fingerprint;
        e.is_alt_wo         = meta->is_alt_wo;
        e.seq_pos           = meta->seq_pos;
        e.prefix_hash64     = phash;
        e.file_bytes        = total_bytes;
        e.lru_tick          = ++vault->lru_clock;
        e.path              = final_path;
        e.prefix_keys.assign(prefix_keys, prefix_keys + num_keys);
        vault->total_disk_bytes += total_bytes;
        vault->entries.push_back(std::move(e));
        vault->stats.saves_completed += 1ULL;
        vault->stats.last_save_ms     = ms;
        mfk_vault_prune_locked(vault);
    }
    if (bytes_written_out) *bytes_written_out = total_bytes;
    return 0;
}

uint32_t strata_mflashkv_vault_find_prefix(
    const StrataMFlashSessionVault* vault,
    uint64_t                        model_fingerprint,
    uint32_t                        is_alt_wo,
    const uint64_t*                 query_keys,
    uint32_t                        query_len,
    uint64_t*                       session_id_out
) {
    if (session_id_out) *session_id_out = 0ULL;
    if (!vault || !query_keys || query_len == 0U) return 0U;
    std::lock_guard<std::mutex> lk(vault->mtx);
    uint32_t best_len = 0U;
    uint64_t best_id  = 0ULL;
    for (const auto& e : vault->entries) {
        if (e.model_fingerprint != model_fingerprint || e.is_alt_wo != is_alt_wo) continue;
        const size_t n = e.prefix_keys.size();
        if (n == 0U || n >= query_len || n <= best_len) continue;
        if (std::memcmp(e.prefix_keys.data(), query_keys, n * sizeof(uint64_t)) == 0) {
            best_len = static_cast<uint32_t>(n);
            best_id  = e.session_id;
        }
    }
    if (session_id_out) *session_id_out = best_id;
    return best_len;
}

int strata_mflashkv_vault_resume_lazy(
    StrataMFlashSessionVault*         vault,
    uint64_t                          session_id,
    StrataMFlashKvSlot*               slot,
    StrataMFlashSessionMeta*          meta_out,
    const StrataMFlashSessionBlobMut* blobs_out,
    uint32_t*                         prefix_keys_count_out,
    uint64_t*                         prefix_keys_buf,
    uint32_t                          max_keys,
    uint32_t                          sink_blocks,
    uint32_t                          local_tail_blocks
) {
    if (!vault || session_id == 0ULL || !slot || !slot->pool || !meta_out || !blobs_out) return -1;
    const uint64_t t0 = mach_absolute_time();
    StrataMFlashKvPool* p = slot->pool;

    std::string path;
    {
        std::lock_guard<std::mutex> vlk(vault->mtx);
        for (auto& e : vault->entries) {
            if (e.session_id == session_id) {
                path = e.path;
                e.lru_tick = ++vault->lru_clock;
                break;
            }
        }
    }
    if (path.empty()) return -2;

    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return -3;
    (void)fcntl(fd, F_NOCACHE, 1);

    MFlashSessFileHdr hdr{};
    if (!mfk_read_all(fd, &hdr, sizeof(hdr)) || hdr.magic != kMFlashSessMagic || hdr.version != 1U ||
        hdr.paged_layers != p->paged_layers || hdr.disk_block_bytes != p->disk_block_bytes ||
        hdr.scale_elems != p->scale_elems) {
        ::close(fd);
        return -4;
    }

    if (blobs_out->conv_bytes < hdr.conv_bytes || blobs_out->rec_bytes < hdr.rec_bytes ||
        blobs_out->ple_bytes < hdr.ple_bytes || blobs_out->mtp_hc_bytes < hdr.mtp_hc_bytes ||
        blobs_out->df2_ring_bytes < hdr.df2_ring_bytes ||
        blobs_out->idx_raw_k_bytes < hdr.idx_raw_k_bytes ||
        blobs_out->idx_blk_k_bytes < hdr.idx_blk_k_bytes ||
        blobs_out->idx_blk_sc_bytes < hdr.idx_blk_sc_bytes) {
        ::close(fd);
        return -5;
    }

    if (prefix_keys_count_out) *prefix_keys_count_out = hdr.num_keys;
    if (prefix_keys_buf && max_keys >= hdr.num_keys) {
        if (!mfk_read_all(fd, prefix_keys_buf, static_cast<size_t>(hdr.num_keys) * sizeof(uint64_t))) {
            ::close(fd);
            return -6;
        }
    } else {
        if (::lseek(fd, static_cast<off_t>(static_cast<size_t>(hdr.num_keys) * sizeof(uint64_t)), SEEK_CUR) < 0) {
            ::close(fd);
            return -6;
        }
    }

    bool ok = true;
    if (ok && hdr.conv_bytes > 0ULL)       ok = mfk_read_all(fd, blobs_out->conv_data, hdr.conv_bytes);
    if (ok && hdr.rec_bytes > 0ULL)        ok = mfk_read_all(fd, blobs_out->rec_data, hdr.rec_bytes);
    if (ok && hdr.ple_bytes > 0ULL)        ok = mfk_read_all(fd, blobs_out->ple_data, hdr.ple_bytes);
    if (ok && hdr.mtp_hc_bytes > 0ULL)     ok = mfk_read_all(fd, blobs_out->mtp_hc_data, hdr.mtp_hc_bytes);
    if (ok && hdr.df2_ring_bytes > 0ULL)   ok = mfk_read_all(fd, blobs_out->df2_ring_data, hdr.df2_ring_bytes);
    if (ok && hdr.idx_raw_k_bytes > 0ULL)  ok = mfk_read_all(fd, blobs_out->idx_raw_k_data, hdr.idx_raw_k_bytes);
    if (ok && hdr.idx_blk_k_bytes > 0ULL)  ok = mfk_read_all(fd, blobs_out->idx_blk_k_data, hdr.idx_blk_k_bytes);
    if (ok && hdr.idx_blk_sc_bytes > 0ULL) ok = mfk_read_all(fd, blobs_out->idx_blk_sc_data, hdr.idx_blk_sc_bytes);

    uint64_t total_kv_blks = 0ULL;
    for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
        if (hdr.layer_num_blks[ls] > slot->max_blocks) ok = false;
        total_kv_blks += hdr.layer_num_blks[ls];
    }
    std::vector<uint16_t> all_scales(static_cast<size_t>(total_kv_blks) * p->scale_elems, 0U);
    if (ok && total_kv_blks > 0ULL) {
        ok = mfk_read_all(fd, all_scales.data(), all_scales.size() * sizeof(uint16_t));
    }
    if (!ok) {
        ::close(fd);
        return -7;
    }

    auto backing = std::make_shared<MFlashColdBacking>();
    backing->fd             = fd;
    backing->kv_data_off    = hdr.kv_data_off;
    backing->disk_blk_bytes = hdr.disk_block_bytes;
    backing->path           = path;
    @autoreleasepool {
        if (p->io_queue != nil && p->device != nil) {
            NSError* err = nil;
            NSURL* u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
            backing->io_handle = [p->device newIOFileHandleWithURL:u error:&err];
        }
    }

    uint32_t running_blk = 0U;
    for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
        backing->layer_base[ls] = running_blk;
        backing->layer_blks[ls] = hdr.layer_num_blks[ls];
        running_blk += hdr.layer_num_blks[ls];
    }

    /* Reset slot, install read-only lazy NVMe backing, and eagerly prefetch ONLY sink + local tail blocks! */
    const uint32_t newest_blk = (hdr.meta.seq_pos > 0U)
        ? ((hdr.meta.seq_pos - 1U) / STRATA_MFLASHKV_BLOCK_TOKENS) : 0U;
    const uint32_t per_lyr_cap = std::max<uint32_t>(
        2U, p->total_blocks / std::max<uint32_t>(1U, p->paged_layers * 2U));
    const uint32_t eff_sink  = std::min<uint32_t>(sink_blocks, per_lyr_cap / 2U);
    const uint32_t eff_local = std::min<uint32_t>(local_tail_blocks, per_lyr_cap - eff_sink);
    const bool     has_partial_tail = ((hdr.meta.seq_pos % STRATA_MFLASHKV_BLOCK_TOKENS) != 0U);
    const uint32_t partial_blk      = hdr.meta.seq_pos / STRATA_MFLASHKV_BLOCK_TOKENS;

    std::vector<std::vector<uint32_t>> warm_blks(p->paged_layers);
    std::vector<StrataMFlashBlockReq>  warm_reqs;
    warm_reqs.reserve(p->paged_layers);

    {
        std::lock_guard<std::mutex> plk(p->mtx);
        for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
            mfk_release_slot_blocks_locked(slot, ls, 0U, slot->max_blocks);
            MFlashLayerMeta& L = slot->layers[ls];
            uint32_t* loc      = mfk_slot_loc_row(slot, ls);
            const uint32_t nb  = hdr.layer_num_blks[ls];
            L.has_thresh = false;
            if (nb > 0U) {
                L.ensure_scale_cap(nb - 1U, p->scale_elems);
                std::memcpy(L.scales_mirror.data(),
                            all_scales.data() + static_cast<size_t>(backing->layer_base[ls]) * p->scale_elems,
                            static_cast<size_t>(nb) * p->scale_elems * sizeof(uint16_t));
            }
            for (uint32_t b = 0U; b < nb; ++b) {
                L.state[b]        = kBlkPaged;
                L.dirty[b]        = 0U;
                L.backing_kind[b] = kBackCold;
                L.nvme_slot[b]    = backing->layer_base[ls] + b;
                loc[b]            = b & STRATA_MFLASHKV_LOC_IDX_MASK;
            }
            L.paged_count    = nb;
            L.high_water_blk = nb;

            /* Build eager warm list (sink + local tail, deduplicated) */
            auto& wb = warm_blks[ls];
            const uint32_t s_end = std::min<uint32_t>(nb, eff_sink);
            for (uint32_t b = 0U; b < s_end; ++b) wb.push_back(b);
            const uint32_t l_beg = (nb > eff_local) ? (nb - eff_local) : 0U;
            for (uint32_t b = std::max<uint32_t>(s_end, l_beg); b < nb; ++b) wb.push_back(b);
            if (!wb.empty()) {
                warm_reqs.push_back(StrataMFlashBlockReq{
                    slot, ls, wb.data(), static_cast<uint32_t>(wb.size()),
                    newest_blk, false, false, false, 0U
                });
            }
        }
        slot->cold_backing      = std::move(backing);
        slot->active            = true;
        slot->active_newest_blk = newest_blk;

        if (!warm_reqs.empty()) {
            const int wrc = mfk_ensure_batch_locked(
                p, warm_reqs.data(), static_cast<uint32_t>(warm_reqs.size()));
            if (wrc != 0) return -8;
        }
        /* Ensure partial tail block is dirty CoW so subsequent tokens append safely */
        if (has_partial_tail && partial_blk < slot->max_blocks) {
            for (uint32_t ls = 0U; ls < p->paged_layers; ++ls) {
                if (partial_blk < hdr.layer_num_blks[ls]) {
                    slot->layers[ls].dirty[partial_blk]        = 1U;
                    slot->layers[ls].backing_kind[partial_blk] = kBackNone;
                    slot->layers[ls].nvme_slot[partial_blk]    = 0U;
                }
            }
        }
    }

    *meta_out = hdr.meta;
    const double ms = mfk_ticks_ms(mach_absolute_time() - t0);
    {
        std::lock_guard<std::mutex> vlk(vault->mtx);
        vault->stats.resumes_completed += 1ULL;
        vault->stats.last_resume_ms     = ms;
    }
    return 0;
}

} /* extern "C" */
