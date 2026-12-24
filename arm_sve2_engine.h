/*
 * arm_sve2_engine.h — Native ARMv9 (512-bit SVE2 + SVE2-BITPERM + i8mm) + OpenMP
 * L2-resident deterministic seed-and-extend engine for LASTZ.
 *
 * Tuned specifically for L2-only / small-L2 ARMv9 many-core dies (e.g., 32 KB L1d,
 * 768 KB private L2, no shared L3, 37 compute cores + 4 GB HugeTLB HBM per NUMA die):
 *
 *   1. Native OpenMP runtime integration (`#pragma omp parallel for schedule(runtime)`).
 *   2. 512-bit SVE2 DNA 2-bit encoding (`svtbl2_u8`) + batched 64-base 8-wide hardware
 *      bit-extract (`svbext_u64` via SVE2-BITPERM) with zero store-to-load stalls.
 *   3. 256-partition L2-resident parallel 24-bit succinct CSR target index preserving
 *      descending pos1 order.
 *   4. L2-Partitioned Stage A Query Probing (`arm_stage_a_l2part`): partitions query
 *      seeds by top 8–10 bits (`pt = key24 >> q_part_shift`, invariant across all
 *      1-transition flips!), so every thread loads a single <= 460 KB CSR partition
 *      ONCE into its 768 KB private L2 and performs thousands of L2-hit probes.
 *   5. 4-bit nibble-packed target equivalence classes (`t_cls4`, 0.5 B/bp): halves
 *      memory footprint and unpacks all 96+ bases `[pos1-64 .. pos1+31]` in a SINGLE
 *      64-byte load (`svzip1_u8` / `svzip2_u8`).
 *   6. Fast 6-instruction `svusdot_s32` left rejecter + deferred rightward `v_m`
 *      (`svbrkb_b_z`) + exact 64-bp 4-prefix `svusdot_s32` refinement.
 *   7. Fully parallel 512 Kbp (= 256 KB `t_cls4`) L2 Virtual Target Tiling (`LASTZ_TILE_KB`)
 *      plus stable L1/L2 radix sort per `hDiag` bucket for 100% SHA-256 determinism.
 *   8. Selective hierarchical 2 MB HugeTLB HBM allocator (`LASTZ_HBM_NODE`, `LASTZ_HBM_MODE`).
 */

#ifndef ARM_SVE2_ENGINE_H
#define ARM_SVE2_ENGINE_H

#include "twilight_engine_b.h"

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif

// ============================================================================
// 0. Selective Hierarchical HBM 2MB HugeTLB Allocator
//    `LASTZ_HBM_NODE=auto|<node_id>` (auto -> local compute NUMA + 16)
//    `LASTZ_HBM_MODE=csr|all|seq`    (default: csr — CSR in HBM, seq/diag in DDR)
// ============================================================================

#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif

#define ARM_HBM_TIER_CSR 1
#define ARM_HBM_TIER_SEQ 2

static int    g_arm_hbm_checked   = 0;
static int    g_arm_hbm_node      = -1;
static int    g_arm_hbm_mask      = ARM_HBM_TIER_CSR;
static const char *g_arm_hbm_mstr = "csr";
static size_t g_arm_hbm_alloc_b   = 0;

static int arm_detect_hbm_node(void) {
    if (__builtin_expect(!g_arm_hbm_checked, 0)) {
        const char *e = getenv("LASTZ_HBM_NODE");
        if (e && e[0] && strcmp(e, "0") != 0 && strcmp(e, "off") != 0 && strcmp(e, "none") != 0) {
            if (strcmp(e, "auto") == 0) {
                unsigned cpu = 0, node = 0;
                if (syscall(SYS_getcpu, &cpu, &node, NULL) == 0 && node < 16u) {
                    g_arm_hbm_node = (int)(node + 16u);
                }
            } else {
                int v = atoi(e);
                if (v >= 0 && v < 64) g_arm_hbm_node = v;
            }
        }
        const char *m = getenv("LASTZ_HBM_MODE");
        if (m && m[0]) {
            if (strcmp(m, "all") == 0) {
                g_arm_hbm_mask = ARM_HBM_TIER_CSR | ARM_HBM_TIER_SEQ;
                g_arm_hbm_mstr = "all";
            } else if (strcmp(m, "seq") == 0) {
                g_arm_hbm_mask = ARM_HBM_TIER_SEQ;
                g_arm_hbm_mstr = "seq";
            } else if (strcmp(m, "none") == 0 || strcmp(m, "off") == 0) {
                g_arm_hbm_mask = 0;
                g_arm_hbm_mstr = "off";
            } else {
                g_arm_hbm_mask = ARM_HBM_TIER_CSR;
                g_arm_hbm_mstr = "csr";
            }
        }
        g_arm_hbm_checked = 1;
    }
    return g_arm_hbm_node;
}

static void *arm_tier_alloc(size_t bytes, size_t *out_mmap_sz, int tier) {
    *out_mmap_sz = 0;
    int hbm_node = arm_detect_hbm_node();
#if defined(MAP_HUGETLB) && defined(SYS_set_mempolicy)
    if (hbm_node >= 0 && (g_arm_hbm_mask & tier) != 0 && bytes >= (512ULL << 10)) {
        const size_t kHuge = 2ULL << 20;
        size_t hsz = (bytes + kHuge - 1ULL) & ~(kHuge - 1ULL);
        unsigned long mask = 1UL << (unsigned)hbm_node;
        if (syscall(SYS_set_mempolicy, MPOL_BIND, &mask, 64UL) == 0) {
            void *p = mmap(NULL, hsz, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
            (void)syscall(SYS_set_mempolicy, MPOL_DEFAULT, NULL, 0UL);
            if (p != MAP_FAILED) {
                *out_mmap_sz = hsz;
                g_arm_hbm_alloc_b += hsz;
                return p;
            }
        } else {
            (void)syscall(SYS_set_mempolicy, MPOL_DEFAULT, NULL, 0UL);
        }
    }
#else
    (void)tier; (void)hbm_node;
#endif
    return cli_alloc64(bytes);
}

static void arm_hot_free(void *ptr, size_t *io_mmap_sz) {
    if (!ptr) return;
    if (*io_mmap_sz > 0) {
        munmap(ptr, *io_mmap_sz);
        if (g_arm_hbm_alloc_b >= *io_mmap_sz) g_arm_hbm_alloc_b -= *io_mmap_sz;
        *io_mmap_sz = 0;
    } else {
        free(ptr);
    }
}

// ============================================================================
// 1. OpenMP / pthread Parallel Execution Hook
// ============================================================================

#if defined(FAST_LASTZ_USE_OPENMP)

static void cli_pool_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth) {
    if (nth <= 1) {
        fn(0, 1, arg);
        return;
    }
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    #pragma omp parallel num_threads(nth)
    {
        int tid = omp_get_thread_num();
        int n   = omp_get_num_threads();
        fn(tid, n, arg);
    }
}

#else

typedef struct {
    int   tid;
    int   nth;
    void (*fn)(int tid, int nth, void *arg);
    void *arg;
} ArmParArg;

static void *arm_par_entry(void *p) {
    ArmParArg *a = (ArmParArg *)p;
    if (g_pool_has_cpuset) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(g_pool_cpuset), &g_pool_cpuset);
    }
    a->fn(a->tid, a->nth, a->arg);
    if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
    gapped_extend_tls_cleanup();
    return NULL;
}

static void cli_pool_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth) {
    if (nth <= 1) {
        fn(0, 1, arg);
        return;
    }
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    pthread_t ths[CLI_MAX_THREADS];
    ArmParArg args[CLI_MAX_THREADS];
    for (int t = 1; t < nth; t++) {
        args[t].tid = t;
        args[t].nth = nth;
        args[t].fn  = fn;
        args[t].arg = arg;
        pthread_create(&ths[t], NULL, arm_par_entry, &args[t]);
    }
    fn(0, nth, arg);
    for (int t = 1; t < nth; t++) pthread_join(ths[t], NULL);
}

#endif // FAST_LASTZ_USE_OPENMP

void fast_lastz_cli_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth) {
    cli_pool_parallel_run(fn, arg, nth);
}

void fast_lastz_cli_set_pool_affinity(const int *cpus, int num_cpus) {
    if (!cpus || num_cpus <= 0) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (int i = 0; i < num_cpus; i++) {
        if (cpus[i] >= 0 && cpus[i] < CPU_SETSIZE) CPU_SET(cpus[i], &cs);
    }
    g_pool_cpuset     = cs;
    g_pool_has_cpuset = 1;
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

// ============================================================================
// 2. Engine State & Portable/SVE2 Bit-Extract Helpers
// ============================================================================

#define ARM_DIAG_HASH_SIZE diagHashSize
#define ARM_DIAG_HASH_MASK (ARM_DIAG_HASH_SIZE - 1u)
#define ARM_N_DIAG_BKTS    256u
#define ARM_DIAG_PER_BKT   (ARM_DIAG_HASH_SIZE / ARM_N_DIAG_BKTS)

typedef struct {
    uint32_t pos1;
    uint32_t p2r; // ((pos2 - q_beg) << 4) | rank
} ArmHit;

typedef struct {
    uint32_t orig_pos2;
    uint32_t orig_pos1;
    uint32_t orig_rank;
    uint32_t hsp_pos1;
    uint32_t hsp_pos2;
    uint32_t hsp_len;
    score    sim;
} ArmHspOut;

typedef struct {
    ArmHspOut *data;
    uint32_t   len;
    uint32_t   cap;
} ArmHspVec;

typedef struct {
    ArmHit  *buf;
    uint32_t cap;
    ArmHit  *tmp_buf;
    uint32_t tmp_cap;
    uint32_t tmp_len;
    uint32_t bkt_off[ARM_N_DIAG_BKTS];
    uint32_t bkt_cnt[ARM_N_DIAG_BKTS];
} ArmSubTileHits;

typedef struct {
    uint64_t *raw;
    uint32_t  cap;
    uint32_t  len;
} ArmQChunk;

typedef struct {
    int      active;
    uint32_t seed_len;
    uint32_t ry_bits;
    uint32_t ag_bits;
    uint32_t tot_bits;
    uint32_t with_trans;
    uint32_t step;
    uint64_t mask_ry;
    uint64_t mask_ag;
    uint16_t rank_to_ag_bit[16];

    uint8_t  ry_pos[16];
    uint8_t  ag_pos[16];
    uint8_t  u2b_128[128] __attribute__((aligned(64)));

    // 24-bit succinct CSR target index (HBM HugeTLB backed under LASTZ_HBM_MODE=csr|all)
    uint32_t  n_t_seeds;
    uint64_t *csr_bm;
    uint32_t  csr_bm_words;
    uint32_t  csr_bm_cap;
    size_t    csr_bm_msz;
    uint32_t *csr_rank;
    uint32_t  csr_rank_cap;
    size_t    csr_rank_msz;
    uint32_t *csr_off;
    uint32_t  csr_off_cap;
    size_t    csr_off_msz;
    uint32_t *pos_arr;
    uint32_t  pos_cap;
    size_t    pos_msz;

    // 3-bit equivalence-class X-drop LUT (64 int16 + 64 int8 entries)
    uint8_t  mcls_t[256] __attribute__((aligned(64)));
    uint8_t  mcls_q[256] __attribute__((aligned(64)));
    int16_t  msub64[64]  __attribute__((aligned(64)));
    int8_t   msub8[64]   __attribute__((aligned(64)));
    int32_t  max_sub;
    int      xdrop16_safe;
    int      xdrop8_safe;
    int      t_cls_ok;
    int      t_has_sent;
    int      q_has_sent;

    // 4-bit nibble-packed target classes (0.5 B/bp) & 1-byte query classes
    u8      *t_cls4;
    uint32_t t_cls4_cap;
    size_t   t_cls4_msz;
    u8      *q_cls;
    uint32_t q_cls_cap;
    size_t   q_cls_msz;

    // Diagonal deduplication table (65536 * 8B = 512 KB; 256 buckets * 2 KB/bucket in L1d)
    uint64_t *diag_tab;
    size_t    diag_msz;
    uint32_t  cur_epoch;

    // Reusable per-worker & per-bucket scratch (eliminates per-super-tile malloc/free)
    ArmSubTileHits *subs;
    uint32_t        subs_cap;
    ArmQChunk      *qchunks;
    uint32_t        qchunks_cap;
    uint64_t       *qpk_part;
    uint32_t        qpk_part_cap;
    ArmHit         *sorted_hits;
    ArmHit         *radix_tmp;
    uint32_t        sorted_cap;
    ArmHit         *vt_hits;
    uint32_t       *vt_hidx;
    uint16_t       *xres;
    uint32_t        vtile_cap;
    ArmHspVec       bkt_hsps[ARM_N_DIAG_BKTS];
    ArmHspVec       merged_hsps;
} ArmCliEngine;

static ArmCliEngine g_arm = { 0 };

static inline uint32_t arm_next_pow2(uint32_t v) {
    if (v <= 64u) return 64u;
    v--;
    v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
    return v + 1u;
}

static inline void arm_ensure_u8_tier(u8 **ptr, uint32_t *cap, size_t *msz, uint32_t need, int tier) {
    if (need > *cap) {
        uint32_t nc = arm_next_pow2(need);
        arm_hot_free(*ptr, msz);
        *ptr = (u8 *)arm_tier_alloc((size_t)nc, msz, tier);
        *cap = nc;
    }
}

static inline void arm_hspvec_push(ArmHspVec *v, ArmHspOut item) {
    if (__builtin_expect(v->len == v->cap, 0)) {
        uint32_t nc = v->cap ? (v->cap << 1) : 64u;
        v->data = (ArmHspOut *)realloc(v->data, (size_t)nc * sizeof(ArmHspOut));
        if (!v->data) { perror("realloc ArmHspOut"); exit(1); }
        v->cap = nc;
    }
    v->data[v->len++] = item;
}

static inline uint32_t arm_pext64_scalar(uint64_t w, const uint8_t *pos, uint32_t nbits) {
    uint32_t out = 0u;
    for (uint32_t b = 0u; b < nbits; b++) {
        out |= (uint32_t)(((w >> pos[b]) & 1ULL) << b);
    }
    return out;
}

static inline uint32_t arm_extract_key_scalar(const ArmCliEngine *ctx, uint64_t w) {
    uint32_t ry = arm_pext64_scalar(w, ctx->ry_pos, ctx->ry_bits);
    uint32_t ag = arm_pext64_scalar(w, ctx->ag_pos, ctx->ag_bits);
    return (ry << ctx->ag_bits) | ag;
}

#if defined(__ARM_FEATURE_SVE2_BITPERM)
static inline void arm_extract_keys_8_sve2(
    const uint64_t * restrict w8,
    svuint64_t v_mask_ry,
    svuint64_t v_mask_ag,
    uint32_t ag_bits,
    uint32_t * restrict out_keys
) {
    const svbool_t pg64 = svptrue_b64();
    svuint64_t vw  = svld1_u64(pg64, w8);
    svuint64_t vry = svbext_u64(vw, v_mask_ry);
    svuint64_t vag = svbext_u64(vw, v_mask_ag);
    svuint64_t vk  = svorr_u64_x(pg64, svlsl_n_u64_x(pg64, vry, ag_bits), vag);
    svst1w_u64(pg64, out_keys, vk);
}
#endif

static inline uint32_t arm_csr_gid(const uint64_t *csr_bm, const uint32_t *csr_rank, uint32_t key24) {
    uint32_t w = key24 >> 6;
    uint64_t mask = (1ULL << (key24 & 63u)) - 1ULL;
    return csr_rank[w] + (uint32_t)__builtin_popcountll(csr_bm[w] & mask);
}

static void arm_ensure_init(ArmCliEngine *ctx) {
    if (ctx->diag_tab != NULL) return;
    for (int i = 0; i < 128; i++) {
        int8_t b = upper_nuc_to_bits[i];
        ctx->u2b_128[i] = (b < 0) ? 0xFFu : (uint8_t)b;
    }
    ctx->diag_tab = (uint64_t *)arm_tier_alloc((size_t)ARM_DIAG_HASH_SIZE * sizeof(uint64_t),
                                               &ctx->diag_msz, ARM_HBM_TIER_SEQ);
    memset(ctx->diag_tab, 0, (size_t)ARM_DIAG_HASH_SIZE * sizeof(uint64_t));
    ctx->cur_epoch = 1u;
}

static inline void arm_reset_diag_hash(ArmCliEngine *ctx) {
    ctx->cur_epoch++;
    if (__builtin_expect(ctx->cur_epoch == 0u, 0)) {
        memset(ctx->diag_tab, 0, (size_t)ARM_DIAG_HASH_SIZE * sizeof(uint64_t));
        ctx->cur_epoch = 1u;
    }
}

// ============================================================================
// 3. Seed Mask Parsing, Eligibility Check & Dynamic X-Drop LUT
// ============================================================================

static int arm_parse_seed_masks(
    seed *s,
    uint64_t *out_ry, uint64_t *out_ag,
    uint32_t *out_ry_bits, uint32_t *out_ag_bits,
    uint16_t rank_to_ag_bit[16],
    uint8_t  ry_pos[16], uint8_t ag_pos[16]
) {
    if (!s || s->next != NULL) return 0;
    if (s->revComp || s->resolvingMask != 0 || s->type == 'R') return 0;
    if (s->length < 2 || s->length > 31) return 0;
    if (s->withTrans != 0 && s->withTrans != 1) return 0;
    if (!s->pattern || (int)strlen(s->pattern) != s->length) return 0;

    uint64_t m_ry = 0, m_ag = 0;
    uint32_t n_ones = 0, n_t = 0;
    uint32_t b_ry = 0, b_ag = 0;
    uint32_t ag_src_bit[16];

    for (int loc = 0; loc < s->length; loc++) {
        char ch = s->pattern[s->length - 1 - loc];
        if (ch == '1') {
            if (s->isHalfweight) return 0;
            if (n_ones >= 15u || b_ry >= 15u) return 0;
            m_ry |= 1ULL << (2 * loc);
            m_ag |= 1ULL << (2 * loc + 1);
            ry_pos[b_ry++] = (uint8_t)(2 * loc);
            ag_pos[b_ag++] = (uint8_t)(2 * loc + 1);
            ag_src_bit[n_ones++] = (uint32_t)(2 * loc + 1);
        } else if (ch == 'T' || ch == 't') {
            if (b_ry >= 15u) return 0;
            m_ry |= 1ULL << (2 * loc);
            ry_pos[b_ry++] = (uint8_t)(2 * loc);
            n_t++;
        } else if (ch == '0' || ch == 'X' || ch == 'x') {
            // don't-care
        } else {
            return 0;
        }
    }

    uint32_t ry_b = n_ones + n_t;
    uint32_t ag_b = n_ones;
    if (ry_b < 1u || ry_b > 15u || ag_b > 15u) return 0;
    if (ry_b + ag_b > 24u) return 0;
    if (s->isHalfweight && s->withTrans != 0) return 0;

    memset(rank_to_ag_bit, 0, 16 * sizeof(uint16_t));
    if (s->withTrans == 1 && ag_b > 0) {
        if (!s->transFlips) return 0;
        uint32_t n_flips = 0;
        while (s->transFlips[n_flips] != 0) n_flips++;
        if (n_flips != ag_b) return 0;

        uint32_t seen_mask = 0;
        for (uint32_t b = 0; b < ag_b; b++) {
            u32 flip_packed = apply_seed(s, 1ULL << ag_src_bit[b]);
            int found_r = -1;
            for (uint32_t r = 0; r < n_flips; r++) {
                if (s->transFlips[r] == flip_packed) {
                    found_r = (int)r;
                    break;
                }
            }
            if (found_r < 0) return 0;
            seen_mask |= (1u << found_r);
            rank_to_ag_bit[found_r] = (uint16_t)(1u << b);
        }
        if (seen_mask != ((1u << n_flips) - 1u)) return 0;
    }

    *out_ry      = m_ry;
    *out_ag      = m_ag;
    *out_ry_bits = ry_b;
    *out_ag_bits = ag_b;
    return 1;
}

int fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats) {
    static int g_force_stock_checked = 0;
    static int g_force_stock_on      = 0;
    if (__builtin_expect(!g_force_stock_checked, 0)) {
        const char *e = getenv("RC_LASTZ_FORCE_STOCK_REF");
        if (!e) e = getenv("LASTZ_FORCE_STOCK_REF");
        g_force_stock_on = (e != NULL && e[0] == '1');
        g_force_stock_checked = 1;
    }
    if (__builtin_expect(g_force_stock_on, 0)) return 0;
    if (has_debug_or_stats) return 0;
    if (!p || !target || !target->v) return 0;
    if (p->inferScores || p->capsule != NULL || p->writeCapsule || p->anchorsFile != NULL) return 0;
    if (p->showPosTable != spt_dont || !p->doSeedSearch) return 0;
    if (p->targetIsQuantum || p->queryIsQuantum) return 0;
    if (target->fileType == seq_type_qdna) return 0;
    if (query != NULL && (query->fileType == seq_type_qdna || query->choresFile != NULL)) return 0;
    if (p->choresFilename != NULL) return 0;
    if (p->upperCharToBits != upper_nuc_to_bits) return 0;
#ifndef forbidBandWidth
    if (p->bandWidth != 0) return 0;
#endif
#ifdef densityFiltering
    if (p->maxDensity != 0) return 0;
#endif
    if (p->wordCountKeep > 0 || p->wordCountLimit > 0 || p->dynamicMasking > 0 || p->reportCensus) return 0;
    if (p->twinMinSpan > 0 || p->basicHitType != hitSimple || p->minMatches >= 0 || p->noHitFiltering) return 0;
    if (p->gfExtend != gfexXDrop || p->xDropUntrimmed) return 0;
    if (p->hspThreshold.t != 'S' || p->reportEntropy || p->hspImmediate || p->searchLimit > 0) return 0;
    if (p->showStats || p->reportStats || p->statsFilename != NULL) return 0;
    if (seed_search_dbgDumpRawHits || seed_search_dbgShowHits || seed_search_dbgShowCoverage || seed_search_dbgShowRejections) return 0;
    if (p->step < 1u) return 0;

    uint64_t m_ry, m_ag;
    uint32_t ry_b, ag_b;
    uint16_t tmp_r2b[16];
    uint8_t  tmp_rp[16], tmp_ap[16];
    return arm_parse_seed_masks(p->hitSeed, &m_ry, &m_ag, &ry_b, &ag_b, tmp_r2b, tmp_rp, tmp_ap);
}

int fast_lastz_cli_is_active(void) {
    return g_arm.active;
}

static inline score arm_clamp_xdrop_sub(score sv, score bad_clamp) {
    return (sv < bad_clamp) ? bad_clamp : sv;
}

static void arm_build_xdrop_lut(ArmCliEngine *ctx, const scoreset *ms, score xDrop, int has_partitions) {
    memset(ctx->mcls_q, 0x80, sizeof(ctx->mcls_q));
    memset(ctx->mcls_t, 0x80, sizeof(ctx->mcls_t));
    memset(ctx->msub64, 0, sizeof(ctx->msub64));
    memset(ctx->msub8,  0, sizeof(ctx->msub8));
    ctx->xdrop16_safe = 0;
    ctx->xdrop8_safe  = 0;
    ctx->t_has_sent   = 0;
    ctx->q_has_sent   = 0;
    ctx->max_sub      = 100;

    if (!ms || xDrop < 0 || xDrop > 15000) return;

    const score bad_clamp = -(xDrop + 256);
    static const uint8_t prio_chars[] = {
        0,
        'A', 'C', 'G', 'T',
        'a', 'c', 'g', 't',
        'N', 'n', 'X', 'x',
        'B', 'D', 'H', 'K', 'M', 'R', 'S', 'V', 'W', 'Y',
        'b', 'd', 'h', 'k', 'm', 'r', 's', 'v', 'w', 'y'
    };

    uint8_t accepted[64];
    int     n_acc = 0;
    uint8_t cls_reps[8];
    int     n_cls = 0;
    size_t  start_pi = has_partitions ? 0 : 1;

    for (size_t pi = start_pi; pi < sizeof(prio_chars); pi++) {
        uint8_t ch = prio_chars[pi];
        int range_ok = 1;
        score self_s = arm_clamp_xdrop_sub(ms->sub[ch][ch], bad_clamp);
        if (self_s < -16000 || self_s > 500) range_ok = 0;
        for (int a = 0; a < n_acc && range_ok; a++) {
            uint8_t other = accepted[a];
            score s1 = arm_clamp_xdrop_sub(ms->sub[ch][other], bad_clamp);
            score s2 = arm_clamp_xdrop_sub(ms->sub[other][ch], bad_clamp);
            if (s1 < -16000 || s1 > 500 || s2 < -16000 || s2 > 500) range_ok = 0;
        }
        if (!range_ok) continue;

        int matched_c = -1;
        for (int c = 0; c < n_cls; c++) {
            uint8_t rep = cls_reps[c];
            if (arm_clamp_xdrop_sub(ms->sub[ch][ch], bad_clamp)  != arm_clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp) ||
                arm_clamp_xdrop_sub(ms->sub[ch][rep], bad_clamp) != arm_clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp) ||
                arm_clamp_xdrop_sub(ms->sub[rep][ch], bad_clamp) != arm_clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp)) {
                continue;
            }
            int eq = 1;
            for (int a = 0; a < n_acc; a++) {
                uint8_t other = accepted[a];
                if (arm_clamp_xdrop_sub(ms->sub[ch][other], bad_clamp) != arm_clamp_xdrop_sub(ms->sub[rep][other], bad_clamp) ||
                    arm_clamp_xdrop_sub(ms->sub[other][ch], bad_clamp) != arm_clamp_xdrop_sub(ms->sub[other][rep], bad_clamp)) {
                    eq = 0;
                    break;
                }
            }
            if (eq) { matched_c = c; break; }
        }
        if (matched_c < 0) {
            if (n_cls >= 7) continue;
            matched_c = n_cls++;
            cls_reps[matched_c] = ch;
        }
        accepted[n_acc++] = ch;
        ctx->mcls_q[ch]   = (uint8_t)matched_c;
        ctx->mcls_t[ch]   = (uint8_t)matched_c;
    }

    if (n_cls == 0 || ctx->mcls_q['A'] >= 7u || ctx->mcls_q['C'] >= 7u ||
        ctx->mcls_q['G'] >= 7u || ctx->mcls_q['T'] >= 7u) {
        return;
    }

    for (int ch = 0; ch < 128; ch++) {
        if (ctx->mcls_q[ch] >= 7u) {
            ctx->mcls_q[ch] = 7u;
            ctx->mcls_t[ch] = 7u;
        }
    }

    for (int a = 0; a < 8; a++) {
        for (int b = 0; b < 8; b++) {
            if (a >= n_cls || b >= n_cls) {
                ctx->msub64[(a << 3) | b] = (int16_t)30000;
                ctx->msub8 [(a << 3) | b] = (int8_t)-128;
            } else {
                score sv = arm_clamp_xdrop_sub(ms->sub[cls_reps[a]][cls_reps[b]], bad_clamp);
                ctx->msub64[(a << 3) | b] = (int16_t)sv;
                if (cls_reps[a] == 0 || cls_reps[b] == 0 || sv < -127 || sv > 127) {
                    ctx->msub8[(a << 3) | b] = (int8_t)-128;
                } else {
                    ctx->msub8[(a << 3) | b] = (int8_t)sv;
                }
            }
        }
    }

    for (int i = 0; i < n_acc; i++) {
        uint8_t ci = accepted[i];
        for (int j = 0; j < n_acc; j++) {
            uint8_t cj = accepted[j];
            score want = arm_clamp_xdrop_sub(ms->sub[ci][cj], bad_clamp);
            if ((score)ctx->msub64[(ctx->mcls_t[ci] << 3) | ctx->mcls_q[cj]] != want) {
                return;
            }
        }
    }

    score max_s = 1;
    for (int c1 = 1; c1 < 128; c1++) {
        for (int c2 = 1; c2 < 128; c2++) {
            if (ms->sub[c1][c2] > max_s) max_s = ms->sub[c1][c2];
        }
    }
    if (max_s > 500) return;

    int hard_stop_ok = 1;
    for (int a = 0; a < n_cls; a++) {
        for (int b = 0; b < n_cls; b++) {
            int idx = (a << 3) | b;
            if (ctx->msub8[idx] == (int8_t)-128 && (score)ctx->msub64[idx] >= -xDrop) {
                hard_stop_ok = 0;
            }
        }
    }

    ctx->max_sub      = (int32_t)max_s;
    ctx->xdrop16_safe = 1;
    ctx->xdrop8_safe  = hard_stop_ok ? 2 : 1;
}

static int arm_encode_mcls(u8 *dst, const u8 *src, uint32_t len, const uint8_t *lut, uint8_t sent_val, int *out_has_sent) {
    uint32_t i = 0;
    int has_sent = 0;
#if defined(__ARM_FEATURE_SVE2)
    if (svcntb() == 64u && len >= 64u) {
        const svbool_t pg = svptrue_b8();
        const svuint8x2_t v_lut = svcreate2_u8(svld1_u8(pg, lut), svld1_u8(pg, lut + 64));
        const svuint8_t v_sent  = svdup_n_u8(sent_val);
        svuint8_t v_hi = svdup_n_u8(0u);
        svbool_t  p_st = svpfalse_b();
        for (; i + 64u <= len; i += 64u) {
            svuint8_t v_in  = svld1_u8(pg, src + i);
            svuint8_t v_out = svtbl2_u8(v_lut, v_in);
            v_hi = svorr_u8_x(pg, v_hi, v_in);
            p_st = svorr_b_z(pg, p_st, svcmpeq_u8(pg, v_out, v_sent));
            svst1_u8(pg, dst + i, v_out);
        }
        if (svptest_any(pg, svcmpge_n_u8(pg, v_hi, 128u))) {
            *out_has_sent = 1;
            return 0;
        }
        if (svptest_any(pg, p_st)) has_sent = 1;
    }
#endif
    for (; i < len; i++) {
        uint8_t ch = src[i];
        if (ch >= 128u) {
            *out_has_sent = 1;
            return 0;
        }
        uint8_t c = lut[ch];
        dst[i] = c;
        if (c == sent_val) has_sent = 1;
    }
    *out_has_sent = has_sent;
    return 1;
}

static int arm_encode_mcls4(u8 *dst4, const u8 *src, uint32_t len, const uint8_t *lut, int *out_has_sent) {
    uint32_t i = 0;
    int has_sent = 0;
#if defined(__ARM_FEATURE_SVE2)
    if (svcntb() == 64u && len >= 128u) {
        const svbool_t pg = svptrue_b8();
        const svuint8x2_t v_lut = svcreate2_u8(svld1_u8(pg, lut), svld1_u8(pg, lut + 64));
        const svuint8_t v_sent  = svdup_n_u8(7u);
        svuint8_t v_hi = svdup_n_u8(0u);
        svbool_t  p_st = svpfalse_b();
        for (; i + 128u <= len; i += 128u) {
            svuint8_t v0 = svld1_u8(pg, src + i);
            svuint8_t v1 = svld1_u8(pg, src + i + 64u);
            svuint8_t c0 = svtbl2_u8(v_lut, v0);
            svuint8_t c1 = svtbl2_u8(v_lut, v1);
            v_hi = svorr_u8_x(pg, v_hi, svorr_u8_x(pg, v0, v1));
            p_st = svorr_b_z(pg, p_st, svorr_b_z(pg, svcmpeq_u8(pg, c0, v_sent), svcmpeq_u8(pg, c1, v_sent)));
            svuint8_t ve  = svuzp1_u8(c0, c1);
            svuint8_t vo  = svuzp2_u8(c0, c1);
            svuint8_t vpk = svorr_u8_x(pg, ve, svlsl_n_u8_x(pg, vo, 4));
            svst1_u8(pg, dst4 + (i >> 1), vpk);
        }
        if (svptest_any(pg, svcmpge_n_u8(pg, v_hi, 128u))) {
            *out_has_sent = 1;
            return 0;
        }
        if (svptest_any(pg, p_st)) has_sent = 1;
    }
#endif
    for (; i + 2u <= len; i += 2u) {
        uint8_t ch0 = src[i], ch1 = src[i + 1u];
        if ((ch0 | ch1) >= 128u) {
            *out_has_sent = 1;
            return 0;
        }
        uint8_t c0 = lut[ch0], c1 = lut[ch1];
        if (c0 == 7u || c1 == 7u) has_sent = 1;
        dst4[i >> 1] = (uint8_t)(c0 | (uint8_t)(c1 << 4));
    }
    if (i < len) {
        uint8_t ch0 = src[i];
        if (ch0 >= 128u) {
            *out_has_sent = 1;
            return 0;
        }
        uint8_t c0 = lut[ch0];
        if (c0 == 7u) has_sent = 1;
        dst4[i >> 1] = c0;
    }
    *out_has_sent = has_sent;
    return 1;
}

// ============================================================================
// 4. SVE2 Seed Extraction & 256-Partition Parallel CSR Target Builder
// ============================================================================

static uint32_t arm_extract_seeds_chunk(
    const ArmCliEngine *ctx,
    const u8 *seq,
    uint32_t c_beg,
    uint32_t c_end,
    uint32_t pos_base,     // 0 for target (stores pos1), q_beg for query (stores pos2 - q_beg)
    uint32_t step,
    uint32_t part_shift,
    uint64_t *pack_out,
    uint32_t *part_cnt
) {
    const uint32_t seed_len = ctx->seed_len;
    const s8 *u2b           = upper_nuc_to_bits;

    uint32_t scan_beg = (c_beg >= seed_len - 1u) ? (c_beg - (seed_len - 1u)) : 0u;
    uint64_t w   = 0ULL;
    uint32_t run = 0u;
    uint32_t n   = 0u;
    uint32_t i   = scan_beg;

    for (; i < c_beg; i++) {
        int8_t b = u2b[seq[i]];
        if (b < 0) { run = 0u; w = 0ULL; }
        else       { w = (w << 2) | (uint64_t)(uint8_t)b; run++; }
    }

#if defined(__ARM_FEATURE_SVE2)
    if (svcntb() == 64u && (c_end - i) >= 64u) {
        const svbool_t pg = svptrue_b8();
        const svuint8x2_t v_u2b = svcreate2_u8(
            svld1_u8(pg, ctx->u2b_128 + 0),
            svld1_u8(pg, ctx->u2b_128 + 64)
        );
#if defined(__ARM_FEATURE_SVE2_BITPERM)
        const svuint64_t v_mry = svdup_n_u64(ctx->mask_ry);
        const svuint64_t v_mag = svdup_n_u64(ctx->mask_ag);
        const uint32_t   ag_b  = ctx->ag_bits;
        uint64_t w64[64] __attribute__((aligned(64)));
        uint32_t k64[64] __attribute__((aligned(64)));
#endif
        uint8_t bbuf[64] __attribute__((aligned(64)));

        for (; i + 64u <= c_end; i += 64u) {
            svuint8_t v_in  = svld1_u8(pg, seq + i);
            svuint8_t v_b2  = svtbl2_u8(v_u2b, v_in);
            svbool_t  p_bad = svcmpge_n_u8(pg, svorr_u8_x(pg, v_b2, v_in), 128u);

            if (!svptest_any(pg, svnot_b_z(pg, p_bad))) {
                run = 0u; w = 0ULL;
                continue;
            }
            svst1_u8(pg, bbuf, v_b2);

            if (!svptest_any(pg, p_bad)) {
                uint32_t k = 0u;
                if (run < seed_len - 1u) {
                    uint32_t need = (seed_len - 1u) - run;
                    for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
                }
                if (step == 1u) {
#if defined(__ARM_FEATURE_SVE2_BITPERM)
                    uint32_t k0    = k;
                    uint32_t cnt64 = 64u - k0;
                    for (uint32_t u = 0u; u < cnt64; u++) {
                        w = (w << 2) | (uint64_t)bbuf[k0 + u];
                        w64[u] = w;
                    }
                    uint32_t vec_end = cnt64 & ~7u;
                    for (uint32_t u = 0u; u < vec_end; u += 8u) {
                        arm_extract_keys_8_sve2(w64 + u, v_mry, v_mag, ag_b, k64 + u);
                    }
                    for (uint32_t u = vec_end; u < cnt64; u++) {
                        k64[u] = arm_extract_key_scalar(ctx, w64[u]);
                    }
                    uint32_t base_pos = (i + k0 + 1u) - pos_base;
                    for (uint32_t u = 0u; u < cnt64; u++) {
                        uint32_t key = k64[u];
                        pack_out[n++] = ((uint64_t)(base_pos + u) << 24) | (uint64_t)key;
                        part_cnt[key >> part_shift]++;
                    }
#else
                    for (; k < 64u; k++) {
                        w = (w << 2) | (uint64_t)bbuf[k];
                        uint32_t key = arm_extract_key_scalar(ctx, w);
                        pack_out[n++] = ((uint64_t)((i + k + 1u) - pos_base) << 24) | (uint64_t)key;
                        part_cnt[key >> part_shift]++;
                    }
#endif
                } else {
                    for (; k < 64u; k++) {
                        w = (w << 2) | (uint64_t)bbuf[k];
                        uint32_t pos = i + k + 1u;
                        if ((pos % step) == 0u) {
                            uint32_t key = arm_extract_key_scalar(ctx, w);
                            pack_out[n++] = ((uint64_t)(pos - pos_base) << 24) | (uint64_t)key;
                            part_cnt[key >> part_shift]++;
                        }
                    }
                }
                run += 64u;
            } else {
                for (uint32_t k = 0u; k < 64u; k++) {
                    uint8_t b = bbuf[k];
                    if (b >= 4u || seq[i + k] >= 128u) {
                        run = 0u; w = 0ULL;
                    } else {
                        w = (w << 2) | (uint64_t)b;
                        run++;
                        if (run >= seed_len) {
                            uint32_t pos = i + k + 1u;
                            if (step == 1u || (pos % step) == 0u) {
                                uint32_t key = arm_extract_key_scalar(ctx, w);
                                pack_out[n++] = ((uint64_t)(pos - pos_base) << 24) | (uint64_t)key;
                                part_cnt[key >> part_shift]++;
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    for (; i < c_end; i++) {
        int8_t b = u2b[seq[i]];
        if (b < 0) { run = 0u; w = 0ULL; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= seed_len) {
            uint32_t pos = i + 1u;
            if (step == 1u || (pos % step) == 0u) {
                uint32_t key = arm_extract_key_scalar(ctx, w);
                pack_out[n++] = ((uint64_t)(pos - pos_base) << 24) | (uint64_t)key;
                part_cnt[key >> part_shift]++;
            }
        }
    }
    return n;
}

void fast_lastz_cli_build_target(seq *target, control *p) {
    double _tb0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    ArmCliEngine *ctx = &g_arm;
    arm_ensure_init(ctx);

    if (!arm_parse_seed_masks(p->hitSeed,
                              &ctx->mask_ry, &ctx->mask_ag,
                              &ctx->ry_bits, &ctx->ag_bits,
                              ctx->rank_to_ag_bit,
                              ctx->ry_pos, ctx->ag_pos)) {
        ctx->active = 0;
        return;
    }

    ctx->seed_len   = (uint32_t)p->hitSeed->length;
    ctx->tot_bits   = ctx->ry_bits + ctx->ag_bits;
    ctx->with_trans = (uint32_t)p->hitSeed->withTrans;
    ctx->step       = p->step;
    ctx->active     = 1;

    int has_parts = (target->partition.p != NULL) ||
                    (p->seq2 != NULL && p->seq2->partition.p != NULL);
    arm_build_xdrop_lut(ctx, p->maskedScoring, p->xDrop, has_parts);

    const uint32_t t_len = target->len;
    if (t_len < ctx->seed_len) {
        ctx->n_t_seeds = 0u;
        ctx->t_cls_ok  = 0;
        if (g_cli_prof_on) g_prof_build_s += cli_now_sec() - _tb0;
        return;
    }

    const uint32_t key_space = 1u << ctx->tot_bits;
    const uint32_t bm_words  = (key_space + 63u) >> 6;
    ctx->csr_bm_words        = bm_words;

    if (bm_words + 4u > ctx->csr_bm_cap) {
        arm_hot_free(ctx->csr_bm,   &ctx->csr_bm_msz);
        arm_hot_free(ctx->csr_rank, &ctx->csr_rank_msz);
        ctx->csr_bm_cap   = bm_words + 4u;
        ctx->csr_rank_cap = bm_words + 4u;
        ctx->csr_bm   = (uint64_t *)arm_tier_alloc((size_t)ctx->csr_bm_cap * sizeof(uint64_t),
                                                   &ctx->csr_bm_msz, ARM_HBM_TIER_CSR);
        ctx->csr_rank = (uint32_t *)arm_tier_alloc((size_t)ctx->csr_rank_cap * sizeof(uint32_t),
                                                   &ctx->csr_rank_msz, ARM_HBM_TIER_CSR);
    }

    int nth = fast_lastz_cli_get_threads();
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    if (nth < 1) nth = 1;

    uint32_t n_parts = 1u;
    uint32_t part_shift = ctx->tot_bits;
    if (ctx->tot_bits >= 14u) {
        n_parts    = 256u;
        part_shift = ctx->tot_bits - 8u;
    } else if (ctx->tot_bits >= 8u) {
        n_parts    = 16u;
        part_shift = ctx->tot_bits - 4u;
    } else {
        n_parts    = 1u;
        part_shift = ctx->tot_bits;
    }
    const uint32_t part_size = key_space / n_parts;
    const uint32_t part_mask = part_size - 1u;
    const uint32_t w_per_p   = bm_words / n_parts;

    uint32_t n_chunks = 1u;
    if (nth >= 2 && t_len >= 262144u) {
        n_chunks = (t_len + 262143u) / 262144u;
        if (n_chunks < (uint32_t)nth * 2u) n_chunks = (uint32_t)nth * 2u;
        if (n_chunks > 256u) n_chunks = 256u;
    }

    uint64_t **chunk_buf  = (uint64_t **)calloc(n_chunks, sizeof(uint64_t *));
    uint32_t  *chunk_len  = (uint32_t  *)calloc(n_chunks, sizeof(uint32_t));
    uint32_t  *chunk_pcnt = (uint32_t  *)calloc((size_t)n_chunks * n_parts, sizeof(uint32_t));
    if (!chunk_buf || !chunk_len || !chunk_pcnt) { perror("calloc build chunks"); exit(1); }

    int t_cls_ok = 0, t_has_sent = 0;
    const uint32_t t_cls4_bytes = (t_len + 1u) >> 1;
    if (ctx->xdrop16_safe) {
        arm_ensure_u8_tier(&ctx->t_cls4, &ctx->t_cls4_cap, &ctx->t_cls4_msz,
                           t_cls4_bytes + 128u, ARM_HBM_TIER_SEQ);
        memset(ctx->t_cls4 + t_cls4_bytes, 0, 128u);
        t_cls_ok = 1;
    }
    int *chunk_cls_ok   = (int *)calloc(n_chunks, sizeof(int));
    int *chunk_cls_sent = (int *)calloc(n_chunks, sizeof(int));

#if defined(FAST_LASTZ_USE_OPENMP)
    #pragma omp parallel for schedule(runtime) num_threads(nth) if(n_chunks > 1 && nth > 1)
#endif
    for (uint32_t c = 0u; c < n_chunks; c++) {
        uint32_t c_beg = (c == 0u) ? 0u : ((uint32_t)(((uint64_t)c * t_len) / n_chunks) & ~1u);
        uint32_t c_end = (c + 1u == n_chunks) ? t_len : ((uint32_t)(((uint64_t)(c + 1u) * t_len) / n_chunks) & ~1u);
        uint32_t max_c = ((c_end - c_beg) / ctx->step) + 64u;
        uint64_t *buf  = (uint64_t *)cli_alloc64((size_t)max_c * sizeof(uint64_t));
        uint32_t *pcnt = chunk_pcnt + (size_t)c * n_parts;
        chunk_buf[c]   = buf;
        chunk_len[c]   = arm_extract_seeds_chunk(ctx, target->v, c_beg, c_end, 0u, ctx->step, part_shift, buf, pcnt);
        if (ctx->xdrop16_safe) {
            int l_sent = 0;
            chunk_cls_ok[c]   = arm_encode_mcls4(ctx->t_cls4 + (c_beg >> 1), target->v + c_beg,
                                                 c_end - c_beg, ctx->mcls_t, &l_sent);
            chunk_cls_sent[c] = l_sent;
        }
    }

    if (ctx->xdrop16_safe) {
        for (uint32_t c = 0u; c < n_chunks; c++) {
            t_cls_ok   &= chunk_cls_ok[c];
            t_has_sent |= chunk_cls_sent[c];
        }
    }
    ctx->t_cls_ok   = t_cls_ok;
    ctx->t_has_sent = t_has_sent;
    free(chunk_cls_ok);
    free(chunk_cls_sent);

    uint32_t *part_base   = (uint32_t *)calloc((size_t)n_parts + 1u, sizeof(uint32_t));
    uint32_t *chunk_poff  = (uint32_t *)calloc((size_t)n_chunks * n_parts, sizeof(uint32_t));
    uint32_t  total_seeds = 0u;
    for (uint32_t pt = 0u; pt < n_parts; pt++) {
        part_base[pt] = total_seeds;
        for (uint32_t c = 0u; c < n_chunks; c++) {
            chunk_poff[(size_t)c * n_parts + pt] = total_seeds;
            total_seeds += chunk_pcnt[(size_t)c * n_parts + pt];
        }
    }
    part_base[n_parts] = total_seeds;
    ctx->n_t_seeds     = total_seeds;

    if (total_seeds == 0u) {
        memset(ctx->csr_bm, 0, (size_t)bm_words * sizeof(uint64_t));
        memset(ctx->csr_rank, 0, (size_t)bm_words * sizeof(uint32_t));
        for (uint32_t c = 0u; c < n_chunks; c++) free(chunk_buf[c]);
        free(chunk_buf); free(chunk_len); free(chunk_pcnt);
        free(part_base); free(chunk_poff);
        if (g_cli_prof_on) g_prof_build_s += cli_now_sec() - _tb0;
        return;
    }

    if (total_seeds + 64u > ctx->pos_cap) {
        uint32_t nc = arm_next_pow2(total_seeds + 64u);
        arm_hot_free(ctx->pos_arr, &ctx->pos_msz);
        ctx->pos_arr = (uint32_t *)arm_tier_alloc((size_t)nc * sizeof(uint32_t),
                                                  &ctx->pos_msz, ARM_HBM_TIER_CSR);
        ctx->pos_cap = nc;
    }

    uint64_t *part_pk = (uint64_t *)cli_alloc64((size_t)total_seeds * sizeof(uint64_t));
#if defined(FAST_LASTZ_USE_OPENMP)
    #pragma omp parallel for schedule(runtime) num_threads(nth) if(n_chunks > 1 && nth > 1)
#endif
    for (uint32_t c = 0u; c < n_chunks; c++) {
        const uint64_t *src = chunk_buf[c];
        const uint32_t  len = chunk_len[c];
        uint32_t *poff = chunk_poff + (size_t)c * n_parts;
        for (uint32_t k = 0u; k < len; k++) {
            uint64_t pk = src[k];
            uint32_t pt = (uint32_t)((pk & 0xFFFFFFULL) >> part_shift);
            part_pk[poff[pt]++] = pk;
        }
        free(chunk_buf[c]);
        chunk_buf[c] = NULL;
    }
    free(chunk_buf);
    free(chunk_len);
    free(chunk_pcnt);
    free(chunk_poff);

    uint32_t *part_nonempty = (uint32_t *)calloc(n_parts, sizeof(uint32_t));
    uint32_t **part_offs_tmp = (uint32_t **)calloc(n_parts, sizeof(uint32_t *));

#if defined(FAST_LASTZ_USE_OPENMP)
    #pragma omp parallel for schedule(runtime) num_threads(nth) if(n_parts > 1 && nth > 1)
#endif
    for (uint32_t pt = 0u; pt < n_parts; pt++) {
        uint32_t pb = part_base[pt];
        uint32_t pe = part_base[pt + 1u];
        uint64_t *bm_p = ctx->csr_bm + (size_t)pt * w_per_p;
        memset(bm_p, 0, (size_t)w_per_p * sizeof(uint64_t));
        if (pb == pe) continue;

        uint32_t *lcnt = (uint32_t *)calloc(part_size, sizeof(uint32_t));
        if (!lcnt) { perror("calloc lcnt"); exit(1); }

        for (uint32_t idx = pb; idx < pe; idx++) {
            lcnt[part_pk[idx] & part_mask]++;
        }

        uint32_t non_empty = 0u;
        uint32_t cur = pb;
        for (uint32_t k = 0u; k < part_size; k++) {
            uint32_t cnt = lcnt[k];
            if (cnt > 0u) {
                bm_p[k >> 6] |= (1ULL << (k & 63u));
                lcnt[k] = cur;
                cur += cnt;
                non_empty++;
            }
        }
        part_nonempty[pt] = non_empty;

        uint32_t *po = (uint32_t *)malloc((size_t)non_empty * sizeof(uint32_t));
        uint32_t oi = 0u;
        for (uint32_t w = 0u; w < w_per_p; w++) {
            uint64_t bits = bm_p[w];
            while (bits) {
                uint32_t tz = (uint32_t)__builtin_ctzll(bits);
                po[oi++] = lcnt[(w << 6) | tz];
                bits &= bits - 1ULL;
            }
        }
        part_offs_tmp[pt] = po;

        uint32_t *pos_out = ctx->pos_arr;
        for (uint32_t idx = pe; idx > pb; ) {
            uint64_t pk = part_pk[--idx];
            pos_out[lcnt[pk & part_mask]++] = (uint32_t)(pk >> 24);
        }
        free(lcnt);
    }
    free(part_pk);

    uint32_t total_nonempty = 0u;
    uint32_t *part_gid_base = (uint32_t *)malloc((size_t)(n_parts + 1u) * sizeof(uint32_t));
    for (uint32_t pt = 0u; pt < n_parts; pt++) {
        part_gid_base[pt] = total_nonempty;
        total_nonempty += part_nonempty[pt];
    }
    part_gid_base[n_parts] = total_nonempty;

    if (total_nonempty + 16u > ctx->csr_off_cap) {
        uint32_t nc = arm_next_pow2(total_nonempty + 16u);
        arm_hot_free(ctx->csr_off, &ctx->csr_off_msz);
        ctx->csr_off     = (uint32_t *)arm_tier_alloc((size_t)nc * sizeof(uint32_t),
                                                      &ctx->csr_off_msz, ARM_HBM_TIER_CSR);
        ctx->csr_off_cap = nc;
    }

#if defined(FAST_LASTZ_USE_OPENMP)
    #pragma omp parallel for schedule(runtime) num_threads(nth) if(n_parts > 1 && nth > 1)
#endif
    for (uint32_t pt = 0u; pt < n_parts; pt++) {
        uint32_t r = part_gid_base[pt];
        const uint64_t *bm_p = ctx->csr_bm + (size_t)pt * w_per_p;
        uint32_t *rk_p       = ctx->csr_rank + (size_t)pt * w_per_p;
        for (uint32_t w = 0u; w < w_per_p; w++) {
            rk_p[w] = r;
            r += (uint32_t)__builtin_popcountll(bm_p[w]);
        }
        if (part_nonempty[pt] > 0u) {
            memcpy(ctx->csr_off + part_gid_base[pt], part_offs_tmp[pt],
                   (size_t)part_nonempty[pt] * sizeof(uint32_t));
            free(part_offs_tmp[pt]);
        }
    }
    ctx->csr_off[total_nonempty] = total_seeds;

    free(part_base);
    free(part_nonempty);
    free(part_offs_tmp);
    free(part_gid_base);

    if (g_cli_prof_on) g_prof_build_s += cli_now_sec() - _tb0;
}

// ============================================================================
// 5. Self-Comparison Bounds & Exact HSP Candidate Finalization
// ============================================================================

static inline uint32_t arm_csr_first_lt(const uint32_t *parr, uint32_t b, uint32_t e, uint32_t lim1) {
    if (b >= e || parr[e - 1u] >= lim1) return e;
    if (parr[b] < lim1) return b;
    uint32_t lo = b, hi = e - 1u;
    while (hi - lo > 1u) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (parr[mid] >= lim1) lo = mid;
        else                   hi = mid;
    }
    return hi;
}

static inline uint32_t arm_self_part_lim1(
    const seqpartition *sp,
    uint32_t s2,
    uint32_t seed_len,
    uint32_t * restrict p_ix
) {
    const partition * restrict pp = sp->p;
    const uint32_t n_part = sp->len;
    uint32_t ix = *p_ix;
    if (__builtin_expect(!(ix < n_part && s2 > pp[ix].sepBefore && s2 < pp[ix].sepAfter), 0)) {
        if (ix + 1u < n_part && s2 > pp[ix + 1u].sepBefore && s2 < pp[ix + 1u].sepAfter) {
            ix++;
        } else {
            uint32_t lo = 0u, hi = n_part;
            while (hi - lo > 1u) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (s2 < pp[mid].sepBefore) hi = mid;
                else                        lo = mid;
            }
            ix = lo;
        }
        *p_ix = ix;
    }
    uint64_t v = (uint64_t)pp[ix].sepBefore + (uint64_t)pp[ix].sepAfter + (uint64_t)seed_len - (uint64_t)s2;
    return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
}

static inline uint32_t arm_self_lim1(
    uint32_t pos2,
    int self_mode,
    uint64_t opp_sum,
    uint32_t seed_len,
    const seqpartition *sp,
    uint32_t * restrict p_ix
) {
    if (self_mode == 1) return pos2;
    if (self_mode == 2) {
        uint64_t v = opp_sum - (uint64_t)pos2;
        return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
    }
    return arm_self_part_lim1(sp, pos2 - seed_len, seed_len, p_ix);
}

static inline int arm_eval_hsp_candidate(
    const u8 *t_v, const u8 *q_v,
    uint32_t pos1, uint32_t pos2, int32_t diag,
    uint32_t stop_l_pos, uint32_t stop_r_pos,
    const hitprocinfo *hp,
    uint32_t *out_p1, uint32_t *out_p2, uint32_t *out_len, score *out_sim
) {
    const score xDrop = hp->xDrop;
    const scorerow *sub = hp->scoring->sub;

    const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *stop_l = t_v + stop_l_pos;
    const u8 *ls = s1;
    score rs = 0, leftScore = 0;
    while (s1 > stop_l && rs >= leftScore - xDrop) {
        rs += sub[*(--s1)][*(--s2)];
        if (rs > leftScore) { ls = s1; leftScore = rs; }
    }
    uint32_t leftLen = (uint32_t)((t_v + pos1) - ls);

    s1 = t_v + pos1; s2 = q_v + pos2;
    const u8 *stop_r = t_v + stop_r_pos, *rst = s1;
    score rightScore = 0; rs = 0;
    while (s1 < stop_r && rs >= rightScore - xDrop) {
        rs += sub[*(s1++)][*(s2++)];
        if (rs > rightScore) { rst = s1; rightScore = rs; }
    }
    uint32_t rightLen = (uint32_t)(rst - (t_v + pos1));

    score similarity = leftScore + rightScore;
    if (similarity < hp->hspThreshold.s) return 0;

    uint32_t hsp_pos1 = pos1 + rightLen;
    uint32_t hsp_pos2 = (uint32_t)((int32_t)hsp_pos1 - diag);
    uint32_t hsp_len  = leftLen + rightLen;

    if (hp->entropicHsp && similarity >= hp->hspZeroThreshold && similarity <= 3 * hp->hspThreshold.s) {
        double q = entropy((u8 *)(t_v + hsp_pos1 - hsp_len),
                           (u8 *)(q_v + hsp_pos2 - hsp_len),
                           (int)hsp_len);
        similarity = (score)(similarity * q);
        if (similarity < hp->hspThreshold.s) return 0;
    }

    *out_p1  = hsp_pos1;
    *out_p2  = hsp_pos2;
    *out_len = hsp_len;
    *out_sim = similarity;
    return 1;
}

// ============================================================================
// 6. Native 512-bit SVE2 + i8mm Hoisted X-Drop Engines
//    - Single 64-byte load unpacks [pos1-64 .. pos1+31] from 4-bit t_cls4
//    - Deferred rightward prefix-max (`svbrkb_b_z`)
//    - 6-instruction `svusdot_s32` fast left pre-rejecter (~98% instant drop)
//      with exact 4-prefix `svusdot_s32` Stage A/B fallback for the ~2% survivors!
// ============================================================================

static inline int arm_xdrop_hit_scalar_exact(
    uint64_t * restrict my_diag,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    const scorerow * restrict sub,
    const u8 * restrict t_v, uint32_t t_len,
    const u8 * restrict q_v, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    uint32_t *out_stop_l,
    uint32_t *out_stop_r
) {
    const int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
    const uint32_t slot  = ((uint32_t)diag) & (ARM_DIAG_PER_BKT - 1u);
    const uint64_t entry = my_diag[slot];
    const uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
    if (oldDiagEnd > pos2 - seed_len) return 0;

    const int32_t  block2     = (int32_t)oldDiagEnd;
    const uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
    const int32_t  rlim       = (int32_t)q_len + diag;
    const uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;

    score rightScore = 0, runScore = 0;
    const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *s1_end = t_v + stop_r_pos;
    while (s1 < s1_end && runScore >= rightScore - xDrop) {
        runScore += sub[*s1++][*s2++];
        if (runScore > rightScore) rightScore = runScore;
    }
    uint32_t rightScanned = (uint32_t)(s1 - (t_v + pos1));
    uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
    if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
        my_diag[slot] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
    }

    const score need_left = hsp_s - rightScore;
    if (need_left <= 0) {
        *out_stop_l = stop_l_pos;
        *out_stop_r = stop_r_pos;
        return 1;
    }
    const uint32_t max_left = pos1 - stop_l_pos;
    if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) return 0;

    score lrun = 0, lbest = 0;
    const u8 *l1 = t_v + pos1, *l2 = q_v + pos2, *l1_stop = t_v + stop_l_pos;
    while (l1 > l1_stop && lrun >= lbest - xDrop) {
        lrun += sub[*--l1][*--l2];
        if (lrun > lbest) {
            lbest = lrun;
            if (lbest >= need_left) {
                *out_stop_l = stop_l_pos;
                *out_stop_r = stop_r_pos;
                return 1;
            }
        }
    }
    return 0;
}

#if defined(__ARM_FEATURE_SVE2)
static inline svuint16_t arm_load_tcls32_u16_sve2(const u8 * restrict t_cls4, uint32_t start_pos) {
    const svbool_t pg8 = svptrue_b8();
    svuint8_t vraw   = svld1_u8(pg8, t_cls4 + (start_pos >> 1));
    svuint8_t v_even = svlsl_n_u8_x(pg8, svand_n_u8_x(pg8, vraw, 0x0Fu), 3);
    svuint8_t v_odd  = svand_n_u8_x(pg8, svlsr_n_u8_x(pg8, vraw, 1), 0x38u);
    svuint8_t vt     = svzip1_u8(v_even, v_odd);
    if (start_pos & 1u) vt = svext_u8(vt, vt, 1);
    return svunpklo_u16(vt);
}

static __attribute__((noinline)) void arm_eval_sorted_bucket_sve2(
    uint64_t * restrict my_diag,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    int xdrop8_safe,
    int has_sent,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const scorerow * restrict sub,
    const u8 * restrict t_v,
    const u8 * restrict t_cls4,
    uint32_t t_len,
    const u8 * restrict q_v,
    const u8 * restrict q_cls,
    uint32_t q_len,
    uint32_t q_beg,
    const ArmHit * restrict harr,
    uint32_t cnt,
    const hitprocinfo *hp,
    ArmHspVec * restrict hv
) {
    const svbool_t    pg8      = svptrue_b8();
    const svbool_t    pg16     = svptrue_b16();
    const svint16x2_t v_sub16  = svcreate2_s16(svld1_s16(pg16, msub64), svld1_s16(pg16, msub64 + 32));
    const svint16_t   v_z16    = svdup_n_s16(0);
    const svint16_t   v_xd16   = svdup_n_s16((int16_t)xDrop);
    const svint16_t   v_nxd16  = svdup_n_s16((int16_t)(-xDrop));
    const uint64_t    ep_hi    = (uint64_t)ep << 32;
#if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
    const svbool_t    pg32     = svptrue_b32();
    const svint8_t    v_sub8   = svld1_s8(pg8, msub8);
    const svint8_t    v_z8     = svdup_n_s8(0);
    const svint32_t   v_z32    = svdup_n_s32(0);
    const svint32_t   v_xd32   = svdup_n_s32((int32_t)xDrop);
    const svuint32_t  v_idx32  = svindex_u32(0u, 1u);
    const svuint8_t   v_w1     = svreinterpret_u8_u32(svdup_n_u32(0x00000001u));
    const svuint8_t   v_w2     = svreinterpret_u8_u32(svdup_n_u32(0x00000101u));
    const svuint8_t   v_w3     = svreinterpret_u8_u32(svdup_n_u32(0x00010101u));
    const svuint8_t   v_w4     = svdup_n_u8(1u);
    const int hard_stop_exact  = (xdrop8_safe == 2) && !has_sent;
#else
    (void)xdrop8_safe; (void)msub8;
#endif

    for (uint32_t h = 0u; h < cnt; h++) {
        if (__builtin_expect(h + 8u < cnt, 1)) {
            uint32_t np1 = harr[h + 8u].pos1;
            uint32_t pf  = (np1 >= 64u) ? ((np1 - 64u) >> 1) : 0u;
            __builtin_prefetch(t_cls4 + pf, 0, 1);
        }

        const uint32_t pos1 = harr[h].pos1;
        const uint32_t p2r  = harr[h].p2r;
        const uint32_t pos2 = q_beg + (p2r >> 4);

        const int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
        const uint32_t slot  = ((uint32_t)diag) & (ARM_DIAG_PER_BKT - 1u);
        const uint64_t entry = my_diag[slot];
        const uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
        if (oldDiagEnd > pos2 - seed_len) continue;

        const int32_t  block2     = (int32_t)oldDiagEnd;
        const uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
        const int32_t  rlim       = (int32_t)q_len + diag;
        const uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
        const uint32_t max_right  = stop_r_pos - pos1;
        const uint32_t max_left   = pos1 - stop_l_pos;

        if (__builtin_expect((max_right >= 32u) & (max_left >= 64u), 1)) {
            svuint8_t vraw       = svld1_u8(pg8, t_cls4 + ((pos1 - 64u) >> 1));
            svuint8_t v_even     = svlsl_n_u8_x(pg8, svand_n_u8_x(pg8, vraw, 0x0Fu), 3);
            svuint8_t v_odd      = svand_n_u8_x(pg8, svlsr_n_u8_x(pg8, vraw, 1), 0x38u);
            svuint8_t vt_r64_raw = svzip2_u8(v_even, v_odd);
            svuint8_t vt_r64     = (pos1 & 1u) ? svext_u8(vt_r64_raw, vt_r64_raw, 1) : vt_r64_raw;

            svuint16_t vr_idx = svorr_u16_x(pg16, svunpklo_u16(vt_r64), svld1ub_u16(pg16, q_cls + pos2));
            svint16_t  v_p    = svtbl2_s16(v_sub16, vr_idx);
            if (__builtin_expect(has_sent, 0) && svptest_any(pg16, svcmpge_n_s16(pg16, v_p, 29000))) {
                goto exact_scalar_hit;
            }
            v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 31));
            v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 30));
            v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 28));
            v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 24));
            v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 16));

            score rightScore;
            uint32_t rightScanned;

            svbool_t p_before_pos = svbrkb_b_z(pg16, svcmpgt_n_s16(pg16, v_p, 0));
            svbool_t p_drop0      = svcmplt_s16(p_before_pos, v_p, v_nxd16);
            if (__builtin_expect(svptest_any(pg16, p_drop0), 1)) {
                rightScanned = (uint32_t)svcntp_b16(pg16, svbrka_b_z(pg16, p_drop0));
                rightScore   = 0;
            } else {
                svint16_t v_m = svmax_s16_x(pg16, v_p, v_z16);
                v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 31));
                v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 30));
                v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 28));
                v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 24));
                v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 16));

                svbool_t p_drop = svcmplt_s16(pg16, v_p, svsub_s16_x(pg16, v_m, v_xd16));
                if (__builtin_expect(svptest_any(pg16, p_drop), 1)) {
                    svbool_t p_incl = svbrka_b_z(pg16, p_drop);
                    rightScore   = (score)svlastb_s16(p_incl, v_m);
                    rightScanned = (uint32_t)svcntp_b16(pg16, p_incl);
                } else {
                    int16_t m31  = svlastb_s16(pg16, v_m);
                    int16_t p31  = svlastb_s16(pg16, v_p);
                    rightScore   = (score)m31;
                    int32_t rel0 = (int32_t)p31 - (int32_t)m31;
                    uint32_t off = 32u;
                    int r_done   = 0;

                    while (off + 32u <= max_right) {
                        svuint16_t vr2 = svorr_u16_x(pg16,
                                                     arm_load_tcls32_u16_sve2(t_cls4, pos1 + off),
                                                     svld1ub_u16(pg16, q_cls + pos2 + off));
                        svint16_t vp2 = svtbl2_s16(v_sub16, vr2);
                        if (__builtin_expect(has_sent, 0) && svptest_any(pg16, svcmpge_n_s16(pg16, vp2, 29000))) {
                            goto exact_scalar_hit;
                        }
                        vp2 = svqadd_s16(vp2, svext_s16(v_z16, vp2, 31));
                        vp2 = svqadd_s16(vp2, svext_s16(v_z16, vp2, 30));
                        vp2 = svqadd_s16(vp2, svext_s16(v_z16, vp2, 28));
                        vp2 = svqadd_s16(vp2, svext_s16(v_z16, vp2, 24));
                        vp2 = svqadd_s16(vp2, svext_s16(v_z16, vp2, 16));
                        vp2 = svqadd_s16(vp2, svdup_n_s16((int16_t)rel0));

                        svint16_t vm2 = svmax_s16_x(pg16, vp2, v_z16);
                        vm2 = svmax_s16_x(pg16, vm2, svext_s16(v_z16, vm2, 31));
                        vm2 = svmax_s16_x(pg16, vm2, svext_s16(v_z16, vm2, 30));
                        vm2 = svmax_s16_x(pg16, vm2, svext_s16(v_z16, vm2, 28));
                        vm2 = svmax_s16_x(pg16, vm2, svext_s16(v_z16, vm2, 24));
                        vm2 = svmax_s16_x(pg16, vm2, svext_s16(v_z16, vm2, 16));

                        svbool_t dr2 = svcmplt_s16(pg16, vp2, svsub_s16_x(pg16, vm2, v_xd16));
                        if (svptest_any(pg16, dr2)) {
                            svbool_t p_incl2 = svbrka_b_z(pg16, dr2);
                            rightScore  += (score)svlastb_s16(p_incl2, vm2);
                            rightScanned = off + (uint32_t)svcntp_b16(pg16, p_incl2);
                            r_done = 1;
                            break;
                        }
                        int16_t mb2  = svlastb_s16(pg16, vm2);
                        int16_t p31b = svlastb_s16(pg16, vp2);
                        rightScore  += (score)mb2;
                        rel0 = (int32_t)p31b - (int32_t)mb2;
                        off += 32u;
                    }
                    if (!r_done) {
                        score runScore = rightScore + rel0;
                        const u8 *s1 = t_v + pos1 + off, *s2 = q_v + pos2 + off, *s1_end = t_v + stop_r_pos;
                        while (s1 < s1_end && runScore >= rightScore - xDrop) {
                            runScore += sub[*s1++][*s2++];
                            if (runScore > rightScore) rightScore = runScore;
                        }
                        rightScanned = (uint32_t)(s1 - (t_v + pos1));
                    }
                }
            }

            {
                uint32_t extent = pos2 + rightScanned;
                my_diag[slot] = ep_hi | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
            }

            const score need_left = hsp_s - rightScore;
            if (__builtin_expect(need_left <= 0, 0)) goto emit_cand;
            if (__builtin_expect((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left, 0)) continue;

            score lbest = 0;
            int32_t lrel = 0;
            uint32_t loff = 0u;
#if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
            if (__builtin_expect(xdrop8_safe != 0, 1)) {
                svuint8_t vt_l64 = svzip1_u8(v_even, v_odd);
                if (pos1 & 1u) vt_l64 = svext_u8(vt_l64, vt_r64_raw, 1);
                svuint8_t vl_idx = svorr_u8_x(pg8, vt_l64, svld1_u8(pg8, q_cls + pos2 - 64u));
                svint8_t  vs8    = svtbl_s8(v_sub8, vl_idx);
                int has_hs       = svptest_any(pg8, svcmpeq_n_s8(pg8, vs8, (int8_t)-128));

                // Ultra-fast 6-instruction pre-rejecter (drops ~98% of hits with zero Kogge-Stone!)
                if (__builtin_expect(!has_hs || hard_stop_exact, 1)) {
                    int32_t pos_ub = (int32_t)svaddv_s32(pg32, svusdot_s32(v_z32, v_w4, svmax_n_s8_x(pg8, vs8, 0)));
                    if (__builtin_expect(pos_ub < (int32_t)need_left, 1)) {
                        if (has_hs) continue;
                        int32_t sum64 = (int32_t)svaddv_s32(pg32, svusdot_s32(v_z32, v_w4, vs8));
                        if (__builtin_expect(sum64 < -(int32_t)xDrop, 1)) continue;
                    }
                }

                // Exact 4-prefix 64-bp svusdot_s32 engine for the ~2% survivors
                svint8_t vs8_r    = svrev_s8(vs8);
                svbool_t p_hd_blk = svpfalse_b();
                uint32_t hd_rem   = 3u;
                int      left_fb  = 0;

                if (__builtin_expect(has_hs, 0)) {
                    if (hard_stop_exact) {
                        svbool_t p_before_hs = svbrkb_b_z(pg8, svcmpeq_n_s8(pg8, vs8_r, (int8_t)-128));
                        uint32_t u_stop = (uint32_t)svcntp_b8(pg8, p_before_hs);
                        if (__builtin_expect((int64_t)u_stop * (int64_t)max_sub < (int64_t)need_left, 1)) {
                            continue;
                        }
                        vs8_r    = svsel_s8(p_before_hs, vs8_r, v_z8);
                        p_hd_blk = svcmpeq_n_u32(pg32, v_idx32, u_stop >> 2);
                        hd_rem   = u_stop & 3u;
                    } else {
                        left_fb = 1;
                    }
                }

                if (__builtin_expect(!left_fb, 1)) {
                    svint32_t p1 = svusdot_s32(v_z32, v_w1, vs8_r);
                    svint32_t p2 = svusdot_s32(v_z32, v_w2, vs8_r);
                    svint32_t p3 = svusdot_s32(v_z32, v_w3, vs8_r);
                    svint32_t p4 = svusdot_s32(v_z32, v_w4, vs8_r);

                    svint32_t s_ps = p4;
                    s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps, 15));
                    s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps, 14));
                    s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps, 12));
                    s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps,  8));
                    svint32_t s_prev = svext_s32(v_z32, s_ps, 15);

                    svint32_t p_max = svmax_s32_x(pg32, svmax_s32_x(pg32, v_z32, p1),
                                                  svmax_s32_x(pg32, svmax_s32_x(pg32, p2, p3), p4));
                    svint32_t M_pref = svadd_s32_x(pg32, s_prev, p_max);
                    M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref, 15));
                    M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref, 14));
                    M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref, 12));
                    M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref,  8));

                    svbool_t p_drc = svorr_b_z(pg32,
                                               svcmplt_s32(pg32, s_ps, svsub_s32_x(pg32, M_pref, v_xd32)),
                                               p_hd_blk);
                    if (svptest_any(pg32, p_drc)) {
                        if (svlastb_s32(svbrka_b_z(pg32, p_drc), M_pref) < (int32_t)need_left) {
                            continue;
                        }
                    }

                    svint32_t M_prev = svext_s32(v_z32, M_pref, 15);
                    svint32_t S0 = svadd_s32_x(pg32, s_prev, p1);
                    svint32_t B0 = svmax_s32_x(pg32, M_prev, S0);
                    svint32_t S1 = svadd_s32_x(pg32, s_prev, p2);
                    svint32_t B1 = svmax_s32_x(pg32, B0, S1);
                    svint32_t S2 = svadd_s32_x(pg32, s_prev, p3);
                    svint32_t B2 = svmax_s32_x(pg32, B1, S2);

                    svbool_t d0 = svcmplt_s32(pg32, S0, svsub_s32_x(pg32, B0, v_xd32));
                    svbool_t d1 = svcmplt_s32(pg32, S1, svsub_s32_x(pg32, B1, v_xd32));
                    svbool_t d2 = svcmplt_s32(pg32, S2, svsub_s32_x(pg32, B2, v_xd32));
                    if (__builtin_expect(svptest_any(pg32, p_hd_blk), 0)) {
                        if (hd_rem == 0u)      d0 = svorr_b_z(pg32, d0, p_hd_blk);
                        else if (hd_rem == 1u) d1 = svorr_b_z(pg32, d1, p_hd_blk);
                        else if (hd_rem == 2u) d2 = svorr_b_z(pg32, d2, p_hd_blk);
                    }
                    svbool_t p_any = svorr_b_z(pg32, svorr_b_z(pg32, d0, d1), svorr_b_z(pg32, d2, p_drc));
                    if (svptest_any(pg32, p_any)) {
                        svbool_t  p_first = svbrka_b_z(pg32, p_any);
                        svint32_t v_bsel  = svsel_s32(d0, B0, svsel_s32(d1, B1, svsel_s32(d2, B2, M_pref)));
                        int32_t exact_ls  = svlastb_s32(p_first, v_bsel);
                        if (exact_ls >= (int32_t)need_left) goto emit_cand;
                        continue;
                    }
                    int32_t m63 = svlastb_s32(pg32, M_pref);
                    if (m63 >= (int32_t)need_left) goto emit_cand;
                    lbest = (score)m63;
                    lrel  = svlastb_s32(pg32, s_ps) - m63;
                    loff  = 64u;
                }
            }
#endif
            {
                int l_stopped = 0;
                while (loff + 32u <= max_left) {
                    svuint16_t vt = svrev_u16(arm_load_tcls32_u16_sve2(t_cls4, pos1 - loff - 32u));
                    svuint16_t vq = svrev_u16(svld1ub_u16(pg16, q_cls + pos2 - loff - 32u));
                    svint16_t vp  = svtbl2_s16(v_sub16, svorr_u16_x(pg16, vt, vq));
                    if (__builtin_expect(has_sent, 0) && svptest_any(pg16, svcmpge_n_s16(pg16, vp, 29000))) {
                        break;
                    }
                    vp = svqadd_s16(vp, svext_s16(v_z16, vp, 31));
                    vp = svqadd_s16(vp, svext_s16(v_z16, vp, 30));
                    vp = svqadd_s16(vp, svext_s16(v_z16, vp, 28));
                    vp = svqadd_s16(vp, svext_s16(v_z16, vp, 24));
                    vp = svqadd_s16(vp, svext_s16(v_z16, vp, 16));
                    vp = svqadd_s16(vp, svdup_n_s16((int16_t)lrel));

                    svint16_t vm = svmax_s16_x(pg16, vp, v_z16);
                    vm = svmax_s16_x(pg16, vm, svext_s16(v_z16, vm, 31));
                    vm = svmax_s16_x(pg16, vm, svext_s16(v_z16, vm, 30));
                    vm = svmax_s16_x(pg16, vm, svext_s16(v_z16, vm, 28));
                    vm = svmax_s16_x(pg16, vm, svext_s16(v_z16, vm, 24));
                    vm = svmax_s16_x(pg16, vm, svext_s16(v_z16, vm, 16));

                    svbool_t p_dr = svcmplt_s16(pg16, vp, svsub_s16_x(pg16, vm, v_xd16));
                    if (svptest_any(pg16, p_dr)) {
                        lbest += (score)svlastb_s16(svbrka_b_z(pg16, p_dr), vm);
                        if (lbest >= need_left) goto emit_cand;
                        l_stopped = 1;
                        break;
                    }
                    int16_t lm31 = svlastb_s16(pg16, vm);
                    int16_t lp31 = svlastb_s16(pg16, vp);
                    lbest += (score)lm31;
                    if (lbest >= need_left) goto emit_cand;
                    lrel = (int32_t)lp31 - (int32_t)lm31;
                    loff += 32u;
                }
                if (!l_stopped) {
                    score lrun = lbest + lrel;
                    const u8 *l1 = t_v + pos1 - loff, *l2 = q_v + pos2 - loff, *l1_stop = t_v + stop_l_pos;
                    while (l1 > l1_stop && lrun >= lbest - xDrop) {
                        lrun += sub[*--l1][*--l2];
                        if (lrun > lbest) {
                            lbest = lrun;
                            if (lbest >= need_left) goto emit_cand;
                        }
                    }
                }
            }
            continue;
        }

    exact_scalar_hit:;
        {
            uint32_t sl = 0u, sr = 0u;
            if (!arm_xdrop_hit_scalar_exact(my_diag, ep, seed_len, xDrop, hsp_s, max_sub, sub,
                                            t_v, t_len, q_v, q_len, pos1, pos2, &sl, &sr)) {
                continue;
            }
            uint32_t hp1, hp2, hlen;
            score sim;
            if (arm_eval_hsp_candidate(t_v, q_v, pos1, pos2, diag, sl, sr, hp, &hp1, &hp2, &hlen, &sim)) {
                ArmHspOut ho;
                ho.orig_pos2 = pos2;
                ho.orig_pos1 = pos1;
                ho.orig_rank = p2r & 15u;
                ho.hsp_pos1  = hp1;
                ho.hsp_pos2  = hp2;
                ho.hsp_len   = hlen;
                ho.sim       = sim;
                arm_hspvec_push(hv, ho);
            }
            continue;
        }

    emit_cand:;
        {
            uint32_t hp1, hp2, hlen;
            score sim;
            if (arm_eval_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos, hp, &hp1, &hp2, &hlen, &sim)) {
                ArmHspOut ho;
                ho.orig_pos2 = pos2;
                ho.orig_pos1 = pos1;
                ho.orig_rank = p2r & 15u;
                ho.hsp_pos1  = hp1;
                ho.hsp_pos2  = hp2;
                ho.hsp_len   = hlen;
                ho.sim       = sim;
                arm_hspvec_push(hv, ho);
            }
        }
    }
}

// Pass A of Parallel L2 Virtual Target Tiling (`LASTZ_TILE_KB`, default 512 Kbp = 256 KB t_cls4)
static __attribute__((noinline)) void arm_eval_vtile_unblocked_sve2(
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    int xdrop8_safe,
    int has_sent,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const u8 * restrict t_cls4, uint32_t t_len,
    const u8 * restrict q_cls,  uint32_t q_len,
    uint32_t q_beg,
    const ArmHit * restrict thits,
    const uint32_t * restrict thidx,
    uint32_t n_thits,
    uint16_t * restrict xres
) {
    const svbool_t    pg8      = svptrue_b8();
    const svbool_t    pg16     = svptrue_b16();
    const svint16x2_t v_sub16  = svcreate2_s16(svld1_s16(pg16, msub64), svld1_s16(pg16, msub64 + 32));
    const svint16_t   v_z16    = svdup_n_s16(0);
    const svint16_t   v_xd16   = svdup_n_s16((int16_t)xDrop);
    const svint16_t   v_nxd16  = svdup_n_s16((int16_t)(-xDrop));
#if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
    const svbool_t    pg32     = svptrue_b32();
    const svint8_t    v_sub8   = svld1_s8(pg8, msub8);
    const svint8_t    v_z8     = svdup_n_s8(0);
    const svint32_t   v_z32    = svdup_n_s32(0);
    const svint32_t   v_xd32   = svdup_n_s32((int32_t)xDrop);
    const svuint32_t  v_idx32  = svindex_u32(0u, 1u);
    const svuint8_t   v_w1     = svreinterpret_u8_u32(svdup_n_u32(0x00000001u));
    const svuint8_t   v_w2     = svreinterpret_u8_u32(svdup_n_u32(0x00000101u));
    const svuint8_t   v_w3     = svreinterpret_u8_u32(svdup_n_u32(0x00010101u));
    const svuint8_t   v_w4     = svdup_n_u8(1u);
    const int hard_stop_exact  = (xdrop8_safe == 2) && !has_sent;
#else
    (void)xdrop8_safe; (void)msub8; (void)max_sub;
#endif

    for (uint32_t i = 0u; i < n_thits; i++) {
        if (__builtin_expect(i + 8u < n_thits, 1)) {
            uint32_t np1 = thits[i + 8u].pos1;
            uint32_t pf  = (np1 >= 64u) ? ((np1 - 64u) >> 1) : 0u;
            __builtin_prefetch(t_cls4 + pf, 0, 1);
        }
        const uint32_t h    = thidx[i];
        const uint32_t pos1 = thits[i].pos1;
        const uint32_t pos2 = q_beg + (thits[i].p2r >> 4);

        const uint32_t max_left_ub = (pos1 < pos2) ? pos1 : pos2;
        const uint32_t rem1        = t_len - pos1;
        const uint32_t rem2        = q_len - pos2;
        const uint32_t max_right   = (rem1 < rem2) ? rem1 : rem2;
        if (__builtin_expect((max_right < 32u) | (max_left_ub < 64u), 0)) {
            xres[h] = 0xFFFFu;
            continue;
        }

        svuint8_t vraw       = svld1_u8(pg8, t_cls4 + ((pos1 - 64u) >> 1));
        svuint8_t v_even     = svlsl_n_u8_x(pg8, svand_n_u8_x(pg8, vraw, 0x0Fu), 3);
        svuint8_t v_odd      = svand_n_u8_x(pg8, svlsr_n_u8_x(pg8, vraw, 1), 0x38u);
        svuint8_t vt_r64_raw = svzip2_u8(v_even, v_odd);
        svuint8_t vt_r64     = (pos1 & 1u) ? svext_u8(vt_r64_raw, vt_r64_raw, 1) : vt_r64_raw;

        svuint16_t vr_idx = svorr_u16_x(pg16, svunpklo_u16(vt_r64), svld1ub_u16(pg16, q_cls + pos2));
        svint16_t  v_p    = svtbl2_s16(v_sub16, vr_idx);
        if (__builtin_expect(has_sent, 0) && svptest_any(pg16, svcmpge_n_s16(pg16, v_p, 29000))) {
            xres[h] = 0xFFFFu;
            continue;
        }
        v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 31));
        v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 30));
        v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 28));
        v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 24));
        v_p = svqadd_s16(v_p, svext_s16(v_z16, v_p, 16));

        score rightScore;
        uint16_t rightScanned;

        svbool_t p_before_pos = svbrkb_b_z(pg16, svcmpgt_n_s16(pg16, v_p, 0));
        svbool_t p_drop0      = svcmplt_s16(p_before_pos, v_p, v_nxd16);
        if (__builtin_expect(svptest_any(pg16, p_drop0), 1)) {
            rightScanned = (uint16_t)svcntp_b16(pg16, svbrka_b_z(pg16, p_drop0));
            rightScore   = 0;
        } else {
            svint16_t v_m = svmax_s16_x(pg16, v_p, v_z16);
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 31));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 30));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 28));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 24));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_z16, v_m, 16));

            svbool_t p_drop = svcmplt_s16(pg16, v_p, svsub_s16_x(pg16, v_m, v_xd16));
            if (__builtin_expect(!svptest_any(pg16, p_drop), 0)) {
                xres[h] = 0xFFFFu;
                continue;
            }
            svbool_t p_incl = svbrka_b_z(pg16, p_drop);
            rightScore   = (score)svlastb_s16(p_incl, v_m);
            rightScanned = (uint16_t)svcntp_b16(pg16, p_incl);
        }

        const score need_left = hsp_s - rightScore;
        if (__builtin_expect(need_left <= 0, 0)) {
            xres[h] = 0xFFFFu;
            continue;
        }

#if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
        if (__builtin_expect(xdrop8_safe != 0, 1)) {
            svuint8_t vt_l64 = svzip1_u8(v_even, v_odd);
            if (pos1 & 1u) vt_l64 = svext_u8(vt_l64, vt_r64_raw, 1);
            svuint8_t vl_idx = svorr_u8_x(pg8, vt_l64, svld1_u8(pg8, q_cls + pos2 - 64u));
            svint8_t  vs8    = svtbl_s8(v_sub8, vl_idx);
            int has_hs       = svptest_any(pg8, svcmpeq_n_s8(pg8, vs8, (int8_t)-128));

            // 6-instruction fast pre-rejecter (~98% instant reject!)
            if (__builtin_expect(!has_hs || hard_stop_exact, 1)) {
                int32_t pos_ub = (int32_t)svaddv_s32(pg32, svusdot_s32(v_z32, v_w4, svmax_n_s8_x(pg8, vs8, 0)));
                if (__builtin_expect(pos_ub < (int32_t)need_left, 1)) {
                    if (has_hs) { xres[h] = rightScanned; continue; }
                    int32_t sum64 = (int32_t)svaddv_s32(pg32, svusdot_s32(v_z32, v_w4, vs8));
                    if (__builtin_expect(sum64 < -(int32_t)xDrop, 1)) {
                        xres[h] = rightScanned;
                        continue;
                    }
                }
            }

            svint8_t vs8_r    = svrev_s8(vs8);
            svbool_t p_hd_blk = svpfalse_b();
            uint32_t hd_rem   = 3u;
            if (__builtin_expect(has_hs, 0)) {
                if (!hard_stop_exact) {
                    xres[h] = 0xFFFFu;
                    continue;
                }
                svbool_t p_before_hs = svbrkb_b_z(pg8, svcmpeq_n_s8(pg8, vs8_r, (int8_t)-128));
                uint32_t u_stop = (uint32_t)svcntp_b8(pg8, p_before_hs);
                if (__builtin_expect((int64_t)u_stop * (int64_t)max_sub < (int64_t)need_left, 1)) {
                    xres[h] = rightScanned;
                    continue;
                }
                vs8_r    = svsel_s8(p_before_hs, vs8_r, v_z8);
                p_hd_blk = svcmpeq_n_u32(pg32, v_idx32, u_stop >> 2);
                hd_rem   = u_stop & 3u;
            }

            svint32_t p1 = svusdot_s32(v_z32, v_w1, vs8_r);
            svint32_t p2 = svusdot_s32(v_z32, v_w2, vs8_r);
            svint32_t p3 = svusdot_s32(v_z32, v_w3, vs8_r);
            svint32_t p4 = svusdot_s32(v_z32, v_w4, vs8_r);

            svint32_t s_ps = p4;
            s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps, 15));
            s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps, 14));
            s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps, 12));
            s_ps = svadd_s32_x(pg32, s_ps, svext_s32(v_z32, s_ps,  8));
            svint32_t s_prev = svext_s32(v_z32, s_ps, 15);

            svint32_t p_max = svmax_s32_x(pg32, svmax_s32_x(pg32, v_z32, p1),
                                          svmax_s32_x(pg32, svmax_s32_x(pg32, p2, p3), p4));
            svint32_t M_pref = svadd_s32_x(pg32, s_prev, p_max);
            M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref, 15));
            M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref, 14));
            M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref, 12));
            M_pref = svmax_s32_x(pg32, M_pref, svext_s32(v_z32, M_pref,  8));

            svbool_t p_drc = svorr_b_z(pg32,
                                       svcmplt_s32(pg32, s_ps, svsub_s32_x(pg32, M_pref, v_xd32)),
                                       p_hd_blk);
            if (svptest_any(pg32, p_drc)) {
                if (svlastb_s32(svbrka_b_z(pg32, p_drc), M_pref) < (int32_t)need_left) {
                    xres[h] = rightScanned;
                    continue;
                }
            }

            svint32_t M_prev = svext_s32(v_z32, M_pref, 15);
            svint32_t S0 = svadd_s32_x(pg32, s_prev, p1);
            svint32_t B0 = svmax_s32_x(pg32, M_prev, S0);
            svint32_t S1 = svadd_s32_x(pg32, s_prev, p2);
            svint32_t B1 = svmax_s32_x(pg32, B0, S1);
            svint32_t S2 = svadd_s32_x(pg32, s_prev, p3);
            svint32_t B2 = svmax_s32_x(pg32, B1, S2);

            svbool_t d0 = svcmplt_s32(pg32, S0, svsub_s32_x(pg32, B0, v_xd32));
            svbool_t d1 = svcmplt_s32(pg32, S1, svsub_s32_x(pg32, B1, v_xd32));
            svbool_t d2 = svcmplt_s32(pg32, S2, svsub_s32_x(pg32, B2, v_xd32));
            if (__builtin_expect(svptest_any(pg32, p_hd_blk), 0)) {
                if (hd_rem == 0u)      d0 = svorr_b_z(pg32, d0, p_hd_blk);
                else if (hd_rem == 1u) d1 = svorr_b_z(pg32, d1, p_hd_blk);
                else if (hd_rem == 2u) d2 = svorr_b_z(pg32, d2, p_hd_blk);
            }
            svbool_t p_any = svorr_b_z(pg32, svorr_b_z(pg32, d0, d1), svorr_b_z(pg32, d2, p_drc));
            if (svptest_any(pg32, p_any)) {
                svbool_t  p_first = svbrka_b_z(pg32, p_any);
                svint32_t v_bsel  = svsel_s32(d0, B0, svsel_s32(d1, B1, svsel_s32(d2, B2, M_pref)));
                int32_t exact_ls  = svlastb_s32(p_first, v_bsel);
                xres[h] = (exact_ls < (int32_t)need_left) ? rightScanned : 0xFFFFu;
                continue;
            }
            xres[h] = 0xFFFFu;
            continue;
        }
#endif
        xres[h] = 0xFFFFu;
    }
}
#endif // __ARM_FEATURE_SVE2

// ============================================================================
// 7. L2-Partitioned Stage A + Stable Radix Gather + Parallel L2 Target Tiling
// ============================================================================

static inline void arm_probe_query_key_to_tmp(
    const ArmCliEngine *ctx,
    uint32_t key24,
    uint32_t pos2,
    uint32_t q_beg,
    uint32_t lim1,
    int self_mode,
    ArmHit **tmp_buf,
    uint32_t *tmp_len,
    uint32_t *tmp_cap,
    uint32_t bkt_cnt[ARM_N_DIAG_BKTS]
) {
    const uint64_t * restrict bm  = ctx->csr_bm;
    const uint32_t * restrict rk  = ctx->csr_rank;
    const uint32_t * restrict off = ctx->csr_off;
    const uint32_t * restrict par = ctx->pos_arr;
    const uint32_t  n_ranks = ctx->with_trans ? (1u + ctx->ag_bits) : 1u;
    const uint32_t  p2_rel_base = (pos2 - q_beg) << 4;

    for (uint32_t r = 0u; r < n_ranks; r++) {
        uint32_t k = (r == 0u) ? key24 : (key24 ^ (uint32_t)ctx->rank_to_ag_bit[r - 1u]);
        if (r + 1u < n_ranks) {
            uint32_t kn = key24 ^ (uint32_t)ctx->rank_to_ag_bit[r];
            __builtin_prefetch(&bm[kn >> 6], 0, 1);
        }
        if (!((bm[k >> 6] >> (k & 63u)) & 1ULL)) continue;
        uint32_t gid = arm_csr_gid(bm, rk, k);
        uint32_t b   = off[gid];
        uint32_t e   = off[gid + 1u];
        if (self_mode != 0) {
            b = arm_csr_first_lt(par, b, e, lim1);
            if (b >= e) continue;
        }
        uint32_t cnt = e - b;
        if (__builtin_expect(*tmp_len + cnt > *tmp_cap, 0)) {
            uint32_t nc = *tmp_cap ? (*tmp_cap << 1) : 65536u;
            while (nc < *tmp_len + cnt) nc <<= 1;
            *tmp_buf = (ArmHit *)realloc(*tmp_buf, (size_t)nc * sizeof(ArmHit));
            if (!*tmp_buf) { perror("realloc ArmHit"); exit(1); }
            *tmp_cap = nc;
        }
        ArmHit * restrict dst = *tmp_buf + *tmp_len;
        const uint32_t p2r = p2_rel_base | r;
        for (uint32_t idx = b; idx < e; idx++) {
            uint32_t p1 = par[idx];
            uint32_t bk = (((uint32_t)(p1 - pos2)) >> 8) & (ARM_N_DIAG_BKTS - 1u);
            bkt_cnt[bk]++;
            dst->pos1 = p1;
            dst->p2r  = p2r;
            dst++;
        }
        *tmp_len += cnt;
    }
}

static void arm_scatter_subtile_to_bkts(ArmSubTileHits *out, uint32_t q_beg) {
    uint32_t tmp_len = out->tmp_len;
    if (tmp_len == 0u) return;
    if (tmp_len > out->cap) {
        free(out->buf);
        out->cap = arm_next_pow2(tmp_len);
        out->buf = (ArmHit *)malloc((size_t)out->cap * sizeof(ArmHit));
        if (!out->buf) { perror("malloc ArmSubTileHits"); exit(1); }
    }
    uint32_t cur_off[ARM_N_DIAG_BKTS];
    uint32_t sum = 0u;
    for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
        out->bkt_off[b] = sum;
        cur_off[b]      = sum;
        sum += out->bkt_cnt[b];
    }
    const ArmHit * restrict src = out->tmp_buf;
    ArmHit       * restrict dst = out->buf;
    for (uint32_t h = 0u; h < tmp_len; h++) {
        ArmHit hit = src[h];
        uint32_t p2 = q_beg + (hit.p2r >> 4);
        uint32_t bk = (((uint32_t)(hit.pos1 - p2)) >> 8) & (ARM_N_DIAG_BKTS - 1u);
        dst[cur_off[bk]++] = hit;
    }
}

static void arm_generate_subtile_hits_direct(
    const ArmCliEngine *ctx,
    const u8 *q_v,
    uint32_t q_beg,
    uint32_t sub_beg,
    uint32_t sub_end,
    int self_mode,
    uint64_t opp_sum,
    const seqpartition *q_sp,
    ArmSubTileHits *out
) {
    const uint32_t seed_len = ctx->seed_len;
    const s8 *u2b           = upper_nuc_to_bits;

    memset(out->bkt_cnt, 0, sizeof(out->bkt_cnt));
    out->tmp_len = 0u;

    uint32_t scan_beg = (sub_beg >= seed_len - 1u) ? (sub_beg - (seed_len - 1u)) : 0u;
    uint64_t w   = 0ULL;
    uint32_t run = 0u;
    uint32_t i   = scan_beg;
    uint32_t part_ix = 0u;

    for (; i < sub_beg; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0u; w = 0ULL; }
        else       { w = (w << 2) | (uint64_t)(uint8_t)b; run++; }
    }

#define ARM_CUR_LIM1(p2v) \
    ((self_mode == 0) ? UINT32_MAX : arm_self_lim1((p2v), self_mode, opp_sum, seed_len, q_sp, &part_ix))

    for (; i < sub_end; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0u; w = 0ULL; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= seed_len) {
            uint32_t p2  = i + 1u;
            uint32_t key = arm_extract_key_scalar(ctx, w);
            arm_probe_query_key_to_tmp(ctx, key, p2, q_beg, ARM_CUR_LIM1(p2),
                                       self_mode, &out->tmp_buf, &out->tmp_len, &out->tmp_cap, out->bkt_cnt);
        }
    }
#undef ARM_CUR_LIM1
    arm_scatter_subtile_to_bkts(out, q_beg);
}

// Stable 2-pass L1/L2 radix sort on `p2r` (preserves exact descending pos1 within same (pos2, rank)!)
// Always writes the final sorted result into `dst` (using `tmp` as scratch).
static void arm_gather_and_radix_sort_bucket(
    const ArmSubTileHits * restrict subs,
    uint32_t use_sub,
    uint32_t bkt,
    ArmHit * restrict dst,
    ArmHit * restrict tmp,
    uint32_t n_hits,
    uint32_t max_p2r,
    int need_sort
) {
    if (n_hits == 0u) return;
    if (!need_sort || n_hits <= 1u) {
        uint32_t off = 0u;
        for (uint32_t s = 0u; s < use_sub; s++) {
            uint32_t c = subs[s].bkt_cnt[bkt];
            if (c > 0u) {
                memcpy(dst + off, subs[s].buf + subs[s].bkt_off[bkt], (size_t)c * sizeof(ArmHit));
                off += c;
            }
        }
        return;
    }

    if (n_hits <= 32u) {
        uint32_t off = 0u;
        for (uint32_t s = 0u; s < use_sub; s++) {
            uint32_t c = subs[s].bkt_cnt[bkt];
            if (c > 0u) {
                memcpy(dst + off, subs[s].buf + subs[s].bkt_off[bkt], (size_t)c * sizeof(ArmHit));
                off += c;
            }
        }
        for (uint32_t i = 1u; i < n_hits; i++) {
            ArmHit key = dst[i];
            uint32_t j = i;
            while (j > 0u && dst[j - 1u].p2r > key.p2r) {
                dst[j] = dst[j - 1u];
                j--;
            }
            dst[j] = key;
        }
        return;
    }

    if (max_p2r < (1u << 22)) {
        // 2-pass 11-bit radix (2048 bins = 8 KB in L1d) -> fused gather into pass 0, pass 1 writes `dst`!
        uint32_t cnt0[2048], cnt1[2048];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (uint32_t s = 0u; s < use_sub; s++) {
            uint32_t c = subs[s].bkt_cnt[bkt];
            if (c == 0u) continue;
            const ArmHit * restrict src = subs[s].buf + subs[s].bkt_off[bkt];
            for (uint32_t i = 0u; i < c; i++) {
                uint32_t k = src[i].p2r;
                cnt0[k & 2047u]++;
                cnt1[k >> 11]++;
            }
        }
        uint32_t sum = 0u;
        for (uint32_t i = 0u; i < 2048u; i++) { uint32_t v = cnt0[i]; cnt0[i] = sum; sum += v; }
        for (uint32_t s = 0u; s < use_sub; s++) {
            uint32_t c = subs[s].bkt_cnt[bkt];
            if (c == 0u) continue;
            const ArmHit * restrict src = subs[s].buf + subs[s].bkt_off[bkt];
            for (uint32_t i = 0u; i < c; i++) {
                ArmHit h = src[i];
                tmp[cnt0[h.p2r & 2047u]++] = h;
            }
        }
        sum = 0u;
        for (uint32_t i = 0u; i < 2048u; i++) { uint32_t v = cnt1[i]; cnt1[i] = sum; sum += v; }
        for (uint32_t i = 0u; i < n_hits; i++) {
            ArmHit h = tmp[i];
            dst[cnt1[h.p2r >> 11]++] = h;
        }
        return;
    }

    // Fallback 3-pass 8-bit radix (covers up to 2^24)
    uint32_t off = 0u;
    for (uint32_t s = 0u; s < use_sub; s++) {
        uint32_t c = subs[s].bkt_cnt[bkt];
        if (c > 0u) {
            memcpy(dst + off, subs[s].buf + subs[s].bkt_off[bkt], (size_t)c * sizeof(ArmHit));
            off += c;
        }
    }
    uint32_t cnt[256];
    for (uint32_t pass = 0u; pass < 3u; pass++) {
        uint32_t sh = pass * 8u;
        ArmHit *src = (pass & 1u) ? tmp : dst;
        ArmHit *out = (pass & 1u) ? dst : tmp;
        memset(cnt, 0, sizeof(cnt));
        for (uint32_t i = 0u; i < n_hits; i++) cnt[(src[i].p2r >> sh) & 255u]++;
        uint32_t sum = 0u;
        for (uint32_t i = 0u; i < 256u; i++) { uint32_t v = cnt[i]; cnt[i] = sum; sum += v; }
        for (uint32_t i = 0u; i < n_hits; i++) {
            ArmHit h = src[i];
            out[cnt[(h.p2r >> sh) & 255u]++] = h;
        }
    }
    memcpy(dst, tmp, (size_t)n_hits * sizeof(ArmHit));
}

static int arm_cmp_hsp_order(const void *pa, const void *pb) {
    const ArmHspOut *a = (const ArmHspOut *)pa;
    const ArmHspOut *b = (const ArmHspOut *)pb;
    if (a->orig_pos2 != b->orig_pos2) return (a->orig_pos2 < b->orig_pos2) ? -1 : 1;
    if (a->orig_rank != b->orig_rank) return (a->orig_rank < b->orig_rank) ? -1 : 1;
    if (a->orig_pos1 != b->orig_pos1) return (a->orig_pos1 > b->orig_pos1) ? -1 : 1;
    return 0;
}

// Configurable L2 Virtual Target Tiling (`LASTZ_TILE_KB`: 0=off, 512=512Kbp [256KB t_cls4], 1024=1Mbp [512KB t_cls4]).
// Also honors `LASTZ_TILE_MBP` for backward compatibility.
// Default: 512 Kbp (= 256 KB t_cls4) when t_len > 1 Mbp (fits 3x inside 768 KB L2 on L2-only ARMv9!).
static uint32_t arm_get_vtile_shift(uint32_t t_len) {
    static int checked   = 0;
    static int forced_kb = -1;
    if (__builtin_expect(!checked, 0)) {
        const char *ek = getenv("LASTZ_TILE_KB");
        if (ek && ek[0]) {
            forced_kb = atoi(ek);
        } else {
            const char *em = getenv("LASTZ_TILE_MBP");
            if (em && em[0]) forced_kb = atoi(em) * 1024;
        }
        checked = 1;
    }
    if (forced_kb == 0) return 0u;
    uint32_t kb = 0u;
    if (forced_kb > 0) {
        kb = (uint32_t)forced_kb;
    } else if (t_len > (1u << 20)) {
        kb = 512u; // 512 Kbp target tile -> 256 KB t_cls4 (100% resident in 768 KB L2!)
    } else {
        return 0u;
    }
    uint32_t sh = 17u; // min 128 Kbp (64 KB t_cls4)
    while (sh < 26u && (1u << (sh - 10u)) < kb) sh++;
    return sh;
}

// Configurable L2-Partitioned Stage A (`LASTZ_L2PART_A=1|0`, default 1 when eligible).
static int arm_l2part_a_enabled(void) {
    static int checked = 0;
    static int enabled = 1;
    if (__builtin_expect(!checked, 0)) {
        const char *e = getenv("LASTZ_L2PART_A");
        if (e && e[0] && e[0] == '0') enabled = 0;
        checked = 1;
    }
    return enabled;
}

void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo) {
    double _ts0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    ArmCliEngine *ctx = &g_arm;
    if (!ctx->active || ctx->n_t_seeds == 0u) return;

    const uint32_t t_len = target->len;
    const uint32_t q_len = query->len;
    if (t_len < ctx->seed_len || q_len < ctx->seed_len) return;

    int self_mode = 0;
    uint64_t opp_sum = 0ULL;
    if (p->selfCompare) {
        if (target->revCompFlags == query->revCompFlags) {
            self_mode = 1;
        } else if (query->partition.p == NULL) {
            self_mode = 2;
            opp_sum   = (uint64_t)(q_len - 1u) + 2ULL * (uint64_t)ctx->seed_len;
        } else {
            self_mode = 3;
        }
    }

    if (query->partition.p != NULL && ctx->mcls_q[0] >= 7u && ctx->xdrop16_safe) {
        arm_build_xdrop_lut(ctx, p->maskedScoring, p->xDrop, 1);
        const uint32_t t_cls4_bytes = (t_len + 1u) >> 1;
        arm_ensure_u8_tier(&ctx->t_cls4, &ctx->t_cls4_cap, &ctx->t_cls4_msz,
                           t_cls4_bytes + 128u, ARM_HBM_TIER_SEQ);
        memset(ctx->t_cls4 + t_cls4_bytes, 0, 128u);
        ctx->t_cls_ok = arm_encode_mcls4(ctx->t_cls4, target->v, t_len, ctx->mcls_t, &ctx->t_has_sent);
    }

    hitprocinfo *hp = (hitprocinfo *)hitProcInfo;
    int q_cls_ok = 0;
    ctx->q_has_sent = 0;
    if (ctx->t_cls_ok) {
        arm_ensure_u8_tier(&ctx->q_cls, &ctx->q_cls_cap, &ctx->q_cls_msz,
                           q_len + 128u, ARM_HBM_TIER_SEQ);
        memset(ctx->q_cls + q_len, 0, 128u);
        q_cls_ok = arm_encode_mcls(ctx->q_cls, query->v, q_len, ctx->mcls_q, 7u, &ctx->q_has_sent);
    }
    const u8 *t_cls4 = (ctx->t_cls_ok && q_cls_ok) ? ctx->t_cls4 : NULL;

    int nth = fast_lastz_cli_get_threads();
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    if (nth < 1) nth = 1;

    arm_reset_diag_hash(ctx);
    const uint32_t ep       = ctx->cur_epoch;
    const int has_sent      = (ctx->t_has_sent | ctx->q_has_sent);
    const score xDrop       = hp->xDrop;
    const score hsp_s       = hp->hspThreshold.s;
    const scorerow *sub     = hp->scoring->sub;
    const uint32_t seed_len = ctx->seed_len;

    // Choose L2-Partitioned Stage A partition count (256 / 512 / 1024) so each CSR slice <= ~460 KB (fits 768 KB L2!)
    uint32_t q_pbits = 0u;
    if (arm_l2part_a_enabled() && ctx->tot_bits >= 16u && q_len >= 16384u) {
        uint32_t min_shift = ctx->with_trans ? ctx->ag_bits : 0u;
        uint32_t max_pbits = (ctx->tot_bits > min_shift) ? (ctx->tot_bits - min_shift) : 0u;
        uint32_t want_pb   = 8u; // 256 partitions
        if (ctx->n_t_seeds > 12000000u) want_pb = 9u;  // 512 partitions
        if (ctx->n_t_seeds > 50000000u) want_pb = 10u; // 1024 partitions
        if (want_pb > max_pbits) want_pb = max_pbits;
        if (want_pb >= 8u && want_pb <= 10u) q_pbits = want_pb;
    }
    const int      use_l2part_a = (q_pbits >= 8u);
    const uint32_t n_qparts     = use_l2part_a ? (1u << q_pbits) : 1u;
    const uint32_t q_part_shift = use_l2part_a ? (ctx->tot_bits - q_pbits) : ctx->tot_bits;

    // Auto-bound super-tile size:
    //   - L2-Partitioned Stage A benefits from >= 128K-262K query bases so each CSR partition gets thousands of L2 probes!
    //   - Keep max_p2r < 2^22 (q_super <= 262144) so 2-pass 11-bit L1d radix sort always applies!
    double expected_hits_per_bp =
        (double)ctx->n_t_seeds * (double)(ctx->with_trans ? (1u + ctx->ag_bits) : 1u) /
        (double)(1ULL << ctx->tot_bits);
    if (expected_hits_per_bp < 0.25) expected_hits_per_bp = 0.25;

    const double hit_budget = (nth == 1) ? (use_l2part_a ? 1600000.0 : 262144.0) : 6000000.0;
    uint32_t q_super = (uint32_t)(hit_budget / expected_hits_per_bp);
    if (q_super < 32768u)  q_super = 32768u;
    if (q_super > 262080u) q_super = 262080u; // guarantees max_p2r < 2^22 for 2-pass L1d radix!
    if (q_super > q_len)   q_super = q_len;

    const uint32_t n_workers = (uint32_t)nth;
    if (n_workers > ctx->subs_cap) {
        ArmSubTileHits *ns = (ArmSubTileHits *)realloc(ctx->subs, (size_t)n_workers * sizeof(ArmSubTileHits));
        if (!ns) { perror("realloc ArmSubTileHits"); exit(1); }
        memset(ns + ctx->subs_cap, 0, (size_t)(n_workers - ctx->subs_cap) * sizeof(ArmSubTileHits));
        ctx->subs     = ns;
        ctx->subs_cap = n_workers;
    }
    ArmSubTileHits *subs = ctx->subs;

    if (use_l2part_a && n_workers > ctx->qchunks_cap) {
        ArmQChunk *nq = (ArmQChunk *)realloc(ctx->qchunks, (size_t)n_workers * sizeof(ArmQChunk));
        if (!nq) { perror("realloc ArmQChunk"); exit(1); }
        memset(nq + ctx->qchunks_cap, 0, (size_t)(n_workers - ctx->qchunks_cap) * sizeof(ArmQChunk));
        ctx->qchunks     = nq;
        ctx->qchunks_cap = n_workers;
    }

    const uint32_t vtile_sh = (t_cls4 != NULL) ? arm_get_vtile_shift(t_len) : 0u;
    const uint32_t n_vtiles = (vtile_sh > 0u) ? ((t_len + (1u << vtile_sh) - 1u) >> vtile_sh) : 0u;

    uint32_t *q_chunk_pcnt = NULL;
    uint32_t *q_chunk_poff = NULL;
    uint32_t *q_part_base  = NULL;
    if (use_l2part_a) {
        q_chunk_pcnt = (uint32_t *)malloc((size_t)n_workers * n_qparts * sizeof(uint32_t));
        q_chunk_poff = (uint32_t *)malloc((size_t)n_workers * n_qparts * sizeof(uint32_t));
        q_part_base  = (uint32_t *)malloc(((size_t)n_qparts + 1u) * sizeof(uint32_t));
        if (!q_chunk_pcnt || !q_chunk_poff || !q_part_base) { perror("malloc qpart"); exit(1); }
    }

    // Per-bucket vtile count table for 100% parallel Pass A scatter
    uint32_t *bkt_vt_cnt = NULL;
    uint32_t *vt_off     = NULL;
    if (n_vtiles > 1u) {
        bkt_vt_cnt = (uint32_t *)malloc((size_t)ARM_N_DIAG_BKTS * n_vtiles * sizeof(uint32_t));
        vt_off     = (uint32_t *)malloc(((size_t)n_vtiles + 1u) * sizeof(uint32_t));
        if (!bkt_vt_cnt || !vt_off) { perror("malloc vtile_cnt"); exit(1); }
    }

    for (uint32_t q_beg = 0u; q_beg < q_len; q_beg += q_super) {
        uint32_t q_end   = (q_beg + q_super < q_len) ? (q_beg + q_super) : q_len;
        uint32_t q_span  = q_end - q_beg;
        uint32_t use_sub = n_workers;
        if (use_sub > 1u && q_span < use_sub * 1024u) {
            use_sub = (q_span + 1023u) / 1024u;
            if (use_sub < 1u) use_sub = 1u;
        }

        // ================================================================
        // Stage A: L2-Partitioned CSR Probing (or direct fallback)
        // ================================================================
        double _tp1 = g_cli_prof_on ? cli_now_sec() : 0.0;
        if (use_l2part_a) {
            // A1: Extract query seeds (pos2_rel, key24) across `use_sub` chunks
            memset(q_chunk_pcnt, 0, (size_t)use_sub * n_qparts * sizeof(uint32_t));
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(nth) if(use_sub > 1)
#endif
            for (uint32_t c = 0u; c < use_sub; c++) {
                uint32_t sb = q_beg + (uint32_t)(((uint64_t)c * q_span) / use_sub);
                uint32_t se = q_beg + (uint32_t)(((uint64_t)(c + 1u) * q_span) / use_sub);
                uint32_t need = (se - sb) + 64u;
                ArmQChunk *qc = &ctx->qchunks[c];
                if (need > qc->cap) {
                    free(qc->raw);
                    qc->cap = arm_next_pow2(need);
                    qc->raw = (uint64_t *)cli_alloc64((size_t)qc->cap * sizeof(uint64_t));
                }
                qc->len = arm_extract_seeds_chunk(ctx, query->v, sb, se, q_beg, 1u,
                                                  q_part_shift, qc->raw,
                                                  q_chunk_pcnt + (size_t)c * n_qparts);
            }

            // Prefix sum over query partitions (preserves strictly ascending pos2 within each partition!)
            uint32_t tot_qseeds = 0u;
            for (uint32_t pt = 0u; pt < n_qparts; pt++) {
                q_part_base[pt] = tot_qseeds;
                for (uint32_t c = 0u; c < use_sub; c++) {
                    q_chunk_poff[(size_t)c * n_qparts + pt] = tot_qseeds;
                    tot_qseeds += q_chunk_pcnt[(size_t)c * n_qparts + pt];
                }
            }
            q_part_base[n_qparts] = tot_qseeds;

            if (tot_qseeds > ctx->qpk_part_cap) {
                free(ctx->qpk_part);
                ctx->qpk_part_cap = arm_next_pow2(tot_qseeds);
                ctx->qpk_part     = (uint64_t *)cli_alloc64((size_t)ctx->qpk_part_cap * sizeof(uint64_t));
            }
            uint64_t *qpk_part = ctx->qpk_part;

            // A2: Scatter query seeds into partition-contiguous `qpk_part`
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(static) num_threads(nth) if(use_sub > 1)
#endif
            for (uint32_t c = 0u; c < use_sub; c++) {
                const uint64_t * restrict src = ctx->qchunks[c].raw;
                const uint32_t len = ctx->qchunks[c].len;
                uint32_t * restrict poff = q_chunk_poff + (size_t)c * n_qparts;
                for (uint32_t k = 0u; k < len; k++) {
                    uint64_t pk = src[k];
                    uint32_t pt = (uint32_t)((pk & 0xFFFFFFULL) >> q_part_shift);
                    qpk_part[poff[pt]++] = pk;
                }
            }

            // A3: Probe ONE L2-resident CSR partition at a time per thread!
            //     Each thread accumulates hits into its private `subs[tid]` and scatters to 256 hDiag buckets.
            for (uint32_t t = 0u; t < use_sub; t++) {
                memset(subs[t].bkt_cnt, 0, sizeof(subs[t].bkt_cnt));
                subs[t].tmp_len = 0u;
            }
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel num_threads(use_sub) if(use_sub > 1)
#endif
            {
#if defined(FAST_LASTZ_USE_OPENMP)
                uint32_t tid = (use_sub > 1) ? (uint32_t)omp_get_thread_num() : 0u;
#else
                uint32_t tid = 0u;
#endif
                ArmSubTileHits *out = &subs[tid];
#if defined(FAST_LASTZ_USE_OPENMP)
                #pragma omp for schedule(dynamic, 1) nowait
#endif
                for (uint32_t pt = 0u; pt < n_qparts; pt++) {
                    uint32_t pb = q_part_base[pt];
                    uint32_t pe = q_part_base[pt + 1u];
                    if (pb == pe) continue;
                    uint32_t part_ix = 0u;
                    for (uint32_t idx = pb; idx < pe; idx++) {
                        if (idx + 4u < pe) {
                            uint32_t nk = (uint32_t)(qpk_part[idx + 4u] & 0xFFFFFFULL);
                            __builtin_prefetch(&ctx->csr_bm[nk >> 6], 0, 1);
                        }
                        uint64_t pk    = qpk_part[idx];
                        uint32_t key24 = (uint32_t)(pk & 0xFFFFFFULL);
                        uint32_t pos2  = q_beg + (uint32_t)(pk >> 24);
                        uint32_t lim1  = (self_mode == 0) ? UINT32_MAX
                                         : arm_self_lim1(pos2, self_mode, opp_sum, seed_len, &query->partition, &part_ix);
                        arm_probe_query_key_to_tmp(ctx, key24, pos2, q_beg, lim1, self_mode,
                                                   &out->tmp_buf, &out->tmp_len, &out->tmp_cap, out->bkt_cnt);
                    }
                }
                arm_scatter_subtile_to_bkts(out, q_beg);
            }
        } else {
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(runtime) num_threads(nth) if(use_sub > 1)
#endif
            for (uint32_t s = 0u; s < use_sub; s++) {
                uint32_t sb = q_beg + (uint32_t)(((uint64_t)s * q_span) / use_sub);
                uint32_t se = q_beg + (uint32_t)(((uint64_t)(s + 1u) * q_span) / use_sub);
                arm_generate_subtile_hits_direct(ctx, query->v, q_beg, sb, se,
                                                 self_mode, opp_sum, &query->partition, &subs[s]);
            }
        }
        double _tp2 = g_cli_prof_on ? cli_now_sec() : 0.0;
        if (g_cli_prof_on) g_prof_mtp1_s += _tp2 - _tp1;

        // ================================================================
        // Stage B: Gather + Exact Order Radix Sort + SVE2/L2-Tiled X-Drop
        // ================================================================
        uint32_t bkt_base[ARM_N_DIAG_BKTS + 1u];
        uint32_t tot_hits = 0u;
        for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
            bkt_base[b] = tot_hits;
            for (uint32_t s = 0u; s < use_sub; s++) tot_hits += subs[s].bkt_cnt[b];
        }
        bkt_base[ARM_N_DIAG_BKTS] = tot_hits;

        if (tot_hits == 0u) {
            if (g_cli_prof_on) g_prof_mtp2_s += cli_now_sec() - _tp2;
            continue;
        }

        if (tot_hits > ctx->sorted_cap) {
            free(ctx->sorted_hits);
            free(ctx->radix_tmp);
            ctx->sorted_cap  = arm_next_pow2(tot_hits);
            ctx->sorted_hits = (ArmHit *)malloc((size_t)ctx->sorted_cap * sizeof(ArmHit));
            ctx->radix_tmp   = (ArmHit *)malloc((size_t)ctx->sorted_cap * sizeof(ArmHit));
            if (!ctx->sorted_hits || !ctx->radix_tmp) { perror("malloc sorted_hits"); exit(1); }
        }
        ArmHit *sorted_hits = ctx->sorted_hits;
        ArmHit *radix_tmp   = ctx->radix_tmp;
        const uint32_t max_p2r = ((q_span + 1u) << 4);

#if defined(__ARM_FEATURE_SVE2)
        if (t_cls4 != NULL && svcntb() == 64u && n_vtiles > 1u) {
            // ---- Parallel L2 Virtual Target Tiling (Pass A: 256 KB L2 tiles -> Pass B: L1d diag_tab) ----
            if (tot_hits > ctx->vtile_cap) {
                free(ctx->vt_hits);
                free(ctx->vt_hidx);
                free(ctx->xres);
                ctx->vtile_cap = arm_next_pow2(tot_hits);
                ctx->vt_hits   = (ArmHit   *)malloc((size_t)ctx->vtile_cap * sizeof(ArmHit));
                ctx->vt_hidx   = (uint32_t *)malloc((size_t)ctx->vtile_cap * sizeof(uint32_t));
                ctx->xres      = (uint16_t *)malloc((size_t)ctx->vtile_cap * sizeof(uint16_t));
                if (!ctx->vt_hits || !ctx->vt_hidx || !ctx->xres) { perror("malloc vtile"); exit(1); }
            }

            // B0: Parallel gather + radix-sort per hDiag bucket + per-bucket target-tile histogram
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if(nth > 1)
#endif
            for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
                uint32_t bb = bkt_base[b];
                uint32_t bn = bkt_base[b + 1u] - bb;
                uint32_t *vc = bkt_vt_cnt + (size_t)b * n_vtiles;
                memset(vc, 0, (size_t)n_vtiles * sizeof(uint32_t));
                if (bn == 0u) continue;
                arm_gather_and_radix_sort_bucket(subs, use_sub, b,
                                                 sorted_hits + bb, radix_tmp + bb,
                                                 bn, max_p2r, use_l2part_a);
                const ArmHit * restrict sh = sorted_hits + bb;
                for (uint32_t i = 0u; i < bn; i++) vc[sh[i].pos1 >> vtile_sh]++;
            }

            // Prefix sum over (target tile, bucket) -> converts bkt_vt_cnt into disjoint write offsets!
            uint32_t vsum = 0u;
            for (uint32_t vt = 0u; vt < n_vtiles; vt++) {
                vt_off[vt] = vsum;
                for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
                    uint32_t *cell = &bkt_vt_cnt[(size_t)b * n_vtiles + vt];
                    uint32_t c = *cell;
                    *cell = vsum;
                    vsum += c;
                }
            }
            vt_off[n_vtiles] = vsum;

            // B1: 100% Parallel scatter into L2-resident target tiles
            ArmHit   *vt_hits = ctx->vt_hits;
            uint32_t *vt_hidx = ctx->vt_hidx;
            uint16_t *xres    = ctx->xres;
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if(nth > 1)
#endif
            for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
                uint32_t bb = bkt_base[b];
                uint32_t bn = bkt_base[b + 1u] - bb;
                if (bn == 0u) continue;
                uint32_t * restrict vo = bkt_vt_cnt + (size_t)b * n_vtiles;
                const ArmHit * restrict sh = sorted_hits + bb;
                for (uint32_t i = 0u; i < bn; i++) {
                    ArmHit h = sh[i];
                    uint32_t p = vo[h.pos1 >> vtile_sh]++;
                    vt_hits[p] = h;
                    vt_hidx[p] = bb + i;
                }
            }

            // B2 (Pass A): Parallel unblocked SVE2 evaluation across 256 KB L2 target tiles
            // Split large tiles into <= 65,536-hit chunks for balanced scheduling across 37+ cores!
            typedef struct { uint32_t beg, end; } ArmVtTask;
            uint32_t max_tasks = n_vtiles + (tot_hits >> 16) + 8u;
            ArmVtTask *vtasks  = (ArmVtTask *)malloc((size_t)max_tasks * sizeof(ArmVtTask));
            uint32_t n_vtasks  = 0u;
            for (uint32_t vt = 0u; vt < n_vtiles; vt++) {
                uint32_t vb = vt_off[vt], ve = vt_off[vt + 1u];
                for (uint32_t pos = vb; pos < ve; pos += 65536u) {
                    uint32_t pend = (pos + 65536u < ve) ? (pos + 65536u) : ve;
                    vtasks[n_vtasks].beg = pos;
                    vtasks[n_vtasks].end = pend;
                    n_vtasks++;
                }
            }
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nth > 1)
#endif
            for (uint32_t tk = 0u; tk < n_vtasks; tk++) {
                uint32_t tb = vtasks[tk].beg, te = vtasks[tk].end;
                arm_eval_vtile_unblocked_sve2(xDrop, hsp_s, ctx->max_sub, ctx->xdrop8_safe, has_sent,
                                              ctx->msub64, ctx->msub8,
                                              t_cls4, t_len, ctx->q_cls, q_len, q_beg,
                                              vt_hits + tb, vt_hidx + tb, te - tb, xres);
            }
            free(vtasks);

            // B3 (Pass B): L1d-resident diag_tab sweep (touches zero sequence bytes for 99.8% of hits!)
            const uint64_t ep_hi = (uint64_t)ep << 32;
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(runtime) num_threads(nth) if(nth > 1)
#endif
            for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
                uint64_t *my_diag = ctx->diag_tab + (b << 8);
                ArmHspVec *hv     = &ctx->bkt_hsps[b];
                hv->len = 0u;
                uint32_t bb = bkt_base[b];
                uint32_t bn = bkt_base[b + 1u] - bb;
                if (bn == 0u) continue;
                const ArmHit   * restrict harr = sorted_hits + bb;
                const uint16_t * restrict xr   = xres + bb;
                for (uint32_t h = 0u; h < bn; h++) {
                    uint32_t pos1 = harr[h].pos1;
                    uint32_t p2r  = harr[h].p2r;
                    uint32_t pos2 = q_beg + (p2r >> 4);
                    int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
                    uint32_t slot = ((uint32_t)diag) & (ARM_DIAG_PER_BKT - 1u);
                    uint64_t entry = my_diag[slot];
                    uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
                    if (oldDiagEnd > pos2 - seed_len) continue;
                    uint16_t rsc = xr[h];
                    if (__builtin_expect(rsc != 0xFFFFu, 1)) {
                        uint32_t extent = pos2 + (uint32_t)rsc;
                        my_diag[slot] = ep_hi | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                    } else {
                        uint32_t sl = 0u, sr = 0u;
                        if (arm_xdrop_hit_scalar_exact(my_diag, ep, seed_len, xDrop, hsp_s,
                                                       ctx->max_sub, sub,
                                                       target->v, t_len, query->v, q_len,
                                                       pos1, pos2, &sl, &sr)) {
                            uint32_t hp1, hp2, hlen;
                            score sim;
                            if (arm_eval_hsp_candidate(target->v, query->v, pos1, pos2, diag,
                                                       sl, sr, hp, &hp1, &hp2, &hlen, &sim)) {
                                ArmHspOut ho;
                                ho.orig_pos2 = pos2;
                                ho.orig_pos1 = pos1;
                                ho.orig_rank = p2r & 15u;
                                ho.hsp_pos1  = hp1;
                                ho.hsp_pos2  = hp2;
                                ho.hsp_len   = hlen;
                                ho.sim       = sim;
                                arm_hspvec_push(hv, ho);
                            }
                        }
                    }
                }
            }
        } else if (t_cls4 != NULL && svcntb() == 64u) {
            // ---- Single-Pass 256-Bucket SVE2+i8mm Path (skips covered hits in 2 cycles) ----
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(runtime) num_threads(nth) if(nth > 1)
#endif
            for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
                ctx->bkt_hsps[b].len = 0u;
                uint32_t bb = bkt_base[b];
                uint32_t bn = bkt_base[b + 1u] - bb;
                if (bn == 0u) continue;
                arm_gather_and_radix_sort_bucket(subs, use_sub, b,
                                                 sorted_hits + bb, radix_tmp + bb,
                                                 bn, max_p2r, use_l2part_a);
                arm_eval_sorted_bucket_sve2(ctx->diag_tab + (b << 8), ep, seed_len,
                                            xDrop, hsp_s, ctx->max_sub, ctx->xdrop8_safe, has_sent,
                                            ctx->msub64, ctx->msub8, sub,
                                            target->v, t_cls4, t_len, query->v, ctx->q_cls, q_len,
                                            q_beg, sorted_hits + bb, bn, hp, &ctx->bkt_hsps[b]);
            }
        } else
#endif
        {
            // ---- Portable Scalar Fallback ----
#if defined(FAST_LASTZ_USE_OPENMP)
            #pragma omp parallel for schedule(runtime) num_threads(nth) if(nth > 1)
#endif
            for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
                uint64_t *my_diag = ctx->diag_tab + (b << 8);
                ArmHspVec *hv     = &ctx->bkt_hsps[b];
                hv->len = 0u;
                uint32_t bb = bkt_base[b];
                uint32_t bn = bkt_base[b + 1u] - bb;
                if (bn == 0u) continue;
                arm_gather_and_radix_sort_bucket(subs, use_sub, b,
                                                 sorted_hits + bb, radix_tmp + bb,
                                                 bn, max_p2r, use_l2part_a);
                const ArmHit * restrict harr = sorted_hits + bb;
                for (uint32_t h = 0u; h < bn; h++) {
                    uint32_t pos1 = harr[h].pos1;
                    uint32_t p2r  = harr[h].p2r;
                    uint32_t pos2 = q_beg + (p2r >> 4);
                    uint32_t sl = 0u, sr = 0u;
                    if (arm_xdrop_hit_scalar_exact(my_diag, ep, seed_len, xDrop, hsp_s,
                                                   ctx->max_sub, sub,
                                                   target->v, t_len, query->v, q_len,
                                                   pos1, pos2, &sl, &sr)) {
                        uint32_t hp1, hp2, hlen;
                        score sim;
                        if (arm_eval_hsp_candidate(target->v, query->v, pos1, pos2,
                                                   (int32_t)pos1 - (int32_t)pos2,
                                                   sl, sr, hp, &hp1, &hp2, &hlen, &sim)) {
                            ArmHspOut ho;
                            ho.orig_pos2 = pos2;
                            ho.orig_pos1 = pos1;
                            ho.orig_rank = p2r & 15u;
                            ho.hsp_pos1  = hp1;
                            ho.hsp_pos2  = hp2;
                            ho.hsp_len   = hlen;
                            ho.sim       = sim;
                            arm_hspvec_push(hv, ho);
                        }
                    }
                }
            }
        }
        if (g_cli_prof_on) g_prof_mtp2_s += cli_now_sec() - _tp2;

        // ================================================================
        // Stage C: Deterministic Merge & Exact Stock-LASTZ Callback Order
        // ================================================================
        ArmHspVec *merged = &ctx->merged_hsps;
        merged->len = 0u;
        for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
            uint32_t n = ctx->bkt_hsps[b].len;
            if (n == 0u) continue;
            if (merged->len + n > merged->cap) {
                uint32_t nc = merged->cap ? merged->cap : 256u;
                while (nc < merged->len + n) nc <<= 1;
                merged->data = (ArmHspOut *)realloc(merged->data, (size_t)nc * sizeof(ArmHspOut));
                if (!merged->data) { perror("realloc merged ArmHspOut"); exit(1); }
                merged->cap = nc;
            }
            memcpy(merged->data + merged->len, ctx->bkt_hsps[b].data, (size_t)n * sizeof(ArmHspOut));
            merged->len += n;
        }
        if (merged->len > 1u) {
            qsort(merged->data, merged->len, sizeof(ArmHspOut), arm_cmp_hsp_order);
        }
        if (merged->len > 0u) {
            if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                (*(hp->anchors))->haveScores = true;
            }
            for (uint32_t i = 0u; i < merged->len; i++) {
                (*hp->reporter)(hp->reporterInfo,
                                merged->data[i].hsp_pos1,
                                merged->data[i].hsp_pos2,
                                merged->data[i].hsp_len,
                                merged->data[i].sim);
            }
        }
    }

    free(q_chunk_pcnt);
    free(q_chunk_poff);
    free(q_part_base);
    free(bkt_vt_cnt);
    free(vt_off);

    if (g_cli_prof_on) g_prof_seed_s += cli_now_sec() - _ts0;
}

// ============================================================================
// 8. Short-Query Batch Hooks & Cleanup
// ============================================================================

int fast_lastz_cli_can_batch_short_queries(const control *p, const seq *query) {
    (void)p; (void)query;
    return 0;
}

void fast_lastz_cli_presearch_short_batch(
    seq *target, control *p, void *hitProcInfo,
    const FastCliShortQueryInput *queries, uint32_t n_queries,
    int both_strands
) {
    (void)target; (void)p; (void)hitProcInfo; (void)queries; (void)n_queries; (void)both_strands;
}

void fast_lastz_cli_set_active_batch_slot(int32_t slot_idx) { (void)slot_idx; }
uint32_t fast_lastz_cli_get_batch_slot_count(int32_t slot_idx) { (void)slot_idx; return 0u; }
segtable *fast_lastz_cli_fill_batch_slot_anchors(int32_t slot_idx, segtable *dst_anchors, int rcf_id, const u8 **out_rc) {
    (void)slot_idx; (void)rcf_id;
    if (out_rc) *out_rc = NULL;
    return dst_anchors;
}

void fast_lastz_cli_cleanup(void) {
    if (g_cli_prof_on && g_arm_hbm_alloc_b > 0) {
        fprintf(stderr, "[M::hbm_hugetlb] node=%d mode=%s allocated_mb=%.1f\n",
                g_arm_hbm_node, g_arm_hbm_mstr, (double)g_arm_hbm_alloc_b / (1024.0 * 1024.0));
    }
    cli_prof_report_dtor();
#if defined(FAST_LASTZ_USE_OPENMP)
    #pragma omp parallel
    {
        if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
        gapped_extend_tls_cleanup();
        twilight_engine_b_tls_cleanup();
    }
#else
    if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
    gapped_extend_tls_cleanup();
    twilight_engine_b_tls_cleanup();
#endif
    ArmCliEngine *ctx = &g_arm;
    arm_hot_free(ctx->csr_bm,   &ctx->csr_bm_msz);   ctx->csr_bm   = NULL; ctx->csr_bm_cap   = 0u;
    arm_hot_free(ctx->csr_rank, &ctx->csr_rank_msz); ctx->csr_rank = NULL; ctx->csr_rank_cap = 0u;
    arm_hot_free(ctx->csr_off,  &ctx->csr_off_msz);  ctx->csr_off  = NULL; ctx->csr_off_cap  = 0u;
    arm_hot_free(ctx->pos_arr,  &ctx->pos_msz);      ctx->pos_arr  = NULL; ctx->pos_cap      = 0u;
    arm_hot_free(ctx->t_cls4,   &ctx->t_cls4_msz);   ctx->t_cls4   = NULL; ctx->t_cls4_cap   = 0u;
    arm_hot_free(ctx->q_cls,    &ctx->q_cls_msz);    ctx->q_cls    = NULL; ctx->q_cls_cap    = 0u;
    arm_hot_free(ctx->diag_tab, &ctx->diag_msz);     ctx->diag_tab = NULL;
    if (ctx->subs) {
        for (uint32_t s = 0u; s < ctx->subs_cap; s++) {
            free(ctx->subs[s].buf);
            free(ctx->subs[s].tmp_buf);
        }
        free(ctx->subs); ctx->subs = NULL; ctx->subs_cap = 0u;
    }
    if (ctx->qchunks) {
        for (uint32_t c = 0u; c < ctx->qchunks_cap; c++) free(ctx->qchunks[c].raw);
        free(ctx->qchunks); ctx->qchunks = NULL; ctx->qchunks_cap = 0u;
    }
    free(ctx->qpk_part);    ctx->qpk_part    = NULL; ctx->qpk_part_cap = 0u;
    free(ctx->sorted_hits); ctx->sorted_hits = NULL;
    free(ctx->radix_tmp);   ctx->radix_tmp   = NULL; ctx->sorted_cap   = 0u;
    free(ctx->vt_hits);     ctx->vt_hits     = NULL;
    free(ctx->vt_hidx);     ctx->vt_hidx     = NULL;
    free(ctx->xres);        ctx->xres        = NULL; ctx->vtile_cap    = 0u;
    for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
        free(ctx->bkt_hsps[b].data);
        ctx->bkt_hsps[b].data = NULL;
        ctx->bkt_hsps[b].len  = 0u;
        ctx->bkt_hsps[b].cap  = 0u;
    }
    free(ctx->merged_hsps.data);
    ctx->merged_hsps.data = NULL;
    ctx->merged_hsps.len  = 0u;
    ctx->merged_hsps.cap  = 0u;
    ctx->active    = 0;
    ctx->n_t_seeds = 0u;
}

#endif // ARM_SVE2_ENGINE_H
