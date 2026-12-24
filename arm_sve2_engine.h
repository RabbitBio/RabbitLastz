/*
 * arm_sve2_engine.h — Native ARMv9 (512-bit SVE2 + SVE2-BITPERM) + OpenMP
 * deterministic seed-and-extend engine for LASTZ.
 *
 * Included from fast_cli_bridge.c on aarch64 targets.
 *
 * Architecture highlights:
 *   1. Native OpenMP runtime integration (OMP_NUM_THREADS, OMP_SCHEDULE,
 *      OMP_PROC_BIND, OMP_PLACES) via `#pragma omp parallel for schedule(runtime)`.
 *   2. 512-bit SVE2 DNA 2-bit encoding (`svtbl2_u8`) + 8-wide 64-bit hardware
 *      bit-extract (`svbext_u64` via SVE2-BITPERM) with exact portable fallback.
 *   3. 256-partition L2-resident (<= 256 KB/partition for 768 KB private L2)
 *      parallel 24-bit succinct CSR target index preserving descending pos1 order.
 *   4. 256-bucket hDiag-partitioned (`b = (hDiag >> 8) & 255`) parallel search:
 *      each bucket owns 256 private diag_tab slots (2 KB in L1d) and evaluates
 *      hits with 512-bit SVE2 `svtbl2_s16` 32-lane Kogge-Stone X-drop, then emits
 *      HSPs in exact stock-LASTZ `(pos2 ASC, rank ASC, pos1 DESC)` order for 100%
 *      SHA-256 bit-exactness across 1..608 threads and any OMP_SCHEDULE.
 */

#ifndef ARM_SVE2_ENGINE_H
#define ARM_SVE2_ENGINE_H

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif

// ============================================================================
// 0. Hierarchical HBM 2MB HugeTLB Allocator (`LASTZ_HBM_NODE=auto|<node_id>`)
//    Places hot random-access target CSR & class arrays directly into local HBM
//    static 2MB HugePages (e.g. NUMA node i+16 on 32-NUMA ARMv9 systems) via
//    Linux SYS_set_mempolicy + MAP_HUGETLB, while keeping stacks/small heap in DDR.
// ============================================================================

#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif

static int    g_arm_hbm_checked   = 0;
static int    g_arm_hbm_node      = -1; // -1: disabled, >=0: target HBM NUMA node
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
        g_arm_hbm_checked = 1;
    }
    return g_arm_hbm_node;
}

static void *arm_hot_alloc(size_t bytes, size_t *out_mmap_sz) {
    *out_mmap_sz = 0;
    int hbm_node = arm_detect_hbm_node();
#if defined(MAP_HUGETLB) && defined(SYS_set_mempolicy)
    if (hbm_node >= 0 && bytes >= (512ULL << 10)) {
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

    // Precomputed bit positions for portable scalar PEXT fallback
    uint8_t  ry_pos[16];
    uint8_t  ag_pos[16];

    // ASCII -> 2-bit table (0..3 valid, 0xFF invalid)
    uint8_t  u2b_128[128] __attribute__((aligned(64)));

    // 24-bit succinct CSR target index (HBM HugeTLB backed when LASTZ_HBM_NODE is set)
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

    u8      *t_cls;
    uint32_t t_cls_cap;
    size_t   t_cls_msz;
    u8      *q_cls;
    uint32_t q_cls_cap;
    size_t   q_cls_msz;

    // Diagonal deduplication table (65536 * 8B = 512 KB; 256 buckets * 2 KB/bucket)
    uint64_t *diag_tab;
    size_t    diag_msz;
    uint32_t  cur_epoch;
} ArmCliEngine;

static ArmCliEngine g_arm = { 0 };

static inline uint32_t arm_next_pow2(uint32_t v) {
    if (v <= 64u) return 64u;
    v--;
    v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
    return v + 1u;
}

static inline void arm_ensure_u8(u8 **ptr, uint32_t *cap, size_t *msz, uint32_t need) {
    if (need > *cap) {
        uint32_t nc = arm_next_pow2(need);
        arm_hot_free(*ptr, msz);
        *ptr = (u8 *)arm_hot_alloc((size_t)nc, msz);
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
    const uint64_t w8[8],
    svuint64_t v_mask_ry,
    svuint64_t v_mask_ag,
    uint32_t ag_bits,
    uint32_t out_keys[8]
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
    ctx->diag_tab = (uint64_t *)arm_hot_alloc((size_t)ARM_DIAG_HASH_SIZE * sizeof(uint64_t), &ctx->diag_msz);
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
    if (ry_b + ag_b > 24u) return 0; // Compact 24-bit CSR covers 12of19 and all <=24-bit seeds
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
            if (n_cls >= 7) continue; // reserve class 7 as exact-escape sentinel (+30000)
            matched_c = n_cls++;
            cls_reps[matched_c] = ch;
        }
        accepted[n_acc++] = ch;
        ctx->mcls_q[ch]   = (uint8_t)matched_c;
        ctx->mcls_t[ch]   = (uint8_t)(matched_c << 3);
    }

    if (n_cls == 0 || ctx->mcls_q['A'] >= 7u || ctx->mcls_q['C'] >= 7u ||
        ctx->mcls_q['G'] >= 7u || ctx->mcls_q['T'] >= 7u) {
        return;
    }

    for (int ch = 0; ch < 128; ch++) {
        if (ctx->mcls_q[ch] >= 7u) {
            ctx->mcls_q[ch] = 7u;
            ctx->mcls_t[ch] = (uint8_t)(7u << 3);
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
            if ((score)ctx->msub64[ctx->mcls_t[ci] | ctx->mcls_q[cj]] != want) {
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

// ============================================================================
// 4. SVE2 Seed Extraction & 256-Partition Parallel CSR Target Builder
// ============================================================================

// Extract all target seeds whose 1-based end position `pos = i + 1` lies in [c_beg + 1, c_end].
// Uses up to (seed_len - 1) bytes of lookbehind before c_beg for exact boundary equivalence.
// Outputs packed uint64: `(pos << 24) | key24` in strictly ascending `pos` order.
static uint32_t arm_extract_target_chunk(
    const ArmCliEngine *ctx,
    const u8 *seq,
    uint32_t c_beg,
    uint32_t c_end,
    uint32_t part_shift,
    uint64_t *pack_out,
    uint32_t *part_cnt
) {
    const uint32_t seed_len = ctx->seed_len;
    const uint32_t step     = ctx->step;
    const s8 *u2b           = upper_nuc_to_bits;

    uint32_t scan_beg = (c_beg >= seed_len - 1u) ? (c_beg - (seed_len - 1u)) : 0u;
    uint64_t w   = 0ULL;
    uint32_t run = 0u;
    uint32_t n   = 0u;
    uint32_t i   = scan_beg;

    // Warm up context bytes [scan_beg .. c_beg)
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
                    for (; k + 8u <= 64u; k += 8u) {
                        uint64_t w8[8] __attribute__((aligned(64)));
                        uint32_t k8[8] __attribute__((aligned(32)));
                        for (uint32_t u = 0u; u < 8u; u++) {
                            w = (w << 2) | (uint64_t)bbuf[k + u];
                            w8[u] = w;
                        }
                        arm_extract_keys_8_sve2(w8, v_mry, v_mag, ag_b, k8);
                        uint32_t base_pos = i + k + 1u;
                        for (uint32_t u = 0u; u < 8u; u++) {
                            uint32_t key = k8[u];
                            pack_out[n++] = ((uint64_t)(base_pos + u) << 24) | (uint64_t)key;
                            part_cnt[key >> part_shift]++;
                        }
                    }
#endif
                    for (; k < 64u; k++) {
                        w = (w << 2) | (uint64_t)bbuf[k];
                        uint32_t key = arm_extract_key_scalar(ctx, w);
                        pack_out[n++] = ((uint64_t)(i + k + 1u) << 24) | (uint64_t)key;
                        part_cnt[key >> part_shift]++;
                    }
                } else {
                    for (; k < 64u; k++) {
                        w = (w << 2) | (uint64_t)bbuf[k];
                        uint32_t pos = i + k + 1u;
                        if ((pos % step) == 0u) {
                            uint32_t key = arm_extract_key_scalar(ctx, w);
                            pack_out[n++] = ((uint64_t)pos << 24) | (uint64_t)key;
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
                                pack_out[n++] = ((uint64_t)pos << 24) | (uint64_t)key;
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
                pack_out[n++] = ((uint64_t)pos << 24) | (uint64_t)key;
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
        ctx->csr_bm   = (uint64_t *)arm_hot_alloc((size_t)ctx->csr_bm_cap * sizeof(uint64_t),   &ctx->csr_bm_msz);
        ctx->csr_rank = (uint32_t *)arm_hot_alloc((size_t)ctx->csr_rank_cap * sizeof(uint32_t), &ctx->csr_rank_msz);
    }

    int nth = fast_lastz_cli_get_threads();
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    if (nth < 1) nth = 1;

    // Choose L2-friendly partition count P (up to 256 partitions; each partition <= 65536 keys = 256 KB cnt)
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

    // Parallel extraction chunks (auto-sized for OpenMP schedule(runtime))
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

    // Also encode t_cls in parallel during chunk pass if xdrop16_safe
    int t_cls_ok = 0, t_has_sent = 0;
    if (ctx->xdrop16_safe) {
        arm_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, &ctx->t_cls_msz, t_len + 128u);
        memset(ctx->t_cls + t_len, 0, 128u);
        t_cls_ok = 1;
    }
    int *chunk_cls_ok   = (int *)calloc(n_chunks, sizeof(int));
    int *chunk_cls_sent = (int *)calloc(n_chunks, sizeof(int));

    // Step 1: Parallel SVE2 seed extraction + t_cls encoding per chunk
#if defined(FAST_LASTZ_USE_OPENMP)
    #pragma omp parallel for schedule(runtime) num_threads(nth) if(n_chunks > 1 && nth > 1)
#endif
    for (uint32_t c = 0u; c < n_chunks; c++) {
        uint32_t c_beg = (uint32_t)(((uint64_t)c * t_len) / n_chunks);
        uint32_t c_end = (uint32_t)(((uint64_t)(c + 1u) * t_len) / n_chunks);
        uint32_t max_c = ((c_end - c_beg) / ctx->step) + 64u;
        uint64_t *buf  = (uint64_t *)cli_alloc64((size_t)max_c * sizeof(uint64_t));
        uint32_t *pcnt = chunk_pcnt + (size_t)c * n_parts;
        chunk_buf[c]   = buf;
        chunk_len[c]   = arm_extract_target_chunk(ctx, target->v, c_beg, c_end, part_shift, buf, pcnt);
        if (ctx->xdrop16_safe) {
            int l_sent = 0;
            chunk_cls_ok[c]   = arm_encode_mcls(ctx->t_cls + c_beg, target->v + c_beg, c_end - c_beg,
                                                ctx->mcls_t, (uint8_t)(7u << 3), &l_sent);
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

    // Prefix sums across chunks & partitions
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
        ctx->pos_arr = (uint32_t *)arm_hot_alloc((size_t)nc * sizeof(uint32_t), &ctx->pos_msz);
        ctx->pos_cap = nc;
    }

    // Step 1b: Scatter chunks into partition-contiguous `part_pk` (preserves strictly ascending pos1 order!)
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

    // Step 2: Parallel L2-resident per-partition CSR build (writes pos_arr in DESCENDING pos1 order!)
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

        // Compact per-partition CSR start offsets for non-empty keys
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

        // Reverse scan writes each key's positions in STRICT DESCENDING pos1 order!
        uint32_t *pos_out = ctx->pos_arr;
        for (uint32_t idx = pe; idx > pb; ) {
            uint64_t pk = part_pk[--idx];
            pos_out[lcnt[pk & part_mask]++] = (uint32_t)(pk >> 24);
        }
        free(lcnt);
    }
    free(part_pk);

    // Step 2b: Global csr_rank & csr_off assembly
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
        ctx->csr_off     = (uint32_t *)arm_hot_alloc((size_t)nc * sizeof(uint32_t), &ctx->csr_off_msz);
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
// 6. Native 512-bit SVE2 Kogge-Stone Ungapped X-Drop Evaluation
// ============================================================================

static inline int arm_xdrop_hit_eval(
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
    const u8 * restrict t_cls,
    uint32_t t_len,
    const u8 * restrict q_v,
    const u8 * restrict q_cls,
    uint32_t q_len,
    uint32_t pos1,
    uint32_t pos2,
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
    uint32_t rightScanned = 0u;
    const uint32_t max_right = stop_r_pos - pos1;

#if defined(__ARM_FEATURE_SVE2)
    if (t_cls != NULL && svcnth() == 32u && max_right >= 32u) {
        const svbool_t pg16 = svptrue_b16();
        const svint16x2_t v_sub = svcreate2_s16(svld1_s16(pg16, msub64), svld1_s16(pg16, msub64 + 32));
        const svint16_t v_zero  = svdup_n_s16(0);
        const svint16_t v_xd    = svdup_n_s16((int16_t)xDrop);

        uint32_t off = 0u;
        int hit_sent = 0;
        while (off + 32u <= max_right) {
            svuint16_t vt = svld1ub_u16(pg16, t_cls + pos1 + off);
            svuint16_t vq = svld1ub_u16(pg16, q_cls + pos2 + off);
            svint16_t v_p = svtbl2_s16(v_sub, svorr_u16_x(pg16, vt, vq));
            if (has_sent && svptest_any(pg16, svcmpge_n_s16(pg16, v_p, 29000))) {
                hit_sent = 1;
                break;
            }
            // Exact 32-lane Kogge-Stone prefix sum (mathematically overflow-free up to first drop)
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 31));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 30));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 28));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 24));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 16));

            svint16_t v_def = svdup_n_s16((int16_t)(rightScore - runScore));
            svint16_t v_m   = svmax_s16_x(pg16, v_p, v_def);
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 31));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 30));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 28));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 24));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 16));

            svbool_t p_drop = svcmplt_s16(pg16, v_p, svsub_s16_x(pg16, v_m, v_xd));
            if (svptest_any(pg16, p_drop)) {
                svbool_t p_incl = svbrka_b_z(pg16, p_drop);
                rightScore = runScore + (score)svlastb_s16(p_incl, v_m);
                off += (uint32_t)svcntp_b16(pg16, p_incl);
                rightScanned = off;
                goto right_done;
            }
            rightScore = runScore + (score)svlastb_s16(pg16, v_m);
            runScore  += (score)svlastb_s16(pg16, v_p);
            off += 32u;
        }
        // Scalar tail (or sentinel fallback) from `off`
        {
            const u8 *s1 = t_v + pos1 + off, *s2 = q_v + pos2 + off, *s1_end = t_v + stop_r_pos;
            (void)hit_sent;
            while (s1 < s1_end && runScore >= rightScore - xDrop) {
                runScore += sub[*s1++][*s2++];
                if (runScore > rightScore) rightScore = runScore;
            }
            rightScanned = (uint32_t)(s1 - (t_v + pos1));
        }
    } else
#endif
    {
        const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *s1_end = t_v + stop_r_pos;
        while (s1 < s1_end && runScore >= rightScore - xDrop) {
            runScore += sub[*s1++][*s2++];
            if (runScore > rightScore) rightScore = runScore;
        }
        rightScanned = (uint32_t)(s1 - (t_v + pos1));
    }

#if defined(__ARM_FEATURE_SVE2)
right_done:
#endif
    {
        uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
        if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
            my_diag[slot] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
        }
    }

    const score need_left = hsp_s - rightScore;
    if (need_left <= 0) {
        *out_stop_l = stop_l_pos;
        *out_stop_r = stop_r_pos;
        return 1;
    }

    const uint32_t max_left = pos1 - stop_l_pos;
    if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) return 0;

    // 8-instruction 512-bit SVE2 + i8mm (svtbl_s8 + svusdot_s32) 64-bp left-scan upper-bound rejecter!
    // Sound mathematical proof: if sum64 < -xDrop (or hard-stop -128 encountered) AND pos_ub64 < need_left,
    // left extension is guaranteed to terminate <= 64 bp with peak score < need_left (0 false negatives!).
#if defined(__ARM_FEATURE_SVE2) && defined(__ARM_FEATURE_SVE_MATMUL_INT8)
    if (t_cls != NULL && xdrop8_safe > 0 && max_left >= 64u && svcntb() == 64u) {
        const svbool_t p8  = svptrue_b8();
        const svbool_t p32 = svptrue_b32();
        svint8_t  v_sub8 = svld1_s8(p8, msub8);
        svuint8_t idx64  = svorr_u8_x(p8, svld1_u8(p8, t_cls + pos1 - 64u), svld1_u8(p8, q_cls + pos2 - 64u));
        svint8_t  vs8    = svtbl_s8(v_sub8, idx64);
        int has_neg128   = svptest_any(p8, svcmpeq_n_s8(p8, vs8, (int8_t)-128));
        if (!has_neg128 || (xdrop8_safe == 2 && !has_sent)) {
            const svuint8_t v_ones = svdup_n_u8(1u);
            const svint32_t v_z32  = svdup_n_s32(0);
            int32_t pos_ub = (int32_t)svaddv_s32(p32, svusdot_s32(v_z32, v_ones, svmax_n_s8_x(p8, vs8, 0)));
            if (pos_ub < (int32_t)need_left) {
                if (has_neg128) return 0;
                int32_t sum64 = (int32_t)svaddv_s32(p32, svusdot_s32(v_z32, v_ones, vs8));
                if (sum64 < -(int32_t)xDrop) return 0;
            }
        }
    }
#else
    (void)xdrop8_safe; (void)msub8;
#endif

    score lrun = 0, lbest = 0;
#if defined(__ARM_FEATURE_SVE2)
    if (t_cls != NULL && svcnth() == 32u && max_left >= 32u) {
        const svbool_t pg16 = svptrue_b16();
        const svint16x2_t v_sub = svcreate2_s16(svld1_s16(pg16, msub64), svld1_s16(pg16, msub64 + 32));
        const svint16_t v_zero  = svdup_n_s16(0);
        const svint16_t v_xd    = svdup_n_s16((int16_t)xDrop);

        uint32_t off = 0u;
        while (off + 32u <= max_left) {
            svuint16_t vt = svrev_u16(svld1ub_u16(pg16, t_cls + pos1 - off - 32u));
            svuint16_t vq = svrev_u16(svld1ub_u16(pg16, q_cls + pos2 - off - 32u));
            svint16_t v_p = svtbl2_s16(v_sub, svorr_u16_x(pg16, vt, vq));
            if (has_sent && svptest_any(pg16, svcmpge_n_s16(pg16, v_p, 29000))) {
                break;
            }
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 31));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 30));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 28));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 24));
            v_p = svqadd_s16(v_p, svext_s16(v_zero, v_p, 16));

            svint16_t v_def = svdup_n_s16((int16_t)(lbest - lrun));
            svint16_t v_m   = svmax_s16_x(pg16, v_p, v_def);
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 31));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 30));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 28));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 24));
            v_m = svmax_s16_x(pg16, v_m, svext_s16(v_def, v_m, 16));

            svbool_t p_drop = svcmplt_s16(pg16, v_p, svsub_s16_x(pg16, v_m, v_xd));
            if (svptest_any(pg16, p_drop)) {
                svbool_t p_incl = svbrka_b_z(pg16, p_drop);
                lbest = lrun + (score)svlastb_s16(p_incl, v_m);
                if (lbest >= need_left) {
                    *out_stop_l = stop_l_pos;
                    *out_stop_r = stop_r_pos;
                    return 1;
                }
                return 0;
            }
            lbest = lrun + (score)svlastb_s16(pg16, v_m);
            if (lbest >= need_left) {
                *out_stop_l = stop_l_pos;
                *out_stop_r = stop_r_pos;
                return 1;
            }
            lrun += (score)svlastb_s16(pg16, v_p);
            off += 32u;
        }
        // Scalar tail from `off`
        const u8 *l1 = t_v + pos1 - off, *l2 = q_v + pos2 - off, *l1_stop = t_v + stop_l_pos;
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
#endif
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

// ============================================================================
// 7. Deterministic 256-Bucket Parallel Strand Search
// ============================================================================

typedef struct {
    ArmHit  *buf;
    uint32_t cap;
    uint32_t bkt_off[ARM_N_DIAG_BKTS];
    uint32_t bkt_cnt[ARM_N_DIAG_BKTS];
} ArmSubTileHits;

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
    const uint64_t *bm  = ctx->csr_bm;
    const uint32_t *rk  = ctx->csr_rank;
    const uint32_t *off = ctx->csr_off;
    const uint32_t *par = ctx->pos_arr;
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
            uint32_t nc = *tmp_cap ? (*tmp_cap << 1) : 16384u;
            while (nc < *tmp_len + cnt) nc <<= 1;
            *tmp_buf = (ArmHit *)realloc(*tmp_buf, (size_t)nc * sizeof(ArmHit));
            if (!*tmp_buf) { perror("realloc ArmHit"); exit(1); }
            *tmp_cap = nc;
        }
        ArmHit *dst = *tmp_buf + *tmp_len;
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

static void arm_generate_subtile_hits(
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

    ArmHit  *tmp_buf = NULL;
    uint32_t tmp_len = 0u, tmp_cap = 0u;

#define ARM_CUR_LIM1(p2v) \
    ((self_mode == 0) ? UINT32_MAX : arm_self_lim1((p2v), self_mode, opp_sum, seed_len, q_sp, &part_ix))

#if defined(__ARM_FEATURE_SVE2)
    if (svcntb() == 64u && (sub_end - i) >= 64u) {
        const svbool_t pg = svptrue_b8();
        const svuint8x2_t v_u2b = svcreate2_u8(
            svld1_u8(pg, ctx->u2b_128 + 0),
            svld1_u8(pg, ctx->u2b_128 + 64)
        );
#if defined(__ARM_FEATURE_SVE2_BITPERM)
        const svuint64_t v_mry = svdup_n_u64(ctx->mask_ry);
        const svuint64_t v_mag = svdup_n_u64(ctx->mask_ag);
        const uint32_t   ag_b  = ctx->ag_bits;
#endif
        uint8_t bbuf[64] __attribute__((aligned(64)));

        for (; i + 64u <= sub_end; i += 64u) {
            svuint8_t v_in  = svld1_u8(pg, q_v + i);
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
#if defined(__ARM_FEATURE_SVE2_BITPERM)
                for (; k + 8u <= 64u; k += 8u) {
                    uint64_t w8[8] __attribute__((aligned(64)));
                    uint32_t k8[8] __attribute__((aligned(32)));
                    for (uint32_t u = 0u; u < 8u; u++) {
                        w = (w << 2) | (uint64_t)bbuf[k + u];
                        w8[u] = w;
                    }
                    arm_extract_keys_8_sve2(w8, v_mry, v_mag, ag_b, k8);
                    for (uint32_t u = 0u; u < 8u; u++) {
                        __builtin_prefetch(&ctx->csr_bm[k8[u] >> 6], 0, 1);
                    }
                    uint32_t base_p2 = i + k + 1u;
                    for (uint32_t u = 0u; u < 8u; u++) {
                        uint32_t p2 = base_p2 + u;
                        arm_probe_query_key_to_tmp(ctx, k8[u], p2, q_beg, ARM_CUR_LIM1(p2),
                                                   self_mode, &tmp_buf, &tmp_len, &tmp_cap, out->bkt_cnt);
                    }
                }
#endif
                for (; k < 64u; k++) {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    uint32_t p2  = i + k + 1u;
                    uint32_t key = arm_extract_key_scalar(ctx, w);
                    arm_probe_query_key_to_tmp(ctx, key, p2, q_beg, ARM_CUR_LIM1(p2),
                                               self_mode, &tmp_buf, &tmp_len, &tmp_cap, out->bkt_cnt);
                }
                run += 64u;
            } else {
                for (uint32_t k = 0u; k < 64u; k++) {
                    uint8_t b = bbuf[k];
                    if (b >= 4u || q_v[i + k] >= 128u) {
                        run = 0u; w = 0ULL;
                    } else {
                        w = (w << 2) | (uint64_t)b;
                        run++;
                        if (run >= seed_len) {
                            uint32_t p2  = i + k + 1u;
                            uint32_t key = arm_extract_key_scalar(ctx, w);
                            arm_probe_query_key_to_tmp(ctx, key, p2, q_beg, ARM_CUR_LIM1(p2),
                                                       self_mode, &tmp_buf, &tmp_len, &tmp_cap, out->bkt_cnt);
                        }
                    }
                }
            }
        }
    }
#endif

    for (; i < sub_end; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0u; w = 0ULL; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= seed_len) {
            uint32_t p2  = i + 1u;
            uint32_t key = arm_extract_key_scalar(ctx, w);
            arm_probe_query_key_to_tmp(ctx, key, p2, q_beg, ARM_CUR_LIM1(p2),
                                       self_mode, &tmp_buf, &tmp_len, &tmp_cap, out->bkt_cnt);
        }
    }
#undef ARM_CUR_LIM1

    if (tmp_len == 0u) {
        free(tmp_buf);
        return;
    }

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
    for (uint32_t h = 0u; h < tmp_len; h++) {
        ArmHit hit = tmp_buf[h];
        uint32_t p2 = q_beg + (hit.p2r >> 4);
        uint32_t bk = (((uint32_t)(hit.pos1 - p2)) >> 8) & (ARM_N_DIAG_BKTS - 1u);
        out->buf[cur_off[bk]++] = hit;
    }
    free(tmp_buf);
}

static int arm_cmp_hsp_order(const void *pa, const void *pb) {
    const ArmHspOut *a = (const ArmHspOut *)pa;
    const ArmHspOut *b = (const ArmHspOut *)pb;
    if (a->orig_pos2 != b->orig_pos2) return (a->orig_pos2 < b->orig_pos2) ? -1 : 1;
    if (a->orig_rank != b->orig_rank) return (a->orig_rank < b->orig_rank) ? -1 : 1;
    if (a->orig_pos1 != b->orig_pos1) return (a->orig_pos1 > b->orig_pos1) ? -1 : 1; // DESC pos1!
    return 0;
}

static inline void arm_probe_key_st(
    ArmCliEngine *ctx,
    uint32_t key24,
    uint32_t pos2,
    uint32_t lim1,
    int self_mode,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    uint32_t ep, int has_sent
) {
    const uint32_t seed_len = ctx->seed_len;
    const uint32_t n_ranks  = ctx->with_trans ? (1u + ctx->ag_bits) : 1u;
    const uint64_t *bm      = ctx->csr_bm;
    const uint32_t *rk      = ctx->csr_rank;
    const uint32_t *off     = ctx->csr_off;
    const uint32_t *par     = ctx->pos_arr;
    const score xDrop       = hp->xDrop;
    const score hsp_s       = hp->hspThreshold.s;
    const scorerow *sub     = hp->scoring->sub;

    for (uint32_t r = 0u; r < n_ranks; r++) {
        uint32_t k = (r == 0u) ? key24 : (key24 ^ (uint32_t)ctx->rank_to_ag_bit[r - 1u]);
        if (r + 1u < n_ranks) {
            uint32_t kn = key24 ^ (uint32_t)ctx->rank_to_ag_bit[r];
            __builtin_prefetch(&bm[kn >> 6], 0, 1);
        }
        if (!((bm[k >> 6] >> (k & 63u)) & 1ULL)) continue;
        uint32_t gid = arm_csr_gid(bm, rk, k);
        uint32_t bi  = off[gid];
        uint32_t ei  = off[gid + 1u];
        if (self_mode != 0) {
            bi = arm_csr_first_lt(par, bi, ei, lim1);
        }
        for (uint32_t idx = bi; idx < ei; idx++) {
            uint32_t pos1 = par[idx];
            if (idx + 2u < ei) {
                uint32_t np1 = par[idx + 2u];
                __builtin_prefetch(t_cls ? (t_cls + np1) : (t_v + np1), 0, 1);
            }
            uint32_t bkt  = (((uint32_t)(pos1 - pos2)) >> 8) & (ARM_N_DIAG_BKTS - 1u);
            uint32_t stop_l = 0u, stop_r = 0u;
            if (arm_xdrop_hit_eval(ctx->diag_tab + (bkt << 8), ep, seed_len,
                                   xDrop, hsp_s, ctx->max_sub, ctx->xdrop8_safe, has_sent,
                                   ctx->msub64, ctx->msub8, sub,
                                   t_v, t_cls, t_len, q_v, q_cls, q_len,
                                   pos1, pos2, &stop_l, &stop_r)) {
                uint32_t hp1, hp2, hlen;
                score sim;
                if (arm_eval_hsp_candidate(t_v, q_v, pos1, pos2, (int32_t)pos1 - (int32_t)pos2,
                                           stop_l, stop_r, hp, &hp1, &hp2, &hlen, &sim)) {
                    if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                        (*(hp->anchors))->haveScores = true;
                    }
                    (*hp->reporter)(hp->reporterInfo, hp1, hp2, hlen, sim);
                }
            }
        }
    }
}

static void arm_search_strand_st(
    ArmCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    int self_mode,
    uint64_t opp_sum,
    const seqpartition *q_sp
) {
    arm_reset_diag_hash(ctx);
    const uint32_t seed_len = ctx->seed_len;
    const int has_sent      = (ctx->t_has_sent | ctx->q_has_sent);
    const uint32_t ep       = ctx->cur_epoch;
    const s8 *u2b           = upper_nuc_to_bits;

    uint32_t part_ix = 0u;
    uint64_t w = 0ULL;
    uint32_t run = 0u;
    uint32_t i = 0u;

#define ARM_ST_LIM1(p2v) \
    ((self_mode == 0) ? UINT32_MAX : arm_self_lim1((p2v), self_mode, opp_sum, seed_len, q_sp, &part_ix))

#if defined(__ARM_FEATURE_SVE2)
    if (svcntb() == 64u && q_len >= 64u) {
        const svbool_t pg = svptrue_b8();
        const svuint8x2_t v_u2b = svcreate2_u8(
            svld1_u8(pg, ctx->u2b_128 + 0),
            svld1_u8(pg, ctx->u2b_128 + 64)
        );
#if defined(__ARM_FEATURE_SVE2_BITPERM)
        const svuint64_t v_mry = svdup_n_u64(ctx->mask_ry);
        const svuint64_t v_mag = svdup_n_u64(ctx->mask_ag);
        const uint32_t   ag_b  = ctx->ag_bits;
#endif
        uint8_t bbuf[64] __attribute__((aligned(64)));

        for (; i + 64u <= q_len; i += 64u) {
            svuint8_t v_in  = svld1_u8(pg, q_v + i);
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
#if defined(__ARM_FEATURE_SVE2_BITPERM)
                for (; k + 8u <= 64u; k += 8u) {
                    uint64_t w8[8] __attribute__((aligned(64)));
                    uint32_t k8[8] __attribute__((aligned(32)));
                    for (uint32_t u = 0u; u < 8u; u++) {
                        w = (w << 2) | (uint64_t)bbuf[k + u];
                        w8[u] = w;
                    }
                    arm_extract_keys_8_sve2(w8, v_mry, v_mag, ag_b, k8);
                    for (uint32_t u = 0u; u < 8u; u++) {
                        __builtin_prefetch(&ctx->csr_bm[k8[u] >> 6], 0, 1);
                    }
                    uint32_t base_p2 = i + k + 1u;
                    for (uint32_t u = 0u; u < 8u; u++) {
                        uint32_t p2 = base_p2 + u;
                        arm_probe_key_st(ctx, k8[u], p2, ARM_ST_LIM1(p2), self_mode,
                                         t_v, t_cls, t_len, q_v, q_cls, q_len, hp, ep, has_sent);
                    }
                }
#endif
                for (; k < 64u; k++) {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    uint32_t p2  = i + k + 1u;
                    uint32_t key = arm_extract_key_scalar(ctx, w);
                    arm_probe_key_st(ctx, key, p2, ARM_ST_LIM1(p2), self_mode,
                                     t_v, t_cls, t_len, q_v, q_cls, q_len, hp, ep, has_sent);
                }
                run += 64u;
            } else {
                for (uint32_t k = 0u; k < 64u; k++) {
                    uint8_t b = bbuf[k];
                    if (b >= 4u || q_v[i + k] >= 128u) {
                        run = 0u; w = 0ULL;
                    } else {
                        w = (w << 2) | (uint64_t)b;
                        run++;
                        if (run >= seed_len) {
                            uint32_t p2  = i + k + 1u;
                            uint32_t key = arm_extract_key_scalar(ctx, w);
                            arm_probe_key_st(ctx, key, p2, ARM_ST_LIM1(p2), self_mode,
                                             t_v, t_cls, t_len, q_v, q_cls, q_len, hp, ep, has_sent);
                        }
                    }
                }
            }
        }
    }
#endif

    for (; i < q_len; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0u; w = 0ULL; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run < seed_len) continue;
        uint32_t pos2  = i + 1u;
        uint32_t key24 = arm_extract_key_scalar(ctx, w);
        arm_probe_key_st(ctx, key24, pos2, ARM_ST_LIM1(pos2), self_mode,
                         t_v, t_cls, t_len, q_v, q_cls, q_len, hp, ep, has_sent);
    }
#undef ARM_ST_LIM1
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

    // Upgrade NUL separator class if query is partitioned and target was not
    if (query->partition.p != NULL && ctx->mcls_q[0] >= 7u && ctx->xdrop16_safe) {
        arm_build_xdrop_lut(ctx, p->maskedScoring, p->xDrop, 1);
        arm_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, &ctx->t_cls_msz, t_len + 128u);
        memset(ctx->t_cls + t_len, 0, 128u);
        ctx->t_cls_ok = arm_encode_mcls(ctx->t_cls, target->v, t_len,
                                        ctx->mcls_t, (uint8_t)(7u << 3), &ctx->t_has_sent);
    }

    hitprocinfo *hp = (hitprocinfo *)hitProcInfo;
    int q_cls_ok = 0;
    ctx->q_has_sent = 0;
    if (ctx->t_cls_ok) {
        arm_ensure_u8(&ctx->q_cls, &ctx->q_cls_cap, &ctx->q_cls_msz, q_len + 128u);
        memset(ctx->q_cls + q_len, 0, 128u);
        q_cls_ok = arm_encode_mcls(ctx->q_cls, query->v, q_len, ctx->mcls_q, 7u, &ctx->q_has_sent);
    }
    const u8 *t_cls = (ctx->t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL;

    int nth = fast_lastz_cli_get_threads();
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    if (nth < 1) nth = 1;

    // Small query or single-threaded: direct streaming SVE2 path (zero tile overhead)
    if (nth == 1 || q_len < 16384u) {
        arm_search_strand_st(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len,
                             hp, self_mode, opp_sum, &query->partition);
        if (g_cli_prof_on) g_prof_seed_s += cli_now_sec() - _ts0;
        return;
    }

    // Parallel 256-bucket hDiag-partitioned tiled search
    arm_reset_diag_hash(ctx);
    const uint32_t ep       = ctx->cur_epoch;
    const int has_sent      = (ctx->t_has_sent | ctx->q_has_sent);
    const score xDrop       = hp->xDrop;
    const score hsp_s       = hp->hspThreshold.s;
    const scorerow *sub     = hp->scoring->sub;
    const uint32_t seed_len = ctx->seed_len;

    // Auto-bound super-tile size so hit buffers stay <= ~48 MB (fits cleanly in 4 GB HBM)
    double expected_hits_per_bp =
        (double)ctx->n_t_seeds * (double)(ctx->with_trans ? (1u + ctx->ag_bits) : 1u) /
        (double)(1ULL << ctx->tot_bits);
    if (expected_hits_per_bp < 0.25) expected_hits_per_bp = 0.25;
    uint32_t q_super = (uint32_t)(4000000.0 / expected_hits_per_bp);
    if (q_super < 32768u)  q_super = 32768u;
    if (q_super > 524288u) q_super = 524288u;
    if (q_super > q_len)   q_super = q_len;

    uint32_t n_sub = (uint32_t)nth * 2u;
    if (n_sub < 16u)  n_sub = 16u;
    if (n_sub > 128u) n_sub = 128u;

    ArmSubTileHits *subs = (ArmSubTileHits *)calloc(n_sub, sizeof(ArmSubTileHits));
    ArmHspVec bkt_hsps[ARM_N_DIAG_BKTS];
    memset(bkt_hsps, 0, sizeof(bkt_hsps));
    if (!subs) { perror("calloc ArmSubTileHits"); exit(1); }

    ArmHspVec merged = { NULL, 0u, 0u };

    for (uint32_t q_beg = 0u; q_beg < q_len; q_beg += q_super) {
        uint32_t q_end  = (q_beg + q_super < q_len) ? (q_beg + q_super) : q_len;
        uint32_t q_span = q_end - q_beg;
        uint32_t use_sub = n_sub;
        if (q_span < use_sub * 1024u) {
            use_sub = (q_span + 1023u) / 1024u;
            if (use_sub < 1u) use_sub = 1u;
        }

        // Stage A: Parallel SVE2 seed extraction + CSR probing + 256-bucket scatter
        double _tp1 = g_cli_prof_on ? cli_now_sec() : 0.0;
#if defined(FAST_LASTZ_USE_OPENMP)
        #pragma omp parallel for schedule(runtime) num_threads(nth)
#endif
        for (uint32_t s = 0u; s < use_sub; s++) {
            uint32_t sb = q_beg + (uint32_t)(((uint64_t)s * q_span) / use_sub);
            uint32_t se = q_beg + (uint32_t)(((uint64_t)(s + 1u) * q_span) / use_sub);
            arm_generate_subtile_hits(ctx, query->v, q_beg, sb, se,
                                      self_mode, opp_sum, &query->partition, &subs[s]);
        }
        double _tp2 = g_cli_prof_on ? cli_now_sec() : 0.0;
        if (g_cli_prof_on) g_prof_mtp1_s += _tp2 - _tp1;

        // Stage B: Parallel 256-bucket L1-resident diag_tab + 512-bit SVE2 X-drop
#if defined(FAST_LASTZ_USE_OPENMP)
        #pragma omp parallel for schedule(runtime) num_threads(nth)
#endif
        for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
            uint64_t *my_diag = ctx->diag_tab + (b << 8);
            ArmHspVec *hv     = &bkt_hsps[b];
            hv->len = 0u;

            for (uint32_t s = 0u; s < use_sub; s++) {
                uint32_t cnt = subs[s].bkt_cnt[b];
                if (cnt == 0u) continue;
                const ArmHit *harr = subs[s].buf + subs[s].bkt_off[b];
                for (uint32_t h = 0u; h < cnt; h++) {
                    if (h + 4u < cnt) {
                        uint32_t np1 = harr[h + 4u].pos1;
                        __builtin_prefetch(t_cls ? (t_cls + np1) : (target->v + np1), 0, 1);
                    }
                    uint32_t pos1 = harr[h].pos1;
                    uint32_t p2r  = harr[h].p2r;
                    uint32_t pos2 = q_beg + (p2r >> 4);
                    uint32_t stop_l = 0u, stop_r = 0u;
                    if (arm_xdrop_hit_eval(my_diag, ep, seed_len,
                                           xDrop, hsp_s, ctx->max_sub, ctx->xdrop8_safe, has_sent,
                                           ctx->msub64, ctx->msub8, sub,
                                           target->v, t_cls, t_len, query->v, ctx->q_cls, q_len,
                                           pos1, pos2, &stop_l, &stop_r)) {
                        uint32_t hp1, hp2, hlen;
                        score sim;
                        if (arm_eval_hsp_candidate(target->v, query->v, pos1, pos2,
                                                   (int32_t)pos1 - (int32_t)pos2,
                                                   stop_l, stop_r, hp, &hp1, &hp2, &hlen, &sim)) {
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

        // Stage C: Deterministic merge & exact stock-LASTZ order callback
        merged.len = 0u;
        for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) {
            uint32_t n = bkt_hsps[b].len;
            if (n == 0u) continue;
            if (merged.len + n > merged.cap) {
                uint32_t nc = merged.cap ? merged.cap : 256u;
                while (nc < merged.len + n) nc <<= 1;
                merged.data = (ArmHspOut *)realloc(merged.data, (size_t)nc * sizeof(ArmHspOut));
                if (!merged.data) { perror("realloc merged ArmHspOut"); exit(1); }
                merged.cap = nc;
            }
            memcpy(merged.data + merged.len, bkt_hsps[b].data, (size_t)n * sizeof(ArmHspOut));
            merged.len += n;
        }
        if (merged.len > 1u) {
            qsort(merged.data, merged.len, sizeof(ArmHspOut), arm_cmp_hsp_order);
        }
        if (merged.len > 0u) {
            if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                (*(hp->anchors))->haveScores = true;
            }
            for (uint32_t i = 0u; i < merged.len; i++) {
                (*hp->reporter)(hp->reporterInfo,
                                merged.data[i].hsp_pos1,
                                merged.data[i].hsp_pos2,
                                merged.data[i].hsp_len,
                                merged.data[i].sim);
            }
        }
    }

    free(merged.data);
    for (uint32_t b = 0u; b < ARM_N_DIAG_BKTS; b++) free(bkt_hsps[b].data);
    for (uint32_t s = 0u; s < n_sub; s++) free(subs[s].buf);
    free(subs);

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
        fprintf(stderr, "[M::hbm_hugetlb] node=%d allocated_mb=%.1f\n",
                g_arm_hbm_node, (double)g_arm_hbm_alloc_b / (1024.0 * 1024.0));
    }
    cli_prof_report_dtor();
#if defined(FAST_LASTZ_USE_OPENMP)
    #pragma omp parallel
    {
        if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
        gapped_extend_tls_cleanup();
    }
#else
    if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
    gapped_extend_tls_cleanup();
#endif
    ArmCliEngine *ctx = &g_arm;
    arm_hot_free(ctx->csr_bm,   &ctx->csr_bm_msz);   ctx->csr_bm   = NULL; ctx->csr_bm_cap   = 0u;
    arm_hot_free(ctx->csr_rank, &ctx->csr_rank_msz); ctx->csr_rank = NULL; ctx->csr_rank_cap = 0u;
    arm_hot_free(ctx->csr_off,  &ctx->csr_off_msz);  ctx->csr_off  = NULL; ctx->csr_off_cap  = 0u;
    arm_hot_free(ctx->pos_arr,  &ctx->pos_msz);      ctx->pos_arr  = NULL; ctx->pos_cap      = 0u;
    arm_hot_free(ctx->t_cls,    &ctx->t_cls_msz);    ctx->t_cls    = NULL; ctx->t_cls_cap    = 0u;
    arm_hot_free(ctx->q_cls,    &ctx->q_cls_msz);    ctx->q_cls    = NULL; ctx->q_cls_cap    = 0u;
    arm_hot_free(ctx->diag_tab, &ctx->diag_msz);     ctx->diag_tab = NULL;
    ctx->active    = 0;
    ctx->n_t_seeds = 0u;
}

#endif // ARM_SVE2_ENGINE_H
