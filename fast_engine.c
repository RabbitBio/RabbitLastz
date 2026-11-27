#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <immintrin.h>

#include "fast_engine.h"

#include "utilities.h"
#include "dna_utilities.h"
#include "sequences.h"
#include "seeds.h"
#include "segment.h"
#include "edit_script.h"
#include "gapped_extend.h"
#include "genpaf.h"
#include "cigar.h"

#define SEED_LEN         19u
#define MASK_RY_12OF19   0x1510504455ULL  // 12 bits: 0..4095 (transition-invariant)
#define MASK_AG_12OF19   0x2A20A088AAULL  // 12 bits: 0..4095
#define RY_BUCKETS       4096u
#define DIAG_HASH_SIZE   65536u
#define DIAG_HASH_MASK   (DIAG_HASH_SIZE - 1u)

static scoreset *g_scoring       = NULL;
static scoreset *g_maskedScoring = NULL;
static score     g_xDrop         = 910;
static score     g_yDrop         = 9400;
static sthresh   g_hspThresh     = { 'S', 3000, 0, 0 };
static sthresh   g_gapThresh     = { 'S', 3000, 0, 0 };
static int       g_inited        = 0;

static uint8_t  g_mcls_q[256]    __attribute__((aligned(64)));
static uint8_t  g_mcls_t[256]    __attribute__((aligned(64)));
static uint8_t  g_u2b_128[128]   __attribute__((aligned(64)));
static int16_t  g_msub64[64]     __attribute__((aligned(64)));
static int      g_xdrop16_safe   = 0;
static int32_t  g_max_sub        = 100;

static uint64_t g_mask1bit[64]   __attribute__((aligned(64)));

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int32_t hsum_epi16_512(__m512i v) {
    __m512i s32 = _mm512_madd_epi16(v, _mm512_set1_epi16(1));
    return _mm512_reduce_add_epi32(s32);
}

void fast_outbuf_init(FastOutBuf *b, size_t init_cap) {
    b->cap  = init_cap < 4096 ? 4096 : init_cap;
    b->len  = 0;
    b->data = (char *)malloc(b->cap);
    if (!b->data) { perror("malloc FastOutBuf"); exit(1); }
}

void fast_outbuf_free(FastOutBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static inline void fast_outbuf_ensure(FastOutBuf *b, size_t add) {
    if (__builtin_expect(b->len + add > b->cap, 0)) {
        size_t ncap = b->cap * 2;
        while (ncap < b->len + add) ncap *= 2;
        b->data = (char *)realloc(b->data, ncap);
        if (!b->data) { perror("realloc FastOutBuf"); exit(1); }
        b->cap = ncap;
    }
}

static inline void fast_outbuf_append(FastOutBuf *b, const char *s, size_t n) {
    fast_outbuf_ensure(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
}

void fast_lastz_global_init(void) {
    if (g_inited) return;

    g_scoring = new_dna_score_set(HOXD70, HOXD70_X, HOXD70_fill, HOXD70_open, HOXD70_extend);
    g_maskedScoring = masked_score_set(g_scoring);
    ambiguate_iupac(g_scoring,       0, 0);
    ambiguate_iupac(g_maskedScoring, 0, 0);
    ambiguate_n    (g_scoring,       0, 0);
    ambiguate_n    (g_maskedScoring, 0, 0);

    u8 rCh = g_scoring->rowChars[0];
    u8 cCh = g_scoring->colChars[0];
    g_xDrop = 10 * g_scoring->sub[rCh][cCh]; // 910
    g_yDrop = g_scoring->gapOpen + 300 * g_scoring->gapExtend; // 9400

    for (int lo = 0; lo < 64; lo++) {
        uint64_t m = 1ULL << lo;
        for (int b = 0; b < 6; b++) m |= 1ULL << (lo ^ (1 << b));
        g_mask1bit[lo] = m;
    }

    for (int i = 0; i < 128; i++) {
        int8_t b = upper_nuc_to_bits[i];
        g_u2b_128[i] = (b < 0) ? 0xFFu : (uint8_t)b;
    }

    memset(g_mcls_q, 0x80, sizeof(g_mcls_q));
    g_mcls_q['A'] = 0;
    g_mcls_q['C'] = 1;
    g_mcls_q['G'] = 2;
    g_mcls_q['T'] = 3;
    const char *iupac_chars = "NnBDHKMRSVWYbdhkmrsvwy";
    for (const char *c = iupac_chars; *c; c++) g_mcls_q[(uint8_t)*c] = 4;
    g_mcls_q['a'] = g_mcls_q['c'] = g_mcls_q['g'] = g_mcls_q['t'] = 5;
    g_mcls_q['X'] = g_mcls_q['x'] = 6;

    static const uint8_t cls_reps[7] = { 'A', 'C', 'G', 'T', 'N', 'a', 'X' };
    memset(g_msub64, 0, sizeof(g_msub64));
    score max_s = 0, min_s = 0;
    for (int a = 0; a < 7; a++) {
        for (int b = 0; b < 7; b++) {
            score sv = g_maskedScoring->sub[cls_reps[a]][cls_reps[b]];
            if (sv > max_s) max_s = sv;
            if (sv < min_s) min_s = sv;
            g_msub64[(a << 3) | b] = (int16_t)sv;
        }
    }
    int ok = 1;
    for (int i = 0; i < 256 && ok; i++) {
        if (g_mcls_q[i] >= 7) continue;
        for (int j = 0; j < 256; j++) {
            if (g_mcls_q[j] >= 7) continue;
            if (g_msub64[(g_mcls_q[i] << 3) | g_mcls_q[j]] != g_maskedScoring->sub[i][j]) {
                ok = 0; break;
            }
        }
    }
    g_max_sub = (int32_t)max_s;
    for (int i = 0; i < 256; i++) g_mcls_t[i] = (g_mcls_q[i] < 7u) ? (uint8_t)(g_mcls_q[i] << 3) : 0x80u;
    g_xdrop16_safe = (ok && min_s >= -1000 && max_s <= 200 && g_xDrop <= 1500);

    g_inited = 1;
}

typedef struct {
    uint16_t xor_val;
    uint32_t pos1;
} RawHit;

typedef struct {
    uint32_t key;   // (pos2 << 4) | rank
    uint32_t pos1;
} PackedHit;

struct FastLastzCtx {
    u8 *t_buf;   u8 *t_cls;   uint32_t t_cap;
    u8 *t_rev;                uint32_t t_rev_cap;
    u8 *q_fwd;   u8 *q_cls;   uint32_t q_cap;
    u8 *q_rc;                 uint32_t q_rc_cap;
    u8 *q_rev;                uint32_t q_rev_cap;

    // Two-level 64x64 L1-resident scatter buffers ((pos << 24) | (ry << 12) | ag)
    uint64_t *tmp_pack;
    uint32_t  seed_cap;

    uint32_t *ry_off;
    uint32_t *ry_cur;
    uint16_t *ag_arr;
    uint32_t *pos_arr;
    uint32_t *ag_next32;
    uint16_t *ag_next16;
    uint32_t  arr_cap;

    uint32_t *q_ry_off;
    uint32_t *q_ry_cur;
    uint64_t *q_tmp_pack;
    uint16_t *q_ag_arr;
    uint32_t *q_pos_arr;
    uint32_t  q_seed_cap;

    // Compact 8 KiB L1 sparse head array for tn < 65535 (+ 16 KiB fallback for huge repeat buckets)
    uint16_t *ag_head16;
    uint32_t *ag_head32;

    RawHit   *hit_buf;
    uint32_t  hit_cap;

    PackedHit *hits_a;
    PackedHit *hits_b;
    uint32_t   hits_cap;

    uint64_t *diag_tab;
    uint32_t  cur_epoch;

    segtable *anchors;
    tback    *tb;

    char     *paf_tmp;
    size_t    paf_tmp_size;
    FILE     *paf_fp;

    FastLastzStats stats;
};

static void *aligned_alloc64(size_t bytes) {
    size_t sz = bytes < 64 ? 64 : bytes;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) {
        perror("posix_memalign");
        exit(1);
    }
#ifdef MADV_HUGEPAGE
    if (sz >= (2ULL << 20)) madvise(p, sz, MADV_HUGEPAGE);
#endif
    return p;
}

static inline uint32_t next_pow2_u32(uint32_t x) {
    if (x <= 1) return 1;
    return 1u << (32 - __builtin_clz(x - 1));
}

static void ensure_u8_pair(u8 **p1, u8 **p2, uint32_t *cap, uint32_t need) {
    if (need > *cap) {
        uint32_t nc = *cap ? *cap * 2 : 65536u;
        while (nc < need) nc *= 2;
        free(*p1);
        *p1 = (u8 *)aligned_alloc64(nc);
        if (p2) {
            free(*p2);
            *p2 = (u8 *)aligned_alloc64(nc);
        }
        *cap = nc;
    }
}

static void ensure_hits_cap(FastLastzCtx *ctx, uint32_t need) {
    if (need > ctx->hits_cap) {
        uint32_t nc = ctx->hits_cap ? ctx->hits_cap * 2u : 262144u;
        while (nc < need) nc *= 2u;
        PackedHit *na = (PackedHit *)aligned_alloc64((size_t)nc * sizeof(PackedHit));
        PackedHit *nb = (PackedHit *)aligned_alloc64((size_t)nc * sizeof(PackedHit));
        if (ctx->hits_a && ctx->hits_cap > 0) {
            memcpy(na, ctx->hits_a, (size_t)ctx->hits_cap * sizeof(PackedHit));
        }
        free(ctx->hits_a);
        free(ctx->hits_b);
        ctx->hits_a = na;
        ctx->hits_b = nb;
        ctx->hits_cap = nc;
    }
}

FastLastzCtx *fast_lastz_ctx_create(void) {
    if (!g_inited) fast_lastz_global_init();
    FastLastzCtx *ctx = (FastLastzCtx *)calloc(1, sizeof(FastLastzCtx));
    if (!ctx) { perror("calloc FastLastzCtx"); exit(1); }

    ctx->ry_off   = (uint32_t *)aligned_alloc64((RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->ry_cur   = (uint32_t *)aligned_alloc64((RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->q_ry_off = (uint32_t *)aligned_alloc64((RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->q_ry_cur = (uint32_t *)aligned_alloc64((RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->ag_head16 = (uint16_t *)aligned_alloc64(RY_BUCKETS * sizeof(uint16_t));
    ctx->ag_head32 = (uint32_t *)aligned_alloc64(RY_BUCKETS * sizeof(uint32_t));
    memset(ctx->ag_head16, 0xFF, RY_BUCKETS * sizeof(uint16_t));
    memset(ctx->ag_head32, 0xFF, RY_BUCKETS * sizeof(uint32_t));

    ctx->diag_tab = (uint64_t *)aligned_alloc64(DIAG_HASH_SIZE * sizeof(uint64_t));
    memset(ctx->diag_tab, 0, DIAG_HASH_SIZE * sizeof(uint64_t));
    ctx->cur_epoch = 0;

    ensure_u8_pair(&ctx->t_buf, &ctx->t_cls, &ctx->t_cap, 1024 * 1024 + 256);
    ensure_u8_pair(&ctx->t_rev, NULL, &ctx->t_rev_cap, 1024 * 1024 + 256);
    ensure_u8_pair(&ctx->q_fwd, &ctx->q_cls, &ctx->q_cap, 1024 * 1024 + 256);
    ensure_u8_pair(&ctx->q_rc,  NULL, &ctx->q_rc_cap, 1024 * 1024 + 256);
    ensure_u8_pair(&ctx->q_rev, NULL, &ctx->q_rev_cap, 1024 * 1024 + 256);

    ctx->seed_cap  = 1024 * 1024;
    ctx->tmp_pack  = (uint64_t *)aligned_alloc64((size_t)ctx->seed_cap * sizeof(uint64_t));

    ctx->arr_cap   = 1024 * 1024 + 128;
    ctx->ag_arr    = (uint16_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint16_t));
    ctx->pos_arr   = (uint32_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint32_t));
    ctx->ag_next16 = (uint16_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint16_t));
    ctx->ag_next32 = (uint32_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint32_t));

    ctx->q_seed_cap  = 1024 * 1024;
    ctx->q_tmp_pack  = (uint64_t *)aligned_alloc64((size_t)ctx->q_seed_cap * sizeof(uint64_t));
    ctx->q_ag_arr    = (uint16_t *)aligned_alloc64((size_t)(ctx->q_seed_cap + 64u) * sizeof(uint16_t));
    ctx->q_pos_arr   = (uint32_t *)aligned_alloc64((size_t)(ctx->q_seed_cap + 64u) * sizeof(uint32_t));

    ctx->hit_cap  = 4096;
    ctx->hit_buf  = (RawHit *)aligned_alloc64((size_t)ctx->hit_cap * sizeof(RawHit));

    ctx->hits_cap = 524288;
    ctx->hits_a   = (PackedHit *)aligned_alloc64((size_t)ctx->hits_cap * sizeof(PackedHit));
    ctx->hits_b   = (PackedHit *)aligned_alloc64((size_t)ctx->hits_cap * sizeof(PackedHit));

    ctx->anchors  = new_segment_table(1000, 0);
    ctx->tb       = new_traceback(80u * 1024u * 1024u);

    ctx->paf_tmp = NULL;
    ctx->paf_tmp_size = 0;
    ctx->paf_fp = open_memstream(&ctx->paf_tmp, &ctx->paf_tmp_size);
    if (!ctx->paf_fp) { perror("open_memstream"); exit(1); }

    return ctx;
}

void fast_lastz_ctx_destroy(FastLastzCtx *ctx) {
    if (!ctx) return;
    if (ctx->paf_fp) fclose(ctx->paf_fp);
    free(ctx->paf_tmp);
    free_segment_table(ctx->anchors);
    free_traceback(ctx->tb);
    free(ctx->t_buf); free(ctx->t_cls); free(ctx->t_rev);
    free(ctx->q_fwd); free(ctx->q_cls); free(ctx->q_rc); free(ctx->q_rev);
    free(ctx->tmp_pack);
    free(ctx->ry_off); free(ctx->ry_cur);
    free(ctx->ag_arr); free(ctx->pos_arr); free(ctx->ag_next16); free(ctx->ag_next32);
    free(ctx->q_ry_off); free(ctx->q_ry_cur);
    free(ctx->q_tmp_pack);
    free(ctx->q_ag_arr); free(ctx->q_pos_arr);
    free(ctx->ag_head16); free(ctx->ag_head32);
    free(ctx->hit_buf);
    free(ctx->hits_a); free(ctx->hits_b);
    free(ctx->diag_tab);
    free(ctx);
}

void fast_lastz_ctx_reset_stats(FastLastzCtx *ctx) {
    memset(&ctx->stats, 0, sizeof(ctx->stats));
}

FastLastzStats fast_lastz_ctx_get_stats(const FastLastzCtx *ctx) {
    return ctx->stats;
}

// AVX-512VBMI 64-byte-at-a-time encode_mcls!
static inline int encode_mcls(u8 *dst, const u8 *src, uint32_t len, const uint8_t *lut) {
    const __m512i v_lut0 = _mm512_load_si512((const void *)(lut +  0));
    const __m512i v_lut1 = _mm512_load_si512((const void *)(lut + 64));
    __m512i v_or = _mm512_setzero_si512();
    uint32_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(src + i));
        __m512i v_out = _mm512_permutex2var_epi8(v_lut0, v_in, v_lut1);
        v_or = _mm512_or_si512(v_or, _mm512_or_si512(v_out, v_in));
        _mm512_storeu_si512((void *)(dst + i), v_out);
    }
    uint64_t bad = (uint64_t)_mm512_movepi8_mask(v_or);
    uint8_t or_s = 0;
    for (; i < len; i++) {
        uint8_t c = lut[src[i]];
        dst[i] = c;
        or_s |= c;
    }
    return (bad == 0ULL) && ((or_s & 0x80u) == 0u);
}

// AVX-512VBMI 64-byte fast-skip + branchless seed extractor -> packed u64 ((pos<<24)|(ry<<12)|ag)!
static uint32_t extract_seeds_packed(
    const u8 *seq, uint32_t len,
    uint64_t *pack_out, uint32_t *ry_cnt
) {
    memset(ry_cnt, 0, RY_BUCKETS * sizeof(uint32_t));
    const __m512i v_u2b0 = _mm512_load_si512((const void *)(g_u2b_128 +  0));
    const __m512i v_u2b1 = _mm512_load_si512((const void *)(g_u2b_128 + 64));
    uint8_t bbuf[64] __attribute__((aligned(64)));

    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t n = 0;
    uint32_t i = 0;

    for (; i + 64u <= len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(seq + i));
        __m512i v_b2  = _mm512_permutex2var_epi8(v_u2b0, v_in, v_u2b1);
        __mmask64 bad = _mm512_movepi8_mask(_mm512_or_si512(v_b2, v_in));
        if (bad == 0xFFFFFFFFFFFFFFFFULL) {
            run = 0; w = 0;
            continue;
        }
        _mm512_store_si512((void *)bbuf, v_b2);
        if (bad == 0ULL) {
            uint32_t k = 0;
            if (run < SEED_LEN - 1u) {
                uint32_t need = (SEED_LEN - 1u) - run;
                for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
            }
            for (; k < 64u; k++) {
                w = (w << 2) | (uint64_t)bbuf[k];
                uint32_t ry = (uint32_t)_pext_u64(w, MASK_RY_12OF19);
                uint32_t ag = (uint32_t)_pext_u64(w, MASK_AG_12OF19);
                pack_out[n++] = ((uint64_t)(i + k + 1u) << 24) | (uint64_t)((ry << 12) | ag);
                ry_cnt[ry]++;
            }
            run += 64u;
        } else {
            uint64_t bm = (uint64_t)bad;
            for (uint32_t k = 0; k < 64u; k++) {
                if ((bm >> k) & 1ULL) {
                    run = 0; w = 0;
                } else {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    run++;
                    if (run >= SEED_LEN) {
                        uint32_t ry = (uint32_t)_pext_u64(w, MASK_RY_12OF19);
                        uint32_t ag = (uint32_t)_pext_u64(w, MASK_AG_12OF19);
                        pack_out[n++] = ((uint64_t)(i + k + 1u) << 24) | (uint64_t)((ry << 12) | ag);
                        ry_cnt[ry]++;
                    }
                }
            }
        }
    }
    const s8 *u2b = upper_nuc_to_bits;
    for (; i < len; i++) {
        int8_t b = u2b[seq[i]];
        if (b < 0) { run = 0; w = 0; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= SEED_LEN) {
            uint32_t ry = (uint32_t)_pext_u64(w, MASK_RY_12OF19);
            uint32_t ag = (uint32_t)_pext_u64(w, MASK_AG_12OF19);
            pack_out[n++] = ((uint64_t)(i + 1u) << 24) | (uint64_t)((ry << 12) | ag);
            ry_cnt[ry]++;
        }
    }
    return n;
}

static void scatter_ry12_1pass(
    const uint64_t *src, uint32_t n,
    uint32_t *ry_off, uint32_t *ry_cur,
    uint16_t *ag_arr, uint32_t *pos_arr,
    int reverse_order
) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < RY_BUCKETS; b++) {
        uint32_t c = ry_cur[b];
        ry_off[b] = sum;
        ry_cur[b] = sum;
        sum += c;
    }
    ry_off[RY_BUCKETS] = sum;
    if (reverse_order) {
        for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
            uint64_t pk  = src[i];
            uint32_t dst = ry_cur[(pk >> 12) & 4095u]++;
            ag_arr[dst]  = (uint16_t)(pk & 4095u);
            pos_arr[dst] = (uint32_t)(pk >> 24);
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            uint64_t pk  = src[i];
            uint32_t dst = ry_cur[(pk >> 12) & 4095u]++;
            ag_arr[dst]  = (uint16_t)(pk & 4095u);
            pos_arr[dst] = (uint32_t)(pk >> 24);
        }
    }
}

static uint32_t build_ry12_index(FastLastzCtx *ctx, const u8 *t_v, uint32_t t_len) {
    if (t_len < SEED_LEN) return 0;

    if (t_len > ctx->seed_cap) {
        uint32_t nc = next_pow2_u32(t_len);
        free(ctx->tmp_pack);
        ctx->tmp_pack  = (uint64_t *)aligned_alloc64((size_t)nc * sizeof(uint64_t));
        ctx->seed_cap  = nc;
    }

    uint32_t n_seeds = extract_seeds_packed(t_v, t_len, ctx->tmp_pack, ctx->ry_cur);
    if (n_seeds == 0) return 0;

    if (n_seeds + 256u > ctx->arr_cap) {
        uint32_t nc = next_pow2_u32(n_seeds + 256u);
        free(ctx->ag_arr); free(ctx->pos_arr); free(ctx->ag_next16); free(ctx->ag_next32);
        ctx->ag_arr    = (uint16_t *)aligned_alloc64((size_t)nc * sizeof(uint16_t));
        ctx->pos_arr   = (uint32_t *)aligned_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->ag_next16 = (uint16_t *)aligned_alloc64((size_t)nc * sizeof(uint16_t));
        ctx->ag_next32 = (uint32_t *)aligned_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->arr_cap   = nc;
    }

    scatter_ry12_1pass(ctx->tmp_pack, n_seeds,
                       ctx->ry_off, ctx->ry_cur, ctx->ag_arr, ctx->pos_arr, 1);

    for (uint32_t i = 0; i < 64u; i++) ctx->ag_arr[n_seeds + i] = 0xFFFFu;
    return n_seeds;
}

static inline void reset_diag_hash(FastLastzCtx *ctx) {
    ctx->cur_epoch++;
    if (__builtin_expect(ctx->cur_epoch == 0, 0)) {
        memset(ctx->diag_tab, 0, DIAG_HASH_SIZE * sizeof(uint64_t));
        ctx->cur_epoch = 1;
    }
}

static __attribute__((noinline)) void finalize_hsp_candidate(
    FastLastzCtx *ctx,
    const u8 *t_v, const u8 *q_v,
    uint32_t pos1, uint32_t pos2, int32_t diag,
    uint32_t stop_l_pos, uint32_t stop_r_pos
) {
    const score xDrop = g_xDrop;
    const scorerow *sub = g_maskedScoring->sub;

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
    if (similarity < g_hspThresh.s) return;

    uint32_t hsp_pos1 = pos1 + rightLen;
    uint32_t hsp_pos2 = (uint32_t)((int32_t)hsp_pos1 - diag);
    uint32_t hsp_len  = leftLen + rightLen;

    if (similarity <= 3 * g_hspThresh.s) {
        double q = entropy((u8 *)(t_v + hsp_pos1 - hsp_len),
                           (u8 *)(q_v + hsp_pos2 - hsp_len),
                           (int)hsp_len);
        similarity = (score)(similarity * q);
        if (similarity < g_hspThresh.s) return;
    }

    ctx->anchors = add_segment(ctx->anchors,
                               hsp_pos1 - hsp_len,
                               hsp_pos2 - hsp_len,
                               hsp_len,
                               similarity,
                               0, 0);
}

// Fast dual 32x int16 horizontal sum without slow PHADDD (pure 1-cycle unpack+add+shuffle)
static inline void hsum_pair_epi16_512(__m512i va, __m512i vb, int32_t *out_a, int32_t *out_b) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i sa = _mm512_madd_epi16(va, ones);
    __m512i sb = _mm512_madd_epi16(vb, ones);
    __m256i a2 = _mm256_add_epi32(_mm512_castsi512_si256(sa), _mm512_extracti64x4_epi64(sa, 1));
    __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(sb), _mm512_extracti64x4_epi64(sb, 1));
    __m128i a1 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i b1 = _mm_add_epi32(_mm256_castsi256_si128(b2), _mm256_extracti128_si256(b2, 1));
    __m128i s1 = _mm_add_epi32(_mm_unpacklo_epi64(a1, b1), _mm_unpackhi_epi64(a1, b1));
    __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1));
    *out_a = _mm_cvtsi128_si32(s2);
    *out_b = _mm_extract_epi32(s2, 2);
}

// Ultra-fast M4D AVX-512BW X-drop:
// - Pre-shifted t_cls (cls << 3) => 1-op vpor + 1 vpmovzxbw + vpermi2w per 32 bp!
// - Interleaved Right-32 prefix scan + Single-Shot Left-64 zero-scan filter (~89% 1-shot reject)!
static inline void process_seed_hit(
    FastLastzCtx *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2
) {
    int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
    uint32_t hDiag = ((uint32_t)diag) & DIAG_HASH_MASK;
    uint32_t ep    = ctx->cur_epoch;

    uint64_t entry = ctx->diag_tab[hDiag];
    uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
    if (oldDiagEnd > pos2 - SEED_LEN)
        return;

    const score xDrop = g_xDrop;
    int32_t block2 = (int32_t)oldDiagEnd;
    uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
    uint32_t max_left   = pos1 - stop_l_pos;

    int32_t rlim = (int32_t)q_len + diag;
    uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
    uint32_t max_right  = stop_r_pos - pos1;

    uint32_t rightScanned = 0;
    score rightScore = 0;

    if (__builtin_expect(t_cls != NULL, 1)) {
        static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
             0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
             0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
        static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
             0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
            15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};

        const __m512i v_sub_lo  = _mm512_load_si512((const void *)(g_msub64 +  0));
        const __m512i v_sub_hi  = _mm512_load_si512((const void *)(g_msub64 + 32));
        const __m512i v_idx_c02 = _mm512_load_si512((const void *)idx_c02_arr);
        const __m512i v_idx_c1  = _mm512_load_si512((const void *)idx_c1_arr);
        const __m512i v_zero    = _mm512_setzero_si512();
        const __m512i v_xdrop16 = _mm512_set1_epi16((int16_t)xDrop);

        if (__builtin_expect(max_right >= 32u && max_left >= 64u, 1)) {
            // Right [0..31] scores (1 vpor + 1 vpmovzxbw + 1 vpermi2w!)
            __m256i vr8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1)),
                                          _mm256_loadu_si256((const __m256i *)(q_cls + pos2)));
            __m512i v_p = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);

            // Left [0..63] scores (pre-shifted t_cls => zero shift/mask/extract!)
            __m256i vl1_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 64u)),
                                            _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 64u)));
            __m256i vl0_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 32u)),
                                            _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 32u)));

            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));

            __m512i v_l1 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl1_8), v_sub_hi);
            __m512i v_l0 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl0_8), v_sub_hi);

            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));

            __m512i v_pos64 = _mm512_add_epi16(_mm512_max_epi16(v_l0, v_zero), _mm512_max_epi16(v_l1, v_zero));
            __m512i v_drp64 = _mm512_add_epi16(_mm512_maskz_mov_epi16(0x00001FFFu, v_l0), v_l1);

            __m512i v_m = _mm512_max_epi16(v_p, v_zero);
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
            v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
            v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));

            int32_t m_ub_64, drop64;
            hsum_pair_epi16_512(v_pos64, v_drp64, &m_ub_64, &drop64);

            __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_sub_epi16(v_m, v_xdrop16));
            int16_t m31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_m, 3), 7);

            if (__builtin_expect(dropped != 0u, 1)) {
                int stop_k = __builtin_ctz((uint32_t)dropped);
                rightScanned = (uint32_t)stop_k + 1u;
                uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
                if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                    ctx->diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                }
                if (__builtin_expect(drop64 < -xDrop && m_ub_64 + (int32_t)m31 < g_hspThresh.s, 1)) {
                    return;
                }
                __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)stop_k), v_m);
                rightScore = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
            } else {
                int16_t p31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_p, 3), 7);
                rightScore = (score)m31;
                int32_t rel0 = (int32_t)p31 - (int32_t)m31;
                uint32_t sc = 32u;
                while (sc + 32u <= max_right) {
                    __m256i vr2 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 + sc)),
                                                  _mm256_loadu_si256((const __m256i *)(q_cls + pos2 + sc)));
                    __m512i vp2 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr2), v_sub_hi);
                    vp2 = _mm512_adds_epi16(vp2, _mm512_bslli_epi128(vp2, 2));
                    vp2 = _mm512_adds_epi16(vp2, _mm512_bslli_epi128(vp2, 4));
                    vp2 = _mm512_adds_epi16(vp2, _mm512_bslli_epi128(vp2, 8));
                    vp2 = _mm512_adds_epi16(vp2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vp2));
                    vp2 = _mm512_adds_epi16(vp2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vp2));
                    vp2 = _mm512_adds_epi16(vp2, _mm512_set1_epi16((int16_t)rel0));

                    __m512i vm2 = _mm512_max_epi16(vp2, v_zero);
                    vm2 = _mm512_max_epi16(vm2, _mm512_bslli_epi128(vm2, 2));
                    vm2 = _mm512_max_epi16(vm2, _mm512_bslli_epi128(vm2, 4));
                    vm2 = _mm512_max_epi16(vm2, _mm512_bslli_epi128(vm2, 8));
                    vm2 = _mm512_max_epi16(vm2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vm2));
                    vm2 = _mm512_max_epi16(vm2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vm2));

                    __mmask32 dr2 = _mm512_cmplt_epi16_mask(vp2, _mm512_sub_epi16(vm2, v_xdrop16));
                    if (dr2 != 0u) {
                        int sk = __builtin_ctz((uint32_t)dr2);
                        __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)sk), vm2);
                        rightScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
                        rightScanned = sc + (uint32_t)sk + 1u;
                        goto r_fast_done;
                    }
                    int16_t mb2  = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vm2, 3), 7);
                    int16_t p31b = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vp2, 3), 7);
                    rightScore += (score)mb2;
                    rel0 = (int32_t)p31b - (int32_t)mb2;
                    sc += 32u;
                }
                {
                    score runScore = rightScore + rel0;
                    while (sc < max_right && runScore >= rightScore - xDrop) {
                        runScore += g_msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
                        sc++;
                        if (runScore > rightScore) rightScore = runScore;
                    }
                    rightScanned = sc;
                }
                r_fast_done:;
                uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
                if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                    ctx->diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                }
            }

            score need_left = g_hspThresh.s - rightScore;
            if (__builtin_expect(need_left <= 0, 0)) {
                finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
                return;
            }
            if (drop64 < -xDrop && m_ub_64 < need_left) return;
            if (m_ub_64 >= need_left) {
                int32_t pos0, drop0;
                hsum_pair_epi16_512(_mm512_max_epi16(v_l0, v_zero),
                                    _mm512_maskz_mov_epi16(0x00001FFFu, v_l0), &pos0, &drop0);
                if (pos0 >= need_left) {
                    finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
                    return;
                }
                if (drop0 < -xDrop) return;
                finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
                return;
            }

            int32_t s_prev = hsum_epi16_512(_mm512_add_epi16(v_l0, v_l1));
            int32_t s_18   = s_prev - drop64;
            int32_t m_lb   = s_18 > 0 ? s_18 : 0;
            if (s_prev > m_lb) m_lb = s_prev;
            if (s_prev < m_lb - xDrop) return;
            int32_t m_ub   = m_ub_64;
            uint32_t sc    = 64u;
            while (sc + 32u <= max_left) {
                __m256i vl8  = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - sc - 32u)),
                                               _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - sc - 32u)));
                __m512i v_sc = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl8), v_sub_hi);
                int32_t pos_sum, tot_sum;
                hsum_pair_epi16_512(_mm512_max_epi16(v_sc, v_zero), v_sc, &pos_sum, &tot_sum);
                int32_t c_ub = s_prev + pos_sum;
                if (c_ub > m_ub) {
                    m_ub = c_ub;
                    if (__builtin_expect(m_ub >= need_left, 0)) {
                        finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
                        return;
                    }
                }
                s_prev += tot_sum;
                if (s_prev < m_lb - xDrop) return;
                if (s_prev > m_lb) m_lb = s_prev;
                sc += 32u;
            }
            if (sc < max_left) {
                score runS = s_prev;
                while (sc < max_left && runS >= m_lb - xDrop) {
                    runS += g_msub64[t_cls[pos1 - 1u - sc] | q_cls[pos2 - 1u - sc]];
                    sc++;
                    if (runS > m_ub) {
                        m_ub = runS;
                        if (m_ub >= need_left) {
                            finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
                            return;
                        }
                    }
                    if (runS > m_lb) m_lb = runS;
                }
            }
            return;
        }

        // Boundary fallback (<0.1% of hits)
        {
            int32_t rel0 = 0;
            uint32_t sc = 0;
            while (sc + 32u <= max_right) {
                __m256i vr8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 + sc)),
                                              _mm256_loadu_si256((const __m256i *)(q_cls + pos2 + sc)));
                __m512i v_p = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);
                v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
                v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
                v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));
                v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
                v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));
                v_p = _mm512_adds_epi16(v_p, _mm512_set1_epi16((int16_t)rel0));
                __m512i v_m = _mm512_max_epi16(v_p, v_zero);
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));
                __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_sub_epi16(v_m, v_xdrop16));
                if (dropped != 0u) {
                    int stop_k = __builtin_ctz((uint32_t)dropped);
                    __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)stop_k), v_m);
                    rightScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
                    rightScanned = sc + (uint32_t)stop_k + 1u;
                    goto bnd_r_done;
                }
                int16_t mb  = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_m, 3), 7);
                int16_t p31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_p, 3), 7);
                rightScore += (score)mb;
                rel0 = (int32_t)p31 - (int32_t)mb;
                sc += 32u;
            }
            {
                score runScore = rightScore + rel0;
                while (sc < max_right && runScore >= rightScore - xDrop) {
                    runScore += g_msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
                    sc++;
                    if (runScore > rightScore) rightScore = runScore;
                }
                rightScanned = sc;
            }
            bnd_r_done:;
        }
        uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
        if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
            ctx->diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
        }
        score need_left = g_hspThresh.s - rightScore;
        if (need_left <= 0) {
            finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
            return;
        }
        if ((int64_t)max_left * (int64_t)g_max_sub < (int64_t)need_left) return;
        score runS = 0, bestS = 0;
        for (uint32_t sc = 0; sc < max_left && runS >= bestS - xDrop; sc++) {
            runS += g_msub64[t_cls[pos1 - 1u - sc] | q_cls[pos2 - 1u - sc]];
            if (runS > bestS) {
                bestS = runS;
                if (bestS >= need_left) {
                    finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
                    return;
                }
            }
        }
        return;
    }

    // Scalar fallback for rare non-DNA bytes
    {
        score runScore = 0;
        const u8 *s1 = t_v + pos1;
        const u8 *s2 = q_v + pos2;
        const u8 *s1_end = t_v + stop_r_pos;
        while (s1 < s1_end && runScore >= rightScore - xDrop) {
            runScore += g_maskedScoring->sub[*s1++][*s2++];
            if (runScore > rightScore) rightScore = runScore;
        }
        rightScanned = (uint32_t)(s1 - (t_v + pos1));
        uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
        if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
            ctx->diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
        }
        score need_left = g_hspThresh.s - rightScore;
        if (need_left <= 0) {
            finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
            return;
        }
        score lrun = 0, lbest = 0;
        const u8 *l1 = t_v + pos1;
        const u8 *l2 = q_v + pos2;
        const u8 *l1_stop = t_v + stop_l_pos;
        while (l1 > l1_stop && lrun >= lbest - xDrop) {
            lrun += g_maskedScoring->sub[*--l1][*--l2];
            if (lrun > lbest) {
                lbest = lrun;
                if (lbest >= need_left) {
                    finalize_hsp_candidate(ctx, t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos);
                    return;
                }
            }
        }
    }
}

static PackedHit *radix_sort_hits(PackedHit *a, PackedHit *b, uint32_t n, uint32_t max_key) {
    if (n <= 32u) {
        for (uint32_t i = 1; i < n; i++) {
            PackedHit x = a[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && a[j].key > x.key) { a[j + 1] = a[j]; j--; }
            a[j + 1] = x;
        }
        return a;
    }
    uint32_t cnt0[256], cnt1[256], cnt2[256], cnt3[256];
    memset(cnt0, 0, sizeof(cnt0));
    memset(cnt1, 0, sizeof(cnt1));
    memset(cnt2, 0, sizeof(cnt2));
    int need_p3 = (max_key >= (1u << 24));
    if (need_p3) {
        memset(cnt3, 0, sizeof(cnt3));
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 255u]++; cnt1[(k >> 8) & 255u]++; cnt2[(k >> 16) & 255u]++; cnt3[k >> 24]++;
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 255u]++; cnt1[(k >> 8) & 255u]++; cnt2[(k >> 16) & 255u]++;
        }
    }
    PackedHit *src = a, *dst = b;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt0[i]; cnt0[i] = sum; sum += c; }
    for (uint32_t i = 0; i < n; i++) dst[cnt0[src[i].key & 255u]++] = src[i];
    { PackedHit *t = src; src = dst; dst = t; }
    if (cnt1[(src[0].key >> 8) & 255u] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt1[i]; cnt1[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt1[(src[i].key >> 8) & 255u]++] = src[i];
        { PackedHit *t = src; src = dst; dst = t; }
    }
    if (cnt2[(src[0].key >> 16) & 255u] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt2[i]; cnt2[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt2[(src[i].key >> 16) & 255u]++] = src[i];
        { PackedHit *t = src; src = dst; dst = t; }
    }
    if (need_p3 && cnt3[src[0].key >> 24] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt3[i]; cnt3[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt3[src[i].key >> 24]++] = src[i];
        { PackedHit *t = src; src = dst; dst = t; }
    }
    return src;
}

static void search_query_strand_direct(
    FastLastzCtx *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len
) {
    if (q_len < SEED_LEN) return;
    reset_diag_hash(ctx);

    const s8 *u2b           = upper_nuc_to_bits;
    const uint32_t *ry_off  = ctx->ry_off;
    const uint16_t *ag_arr  = ctx->ag_arr;
    const uint32_t *pos_arr = ctx->pos_arr;

    const __m512i v_one16 = _mm512_set1_epi16(1);

    uint64_t w = 0;
    uint32_t run = 0;

    for (uint32_t i = 0; i < q_len; i++) {
        int8_t b = u2b[q_v[i]];
        if (__builtin_expect(b < 0, 0)) {
            run = 0; w = 0; continue;
        }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run < SEED_LEN) continue;

        uint32_t ry  = (uint32_t)_pext_u64(w, MASK_RY_12OF19);
        uint32_t beg = ry_off[ry];
        uint32_t end = ry_off[ry + 1u];
        if (beg == end) continue;

        uint16_t qag  = (uint16_t)_pext_u64(w, MASK_AG_12OF19);
        uint32_t pos2 = i + 1u;
        __m512i v_qag = _mm512_set1_epi16((short)qag);

        uint32_t n_hits = 0;
        RawHit *hits = ctx->hit_buf;
        uint32_t j = beg;

        for (; j + 32u <= end; j += 32u) {
            __m512i v_t   = _mm512_loadu_si512((const void *)(ag_arr + j));
            __m512i v_xor = _mm512_xor_si512(v_t, v_qag);
            __mmask32 m   = _mm512_testn_epi16_mask(v_xor, _mm512_sub_epi16(v_xor, v_one16));
            if (__builtin_expect(m != 0, 0)) {
                uint32_t mm = (uint32_t)m;
                while (mm) {
                    int lane = __builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + (uint32_t)lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (RawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(RawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = (uint16_t)(ag_arr[idx] ^ qag);
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                }
            }
        }

        uint32_t rem = end - j;
        if (rem > 0) {
            __m512i v_t   = _mm512_loadu_si512((const void *)(ag_arr + j));
            __m512i v_xor = _mm512_xor_si512(v_t, v_qag);
            __mmask32 tail_mask = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            __mmask32 m   = _mm512_mask_testn_epi16_mask(tail_mask, v_xor, _mm512_sub_epi16(v_xor, v_one16));
            if (__builtin_expect(m != 0, 0)) {
                uint32_t mm = (uint32_t)m;
                while (mm) {
                    int lane = __builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + (uint32_t)lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (RawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(RawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = (uint16_t)(ag_arr[idx] ^ qag);
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                }
            }
        }

        if (n_hits == 0) continue;

        if (__builtin_expect(n_hits == 1u, 1)) {
            process_seed_hit(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[0].pos1, pos2);
        } else {
            for (uint32_t a = 1; a < n_hits; a++) {
                RawHit key = hits[a];
                int32_t k = (int32_t)a - 1;
                while (k >= 0 && hits[k].xor_val > key.xor_val) {
                    hits[k + 1] = hits[k];
                    k--;
                }
                hits[k + 1] = key;
            }
            for (uint32_t a = 0; a < n_hits; a++) {
                process_seed_hit(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[a].pos1, pos2);
            }
        }
    }
}

static inline void build_bm_any_avx512(const uint64_t *bm, uint64_t *bm_any) {
    const __m512i c55   = _mm512_set1_epi64((long long)0x5555555555555555ULL);
    const __m512i cAA   = _mm512_set1_epi64((long long)0xAAAAAAAAAAAAAAAAULL);
    const __m512i c33   = _mm512_set1_epi64((long long)0x3333333333333333ULL);
    const __m512i cCC   = _mm512_set1_epi64((long long)0xCCCCCCCCCCCCCCCCULL);
    const __m512i c0F   = _mm512_set1_epi64((long long)0x0F0F0F0F0F0F0F0FULL);
    const __m512i cF0   = _mm512_set1_epi64((long long)0xF0F0F0F0F0F0F0F0ULL);
    const __m512i c00FF = _mm512_set1_epi64((long long)0x00FF00FF00FF00FFULL);
    const __m512i cFF00 = _mm512_set1_epi64((long long)0xFF00FF00FF00FF00ULL);
    const __m512i c0000 = _mm512_set1_epi64((long long)0x0000FFFF0000FFFFULL);
    const __m512i cFFFF = _mm512_set1_epi64((long long)0xFFFF0000FFFF0000ULL);

    __m512i v[8];
    for (int k = 0; k < 8; k++) v[k] = _mm512_load_si512((const void *)(bm + k * 8));

    for (int k = 0; k < 8; k++) {
        __m512i w = v[k];
        __m512i lo = w;
        lo = _mm512_or_si512(lo, _mm512_or_si512(_mm512_slli_epi64(_mm512_and_si512(w, c55),   1),
                                                 _mm512_srli_epi64(_mm512_and_si512(w, cAA),   1)));
        lo = _mm512_or_si512(lo, _mm512_or_si512(_mm512_slli_epi64(_mm512_and_si512(w, c33),   2),
                                                 _mm512_srli_epi64(_mm512_and_si512(w, cCC),   2)));
        lo = _mm512_or_si512(lo, _mm512_or_si512(_mm512_slli_epi64(_mm512_and_si512(w, c0F),   4),
                                                 _mm512_srli_epi64(_mm512_and_si512(w, cF0),   4)));
        lo = _mm512_or_si512(lo, _mm512_or_si512(_mm512_slli_epi64(_mm512_and_si512(w, c00FF), 8),
                                                 _mm512_srli_epi64(_mm512_and_si512(w, cFF00), 8)));
        lo = _mm512_or_si512(lo, _mm512_or_si512(_mm512_slli_epi64(_mm512_and_si512(w, c0000), 16),
                                                 _mm512_srli_epi64(_mm512_and_si512(w, cFFFF), 16)));
        lo = _mm512_or_si512(lo, _mm512_rol_epi64(w, 32));

        __m512i h1 = _mm512_permutex_epi64(w, 0xB1);
        __m512i h2 = _mm512_permutex_epi64(w, 0x4E);
        __m512i h4 = _mm512_shuffle_i64x2(w, w, 0x4E);
        __m512i hi = _mm512_or_si512(_mm512_or_si512(h1, h2), h4);
        hi = _mm512_or_si512(hi, _mm512_or_si512(v[k ^ 1], _mm512_or_si512(v[k ^ 2], v[k ^ 4])));

        _mm512_store_si512((void *)(bm_any + k * 8), _mm512_or_si512(lo, hi));
    }
}

static void search_query_strand_l1join(
    FastLastzCtx *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len
) {
    if (q_len < SEED_LEN) return;
    reset_diag_hash(ctx);

    if (q_len > ctx->q_seed_cap) {
        uint32_t nc = next_pow2_u32(q_len);
        free(ctx->q_tmp_pack); free(ctx->q_ag_arr); free(ctx->q_pos_arr);
        ctx->q_tmp_pack  = (uint64_t *)aligned_alloc64((size_t)nc * sizeof(uint64_t));
        ctx->q_ag_arr    = (uint16_t *)aligned_alloc64((size_t)(nc + 64u) * sizeof(uint16_t));
        ctx->q_pos_arr   = (uint32_t *)aligned_alloc64((size_t)(nc + 64u) * sizeof(uint32_t));
        ctx->q_seed_cap  = nc;
    }

    uint32_t n_q = extract_seeds_packed(q_v, q_len, ctx->q_tmp_pack, ctx->q_ry_cur);
    if (n_q == 0) return;

    scatter_ry12_1pass(ctx->q_tmp_pack, n_q,
                       ctx->q_ry_off, ctx->q_ry_cur, ctx->q_ag_arr, ctx->q_pos_arr, 0);

    const uint32_t *ry_off   = ctx->ry_off;
    const uint32_t *q_ry_off = ctx->q_ry_off;
    const uint16_t *ag_arr   = ctx->ag_arr;
    const uint32_t *pos_arr  = ctx->pos_arr;
    const uint16_t *q_ag_arr = ctx->q_ag_arr;
    const uint32_t *q_pos_arr= ctx->q_pos_arr;
    uint16_t *ag_head16      = ctx->ag_head16;
    uint16_t *ag_next16      = ctx->ag_next16;
    uint32_t *ag_head32      = ctx->ag_head32;
    uint32_t *ag_next32      = ctx->ag_next32;
    const uint64_t *mask1b   = g_mask1bit;

    const __m512i v_one16 = _mm512_set1_epi16(1);
    uint32_t n_hits   = 0;
    PackedHit *hits   = ctx->hits_a;
    uint32_t hits_cap = ctx->hits_cap;

    for (uint32_t ry = 0; ry < RY_BUCKETS; ry++) {
        uint32_t tbeg = ry_off[ry],   tend = ry_off[ry + 1u];
        uint32_t qbeg = q_ry_off[ry], qend = q_ry_off[ry + 1u];
        uint32_t tn = tend - tbeg;
        uint32_t qn = qend - qbeg;
        if (tn == 0u || qn == 0u) continue;

        if (tn <= 32u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            uint32_t rem = tn - 0u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi + 1u < qend; qi += 2u) {
                uint16_t qag0 = q_ag_arr[qi];
                uint16_t qag1 = q_ag_arr[qi + 1u];
                __m512i vx0 = _mm512_xor_si512(v_t0, _mm512_set1_epi16((short)qag0));
                __m512i vx1 = _mm512_xor_si512(v_t0, _mm512_set1_epi16((short)qag1));
                __mmask32 m0 = _mm512_mask_testn_epi16_mask(tm_last, vx0, _mm512_sub_epi16(vx0, v_one16));
                __mmask32 m1 = _mm512_mask_testn_epi16_mask(tm_last, vx1, _mm512_sub_epi16(vx1, v_one16));
                if (__builtin_expect((m0 | m1) != 0u, 0)) {
                    if (__builtin_expect(n_hits + 64u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    if (m0) {
                        uint32_t pos2_sh = q_pos_arr[qi] << 4;
                        uint32_t mm = (uint32_t)m0;
                        while (mm) {
                            uint32_t lane = (uint32_t)__builtin_ctz(mm);
                            mm &= mm - 1u;
                            uint32_t idx = tbeg + lane;
                            uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag0));
                            hits[n_hits].key  = pos2_sh | rk;
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        }
                    }
                    if (m1) {
                        uint32_t pos2_sh = q_pos_arr[qi + 1u] << 4;
                        uint32_t mm = (uint32_t)m1;
                        while (mm) {
                            uint32_t lane = (uint32_t)__builtin_ctz(mm);
                            mm &= mm - 1u;
                            uint32_t idx = tbeg + lane;
                            uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag1));
                            hits[n_hits].key  = pos2_sh | rk;
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        }
                    }
                }
            }
            for (; qi < qend; qi++) {
                uint16_t qag = q_ag_arr[qi];
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_mask_testn_epi16_mask(tm_last, vx0, _mm512_sub_epi16(vx0, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0;
                if (__builtin_expect((mm0) != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 32u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    while (mm0) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + 0u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                }
            }
        } else if (tn <= 64u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            uint32_t rem = tn - 32u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi < qend; qi++) {
                uint16_t qag = q_ag_arr[qi];
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_testn_epi16_mask(vx0, _mm512_sub_epi16(vx0, v_one16));
                __m512i vx1 = _mm512_xor_si512(v_t1, v_qag);
                __mmask32 m1 = _mm512_mask_testn_epi16_mask(tm_last, vx1, _mm512_sub_epi16(vx1, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                if (__builtin_expect((mm0) != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 64u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    while (mm0) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + 0u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                }
            }
        } else if (tn <= 96u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i v_t2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            uint32_t rem = tn - 64u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi < qend; qi++) {
                uint16_t qag = q_ag_arr[qi];
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_testn_epi16_mask(vx0, _mm512_sub_epi16(vx0, v_one16));
                __m512i vx1 = _mm512_xor_si512(v_t1, v_qag);
                __mmask32 m1 = _mm512_testn_epi16_mask(vx1, _mm512_sub_epi16(vx1, v_one16));
                __m512i vx2 = _mm512_xor_si512(v_t2, v_qag);
                __mmask32 m2 = _mm512_mask_testn_epi16_mask(tm_last, vx2, _mm512_sub_epi16(vx2, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2;
                if ((mm0 | mm1) != 0ULL) {
                    if (__builtin_expect(n_hits + 96u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    while (mm0) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + 0u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                    while (mm1) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm1);
                        mm1 &= mm1 - 1ULL;
                        uint32_t idx = tbeg + 64u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                }
            }
        } else if (tn <= 128u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i v_t2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            __m512i v_t3 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 96u));
            uint32_t rem = tn - 96u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi < qend; qi++) {
                uint16_t qag = q_ag_arr[qi];
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_testn_epi16_mask(vx0, _mm512_sub_epi16(vx0, v_one16));
                __m512i vx1 = _mm512_xor_si512(v_t1, v_qag);
                __mmask32 m1 = _mm512_testn_epi16_mask(vx1, _mm512_sub_epi16(vx1, v_one16));
                __m512i vx2 = _mm512_xor_si512(v_t2, v_qag);
                __mmask32 m2 = _mm512_testn_epi16_mask(vx2, _mm512_sub_epi16(vx2, v_one16));
                __m512i vx3 = _mm512_xor_si512(v_t3, v_qag);
                __mmask32 m3 = _mm512_mask_testn_epi16_mask(tm_last, vx3, _mm512_sub_epi16(vx3, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32);
                if ((mm0 | mm1) != 0ULL) {
                    if (__builtin_expect(n_hits + 128u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    while (mm0) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + 0u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                    while (mm1) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm1);
                        mm1 &= mm1 - 1ULL;
                        uint32_t idx = tbeg + 64u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                }
            }
        } else if (tn <= 160u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i v_t2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            __m512i v_t3 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 96u));
            __m512i v_t4 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 128u));
            uint32_t rem = tn - 128u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi < qend; qi++) {
                uint16_t qag = q_ag_arr[qi];
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_testn_epi16_mask(vx0, _mm512_sub_epi16(vx0, v_one16));
                __m512i vx1 = _mm512_xor_si512(v_t1, v_qag);
                __mmask32 m1 = _mm512_testn_epi16_mask(vx1, _mm512_sub_epi16(vx1, v_one16));
                __m512i vx2 = _mm512_xor_si512(v_t2, v_qag);
                __mmask32 m2 = _mm512_testn_epi16_mask(vx2, _mm512_sub_epi16(vx2, v_one16));
                __m512i vx3 = _mm512_xor_si512(v_t3, v_qag);
                __mmask32 m3 = _mm512_testn_epi16_mask(vx3, _mm512_sub_epi16(vx3, v_one16));
                __m512i vx4 = _mm512_xor_si512(v_t4, v_qag);
                __mmask32 m4 = _mm512_mask_testn_epi16_mask(tm_last, vx4, _mm512_sub_epi16(vx4, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32);
                uint64_t mm2 = (uint64_t)(uint32_t)m4;
                if ((mm0 | mm1 | mm2) != 0ULL) {
                    if (__builtin_expect(n_hits + 160u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    while (mm0) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + 0u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                    while (mm1) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm1);
                        mm1 &= mm1 - 1ULL;
                        uint32_t idx = tbeg + 64u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                    while (mm2) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm2);
                        mm2 &= mm2 - 1ULL;
                        uint32_t idx = tbeg + 128u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                }
            }
        } else if (tn <= 192u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i v_t2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            __m512i v_t3 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 96u));
            __m512i v_t4 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 128u));
            __m512i v_t5 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 160u));
            uint32_t rem = tn - 160u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi < qend; qi++) {
                uint16_t qag = q_ag_arr[qi];
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_testn_epi16_mask(vx0, _mm512_sub_epi16(vx0, v_one16));
                __m512i vx1 = _mm512_xor_si512(v_t1, v_qag);
                __mmask32 m1 = _mm512_testn_epi16_mask(vx1, _mm512_sub_epi16(vx1, v_one16));
                __m512i vx2 = _mm512_xor_si512(v_t2, v_qag);
                __mmask32 m2 = _mm512_testn_epi16_mask(vx2, _mm512_sub_epi16(vx2, v_one16));
                __m512i vx3 = _mm512_xor_si512(v_t3, v_qag);
                __mmask32 m3 = _mm512_testn_epi16_mask(vx3, _mm512_sub_epi16(vx3, v_one16));
                __m512i vx4 = _mm512_xor_si512(v_t4, v_qag);
                __mmask32 m4 = _mm512_testn_epi16_mask(vx4, _mm512_sub_epi16(vx4, v_one16));
                __m512i vx5 = _mm512_xor_si512(v_t5, v_qag);
                __mmask32 m5 = _mm512_mask_testn_epi16_mask(tm_last, vx5, _mm512_sub_epi16(vx5, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32);
                uint64_t mm2 = (uint64_t)(uint32_t)m4 | ((uint64_t)(uint32_t)m5 << 32);
                if ((mm0 | mm1 | mm2) != 0ULL) {
                    if (__builtin_expect(n_hits + 192u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    while (mm0) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + 0u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                    while (mm1) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm1);
                        mm1 &= mm1 - 1ULL;
                        uint32_t idx = tbeg + 64u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                    while (mm2) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm2);
                        mm2 &= mm2 - 1ULL;
                        uint32_t idx = tbeg + 128u + lane;
                        uint32_t rk  = 32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag));
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    }
                }
            }
        } else if (__builtin_expect(tn < 65535u, 1)) {
            uint64_t bm[64]     __attribute__((aligned(64)));
            uint64_t bm_any[64] __attribute__((aligned(64)));
            memset(bm, 0, sizeof(bm));

            const uint16_t *t_ag_b  = ag_arr + tbeg;
            const uint32_t *t_pos_b = pos_arr + tbeg;
            for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                uint32_t ag = t_ag_b[k];
                bm[ag >> 6] |= 1ULL << (ag & 63u);
                ag_next16[k] = ag_head16[ag];
                ag_head16[ag] = (uint16_t)k;
            }

            if (qn >= 24u) {
                build_bm_any_avx512(bm, bm_any);
                for (uint32_t qi = qbeg; qi < qend; qi++) {
                    uint32_t qag = q_ag_arr[qi];
                    uint32_t hi  = qag >> 6;
                    uint32_t lo  = qag & 63u;
                    uint64_t bit = 1ULL << lo;
                    if ((bm_any[hi] & bit) == 0ULL) continue;

                    if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + tn + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    uint64_t m_lo = bm[hi] & mask1b[lo];
                    while (m_lo) {
                        uint32_t t_lo = (uint32_t)__builtin_ctzll(m_lo);
                        m_lo &= m_lo - 1ULL;
                        uint32_t t_ag = (hi << 6) | t_lo;
                        uint32_t rk   = 32u - _lzcnt_u32(t_lo ^ lo);
                        uint32_t key  = pos2_sh | rk;
                        for (uint32_t idx = ag_head16[t_ag]; idx != 0xFFFFu; idx = ag_next16[idx]) {
                            hits[n_hits].key  = key;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                    uint32_t hm =
                        ((uint32_t)((bm[hi ^  1u] >> lo) & 1ULL) << 0) |
                        ((uint32_t)((bm[hi ^  2u] >> lo) & 1ULL) << 1) |
                        ((uint32_t)((bm[hi ^  4u] >> lo) & 1ULL) << 2) |
                        ((uint32_t)((bm[hi ^  8u] >> lo) & 1ULL) << 3) |
                        ((uint32_t)((bm[hi ^ 16u] >> lo) & 1ULL) << 4) |
                        ((uint32_t)((bm[hi ^ 32u] >> lo) & 1ULL) << 5);
                    while (hm) {
                        uint32_t b = (uint32_t)__builtin_ctz(hm);
                        hm &= hm - 1u;
                        uint32_t t_ag = ((hi ^ (1u << b)) << 6) | lo;
                        uint32_t key  = pos2_sh | (7u + b);
                        for (uint32_t idx = ag_head16[t_ag]; idx != 0xFFFFu; idx = ag_next16[idx]) {
                            hits[n_hits].key  = key;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                }
            } else {
                for (uint32_t qi = qbeg; qi < qend; qi++) {
                    uint32_t qag = q_ag_arr[qi];
                    uint32_t hi  = qag >> 6;
                    uint32_t lo  = qag & 63u;
                    uint64_t m_lo = bm[hi] & mask1b[lo];
                    uint32_t hm =
                        ((uint32_t)((bm[hi ^  1u] >> lo) & 1ULL) << 0) |
                        ((uint32_t)((bm[hi ^  2u] >> lo) & 1ULL) << 1) |
                        ((uint32_t)((bm[hi ^  4u] >> lo) & 1ULL) << 2) |
                        ((uint32_t)((bm[hi ^  8u] >> lo) & 1ULL) << 3) |
                        ((uint32_t)((bm[hi ^ 16u] >> lo) & 1ULL) << 4) |
                        ((uint32_t)((bm[hi ^ 32u] >> lo) & 1ULL) << 5);
                    if ((m_lo | (uint64_t)hm) == 0ULL) continue;
                    if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + tn + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = q_pos_arr[qi] << 4;
                    while (m_lo) {
                        uint32_t t_lo = (uint32_t)__builtin_ctzll(m_lo);
                        m_lo &= m_lo - 1ULL;
                        uint32_t t_ag = (hi << 6) | t_lo;
                        uint32_t rk   = 32u - _lzcnt_u32(t_lo ^ lo);
                        uint32_t key  = pos2_sh | rk;
                        for (uint32_t idx = ag_head16[t_ag]; idx != 0xFFFFu; idx = ag_next16[idx]) {
                            hits[n_hits].key  = key;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                    while (hm) {
                        uint32_t b = (uint32_t)__builtin_ctz(hm);
                        hm &= hm - 1u;
                        uint32_t t_ag = ((hi ^ (1u << b)) << 6) | lo;
                        uint32_t key  = pos2_sh | (7u + b);
                        for (uint32_t idx = ag_head16[t_ag]; idx != 0xFFFFu; idx = ag_next16[idx]) {
                            hits[n_hits].key  = key;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                }
            }
            for (uint32_t k = 0; k < tn; k++) ag_head16[t_ag_b[k]] = 0xFFFFu;
        } else {
            uint64_t bm[64]     __attribute__((aligned(64)));
            uint64_t bm_any[64] __attribute__((aligned(64)));
            memset(bm, 0, sizeof(bm));
            const uint16_t *t_ag_b  = ag_arr + tbeg;
            const uint32_t *t_pos_b = pos_arr + tbeg;
            for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                uint32_t ag = t_ag_b[k];
                bm[ag >> 6] |= 1ULL << (ag & 63u);
                ag_next32[k] = ag_head32[ag];
                ag_head32[ag] = (uint32_t)k;
            }
            build_bm_any_avx512(bm, bm_any);
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qag = q_ag_arr[qi];
                uint32_t hi  = qag >> 6;
                uint32_t lo  = qag & 63u;
                uint64_t bit = 1ULL << lo;
                if ((bm_any[hi] & bit) == 0ULL) continue;
                if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                    ensure_hits_cap(ctx, n_hits + tn + 4096u);
                    hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                }
                uint32_t pos2_sh = q_pos_arr[qi] << 4;
                uint64_t m_lo = bm[hi] & mask1b[lo];
                while (m_lo) {
                    uint32_t t_lo = (uint32_t)__builtin_ctzll(m_lo);
                    m_lo &= m_lo - 1ULL;
                    uint32_t t_ag = (hi << 6) | t_lo;
                    uint32_t rk   = 32u - _lzcnt_u32(t_lo ^ lo);
                    uint32_t key  = pos2_sh | rk;
                    for (uint32_t idx = ag_head32[t_ag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                        hits[n_hits].key  = key;
                        hits[n_hits].pos1 = t_pos_b[idx];
                        n_hits++;
                    }
                }
                uint32_t hm =
                    ((uint32_t)((bm[hi ^  1u] >> lo) & 1ULL) << 0) |
                    ((uint32_t)((bm[hi ^  2u] >> lo) & 1ULL) << 1) |
                    ((uint32_t)((bm[hi ^  4u] >> lo) & 1ULL) << 2) |
                    ((uint32_t)((bm[hi ^  8u] >> lo) & 1ULL) << 3) |
                    ((uint32_t)((bm[hi ^ 16u] >> lo) & 1ULL) << 4) |
                    ((uint32_t)((bm[hi ^ 32u] >> lo) & 1ULL) << 5);
                while (hm) {
                    uint32_t b = (uint32_t)__builtin_ctz(hm);
                    hm &= hm - 1u;
                    uint32_t t_ag = ((hi ^ (1u << b)) << 6) | lo;
                    uint32_t key  = pos2_sh | (7u + b);
                    for (uint32_t idx = ag_head32[t_ag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                        hits[n_hits].key  = key;
                        hits[n_hits].pos1 = t_pos_b[idx];
                        n_hits++;
                    }
                }
            }
            for (uint32_t k = 0; k < tn; k++) ag_head32[t_ag_b[k]] = UINT32_MAX;
        }
    }

    if (n_hits == 0u) return;

    PackedHit *sorted = radix_sort_hits(ctx->hits_a, ctx->hits_b, n_hits, (q_len << 4) | 12u);

    for (uint32_t h = 0; h < n_hits; h++) {
        if (__builtin_expect(h + 12u < n_hits, 1)) {
            uint32_t np2 = sorted[h + 12u].key >> 4;
            uint32_t np1 = sorted[h + 12u].pos1;
            uint32_t nhd = ((uint32_t)((int32_t)np1 - (int32_t)np2)) & DIAG_HASH_MASK;
            _mm_prefetch((const char *)&ctx->diag_tab[nhd], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 >= 64u ? np1 - 64u : 0u], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 + 31u], _MM_HINT_T0);
        }
        process_seed_hit(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                         sorted[h].pos1, sorted[h].key >> 4);
    }
}

static void search_query_strand(
    FastLastzCtx *ctx, uint32_t n_seeds,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len
) {
    if (n_seeds >= 16384u && q_len >= 4096u && q_len < (1u << 27)) {
        search_query_strand_l1join(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len);
    } else {
        search_query_strand_direct(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len);
    }
}

static void copy_reverse_u8(u8 *dst, const u8 *src, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) dst[i] = src[len - 1u - i];
    dst[len] = 0;
}

static void copy_revcomp_u8(u8 *dst, const u8 *src, uint32_t len) {
    for (uint32_t i = 0; i < len; i++) dst[i] = nuc_to_complement[src[len - 1u - i]];
    dst[len] = 0;
}

static void translate_and_append_paf(
    const char *buf, size_t len,
    uint32_t q_full_len, uint32_t q_beg,
    uint32_t t_full_len, uint32_t t_beg,
    FastOutBuf *out
) {
    const char *p = buf;
    const char *end = buf + len;
    char numbuf[128];

    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *lend = nl ? nl : end;
        if (lend > p) {
            const char *f[10];
            size_t fl[10];
            const char *s = p;
            int col = 0;
            while (col < 9 && s < lend) {
                const char *tab = (const char *)memchr(s, '\t', (size_t)(lend - s));
                if (!tab) break;
                f[col] = s;
                fl[col] = (size_t)(tab - s);
                s = tab + 1;
                col++;
            }
            if (col == 9) {
                uint32_t qs = (uint32_t)strtoul(f[2], NULL, 10) + q_beg;
                uint32_t qe = (uint32_t)strtoul(f[3], NULL, 10) + q_beg;
                uint32_t ts = (uint32_t)strtoul(f[7], NULL, 10) + t_beg;
                uint32_t te = (uint32_t)strtoul(f[8], NULL, 10) + t_beg;

                size_t rest_len = (size_t)(lend - s);
                fast_outbuf_ensure(out, fl[0] + fl[4] + fl[5] + rest_len + 96);

                fast_outbuf_append(out, f[0], fl[0]);
                int n1 = snprintf(numbuf, sizeof(numbuf), "\t%u\t%u\t%u\t", q_full_len, qs, qe);
                fast_outbuf_append(out, numbuf, (size_t)n1);
                fast_outbuf_append(out, f[4], fl[4]);
                fast_outbuf_append(out, "\t", 1);
                fast_outbuf_append(out, f[5], fl[5]);
                int n2 = snprintf(numbuf, sizeof(numbuf), "\t%u\t%u\t%u\t", t_full_len, ts, te);
                fast_outbuf_append(out, numbuf, (size_t)n2);
                fast_outbuf_append(out, s, rest_len);
                fast_outbuf_append(out, "\n", 1);
            }
        }
        p = nl ? (nl + 1) : end;
    }
}

static void init_light_seq(seq *s, u8 *v, uint32_t len, const char *name, int revCompFlags) {
    memset(s, 0, sizeof(seq));
    s->v            = v;
    s->len          = len;
    s->size         = len + 1;
    s->trueLen      = len;
    s->startLoc     = 1;
    s->contig       = 1;
    s->revCompFlags = revCompFlags;
    s->header       = (char *)name;
    s->shortHeader  = (char *)name;
    s->fileType     = seq_type_fasta;
}

static int run_gapped_and_emit(
    FastLastzCtx *ctx,
    seq *target, int *t_rev_ready,
    seq *query,
    uint32_t q_full_len, uint32_t q_beg,
    uint32_t t_full_len, uint32_t t_beg,
    FastOutBuf *out,
    int collect_timing
) {
    if (ctx->anchors->len == 0) return 0;

    double tg0 = collect_timing ? now_sec() : 0.0;
    if (!(*t_rev_ready)) {
        copy_reverse_u8(ctx->t_rev, target->v, target->len);
        *t_rev_ready = 1;
    }
    copy_reverse_u8(ctx->q_rev, query->v, query->len);

    ctx->stats.n_hsps += ctx->anchors->len;
    reduce_to_points(target, query, g_scoring, ctx->anchors);

    alignel *alignList = gapped_extend(
        target, ctx->t_rev,
        query,  ctx->q_rev,
        false,
        g_scoring,
        ctx->anchors,
        ctx->tb,
        false,
        g_yDrop,
        true,
        g_gapThresh,
        0, false, false
    );
    if (collect_timing) ctx->stats.gapped_s += now_sec() - tg0;

    if (alignList == NULL) return 0;

    double to0 = collect_timing ? now_sec() : 0.0;
    rewind(ctx->paf_fp);
    int n_out = 0;
    for (alignel *a = alignList; a != NULL; a = a->next) n_out++;
    print_genpaf_align_list(ctx->paf_fp, alignList, target, query,
                            (char *)genpafPafWfMashKeys);
    long written = ftell(ctx->paf_fp);
    fflush(ctx->paf_fp);
    if (written > 0) {
        translate_and_append_paf(ctx->paf_tmp, (size_t)written,
                                 q_full_len, q_beg, t_full_len, t_beg, out);
    }
    free_align_list(alignList);
    if (collect_timing) ctx->stats.output_s += now_sec() - to0;

    ctx->stats.n_aligns += (uint64_t)n_out;
    return n_out;
}

int fast_lastz_align_pair(
    FastLastzCtx *ctx,
    const char *t_name, uint32_t t_full_len, uint32_t t_beg, const char *t_seq, uint32_t t_len,
    const char *q_name, uint32_t q_full_len, uint32_t q_beg, const char *q_seq, uint32_t q_len,
    FastOutBuf *out,
    int collect_timing
) {
    ctx->stats.n_intervals++;
    if (t_len < SEED_LEN || q_len < SEED_LEN) return 0;

    double t0 = collect_timing ? now_sec() : 0.0;
    ensure_u8_pair(&ctx->t_buf, &ctx->t_cls, &ctx->t_cap, t_len + 128u);
    ensure_u8_pair(&ctx->t_rev, NULL, &ctx->t_rev_cap, t_len + 128u);
    ensure_u8_pair(&ctx->q_fwd, &ctx->q_cls, &ctx->q_cap, q_len + 128u);
    ensure_u8_pair(&ctx->q_rc,  NULL, &ctx->q_rc_cap, q_len + 128u);
    ensure_u8_pair(&ctx->q_rev, NULL, &ctx->q_rev_cap, q_len + 128u);

    memcpy(ctx->t_buf, t_seq, t_len);
    ctx->t_buf[t_len] = 0;
    memcpy(ctx->q_fwd, q_seq, q_len);
    ctx->q_fwd[q_len] = 0;
    if (collect_timing) ctx->stats.prep_s += now_sec() - t0;

    double t1 = collect_timing ? now_sec() : 0.0;
    uint32_t n_seeds = build_ry12_index(ctx, ctx->t_buf, t_len);
    if (collect_timing) ctx->stats.postab_s += now_sec() - t1;
    if (n_seeds == 0) return 0;

    double t1b = collect_timing ? now_sec() : 0.0;
    int t_cls_ok = 0, q_cls_ok = 0;
    if (g_xdrop16_safe) {
        t_cls_ok = encode_mcls(ctx->t_cls, ctx->t_buf, t_len, g_mcls_t);
        q_cls_ok = encode_mcls(ctx->q_cls, ctx->q_fwd, q_len, g_mcls_q);
    }
    if (collect_timing) ctx->stats.prep_s += now_sec() - t1b;

    seq target, query;
    init_light_seq(&target, ctx->t_buf, t_len, t_name, rcf_forward);
    int t_rev_ready = 0;
    int total_aligns = 0;

    init_light_seq(&query, ctx->q_fwd, q_len, q_name, rcf_forward);
    empty_segment_table(ctx->anchors);

    double t2 = collect_timing ? now_sec() : 0.0;
    search_query_strand(ctx, n_seeds, ctx->t_buf, (t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL, t_len, ctx->q_fwd, ctx->q_cls, q_len);
    if (collect_timing) ctx->stats.seed_s += now_sec() - t2;

    total_aligns += run_gapped_and_emit(ctx, &target, &t_rev_ready, &query,
                                        q_full_len, q_beg, t_full_len, t_beg, out, collect_timing);

    double t3 = collect_timing ? now_sec() : 0.0;
    copy_revcomp_u8(ctx->q_rc, ctx->q_fwd, q_len);
    if (t_cls_ok && q_cls_ok) q_cls_ok = encode_mcls(ctx->q_cls, ctx->q_rc, q_len, g_mcls_q);
    if (collect_timing) ctx->stats.prep_s += now_sec() - t3;

    init_light_seq(&query, ctx->q_rc, q_len, q_name, rcf_revcomp);
    empty_segment_table(ctx->anchors);

    double t4 = collect_timing ? now_sec() : 0.0;
    search_query_strand(ctx, n_seeds, ctx->t_buf, (t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL, t_len, ctx->q_rc, ctx->q_cls, q_len);
    if (collect_timing) ctx->stats.seed_s += now_sec() - t4;

    total_aligns += run_gapped_and_emit(ctx, &target, &t_rev_ready, &query,
                                        q_full_len, q_beg, t_full_len, t_beg, out, collect_timing);

    return total_aligns;
}
