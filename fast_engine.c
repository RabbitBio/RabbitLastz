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
#include "fast_neural_rescue.h"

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
static FastNeuralConfig g_neural_cfg = { 0, 0.90, 40u, 16384u };

void fast_lastz_set_neural_rescue(int enabled, double min_prob) {
    if (!g_inited) fast_neural_default_config(&g_neural_cfg);
    g_neural_cfg.enabled = (enabled != 0) ? 1 : 0;
    if (min_prob > 0.0 && min_prob <= 1.0) g_neural_cfg.min_prob = min_prob;
}

static uint8_t  g_mcls_q[256]    __attribute__((aligned(64)));
static uint8_t  g_mcls_t[256]    __attribute__((aligned(64)));
static uint8_t  g_u2b_128[128]   __attribute__((aligned(64)));
static uint8_t  g_n2b_128[128]   __attribute__((aligned(64)));
static uint8_t  g_comp_128[128]  __attribute__((aligned(64)));
static int16_t  g_msub64[64]     __attribute__((aligned(64)));
static int8_t   g_msub8[64]      __attribute__((aligned(64)));
static uint8_t  g_ctl_ry12[64]   __attribute__((aligned(64)));
static uint8_t  g_ctl_ag12[64]   __attribute__((aligned(64)));
static int      g_xdrop16_safe   = 0;
static int      g_xdrop8_safe    = 0;
static int32_t  g_max_sub        = 100;

static uint64_t g_mask1bit[64]   __attribute__((aligned(64)));

static inline uint32_t lzcnt32_safe(uint32_t x) {
    return x ? (uint32_t)__builtin_clz(x) : 32u;
}

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Weak stubs for unused gappily_extend_hsps() in gapped_extend.c when building with -fprofile-generate or -O0
__attribute__((weak)) void print_align_list(alignel *a) { (void)a; }
__attribute__((weak)) void print_align_list_segments(alignel *a) { (void)a; }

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
        int8_t nb = nuc_to_bits[i];
        g_n2b_128[i] = (nb < 0) ? 0xFFu : (uint8_t)nb;
        g_comp_128[i] = nuc_to_complement[i];
    }

    memset(g_ctl_ry12, 0, sizeof(g_ctl_ry12));
    memset(g_ctl_ag12, 0, sizeof(g_ctl_ag12));
    {
        uint32_t bry = 0, bag = 0;
        for (uint32_t loc = 0; loc < SEED_LEN; loc++) {
            if ((MASK_RY_12OF19 >> (2u * loc)) & 1ULL) {
                for (uint32_t s = 0; s < 4u; s++) g_ctl_ry12[s * 16u + bry] = (uint8_t)(32u - loc);
                bry++;
            }
            if ((MASK_AG_12OF19 >> (2u * loc + 1u)) & 1ULL) {
                for (uint32_t s = 0; s < 4u; s++) g_ctl_ag12[s * 16u + bag] = (uint8_t)(32u - loc);
                bag++;
            }
        }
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
    memset(g_msub8,  0, sizeof(g_msub8));
    score max_s = 0, min_s = 0;
    for (int a = 0; a < 7; a++) {
        for (int b = 0; b < 7; b++) {
            score sv = g_maskedScoring->sub[cls_reps[a]][cls_reps[b]];
            if (sv > max_s) max_s = sv;
            if (sv < min_s) min_s = sv;
            g_msub64[(a << 3) | b] = (int16_t)sv;
            if (sv >= -127 && sv <= 127) g_msub8[(a << 3) | b] = (int8_t)sv;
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
    g_xdrop8_safe  = (g_xdrop16_safe && min_s >= -127 && max_s <= 127);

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

#define HSP_CAND_BATCH 4096u
typedef struct {
    uint32_t pos1;
    uint32_t pos2;
    uint32_t stop_l_pos;
    uint32_t stop_r_pos;
} HspCand;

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
    uint32_t *q_pk32;
    uint32_t  q_seed_cap;

    // Compact 8 KiB L1 sparse head array for tn < 65535 (+ 16 KiB fallback for huge repeat buckets)
    uint16_t *ag_head16;
    uint32_t *ag_head32;

    RawHit   *hit_buf;
    uint32_t  hit_cap;

    HspCand    cand_buf[HSP_CAND_BATCH];
    PackedHit *hits_a;
    PackedHit *hits_b;
    uint32_t   hits_cap;

    uint64_t *diag_tab;
    uint32_t  cur_epoch;

    segtable *anchors;
    tback    *tb;

    char     *cigar_buf;
    size_t    cigar_cap;

    FastNeuralCtx *neural_ctx;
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

    ctx->arr_cap   = 1024 * 1024 + 320;
    ctx->ag_arr    = (uint16_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint16_t));
    ctx->pos_arr   = (uint32_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint32_t));
    ctx->ag_next16 = (uint16_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint16_t));
    ctx->ag_next32 = (uint32_t *)aligned_alloc64((size_t)ctx->arr_cap * sizeof(uint32_t));

    ctx->q_seed_cap  = 65536u + 64u;
    ctx->q_tmp_pack  = (uint64_t *)aligned_alloc64((size_t)ctx->q_seed_cap * sizeof(uint64_t));
    ctx->q_pk32      = (uint32_t *)aligned_alloc64((size_t)ctx->q_seed_cap * sizeof(uint32_t));

    ctx->hit_cap  = 4096;
    ctx->hit_buf  = (RawHit *)aligned_alloc64((size_t)ctx->hit_cap * sizeof(RawHit));

    ctx->hits_cap = 524288;
    ctx->hits_a   = (PackedHit *)aligned_alloc64((size_t)ctx->hits_cap * sizeof(PackedHit));
    ctx->hits_b   = (PackedHit *)aligned_alloc64((size_t)ctx->hits_cap * sizeof(PackedHit));

    ctx->anchors   = new_segment_table(1000, 0);
    ctx->tb        = new_traceback(80u * 1024u * 1024u);
    ctx->cigar_cap = 65536u;
    ctx->cigar_buf = (char *)aligned_alloc64(ctx->cigar_cap);

    return ctx;
}

void fast_lastz_ctx_destroy(FastLastzCtx *ctx) {
    if (!ctx) return;
    if (ctx->neural_ctx) fast_neural_ctx_destroy(ctx->neural_ctx);
    free(ctx->cigar_buf);
    free_segment_table(ctx->anchors);
    free_traceback(ctx->tb);
    free(ctx->t_buf); free(ctx->t_cls); free(ctx->t_rev);
    free(ctx->q_fwd); free(ctx->q_cls); free(ctx->q_rc); free(ctx->q_rev);
    free(ctx->tmp_pack);
    free(ctx->ry_off); free(ctx->ry_cur);
    free(ctx->ag_arr); free(ctx->pos_arr); free(ctx->ag_next16); free(ctx->ag_next32);
    free(ctx->q_ry_off); free(ctx->q_ry_cur);
    free(ctx->q_tmp_pack);
    free(ctx->q_pk32);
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

static inline uint32_t pext_ry12(uint64_t w) {
#if defined(__BMI2__)
    return (uint32_t)_pext_u64(w, MASK_RY_12OF19);
#else
    return (uint32_t)(
        (((w >>  0) & 1ULL) <<  0) | (((w >>  2) & 1ULL) <<  1) |
        (((w >>  4) & 1ULL) <<  2) | (((w >>  6) & 1ULL) <<  3) |
        (((w >> 10) & 1ULL) <<  4) | (((w >> 14) & 1ULL) <<  5) |
        (((w >> 20) & 1ULL) <<  6) | (((w >> 22) & 1ULL) <<  7) |
        (((w >> 28) & 1ULL) <<  8) | (((w >> 32) & 1ULL) <<  9) |
        (((w >> 34) & 1ULL) << 10) | (((w >> 36) & 1ULL) << 11));
#endif
}

static inline uint32_t pext_ag12(uint64_t w) {
#if defined(__BMI2__)
    return (uint32_t)_pext_u64(w, MASK_AG_12OF19);
#else
    return (uint32_t)(
        (((w >>  1) & 1ULL) <<  0) | (((w >>  3) & 1ULL) <<  1) |
        (((w >>  5) & 1ULL) <<  2) | (((w >>  7) & 1ULL) <<  3) |
        (((w >> 11) & 1ULL) <<  4) | (((w >> 15) & 1ULL) <<  5) |
        (((w >> 21) & 1ULL) <<  6) | (((w >> 23) & 1ULL) <<  7) |
        (((w >> 29) & 1ULL) <<  8) | (((w >> 33) & 1ULL) <<  9) |
        (((w >> 35) & 1ULL) << 10) | (((w >> 37) & 1ULL) << 11));
#endif
}

static inline int encode_mcls(u8 *dst, const u8 *src, uint32_t len, const uint8_t *lut) {
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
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
#else
    uint8_t or0 = 0, or1 = 0, or2 = 0, or3 = 0;
    uint32_t i = 0;
    for (; i + 4u <= len; i += 4u) {
        uint8_t c0 = lut[src[i + 0u]], c1 = lut[src[i + 1u]];
        uint8_t c2 = lut[src[i + 2u]], c3 = lut[src[i + 3u]];
        dst[i + 0u] = c0; dst[i + 1u] = c1;
        dst[i + 2u] = c2; dst[i + 3u] = c3;
        or0 |= c0; or1 |= c1; or2 |= c2; or3 |= c3;
    }
    uint8_t or_s = (uint8_t)(or0 | or1 | or2 | or3);
    for (; i < len; i++) {
        uint8_t c = lut[src[i]];
        dst[i] = c;
        or_s |= c;
    }
    return (or_s & 0x80u) == 0u;
#endif
}

// Multi-ISA range seed extractor (AVX-512VBMI + BITALG VPSHUFBITQMB -> BMI2 PEXT -> Scalar)
// Emits seeds whose 1-based end position pos is in (pos_beg, pos_end], storing (pos - pos_sub) in bits [63:24].
static uint32_t extract_seeds_packed_range(
    const u8 *seq, uint32_t pos_beg, uint32_t pos_end, uint32_t pos_sub,
    uint64_t *pack_out, uint32_t *ry_cnt
) {
    memset(ry_cnt, 0, RY_BUCKETS * sizeof(uint32_t));
    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t n = 0;
    uint32_t i = (pos_beg >= SEED_LEN - 1u) ? (pos_beg - (SEED_LEN - 1u)) : 0u;

    const s8 *u2b = upper_nuc_to_bits;
    for (; i < pos_beg && i < pos_end; i++) {
        int8_t b = u2b[seq[i]];
        if (b < 0) { run = 0; w = 0; }
        else       { w = (w << 2) | (uint64_t)(uint8_t)b; run++; }
    }

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_u2b0 = _mm512_load_si512((const void *)(g_u2b_128 +  0));
    const __m512i v_u2b1 = _mm512_load_si512((const void *)(g_u2b_128 + 64));
    uint8_t bbuf[64] __attribute__((aligned(64)));
#if defined(__AVX512BITALG__)
    const __m512i v_bit0   = _mm512_set1_epi8(1);
    const __m512i v_bit1   = _mm512_set1_epi8(2);
    const __m512i v_ctl_ry = _mm512_load_si512((const void *)g_ctl_ry12);
    const __m512i v_ctl_ag = _mm512_load_si512((const void *)g_ctl_ag12);
    static const uint64_t sh_init[8] __attribute__((aligned(64))) = { 0,0, 1,1, 2,2, 3,3 };
    const __m512i v_sh0 = _mm512_load_si512((const void *)sh_init);
    const __m512i v_sh4 = _mm512_set1_epi64(4);
    uint64_t ry_prev = 0, ag_prev = 0;
    uint32_t bitalg_ready = 0;
#endif

    for (; i + 64u <= pos_end; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(seq + i));
        __m512i v_b2  = _mm512_permutex2var_epi8(v_u2b0, v_in, v_u2b1);
        __mmask64 bad = _mm512_movepi8_mask(_mm512_or_si512(v_b2, v_in));
        if (bad == 0xFFFFFFFFFFFFFFFFULL) {
            run = 0; w = 0;
#if defined(__AVX512BITALG__)
            ry_prev = 0; ag_prev = 0; bitalg_ready = 0;
#endif
            continue;
        }
#if defined(__AVX512BITALG__)
        uint64_t ry_cur = (uint64_t)_mm512_test_epi8_mask(v_b2, v_bit0);
        uint64_t ag_cur = (uint64_t)_mm512_test_epi8_mask(v_b2, v_bit1);
        if (bad == 0ULL && run >= SEED_LEN - 1u && bitalg_ready) {
            uint64_t ry_lo = (ry_prev >> 32) | (ry_cur << 32);
            uint64_t ag_lo = (ag_prev >> 32) | (ag_cur << 32);
            __m512i v_ry_lo = _mm512_set1_epi64((long long)ry_lo);
            __m512i v_ag_lo = _mm512_set1_epi64((long long)ag_lo);
            __m512i v_sh = v_sh0;
            for (uint32_t k = 0; k < 32u; k += 4u) {
                uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_lo, v_sh), v_ctl_ry) & 0x0FFF0FFF0FFF0FFFULL;
                uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_lo, v_sh), v_ctl_ag) & 0x0FFF0FFF0FFF0FFFULL;
                v_sh = _mm512_add_epi64(v_sh, v_sh4);
                uint32_t ry0 = (uint32_t)(r4 & 0xFFFFu),         ag0 = (uint32_t)(a4 & 0xFFFFu);
                uint32_t ry1 = (uint32_t)((r4 >> 16) & 0xFFFFu), ag1 = (uint32_t)((a4 >> 16) & 0xFFFFu);
                uint32_t ry2 = (uint32_t)((r4 >> 32) & 0xFFFFu), ag2 = (uint32_t)((a4 >> 32) & 0xFFFFu);
                uint32_t ry3 = (uint32_t)(r4 >> 48),             ag3 = (uint32_t)(a4 >> 48);
                uint64_t p0  = (uint64_t)(i + k + 1u - pos_sub);
                pack_out[n + 0u] = ((p0 + 0u) << 24) | (uint64_t)((ry0 << 12) | ag0);
                pack_out[n + 1u] = ((p0 + 1u) << 24) | (uint64_t)((ry1 << 12) | ag1);
                pack_out[n + 2u] = ((p0 + 2u) << 24) | (uint64_t)((ry2 << 12) | ag2);
                pack_out[n + 3u] = ((p0 + 3u) << 24) | (uint64_t)((ry3 << 12) | ag3);
                ry_cnt[ry0]++; ry_cnt[ry1]++; ry_cnt[ry2]++; ry_cnt[ry3]++;
                n += 4u;
            }
            __m512i v_ry_hi = _mm512_set1_epi64((long long)ry_cur);
            __m512i v_ag_hi = _mm512_set1_epi64((long long)ag_cur);
            v_sh = v_sh0;
            for (uint32_t k = 32u; k < 64u; k += 4u) {
                uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_hi, v_sh), v_ctl_ry) & 0x0FFF0FFF0FFF0FFFULL;
                uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_hi, v_sh), v_ctl_ag) & 0x0FFF0FFF0FFF0FFFULL;
                v_sh = _mm512_add_epi64(v_sh, v_sh4);
                uint32_t ry0 = (uint32_t)(r4 & 0xFFFFu),         ag0 = (uint32_t)(a4 & 0xFFFFu);
                uint32_t ry1 = (uint32_t)((r4 >> 16) & 0xFFFFu), ag1 = (uint32_t)((a4 >> 16) & 0xFFFFu);
                uint32_t ry2 = (uint32_t)((r4 >> 32) & 0xFFFFu), ag2 = (uint32_t)((a4 >> 32) & 0xFFFFu);
                uint32_t ry3 = (uint32_t)(r4 >> 48),             ag3 = (uint32_t)(a4 >> 48);
                uint64_t p0  = (uint64_t)(i + k + 1u - pos_sub);
                pack_out[n + 0u] = ((p0 + 0u) << 24) | (uint64_t)((ry0 << 12) | ag0);
                pack_out[n + 1u] = ((p0 + 1u) << 24) | (uint64_t)((ry1 << 12) | ag1);
                pack_out[n + 2u] = ((p0 + 2u) << 24) | (uint64_t)((ry2 << 12) | ag2);
                pack_out[n + 3u] = ((p0 + 3u) << 24) | (uint64_t)((ry3 << 12) | ag3);
                ry_cnt[ry0]++; ry_cnt[ry1]++; ry_cnt[ry2]++; ry_cnt[ry3]++;
                n += 4u;
            }
            _mm512_store_si512((void *)bbuf, v_b2);
            for (uint32_t k = 64u - (SEED_LEN - 1u); k < 64u; k++) w = (w << 2) | (uint64_t)bbuf[k];
            run += 64u;
            ry_prev = ry_cur;
            ag_prev = ag_cur;
            bitalg_ready = 1u;
            continue;
        }
#endif
        _mm512_store_si512((void *)bbuf, v_b2);
        if (bad == 0ULL) {
            uint32_t k = 0;
            if (run < SEED_LEN - 1u) {
                uint32_t need = (SEED_LEN - 1u) - run;
                for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
            }
            for (; k < 64u; k++) {
                w = (w << 2) | (uint64_t)bbuf[k];
                uint32_t ry = pext_ry12(w);
                uint32_t ag = pext_ag12(w);
                pack_out[n++] = ((uint64_t)(i + k + 1u - pos_sub) << 24) | (uint64_t)((ry << 12) | ag);
                ry_cnt[ry]++;
            }
            run += 64u;
        } else {
            uint64_t bm = (uint64_t)bad;
            for (uint32_t k = 0; k < 64u; k++) {
                if ((bm >> k) & 1ULL) {
                    run = 0; w = 0;
                    k += (uint32_t)__builtin_ctzll(~(bm >> k)) - 1u;
                } else {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    run++;
                    if (run >= SEED_LEN) {
                        uint32_t ry = pext_ry12(w);
                        uint32_t ag = pext_ag12(w);
                        pack_out[n++] = ((uint64_t)(i + k + 1u - pos_sub) << 24) | (uint64_t)((ry << 12) | ag);
                        ry_cnt[ry]++;
                    }
                }
            }
        }
#if defined(__AVX512BITALG__)
        ry_prev = ry_cur;
        ag_prev = ag_cur;
        bitalg_ready = 1u;
#endif
    }
#endif

    for (; i < pos_end; i++) {
        int8_t b = u2b[seq[i]];
        if (b < 0) { run = 0; w = 0; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= SEED_LEN) {
            uint32_t ry = pext_ry12(w);
            uint32_t ag = pext_ag12(w);
            pack_out[n++] = ((uint64_t)(i + 1u - pos_sub) << 24) | (uint64_t)((ry << 12) | ag);
            ry_cnt[ry]++;
        }
    }
    return n;
}

static inline uint32_t extract_seeds_packed(
    const u8 *seq, uint32_t len,
    uint64_t *pack_out, uint32_t *ry_cnt
) {
    return extract_seeds_packed_range(seq, 0u, len, 0u, pack_out, ry_cnt);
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

// Single-stream query scatter into one uint32_t array ((pos2 << 12) | ag12) -> halves write cache lines (4096 vs 8192)!
static void scatter_ry12_pk32(
    const uint64_t *src, uint32_t n,
    uint32_t *ry_off, uint32_t *ry_cur,
    uint32_t *q_pk32
) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < RY_BUCKETS; b++) {
        uint32_t c = ry_cur[b];
        ry_off[b] = sum;
        ry_cur[b] = sum;
        sum += c;
    }
    ry_off[RY_BUCKETS] = sum;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t pk  = src[i];
        uint32_t dst = ry_cur[(pk >> 12) & 4095u]++;
        q_pk32[dst]  = (uint32_t)(((pk >> 24) << 12) | (pk & 4095ULL));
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

    if (n_seeds + 320u > ctx->arr_cap) {
        uint32_t nc = next_pow2_u32(n_seeds + 320u);
        free(ctx->ag_arr); free(ctx->pos_arr); free(ctx->ag_next16); free(ctx->ag_next32);
        ctx->ag_arr    = (uint16_t *)aligned_alloc64((size_t)nc * sizeof(uint16_t));
        ctx->pos_arr   = (uint32_t *)aligned_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->ag_next16 = (uint16_t *)aligned_alloc64((size_t)nc * sizeof(uint16_t));
        ctx->ag_next32 = (uint32_t *)aligned_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->arr_cap   = nc;
    }

    scatter_ry12_1pass(ctx->tmp_pack, n_seeds,
                       ctx->ry_off, ctx->ry_cur, ctx->ag_arr, ctx->pos_arr, 1);

    for (uint32_t i = 0; i < 256u; i++) ctx->ag_arr[n_seeds + i] = 0xFFFFu;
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

#if defined(__AVX512BW__)
// Fast dual 32x int16 horizontal sum without slow PHADDD (pure 1-cycle unpack+add+shuffle)
static inline void hsum_pair_epi16_512(__m512i va, __m512i vb, const __m512i ones, int32_t *out_a, int32_t *out_b) {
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

static inline void hsum_pair_epi32_256(__m256i a2, __m256i b2, int32_t *out_a, int32_t *out_b) {
    __m128i a1 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i b1 = _mm_add_epi32(_mm256_castsi256_si128(b2), _mm256_extracti128_si256(b2, 1));
    __m128i s1 = _mm_add_epi32(_mm_unpacklo_epi64(a1, b1), _mm_unpackhi_epi64(a1, b1));
    __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1));
    *out_a = _mm_cvtsi128_si32(s2);
    *out_b = _mm_extract_epi32(s2, 2);
}
#endif

// Scalar X-drop fallback for direct mode / rare non-DNA bytes
static __attribute__((noinline)) void process_seed_hit_scalar(
    FastLastzCtx *ctx,
    const u8 *t_v, uint32_t t_len,
    const u8 *q_v, uint32_t q_len,
    uint32_t pos1, uint32_t pos2
) {
    int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
    uint32_t hDiag = ((uint32_t)diag) & DIAG_HASH_MASK;
    uint32_t ep    = ctx->cur_epoch;

    uint64_t entry = ctx->diag_tab[hDiag];
    uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
    if (oldDiagEnd > pos2 - SEED_LEN) return;

    const score xDrop = g_xDrop;
    int32_t block2 = (int32_t)oldDiagEnd;
    uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
    int32_t rlim = (int32_t)q_len + diag;
    uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;

    score rightScore = 0, runScore = 0;
    const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *s1_end = t_v + stop_r_pos;
    while (s1 < s1_end && runScore >= rightScore - xDrop) {
        runScore += g_maskedScoring->sub[*s1++][*s2++];
        if (runScore > rightScore) rightScore = runScore;
    }
    uint32_t rightScanned = (uint32_t)(s1 - (t_v + pos1));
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
    const u8 *l1 = t_v + pos1, *l2 = q_v + pos2, *l1_stop = t_v + stop_l_pos;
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

// === M6 ZERO-CALL LEAF SIMD X-DROP BATCH KERNEL (AVX-512BW+VNNI+VBMI / AVX2 / Scalar) ===
static __attribute__((noinline)) uint32_t run_xdrop_batch_leaf(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base,
    const PackedHit * restrict sorted, uint32_t n_hits,
    uint32_t * restrict cur_h,
    HspCand * restrict cand_buf
) {
#if defined(__AVX512BW__)
    static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
         0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
    static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};

    const score   xDrop     = g_xDrop;
    const score   hsp_s     = g_hspThresh.s;
    const int32_t max_sub   = g_max_sub;
    const int16_t * restrict msub64 = g_msub64;

    const __m512i v_sub_lo  = _mm512_load_si512((const void *)(g_msub64 +  0));
    const __m512i v_sub_hi  = _mm512_load_si512((const void *)(g_msub64 + 32));
    const __m512i v_idx_c02 = _mm512_load_si512((const void *)idx_c02_arr);
    const __m512i v_idx_c1  = _mm512_load_si512((const void *)idx_c1_arr);
    const __m512i v_zero    = _mm512_setzero_si512();
    const __m512i v_xdrop16 = _mm512_set1_epi16((int16_t)xDrop);
    const __m512i v_ones    = _mm512_set1_epi16(1);
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
    const __m512i v_sub8    = _mm512_load_si512((const void *)g_msub8);
    const __m512i v_ones_u8 = _mm512_set1_epi8(1);
#endif

    uint32_t n_cand = 0;
    uint32_t h = *cur_h;

    for (; h < n_hits; h++) {
        if (__builtin_expect(h + 12u < n_hits, 1)) {
            uint32_t np2 = pos2_base + (sorted[h + 12u].key >> 4);
            uint32_t np1 = sorted[h + 12u].pos1;
            uint32_t nhd = ((uint32_t)((int32_t)np1 - (int32_t)np2)) & DIAG_HASH_MASK;
            _mm_prefetch((const char *)&diag_tab[nhd], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 >= 64u ? np1 - 64u : 0u], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 + 31u], _MM_HINT_T0);
        }

        uint32_t pos1 = sorted[h].pos1;
        uint32_t pos2 = pos2_base + (sorted[h].key >> 4);
        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & DIAG_HASH_MASK;

        uint64_t entry = diag_tab[hDiag];
        uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
        if (oldDiagEnd > pos2 - SEED_LEN)
            continue;

        int32_t  block2     = (int32_t)oldDiagEnd;
        uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
        uint32_t max_left   = pos1 - stop_l_pos;

        int32_t  rlim       = (int32_t)q_len + diag;
        uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
        uint32_t max_right  = stop_r_pos - pos1;

        if (__builtin_expect(max_right >= 32u && max_left >= 64u, 1)) {
            __m256i vr8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1)),
                                          _mm256_loadu_si256((const __m256i *)(q_cls + pos2)));
            __m512i v_p = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
            __m512i vl64 = _mm512_or_si512(_mm512_loadu_si512((const void *)(t_cls + pos1 - 64u)),
                                           _mm512_loadu_si512((const void *)(q_cls + pos2 - 64u)));
            __m512i vs8  = _mm512_permutexvar_epi8(vl64, v_sub8);
#else
            __m256i vl1_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 64u)),
                                            _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 64u)));
            __m256i vl0_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 32u)),
                                            _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 32u)));
#endif

            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
            __m512i vp32 = _mm512_dpbusd_epi32(v_zero, v_ones_u8, _mm512_max_epi8(vs8, v_zero));
            __m512i vd32 = _mm512_dpbusd_epi32(v_zero, v_ones_u8, _mm512_maskz_mov_epi8(0x00001FFFFFFFFFFFULL, vs8));
#else
            __m512i v_l1 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl1_8), v_sub_hi);
            __m512i v_l0 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl0_8), v_sub_hi);
#endif

            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));

#if !defined(__AVX512VBMI__) || !defined(__AVX512VNNI__)
            __m512i v_pos64 = _mm512_add_epi16(_mm512_max_epi16(v_l0, v_zero), _mm512_max_epi16(v_l1, v_zero));
            __m512i v_drp64 = _mm512_add_epi16(_mm512_maskz_mov_epi16(0x00001FFFu, v_l0), v_l1);
#endif

            __m512i v_m = _mm512_max_epi16(v_p, v_zero);
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
            v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
            v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));

            int32_t m_ub_64, drop64;
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
            __m256i vp_hi = _mm512_extracti64x4_epi64(vp32, 1);
            __m256i vd_hi = _mm512_extracti64x4_epi64(vd32, 1);
            hsum_pair_epi32_256(_mm256_add_epi32(_mm512_castsi512_si256(vp32), vp_hi),
                                _mm256_add_epi32(_mm512_castsi512_si256(vd32), vd_hi),
                                &m_ub_64, &drop64);
#else
            hsum_pair_epi16_512(v_pos64, v_drp64, v_ones, &m_ub_64, &drop64);
#endif

            __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_sub_epi16(v_m, v_xdrop16));
            int16_t m31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_m, 3), 7);

            score rightScore;
            uint32_t rightScanned;

            if (__builtin_expect(dropped != 0u, 1)) {
                int stop_k = __builtin_ctz((uint32_t)dropped);
                rightScanned = (uint32_t)stop_k + 1u;
                uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
                if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                    diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                }
                if (__builtin_expect(drop64 < -xDrop && m_ub_64 + (int32_t)m31 < hsp_s, 1)) {
                    continue;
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
                        runScore += msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
                        sc++;
                        if (runScore > rightScore) rightScore = runScore;
                    }
                    rightScanned = sc;
                }
                r_fast_done:;
                uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
                if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                    diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                }
            }

            score need_left = hsp_s - rightScore;
            if (__builtin_expect(need_left <= 0, 0)) goto emit_cand;
            if (drop64 < -xDrop && m_ub_64 < need_left) continue;
            if (m_ub_64 >= need_left) {
                int32_t pos0, drop0;
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
                hsum_pair_epi32_256(vp_hi, vd_hi, &pos0, &drop0);
#else
                hsum_pair_epi16_512(_mm512_max_epi16(v_l0, v_zero),
                                    _mm512_maskz_mov_epi16(0x00001FFFu, v_l0), v_ones, &pos0, &drop0);
#endif
                if (pos0 >= need_left) goto emit_cand;
                if (drop0 < -xDrop) continue;
                goto emit_cand;
            }

#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
            int32_t s_prev = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(v_zero, v_ones_u8, vs8));
#else
            int32_t s_prev = _mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_add_epi16(v_l0, v_l1), v_ones));
#endif
            int32_t s_18   = s_prev - drop64;
            int32_t m_lb   = s_18 > 0 ? s_18 : 0;
            if (s_prev > m_lb) m_lb = s_prev;
            if (s_prev < m_lb - xDrop) continue;
            int32_t m_ub   = m_ub_64;
            uint32_t sc    = 64u;
            while (sc + 32u <= max_left) {
                __m256i vl8  = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - sc - 32u)),
                                               _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - sc - 32u)));
                __m512i v_sc = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl8), v_sub_hi);
                int32_t pos_sum, tot_sum;
                hsum_pair_epi16_512(_mm512_max_epi16(v_sc, v_zero), v_sc, v_ones, &pos_sum, &tot_sum);
                int32_t c_ub = s_prev + pos_sum;
                if (c_ub > m_ub) {
                    m_ub = c_ub;
                    if (__builtin_expect(m_ub >= need_left, 0)) goto emit_cand;
                }
                s_prev += tot_sum;
                if (s_prev < m_lb - xDrop) goto next_hit;
                if (s_prev > m_lb) m_lb = s_prev;
                sc += 32u;
            }
            if (sc < max_left) {
                score runS = s_prev;
                while (sc < max_left && runS >= m_lb - xDrop) {
                    runS += msub64[t_cls[pos1 - 1u - sc] | q_cls[pos2 - 1u - sc]];
                    sc++;
                    if (runS > m_ub) {
                        m_ub = runS;
                        if (m_ub >= need_left) goto emit_cand;
                    }
                    if (runS > m_lb) m_lb = runS;
                }
            }
            goto next_hit;
        } else {
            // Boundary fallback (<0.1% of hits)
            score rightScore = 0;
            uint32_t rightScanned = 0;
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
                    runScore += msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
                    sc++;
                    if (runScore > rightScore) rightScore = runScore;
                }
                rightScanned = sc;
            }
            bnd_r_done:;
            uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
            if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
            }
            score need_left = hsp_s - rightScore;
            if (need_left <= 0) goto emit_cand;
            if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) continue;
            score runS = 0, bestS = 0;
            for (uint32_t lsc = 0; lsc < max_left && runS >= bestS - xDrop; lsc++) {
                runS += msub64[t_cls[pos1 - 1u - lsc] | q_cls[pos2 - 1u - lsc]];
                if (runS > bestS) {
                    bestS = runS;
                    if (bestS >= need_left) goto emit_cand;
                }
            }
            continue;
        }

    emit_cand:
        cand_buf[n_cand].pos1       = pos1;
        cand_buf[n_cand].pos2       = pos2;
        cand_buf[n_cand].stop_l_pos = stop_l_pos;
        cand_buf[n_cand].stop_r_pos = stop_r_pos;
        n_cand++;
        if (__builtin_expect(n_cand == HSP_CAND_BATCH, 0)) {
            h++;
            break;
        }
    next_hit:;
    }

    *cur_h = h;
    return n_cand;

#elif defined(__AVX2__)
    const score   xDrop   = g_xDrop;
    const score   hsp_s   = g_hspThresh.s;
    const int32_t max_sub = g_max_sub;
    const int16_t * restrict msub64 = g_msub64;

    const __m256i v_zero    = _mm256_setzero_si256();
    const __m256i v_xdrop16 = _mm256_set1_epi16((int16_t)xDrop);
    const __m128i v_bcast7  = _mm_set1_epi16(0x0F0E);
    int16_t sc_tmp[16] __attribute__((aligned(32)));
    int16_t m_tmp[16]  __attribute__((aligned(32)));

    uint32_t n_cand = 0;
    uint32_t h = *cur_h;

    for (; h < n_hits; h++) {
        uint32_t pos1 = sorted[h].pos1;
        uint32_t pos2 = pos2_base + (sorted[h].key >> 4);
        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & DIAG_HASH_MASK;

        uint64_t entry = diag_tab[hDiag];
        uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
        if (oldDiagEnd > pos2 - SEED_LEN) continue;

        int32_t  block2     = (int32_t)oldDiagEnd;
        uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
        uint32_t max_left   = pos1 - stop_l_pos;

        int32_t  rlim       = (int32_t)q_len + diag;
        uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
        uint32_t max_right  = stop_r_pos - pos1;

        score rightScore = 0;
        uint32_t rightScanned = 0;
        int32_t rel0 = 0;
        uint32_t sc = 0;
        while (sc + 16u <= max_right) {
            const u8 *tc = t_cls + pos1 + sc;
            const u8 *qc = q_cls + pos2 + sc;
            for (int k = 0; k < 16; k++) sc_tmp[k] = msub64[tc[k] | qc[k]];
            __m256i v_p = _mm256_load_si256((const __m256i *)sc_tmp);
            v_p = _mm256_adds_epi16(v_p, _mm256_bslli_epi128(v_p, 2));
            v_p = _mm256_adds_epi16(v_p, _mm256_bslli_epi128(v_p, 4));
            v_p = _mm256_adds_epi16(v_p, _mm256_bslli_epi128(v_p, 8));
            __m128i c7 = _mm_shuffle_epi8(_mm256_castsi256_si128(v_p), v_bcast7);
            v_p = _mm256_adds_epi16(v_p, _mm256_inserti128_si256(v_zero, c7, 1));
            v_p = _mm256_adds_epi16(v_p, _mm256_set1_epi16((int16_t)rel0));

            __m256i v_m = _mm256_max_epi16(v_p, v_zero);
            v_m = _mm256_max_epi16(v_m, _mm256_bslli_epi128(v_m, 2));
            v_m = _mm256_max_epi16(v_m, _mm256_bslli_epi128(v_m, 4));
            v_m = _mm256_max_epi16(v_m, _mm256_bslli_epi128(v_m, 8));
            __m128i m7 = _mm_shuffle_epi8(_mm256_castsi256_si128(v_m), v_bcast7);
            v_m = _mm256_max_epi16(v_m, _mm256_inserti128_si256(v_zero, m7, 1));

            uint32_t dr = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpgt_epi16(_mm256_subs_epi16(v_m, v_xdrop16), v_p));
            if (dr != 0u) {
                int stop_k = __builtin_ctz(dr) >> 1;
                _mm256_store_si256((__m256i *)m_tmp, v_m);
                rightScore += (score)m_tmp[stop_k];
                rightScanned = sc + (uint32_t)stop_k + 1u;
                goto avx2_r_done;
            }
            int16_t mb  = (int16_t)_mm256_extract_epi16(v_m, 15);
            int16_t p15 = (int16_t)_mm256_extract_epi16(v_p, 15);
            rightScore += (score)mb;
            rel0 = (int32_t)p15 - (int32_t)mb;
            sc += 16u;
        }
        {
            score runScore = rightScore + rel0;
            while (sc < max_right && runScore >= rightScore - xDrop) {
                runScore += msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
                sc++;
                if (runScore > rightScore) rightScore = runScore;
            }
            rightScanned = sc;
        }
        avx2_r_done:;
        uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
        if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
            diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
        }
        score need_left = hsp_s - rightScore;
        if (need_left <= 0) goto avx2_emit;
        if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) continue;
        score runS = 0, bestS = 0;
        for (uint32_t lsc = 0; lsc < max_left && runS >= bestS - xDrop; lsc++) {
            runS += msub64[t_cls[pos1 - 1u - lsc] | q_cls[pos2 - 1u - lsc]];
            if (runS > bestS) {
                bestS = runS;
                if (bestS >= need_left) goto avx2_emit;
            }
        }
        continue;

    avx2_emit:
        cand_buf[n_cand].pos1       = pos1;
        cand_buf[n_cand].pos2       = pos2;
        cand_buf[n_cand].stop_l_pos = stop_l_pos;
        cand_buf[n_cand].stop_r_pos = stop_r_pos;
        n_cand++;
        if (__builtin_expect(n_cand == HSP_CAND_BATCH, 0)) {
            h++;
            break;
        }
    }
    *cur_h = h;
    return n_cand;

#else
    const score   xDrop   = g_xDrop;
    const score   hsp_s   = g_hspThresh.s;
    const int32_t max_sub = g_max_sub;
    const int16_t * restrict msub64 = g_msub64;
    uint32_t n_cand = 0;
    uint32_t h = *cur_h;

    for (; h < n_hits; h++) {
        uint32_t pos1 = sorted[h].pos1;
        uint32_t pos2 = pos2_base + (sorted[h].key >> 4);
        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & DIAG_HASH_MASK;

        uint64_t entry = diag_tab[hDiag];
        uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
        if (oldDiagEnd > pos2 - SEED_LEN) continue;

        int32_t  block2     = (int32_t)oldDiagEnd;
        uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
        uint32_t max_left   = pos1 - stop_l_pos;
        int32_t  rlim       = (int32_t)q_len + diag;
        uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
        uint32_t max_right  = stop_r_pos - pos1;

        score rightScore = 0, runScore = 0;
        uint32_t sc = 0;
        while (sc < max_right && runScore >= rightScore - xDrop) {
            runScore += msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
            sc++;
            if (runScore > rightScore) rightScore = runScore;
        }
        uint32_t extent = (uint32_t)((int32_t)(pos1 + sc) - diag);
        if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
            diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
        }
        score need_left = hsp_s - rightScore;
        if (need_left <= 0) goto sc_emit;
        if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) continue;
        score runS = 0, bestS = 0;
        for (uint32_t lsc = 0; lsc < max_left && runS >= bestS - xDrop; lsc++) {
            runS += msub64[t_cls[pos1 - 1u - lsc] | q_cls[pos2 - 1u - lsc]];
            if (runS > bestS) {
                bestS = runS;
                if (bestS >= need_left) goto sc_emit;
            }
        }
        continue;

    sc_emit:
        cand_buf[n_cand].pos1       = pos1;
        cand_buf[n_cand].pos2       = pos2;
        cand_buf[n_cand].stop_l_pos = stop_l_pos;
        cand_buf[n_cand].stop_r_pos = stop_r_pos;
        n_cand++;
        if (__builtin_expect(n_cand == HSP_CAND_BATCH, 0)) {
            h++;
            break;
        }
    }
    *cur_h = h;
    return n_cand;
#endif
}

// Single-hit wrapper for direct mode (small windows)
static inline void process_seed_hit_direct(
    FastLastzCtx *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2
) {
    if (__builtin_expect(t_cls != NULL, 1)) {
        PackedHit ph = { 0u, pos1 };
        uint32_t cur = 0;
        if (__builtin_expect(run_xdrop_batch_leaf(ctx->diag_tab, ctx->cur_epoch, t_cls, t_len, q_cls, q_len, pos2, &ph, 1u, &cur, ctx->cand_buf) != 0u, 0)) {
            HspCand c = ctx->cand_buf[0];
            finalize_hsp_candidate(ctx, t_v, q_v, c.pos1, c.pos2, (int32_t)c.pos1 - (int32_t)c.pos2, c.stop_l_pos, c.stop_r_pos);
        }
    } else {
        process_seed_hit_scalar(ctx, t_v, t_len, q_v, q_len, pos1, pos2);
    }
}

// Adaptive L1d-resident fused LSD radix sort:
// - max_key < 2^18 (q_len < 16,384): 2-pass 9+9-bit (512 bins = 32 KiB < 48 KiB L1d!)
// - max_key >= 2^18: 8+8+8(+8)-bit (256 bins = 16 KiB L1d!)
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
    if (max_key < (1u << 18)) {
        uint32_t cnt0[512], cnt1[512];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 511u]++;
            cnt1[k >> 9]++;
        }
        PackedHit *src = a, *dst = b;
        uint32_t sum = 0;
        for (uint32_t i = 0; i < 512u; i++) { uint32_t c = cnt0[i]; cnt0[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt0[src[i].key & 511u]++] = src[i];
        { PackedHit *t = src; src = dst; dst = t; }
        if (cnt1[src[0].key >> 9] != n) {
            sum = 0;
            for (uint32_t i = 0; i < 512u; i++) { uint32_t c = cnt1[i]; cnt1[i] = sum; sum += c; }
            for (uint32_t i = 0; i < n; i++) dst[cnt1[src[i].key >> 9]++] = src[i];
            { PackedHit *t = src; src = dst; dst = t; }
        }
        return src;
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

// Multi-ISA direct search (for small windows)
static inline void probe_direct_seed(
    FastLastzCtx *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint64_t w, uint32_t pos2
) {
    uint32_t ry  = pext_ry12(w);
    uint32_t beg = ctx->ry_off[ry];
    uint32_t end = ctx->ry_off[ry + 1u];
    if (beg == end) return;

    uint16_t qag  = (uint16_t)pext_ag12(w);
    const uint16_t *ag_arr  = ctx->ag_arr;
    const uint32_t *pos_arr = ctx->pos_arr;
    uint32_t n_hits = 0;
    RawHit *hits = ctx->hit_buf;
    uint32_t j = beg;

#if defined(__AVX512BW__)
    const __m512i v_one16 = _mm512_set1_epi16(1);
    __m512i v_qag = _mm512_set1_epi16((short)qag);
    for (; j + 32u <= end; j += 32u) {
        __m512i v_t   = _mm512_loadu_si512((const void *)(ag_arr + j));
        __m512i v_xor = _mm512_xor_si512(v_t, v_qag);
        __mmask32 m   = _mm512_testn_epi16_mask(v_xor, _mm512_sub_epi16(v_xor, v_one16));
        if (__builtin_expect(m != 0, 0)) {
            uint32_t mm = (uint32_t)m;
            do {
                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                mm &= mm - 1u;
                uint32_t idx = j + lane;
                if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                    ctx->hit_cap *= 2u;
                    ctx->hit_buf = (RawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(RawHit));
                    hits = ctx->hit_buf;
                }
                hits[n_hits].xor_val = (uint16_t)(ag_arr[idx] ^ qag);
                hits[n_hits].pos1    = pos_arr[idx];
                n_hits++;
            } while (mm);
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
            do {
                uint32_t lane = (uint32_t)__builtin_ctz(mm);
                mm &= mm - 1u;
                uint32_t idx = j + lane;
                if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                    ctx->hit_cap *= 2u;
                    ctx->hit_buf = (RawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(RawHit));
                    hits = ctx->hit_buf;
                }
                hits[n_hits].xor_val = (uint16_t)(ag_arr[idx] ^ qag);
                hits[n_hits].pos1    = pos_arr[idx];
                n_hits++;
            } while (mm);
        }
    }
#elif defined(__AVX2__)
    const __m256i v_one16 = _mm256_set1_epi16(1);
    const __m256i v_zero  = _mm256_setzero_si256();
    __m256i v_qag = _mm256_set1_epi16((short)qag);
    for (; j + 16u <= end; j += 16u) {
        __m256i v_t   = _mm256_loadu_si256((const __m256i *)(ag_arr + j));
        __m256i v_xor = _mm256_xor_si256(v_t, v_qag);
        __m256i v_tst = _mm256_cmpeq_epi16(_mm256_and_si256(v_xor, _mm256_sub_epi16(v_xor, v_one16)), v_zero);
        uint32_t mb   = (uint32_t)_mm256_movemask_epi8(v_tst);
        while (mb) {
            uint32_t bit  = (uint32_t)__builtin_ctz(mb);
            uint32_t lane = bit >> 1;
            mb &= ~(3u << (lane << 1));
            uint32_t idx = j + lane;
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
    for (; j < end; j++) {
        uint16_t xv = (uint16_t)(ag_arr[j] ^ qag);
        if ((xv & (uint16_t)(xv - 1u)) == 0u) {
            if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                ctx->hit_cap *= 2u;
                ctx->hit_buf = (RawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(RawHit));
                hits = ctx->hit_buf;
            }
            hits[n_hits].xor_val = xv;
            hits[n_hits].pos1    = pos_arr[j];
            n_hits++;
        }
    }
#else
    for (; j < end; j++) {
        uint16_t xv = (uint16_t)(ag_arr[j] ^ qag);
        if ((xv & (uint16_t)(xv - 1u)) == 0u) {
            if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                ctx->hit_cap *= 2u;
                ctx->hit_buf = (RawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(RawHit));
                hits = ctx->hit_buf;
            }
            hits[n_hits].xor_val = xv;
            hits[n_hits].pos1    = pos_arr[j];
            n_hits++;
        }
    }
#endif

    if (n_hits == 0) return;

    if (__builtin_expect(n_hits == 1u, 1)) {
        process_seed_hit_direct(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[0].pos1, pos2);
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
            process_seed_hit_direct(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[a].pos1, pos2);
        }
    }
}

static void search_query_strand_direct(
    FastLastzCtx *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len
) {
    if (q_len < SEED_LEN) return;
    reset_diag_hash(ctx);

    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t i = 0;

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_u2b0  = _mm512_load_si512((const void *)(g_u2b_128 +  0));
    const __m512i v_u2b1  = _mm512_load_si512((const void *)(g_u2b_128 + 64));
    uint8_t bbuf[64] __attribute__((aligned(64)));

    for (; i + 64u <= q_len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(q_v + i));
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
                probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, i + k + 1u);
            }
            run += 64u;
        } else {
            uint64_t bm = (uint64_t)bad;
            for (uint32_t k = 0; k < 64u; k++) {
                if ((bm >> k) & 1ULL) {
                    run = 0; w = 0;
                    k += (uint32_t)__builtin_ctzll(~(bm >> k)) - 1u;
                } else {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    run++;
                    if (run >= SEED_LEN) {
                        probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, i + k + 1u);
                    }
                }
            }
        }
    }
#endif

    const s8 *u2b = upper_nuc_to_bits;
    for (; i < q_len; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0; w = 0; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= SEED_LEN) {
            probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, i + 1u);
        }
    }
}

// Dedicated Stage-2 join function for single-stream q_pk32 tiles (<= 65536 bp)
static __attribute__((noinline)) uint32_t s2_join_pk32(FastLastzCtx *ctx) {
    const uint32_t * restrict ry_off   = ctx->ry_off;
    const uint32_t * restrict q_ry_off = ctx->q_ry_off;
    const uint16_t * restrict ag_arr   = ctx->ag_arr;
    const uint32_t * restrict pos_arr  = ctx->pos_arr;
    const uint32_t * restrict q_pk32   = ctx->q_pk32;
    uint16_t * restrict ag_head16      = ctx->ag_head16;
    uint16_t * restrict ag_next16      = ctx->ag_next16;
    uint32_t * restrict ag_head32      = ctx->ag_head32;
    uint32_t * restrict ag_next32      = ctx->ag_next32;
    const uint64_t * restrict mask1b   = g_mask1bit;

#if defined(__AVX512BW__)
    const __m512i v_one16 = _mm512_set1_epi16(1);
#elif defined(__AVX2__)
    const __m256i v_one16_256 = _mm256_set1_epi16(1);
    const __m256i v_zero_256  = _mm256_setzero_si256();
#endif

    uint32_t   n_hits   = 0;
    PackedHit *hits     = ctx->hits_a;
    uint32_t   hits_cap = ctx->hits_cap;

    for (uint32_t ry = 0; ry < RY_BUCKETS; ry++) {
        uint32_t tbeg = ry_off[ry],   tend = ry_off[ry + 1u];
        uint32_t qbeg = q_ry_off[ry], qend = q_ry_off[ry + 1u];
        uint32_t tn = tend - tbeg;
        uint32_t qn = qend - qbeg;
        if (tn == 0u || qn == 0u) continue;

#if defined(__AVX512BW__)
        if (tn <= 32u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            uint32_t rem = tn - 0u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi + 1u < qend; qi += 2u) {
                uint32_t qpkA = q_pk32[qi];
                uint32_t qpkB = q_pk32[qi + 1u];
                uint16_t qagA = (uint16_t)(qpkA & 4095u);
                uint16_t qagB = (uint16_t)(qpkB & 4095u);
                __m512i v_qA  = _mm512_set1_epi16((short)qagA);
                __m512i v_qB  = _mm512_set1_epi16((short)qagB);
                __m512i vxA0 = _mm512_xor_si512(v_t0, v_qA);
                __m512i vxB0 = _mm512_xor_si512(v_t0, v_qB);
                __mmask32 mA0 = _mm512_mask_testn_epi16_mask(tm_last, vxA0, _mm512_sub_epi16(vxA0, v_one16));
                __mmask32 mB0 = _mm512_mask_testn_epi16_mask(tm_last, vxB0, _mm512_sub_epi16(vxB0, v_one16));
                if (__builtin_expect((mA0 | mB0) != 0u, 0)) {
                    if (__builtin_expect(n_hits + 64u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    if (mA0) {
                        uint32_t pos2_sh = (qpkA >> 8) & ~15u;
                        uint32_t mm = (uint32_t)mA0;
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctz(mm);
                            mm &= mm - 1u;
                            uint32_t idx = tbeg + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagA)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    }
                    if (mB0) {
                        uint32_t pos2_sh = (qpkB >> 8) & ~15u;
                        uint32_t mm = (uint32_t)mB0;
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctz(mm);
                            mm &= mm - 1u;
                            uint32_t idx = tbeg + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagB)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    }
                }
            }
            for (; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_mask_testn_epi16_mask(tm_last, vx0, _mm512_sub_epi16(vx0, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0;
                if (__builtin_expect(mm0 != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 32u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + lane;
                        hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    } while (mm0);
                }
            }
        } else if (tn <= 64u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            uint32_t rem = tn - 32u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi + 1u < qend; qi += 2u) {
                uint32_t qpkA = q_pk32[qi];
                uint32_t qpkB = q_pk32[qi + 1u];
                uint16_t qagA = (uint16_t)(qpkA & 4095u);
                uint16_t qagB = (uint16_t)(qpkB & 4095u);
                __m512i v_qA  = _mm512_set1_epi16((short)qagA);
                __m512i v_qB  = _mm512_set1_epi16((short)qagB);
                __m512i vxA0 = _mm512_xor_si512(v_t0, v_qA);
                __m512i vxB0 = _mm512_xor_si512(v_t0, v_qB);
                __mmask32 mA0 = _mm512_testn_epi16_mask(vxA0, _mm512_sub_epi16(vxA0, v_one16));
                __mmask32 mB0 = _mm512_testn_epi16_mask(vxB0, _mm512_sub_epi16(vxB0, v_one16));
                __m512i vxA1 = _mm512_xor_si512(v_t1, v_qA);
                __m512i vxB1 = _mm512_xor_si512(v_t1, v_qB);
                __mmask32 mA1 = _mm512_mask_testn_epi16_mask(tm_last, vxA1, _mm512_sub_epi16(vxA1, v_one16));
                __mmask32 mB1 = _mm512_mask_testn_epi16_mask(tm_last, vxB1, _mm512_sub_epi16(vxB1, v_one16));
                uint64_t mmA = (uint64_t)(uint32_t)mA0 | ((uint64_t)(uint32_t)mA1 << 32);
                uint64_t mmB = (uint64_t)(uint32_t)mB0 | ((uint64_t)(uint32_t)mB1 << 32);
                if (__builtin_expect((mmA | mmB) != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 128u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    if (mmA) {
                        uint32_t pos2_sh = (qpkA >> 8) & ~15u;
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mmA);
                            mmA &= mmA - 1ULL;
                            uint32_t idx = tbeg + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagA)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mmA);
                    }
                    if (mmB) {
                        uint32_t pos2_sh = (qpkB >> 8) & ~15u;
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mmB);
                            mmB &= mmB - 1ULL;
                            uint32_t idx = tbeg + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagB)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mmB);
                    }
                }
            }
            for (; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_testn_epi16_mask(vx0, _mm512_sub_epi16(vx0, v_one16));
                __m512i vx1 = _mm512_xor_si512(v_t1, v_qag);
                __mmask32 m1 = _mm512_mask_testn_epi16_mask(tm_last, vx1, _mm512_sub_epi16(vx1, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                if (__builtin_expect(mm0 != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 64u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t idx = tbeg + lane;
                        hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                        hits[n_hits].pos1 = pos_arr[idx];
                        n_hits++;
                    } while (mm0);
                }
            }
        } else if (tn <= 96u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i v_t2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            uint32_t rem = tn - 64u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi + 1u < qend; qi += 2u) {
                uint32_t qpkA = q_pk32[qi];
                uint32_t qpkB = q_pk32[qi + 1u];
                uint16_t qagA = (uint16_t)(qpkA & 4095u);
                uint16_t qagB = (uint16_t)(qpkB & 4095u);
                __m512i v_qA  = _mm512_set1_epi16((short)qagA);
                __m512i v_qB  = _mm512_set1_epi16((short)qagB);
                __m512i vxA0 = _mm512_xor_si512(v_t0, v_qA);
                __m512i vxB0 = _mm512_xor_si512(v_t0, v_qB);
                __mmask32 mA0 = _mm512_testn_epi16_mask(vxA0, _mm512_sub_epi16(vxA0, v_one16));
                __mmask32 mB0 = _mm512_testn_epi16_mask(vxB0, _mm512_sub_epi16(vxB0, v_one16));
                __m512i vxA1 = _mm512_xor_si512(v_t1, v_qA);
                __m512i vxB1 = _mm512_xor_si512(v_t1, v_qB);
                __mmask32 mA1 = _mm512_testn_epi16_mask(vxA1, _mm512_sub_epi16(vxA1, v_one16));
                __mmask32 mB1 = _mm512_testn_epi16_mask(vxB1, _mm512_sub_epi16(vxB1, v_one16));
                __m512i vxA2 = _mm512_xor_si512(v_t2, v_qA);
                __m512i vxB2 = _mm512_xor_si512(v_t2, v_qB);
                __mmask32 mA2 = _mm512_mask_testn_epi16_mask(tm_last, vxA2, _mm512_sub_epi16(vxA2, v_one16));
                __mmask32 mB2 = _mm512_mask_testn_epi16_mask(tm_last, vxB2, _mm512_sub_epi16(vxB2, v_one16));
                uint64_t mmA0 = (uint64_t)(uint32_t)mA0 | ((uint64_t)(uint32_t)mA1 << 32);
                uint64_t mmA1 = (uint64_t)(uint32_t)mA2 | 0ULL;
                uint64_t mmB0 = (uint64_t)(uint32_t)mB0 | ((uint64_t)(uint32_t)mB1 << 32);
                uint64_t mmB1 = (uint64_t)(uint32_t)mB2 | 0ULL;
                if ((mmA0 | mmA1 | mmB0 | mmB1) != 0ULL) {
                    if (__builtin_expect(n_hits + 192u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t nzA = (uint32_t)(mmA0 != 0ULL) | ((uint32_t)(mmA1 != 0ULL) << 1);
                    if (nzA) {
                        uint64_t mms[2] = { mmA0, mmA1 };
                        uint32_t pos2_sh = (qpkA >> 8) & ~15u;
                        do {
                            uint32_t g = (uint32_t)__builtin_ctz(nzA);
                            nzA &= nzA - 1u;
                            uint64_t mm = mms[g];
                            uint32_t base = tbeg + (g << 6);
                            do {
                                uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                                mm &= mm - 1ULL;
                                uint32_t idx = base + lane;
                                hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagA)));
                                hits[n_hits].pos1 = pos_arr[idx];
                                n_hits++;
                            } while (mm);
                        } while (nzA);
                    }
                    uint32_t nzB = (uint32_t)(mmB0 != 0ULL) | ((uint32_t)(mmB1 != 0ULL) << 1);
                    if (nzB) {
                        uint64_t mms[2] = { mmB0, mmB1 };
                        uint32_t pos2_sh = (qpkB >> 8) & ~15u;
                        do {
                            uint32_t g = (uint32_t)__builtin_ctz(nzB);
                            nzB &= nzB - 1u;
                            uint64_t mm = mms[g];
                            uint32_t base = tbeg + (g << 6);
                            do {
                                uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                                mm &= mm - 1ULL;
                                uint32_t idx = base + lane;
                                hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagB)));
                                hits[n_hits].pos1 = pos_arr[idx];
                                n_hits++;
                            } while (mm);
                        } while (nzB);
                    }
                }
            }
            for (; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
                __m512i v_qag = _mm512_set1_epi16((short)qag);
                __m512i vx0 = _mm512_xor_si512(v_t0, v_qag);
                __mmask32 m0 = _mm512_testn_epi16_mask(vx0, _mm512_sub_epi16(vx0, v_one16));
                __m512i vx1 = _mm512_xor_si512(v_t1, v_qag);
                __mmask32 m1 = _mm512_testn_epi16_mask(vx1, _mm512_sub_epi16(vx1, v_one16));
                __m512i vx2 = _mm512_xor_si512(v_t2, v_qag);
                __mmask32 m2 = _mm512_mask_testn_epi16_mask(tm_last, vx2, _mm512_sub_epi16(vx2, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2;
                uint32_t nz = ((uint32_t)(mm0 != 0ULL) << 0) | ((uint32_t)(mm1 != 0ULL) << 1);
                if (nz != 0u) {
                    if (__builtin_expect(n_hits + 96u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint64_t mms[2] = { mm0, mm1 };
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t g = (uint32_t)__builtin_ctz(nz);
                        nz &= nz - 1u;
                        uint64_t mm = mms[g];
                        uint32_t base = tbeg + (g << 6);
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                            mm &= mm - 1ULL;
                            uint32_t idx = base + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    } while (nz);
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
            for (; qi + 1u < qend; qi += 2u) {
                uint32_t qpkA = q_pk32[qi];
                uint32_t qpkB = q_pk32[qi + 1u];
                uint16_t qagA = (uint16_t)(qpkA & 4095u);
                uint16_t qagB = (uint16_t)(qpkB & 4095u);
                __m512i v_qA  = _mm512_set1_epi16((short)qagA);
                __m512i v_qB  = _mm512_set1_epi16((short)qagB);
                __m512i vxA0 = _mm512_xor_si512(v_t0, v_qA);
                __m512i vxB0 = _mm512_xor_si512(v_t0, v_qB);
                __mmask32 mA0 = _mm512_testn_epi16_mask(vxA0, _mm512_sub_epi16(vxA0, v_one16));
                __mmask32 mB0 = _mm512_testn_epi16_mask(vxB0, _mm512_sub_epi16(vxB0, v_one16));
                __m512i vxA1 = _mm512_xor_si512(v_t1, v_qA);
                __m512i vxB1 = _mm512_xor_si512(v_t1, v_qB);
                __mmask32 mA1 = _mm512_testn_epi16_mask(vxA1, _mm512_sub_epi16(vxA1, v_one16));
                __mmask32 mB1 = _mm512_testn_epi16_mask(vxB1, _mm512_sub_epi16(vxB1, v_one16));
                __m512i vxA2 = _mm512_xor_si512(v_t2, v_qA);
                __m512i vxB2 = _mm512_xor_si512(v_t2, v_qB);
                __mmask32 mA2 = _mm512_testn_epi16_mask(vxA2, _mm512_sub_epi16(vxA2, v_one16));
                __mmask32 mB2 = _mm512_testn_epi16_mask(vxB2, _mm512_sub_epi16(vxB2, v_one16));
                __m512i vxA3 = _mm512_xor_si512(v_t3, v_qA);
                __m512i vxB3 = _mm512_xor_si512(v_t3, v_qB);
                __mmask32 mA3 = _mm512_mask_testn_epi16_mask(tm_last, vxA3, _mm512_sub_epi16(vxA3, v_one16));
                __mmask32 mB3 = _mm512_mask_testn_epi16_mask(tm_last, vxB3, _mm512_sub_epi16(vxB3, v_one16));
                uint64_t mmA0 = (uint64_t)(uint32_t)mA0 | ((uint64_t)(uint32_t)mA1 << 32);
                uint64_t mmA1 = (uint64_t)(uint32_t)mA2 | ((uint64_t)(uint32_t)mA3 << 32);
                uint64_t mmB0 = (uint64_t)(uint32_t)mB0 | ((uint64_t)(uint32_t)mB1 << 32);
                uint64_t mmB1 = (uint64_t)(uint32_t)mB2 | ((uint64_t)(uint32_t)mB3 << 32);
                if ((mmA0 | mmA1 | mmB0 | mmB1) != 0ULL) {
                    if (__builtin_expect(n_hits + 256u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint32_t nzA = (uint32_t)(mmA0 != 0ULL) | ((uint32_t)(mmA1 != 0ULL) << 1);
                    if (nzA) {
                        uint64_t mms[2] = { mmA0, mmA1 };
                        uint32_t pos2_sh = (qpkA >> 8) & ~15u;
                        do {
                            uint32_t g = (uint32_t)__builtin_ctz(nzA);
                            nzA &= nzA - 1u;
                            uint64_t mm = mms[g];
                            uint32_t base = tbeg + (g << 6);
                            do {
                                uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                                mm &= mm - 1ULL;
                                uint32_t idx = base + lane;
                                hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagA)));
                                hits[n_hits].pos1 = pos_arr[idx];
                                n_hits++;
                            } while (mm);
                        } while (nzA);
                    }
                    uint32_t nzB = (uint32_t)(mmB0 != 0ULL) | ((uint32_t)(mmB1 != 0ULL) << 1);
                    if (nzB) {
                        uint64_t mms[2] = { mmB0, mmB1 };
                        uint32_t pos2_sh = (qpkB >> 8) & ~15u;
                        do {
                            uint32_t g = (uint32_t)__builtin_ctz(nzB);
                            nzB &= nzB - 1u;
                            uint64_t mm = mms[g];
                            uint32_t base = tbeg + (g << 6);
                            do {
                                uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                                mm &= mm - 1ULL;
                                uint32_t idx = base + lane;
                                hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qagB)));
                                hits[n_hits].pos1 = pos_arr[idx];
                                n_hits++;
                            } while (mm);
                        } while (nzB);
                    }
                }
            }
            for (; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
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
                uint32_t nz = ((uint32_t)(mm0 != 0ULL) << 0) | ((uint32_t)(mm1 != 0ULL) << 1);
                if (nz != 0u) {
                    if (__builtin_expect(n_hits + 128u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint64_t mms[2] = { mm0, mm1 };
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t g = (uint32_t)__builtin_ctz(nz);
                        nz &= nz - 1u;
                        uint64_t mm = mms[g];
                        uint32_t base = tbeg + (g << 6);
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                            mm &= mm - 1ULL;
                            uint32_t idx = base + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    } while (nz);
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
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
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
                uint32_t nz = ((uint32_t)(mm0 != 0ULL) << 0) | ((uint32_t)(mm1 != 0ULL) << 1) | ((uint32_t)(mm2 != 0ULL) << 2);
                if (nz != 0u) {
                    if (__builtin_expect(n_hits + 160u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint64_t mms[3] = { mm0, mm1, mm2 };
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t g = (uint32_t)__builtin_ctz(nz);
                        nz &= nz - 1u;
                        uint64_t mm = mms[g];
                        uint32_t base = tbeg + (g << 6);
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                            mm &= mm - 1ULL;
                            uint32_t idx = base + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    } while (nz);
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
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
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
                uint32_t nz = ((uint32_t)(mm0 != 0ULL) << 0) | ((uint32_t)(mm1 != 0ULL) << 1) | ((uint32_t)(mm2 != 0ULL) << 2);
                if (nz != 0u) {
                    if (__builtin_expect(n_hits + 192u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint64_t mms[3] = { mm0, mm1, mm2 };
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t g = (uint32_t)__builtin_ctz(nz);
                        nz &= nz - 1u;
                        uint64_t mm = mms[g];
                        uint32_t base = tbeg + (g << 6);
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                            mm &= mm - 1ULL;
                            uint32_t idx = base + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    } while (nz);
                }
            }
        } else if (tn <= 224u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i v_t2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            __m512i v_t3 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 96u));
            __m512i v_t4 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 128u));
            __m512i v_t5 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 160u));
            __m512i v_t6 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 192u));
            uint32_t rem = tn - 192u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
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
                __mmask32 m5 = _mm512_testn_epi16_mask(vx5, _mm512_sub_epi16(vx5, v_one16));
                __m512i vx6 = _mm512_xor_si512(v_t6, v_qag);
                __mmask32 m6 = _mm512_mask_testn_epi16_mask(tm_last, vx6, _mm512_sub_epi16(vx6, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32);
                uint64_t mm2 = (uint64_t)(uint32_t)m4 | ((uint64_t)(uint32_t)m5 << 32);
                uint64_t mm3 = (uint64_t)(uint32_t)m6;
                uint32_t nz = ((uint32_t)(mm0 != 0ULL) << 0) | ((uint32_t)(mm1 != 0ULL) << 1) | ((uint32_t)(mm2 != 0ULL) << 2) | ((uint32_t)(mm3 != 0ULL) << 3);
                if (nz != 0u) {
                    if (__builtin_expect(n_hits + 224u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint64_t mms[4] = { mm0, mm1, mm2, mm3 };
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t g = (uint32_t)__builtin_ctz(nz);
                        nz &= nz - 1u;
                        uint64_t mm = mms[g];
                        uint32_t base = tbeg + (g << 6);
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                            mm &= mm - 1ULL;
                            uint32_t idx = base + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    } while (nz);
                }
            }
        } else if (tn <= 256u) {
            __m512i v_t0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 0u));
            __m512i v_t1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i v_t2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            __m512i v_t3 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 96u));
            __m512i v_t4 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 128u));
            __m512i v_t5 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 160u));
            __m512i v_t6 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 192u));
            __m512i v_t7 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 224u));
            uint32_t rem = tn - 224u;
            __mmask32 tm_last = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            uint32_t qi = qbeg;
            for (; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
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
                __mmask32 m5 = _mm512_testn_epi16_mask(vx5, _mm512_sub_epi16(vx5, v_one16));
                __m512i vx6 = _mm512_xor_si512(v_t6, v_qag);
                __mmask32 m6 = _mm512_testn_epi16_mask(vx6, _mm512_sub_epi16(vx6, v_one16));
                __m512i vx7 = _mm512_xor_si512(v_t7, v_qag);
                __mmask32 m7 = _mm512_mask_testn_epi16_mask(tm_last, vx7, _mm512_sub_epi16(vx7, v_one16));
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32);
                uint64_t mm2 = (uint64_t)(uint32_t)m4 | ((uint64_t)(uint32_t)m5 << 32);
                uint64_t mm3 = (uint64_t)(uint32_t)m6 | ((uint64_t)(uint32_t)m7 << 32);
                uint32_t nz = ((uint32_t)(mm0 != 0ULL) << 0) | ((uint32_t)(mm1 != 0ULL) << 1) | ((uint32_t)(mm2 != 0ULL) << 2) | ((uint32_t)(mm3 != 0ULL) << 3);
                if (nz != 0u) {
                    if (__builtin_expect(n_hits + 256u > hits_cap, 0)) {
                        ensure_hits_cap(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    uint64_t mms[4] = { mm0, mm1, mm2, mm3 };
                    uint32_t pos2_sh = (qpk >> 8) & ~15u;
                    do {
                        uint32_t g = (uint32_t)__builtin_ctz(nz);
                        nz &= nz - 1u;
                        uint64_t mm = mms[g];
                        uint32_t base = tbeg + (g << 6);
                        do {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                            mm &= mm - 1ULL;
                            uint32_t idx = base + lane;
                            hits[n_hits].key  = pos2_sh | (32u - _lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        } while (mm);
                    } while (nz);
                }
            }
        } else
#elif defined(__AVX2__)
        if (tn <= 64u) {
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & 4095u);
                uint32_t pos2_sh = (qpk >> 8) & ~15u;
                __m256i v_qag = _mm256_set1_epi16((short)qag);
                uint32_t j = tbeg;
                for (; j + 16u <= tend; j += 16u) {
                    __m256i vt = _mm256_loadu_si256((const __m256i *)(ag_arr + j));
                    __m256i vx = _mm256_xor_si256(vt, v_qag);
                    uint32_t mb = (uint32_t)_mm256_movemask_epi8(
                        _mm256_cmpeq_epi16(_mm256_and_si256(vx, _mm256_sub_epi16(vx, v_one16_256)), v_zero_256));
                    if (mb) {
                        if (__builtin_expect(n_hits + 16u > hits_cap, 0)) {
                            ensure_hits_cap(ctx, n_hits + 4096u);
                            hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                        }
                        while (mb) {
                            uint32_t lane = (uint32_t)__builtin_ctz(mb) >> 1;
                            mb &= ~(3u << (lane << 1));
                            uint32_t idx = j + lane;
                            hits[n_hits].key  = pos2_sh | (32u - lzcnt32_safe((uint32_t)(ag_arr[idx] ^ qag)));
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        }
                    }
                }
                for (; j < tend; j++) {
                    uint32_t xv = (uint32_t)(ag_arr[j] ^ qag);
                    if ((xv & (xv - 1u)) == 0u) {
                        if (__builtin_expect(n_hits + 4u > hits_cap, 0)) {
                            ensure_hits_cap(ctx, n_hits + 4096u);
                            hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                        }
                        hits[n_hits].key  = pos2_sh | (32u - lzcnt32_safe(xv));
                        hits[n_hits].pos1 = pos_arr[j];
                        n_hits++;
                    }
                }
            }
        } else
#else
        if (tn <= 24u) {
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint32_t qag = qpk & 4095u;
                uint32_t pos2_sh = (qpk >> 8) & ~15u;
                for (uint32_t j = tbeg; j < tend; j++) {
                    uint32_t xv = (uint32_t)ag_arr[j] ^ qag;
                    if ((xv & (xv - 1u)) == 0u) {
                        if (__builtin_expect(n_hits + 4u > hits_cap, 0)) {
                            ensure_hits_cap(ctx, n_hits + 4096u);
                            hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                        }
                        hits[n_hits].key  = pos2_sh | (32u - lzcnt32_safe(xv));
                        hits[n_hits].pos1 = pos_arr[j];
                        n_hits++;
                    }
                }
            }
        } else
#endif
        if (__builtin_expect(tn < 65535u, 1)) {
            uint64_t bm[64] __attribute__((aligned(64)));
            memset(bm, 0, sizeof(bm));

            const uint16_t *t_ag_b  = ag_arr + tbeg;
            const uint32_t *t_pos_b = pos_arr + tbeg;
            for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                uint32_t ag = t_ag_b[k];
                bm[ag >> 6] |= 1ULL << (ag & 63u);
                ag_next16[k] = ag_head16[ag];
                ag_head16[ag] = (uint16_t)k;
            }

            // Note: tn >= 257 here, so hit rate per query is >57%! Skip bm_any coin-flip branch!
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint32_t qag = qpk & 4095u;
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
                uint32_t pos2_sh = (qpk >> 8) & ~15u;
                while (m_lo) {
                    uint32_t t_lo = (uint32_t)__builtin_ctzll(m_lo);
                    m_lo &= m_lo - 1ULL;
                    uint32_t t_ag = (hi << 6) | t_lo;
                    uint32_t key  = pos2_sh | (32u - lzcnt32_safe(t_lo ^ lo));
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
            for (uint32_t k = 0; k < tn; k++) ag_head16[t_ag_b[k]] = 0xFFFFu;
        } else {
            uint64_t bm[64] __attribute__((aligned(64)));
            memset(bm, 0, sizeof(bm));
            const uint16_t *t_ag_b  = ag_arr + tbeg;
            const uint32_t *t_pos_b = pos_arr + tbeg;
            for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                uint32_t ag = t_ag_b[k];
                bm[ag >> 6] |= 1ULL << (ag & 63u);
                ag_next32[k] = ag_head32[ag];
                ag_head32[ag] = (uint32_t)k;
            }
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint32_t qag = qpk & 4095u;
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
                uint32_t pos2_sh = (qpk >> 8) & ~15u;
                while (m_lo) {
                    uint32_t t_lo = (uint32_t)__builtin_ctzll(m_lo);
                    m_lo &= m_lo - 1ULL;
                    uint32_t t_ag = (hi << 6) | t_lo;
                    uint32_t key  = pos2_sh | (32u - lzcnt32_safe(t_lo ^ lo));
                    for (uint32_t idx = ag_head32[t_ag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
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
    return n_hits;
}

// Bounded-memory L1/L2 query-tiled Stage-2 join + 2-pass 9+9-bit radix sort + SIMD X-drop
static void search_query_strand_l1join(
    FastLastzCtx *ctx, uint32_t n_t_seeds,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len
) {
    if (q_len < SEED_LEN) return;
    reset_diag_hash(ctx);

    uint32_t tile_sz = (n_t_seeds >= 131072u) ? 16384u : 65536u;
    if (ctx->q_seed_cap < tile_sz + 64u) {
        uint32_t nc = tile_sz + 64u;
        free(ctx->q_tmp_pack); free(ctx->q_pk32);
        ctx->q_tmp_pack = (uint64_t *)aligned_alloc64((size_t)nc * sizeof(uint64_t));
        ctx->q_pk32     = (uint32_t *)aligned_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->q_seed_cap = nc;
    }

    for (uint32_t tile_beg = 0; tile_beg < q_len; tile_beg += tile_sz) {
        uint32_t tile_end = (tile_beg + tile_sz < q_len) ? (tile_beg + tile_sz) : q_len;
        if (tile_end < SEED_LEN) continue;
        uint32_t pos2_base = tile_beg + 1u;

        uint32_t n_q = extract_seeds_packed_range(q_v, tile_beg, tile_end, pos2_base,
                                                  ctx->q_tmp_pack, ctx->q_ry_cur);
        if (n_q == 0u) continue;

        scatter_ry12_pk32(ctx->q_tmp_pack, n_q, ctx->q_ry_off, ctx->q_ry_cur, ctx->q_pk32);
        uint32_t n_hits = s2_join_pk32(ctx);
        if (n_hits == 0u) continue;

        uint32_t max_key = ((tile_end - pos2_base) << 4) | 12u;
        PackedHit *sorted = radix_sort_hits(ctx->hits_a, ctx->hits_b, n_hits, max_key);

        if (__builtin_expect(t_cls != NULL, 1)) {
            uint32_t cur_h = 0;
            while (cur_h < n_hits) {
                uint32_t nc = run_xdrop_batch_leaf(
                    ctx->diag_tab, ctx->cur_epoch,
                    t_cls, t_len, q_cls, q_len, pos2_base,
                    sorted, n_hits, &cur_h, ctx->cand_buf);
                for (uint32_t c = 0; c < nc; c++) {
                    HspCand hc = ctx->cand_buf[c];
                    finalize_hsp_candidate(ctx, t_v, q_v,
                                           hc.pos1, hc.pos2,
                                           (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                           hc.stop_l_pos, hc.stop_r_pos);
                }
            }
        } else {
            for (uint32_t h = 0; h < n_hits; h++) {
                process_seed_hit_scalar(ctx, t_v, t_len, q_v, q_len,
                                        sorted[h].pos1, pos2_base + (sorted[h].key >> 4));
            }
        }
    }
}

static void search_query_strand(
    FastLastzCtx *ctx, uint32_t n_seeds,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len
) {
    if (n_seeds >= 16384u && q_len >= 4096u) {
        search_query_strand_l1join(ctx, n_seeds, t_v, t_cls, t_len, q_v, q_cls, q_len);
    } else {
        search_query_strand_direct(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len);
    }
}

// Multi-ISA copy_reverse_u8 and copy_revcomp_u8
static void copy_reverse_u8(u8 *dst, const u8 *src, uint32_t len) {
    uint32_t i = 0;
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    static const uint8_t rev_idx[64] __attribute__((aligned(64))) = {
        63,62,61,60,59,58,57,56, 55,54,53,52,51,50,49,48,
        47,46,45,44,43,42,41,40, 39,38,37,36,35,34,33,32,
        31,30,29,28,27,26,25,24, 23,22,21,20,19,18,17,16,
        15,14,13,12,11,10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0
    };
    const __m512i v_rev = _mm512_load_si512((const void *)rev_idx);
    for (; i + 64u <= len; i += 64u) {
        __m512i v = _mm512_loadu_si512((const void *)(src + len - 64u - i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_permutexvar_epi8(v_rev, v));
    }
#elif defined(__AVX2__)
    const __m256i v_rev16 = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    for (; i + 32u <= len; i += 32u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + len - 32u - i));
        v = _mm256_shuffle_epi8(v, v_rev16);
        v = _mm256_permute2x128_si256(v, v, 0x01);
        _mm256_storeu_si256((__m256i *)(dst + i), v);
    }
#endif
    for (; i < len; i++) dst[i] = src[len - 1u - i];
    dst[len] = 0;
}

static void copy_revcomp_u8(u8 *dst, const u8 *src, uint32_t len) {
    uint32_t i = 0;
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    static const uint8_t rev_idx[64] __attribute__((aligned(64))) = {
        63,62,61,60,59,58,57,56, 55,54,53,52,51,50,49,48,
        47,46,45,44,43,42,41,40, 39,38,37,36,35,34,33,32,
        31,30,29,28,27,26,25,24, 23,22,21,20,19,18,17,16,
        15,14,13,12,11,10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0
    };
    const __m512i v_rev   = _mm512_load_si512((const void *)rev_idx);
    const __m512i v_cmp0  = _mm512_load_si512((const void *)(g_comp_128 +  0));
    const __m512i v_cmp1  = _mm512_load_si512((const void *)(g_comp_128 + 64));
    for (; i + 64u <= len; i += 64u) {
        __m512i v  = _mm512_loadu_si512((const void *)(src + len - 64u - i));
        __m512i vr = _mm512_permutexvar_epi8(v_rev, v);
        if (__builtin_expect(_mm512_movepi8_mask(vr) == 0ULL, 1)) {
            _mm512_storeu_si512((void *)(dst + i), _mm512_permutex2var_epi8(v_cmp0, vr, v_cmp1));
        } else {
            for (uint32_t k = 0; k < 64u; k++) dst[i + k] = nuc_to_complement[src[len - 1u - i - k]];
        }
    }
#endif
    for (; i < len; i++) dst[i] = nuc_to_complement[src[len - 1u - i]];
    dst[len] = 0;
}

static inline char *paf_put_u32(char *p, uint32_t v) {
    char tmp[12];
    int n = 0;
    do {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v != 0u);
    while (n > 0) *p++ = tmp[--n];
    return p;
}

static inline char *paf_put_i32(char *p, int32_t v) {
    uint32_t uv;
    if (v < 0) {
        *p++ = '-';
        uv = 0u - (uint32_t)v;
    } else {
        uv = (uint32_t)v;
    }
    return paf_put_u32(p, uv);
}

// Single-pass direct PAF:wfmash formatter (computes idNumer + conDenom + cg:Z: in 1 pass, zero stdio!)
static int append_paf_wfmash_direct(
    FastLastzCtx *ctx,
    alignel *alignList,
    const seq *target, const seq *query,
    uint32_t q_full_len, uint32_t q_beg,
    uint32_t t_full_len, uint32_t t_beg,
    FastOutBuf *out
) {
    const char *t_name = (target->shortHeader && target->shortHeader[0]) ? target->shortHeader : "seq1";
    const char *q_name = (query->shortHeader  && query->shortHeader[0])  ? query->shortHeader  : "seq2";
    const size_t tn_len = strlen(t_name);
    const size_t qn_len = strlen(q_name);
    const char strand2  = ((query->revCompFlags & rcf_rev) == 0) ? '+' : '-';
    const s8 * restrict n2b = nuc_to_bits;

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_n2b0 = _mm512_load_si512((const void *)(g_n2b_128 +  0));
    const __m512i v_n2b1 = _mm512_load_si512((const void *)(g_n2b_128 + 64));
    const __m512i v_x80  = _mm512_set1_epi8((char)0x80);
#endif

    int n_out = 0;
    for (alignel *a = alignList; a != NULL; a = a->next) {
        n_out++;
        uint32_t b1_0   = a->beg1 - 1u;
        uint32_t e1_0   = a->end1;
        uint32_t b2_0   = a->beg2 - 1u;
        uint32_t e2_0   = a->end2;
        uint32_t height = e1_0 - b1_0;
        uint32_t width  = e2_0 - b2_0;

        size_t need_cg = 2u * (size_t)(height + width) + 64u;
        if (__builtin_expect(need_cg > ctx->cigar_cap, 0)) {
            size_t nc = ctx->cigar_cap * 2u;
            while (nc < need_cg) nc *= 2u;
            free(ctx->cigar_buf);
            ctx->cigar_buf = (char *)aligned_alloc64(nc);
            ctx->cigar_cap = nc;
        }

        char *cg = ctx->cigar_buf;
        const u8 *s1 = target->v + b1_0;
        const u8 *s2 = query->v  + b2_0;

        uint32_t idNumer  = 0;
        uint32_t sub_cols = 0;
        u32      opIx     = 0;
        unspos   i = 0, j = 0;

        while (i < height || j < width) {
            unspos run = edit_script_run_of_subs(a->script, &opIx);
            if (run > 0) {
                sub_cols += run;
                const u8 *p1 = s1 + i;
                const u8 *p2 = s2 + j;
                int      runIsMm = 0;
                uint32_t runLen  = 0;
                uint32_t ix      = 0;

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
                for (; ix + 64u <= run; ix += 64u) {
                    __m512i vs1 = _mm512_loadu_si512((const void *)(p1 + ix));
                    __m512i vs2 = _mm512_loadu_si512((const void *)(p2 + ix));
                    __m512i vb1 = _mm512_permutex2var_epi8(v_n2b0, vs1, v_n2b1);
                    __m512i vb2 = _mm512_permutex2var_epi8(v_n2b0, vs2, v_n2b1);
                    __mmask64 valid12 = _mm512_testn_epi8_mask(
                        _mm512_or_si512(vb1, _mm512_or_si512(vs1, vs2)), v_x80);
                    uint64_t m = (uint64_t)_mm512_mask_cmpeq_epi8_mask(valid12, vb1, vb2);
                    idNumer += (uint32_t)_mm_popcnt_u64(m);

                    uint64_t diff0 = runIsMm ? m : ~m;
                    if (diff0 == 0ULL) {
                        runLen += 64u;
                        continue;
                    }
                    uint32_t pos = 0;
                    while (pos < 64u) {
                        uint32_t rem = 64u - pos;
                        uint64_t cur_diff = runIsMm ? (m >> pos) : (~m >> pos);
                        if (rem < 64u) cur_diff &= (1ULL << rem) - 1ULL;
                        if (cur_diff == 0ULL) {
                            runLen += rem;
                            break;
                        }
                        uint32_t step = (uint32_t)__builtin_ctzll(cur_diff);
                        runLen += step;
                        if (runLen > 0u) {
                            cg = paf_put_u32(cg, runLen);
                            *cg++ = runIsMm ? 'X' : '=';
                        }
                        runIsMm = !runIsMm;
                        runLen  = 1u;
                        pos    += step + 1u;
                    }
                }
#endif
                for (; ix < run; ix++) {
                    s8 b1 = n2b[p1[ix]];
                    s8 b2 = n2b[p2[ix]];
                    if (b1 == b2 && b1 >= 0) {
                        idNumer++;
                        if (!runIsMm) { runLen++; continue; }
                        if (runLen > 0u) {
                            cg = paf_put_u32(cg, runLen);
                            *cg++ = 'X';
                        }
                        runIsMm = 0;
                        runLen  = 1u;
                    } else {
                        if (runIsMm) { runLen++; continue; }
                        if (runLen > 0u) {
                            cg = paf_put_u32(cg, runLen);
                            *cg++ = '=';
                        }
                        runIsMm = 1;
                        runLen  = 1u;
                    }
                }
                if (runLen > 0u) {
                    cg = paf_put_u32(cg, runLen);
                    *cg++ = runIsMm ? 'X' : '=';
                }
                i += run;
                j += run;
            }

            if (i < height || j < width) {
                unspos prevI = i, prevJ = j;
                edit_script_indel_len(a->script, &opIx, &i, &j);
                if (i > prevI) {
                    cg = paf_put_u32(cg, i - prevI);
                    *cg++ = 'D';
                }
                if (j > prevJ) {
                    cg = paf_put_u32(cg, j - prevJ);
                    *cg++ = 'I';
                }
            }
        }

        size_t cg_len = (size_t)(cg - ctx->cigar_buf);
        uint32_t conDenom = (sub_cols == 0u) ? 0u : (height + width - sub_cols);
        uint32_t qs = (strand2 == '+') ? (q_beg + b2_0) : (q_beg + (query->len - e2_0));
        uint32_t qe = (strand2 == '+') ? (q_beg + e2_0) : (q_beg + (query->len - b2_0));
        uint32_t ts = t_beg + b1_0;
        uint32_t te = t_beg + e1_0;

        fast_outbuf_ensure(out, qn_len + tn_len + cg_len + 160u);
        char *dst = out->data + out->len;
        memcpy(dst, q_name, qn_len); dst += qn_len;
        *dst++ = '\t'; dst = paf_put_u32(dst, q_full_len);
        *dst++ = '\t'; dst = paf_put_u32(dst, qs);
        *dst++ = '\t'; dst = paf_put_u32(dst, qe);
        *dst++ = '\t'; *dst++ = strand2;
        *dst++ = '\t'; memcpy(dst, t_name, tn_len); dst += tn_len;
        *dst++ = '\t'; dst = paf_put_u32(dst, t_full_len);
        *dst++ = '\t'; dst = paf_put_u32(dst, ts);
        *dst++ = '\t'; dst = paf_put_u32(dst, te);
        *dst++ = '\t'; dst = paf_put_u32(dst, idNumer);
        *dst++ = '\t'; dst = paf_put_u32(dst, conDenom);
        memcpy(dst, "\t255\tAS:i:", 10); dst += 10;
        dst = paf_put_i32(dst, (int32_t)a->s);
        memcpy(dst, "\tcg:Z:", 6); dst += 6;
        memcpy(dst, ctx->cigar_buf, cg_len); dst += cg_len;
        if (__builtin_expect((a->hspId & NEURAL_RESCUE_HSP_FLAG) != 0ULL, 0)) {
            memcpy(dst, "\tnr:i:1", 7);
            dst += 7;
        }
        *dst++ = '\n';
        out->len = (size_t)(dst - out->data);
    }
    return n_out;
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

    if (__builtin_expect(g_neural_cfg.enabled != 0, 0)) {
        double tn0 = collect_timing ? now_sec() : 0.0;
        if (!ctx->neural_ctx) ctx->neural_ctx = fast_neural_ctx_create();
        int is_minus = ((query->revCompFlags & rcf_rev) != 0);
        int allow_lead  = (t_beg > 0u) && (is_minus ? (q_beg + query->len < q_full_len) : (q_beg > 0u));
        int allow_trail = (t_beg + target->len < t_full_len) && (is_minus ? (q_beg > 0u) : (q_beg + query->len < q_full_len));
        uint64_t nr_cnt = 0ULL;
        alignList = fast_neural_rescue_weave_align_list(
            ctx->neural_ctx, &g_neural_cfg, alignList,
            target->v, target->len, query->v, query->len,
            1, allow_lead, allow_trail, 1, NULL, &nr_cnt
        );
        ctx->stats.n_neural_rescued += nr_cnt;
        if (collect_timing) ctx->stats.neural_s += now_sec() - tn0;
    }

    double to0 = collect_timing ? now_sec() : 0.0;
    int n_out = append_paf_wfmash_direct(ctx, alignList, target, query,
                                         q_full_len, q_beg, t_full_len, t_beg, out);
    free_align_list(alignList);
    if (collect_timing) ctx->stats.output_s += now_sec() - to0;

    ctx->stats.n_aligns += (uint64_t)n_out;
    return n_out;
}

int fast_lastz_align_pair_strand(
    FastLastzCtx *ctx,
    const char *t_name, uint32_t t_full_len, uint32_t t_beg, const char *t_seq, uint32_t t_len,
    const char *q_name, uint32_t q_full_len, uint32_t q_beg, const char *q_seq, uint32_t q_len,
    FastOutBuf *out,
    int collect_timing,
    int strand_mode
) {
    if (strand_mode != 2) ctx->stats.n_intervals++;
    if (t_len < SEED_LEN || q_len < SEED_LEN) return 0;

    double t0 = collect_timing ? now_sec() : 0.0;
    ensure_u8_pair(&ctx->t_buf, &ctx->t_cls, &ctx->t_cap, t_len + 128u);
    ensure_u8_pair(&ctx->t_rev, NULL, &ctx->t_rev_cap, t_len + 128u);
    ensure_u8_pair(&ctx->q_fwd, &ctx->q_cls, &ctx->q_cap, q_len + 128u);
    if (strand_mode != 1) ensure_u8_pair(&ctx->q_rc, NULL, &ctx->q_rc_cap, q_len + 128u);
    ensure_u8_pair(&ctx->q_rev, NULL, &ctx->q_rev_cap, q_len + 128u);

    memcpy(ctx->t_buf, t_seq, t_len);
    ctx->t_buf[t_len] = 0;
    memcpy(ctx->q_fwd, q_seq, q_len);
    ctx->q_fwd[q_len] = 0;
    if (collect_timing) ctx->stats.prep_s += now_sec() - t0;

    double t1 = collect_timing ? now_sec() : 0.0;
    uint32_t n_seeds = build_ry12_index(ctx, ctx->t_buf, t_len);
    if (collect_timing) ctx->stats.postab_s += now_sec() - t1;
    if (n_seeds == 0 && __builtin_expect(g_neural_cfg.enabled == 0, 1)) return 0;

    double t1b = collect_timing ? now_sec() : 0.0;
    int t_cls_ok = 0, q_cls_ok = 0;
    if (n_seeds > 0 && g_xdrop16_safe) {
        t_cls_ok = encode_mcls(ctx->t_cls, ctx->t_buf, t_len, g_mcls_t);
        q_cls_ok = encode_mcls(ctx->q_cls, ctx->q_fwd, q_len, g_mcls_q);
    }
    if (collect_timing) ctx->stats.prep_s += now_sec() - t1b;

    seq target, query;
    init_light_seq(&target, ctx->t_buf, t_len, t_name, rcf_forward);
    int t_rev_ready = 0;
    int total_aligns = 0;

    if (n_seeds > 0 && strand_mode != 2) {
        init_light_seq(&query, ctx->q_fwd, q_len, q_name, rcf_forward);
        empty_segment_table(ctx->anchors);

        double t2 = collect_timing ? now_sec() : 0.0;
        search_query_strand(ctx, n_seeds, ctx->t_buf, (t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL, t_len, ctx->q_fwd, ctx->q_cls, q_len);
        if (collect_timing) ctx->stats.seed_s += now_sec() - t2;

        total_aligns += run_gapped_and_emit(ctx, &target, &t_rev_ready, &query,
                                            q_full_len, q_beg, t_full_len, t_beg, out, collect_timing);
    }

    if (n_seeds > 0 && strand_mode != 1) {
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
    }

    // Stage-2 full micro-gap rescue when Stage-1 found 0 alignments inside an interior alngap interval
    // (restricted to strand_mode == 0 so >=64Mcell split-strand antisense tasks never fire blind rescue)
    if (__builtin_expect(g_neural_cfg.enabled != 0 && total_aligns == 0 && strand_mode == 0, 0)) {
        if (t_beg > 0u && (t_beg + t_len < t_full_len) &&
            q_beg > 0u && (q_beg + q_len < q_full_len) &&
            t_len >= g_neural_cfg.min_gap_bp && t_len <= g_neural_cfg.max_gap_bp &&
            q_len >= g_neural_cfg.min_gap_bp && q_len <= g_neural_cfg.max_gap_bp)
        {
            double tn0 = collect_timing ? now_sec() : 0.0;
            if (!ctx->neural_ctx) ctx->neural_ctx = fast_neural_ctx_create();
            alignel *al_plus = NULL, *al_minus = NULL;
            uint32_t cnt_p = 0u, cnt_m = 0u;
            int64_t  sum_p = 0,  sum_m = 0;

            int t_encoded = 0;
            if (strand_mode != 2) {
                if (memchr(ctx->t_buf, '\0', t_len) == NULL) {
                    al_plus = fast_neural_rescue_gap_ex(
                        ctx->neural_ctx, &g_neural_cfg,
                        ctx->t_buf, t_len, 0u,
                        ctx->q_fwd, q_len, 0u,
                        ctx->t_buf, ctx->q_fwd, 0, &cnt_p
                    );
                    t_encoded = 1;
                    for (alignel *a = al_plus; a != NULL; a = a->next) sum_p += a->s;
                }
            }
            if (al_plus == NULL && strand_mode != 1) {
                if (n_seeds == 0) copy_revcomp_u8(ctx->q_rc, ctx->q_fwd, q_len);
                al_minus = fast_neural_rescue_gap_ex(
                    ctx->neural_ctx, &g_neural_cfg,
                    ctx->t_buf, t_len, 0u,
                    ctx->q_rc,  q_len, 0u,
                    ctx->t_buf, ctx->q_rc, t_encoded, &cnt_m
                );
                for (alignel *a = al_minus; a != NULL; a = a->next) sum_m += a->s;
            }
            if (collect_timing) ctx->stats.neural_s += now_sec() - tn0;

            if (al_plus != NULL && (al_minus == NULL || sum_p >= sum_m)) {
                if (al_minus) free_align_list(al_minus);
                init_light_seq(&query, ctx->q_fwd, q_len, q_name, rcf_forward);
                double to0 = collect_timing ? now_sec() : 0.0;
                int n_out = append_paf_wfmash_direct(ctx, al_plus, &target, &query,
                                                     q_full_len, q_beg, t_full_len, t_beg, out);
                free_align_list(al_plus);
                if (collect_timing) ctx->stats.output_s += now_sec() - to0;
                ctx->stats.n_aligns += (uint64_t)n_out;
                ctx->stats.n_neural_rescued += (uint64_t)cnt_p;
                total_aligns += n_out;
            } else if (al_minus != NULL) {
                if (al_plus) free_align_list(al_plus);
                init_light_seq(&query, ctx->q_rc, q_len, q_name, rcf_revcomp);
                double to0 = collect_timing ? now_sec() : 0.0;
                int n_out = append_paf_wfmash_direct(ctx, al_minus, &target, &query,
                                                     q_full_len, q_beg, t_full_len, t_beg, out);
                free_align_list(al_minus);
                if (collect_timing) ctx->stats.output_s += now_sec() - to0;
                ctx->stats.n_aligns += (uint64_t)n_out;
                ctx->stats.n_neural_rescued += (uint64_t)cnt_m;
                total_aligns += n_out;
            }
        }
    }

    return total_aligns;
}

int fast_lastz_align_pair(
    FastLastzCtx *ctx,
    const char *t_name, uint32_t t_full_len, uint32_t t_beg, const char *t_seq, uint32_t t_len,
    const char *q_name, uint32_t q_full_len, uint32_t q_beg, const char *q_seq, uint32_t q_len,
    FastOutBuf *out,
    int collect_timing
) {
    return fast_lastz_align_pair_strand(
        ctx, t_name, t_full_len, t_beg, t_seq, t_len,
        q_name, q_full_len, q_beg, q_seq, q_len,
        out, collect_timing, 0);
}
