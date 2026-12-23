#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

#include "fast_neural_rescue.h"
#include "fast_neural_weights.h"

#define NR_MAX_GAP_HARD   16384u
#define NR_NEG_INF        (-100000000)

// Traceback cell flags (1 byte per banded DP cell)
#define NR_TB_STOP        0x00u
#define NR_TB_DIAG        0x01u
#define NR_TB_UP          0x02u
#define NR_TB_LEFT        0x03u
#define NR_TB_DIR_MASK    0x03u
#define NR_TB_E_EXT       0x04u
#define NR_TB_F_EXT       0x08u

static const int32_t g_nr_hoxd70[5][5] = {
    {  91, -114,  -31, -123, -100 }, // A
    {-114,  100, -125,  -31, -100 }, // C
    { -31, -125,  100, -114, -100 }, // G
    {-123,  -31, -114,   91, -100 }, // T
    {-100, -100, -100, -100, -100 }  // N / other
};

// Reusable per-sequence encoded buffers inside FastNeuralCtx
typedef struct {
    uint32_t cap;
    int8_t  *feat;       // [cap * 8]
    uint8_t *bidx;       // [cap]
    int32_t *pref_gc2;   // [cap + 65]
    int32_t *pref_cpg;   // [cap + 65]
    int32_t *pref_homo;  // [cap + 65]
    uint8_t *h_a;        // [cap * 32]
    uint8_t *h_b;        // [cap * 32]
    uint8_t *z_buf;      // [cap * 32]
    int8_t  *u_s8;       // [cap * 16]
    uint8_t *u_u8;       // [cap * 16] (u_s8 + 64 in [0, 128])
    int32_t *v_sum64;    // [cap]      (64 * sum_{d=0..15} u_s8[d])
    int16_t *b_s16;      // [cap]
    uint16_t *sig16;     // [cap]      (16-bit sign hash of u_s8)
} NrSeqArena;

struct FastNeuralCtx {
    NrSeqArena seq_t;
    NrSeqArena seq_q;

    // Banded DP workspace
    uint32_t dp_row_cap;
    int32_t *H_prev;
    int32_t *H_curr;
    int32_t *E_prev;
    int32_t *E_curr;
    int32_t *sub_row;
    int32_t *hox_row_beta[5]; // precomputed beta_q7 * HOXD70(b_t, bidx_q[j]) + gamma_q14 + 64

    size_t   tb_cap;
    uint8_t *tb_buf;
    int32_t *row_jbeg;
    int32_t *row_jend;
    size_t  *row_tboff;

    // Corridor voting histogram + O(L1+L2) Pigeonhole 2x8-bit L1-cache chain buffer
    uint32_t *diag_hist;
    uint32_t  diag_hist_cap;
    uint16_t *sig_head;

    // Traceback op stack
    uint32_t *op_stack;
    uint32_t  op_cap;
};

static void *nr_aligned_alloc64(size_t sz) {
    size_t asz = (sz + 63ULL) & ~63ULL;
    if (asz == 0) asz = 64ULL;
    void *p = NULL;
    if (posix_memalign(&p, 64, asz) != 0 || !p) {
        perror("posix_memalign FastNeuralCtx");
        exit(1);
    }
    memset(p, 0, asz);
    return p;
}

static void nr_seq_arena_ensure(NrSeqArena *a, uint32_t need_len) {
    uint32_t need = need_len + 16u;
    if (need <= a->cap) return;
    uint32_t nc = a->cap ? a->cap * 2u : 1024u;
    while (nc < need) nc *= 2u;

    free(a->feat);      a->feat      = (int8_t *)nr_aligned_alloc64((size_t)nc * 8u);
    free(a->bidx);      a->bidx      = (uint8_t *)nr_aligned_alloc64((size_t)nc);
    free(a->pref_gc2);  a->pref_gc2  = (int32_t *)nr_aligned_alloc64(((size_t)nc + 80u) * sizeof(int32_t));
    free(a->pref_cpg);  a->pref_cpg  = (int32_t *)nr_aligned_alloc64(((size_t)nc + 80u) * sizeof(int32_t));
    free(a->pref_homo); a->pref_homo = (int32_t *)nr_aligned_alloc64(((size_t)nc + 80u) * sizeof(int32_t));
    free(a->h_a);       a->h_a       = (uint8_t *)nr_aligned_alloc64((size_t)nc * 32u);
    free(a->h_b);       a->h_b       = (uint8_t *)nr_aligned_alloc64((size_t)nc * 32u);
    free(a->z_buf);     a->z_buf     = (uint8_t *)nr_aligned_alloc64((size_t)nc * 32u);
    free(a->u_s8);      a->u_s8      = (int8_t *)nr_aligned_alloc64((size_t)nc * 16u);
    free(a->u_u8);      a->u_u8      = (uint8_t *)nr_aligned_alloc64((size_t)nc * 16u);
    free(a->v_sum64);   a->v_sum64   = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
    free(a->b_s16);     a->b_s16     = (int16_t *)nr_aligned_alloc64((size_t)nc * sizeof(int16_t));
    free(a->sig16);     a->sig16     = (uint16_t *)nr_aligned_alloc64((size_t)nc * sizeof(uint16_t));
    a->cap = nc;
}

static void nr_seq_arena_free(NrSeqArena *a) {
    free(a->feat);
    free(a->bidx);
    free(a->pref_gc2);
    free(a->pref_cpg);
    free(a->pref_homo);
    free(a->h_a);
    free(a->h_b);
    free(a->z_buf);
    free(a->u_s8);
    free(a->u_u8);
    free(a->v_sum64);
    free(a->b_s16);
    free(a->sig16);
    memset(a, 0, sizeof(*a));
}

static void nr_dp_ensure(FastNeuralCtx *ctx, uint32_t max_l1, uint32_t max_l2, size_t need_tb) {
    uint32_t rneed = (max_l1 > max_l2 ? max_l1 : max_l2) + 64u;
    if (rneed > ctx->dp_row_cap) {
        uint32_t nc = ctx->dp_row_cap ? ctx->dp_row_cap * 2u : 1024u;
        while (nc < rneed) nc *= 2u;
        free(ctx->H_prev);    ctx->H_prev    = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        free(ctx->H_curr);    ctx->H_curr    = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        free(ctx->E_prev);    ctx->E_prev    = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        free(ctx->E_curr);    ctx->E_curr    = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        free(ctx->sub_row);   ctx->sub_row   = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        for (int b = 0; b < 5; b++) {
            free(ctx->hox_row_beta[b]);
            ctx->hox_row_beta[b] = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        }
        free(ctx->row_jbeg);  ctx->row_jbeg  = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        free(ctx->row_jend);  ctx->row_jend  = (int32_t *)nr_aligned_alloc64((size_t)nc * sizeof(int32_t));
        free(ctx->row_tboff); ctx->row_tboff = (size_t *)nr_aligned_alloc64((size_t)nc * sizeof(size_t));
        ctx->dp_row_cap = nc;
    }
    if (need_tb > ctx->tb_cap) {
        size_t nc = ctx->tb_cap ? ctx->tb_cap * 2ULL : (256ULL * 1024ULL);
        while (nc < need_tb) nc *= 2ULL;
        free(ctx->tb_buf);
        ctx->tb_buf = (uint8_t *)nr_aligned_alloc64(nc);
        ctx->tb_cap = nc;
    }
    uint32_t op_need = max_l1 + max_l2 + 16u;
    if (op_need > ctx->op_cap) {
        uint32_t nc = ctx->op_cap ? ctx->op_cap * 2u : 2048u;
        while (nc < op_need) nc *= 2u;
        free(ctx->op_stack);
        ctx->op_stack = (uint32_t *)nr_aligned_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->op_cap = nc;
    }
}

void fast_neural_default_config(FastNeuralConfig *cfg) {
    if (!cfg) return;
    cfg->enabled    = 0;
    cfg->min_prob   = NR_DEFAULT_PROB;
    cfg->min_gap_bp = 40u;
    cfg->max_gap_bp = 16384u;
}

FastNeuralCtx *fast_neural_ctx_create(void) {
    FastNeuralCtx *ctx = (FastNeuralCtx *)calloc(1, sizeof(FastNeuralCtx));
    if (!ctx) { perror("calloc FastNeuralCtx"); exit(1); }
    nr_seq_arena_ensure(&ctx->seq_t, 512u);
    nr_seq_arena_ensure(&ctx->seq_q, 512u);
    nr_dp_ensure(ctx, 512u, 512u, 256u * 1024u);
    ctx->sig_head   = (uint16_t *)nr_aligned_alloc64(32768ULL * sizeof(uint16_t));
    return ctx;
}

void fast_neural_ctx_destroy(FastNeuralCtx *ctx) {
    if (!ctx) return;
    nr_seq_arena_free(&ctx->seq_t);
    nr_seq_arena_free(&ctx->seq_q);
    free(ctx->H_prev);
    free(ctx->H_curr);
    free(ctx->E_prev);
    free(ctx->E_curr);
    free(ctx->sub_row);
    for (int b = 0; b < 5; b++) free(ctx->hox_row_beta[b]);
    free(ctx->tb_buf);
    free(ctx->row_jbeg);
    free(ctx->row_jend);
    free(ctx->row_tboff);
    free(ctx->diag_hist);
    free(ctx->sig_head);
    free(ctx->op_stack);
    free(ctx);
}

// Exact integer floor(sqrt(n)) for n >= 0 (100% bit-exact to Python math.isqrt)
static inline int32_t nr_isqrt_u32(uint32_t n) {
    if (n == 0u) return 0;
    uint32_t x = 1u << ((33u - (uint32_t)__builtin_clz(n)) >> 1);
    for (;;) {
        uint32_t nx = (x + n / x) >> 1;
        if (nx >= x) return (int32_t)x;
        x = nx;
    }
}

static inline int32_t nr_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ============================================================================
// 1. Exact Integer 8-Channel Feature Encoder (100% Bit-Exact to Python)
// ============================================================================
static void nr_encode_8ch(NrSeqArena *a, const uint8_t *seq, uint32_t L) {
    nr_seq_arena_ensure(a, L);
    int8_t  * restrict feat = a->feat;
    uint8_t * restrict bidx = a->bidx;
    int32_t * restrict pgc  = a->pref_gc2;
    int32_t * restrict pcpg = a->pref_cpg;
    int32_t * restrict phom = a->pref_homo;

    const uint32_t pad = 32u;
    pgc[0] = 0;
    for (uint32_t p = 0; p < pad; p++) pgc[p + 1u] = pgc[p] + 1;

    for (uint32_t i = 0; i < L; i++) {
        uint8_t c = seq[i];
        int8_t *f = feat + (size_t)i * 8u;
        f[0] = f[1] = f[2] = f[3] = f[4] = 0;
        uint8_t bi = 4u;
        int32_t gc2 = 1;

        switch (c) {
            case 'A': f[0] = 100; bi = 0u; gc2 = 0; break;
            case 'a': f[0] = 100; f[4] = 100; bi = 0u; gc2 = 0; break;
            case 'C': f[1] = 100; bi = 1u; gc2 = 2; break;
            case 'c': f[1] = 100; f[4] = 100; bi = 1u; gc2 = 2; break;
            case 'G': f[2] = 100; bi = 2u; gc2 = 2; break;
            case 'g': f[2] = 100; f[4] = 100; bi = 2u; gc2 = 2; break;
            case 'T': f[3] = 100; bi = 3u; gc2 = 0; break;
            case 't': f[3] = 100; f[4] = 100; bi = 3u; gc2 = 0; break;
            default:  f[4] = -100; bi = 4u; gc2 = 1; break;
        }
        bidx[i] = bi;
        pgc[pad + i + 1u] = pgc[pad + i] + gc2;
    }
    for (uint32_t p = 0; p < pad; p++) {
        pgc[pad + L + p + 1u] = pgc[pad + L + p] + 1;
    }

    pcpg[0] = 0;
    phom[0] = 0;
    for (uint32_t p = 0; p < pad; p++) {
        pcpg[p + 1u] = 0;
        phom[p + 1u] = 0;
    }
    for (uint32_t i = 0; i < L; i++) {
        int32_t is_cpg  = 0;
        int32_t is_homo = 0;
        if (i + 1u < L) {
            uint8_t b0 = bidx[i];
            uint8_t b1 = bidx[i + 1u];
            is_cpg  = (b0 == 1u && b1 == 2u) ? 1 : 0;
            is_homo = (b0 == b1 && b0 < 4u)  ? 1 : 0;
        }
        pcpg[pad + i + 1u] = pcpg[pad + i] + is_cpg;
        phom[pad + i + 1u] = phom[pad + i] + is_homo;
    }
    for (uint32_t p = 0; p < pad; p++) {
        pcpg[pad + L + p + 1u] = pcpg[pad + L + p];
        phom[pad + L + p + 1u] = phom[pad + L + p];
    }

    for (uint32_t i = 0; i < L; i++) {
        uint32_t idx = i + pad;
        int32_t sum16  = pgc[idx + 8u]  - pgc[idx - 8u];
        int32_t sum64  = pgc[idx + 32u] - pgc[idx - 32u];
        int32_t cpg16  = pcpg[idx + 8u] - pcpg[idx - 8u];
        int32_t homo16 = phom[idx + 8u] - phom[idx - 8u];

        int8_t *f = feat + (size_t)i * 8u;
        f[5] = (int8_t)(((sum16 - 16) * 25) >> 2);
        f[6] = (int8_t)(((sum64 - 64) * 25) >> 4);
        f[7] = (int8_t)nr_clamp_i32(((cpg16 * 2 - homo16) * 25) >> 2, -100, 100);
    }
}

// ============================================================================
// 2. 4-Tier SIMD INT8 1D Dilated CNN Encoder
//    (AVX-512 VNNI -> AVX-512BW -> AVX2 -> Scalar: 100% Bit-Identical)
// ============================================================================
static inline int32_t nr_dot32_u8_s8(const uint8_t * restrict act_u8, const int8_t * restrict w_s8) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    __m256i va = _mm256_loadu_si256((const __m256i *)act_u8);
    __m256i vw = _mm256_loadu_si256((const __m256i *)w_s8);
    __m256i vp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), va, vw);
    __m128i s  = _mm_add_epi32(_mm256_castsi256_si128(vp), _mm256_extracti128_si256(vp, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
#elif defined(__AVX2__)
    // Note: act_u8 in [0, 127], w_s8 in [-127, 127] -> |a0*w0 + a1*w1| <= 32258 < 32767 (zero saturation!)
    __m256i va = _mm256_loadu_si256((const __m256i *)act_u8);
    __m256i vw = _mm256_loadu_si256((const __m256i *)w_s8);
    __m256i p16 = _mm256_maddubs_epi16(va, vw);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i s   = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
#else
    int32_t acc = 0;
    for (int k = 0; k < 32; k++) acc += (int32_t)act_u8[k] * (int32_t)w_s8[k];
    return acc;
#endif
}

// 4-channel batched u8 x s8 32-dim dot product (computes 4 output channels in 1 reduction!)
static inline void nr_dot32x4_u8_s8(
    const uint8_t * restrict act_u8,   // [32] in [0, 127]
    const int8_t  * restrict w4_s8,    // [4 * 32]
    const int32_t * restrict b4,       // [4]
    int32_t       * restrict out4      // [4]
) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m256i va256 = _mm256_load_si256((const __m256i *)act_u8);
    __m512i va512 = _mm512_inserti64x4(_mm512_castsi256_si512(va256), va256, 1);
    __m512i p01   = _mm512_dpbusd_epi32(_mm512_setzero_si512(), va512, _mm512_load_si512((const void *)(w4_s8 +  0)));
    __m512i p23   = _mm512_dpbusd_epi32(_mm512_setzero_si512(), va512, _mm512_load_si512((const void *)(w4_s8 + 64)));
    __m256i a01   = _mm512_castsi512_si256(p01);
    __m256i b01   = _mm512_extracti64x4_epi64(p01, 1);
    __m256i a23   = _mm512_castsi512_si256(p23);
    __m256i b23   = _mm512_extracti64x4_epi64(p23, 1);
    __m128i q0    = _mm_add_epi32(_mm256_castsi256_si128(a01), _mm256_extracti128_si256(a01, 1));
    __m128i q1    = _mm_add_epi32(_mm256_castsi256_si128(b01), _mm256_extracti128_si256(b01, 1));
    __m128i q2    = _mm_add_epi32(_mm256_castsi256_si128(a23), _mm256_extracti128_si256(a23, 1));
    __m128i q3    = _mm_add_epi32(_mm256_castsi256_si128(b23), _mm256_extracti128_si256(b23, 1));
    __m128i s4    = _mm_hadd_epi32(_mm_hadd_epi32(q0, q1), _mm_hadd_epi32(q2, q3));
    _mm_storeu_si128((__m128i *)out4, _mm_add_epi32(s4, _mm_loadu_si128((const __m128i *)b4)));
#elif defined(__AVX512BW__)
    __m256i va256 = _mm256_load_si256((const __m256i *)act_u8);
    __m512i va512 = _mm512_inserti64x4(_mm512_castsi256_si512(va256), va256, 1);
    __m512i ones  = _mm512_set1_epi16(1);
    __m512i p01   = _mm512_madd_epi16(_mm512_maddubs_epi16(va512, _mm512_load_si512((const void *)(w4_s8 +  0))), ones);
    __m512i p23   = _mm512_madd_epi16(_mm512_maddubs_epi16(va512, _mm512_load_si512((const void *)(w4_s8 + 64))), ones);
    __m256i a01   = _mm512_castsi512_si256(p01);
    __m256i b01   = _mm512_extracti64x4_epi64(p01, 1);
    __m256i a23   = _mm512_castsi512_si256(p23);
    __m256i b23   = _mm512_extracti64x4_epi64(p23, 1);
    __m128i q0    = _mm_add_epi32(_mm256_castsi256_si128(a01), _mm256_extracti128_si256(a01, 1));
    __m128i q1    = _mm_add_epi32(_mm256_castsi256_si128(b01), _mm256_extracti128_si256(b01, 1));
    __m128i q2    = _mm_add_epi32(_mm256_castsi256_si128(a23), _mm256_extracti128_si256(a23, 1));
    __m128i q3    = _mm_add_epi32(_mm256_castsi256_si128(b23), _mm256_extracti128_si256(b23, 1));
    __m128i s4    = _mm_hadd_epi32(_mm_hadd_epi32(q0, q1), _mm_hadd_epi32(q2, q3));
    _mm_storeu_si128((__m128i *)out4, _mm_add_epi32(s4, _mm_loadu_si128((const __m128i *)b4)));
#elif defined(__AVX2__)
    __m256i va   = _mm256_load_si256((const __m256i *)act_u8);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i p0   = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256((const __m256i *)(w4_s8 +  0))), ones);
    __m256i p1   = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256((const __m256i *)(w4_s8 + 32))), ones);
    __m256i p2   = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256((const __m256i *)(w4_s8 + 64))), ones);
    __m256i p3   = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_load_si256((const __m256i *)(w4_s8 + 96))), ones);
    __m128i q0   = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
    __m128i q1   = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
    __m128i q2   = _mm_add_epi32(_mm256_castsi256_si128(p2), _mm256_extracti128_si256(p2, 1));
    __m128i q3   = _mm_add_epi32(_mm256_castsi256_si128(p3), _mm256_extracti128_si256(p3, 1));
    __m128i s4   = _mm_hadd_epi32(_mm_hadd_epi32(q0, q1), _mm_hadd_epi32(q2, q3));
    _mm_storeu_si128((__m128i *)out4, _mm_add_epi32(s4, _mm_loadu_si128((const __m128i *)b4)));
#else
    for (int k = 0; k < 4; k++) {
        out4[k] = nr_dot32_u8_s8(act_u8, w4_s8 + k * 32) + b4[k];
    }
#endif
}

static void nr_run_dilated_block(
    const uint8_t * restrict h_in,
    uint8_t       * restrict z_buf,
    uint8_t       * restrict h_out,
    uint32_t                 L,
    int32_t                  dilation,
    const int8_t  * restrict dw_w_tap, // [5 * 32] tap-major
    const int32_t * restrict dw_b,     // [32]
    const int8_t  * restrict pw_w,     // [32 * 32]
    const int32_t * restrict pw_b      // [32]
) {
    // 1. Depthwise K=5 dilated convolution across 32 channels simultaneously
    for (uint32_t i = 0; i < L; i++) {
        uint8_t *z_dst = z_buf + (size_t)i * 32u;
#if defined(__AVX512BW__)
        __m512i acc_lo = _mm512_add_epi32(_mm512_load_si512((const void *)(dw_b +  0)), _mm512_set1_epi32(64));
        __m512i acc_hi = _mm512_add_epi32(_mm512_load_si512((const void *)(dw_b + 16)), _mm512_set1_epi32(64));
        for (int m = 0; m < 5; m++) {
            int32_t pos = (int32_t)i + (m - 2) * dilation;
            if (pos >= 0 && (uint32_t)pos < L) {
                __m256i vh8 = _mm256_load_si256((const __m256i *)(h_in + (size_t)pos * 32u));
                __m256i vw8 = _mm256_load_si256((const __m256i *)(dw_w_tap + m * 32));
                __m512i vh16 = _mm512_cvtepu8_epi16(vh8);
                __m512i vw16 = _mm512_cvtepi8_epi16(vw8);
                __m512i prod = _mm512_mullo_epi16(vh16, vw16); // |127*-127| = 16129 <= 32767 (exact!)
                acc_lo = _mm512_add_epi32(acc_lo, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(prod)));
                acc_hi = _mm512_add_epi32(acc_hi, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(prod, 1)));
            }
        }
        acc_lo = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(acc_lo, 7), _mm512_setzero_si512()), _mm512_set1_epi32(127));
        acc_hi = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(acc_hi, 7), _mm512_setzero_si512()), _mm512_set1_epi32(127));
        _mm_store_si128((__m128i *)(z_dst +  0), _mm512_cvtepi32_epi8(acc_lo));
        _mm_store_si128((__m128i *)(z_dst + 16), _mm512_cvtepi32_epi8(acc_hi));
#elif defined(__AVX2__)
        __m256i acc0 = _mm256_add_epi32(_mm256_load_si256((const __m256i *)(dw_b +  0)), _mm256_set1_epi32(64));
        __m256i acc1 = _mm256_add_epi32(_mm256_load_si256((const __m256i *)(dw_b +  8)), _mm256_set1_epi32(64));
        __m256i acc2 = _mm256_add_epi32(_mm256_load_si256((const __m256i *)(dw_b + 16)), _mm256_set1_epi32(64));
        __m256i acc3 = _mm256_add_epi32(_mm256_load_si256((const __m256i *)(dw_b + 24)), _mm256_set1_epi32(64));
        for (int m = 0; m < 5; m++) {
            int32_t pos = (int32_t)i + (m - 2) * dilation;
            if (pos >= 0 && (uint32_t)pos < L) {
                const uint8_t *hp = h_in + (size_t)pos * 32u;
                const int8_t  *wp = dw_w_tap + m * 32;
                __m256i p_lo = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm_load_si128((const __m128i *)(hp +  0))),
                                                  _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp +  0))));
                __m256i p_hi = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm_load_si128((const __m128i *)(hp + 16))),
                                                  _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(wp + 16))));
                acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(p_lo)));
                acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(p_lo, 1)));
                acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(p_hi)));
                acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(p_hi, 1)));
            }
        }
        const __m256i vz = _mm256_setzero_si256();
        const __m256i vm = _mm256_set1_epi32(127);
        acc0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc0, 7), vz), vm);
        acc1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc1, 7), vz), vm);
        acc2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc2, 7), vz), vm);
        acc3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc3, 7), vz), vm);
        __m256i p16_a = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc0, acc1), 0xD8);
        __m256i p16_b = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc2, acc3), 0xD8);
        __m256i p8    = _mm256_permute4x64_epi64(_mm256_packus_epi16(p16_a, p16_b), 0xD8);
        _mm256_store_si256((__m256i *)z_dst, p8);
#else
        for (int c = 0; c < 32; c++) {
            int32_t acc = dw_b[c] + 64;
            for (int m = 0; m < 5; m++) {
                int32_t pos = (int32_t)i + (m - 2) * dilation;
                if (pos >= 0 && (uint32_t)pos < L) {
                    acc += (int32_t)h_in[(size_t)pos * 32u + (size_t)c] * (int32_t)dw_w_tap[m * 32 + c];
                }
            }
            z_dst[c] = (uint8_t)nr_clamp_i32(acc >> 7, 0, 127);
        }
#endif
    }

    // 2. Pointwise 1x1 (32 -> 32) + Residual Skip (4 channels per SIMD step)
    for (uint32_t i = 0; i < L; i++) {
        const uint8_t *z_src = z_buf + (size_t)i * 32u;
        const uint8_t *h_src = h_in  + (size_t)i * 32u;
        uint8_t       *h_dst = h_out + (size_t)i * 32u;
        int32_t acc4[4];
        for (int c = 0; c < 32; c += 4) {
            nr_dot32x4_u8_s8(z_src, pw_w + c * 32, pw_b + c, acc4);
            h_dst[c + 0] = (uint8_t)nr_clamp_i32((int32_t)h_src[c + 0] + ((acc4[0] + 64) >> 7), 0, 127);
            h_dst[c + 1] = (uint8_t)nr_clamp_i32((int32_t)h_src[c + 1] + ((acc4[1] + 64) >> 7), 0, 127);
            h_dst[c + 2] = (uint8_t)nr_clamp_i32((int32_t)h_src[c + 2] + ((acc4[2] + 64) >> 7), 0, 127);
            h_dst[c + 3] = (uint8_t)nr_clamp_i32((int32_t)h_src[c + 3] + ((acc4[3] + 64) >> 7), 0, 127);
        }
    }
}

static void nr_encode_arena(NrSeqArena *a, const uint8_t *seq, uint32_t L) {
    if (L == 0u) return;
    nr_encode_8ch(a, seq, L);

    // Stem: 8 -> 32
    for (uint32_t i = 0; i < L; i++) {
        const int8_t *x = a->feat + (size_t)i * 8u;
        uint8_t *h0 = a->h_a + (size_t)i * 32u;
        for (int c = 0; c < 32; c++) {
            const int8_t *w = g_nr_stem_w + c * 8;
            int32_t acc = g_nr_stem_b[c]
                        + (int32_t)x[0] * (int32_t)w[0] + (int32_t)x[1] * (int32_t)w[1]
                        + (int32_t)x[2] * (int32_t)w[2] + (int32_t)x[3] * (int32_t)w[3]
                        + (int32_t)x[4] * (int32_t)w[4] + (int32_t)x[5] * (int32_t)w[5]
                        + (int32_t)x[6] * (int32_t)w[6] + (int32_t)x[7] * (int32_t)w[7];
            h0[c] = (uint8_t)nr_clamp_i32((acc + 64) >> 7, 0, 127);
        }
    }

    // 4 Dilated Residual Blocks (d = 1, 2, 4, 8 -> RF = 61 bp)
    nr_run_dilated_block(a->h_a, a->z_buf, a->h_b, L, 1, g_nr_b0_dw_w, g_nr_b0_dw_b, g_nr_b0_pw_w, g_nr_b0_pw_b);
    nr_run_dilated_block(a->h_b, a->z_buf, a->h_a, L, 2, g_nr_b1_dw_w, g_nr_b1_dw_b, g_nr_b1_pw_w, g_nr_b1_pw_b);
    nr_run_dilated_block(a->h_a, a->z_buf, a->h_b, L, 4, g_nr_b2_dw_w, g_nr_b2_dw_b, g_nr_b2_pw_w, g_nr_b2_pw_b);
    nr_run_dilated_block(a->h_b, a->z_buf, a->h_a, L, 8, g_nr_b3_dw_w, g_nr_b3_dw_b, g_nr_b3_pw_w, g_nr_b3_pw_b);

    // Dual Output Heads: 16-dim L2-normalized embedding u_i + compositional self-bias b_i
    for (uint32_t i = 0; i < L; i++) {
        const uint8_t *h4 = a->h_a  + (size_t)i * 32u;
        const int8_t  *x  = a->feat + (size_t)i * 8u;

        int32_t u_raw[16];
        int32_t acc_u4[4];
        uint32_t energy = 0u;
        for (int d = 0; d < 16; d += 4) {
            nr_dot32x4_u8_s8(h4, g_nr_u_w + d * 32, g_nr_u_b + d, acc_u4);
            for (int k = 0; k < 4; k++) {
                int32_t ur = nr_clamp_i32((acc_u4[k] + 64) >> 7, -512, 512);
                u_raw[d + k] = ur;
                energy += (uint32_t)(ur * ur);
            }
        }
        int32_t r = nr_isqrt_u32(energy);
        if (r < 16) r = 16;

        int8_t  *us = a->u_s8 + (size_t)i * 16u;
        uint8_t *uu = a->u_u8 + (size_t)i * 16u;
        int32_t sum_v = 0;
        uint16_t sig  = 0u;
        for (int d = 0; d < 16; d++) {
            // C99 truncating integer division matches Python c_trunc_div bit-for-bit
            int32_t q = nr_clamp_i32((u_raw[d] * 64) / r, -64, 64);
            us[d] = (int8_t)q;
            uu[d] = (uint8_t)(q + 64);
            sum_v += q;
            if (q >= 0) sig |= (uint16_t)(1u << d);
        }
        a->v_sum64[i] = sum_v * 64;
        a->sig16[i]   = sig;

        int32_t acc_b = nr_dot32_u8_s8(h4, g_nr_bh_w) + NR_B_BIAS_Q14
                      + (int32_t)x[0] * (int32_t)g_nr_bx_w[0] + (int32_t)x[1] * (int32_t)g_nr_bx_w[1]
                      + (int32_t)x[2] * (int32_t)g_nr_bx_w[2] + (int32_t)x[3] * (int32_t)g_nr_bx_w[3]
                      + (int32_t)x[4] * (int32_t)g_nr_bx_w[4] + (int32_t)x[5] * (int32_t)g_nr_bx_w[5]
                      + (int32_t)x[6] * (int32_t)g_nr_bx_w[6] + (int32_t)x[7] * (int32_t)g_nr_bx_w[7];
        a->b_s16[i] = (int16_t)nr_clamp_i32((acc_b + 64) >> 7, 0, 512);
    }
}

void fast_neural_encode_sequence(
    FastNeuralCtx *ctx,
    const uint8_t *seq_ascii,
    uint32_t       len,
    int8_t        *u_out,
    int16_t       *b_out
) {
    nr_encode_arena(&ctx->seq_t, seq_ascii, len);
    if (u_out && len > 0) memcpy(u_out, ctx->seq_t.u_s8, (size_t)len * 16u);
    if (b_out && len > 0) memcpy(b_out, ctx->seq_t.b_s16, (size_t)len * sizeof(int16_t));
}

// ============================================================================
// 3. 4-Tier Vectorized Residual Row Score Kernel (4 Query Columns / Step)
// ============================================================================
static inline void nr_compute_sub_row(
    const uint8_t * restrict ut_u8_row, // [16] in [0, 128]
    const int8_t  * restrict ut_s8_row, // [16] in [-64, 64]
    int32_t                  bt_i,
    const int32_t * restrict hox_row,   // [L2]: beta_q7 * HOXD70 + gamma_q14 + 64
    const int8_t  * restrict vq_s8,     // [L2 * 16]
    const int32_t * restrict vq_sum64,  // [L2]
    const int16_t * restrict bq_s16,    // [L2]
    int32_t                  j0,        // 0-based start inclusive
    int32_t                  j1,        // 0-based end exclusive
    int32_t       * restrict dst_sub    // written at dst_sub[j0..j1-1]
) {
    int32_t j = j0;

#if (defined(__AVX512VNNI__) && defined(__AVX512BW__)) || defined(__AVX512BW__) || defined(__AVX2__)
    const __m128i v_alpha = _mm_set1_epi32(NR_ALPHA_Q7);
    const __m128i v_bti   = _mm_set1_epi32(bt_i);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i v_ut512 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)ut_u8_row));
    const __m512i v_zero5 = _mm512_setzero_si512();
#elif defined(__AVX512BW__)
    const __m512i v_ut512 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)ut_u8_row));
    const __m512i v_ones5 = _mm512_set1_epi16(1);
#elif defined(__AVX2__)
    const __m128i v_ut128 = _mm_load_si128((const __m128i *)ut_u8_row);
    const __m256i v_ut256 = _mm256_inserti128_si256(_mm256_castsi128_si256(v_ut128), v_ut128, 1);
    const __m256i v_ones2 = _mm256_set1_epi16(1);
#endif

    for (; j + 4 <= j1; j += 4) {
        __m256i lo, hi;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i v_vq = _mm512_loadu_si512((const void *)(vq_s8 + (size_t)j * 16u));
        __m512i v_dp = _mm512_dpbusd_epi32(v_zero5, v_ut512, v_vq);
        lo = _mm512_castsi512_si256(v_dp);
        hi = _mm512_extracti64x4_epi64(v_dp, 1);
#elif defined(__AVX512BW__)
        __m512i v_vq = _mm512_loadu_si512((const void *)(vq_s8 + (size_t)j * 16u));
        __m512i v_dp = _mm512_madd_epi16(_mm512_maddubs_epi16(v_ut512, v_vq), v_ones5);
        lo = _mm512_castsi512_si256(v_dp);
        hi = _mm512_extracti64x4_epi64(v_dp, 1);
#else
        __m256i vq_lo = _mm256_loadu_si256((const __m256i *)(vq_s8 + (size_t)j * 16u));
        __m256i vq_hi = _mm256_loadu_si256((const __m256i *)(vq_s8 + (size_t)(j + 2) * 16u));
        lo = _mm256_madd_epi16(_mm256_maddubs_epi16(v_ut256, vq_lo), v_ones2);
        hi = _mm256_madd_epi16(_mm256_maddubs_epi16(v_ut256, vq_hi), v_ones2);
#endif
        __m256i t0   = _mm256_hadd_epi32(lo, hi);
        __m128i s4   = _mm_hadd_epi32(_mm256_castsi256_si128(t0), _mm256_extracti128_si256(t0, 1));
        s4           = _mm_shuffle_epi32(s4, _MM_SHUFFLE(3, 1, 2, 0));
        __m128i dot4 = _mm_sub_epi32(s4, _mm_loadu_si128((const __m128i *)(vq_sum64 + j)));

        __m128i hox4  = _mm_loadu_si128((const __m128i *)(hox_row + j));
        __m128i comb4 = _mm_srai_epi32(_mm_add_epi32(hox4, _mm_mullo_epi32(dot4, v_alpha)), 7);
        __m128i bq4   = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)(bq_s16 + j)));
        __m128i res4  = _mm_sub_epi32(comb4, _mm_add_epi32(v_bti, bq4));
        _mm_storeu_si128((__m128i *)(dst_sub + j), res4);
    }
#else
    (void)ut_u8_row;
    (void)vq_sum64;
#endif

    for (; j < j1; j++) {
        const int8_t *vj = vq_s8 + (size_t)j * 16u;
        int32_t dot = 0;
        for (int d = 0; d < 16; d++) dot += (int32_t)ut_s8_row[d] * (int32_t)vj[d];
        int32_t comb = (hox_row[j] + NR_ALPHA_Q7 * dot) >> 7;
        dst_sub[j] = comb - bt_i - (int32_t)bq_s16[j];
    }
}

// ============================================================================
// 4. Exact Banded Local Affine-Gap Smith-Waterman + 16-Bit Sign-Hash Corridors
// ============================================================================
typedef struct {
    int32_t     score;
    uint32_t    b1_0, e1_0;
    uint32_t    b2_0, e2_0;
    uint32_t    matches;
    editscript *script;
} NrSwHit;

static void nr_precompute_hox_rows(FastNeuralCtx *ctx, uint32_t q_sub_off, uint32_t L2) {
    const NrSeqArena *aq = &ctx->seq_q;
    for (int b = 0; b < 5; b++) {
        int32_t * restrict dst = ctx->hox_row_beta[b];
        const int32_t *row5 = g_nr_hoxd70[b];
        for (uint32_t j = 0; j < L2; j++) {
            dst[j] = NR_BETA_Q7 * row5[aq->bidx[q_sub_off + j]] + NR_GAMMA_Q14 + 64;
        }
    }
}

// 4-Tier Exact Lazy-F SIMD Score-Only Local Affine-Gap SW Filter (AVX-512 16-lane / AVX2 8-lane / Scalar).
// Mathematically 100% bit-identical to nr_run_corridor_sw's best_score, ~6x faster (zero tb_buf traffic).
static int32_t nr_score_only_corridor(
    FastNeuralCtx *ctx,
    uint32_t       t_sub_off,
    uint32_t       L1,
    uint32_t       q_sub_off,
    uint32_t       L2,
    int            full_matrix,
    int32_t        diag_shift,
    int            use_fixed_diag,
    int32_t        half_bw
) {
    if (L1 == 0u || L2 == 0u) return 0;
    nr_dp_ensure(ctx, L1, L2, 0ULL);

    const NrSeqArena *at = &ctx->seq_t;
    const NrSeqArena *aq = &ctx->seq_q;

    int32_t * restrict H_prev = ctx->H_prev;
    int32_t * restrict H_curr = ctx->H_curr;
    int32_t * restrict E_prev = ctx->E_prev;
    int32_t * restrict E_curr = ctx->E_curr;
    int32_t * restrict sub_r  = ctx->sub_row;

    for (uint32_t j = 0; j <= L2 + 16u; j++) {
        H_prev[j] = 0;
        H_curr[j] = 0;
        E_prev[j] = NR_NEG_INF;
        E_curr[j] = NR_NEG_INF;
    }

    const int32_t GO_GE = NR_GAP_OPEN + NR_GAP_EXTEND;
    const int32_t GE    = NR_GAP_EXTEND;

    int32_t best_score = 0;
    int32_t prev_jb = 1, prev_je = 0;

#if defined(__AVX512F__)
    const __m512i v_goge5 = _mm512_set1_epi32(GO_GE);
    const __m512i v_ge5   = _mm512_set1_epi32(GE);
    const __m512i v_zero5 = _mm512_setzero_si512();
    __m512i v_best5       = _mm512_setzero_si512();
#elif defined(__AVX2__)
    const __m256i v_goge2 = _mm256_set1_epi32(GO_GE);
    const __m256i v_ge2   = _mm256_set1_epi32(GE);
    const __m256i v_zero2 = _mm256_setzero_si256();
    __m256i v_best2       = _mm256_setzero_si256();
#endif

    for (uint32_t i = 1u; i <= L1; i++) {
        int32_t jb, je;
        if (full_matrix) {
            jb = 1;
            je = (int32_t)L2;
        } else {
            int32_t jc = use_fixed_diag
                ? ((int32_t)i - diag_shift)
                : (int32_t)(((int64_t)i * (int64_t)L2) / (int64_t)L1);
            jb = jc - half_bw;
            je = jc + half_bw;
            if (jb < 1) jb = 1;
            if (je > (int32_t)L2) je = (int32_t)L2;
        }

        if (jb > je) {
            for (int32_t pj = prev_jb; pj <= prev_je; pj++) {
                H_prev[pj] = 0;
                E_prev[pj] = NR_NEG_INF;
            }
            prev_jb = 1;
            prev_je = 0;
            continue;
        }

        uint32_t ti = t_sub_off + (i - 1u);
        nr_compute_sub_row(
            at->u_u8 + (size_t)ti * 16u,
            at->u_s8 + (size_t)ti * 16u,
            (int32_t)at->b_s16[ti],
            ctx->hox_row_beta[at->bidx[ti]],
            aq->u_s8    + (size_t)q_sub_off * 16u,
            aq->v_sum64 + q_sub_off,
            aq->b_s16   + q_sub_off,
            jb - 1,
            je,
            sub_r
        );

        H_curr[jb - 1] = 0;
        E_curr[jb - 1] = NR_NEG_INF;
        // Invariant at start of column j: F_next == F(i, j) (when F(i, j) > 0; <= 0 otherwise)
        int32_t F_next = NR_NEG_INF;
        int32_t j = jb;

#if defined(__AVX512F__)
        for (; j + 16 <= je + 1; j += 16) {
            __m512i v_hp  = _mm512_loadu_si512((const void *)(H_prev + j));
            __m512i v_ep  = _mm512_loadu_si512((const void *)(E_prev + j));
            __m512i v_ev  = _mm512_max_epi32(_mm512_sub_epi32(v_hp, v_goge5), _mm512_sub_epi32(v_ep, v_ge5));
            _mm512_storeu_si512((void *)(E_curr + j), v_ev);
            __m512i v_hm1 = _mm512_loadu_si512((const void *)(H_prev + j - 1));
            __m512i v_sub = _mm512_loadu_si512((const void *)(sub_r  + j - 1));
            __m512i v_mv  = _mm512_add_epi32(v_hm1, v_sub);
            __m512i v_hv  = _mm512_max_epi32(v_zero5, _mm512_max_epi32(v_mv, v_ev));
            _mm512_storeu_si512((void *)(H_curr + j), v_hv);
            if (__builtin_expect(F_next <= 0 && _mm512_cmpgt_epi32_mask(v_hv, v_goge5) == 0, 1)) {
                v_best5 = _mm512_max_epi32(v_best5, v_hv);
                F_next  = NR_NEG_INF;
            } else {
                for (int k = 0; k < 16; k++) {
                    int32_t hv = H_curr[j + k];
                    if (F_next > hv) { hv = F_next; H_curr[j + k] = hv; }
                    if (hv > best_score) best_score = hv;
                    int32_t fo = hv - GO_GE;
                    int32_t fe = F_next - GE;
                    F_next = (fe > fo) ? fe : fo;
                }
            }
        }
#elif defined(__AVX2__)
        for (; j + 8 <= je + 1; j += 8) {
            __m256i v_hp  = _mm256_loadu_si256((const __m256i *)(H_prev + j));
            __m256i v_ep  = _mm256_loadu_si256((const __m256i *)(E_prev + j));
            __m256i v_ev  = _mm256_max_epi32(_mm256_sub_epi32(v_hp, v_goge2), _mm256_sub_epi32(v_ep, v_ge2));
            _mm256_storeu_si256((__m256i *)(E_curr + j), v_ev);
            __m256i v_hm1 = _mm256_loadu_si256((const __m256i *)(H_prev + j - 1));
            __m256i v_sub = _mm256_loadu_si256((const __m256i *)(sub_r  + j - 1));
            __m256i v_mv  = _mm256_add_epi32(v_hm1, v_sub);
            __m256i v_hv  = _mm256_max_epi32(v_zero2, _mm256_max_epi32(v_mv, v_ev));
            int cmp_mask  = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v_hv, v_goge2)));
            _mm256_storeu_si256((__m256i *)(H_curr + j), v_hv);
            if (__builtin_expect(F_next <= 0 && cmp_mask == 0, 1)) {
                v_best2 = _mm256_max_epi32(v_best2, v_hv);
                F_next  = NR_NEG_INF;
            } else {
                for (int k = 0; k < 8; k++) {
                    int32_t hv = H_curr[j + k];
                    if (F_next > hv) { hv = F_next; H_curr[j + k] = hv; }
                    if (hv > best_score) best_score = hv;
                    int32_t fo = hv - GO_GE;
                    int32_t fe = F_next - GE;
                    F_next = (fe > fo) ? fe : fo;
                }
            }
        }
#endif

        for (; j <= je; j++) {
            int32_t eo = H_prev[j] - GO_GE;
            int32_t ee = E_prev[j] - GE;
            int32_t ev = (ee > eo) ? ee : eo;
            E_curr[j] = ev;
            int32_t mv = H_prev[j - 1] + sub_r[j - 1];
            int32_t hv = (mv > 0) ? mv : 0;
            if (ev > hv) hv = ev;
            if (F_next > hv) hv = F_next;
            H_curr[j] = hv;
            if (hv > best_score) best_score = hv;
            int32_t fo = hv - GO_GE;
            int32_t fe = F_next - GE;
            F_next = (fe > fo) ? fe : fo;
        }

        H_curr[je + 1] = 0;
        E_curr[je + 1] = NR_NEG_INF;

        for (int32_t pj = prev_jb; pj < jb && pj <= prev_je; pj++) {
            H_prev[pj] = 0;
            E_prev[pj] = NR_NEG_INF;
        }
        for (int32_t pj = (je + 1 > prev_jb ? je + 1 : prev_jb); pj <= prev_je; pj++) {
            H_prev[pj] = 0;
            E_prev[pj] = NR_NEG_INF;
        }

        int32_t *tmpH = H_prev; H_prev = H_curr; H_curr = tmpH;
        int32_t *tmpE = E_prev; E_prev = E_curr; E_curr = tmpE;
        prev_jb = jb;
        prev_je = je;
    }

#if defined(__AVX512F__)
    int32_t vmax = _mm512_reduce_max_epi32(v_best5);
    if (vmax > best_score) best_score = vmax;
#elif defined(__AVX2__)
    __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(v_best2), _mm256_extracti128_si256(v_best2, 1));
    m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_max_epi32(m128, _mm_srli_si128(m128, 4));
    int32_t vmax = _mm_cvtsi128_si32(m128);
    if (vmax > best_score) best_score = vmax;
#endif

    return best_score;
}

// Runs exact local affine-gap SW + Gotoh traceback along the winning corridor
// (only called on the <3% of candidate gaps whose Lazy-F SIMD score passes min_req_score!).
static void nr_run_corridor_sw(
    FastNeuralCtx *ctx,
    uint32_t       t_sub_off,
    uint32_t       L1,
    uint32_t       q_sub_off,
    uint32_t       L2,
    int            full_matrix,
    int32_t        diag_shift,  // j_center = i - diag_shift (when use_fixed_diag != 0)
    int            use_fixed_diag,
    int32_t        half_bw,
    const uint8_t *t_ascii,
    const uint8_t *q_ascii,
    NrSwHit       *out_hit
) {
    memset(out_hit, 0, sizeof(*out_hit));
    if (L1 == 0u || L2 == 0u) return;

    size_t est_tb = full_matrix
        ? ((size_t)L1 * (size_t)L2 + 64ULL)
        : ((size_t)L1 * (size_t)(2 * half_bw + 5) + 64ULL);
    nr_dp_ensure(ctx, L1, L2, est_tb);

    const NrSeqArena *at = &ctx->seq_t;
    const NrSeqArena *aq = &ctx->seq_q;

    int32_t * restrict H_prev = ctx->H_prev;
    int32_t * restrict H_curr = ctx->H_curr;
    int32_t * restrict E_prev = ctx->E_prev;
    int32_t * restrict E_curr = ctx->E_curr;
    int32_t * restrict sub_r  = ctx->sub_row;

    for (uint32_t j = 0; j <= L2 + 1u; j++) {
        H_prev[j] = 0;
        H_curr[j] = 0;
        E_prev[j] = NR_NEG_INF;
        E_curr[j] = NR_NEG_INF;
    }

    const int32_t GO_GE = NR_GAP_OPEN + NR_GAP_EXTEND;
    const int32_t GE    = NR_GAP_EXTEND;

    int32_t best_score = 0;
    int32_t best_i = 0, best_j = 0;
    size_t  tb_off = 0;
    int32_t prev_jb = 1, prev_je = 0;

    for (uint32_t i = 1u; i <= L1; i++) {
        int32_t jb, je;
        if (full_matrix) {
            jb = 1;
            je = (int32_t)L2;
        } else {
            int32_t jc = use_fixed_diag
                ? ((int32_t)i - diag_shift)
                : (int32_t)(((int64_t)i * (int64_t)L2) / (int64_t)L1);
            jb = jc - half_bw;
            je = jc + half_bw;
            if (jb < 1) jb = 1;
            if (je > (int32_t)L2) je = (int32_t)L2;
        }

        ctx->row_jbeg[i]  = jb;
        ctx->row_jend[i]  = je;
        ctx->row_tboff[i] = tb_off;

        if (jb > je) {
            for (int32_t pj = prev_jb; pj <= prev_je; pj++) {
                H_prev[pj] = 0;
                E_prev[pj] = NR_NEG_INF;
            }
            prev_jb = 1;
            prev_je = 0;
            continue;
        }

        uint32_t ti = t_sub_off + (i - 1u);
        nr_compute_sub_row(
            at->u_u8 + (size_t)ti * 16u,
            at->u_s8 + (size_t)ti * 16u,
            (int32_t)at->b_s16[ti],
            ctx->hox_row_beta[at->bidx[ti]],
            aq->u_s8    + (size_t)q_sub_off * 16u,
            aq->v_sum64 + q_sub_off,
            aq->b_s16   + q_sub_off,
            jb - 1,
            je,
            sub_r
        );

        uint8_t * restrict tb_row = ctx->tb_buf + tb_off;
        tb_off += (size_t)(je - jb + 1);

        H_curr[jb - 1] = 0;
        E_curr[jb - 1] = NR_NEG_INF;
        int32_t F_val  = NR_NEG_INF;

        for (int32_t j = jb; j <= je; j++) {
            uint8_t tflag = 0u;

            // Vertical gap E(i, j)
            int32_t e_open = H_prev[j] - GO_GE;
            int32_t e_ext  = E_prev[j] - GE;
            int32_t e_val;
            if (e_ext > e_open) {
                e_val = e_ext;
                tflag |= NR_TB_E_EXT;
            } else {
                e_val = e_open;
            }
            E_curr[j] = e_val;

            // Horizontal gap F(i, j)
            int32_t f_open = H_curr[j - 1] - GO_GE;
            int32_t f_ext  = F_val - GE;
            if (f_ext > f_open) {
                F_val = f_ext;
                tflag |= NR_TB_F_EXT;
            } else {
                F_val = f_open;
            }

            // Diagonal match/sub M(i, j)
            int32_t m_val = H_prev[j - 1] + sub_r[j - 1];

            int32_t h_val = 0;
            uint8_t dir   = NR_TB_STOP;
            if (m_val > h_val) { h_val = m_val; dir = NR_TB_DIAG; }
            if (e_val > h_val) { h_val = e_val; dir = NR_TB_UP;   }
            if (F_val > h_val) { h_val = F_val; dir = NR_TB_LEFT; }

            H_curr[j] = h_val;
            tb_row[j - jb] = (uint8_t)(tflag | dir);

            if (h_val > best_score) {
                best_score = h_val;
                best_i = (int32_t)i;
                best_j = j;
            }
        }
        H_curr[je + 1] = 0;
        E_curr[je + 1] = NR_NEG_INF;

        // Clean any stale columns from previous row outside [jb..je]
        for (int32_t pj = prev_jb; pj < jb && pj <= prev_je; pj++) {
            H_prev[pj] = 0;
            E_prev[pj] = NR_NEG_INF;
        }
        for (int32_t pj = (je + 1 > prev_jb ? je + 1 : prev_jb); pj <= prev_je; pj++) {
            H_prev[pj] = 0;
            E_prev[pj] = NR_NEG_INF;
        }

        int32_t *tmpH = H_prev; H_prev = H_curr; H_curr = tmpH;
        int32_t *tmpE = E_prev; E_prev = E_curr; E_curr = tmpE;
        prev_jb = jb;
        prev_je = je;
    }

    if (best_score <= 0 || best_i <= 0 || best_j <= 0) return;

    // Gotoh 3-state exact traceback
    uint32_t n_ops = 0u;
    int32_t ci = best_i;
    int32_t cj = best_j;
    int state = 0; // 0 = H, 1 = E (Del), 2 = F (Ins)

    while (ci > 0 && cj > 0) {
        int32_t jb = ctx->row_jbeg[ci];
        int32_t je = ctx->row_jend[ci];
        if (cj < jb || cj > je) break;
        uint8_t t = ctx->tb_buf[ctx->row_tboff[ci] + (size_t)(cj - jb)];

        if (state == 0) {
            uint8_t dir = t & NR_TB_DIR_MASK;
            if (dir == NR_TB_STOP) break;
            if (dir == NR_TB_DIAG) {
                ctx->op_stack[n_ops++] = editopSub;
                ci--;
                cj--;
            } else if (dir == NR_TB_UP) {
                state = 1;
            } else {
                state = 2;
            }
        } else if (state == 1) {
            int ext = (t & NR_TB_E_EXT) != 0;
            ctx->op_stack[n_ops++] = editopDel;
            ci--;
            state = ext ? 1 : 0;
        } else {
            int ext = (t & NR_TB_F_EXT) != 0;
            ctx->op_stack[n_ops++] = editopIns;
            cj--;
            state = ext ? 2 : 0;
        }
    }

    if (n_ops == 0u) return;

    uint32_t b1_0 = (uint32_t)ci;
    uint32_t e1_0 = (uint32_t)best_i;
    uint32_t b2_0 = (uint32_t)cj;
    uint32_t e2_0 = (uint32_t)best_j;

    editscript *sc = edit_script_new();
    uint32_t ver_t = 0u, ver_q = 0u, matches = 0u;
    uint32_t cur_op = ctx->op_stack[n_ops - 1u];
    uint32_t cur_rl = 0u;

    for (uint32_t k = n_ops; k > 0u; k--) {
        uint32_t op = ctx->op_stack[k - 1u];
        if (op == editopSub) {
            uint8_t bt = ctx->seq_t.bidx[t_sub_off + b1_0 + ver_t];
            uint8_t bq = ctx->seq_q.bidx[q_sub_off + b2_0 + ver_q];
            if (bt == bq && bt < 4u) matches++;
            ver_t++;
            ver_q++;
        } else if (op == editopDel) {
            ver_t++;
        } else {
            ver_q++;
        }

        if (op == cur_op) {
            cur_rl++;
        } else {
            edit_script_add(&sc, cur_op, cur_rl);
            cur_op = op;
            cur_rl = 1u;
        }
    }
    if (cur_rl > 0u) edit_script_add(&sc, cur_op, cur_rl);

    // Hard structural invariant check: CIGAR lengths must sum to exact [b1_0..e1_0) x [b2_0..e2_0)
    if (b1_0 + ver_t != e1_0 || b2_0 + ver_q != e2_0) {
        free(sc);
        return;
    }
    (void)t_ascii;
    (void)q_ascii;

    out_hit->score   = best_score;
    out_hit->b1_0    = b1_0;
    out_hit->e1_0    = e1_0;
    out_hit->b2_0    = b2_0;
    out_hit->e2_0    = e2_0;
    out_hit->matches = matches;
    out_hit->script  = sc;
}

static void nr_free_hit(NrSwHit *h) {
    if (h->script) {
        free(h->script);
        h->script = NULL;
    }
}

// Exact O(L1 + L2) Pigeonhole 2x8-bit L1-cache sign-hash voter for POPCNT >= 13 (Hamming dist <= 3):
// Any 16-bit pair with <= 3 differing bits MUST differ by <= 1 bit in either lo8 or hi8!
static void nr_vote_top2_diags(
    FastNeuralCtx *ctx,
    uint32_t       t_sub_off,
    uint32_t       L1,
    uint32_t       q_sub_off,
    uint32_t       L2,
    int32_t       *out_diag1,
    uint32_t      *out_votes1,
    int32_t       *out_diag2,
    uint32_t      *out_votes2
) {
    uint32_t n_bins = ((L1 + L2) >> 5) + 4u;
    if (n_bins > ctx->diag_hist_cap) {
        uint32_t nc = ctx->diag_hist_cap ? ctx->diag_hist_cap * 2u : 2048u;
        while (nc < n_bins) nc *= 2u;
        free(ctx->diag_hist);
        ctx->diag_hist = (uint32_t *)nr_aligned_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->diag_hist_cap = nc;
    }
    memset(ctx->diag_hist, 0, (size_t)n_bins * sizeof(uint32_t));

    const uint16_t * restrict st = ctx->seq_t.sig16 + t_sub_off;
    const uint16_t * restrict sq = ctx->seq_q.sig16 + q_sub_off;
    const int16_t  * restrict bt = ctx->seq_t.b_s16 + t_sub_off;
    const int16_t  * restrict bq = ctx->seq_q.b_s16 + q_sub_off;

    // Two 256-bucket L1-cache tables (cap 512 positions/bucket to bound homopolymer repeats)
    uint16_t head_lo[256], head_hi[256];
    uint16_t cnt_lo[256],  cnt_hi[256];
    memset(head_lo, 0xFF, sizeof(head_lo));
    memset(head_hi, 0xFF, sizeof(head_hi));
    memset(cnt_lo,  0,    sizeof(cnt_lo));
    memset(cnt_hi,  0,    sizeof(cnt_hi));

    uint16_t * restrict nxt_lo = ctx->sig_head;              // reuse preallocated 32768 u16 buffer
    uint16_t * restrict nxt_hi = ctx->sig_head + 16384u;

    uint32_t step_t = (L1 > 4096u) ? 4u : 2u;
    uint32_t step_q = (L2 > 4096u) ? 4u : 2u;

    for (uint32_t i = 0; i < L1; i += step_t) {
        if (bt[i] > 256) continue;
        uint16_t s_i  = st[i];
        uint32_t lo   = s_i & 0xFFu;
        uint32_t hi   = s_i >> 8;
        uint16_t slot = (uint16_t)(i >> 1);
        if (cnt_lo[lo] < 512u) {
            nxt_lo[slot] = head_lo[lo];
            head_lo[lo]  = slot;
            cnt_lo[lo]++;
        }
        if (cnt_hi[hi] < 512u) {
            nxt_hi[slot] = head_hi[hi];
            head_hi[hi]  = slot;
            cnt_hi[hi]++;
        }
    }

    for (uint32_t j = 0; j < L2; j += step_q) {
        if (bq[j] > 256) continue;
        uint32_t s_q = (uint32_t)sq[j];
        uint32_t qlo = s_q & 0xFFu;
        uint32_t qhi = s_q >> 8;

        // Probe lo8 with 0 or 1 bit diff (covers all pairs where dist(lo) <= 1)
        for (int b = -1; b < 8; b++) {
            uint32_t clo = (b < 0) ? qlo : (qlo ^ (1u << b));
            for (uint16_t cur = head_lo[clo]; cur != 0xFFFFu; cur = nxt_lo[cur]) {
                uint32_t pos_t = (uint32_t)cur << 1;
                uint32_t eq16  = (~(s_q ^ (uint32_t)st[pos_t])) & 0xFFFFu;
                uint32_t pc    = (uint32_t)__builtin_popcount(eq16);
                if (pc >= 13u) {
                    uint32_t bin = ((uint32_t)((int32_t)pos_t - (int32_t)j + (int32_t)L2)) >> 5;
                    uint32_t w   = pc - 12u;
                    ctx->diag_hist[bin] += w;
                    if (bin + 1u < n_bins) ctx->diag_hist[bin + 1u] += w;
                }
            }
        }
        // Probe hi8 with 0 or 1 bit diff ONLY for pairs where dist(lo) >= 2 (avoids double-counting!)
        for (int b = -1; b < 8; b++) {
            uint32_t chi = (b < 0) ? qhi : (qhi ^ (1u << b));
            for (uint16_t cur = head_hi[chi]; cur != 0xFFFFu; cur = nxt_hi[cur]) {
                uint32_t pos_t = (uint32_t)cur << 1;
                uint32_t s_t   = (uint32_t)st[pos_t];
                if (__builtin_popcount((s_t ^ s_q) & 0xFFu) <= 1) continue; // already counted in lo8!
                uint32_t pc = (uint32_t)__builtin_popcount((~(s_q ^ s_t)) & 0xFFFFu);
                if (pc >= 13u) {
                    uint32_t bin = ((uint32_t)((int32_t)pos_t - (int32_t)j + (int32_t)L2)) >> 5;
                    uint32_t w   = pc - 12u;
                    ctx->diag_hist[bin] += w;
                    if (bin + 1u < n_bins) ctx->diag_hist[bin + 1u] += w;
                }
            }
        }
    }

    uint32_t best1_v = 0u, best1_b = L2 >> 5;
    for (uint32_t b = 0; b < n_bins; b++) {
        if (ctx->diag_hist[b] > best1_v) {
            best1_v = ctx->diag_hist[b];
            best1_b = b;
        }
    }
    uint32_t best2_v = 0u, best2_b = best1_b;
    for (uint32_t b = 0; b < n_bins; b++) {
        if (b + 3u >= best1_b && b <= best1_b + 3u) continue;
        if (ctx->diag_hist[b] > best2_v) {
            best2_v = ctx->diag_hist[b];
            best2_b = b;
        }
    }

    *out_diag1  = (int32_t)(best1_b << 5) - (int32_t)L2;
    *out_votes1 = best1_v;
    *out_diag2  = (int32_t)(best2_b << 5) - (int32_t)L2;
    *out_votes2 = best2_v;
}

static alignel *nr_rescue_subgap_recursive(
    FastNeuralCtx          *ctx,
    const FastNeuralConfig *cfg,
    const uint8_t          *t_seq,
    uint32_t                t_sub_off,
    uint32_t                L1,
    uint32_t                t_offset0,
    const uint8_t          *q_seq,
    uint32_t                q_sub_off,
    uint32_t                L2,
    uint32_t                q_offset0,
    const uint8_t          *full_t_v,
    const uint8_t          *full_q_v,
    int                     depth,
    uint32_t               *io_count
) {
    if (L1 < cfg->min_gap_bp || L2 < cfg->min_gap_bp) return NULL;
    if ((uint64_t)L1 > 8ULL * (uint64_t)L2 + 256ULL || (uint64_t)L2 > 8ULL * (uint64_t)L1 + 256ULL)
        return NULL;

    double log2_area = log2((double)L1 * (double)L2);
    double req_logit = (cfg->min_prob >= 0.999999) ? 14.0 :
                       ((cfg->min_prob <= 1e-6) ? -14.0 : log(cfg->min_prob / (1.0 - cfg->min_prob)));
    int32_t min_req_score = (int32_t)floor(NR_EVD_THETA + req_logit / NR_EVD_LAMBDA + NR_EVD_KAPPA * log2_area);

    nr_dp_ensure(ctx, L1, L2, 0ULL);
    nr_precompute_hox_rows(ctx, q_sub_off, L2);

    NrSwHit best;
    memset(&best, 0, sizeof(best));

    uint64_t area = (uint64_t)L1 * (uint64_t)L2;
    if (area <= 147456ULL) {
        // <= 384 x 384 bp: exact Lazy-F SIMD full-matrix score filter -> traceback only if >= min_req_score
        int32_t sc = nr_score_only_corridor(ctx, t_sub_off, L1, q_sub_off, L2, 1, 0, 0, 0);
        if (sc < min_req_score) return NULL;
        nr_run_corridor_sw(ctx, t_sub_off, L1, q_sub_off, L2, 1, 0, 0, 0, t_seq, q_seq, &best);
    } else {
        // > 384 x 384 bp gap: O(L1+L2) Pigeonhole 2x8-bit sign-hash voter + Lazy-F SIMD banded score filter
        int32_t d1 = 0, d2 = 0;
        uint32_t v1 = 0u, v2 = 0u;
        nr_vote_top2_diags(ctx, t_sub_off, L1, q_sub_off, L2, &d1, &v1, &d2, &v2);
        if (area > 262144ULL && v1 < 6u) return NULL;

        int32_t best_sc    = nr_score_only_corridor(ctx, t_sub_off, L1, q_sub_off, L2, 0, 0, 0, 72);
        int     best_fixed = 0;
        int32_t best_diag  = 0;

        if (v1 >= 6u) {
            int32_t sc1 = nr_score_only_corridor(ctx, t_sub_off, L1, q_sub_off, L2, 0, d1, 1, 72);
            if (sc1 > best_sc) {
                best_sc    = sc1;
                best_fixed = 1;
                best_diag  = d1;
            }
        }

        if (d2 != d1 && v2 >= 10u && best_sc < min_req_score) {
            int32_t sc2 = nr_score_only_corridor(ctx, t_sub_off, L1, q_sub_off, L2, 0, d2, 1, 72);
            if (sc2 > best_sc) {
                best_sc    = sc2;
                best_fixed = 1;
                best_diag  = d2;
            }
        }

        if (best_sc < min_req_score) return NULL;
        nr_run_corridor_sw(ctx, t_sub_off, L1, q_sub_off, L2, 0, best_diag, best_fixed, 72, t_seq, q_seq, &best);
    }

    if (!best.script) return NULL;

    uint32_t aln_t = best.e1_0 - best.b1_0;
    uint32_t aln_q = best.e2_0 - best.b2_0;
    if (aln_t < 24u || aln_q < 24u || best.matches < 14u) {
        nr_free_hit(&best);
        return NULL;
    }

    // Length-compensated Karlin-Altschul / Gumbel EVD Posterior Homology Gate
    double eff_score = (double)best.score - NR_EVD_KAPPA * log2_area;
    double logit     = NR_EVD_LAMBDA * (eff_score - NR_EVD_THETA);
    double prob      = (logit >= 30.0) ? 1.0 : ((logit <= -30.0) ? 0.0 : (1.0 / (1.0 + exp(-logit))));

    if (prob < cfg->min_prob) {
        nr_free_hit(&best);
        return NULL;
    }

    alignel *node   = (alignel *)malloc_or_die("neural_rescue_alignel", sizeof(alignel));
    node->next      = NULL;
    node->isTrivial = false;
    node->beg1      = (unspos)(t_offset0 + t_sub_off + best.b1_0 + 1u);
    node->end1      = (unspos)(t_offset0 + t_sub_off + best.e1_0);
    node->beg2      = (unspos)(q_offset0 + q_sub_off + best.b2_0 + 1u);
    node->end2      = (unspos)(q_offset0 + q_sub_off + best.e2_0);
    node->s         = (score)best.score;
    node->seq1      = (u8 *)full_t_v;
    node->seq2      = (u8 *)full_q_v;
    node->script    = best.script;
    node->hspId     = NEURAL_RESCUE_HSP_FLAG | (uint64_t)(++(*io_count));

    // Recursively check flanking left & right sub-gaps (depth < 2 -> up to 3 exons per gap)
    // Reuses already-computed CNN embeddings in ctx->seq_t and ctx->seq_q!
    alignel *head = node;
    alignel *tail = node;

    if (depth < 2) {
        if (best.b1_0 >= cfg->min_gap_bp && best.b2_0 >= cfg->min_gap_bp) {
            alignel *left_list = nr_rescue_subgap_recursive(
                ctx, cfg,
                t_seq, t_sub_off, best.b1_0, t_offset0,
                q_seq, q_sub_off, best.b2_0, q_offset0,
                full_t_v, full_q_v, depth + 1, io_count
            );
            if (left_list) {
                alignel *lt = left_list;
                while (lt->next) lt = lt->next;
                lt->next = head;
                head = left_list;
            }
        }
        uint32_t rem_t = L1 - best.e1_0;
        uint32_t rem_q = L2 - best.e2_0;
        if (rem_t >= cfg->min_gap_bp && rem_q >= cfg->min_gap_bp) {
            alignel *right_list = nr_rescue_subgap_recursive(
                ctx, cfg,
                t_seq, t_sub_off + best.e1_0, rem_t, t_offset0,
                q_seq, q_sub_off + best.e2_0, rem_q, q_offset0,
                full_t_v, full_q_v, depth + 1, io_count
            );
            if (right_list) {
                tail->next = right_list;
            }
        }
    }

    return head;
}

alignel *fast_neural_rescue_gap_ex(
    FastNeuralCtx          *ctx,
    const FastNeuralConfig *cfg,
    const uint8_t          *t_seq,
    uint32_t                t_len,
    uint32_t                t_offset0,
    const uint8_t          *q_seq,
    uint32_t                q_len,
    uint32_t                q_offset0,
    const uint8_t          *full_t_v,
    const uint8_t          *full_q_v,
    int                     reuse_target,
    uint32_t               *out_count
) {
    if (out_count) *out_count = 0u;
    if (!ctx || !cfg || !cfg->enabled) return NULL;
    if (t_len < cfg->min_gap_bp || q_len < cfg->min_gap_bp) return NULL;
    if (t_len > cfg->max_gap_bp || q_len > cfg->max_gap_bp) return NULL;
    if (t_len > NR_MAX_GAP_HARD || q_len > NR_MAX_GAP_HARD) return NULL;
    if ((uint64_t)t_len > 8ULL * (uint64_t)q_len + 256ULL || (uint64_t)q_len > 8ULL * (uint64_t)t_len + 256ULL)
        return NULL;

    // Never bridge across NUL contig partition boundaries in LASTZ [multiple] arenas
    if ((!reuse_target && memchr(t_seq, '\0', t_len) != NULL) || memchr(q_seq, '\0', q_len) != NULL)
        return NULL;

    if (!reuse_target) nr_encode_arena(&ctx->seq_t, t_seq, t_len);
    nr_encode_arena(&ctx->seq_q, q_seq, q_len);

    uint32_t cnt = 0u;
    alignel *res = nr_rescue_subgap_recursive(
        ctx, cfg,
        t_seq, 0u, t_len, t_offset0,
        q_seq, 0u, q_len, q_offset0,
        full_t_v ? full_t_v : t_seq,
        full_q_v ? full_q_v : q_seq,
        0, &cnt
    );
    if (out_count) *out_count = cnt;
    return res;
}

alignel *fast_neural_rescue_gap(
    FastNeuralCtx          *ctx,
    const FastNeuralConfig *cfg,
    const uint8_t          *t_seq,
    uint32_t                t_len,
    uint32_t                t_offset0,
    const uint8_t          *q_seq,
    uint32_t                q_len,
    uint32_t                q_offset0,
    const uint8_t          *full_t_v,
    const uint8_t          *full_q_v,
    uint32_t               *out_count
) {
    return fast_neural_rescue_gap_ex(
        ctx, cfg, t_seq, t_len, t_offset0, q_seq, q_len, q_offset0, full_t_v, full_q_v, 0, out_count
    );
}

// ============================================================================
// 5. Collinear Syntenic Micro-Gap Extractor & Parallel Deterministic Weaver
// ============================================================================
typedef struct {
    alignel *ptr;
    uint32_t orig_idx;
} NrAlnRef;

static int nr_cmp_alnref(const void *pa, const void *pb) {
    const alignel *a = ((const NrAlnRef *)pa)->ptr;
    const alignel *b = ((const NrAlnRef *)pb)->ptr;
    if (a->beg1 != b->beg1) return (a->beg1 < b->beg1) ? -1 : 1;
    if (a->beg2 != b->beg2) return (a->beg2 < b->beg2) ? -1 : 1;
    if (a->end1 != b->end1) return (a->end1 < b->end1) ? -1 : 1;
    if (a->end2 != b->end2) return (a->end2 < b->end2) ? -1 : 1;
    uint32_t ia = ((const NrAlnRef *)pa)->orig_idx;
    uint32_t ib = ((const NrAlnRef *)pb)->orig_idx;
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

typedef struct {
    alignel *insert_after; // NULL => prepend before head of stage1_list
    uint32_t tb, te;
    uint32_t qb, qe;
    alignel *rescued;
    uint32_t n_rescued;
} NrGapTask;

typedef struct {
    const FastNeuralConfig *cfg;
    const uint8_t          *t_v;
    const uint8_t          *q_v;
    NrGapTask              *tasks;
    size_t                  n_tasks;
} NrParBatch;

static void nr_gap_par_worker(int tid, int nth, void *arg) {
    NrParBatch *b = (NrParBatch *)arg;
    size_t beg = ((size_t)tid * b->n_tasks) / (size_t)nth;
    size_t end = ((size_t)(tid + 1) * b->n_tasks) / (size_t)nth;
    if (beg >= end) return;

    FastNeuralCtx *lctx = fast_neural_ctx_create();
    for (size_t i = beg; i < end; i++) {
        NrGapTask *tk = &b->tasks[i];
        tk->rescued = fast_neural_rescue_gap(
            lctx, b->cfg,
            b->t_v + tk->tb, tk->te - tk->tb, tk->tb,
            b->q_v + tk->qb, tk->qe - tk->qb, tk->qb,
            b->t_v, b->q_v,
            &tk->n_rescued
        );
    }
    fast_neural_ctx_destroy(lctx);
}

alignel *fast_neural_rescue_weave_align_list(
    FastNeuralCtx          *ctx,
    const FastNeuralConfig *cfg,
    alignel                *stage1_list,
    const uint8_t          *t_v,
    uint32_t                t_len,
    const uint8_t          *q_v,
    uint32_t                q_len,
    int                     bracketed_outer_ends,
    int                     allow_lead,
    int                     allow_trail,
    int                     nth,
    FastNeuralParFn         par_fn,
    uint64_t               *out_n_rescued
) {
    if (out_n_rescued) *out_n_rescued = 0ULL;
    if (!cfg || !cfg->enabled || !stage1_list || !t_v || !q_v) return stage1_list;

    size_t n = 0;
    for (alignel *a = stage1_list; a != NULL; a = a->next) n++;
    if (n == 0u) return stage1_list;

    NrAlnRef *refs = (NrAlnRef *)malloc(n * sizeof(NrAlnRef));
    if (!refs) { perror("malloc NrAlnRef"); exit(1); }
    size_t ix = 0;
    for (alignel *a = stage1_list; a != NULL; a = a->next) {
        refs[ix].ptr      = a;
        refs[ix].orig_idx = (uint32_t)ix;
        ix++;
    }
    qsort(refs, n, sizeof(NrAlnRef), nr_cmp_alnref);

    // K=32 lookback local collinear successor pairing:
    // For each alignment i, find its closest valid collinear successor j > i (within 32 neighbors)
    // minimizing |(tb_j - te_i) - (qb_j - qe_i)| + 0.25 * ((tb_j - te_i) + (qb_j - qe_i))
    size_t cap_tasks = n + 4u;
    NrGapTask *tasks = (NrGapTask *)calloc(cap_tasks, sizeof(NrGapTask));
    if (!tasks) { perror("calloc NrGapTask"); exit(1); }
    size_t n_tasks = 0u;

    if (bracketed_outer_ends && allow_lead) {
        const alignel *first = refs[0].ptr;
        uint32_t tb = 0u;
        uint32_t te = (uint32_t)(first->beg1 - 1u);
        uint32_t qb = 0u;
        uint32_t qe = (uint32_t)(first->beg2 - 1u);
        if (te >= tb + cfg->min_gap_bp && qe >= qb + cfg->min_gap_bp &&
            (te - tb) <= cfg->max_gap_bp && (qe - qb) <= cfg->max_gap_bp) {
            tasks[n_tasks].insert_after = NULL;
            tasks[n_tasks].tb = tb;
            tasks[n_tasks].te = te;
            tasks[n_tasks].qb = qb;
            tasks[n_tasks].qe = qe;
            n_tasks++;
        }
    }

    for (size_t i = 0; i < n; i++) {
        alignel *ai = refs[i].ptr;
        uint32_t te_i = (uint32_t)ai->end1;
        uint32_t qe_i = (uint32_t)ai->end2;

        size_t   best_j = (size_t)-1;
        uint64_t best_cost = UINT64_MAX;
        size_t   j_lim = (i + 32u < n) ? (i + 32u) : n;

        for (size_t j = i + 1u; j < j_lim; j++) {
            const alignel *aj = refs[j].ptr;
            int64_t dt = (int64_t)(aj->beg1 - 1u) - (int64_t)te_i;
            int64_t dq = (int64_t)(aj->beg2 - 1u) - (int64_t)qe_i;
            if (dt > (int64_t)cfg->max_gap_bp) break; // sorted by beg1 -> all later j have larger dt
            if (dt < -16 || dq < -16 || dq > (int64_t)cfg->max_gap_bp) continue;

            uint64_t adt = (dt > 0) ? (uint64_t)dt : 0ULL;
            uint64_t adq = (dq > 0) ? (uint64_t)dq : 0ULL;
            if (adt > 8ULL * adq + 256ULL || adq > 8ULL * adt + 256ULL) continue;

            uint64_t diff = (adt > adq) ? (adt - adq) : (adq - adt);
            uint64_t cost = diff * 4ULL + adt + adq;
            if (cost < best_cost) {
                best_cost = cost;
                best_j    = j;
            }
        }

        if (best_j == (size_t)-1) continue;
        const alignel *aj = refs[best_j].ptr;
        if ((int64_t)(aj->beg1 - 1u) < (int64_t)te_i || (int64_t)(aj->beg2 - 1u) < (int64_t)qe_i)
            continue;

        uint32_t dt = (uint32_t)(aj->beg1 - 1u) - te_i;
        uint32_t dq = (uint32_t)(aj->beg2 - 1u) - qe_i;
        if (dt < cfg->min_gap_bp || dq < cfg->min_gap_bp) continue;
        if (dt > cfg->max_gap_bp || dq > cfg->max_gap_bp) continue;

        // Ensure no intermediate alignment already covers > 20% of both target & query gap
        int covered = 0;
        for (size_t m = i + 1u; m < best_j; m++) {
            const alignel *am = refs[m].ptr;
            int64_t ov_t = (int64_t)(am->end1 < (aj->beg1 - 1u) ? am->end1 : (aj->beg1 - 1u))
                         - (int64_t)((am->beg1 - 1u) > te_i ? (am->beg1 - 1u) : te_i);
            int64_t ov_q = (int64_t)(am->end2 < (aj->beg2 - 1u) ? am->end2 : (aj->beg2 - 1u))
                         - (int64_t)((am->beg2 - 1u) > qe_i ? (am->beg2 - 1u) : qe_i);
            if (ov_t * 5 > (int64_t)dt && ov_q * 5 > (int64_t)dq) {
                covered = 1;
                break;
            }
        }
        if (covered) continue;

        if (memchr(t_v + te_i, '\0', dt) != NULL || memchr(q_v + qe_i, '\0', dq) != NULL)
            continue;

        tasks[n_tasks].insert_after = ai;
        tasks[n_tasks].tb = te_i;
        tasks[n_tasks].te = te_i + dt;
        tasks[n_tasks].qb = qe_i;
        tasks[n_tasks].qe = qe_i + dq;
        n_tasks++;
    }

    if (bracketed_outer_ends && allow_trail) {
        // Find rightmost end1 anchor
        alignel *last = refs[n - 1u].ptr;
        for (size_t i = 0; i < n; i++) {
            if (refs[i].ptr->end1 > last->end1 && refs[i].ptr->end2 >= last->end2)
                last = refs[i].ptr;
        }
        uint32_t tb = (uint32_t)last->end1;
        uint32_t te = t_len;
        uint32_t qb = (uint32_t)last->end2;
        uint32_t qe = q_len;
        if (te >= tb + cfg->min_gap_bp && qe >= qb + cfg->min_gap_bp &&
            (te - tb) <= cfg->max_gap_bp && (qe - qb) <= cfg->max_gap_bp) {
            tasks[n_tasks].insert_after = last;
            tasks[n_tasks].tb = tb;
            tasks[n_tasks].te = te;
            tasks[n_tasks].qb = qb;
            tasks[n_tasks].qe = qe;
            n_tasks++;
        }
    }

    free(refs);

    if (n_tasks == 0u) {
        free(tasks);
        return stage1_list;
    }

    if (nth >= 2 && par_fn != NULL && n_tasks >= 4u) {
        NrParBatch batch = { cfg, t_v, q_v, tasks, n_tasks };
        int use_nth = ((size_t)nth > n_tasks) ? (int)n_tasks : nth;
        if (use_nth > 64) use_nth = 64;
        par_fn(nr_gap_par_worker, &batch, use_nth);
    } else {
        FastNeuralCtx *use_ctx = ctx ? ctx : fast_neural_ctx_create();
        for (size_t i = 0; i < n_tasks; i++) {
            NrGapTask *tk = &tasks[i];
            tk->rescued = fast_neural_rescue_gap(
                use_ctx, cfg,
                t_v + tk->tb, tk->te - tk->tb, tk->tb,
                q_v + tk->qb, tk->qe - tk->qb, tk->qb,
                t_v, q_v,
                &tk->n_rescued
            );
        }
        if (!ctx) fast_neural_ctx_destroy(use_ctx);
    }

    // Deterministically weave rescued alignments into stage1_list & re-number neural hspIds sequentially
    uint64_t total_rescued = 0ULL;
    for (size_t i = 0; i < n_tasks; i++) {
        alignel *r = tasks[i].rescued;
        if (!r) continue;
        alignel *rt = r;
        for (;;) {
            total_rescued++;
            rt->hspId = NEURAL_RESCUE_HSP_FLAG | total_rescued;
            if (!rt->next) break;
            rt = rt->next;
        }
        if (tasks[i].insert_after == NULL) {
            rt->next = stage1_list;
            stage1_list = r;
        } else {
            rt->next = tasks[i].insert_after->next;
            tasks[i].insert_after->next = r;
        }
    }

    free(tasks);
    if (out_n_rescued) *out_n_rescued = total_rescued;
    return stage1_list;
}
