#include "twilight_engine_a.h"
#include "twilight_weights_a.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#endif

static inline int32_t twi_a_clamp_u7(int32_t v) {
    return (v < 0) ? 0 : ((v > 127) ? 127 : v);
}

// ============================================================================
// Pre-packed VNNI-4 / SME-4 weight tables for zero-horizontal-reduction Matrix/SIMD GEMM:
//   - ARMv9 SME USMOPA (512-bit SVL, e.g. LineShine LingKun LX2) & AVX-512 VNNI:
//       [N/16][K/4][16][4] (64 bytes per Z-vector = 16 out_ch x 4 k_step)
//   - AVX2:
//       [N/8][K/4][8][4]   (32 bytes per YMM      =  8 out_ch x 4 k_step)
// Total packed memory: ~72 KB (fits 100% inside L1/L2 cache!).
// ============================================================================
#if defined(__ARM_FEATURE_SME) || defined(__AVX512VNNI__)

static int8_t g_pk_stem[4][16][64] __attribute__((aligned(64))); // N=64 (4x16), K=64  (16x4)
static int8_t g_pk_b0  [4][48][64] __attribute__((aligned(64))); // N=64 (4x16), K=192 (48x4)
static int8_t g_pk_b1  [4][48][64] __attribute__((aligned(64)));
static int8_t g_pk_b2  [4][48][64] __attribute__((aligned(64)));
static int8_t g_pk_b3  [4][48][64] __attribute__((aligned(64)));
static int8_t g_pk_ctx [4][16][64] __attribute__((aligned(64))); // N=64 (4x16), K=64  (16x4)
static int8_t g_pk_fc1 [4][64][64] __attribute__((aligned(64))); // N=64 (4x16), K=256 (64x4)

static pthread_once_t g_twi_a_once = PTHREAD_ONCE_INIT;

static void pack_vnni16(const int8_t *src_nk, int K, int8_t (*dst)[64], int k4) {
    // dst layout: [nb = 0..3][g = 0..k4-1][j*4 + r] = src[(nb*16 + j)*K + 4*g + r]
    for (int nb = 0; nb < 4; nb++) {
        for (int g = 0; g < k4; g++) {
            int8_t *blk = dst[nb * k4 + g];
            for (int j = 0; j < 16; j++) {
                const int8_t *wrow = src_nk + (nb * 16 + j) * K + 4 * g;
                blk[4 * j + 0] = wrow[0];
                blk[4 * j + 1] = wrow[1];
                blk[4 * j + 2] = wrow[2];
                blk[4 * j + 3] = wrow[3];
            }
        }
    }
}

static void twi_a_init_packed(void) {
    pack_vnni16(g_twi_stem_w,  64, &g_pk_stem[0][0], 16);
    pack_vnni16(g_twi_b0_w,   192, &g_pk_b0[0][0],   48);
    pack_vnni16(g_twi_b1_w,   192, &g_pk_b1[0][0],   48);
    pack_vnni16(g_twi_b2_w,   192, &g_pk_b2[0][0],   48);
    pack_vnni16(g_twi_b3_w,   192, &g_pk_b3[0][0],   48);
    pack_vnni16(g_twi_ctx_w,   64, &g_pk_ctx[0][0],  16);
    pack_vnni16(g_twi_fc1_w,  256, &g_pk_fc1[0][0],  64);
}

#endif

#if defined(__ARM_FEATURE_SME)

// LineShine LingKun LX2 ARMv9 SME outer-product 2D ZA tile GEMM (512-bit SVL -> 16x16 ZA0.S..ZA3.S tiles):
// Accumulates 16 sequence rows x 64 output channels simultaneously in ZA0.S..ZA3.S (1,024 MACs / USMOPA!).
__arm_locally_streaming __arm_new("za")
static int gemm_m16_k_64_sme_tiles(
    const uint8_t * restrict x_mk,
    int M16,
    int K,
    const int8_t (* restrict w_pk)[64],
    const int32_t * restrict bias64,
    int shift,
    uint8_t * restrict y_m64
) {
    if (svcntb() != 64u) return 0; // require 512-bit Streaming SVE / ZA (LineShine LX2)
    const int k4 = K >> 2;
    const svbool_t p8  = svptrue_b8();
    const svbool_t p32 = svptrue_b32();
    const int32_t rnd  = 1 << (shift - 1);

    const int8_t (*w0)[64] = w_pk + 0 * k4;
    const int8_t (*w1)[64] = w_pk + 1 * k4;
    const int8_t (*w2)[64] = w_pk + 2 * k4;
    const int8_t (*w3)[64] = w_pk + 3 * k4;

    uint8_t x_col64[64] __attribute__((aligned(64)));
    int32_t row_out[16] __attribute__((aligned(64)));

    for (int m0 = 0; m0 < M16; m0 += 16) {
        svzero_za();
        for (int g = 0; g < k4; g++) {
            for (int r = 0; r < 16; r++) {
                const uint8_t *src4 = x_mk + (size_t)(m0 + r) * K + 4 * g;
                x_col64[4 * r + 0] = src4[0];
                x_col64[4 * r + 1] = src4[1];
                x_col64[4 * r + 2] = src4[2];
                x_col64[4 * r + 3] = src4[3];
            }
            svuint8_t zn = svld1_u8(p8, x_col64);
            svusmopa_za32_u8_m(0, p8, p8, zn, svld1_s8(p8, w0[g]));
            svusmopa_za32_u8_m(1, p8, p8, zn, svld1_s8(p8, w1[g]));
            svusmopa_za32_u8_m(2, p8, p8, zn, svld1_s8(p8, w2[g]));
            svusmopa_za32_u8_m(3, p8, p8, zn, svld1_s8(p8, w3[g]));
        }

        const svint32_t zb = svdup_n_s32(0);
        for (int r = 0; r < 16; r++) {
            uint8_t *dst = y_m64 + (size_t)(m0 + r) * 64;
            svst1_s32(p32, row_out, svread_hor_za32_s32_m(zb, p32, 0, (uint32_t)r));
            for (int j = 0; j < 16; j++) dst[ 0 + j] = (uint8_t)twi_a_clamp_u7((row_out[j] + bias64[ 0 + j] + rnd) >> shift);
            svst1_s32(p32, row_out, svread_hor_za32_s32_m(zb, p32, 1, (uint32_t)r));
            for (int j = 0; j < 16; j++) dst[16 + j] = (uint8_t)twi_a_clamp_u7((row_out[j] + bias64[16 + j] + rnd) >> shift);
            svst1_s32(p32, row_out, svread_hor_za32_s32_m(zb, p32, 2, (uint32_t)r));
            for (int j = 0; j < 16; j++) dst[32 + j] = (uint8_t)twi_a_clamp_u7((row_out[j] + bias64[32 + j] + rnd) >> shift);
            svst1_s32(p32, row_out, svread_hor_za32_s32_m(zb, p32, 3, (uint32_t)r));
            for (int j = 0; j < 16; j++) dst[48 + j] = (uint8_t)twi_a_clamp_u7((row_out[j] + bias64[48 + j] + rnd) >> shift);
        }
    }
    return 1;
}

#elif defined(__AVX512VNNI__)

static inline void store_4zmm_clamped_u8(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3,
    int shift, uint8_t *dst64
) {
    const __m512i rnd  = _mm512_set1_epi32(1 << (shift - 1));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i hi   = _mm512_set1_epi32(127);

    a0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(a0, rnd), shift), zero), hi);
    a1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(a1, rnd), shift), zero), hi);
    a2 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(a2, rnd), shift), zero), hi);
    a3 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(a3, rnd), shift), zero), hi);

    _mm_storeu_si128((__m128i *)(dst64 +  0), _mm512_cvtepi32_epi8(a0));
    _mm_storeu_si128((__m128i *)(dst64 + 16), _mm512_cvtepi32_epi8(a1));
    _mm_storeu_si128((__m128i *)(dst64 + 32), _mm512_cvtepi32_epi8(a2));
    _mm_storeu_si128((__m128i *)(dst64 + 48), _mm512_cvtepi32_epi8(a3));
}

// High-MFU 4-row-unrolled AVX-512 VNNI GEMM: [M, K] uint8 x [64, K] int8 -> [M, 64] uint8
// Holds 16 ZMM accumulators (4 rows x 64 channels) simultaneously in zmm registers!
static void gemm_m_k_64_vnni(
    const uint8_t * restrict x_mk,
    int M,
    int K,
    const int8_t (* restrict w_pk)[64], // [4 * (K/4)][64]
    const int32_t * restrict bias64,
    int shift,
    uint8_t * restrict y_m64
) {
    const int k4 = K >> 2;
    const int8_t (*w0)[64] = w_pk + 0 * k4;
    const int8_t (*w1)[64] = w_pk + 1 * k4;
    const int8_t (*w2)[64] = w_pk + 2 * k4;
    const int8_t (*w3)[64] = w_pk + 3 * k4;

    const __m512i b0 = _mm512_loadu_si512((const __m512i *)(bias64 +  0));
    const __m512i b1 = _mm512_loadu_si512((const __m512i *)(bias64 + 16));
    const __m512i b2 = _mm512_loadu_si512((const __m512i *)(bias64 + 32));
    const __m512i b3 = _mm512_loadu_si512((const __m512i *)(bias64 + 48));

    int m = 0;
    for (; m + 4 <= M; m += 4) {
        __m512i r0c0 = b0, r0c1 = b1, r0c2 = b2, r0c3 = b3;
        __m512i r1c0 = b0, r1c1 = b1, r1c2 = b2, r1c3 = b3;
        __m512i r2c0 = b0, r2c1 = b1, r2c2 = b2, r2c3 = b3;
        __m512i r3c0 = b0, r3c1 = b1, r3c2 = b2, r3c3 = b3;

        const uint8_t *p0 = x_mk + (size_t)(m + 0) * K;
        const uint8_t *p1 = x_mk + (size_t)(m + 1) * K;
        const uint8_t *p2 = x_mk + (size_t)(m + 2) * K;
        const uint8_t *p3 = x_mk + (size_t)(m + 3) * K;

        for (int g = 0; g < k4; g++) {
            int32_t u0, u1, u2, u3;
            memcpy(&u0, p0 + 4 * g, 4);
            memcpy(&u1, p1 + 4 * g, 4);
            memcpy(&u2, p2 + 4 * g, 4);
            memcpy(&u3, p3 + 4 * g, 4);

            const __m512i a0 = _mm512_set1_epi32(u0);
            const __m512i a1 = _mm512_set1_epi32(u1);
            const __m512i a2 = _mm512_set1_epi32(u2);
            const __m512i a3 = _mm512_set1_epi32(u3);

            const __m512i wv0 = _mm512_load_si512((const __m512i *)w0[g]);
            const __m512i wv1 = _mm512_load_si512((const __m512i *)w1[g]);
            const __m512i wv2 = _mm512_load_si512((const __m512i *)w2[g]);
            const __m512i wv3 = _mm512_load_si512((const __m512i *)w3[g]);

            r0c0 = _mm512_dpbusd_epi32(r0c0, a0, wv0);
            r0c1 = _mm512_dpbusd_epi32(r0c1, a0, wv1);
            r0c2 = _mm512_dpbusd_epi32(r0c2, a0, wv2);
            r0c3 = _mm512_dpbusd_epi32(r0c3, a0, wv3);

            r1c0 = _mm512_dpbusd_epi32(r1c0, a1, wv0);
            r1c1 = _mm512_dpbusd_epi32(r1c1, a1, wv1);
            r1c2 = _mm512_dpbusd_epi32(r1c2, a1, wv2);
            r1c3 = _mm512_dpbusd_epi32(r1c3, a1, wv3);

            r2c0 = _mm512_dpbusd_epi32(r2c0, a2, wv0);
            r2c1 = _mm512_dpbusd_epi32(r2c1, a2, wv1);
            r2c2 = _mm512_dpbusd_epi32(r2c2, a2, wv2);
            r2c3 = _mm512_dpbusd_epi32(r2c3, a2, wv3);

            r3c0 = _mm512_dpbusd_epi32(r3c0, a3, wv0);
            r3c1 = _mm512_dpbusd_epi32(r3c1, a3, wv1);
            r3c2 = _mm512_dpbusd_epi32(r3c2, a3, wv2);
            r3c3 = _mm512_dpbusd_epi32(r3c3, a3, wv3);
        }

        store_4zmm_clamped_u8(r0c0, r0c1, r0c2, r0c3, shift, y_m64 + (size_t)(m + 0) * 64);
        store_4zmm_clamped_u8(r1c0, r1c1, r1c2, r1c3, shift, y_m64 + (size_t)(m + 1) * 64);
        store_4zmm_clamped_u8(r2c0, r2c1, r2c2, r2c3, shift, y_m64 + (size_t)(m + 2) * 64);
        store_4zmm_clamped_u8(r3c0, r3c1, r3c2, r3c3, shift, y_m64 + (size_t)(m + 3) * 64);
    }

    for (; m < M; m++) {
        __m512i c0 = b0, c1 = b1, c2 = b2, c3 = b3;
        const uint8_t *p = x_mk + (size_t)m * K;
        for (int g = 0; g < k4; g++) {
            int32_t u;
            memcpy(&u, p + 4 * g, 4);
            const __m512i a = _mm512_set1_epi32(u);
            c0 = _mm512_dpbusd_epi32(c0, a, _mm512_load_si512((const __m512i *)w0[g]));
            c1 = _mm512_dpbusd_epi32(c1, a, _mm512_load_si512((const __m512i *)w1[g]));
            c2 = _mm512_dpbusd_epi32(c2, a, _mm512_load_si512((const __m512i *)w2[g]));
            c3 = _mm512_dpbusd_epi32(c3, a, _mm512_load_si512((const __m512i *)w3[g]));
        }
        store_4zmm_clamped_u8(c0, c1, c2, c3, shift, y_m64 + (size_t)m * 64);
    }
}

#elif defined(__AVX2__)

static int8_t g_pk2_stem[8][16][32] __attribute__((aligned(32))); // N=64 (8x8), K=64  (16x4)
static int8_t g_pk2_b0  [8][48][32] __attribute__((aligned(32))); // N=64 (8x8), K=192 (48x4)
static int8_t g_pk2_b1  [8][48][32] __attribute__((aligned(32)));
static int8_t g_pk2_b2  [8][48][32] __attribute__((aligned(32)));
static int8_t g_pk2_b3  [8][48][32] __attribute__((aligned(32)));
static int8_t g_pk2_ctx [8][16][32] __attribute__((aligned(32)));
static int8_t g_pk2_fc1 [8][64][32] __attribute__((aligned(32)));

static pthread_once_t g_twi_a_once = PTHREAD_ONCE_INIT;

static void pack_vnni8(const int8_t *src_nk, int K, int8_t (*dst)[32], int k4) {
    for (int nb = 0; nb < 8; nb++) {
        for (int g = 0; g < k4; g++) {
            int8_t *blk = dst[nb * k4 + g];
            for (int j = 0; j < 8; j++) {
                const int8_t *wrow = src_nk + (nb * 8 + j) * K + 4 * g;
                blk[4 * j + 0] = wrow[0];
                blk[4 * j + 1] = wrow[1];
                blk[4 * j + 2] = wrow[2];
                blk[4 * j + 3] = wrow[3];
            }
        }
    }
}

static void twi_a_init_packed(void) {
    pack_vnni8(g_twi_stem_w,  64, &g_pk2_stem[0][0], 16);
    pack_vnni8(g_twi_b0_w,   192, &g_pk2_b0[0][0],   48);
    pack_vnni8(g_twi_b1_w,   192, &g_pk2_b1[0][0],   48);
    pack_vnni8(g_twi_b2_w,   192, &g_pk2_b2[0][0],   48);
    pack_vnni8(g_twi_b3_w,   192, &g_pk2_b3[0][0],   48);
    pack_vnni8(g_twi_ctx_w,   64, &g_pk2_ctx[0][0],  16);
    pack_vnni8(g_twi_fc1_w,  256, &g_pk2_fc1[0][0],  64);
}

// Saturation-free AVX2 GEMM (`u8 in [0,127] x s8 in [-127,127]`: |a0*w0 + a1*w1| <= 32258 < 32767!)
static void gemm_m_k_64_avx2(
    const uint8_t * restrict x_mk,
    int M,
    int K,
    const int8_t (* restrict w_pk)[32], // [8 * (K/4)][32]
    const int32_t * restrict bias64,
    int shift,
    uint8_t * restrict y_m64
) {
    const int k4 = K >> 2;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i rnd    = _mm256_set1_epi32(1 << (shift - 1));
    const __m256i zero   = _mm256_setzero_si256();
    const __m256i hi     = _mm256_set1_epi32(127);

    for (int m = 0; m < M; m++) {
        const uint8_t *p = x_mk + (size_t)m * K;
        uint8_t *dst = y_m64 + (size_t)m * 64;

        for (int half = 0; half < 2; half++) {
            const int b_base = half * 4;
            __m256i c0 = _mm256_loadu_si256((const __m256i *)(bias64 + (b_base + 0) * 8));
            __m256i c1 = _mm256_loadu_si256((const __m256i *)(bias64 + (b_base + 1) * 8));
            __m256i c2 = _mm256_loadu_si256((const __m256i *)(bias64 + (b_base + 2) * 8));
            __m256i c3 = _mm256_loadu_si256((const __m256i *)(bias64 + (b_base + 3) * 8));

            const int8_t (*w0)[32] = w_pk + (b_base + 0) * k4;
            const int8_t (*w1)[32] = w_pk + (b_base + 1) * k4;
            const int8_t (*w2)[32] = w_pk + (b_base + 2) * k4;
            const int8_t (*w3)[32] = w_pk + (b_base + 3) * k4;

            for (int g = 0; g < k4; g++) {
                int32_t u;
                memcpy(&u, p + 4 * g, 4);
                const __m256i a = _mm256_set1_epi32(u);

                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_load_si256((const __m256i *)w0[g])), ones16));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_load_si256((const __m256i *)w1[g])), ones16));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_load_si256((const __m256i *)w2[g])), ones16));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_load_si256((const __m256i *)w3[g])), ones16));
            }

            c0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c0, rnd), shift), zero), hi);
            c1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c1, rnd), shift), zero), hi);
            c2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c2, rnd), shift), zero), hi);
            c3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(c3, rnd), shift), zero), hi);

            int32_t tmp[32];
            _mm256_storeu_si256((__m256i *)(tmp +  0), c0);
            _mm256_storeu_si256((__m256i *)(tmp +  8), c1);
            _mm256_storeu_si256((__m256i *)(tmp + 16), c2);
            _mm256_storeu_si256((__m256i *)(tmp + 24), c3);
            for (int j = 0; j < 32; j++) {
                dst[half * 32 + j] = (uint8_t)tmp[j];
            }
        }
    }
}

#endif // SIMD packing

// Portable bit-exact Scalar C99 reference (also used on non-x86 hosts without SME)
static void gemm_m_k_64_scalar(
    const uint8_t * restrict x_mk,
    int M,
    int K,
    const int8_t  * restrict w_64_k,
    const int32_t * restrict bias64,
    int shift,
    uint8_t * restrict y_m64
) {
    const int32_t rnd = 1 << (shift - 1);
    for (int m = 0; m < M; m++) {
        const uint8_t *xr = x_mk + (size_t)m * K;
        uint8_t *yr = y_m64 + (size_t)m * 64;
        for (int n = 0; n < 64; n++) {
            const int8_t *wr = w_64_k + (size_t)n * K;
            int32_t acc = bias64[n];
            for (int k = 0; k < K; k++) {
                acc += (int32_t)xr[k] * (int32_t)wr[k];
            }
            yr[n] = (uint8_t)twi_a_clamp_u7((acc + rnd) >> shift);
        }
    }
}

const char *twilight_engine_a_isa_name(void) {
#if defined(__ARM_FEATURE_SME)
    return "ARMv9-SME-USMOPA";
#elif defined(__AVX512VNNI__)
    return "AVX-512-VNNI";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

int32_t twilight_engine_a_default_q10(void) {
    return (int32_t)TWI_A_DEFAULT_Q10;
}

int32_t twilight_classical_default_q10(void) {
    return (int32_t)TWI_CLS_DEFAULT_Q10;
}

int32_t twilight_classical_eval_one(const uint8_t *x_ctx) {
    int32_t acc = (int32_t)TWI_CLS_BIAS_Q10;
    for (int j = 0; j < 16; j++) {
        int32_t c = (int32_t)x_ctx[j];
        int32_t csq = (c * c) >> 7;
        acc += c * g_twi_cls_w32[j] + csq * g_twi_cls_w32[16 + j];
    }
    return acc;
}

double twilight_engine_a_default_prob(void) {
    return (double)TWI_A_DEFAULT_PROB;
}

int32_t twilight_engine_a_prob_to_q10(double prob) {
    if (prob <= 0.0) return (int32_t)TWI_A_DEFAULT_Q10;
    if (prob >= 0.999999) prob = 0.999999;
    if (prob <= 0.000001) prob = 0.000001;
    double lg = log(prob / (1.0 - prob));
    return (int32_t)lrint(lg * 1024.0);
}

static inline void build_im2col_k3(
    const uint8_t * restrict src, // [192, C]
    int C,
    int dil,
    uint8_t * restrict dst        // [192, 3*C]
) {
    const size_t c_bytes = (size_t)C;
    const size_t row_dst = (size_t)(3 * C);
    for (int k = 0; k < TWI_SEQ_LEN; k++) {
        uint8_t *d = dst + (size_t)k * row_dst;
        if (k >= dil) memcpy(d, src + (size_t)(k - dil) * c_bytes, c_bytes);
        else          memset(d, 0, c_bytes);

        memcpy(d + c_bytes, src + (size_t)k * c_bytes, c_bytes);

        if (k + dil < TWI_SEQ_LEN) memcpy(d + 2 * c_bytes, src + (size_t)(k + dil) * c_bytes, c_bytes);
        else                       memset(d + 2 * c_bytes, 0, c_bytes);
    }
}

int32_t twilight_engine_a_eval_one(
    const uint8_t *x_seq,
    const uint8_t *x_ctx
) {
#if defined(__ARM_FEATURE_SME) || defined(__AVX512VNNI__) || defined(__AVX2__)
    pthread_once(&g_twi_a_once, twi_a_init_packed);
#endif

    // Stack-resident L1 buffers (~98 KB total -> 100% L1/L2 cache-resident per thread!)
    uint8_t stem_in[TWI_SEQ_LEN * 64]  __attribute__((aligned(64)));
    uint8_t h_buf  [TWI_SEQ_LEN * 64]  __attribute__((aligned(64)));
    uint8_t z_col  [TWI_SEQ_LEN * 192] __attribute__((aligned(64)));
    uint8_t delta  [TWI_SEQ_LEN * 64]  __attribute__((aligned(64)));

    // 1. Build Stem input [192, 64] = [x(k-1)(16), x(k)(16), x(k+1)(16), ctx(16)]
    for (int k = 0; k < TWI_SEQ_LEN; k++) {
        uint8_t *d = stem_in + (size_t)k * 64;
        if (k >= 1) memcpy(d + 0, x_seq + (size_t)(k - 1) * 16, 16);
        else        memset(d + 0, 0, 16);
        memcpy(d + 16, x_seq + (size_t)k * 16, 16);
        if (k + 1 < TWI_SEQ_LEN) memcpy(d + 32, x_seq + (size_t)(k + 1) * 16, 16);
        else                     memset(d + 32, 0, 16);
        memcpy(d + 48, x_ctx, 16);
    }

#if defined(__ARM_FEATURE_SME)
    if (gemm_m16_k_64_sme_tiles(stem_in, TWI_SEQ_LEN, 64, &g_pk_stem[0][0], g_twi_stem_b, 8, h_buf)) {
        const int dils[4] = { 1, 2, 4, 8 };
        const int8_t (*b_pks[4])[64] = { &g_pk_b0[0][0], &g_pk_b1[0][0], &g_pk_b2[0][0], &g_pk_b3[0][0] };
        const int32_t *b_bs[4] = { g_twi_b0_b, g_twi_b1_b, g_twi_b2_b, g_twi_b3_b };
        for (int bi = 0; bi < 4; bi++) {
            build_im2col_k3(h_buf, 64, dils[bi], z_col);
            gemm_m16_k_64_sme_tiles(z_col, TWI_SEQ_LEN, 192, b_pks[bi], b_bs[bi], 9, delta);
            for (int i = 0; i < TWI_SEQ_LEN * 64; i++) {
                h_buf[i] = (uint8_t)twi_a_clamp_u7((int32_t)h_buf[i] + (int32_t)delta[i] - 16);
            }
        }
    } else {
        gemm_m_k_64_scalar(stem_in, TWI_SEQ_LEN, 64, g_twi_stem_w, g_twi_stem_b, 8, h_buf);
        const int dils[4] = { 1, 2, 4, 8 };
        const int8_t  *b_ws[4] = { g_twi_b0_w, g_twi_b1_w, g_twi_b2_w, g_twi_b3_w };
        const int32_t *b_bs[4] = { g_twi_b0_b, g_twi_b1_b, g_twi_b2_b, g_twi_b3_b };
        for (int bi = 0; bi < 4; bi++) {
            build_im2col_k3(h_buf, 64, dils[bi], z_col);
            gemm_m_k_64_scalar(z_col, TWI_SEQ_LEN, 192, b_ws[bi], b_bs[bi], 9, delta);
            for (int i = 0; i < TWI_SEQ_LEN * 64; i++) {
                h_buf[i] = (uint8_t)twi_a_clamp_u7((int32_t)h_buf[i] + (int32_t)delta[i] - 16);
            }
        }
    }
#elif defined(__AVX512VNNI__)
    gemm_m_k_64_vnni(stem_in, TWI_SEQ_LEN, 64, &g_pk_stem[0][0], g_twi_stem_b, 8, h_buf);

    const int dils[4] = { 1, 2, 4, 8 };
    const int8_t (*b_pks[4])[64] = { &g_pk_b0[0][0], &g_pk_b1[0][0], &g_pk_b2[0][0], &g_pk_b3[0][0] };
    const int32_t *b_bs[4] = { g_twi_b0_b, g_twi_b1_b, g_twi_b2_b, g_twi_b3_b };

    for (int bi = 0; bi < 4; bi++) {
        build_im2col_k3(h_buf, 64, dils[bi], z_col);
        gemm_m_k_64_vnni(z_col, TWI_SEQ_LEN, 192, b_pks[bi], b_bs[bi], 9, delta);
        for (int i = 0; i < TWI_SEQ_LEN * 64; i++) {
            h_buf[i] = (uint8_t)twi_a_clamp_u7((int32_t)h_buf[i] + (int32_t)delta[i] - 16);
        }
    }
#elif defined(__AVX2__)
    gemm_m_k_64_avx2(stem_in, TWI_SEQ_LEN, 64, &g_pk2_stem[0][0], g_twi_stem_b, 8, h_buf);

    const int dils[4] = { 1, 2, 4, 8 };
    const int8_t (*b_pks[4])[32] = { &g_pk2_b0[0][0], &g_pk2_b1[0][0], &g_pk2_b2[0][0], &g_pk2_b3[0][0] };
    const int32_t *b_bs[4] = { g_twi_b0_b, g_twi_b1_b, g_twi_b2_b, g_twi_b3_b };

    for (int bi = 0; bi < 4; bi++) {
        build_im2col_k3(h_buf, 64, dils[bi], z_col);
        gemm_m_k_64_avx2(z_col, TWI_SEQ_LEN, 192, b_pks[bi], b_bs[bi], 9, delta);
        for (int i = 0; i < TWI_SEQ_LEN * 64; i++) {
            h_buf[i] = (uint8_t)twi_a_clamp_u7((int32_t)h_buf[i] + (int32_t)delta[i] - 16);
        }
    }
#else
    gemm_m_k_64_scalar(stem_in, TWI_SEQ_LEN, 64, g_twi_stem_w, g_twi_stem_b, 8, h_buf);

    const int dils[4] = { 1, 2, 4, 8 };
    const int8_t  *b_ws[4] = { g_twi_b0_w, g_twi_b1_w, g_twi_b2_w, g_twi_b3_w };
    const int32_t *b_bs[4] = { g_twi_b0_b, g_twi_b1_b, g_twi_b2_b, g_twi_b3_b };

    for (int bi = 0; bi < 4; bi++) {
        build_im2col_k3(h_buf, 64, dils[bi], z_col);
        gemm_m_k_64_scalar(z_col, TWI_SEQ_LEN, 192, b_ws[bi], b_bs[bi], 9, delta);
        for (int i = 0; i < TWI_SEQ_LEN * 64; i++) {
            h_buf[i] = (uint8_t)twi_a_clamp_u7((int32_t)h_buf[i] + (int32_t)delta[i] - 16);
        }
    }
#endif

    // 2. Power-of-Two Bit-Shift Pooling (0 integer division!)
    int32_t core_sum[64];
    int32_t flank_sum[64];
    uint8_t core_max[64];
    memset(core_sum,  0, sizeof(core_sum));
    memset(flank_sum, 0, sizeof(flank_sum));
    memset(core_max,  0, sizeof(core_max));

    for (int k = 16; k < 48; k++) {
        const uint8_t *hr = h_buf + (size_t)k * 64;
        for (int c = 0; c < 64; c++) flank_sum[c] += (int32_t)hr[c];
    }
    for (int k = 48; k < 144; k++) {
        const uint8_t *hr = h_buf + (size_t)k * 64;
        const int in_core64 = (k >= 64 && k < 128);
        for (int c = 0; c < 64; c++) {
            uint8_t v = hr[c];
            if (v > core_max[c]) core_max[c] = v;
            if (in_core64) core_sum[c] += (int32_t)v;
        }
    }
    for (int k = 144; k < 176; k++) {
        const uint8_t *hr = h_buf + (size_t)k * 64;
        for (int c = 0; c < 64; c++) flank_sum[c] += (int32_t)hr[c];
    }

    uint8_t feat[256]  __attribute__((aligned(64)));
    uint8_t ctx_in[64] __attribute__((aligned(64)));
    uint8_t hid[64]    __attribute__((aligned(64)));

    for (int c = 0; c < 64; c++) {
        feat[c]       = (uint8_t)twi_a_clamp_u7((core_sum[c] + 32) >> 6);
        feat[64 + c]  = core_max[c];
        feat[128 + c] = (uint8_t)twi_a_clamp_u7((flank_sum[c] + 32) >> 6);
    }

    for (int j = 0; j < 16; j++) {
        uint32_t cv = (uint32_t)x_ctx[j];
        ctx_in[j]      = (uint8_t)cv;
        ctx_in[16 + j] = (uint8_t)((cv * cv) >> 7);
    }
    memcpy(ctx_in + 32, feat, 32); // core_mean[0..31]

#if defined(__AVX512VNNI__)
    gemm_m_k_64_vnni(ctx_in, 1, 64,  &g_pk_ctx[0][0], g_twi_ctx_b, 8, feat + 192);
    gemm_m_k_64_vnni(feat,   1, 256, &g_pk_fc1[0][0], g_twi_fc1_b, 9, hid);
#elif defined(__AVX2__)
    gemm_m_k_64_avx2(ctx_in, 1, 64,  &g_pk2_ctx[0][0], g_twi_ctx_b, 8, feat + 192);
    gemm_m_k_64_avx2(feat,   1, 256, &g_pk2_fc1[0][0], g_twi_fc1_b, 9, hid);
#else
    gemm_m_k_64_scalar(ctx_in, 1, 64,  g_twi_ctx_w, g_twi_ctx_b, 8, feat + 192);
    gemm_m_k_64_scalar(feat,   1, 256, g_twi_fc1_w, g_twi_fc1_b, 9, hid);
#endif

    int32_t logit_q10 = g_twi_fc2_b[0];
    for (int c = 0; c < 64; c++) {
        logit_q10 += (int32_t)hid[c] * (int32_t)g_twi_fc2_w[c];
    }
    return logit_q10;
}

int32_t twilight_engine_a_eval_one_scalar(
    const uint8_t *x_seq,
    const uint8_t *x_ctx
) {
    uint8_t stem_in[TWI_SEQ_LEN * 64]  __attribute__((aligned(64)));
    uint8_t h_buf  [TWI_SEQ_LEN * 64]  __attribute__((aligned(64)));
    uint8_t z_col  [TWI_SEQ_LEN * 192] __attribute__((aligned(64)));
    uint8_t delta  [TWI_SEQ_LEN * 64]  __attribute__((aligned(64)));

    for (int k = 0; k < TWI_SEQ_LEN; k++) {
        uint8_t *d = stem_in + (size_t)k * 64;
        if (k >= 1) memcpy(d + 0, x_seq + (size_t)(k - 1) * 16, 16);
        else        memset(d + 0, 0, 16);
        memcpy(d + 16, x_seq + (size_t)k * 16, 16);
        if (k + 1 < TWI_SEQ_LEN) memcpy(d + 32, x_seq + (size_t)(k + 1) * 16, 16);
        else                     memset(d + 32, 0, 16);
        memcpy(d + 48, x_ctx, 16);
    }

    gemm_m_k_64_scalar(stem_in, TWI_SEQ_LEN, 64, g_twi_stem_w, g_twi_stem_b, 8, h_buf);

    const int dils[4] = { 1, 2, 4, 8 };
    const int8_t  *b_ws[4] = { g_twi_b0_w, g_twi_b1_w, g_twi_b2_w, g_twi_b3_w };
    const int32_t *b_bs[4] = { g_twi_b0_b, g_twi_b1_b, g_twi_b2_b, g_twi_b3_b };

    for (int bi = 0; bi < 4; bi++) {
        build_im2col_k3(h_buf, 64, dils[bi], z_col);
        gemm_m_k_64_scalar(z_col, TWI_SEQ_LEN, 192, b_ws[bi], b_bs[bi], 9, delta);
        for (int i = 0; i < TWI_SEQ_LEN * 64; i++) {
            h_buf[i] = (uint8_t)twi_a_clamp_u7((int32_t)h_buf[i] + (int32_t)delta[i] - 16);
        }
    }

    int32_t core_sum[64], flank_sum[64];
    uint8_t core_max[64];
    memset(core_sum,  0, sizeof(core_sum));
    memset(flank_sum, 0, sizeof(flank_sum));
    memset(core_max,  0, sizeof(core_max));

    for (int k = 16; k < 48; k++) {
        const uint8_t *hr = h_buf + (size_t)k * 64;
        for (int c = 0; c < 64; c++) flank_sum[c] += (int32_t)hr[c];
    }
    for (int k = 48; k < 144; k++) {
        const uint8_t *hr = h_buf + (size_t)k * 64;
        const int in_core64 = (k >= 64 && k < 128);
        for (int c = 0; c < 64; c++) {
            uint8_t v = hr[c];
            if (v > core_max[c]) core_max[c] = v;
            if (in_core64) core_sum[c] += (int32_t)v;
        }
    }
    for (int k = 144; k < 176; k++) {
        const uint8_t *hr = h_buf + (size_t)k * 64;
        for (int c = 0; c < 64; c++) flank_sum[c] += (int32_t)hr[c];
    }

    uint8_t feat[256], ctx_in[64], hid[64];
    for (int c = 0; c < 64; c++) {
        feat[c]       = (uint8_t)twi_a_clamp_u7((core_sum[c] + 32) >> 6);
        feat[64 + c]  = core_max[c];
        feat[128 + c] = (uint8_t)twi_a_clamp_u7((flank_sum[c] + 32) >> 6);
    }
    for (int j = 0; j < 16; j++) {
        uint32_t cv = (uint32_t)x_ctx[j];
        ctx_in[j]      = (uint8_t)cv;
        ctx_in[16 + j] = (uint8_t)((cv * cv) >> 7);
    }
    memcpy(ctx_in + 32, feat, 32);

    gemm_m_k_64_scalar(ctx_in, 1, 64,  g_twi_ctx_w, g_twi_ctx_b, 8, feat + 192);
    gemm_m_k_64_scalar(feat,   1, 256, g_twi_fc1_w, g_twi_fc1_b, 9, hid);

    int32_t logit_q10 = g_twi_fc2_b[0];
    for (int c = 0; c < 64; c++) {
        logit_q10 += (int32_t)hid[c] * (int32_t)g_twi_fc2_w[c];
    }
    return logit_q10;
}

void twilight_engine_a_eval_batch(
    const uint8_t *x_seq_batch,
    const uint8_t *x_ctx_batch,
    uint32_t       n_cands,
    int32_t       *out_q10
) {
#if defined(__ARM_FEATURE_SME) || defined(__AVX512VNNI__) || defined(__AVX2__)
    pthread_once(&g_twi_a_once, twi_a_init_packed);
#endif
    for (uint32_t i = 0; i < n_cands; i++) {
        out_q10[i] = twilight_engine_a_eval_one(
            x_seq_batch + (size_t)i * (TWI_SEQ_LEN * TWI_SEQ_CH),
            x_ctx_batch + (size_t)i * TWI_CTX_DIM
        );
    }
}
