#include "twilight_engine_b.h"
#include "twilight_weights_b.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) && defined(__aarch64__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS 0x20
#endif
#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif
#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#endif

#if defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#elif defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif

// ============================================================================
// Thread-safe 2 MB HugeTLB HBM Allocator & Per-Thread Scratch for Engine B
//   Honors `LASTZ_HBM_NODE=auto|<node_id>` (auto -> local compute NUMA + 16).
//   Eliminates per-tile malloc/free churn and unlocks full 4 GB HBM bandwidth
//   for 37-core SME encoder & 512x512 corridor GEMM sweeps.
// ============================================================================
static int twi_b_detect_hbm_node(void) {
#if defined(__linux__) && defined(__aarch64__) && defined(SYS_getcpu) && defined(SYS_set_mempolicy)
    const char *e = getenv("LASTZ_HBM_NODE");
    if (!e || !e[0] || strcmp(e, "0") == 0 || strcmp(e, "off") == 0 || strcmp(e, "none") == 0) {
        return -1;
    }
    if (strcmp(e, "auto") == 0) {
        unsigned cpu = 0, node = 0;
        if (syscall(SYS_getcpu, &cpu, &node, NULL) == 0 && node < 16u) {
            return (int)(node + 16u);
        }
        return -1;
    }
    int v = atoi(e);
    return (v >= 0 && v < 64) ? v : -1;
#else
    return -1;
#endif
}

void *twilight_engine_b_hbm_alloc(size_t bytes, size_t *out_mmap_sz) {
    *out_mmap_sz = 0;
    if (bytes == 0) return NULL;
#if defined(__linux__) && defined(__aarch64__) && defined(MAP_HUGETLB) && defined(SYS_set_mempolicy)
    int hbm_node = twi_b_detect_hbm_node();
    if (hbm_node >= 0 && bytes >= (128ULL << 10)) {
        const size_t kHuge = 2ULL << 20;
        size_t hsz = (bytes + kHuge - 1ULL) & ~(kHuge - 1ULL);
        unsigned long mask = 1UL << (unsigned)hbm_node;
        if (syscall(SYS_set_mempolicy, MPOL_BIND, &mask, 64UL) == 0) {
            void *p = mmap(NULL, hsz, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
            (void)syscall(SYS_set_mempolicy, MPOL_DEFAULT, NULL, 0UL);
            if (p != MAP_FAILED) {
                *out_mmap_sz = hsz;
                return p;
            }
        } else {
            (void)syscall(SYS_set_mempolicy, MPOL_DEFAULT, NULL, 0UL);
        }
    }
#endif
    size_t ab = (bytes + 63ULL) & ~63ULL;
    void *p = NULL;
    if (posix_memalign(&p, 64, ab) != 0) return NULL;
    return p;
}

void twilight_engine_b_hbm_free(void *ptr, size_t *io_mmap_sz) {
    if (!ptr) return;
#if defined(__linux__) && defined(__aarch64__)
    if (*io_mmap_sz > 0) {
        munmap(ptr, *io_mmap_sz);
        *io_mmap_sz = 0;
        return;
    }
#else
    (void)io_mmap_sz;
#endif
    free(ptr);
}

typedef struct {
    void  *enc_slab;
    size_t enc_cap;
    size_t enc_msz;
    void  *eq_slab;
    size_t eq_cap;
    size_t eq_msz;
    void  *gemm_slab;
    size_t gemm_cap;
    size_t gemm_msz;
} TwiBTlsScratch;

static _Thread_local TwiBTlsScratch tls_twi_b = { NULL, 0, 0, NULL, 0, 0, NULL, 0, 0 };

static void *twi_b_tls_ensure(void **ptr, size_t *cap, size_t *msz, size_t need) {
    if (need > *cap) {
        size_t nc = (need < (2ULL << 20)) ? (2ULL << 20) : ((need + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL));
        twilight_engine_b_hbm_free(*ptr, msz);
        *ptr = twilight_engine_b_hbm_alloc(nc, msz);
        *cap = (*ptr != NULL) ? nc : 0;
    }
    return *ptr;
}

void twilight_engine_b_tls_cleanup(void) {
    twilight_engine_b_hbm_free(tls_twi_b.enc_slab,  &tls_twi_b.enc_msz);
    tls_twi_b.enc_slab = NULL; tls_twi_b.enc_cap = 0;
    twilight_engine_b_hbm_free(tls_twi_b.eq_slab,   &tls_twi_b.eq_msz);
    tls_twi_b.eq_slab = NULL;  tls_twi_b.eq_cap = 0;
    twilight_engine_b_hbm_free(tls_twi_b.gemm_slab, &tls_twi_b.gemm_msz);
    tls_twi_b.gemm_slab = NULL; tls_twi_b.gemm_cap = 0;
}

static inline int32_t twi_b_clamp_u7(int32_t v) {
    return (v < 0) ? 0 : ((v > 127) ? 127 : v);
}

static inline int32_t twi_b_max3(int32_t a, int32_t b, int32_t c) {
    int32_t m = (a > b) ? a : b;
    return (m > c) ? m : c;
}

static int g_eng_b_ignore_softmask = 0;

void twilight_engine_b_set_ignore_softmask(int ignore) {
    g_eng_b_ignore_softmask = ignore ? 1 : 0;
}

int twilight_engine_b_get_ignore_softmask(void) {
    return g_eng_b_ignore_softmask;
}

int32_t twilight_engine_b_default_corridor_thresh(void) {
    return (int32_t)TWI_B_CORRIDOR_THRESH;
}

// ============================================================================
// Packed VNNI-4 / SME-4 weights for CodonMotifEncoder-INT8 (82 KB total -> L1/L2 resident)
// ============================================================================
#if defined(__ARM_FEATURE_SME) || defined(__AVX512VNNI__)

static int8_t g_pkb_stem[4][48][64] __attribute__((aligned(64))); // N=64 (4x16), K=192 (48x4)
static int8_t g_pkb_blk0[4][48][64] __attribute__((aligned(64)));
static int8_t g_pkb_blk1[4][48][64] __attribute__((aligned(64)));
static int8_t g_pkb_blk2[4][48][64] __attribute__((aligned(64)));
static int8_t g_pkb_proj[8][64][64] __attribute__((aligned(64))); // N=128 (8x16), K=256 (64x4)

static pthread_once_t g_twi_b_once = PTHREAD_ONCE_INIT;

static void pack_b_vnni16(const int8_t *src_nk, int N16_blks, int K, int8_t (*dst)[64]) {
    const int k4 = K >> 2;
    for (int nb = 0; nb < N16_blks; nb++) {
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

static void twi_b_init_packed(void) {
    pack_b_vnni16(g_twi_b_stem_w, 4, 192, &g_pkb_stem[0][0]);
    pack_b_vnni16(g_twi_b_blk0_w, 4, 192, &g_pkb_blk0[0][0]);
    pack_b_vnni16(g_twi_b_blk1_w, 4, 192, &g_pkb_blk1[0][0]);
    pack_b_vnni16(g_twi_b_blk2_w, 4, 192, &g_pkb_blk2[0][0]);
    pack_b_vnni16(g_twi_b_proj_w, 8, 256, &g_pkb_proj[0][0]);
}

#endif

#if defined(__ARM_FEATURE_SME)

// Batched pure streaming SME inner kernel (up to 16 M-tiles = 256 rows per streaming entry!
// Cuts smstart/smstop mode transitions by 16x and hoists bias loads across all 16 tiles.)
__arm_locally_streaming __arm_new("za")
static int gemm_b_sme_panels(
    const uint8_t (* restrict x_panels)[64], // [n_m16 * k4][64]
    int n_m16,
    int last_rem,
    int K,
    int N16_blks,
    const int8_t (* restrict w_pk)[64],
    const int32_t * restrict bias,
    int shift,
    uint8_t * restrict y_dst
) {
    if (svcntb() != 64u) return 0;
    const int N  = N16_blks * 16;
    const int k4 = K >> 2;
    const svbool_t   p8     = svptrue_b8();
    const svbool_t   p32    = svptrue_b32();
    const svint32_t  v_rnd  = svdup_n_s32(1 << (shift - 1));
    const svint32_t  v_zero = svdup_n_s32(0);
    const svint32_t  v_hi   = svdup_n_s32(127);
    const svuint32_t v_sh   = svdup_n_u32((uint32_t)shift);

    for (int nb0 = 0; nb0 < N16_blks; nb0 += 4) {
        const int8_t (*w0)[64] = w_pk + (nb0 + 0) * k4;
        const int8_t (*w1)[64] = w_pk + (nb0 + 1) * k4;
        const int8_t (*w2)[64] = w_pk + (nb0 + 2) * k4;
        const int8_t (*w3)[64] = w_pk + (nb0 + 3) * k4;

        const svint32_t b0 = svadd_s32_x(p32, svld1_s32(p32, bias + (nb0 + 0) * 16), v_rnd);
        const svint32_t b1 = svadd_s32_x(p32, svld1_s32(p32, bias + (nb0 + 1) * 16), v_rnd);
        const svint32_t b2 = svadd_s32_x(p32, svld1_s32(p32, bias + (nb0 + 2) * 16), v_rnd);
        const svint32_t b3 = svadd_s32_x(p32, svld1_s32(p32, bias + (nb0 + 3) * 16), v_rnd);

        for (int mb = 0; mb < n_m16; mb++) {
            const uint8_t (*xp)[64] = x_panels + mb * k4;
            const int m_rem = (mb + 1 < n_m16) ? 16 : last_rem;

            svzero_za();
            for (int g = 0; g < k4; g++) {
                svuint8_t zn = svld1_u8(p8, xp[g]);
                svusmopa_za32_u8_m(0, p8, p8, zn, svld1_s8(p8, w0[g]));
                svusmopa_za32_u8_m(1, p8, p8, zn, svld1_s8(p8, w1[g]));
                svusmopa_za32_u8_m(2, p8, p8, zn, svld1_s8(p8, w2[g]));
                svusmopa_za32_u8_m(3, p8, p8, zn, svld1_s8(p8, w3[g]));
            }

            uint8_t *y_blk = y_dst + (size_t)(mb * 16) * N + nb0 * 16;
            for (int r = 0; r < m_rem; r++) {
                int8_t *dst = (int8_t *)(y_blk + (size_t)r * N);
                svint32_t z0 = svread_hor_za32_s32_m(v_zero, p32, 0, (uint32_t)r);
                svint32_t z1 = svread_hor_za32_s32_m(v_zero, p32, 1, (uint32_t)r);
                svint32_t z2 = svread_hor_za32_s32_m(v_zero, p32, 2, (uint32_t)r);
                svint32_t z3 = svread_hor_za32_s32_m(v_zero, p32, 3, (uint32_t)r);

                z0 = svmin_s32_x(p32, svmax_s32_x(p32, svasr_s32_x(p32, svadd_s32_x(p32, z0, b0), v_sh), v_zero), v_hi);
                z1 = svmin_s32_x(p32, svmax_s32_x(p32, svasr_s32_x(p32, svadd_s32_x(p32, z1, b1), v_sh), v_zero), v_hi);
                z2 = svmin_s32_x(p32, svmax_s32_x(p32, svasr_s32_x(p32, svadd_s32_x(p32, z2, b2), v_sh), v_zero), v_hi);
                z3 = svmin_s32_x(p32, svmax_s32_x(p32, svasr_s32_x(p32, svadd_s32_x(p32, z3, b3), v_sh), v_zero), v_hi);

                svst1b_s32(p32, dst +  0, z0);
                svst1b_s32(p32, dst + 16, z1);
                svst1b_s32(p32, dst + 32, z2);
                svst1b_s32(p32, dst + 48, z3);
            }
        }
    }
    return 1;
}

static int gemm_b_sme(
    const uint8_t * restrict x_mk,
    int M,
    int K,
    int N16_blks, // 4 (N=64) or 8 (N=128)
    const int8_t (* restrict w_pk)[64],
    const int32_t * restrict bias,
    int shift,
    uint8_t * restrict y_mn
) {
    const int N  = N16_blks * 16;
    const int k4 = K >> 2;
    uint8_t x_panels[16 * 64][64] __attribute__((aligned(64)));

    for (int m_batch = 0; m_batch < M; m_batch += 256) {
        const int b_rows = (m_batch + 256 <= M) ? 256 : (M - m_batch);
        const int n_m16  = (b_rows + 15) >> 4;
        int last_rem = 16;

        for (int mb = 0; mb < n_m16; mb++) {
            const int m0    = m_batch + mb * 16;
            const int m_rem = (m0 + 16 <= M) ? 16 : (M - m0);
            if (mb + 1 == n_m16) last_rem = m_rem;
            uint8_t (*xp)[64] = x_panels + mb * k4;
            for (int r = 0; r < m_rem; r++) {
                const uint8_t *xrow = x_mk + (size_t)(m0 + r) * K;
                for (int g = 0; g < k4; g++) {
                    memcpy(xp[g] + 4 * r, xrow + 4 * g, 4);
                }
            }
            if (m_rem < 16) {
                for (int g = 0; g < k4; g++) {
                    memset(xp[g] + 4 * m_rem, 0, (size_t)(16 - m_rem) * 4);
                }
            }
        }
        if (!gemm_b_sme_panels(x_panels, n_m16, last_rem, K, N16_blks, w_pk, bias, shift,
                               y_mn + (size_t)m_batch * N)) {
            return 0;
        }
    }
    return 1;
}

// Direct zero-copy dilated-conv k=3 im2col + 256-row batched SME GEMM (eliminates 3.15 MB `z` copy!)
static int gemm_b_im2col_sme(
    const uint8_t * restrict src_m64,
    int M,
    int dil,
    const int8_t (* restrict w_pk)[64],
    const int32_t * restrict bias,
    int shift,
    uint8_t * restrict y_m64
) {
    uint8_t x_panels[16 * 48][64] __attribute__((aligned(64)));

    for (int m_batch = 0; m_batch < M; m_batch += 256) {
        const int b_rows = (m_batch + 256 <= M) ? 256 : (M - m_batch);
        const int n_m16  = (b_rows + 15) >> 4;
        int last_rem = 16;

        for (int mb = 0; mb < n_m16; mb++) {
            const int m0    = m_batch + mb * 16;
            const int m_rem = (m0 + 16 <= M) ? 16 : (M - m0);
            if (mb + 1 == n_m16) last_rem = m_rem;
            uint8_t (*xp)[64] = x_panels + mb * 48;
            for (int r = 0; r < m_rem; r++) {
                const int k = m0 + r;
                const uint8_t *s_cur = src_m64 + (size_t)k * 64u;
                if (k >= dil) {
                    const uint8_t *s_prev = src_m64 + (size_t)(k - dil) * 64u;
                    for (int g = 0; g < 16; g++) memcpy(xp[g] + 4 * r, s_prev + 4 * g, 4);
                } else {
                    for (int g = 0; g < 16; g++) memset(xp[g] + 4 * r, 0, 4);
                }
                for (int g = 0; g < 16; g++) memcpy(xp[16 + g] + 4 * r, s_cur + 4 * g, 4);
                if (k + dil < M) {
                    const uint8_t *s_next = src_m64 + (size_t)(k + dil) * 64u;
                    for (int g = 0; g < 16; g++) memcpy(xp[32 + g] + 4 * r, s_next + 4 * g, 4);
                } else {
                    for (int g = 0; g < 16; g++) memset(xp[32 + g] + 4 * r, 0, 4);
                }
            }
            if (m_rem < 16) {
                for (int g = 0; g < 48; g++) {
                    memset(xp[g] + 4 * m_rem, 0, (size_t)(16 - m_rem) * 4);
                }
            }
        }
        if (!gemm_b_sme_panels(x_panels, n_m16, last_rem, 192, 4, w_pk, bias, shift,
                               y_m64 + (size_t)m_batch * 64u)) {
            return 0;
        }
    }
    return 1;
}

// Pure streaming SME 32x32 4-tile Corridor GEMM inner sweep (zero libc calls inside streaming mode!)
__arm_locally_streaming __arm_new("za")
static int tiled_gemm_sweep_sme(
    const uint8_t (* restrict a_pk)[32][64],
    const int32_t * restrict bt_tile,
    uint32_t u_tile,
    const int8_t  (* restrict b_pk)[32][64],
    const int32_t * restrict bq_tile,
    uint32_t v_tile,
    int32_t       * restrict M_tile,
    uint32_t stride
) {
    if (svcntb() != 64u) return 0;
    const uint32_t u_blks = (u_tile + 15u) >> 4;
    const uint32_t v_blks = (v_tile + 15u) >> 4;
    const svbool_t p8  = svptrue_b8();
    const svbool_t p32 = svptrue_b32();
    const svint32_t v_zero = svdup_n_s32(0);

    // 32x32 4-tile ZA0..ZA3 outer-product sweep
    for (uint32_t ub = 0u; ub < u_blks; ub += 2u) {
        const uint32_t r0_base = ub << 4;
        const uint32_t r0_rem  = (r0_base + 16u <= u_tile) ? 16u : (u_tile - r0_base);
        const int      has_u1  = (ub + 1u < u_blks);
        const uint32_t r1_base = (ub + 1u) << 4;
        const uint32_t r1_rem  = has_u1 ? ((r1_base + 16u <= u_tile) ? 16u : (u_tile - r1_base)) : 0u;
        const uint8_t (*A0)[64] = a_pk[ub];
        const uint8_t (*A1)[64] = has_u1 ? a_pk[ub + 1u] : a_pk[ub];

        for (uint32_t vb = 0u; vb < v_blks; vb += 2u) {
            const uint32_t c0_base = vb << 4;
            const svbool_t pc0     = svwhilelt_b32(c0_base, v_tile);
            const int      has_v1  = (vb + 1u < v_blks);
            const uint32_t c1_base = (vb + 1u) << 4;
            const svbool_t pc1     = has_v1 ? svwhilelt_b32(c1_base, v_tile) : svpfalse_b();
            const int8_t (*B0)[64] = b_pk[vb];
            const int8_t (*B1)[64] = has_v1 ? b_pk[vb + 1u] : b_pk[vb];

            svzero_za();
            if (has_u1 && has_v1) {
                for (uint32_t g = 0u; g < 32u; g++) {
                    svuint8_t a0 = svld1_u8(p8, A0[g]);
                    svuint8_t a1 = svld1_u8(p8, A1[g]);
                    svint8_t  b0 = svld1_s8(p8, B0[g]);
                    svint8_t  b1 = svld1_s8(p8, B1[g]);
                    svusmopa_za32_u8_m(0, p8, p8, a0, b0);
                    svusmopa_za32_u8_m(1, p8, p8, a0, b1);
                    svusmopa_za32_u8_m(2, p8, p8, a1, b0);
                    svusmopa_za32_u8_m(3, p8, p8, a1, b1);
                }
            } else {
                for (uint32_t g = 0u; g < 32u; g++) {
                    svuint8_t a0 = svld1_u8(p8, A0[g]);
                    svint8_t  b0 = svld1_s8(p8, B0[g]);
                    svusmopa_za32_u8_m(0, p8, p8, a0, b0);
                    if (has_v1) svusmopa_za32_u8_m(1, p8, p8, a0, svld1_s8(p8, B1[g]));
                    if (has_u1) {
                        svuint8_t a1 = svld1_u8(p8, A1[g]);
                        svusmopa_za32_u8_m(2, p8, p8, a1, b0);
                        if (has_v1) svusmopa_za32_u8_m(3, p8, p8, a1, svld1_s8(p8, B1[g]));
                    }
                }
            }

            const svint32_t v_bq0 = svld1_s32(pc0, bq_tile + c0_base);
            const svint32_t v_bq1 = has_v1 ? svld1_s32(pc1, bq_tile + c1_base) : v_zero;

            if (has_u1 && has_v1 && r0_rem == 16u && r1_rem == 16u && c1_base + 16u <= v_tile) {
                for (uint32_t r = 0u; r < 16u; r++) {
                    int32_t *mr0 = M_tile + (size_t)(r0_base + r) * stride;
                    int32_t *mr1 = M_tile + (size_t)(r1_base + r) * stride;
                    svint32_t vt0 = svdup_n_s32(bt_tile[r0_base + r]);
                    svint32_t vt1 = svdup_n_s32(bt_tile[r1_base + r]);
                    svint32_t z0  = svread_hor_za32_s32_m(v_zero, p32, 0, r);
                    svint32_t z1  = svread_hor_za32_s32_m(v_zero, p32, 1, r);
                    svint32_t z2  = svread_hor_za32_s32_m(v_zero, p32, 2, r);
                    svint32_t z3  = svread_hor_za32_s32_m(v_zero, p32, 3, r);
                    svst1_s32(p32, mr0 + c0_base, svsub_s32_x(p32, svsub_s32_x(p32, z0, vt0), v_bq0));
                    svst1_s32(p32, mr0 + c1_base, svsub_s32_x(p32, svsub_s32_x(p32, z1, vt0), v_bq1));
                    svst1_s32(p32, mr1 + c0_base, svsub_s32_x(p32, svsub_s32_x(p32, z2, vt1), v_bq0));
                    svst1_s32(p32, mr1 + c1_base, svsub_s32_x(p32, svsub_s32_x(p32, z3, vt1), v_bq1));
                }
            } else {
                for (uint32_t r = 0u; r < r0_rem; r++) {
                    int32_t *mrow = M_tile + (size_t)(r0_base + r) * stride;
                    svint32_t v_bt = svdup_n_s32(bt_tile[r0_base + r]);
                    svint32_t z0 = svread_hor_za32_s32_m(v_zero, p32, 0, r);
                    svst1_s32(pc0, mrow + c0_base, svsub_s32_x(p32, svsub_s32_x(p32, z0, v_bt), v_bq0));
                    if (has_v1) {
                        svint32_t z1 = svread_hor_za32_s32_m(v_zero, p32, 1, r);
                        svst1_s32(pc1, mrow + c1_base, svsub_s32_x(p32, svsub_s32_x(p32, z1, v_bt), v_bq1));
                    }
                }
                if (has_u1) {
                    for (uint32_t r = 0u; r < r1_rem; r++) {
                        int32_t *mrow = M_tile + (size_t)(r1_base + r) * stride;
                        svint32_t v_bt = svdup_n_s32(bt_tile[r1_base + r]);
                        svint32_t z2 = svread_hor_za32_s32_m(v_zero, p32, 2, r);
                        svst1_s32(pc0, mrow + c0_base, svsub_s32_x(p32, svsub_s32_x(p32, z2, v_bt), v_bq0));
                        if (has_v1) {
                            svint32_t z3 = svread_hor_za32_s32_m(v_zero, p32, 3, r);
                            svst1_s32(pc1, mrow + c1_base, svsub_s32_x(p32, svsub_s32_x(p32, z3, v_bt), v_bq1));
                        }
                    }
                }
            }
        }
    }
    return 1;
}

// Pack A/B in normal mode once per 512x512 tile (sequential row reads), then enter SME streaming once!
static int tiled_gemm_tile_sme(
    const uint8_t * restrict et_tile,
    const int32_t * restrict bt_tile,
    uint32_t u_tile,
    const int8_t  * restrict cq_tile,
    const int32_t * restrict bq_tile,
    uint32_t v_tile,
    int32_t       * restrict M_tile,
    uint32_t stride,
    uint8_t (* restrict a_pk)[32][64],
    int8_t  (* restrict b_pk)[32][64]
) {
    const uint32_t u_blks = (u_tile + 15u) >> 4;
    const uint32_t v_blks = (v_tile + 15u) >> 4;

    for (uint32_t ub = 0u; ub < u_blks; ub++) {
        uint32_t r_base = ub << 4;
        uint32_t r_rem  = (r_base + 16u <= u_tile) ? 16u : (u_tile - r_base);
        for (uint32_t r = 0u; r < r_rem; r++) {
            const uint8_t *er = et_tile + (size_t)(r_base + r) * 128u;
            for (uint32_t g = 0u; g < 32u; g++) {
                memcpy(a_pk[ub][g] + 4u * r, er + 4u * g, 4u);
            }
        }
        if (r_rem < 16u) {
            for (uint32_t g = 0u; g < 32u; g++) {
                memset(a_pk[ub][g] + 4u * r_rem, 0, (size_t)(16u - r_rem) * 4u);
            }
        }
    }

    for (uint32_t vb = 0u; vb < v_blks; vb++) {
        uint32_t c_base = vb << 4;
        uint32_t c_rem  = (c_base + 16u <= v_tile) ? 16u : (v_tile - c_base);
        for (uint32_t c = 0u; c < c_rem; c++) {
            const int8_t *cr = cq_tile + (size_t)(c_base + c) * 128u;
            for (uint32_t g = 0u; g < 32u; g++) {
                memcpy(b_pk[vb][g] + 4u * c, cr + 4u * g, 4u);
            }
        }
        if (c_rem < 16u) {
            for (uint32_t g = 0u; g < 32u; g++) {
                memset(b_pk[vb][g] + 4u * c_rem, 0, (size_t)(16u - c_rem) * 4u);
            }
        }
    }

    return tiled_gemm_sweep_sme(a_pk, bt_tile, u_tile, b_pk, bq_tile, v_tile, M_tile, stride);
}

#elif defined(__AVX512VNNI__)

static void gemm_b_vnni(
    const uint8_t * restrict x_mk,
    int M,
    int K,
    int N16_blks, // 4 (N=64) or 8 (N=128)
    const int8_t (* restrict w_pk)[64],
    const int32_t * restrict bias,
    int shift,
    uint8_t * restrict y_mn
) {
    const int N  = N16_blks * 16;
    const int k4 = K >> 2;
    const __m512i rnd  = _mm512_set1_epi32(1 << (shift - 1));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i hi   = _mm512_set1_epi32(127);

    for (int nb0 = 0; nb0 < N16_blks; nb0 += 4) {
        const int8_t (*w0)[64] = w_pk + (nb0 + 0) * k4;
        const int8_t (*w1)[64] = w_pk + (nb0 + 1) * k4;
        const int8_t (*w2)[64] = w_pk + (nb0 + 2) * k4;
        const int8_t (*w3)[64] = w_pk + (nb0 + 3) * k4;

        const __m512i b0 = _mm512_loadu_si512((const __m512i *)(bias + (nb0 + 0) * 16));
        const __m512i b1 = _mm512_loadu_si512((const __m512i *)(bias + (nb0 + 1) * 16));
        const __m512i b2 = _mm512_loadu_si512((const __m512i *)(bias + (nb0 + 2) * 16));
        const __m512i b3 = _mm512_loadu_si512((const __m512i *)(bias + (nb0 + 3) * 16));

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

            #define STORE_ROW_64(rc0, rc1, rc2, rc3, row_idx) do { \
                uint8_t *d64 = y_mn + (size_t)(row_idx) * N + nb0 * 16; \
                _mm_storeu_si128((__m128i *)(d64 +  0), _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(rc0, rnd), shift), zero), hi))); \
                _mm_storeu_si128((__m128i *)(d64 + 16), _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(rc1, rnd), shift), zero), hi))); \
                _mm_storeu_si128((__m128i *)(d64 + 32), _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(rc2, rnd), shift), zero), hi))); \
                _mm_storeu_si128((__m128i *)(d64 + 48), _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(rc3, rnd), shift), zero), hi))); \
            } while (0)

            STORE_ROW_64(r0c0, r0c1, r0c2, r0c3, m + 0);
            STORE_ROW_64(r1c0, r1c1, r1c2, r1c3, m + 1);
            STORE_ROW_64(r2c0, r2c1, r2c2, r2c3, m + 2);
            STORE_ROW_64(r3c0, r3c1, r3c2, r3c3, m + 3);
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
            STORE_ROW_64(c0, c1, c2, c3, m);
        }
        #undef STORE_ROW_64
    }
}

#endif // __AVX512VNNI__

static void __attribute__((unused)) gemm_b_scalar(
    const uint8_t * restrict x_mk,
    int M,
    int K,
    int N,
    const int8_t  * restrict w_nk,
    const int32_t * restrict bias,
    int shift,
    uint8_t * restrict y_mn
) {
    const int32_t rnd = 1 << (shift - 1);
    for (int m = 0; m < M; m++) {
        const uint8_t *xr = x_mk + (size_t)m * K;
        uint8_t *yr = y_mn + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const int8_t *wr = w_nk + (size_t)n * K;
            int32_t acc = bias[n];
            for (int k = 0; k < K; k++) {
                acc += (int32_t)xr[k] * (int32_t)wr[k];
            }
            yr[n] = (uint8_t)twi_b_clamp_u7((acc + rnd) >> shift);
        }
    }
}

static void build_b_im2col_k3(const uint8_t *src, int L, int C, int d, uint8_t *dst) {
    const size_t cb = (size_t)C;
    const size_t rb = (size_t)(3 * C);
    for (int i = 0; i < L; i++) {
        uint8_t *row = dst + (size_t)i * rb;
        if (i >= d) memcpy(row, src + (size_t)(i - d) * cb, cb);
        else        memset(row, 0, cb);
        memcpy(row + cb, src + (size_t)i * cb, cb);
        if (i + d < L) memcpy(row + 2 * cb, src + (size_t)(i + d) * cb, cb);
        else           memset(row + 2 * cb, 0, cb);
    }
}

static inline void twi_b_resid_clamp_u7(uint8_t * restrict h, const uint8_t * restrict dl, size_t n) {
    size_t i = 0;
#if defined(__ARM_FEATURE_SVE2)
    if (svcnth() == 32u) {
        const svbool_t  p16 = svptrue_b16();
        const svint16_t v0  = svdup_n_s16(0);
        const svint16_t vhi = svdup_n_s16(127);
        for (; i + 32u <= n; i += 32u) {
            svint16_t vh = svld1ub_s16(p16, h + i);
            svint16_t vd = svld1ub_s16(p16, dl + i);
            svint16_t vr = svsub_n_s16_x(p16, svadd_s16_x(p16, vh, vd), 16);
            vr = svmin_s16_x(p16, svmax_s16_x(p16, vr, v0), vhi);
            svst1b_s16(p16, (int8_t *)(h + i), vr);
        }
    }
#endif
    for (; i < n; i++) {
        h[i] = (uint8_t)twi_b_clamp_u7((int32_t)h[i] + (int32_t)dl[i] - 16);
    }
}

static uint32_t encode_window_raw_u8(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       u_beg,
    uint32_t       u_cnt,
    uint8_t       *out_e_u8,
    uint8_t       *out_rep16
) {
    const uint32_t n16_tot = seq_len >> 4;
    if (n16_tot == 0u || u_beg >= n16_tot || u_cnt == 0u) return 0u;
    if (u_beg + u_cnt > n16_tot) u_cnt = n16_tot - u_beg;

#if defined(__ARM_FEATURE_SME) || defined(__AVX512VNNI__)
    pthread_once(&g_twi_b_once, twi_b_init_packed);
#endif

    // Total receptive field of stem(d=1) + blk0(d=1) + blk1(d=2) + blk2(d=4) is 8 4-bp steps = 2 16-bp tokens!
    // Padding by min(2, dist_to_boundary) on both ends gives 100% mathematical bit-identity to full-contig encoding!
    const uint32_t pad_beg = (u_beg >= 2u) ? (u_beg - 2u) : 0u;
    const uint32_t pad_end = (u_beg + u_cnt + 2u <= n16_tot) ? (u_beg + u_cnt + 2u) : n16_tot;
    const uint32_t pad_n16 = pad_end - pad_beg;
    const uint32_t pad_n4  = pad_n16 << 2;
    const uint32_t left_skip_16 = u_beg - pad_beg;

    // Single reusable per-thread 2 MB HugeTLB HBM slab (zero malloc/free churn! SME eliminates 3.15 MB `z`!)
    const size_t sz_x4  = (((size_t)pad_n4 * 64u)  + 63u) & ~63u;
    const size_t sz_h   = (((size_t)pad_n4 * 64u)  + 63u) & ~63u;
    const size_t sz_dl  = (((size_t)pad_n4 * 64u)  + 63u) & ~63u;
    const size_t sz_rep = (((size_t)pad_n16)       + 63u) & ~63u;
#if defined(__ARM_FEATURE_SME)
    uint8_t *slab = (uint8_t *)twi_b_tls_ensure(&tls_twi_b.enc_slab, &tls_twi_b.enc_cap, &tls_twi_b.enc_msz,
                                                sz_x4 + sz_h + sz_dl + sz_rep);
    if (!slab) return 0u;
    uint8_t *x4      = slab;
    uint8_t *h       = x4 + sz_x4;
    uint8_t *dl      = h  + sz_h;
    uint8_t *rep_pad = dl + sz_dl;

    twilight_extract_seq4_u8_range_ex(seq, seq_len, pad_beg, pad_n16, g_eng_b_ignore_softmask, x4, rep_pad);

    if (gemm_b_im2col_sme(x4, (int)pad_n4, 1, &g_pkb_stem[0][0], g_twi_b_stem_b, 9, h)) {
        const int dils[3] = { 1, 2, 4 };
        const int8_t (*bpks[3])[64] = { &g_pkb_blk0[0][0], &g_pkb_blk1[0][0], &g_pkb_blk2[0][0] };
        const int32_t *bbs[3] = { g_twi_b_blk0_b, g_twi_b_blk1_b, g_twi_b_blk2_b };
        for (int bi = 0; bi < 3; bi++) {
            gemm_b_im2col_sme(h, (int)pad_n4, dils[bi], bpks[bi], bbs[bi], 9, dl);
            twi_b_resid_clamp_u7(h, dl, (size_t)pad_n4 * 64u);
        }
        gemm_b_sme(h + (size_t)(left_skip_16 << 2) * 64, (int)u_cnt, 256, 8, &g_pkb_proj[0][0], g_twi_b_proj_b, 9, out_e_u8);
    } else {
        uint8_t *z_fb = (uint8_t *)malloc((size_t)pad_n4 * 192u);
        if (!z_fb) return 0u;
        build_b_im2col_k3(x4, (int)pad_n4, 64, 1, z_fb);
        gemm_b_scalar(z_fb, (int)pad_n4, 192, 64, g_twi_b_stem_w, g_twi_b_stem_b, 9, h);
        const int dils[3] = { 1, 2, 4 };
        const int8_t  *bws[3] = { g_twi_b_blk0_w, g_twi_b_blk1_w, g_twi_b_blk2_w };
        const int32_t *bbs[3] = { g_twi_b_blk0_b, g_twi_b_blk1_b, g_twi_b_blk2_b };
        for (int bi = 0; bi < 3; bi++) {
            build_b_im2col_k3(h, (int)pad_n4, 64, dils[bi], z_fb);
            gemm_b_scalar(z_fb, (int)pad_n4, 192, 64, bws[bi], bbs[bi], 9, dl);
            twi_b_resid_clamp_u7(h, dl, (size_t)pad_n4 * 64u);
        }
        gemm_b_scalar(h + (size_t)(left_skip_16 << 2) * 64, (int)u_cnt, 256, 128, g_twi_b_proj_w, g_twi_b_proj_b, 9, out_e_u8);
        free(z_fb);
    }
#else
    const size_t sz_z = (((size_t)pad_n4 * 192u) + 63u) & ~63u;
    uint8_t *slab = (uint8_t *)twi_b_tls_ensure(&tls_twi_b.enc_slab, &tls_twi_b.enc_cap, &tls_twi_b.enc_msz,
                                                sz_x4 + sz_h + sz_z + sz_dl + sz_rep);
    if (!slab) return 0u;
    uint8_t *x4      = slab;
    uint8_t *h       = x4  + sz_x4;
    uint8_t *z       = h   + sz_h;
    uint8_t *dl      = z   + sz_z;
    uint8_t *rep_pad = dl  + sz_dl;

    twilight_extract_seq4_u8_range_ex(seq, seq_len, pad_beg, pad_n16, g_eng_b_ignore_softmask, x4, rep_pad);

    build_b_im2col_k3(x4, (int)pad_n4, 64, 1, z);
#if defined(__AVX512VNNI__)
    gemm_b_vnni(z, (int)pad_n4, 192, 4, &g_pkb_stem[0][0], g_twi_b_stem_b, 9, h);
    const int dils[3] = { 1, 2, 4 };
    const int8_t (*bpks[3])[64] = { &g_pkb_blk0[0][0], &g_pkb_blk1[0][0], &g_pkb_blk2[0][0] };
    const int32_t *bbs[3] = { g_twi_b_blk0_b, g_twi_b_blk1_b, g_twi_b_blk2_b };
    for (int bi = 0; bi < 3; bi++) {
        build_b_im2col_k3(h, (int)pad_n4, 64, dils[bi], z);
        gemm_b_vnni(z, (int)pad_n4, 192, 4, bpks[bi], bbs[bi], 9, dl);
        for (size_t i = 0; i < (size_t)pad_n4 * 64; i++) {
            h[i] = (uint8_t)twi_b_clamp_u7((int32_t)h[i] + (int32_t)dl[i] - 16);
        }
    }
    gemm_b_vnni(h + (size_t)(left_skip_16 << 2) * 64, (int)u_cnt, 256, 8, &g_pkb_proj[0][0], g_twi_b_proj_b, 9, out_e_u8);
#else
    gemm_b_scalar(z, (int)pad_n4, 192, 64, g_twi_b_stem_w, g_twi_b_stem_b, 9, h);
    const int dils[3] = { 1, 2, 4 };
    const int8_t  *bws[3] = { g_twi_b_blk0_w, g_twi_b_blk1_w, g_twi_b_blk2_w };
    const int32_t *bbs[3] = { g_twi_b_blk0_b, g_twi_b_blk1_b, g_twi_b_blk2_b };
    for (int bi = 0; bi < 3; bi++) {
        build_b_im2col_k3(h, (int)pad_n4, 64, dils[bi], z);
        gemm_b_scalar(z, (int)pad_n4, 192, 64, bws[bi], bbs[bi], 9, dl);
        for (size_t i = 0; i < (size_t)pad_n4 * 64; i++) {
            h[i] = (uint8_t)twi_b_clamp_u7((int32_t)h[i] + (int32_t)dl[i] - 16);
        }
    }
    gemm_b_scalar(h + (size_t)(left_skip_16 << 2) * 64, (int)u_cnt, 256, 128, g_twi_b_proj_w, g_twi_b_proj_b, 9, out_e_u8);
#endif
#endif
    memcpy(out_rep16, rep_pad + left_skip_16, (size_t)u_cnt);
    return u_cnt;
}

uint32_t twilight_engine_b_encode_target_range(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       u_beg,
    uint32_t       u_cnt,
    uint8_t       *out_et_u8,
    int32_t       *out_bt_s32
) {
    const uint32_t n16_tot = seq_len >> 4;
    if (n16_tot == 0u || u_beg >= n16_tot || u_cnt == 0u) return 0u;
    if (u_beg + u_cnt > n16_tot) u_cnt = n16_tot - u_beg;
    uint8_t *rep = (uint8_t *)twi_b_tls_ensure(&tls_twi_b.eq_slab, &tls_twi_b.eq_cap, &tls_twi_b.eq_msz, (size_t)u_cnt);
    if (!rep) return 0u;
    uint32_t got = encode_window_raw_u8(seq, seq_len, u_beg, u_cnt, out_et_u8, rep);
#if defined(__ARM_FEATURE_SVE2)
    if (svcntb() == 64u) {
        const svbool_t p8  = svptrue_b8();
        const svbool_t p32 = svptrue_b32();
        const svint32_t vz = svdup_n_s32(0);
        for (uint32_t u = 0u; u < got; u++) {
            const uint8_t *er = out_et_u8 + (size_t)u * 128u;
            svint8_t d0 = svsub_n_s8_x(p8, svreinterpret_s8_u8(svld1_u8(p8, er +  0)), 64);
            svint8_t d1 = svsub_n_s8_x(p8, svreinterpret_s8_u8(svld1_u8(p8, er + 64)), 64);
            svint32_t acc = svdot_s32(svdot_s32(vz, d0, d0), d1, d1);
            int32_t sq = (int32_t)svaddv_s32(p32, acc);
            out_bt_s32[u] = ((TWI_B_GAMMA_Q6 * sq) >> 6) + TWI_B_REP_PEN_SCALE * (int32_t)rep[u];
        }
        return got;
    }
#endif
    for (uint32_t u = 0u; u < got; u++) {
        const uint8_t *er = out_et_u8 + (size_t)u * 128;
        int32_t sq = 0;
        for (int c = 0; c < 128; c++) {
            int32_t d = (int32_t)er[c] - 64;
            sq += d * d;
        }
        out_bt_s32[u] = ((TWI_B_GAMMA_Q6 * sq) >> 6) + TWI_B_REP_PEN_SCALE * (int32_t)rep[u];
    }
    return got;
}

uint32_t twilight_engine_b_encode_query_range(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       v_beg,
    uint32_t       v_cnt,
    int8_t        *out_cq_s8,
    int32_t       *out_bq_s32
) {
    const uint32_t n16_tot = seq_len >> 4;
    if (n16_tot == 0u || v_beg >= n16_tot || v_cnt == 0u) return 0u;
    if (v_beg + v_cnt > n16_tot) v_cnt = n16_tot - v_beg;
    const size_t sz_eq  = (((size_t)v_cnt * 128u) + 63u) & ~63u;
    const size_t sz_rep = (((size_t)v_cnt)        + 63u) & ~63u;
    uint8_t *qslab = (uint8_t *)twi_b_tls_ensure(&tls_twi_b.eq_slab, &tls_twi_b.eq_cap, &tls_twi_b.eq_msz, sz_eq + sz_rep);
    if (!qslab) return 0u;
    uint8_t *eq_u8 = qslab;
    uint8_t *rep   = qslab + sz_eq;
    uint32_t got = encode_window_raw_u8(seq, seq_len, v_beg, v_cnt, eq_u8, rep);
#if defined(__ARM_FEATURE_SVE2) && defined(__ARM_FEATURE_SVE_MATMUL_INT8)
    if (svcntb() == 64u) {
        const svbool_t  p8     = svptrue_b8();
        const svbool_t  p32    = svptrue_b32();
        const svint32_t vz     = svdup_n_s32(0);
        const svuint8_t v_ones = svdup_n_u8(1u);
        for (uint32_t v = 0u; v < got; v++) {
            const uint8_t *er = eq_u8     + (size_t)v * 128u;
            int8_t        *cr = out_cq_s8 + (size_t)v * 128u;
            svint8_t d0 = svsub_n_s8_x(p8, svreinterpret_s8_u8(svld1_u8(p8, er +  0)), 64);
            svint8_t d1 = svsub_n_s8_x(p8, svreinterpret_s8_u8(svld1_u8(p8, er + 64)), 64);
            svst1_s8(p8, cr +  0, d0);
            svst1_s8(p8, cr + 64, d1);
            int32_t sum_c = (int32_t)svaddv_s32(p32, svusdot_s32(svusdot_s32(vz, v_ones, d0), v_ones, d1));
            int32_t sq    = (int32_t)svaddv_s32(p32, svdot_s32(svdot_s32(vz, d0, d0), d1, d1));
            out_bq_s32[v] = 64 * sum_c + ((TWI_B_GAMMA_Q6 * sq) >> 6) + TWI_B_REP_PEN_SCALE * (int32_t)rep[v];
        }
        return got;
    }
#endif
    for (uint32_t v = 0u; v < got; v++) {
        const uint8_t *er = eq_u8 + (size_t)v * 128;
        int8_t *cr = out_cq_s8 + (size_t)v * 128;
        int32_t sum_c = 0, sq = 0;
        for (int c = 0; c < 128; c++) {
            int32_t d = (int32_t)er[c] - 64;
            cr[c] = (int8_t)d;
            sum_c += d;
            sq += d * d;
        }
        out_bq_s32[v] = 64 * sum_c + ((TWI_B_GAMMA_Q6 * sq) >> 6) + TWI_B_REP_PEN_SCALE * (int32_t)rep[v];
    }
    return got;
}

uint32_t twilight_engine_b_encode_target(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint8_t       *out_et_u8,
    int32_t       *out_bt_s32
) {
    return twilight_engine_b_encode_target_range(seq, seq_len, 0u, seq_len >> 4, out_et_u8, out_bt_s32);
}

uint32_t twilight_engine_b_encode_query(
    const uint8_t *seq,
    uint32_t       seq_len,
    int8_t        *out_cq_s8,
    int32_t       *out_bq_s32
) {
    return twilight_engine_b_encode_query_range(seq, seq_len, 0u, seq_len >> 4, out_cq_s8, out_bq_s32);
}

static inline int32_t dot128_u8_s8(const uint8_t * restrict a_u8, const int8_t * restrict b_s8) {
#if defined(__AVX512VNNI__)
    __m512i acc = _mm512_setzero_si512();
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const __m512i *)(a_u8 +  0)), _mm512_loadu_si512((const __m512i *)(b_s8 +  0)));
    acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const __m512i *)(a_u8 + 64)), _mm512_loadu_si512((const __m512i *)(b_s8 + 64)));
    return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int off = 0; off < 128; off += 32) {
        __m256i p16 = _mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(a_u8 + off)),
            _mm256_loadu_si256((const __m256i *)(b_s8 + off))
        );
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s4 = _mm_add_epi32(lo, hi);
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s4);
#elif defined(__ARM_FEATURE_SVE_MATMUL_INT8)
    const svbool_t p32 = svptrue_b32();
    svint32_t acc = svdup_n_s32(0);
    const uint64_t vl = svcntb();
    for (uint64_t off = 0; off < 128u; off += vl) {
        svbool_t pg = svwhilelt_b8(off, (uint64_t)128u);
        acc = svusdot_s32(acc, svld1_u8(pg, a_u8 + off), svld1_s8(pg, b_s8 + off));
    }
    return (int32_t)svaddv_s32(p32, acc);
#else
    int32_t acc = 0;
    for (int c = 0; c < 128; c++) acc += (int32_t)a_u8[c] * (int32_t)b_s8[c];
    return acc;
#endif
}

static int cmp_corridor_desc(const void *pa, const void *pb) {
    const TwiSeedlessCorridor *a = (const TwiSeedlessCorridor *)pa;
    const TwiSeedlessCorridor *b = (const TwiSeedlessCorridor *)pb;
    if (a->corridor_score != b->corridor_score) return (a->corridor_score > b->corridor_score) ? -1 : 1;
    if (a->tb != b->tb) return (a->tb < b->tb) ? -1 : 1;
    return (a->qb < b->qb) ? -1 : ((a->qb > b->qb) ? 1 : 0);
}

uint32_t twilight_engine_b_tiled_gemm_corridors(
    const uint8_t       *et_u8,
    const int32_t       *bt_s32,
    uint32_t             u_beg,
    uint32_t             u_cnt,
    const int8_t        *cq_s8,
    const int32_t       *bq_s32,
    uint32_t             v_beg,
    uint32_t             v_cnt,
    int32_t              corridor_thresh,
    TwiSeedlessCorridor *out_corridors,
    uint32_t             max_out
) {
    if (u_cnt < 6u || v_cnt < 8u || max_out == 0u) return 0u;

    // Single reusable per-thread 2 MB HugeTLB HBM slab holds 64B-aligned M_tile (1.10 MB) + a_pk + b_pk
    const uint32_t TILE     = 512u;
    const uint32_t HALO     = 7u;
    const uint32_t STRIDE   = TILE + HALO;
    const uint32_t M_STRIDE = (STRIDE + 15u) & ~15u; // 528 int32 = 2112 B (exact 64B cache-line multiple!)
    const size_t sz_mt = (((size_t)STRIDE * M_STRIDE * sizeof(int32_t)) + 63u) & ~63u;
#if defined(__ARM_FEATURE_SME)
    const uint32_t MAX_BLKS = (STRIDE + 15u) >> 4;
    const size_t sz_pk = (((size_t)MAX_BLKS * 32u * 64u) + 63u) & ~63u;
    uint8_t *gslab = (uint8_t *)twi_b_tls_ensure(&tls_twi_b.gemm_slab, &tls_twi_b.gemm_cap, &tls_twi_b.gemm_msz,
                                                 sz_mt + 2u * sz_pk);
    if (!gslab) return 0u;
    int32_t *M_tile         = (int32_t *)gslab;
    uint8_t (*a_pk)[32][64] = (uint8_t (*)[32][64])(gslab + sz_mt);
    int8_t  (*b_pk)[32][64] = (int8_t  (*)[32][64])(gslab + sz_mt + sz_pk);
#else
    uint8_t *gslab = (uint8_t *)twi_b_tls_ensure(&tls_twi_b.gemm_slab, &tls_twi_b.gemm_cap, &tls_twi_b.gemm_msz, sz_mt);
    if (!gslab) return 0u;
    int32_t *M_tile = (int32_t *)gslab;
#endif

    uint32_t cand_cap = 1024u, cand_len = 0u;
    TwiSeedlessCorridor *cands = (TwiSeedlessCorridor *)malloc((size_t)cand_cap * sizeof(TwiSeedlessCorridor));
    if (!cands) return 0u;

    for (uint32_t tu = 0u; tu < u_cnt; tu += TILE) {
        uint32_t u_tile = (tu + STRIDE <= u_cnt) ? STRIDE : (u_cnt - tu);
        uint32_t u_core = (tu + TILE   <= u_cnt - 5u) ? TILE : ((u_cnt > tu + 5u) ? (u_cnt - 5u - tu) : 0u);
        if (u_core == 0u) break;

        for (uint32_t tv = 0u; tv < v_cnt; tv += TILE) {
            uint32_t v_tile = (tv + STRIDE <= v_cnt) ? STRIDE : (v_cnt - tv);
            uint32_t v_core = (tv + TILE   <= v_cnt - 6u) ? TILE : ((v_cnt > tv + 6u) ? (v_cnt - 6u - tv) : 0u);
            if (v_core <= 1u) break;

            // 1. Compute INT8 GEMM tile M[r, c] = E_T[u] . C_Q[v] - b_T[u] - b_Q[v]
            int sme_done = 0;
#if defined(__ARM_FEATURE_SME)
            if (a_pk && b_pk) {
                sme_done = tiled_gemm_tile_sme(
                    et_u8  + (size_t)(u_beg + tu) * 128u, bt_s32 + (u_beg + tu), u_tile,
                    cq_s8  + (size_t)(v_beg + tv) * 128u, bq_s32 + (v_beg + tv), v_tile,
                    M_tile, M_STRIDE, a_pk, b_pk);
            }
#endif
            if (!sme_done) {
                for (uint32_t r = 0u; r < u_tile; r++) {
                    const uint32_t ug = u_beg + tu + r;
                    const uint8_t *et_r = et_u8 + (size_t)ug * 128;
                    const int32_t bt_r  = bt_s32[ug];
                    int32_t *mrow = M_tile + (size_t)r * M_STRIDE;

                    for (uint32_t c = 0u; c < v_tile; c++) {
                        const uint32_t vg = v_beg + tv + c;
                        mrow[c] = dot128_u8_s8(et_r, cq_s8 + (size_t)vg * 128) - bt_r - bq_s32[vg];
                    }
                }
            }

            // 2. Fused 6-bin (96-bp) Diagonal Hough Corridor Peak Scan (`max(M[r,c], M[r,c+-1]-pen)`)
            //    512-bit SVE2 16-wide pre-filter skips >99% negative cells in 4 vector instructions!
            for (uint32_t r = 0u; r < u_core; r++) {
                const int32_t *mr0 = M_tile + (size_t)r * M_STRIDE;
                const int32_t *mr2 = M_tile + (size_t)(r + 2u) * M_STRIDE;
                uint32_t c = 1u;
#if defined(__ARM_FEATURE_SVE2)
                if (svcntw() == 16u) {
                    const svbool_t p32 = svptrue_b32();
                    for (; c + 16u <= v_core; c += 16u) {
                        svbool_t m0 = svcmpgt_n_s32(p32, svld1_s32(p32, mr0 + c), 0);
                        svbool_t m2 = svcmpgt_n_s32(p32, svld1_s32(p32, mr2 + c + 2u), 0);
                        svbool_t act = svorr_b_z(p32, m0, m2);
                        if (!svptest_any(p32, act)) continue;
                        for (uint32_t cc = c; cc < c + 16u; cc++) {
                            if (mr0[cc] <= 0 && mr2[cc + 2u] <= 0) continue;
                            int32_t tot = 0;
                            for (uint32_t k = 0u; k < 6u; k++) {
                                const int32_t *mr = M_tile + (size_t)(r + k) * M_STRIDE;
                                uint32_t ck = cc + k;
                                int32_t s0 = mr[ck];
                                int32_t sm = mr[ck - 1u] - TWI_B_INDEL16_PEN;
                                int32_t sp = (ck + 1u < v_tile) ? (mr[ck + 1u] - TWI_B_INDEL16_PEN) : sm;
                                tot += twi_b_max3(s0, sm, sp);
                            }
                            if (tot >= corridor_thresh) {
                                if (cand_len == cand_cap) {
                                    cand_cap <<= 1;
                                    cands = (TwiSeedlessCorridor *)realloc(cands, (size_t)cand_cap * sizeof(TwiSeedlessCorridor));
                                }
                                cands[cand_len].tb             = (u_beg + tu + r) << 4;
                                cands[cand_len].qb             = (v_beg + tv + cc) << 4;
                                cands[cand_len].len_bp         = 96u;
                                cands[cand_len].corridor_score = tot;
                                cand_len++;
                            }
                        }
                    }
                }
#endif
                for (; c < v_core; c++) {
                    if (mr0[c] <= 0 && mr2[c + 2u] <= 0) {
                        continue;
                    }
                    int32_t tot = 0;
                    for (uint32_t k = 0u; k < 6u; k++) {
                        const int32_t *mr = M_tile + (size_t)(r + k) * M_STRIDE;
                        uint32_t ck = c + k;
                        int32_t s0 = mr[ck];
                        int32_t sm = mr[ck - 1u] - TWI_B_INDEL16_PEN;
                        int32_t sp = (ck + 1u < v_tile) ? (mr[ck + 1u] - TWI_B_INDEL16_PEN) : sm;
                        tot += twi_b_max3(s0, sm, sp);
                    }
                    if (tot >= corridor_thresh) {
                        if (cand_len == cand_cap) {
                            cand_cap <<= 1;
                            cands = (TwiSeedlessCorridor *)realloc(cands, (size_t)cand_cap * sizeof(TwiSeedlessCorridor));
                        }
                        cands[cand_len].tb             = (u_beg + tu + r) << 4;
                        cands[cand_len].qb             = (v_beg + tv + c) << 4;
                        cands[cand_len].len_bp         = 96u;
                        cands[cand_len].corridor_score = tot;
                        cand_len++;
                    }
                }
            }
        }
    }

    if (cand_len == 0u) {
        free(cands);
        return 0u;
    }

    // Non-maximum suppression (greedy highest-corridor-score first, 64-bp NMS radius along Target)
    qsort(cands, cand_len, sizeof(TwiSeedlessCorridor), cmp_corridor_desc);
    uint32_t n_kept = 0u;
    for (uint32_t i = 0u; i < cand_len && n_kept < max_out; i++) {
        int dup = 0;
        for (uint32_t j = 0u; j < n_kept; j++) {
            int32_t dt = (int32_t)cands[i].tb - (int32_t)out_corridors[j].tb;
            int32_t dq = (int32_t)cands[i].qb - (int32_t)out_corridors[j].qb;
            if (dt >= -64 && dt <= 64 && dq >= -64 && dq <= 64) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            out_corridors[n_kept++] = cands[i];
        }
    }
    free(cands);
    return n_kept;
}
