/*
 * fast_red.c — High-performance in-memory multithreaded + SIMD implementation of
 * Red (REpeat Detector, Girgis 2015, public domain work of NCBI/NLM/NIH) with
 * Progressive Cactus v4.0.0 count-cap (-cap 99.8) and 16-mer / 32-bp R/Y count-min
 * sketches (-sketch 1).
 *
 * Operates directly in-place on resident memory buffers (zero temporary files,
 * zero extra FASTA passes, zero per-chromosome sequence duplication) while
 * preserving exact mathematical parity with upstream Red + Cactus redOpts.
 */

#define _GNU_SOURCE
#include "fast_red.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <float.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#define RED_SEG_MAX_LEN      1000000u
#define RED_SEG_SPLIT_CAP    2000000u   // max sub-segment length is 1,999,999 bp
#define RED_SKETCH_BATCH     8192
#define RED_SKETCH_PREFETCH  24
#define RED_SKETCH_BLOCK     (1 << 22)
#define RED_SKETCH_REF_SIZE  5.923e9
#define RED_KMER_PREFETCH    32
#define RED_LOG_CACHE_SIZE   (1 << 16)
#define RED_MAX_THREADS      256

static double red_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int red_detect_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > RED_MAX_THREADS) n = RED_MAX_THREADS;
    return (int)n;
}

void fast_red_default_config(FastRedConfig *cfg, int threads) {
    if (!cfg) return;
    cfg->threads     = (threads > 0) ? threads : red_detect_cpus();
    cfg->k           = 0;       // auto: clamp(floor(log4(effective_bp)), 12, 15)
    cfg->order       = -1;      // auto: floor(k/2) - 1
    cfg->gau_half    = 0;       // auto: 20 or 40 from GC%
    cfg->threshold   = 2;
    cfg->min_obs     = 3;
    cfg->cap_pct     = 0.0;     // 0.0 -> Cactus v4.0.0 default 99.8%
    cfg->use_sketch  = -1;      // -1  -> Cactus v4.0.0 default enabled (1)
    cfg->reset_upper = 0;       // union with any existing lowercase
    cfg->verbose     = 0;
}

// ---------- Lookup Tables (Exact ChromosomeOneDigit & SketchMasker Encodings) ----------

// Strict ACGT encoding for SketchMasker: A/a=0, C/c=1, G/g=2, T/t=3, everything else=4
static uint8_t g_acgt_strict[256];
// IUPAC 1-digit encoding for Red TableBuilder / Scorer:
// A,M,V->0; C,Y,H,N->1; G,R,S,X->2; T,K,W,B,D->3; non-IUPAC/N flag handled in segment builder
static uint8_t g_iupac_digit[256];
// Valid non-N base for Chromosome::removeN() (Red treats IUPAC ambiguous R,Y,M,K,S,W,H,B,V,D,X as non-N,
// while 'N'/'n' and any non-IUPAC symbol split segments)
static uint8_t g_is_non_n[256];
static pthread_once_t g_red_lut_once = PTHREAD_ONCE_INIT;

static void red_init_luts(void) {
    memset(g_acgt_strict, 4, sizeof(g_acgt_strict));
    g_acgt_strict['A'] = g_acgt_strict['a'] = 0;
    g_acgt_strict['C'] = g_acgt_strict['c'] = 1;
    g_acgt_strict['G'] = g_acgt_strict['g'] = 2;
    g_acgt_strict['T'] = g_acgt_strict['t'] = 3;

    // Default fallback to C=1 (same as 'N' inside merged <10bp gap)
    memset(g_iupac_digit, 1, sizeof(g_iupac_digit));
    memset(g_is_non_n, 0, sizeof(g_is_non_n));

    const char *g0 = "AaMmVv";
    const char *g1 = "CcYyHh";
    const char *g2 = "GgRrSsXx";
    const char *g3 = "TtKkWwBbDd";
    for (const char *p = g0; *p; p++) { g_iupac_digit[(uint8_t)*p] = 0; g_is_non_n[(uint8_t)*p] = 1; }
    for (const char *p = g1; *p; p++) { g_iupac_digit[(uint8_t)*p] = 1; g_is_non_n[(uint8_t)*p] = 1; }
    for (const char *p = g2; *p; p++) { g_iupac_digit[(uint8_t)*p] = 2; g_is_non_n[(uint8_t)*p] = 1; }
    for (const char *p = g3; *p; p++) { g_iupac_digit[(uint8_t)*p] = 3; g_is_non_n[(uint8_t)*p] = 1; }
    // 'N'/'n' maps to digit 1 ('C') when bridged inside a <10bp gap, but g_is_non_n['N']=0
    g_iupac_digit['N'] = g_iupac_digit['n'] = 1;
}

// ---------- Segment & Interval Data Structures ----------

typedef struct {
    uint32_t rec_idx;
    uint32_t start;   // inclusive 0-based
    uint32_t end;     // inclusive 0-based (len = end - start + 1 <= 1,999,999)
} RedSeg;

typedef struct {
    uint32_t start;   // half-open [start, end) or inclusive depending on stage; here half-open [start, end)
    uint32_t end;
} RedIv;

typedef struct {
    RedIv   *data;
    uint32_t len;
    uint32_t cap;
} RedIvVec;

static inline void iv_vec_push(RedIvVec *v, uint32_t s, uint32_t e) {
    if (s >= e) return;
    if (v->len > 0 && s <= v->data[v->len - 1].end) {
        if (e > v->data[v->len - 1].end) v->data[v->len - 1].end = e;
        return;
    }
    if (v->len == v->cap) {
        uint32_t nc = v->cap ? v->cap * 2u : 16u;
        RedIv *nd = (RedIv *)realloc(v->data, (size_t)nc * sizeof(RedIv));
        if (!nd) { perror("realloc RedIv"); exit(1); }
        v->data = nd;
        v->cap  = nc;
    }
    v->data[v->len].start = s;
    v->data[v->len].end   = e;
    v->len++;
}

static void iv_vec_merge_into(RedIvVec *a, const RedIv *b, uint32_t b_len) {
    if (b_len == 0) return;
    if (a->len == 0) {
        for (uint32_t j = 0; j < b_len; j++) iv_vec_push(a, b[j].start, b[j].end);
        return;
    }
    RedIvVec out = { NULL, 0, a->len + b_len };
    out.data = (RedIv *)malloc((size_t)out.cap * sizeof(RedIv));
    if (!out.data) { perror("malloc RedIv"); exit(1); }
    uint32_t i = 0, j = 0;
    while (i < a->len || j < b_len) {
        RedIv next;
        if (j == b_len || (i < a->len && a->data[i].start <= b[j].start)) {
            next = a->data[i++];
        } else {
            next = b[j++];
        }
        iv_vec_push(&out, next.start, next.end);
    }
    free(a->data);
    *a = out;
}

// ---------- Pass 0: Parallel Record Inspection & Segment Extraction ----------

typedef struct {
    FastRedRec      *recs;
    uint32_t         n_recs;
    int              reset_upper;
    atomic_uint      next_rec;
    RedSeg         **rec_segs;
    uint32_t        *rec_nsegs;
    uint64_t         total_bp;
    uint64_t         effective_bp;
    uint64_t         gc_bp;
    uint64_t         pre_masked_bp;
} ScanPrepShared;

typedef struct {
    ScanPrepShared *sh;
    uint64_t        total_bp;
    uint64_t        effective_bp;
    uint64_t        gc_bp;
    uint64_t        pre_masked_bp;
} ScanPrepWorker;

static void *scan_prep_worker(void *arg) {
    ScanPrepWorker *w = (ScanPrepWorker *)arg;
    ScanPrepShared *sh = w->sh;
    uint64_t tot = 0, eff = 0, gc = 0, pre = 0;

    uint32_t raw_cap = 256;
    RedIv *raw_runs = (RedIv *)malloc((size_t)raw_cap * sizeof(RedIv));
    if (!raw_runs) { perror("malloc raw_runs"); exit(1); }

    for (;;) {
        uint32_t r = atomic_fetch_add_explicit(&sh->next_rec, 1u, memory_order_relaxed);
        if (r >= sh->n_recs) break;

        char *s = sh->recs[r].seq;
        uint32_t n = sh->recs[r].len;
        tot += n;
        if (n == 0) continue;

        uint32_t n_raw = 0;
        int64_t run_start = -1;
        uint64_t rec_gc = 0, rec_pre = 0;

        if (sh->reset_upper) {
            for (uint32_t i = 0; i < n; i++) {
                uint8_t c = (uint8_t)s[i];
                if (c >= 'a' && c <= 'z') {
                    c = (uint8_t)(c - 32);
                    s[i] = (char)c;
                }
                if (c == 'C' || c == 'G') rec_gc++;
                if (g_is_non_n[c]) {
                    if (run_start < 0) run_start = (int64_t)i;
                } else if (run_start >= 0) {
                    if (n_raw == raw_cap) {
                        raw_cap *= 2u;
                        raw_runs = (RedIv *)realloc(raw_runs, (size_t)raw_cap * sizeof(RedIv));
                        if (!raw_runs) { perror("realloc raw_runs"); exit(1); }
                    }
                    raw_runs[n_raw].start = (uint32_t)run_start;
                    raw_runs[n_raw].end   = i - 1u;
                    n_raw++;
                    run_start = -1;
                }
            }
        } else {
            for (uint32_t i = 0; i < n; i++) {
                uint8_t c = (uint8_t)s[i];
                if (c >= 'a' && c <= 'z') rec_pre++;
                if (c == 'C' || c == 'c' || c == 'G' || c == 'g') rec_gc++;
                if (g_is_non_n[c]) {
                    if (run_start < 0) run_start = (int64_t)i;
                } else if (run_start >= 0) {
                    if (n_raw == raw_cap) {
                        raw_cap *= 2u;
                        raw_runs = (RedIv *)realloc(raw_runs, (size_t)raw_cap * sizeof(RedIv));
                        if (!raw_runs) { perror("realloc raw_runs"); exit(1); }
                    }
                    raw_runs[n_raw].start = (uint32_t)run_start;
                    raw_runs[n_raw].end   = i - 1u;
                    n_raw++;
                    run_start = -1;
                }
            }
        }
        if (run_start >= 0) {
            if (n_raw == raw_cap) {
                raw_cap *= 2u;
                raw_runs = (RedIv *)realloc(raw_runs, (size_t)raw_cap * sizeof(RedIv));
                if (!raw_runs) { perror("realloc raw_runs"); exit(1); }
            }
            raw_runs[n_raw].start = (uint32_t)run_start;
            raw_runs[n_raw].end   = n - 1u;
            n_raw++;
        }

        gc  += rec_gc;
        pre += rec_pre;
        if (n_raw == 0) continue;

        // Exact Chromosome::mergeSegments(): merge runs with s1 - e < 10, keep len >= 20
        uint32_t n_merged = 0;
        uint32_t cur_s = raw_runs[0].start;
        uint32_t cur_e = raw_runs[0].end;
        for (uint32_t i = 1; i < n_raw; i++) {
            uint32_t s1 = raw_runs[i].start;
            uint32_t e1 = raw_runs[i].end;
            if (s1 - cur_e < 10u) {
                cur_e = e1;
            } else {
                if (cur_e - cur_s + 1u >= 20u) {
                    raw_runs[n_merged].start = cur_s;
                    raw_runs[n_merged].end   = cur_e;
                    n_merged++;
                }
                cur_s = s1;
                cur_e = e1;
            }
        }
        if (cur_e - cur_s + 1u >= 20u) {
            raw_runs[n_merged].start = cur_s;
            raw_runs[n_merged].end   = cur_e;
            n_merged++;
        }
        if (n_merged == 0) continue;

        // Exact Chromosome::makeSegmentList(1000000)
        uint32_t n_sub = 0;
        for (uint32_t i = 0; i < n_merged; i++) {
            uint32_t L = raw_runs[i].end - raw_runs[i].start + 1u;
            n_sub += (L > RED_SEG_MAX_LEN) ? (L / RED_SEG_MAX_LEN) : 1u;
        }
        RedSeg *segs = (RedSeg *)malloc((size_t)n_sub * sizeof(RedSeg));
        if (!segs) { perror("malloc RedSeg"); exit(1); }
        uint32_t out_k = 0;
        for (uint32_t i = 0; i < n_merged; i++) {
            uint32_t s0 = raw_runs[i].start;
            uint32_t e0 = raw_runs[i].end;
            uint32_t L  = e0 - s0 + 1u;
            eff += L;
            if (L > RED_SEG_MAX_LEN) {
                uint32_t frag_num = L / RED_SEG_MAX_LEN;
                for (uint32_t h = 0; h < frag_num; h++) {
                    uint32_t fs = s0 + h * RED_SEG_MAX_LEN;
                    uint32_t fe = (h == frag_num - 1u) ? e0 : (fs + RED_SEG_MAX_LEN - 1u);
                    segs[out_k].rec_idx = r;
                    segs[out_k].start   = fs;
                    segs[out_k].end     = fe;
                    out_k++;
                }
            } else {
                segs[out_k].rec_idx = r;
                segs[out_k].start   = s0;
                segs[out_k].end     = e0;
                out_k++;
            }
        }
        sh->rec_segs[r]  = segs;
        sh->rec_nsegs[r] = out_k;
    }

    free(raw_runs);
    w->total_bp     = tot;
    w->effective_bp = eff;
    w->gc_bp        = gc;
    w->pre_masked_bp = pre;
    return NULL;
}

// ---------- Stage 0: Parallel Count-Min SketchMasker (16-mer & 32-bp R/Y) ----------

typedef struct {
    const char *name;
    int         span;
    int         ry;
    double      scale;
    int         floor_c;
    int         gap;
    int         min_high;
} RedSketchSeed;

static inline uint64_t red_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t red_even_bits(uint64_t x) {
#if defined(__BMI2__)
    return _pext_u64(x, 0x5555555555555555ULL);
#else
    x &= 0x5555555555555555ULL;
    x = (x | (x >> 1)) & 0x3333333333333333ULL;
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
    return x;
#endif
}

static inline int red_low_complexity(uint64_t fwd, int span, int ry) {
    for (int per = 1; per <= 4; per++) {
        int n = span - per;
        uint64_t m = (n >= 32) ? ~0ULL : ((1ULL << (2 * n)) - 1ULL);
        uint64_t d = (fwd ^ (fwd >> (2 * per))) & m;
        int nd = __builtin_popcountll((d | (d >> 1)) & 0x5555555555555555ULL & m);
        if (nd * 100 < 35 * n) return 1;
    }
    if (ry) {
        uint64_t r = red_even_bits(fwd);
        for (int per = 1; per <= 4; per++) {
            int n = span - per;
            uint64_t m = (1ULL << n) - 1ULL;
            int nd = __builtin_popcountll((r ^ (r >> per)) & m);
            if (nd * 100 < 22 * n) return 1;
        }
    }
    return 0;
}

static inline void sat_inc_u8(uint8_t *cell) {
    uint8_t v = __atomic_load_n(cell, __ATOMIC_RELAXED);
    while (v < 255u) {
        if (__atomic_compare_exchange_n(cell, &v, (uint8_t)(v + 1u), 1,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
}

static inline void sat_inc_u16(uint16_t *cell) {
    uint16_t v = __atomic_load_n(cell, __ATOMIC_RELAXED);
    while (v < 65535u) {
        if (__atomic_compare_exchange_n(cell, &v, (uint16_t)(v + 1u), 1,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
}

typedef struct {
    const FastRedRec    *recs;
    uint32_t             n_recs;
    const RedSeg        *tasks;
    uint32_t             n_tasks;
    const uint64_t      *rec_bit_off; // [n_recs]: word offset into hi_bits
    uint64_t            *hi_bits;     // 1 bit per base S where seed starting at S has count >= C
    RedSketchSeed        seed;
    uint64_t             M;
    uint64_t             MM;
    uint32_t             C;
    int                  width;
    void                *table;
    RedIvVec            *sketch_ivs;  // [n_recs]
    atomic_uint          next_idx;
} SketchWorkShared;

static void *sketch_zero_worker(void *arg) {
    SketchWorkShared *sh = (SketchWorkShared *)arg;
    const size_t tot_bytes = (size_t)(sh->M * 2ULL) * (size_t)sh->width;
    const size_t CHUNK = (4ULL << 20);
    const uint32_t n_ch = (uint32_t)((tot_bytes + CHUNK - 1ULL) / CHUNK);
    for (;;) {
        uint32_t ci = atomic_fetch_add_explicit(&sh->next_idx, 1u, memory_order_relaxed);
        if (ci >= n_ch) break;
        size_t beg = (size_t)ci * CHUNK;
        size_t len = (beg + CHUNK <= tot_bytes) ? CHUNK : (tot_bytes - beg);
        memset((char *)sh->table + beg, 0, len);
    }
    return NULL;
}

static void *sketch_count_worker(void *arg) {
    SketchWorkShared *sh = (SketchWorkShared *)arg;
    const int K = sh->seed.span;
    const int ry = sh->seed.ry;
    const uint64_t MM = sh->MM;
    const uint64_t span_mask = (K == 32) ? ~0ULL : ((1ULL << (2 * K)) - 1ULL);
    uint8_t  *a8  = (uint8_t *)sh->table;
    uint8_t  *b8  = a8 + sh->M;
    uint16_t *a16 = (uint16_t *)sh->table;
    uint16_t *b16 = a16 + sh->M;

    uint32_t *i1 = (uint32_t *)malloc(RED_SKETCH_BATCH * sizeof(uint32_t));
    uint32_t *i2 = (uint32_t *)malloc(RED_SKETCH_BATCH * sizeof(uint32_t));
    if (!i1 || !i2) { perror("malloc sketch batch"); exit(1); }

    for (;;) {
        uint32_t ti = atomic_fetch_add_explicit(&sh->next_idx, 1u, memory_order_relaxed);
        if (ti >= sh->n_tasks) break;

        uint32_t r = sh->tasks[ti].rec_idx;
        const char *s = sh->recs[r].seq;
        uint32_t end_pos = sh->tasks[ti].end;
        uint32_t beg_end = sh->tasks[ti].start;
        uint32_t scan_s  = (beg_end >= (uint32_t)(K - 1)) ? (beg_end - (uint32_t)(K - 1)) : 0u;

        uint64_t fwd = 0, rc = 0;
        int run = 0, nb = 0;
        for (uint32_t j = scan_s; j <= end_pos + 1u; j++) {
            if (j <= end_pos) {
                uint8_t b = g_acgt_strict[(uint8_t)s[j]];
                if (b > 3u) {
                    run = 0; fwd = rc = 0;
                    continue;
                }
                fwd = ((fwd << 2) | b) & span_mask;
                rc  = (rc >> 2) | ((uint64_t)(b ^ 3u) << (2 * (K - 1)));
                run++;
                if (j < beg_end || run < K || red_low_complexity(fwd, K, ry)) {
                    continue;
                }
                uint64_t kf = ry ? red_even_bits(fwd) : fwd;
                uint64_t kr = ry ? red_even_bits(rc)  : rc;
                uint64_t h  = red_mix64(kf < kr ? kf : kr);
                i1[nb] = (uint32_t)(h & MM);
                i2[nb] = (uint32_t)((h >> 32) & MM);
                nb++;
            }
            if (nb == RED_SKETCH_BATCH || (j == end_pos + 1u && nb > 0)) {
                if (sh->width == 1) {
                    for (int q = 0; q < nb; q++) {
                        if (q + RED_SKETCH_PREFETCH < nb) {
                            __builtin_prefetch(a8 + i1[q + RED_SKETCH_PREFETCH], 0, 1);
                            __builtin_prefetch(b8 + i2[q + RED_SKETCH_PREFETCH], 0, 1);
                        }
                        sat_inc_u8(&a8[i1[q]]);
                        sat_inc_u8(&b8[i2[q]]);
                    }
                } else {
                    for (int q = 0; q < nb; q++) {
                        if (q + RED_SKETCH_PREFETCH < nb) {
                            __builtin_prefetch(a16 + i1[q + RED_SKETCH_PREFETCH], 0, 1);
                            __builtin_prefetch(b16 + i2[q + RED_SKETCH_PREFETCH], 0, 1);
                        }
                        sat_inc_u16(&a16[i1[q]]);
                        sat_inc_u16(&b16[i2[q]]);
                    }
                }
                nb = 0;
            }
        }
    }

    free(i1);
    free(i2);
    return NULL;
}

// Parallel 2 Mbp chunked seed-threshold evaluation into hi_bits bitset
static void *sketch_mark_hits_worker(void *arg) {
    SketchWorkShared *sh = (SketchWorkShared *)arg;
    const int K = sh->seed.span;
    const int ry = sh->seed.ry;
    const uint32_t C = sh->C;
    const uint64_t MM = sh->MM;
    const uint64_t span_mask = (K == 32) ? ~0ULL : ((1ULL << (2 * K)) - 1ULL);
    const uint8_t  *a8  = (const uint8_t *)sh->table;
    const uint8_t  *b8  = a8 + sh->M;
    const uint16_t *a16 = (const uint16_t *)sh->table;
    const uint16_t *b16 = a16 + sh->M;

    uint32_t *i1 = (uint32_t *)malloc(RED_SKETCH_BATCH * sizeof(uint32_t));
    uint32_t *i2 = (uint32_t *)malloc(RED_SKETCH_BATCH * sizeof(uint32_t));
    uint32_t *ip = (uint32_t *)malloc(RED_SKETCH_BATCH * sizeof(uint32_t));
    if (!i1 || !i2 || !ip) { perror("malloc sketch mark"); exit(1); }

    for (;;) {
        uint32_t ti = atomic_fetch_add_explicit(&sh->next_idx, 1u, memory_order_relaxed);
        if (ti >= sh->n_tasks) break;

        uint32_t r = sh->tasks[ti].rec_idx;
        const char *s = sh->recs[r].seq;
        uint32_t end_pos = sh->tasks[ti].end;
        uint32_t beg_end = sh->tasks[ti].start;
        if (sh->recs[r].len < (uint32_t)K) continue;

        uint32_t scan_s = (beg_end >= (uint32_t)(K - 1)) ? (beg_end - (uint32_t)(K - 1)) : 0u;
        uint64_t *rec_bits = sh->hi_bits + sh->rec_bit_off[r];

        uint64_t fwd = 0, rc = 0;
        int run = 0, nb = 0;
        for (uint32_t j = scan_s; j <= end_pos + 1u; j++) {
            if (j <= end_pos) {
                uint8_t b = g_acgt_strict[(uint8_t)s[j]];
                if (b > 3u) {
                    run = 0; fwd = rc = 0;
                    continue;
                }
                fwd = ((fwd << 2) | b) & span_mask;
                rc  = (rc >> 2) | ((uint64_t)(b ^ 3u) << (2 * (K - 1)));
                run++;
                if (j < beg_end || run < K || red_low_complexity(fwd, K, ry)) continue;
                uint64_t kf = ry ? red_even_bits(fwd) : fwd;
                uint64_t kr = ry ? red_even_bits(rc)  : rc;
                uint64_t h  = red_mix64(kf < kr ? kf : kr);
                i1[nb] = (uint32_t)(h & MM);
                i2[nb] = (uint32_t)((h >> 32) & MM);
                ip[nb] = j - (uint32_t)(K - 1); // seed start position S!
                nb++;
            }
            if (nb == RED_SKETCH_BATCH || (j == end_pos + 1u && nb > 0)) {
                if (sh->width == 1) {
                    for (int q = 0; q < nb; q++) {
                        if (q + RED_SKETCH_PREFETCH < nb) {
                            __builtin_prefetch(a8 + i1[q + RED_SKETCH_PREFETCH], 0, 0);
                            __builtin_prefetch(b8 + i2[q + RED_SKETCH_PREFETCH], 0, 0);
                        }
                        uint32_t x = a8[i1[q]], y = b8[i2[q]];
                        uint32_t cnt = x < y ? x : y;
                        if (cnt >= C) {
                            uint32_t S = ip[q];
                            __atomic_fetch_or(&rec_bits[S >> 6], 1ULL << (S & 63u), __ATOMIC_RELAXED);
                        }
                    }
                } else {
                    for (int q = 0; q < nb; q++) {
                        if (q + RED_SKETCH_PREFETCH < nb) {
                            __builtin_prefetch(a16 + i1[q + RED_SKETCH_PREFETCH], 0, 0);
                            __builtin_prefetch(b16 + i2[q + RED_SKETCH_PREFETCH], 0, 0);
                        }
                        uint32_t x = a16[i1[q]], y = b16[i2[q]];
                        uint32_t cnt = x < y ? x : y;
                        if (cnt >= C) {
                            uint32_t S = ip[q];
                            __atomic_fetch_or(&rec_bits[S >> 6], 1ULL << (S & 63u), __ATOMIC_RELAXED);
                        }
                    }
                }
                nb = 0;
            }
        }
    }

    free(i1); free(i2); free(ip);
    return NULL;
}

// Fast ctzll bitset walk chaining only set hi_bits per record (sub-millisecond for 20 Mbp!)
static void *sketch_chain_worker(void *arg) {
    SketchWorkShared *sh = (SketchWorkShared *)arg;
    const int K = sh->seed.span;
    const int gap = sh->seed.gap;
    const int min_high = sh->seed.min_high;
    RedIvVec found = { NULL, 0, 0 };

    for (;;) {
        uint32_t r = atomic_fetch_add_explicit(&sh->next_idx, 1u, memory_order_relaxed);
        if (r >= sh->n_recs) break;
        const int64_t n = (int64_t)sh->recs[r].len;
        if (n < K) continue;

        uint64_t *rec_bits = sh->hi_bits + sh->rec_bit_off[r];
        uint32_t n_words = (uint32_t)((n + 63) >> 6);
        found.len = 0;
        int64_t cs = -1, ce = -1;
        int cn = 0;

        for (uint32_t w = 0; w < n_words; w++) {
            uint64_t bm = rec_bits[w];
            if (bm == 0ULL) continue;
            rec_bits[w] = 0ULL; // clear simultaneously for next seed!
            while (bm) {
                int bit = __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                int64_t S = ((int64_t)w << 6) + bit;
                if (cs >= 0 && S <= ce + gap) {
                    if (S + K > ce) ce = S + K;
                    cn++;
                    continue;
                }
                if (cs >= 0) {
                    if (cn >= min_high) {
                        iv_vec_push(&found, (uint32_t)cs, (uint32_t)(ce < n ? ce : n));
                    }
                }
                cs = S;
                ce = S + K;
                cn = 1;
            }
        }
        if (cs >= 0 && cn >= min_high) {
            iv_vec_push(&found, (uint32_t)cs, (uint32_t)(ce < n ? ce : n));
        }
        if (found.len > 0) {
            iv_vec_merge_into(&sh->sketch_ivs[r], found.data, found.len);
        }
    }
    free(found.data);
    return NULL;
}

static void run_parallel_sketches(const FastRedRec *recs, uint32_t n_recs,
                                  uint64_t genome_size, int nth,
                                  RedIvVec *sketch_ivs) {
    if (genome_size == 0) return;

    uint32_t cap_t = n_recs + (uint32_t)(genome_size / (2ULL << 20)) + 16u;
    RedSeg *tasks = (RedSeg *)malloc((size_t)cap_t * sizeof(RedSeg));
    uint64_t *rec_bit_off = (uint64_t *)malloc((size_t)(n_recs + 1u) * sizeof(uint64_t));
    if (!tasks || !rec_bit_off) { perror("malloc sketch tasks"); exit(1); }

    uint32_t n_tasks = 0;
    uint64_t tot_bit_words = 0;
    const uint32_t CHUNK = (2u << 20);
    for (uint32_t r = 0; r < n_recs; r++) {
        rec_bit_off[r] = tot_bit_words;
        uint32_t len = recs[r].len;
        tot_bit_words += (len + 63u) >> 6;
        if (len < 16u) continue;
        for (uint32_t s = 0; s < len; s += CHUNK) {
            uint32_t e = (s + CHUNK < len) ? (s + CHUNK - 1u) : (len - 1u);
            if (n_tasks == cap_t) {
                cap_t *= 2u;
                tasks = (RedSeg *)realloc(tasks, (size_t)cap_t * sizeof(RedSeg));
                if (!tasks) { perror("realloc sketch tasks"); exit(1); }
            }
            tasks[n_tasks].rec_idx = r;
            tasks[n_tasks].start   = s;
            tasks[n_tasks].end     = e;
            n_tasks++;
        }
    }
    if (n_tasks == 0) { free(tasks); free(rec_bit_off); return; }

    int bits = (int)ceil(log2((double)genome_size)) + 1;
    if (bits < 20) bits = 20;
    if (bits > 30) bits = 30;

    const RedSketchSeed seeds[2] = {
        { "16-mer", 16, 0, 128.0, 16, 20, 3 },
        { "32-bp R/Y", 32, 1,  64.0,  8, 20, 6 }
    };

    // Reuse one sketch table across both seeds (parallel zeroing avoids single-thread kernel page-fault stall!)
    long c0 = lround(seeds[0].scale * (double)genome_size / RED_SKETCH_REF_SIZE);
    if (c0 < seeds[0].floor_c) c0 = seeds[0].floor_c;
    if (c0 > 65535L) c0 = 65535L;
    int max_width = (c0 <= 255L) ? 1 : 2;
    uint64_t M = 1ULL << bits;

    void *table = malloc((size_t)(M * 2ULL) * (size_t)max_width);
    uint64_t *hi_bits = (uint64_t *)calloc((size_t)(tot_bit_words + 1ULL), sizeof(uint64_t));
    if (!table || !hi_bits) { perror("malloc sketch table/hi_bits"); exit(1); }

    pthread_t ths[RED_MAX_THREADS];
    for (int si = 0; si < 2; si++) {
        long c = lround(seeds[si].scale * (double)genome_size / RED_SKETCH_REF_SIZE);
        if (c < seeds[si].floor_c) c = seeds[si].floor_c;
        if (c > 65535L) c = 65535L;
        uint32_t C = (uint32_t)c;
        int width = (C <= 255u) ? 1 : 2;

        SketchWorkShared sh;
        sh.recs        = recs;
        sh.n_recs      = n_recs;
        sh.tasks       = tasks;
        sh.n_tasks     = n_tasks;
        sh.rec_bit_off = rec_bit_off;
        sh.hi_bits     = hi_bits;
        sh.seed        = seeds[si];
        sh.M           = M;
        sh.MM          = M - 1ULL;
        sh.C           = C;
        sh.width       = width;
        sh.table       = table;
        sh.sketch_ivs  = sketch_ivs;

        // 0. Parallel zeroing of sketch table across nth threads
        atomic_init(&sh.next_idx, 0u);
        for (int t = 1; t < nth; t++) pthread_create(&ths[t], NULL, sketch_zero_worker, &sh);
        sketch_zero_worker(&sh);
        for (int t = 1; t < nth; t++) pthread_join(ths[t], NULL);

        // 1. Parallel count across 2 Mbp tasks
        atomic_init(&sh.next_idx, 0u);
        for (int t = 1; t < nth; t++) pthread_create(&ths[t], NULL, sketch_count_worker, &sh);
        sketch_count_worker(&sh);
        for (int t = 1; t < nth; t++) pthread_join(ths[t], NULL);

        // 2. Parallel mark high-copy seed starts across 2 Mbp tasks
        atomic_init(&sh.next_idx, 0u);
        for (int t = 1; t < nth; t++) pthread_create(&ths[t], NULL, sketch_mark_hits_worker, &sh);
        sketch_mark_hits_worker(&sh);
        for (int t = 1; t < nth; t++) pthread_join(ths[t], NULL);

        // 3. Fast ctzll bitset walk per record
        int use_rec_nth = ((uint32_t)nth > n_recs) ? (int)n_recs : nth;
        if (use_rec_nth < 1) use_rec_nth = 1;
        atomic_init(&sh.next_idx, 0u);
        for (int t = 1; t < use_rec_nth; t++) pthread_create(&ths[t], NULL, sketch_chain_worker, &sh);
        sketch_chain_worker(&sh);
        for (int t = 1; t < use_rec_nth; t++) pthread_join(ths[t], NULL);
    }

    free(hi_bits);
    free(table);
    free(rec_bit_off);
    free(tasks);
}

// ---------- Stage 1: Parallel K-mer & Markov Background Counting + Enrichment ----------

static inline uint32_t red_revcomp_key(uint32_t key, int k) {
    uint32_t x = key ^ ((1u << (2 * k)) - 1u);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
    x = (x >> 16) | (x << 16);
    return x >> (32 - 2 * k);
}

static inline uint32_t red_reverse_key(uint32_t key, int k) {
    uint32_t x = key;
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
    x = (x >> 16) | (x << 16);
    return x >> (32 - 2 * k);
}

typedef struct {
    const FastRedRec *recs;
    const RedSeg     *all_segs;
    uint32_t          n_segs;
    int               k;
    int               order;
    int32_t          *kmer_counts; // [4^k]
    atomic_uint       next_seg;
} TableCountShared;

typedef struct {
    TableCountShared *sh;
    int64_t          *bg_counts[8]; // m = 0 .. order (word len 1 .. order+1, max 4^7 = 16384)
} TableCountWorker;

static void *table_count_worker(void *arg) {
    TableCountWorker *w  = (TableCountWorker *)arg;
    TableCountShared *sh = w->sh;
    const int k = sh->k;
    const int o = sh->order;
    const uint32_t k_mask = (1u << (2 * k)) - 1u;
    int32_t * restrict vals = sh->kmer_counts;

    uint32_t bg_masks[8];
    for (int m = 0; m <= o; m++) bg_masks[m] = (1u << (2 * (m + 1))) - 1u;

    uint32_t ring[RED_KMER_PREFETCH];
    const uint32_t rmask = RED_KMER_PREFETCH - 1u;

    for (;;) {
        uint32_t si = atomic_fetch_add_explicit(&sh->next_seg, 1u, memory_order_relaxed);
        if (si >= sh->n_segs) break;

        const RedSeg seg = sh->all_segs[si];
        const char * restrict s = sh->recs[seg.rec_idx].seq;
        const uint32_t start = seg.start;
        const uint32_t end   = seg.end;
        const uint32_t len   = end - start + 1u;

        // 1. Update thread-local Markov background tables (1 .. o+1, all fit in L1/L2 cache!)
        uint32_t roll_bg = 0;
        for (uint32_t pos = start; pos <= end; pos++) {
            uint32_t d = g_iupac_digit[(uint8_t)s[pos]];
            roll_bg = (roll_bg << 2) | d;
            uint32_t seen = pos - start + 1u;
            int max_m = (seen <= (uint32_t)o) ? (int)(seen - 1u) : o;
            for (int m = 0; m <= max_m; m++) {
                w->bg_counts[m][roll_bg & bg_masks[m]]++;
            }
        }

        // 2. Update global 4^k count table with 32-ahead software prefetch + homopolymer run coalescing
        if (len < (uint32_t)k) continue;
        const uint32_t total_kmers = len - (uint32_t)k + 1u;

        uint32_t rolling = 0;
        for (int j = 0; j < k; j++) {
            rolling = (rolling << 2) | g_iupac_digit[(uint8_t)s[start + (uint32_t)j]];
        }
        ring[0] = rolling;
        __builtin_prefetch(&vals[rolling], 1, 0);

        uint32_t primed = 1u;
        while (primed < RED_KMER_PREFETCH && primed < total_kmers) {
            uint32_t d = g_iupac_digit[(uint8_t)s[start + primed + (uint32_t)k - 1u]];
            rolling = ((rolling << 2) | d) & k_mask;
            ring[primed & rmask] = rolling;
            __builtin_prefetch(&vals[rolling], 1, 0);
            primed++;
        }

        uint32_t prev_key = ring[0];
        int32_t  run_cnt  = 0;

        for (uint32_t n = 0; n < total_kmers; n++) {
            uint32_t cur_key = ring[n & rmask];
            if (cur_key == prev_key) {
                run_cnt++;
            } else {
                __atomic_fetch_add(&vals[prev_key], run_cnt, __ATOMIC_RELAXED);
                prev_key = cur_key;
                run_cnt  = 1;
            }

            uint32_t ahead = n + RED_KMER_PREFETCH;
            if (ahead < total_kmers) {
                uint32_t d = g_iupac_digit[(uint8_t)s[start + ahead + (uint32_t)k - 1u]];
                rolling = ((rolling << 2) | d) & k_mask;
                ring[ahead & rmask] = rolling;
                __builtin_prefetch(&vals[rolling], 1, 0);
            }
        }
        if (run_cnt > 0) {
            __atomic_fetch_add(&vals[prev_key], run_cnt, __ATOMIC_RELAXED);
        }
    }
    return NULL;
}

// Parallel -cap percentile histogram + bitset flagging
#define RED_CAP_HIST_MAX (1 << 20)

typedef struct {
    const int32_t *values;
    uint64_t       table_size;
    int            k;
    int64_t        cap_thresh;
    uint64_t      *high_kmers;
    atomic_uint    next_chunk;
    uint32_t       n_chunks;
} CapWorkShared;

typedef struct {
    CapWorkShared *sh;
    int64_t       *hist;
    int64_t        distinct;
} CapHistWorker;

static void *cap_hist_worker(void *arg) {
    CapHistWorker *w  = (CapHistWorker *)arg;
    CapWorkShared *sh = w->sh;
    const int32_t *vals = sh->values;
    const int k = sh->k;
    const uint64_t tsize = sh->table_size;
    int64_t * restrict hist = w->hist;
    int64_t dist = 0;
    const uint64_t CHUNK = 1ULL << 20;

    for (;;) {
        uint32_t ci = atomic_fetch_add_explicit(&sh->next_chunk, 1u, memory_order_relaxed);
        if (ci >= sh->n_chunks) break;
        uint64_t beg = (uint64_t)ci * CHUNK;
        uint64_t end = beg + CHUNK;
        if (end > tsize) end = tsize;
        for (uint64_t x = beg; x < end; x++) {
            uint64_t y = red_revcomp_key((uint32_t)x, k);
            if (y < x) continue;
            int64_t c = (int64_t)vals[x] + (y == x ? 0 : (int64_t)vals[y]);
            if (c > 0) {
                hist[c < RED_CAP_HIST_MAX ? c : RED_CAP_HIST_MAX]++;
                dist++;
            }
        }
    }
    w->distinct = dist;
    return NULL;
}

static void *cap_flag_worker(void *arg) {
    CapWorkShared *sh = (CapWorkShared *)arg;
    const int32_t *vals = sh->values;
    const int k = sh->k;
    const uint64_t tsize = sh->table_size;
    const int64_t thresh = sh->cap_thresh;
    uint64_t *high = sh->high_kmers;
    const uint64_t CHUNK = 1ULL << 20;

    for (;;) {
        uint32_t ci = atomic_fetch_add_explicit(&sh->next_chunk, 1u, memory_order_relaxed);
        if (ci >= sh->n_chunks) break;
        uint64_t beg = (uint64_t)ci * CHUNK;
        uint64_t end = beg + CHUNK;
        if (end > tsize) end = tsize;
        for (uint64_t x = beg; x < end; x++) {
            uint64_t y = red_revcomp_key((uint32_t)x, k);
            if (y < x) continue;
            int64_t c = (int64_t)vals[x] + (y == x ? 0 : (int64_t)vals[y]);
            if (c > thresh) {
                __atomic_fetch_or(&high[x >> 6], 1ULL << (x & 63u), __ATOMIC_RELAXED);
                __atomic_fetch_or(&high[y >> 6], 1ULL << (y & 63u), __ATOMIC_RELAXED);
            }
        }
    }
    return NULL;
}

// Parallel EnrichmentMarkovView::processTable()
typedef struct {
    int32_t      *values;
    uint64_t      table_size;
    int           k;
    int           order;
    int           min_obs;
    double        eff_len;
    const int32_t *bg_probs[8];
    atomic_uint   next_chunk;
    uint32_t      n_chunks;
    int32_t       max_vals[RED_MAX_THREADS];
} EnrichWorkShared;

typedef struct {
    EnrichWorkShared *sh;
    int               tid;
} EnrichWorkerArg;

static void *enrich_process_worker(void *arg) {
    EnrichWorkerArg  *wa = (EnrichWorkerArg *)arg;
    EnrichWorkShared *sh = wa->sh;
    int32_t * restrict vals = sh->values;
    const int k = sh->k;
    const int o = sh->order;
    const int min_obs = sh->min_obs;
    const double l = sh->eff_len;
    const double factor = 10000.0;
    const int model_num = o + 1;
    const int32_t * const o_table = sh->bg_probs[model_num - 1];
    const int results_size = k - o - 1;
    const uint32_t word_mask = (1u << (2 * (o + 1))) - 1u;
    const uint64_t tsize = sh->table_size;
    const uint64_t CHUNK = 1ULL << 18; // multiple of 4

    int32_t local_max = 0;

    for (;;) {
        uint32_t ci = atomic_fetch_add_explicit(&sh->next_chunk, 1u, memory_order_relaxed);
        if (ci >= sh->n_chunks) break;
        uint64_t beg = (uint64_t)ci * CHUNK;
        uint64_t end = beg + CHUNK;
        if (end > tsize) end = tsize;

        double lower_p = 1.0, upper_p = 1.0;
        for (uint64_t y = beg; y < end; y++) {
            if ((y & 3ULL) == 0ULL) {
                lower_p = 1.0;
                for (int m = 0; m < model_num - 1; m++) {
                    uint32_t prefix = (uint32_t)(y >> (2 * (k - m - 1)));
                    lower_p *= ((double)sh->bg_probs[m][prefix]) / factor;
                }
                upper_p = 1.0;
                for (int i = 0; i < results_size; i++) {
                    uint32_t word = (uint32_t)((y >> (2 * (k - i - o - 1))) & word_mask);
                    upper_p *= ((double)o_table[word]) / factor;
                }
            }
            uint32_t last_word = (uint32_t)(y & word_mask);
            double exp_cnt = l * lower_p * upper_p * (((double)o_table[last_word]) / factor);
            int32_t obs = vals[y];
            int32_t enr = 0;
            if (obs >= min_obs && (double)obs > exp_cnt) {
                enr = (int32_t)round((double)obs - exp_cnt);
            }
            vals[y] = enr;
            if (enr > local_max) local_max = enr;
        }
    }
    sh->max_vals[wa->tid] = local_max;
    return NULL;
}

// ---------- Stage 2 & 3: Segment Scoring, SIMD Gaussian DetectorMaxima & HMM Training ----------

static inline void score_segment_forward(const char * restrict s,
                                         uint32_t seg_start, uint32_t seg_end,
                                         int k, const int32_t * restrict kmer_table,
                                         int32_t * restrict out_scores) {
    const uint32_t len = seg_end - seg_start + 1u;
    const uint32_t k_mask = (1u << (2 * k)) - 1u;
    const uint32_t total_kmers = len - (uint32_t)k + 1u;

    uint32_t rolling = 0;
    for (int j = 0; j < k; j++) {
        rolling = (rolling << 2) | g_iupac_digit[(uint8_t)s[seg_start + (uint32_t)j]];
    }
    uint32_t ring[RED_KMER_PREFETCH];
    const uint32_t rmask = RED_KMER_PREFETCH - 1u;
    ring[0] = rolling;
    __builtin_prefetch(&kmer_table[rolling], 0, 0);

    uint32_t primed = 1u;
    while (primed < RED_KMER_PREFETCH && primed < total_kmers) {
        uint32_t d = g_iupac_digit[(uint8_t)s[seg_start + primed + (uint32_t)k - 1u]];
        rolling = ((rolling << 2) | d) & k_mask;
        ring[primed & rmask] = rolling;
        __builtin_prefetch(&kmer_table[rolling], 0, 0);
        primed++;
    }

    for (uint32_t n = 0; n < total_kmers; n++) {
        out_scores[n] = kmer_table[ring[n & rmask]];
        uint32_t ahead = n + RED_KMER_PREFETCH;
        if (ahead < total_kmers) {
            uint32_t d = g_iupac_digit[(uint8_t)s[seg_start + ahead + (uint32_t)k - 1u]];
            rolling = ((rolling << 2) | d) & k_mask;
            ring[ahead & rmask] = rolling;
            __builtin_prefetch(&kmer_table[rolling], 0, 0);
        }
    }
    // Trailing k-1 bases copy last word's score (exact Scorer::score lines 41-43)
    int32_t last_sc = out_scores[total_kmers - 1u];
    for (uint32_t n = total_kmers; n < len; n++) {
        out_scores[n] = last_sc;
    }
}

typedef struct {
    const FastRedRec *recs;
    const RedSeg     *all_segs;
    uint32_t          n_segs;
    int               k;
    int               thr;
    const int32_t    *kmer_table;
    atomic_uint       next_seg;
    uint64_t          le_counts[RED_MAX_THREADS];
} Stage2Shared;

typedef struct {
    Stage2Shared *sh;
    int           tid;
} Stage2WorkerArg;

static void *stage2_pct_worker(void *arg) {
    Stage2WorkerArg *wa = (Stage2WorkerArg *)arg;
    Stage2Shared    *sh = wa->sh;
    const int k   = sh->k;
    const int thr = sh->thr;
    const int32_t * restrict tbl = sh->kmer_table;
    const uint32_t k_mask = (1u << (2 * k)) - 1u;

    uint64_t le = 0;
    uint32_t ring[RED_KMER_PREFETCH];
    const uint32_t rmask = RED_KMER_PREFETCH - 1u;

    for (;;) {
        uint32_t si = atomic_fetch_add_explicit(&sh->next_seg, 1u, memory_order_relaxed);
        if (si >= sh->n_segs) break;

        const RedSeg seg = sh->all_segs[si];
        const char * restrict s = sh->recs[seg.rec_idx].seq;
        const uint32_t start = seg.start;
        const uint32_t len   = seg.end - start + 1u;
        const uint32_t total_kmers = len - (uint32_t)k + 1u;

        uint32_t rolling = 0;
        for (int j = 0; j < k; j++) rolling = (rolling << 2) | g_iupac_digit[(uint8_t)s[start + (uint32_t)j]];
        ring[0] = rolling;
        __builtin_prefetch(&tbl[rolling], 0, 0);

        uint32_t primed = 1u;
        while (primed < RED_KMER_PREFETCH && primed < total_kmers) {
            uint32_t d = g_iupac_digit[(uint8_t)s[start + primed + (uint32_t)k - 1u]];
            rolling = ((rolling << 2) | d) & k_mask;
            ring[primed & rmask] = rolling;
            __builtin_prefetch(&tbl[rolling], 0, 0);
            primed++;
        }

        int32_t last_sc = 0;
        for (uint32_t n = 0; n < total_kmers; n++) {
            int32_t sc = tbl[ring[n & rmask]];
            last_sc = sc;
            if (sc <= thr) le++;
            uint32_t ahead = n + RED_KMER_PREFETCH;
            if (ahead < total_kmers) {
                uint32_t d = g_iupac_digit[(uint8_t)s[start + ahead + (uint32_t)k - 1u]];
                rolling = ((rolling << 2) | d) & k_mask;
                ring[ahead & rmask] = rolling;
                __builtin_prefetch(&tbl[rolling], 0, 0);
            }
        }
        if (last_sc <= thr) le += (len - total_kmers);
    }
    sh->le_counts[wa->tid] = le;
    return NULL;
}

// SIMD-accelerated exact IEEE-754 FP64 Gaussian smooth (8 positions in parallel via AVX-512,
// 4 via AVX2, summing h = 0 .. 2*half_w in identical order to upstream DetectorMaxima::smooth)
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void gaussian_smooth_segment(const int32_t * restrict o_scores,
                                    int len, int half_w,
                                    const double * restrict mask_data,
                                    double full_mask_sum,
                                    double * restrict sm_out) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    const int mask_len = 2 * half_w + 1;
    const double inv_full = 1.0 / full_mask_sum;
    (void)inv_full;

    int i = 0;
    // Left boundary (i < half_w or i + half_w >= len)
    int interior_beg = half_w;
    int interior_end = len - half_w; // exclusive of right boundary

    for (; i < interior_beg && i < len; i++) {
        int win_s  = i - half_w;
        int mask_s = 0;
        if (win_s < 0) { mask_s = -win_s; win_s = 0; }
        int win_e = (i + half_w >= len) ? (len - 1) : (i + half_w);
        int win_l = win_e - win_s + 1;
        const double  *m = mask_data + mask_s;
        const int32_t *o = o_scores + win_s;
        double sum = 0.0, msum = 0.0;
        if (win_l == mask_len) {
            for (int h = 0; h < mask_len; h++) sum += (double)o[h] * m[h];
            msum = full_mask_sum;
        } else {
            for (int h = 0; h < win_l; h++) {
                double w = m[h];
                sum  += (double)o[h] * w;
                msum += w;
            }
        }
        sm_out[i] = sum / msum;
    }

    // Interior fast path: win_l == mask_len everywhere in [interior_beg, interior_end)
#if defined(__AVX512F__)
    if (interior_beg < interior_end) {
        const __m512d v_fsum = _mm512_set1_pd(full_mask_sum);
        for (; i + 8 <= interior_end; i += 8) {
            const int32_t *base_o = o_scores + (i - half_w);
            __m512d v_sum = _mm512_setzero_pd();
            for (int h = 0; h < mask_len; h++) {
                __m256i v_i32 = _mm256_loadu_si256((const __m256i *)(base_o + h));
                __m512d v_o   = _mm512_cvtepi32_pd(v_i32);
                __m512d v_m   = _mm512_set1_pd(mask_data[h]);
                v_sum = _mm512_add_pd(v_sum, _mm512_mul_pd(v_o, v_m));
            }
            _mm512_storeu_pd(sm_out + i, _mm512_div_pd(v_sum, v_fsum));
        }
    }
#elif defined(__AVX2__)
    if (interior_beg < interior_end) {
        const __m256d v_fsum = _mm256_set1_pd(full_mask_sum);
        for (; i + 4 <= interior_end; i += 4) {
            const int32_t *base_o = o_scores + (i - half_w);
            __m256d v_sum = _mm256_setzero_pd();
            for (int h = 0; h < mask_len; h++) {
                __m128i v_i32 = _mm_loadu_si128((const __m128i *)(base_o + h));
                __m256d v_o   = _mm256_cvtepi32_pd(v_i32);
                __m256d v_m   = _mm256_set1_pd(mask_data[h]);
                v_sum = _mm256_add_pd(v_sum, _mm256_mul_pd(v_o, v_m));
            }
            _mm256_storeu_pd(sm_out + i, _mm256_div_pd(v_sum, v_fsum));
        }
    }
#endif

    for (; i < interior_end; i++) {
        const int32_t *o = o_scores + (i - half_w);
        double sum = 0.0;
        for (int h = 0; h < mask_len; h++) sum += (double)o[h] * mask_data[h];
        sm_out[i] = sum / full_mask_sum;
    }

    // Right boundary
    for (; i < len; i++) {
        int win_s  = i - half_w;
        int mask_s = 0;
        if (win_s < 0) { mask_s = -win_s; win_s = 0; }
        int win_e = (i + half_w >= len) ? (len - 1) : (i + half_w);
        int win_l = win_e - win_s + 1;
        const double  *m = mask_data + mask_s;
        const int32_t *o = o_scores + win_s;
        double sum = 0.0, msum = 0.0;
        for (int h = 0; h < win_l; h++) {
            double w = m[h];
            sum  += (double)o[h] * w;
            msum += w;
        }
        sm_out[i] = sum / msum;
    }
}

static inline int count_less_than_int(const int32_t *v, int s, int e, double t_det) {
    // Since v[u] is integer and t_det = thr + 0.1 (e.g. 2.1), v[u] < t_det <=> v[u] <= (int)floor(t_det)
    int count = 0;
    for (int u = s; u <= e; u++) {
        if ((double)v[u] < t_det) count++;
    }
    return count;
}

// Exact DetectorMaxima on segment-relative coordinates [0 .. len-1], outputting inclusive [start, end] regions
static uint32_t detect_maxima_regions(const int32_t * restrict o_scores,
                                      int len, int half_s, double t_det, double p_pct,
                                      const double * restrict mask_data, double full_mask_sum,
                                      double * restrict sm_buf,
                                      double * restrict fst_buf,
                                      double * restrict snd_buf,
                                      int32_t * restrict maxima_buf,
                                      RedIv * restrict sep_buf,
                                      RedIv * restrict reg_out) {
    const int w = 10;
    const int e_step = half_s;
    if (len <= 2 * w + 10) return 0;

    gaussian_smooth_segment(o_scores, len, half_s, mask_data, full_mask_sum, sm_buf);

    // deriveFirst & deriveSecond (exact sliding window order)
    const int d_len = len - 2 * w;
    double l1 = 0.0, r1 = 0.0;
    for (int i = 0; i < w; i++) l1 += sm_buf[i];
    for (int i = w + 1; i <= 2 * w; i++) r1 += sm_buf[i];
    fst_buf[0] = round(-1.0 * l1 + r1);
    for (int i = w + 1; i < len - w; i++) {
        l1 -= sm_buf[i - w - 1];
        l1 += sm_buf[i - 1];
        r1 -= sm_buf[i];
        r1 += sm_buf[i + w];
        fst_buf[i - w] = round(-1.0 * l1 + r1);
    }

    double l2 = 0.0, r2 = 0.0;
    const double d2 = 2.0 * w;
    for (int i = 0; i < w; i++) l2 += sm_buf[i];
    for (int i = w + 1; i <= 2 * w; i++) r2 += sm_buf[i];
    snd_buf[0] = round(l2 + r2 - d2 * sm_buf[w]);
    for (int i = w + 1; i < len - w; i++) {
        l2 -= sm_buf[i - w - 1];
        l2 += sm_buf[i - 1];
        r2 -= sm_buf[i];
        r2 += sm_buf[i + w];
        snd_buf[i - w] = round(l2 + r2 - d2 * sm_buf[i]);
    }

    // findMaxima
    int n_max = 0;
    for (int i = 1; i < d_len; i++) {
        double mag = fabs(fst_buf[i - 1] - fst_buf[i]);
        if (fst_buf[i] == 0.0 ||
            (fst_buf[i - 1] < 0.0 && fst_buf[i] > 0.0) ||
            (fst_buf[i - 1] > 0.0 && fst_buf[i] < 0.0)) {
            if (snd_buf[i] < 0.0 && mag > 0.0) {
                int peak = i + w;
                int ps = peak - half_s; if (ps < 0) ps = 0;
                int pe = peak + half_s; if (pe >= len) pe = len - 1;
                double cnt = (double)count_less_than_int(o_scores, ps, pe, t_det);
                double v = (100.0 * cnt) / (double)(pe - ps + 1);
                if (v < p_pct) {
                    maxima_buf[n_max++] = peak;
                }
            }
        }
    }
    if (n_max == 0) return 0;

    // findSeparators & findRegions
    int n_sep = 0;
    for (int i = 0; i < n_max - 1; i++) {
        int s = maxima_buf[i];
        int e = maxima_buf[i + 1];
        double cnt = (double)count_less_than_int(o_scores, s, e, t_det);
        double v = (100.0 * cnt) / (double)(e - s + 1);
        if (v >= p_pct) {
            sep_buf[n_sep].start = (uint32_t)s;
            sep_buf[n_sep].end   = (uint32_t)e;
            n_sep++;
        }
    }

    int n_reg = 0;
    int cur_s = maxima_buf[0];
    for (int k = 0; k < n_sep; k++) {
        reg_out[n_reg].start = (uint32_t)cur_s;
        reg_out[n_reg].end   = sep_buf[k].start;
        n_reg++;
        cur_s = (int)sep_buf[k].end;
    }
    reg_out[n_reg].start = (uint32_t)cur_s;
    reg_out[n_reg].end   = (uint32_t)maxima_buf[n_max - 1];
    n_reg++;

    // extendRegions (inclusive coordinates [regionStart, regionEnd] inside [0, len-1])
    int write = -1;
    for (int rd = 0; rd < n_reg; rd++) {
        int rs = (int)reg_out[rd].start;
        int re = (int)reg_out[rd].end;
        if (rs == re) {
            rs -= half_s; if (rs < 0) rs = 0;
            re += half_s; if (re >= len) re = len - 1;
            reg_out[rd].start = (uint32_t)rs;
            reg_out[rd].end   = (uint32_t)re;
        }

        int l_end = (write < 0) ? 0 : (int)reg_out[write].end;
        for (int u = rs; u >= l_end; u -= e_step) {
            int d = u - e_step + 1;
            if (d < l_end) d = l_end;
            double v = (100.0 * (double)count_less_than_int(o_scores, d, u, t_det)) / (double)e_step;
            if (v >= p_pct) break;
            rs = d;
        }
        if ((double)o_scores[rs] < t_det) {
            for (int a = rs; a < re; a++) {
                if ((double)o_scores[a] >= t_det) { rs = a; break; }
            }
        } else {
            for (int a = rs; a >= l_end; a--) {
                if ((double)o_scores[a] >= t_det) rs = a;
                else break;
            }
        }
        reg_out[rd].start = (uint32_t)rs;

        int r_end = (rd == n_reg - 1) ? (len - 1) : (int)reg_out[rd + 1].start;
        for (int u = re; u <= r_end; u += e_step) {
            int d = u + e_step - 1;
            if (d > r_end) d = r_end;
            double v = (100.0 * (double)count_less_than_int(o_scores, u, d, t_det)) / (double)e_step;
            if (v >= p_pct) break;
            re = d;
        }
        if ((double)o_scores[re] < t_det) {
            for (int a = re; a > rs; a--) {
                if ((double)o_scores[a] >= t_det) { re = a; break; }
            }
        } else {
            for (int a = re; a <= r_end; a++) {
                if ((double)o_scores[a] >= t_det) re = a;
                else break;
            }
        }
        reg_out[rd].end = (uint32_t)re;

        if (write >= 0) {
            int pe = (int)reg_out[write].end;
            // Util::isOverlapping(ps, pe, rs, re): since ps <= rs, overlaps iff rs <= pe
            if (rs <= pe) {
                if (re > pe) reg_out[write].end = (uint32_t)re;
                continue;
            }
        }
        write++;
        reg_out[write] = reg_out[rd];
    }

    return (uint32_t)(write + 1);
}

typedef struct {
    const FastRedRec *recs;
    const RedSeg     *all_segs;
    uint32_t          n_segs;
    int               k;
    int               half_s;
    double            t_base;
    double            log_base;
    int               is_one;
    double            t_det;
    double            p_pct;
    int               state_num;
    int               pos_states;
    const int32_t    *kmer_table;
    const int32_t    *log_lut;
    const double     *mask_data;
    double            full_mask_sum;
    atomic_uint       next_seg;
} Stage3Shared;

typedef struct {
    Stage3Shared *sh;
    uint64_t     *p_cnt; // [state_num]
    uint64_t     *t_cnt; // [state_num * state_num]
} Stage3Worker;

static inline void take_log_scores(int32_t * restrict sc, uint32_t len,
                                   int is_one, double log_base, const int32_t * restrict log_lut) {
    const int32_t lowest = is_one ? 2 : 1;
    for (uint32_t i = 0; i < len; i++) {
        int32_t v = sc[i];
        if (v >= lowest) {
            sc[i] = (v < RED_LOG_CACHE_SIZE) ? log_lut[v] : (int32_t)ceil(log((double)v) / log_base);
        }
    }
}

static void *stage3_train_worker(void *arg) {
    Stage3Worker *w  = (Stage3Worker *)arg;
    Stage3Shared *sh = w->sh;
    const int S   = sh->state_num;
    const int P   = sh->pos_states;
    uint64_t * restrict p_cnt = w->p_cnt;
    uint64_t * restrict t_cnt = w->t_cnt;

    // Thread-local scratch for max 2 Mbp segment (zero per-segment heap allocations)
    int32_t *sc_buf  = (int32_t *)malloc(RED_SEG_SPLIT_CAP * sizeof(int32_t));
    double  *sm_buf  = (double  *)malloc(RED_SEG_SPLIT_CAP * sizeof(double));
    double  *fst_buf = (double  *)malloc(RED_SEG_SPLIT_CAP * sizeof(double));
    double  *snd_buf = (double  *)malloc(RED_SEG_SPLIT_CAP * sizeof(double));
    int32_t *max_buf = (int32_t *)malloc(RED_SEG_SPLIT_CAP * sizeof(int32_t));
    RedIv   *sep_buf = (RedIv   *)malloc((RED_SEG_SPLIT_CAP / 2u) * sizeof(RedIv));
    RedIv   *reg_buf = (RedIv   *)malloc((RED_SEG_SPLIT_CAP / 2u) * sizeof(RedIv));
    if (!sc_buf || !sm_buf || !fst_buf || !snd_buf || !max_buf || !sep_buf || !reg_buf) {
        perror("malloc stage3 scratch"); exit(1);
    }

    for (;;) {
        uint32_t si = atomic_fetch_add_explicit(&sh->next_seg, 1u, memory_order_relaxed);
        if (si >= sh->n_segs) break;

        const RedSeg seg = sh->all_segs[si];
        const char *s = sh->recs[seg.rec_idx].seq;
        const uint32_t len = seg.end - seg.start + 1u;

        score_segment_forward(s, seg.start, seg.end, sh->k, sh->kmer_table, sc_buf);

        uint32_t n_cand = detect_maxima_regions(
            sc_buf, (int)len, sh->half_s, sh->t_det, sh->p_pct,
            sh->mask_data, sh->full_mask_sum,
            sm_buf, fst_buf, snd_buf, max_buf, sep_buf, reg_buf);
        if (n_cand == 0) continue;

        take_log_scores(sc_buf, len, sh->is_one, sh->log_base, sh->log_lut);

        // Exact HMM::trainHelper2 on segment [0 .. len-1] with candidates reg_buf[0 .. n_cand-1]
        uint32_t f_start = reg_buf[0].start;
        if (f_start > 0u) {
            p_cnt[P + sc_buf[0]]++;
            for (uint32_t i = 0; i + 1u < f_start; i++) {
                t_cnt[(P + sc_buf[i]) * S + (P + sc_buf[i + 1u])]++;
            }
            t_cnt[(P + sc_buf[f_start - 1u]) * S + sc_buf[f_start]]++;
        }

        for (uint32_t ci = 0; ci + 1u < n_cand; ci++) {
            uint32_t cs = reg_buf[ci].start;
            uint32_t ce = reg_buf[ci].end;
            p_cnt[sc_buf[cs]]++;
            for (uint32_t i = cs; i < ce; i++) {
                t_cnt[sc_buf[i] * S + sc_buf[i + 1u]]++;
            }
            t_cnt[sc_buf[ce] * S + (P + sc_buf[ce + 1u])]++;

            uint32_t ns = reg_buf[ci + 1u].start;
            // Negative region [ce + 1 .. ns - 1]
            p_cnt[P + sc_buf[ce + 1u]]++;
            for (uint32_t i = ce + 1u; i + 1u < ns; i++) {
                t_cnt[(P + sc_buf[i]) * S + (P + sc_buf[i + 1u])]++;
            }
            t_cnt[(P + sc_buf[ns - 1u]) * S + sc_buf[ns]]++;
        }

        uint32_t ls = reg_buf[n_cand - 1u].start;
        uint32_t le = reg_buf[n_cand - 1u].end;
        p_cnt[sc_buf[ls]]++;
        for (uint32_t i = ls; i < le; i++) {
            t_cnt[sc_buf[i] * S + sc_buf[i + 1u]]++;
        }
        if (len - 1u > le) {
            t_cnt[sc_buf[le] * S + (P + sc_buf[le + 1u])]++;
            p_cnt[P + sc_buf[le + 1u]]++;
            for (uint32_t i = le + 1u; i + 1u < len; i++) {
                t_cnt[(P + sc_buf[i]) * S + (P + sc_buf[i + 1u])]++;
            }
        }
    }

    free(sc_buf); free(sm_buf); free(fst_buf); free(snd_buf);
    free(max_buf); free(sep_buf); free(reg_buf);
    return NULL;
}

// ---------- Stage 4: Parallel Zero-Copy 3-Strand Viterbi Decode + In-Place Masking ----------

static void viterbi_decode_and_mark(const int32_t * restrict sc,
                                    uint32_t len, int k,
                                    int state_num, int pos_states,
                                    const double * restrict priors,
                                    const double * restrict trans,
                                    uint8_t * restrict back_ptr,
                                    uint8_t * restrict mask_flags,
                                    int reversed_coords) {
    int prev_p_st = sc[0];
    double prev_p_val = priors[prev_p_st];
    double prev_n_val = priors[pos_states + prev_p_st];
    back_ptr[0] = 0;

    for (uint32_t i = 1; i < len; i++) {
        int pp = prev_p_st;
        int pn = pos_states + pp;
        int cp = sc[i];
        int cn = pos_states + cp;

        const double *from_p = trans + (size_t)pp * (size_t)state_num;
        const double *from_n = trans + (size_t)pn * (size_t)state_num;

        uint8_t fl = 0;
        double p1 = prev_p_val + from_p[cp];
        double p2 = prev_n_val + from_n[cp];
        double cur_p_val;
        if (p1 > p2) { cur_p_val = p1; } else { cur_p_val = p2; fl |= 1u; }

        double p3 = prev_p_val + from_p[cn];
        double p4 = prev_n_val + from_n[cn];
        double cur_n_val;
        if (p3 > p4) { cur_n_val = p3; } else { cur_n_val = p4; fl |= 2u; }

        back_ptr[i] = fl;
        prev_p_st  = cp;
        prev_p_val = cur_p_val;
        prev_n_val = cur_n_val;
    }

    // Walk backwards from len-1 down to 1, reading back_ptr[i] BEFORE writing decoded state into back_ptr[i]
    int is_ngtv = (prev_n_val > prev_p_val) ? 1 : 0;
    uint8_t cur_pos = is_ngtv ? 0u : 1u;
    for (uint32_t i = len - 1u; i > 0u; i--) {
        uint8_t fl = back_ptr[i];
        back_ptr[i] = cur_pos;
        is_ngtv = is_ngtv ? ((fl & 2u) != 0u) : ((fl & 1u) != 0u);
        cur_pos = is_ngtv ? 0u : 1u;
    }
    back_ptr[0] = cur_pos;

    // Extract positive runs, extend right by k - 1 (clamped to len - 1), and mark mask_flags[0..len-1]
    int in_rpt = 0;
    uint32_t rs = 0;
    for (uint32_t i = 0; i < len; i++) {
        if (back_ptr[i] && !in_rpt) {
            in_rpt = 1;
            rs = i;
        } else if (!back_ptr[i] && in_rpt) {
            uint32_t re = i - 1u + (uint32_t)(k - 1);
            if (re >= len) re = len - 1u;
            if (!reversed_coords) {
                memset(mask_flags + rs, 1, (size_t)(re - rs + 1u));
            } else {
                // Reversed coordinate [rs .. re] maps to forward [len - 1 - re .. len - 1 - rs]
                uint32_t fs = (len - 1u) - re;
                uint32_t fe = (len - 1u) - rs;
                memset(mask_flags + fs, 1, (size_t)(fe - fs + 1u));
            }
            in_rpt = 0;
        }
    }
    if (in_rpt) {
        uint32_t re = len - 1u;
        if (!reversed_coords) {
            memset(mask_flags + rs, 1, (size_t)(re - rs + 1u));
        } else {
            uint32_t fs = 0u;
            uint32_t fe = (len - 1u) - rs;
            memset(mask_flags + fs, 1, (size_t)(fe - fs + 1u));
        }
    }
}

typedef struct {
    FastRedRec     *recs;
    const RedSeg   *all_segs;
    uint32_t        n_segs;
    int             k;
    int             is_one;
    double          log_base;
    int             state_num;
    int             pos_states;
    const int32_t  *kmer_table;
    const int32_t  *log_lut;
    const double   *priors;
    const double   *trans;
    const uint64_t *high_kmers; // NULL if cap disabled
    atomic_uint     next_seg;
    uint64_t        newly_masked[RED_MAX_THREADS];
} Stage4SegShared;

typedef struct {
    Stage4SegShared *sh;
    int              tid;
} Stage4SegWorker;

static void *stage4_seg_worker(void *arg) {
    Stage4SegWorker *wa = (Stage4SegWorker *)arg;
    Stage4SegShared *sh = wa->sh;
    const int k = sh->k;
    const uint32_t k_mask = (1u << (2 * k)) - 1u;
    const int32_t * restrict tbl = sh->kmer_table;
    const int32_t * restrict log_lut = sh->log_lut;
    const int is_one = sh->is_one;
    const double log_base = sh->log_base;
    const int32_t lowest = is_one ? 2 : 1;

    uint32_t *fwd_keys  = (uint32_t *)malloc(RED_SEG_SPLIT_CAP * sizeof(uint32_t));
    int32_t  *sc_buf    = (int32_t  *)malloc(RED_SEG_SPLIT_CAP * sizeof(int32_t));
    uint8_t  *back_ptr  = (uint8_t  *)malloc(RED_SEG_SPLIT_CAP * sizeof(uint8_t));
    uint8_t  *mask_flag = (uint8_t  *)malloc(RED_SEG_SPLIT_CAP * sizeof(uint8_t));
    if (!fwd_keys || !sc_buf || !back_ptr || !mask_flag) {
        perror("malloc stage4 scratch"); exit(1);
    }

    uint64_t new_m = 0;

    for (;;) {
        uint32_t si = atomic_fetch_add_explicit(&sh->next_seg, 1u, memory_order_relaxed);
        if (si >= sh->n_segs) break;

        const RedSeg seg = sh->all_segs[si];
        char * restrict s = sh->recs[seg.rec_idx].seq;
        const uint32_t start = seg.start;
        const uint32_t len   = seg.end - start + 1u;
        const uint32_t total_kmers = len - (uint32_t)k + 1u;

        memset(mask_flag, 0, len);

        // Extract all forward k-mer keys once for this segment (+ mark -cap high_kmers if enabled!)
        uint32_t rolling = 0;
        for (int j = 0; j < k; j++) rolling = (rolling << 2) | g_iupac_digit[(uint8_t)s[start + (uint32_t)j]];
        fwd_keys[0] = rolling;
        for (uint32_t n = 1; n < total_kmers; n++) {
            uint32_t d = g_iupac_digit[(uint8_t)s[start + n + (uint32_t)k - 1u]];
            rolling = ((rolling << 2) | d) & k_mask;
            fwd_keys[n] = rolling;
        }

        if (sh->high_kmers) {
            const uint64_t * restrict hk = sh->high_kmers;
            int64_t run_s = -1, run_e = -1;
            for (uint32_t n = 0; n < total_kmers; n++) {
                uint32_t key = fwd_keys[n];
                if ((hk[key >> 6] >> (key & 63u)) & 1ULL) {
                    if (run_s >= 0 && (int64_t)n <= run_e + 1) {
                        run_e = (int64_t)n + k - 1;
                    } else {
                        if (run_s >= 0) memset(mask_flag + run_s, 1, (size_t)(run_e - run_s + 1));
                        run_s = (int64_t)n;
                        run_e = (int64_t)n + k - 1;
                    }
                }
            }
            if (run_s >= 0) memset(mask_flag + run_s, 1, (size_t)(run_e - run_s + 1));
        }

        // 1. Forward strand Viterbi
        for (uint32_t n = 0; n < total_kmers; n++) {
            if (n + RED_KMER_PREFETCH < total_kmers)
                __builtin_prefetch(&tbl[fwd_keys[n + RED_KMER_PREFETCH]], 0, 0);
            int32_t v = tbl[fwd_keys[n]];
            if (v >= lowest) v = (v < RED_LOG_CACHE_SIZE) ? log_lut[v] : (int32_t)ceil(log((double)v) / log_base);
            sc_buf[n] = v;
        }
        for (uint32_t n = total_kmers; n < len; n++) sc_buf[n] = sc_buf[total_kmers - 1u];
        viterbi_decode_and_mark(sc_buf, len, k, sh->state_num, sh->pos_states,
                                sh->priors, sh->trans, back_ptr, mask_flag, 0);

        // 2. Reverse-Complement strand Viterbi (zero sequence copy: key at j' is revcomp(fwd_keys[total_kmers - 1 - j']))
        for (uint32_t jp = 0; jp < total_kmers; jp++) {
            uint32_t rc_key = red_revcomp_key(fwd_keys[total_kmers - 1u - jp], k);
            int32_t v = tbl[rc_key];
            if (v >= lowest) v = (v < RED_LOG_CACHE_SIZE) ? log_lut[v] : (int32_t)ceil(log((double)v) / log_base);
            sc_buf[jp] = v;
        }
        for (uint32_t jp = total_kmers; jp < len; jp++) sc_buf[jp] = sc_buf[total_kmers - 1u];
        viterbi_decode_and_mark(sc_buf, len, k, sh->state_num, sh->pos_states,
                                sh->priors, sh->trans, back_ptr, mask_flag, 1);

        // 3. Reverse (non-complement) strand Viterbi (zero sequence copy: key at j' is reverse(fwd_keys[total_kmers - 1 - j']))
        for (uint32_t jp = 0; jp < total_kmers; jp++) {
            uint32_t rev_key = red_reverse_key(fwd_keys[total_kmers - 1u - jp], k);
            int32_t v = tbl[rev_key];
            if (v >= lowest) v = (v < RED_LOG_CACHE_SIZE) ? log_lut[v] : (int32_t)ceil(log((double)v) / log_base);
            sc_buf[jp] = v;
        }
        for (uint32_t jp = total_kmers; jp < len; jp++) sc_buf[jp] = sc_buf[total_kmers - 1u];
        viterbi_decode_and_mark(sc_buf, len, k, sh->state_num, sh->pos_states,
                                sh->priors, sh->trans, back_ptr, mask_flag, 1);

        // Apply soft-masking in-place to s[start .. start + len - 1] (disjoint across all segments!)
        char * restrict dst = s + start;
        for (uint32_t i = 0; i < len; i++) {
            if (mask_flag[i]) {
                uint8_t c = (uint8_t)dst[i];
                if (c >= 'A' && c <= 'Z') {
                    dst[i] = (char)(c | 0x20u);
                    new_m++;
                }
            }
        }
    }

    free(fwd_keys); free(sc_buf); free(back_ptr); free(mask_flag);
    sh->newly_masked[wa->tid] = new_m;
    return NULL;
}

typedef struct {
    FastRedRec     *recs;
    const RedIvVec *sketch_ivs;
    uint32_t        n_recs;
    atomic_uint     next_rec;
    uint64_t        newly_masked[RED_MAX_THREADS];
} ApplySketchShared;

typedef struct {
    ApplySketchShared *sh;
    int                tid;
} ApplySketchWorker;

static void *apply_sketch_worker(void *arg) {
    ApplySketchWorker *wa = (ApplySketchWorker *)arg;
    ApplySketchShared *sh = wa->sh;
    uint64_t new_m = 0;

    for (;;) {
        uint32_t r = atomic_fetch_add_explicit(&sh->next_rec, 1u, memory_order_relaxed);
        if (r >= sh->n_recs) break;
        const RedIvVec *iv = &sh->sketch_ivs[r];
        if (iv->len == 0) continue;
        char * restrict s = sh->recs[r].seq;
        uint32_t n = sh->recs[r].len;
        for (uint32_t j = 0; j < iv->len; j++) {
            uint32_t a = iv->data[j].start;
            uint32_t b = iv->data[j].end;
            if (b > n) b = n;
            for (uint32_t p = a; p < b; p++) {
                uint8_t c = (uint8_t)s[p];
                if (c >= 'A' && c <= 'Z') {
                    s[p] = (char)(c | 0x20u);
                    new_m++;
                }
            }
        }
    }
    sh->newly_masked[wa->tid] = new_m;
    return NULL;
}

// ---------- Top-Level Orchestrator ----------

int fast_red_mask_records(FastRedRec *recs, uint32_t n_recs,
                          const FastRedConfig *cfg_in,
                          FastRedStats *stats_out,
                          const char *label) {
    double t0 = red_now_sec();
    pthread_once(&g_red_lut_once, red_init_luts);

    FastRedConfig cfg;
    if (cfg_in) cfg = *cfg_in;
    else fast_red_default_config(&cfg, 0);

    int nth = cfg.threads > 0 ? cfg.threads : red_detect_cpus();
    if (nth > RED_MAX_THREADS) nth = RED_MAX_THREADS;
    if (nth < 1) nth = 1;

    double cap_pct = (cfg.cap_pct == 0.0) ? 99.8 : cfg.cap_pct;
    int use_sketch = (cfg.use_sketch < 0) ? 1 : cfg.use_sketch;
    int thr = (cfg.threshold > 0) ? cfg.threshold : 2;
    int min_obs = (cfg.min_obs >= 0) ? cfg.min_obs : 3;

    if (stats_out) memset(stats_out, 0, sizeof(*stats_out));
    if (!recs || n_recs == 0) return 0;

    // ---- Pass 0: Parallel record inspection & 1 Mbp segment extraction ----
    double tp0 = red_now_sec();
    RedSeg   **rec_segs  = (RedSeg **)calloc(n_recs, sizeof(RedSeg *));
    uint32_t  *rec_nsegs = (uint32_t *)calloc(n_recs, sizeof(uint32_t));
    if (!rec_segs || !rec_nsegs) { perror("calloc rec_segs"); exit(1); }

    ScanPrepShared prep_sh;
    memset(&prep_sh, 0, sizeof(prep_sh));
    prep_sh.recs        = recs;
    prep_sh.n_recs      = n_recs;
    prep_sh.reset_upper = cfg.reset_upper;
    prep_sh.rec_segs    = rec_segs;
    prep_sh.rec_nsegs   = rec_nsegs;
    atomic_init(&prep_sh.next_rec, 0u);

    pthread_t ths[RED_MAX_THREADS];
    ScanPrepWorker pworkers[RED_MAX_THREADS];
    int use_prep_nth = ((uint32_t)nth > n_recs) ? (int)n_recs : nth;
    if (use_prep_nth < 1) use_prep_nth = 1;
    for (int t = 0; t < use_prep_nth; t++) pworkers[t].sh = &prep_sh;
    for (int t = 1; t < use_prep_nth; t++) pthread_create(&ths[t], NULL, scan_prep_worker, &pworkers[t]);
    scan_prep_worker(&pworkers[0]);
    for (int t = 1; t < use_prep_nth; t++) pthread_join(ths[t], NULL);

    uint64_t total_bp = 0, effective_bp = 0, gc_bp = 0, pre_masked_bp = 0;
    for (int t = 0; t < use_prep_nth; t++) {
        total_bp      += pworkers[t].total_bp;
        effective_bp  += pworkers[t].effective_bp;
        gc_bp         += pworkers[t].gc_bp;
        pre_masked_bp += pworkers[t].pre_masked_bp;
    }

    uint32_t n_segs = 0;
    for (uint32_t r = 0; r < n_recs; r++) n_segs += rec_nsegs[r];
    RedSeg *all_segs = NULL;
    if (n_segs > 0) {
        all_segs = (RedSeg *)malloc((size_t)n_segs * sizeof(RedSeg));
        if (!all_segs) { perror("malloc all_segs"); exit(1); }
        uint32_t off = 0;
        for (uint32_t r = 0; r < n_recs; r++) {
            if (rec_nsegs[r] > 0) {
                memcpy(all_segs + off, rec_segs[r], (size_t)rec_nsegs[r] * sizeof(RedSeg));
                off += rec_nsegs[r];
                free(rec_segs[r]);
            }
        }
    }
    free(rec_segs);
    free(rec_nsegs);
    double dt_prep = red_now_sec() - tp0;

    // ---- Stage 0: Count-Min SketchMasker (freed BEFORE allocating 4^k table, matching Red peak RSS!) ----
    double tsk0 = red_now_sec();
    RedIvVec *sketch_ivs = NULL;
    if (use_sketch && total_bp > 0) {
        sketch_ivs = (RedIvVec *)calloc(n_recs, sizeof(RedIvVec));
        if (!sketch_ivs) { perror("calloc sketch_ivs"); exit(1); }
        run_parallel_sketches(recs, n_recs, total_bp, nth, sketch_ivs);
    }
    double dt_sketch = red_now_sec() - tsk0;

    uint64_t newly_masked = 0;
    int k_used = 0, o_used = 0, gau_used = 0;
    double gc_pct = (effective_bp > 0) ? (100.0 * (double)gc_bp / (double)effective_bp) : 50.0;
    double dt_tbl = 0.0, dt_train = 0.0, dt_scan = 0.0;

    if (n_segs > 0 && effective_bp > 0) {
        // Choose parameters identically to RepeatsDetector.cpp
        int k = cfg.k;
        if (k <= 0) {
            k = (int)floor(log((double)effective_bp) / log(4.0));
            if (k > 15) k = 15;
            if (k < 12) k = 12;
        }
        int order = (cfg.order >= 0) ? cfg.order : ((int)floor((double)k / 2.0) - 1);
        if (order < 0) order = 0;
        if (order >= k) order = k - 1;
        int gau_half = (cfg.gau_half > 0) ? cfg.gau_half : ((gc_pct < 33.0 || gc_pct > 67.0) ? 40 : 20);
        double t_val = (thr == 1) ? 1.5 : (double)thr;
        int is_one   = (fabs(t_val - 1.0) < DBL_EPSILON) ? 1 : 0;
        double hmm_base = is_one ? 1.5 : t_val;
        double log_base = log(hmm_base);
        double t_det    = t_val + 0.1;

        k_used = k; o_used = order; gau_used = gau_half;

        // ---- Stage 1: Allocate & populate 4^k table + Markov background + Cap + Enrichment ----
        double tt0 = red_now_sec();
        const uint64_t table_size = 1ULL << (2 * k);
        int32_t *kmer_table = (int32_t *)calloc((size_t)table_size, sizeof(int32_t));
        if (!kmer_table) { perror("calloc Red kmer_table"); exit(1); }

        TableCountShared tsh;
        tsh.recs        = recs;
        tsh.all_segs    = all_segs;
        tsh.n_segs      = n_segs;
        tsh.k           = k;
        tsh.order       = order;
        tsh.kmer_counts = kmer_table;
        atomic_init(&tsh.next_seg, 0u);

        int use_seg_nth = ((uint32_t)nth > n_segs) ? (int)n_segs : nth;
        if (use_seg_nth < 1) use_seg_nth = 1;

        TableCountWorker *tcw = (TableCountWorker *)calloc((size_t)use_seg_nth, sizeof(TableCountWorker));
        for (int t = 0; t < use_seg_nth; t++) {
            tcw[t].sh = &tsh;
            for (int m = 0; m <= order; m++) {
                tcw[t].bg_counts[m] = (int64_t *)calloc(1ULL << (2 * (m + 1)), sizeof(int64_t));
            }
        }
        for (int t = 1; t < use_seg_nth; t++) pthread_create(&ths[t], NULL, table_count_worker, &tcw[t]);
        table_count_worker(&tcw[0]);
        for (int t = 1; t < use_seg_nth; t++) pthread_join(ths[t], NULL);

        // Sum Markov background counts and compute normalized probabilities (* 10000.0)
        int32_t *bg_probs[8] = { NULL };
        for (int m = 0; m <= order; m++) {
            uint32_t m_sz = 1u << (2 * (m + 1));
            bg_probs[m] = (int32_t *)calloc(m_sz, sizeof(int32_t));
            for (uint32_t i = 0; i < m_sz; i += 4u) {
                double sum = 0.0;
                int64_t c4[4] = { 0, 0, 0, 0 };
                for (int t = 0; t < use_seg_nth; t++) {
                    c4[0] += tcw[t].bg_counts[m][i + 0];
                    c4[1] += tcw[t].bg_counts[m][i + 1];
                    c4[2] += tcw[t].bg_counts[m][i + 2];
                    c4[3] += tcw[t].bg_counts[m][i + 3];
                }
                sum = (double)(c4[0] + c4[1] + c4[2] + c4[3]);
                if (sum > 0.0) {
                    for (int j = 0; j < 4; j++) {
                        bg_probs[m][i + (uint32_t)j] = (int32_t)round(10000.0 * ((double)c4[j] / sum));
                    }
                }
            }
            for (int t = 0; t < use_seg_nth; t++) free(tcw[t].bg_counts[m]);
        }
        free(tcw);

        // Optional -cap percentile highKmers bitset (computed BEFORE enrichment overwrites raw counts!)
        uint64_t *high_kmers = NULL;
        if (cap_pct > 0.0 && cap_pct < 100.0) {
            uint32_t n_cap_chunks = (uint32_t)((table_size + (1ULL << 20) - 1ULL) >> 20);
            CapWorkShared csh;
            csh.values     = kmer_table;
            csh.table_size = table_size;
            csh.k          = k;
            csh.n_chunks   = n_cap_chunks;
            atomic_init(&csh.next_chunk, 0u);

            int use_cap_nth = ((uint32_t)nth > n_cap_chunks) ? (int)n_cap_chunks : nth;
            if (use_cap_nth < 1) use_cap_nth = 1;
            CapHistWorker *chw = (CapHistWorker *)calloc((size_t)use_cap_nth, sizeof(CapHistWorker));
            for (int t = 0; t < use_cap_nth; t++) {
                chw[t].sh   = &csh;
                chw[t].hist = (int64_t *)calloc(RED_CAP_HIST_MAX + 1, sizeof(int64_t));
            }
            for (int t = 1; t < use_cap_nth; t++) pthread_create(&ths[t], NULL, cap_hist_worker, &chw[t]);
            cap_hist_worker(&chw[0]);
            for (int t = 1; t < use_cap_nth; t++) pthread_join(ths[t], NULL);

            int64_t distinct = 0;
            for (int t = 0; t < use_cap_nth; t++) distinct += chw[t].distinct;
            for (int t = 1; t < use_cap_nth; t++) {
                for (int c = 0; c <= RED_CAP_HIST_MAX; c++) chw[0].hist[c] += chw[t].hist[c];
                free(chw[t].hist);
            }
            int64_t target_cnt = (int64_t)ceil((cap_pct / 100.0) * (double)distinct);
            int64_t cum = 0, cap_thresh = RED_CAP_HIST_MAX;
            for (int c = 0; c <= RED_CAP_HIST_MAX; c++) {
                cum += chw[0].hist[c];
                if (cum >= target_cnt) { cap_thresh = c; break; }
            }
            free(chw[0].hist);
            free(chw);

            high_kmers = (uint64_t *)calloc((size_t)(table_size / 64ULL + 1ULL), sizeof(uint64_t));
            if (!high_kmers) { perror("calloc high_kmers"); exit(1); }
            csh.cap_thresh = cap_thresh;
            csh.high_kmers = high_kmers;
            atomic_init(&csh.next_chunk, 0u);
            for (int t = 1; t < use_cap_nth; t++) pthread_create(&ths[t], NULL, cap_flag_worker, &csh);
            cap_flag_worker(&csh);
            for (int t = 1; t < use_cap_nth; t++) pthread_join(ths[t], NULL);
        }

        // Parallel EnrichmentMarkovView::processTable()
        uint32_t n_enr_chunks = (uint32_t)((table_size + (1ULL << 18) - 1ULL) >> 18);
        EnrichWorkShared esh;
        memset(&esh, 0, sizeof(esh));
        esh.values     = kmer_table;
        esh.table_size = table_size;
        esh.k          = k;
        esh.order      = order;
        esh.min_obs    = min_obs;
        esh.eff_len    = (double)effective_bp;
        for (int m = 0; m <= order; m++) esh.bg_probs[m] = bg_probs[m];
        esh.n_chunks   = n_enr_chunks;
        atomic_init(&esh.next_chunk, 0u);

        int use_enr_nth = ((uint32_t)nth > n_enr_chunks) ? (int)n_enr_chunks : nth;
        if (use_enr_nth < 1) use_enr_nth = 1;
        EnrichWorkerArg ewa[RED_MAX_THREADS];
        for (int t = 0; t < use_enr_nth; t++) { ewa[t].sh = &esh; ewa[t].tid = t; }
        for (int t = 1; t < use_enr_nth; t++) pthread_create(&ths[t], NULL, enrich_process_worker, &ewa[t]);
        enrich_process_worker(&ewa[0]);
        for (int t = 1; t < use_enr_nth; t++) pthread_join(ths[t], NULL);

        int32_t max_val = 0;
        for (int t = 0; t < use_enr_nth; t++) {
            if (esh.max_vals[t] > max_val) max_val = esh.max_vals[t];
        }
        for (int m = 0; m <= order; m++) free(bg_probs[m]);
        dt_tbl = red_now_sec() - tt0;

        // ---- Stage 2 & 3: Percentage p, SIMD Gaussian DetectorMaxima & Parallel HMM Training ----
        double ttr0 = red_now_sec();
        Stage2Shared s2sh;
        memset(&s2sh, 0, sizeof(s2sh));
        s2sh.recs       = recs;
        s2sh.all_segs   = all_segs;
        s2sh.n_segs     = n_segs;
        s2sh.k          = k;
        s2sh.thr        = (int)t_val;
        s2sh.kmer_table = kmer_table;
        atomic_init(&s2sh.next_seg, 0u);

        Stage2WorkerArg s2wa[RED_MAX_THREADS];
        for (int t = 0; t < use_seg_nth; t++) { s2wa[t].sh = &s2sh; s2wa[t].tid = t; }
        for (int t = 1; t < use_seg_nth; t++) pthread_create(&ths[t], NULL, stage2_pct_worker, &s2wa[t]);
        stage2_pct_worker(&s2wa[0]);
        for (int t = 1; t < use_seg_nth; t++) pthread_join(ths[t], NULL);

        uint64_t tot_le = 0;
        for (int t = 0; t < use_seg_nth; t++) tot_le += s2sh.le_counts[t];
        double p_pct = 100.0 * (double)tot_le / (double)effective_bp;
        if (p_pct < 52.5) p_pct = 52.5;

        if (max_val < 1) max_val = 1;
        int pos_states = (int)ceil(log((double)max_val) / log(hmm_base)) + 1;
        int state_num  = 2 * pos_states;

        // Precompute log table & Gaussian kernel
        int32_t *log_lut = (int32_t *)malloc(RED_LOG_CACHE_SIZE * sizeof(int32_t));
        log_lut[0] = 0;
        for (int i = 1; i < RED_LOG_CACHE_SIZE; i++) {
            log_lut[i] = (int32_t)ceil(log((double)i) / log_base);
        }

        const int mask_len = 2 * gau_half + 1;
        double *mask_data = (double *)malloc((size_t)mask_len * sizeof(double));
        const double PI = 3.14159265358979323846;
        double sigma = (double)gau_half / 3.5;
        if (sigma <= 0.0) sigma = 0.1;
        const double part1 = 1.0 / sqrt(2.0 * PI * pow(sigma, 2.0));
        double full_mask_sum = 0.0;
        for (int i = 0; i < mask_len; i++) {
            mask_data[i] = part1 * exp(-1.0 * pow((double)(i - gau_half), 2.0) / (2.0 * pow(sigma, 2.0)));
            full_mask_sum += mask_data[i];
        }

        Stage3Shared s3sh;
        s3sh.recs          = recs;
        s3sh.all_segs      = all_segs;
        s3sh.n_segs        = n_segs;
        s3sh.k             = k;
        s3sh.half_s        = gau_half;
        s3sh.t_base        = t_val;
        s3sh.log_base      = log_base;
        s3sh.is_one        = is_one;
        s3sh.t_det         = t_det;
        s3sh.p_pct         = p_pct;
        s3sh.state_num     = state_num;
        s3sh.pos_states    = pos_states;
        s3sh.kmer_table    = kmer_table;
        s3sh.log_lut       = log_lut;
        s3sh.mask_data     = mask_data;
        s3sh.full_mask_sum = full_mask_sum;
        atomic_init(&s3sh.next_seg, 0u);

        Stage3Worker *s3w = (Stage3Worker *)calloc((size_t)use_seg_nth, sizeof(Stage3Worker));
        for (int t = 0; t < use_seg_nth; t++) {
            s3w[t].sh    = &s3sh;
            s3w[t].p_cnt = (uint64_t *)calloc((size_t)state_num, sizeof(uint64_t));
            s3w[t].t_cnt = (uint64_t *)calloc((size_t)(state_num * state_num), sizeof(uint64_t));
        }
        for (int t = 1; t < use_seg_nth; t++) pthread_create(&ths[t], NULL, stage3_train_worker, &s3w[t]);
        stage3_train_worker(&s3w[0]);
        for (int t = 1; t < use_seg_nth; t++) pthread_join(ths[t], NULL);

        // Reduce deterministic integer counts (+ Laplace 1.0 pseudocounts) & normalize log probabilities
        double *priors = (double *)malloc((size_t)state_num * sizeof(double));
        double *trans  = (double *)malloc((size_t)(state_num * state_num) * sizeof(double));
        double p_sum = 0.0;
        for (int i = 0; i < state_num; i++) {
            uint64_t c = 1ULL; // Laplace prior = 1
            for (int t = 0; t < use_seg_nth; t++) c += s3w[t].p_cnt[i];
            priors[i] = (double)c;
            p_sum += priors[i];
        }
        if (p_sum == 0.0) p_sum = 1.0;
        for (int i = 0; i < state_num; i++) {
            double v = priors[i] / p_sum;
            priors[i] = (v <= 0.0) ? log(DBL_MIN) : log(v);
        }

        for (int i = 0; i < state_num; i++) {
            double r_sum = 0.0;
            for (int j = 0; j < state_num; j++) {
                uint64_t c = 1ULL; // Laplace transition prior = 1
                for (int t = 0; t < use_seg_nth; t++) c += s3w[t].t_cnt[i * state_num + j];
                trans[i * state_num + j] = (double)c;
                r_sum += (double)c;
            }
            if (r_sum == 0.0) r_sum = 1.0;
            for (int j = 0; j < state_num; j++) {
                double v = trans[i * state_num + j] / r_sum;
                trans[i * state_num + j] = (v <= 0.0) ? log(DBL_MIN) : log(v);
            }
        }
        for (int t = 0; t < use_seg_nth; t++) { free(s3w[t].p_cnt); free(s3w[t].t_cnt); }
        free(s3w);
        free(mask_data);
        dt_train = red_now_sec() - ttr0;

        // ---- Stage 4: Parallel 3-Strand Viterbi Decode + Cap + In-Place Soft-Masking ----
        double tsc0 = red_now_sec();
        Stage4SegShared s4sh;
        memset(&s4sh, 0, sizeof(s4sh));
        s4sh.recs       = recs;
        s4sh.all_segs   = all_segs;
        s4sh.n_segs     = n_segs;
        s4sh.k          = k;
        s4sh.is_one     = is_one;
        s4sh.log_base   = log_base;
        s4sh.state_num  = state_num;
        s4sh.pos_states = pos_states;
        s4sh.kmer_table = kmer_table;
        s4sh.log_lut    = log_lut;
        s4sh.priors     = priors;
        s4sh.trans      = trans;
        s4sh.high_kmers = high_kmers;
        atomic_init(&s4sh.next_seg, 0u);

        Stage4SegWorker s4wa[RED_MAX_THREADS];
        for (int t = 0; t < use_seg_nth; t++) { s4wa[t].sh = &s4sh; s4wa[t].tid = t; }
        for (int t = 1; t < use_seg_nth; t++) pthread_create(&ths[t], NULL, stage4_seg_worker, &s4wa[t]);
        stage4_seg_worker(&s4wa[0]);
        for (int t = 1; t < use_seg_nth; t++) pthread_join(ths[t], NULL);

        for (int t = 0; t < use_seg_nth; t++) newly_masked += s4sh.newly_masked[t];

        free(priors);
        free(trans);
        free(log_lut);
        free(high_kmers);
        free(kmer_table);
        dt_scan = red_now_sec() - tsc0;
    }

    // Apply SketchMasker intervals in-place (covers small/N-fragmented contigs too, union with Red!)
    if (sketch_ivs) {
        double tsa0 = red_now_sec();
        ApplySketchShared ash;
        memset(&ash, 0, sizeof(ash));
        ash.recs       = recs;
        ash.sketch_ivs = sketch_ivs;
        ash.n_recs     = n_recs;
        atomic_init(&ash.next_rec, 0u);

        ApplySketchWorker awa[RED_MAX_THREADS];
        for (int t = 0; t < use_prep_nth; t++) { awa[t].sh = &ash; awa[t].tid = t; }
        for (int t = 1; t < use_prep_nth; t++) pthread_create(&ths[t], NULL, apply_sketch_worker, &awa[t]);
        apply_sketch_worker(&awa[0]);
        for (int t = 1; t < use_prep_nth; t++) pthread_join(ths[t], NULL);

        for (int t = 0; t < use_prep_nth; t++) newly_masked += ash.newly_masked[t];
        for (uint32_t r = 0; r < n_recs; r++) free(sketch_ivs[r].data);
        free(sketch_ivs);
        dt_scan += (red_now_sec() - tsa0);
    }

    free(all_segs);

    uint64_t total_masked = (cfg.reset_upper ? 0ULL : pre_masked_bp) + newly_masked;
    double elapsed = red_now_sec() - t0;

    if (stats_out) {
        stats_out->total_bp        = total_bp;
        stats_out->effective_bp    = effective_bp;
        stats_out->pre_masked_bp   = cfg.reset_upper ? 0ULL : pre_masked_bp;
        stats_out->newly_masked_bp = newly_masked;
        stats_out->total_masked_bp = total_masked;
        stats_out->k_used          = k_used;
        stats_out->order_used      = o_used;
        stats_out->gau_used        = gau_used;
        stats_out->gc_pct          = gc_pct;
        stats_out->elapsed_sec     = elapsed;
    }

    if (cfg.verbose >= 0) {
        double pct_tot = (total_bp > 0) ? (100.0 * (double)total_masked / (double)total_bp) : 0.0;
        double pct_new = (total_bp > 0) ? (100.0 * (double)newly_masked / (double)total_bp) : 0.0;
        fprintf(stderr,
                "[M::fast_red] %s: %u seqs (%.2f Mbp, k=%d, gau=%d, GC=%.1f%%) -> masked %.2f Mbp (%.2f%%, +%.2f%% new) in %.3fs (%dt)\n",
                label ? label : "genome", n_recs, (double)total_bp / 1e6, k_used, gau_used, gc_pct,
                (double)total_masked / 1e6, pct_tot, pct_new, elapsed, nth);
        if (cfg.verbose > 0) {
            fprintf(stderr,
                    "[M::fast_red]   breakdown: prep=%.3fs sketch=%.3fs table+cap=%.3fs train=%.3fs decode=%.3fs\n",
                    dt_prep, dt_sketch, dt_tbl, dt_train, dt_scan);
        }
    }

    return 0;
}
