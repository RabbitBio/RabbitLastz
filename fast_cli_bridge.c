#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <limits.h>
#include <dirent.h>
#include <immintrin.h>

#include "fast_cli_bridge.h"
#include "fast_red.h"
#include "fast_neural_rescue.h"
#include "fasta_io.h"

#include "utilities.h"
#include "dna_utilities.h"
#include "sequences.h"
#include "seeds.h"
#include "segment.h"
#include "seed_search.h"
#include "diag_hash.h"
#include "gapped_extend.h"
#include "genpaf.h"
#include "lastz.h"

// ============================================================================
// 0. Thread Count Configuration
// ============================================================================

#define CLI_MAX_THREADS 160

static int       g_cli_threads       = 1;
static int       g_cli_threads_init  = 0;
static void     *g_ext_shm_ptr       = NULL;
static size_t    g_ext_shm_cap       = 0;
static int       g_ext_shm_mode      = 0;
static void     *g_priv_thp_ptr      = NULL;
static size_t    g_priv_thp_cap      = 0;
static int       g_workers_per_sock  = 1;
static int       g_pool_has_cpuset   = 0;
static cpu_set_t g_pool_cpuset;

void fast_lastz_cli_bind_ext_shm(void *arena_ptr, size_t arena_cap, int mode) {
    g_ext_shm_ptr  = arena_ptr;
    g_ext_shm_cap  = arena_cap;
    g_ext_shm_mode = (arena_ptr != NULL && arena_cap > 0) ? mode : 0;
}

void fast_lastz_cli_bind_priv_thp(void *arena_ptr, size_t arena_cap) {
    g_priv_thp_ptr = arena_ptr;
    g_priv_thp_cap = (arena_ptr != NULL) ? arena_cap : 0;
}

void fast_lastz_cli_set_workers_per_socket(int n) {
    g_workers_per_sock = (n >= 1 && n <= 32) ? n : 1;
}
static int g_cli_prof_checked     = 0;
static int g_cli_prof_on          = 0;
static double g_prof_t0           = 0.0;
static double g_prof_open_s       = 0.0;
static double g_prof_build_s      = 0.0;
static double g_prof_seed_s       = 0.0;
static double g_prof_xdrop_s      = 0.0;
static double g_prof_cand_s       = 0.0;
static double g_prof_mtp1_s       = 0.0;
static double g_prof_mtp2_s       = 0.0;
static uint64_t g_prof_raw_hits   = 0;
static uint64_t g_prof_xdrop_cand = 0;
static int      g_prof_flags_info = 0;
static double g_prof_gap_arr[4]   = { 0.0, 0.0, 0.0, 0.0 };
static _Atomic uint32_t g_prof_gap_cnt = 0;
static _Atomic uint64_t g_prof_anc     = 0;

// ============================================================================
// 0b. Read-Only P0/G0 Decision Metrics Observer (RABBITLASTZ_STATS=1)
//     Zero instructions in hot path when disabled; 100% read-only shadow state when enabled.
// ============================================================================

typedef struct {
    uint32_t  epoch;
    uint32_t *shadow_diag_end;
    uint32_t *max_reach;
    uint8_t  *reach_owner_cnt;
    uint32_t *w64_reach;
    uint8_t  *w64_owner_cnt;
    uint32_t *w128_reach;
    uint8_t  *w128_owner_cnt;

    uint64_t  total_hits;
    uint64_t  skipped_by_diag;
    uint64_t  evaluated_hits;

    uint64_t  n1_bidir;
    uint64_t  n1_backward;
    uint64_t  n1_w64_bidir;
    uint64_t  n1_w128_bidir;

    uint64_t  right_ge_hsp;
    uint64_t  vnni64_rejected;
    uint64_t  short_maxleft_rejected;
    uint64_t  exact_left_entered;
    uint64_t  exact_left_past32;
    uint64_t  exact_left_past64;
    uint64_t  unclipped_ub_cands;

    uint64_t  emitted_hsps;
    uint64_t  emitted_hsps_clamped_by_diag;
    uint64_t  unclipped_would_be_hsps;

    uint64_t  p15_stage_0_rejected;
    uint64_t  p15_stage_a_rejected;
    uint64_t  p15_stage_b_rejected;
    uint64_t  p15_past64;
    uint64_t  p15_vlp0_fallback;

    uint64_t  need_left_hist[5]; // [0]: <=0, [1]: 1..500, [2]: 501..1000, [3]: 1001..1500, [4]: >1500
} CliG0StatsTls;

static int           g_cli_stats_checked = 0;
static int           g_cli_stats_on      = 0;
static CliG0StatsTls g_cli_stats_tls[CLI_MAX_THREADS] __attribute__((unused));

static inline int cli_stats_enabled(void) {
    if (__builtin_expect(!g_cli_stats_checked, 0)) {
        const char *e = getenv("RABBITLASTZ_STATS");
        g_cli_stats_on = (e != NULL && e[0] == '1');
        g_cli_stats_checked = 1;
    }
    return g_cli_stats_on;
}

static inline double cli_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int cli_prof_enabled(void) {
    if (__builtin_expect(!g_cli_prof_checked, 0)) {
        const char *e = getenv("RABBITLASTZ_PROFILE"); if (!e) e = getenv("FAST_LASTZ_PROFILE");
        g_cli_prof_on = (e != NULL && e[0] == '1');
        if (g_cli_prof_on) g_prof_t0 = cli_now_sec();
        g_cli_prof_checked = 1;
    }
    return g_cli_prof_on;
}

static inline void cli_prof_record_gap(double dt) {
    uint32_t c = atomic_fetch_add_explicit(&g_prof_gap_cnt, 1u, memory_order_relaxed);
    if (c < 4u) g_prof_gap_arr[c] = dt;
    else        g_prof_gap_arr[3] += dt;
}

__attribute__((destructor))
static void cli_prof_report_dtor(void) {
    if (!g_cli_prof_on) return;
    g_cli_prof_on = 0;
    double tot = cli_now_sec() - g_prof_t0;
    uint32_t gc = atomic_load_explicit(&g_prof_gap_cnt, memory_order_relaxed);
    double g0 = (gc > 0u) ? g_prof_gap_arr[0] : 0.0;
    double g1 = (gc > 1u) ? g_prof_gap_arr[1] : 0.0;
    double g_rest = ((gc > 2u) ? g_prof_gap_arr[2] : 0.0) + ((gc > 3u) ? g_prof_gap_arr[3] : 0.0);
    double g_sum  = g0 + g1 + g_rest;
    fprintf(stderr,
        "[M::rabbitlastz_profile] wall=%.3fs | gz_open=%.3fs build_idx=%.3fs seed_tot=%.3fs(probe=%.3fs,xdrop=%.3fs,cand=%.3fs | mt_p1=%.3fs,mt_p2=%.3fs) gapped_sum=%.3fs(+=%.3fs,-=%.3fs) | hits=%llu cands=%llu anchors=%llu flags=0x%x\n",
        tot, g_prof_open_s, g_prof_build_s, g_prof_seed_s,
        g_prof_seed_s - g_prof_xdrop_s - g_prof_cand_s, g_prof_xdrop_s, g_prof_cand_s,
        g_prof_mtp1_s, g_prof_mtp2_s,
        g_sum, g0, g1,
        (unsigned long long)g_prof_raw_hits,
        (unsigned long long)g_prof_xdrop_cand,
        (unsigned long long)atomic_load_explicit(&g_prof_anc, memory_order_relaxed),
        g_prof_flags_info);
}

static int g_cli_red_mask = 0; // 0: off; 1: Red + Cactus cap/sketch; 2: vanilla Red

void fast_lastz_cli_set_red_mask(int mode) {
    g_cli_red_mask = mode;
}

int fast_lastz_cli_get_red_mask(void) {
    return g_cli_red_mask;
}

void fast_lastz_cli_apply_red_mask(seq *s, const char *role) {
    if (g_cli_red_mask <= 0 || s == NULL || s->v == NULL || s->len == 0) return;

    FastRedConfig cfg;
    fast_red_default_config(&cfg, fast_lastz_cli_get_threads());
    if (g_cli_red_mask == 2) {
        cfg.cap_pct    = -1.0;
        cfg.use_sketch = 0;
    }
    cfg.verbose = g_cli_prof_on ? 1 : 0;

    seqpartition *sp = &s->partition;
    if (sp->p != NULL && sp->len > 0) {
        FastRedRec *recs = (FastRedRec *)malloc((size_t)sp->len * sizeof(FastRedRec));
        if (!recs) { perror("malloc FastRedRec"); exit(1); }
        uint32_t nr = 0;
        for (u32 ix = 0; ix < sp->len; ix++) {
            unspos b = sp->p[ix].sepBefore + 1;
            unspos e = sp->p[ix].sepAfter;
            uint32_t l = (e > b) ? (uint32_t)(e - b) : 0u;
            recs[nr].seq = (char *)(s->v + b);
            recs[nr].len = l;
            nr++;
        }
        fast_red_mask_records(recs, nr, &cfg, NULL, role);
        free(recs);
    } else {
        static int s_warned_stream = 0;
        if (role && strcmp(role, "query") == 0 && s->len < 100000u && !s_warned_stream) {
            fprintf(stderr,
                    "[W::fast_red] query loaded as single contig (%u bp) without [multiple]; "
                    "pass 'query.fa[multiple]' for whole-genome Red k-mer statistics.\n",
                    (unsigned)s->len);
            s_warned_stream = 1;
        }
        FastRedRec rec;
        rec.seq = (char *)s->v;
        rec.len = (uint32_t)s->len;
        fast_red_mask_records(&rec, 1u, &cfg, NULL, role);
    }
}

static FastNeuralConfig g_cli_neural_cfg = { 0, 0.90, 40u, 16384u };
static _Thread_local FastNeuralCtx *tls_cli_nr_ctx = NULL;

void fast_lastz_cli_set_neural_rescue(int enabled, double min_prob) {
    g_cli_neural_cfg.enabled = (enabled != 0) ? 1 : 0;
    if (min_prob > 0.0 && min_prob <= 1.0) g_cli_neural_cfg.min_prob = min_prob;
}

int fast_lastz_cli_get_neural_rescue(void) {
    return g_cli_neural_cfg.enabled;
}

alignel *fast_lastz_cli_neural_rescue_list(seq *target, seq *query, alignel *alignList, int use_mt) {
    if (__builtin_expect(!g_cli_neural_cfg.enabled, 1) || alignList == NULL || target == NULL || query == NULL)
        return alignList;
    if (target->v == NULL || query->v == NULL || target->len < g_cli_neural_cfg.min_gap_bp || query->len < g_cli_neural_cfg.min_gap_bp)
        return alignList;

    int nth = use_mt ? fast_lastz_cli_get_threads() : 1;
    FastNeuralCtx *lctx = NULL;
    if (nth < 2) {
        if (!tls_cli_nr_ctx) tls_cli_nr_ctx = fast_neural_ctx_create();
        lctx = tls_cli_nr_ctx;
    }
    uint64_t nr_cnt = 0ULL;
    return fast_neural_rescue_weave_align_list(
        lctx, &g_cli_neural_cfg, alignList,
        target->v, (uint32_t)target->len,
        query->v,  (uint32_t)query->len,
        0, 0, 0,
        nth, (nth >= 2) ? fast_lastz_cli_parallel_run : NULL,
        &nr_cnt
    );
}

void fast_lastz_cli_set_threads(int n) {
    genpaf_get_threads_fn  = fast_lastz_cli_get_threads;
    genpaf_parallel_run_fn = fast_lastz_cli_parallel_run;
    if (n < 1) n = 1;
    if (n > CLI_MAX_THREADS) n = CLI_MAX_THREADS;
    g_cli_threads = n;
    g_cli_threads_init = 1;
}

int fast_lastz_cli_get_threads(void) {
    if (__builtin_expect(!g_cli_threads_init, 0)) {
        const char *e = getenv("RABBITLASTZ_THREADS");
        if (!e) e = getenv("CACTUS_LASTZ_THREADS");
        if (e && e[0]) {
            int v = atoi(e);
            if (v >= 1) {
                if (v > CLI_MAX_THREADS) v = CLI_MAX_THREADS;
                g_cli_threads = v;
            }
        }
        g_cli_threads_init = 1;
    }
    return g_cli_threads;
}

static inline uint32_t cli_lzcnt32_safe(uint32_t x) {
    return x ? (uint32_t)__builtin_clz(x) : 32u;
}

static inline uint32_t cli_lzcnt64_safe(uint64_t x) {
#if defined(__LZCNT__)
    return (uint32_t)_lzcnt_u64(x);
#else
    return x ? (uint32_t)__builtin_clzll(x) : 64u;
#endif
}

static void *cli_try_alloc_2m_thp(size_t bytes) {
    const size_t kHuge = 2ULL << 20;
    size_t hsz = (bytes + kHuge - 1ULL) & ~(kHuge - 1ULL);
    if (hsz == 0) hsz = kHuge;
    void *p = NULL;
    if (posix_memalign(&p, kHuge, hsz) != 0 || p == NULL) return NULL;
#ifdef MADV_HUGEPAGE
    (void)madvise(p, hsz, MADV_HUGEPAGE);
#endif
    return p;
}

static int cli_shmem_thp_disabled(void) {
    static int checked = 0;
    static int disabled = 0;
    if (__builtin_expect(!checked, 0)) {
        const char *env = getenv("RABBITLASTZ_PRIV_THP");
        if (env && env[0] == '0') {
            disabled = 0;
        } else if (env && env[0] == '1') {
            disabled = 1;
        } else {
            FILE *fp = fopen("/sys/kernel/mm/transparent_hugepage/shmem_enabled", "r");
            if (fp) {
                char line[256];
                if (fgets(line, sizeof(line), fp)) {
                    if (strstr(line, "[never]") != NULL || strstr(line, "[deny]") != NULL) {
                        disabled = 1;
                    }
                }
                fclose(fp);
            }
        }
        checked = 1;
    }
    return disabled;
}

static void *cli_alloc64(size_t bytes) {
    size_t sz = bytes < 64 ? 64 : bytes;
    void *p = NULL;
    // Align >= 2 MiB allocations to exact 2 MiB PMD boundaries so Linux THP faults in 100% 2 MiB hugepages
    if (sz >= (2ULL << 20)) {
        p = cli_try_alloc_2m_thp(sz);
        if (p != NULL) return p;
    }
    if (posix_memalign(&p, 64, sz) != 0) {
        perror("posix_memalign FastCliEngine");
        exit(1);
    }
#ifdef MADV_HUGEPAGE
    if (sz >= (2ULL << 20)) madvise(p, sz, MADV_HUGEPAGE);
#endif
    return p;
}

// ============================================================================
// 1. Zero-Copy .gz / .bgz Sequence Stream Opener (libdeflate + memfd_create)
// ============================================================================

static FILE *buf_to_seekable_file(const uint8_t *data, size_t len) {
    int mfd = -1;
#ifdef MFD_CLOEXEC
    mfd = memfd_create("rabbitlastz_gz", MFD_CLOEXEC);
#endif
    if (mfd >= 0) {
        if (len > 0) {
            if (ftruncate(mfd, (off_t)len) == 0) {
                void *mp = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
                if (mp != MAP_FAILED) {
                    memcpy(mp, data, len);
                    munmap(mp, len);
                    if (lseek(mfd, 0, SEEK_SET) < 0) { perror("lseek memfd"); exit(1); }
                    FILE *fp = fdopen(mfd, "rb");
                    if (!fp) { perror("fdopen memfd"); exit(1); }
                    return fp;
                }
            }
            size_t off = 0;
            while (off < len) {
                size_t chunk = (len - off > (1ULL << 30)) ? (1ULL << 30) : (len - off);
                ssize_t nw = write(mfd, data + off, chunk);
                if (nw < 0) {
                    if (errno == EINTR) continue;
                    perror("write memfd");
                    exit(1);
                }
                off += (size_t)nw;
            }
        }
        if (lseek(mfd, 0, SEEK_SET) < 0) { perror("lseek memfd"); exit(1); }
        FILE *fp = fdopen(mfd, "rb");
        if (!fp) { perror("fdopen memfd"); exit(1); }
        return fp;
    }

    FILE *tf = tmpfile();
    if (!tf) { perror("tmpfile"); exit(1); }
    if (len > 0 && fwrite(data, 1, len, tf) != len) { perror("fwrite tmpfile"); exit(1); }
    rewind(tf);
    return tf;
}

// Decompress gzip/bgzip buffer [in_buf .. in_buf + in_len) directly into memfd page cache (zero extra copy!)
static FILE *decompress_gz_direct_to_memfd(const uint8_t *in_buf, size_t in_len, const char *err_name) {
#ifdef MFD_CLOEXEC
    int mfd = memfd_create("rabbitlastz_gz", MFD_CLOEXEC);
    if (mfd >= 0) {
        // Fast path 1: Parallel BGZF directly into exact-sized memfd
        uint32_t first_isz = 0;
        if (in_len >= (2ULL << 20) && probe_bgzf_block_len(in_buf, in_len, &first_isz) != 0) {
            size_t cap = (in_len / 16384ULL) + 64ULL;
            BgzfBlockMeta *blocks = (BgzfBlockMeta *)malloc(cap * sizeof(BgzfBlockMeta));
            if (blocks) {
                size_t n_blocks = 0, in_off = 0, out_off = 0;
                int ok_bgzf = 1;
                while (in_off < in_len) {
                    if (in_buf[in_off] == 0) {
                        size_t z = in_off;
                        while (z < in_len && in_buf[z] == 0) z++;
                        if (z == in_len) break;
                    }
                    uint32_t isz = 0;
                    uint32_t clen = probe_bgzf_block_len(in_buf + in_off, in_len - in_off, &isz);
                    if (clen == 0) { ok_bgzf = 0; break; }
                    if (n_blocks >= cap) {
                        cap *= 2;
                        BgzfBlockMeta *nb = (BgzfBlockMeta *)realloc(blocks, cap * sizeof(BgzfBlockMeta));
                        if (!nb) { ok_bgzf = 0; break; }
                        blocks = nb;
                    }
                    blocks[n_blocks].in_off  = in_off;
                    blocks[n_blocks].in_len  = clen;
                    blocks[n_blocks].out_len = isz;
                    blocks[n_blocks].out_off = out_off;
                    n_blocks++;
                    in_off  += clen;
                    out_off += isz;
                }
                if (ok_bgzf && n_blocks >= 8) {
                    if (out_off == 0) {
                        free(blocks);
                        FILE *fp = fdopen(mfd, "rb");
                        if (!fp) { perror("fdopen memfd"); exit(1); }
                        return fp;
                    }
                    if (ftruncate(mfd, (off_t)out_off) == 0) {
                        uint8_t *out = (uint8_t *)mmap(NULL, out_off, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
                        if (out != MAP_FAILED) {
                            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
                            int nth = (ncpu > 1) ? (int)(ncpu > 12 ? 12 : ncpu) : 1;
                            if ((size_t)nth > n_blocks / 8) nth = (int)(n_blocks / 8);
                            if (nth < 1) nth = 1;
                            BgzfWorkerArg wargs[16];
                            pthread_t ths[16];
                            for (int t = 0; t < nth; t++) {
                                wargs[t].in_buf  = in_buf;
                                wargs[t].out_buf = out;
                                wargs[t].blocks  = blocks;
                                wargs[t].b_beg   = ((size_t)t * n_blocks) / (size_t)nth;
                                wargs[t].b_end   = ((size_t)(t + 1) * n_blocks) / (size_t)nth;
                                wargs[t].failed  = 0;
                                if (t > 0) pthread_create(&ths[t], NULL, bgzf_decompress_worker, &wargs[t]);
                            }
                            bgzf_decompress_worker(&wargs[0]);
                            int any_fail = wargs[0].failed;
                            for (int t = 1; t < nth; t++) {
                                pthread_join(ths[t], NULL);
                                any_fail |= wargs[t].failed;
                            }
                            munmap(out, out_off);
                            free(blocks);
                            if (!any_fail) {
                                if (lseek(mfd, 0, SEEK_SET) < 0) { perror("lseek memfd"); exit(1); }
                                FILE *fp = fdopen(mfd, "rb");
                                if (!fp) { perror("fdopen memfd"); exit(1); }
                                return fp;
                            }
                            blocks = NULL;
                        }
                    }
                }
                free(blocks);
            }
        }

        // Fast path 2: Direct single/multi-member gzip decompression into MAP_SHARED memfd
        uint32_t isize32 = 0;
        memcpy(&isize32, in_buf + in_len - 4, 4);
        size_t out_cap = (size_t)isize32 + (4ULL << 20);
        if (out_cap < in_len * 3ULL) out_cap = in_len * 4ULL + (4ULL << 20);
        out_cap = (out_cap + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
        if (out_cap < (2ULL << 20)) out_cap = 2ULL << 20;

        if (ftruncate(mfd, (off_t)out_cap) == 0) {
            uint8_t *out = (uint8_t *)mmap(NULL, out_cap, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
            if (out != MAP_FAILED) {
                struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
                if (!d) { fprintf(stderr, "[E::rabbitlastz] libdeflate_alloc_decompressor failed\n"); exit(1); }
                size_t in_off = 0, out_off = 0;
                while (in_off < in_len) {
                    if (in_buf[in_off] == 0) {
                        size_t z = in_off;
                        while (z < in_len && in_buf[z] == 0) z++;
                        if (z == in_len) break;
                    }
                    for (;;) {
                        if (out_cap - out_off < (1ULL << 20)) {
                            size_t ncap = out_cap * 2ULL;
                            if (ftruncate(mfd, (off_t)ncap) != 0) { perror("ftruncate memfd"); exit(1); }
                            void *np = mremap(out, out_cap, ncap, MREMAP_MAYMOVE);
                            if (np == MAP_FAILED) { perror("mremap memfd"); exit(1); }
                            out = (uint8_t *)np;
                            out_cap = ncap;
                        }
                        size_t in_read = 0, out_written = 0;
                        enum libdeflate_result r = libdeflate_gzip_decompress_ex(
                            d, in_buf + in_off, in_len - in_off,
                            out + out_off, out_cap - out_off,
                            &in_read, &out_written);
                        if (r == LIBDEFLATE_SUCCESS) {
                            in_off  += (in_read > 0 ? in_read : 1);
                            out_off += out_written;
                            break;
                        } else if (r == LIBDEFLATE_INSUFFICIENT_SPACE) {
                            size_t ncap = out_cap * 2ULL;
                            if (ftruncate(mfd, (off_t)ncap) != 0) { perror("ftruncate memfd"); exit(1); }
                            void *np = mremap(out, out_cap, ncap, MREMAP_MAYMOVE);
                            if (np == MAP_FAILED) { perror("mremap memfd"); exit(1); }
                            out = (uint8_t *)np;
                            out_cap = ncap;
                        } else {
                            fprintf(stderr, "[E::rabbitlastz] corrupt gzip stream %s (err=%d)\n",
                                    err_name ? err_name : "<stdin>", (int)r);
                            exit(1);
                        }
                    }
                }
                libdeflate_free_decompressor(d);
                munmap(out, out_cap);
                if (ftruncate(mfd, (off_t)out_off) != 0) { perror("ftruncate final memfd"); exit(1); }
                if (lseek(mfd, 0, SEEK_SET) < 0) { perror("lseek memfd"); exit(1); }
                FILE *fp = fdopen(mfd, "rb");
                if (!fp) { perror("fdopen memfd"); exit(1); }
                return fp;
            }
        }
        close(mfd);
    }
#endif

    // Fallback when memfd_create is unavailable
    uint32_t isize32 = 0;
    memcpy(&isize32, in_buf + in_len - 4, 4);
    size_t out_cap = ((size_t)isize32 + (8ULL << 20));
    if (out_cap < in_len * 3ULL) out_cap = in_len * 4ULL + (8ULL << 20);
    out_cap = (out_cap + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
    uint8_t *out = anon_mmap_huge(out_cap);
    struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
    if (!d) { fprintf(stderr, "[E::rabbitlastz] libdeflate_alloc_decompressor failed\n"); exit(1); }
    size_t in_off = 0, out_off = 0;
    while (in_off < in_len) {
        if (in_buf[in_off] == 0) {
            size_t z = in_off;
            while (z < in_len && in_buf[z] == 0) z++;
            if (z == in_len) break;
        }
        for (;;) {
            if (out_cap - out_off < (1ULL << 20))
                out = anon_mremap_huge(out, out_cap, out_cap * 2ULL, &out_cap);
            size_t in_read = 0, out_written = 0;
            enum libdeflate_result r = libdeflate_gzip_decompress_ex(
                d, in_buf + in_off, in_len - in_off,
                out + out_off, out_cap - out_off, &in_read, &out_written);
            if (r == LIBDEFLATE_SUCCESS) {
                in_off += (in_read > 0 ? in_read : 1);
                out_off += out_written;
                break;
            } else if (r == LIBDEFLATE_INSUFFICIENT_SPACE) {
                out = anon_mremap_huge(out, out_cap, out_cap * 2ULL, &out_cap);
            } else {
                fprintf(stderr, "[E::rabbitlastz] corrupt gzip stream %s (err=%d)\n",
                        err_name ? err_name : "<stdin>", (int)r);
                exit(1);
            }
        }
    }
    libdeflate_free_decompressor(d);
    FILE *fp = buf_to_seekable_file(out, out_off);
    munmap(out, out_cap);
    return fp;
}

static const char *g_mem_fasta_ptr[2] = { NULL, NULL };
static size_t      g_mem_fasta_len[2] = { 0, 0 };

void fast_lastz_register_mem_fasta(int slot, const char *data, size_t len) {
    if (slot == 0 || slot == 1) {
        g_mem_fasta_ptr[slot] = data;
        g_mem_fasta_len[slot] = len;
    }
}

FILE *fast_lastz_open_seq_stream(const char *filename) {
    if (filename != NULL) {
        int mem_slot = -1;
        if (strcmp(filename, "/@rc_mem_tgt@.fa") == 0) mem_slot = 0;
        else if (strcmp(filename, "/@rc_mem_qry@.fa") == 0) mem_slot = 1;
        if (mem_slot >= 0) {
            const char *ptr = g_mem_fasta_ptr[mem_slot];
            size_t      len = g_mem_fasta_len[mem_slot];
            if (ptr == NULL || len == 0) {
                return fopen_or_die("/dev/null", "rb");
            }
            FILE *mfp = fmemopen((void *)ptr, len, "rb");
            if (!mfp) { perror("fmemopen fast_lastz_open_seq_stream"); exit(1); }
            return mfp;
        }
    }
    double _tp0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    if (filename == NULL) {
        int c0 = fgetc(stdin);
        if (c0 == EOF) return stdin;
        if (c0 != 0x1f) {
            ungetc(c0, stdin);
            return stdin;
        }
        int c1 = fgetc(stdin);
        size_t in_cap = 8ULL << 20;
        uint8_t *in_buf = anon_mmap_huge(in_cap);
        size_t in_len = 0;
        in_buf[in_len++] = (uint8_t)c0;
        if (c1 != EOF) in_buf[in_len++] = (uint8_t)c1;

        for (;;) {
            if (in_len + (1ULL << 20) > in_cap) {
                in_buf = anon_mremap_huge(in_buf, in_cap, in_cap * 2ULL, &in_cap);
            }
            size_t nr = fread(in_buf + in_len, 1, in_cap - in_len, stdin);
            in_len += nr;
            if (nr == 0) break;
        }

        if (in_len >= 18 && in_buf[0] == 0x1f && in_buf[1] == 0x8b) {
            FILE *fp = decompress_gz_direct_to_memfd(in_buf, in_len, "<stdin>");
            munmap(in_buf, in_cap);
            return fp;
        }

        FILE *fp = buf_to_seekable_file(in_buf, in_len);
        munmap(in_buf, in_cap);
        return fp;
    }

    int fd = open(filename, O_RDONLY);
    if (fd < 0) {
        return fopen_or_die(filename, "rb");
    }
    uint8_t magic[2] = { 0, 0 };
    ssize_t nr = read(fd, magic, 2);
    if (nr == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 18) {
            size_t in_len = (size_t)st.st_size;
            void *mp = mmap(NULL, in_len, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (mp == MAP_FAILED) { perror("mmap gz file"); exit(1); }
#ifdef MADV_SEQUENTIAL
            madvise(mp, in_len, MADV_SEQUENTIAL);
#endif
            FILE *fp = decompress_gz_direct_to_memfd((const uint8_t *)mp, in_len, filename);
            munmap(mp, in_len);
            if (g_cli_prof_on) g_prof_open_s += cli_now_sec() - _tp0;
            return fp;
        }
        close(fd);
        RawFileBuf rb = fast_read_raw_file(filename);
        FILE *fp = buf_to_seekable_file(rb.data, rb.len);
        raw_file_free(&rb);
        if (g_cli_prof_on) g_prof_open_s += cli_now_sec() - _tp0;
        return fp;
    }
    close(fd);
    FILE *fp = fopen_or_die(filename, "rb");
    if (g_cli_prof_on) g_prof_open_s += cli_now_sec() - _tp0;
    return fp;
}

// ============================================================================
// 2. Deterministic Parallel [multiple] Target Partition Gapped Extend
// ============================================================================

static _Thread_local tback *tls_ge_tb       = NULL;
static _Thread_local u32    tls_ge_tb_bytes = 0;

static void cli_pool_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth);

static inline tback *ensure_tls_ge_tb(u32 tb_bytes) {
    if (tb_bytes == 0u) tb_bytes = 80u * 1024u * 1024u;
    if (!tls_ge_tb || tls_ge_tb_bytes != tb_bytes) {
        if (tls_ge_tb) free_traceback(tls_ge_tb);
        tls_ge_tb       = new_traceback(tb_bytes);
        tls_ge_tb_bytes = tb_bytes;
    }
    return tls_ge_tb;
}

typedef struct {
    u32 start_ix;
    u32 count;
} GePartSlice;

typedef struct {
    seq             *seq1;
    u8              *rev1;
    seq             *seq2;
    u8              *rev2;
    int              inhibitTrivial;
    scoreset        *scoring;
    const segtable  *anchors;
    u32              tb_bytes;
    int              allBounds;
    score            yDrop;
    int              trimToPeak;
    sthresh          scoreThresh;
    const GePartSlice *slices;
    u32              n_slices;
    alignel        **part_out;
    _Atomic u32      next_slice;
} GeMtPool;

static void ge_mt_pool_worker(int tid, int nth, void *arg) {
    (void)tid; (void)nth;
    GeMtPool *pool = (GeMtPool *)arg;
    tback *my_tb = ensure_tls_ge_tb(pool->tb_bytes);

    segtable *sub_st = new_segment_table(256, 0);
    for (;;) {
        u32 idx = atomic_fetch_add_explicit(&pool->next_slice, 1u, memory_order_relaxed);
        if (idx >= pool->n_slices) break;

        u32 cnt = pool->slices[idx].count;
        if (cnt > sub_st->size) {
            free_segment_table(sub_st);
            sub_st = new_segment_table(cnt + 16u, 0);
        }
        memcpy(sub_st->seg, pool->anchors->seg + pool->slices[idx].start_ix, (size_t)cnt * sizeof(segment));
        sub_st->len        = cnt;
        sub_st->haveScores = pool->anchors->haveScores;

        pool->part_out[idx] = gapped_extend(
            pool->seq1, pool->rev1,
            pool->seq2, pool->rev2,
            pool->inhibitTrivial,
            pool->scoring,
            sub_st,
            my_tb,
            pool->allBounds,
            pool->yDrop,
            pool->trimToPeak,
            pool->scoreThresh,
            0, false, false);
    }
    free_segment_table(sub_st);
}

tback *fast_lastz_cli_get_tls_tb(u32 tb_bytes) {
    return ensure_tls_ge_tb(tb_bytes);
}

static int has_any_identical_partition(seq *seq1, seq *seq2) {
    seqpartition *sp1 = &seq1->partition;
    seqpartition *sp2 = &seq2->partition;
    if (sp1->p == NULL) return 1;
    if (sp2->p != NULL) {
        if (sp1->len != sp2->len) return 0;
        for (u32 ix = 0; ix < sp1->len; ix++) {
            unspos l1 = sp1->p[ix].sepAfter - (sp1->p[ix].sepBefore + 1);
            unspos l2 = sp2->p[ix].sepAfter - (sp2->p[ix].sepBefore + 1);
            if (l1 != l2) return 0;
        }
        return 1; // Conservative fallback if lengths match identically
    }
    unspos qlen = seq2->len;
    for (u32 ix = 0; ix < sp1->len; ix++) {
        unspos b1 = sp1->p[ix].sepBefore + 1;
        unspos l1 = sp1->p[ix].sepAfter - b1;
        if (l1 == qlen) {
            if (qlen == 0 || (seq1->v[b1] == seq2->v[0] && seq1->v[b1 + (qlen >> 1)] == seq2->v[qlen >> 1]))
                return 1;
        }
    }
    return 0;
}

void fast_lastz_cli_reduce_to_points_mt(seq *seq1, seq *seq2, scoreset *scoring, segtable *anchors) {
    int nth = fast_lastz_cli_get_threads();
    if (nth <= 1 || anchors == NULL || anchors->len < 4096u) {
        reduce_to_points(seq1, seq2, scoring, anchors);
        return;
    }
    reduce_to_points_mt(seq1, seq2, scoring, anchors, cli_pool_parallel_run, nth);
}

alignel *fast_lastz_cli_gapped_extend_mt(
    seq *seq1, u8 *rev1, seq *seq2, u8 *rev2,
    int inhibitTrivial, scoreset *scoring, segtable *anchors,
    tback *tb_main, u32 tb_bytes, int allBounds, score yDrop, int trimToPeak,
    sthresh scoreThresh, u64 maxPairedBases, int overlyPairedWarn, int overlyPairedKeep
) {
    double _tg0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    if (g_cli_prof_on && anchors != NULL) atomic_fetch_add_explicit(&g_prof_anc, (uint64_t)anchors->len, memory_order_relaxed);
    if (anchors == NULL || anchors->len == 0) {
        tback *use_tb0 = tb_main ? tb_main : ensure_tls_ge_tb(tb_bytes);
        alignel *r0 = gapped_extend(seq1, rev1, seq2, rev2, inhibitTrivial, scoring, anchors,
                                    use_tb0, allBounds, yDrop, trimToPeak, scoreThresh,
                                    maxPairedBases, overlyPairedWarn, overlyPairedKeep);
        if (g_cli_prof_on) cli_prof_record_gap(cli_now_sec() - _tg0);
        return r0;
    }

    int nth = fast_lastz_cli_get_threads();
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;

    seqpartition *sp1 = &seq1->partition;
    if (nth <= 1 || anchors->len < 32u ||
        maxPairedBases > 0 || seq2->choresFile != NULL || scoreThresh.t != 'S' ||
        gapped_extend_verbosity != 0 || gapped_extend_dbgAnchorsProgress != 0 ||
        gapped_extend_dbgShowIdentity != 0 || gapped_extend_dbgAllowBatches)
    {
        tback *use_tb = tb_main ? tb_main : ensure_tls_ge_tb(tb_bytes);
        alignel *r1 = gapped_extend(seq1, rev1, seq2, rev2, inhibitTrivial, scoring, anchors,
                                    use_tb, allBounds, yDrop, trimToPeak, scoreThresh,
                                    maxPairedBases, overlyPairedWarn, overlyPairedKeep);
        if (g_cli_prof_on) cli_prof_record_gap(cli_now_sec() - _tg0);
        return r1;
    }

    // Fast zero-sync partition parallelism when target has many evenly-balanced contigs
    if (sp1->p != NULL && sp1->len >= (u32)nth && !has_any_identical_partition(seq1, seq2)) {
        GePartSlice *slices = (GePartSlice *)malloc((size_t)sp1->len * sizeof(GePartSlice));
        if (!slices) { perror("malloc GePartSlice"); exit(1); }
        u32 n_slices = 0;
        u32 max_slice_cnt = 0;
        u32 p_ix = 0;
        u32 a_ix = 0;
        sort_segments(anchors, qSegmentsByPos1);
        const u32 n_anc = anchors->len;
        const segment *segs = anchors->seg;

        while (a_ix < n_anc && p_ix < sp1->len) {
            unspos sepAfter = sp1->p[p_ix].sepAfter;
            if (segs[a_ix].pos1 >= sepAfter) {
                p_ix++;
                continue;
            }
            u32 beg = a_ix;
            while (a_ix < n_anc && segs[a_ix].pos1 < sepAfter) a_ix++;
            u32 cnt = a_ix - beg;
            slices[n_slices].start_ix = beg;
            slices[n_slices].count    = cnt;
            if (cnt > max_slice_cnt) max_slice_cnt = cnt;
            n_slices++;
            p_ix++;
        }

        if (n_slices >= (u32)nth && max_slice_cnt * 4u <= n_anc) {
            alignel **part_out = (alignel **)calloc(n_slices, sizeof(alignel *));
            if (!part_out) { perror("calloc part_out"); exit(1); }

            GeMtPool pool;
            pool.seq1           = seq1;
            pool.rev1           = rev1;
            pool.seq2           = seq2;
            pool.rev2           = rev2;
            pool.inhibitTrivial = inhibitTrivial;
            pool.scoring        = scoring;
            pool.anchors        = anchors;
            pool.tb_bytes       = tb_bytes;
            pool.allBounds      = allBounds;
            pool.yDrop          = yDrop;
            pool.trimToPeak     = trimToPeak;
            pool.scoreThresh    = scoreThresh;
            pool.slices         = slices;
            pool.n_slices       = n_slices;
            pool.part_out       = part_out;
            atomic_init(&pool.next_slice, 0u);

            int use_nth = (int)n_slices < nth ? (int)n_slices : nth;
            cli_pool_parallel_run(ge_mt_pool_worker, &pool, use_nth);

            alignel *head = NULL, *tail = NULL;
            for (u32 s = 0; s < n_slices; s++) {
                alignel *cur = part_out[s];
                if (!cur) continue;
                if (!head) {
                    head = tail = cur;
                } else {
                    tail->next = cur;
                }
                while (tail->next != NULL) tail = tail->next;
            }

            free(part_out);
            free(slices);
            if (g_cli_prof_on) cli_prof_record_gap(cli_now_sec() - _tg0);
            return head;
        }
        free(slices);
    }

    // Single-contig (e.g. 90 Mbp macrochromosome) or skewed multi-contig exact wave-parallel gapped_extend
    alignel *rmt = gapped_extend_mt_exact(
        seq1, rev1, seq2, rev2, inhibitTrivial, scoring, anchors,
        tb_main, tb_bytes, allBounds, yDrop, trimToPeak, scoreThresh,
        maxPairedBases, overlyPairedWarn, overlyPairedKeep,
        cli_pool_parallel_run, nth);
    if (g_cli_prof_on) cli_prof_record_gap(cli_now_sec() - _tg0);
    return rmt;
}

// ============================================================================
// 3. Multi-ISA Parameterized Seed + X-Drop Engine (AVX-512 & AVX2+BMI2)
// ============================================================================

#if !((defined(__AVX512BW__) && defined(__BMI2__)) || (defined(__AVX2__) && defined(__BMI2__)))

typedef struct {
    int   tid;
    int   nth;
    void (*fn)(int tid, int nth, void *arg);
    void *arg;
} ScalarParArg;

static void *scalar_par_entry(void *p) {
    ScalarParArg *a = (ScalarParArg *)p;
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
    ScalarParArg args[CLI_MAX_THREADS];
    for (int t = 1; t < nth; t++) {
        args[t].tid = t;
        args[t].nth = nth;
        args[t].fn  = fn;
        args[t].arg = arg;
        pthread_create(&ths[t], NULL, scalar_par_entry, &args[t]);
    }
    fn(0, nth, arg);
    for (int t = 1; t < nth; t++) pthread_join(ths[t], NULL);
}

int  fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats) {
    (void)p; (void)target; (void)query; (void)has_debug_or_stats;
    return 0;
}
void fast_lastz_cli_build_target(seq *target, control *p) { (void)target; (void)p; }
int  fast_lastz_cli_is_active(void) { return 0; }
int  fast_lastz_cli_can_batch_short_queries(const control *p, const seq *query) {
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
void fast_lastz_cli_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth) {
    cli_pool_parallel_run(fn, arg, nth);
}

void fast_lastz_cli_set_active_batch_slot(int32_t slot_idx) { (void)slot_idx; }
uint32_t fast_lastz_cli_get_batch_slot_count(int32_t slot_idx) { (void)slot_idx; return 0u; }
segtable *fast_lastz_cli_fill_batch_slot_anchors(int32_t slot_idx, segtable *dst_anchors, int rcf_id, const u8 **out_rc) {
    (void)slot_idx; (void)rcf_id;
    if (out_rc) *out_rc = NULL;
    return dst_anchors;
}
void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo) {
    (void)target; (void)query; (void)p; (void)hitProcInfo;
}
void fast_lastz_cli_cleanup(void) {
    if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
    gapped_extend_tls_cleanup();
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

#else

#define CLI_DIAG_HASH_SIZE  diagHashSize
#define CLI_DIAG_HASH_MASK  (CLI_DIAG_HASH_SIZE - 1u)
#define CLI_MAX_RY_BUCKETS  32768u
#define CLI_HSP_CAND_BATCH  4096u
#define CLI_Q_TILE          65536u
#define CLI_STREAM_BATCH    16384u
#define CLI_MT_SUPER_TILE   1048576u
#define CLI_BATCH_MAX_SLOTS 65536u
#define CLI_BATCH_MAX_WINS  2048u

typedef struct {
    uint16_t xor_val;
    uint32_t pos1;
} CliRawHit;

typedef struct {
    uint32_t key;   // (pos2 << 4) | trans_rank (0..15)
    uint32_t pos1;
} CliPackedHit;

typedef struct {
    uint32_t pos1;
    uint32_t pos2;
    uint32_t stop_l_pos;
    uint32_t stop_r_pos;
    uint32_t hit_idx;
} CliHspCand;

typedef struct {
    int       active;

    // Seed parameters
    uint32_t  seed_len;
    uint32_t  ry_bits;
    uint32_t  ag_bits;
    uint32_t  ry_buckets;
    uint32_t  ag_space;
    uint32_t  with_trans;
    uint32_t  step;
    uint64_t  mask_ry;
    uint64_t  mask_ag;
    uint64_t  ry_mask4;
    uint64_t  ag_mask4;
    uint8_t   lz_rank[33];
    uint16_t  rank_to_ag_bit[16];
    uint8_t   ctl_ry[64] __attribute__((aligned(64)));
    uint8_t   ctl_ag[64] __attribute__((aligned(64)));

    // X-drop 8-class SIMD scoring tables (classes 0..6 exact, class 7 reserved sentinel)
    int       xdrop16_safe;
    int       xdrop8_safe;
    int       t_cls_ok;
    int       t_has_sent;
    int       q_has_sent;
    int32_t   max_sub;
    uint8_t   u2b_128[128] __attribute__((aligned(64)));
    uint8_t   mcls_q[256]  __attribute__((aligned(64)));
    uint8_t   mcls_t[256]  __attribute__((aligned(64)));
    int16_t   msub64[64]   __attribute__((aligned(64)));
    int8_t    msub8[64]    __attribute__((aligned(64)));

    // Encoded class buffers
    u8       *t_cls;     uint32_t t_cls_cap;
    u8       *q_cls;     uint32_t q_cls_cap;

    // Target seed index (CSR mode for <=24-bit seeds on large targets, RY-bucket mode otherwise)
    int       use_csr;
    uint32_t  n_t_seeds;
    uint32_t  csr_words;
    uint32_t  csr_groups;
    uint64_t *csr_bm;    uint32_t csr_bm_cap;
    uint32_t *csr_rank;  uint32_t csr_rank_cap;
    uint32_t *csr_off;   uint32_t csr_off_cap;

    uint64_t *tmp_pack;  uint32_t seed_cap;
    uint32_t *ry_off;
    uint32_t *ry_cur;
    uint16_t *ag_arr;    uint32_t ag_cap;
    uint32_t *pos_arr;   uint32_t pos_cap;
    uint32_t *ag_next32; uint32_t next_cap;
    uint32_t  max_ry_tn;

    // Tiled query scratch buffers (always <= 65536 seeds = < 1 MiB!)
    uint32_t *q_ry_off;
    uint32_t *q_ry_cur;
    uint64_t *q_tmp_pack;
    uint32_t *q_pk32;
    uint32_t  q_seed_cap;

    // Large-bucket lookup array
    uint32_t *ag_head32;

    CliRawHit    *hit_buf;     uint32_t hit_cap;
    CliPackedHit *hits_a;
    CliPackedHit *hits_b;      uint32_t hits_cap;
    CliPackedHit *stream_hits; uint32_t stream_cap;
    CliHspCand    cand_buf[CLI_HSP_CAND_BATCH];

    uint64_t *diag_tab;
    uint32_t  cur_epoch;
    void     *mt_pool;
    void     *shm_map_ptr;
    size_t    shm_map_len;
    int       ext_shm_mapped;
    int       shm_hit;
    int32_t   batch_active_slot;
    u8       *b_rc_arena;
    uint32_t  b_rc_cap;
    u8       *b_qcls_arena;
    uint32_t  b_qcls_cap;
    void     *p2_target;
    void     *p2_mt;
} FastCliEngine;

static FastCliEngine g_cli = { 0 };
static void p2_free_target_tiles(FastCliEngine *ctx);
static void p2_free_mt_state(FastCliEngine *ctx);

static inline uint32_t cli_next_pow2(uint32_t x) {
    if (x <= 1u) return 1u;
    return 1u << (32 - __builtin_clz(x - 1u));
}

static void cli_ensure_u8(u8 **p, uint32_t *cap, uint32_t need) {
    if (need > *cap) {
        uint32_t nc = *cap ? *cap * 2u : 65536u;
        while (nc < need) nc *= 2u;
        if (*cap > 0u) free(*p);
        *p = (u8 *)cli_alloc64(nc);
        *cap = nc;
    }
}

static void cli_ensure_hits_buf(CliPackedHit **pa, CliPackedHit **pb, uint32_t *pcap, uint32_t need) {
    if (need > *pcap) {
        uint32_t nc = *pcap ? *pcap * 2u : 131072u;
        while (nc < need) nc *= 2u;
        CliPackedHit *na = (CliPackedHit *)cli_alloc64((size_t)nc * sizeof(CliPackedHit));
        CliPackedHit *nb = (CliPackedHit *)cli_alloc64((size_t)nc * sizeof(CliPackedHit));
        if (*pa && *pcap > 0) {
            memcpy(na, *pa, (size_t)(*pcap) * sizeof(CliPackedHit));
        }
        free(*pa);
        free(*pb);
        *pa = na;
        *pb = nb;
        *pcap = nc;
    }
}

static void cli_ensure_hits(FastCliEngine *ctx, uint32_t need) {
    cli_ensure_hits_buf(&ctx->hits_a, &ctx->hits_b, &ctx->hits_cap, need);
}

static void cli_ensure_stream(FastCliEngine *ctx, uint32_t need) {
    if (need > ctx->stream_cap) {
        uint32_t nc = ctx->stream_cap ? ctx->stream_cap * 2u : 32768u;
        while (nc < need) nc *= 2u;
        CliPackedHit *ns = (CliPackedHit *)cli_alloc64((size_t)nc * sizeof(CliPackedHit));
        if (ctx->stream_hits && ctx->stream_cap > 0) {
            memcpy(ns, ctx->stream_hits, (size_t)ctx->stream_cap * sizeof(CliPackedHit));
        }
        free(ctx->stream_hits);
        ctx->stream_hits = ns;
        ctx->stream_cap  = nc;
    }
}

static int parse_seed_masks_and_ranks(
    seed *s,
    uint64_t *out_ry, uint64_t *out_ag,
    uint32_t *out_ry_bits, uint32_t *out_ag_bits,
    uint8_t lz_rank[33], uint16_t rank_to_ag_bit[16],
    uint8_t ctl_ry[64], uint8_t ctl_ag[64],
    uint64_t *out_ry_mask4, uint64_t *out_ag_mask4
) {
    if (!s || s->next != NULL) return 0;
    if (s->revComp || s->resolvingMask != 0 || s->type == 'R') return 0;
    if (s->length < 2 || s->length > 31) return 0;
    if (s->withTrans != 0 && s->withTrans != 1) return 0;
    if (!s->pattern || (int)strlen(s->pattern) != s->length) return 0;

    memset(ctl_ry, 0, 64);
    memset(ctl_ag, 0, 64);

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
            for (uint32_t slot = 0; slot < 4u; slot++) {
                ctl_ry[slot * 16u + b_ry] = (uint8_t)(32 - loc);
                ctl_ag[slot * 16u + b_ag] = (uint8_t)(32 - loc);
            }
            b_ry++;
            b_ag++;
            ag_src_bit[n_ones++] = (uint32_t)(2 * loc + 1);
        } else if (ch == 'T' || ch == 't') {
            if (b_ry >= 15u) return 0;
            m_ry |= 1ULL << (2 * loc);
            for (uint32_t slot = 0; slot < 4u; slot++) {
                ctl_ry[slot * 16u + b_ry] = (uint8_t)(32 - loc);
            }
            b_ry++;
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
    if (s->isHalfweight && s->withTrans != 0) return 0;

    memset(lz_rank, 0, 33);
    memset(rank_to_ag_bit, 0, 16 * sizeof(uint16_t));
    lz_rank[32] = 0;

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
            lz_rank[31u - b] = (uint8_t)(found_r + 1);
            rank_to_ag_bit[found_r] = (uint16_t)(1u << b);
        }
        if (seen_mask != ((1u << n_flips) - 1u)) return 0;
    }

    *out_ry = m_ry;
    *out_ag = m_ag;
    *out_ry_bits = ry_b;
    *out_ag_bits = ag_b;
    *out_ry_mask4 = ((uint64_t)((1u << ry_b) - 1u)) * 0x0001000100010001ULL;
    *out_ag_mask4 = (ag_b > 0u) ? (((uint64_t)((1u << ag_b) - 1u)) * 0x0001000100010001ULL) : 0ULL;
    return 1;
}

int fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats) {
    static int g_force_stock_checked = 0;
    static int g_force_stock_on      = 0;
    if (__builtin_expect(!g_force_stock_checked, 0)) {
        const char *e = getenv("RC_LASTZ_FORCE_STOCK_REF");
        g_force_stock_on = (e != NULL && e[0] == '1');
        g_force_stock_checked = 1;
    }
    if (__builtin_expect(g_force_stock_on, 0)) return 0;
    (void)cli_stats_enabled();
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

    uint64_t m_ry, m_ag, rym4, agm4;
    uint32_t ry_b, ag_b;
    uint8_t  tmp_lz[33], tmp_cr[64], tmp_ca[64];
    uint16_t tmp_r2b[16];
    return parse_seed_masks_and_ranks(p->hitSeed, &m_ry, &m_ag, &ry_b, &ag_b,
                                      tmp_lz, tmp_r2b, tmp_cr, tmp_ca, &rym4, &agm4);
}

int fast_lastz_cli_is_active(void) {
    return g_cli.active;
}

static inline score clamp_xdrop_sub(score sv, score bad_clamp) {
    return (sv < bad_clamp) ? bad_clamp : sv;
}

static void build_dynamic_xdrop_lut(FastCliEngine *ctx, const scoreset *ms, score xDrop, int has_partitions) {
    memset(ctx->mcls_q, 0x80, sizeof(ctx->mcls_q));
    memset(ctx->mcls_t, 0x80, sizeof(ctx->mcls_t));
    memset(ctx->msub64, 0, sizeof(ctx->msub64));
    memset(ctx->msub8,  0, sizeof(ctx->msub8));
    ctx->xdrop16_safe = 0;
    ctx->xdrop8_safe  = 0;
    ctx->t_has_sent   = 0;
    ctx->q_has_sent   = 0;
    ctx->max_sub = 100;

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

    // Reserve classes 0..6 for exact high-frequency equivalence classes; class 7 is CLS_SENTINEL (+30000 / -128)
    uint8_t accepted[64];
    int     n_acc = 0;
    uint8_t cls_reps[8];
    int     n_cls = 0;

    size_t start_pi = has_partitions ? 0 : 1;

    for (size_t pi = start_pi; pi < sizeof(prio_chars); pi++) {
        uint8_t ch = prio_chars[pi];
        int range_ok = 1;
        score self_s = clamp_xdrop_sub(ms->sub[ch][ch], bad_clamp);
        if (self_s < -16000 || self_s > 900) range_ok = 0;
        for (int a = 0; a < n_acc && range_ok; a++) {
            uint8_t other = accepted[a];
            score s1 = clamp_xdrop_sub(ms->sub[ch][other], bad_clamp);
            score s2 = clamp_xdrop_sub(ms->sub[other][ch], bad_clamp);
            if (s1 < -16000 || s1 > 900 || s2 < -16000 || s2 > 900) range_ok = 0;
        }
        if (!range_ok) continue;

        int matched_c = -1;
        for (int c = 0; c < n_cls; c++) {
            uint8_t rep = cls_reps[c];
            if (clamp_xdrop_sub(ms->sub[ch][ch], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp))
                continue;
            if (clamp_xdrop_sub(ms->sub[ch][rep], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp))
                continue;
            if (clamp_xdrop_sub(ms->sub[rep][ch], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp))
                continue;
            int eq = 1;
            for (int a = 0; a < n_acc; a++) {
                uint8_t other = accepted[a];
                if (clamp_xdrop_sub(ms->sub[ch][other], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][other], bad_clamp) ||
                    clamp_xdrop_sub(ms->sub[other][ch], bad_clamp) != clamp_xdrop_sub(ms->sub[other][rep], bad_clamp)) {
                    eq = 0;
                    break;
                }
            }
            if (eq) { matched_c = c; break; }
        }

        if (matched_c < 0) {
            if (n_cls >= 7) continue; // Keep slot 7 free as universal exact-escape sentinel!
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

    // Map all remaining ASCII 0..127 bytes (e.g. IUPAC R/Y/S/W/K/M/B/D/H/V, X, etc.) to class 7 sentinel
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
                score sv = clamp_xdrop_sub(ms->sub[cls_reps[a]][cls_reps[b]], bad_clamp);
                ctx->msub64[(a << 3) | b] = (int16_t)sv;
                if (cls_reps[a] == 0 || cls_reps[b] == 0 || sv < -127 || sv > 127) {
                    ctx->msub8[(a << 3) | b] = (int8_t)-128; // Escapes cleanly out of VNNI via cmpeq -128 guard!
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
            score want = clamp_xdrop_sub(ms->sub[ci][cj], bad_clamp);
            if ((score)ctx->msub64[ctx->mcls_t[ci] | ctx->mcls_q[cj]] != want) {
                return;
            }
        }
    }

    // Compute upper bound max_sub across all non-NUL ASCII pairs so max_left * max_sub remains sound under class 7
    score max_s = 1;
    for (int c1 = 1; c1 < 128; c1++) {
        for (int c2 = 1; c2 < 128; c2++) {
            if (ms->sub[c1][c2] > max_s) max_s = ms->sub[c1][c2];
        }
    }

    // Check whether every non-sentinel class pair (0 <= a, b < n_cls) mapped to -128 in msub8
    // has true score msub64[(a<<3)|b] < -xDrop (<= -(xDrop + 1)), e.g. lowercase soft-masked
    // bases (-1000 < -910 in HOXD70) and partition-separator NUL (-(xDrop + 256) < -xDrop).
    // When true and has_sentinel == 0, any -128 byte in vs8 unconditionally terminates X-drop at
    // that exact base without ever falling back to 16-bit Kogge-Stone!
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

static inline int cli_encode_mcls(u8 *dst, const u8 *src, uint32_t len, const uint8_t *lut, uint8_t sent_val, int *out_has_sent) {
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_lut0 = _mm512_load_si512((const void *)(lut +  0));
    const __m512i v_lut1 = _mm512_load_si512((const void *)(lut + 64));
    const __m512i v_sent = _mm512_set1_epi8((char)sent_val);
    __m512i v_hi = _mm512_setzero_si512();
    uint64_t sent_mask = 0ULL;
    uint32_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(src + i));
        __m512i v_out = _mm512_permutex2var_epi8(v_lut0, v_in, v_lut1);
        v_hi = _mm512_or_si512(v_hi, v_in);
        sent_mask |= (uint64_t)_mm512_cmpeq_epi8_mask(v_out, v_sent);
        _mm512_storeu_si512((void *)(dst + i), v_out);
    }
    uint64_t bad = (uint64_t)_mm512_movepi8_mask(v_hi);
    uint8_t or_hi = 0;
    for (; i < len; i++) {
        uint8_t b = src[i];
        or_hi |= b;
        uint8_t c = lut[b];
        dst[i] = c;
        if (c == sent_val) sent_mask |= 1ULL;
    }
    *out_has_sent = (sent_mask != 0ULL) ? 1 : 0;
    return (bad == 0ULL) && ((or_hi & 0x80u) == 0u);
#else
    uint8_t or_hi = 0;
    int saw_sent = 0;
    uint32_t i = 0;
    for (; i < len; i++) {
        uint8_t b = src[i];
        or_hi |= b;
        uint8_t c = lut[b];
        dst[i] = c;
        if (c == sent_val) saw_sent = 1;
    }
    *out_has_sent = saw_sent;
    return (or_hi & 0x80u) == 0u;
#endif
}

// 4-bit nibble-packed target class encoder (0.5 B/base: 16 Mbp L3 tile -> 8.0 MiB, 100% resident in Socket L3!)
// Byte k packs base 2*k in bits [3:0] (cls 0..7) and base 2*k+1 in bits [7:4] (cls 0..7).
static inline int cli_encode_mcls_4b_nozero(u8 *dst4, const u8 *src, uint32_t len, const uint8_t *lut_t, int *out_has_sent) {
#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_lut0   = _mm512_load_si512((const void *)(lut_t +  0));
    const __m512i v_lut1   = _mm512_load_si512((const void *)(lut_t + 64));
    const __m512i v_sent56 = _mm512_set1_epi8((char)(7u << 3));
    const __m512i v_m_lo   = _mm512_set1_epi16(0x0007);
    const __m512i v_m_hi   = _mm512_set1_epi16(0x0070);
    __m512i v_hi = _mm512_setzero_si512();
    uint64_t sent_mask = 0ULL;
    uint32_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(src + i));
        __m512i v_c8  = _mm512_permutex2var_epi8(v_lut0, v_in, v_lut1);
        v_hi = _mm512_or_si512(v_hi, v_in);
        sent_mask |= (uint64_t)_mm512_cmpeq_epi8_mask(v_c8, v_sent56);
        __m512i v_lo  = _mm512_and_si512(_mm512_srli_epi16(v_c8, 3), v_m_lo);
        __m512i v_odd = _mm512_and_si512(_mm512_srli_epi16(v_c8, 7), v_m_hi);
        __m256i v_pk  = _mm512_cvtepi16_epi8(_mm512_or_si512(v_lo, v_odd));
        _mm256_storeu_si256((__m256i *)(dst4 + (i >> 1)), v_pk);
    }
    uint64_t bad = (uint64_t)_mm512_movepi8_mask(v_hi);
    uint8_t or_hi = 0;
    for (; i < len; i += 2u) {
        uint8_t b0 = src[i];
        or_hi |= b0;
        uint8_t c0 = lut_t[b0];
        if (c0 == (uint8_t)(7u << 3)) sent_mask |= 1ULL;
        uint8_t c1 = 0;
        if (i + 1u < len) {
            uint8_t b1 = src[i + 1u];
            or_hi |= b1;
            c1 = lut_t[b1];
            if (c1 == (uint8_t)(7u << 3)) sent_mask |= 1ULL;
        }
        dst4[i >> 1] = (uint8_t)((c0 >> 3) | ((c1 >> 3) << 4));
    }
    *out_has_sent = (sent_mask != 0ULL) ? 1 : 0;
    return (bad == 0ULL) && ((or_hi & 0x80u) == 0u);
#else
    uint8_t or_hi = 0;
    int saw_sent = 0;
    for (uint32_t i = 0; i < len; i += 2u) {
        uint8_t b0 = src[i];
        or_hi |= b0;
        uint8_t c0 = lut_t[b0];
        if (c0 == (uint8_t)(7u << 3)) saw_sent = 1;
        uint8_t c1 = 0;
        if (i + 1u < len) {
            uint8_t b1 = src[i + 1u];
            or_hi |= b1;
            c1 = lut_t[b1];
            if (c1 == (uint8_t)(7u << 3)) saw_sent = 1;
        }
        dst4[i >> 1] = (uint8_t)((c0 >> 3) | ((c1 >> 3) << 4));
    }
    *out_has_sent = saw_sent;
    return (or_hi & 0x80u) == 0u;
#endif
}

static inline int cli_encode_mcls_4b(u8 *dst4, const u8 *src, uint32_t len, const uint8_t *lut_t, int *out_has_sent) {
    memset(dst4 + (len >> 1), 0, 128u);
    return cli_encode_mcls_4b_nozero(dst4, src, len, lut_t, out_has_sent);
}

// Extract seeds whose 1-based end position pos is in (pos_beg, pos_end], storing relative (pos - pos_sub) in bits [63:30]
static uint32_t cli_extract_seeds_range(
    const FastCliEngine *ctx,
    const u8 *seq, uint32_t pos_beg, uint32_t pos_end, uint32_t pos_sub, uint32_t step,
    uint64_t *pack_out, uint32_t *ry_cnt
) {
    const uint32_t seed_len = ctx->seed_len;
    const uint64_t mask_ry  = ctx->mask_ry;
    const uint64_t mask_ag  = ctx->mask_ag;

    memset(ry_cnt, 0, (size_t)ctx->ry_buckets * sizeof(uint32_t));
    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t n = 0;
    uint32_t i = (pos_beg >= seed_len - 1u) ? (pos_beg - (seed_len - 1u)) : 0u;

    const s8 *u2b = upper_nuc_to_bits;
    // Warmup up to pos_beg so main loop starts cleanly at i == pos_beg (where pos = i + 1 > pos_beg!)
    for (; i < pos_beg && i < pos_end; i++) {
        int8_t b = u2b[seq[i]];
        if (b < 0) { run = 0; w = 0; }
        else       { w = (w << 2) | (uint64_t)(uint8_t)b; run++; }
    }

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_u2b0 = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
    const __m512i v_u2b1 = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
    uint8_t bbuf[64] __attribute__((aligned(64)));
#if defined(__AVX512BITALG__)
    const __m512i v_bit0   = _mm512_set1_epi8(1);
    const __m512i v_bit1   = _mm512_set1_epi8(2);
    const __m512i v_ctl_ry = _mm512_load_si512((const void *)ctx->ctl_ry);
    const __m512i v_ctl_ag = _mm512_load_si512((const void *)ctx->ctl_ag);
    const uint64_t rym4    = ctx->ry_mask4;
    const uint64_t agm4    = ctx->ag_mask4;
    static const uint64_t sh_init[8] __attribute__((aligned(64))) = { 0,0, 1,1, 2,2, 3,3 };
    const __m512i v_sh0 = _mm512_load_si512((const void *)sh_init);
    const __m512i v_sh4 = _mm512_set1_epi64(4);
    uint64_t ry_prev = 0, ag_prev = 0;
    uint32_t bitalg_ready = 0; // becomes >= 32 after first 64B vector iteration
#endif

    if (step == 1u) {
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
            if (bad == 0ULL && run >= seed_len - 1u && bitalg_ready) {
                uint64_t ry_lo = (ry_prev >> 32) | (ry_cur << 32);
                uint64_t ag_lo = (ag_prev >> 32) | (ag_cur << 32);
                __m512i v_ry_lo = _mm512_set1_epi64((long long)ry_lo);
                __m512i v_ag_lo = _mm512_set1_epi64((long long)ag_lo);
                __m512i v_sh = v_sh0;
                for (uint32_t k = 0; k < 32u; k += 4u) {
                    uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_lo, v_sh), v_ctl_ry) & rym4;
                    uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_lo, v_sh), v_ctl_ag) & agm4;
                    v_sh = _mm512_add_epi64(v_sh, v_sh4);
                    uint32_t ry0 = (uint32_t)(r4 & 0xFFFFu),         ag0 = (uint32_t)(a4 & 0xFFFFu);
                    uint32_t ry1 = (uint32_t)((r4 >> 16) & 0xFFFFu), ag1 = (uint32_t)((a4 >> 16) & 0xFFFFu);
                    uint32_t ry2 = (uint32_t)((r4 >> 32) & 0xFFFFu), ag2 = (uint32_t)((a4 >> 32) & 0xFFFFu);
                    uint32_t ry3 = (uint32_t)(r4 >> 48),             ag3 = (uint32_t)(a4 >> 48);
                    uint64_t p0  = (uint64_t)(i + k + 1u - pos_sub);
                    pack_out[n + 0u] = ((p0 + 0u) << 30) | (uint64_t)((ry0 << 15) | ag0);
                    pack_out[n + 1u] = ((p0 + 1u) << 30) | (uint64_t)((ry1 << 15) | ag1);
                    pack_out[n + 2u] = ((p0 + 2u) << 30) | (uint64_t)((ry2 << 15) | ag2);
                    pack_out[n + 3u] = ((p0 + 3u) << 30) | (uint64_t)((ry3 << 15) | ag3);
                    ry_cnt[ry0]++; ry_cnt[ry1]++; ry_cnt[ry2]++; ry_cnt[ry3]++;
                    n += 4u;
                }
                __m512i v_ry_hi = _mm512_set1_epi64((long long)ry_cur);
                __m512i v_ag_hi = _mm512_set1_epi64((long long)ag_cur);
                v_sh = v_sh0;
                for (uint32_t k = 32u; k < 64u; k += 4u) {
                    uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_hi, v_sh), v_ctl_ry) & rym4;
                    uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_hi, v_sh), v_ctl_ag) & agm4;
                    v_sh = _mm512_add_epi64(v_sh, v_sh4);
                    uint32_t ry0 = (uint32_t)(r4 & 0xFFFFu),         ag0 = (uint32_t)(a4 & 0xFFFFu);
                    uint32_t ry1 = (uint32_t)((r4 >> 16) & 0xFFFFu), ag1 = (uint32_t)((a4 >> 16) & 0xFFFFu);
                    uint32_t ry2 = (uint32_t)((r4 >> 32) & 0xFFFFu), ag2 = (uint32_t)((a4 >> 32) & 0xFFFFu);
                    uint32_t ry3 = (uint32_t)(r4 >> 48),             ag3 = (uint32_t)(a4 >> 48);
                    uint64_t p0  = (uint64_t)(i + k + 1u - pos_sub);
                    pack_out[n + 0u] = ((p0 + 0u) << 30) | (uint64_t)((ry0 << 15) | ag0);
                    pack_out[n + 1u] = ((p0 + 1u) << 30) | (uint64_t)((ry1 << 15) | ag1);
                    pack_out[n + 2u] = ((p0 + 2u) << 30) | (uint64_t)((ry2 << 15) | ag2);
                    pack_out[n + 3u] = ((p0 + 3u) << 30) | (uint64_t)((ry3 << 15) | ag3);
                    ry_cnt[ry0]++; ry_cnt[ry1]++; ry_cnt[ry2]++; ry_cnt[ry3]++;
                    n += 4u;
                }
                _mm512_store_si512((void *)bbuf, v_b2);
                for (uint32_t k = 64u - (seed_len - 1u); k < 64u; k++) w = (w << 2) | (uint64_t)bbuf[k];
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
                if (run < seed_len - 1u) {
                    uint32_t need = (seed_len - 1u) - run;
                    for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
                }
                for (; k < 64u; k++) {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                    uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                    pack_out[n++] = ((uint64_t)(i + k + 1u - pos_sub) << 30) | (uint64_t)((ry << 15) | ag);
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
                        if (run >= seed_len) {
                            uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                            uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                            pack_out[n++] = ((uint64_t)(i + k + 1u - pos_sub) << 30) | (uint64_t)((ry << 15) | ag);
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
    } else {
        for (; i + 64u <= pos_end; i += 64u) {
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
                if (run < seed_len - 1u) {
                    uint32_t need = (seed_len - 1u) - run;
                    for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
                }
                for (; k < 64u; k++) {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    uint32_t pos = i + k + 1u;
                    if ((pos % step) == 0u) {
                        uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                        uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                        pack_out[n++] = ((uint64_t)(pos - pos_sub) << 30) | (uint64_t)((ry << 15) | ag);
                        ry_cnt[ry]++;
                    }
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
                        if (run >= seed_len) {
                            uint32_t pos = i + k + 1u;
                            if ((pos % step) == 0u) {
                                uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                                uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                                pack_out[n++] = ((uint64_t)(pos - pos_sub) << 30) | (uint64_t)((ry << 15) | ag);
                                ry_cnt[ry]++;
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    if (step == 1u) {
        for (; i < pos_end; i++) {
            int8_t b = u2b[seq[i]];
            if (b < 0) { run = 0; w = 0; continue; }
            w = (w << 2) | (uint64_t)(uint8_t)b;
            run++;
            if (run >= seed_len) {
                uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                pack_out[n++] = ((uint64_t)(i + 1u - pos_sub) << 30) | (uint64_t)((ry << 15) | ag);
                ry_cnt[ry]++;
            }
        }
    } else {
        for (; i < pos_end; i++) {
            int8_t b = u2b[seq[i]];
            if (b < 0) { run = 0; w = 0; continue; }
            w = (w << 2) | (uint64_t)(uint8_t)b;
            run++;
            if (run >= seed_len) {
                uint32_t pos = i + 1u;
                if ((pos % step) == 0u) {
                    uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                    uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                    pack_out[n++] = ((uint64_t)(pos - pos_sub) << 30) | (uint64_t)((ry << 15) | ag);
                    ry_cnt[ry]++;
                }
            }
        }
    }
    return n;
}

static void cli_scatter_split(
    const uint64_t *src, uint32_t n, uint32_t ry_buckets,
    uint32_t *ry_off, uint32_t *ry_cur,
    uint16_t *ag_arr, uint32_t *pos_arr,
    int reverse_order
) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < ry_buckets; b++) {
        uint32_t c = ry_cur[b];
        ry_off[b] = sum;
        ry_cur[b] = sum;
        sum += c;
    }
    ry_off[ry_buckets] = sum;
    if (reverse_order) {
        for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
            uint64_t pk  = src[i];
            uint32_t dst = ry_cur[(pk >> 15) & 0x7FFFu]++;
            ag_arr[dst]  = (uint16_t)(pk & 0x7FFFu);
            pos_arr[dst] = (uint32_t)(pk >> 30);
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            uint64_t pk  = src[i];
            uint32_t dst = ry_cur[(pk >> 15) & 0x7FFFu]++;
            ag_arr[dst]  = (uint16_t)(pk & 0x7FFFu);
            pos_arr[dst] = (uint32_t)(pk >> 30);
        }
    }
}

static void cli_scatter_pk32(
    const uint64_t *src, uint32_t n, uint32_t ry_buckets, uint32_t ag_bits,
    uint32_t *ry_off, uint32_t *ry_cur,
    uint32_t *q_pk32
) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < ry_buckets; b++) {
        uint32_t c = ry_cur[b];
        ry_off[b] = sum;
        ry_cur[b] = sum;
        sum += c;
    }
    ry_off[ry_buckets] = sum;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t pk  = src[i];
        uint32_t dst = ry_cur[(pk >> 15) & 0x7FFFu]++;
        q_pk32[dst]  = (uint32_t)(((pk >> 30) << ag_bits) | (pk & 0x7FFFULL));
    }
}

static inline uint32_t cli_csr_gid(const uint64_t *csr_bm, const uint32_t *csr_rank, uint32_t key24) {
    uint32_t w = key24 >> 6;
    uint64_t mask = (1ULL << (key24 & 63u)) - 1ULL;
    return csr_rank[w] + (uint32_t)__builtin_popcountll(csr_bm[w] & mask);
}

static void cli_ensure_init(FastCliEngine *ctx) {
    if (ctx->diag_tab != NULL) return;
    for (int i = 0; i < 128; i++) {
        int8_t b = upper_nuc_to_bits[i];
        ctx->u2b_128[i] = (b < 0) ? 0xFFu : (uint8_t)b;
    }
    ctx->ry_off    = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->ry_cur    = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->q_ry_off  = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->q_ry_cur  = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->ag_head32 = (uint32_t *)cli_alloc64(CLI_MAX_RY_BUCKETS * sizeof(uint32_t));
    memset(ctx->ag_head32, 0xFF, CLI_MAX_RY_BUCKETS * sizeof(uint32_t));

    ctx->diag_tab  = (uint64_t *)cli_alloc64(CLI_DIAG_HASH_SIZE * sizeof(uint64_t));
    memset(ctx->diag_tab, 0, CLI_DIAG_HASH_SIZE * sizeof(uint64_t));
    ctx->cur_epoch = 0;

    ctx->hit_cap   = 4096u;
    ctx->hit_buf   = (CliRawHit *)cli_alloc64((size_t)ctx->hit_cap * sizeof(CliRawHit));
    ctx->batch_active_slot = -1;
}

// ============================================================================
// 3B. Lock-Free Content-Hashed /dev/shm Shared Target Index Cache (Cactus Drop-In)
// ============================================================================

#define CLI_SHM_MAGIC 0x524C5A53484D3033ULL /* "RLZSHM03" */

typedef struct {
    uint64_t magic;
    uint64_t key_lo;
    uint64_t key_hi;
    uint64_t total_bytes;
    uint64_t sample0;
    uint64_t sample1;
    uint64_t sample2;
    uint32_t t_len;
    uint32_t n_t_seeds;
    uint32_t use_csr;
    uint32_t csr_words;
    uint32_t csr_groups;
    uint32_t max_ry_tn;
    uint32_t ry_buckets;
    int32_t  t_cls_ok;
    int32_t  t_has_sent;
    uint64_t off_pos;
    uint64_t off_tcls;
    uint64_t off_bm;
    uint64_t off_rank;
    uint64_t off_coff;
    uint64_t off_ryoff;
    uint64_t off_ag;
} CliShmIdxHdr;

static inline uint64_t cli_wymix64(uint64_t a, uint64_t b) {
    __uint128_t r = (__uint128_t)a * (__uint128_t)b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
}

static inline uint64_t cli_r64_unaligned(const void *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void cli_compute_shm_key(
    const FastCliEngine *ctx,
    const u8 *t_v, uint32_t t_len,
    int has_parts, score xDrop,
    uint64_t *out_lo, uint64_t *out_hi,
    uint64_t *s0, uint64_t *s1, uint64_t *s2
) {
    const uint64_t P0 = 0xa0761d6478bd642fULL;
    const uint64_t P1 = 0xe7037ed1a0b428dbULL;
    const uint64_t P2 = 0x8ebc6af09c88c6e3ULL;
    const uint64_t P3 = 0x589965cc75374cc3ULL;

    uint64_t a0 = P0 ^ (uint64_t)t_len;
    uint64_t a1 = P1 ^ ctx->mask_ry;
    uint64_t a2 = P2 ^ ctx->mask_ag;
    uint64_t a3 = P3 ^ (((uint64_t)ctx->step << 32) | ((uint64_t)ctx->seed_len << 16) |
                        ((uint64_t)ctx->with_trans << 8) | (uint64_t)(has_parts & 0xFF));

    uint32_t i = 0;
    for (; i + 32u <= t_len; i += 32u) {
        a0 = cli_wymix64(a0 ^ cli_r64_unaligned(t_v + i +  0u), P1);
        a1 = cli_wymix64(a1 ^ cli_r64_unaligned(t_v + i +  8u), P2);
        a2 = cli_wymix64(a2 ^ cli_r64_unaligned(t_v + i + 16u), P3);
        a3 = cli_wymix64(a3 ^ cli_r64_unaligned(t_v + i + 24u), P0);
    }
    uint64_t tail = 0;
    for (uint32_t k = 0; i + k < t_len; k++) {
        tail ^= (uint64_t)t_v[i + k] << ((k & 7u) * 8u);
        if ((k & 7u) == 7u) { a0 = cli_wymix64(a0 ^ tail, P1); tail = 0; }
    }
    a0 = cli_wymix64(a0 ^ tail ^ (uint64_t)(uint32_t)xDrop, P2);
    a1 = cli_wymix64(a1 ^ (uint64_t)ctx->xdrop16_safe, P3);

    // Mix in msub64 (128B) + mcls_t[0..128) (128B)
    const uint8_t *ms_bytes = (const uint8_t *)ctx->msub64;
    for (size_t off = 0; off < 128; off += 16) {
        a2 = cli_wymix64(a2 ^ cli_r64_unaligned(ms_bytes + off), P0 ^ cli_r64_unaligned(ms_bytes + off + 8));
        a3 = cli_wymix64(a3 ^ cli_r64_unaligned(ctx->mcls_t + off), P1 ^ cli_r64_unaligned(ctx->mcls_t + off + 8));
    }

    *out_lo = cli_wymix64(a0 ^ a2, a1 ^ P0);
    *out_hi = cli_wymix64(a1 ^ a3, a2 ^ P3);
    *s0 = (t_len >= 8u) ? cli_r64_unaligned(t_v) : (uint64_t)t_v[0];
    *s1 = (t_len >= 8u) ? cli_r64_unaligned(t_v + ((t_len - 8u) >> 1)) : *s0;
    *s2 = (t_len >= 8u) ? cli_r64_unaligned(t_v + (t_len - 8u)) : *s0;
}

static void cli_unmap_shm_target(FastCliEngine *ctx) {
    if (ctx->shm_map_ptr != NULL) {
        if (ctx->ext_shm_mapped == 0) {
            munmap(ctx->shm_map_ptr, ctx->shm_map_len);
        } else if (ctx->ext_shm_mapped == 2) {
            free(ctx->shm_map_ptr);
        }
        ctx->shm_map_ptr    = NULL;
        ctx->shm_map_len    = 0;
        ctx->ext_shm_mapped = 0;
        if (ctx->pos_cap == 0u)      ctx->pos_arr  = NULL;
        if (ctx->t_cls_cap == 0u)    ctx->t_cls    = NULL;
        if (ctx->csr_bm_cap == 0u)   ctx->csr_bm   = NULL;
        if (ctx->csr_rank_cap == 0u) ctx->csr_rank = NULL;
        if (ctx->csr_off_cap == 0u)  ctx->csr_off  = NULL;
        if (ctx->ag_cap == 0u)       ctx->ag_arr   = NULL;
    }
    ctx->shm_hit = 0;
}

static void cli_apply_mapped_target(FastCliEngine *ctx, void *mp, size_t map_len, int is_ext) {
    const CliShmIdxHdr *h = (const CliShmIdxHdr *)mp;
    if (ctx->pos_cap > 0u)      { free(ctx->pos_arr);  ctx->pos_cap = 0; }
    if (ctx->t_cls_cap > 0u)    { free(ctx->t_cls);    ctx->t_cls_cap = 0; }
    if (ctx->csr_bm_cap > 0u)   { free(ctx->csr_bm);   ctx->csr_bm_cap = 0; }
    if (ctx->csr_rank_cap > 0u) { free(ctx->csr_rank); ctx->csr_rank_cap = 0; }
    if (ctx->csr_off_cap > 0u)  { free(ctx->csr_off);  ctx->csr_off_cap = 0; }
    if (ctx->ag_cap > 0u)       { free(ctx->ag_arr);   ctx->ag_cap = 0; }

    const uint8_t *base = (const uint8_t *)mp;
    ctx->shm_map_ptr    = mp;
    ctx->shm_map_len    = map_len;
    ctx->ext_shm_mapped = is_ext;
    ctx->shm_hit        = 1;

    ctx->n_t_seeds  = h->n_t_seeds;
    ctx->use_csr    = (int)h->use_csr;
    ctx->csr_words  = h->csr_words;
    ctx->csr_groups = h->csr_groups;
    ctx->max_ry_tn  = h->max_ry_tn;
    ctx->t_cls_ok   = h->t_cls_ok;
    ctx->t_has_sent = h->t_has_sent;

    ctx->pos_arr = (uint32_t *)(base + h->off_pos);
    ctx->t_cls   = h->t_cls_ok ? (u8 *)(base + h->off_tcls) : NULL;

    if (ctx->use_csr) {
        ctx->csr_bm   = (uint64_t *)(base + h->off_bm);
        ctx->csr_rank = (uint32_t *)(base + h->off_rank);
        ctx->csr_off  = (uint32_t *)(base + h->off_coff);
    } else {
        memcpy(ctx->ry_off, base + h->off_ryoff, (size_t)(ctx->ry_buckets + 2u) * sizeof(uint32_t));
        ctx->ag_arr = (uint16_t *)(base + h->off_ag);
        if (ctx->max_ry_tn + 64u > ctx->next_cap) {
            uint32_t nc = cli_next_pow2(ctx->max_ry_tn + 64u);
            free(ctx->ag_next32);
            ctx->ag_next32 = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
            ctx->next_cap  = nc;
        }
    }
}

static int cli_priv_thp_share_tcls(void) {
    const char *env = getenv("RC_PRIV_THP_SHARE_TCLS");
    if (env && env[0] == '0') return 0;
    return 1;
}

static int cli_ext_shm_try_load(
    FastCliEngine *ctx,
    void *ext_ptr, size_t ext_cap,
    uint64_t key_lo, uint64_t key_hi,
    uint64_t s0, uint64_t s1, uint64_t s2,
    uint32_t t_len
) {
    if (!ext_ptr || ext_cap < sizeof(CliShmIdxHdr)) return 0;
    const CliShmIdxHdr *h = (const CliShmIdxHdr *)ext_ptr;
    uint64_t magic = __atomic_load_n(&h->magic, __ATOMIC_ACQUIRE);
    if (magic != CLI_SHM_MAGIC || h->key_lo != key_lo || h->key_hi != key_hi ||
        h->total_bytes > ext_cap || h->total_bytes < sizeof(CliShmIdxHdr) ||
        h->t_len != t_len || h->sample0 != s0 || h->sample1 != s1 || h->sample2 != s2) {
        return 0;
    }
    const size_t tot = (size_t)h->total_bytes;
    if (g_priv_thp_ptr != NULL && tot <= g_priv_thp_cap) {
        const int share_tcls = cli_priv_thp_share_tcls();
        const size_t after_tcls = (size_t)(h->use_csr ? h->off_bm : (h->off_ryoff ? h->off_ryoff : h->total_bytes));
        if (share_tcls && h->t_cls_ok && h->off_tcls > 0 && after_tcls >= (size_t)h->off_tcls && after_tcls <= tot) {
            uint8_t *dst = (uint8_t *)g_priv_thp_ptr;
            const uint8_t *src = (const uint8_t *)ext_ptr;
            memcpy(dst, src, (size_t)h->off_tcls);
            if (tot > after_tcls) memcpy(dst + after_tcls, src + after_tcls, tot - after_tcls);
            cli_apply_mapped_target(ctx, g_priv_thp_ptr, tot, 1);
            ctx->t_cls = (u8 *)(src + h->off_tcls);
            return 1;
        }
        memcpy(g_priv_thp_ptr, ext_ptr, tot);
        cli_apply_mapped_target(ctx, g_priv_thp_ptr, tot, 1);
        return 1;
    }
    cli_apply_mapped_target(ctx, ext_ptr, tot, 1);
    return 1;
}

static int cli_shm_get_dir(char *buf, size_t cap) {
    const char *en = getenv("RABBITLASTZ_SHM_CACHE");
    if (en && en[0] == '0') return 0;
    const char *custom = getenv("RABBITLASTZ_SHM_DIR");
    if (custom && custom[0]) {
        snprintf(buf, cap, "%s", custom);
    } else {
        struct stat st;
        if (stat("/dev/shm", &st) != 0 || !S_ISDIR(st.st_mode)) return 0;
        snprintf(buf, cap, "/dev/shm/rabbitlastz_idx_%u", (unsigned)getuid());
    }
    if (mkdir(buf, 0700) != 0 && errno != EEXIST) return 0;
    return 1;
}

static int cli_shm_try_load(
    FastCliEngine *ctx,
    const char *shm_dir,
    uint64_t key_lo, uint64_t key_hi,
    uint64_t s0, uint64_t s1, uint64_t s2,
    uint32_t t_len
) {
    char path[512];
    snprintf(path, sizeof(path), "%s/v3_%016llx_%016llx.idx",
             shm_dir, (unsigned long long)key_lo, (unsigned long long)key_hi);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(CliShmIdxHdr)) {
        close(fd);
        return 0;
    }
    size_t map_len = (size_t)st.st_size;
    void *mp = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) return 0;

    const CliShmIdxHdr *h = (const CliShmIdxHdr *)mp;
    if (h->magic != CLI_SHM_MAGIC || h->key_lo != key_lo || h->key_hi != key_hi ||
        h->total_bytes != map_len || h->t_len != t_len ||
        h->sample0 != s0 || h->sample1 != s1 || h->sample2 != s2) {
        munmap(mp, map_len);
        return 0;
    }

    // When kernel shmem THP is disabled (shmem_enabled=[never]), copy /dev/shm index into a 2 MiB-aligned
    // private THP buffer to avoid 4 KiB shmem dTLB page-table walk stalls (gracefully falls back to mp).
    if (map_len >= (2ULL << 20) && cli_shmem_thp_disabled()) {
        if (g_priv_thp_ptr != NULL && map_len <= g_priv_thp_cap) {
            memcpy(g_priv_thp_ptr, mp, map_len);
            munmap(mp, map_len);
            cli_apply_mapped_target(ctx, g_priv_thp_ptr, map_len, 1);
            return 1;
        }
        void *thp_buf = cli_try_alloc_2m_thp(map_len);
        if (thp_buf != NULL) {
            memcpy(thp_buf, mp, map_len);
            munmap(mp, map_len);
            cli_apply_mapped_target(ctx, thp_buf, map_len, 2);
            return 1;
        }
    }

    // Free any previously owned heap buffers before pointing into shared memory
    if (ctx->pos_cap > 0u)      { free(ctx->pos_arr);  ctx->pos_cap = 0; }
    if (ctx->t_cls_cap > 0u)    { free(ctx->t_cls);    ctx->t_cls_cap = 0; }
    if (ctx->csr_bm_cap > 0u)   { free(ctx->csr_bm);   ctx->csr_bm_cap = 0; }
    if (ctx->csr_rank_cap > 0u) { free(ctx->csr_rank); ctx->csr_rank_cap = 0; }
    if (ctx->csr_off_cap > 0u)  { free(ctx->csr_off);  ctx->csr_off_cap = 0; }
    if (ctx->ag_cap > 0u)       { free(ctx->ag_arr);   ctx->ag_cap = 0; }

    const uint8_t *base = (const uint8_t *)mp;
    ctx->shm_map_ptr = mp;
    ctx->shm_map_len = map_len;
    ctx->shm_hit     = 1;

    ctx->n_t_seeds  = h->n_t_seeds;
    ctx->use_csr    = (int)h->use_csr;
    ctx->csr_words  = h->csr_words;
    ctx->csr_groups = h->csr_groups;
    ctx->max_ry_tn  = h->max_ry_tn;
    ctx->t_cls_ok   = h->t_cls_ok;
    ctx->t_has_sent = h->t_has_sent;

    ctx->pos_arr = (uint32_t *)(base + h->off_pos);
    ctx->t_cls   = h->t_cls_ok ? (u8 *)(base + h->off_tcls) : NULL;

    if (ctx->use_csr) {
        ctx->csr_bm   = (uint64_t *)(base + h->off_bm);
        ctx->csr_rank = (uint32_t *)(base + h->off_rank);
        ctx->csr_off  = (uint32_t *)(base + h->off_coff);
    } else {
        memcpy(ctx->ry_off, base + h->off_ryoff, (size_t)(ctx->ry_buckets + 2u) * sizeof(uint32_t));
        ctx->ag_arr = (uint16_t *)(base + h->off_ag);
        if (ctx->max_ry_tn + 64u > ctx->next_cap) {
            uint32_t nc = cli_next_pow2(ctx->max_ry_tn + 64u);
            free(ctx->ag_next32);
            ctx->ag_next32 = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
            ctx->next_cap  = nc;
        }
    }
    return 1;
}

static inline uint64_t cli_align64_u64(uint64_t x) {
    return (x + 63ULL) & ~63ULL;
}

static void cli_shm_evict_if_needed(const char *shm_dir, uint64_t incoming_bytes) {
    uint64_t max_mb = 65536ULL;
    const char *em = getenv("RABBITLASTZ_SHM_MAX_MB");
    if (em && em[0]) {
        long v = atol(em);
        if (v > 64) max_mb = (uint64_t)v;
    }
    struct statvfs vfs;
    if (statvfs(shm_dir, &vfs) == 0) {
        uint64_t fs_tot = (uint64_t)vfs.f_blocks * (uint64_t)vfs.f_frsize;
        if (max_mb * (1ULL << 20) > fs_tot / 2ULL) {
            max_mb = (fs_tot / 2ULL) >> 20;
        }
    }
    uint64_t budget = max_mb * (1ULL << 20);
    if (incoming_bytes >= budget) return;

    for (int pass = 0; pass < 16; pass++) {
        DIR *d = opendir(shm_dir);
        if (!d) return;
        uint64_t cur_sum = 0;
        time_t oldest_t = 0;
        char oldest_name[512];
        oldest_name[0] = '\0';

        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (strncmp(de->d_name, "v2_", 3) != 0 && strncmp(de->d_name, "v3_", 3) != 0) continue;
            char fp[512];
            snprintf(fp, sizeof(fp), "%s/%s", shm_dir, de->d_name);
            struct stat st;
            if (stat(fp, &st) == 0 && S_ISREG(st.st_mode)) {
                cur_sum += (uint64_t)st.st_size;
                if (oldest_name[0] == '\0' || st.st_mtime < oldest_t) {
                    oldest_t = st.st_mtime;
                    snprintf(oldest_name, sizeof(oldest_name), "%s", fp);
                }
            }
        }
        closedir(d);
        if (cur_sum + incoming_bytes <= budget || oldest_name[0] == '\0') break;
        if (unlink(oldest_name) != 0) break;
    }
}

static void cli_shm_try_save_and_map(
    FastCliEngine *ctx,
    const char *shm_dir,
    uint64_t key_lo, uint64_t key_hi,
    uint64_t s0, uint64_t s1, uint64_t s2,
    uint32_t t_len
) {
    uint64_t off = cli_align64_u64(sizeof(CliShmIdxHdr));
    uint64_t sz_pos   = (uint64_t)(ctx->n_t_seeds + 320u) * sizeof(uint32_t);
    uint64_t sz_tcls  = ctx->t_cls_ok ? (uint64_t)((t_len >> 1) + 128u) : 0ULL;
    uint64_t sz_bm    = ctx->use_csr ? (uint64_t)ctx->csr_words * sizeof(uint64_t) : 0ULL;
    uint64_t sz_rank  = ctx->use_csr ? (uint64_t)ctx->csr_words * sizeof(uint32_t) : 0ULL;
    uint64_t sz_coff  = ctx->use_csr ? (uint64_t)(ctx->csr_groups + 2u) * sizeof(uint32_t) : 0ULL;
    uint64_t sz_ryoff = ctx->use_csr ? 0ULL : (uint64_t)(ctx->ry_buckets + 2u) * sizeof(uint32_t);
    uint64_t sz_ag    = ctx->use_csr ? 0ULL : (uint64_t)(ctx->n_t_seeds + 320u) * sizeof(uint16_t);

    CliShmIdxHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic      = CLI_SHM_MAGIC;
    hdr.key_lo     = key_lo;
    hdr.key_hi     = key_hi;
    hdr.sample0    = s0;
    hdr.sample1    = s1;
    hdr.sample2    = s2;
    hdr.t_len      = t_len;
    hdr.n_t_seeds  = ctx->n_t_seeds;
    hdr.use_csr    = (uint32_t)ctx->use_csr;
    hdr.csr_words  = ctx->csr_words;
    hdr.csr_groups = ctx->csr_groups;
    hdr.max_ry_tn  = ctx->max_ry_tn;
    hdr.ry_buckets = ctx->ry_buckets;
    hdr.t_cls_ok   = ctx->t_cls_ok;
    hdr.t_has_sent = ctx->t_has_sent;

    hdr.off_pos = off; off = cli_align64_u64(off + sz_pos);
    if (sz_tcls)  { hdr.off_tcls  = off; off = cli_align64_u64(off + sz_tcls); }
    if (sz_bm)    { hdr.off_bm    = off; off = cli_align64_u64(off + sz_bm); }
    if (sz_rank)  { hdr.off_rank  = off; off = cli_align64_u64(off + sz_rank); }
    if (sz_coff)  { hdr.off_coff  = off; off = cli_align64_u64(off + sz_coff); }
    if (sz_ryoff) { hdr.off_ryoff = off; off = cli_align64_u64(off + sz_ryoff); }
    if (sz_ag)    { hdr.off_ag    = off; off = cli_align64_u64(off + sz_ag); }
    hdr.total_bytes = off;

    cli_shm_evict_if_needed(shm_dir, hdr.total_bytes);

    struct statvfs vfs;
    if (statvfs(shm_dir, &vfs) != 0) return;
    uint64_t avail = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    if (avail < hdr.total_bytes + (2ULL << 30)) return; // Keep >= 2 GiB free safety reserve in /dev/shm

    char final_path[512], tmp_path[512];
    snprintf(final_path, sizeof(final_path), "%s/v3_%016llx_%016llx.idx",
             shm_dir, (unsigned long long)key_lo, (unsigned long long)key_hi);
    // If a sibling worker already published final_path while we were building, map theirs directly!
    if (cli_shm_try_load(ctx, shm_dir, key_lo, key_hi, s0, s1, s2, t_len)) return;

    snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp_%d_%llu.idx",
             shm_dir, (int)getpid(), (unsigned long long)key_lo);
    int fd = open(tmp_path, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return;

    if (ftruncate(fd, (off_t)hdr.total_bytes) != 0) {
        close(fd); unlink(tmp_path); return;
    }
    uint8_t *mp = (uint8_t *)mmap(NULL, (size_t)hdr.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mp == MAP_FAILED) {
        close(fd); unlink(tmp_path); return;
    }

    memset(mp + (ctx->n_t_seeds * sizeof(uint32_t)) + hdr.off_pos, 0, 320u * sizeof(uint32_t));
    memcpy(mp + hdr.off_pos, ctx->pos_arr, (size_t)ctx->n_t_seeds * sizeof(uint32_t));
    if (sz_tcls)  memcpy(mp + hdr.off_tcls,  ctx->t_cls,    (size_t)sz_tcls);
    if (sz_bm)    memcpy(mp + hdr.off_bm,    ctx->csr_bm,   (size_t)sz_bm);
    if (sz_rank)  memcpy(mp + hdr.off_rank,  ctx->csr_rank, (size_t)sz_rank);
    if (sz_coff)  memcpy(mp + hdr.off_coff,  ctx->csr_off,  (size_t)sz_coff);
    if (sz_ryoff) memcpy(mp + hdr.off_ryoff, ctx->ry_off,   (size_t)sz_ryoff);
    if (sz_ag)    memcpy(mp + hdr.off_ag,    ctx->ag_arr,   (size_t)sz_ag);
    memcpy(mp, &hdr, sizeof(hdr));

    munmap(mp, (size_t)hdr.total_bytes);
    (void)fchmod(fd, 0444);
    close(fd);

    if (rename(tmp_path, final_path) != 0) {
        unlink(tmp_path);
        return;
    }
    // Remap read-only shared pages ONLY when shmem hugepages are active; otherwise keep our 2 MiB THP heap buffers!
    if (!cli_shmem_thp_disabled()) {
        (void)cli_shm_try_load(ctx, shm_dir, key_lo, key_hi, s0, s1, s2, t_len);
    }
    ctx->shm_hit = 0; // First builder created the entry
}

static void cli_ext_shm_try_save_and_map(
    FastCliEngine *ctx,
    void *ext_ptr, size_t ext_cap,
    uint64_t key_lo, uint64_t key_hi,
    uint64_t s0, uint64_t s1, uint64_t s2,
    uint32_t t_len
) {
    if (!ext_ptr || ext_cap < sizeof(CliShmIdxHdr)) return;
    uint64_t off = cli_align64_u64(sizeof(CliShmIdxHdr));
    uint64_t sz_pos   = (uint64_t)(ctx->n_t_seeds + 320u) * sizeof(uint32_t);
    uint64_t sz_tcls  = ctx->t_cls_ok ? (uint64_t)((t_len >> 1) + 128u) : 0ULL;
    uint64_t sz_bm    = ctx->use_csr ? (uint64_t)ctx->csr_words * sizeof(uint64_t) : 0ULL;
    uint64_t sz_rank  = ctx->use_csr ? (uint64_t)ctx->csr_words * sizeof(uint32_t) : 0ULL;
    uint64_t sz_coff  = ctx->use_csr ? (uint64_t)(ctx->csr_groups + 2u) * sizeof(uint32_t) : 0ULL;
    uint64_t sz_ryoff = ctx->use_csr ? 0ULL : (uint64_t)(ctx->ry_buckets + 2u) * sizeof(uint32_t);
    uint64_t sz_ag    = ctx->use_csr ? 0ULL : (uint64_t)(ctx->n_t_seeds + 320u) * sizeof(uint16_t);

    CliShmIdxHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic      = 0ULL;
    hdr.key_lo     = key_lo;
    hdr.key_hi     = key_hi;
    hdr.sample0    = s0;
    hdr.sample1    = s1;
    hdr.sample2    = s2;
    hdr.t_len      = t_len;
    hdr.n_t_seeds  = ctx->n_t_seeds;
    hdr.use_csr    = (uint32_t)ctx->use_csr;
    hdr.csr_words  = ctx->csr_words;
    hdr.csr_groups = ctx->csr_groups;
    hdr.max_ry_tn  = ctx->max_ry_tn;
    hdr.ry_buckets = ctx->ry_buckets;
    hdr.t_cls_ok   = ctx->t_cls_ok;
    hdr.t_has_sent = ctx->t_has_sent;

    hdr.off_pos = off; off = cli_align64_u64(off + sz_pos);
    if (sz_tcls)  { hdr.off_tcls  = off; off = cli_align64_u64(off + sz_tcls); }
    if (sz_bm)    { hdr.off_bm    = off; off = cli_align64_u64(off + sz_bm); }
    if (sz_rank)  { hdr.off_rank  = off; off = cli_align64_u64(off + sz_rank); }
    if (sz_coff)  { hdr.off_coff  = off; off = cli_align64_u64(off + sz_coff); }
    if (sz_ryoff) { hdr.off_ryoff = off; off = cli_align64_u64(off + sz_ryoff); }
    if (sz_ag)    { hdr.off_ag    = off; off = cli_align64_u64(off + sz_ag); }
    hdr.total_bytes = off;

    if (hdr.total_bytes > ext_cap) return;

    const size_t tot = (size_t)hdr.total_bytes;
    const int use_priv_thp = (g_priv_thp_ptr != NULL && tot <= g_priv_thp_cap);
    const int share_tcls   = use_priv_thp && cli_priv_thp_share_tcls() && (sz_tcls > 0);
    uint8_t *dst = use_priv_thp ? (uint8_t *)g_priv_thp_ptr : (uint8_t *)ext_ptr;
    uint8_t *mp  = (uint8_t *)ext_ptr;

    __atomic_store_n(&((CliShmIdxHdr *)ext_ptr)->magic, 0ULL, __ATOMIC_RELAXED);
    memset(dst + (ctx->n_t_seeds * sizeof(uint32_t)) + hdr.off_pos, 0, 320u * sizeof(uint32_t));
    memcpy(dst + hdr.off_pos, ctx->pos_arr, (size_t)ctx->n_t_seeds * sizeof(uint32_t));
    if (sz_tcls) {
        if (share_tcls) memcpy(mp + hdr.off_tcls, ctx->t_cls, (size_t)sz_tcls);
        else            memcpy(dst + hdr.off_tcls, ctx->t_cls, (size_t)sz_tcls);
    }
    if (sz_bm)    memcpy(dst + hdr.off_bm,    ctx->csr_bm,   (size_t)sz_bm);
    if (sz_rank)  memcpy(dst + hdr.off_rank,  ctx->csr_rank, (size_t)sz_rank);
    if (sz_coff)  memcpy(dst + hdr.off_coff,  ctx->csr_off,  (size_t)sz_coff);
    if (sz_ryoff) memcpy(dst + hdr.off_ryoff, ctx->ry_off,   (size_t)sz_ryoff);
    if (sz_ag)    memcpy(dst + hdr.off_ag,    ctx->ag_arr,   (size_t)sz_ag);
    memcpy(dst, &hdr, sizeof(hdr));

    if (use_priv_thp) {
        const size_t after_tcls = (size_t)(hdr.use_csr ? hdr.off_bm : (hdr.off_ryoff ? hdr.off_ryoff : hdr.total_bytes));
        if (share_tcls && after_tcls >= (size_t)hdr.off_tcls && after_tcls <= tot) {
            memcpy(mp, dst, (size_t)hdr.off_tcls);
            if (tot > after_tcls) memcpy(mp + after_tcls, dst + after_tcls, tot - after_tcls);
        } else {
            memcpy(mp, dst, tot);
        }
        ((CliShmIdxHdr *)dst)->magic = CLI_SHM_MAGIC;
    }
    __atomic_store_n(&((CliShmIdxHdr *)ext_ptr)->magic, CLI_SHM_MAGIC, __ATOMIC_RELEASE);

    cli_apply_mapped_target(ctx, dst, tot, 1);
    if (share_tcls) {
        ctx->t_cls = (u8 *)(mp + hdr.off_tcls);
    }
    ctx->shm_hit = 0;
}

/* Pack a freshly built private TargetIndex directly into the pre-touched NUMA-local 2 MiB THP
 * arena (`g_priv_thp_ptr`) when external /dev/shm sharing is OFF (zero /dev/shm traffic, zero
 * per-target mmap/munmap page-fault storms, 100% contiguous 2 MiB THP search hot arrays!). */
static void cli_priv_thp_try_pack_and_map(FastCliEngine *ctx, uint32_t t_len) {
    if (!g_priv_thp_ptr || g_priv_thp_cap < sizeof(CliShmIdxHdr)) return;
    uint64_t off = cli_align64_u64(sizeof(CliShmIdxHdr));
    uint64_t sz_pos   = (uint64_t)(ctx->n_t_seeds + 320u) * sizeof(uint32_t);
    uint64_t sz_tcls  = ctx->t_cls_ok ? (uint64_t)((t_len >> 1) + 128u) : 0ULL;
    uint64_t sz_bm    = ctx->use_csr ? (uint64_t)ctx->csr_words * sizeof(uint64_t) : 0ULL;
    uint64_t sz_rank  = ctx->use_csr ? (uint64_t)ctx->csr_words * sizeof(uint32_t) : 0ULL;
    uint64_t sz_coff  = ctx->use_csr ? (uint64_t)(ctx->csr_groups + 2u) * sizeof(uint32_t) : 0ULL;
    uint64_t sz_ryoff = ctx->use_csr ? 0ULL : (uint64_t)(ctx->ry_buckets + 2u) * sizeof(uint32_t);
    uint64_t sz_ag    = ctx->use_csr ? 0ULL : (uint64_t)(ctx->n_t_seeds + 320u) * sizeof(uint16_t);

    CliShmIdxHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic      = CLI_SHM_MAGIC;
    hdr.t_len      = t_len;
    hdr.n_t_seeds  = ctx->n_t_seeds;
    hdr.use_csr    = (uint32_t)ctx->use_csr;
    hdr.csr_words  = ctx->csr_words;
    hdr.csr_groups = ctx->csr_groups;
    hdr.max_ry_tn  = ctx->max_ry_tn;
    hdr.ry_buckets = ctx->ry_buckets;
    hdr.t_cls_ok   = ctx->t_cls_ok;
    hdr.t_has_sent = ctx->t_has_sent;

    hdr.off_pos = off; off = cli_align64_u64(off + sz_pos);
    if (sz_tcls)  { hdr.off_tcls  = off; off = cli_align64_u64(off + sz_tcls); }
    if (sz_bm)    { hdr.off_bm    = off; off = cli_align64_u64(off + sz_bm); }
    if (sz_rank)  { hdr.off_rank  = off; off = cli_align64_u64(off + sz_rank); }
    if (sz_coff)  { hdr.off_coff  = off; off = cli_align64_u64(off + sz_coff); }
    if (sz_ryoff) { hdr.off_ryoff = off; off = cli_align64_u64(off + sz_ryoff); }
    if (sz_ag)    { hdr.off_ag    = off; off = cli_align64_u64(off + sz_ag); }
    hdr.total_bytes = off;

    if (hdr.total_bytes > g_priv_thp_cap) return;

    const size_t tot = (size_t)hdr.total_bytes;
    uint8_t *dst = (uint8_t *)g_priv_thp_ptr;
    memset(dst + (ctx->n_t_seeds * sizeof(uint32_t)) + hdr.off_pos, 0, 320u * sizeof(uint32_t));
    memcpy(dst + hdr.off_pos, ctx->pos_arr, (size_t)ctx->n_t_seeds * sizeof(uint32_t));
    if (sz_tcls)  memcpy(dst + hdr.off_tcls,  ctx->t_cls,    (size_t)sz_tcls);
    if (sz_bm)    memcpy(dst + hdr.off_bm,    ctx->csr_bm,   (size_t)sz_bm);
    if (sz_rank)  memcpy(dst + hdr.off_rank,  ctx->csr_rank, (size_t)sz_rank);
    if (sz_coff)  memcpy(dst + hdr.off_coff,  ctx->csr_off,  (size_t)sz_coff);
    if (sz_ryoff) memcpy(dst + hdr.off_ryoff, ctx->ry_off,   (size_t)sz_ryoff);
    if (sz_ag)    memcpy(dst + hdr.off_ag,    ctx->ag_arr,   (size_t)sz_ag);
    memcpy(dst, &hdr, sizeof(hdr));

    cli_apply_mapped_target(ctx, dst, tot, 1);
    ctx->shm_hit = 0;
}

typedef struct {
    FastCliEngine *ctx;
    const u8      *t_v;
    uint32_t       t_len;
    uint32_t       tot_bits;
    uint32_t       part_shift;
    uint32_t       w_per_p;
    uint64_t      *raw_chunks[CLI_MAX_THREADS];
    uint32_t       chunk_cnt [CLI_MAX_THREADS];
    uint32_t       p_cnt     [CLI_MAX_THREADS][64];
    uint32_t       p_off     [CLI_MAX_THREADS][64];
    uint32_t       part_beg  [65];
    uint32_t       part_G    [64];
    uint32_t       part_gbase[65];
    uint8_t        tcls_ok   [CLI_MAX_THREADS];
    uint8_t        tcls_sent [CLI_MAX_THREADS];
    _Atomic uint32_t next_part;
} MtTargetBuildCtx;

static void cli_mt_build_step1_extract(int tid, int nth, void *arg) {
    MtTargetBuildCtx *b = (MtTargetBuildCtx *)arg;
    FastCliEngine *ctx  = b->ctx;
    const uint32_t t_len = b->t_len;

    // 1. Parallel 4-bit t_cls encoding on 64-base (32-byte) aligned boundaries
    if (ctx->xdrop16_safe) {
        uint32_t b0 = ((uint32_t)(((uint64_t)tid * t_len) / (uint32_t)nth)) & ~63u;
        uint32_t b1 = (tid + 1 == nth) ? t_len : (((uint32_t)(((uint64_t)(tid + 1) * t_len) / (uint32_t)nth)) & ~63u);
        if (b0 < b1) {
            int hs = 0;
            b->tcls_ok  [tid] = (uint8_t)cli_encode_mcls_4b_nozero(ctx->t_cls + (b0 >> 1), b->t_v + b0, b1 - b0, ctx->mcls_t, &hs);
            b->tcls_sent[tid] = (uint8_t)hs;
        } else {
            b->tcls_ok  [tid] = 1u;
            b->tcls_sent[tid] = 0u;
        }
    }

    // 2. Parallel seed extraction + 64-partition coarse key histogram
    uint32_t c_beg = (uint32_t)(((uint64_t)tid * t_len) / (uint32_t)nth);
    uint32_t c_end = (uint32_t)(((uint64_t)(tid + 1) * t_len) / (uint32_t)nth);
    memset(b->p_cnt[tid], 0, sizeof(b->p_cnt[tid]));
    if (c_beg >= c_end) {
        b->chunk_cnt[tid] = 0u;
        return;
    }

    uint32_t max_c = ((c_end - c_beg) / ctx->step) + 128u;
    uint64_t *buf = (uint64_t *)cli_alloc64((size_t)max_c * sizeof(uint64_t));
    uint32_t *tmp_ry = (uint32_t *)cli_alloc64((size_t)(ctx->ry_buckets + 16u) * sizeof(uint32_t));
    uint32_t n = cli_extract_seeds_range(ctx, b->t_v, c_beg, c_end, 0u, ctx->step, buf, tmp_ry);
    free(tmp_ry);

    b->raw_chunks[tid] = buf;
    b->chunk_cnt [tid] = n;

    const uint32_t ag_b = ctx->ag_bits;
    const uint32_t psh  = b->part_shift;
    uint32_t *pc = b->p_cnt[tid];
    for (uint32_t i = 0; i < n; i++) {
        uint64_t pk  = buf[i];
        uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
        pc[k24 >> psh]++;
    }
}

static void cli_mt_build_step2_scatter64(int tid, int nth, void *arg) {
    (void)nth;
    MtTargetBuildCtx *b = (MtTargetBuildCtx *)arg;
    uint32_t n = b->chunk_cnt[tid];
    if (n == 0u) return;

    const uint64_t * restrict src = b->raw_chunks[tid];
    uint64_t * restrict dst       = b->ctx->tmp_pack;
    const uint32_t ag_b           = b->ctx->ag_bits;
    const uint32_t psh            = b->part_shift;
    uint32_t off[64];
    memcpy(off, b->p_off[tid], sizeof(off));

    for (uint32_t i = 0; i < n; i++) {
        uint64_t pk  = src[i];
        uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
        dst[off[k24 >> psh]++] = pk;
    }
    free(b->raw_chunks[tid]);
    b->raw_chunks[tid] = NULL;
}

static void cli_mt_build_step3_bm(int tid, int nth, void *arg) {
    (void)tid; (void)nth;
    MtTargetBuildCtx *b = (MtTargetBuildCtx *)arg;
    FastCliEngine *ctx  = b->ctx;
    const uint64_t * restrict tp = ctx->tmp_pack;
    uint64_t * restrict bm       = ctx->csr_bm;
    const uint32_t ag_b          = ctx->ag_bits;
    const uint32_t w_per_p       = b->w_per_p;

    for (;;) {
        uint32_t p = atomic_fetch_add_explicit(&b->next_part, 1u, memory_order_relaxed);
        if (p >= 64u) break;
        uint32_t w0 = p * w_per_p;
        uint32_t w1 = w0 + w_per_p;
        memset(bm + w0, 0, (size_t)w_per_p * sizeof(uint64_t));

        uint32_t i0 = b->part_beg[p];
        uint32_t i1 = b->part_beg[p + 1u];
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t pk  = tp[i];
            uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
            bm[k24 >> 6] |= 1ULL << (k24 & 63u);
        }
        uint32_t pg = 0u;
        for (uint32_t w = w0; w < w1; w++) {
            pg += (uint32_t)__builtin_popcountll(bm[w]);
        }
        b->part_G[p] = pg;
    }
}

static void cli_mt_build_step4_csr(int tid, int nth, void *arg) {
    (void)tid; (void)nth;
    MtTargetBuildCtx *b = (MtTargetBuildCtx *)arg;
    FastCliEngine *ctx  = b->ctx;
    const uint64_t * restrict tp = ctx->tmp_pack;
    const uint64_t * restrict bm = ctx->csr_bm;
    uint32_t * restrict rnk      = ctx->csr_rank;
    uint32_t * restrict coff     = ctx->csr_off;
    uint32_t * restrict parr     = ctx->pos_arr;
    const uint32_t ag_b          = ctx->ag_bits;
    const uint32_t w_per_p       = b->w_per_p;

    for (;;) {
        uint32_t p = atomic_fetch_add_explicit(&b->next_part, 1u, memory_order_relaxed);
        if (p >= 64u) break;

        uint32_t w0     = p * w_per_p;
        uint32_t w1     = w0 + w_per_p;
        uint32_t g_base = b->part_gbase[p];
        uint32_t pg     = b->part_G[p];

        uint32_t g_run = g_base;
        for (uint32_t w = w0; w < w1; w++) {
            rnk[w] = g_run;
            g_run += (uint32_t)__builtin_popcountll(bm[w]);
        }
        if (pg == 0u) continue;

        memset(coff + g_base, 0, (size_t)pg * sizeof(uint32_t));
        uint32_t i0 = b->part_beg[p];
        uint32_t i1 = b->part_beg[p + 1u];
        for (uint32_t i = i0; i < i1; i++) {
            uint64_t pk  = tp[i];
            uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
            coff[cli_csr_gid(bm, rnk, k24)]++;
        }

        uint32_t pos_cur = i0;
        for (uint32_t g = g_base; g < g_base + pg; g++) {
            uint32_t c = coff[g];
            coff[g] = pos_cur;
            pos_cur += c;
        }

        for (uint32_t i = i1; i > i0; ) {
            --i;
            uint64_t pk  = tp[i];
            uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
            uint32_t gid = cli_csr_gid(bm, rnk, k24);
            parr[coff[gid]++] = (uint32_t)(pk >> 30);
        }

        for (uint32_t g = g_base + pg - 1u; g > g_base; g--) {
            coff[g] = coff[g - 1u];
        }
        coff[g_base] = i0;
    }
}

#ifdef RC_ENABLE_CUDA
#include "rc_cuda_lastz.h"
static void *cli_cuda_warmup_thread_fn(void *arg) {
    (void)arg;
    (void)rc_cuda_get_num_gpus();
    return NULL;
}
#endif

void fast_lastz_cli_build_target(seq *target, control *p) {
    double _tb0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    FastCliEngine *ctx = &g_cli;
    cli_ensure_init(ctx);
    cli_unmap_shm_target(ctx);
    p2_free_target_tiles(ctx);
    p2_free_mt_state(ctx);

#ifdef RC_ENABLE_CUDA
    pthread_t cuda_warm_th;
    int cuda_warm_launched = 0;
    if (target != NULL && target->len >= 65536u) {
        const char *ge = getenv("RABBITLASTZ_GPU");
        if (!ge || ge[0] != '0') {
            if (pthread_create(&cuda_warm_th, NULL, cli_cuda_warmup_thread_fn, NULL) == 0) {
                cuda_warm_launched = 1;
            }
        }
    }
#define CLI_JOIN_CUDA_WARM() do { if (cuda_warm_launched) { pthread_join(cuda_warm_th, NULL); cuda_warm_launched = 0; } } while (0)
#else
#define CLI_JOIN_CUDA_WARM() do {} while (0)
#endif

    if (!parse_seed_masks_and_ranks(p->hitSeed,
                                    &ctx->mask_ry, &ctx->mask_ag,
                                    &ctx->ry_bits, &ctx->ag_bits,
                                    ctx->lz_rank, ctx->rank_to_ag_bit,
                                    ctx->ctl_ry, ctx->ctl_ag,
                                    &ctx->ry_mask4, &ctx->ag_mask4)) {
        ctx->active = 0;
        CLI_JOIN_CUDA_WARM();
        return;
    }

    ctx->seed_len   = (uint32_t)p->hitSeed->length;
    ctx->ry_buckets = 1u << ctx->ry_bits;
    ctx->ag_space   = 1u << ctx->ag_bits;
    ctx->with_trans = (uint32_t)p->hitSeed->withTrans;
    ctx->step       = p->step;
    ctx->active     = 1;

    int has_parts = (target->partition.p != NULL) ||
                    (p->seq2 != NULL && p->seq2->partition.p != NULL);
    build_dynamic_xdrop_lut(ctx, p->maskedScoring, p->xDrop, has_parts);

    uint32_t t_len = target->len;
    if (t_len < ctx->seed_len) {
        ctx->n_t_seeds = 0;
        ctx->t_cls_ok  = 0;
        CLI_JOIN_CUDA_WARM();
        return;
    }

    char shm_dir[384];
    int is_inproc_mem = (target->filename != NULL && strncmp(target->filename, "/@rc_mem_", 9) == 0);
    int use_ext_shm = (g_ext_shm_ptr != NULL && g_ext_shm_cap >= sizeof(CliShmIdxHdr) && g_ext_shm_mode != 0);
    int use_shm = (!use_ext_shm) && (!is_inproc_mem) && (t_len >= (1u << 20)) && cli_shm_get_dir(shm_dir, sizeof(shm_dir));
    uint64_t shm_klo = 0, shm_khi = 0, shm_s0 = 0, shm_s1 = 0, shm_s2 = 0;
    if (use_ext_shm) {
        cli_compute_shm_key(ctx, target->v, t_len, has_parts, p->xDrop,
                            &shm_klo, &shm_khi, &shm_s0, &shm_s1, &shm_s2);
        if (g_ext_shm_mode == 2) {
            if (cli_ext_shm_try_load(ctx, g_ext_shm_ptr, g_ext_shm_cap,
                                     shm_klo, shm_khi, shm_s0, shm_s1, shm_s2, t_len)) {
                CLI_JOIN_CUDA_WARM();
                if (g_cli_prof_on) g_prof_build_s += cli_now_sec() - _tb0;
                return;
            }
        } else if (g_ext_shm_mode == 1) {
            __atomic_store_n(&((CliShmIdxHdr *)g_ext_shm_ptr)->magic, 0ULL, __ATOMIC_RELAXED);
        }
    } else if (use_shm) {
        cli_compute_shm_key(ctx, target->v, t_len, has_parts, p->xDrop,
                            &shm_klo, &shm_khi, &shm_s0, &shm_s1, &shm_s2);
        if (cli_shm_try_load(ctx, shm_dir, shm_klo, shm_khi, shm_s0, shm_s1, shm_s2, t_len)) {
            CLI_JOIN_CUDA_WARM();
            if (g_cli_prof_on) g_prof_build_s += cli_now_sec() - _tb0;
            return;
        }
    }

    uint32_t max_t_seeds = (t_len / ctx->step) + 64u;
    if (max_t_seeds > ctx->seed_cap) {
        uint32_t nc = cli_next_pow2(max_t_seeds);
        free(ctx->tmp_pack);
        ctx->tmp_pack = (uint64_t *)cli_alloc64((size_t)nc * sizeof(uint64_t));
        ctx->seed_cap = nc;
    }

    const uint32_t tot_bits = ctx->ry_bits + ctx->ag_bits;
    int nth = fast_lastz_cli_get_threads();
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;

    // Fast parallel 64-partition L1/L2-resident CSR + 4-bit t_cls builder for >= 1 Mbp targets
    if (nth >= 2 && t_len >= (1u << 20) && tot_bits >= 12u && tot_bits <= 24u) {
        if (ctx->xdrop16_safe) {
            cli_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, (t_len >> 1) + 128u);
            memset(ctx->t_cls + (t_len >> 1), 0, 128u);
        } else {
            ctx->t_cls_ok   = 0;
            ctx->t_has_sent = 0;
        }

        MtTargetBuildCtx bctx;
        memset(&bctx, 0, sizeof(bctx));
        bctx.ctx        = ctx;
        bctx.t_v        = target->v;
        bctx.t_len      = t_len;
        bctx.tot_bits   = tot_bits;
        bctx.part_shift = tot_bits - 6u;
        bctx.w_per_p    = (1u << (tot_bits - 6u)) >> 6;

        cli_pool_parallel_run(cli_mt_build_step1_extract, &bctx, nth);

        if (ctx->xdrop16_safe) {
            int ok = 1, hs = 0;
            for (int t = 0; t < nth; t++) {
                if (!bctx.tcls_ok[t]) ok = 0;
                if (bctx.tcls_sent[t]) hs = 1;
            }
            ctx->t_cls_ok   = ok;
            ctx->t_has_sent = hs;
        }

        uint32_t n_seeds = 0u;
        for (int t = 0; t < nth; t++) n_seeds += bctx.chunk_cnt[t];
        ctx->n_t_seeds = n_seeds;

        if (n_seeds >= ctx->ry_buckets * 32u && bctx.w_per_p >= 1u) {
            uint32_t sum = 0u;
            for (uint32_t p_ix = 0; p_ix < 64u; p_ix++) {
                bctx.part_beg[p_ix] = sum;
                for (int t = 0; t < nth; t++) {
                    bctx.p_off[t][p_ix] = sum;
                    sum += bctx.p_cnt[t][p_ix];
                }
            }
            bctx.part_beg[64] = sum;

            cli_pool_parallel_run(cli_mt_build_step2_scatter64, &bctx, nth);

            if (n_seeds + 320u > ctx->pos_cap) {
                uint32_t nc = cli_next_pow2(n_seeds + 320u);
                free(ctx->pos_arr);
                ctx->pos_arr = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                ctx->pos_cap = nc;
            }
            ctx->use_csr = 1;
            if (ctx->ag_arr)    { free(ctx->ag_arr);    ctx->ag_arr = NULL;    ctx->ag_cap = 0; }
            if (ctx->ag_next32) { free(ctx->ag_next32); ctx->ag_next32 = NULL; ctx->next_cap = 0; }
            if (ctx->hits_a)    { free(ctx->hits_a); free(ctx->hits_b); ctx->hits_a = ctx->hits_b = NULL; ctx->hits_cap = 0; }

            uint32_t n_words = 1u << (tot_bits - 6u);
            ctx->csr_words = n_words;
            if (n_words > ctx->csr_bm_cap) {
                free(ctx->csr_bm);
                ctx->csr_bm = (uint64_t *)cli_alloc64((size_t)n_words * sizeof(uint64_t));
                ctx->csr_bm_cap = n_words;
            }
            if (n_words > ctx->csr_rank_cap) {
                free(ctx->csr_rank);
                ctx->csr_rank = (uint32_t *)cli_alloc64((size_t)n_words * sizeof(uint32_t));
                ctx->csr_rank_cap = n_words;
            }

            atomic_init(&bctx.next_part, 0u);
            cli_pool_parallel_run(cli_mt_build_step3_bm, &bctx, nth);

            uint32_t G = 0u;
            for (uint32_t p_ix = 0; p_ix < 64u; p_ix++) {
                bctx.part_gbase[p_ix] = G;
                G += bctx.part_G[p_ix];
            }
            bctx.part_gbase[64] = G;
            ctx->csr_groups = G;

            if (G + 4u > ctx->csr_off_cap) {
                uint32_t nc = cli_next_pow2(G + 4u);
                free(ctx->csr_off);
                ctx->csr_off = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                ctx->csr_off_cap = nc;
            }

            atomic_init(&bctx.next_part, 0u);
            cli_pool_parallel_run(cli_mt_build_step4_csr, &bctx, nth);
            ctx->csr_off[0] = 0u;
            ctx->csr_off[G] = n_seeds;

            if (ctx->seed_cap > 262144u) {
                free(ctx->tmp_pack);
                ctx->tmp_pack = NULL;
                ctx->seed_cap = 0;
            }
            if (use_ext_shm && g_ext_shm_mode == 1 && ctx->n_t_seeds > 0u) {
                cli_ext_shm_try_save_and_map(ctx, g_ext_shm_ptr, g_ext_shm_cap,
                                             shm_klo, shm_khi, shm_s0, shm_s1, shm_s2, t_len);
            } else if (use_shm && ctx->n_t_seeds > 0u) {
                cli_shm_try_save_and_map(ctx, shm_dir, shm_klo, shm_khi, shm_s0, shm_s1, shm_s2, t_len);
            } else if (g_priv_thp_ptr != NULL && ctx->n_t_seeds > 0u) {
                cli_priv_thp_try_pack_and_map(ctx, t_len);
            }
            CLI_JOIN_CUDA_WARM();
            if (g_cli_prof_on) g_prof_build_s += cli_now_sec() - _tb0;
            return;
        }
        for (int t = 0; t < nth; t++) {
            free(bctx.raw_chunks[t]);
            bctx.raw_chunks[t] = NULL;
        }
    }

    uint32_t n_seeds = cli_extract_seeds_range(ctx, target->v, 0u, t_len, 0u, ctx->step, ctx->tmp_pack, ctx->ry_cur);
    ctx->n_t_seeds = n_seeds;
    if (n_seeds == 0u) {
        ctx->t_cls_ok = 0;
        if (ctx->seed_cap > 262144u) { free(ctx->tmp_pack); ctx->tmp_pack = NULL; ctx->seed_cap = 0; }
        CLI_JOIN_CUDA_WARM();
        return;
    }

    if (n_seeds + 320u > ctx->pos_cap) {
        uint32_t nc = cli_next_pow2(n_seeds + 320u);
        free(ctx->pos_arr);
        ctx->pos_arr = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->pos_cap = nc;
    }

    ctx->use_csr = (tot_bits <= 24u && n_seeds >= ctx->ry_buckets * 32u) ? 1 : 0;

    if (ctx->use_csr) {
        // Free RY-bucket auxiliary arrays if left over from an earlier target
        if (ctx->ag_arr)    { free(ctx->ag_arr);    ctx->ag_arr = NULL;    ctx->ag_cap = 0; }
        if (ctx->ag_next32) { free(ctx->ag_next32); ctx->ag_next32 = NULL; ctx->next_cap = 0; }
        if (ctx->hits_a)    { free(ctx->hits_a); free(ctx->hits_b); ctx->hits_a = ctx->hits_b = NULL; ctx->hits_cap = 0; }

        uint32_t n_slots = 1u << tot_bits;
        uint32_t n_words = (n_slots + 63u) >> 6;
        ctx->csr_words = n_words;
        if (n_words > ctx->csr_bm_cap) {
            free(ctx->csr_bm);
            ctx->csr_bm = (uint64_t *)cli_alloc64((size_t)n_words * sizeof(uint64_t));
            ctx->csr_bm_cap = n_words;
        }
        if (n_words > ctx->csr_rank_cap) {
            free(ctx->csr_rank);
            ctx->csr_rank = (uint32_t *)cli_alloc64((size_t)n_words * sizeof(uint32_t));
            ctx->csr_rank_cap = n_words;
        }
        memset(ctx->csr_bm, 0, (size_t)n_words * sizeof(uint64_t));

        const uint32_t ag_b = ctx->ag_bits;
        uint64_t * restrict bm = ctx->csr_bm;
        const uint64_t * restrict tp = ctx->tmp_pack;

        // Pass 1: mark present (ry, ag) keys in 2 MiB L3-resident bitmap
        for (uint32_t i = 0; i < n_seeds; i++) {
            uint64_t pk = tp[i];
            uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
            bm[k24 >> 6] |= 1ULL << (k24 & 63u);
        }

        // Prefix popcount rank table
        uint32_t G = 0;
        uint32_t * restrict rnk = ctx->csr_rank;
        for (uint32_t w = 0; w < n_words; w++) {
            rnk[w] = G;
            G += (uint32_t)__builtin_popcountll(bm[w]);
        }
        ctx->csr_groups = G;

        if (G + 4u > ctx->csr_off_cap) {
            uint32_t nc = cli_next_pow2(G + 4u);
            free(ctx->csr_off);
            ctx->csr_off = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
            ctx->csr_off_cap = nc;
        }
        uint32_t * restrict coff = ctx->csr_off;
        memset(coff, 0, (size_t)(G + 2u) * sizeof(uint32_t));

        // Pass 2: count occurrences per present (ry, ag) group
        for (uint32_t i = 0; i < n_seeds; i++) {
            uint64_t pk = tp[i];
            uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
            coff[cli_csr_gid(bm, rnk, k24) + 1u]++;
        }
        for (uint32_t g = 1u; g <= G; g++) coff[g] += coff[g - 1u];

        // Pass 3: scatter pos1 in reverse scan order -> strictly descending pos1 per (ry, ag)!
        uint32_t * restrict parr = ctx->pos_arr;
        for (int32_t i = (int32_t)n_seeds - 1; i >= 0; i--) {
            uint64_t pk = tp[i];
            uint32_t k24 = (((uint32_t)((pk >> 15) & 0x7FFFu)) << ag_b) | (uint32_t)(pk & 0x7FFFu);
            uint32_t gid = cli_csr_gid(bm, rnk, k24);
            parr[coff[gid]++] = (uint32_t)(pk >> 30);
        }
        for (uint32_t g = G; g > 0u; g--) coff[g] = coff[g - 1u];
        coff[0] = 0u;
    } else {
        if (n_seeds + 320u > ctx->ag_cap) {
            uint32_t nc = cli_next_pow2(n_seeds + 320u);
            free(ctx->ag_arr);
            ctx->ag_arr = (uint16_t *)cli_alloc64((size_t)nc * sizeof(uint16_t));
            ctx->ag_cap = nc;
        }
        cli_scatter_split(ctx->tmp_pack, n_seeds, ctx->ry_buckets,
                          ctx->ry_off, ctx->ry_cur, ctx->ag_arr, ctx->pos_arr, 1);
        for (uint32_t i = 0; i < 256u; i++) ctx->ag_arr[n_seeds + i] = 0xFFFFu;

        uint32_t max_tn = 0;
        for (uint32_t b = 0; b < ctx->ry_buckets; b++) {
            uint32_t tn = ctx->ry_off[b + 1u] - ctx->ry_off[b];
            if (tn > max_tn) max_tn = tn;
        }
        ctx->max_ry_tn = max_tn;
        if (max_tn + 64u > ctx->next_cap) {
            uint32_t nc = cli_next_pow2(max_tn + 64u);
            free(ctx->ag_next32);
            ctx->ag_next32 = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
            ctx->next_cap  = nc;
        }
    }

    // Immediately release temporary 8B/seed extraction buffer on large targets to save 64 MB - 2 GB RSS!
    if (ctx->seed_cap > 262144u) {
        free(ctx->tmp_pack);
        ctx->tmp_pack = NULL;
        ctx->seed_cap = 0;
    }

    if (ctx->xdrop16_safe) {
        cli_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, (t_len >> 1) + 128u);
        ctx->t_cls_ok = cli_encode_mcls_4b(ctx->t_cls, target->v, t_len, ctx->mcls_t, &ctx->t_has_sent);
    } else {
        ctx->t_cls_ok = 0;
        ctx->t_has_sent = 0;
    }
    if (use_ext_shm && g_ext_shm_mode == 1 && ctx->n_t_seeds > 0u) {
        cli_ext_shm_try_save_and_map(ctx, g_ext_shm_ptr, g_ext_shm_cap,
                                     shm_klo, shm_khi, shm_s0, shm_s1, shm_s2, t_len);
    } else if (use_shm && ctx->n_t_seeds > 0u) {
        cli_shm_try_save_and_map(ctx, shm_dir, shm_klo, shm_khi, shm_s0, shm_s1, shm_s2, t_len);
    } else if (g_priv_thp_ptr != NULL && ctx->n_t_seeds > 0u) {
        cli_priv_thp_try_pack_and_map(ctx, t_len);
    }
    CLI_JOIN_CUDA_WARM();
#undef CLI_JOIN_CUDA_WARM
    if (g_cli_prof_on) g_prof_build_s += cli_now_sec() - _tb0;
}

static inline void cli_reset_diag_hash(FastCliEngine *ctx) {
    ctx->cur_epoch++;
    if (__builtin_expect(ctx->cur_epoch == 0u, 0)) {
        memset(ctx->diag_tab, 0, CLI_DIAG_HASH_SIZE * sizeof(uint64_t));
        ctx->cur_epoch = 1u;
    }
}

#if defined(__AVX512BW__)
static inline void cli_hsum_pair_epi16_512(__m512i va, __m512i vb, const __m512i ones, int32_t *out_a, int32_t *out_b) {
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

static inline void cli_hsum_pair_epi32_256(__m256i a2, __m256i b2, int32_t *out_a, int32_t *out_b) {
    __m128i a1 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i b1 = _mm_add_epi32(_mm256_castsi256_si128(b2), _mm256_extracti128_si256(b2, 1));
    __m128i s1 = _mm_add_epi32(_mm_unpacklo_epi64(a1, b1), _mm_unpackhi_epi64(a1, b1));
    __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1));
    *out_a = _mm_cvtsi128_si32(s2);
    *out_b = _mm_extract_epi32(s2, 2);
}
#endif

static inline int cli_eval_hsp_candidate(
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

static __attribute__((noinline)) void cli_finalize_hsp_candidate(
    const u8 *t_v, const u8 *q_v,
    uint32_t pos1, uint32_t pos2, int32_t diag,
    uint32_t stop_l_pos, uint32_t stop_r_pos,
    hitprocinfo *hp
) {
    uint32_t hsp_pos1, hsp_pos2, hsp_len;
    score similarity;
    if (!cli_eval_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos,
                                hp, &hsp_pos1, &hsp_pos2, &hsp_len, &similarity))
        return;

    if (hp->anchors != NULL && *(hp->anchors) != NULL) {
        (*(hp->anchors))->haveScores = true;
    }
    (*hp->reporter)(hp->reporterInfo, hsp_pos1, hsp_pos2, hsp_len, similarity);
}

static __attribute__((noinline)) void cli_process_seed_hit_scalar(
    FastCliEngine *ctx,
    const u8 *t_v, uint32_t t_len,
    const u8 *q_v, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    hitprocinfo *hp
) {
    int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
    uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;
    uint32_t ep    = ctx->cur_epoch;

    uint64_t entry = ctx->diag_tab[hDiag];
    uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
    if (oldDiagEnd > pos2 - ctx->seed_len) return;

    const score xDrop = hp->xDrop;
    const scorerow *sub = hp->scoring->sub;
    int32_t block2 = (int32_t)oldDiagEnd;
    uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
    int32_t rlim = (int32_t)q_len + diag;
    uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;

    score rightScore = 0, runScore = 0;
    const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *s1_end = t_v + stop_r_pos;
    while (s1 < s1_end && runScore >= rightScore - xDrop) {
        runScore += sub[*s1++][*s2++];
        if (runScore > rightScore) rightScore = runScore;
    }
    uint32_t rightScanned = (uint32_t)(s1 - (t_v + pos1));
    uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
    if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
        ctx->diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
    }
    score need_left = hp->hspThreshold.s - rightScore;
    if (need_left <= 0) {
        cli_finalize_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos, hp);
        return;
    }
    score lrun = 0, lbest = 0;
    const u8 *l1 = t_v + pos1, *l2 = q_v + pos2, *l1_stop = t_v + stop_l_pos;
    while (l1 > l1_stop && lrun >= lbest - xDrop) {
        lrun += sub[*--l1][*--l2];
        if (lrun > lbest) {
            lbest = lrun;
            if (lbest >= need_left) {
                cli_finalize_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos, hp);
                return;
            }
        }
    }
}

// Exact scalar X-drop evaluation for the <0.001% of hits touching CLS_SENTINEL (e.g. IUPAC R/Y/S/W or X).
static __attribute__((noinline)) int cli_sentinel_hit_exact(
    uint64_t * restrict diag_tab, uint32_t ep,
    const u8 * restrict t_v, const u8 * restrict q_v,
    const scorerow * restrict sub,
    uint32_t pos1, uint32_t pos2, int32_t diag, uint32_t hDiag,
    uint64_t entry, uint32_t oldDiagEnd,
    uint32_t stop_l_pos, uint32_t stop_r_pos,
    score xDrop, score hsp_s
) {
    score rightScore = 0, runScore = 0;
    const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *s1_end = t_v + stop_r_pos;
    while (s1 < s1_end && runScore >= rightScore - xDrop) {
        runScore += sub[*s1++][*s2++];
        if (runScore > rightScore) rightScore = runScore;
    }
    uint32_t rightScanned = (uint32_t)(s1 - (t_v + pos1));
    uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
    if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
        diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
    }
    score need_left = hsp_s - rightScore;
    if (need_left <= 0) return 1;
    score lrun = 0, lbest = 0;
    const u8 *l1 = t_v + pos1, *l2 = q_v + pos2, *l1_stop = t_v + stop_l_pos;
    while (l1 > l1_stop && lrun >= lbest - xDrop) {
        lrun += sub[*--l1][*--l2];
        if (lrun > lbest) {
            lbest = lrun;
            if (lbest >= need_left) return 1;
        }
    }
    return 0;
}

static inline uint8_t cli_tcls4_scalar(const u8 * restrict t_cls4, uint32_t idx) {
    return (uint8_t)((((uint32_t)t_cls4[idx >> 1] >> ((idx & 1u) << 2)) & 0x0Fu) << 3);
}

static __attribute__((noinline)) void cli_stats_reset_tls_epoch(CliG0StatsTls *st, uint32_t ep) {
    if (!st->shadow_diag_end) {
        st->shadow_diag_end = (uint32_t *)calloc(CLI_DIAG_HASH_SIZE, sizeof(uint32_t));
        st->max_reach       = (uint32_t *)calloc(CLI_DIAG_HASH_SIZE, sizeof(uint32_t));
        st->reach_owner_cnt = (uint8_t  *)calloc(CLI_DIAG_HASH_SIZE, sizeof(uint8_t));
        st->w64_reach       = (uint32_t *)calloc(CLI_DIAG_HASH_SIZE, sizeof(uint32_t));
        st->w64_owner_cnt   = (uint8_t  *)calloc(CLI_DIAG_HASH_SIZE, sizeof(uint8_t));
        st->w128_reach      = (uint32_t *)calloc(CLI_DIAG_HASH_SIZE, sizeof(uint32_t));
        st->w128_owner_cnt  = (uint8_t  *)calloc(CLI_DIAG_HASH_SIZE, sizeof(uint8_t));
    } else {
        memset(st->shadow_diag_end, 0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
        memset(st->max_reach,       0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
        memset(st->reach_owner_cnt, 0, CLI_DIAG_HASH_SIZE * sizeof(uint8_t));
        memset(st->w64_reach,       0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
        memset(st->w64_owner_cnt,   0, CLI_DIAG_HASH_SIZE * sizeof(uint8_t));
        memset(st->w128_reach,      0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
        memset(st->w128_owner_cnt,  0, CLI_DIAG_HASH_SIZE * sizeof(uint8_t));
    }
    st->epoch = ep;
}

static inline int cli_stats_vnni64_ub_scalar(
    const u8 * restrict t_cls, uint32_t pos1,
    const u8 * restrict q_cls, uint32_t pos2,
    const int8_t * restrict msub8,
    score xDrop, int32_t max_3sub,
    int32_t *out_ub
) {
    if (!t_cls || !q_cls) return 0;
    int32_t blk[16];
    for (uint32_t b = 0; b < 16u; b++) {
        int32_t s4 = 0;
        for (uint32_t j = 0; j < 4u; j++) {
            uint32_t off = (b << 2) + j + 1u; // reverse blocks: b=0 covers [pos-4..pos-1]
            int8_t sv = msub8[cli_tcls4_scalar(t_cls, pos1 - off) | q_cls[pos2 - off]];
            if (sv == (int8_t)-128) return 0;
            s4 += (int32_t)sv;
        }
        blk[b] = s4;
    }
    int32_t run = 0, lb = 0;
    for (uint32_t b = 0; b < 16u; b++) {
        run += blk[b];
        if (run > lb) lb = run;
        if (run < lb - (int32_t)xDrop) {
            *out_ub = lb + max_3sub;
            return 1;
        }
    }
    return 0;
}

// Scalar mirror of P1-5 Exact 4-Prefix VNNI funnel for RABBITLASTZ_STATS=1 telemetry:
// Returns: -2 = Stage 0 (hard-stop length * max_sub) reject,
//           0 = Stage A (+0 slack coarse) reject,
//           1 = Stage B (intra-block exact) reject,
//           2 = survived past 64 bp (needs >64bp scan),
//           3 = emitted within 64 bp,
//          -1 = -128 sentinel fallback to v_lp0.
static inline int cli_stats_p15_exact4_scalar(
    const u8 * restrict t_cls, uint32_t pos1,
    const u8 * restrict q_cls, uint32_t pos2,
    const int8_t * restrict msub8,
    int hard_stop_exact, int32_t max_sub,
    score xDrop, score need_left
) {
    if (!t_cls || !q_cls) return -1;
    uint32_t u_stop = 64u;
    for (uint32_t u = 0; u < 64u; u++) {
        int8_t sv = msub8[cli_tcls4_scalar(t_cls, pos1 - 1u - u) | q_cls[pos2 - 1u - u]];
        if (sv == (int8_t)-128) {
            if (!hard_stop_exact) return -1;
            u_stop = u;
            break;
        }
    }
    if (u_stop < 64u && (int64_t)u_stop * (int64_t)max_sub < (int64_t)need_left) {
        return -2;
    }
    uint32_t hd_bit = (1u << (u_stop >> 2)) & 0xFFFFu;
    uint32_t hd_rem = u_stop & 3u;
    int32_t p1[16], p2[16], p3[16], p4[16];
    for (uint32_t b = 0; b < 16u; b++) {
        int32_t e[4];
        for (uint32_t j = 0; j < 4u; j++) {
            uint32_t u = (b << 2) + j;
            if (u >= u_stop) {
                e[j] = 0;
            } else {
                e[j] = (int32_t)msub8[cli_tcls4_scalar(t_cls, pos1 - 1u - u) | q_cls[pos2 - 1u - u]];
            }
        }
        p1[b] = e[0];
        p2[b] = e[0] + e[1];
        p3[b] = e[0] + e[1] + e[2];
        p4[b] = e[0] + e[1] + e[2] + e[3];
    }
    int32_t s[16], sp[16], mp[16];
    int32_t cur_s = 0, cur_m = 0;
    uint32_t drc = hd_bit, ltn = 0u;
    for (uint32_t b = 0; b < 16u; b++) {
        sp[b] = cur_s;
        cur_s += p4[b];
        s[b] = cur_s;
        int32_t pm = 0;
        if (p1[b] > pm) pm = p1[b];
        if (p2[b] > pm) pm = p2[b];
        if (p3[b] > pm) pm = p3[b];
        if (p4[b] > pm) pm = p4[b];
        int32_t mb = sp[b] + pm;
        if (mb > cur_m) cur_m = mb;
        mp[b] = cur_m;
        if (s[b] < mp[b] - (int32_t)xDrop) drc |= (1u << b);
        if (mp[b] < (int32_t)need_left)    ltn |= (1u << b);
    }
    if (((drc & (0u - drc)) & ltn) != 0u) return 0; // Stage A +0-slack coarse reject
    for (uint32_t b = 0; b < 16u; b++) {
        uint32_t bk = 1u << b;
        int32_t mprev = (b == 0u) ? 0 : mp[b - 1u];
        int32_t s0 = sp[b] + p1[b], b0 = (s0 > mprev) ? s0 : mprev;
        if (s0 < b0 - (int32_t)xDrop || ((hd_bit & bk) && hd_rem == 0u)) return (b0 >= (int32_t)need_left) ? 3 : 1;
        int32_t s1 = sp[b] + p2[b], b1 = (s1 > b0)    ? s1 : b0;
        if (s1 < b1 - (int32_t)xDrop || ((hd_bit & bk) && hd_rem == 1u)) return (b1 >= (int32_t)need_left) ? 3 : 1;
        int32_t s2 = sp[b] + p3[b], b2 = (s2 > b1)    ? s2 : b1;
        if (s2 < b2 - (int32_t)xDrop || ((hd_bit & bk) && hd_rem == 2u)) return (b2 >= (int32_t)need_left) ? 3 : 1;
        if (s[b] < mp[b] - (int32_t)xDrop || (drc & bk)) return (mp[b] >= (int32_t)need_left) ? 3 : 1;
    }
    return (mp[15] >= (int32_t)need_left) ? 3 : 2;
}

static __attribute__((noinline)) void cli_stats_observe_hits(
    int tid, uint32_t ep, uint32_t seed_len,
    const hitprocinfo *hp, int32_t max_sub, int xdrop8_safe, const int8_t * restrict msub8,
    const u8 * restrict t_v, const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_v, const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base, const CliPackedHit * restrict sorted, uint32_t n_hits
) {
    if (n_hits == 0u || tid < 0 || tid >= CLI_MAX_THREADS) return;
    CliG0StatsTls *st = &g_cli_stats_tls[tid];
    if (st->epoch != ep) cli_stats_reset_tls_epoch(st, ep);

    const score xDrop = hp->xDrop;
    const score hsp_s = hp->hspThreshold.s;
    const scorerow *sub = hp->scoring->sub;
    const int32_t max_3sub = 3 * max_sub;

    for (uint32_t h = 0; h < n_hits; h++) {
        uint32_t pos1  = sorted[h].pos1;
        uint32_t pos2  = pos2_base + (sorted[h].key >> 4);
        int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;

        st->total_hits++;

        int32_t  rlim       = (int32_t)q_len + diag;
        uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
        uint32_t max_right  = stop_r_pos - pos1;

        // 1. Order-independent exact right scan (Lemma A)
        score rightScore = 0, rrun = 0;
        uint32_t rightLen = 0;
        const u8 *rs1 = t_v + pos1, *rs2 = q_v + pos2, *rs1_end = t_v + stop_r_pos;
        while (rs1 < rs1_end && rrun >= rightScore - xDrop) {
            rrun += sub[*rs1++][*rs2++];
            if (rrun > rightScore) {
                rightScore = rrun;
                rightLen   = (uint32_t)(rs1 - (t_v + pos1));
            }
        }
        uint32_t rightScanned = (uint32_t)(rs1 - (t_v + pos1));

        // 2. Exact bidirectional N1 interaction count in hDiag bucket
        uint32_t reach = pos2 + rightScanned + seed_len;
        if (pos2 < st->max_reach[hDiag]) {
            st->n1_backward++;
            st->n1_bidir += 1ULL + (uint64_t)(1u - st->reach_owner_cnt[hDiag]);
            st->reach_owner_cnt[hDiag] = 1u;
            if (reach > st->max_reach[hDiag]) st->max_reach[hDiag] = reach;
        } else {
            st->max_reach[hDiag]       = reach;
            st->reach_owner_cnt[hDiag] = 0u;
        }

        uint32_t r64 = pos2 + 64u;
        if (pos2 < st->w64_reach[hDiag]) {
            st->n1_w64_bidir += 1ULL + (uint64_t)(1u - st->w64_owner_cnt[hDiag]);
            st->w64_owner_cnt[hDiag] = 1u;
            if (r64 > st->w64_reach[hDiag]) st->w64_reach[hDiag] = r64;
        } else {
            st->w64_reach[hDiag]     = r64;
            st->w64_owner_cnt[hDiag] = 0u;
        }

        uint32_t r128 = pos2 + 128u;
        if (pos2 < st->w128_reach[hDiag]) {
            st->n1_w128_bidir += 1ULL + (uint64_t)(1u - st->w128_owner_cnt[hDiag]);
            st->w128_owner_cnt[hDiag] = 1u;
            if (r128 > st->w128_reach[hDiag]) st->w128_reach[hDiag] = r128;
        } else {
            st->w128_reach[hDiag]     = r128;
            st->w128_owner_cnt[hDiag] = 0u;
        }

        // 3. Unclipped left upper-bound & unclipped HSP yield (for P2 Corollary & N3 diag_tab dependency)
        score need_left = hsp_s - rightScore;
        uint32_t unclip_stop_l = (diag > 0) ? (uint32_t)diag : 0u; // pos2 >= 0 => p1 >= max(0, diag)
        uint32_t unclip_max_left = pos1 - unclip_stop_l;
        int unclip_pass_ub = 1;
        if (need_left > 0) {
            if (max_right >= 32u && unclip_max_left >= 64u && xdrop8_safe) {
                int32_t ub_u = 0;
                if (cli_stats_vnni64_ub_scalar(t_cls, pos1, q_cls, pos2, msub8, xDrop, max_3sub, &ub_u) &&
                    ub_u < (int32_t)need_left) {
                    unclip_pass_ub = 0;
                }
            } else if ((int64_t)unclip_max_left * (int64_t)max_sub < (int64_t)need_left) {
                unclip_pass_ub = 0;
            }
        }
        score unclip_lscore = 0;
        uint32_t unclip_llen = 0;
        int unclip_have_exact = 0;
        if (unclip_pass_ub) {
            st->unclipped_ub_cands++;
            score lrun = 0;
            const u8 *ls1 = t_v + pos1, *ls2 = q_v + pos2, *ls_stop = t_v + unclip_stop_l;
            while (ls1 > ls_stop && lrun >= unclip_lscore - xDrop) {
                lrun += sub[*--ls1][*--ls2];
                if (lrun > unclip_lscore) {
                    unclip_lscore = lrun;
                    unclip_llen   = (uint32_t)((t_v + pos1) - ls1);
                }
            }
            unclip_have_exact = 1;
            score usim = unclip_lscore + rightScore;
            if (usim >= hsp_s) {
                int uok = 1;
                if (hp->entropicHsp && usim >= hp->hspZeroThreshold && usim <= 3 * hsp_s) {
                    uint32_t uhp1 = pos1 + rightLen, uhp2 = (uint32_t)((int32_t)uhp1 - diag);
                    uint32_t uhln = unclip_llen + rightLen;
                    double q = entropy((u8 *)(t_v + uhp1 - uhln), (u8 *)(q_v + uhp2 - uhln), (int)uhln);
                    if ((score)(usim * q) < hsp_s) uok = 0;
                }
                if (uok) st->unclipped_would_be_hsps++;
            }
        }

        // 4. Exact v5 diag_tab state machine + N2 + N3
        uint32_t oldDiagEnd = st->shadow_diag_end[hDiag];
        if (oldDiagEnd > pos2 - seed_len) {
            st->skipped_by_diag++;
            continue;
        }
        st->evaluated_hits++;

        uint32_t extent = pos2 + rightScanned;
        if (extent > oldDiagEnd) st->shadow_diag_end[hDiag] = extent;

        int32_t  block2     = (int32_t)oldDiagEnd;
        uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
        uint32_t max_left   = pos1 - stop_l_pos;

        if (need_left <= 0)         st->need_left_hist[0]++;
        else if (need_left <= 500)  st->need_left_hist[1]++;
        else if (need_left <= 1000) st->need_left_hist[2]++;
        else if (need_left <= 1500) st->need_left_hist[3]++;
        else                        st->need_left_hist[4]++;

        if (need_left <= 0) {
            st->right_ge_hsp++;
        } else if (max_right >= 32u && max_left >= 64u) {
            if (xdrop8_safe) {
                const int hs_exact = (xdrop8_safe == 2) && !(g_cli.t_has_sent | g_cli.q_has_sent);
                int p15r = cli_stats_p15_exact4_scalar(t_cls, pos1, q_cls, pos2, msub8, hs_exact, max_sub, xDrop, need_left);
                if (p15r == -2)     st->p15_stage_0_rejected++;
                else if (p15r == 0) st->p15_stage_a_rejected++;
                else if (p15r == 1) st->p15_stage_b_rejected++;
                else if (p15r == 2) st->p15_past64++;
                else if (p15r < 0)  st->p15_vlp0_fallback++;

                int32_t vub = 0;
                if (cli_stats_vnni64_ub_scalar(t_cls, pos1, q_cls, pos2, msub8, xDrop, max_3sub, &vub) &&
                    vub < (int32_t)need_left) {
                    st->vnni64_rejected++;
                    continue;
                }
            } else {
                st->p15_vlp0_fallback++;
            }
            st->exact_left_entered++;
        } else {
            if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) {
                st->short_maxleft_rejected++;
                continue;
            }
            st->exact_left_entered++;
        }

        // Exact clipped left scan up to stop_l_pos
        score clip_lscore = 0, clrun = 0;
        uint32_t clip_llen = 0, first_pass_sc = 0;
        const u8 *cs1 = t_v + pos1, *cs2 = q_v + pos2, *cs_stop = t_v + stop_l_pos;
        while (cs1 > cs_stop && clrun >= clip_lscore - xDrop) {
            clrun += sub[*--cs1][*--cs2];
            if (clrun > clip_lscore) {
                clip_lscore = clrun;
                clip_llen   = (uint32_t)((t_v + pos1) - cs1);
                if (first_pass_sc == 0u && need_left > 0 && clip_lscore >= need_left) {
                    first_pass_sc = clip_llen;
                }
            }
        }
        uint32_t lscanned = (uint32_t)((t_v + pos1) - cs1);
        uint32_t simd_sc  = (first_pass_sc > 0u) ? first_pass_sc : lscanned;
        if (need_left > 0 && max_right >= 32u && max_left >= 64u) {
            if (simd_sc > 32u) st->exact_left_past32++;
            if (simd_sc > 64u) st->exact_left_past64++;
        }

        score csim = clip_lscore + rightScore;
        if (csim >= hsp_s) {
            int cok = 1;
            if (hp->entropicHsp && csim >= hp->hspZeroThreshold && csim <= 3 * hsp_s) {
                uint32_t chp1 = pos1 + rightLen, chp2 = (uint32_t)((int32_t)chp1 - diag);
                uint32_t chln = clip_llen + rightLen;
                double q = entropy((u8 *)(t_v + chp1 - chln), (u8 *)(q_v + chp2 - chln), (int)chln);
                if ((score)(csim * q) < hsp_s) cok = 0;
            }
            if (cok) {
                st->emitted_hsps++;
                if (!unclip_have_exact) {
                    score lrun = 0;
                    const u8 *ls1 = t_v + pos1, *ls2 = q_v + pos2, *ls_stop = t_v + unclip_stop_l;
                    while (ls1 > ls_stop && lrun >= unclip_lscore - xDrop) {
                        lrun += sub[*--ls1][*--ls2];
                        if (lrun > unclip_lscore) {
                            unclip_lscore = lrun;
                            unclip_llen   = (uint32_t)((t_v + pos1) - ls1);
                        }
                    }
                }
                if (clip_llen != unclip_llen || clip_lscore != unclip_lscore) {
                    st->emitted_hsps_clamped_by_diag++;
                }
            }
        }
    }
}

__attribute__((destructor))
static void cli_stats_report_dtor(void) {
    if (!g_cli_stats_on) return;
    g_cli_stats_on = 0;
    CliG0StatsTls tot;
    memset(&tot, 0, sizeof(tot));
    for (int t = 0; t < CLI_MAX_THREADS; t++) {
        CliG0StatsTls *s = &g_cli_stats_tls[t];
        tot.total_hits                   += s->total_hits;
        tot.skipped_by_diag              += s->skipped_by_diag;
        tot.evaluated_hits               += s->evaluated_hits;
        tot.n1_bidir                     += s->n1_bidir;
        tot.n1_backward                  += s->n1_backward;
        tot.n1_w64_bidir                 += s->n1_w64_bidir;
        tot.n1_w128_bidir                += s->n1_w128_bidir;
        tot.right_ge_hsp                 += s->right_ge_hsp;
        tot.vnni64_rejected              += s->vnni64_rejected;
        tot.short_maxleft_rejected       += s->short_maxleft_rejected;
        tot.exact_left_entered           += s->exact_left_entered;
        tot.exact_left_past32            += s->exact_left_past32;
        tot.exact_left_past64            += s->exact_left_past64;
        tot.unclipped_ub_cands           += s->unclipped_ub_cands;
        tot.emitted_hsps                 += s->emitted_hsps;
        tot.emitted_hsps_clamped_by_diag += s->emitted_hsps_clamped_by_diag;
        tot.unclipped_would_be_hsps      += s->unclipped_would_be_hsps;
        tot.p15_stage_0_rejected         += s->p15_stage_0_rejected;
        tot.p15_stage_a_rejected         += s->p15_stage_a_rejected;
        tot.p15_stage_b_rejected         += s->p15_stage_b_rejected;
        tot.p15_past64                   += s->p15_past64;
        tot.p15_vlp0_fallback            += s->p15_vlp0_fallback;
        for (int b = 0; b < 5; b++) tot.need_left_hist[b] += s->need_left_hist[b];
        free(s->shadow_diag_end); s->shadow_diag_end = NULL;
        free(s->max_reach);       s->max_reach       = NULL;
        free(s->reach_owner_cnt); s->reach_owner_cnt = NULL;
        free(s->w64_reach);       s->w64_reach       = NULL;
        free(s->w64_owner_cnt);   s->w64_owner_cnt   = NULL;
        free(s->w128_reach);      s->w128_reach      = NULL;
        free(s->w128_owner_cnt);  s->w128_owner_cnt  = NULL;
        s->epoch = 0;
    }
    double denom = (tot.total_hits > 0ULL) ? (double)tot.total_hits : 1.0;
    double evald = (tot.evaluated_hits > 0ULL) ? (double)tot.evaluated_hits : 1.0;
    double hspd  = (tot.emitted_hsps > 0ULL) ? (double)tot.emitted_hsps : 1.0;
    double uhspd = (tot.unclipped_would_be_hsps > 0ULL) ? (double)tot.unclipped_would_be_hsps : 1.0;
    uint64_t n2_num = tot.right_ge_hsp + tot.exact_left_entered;
    uint64_t diag_suppressed = (tot.unclipped_would_be_hsps >= tot.emitted_hsps)
                               ? (tot.unclipped_would_be_hsps - tot.emitted_hsps) : 0ULL;
    fprintf(stderr,
        "[M::rabbitlastz_g0_stats] {"
        "\"total_hits\":%llu,"
        "\"skipped_by_diag\":%llu,"
        "\"evaluated_hits\":%llu,"
        "\"N1_interact_bidir\":%llu,\"N1_rate\":%.8f,"
        "\"N1_interact_backward\":%llu,\"N1_backward_rate\":%.8f,"
        "\"N1_w64_bidir\":%llu,\"N1_w64_rate\":%.8f,"
        "\"N1_w128_bidir\":%llu,\"N1_w128_rate\":%.8f,"
        "\"N2_cand_hits\":%llu,\"N2_rate_of_total\":%.8f,\"N2_rate_of_eval\":%.8f,"
        "\"right_ge_hsp\":%llu,\"vnni64_rejected\":%llu,\"short_maxleft_rejected\":%llu,"
        "\"exact_left_entered\":%llu,\"exact_left_past32\":%llu,\"exact_left_past64\":%llu,"
        "\"unclipped_ub_cands\":%llu,\"unclipped_ub_rate\":%.8f,"
        "\"N3_emitted_hsps\":%llu,\"N3_rate\":%.10f,"
        "\"N3_clamped_by_diag\":%llu,\"N3_clamped_frac_of_hsps\":%.8f,"
        "\"unclipped_would_be_hsps\":%llu,\"diag_suppressed_hsps\":%llu,\"N3_diag_dedup_frac\":%.8f,"
        "\"p15_stage0_rejected\":%llu,\"p15_stageA_rejected\":%llu,\"p15_stageB_rejected\":%llu,\"p15_past64\":%llu,\"p15_vlp0_fallback\":%llu,"
        "\"need_left_hist\":[%llu,%llu,%llu,%llu,%llu]"
        "}\n",
        (unsigned long long)tot.total_hits,
        (unsigned long long)tot.skipped_by_diag,
        (unsigned long long)tot.evaluated_hits,
        (unsigned long long)tot.n1_bidir, (double)tot.n1_bidir / denom,
        (unsigned long long)tot.n1_backward, (double)tot.n1_backward / denom,
        (unsigned long long)tot.n1_w64_bidir, (double)tot.n1_w64_bidir / denom,
        (unsigned long long)tot.n1_w128_bidir, (double)tot.n1_w128_bidir / denom,
        (unsigned long long)n2_num, (double)n2_num / denom, (double)n2_num / evald,
        (unsigned long long)tot.right_ge_hsp,
        (unsigned long long)tot.vnni64_rejected,
        (unsigned long long)tot.short_maxleft_rejected,
        (unsigned long long)tot.exact_left_entered,
        (unsigned long long)tot.exact_left_past32,
        (unsigned long long)tot.exact_left_past64,
        (unsigned long long)tot.unclipped_ub_cands, (double)tot.unclipped_ub_cands / denom,
        (unsigned long long)tot.emitted_hsps, (double)tot.emitted_hsps / denom,
        (unsigned long long)tot.emitted_hsps_clamped_by_diag, (double)tot.emitted_hsps_clamped_by_diag / hspd,
        (unsigned long long)tot.unclipped_would_be_hsps,
        (unsigned long long)diag_suppressed, (double)diag_suppressed / uhspd,
        (unsigned long long)tot.p15_stage_0_rejected,
        (unsigned long long)tot.p15_stage_a_rejected,
        (unsigned long long)tot.p15_stage_b_rejected,
        (unsigned long long)tot.p15_past64,
        (unsigned long long)tot.p15_vlp0_fallback,
        (unsigned long long)tot.need_left_hist[0],
        (unsigned long long)tot.need_left_hist[1],
        (unsigned long long)tot.need_left_hist[2],
        (unsigned long long)tot.need_left_hist[3],
        (unsigned long long)tot.need_left_hist[4]);
}

#if defined(__AVX512BW__)
#if defined(__AVX512VBMI__)
static const uint8_t g_tcls4_lperm_tab[2][64] __attribute__((aligned(64))) = {
    {
         0,64,  1,65,  2,66,  3,67,  4,68,  5,69,  6,70,  7,71,
         8,72,  9,73, 10,74, 11,75, 12,76, 13,77, 14,78, 15,79,
        16,80, 17,81, 18,82, 19,83, 20,84, 21,85, 22,86, 23,87,
        24,88, 25,89, 26,90, 27,91, 28,92, 29,93, 30,94, 31,95
    },
    {
        64, 1, 65, 2, 66, 3, 67, 4, 68, 5, 69, 6, 70, 7, 71, 8,
        72, 9, 73,10, 74,11, 75,12, 76,13, 77,14, 78,15, 79,16,
        80,17, 81,18, 82,19, 83,20, 84,21, 85,22, 86,23, 87,24,
        88,25, 89,26, 90,27, 91,28, 92,29, 93,30, 94,31, 95,32
    }
};

static const uint8_t g_tcls4_rperm_tab[2][64] __attribute__((aligned(64))) = {
    {
        32, 96, 33, 97, 34, 98, 35, 99, 36,100, 37,101, 38,102, 39,103,
        40,104, 41,105, 42,106, 43,107, 44,108, 45,109, 46,110, 47,111,
        48,112, 49,113, 50,114, 51,115, 52,116, 53,117, 54,118, 55,119,
        56,120, 57,121, 58,122, 59,123, 60,124, 61,125, 62,126, 63,127
    },
    {
        96, 33, 97, 34, 98, 35, 99, 36,100, 37,101, 38,102, 39,103, 40,
       104, 41,105, 42,106, 43,107, 44,108, 45,109, 46,110, 47,111, 48,
       112, 49,113, 50,114, 51,115, 52,116, 53,117, 54,118, 55,119, 56,
       120, 57,121, 58,122, 59,123, 60,124, 61,125, 62,126, 63,127, 64
    }
};
#else
static const int64_t g_tcls4_bw_r32_qidx[8] __attribute__((aligned(64))) = {
    4, 5, 12, 13, 12, 13, 6, 7
};
static const int64_t g_tcls4_bw_l64_qidx[8] __attribute__((aligned(64))) = {
    0, 1, 8, 9, 2, 3, 10, 11
};
static const int64_t g_tcls4_bw_l64_nxt_qidx[8] __attribute__((aligned(64))) = {
    8, 9, 2, 3, 10, 11, 4, 5
};
#endif

// Unpack 32 rightward bases [pos1 .. pos1+31] from 64-byte nibbles (v_even, v_odd) loaded at (pos1-64)>>1.
static inline __attribute__((always_inline)) __m256i cli_unpack_eo_r32(
    __m512i v_even, __m512i v_odd, uint32_t p1_odd
) {
#if defined(__AVX512VBMI__)
    __m512i v_rperm = _mm512_load_si512((const void *)g_tcls4_rperm_tab[p1_odd]);
    return _mm512_castsi512_si256(_mm512_permutex2var_epi8(v_even, v_rperm, v_odd));
#else
    __m512i u_lo   = _mm512_unpacklo_epi8(v_even, v_odd);
    __m512i u_hi   = _mm512_unpackhi_epi8(v_even, v_odd);
    __m512i r_both = _mm512_permutex2var_epi64(
        u_lo, _mm512_load_si512((const void *)g_tcls4_bw_r32_qidx), u_hi);
    __m256i r_p0   = _mm512_castsi512_si256(r_both);
    __m256i r_next = _mm512_extracti64x4_epi64(r_both, 1);
    __m256i r_p1   = _mm256_alignr_epi8(r_next, r_p0, 1);
#if defined(__AVX512VL__)
    return _mm256_mask_mov_epi8(r_p0, (__mmask32)(0u - p1_odd), r_p1);
#else
    return _mm256_blendv_epi8(r_p0, r_p1, _mm256_set1_epi8((char)(0u - p1_odd)));
#endif
#endif
}

// Unpack 64 leftward bases [pos1-64 .. pos1-1] from 64-byte nibbles (v_even, v_odd) loaded at (pos1-64)>>1.
static inline __attribute__((always_inline)) __m512i cli_unpack_eo_l64(
    __m512i v_even, __m512i v_odd, uint32_t p1_odd
) {
#if defined(__AVX512VBMI__)
    __m512i v_lperm = _mm512_load_si512((const void *)g_tcls4_lperm_tab[p1_odd]);
    return _mm512_permutex2var_epi8(v_even, v_lperm, v_odd);
#else
    __m512i u_lo   = _mm512_unpacklo_epi8(v_even, v_odd);
    __m512i u_hi   = _mm512_unpackhi_epi8(v_even, v_odd);
    __m512i z_l64  = _mm512_permutex2var_epi64(
        u_lo, _mm512_load_si512((const void *)g_tcls4_bw_l64_qidx), u_hi);
    __m512i z_next = _mm512_permutex2var_epi64(
        u_lo, _mm512_load_si512((const void *)g_tcls4_bw_l64_nxt_qidx), u_hi);
    __m512i z_sh1  = _mm512_alignr_epi8(z_next, z_l64, 1);
    return _mm512_mask_mov_epi8(z_l64, (__mmask64)(0ULL - (uint64_t)p1_odd), z_sh1);
#endif
}

static inline __m512i cli_load_tcls64_4b(
    const u8 * restrict t_cls4, uint32_t p,
    __m512i v_0f, __m512i v_38
) {
    __m512i vraw   = _mm512_loadu_si512((const void *)(t_cls4 + (p >> 1)));
    __m512i v_even = _mm512_slli_epi16(_mm512_and_si512(vraw, v_0f), 3);
    __m512i v_odd  = _mm512_and_si512(_mm512_srli_epi16(vraw, 1), v_38);
    return cli_unpack_eo_l64(v_even, v_odd, p & 1u);
}

static inline __m256i cli_load_tcls32_4b(
    const u8 * restrict t_cls4, uint32_t p,
    __m512i v_0f, __m512i v_38
) {
#if defined(__AVX512VBMI__)
    __m512i vraw   = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(t_cls4 + (p >> 1))));
    __m512i v_even = _mm512_slli_epi16(_mm512_and_si512(vraw, v_0f), 3);
    __m512i v_odd  = _mm512_and_si512(_mm512_srli_epi16(vraw, 1), v_38);
    __m512i v_perm = _mm512_load_si512((const void *)g_tcls4_lperm_tab[p & 1u]);
    return _mm512_castsi512_si256(_mm512_permutex2var_epi8(v_even, v_perm, v_odd));
#else
    __m256i vraw   = _mm256_loadu_si256((const __m256i *)(t_cls4 + (p >> 1)));
    __m256i v_even = _mm256_slli_epi16(_mm256_and_si256(vraw, _mm512_castsi512_si256(v_0f)), 3);
    __m256i v_odd  = _mm256_and_si256(_mm256_srli_epi16(vraw, 1), _mm512_castsi512_si256(v_38));
    __m256i ulo    = _mm256_unpacklo_epi8(v_even, v_odd);
    __m256i uhi    = _mm256_unpackhi_epi8(v_even, v_odd);
    __m256i p0     = _mm256_permute2x128_si256(ulo, uhi, 0x20);
    __m256i p_next = _mm256_permute2x128_si256(uhi, ulo, 0x30);
    __m256i p1     = _mm256_alignr_epi8(p_next, p0, 1);
#if defined(__AVX512VL__)
    return _mm256_mask_mov_epi8(p0, (__mmask32)(0u - (p & 1u)), p1);
#else
    return _mm256_blendv_epi8(p0, p1, _mm256_set1_epi8((char)(0u - (p & 1u))));
#endif
#endif
}

#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
static _Atomic uint64_t g_dbg_ub_stage0_verified = 0ULL;
static _Atomic uint64_t g_dbg_ub_stageA_verified = 0ULL;
static _Atomic uint64_t g_dbg_ub_stageB_verified = 0ULL;
static _Atomic uint64_t g_dbg_ub_short_verified  = 0ULL;

__attribute__((destructor))
static void cli_dbg_ub_verify_report_dtor(void) {
    uint64_t n0 = atomic_load_explicit(&g_dbg_ub_stage0_verified, memory_order_relaxed);
    uint64_t na = atomic_load_explicit(&g_dbg_ub_stageA_verified, memory_order_relaxed);
    uint64_t nb = atomic_load_explicit(&g_dbg_ub_stageB_verified, memory_order_relaxed);
    uint64_t ns = atomic_load_explicit(&g_dbg_ub_short_verified,  memory_order_relaxed);
    if (n0 + na + nb + ns > 0ULL) {
        fprintf(stderr,
                "[M::rabbitlastz_ub_verify] {\"stage0_verified\":%llu,\"stageA_verified\":%llu,"
                "\"stageB_verified\":%llu,\"short_verified\":%llu,\"total_verified\":%llu,\"violations\":0}\n",
                (unsigned long long)n0, (unsigned long long)na, (unsigned long long)nb,
                (unsigned long long)ns, (unsigned long long)(n0 + na + nb + ns));
    }
}
#endif

#if defined(__AVX512VBMI__)
#define CLI_P15_LUT_PARAMS __m512i v_sub8,
#define CLI_P15_LUT_ARGS   v_sub8,
#define CLI_P15_LUT_INIT(msub8_ptr) \
    const __m512i v_sub8 = _mm512_load_si512((const void *)(msub8_ptr));
#else
#define CLI_P15_LUT_PARAMS __m512i v_s8_0, __m512i v_s8_1, __m512i v_s8_2, __m512i v_s8_3,
#define CLI_P15_LUT_ARGS   v_s8_0, v_s8_1, v_s8_2, v_s8_3,
#if defined(__GNUC__)
#define CLI_P15_LUT_INIT(msub8_ptr) \
    __m512i v_s8_0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) +  0))); \
    __m512i v_s8_1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) + 16))); \
    __m512i v_s8_2 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) + 32))); \
    __m512i v_s8_3 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) + 48))); \
    __asm__("" : "+v"(v_s8_0), "+v"(v_s8_1), "+v"(v_s8_2), "+v"(v_s8_3));
#else
#define CLI_P15_LUT_INIT(msub8_ptr) \
    const __m512i v_s8_0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) +  0))); \
    const __m512i v_s8_1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) + 16))); \
    const __m512i v_s8_2 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) + 32))); \
    const __m512i v_s8_3 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)((msub8_ptr) + 48)));
#endif
#endif

#if defined(__AVX512VNNI__)
#define CLI_P15_DP_PARAMS __m512i v_w1, __m512i v_w2, __m512i v_w3, __m512i v_w4,
#define CLI_P15_DP_ARGS   v_w1, v_w2, v_w3, v_w4,
#if defined(__GNUC__)
#define CLI_P15_DP_INIT() \
    __m512i v_w1 = _mm512_set1_epi32(0x01000000); \
    __m512i v_w2 = _mm512_set1_epi32(0x01010000); \
    __m512i v_w3 = _mm512_set1_epi32(0x01010100); \
    __m512i v_w4 = _mm512_set1_epi32(0x01010101); \
    __asm__("" : "+v"(v_w1), "+v"(v_w2), "+v"(v_w3), "+v"(v_w4));
#else
#define CLI_P15_DP_INIT() \
    const __m512i v_w1 = _mm512_set1_epi32(0x01000000); \
    const __m512i v_w2 = _mm512_set1_epi32(0x01010000); \
    const __m512i v_w3 = _mm512_set1_epi32(0x01010100); \
    const __m512i v_w4 = _mm512_set1_epi32(0x01010101);
#endif
#else
#define CLI_P15_DP_PARAMS
#define CLI_P15_DP_ARGS
#define CLI_P15_DP_INIT()
#endif

#define CLI_P15_PARAMS \
    __m512i v_rev16_32, CLI_P15_LUT_PARAMS __m512i v_neg128, __m512i v_xdrop32, CLI_P15_DP_PARAMS
#define CLI_P15_ARGS \
    v_rev16_32, CLI_P15_LUT_ARGS v_neg128, v_xdrop32, CLI_P15_DP_ARGS
#define CLI_P15_INIT_LOCALS(msub8_ptr, xDrop_val) \
    static const int32_t rev16_32_arr[16] __attribute__((aligned(64))) = { \
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0}; \
    const __m512i v_rev16_32 = _mm512_load_si512((const void *)rev16_32_arr); \
    CLI_P15_LUT_INIT(msub8_ptr) \
    const __m512i v_neg128   = _mm512_set1_epi8((char)-128); \
    const __m512i v_xdrop32  = _mm512_set1_epi32((int32_t)(xDrop_val)); \
    CLI_P15_DP_INIT()

/*
 * ==========================================================================================================
 * P1-5: Zero-Slack (+0) Exact 4-Prefix Leftward X-Drop Upper-Bound & Branchless Lowercase Hard-Stop
 *       Supports ALL AVX-512BW tiers: Skylake (BW+VL), Cascade Lake (BW+VL+VNNI), Ice Lake/Zen 4 (+VBMI).
 * ==========================================================================================================
 * Mathematical Equivalence Proof (100% Bit-Exact Mode 1A):
 *
 * 0. Why < 64-bp seed-only bounds cannot prune when max_left >= 64:
 *    In stock lastz, (pos1, pos2) is the right endpoint of the 19-bp seed (e.g. 1110100110010101111).
 *    Inside [pos-19 .. pos-1] (steps u = 0..18), at least 12 bases are matches/transitions and at most 7 are
 *    mismatches (7 * (-125) = -875 > -910 = -xDrop), so X-drop can NEVER terminate inside the 19-bp seed,
 *    leaving >= 45 uninspected bases (45 * 100 = +4500 > 2200 >= need_left). Meanwhile, t_cls[pos1-64..pos1-1]
 *    is ALREADY loaded in registers (v_even, v_odd) by the single 64-byte vraw96 load, q_cls[pos2-64..pos2-1]
 *    is L1d-resident (sorted pos2), and 99.32% of all real hits terminate within 64 bp!
 *
 * 1. Exact 4-Prefix VNNI Representation:
 *    Let e_u = sub(t[pos1 - 1 - u], q[pos2 - 1 - u]) for leftward step u in {0, ..., 63} (< max_left).
 *    When no byte in vs8 equals -128 (sentinel/NUL/out-of-int8 guard), e_u in [-127, +127] is exact.
 *    In vs8, byte (63 - u) holds e_u. After reversing the 16 32-bit dwords once (`vs8_r = vpermd(rev16, vs8)`),
 *    dword j in {0, ..., 15} holds:
 *      bits [31:24] = e_{4j+0},  bits [23:16] = e_{4j+1},  bits [15:8] = e_{4j+2},  bits [7:0] = e_{4j+3}.
 *    Four independent Port-0/1 `vpdpbusd` instructions with unsigned weights 0x01000000, 0x01010000,
 *    0x01010100, and 0x01010101 compute all four intra-block prefix sums simultaneously across j = 0..15:
 *      p1[j] = e_{4j+0},
 *      p2[j] = e_{4j+0} + e_{4j+1},
 *      p3[j] = e_{4j+0} + e_{4j+1} + e_{4j+2},
 *      p4[j] = e_{4j+0} + e_{4j+1} + e_{4j+2} + e_{4j+3}.
 *    Let s[k] = sum_{j=0..k} p4[j] = S_{4k+3}, s_prev[0] = 0, s_prev[k] = s[k-1] = S_{4k-1},
 *    M_blk[j] = s_prev[j] + max(0, p1[j], p2[j], p3[j], p4[j]), and M_pref[k] = max_{j=0..k} M_blk[j].
 *    By induction on k:
 *      - k = 0: M_pref[0] = max(0, S_0, S_1, S_2, S_3) = B_3.
 *      - k > 0: s_prev[k] + 0 = S_{4k-1} <= B_{4k-1} = M_pref[k-1], and s_prev[k] + p_r[k] = S_{4k+r-1},
 *               so M_pref[k] = max(B_{4k-1}, S_{4k}, S_{4k+1}, S_{4k+2}, S_{4k+3}) = B_{4k+3}.
 *    Unlike v5 (which only tracked max(0, s[k]) and missed the guaranteed 19-bp seed-end peak at u = 18 = 4*4+2,
 *    requiring +3*max_sub slack and missing 59% of drops), M_pref[k] equals the EXACT running peak B_{4k+3}!
 *
 * 2. Theorem 1 (Stage A: Zero-Slack +0 Coarse Block-End Upper Bound via BLSI):
 *    In stock lastz, leftward X-drop computes S_u = sum_{i=0..u} e_i, B_u = max(0, S_0, ..., S_u), and
 *    terminates at u* = min{ u >= 0 : S_u < B_u - xDrop }, returning leftScore = B_{u*} (or B_{max_left-1}).
 *    Let drc = cmplt_mask(s, M_pref - xDrop) and ltn = cmplt_mask(M_pref, need_left).
 *    Whenever drc != 0, let sb = ctz(drc) in {0, ..., 15}. At step u = 4*sb + 3 (< 64 <= max_left),
 *    S_{4*sb+3} = s[sb] < M_pref[sb] - xDrop = B_{4*sb+3} - xDrop, which guarantees:
 *      u* <= 4*sb + 3 < max_left.
 *    Because B_u is monotonically non-decreasing in u:
 *      true leftScore = B_{u*} <= B_{4*sb+3} = M_pref[sb]   (ZERO +0 SLACK!).
 *    Furthermore, `drc & (0u - drc)` isolates the lowest set bit (1u << sb) (and is 0 when drc == 0), so
 *      ((drc & (0u - drc)) & ltn) != 0u  <==>  (drc != 0 && M_pref[sb] < need_left),
 *    provably guaranteeing true leftScore <= M_pref[sb] < need_left with ZERO Port-5 shuffles!
 *
 * 3. Theorem 2 (Stage B: Zero-Duplication Exact 64-bp Intra-Block Refinement):
 *    On the ~2% of hits not rejected by Stage A, M_prev[k] = (k == 0 ? 0 : M_pref[k-1]) = B_{4k-1} gives the
 *    exact per-base running scores S^{(r)}[k] = S_{4k+r} and running peaks B^{(r)}[k] = B_{4k+r} for r=0..3,
 *    and exact per-base drop masks d_r = cmplt_mask(S^{(r)}, B^{(r)} - xDrop).
 *    - If dr_any = (d0 | d1 | d2 | drc) != 0, k = ctz(dr_any) is the first block containing u*, and the first
 *      r in {0,1,2,3} with bit k set in d_r yields the EXACT leftScore = B^{(r)}[k] = B_{u*}.
 *    - If dr_any == 0 (~0.68% of hits), X-drop did not drop anywhere in [0..63]; exact 64-bp peak is
 *      B_{63} = M_pref[15] and exact relative carry is lrel = S_{63} - B_{63} = s[15] - M_pref[15], continuing
 *      directly at sc = 64u without EVER running the 67 int16 Kogge-Stone instructions (v_lp0 / v_lp1)!
 *
 * 4. Theorem 3 (Branchless Exact Lowercase / Partition-NUL -128 Hard-Stop, Eliminating 57.5% v_lp0 Fallback):
 *    On Red soft-masked bird genomes, 57.46% of all evaluated 64-bp windows intersect a lowercase base
 *    (a/c/g/t/n/X/x, sub = -1000 < -910 = -xDrop) or partition NUL (sub = -(xDrop + 256) < -xDrop), mapped to
 *    -128 in msub8. When `xdrop8_safe == 2 && !has_sentinel` (`hard_stop_exact == 1`), `build_dynamic_xdrop_lut`
 *    has verified that EVERY non-sentinel class pair (0 <= a, b < n_cls) with msub8 == -128 has true score
 *    e_u <= -(xDrop + 1). Since S_{u-1} <= B_{u-1} always, at the first -128 step u_stop in {0..63}:
 *      S_{u_stop} = S_{u_stop-1} + e_{u_stop} <= B_{u_stop-1} - xDrop - 1 < B_{u_stop} - xDrop,
 *    so X-drop UNCONDITIONALLY terminates at u* <= u_stop with exact score B_{u_stop-1} (if no earlier drop).
 *    Because byte (63 - u) of vs8 holds step u, `u_stop = lzcnt64(cmpeq_mask(vs8, -128))` equals the exact
 *    first hard-stop step in {0..63}, or 64 when no -128 byte is present:
 *      - Stage 0 (0 VNNI instructions): when u_stop < 64 and u_stop * max_sub < need_left (always true for
 *        u_stop == 0 since need_left >= 1, and for all u_stop <= 20 on 99.95% of hits!), true leftScore <=
 *        u_stop * max_sub < need_left, rejecting immediately.
 *      - Branchless Zero-Tailed VNNI (for 1 <= u_stop <= 64): `0 <= 64 - u_stop <= 63` (zero shift-by-64 UB),
 *        so masking `vs8` by `~0ULL << (64 - u_stop)` leaves vs8 untouched when u_stop == 64 and zeroes all
 *        steps u >= u_stop when u_stop <= 63, freezing S'_u = S_{u_stop-1} and B'_u = B_{u_stop-1} for all
 *        u >= u_stop! Setting `hd_bit = (1u << (u_stop >> 2)) & 0xFFFFu` (0 when u_stop == 64) and OR-ing
 *        `hd_bit` into `drc` (Stage A, where M'_pref[u_stop >> 2] == B_{u_stop-1} with +0 slack!) and into
 *        `d_{u_stop & 3}` (Stage B, where B'^{(u_stop & 3)}[u_stop >> 2] == B_{u_stop-1} is 100% exact!)
 *        unifies all 100% of hits into one branchless pass and eliminates `v_lp0`/`v_lp1` completely!
 */
static inline __attribute__((always_inline)) int cli_vnni_left64_exact4_from_eo(
    __m512i v_even, __m512i v_odd, uint32_t pos1_odd,
    const u8 * restrict q_cls, uint32_t pos2,
    __m512i v_zero,
    CLI_P15_PARAMS
    const int hard_stop_exact, int32_t max_sub,
    score need_left,
    int32_t * restrict out_lscore64,
    int32_t * restrict out_lrel64,
    __m512i * restrict out_vl64
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
    , int32_t * restrict out_dbg_ub,
    int * restrict out_dbg_stage
#endif
) {
    (void)max_sub;
    __m512i vl64 = _mm512_or_si512(cli_unpack_eo_l64(v_even, v_odd, pos1_odd),
                                   _mm512_loadu_si512((const void *)(q_cls + pos2 - 64u)));
#if defined(__AVX512VBMI__)
    __m512i vs8 = _mm512_permutexvar_epi8(vl64, v_sub8);
#else
    __mmask64 kl16 = _mm512_test_epi8_mask(vl64, _mm512_set1_epi8(16));
    __mmask64 kl32 = _mm512_test_epi8_mask(vl64, _mm512_set1_epi8(32));
    __m512i rl01   = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(v_s8_0, vl64), kl16, v_s8_1, vl64);
    __m512i rl23   = _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(v_s8_2, vl64), kl16, v_s8_3, vl64);
    __m512i vs8    = _mm512_mask_mov_epi8(rl01, kl32, rl23);
#endif
    uint64_t hard_stop64 = (uint64_t)_mm512_cmpeq_epi8_mask(vs8, v_neg128);
    uint32_t hd_bit = 0u;
    uint32_t hd_rem = 3u;
    if (hard_stop_exact) {
        uint32_t u_stop = cli_lzcnt64_safe(hard_stop64);
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
        int64_t hs_ub0 = (u_stop < 64u) ? ((int64_t)u_stop * (int64_t)max_sub) : 0x3FFFFFFFFFFFFFFFLL;
        if (__builtin_expect(hs_ub0 < (int64_t)need_left, 0)) {
            *out_dbg_ub    = (int32_t)hs_ub0;
            *out_dbg_stage = 0;
            return 0;
        }
#endif
        // 100% branchless across ALL u_stop in [0..64] (zero shift-by-64 UB: u_stop==0 -> zmask=0, u_stop==64 -> ~0ULL)
        uint64_t zmask = (0ULL - (uint64_t)(u_stop != 0u)) << ((64u - u_stop) & 63u);
        vs8    = _mm512_maskz_mov_epi8((__mmask64)zmask, vs8);
        hd_bit = (1u << (u_stop >> 2)) & 0xFFFFu;
        hd_rem = u_stop & 3u;
    } else if (__builtin_expect(hard_stop64 != 0ULL, 0)) {
        *out_vl64 = vl64;
        return -1;
    }

    __m512i vs8_r = _mm512_permutexvar_epi32(v_rev16_32, vs8);
#if defined(__AVX512VNNI__)
    __m512i p1 = _mm512_dpbusd_epi32(v_zero, v_w1, vs8_r);
    __m512i p2 = _mm512_dpbusd_epi32(v_zero, v_w2, vs8_r);
    __m512i p3 = _mm512_dpbusd_epi32(v_zero, v_w3, vs8_r);
    __m512i p4 = _mm512_dpbusd_epi32(v_zero, v_w4, vs8_r);
#else
    // Pure AVX-512BW 4-prefix sums on Port 0/1 (0 Port-5 shuffles, bit-exact to vpdpbusd):
    // Dword j holds [byte0=e_{4j+3}, byte1=e_{4j+2}, byte2=e_{4j+1}, byte3=e_{4j+0}] (all in [-127,+127]).
    __m512i p1     = _mm512_srai_epi32(vs8_r, 24);
    __m512i ps_l   = _mm512_maddubs_epi16(_mm512_set1_epi8(1), vs8_r);
    __m512i p2     = _mm512_srai_epi32(ps_l, 16);
    __m512i p4     = _mm512_madd_epi16(ps_l, _mm512_set1_epi16(1));
    __m512i e3_l   = _mm512_srai_epi32(_mm512_slli_epi32(vs8_r, 24), 24);
    __m512i p3     = _mm512_sub_epi32(p4, e3_l);
#endif

    __m512i s = p4;
    s = _mm512_add_epi32(s, _mm512_alignr_epi32(s, v_zero, 15));
    s = _mm512_add_epi32(s, _mm512_alignr_epi32(s, v_zero, 14));
    s = _mm512_add_epi32(s, _mm512_alignr_epi32(s, v_zero, 12));
    s = _mm512_add_epi32(s, _mm512_alignr_epi32(s, v_zero, 8));
    __m512i s_prev = _mm512_alignr_epi32(s, v_zero, 15);

    __m512i p_max = _mm512_max_epi32(_mm512_max_epi32(v_zero, p1),
                                     _mm512_max_epi32(_mm512_max_epi32(p2, p3), p4));
    __m512i M_pref = _mm512_add_epi32(s_prev, p_max);
    M_pref = _mm512_max_epi32(M_pref, _mm512_alignr_epi32(M_pref, v_zero, 15));
    M_pref = _mm512_max_epi32(M_pref, _mm512_alignr_epi32(M_pref, v_zero, 14));
    M_pref = _mm512_max_epi32(M_pref, _mm512_alignr_epi32(M_pref, v_zero, 12));
    M_pref = _mm512_max_epi32(M_pref, _mm512_alignr_epi32(M_pref, v_zero, 8));

    // Stage A: +0-slack coarse block-end upper-bound pruning via 1-cycle BLSI (0 Port-5 shuffles!)
    uint32_t drc = (uint32_t)_mm512_cmplt_epi32_mask(s, _mm512_sub_epi32(M_pref, v_xdrop32)) | hd_bit;
    uint32_t ltn = (uint32_t)_mm512_cmplt_epi32_mask(M_pref, _mm512_set1_epi32((int32_t)need_left));
    if (__builtin_expect(((drc & (0u - drc)) & ltn) != 0u, 1)) {
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
        uint32_t sb = (uint32_t)__builtin_ctz(drc);
        __m512i v_ub = _mm512_permutexvar_epi32(_mm512_set1_epi32((int32_t)sb), M_pref);
        *out_dbg_ub    = _mm_cvtsi128_si32(_mm512_castsi512_si128(v_ub));
        *out_dbg_stage = 1;
#endif
        return 0;
    }

    // Stage B: Zero-duplication exact 64-bp intra-block refinement (replaces v_lp0 and v_lp1 100%!)
    __m512i M_prev = _mm512_alignr_epi32(M_pref, v_zero, 15);
    __m512i S0 = _mm512_add_epi32(s_prev, p1);
    __m512i B0 = _mm512_max_epi32(M_prev, S0);
    __m512i S1 = _mm512_add_epi32(s_prev, p2);
    __m512i B1 = _mm512_max_epi32(B0, S1);
    __m512i S2 = _mm512_add_epi32(s_prev, p3);
    __m512i B2 = _mm512_max_epi32(B1, S2);

    uint32_t d0 = (uint32_t)_mm512_cmplt_epi32_mask(S0, _mm512_sub_epi32(B0, v_xdrop32)) | ((hd_rem == 0u) ? hd_bit : 0u);
    uint32_t d1 = (uint32_t)_mm512_cmplt_epi32_mask(S1, _mm512_sub_epi32(B1, v_xdrop32)) | ((hd_rem == 1u) ? hd_bit : 0u);
    uint32_t d2 = (uint32_t)_mm512_cmplt_epi32_mask(S2, _mm512_sub_epi32(B2, v_xdrop32)) | ((hd_rem == 2u) ? hd_bit : 0u);
    uint32_t dr_any = d0 | d1 | d2 | drc;

    if (__builtin_expect(dr_any != 0u, 1)) {
        uint32_t k  = (uint32_t)__builtin_ctz(dr_any);
        uint32_t bk = 1u << k;
        __m512i v_bsel = (d0 & bk) ? B0 : ((d1 & bk) ? B1 : ((d2 & bk) ? B2 : M_pref));
        __m512i v_ls   = _mm512_permutexvar_epi32(_mm512_set1_epi32((int32_t)k), v_bsel);
        int32_t exact_ls = _mm_cvtsi128_si32(_mm512_castsi512_si128(v_ls));
        if (__builtin_expect(exact_ls >= (int32_t)need_left, 0)) return 1;
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
        *out_dbg_ub    = exact_ls;
        *out_dbg_stage = 2;
#endif
        return 0;
    }

    int32_t m63 = _mm_extract_epi32(_mm512_extracti32x4_epi32(M_pref, 3), 3);
    if (__builtin_expect(m63 >= (int32_t)need_left, 0)) return 1;
    int32_t s63 = _mm_extract_epi32(_mm512_extracti32x4_epi32(s, 3), 3);
    *out_lscore64 = m63;
    *out_lrel64   = s63 - m63;
    return 2;
}
#endif

// RC_P16_FLAGS bitmask:
//   bit 0 (1):  16-hit batch diag_tab vpgatherdq + vpconflictd + 3x vpcompressd uncovered queue
//   bit 1 (2):  16-hit batch diag_tab unrolled L1d loads + vpconflictd + 3x vpcompressd uncovered queue
//   bit 2 (4):  Defer rightward 32-bp prefix-max Kogge-Stone scan when non-positive prefix already dropped
//   bit 3 (8):  1-to-1 physical-first worker CPU core pinning
//   bit 4 (16): Phase-2 X-drop 1T/core physical-core execution (FUTEX_WAIT_PRIVATE HLT on SMT siblings)
static inline int cli_get_p16_flags(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (__builtin_expect(v < 0, 0)) {
        const char *env = getenv("RC_P16_FLAGS");
        v = (env && env[0]) ? atoi(env) : 10;
        if (v < 0) v = 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

// Parameterized zero-call leaf SIMD X-drop batch kernel (AVX-512BW+VBMI+VNNI / AVX-512BW / AVX2)
#if defined(__AVX512BW__)
static inline __attribute__((always_inline)) int cli_eval_uncovered_hit_avx512(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    uint64_t ep_hi,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    const int xdrop8_safe,
    const int has_sentinel,
    const int defer_right_vm,
    const int16_t * restrict msub64,
    const scorerow * restrict raw_sub,
    const u8 * restrict t_v, const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_v, const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2, int32_t diag, uint32_t hDiag,
    uint64_t entry, uint32_t oldDiagEnd,
    __m512i v_sub_lo, __m512i v_sub_hi,
    __m512i v_idx_c02, __m512i v_idx_c1, __m512i v_rev32,
    __m512i v_nib_0f, __m512i v_nib_38, __m512i v_zero,
    __m512i v_xdrop16, __m512i v_neg_xdrop16, __m512i v_sent_thr,
    CLI_P15_PARAMS
    uint32_t * restrict out_stop_l,
    uint32_t * restrict out_stop_r
) {
    const int hard_stop_exact = (xdrop8_safe == 2) && !has_sentinel;
    int32_t  block2     = (int32_t)oldDiagEnd;
    uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
    uint32_t max_left   = pos1 - stop_l_pos;

    int32_t  rlim       = (int32_t)q_len + diag;
    uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
    uint32_t max_right  = stop_r_pos - pos1;

    if (__builtin_expect((max_right >= 32u) & (max_left >= 64u), 1)) {
        // Single 64-byte load unpacks ALL 96 target bases [pos1-64 .. pos1+31] (48-49 bytes)!
        const uint32_t p1_odd = pos1 & 1u;
        __m512i vraw96  = _mm512_loadu_si512((const void *)(t_cls + ((pos1 - 64u) >> 1)));
        __m512i v_even  = _mm512_slli_epi16(_mm512_and_si512(vraw96, v_nib_0f), 3);
        __m512i v_odd   = _mm512_and_si512(_mm512_srli_epi16(vraw96, 1), v_nib_38);

        __m256i vr_t = cli_unpack_eo_r32(v_even, v_odd, p1_odd);
        score rightScore;
        uint32_t rightScanned;
        int32_t rel0 = 0;
        int r_done32 = 0;

        {
            __m256i vr8 = _mm256_or_si256(vr_t, _mm256_loadu_si256((const __m256i *)(q_cls + pos2)));
            __m512i v_p = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);
            if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(v_p, v_sent_thr) != 0u)
                goto sentinel_fallback;

            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));
            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));

            uint32_t early_drop0 = 0u;
            if (defer_right_vm) {
                uint32_t pos_mask     = (uint32_t)_mm512_cmpgt_epi16_mask(v_p, v_zero);
                uint32_t drop0        = (uint32_t)_mm512_cmplt_epi16_mask(v_p, v_neg_xdrop16);
                uint32_t pre_pos_mask = (~pos_mask) & (pos_mask - 1u);
                early_drop0           = drop0 & pre_pos_mask;
            }
            if (defer_right_vm && __builtin_expect(early_drop0 != 0u, 1)) {
                int stop_k = __builtin_ctz(early_drop0);
                rightScanned = (uint32_t)stop_k + 1u;
                uint32_t extent = pos2 + rightScanned;
                diag_tab[hDiag] = ep_hi | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                rightScore = 0;
                r_done32 = 1;
            } else {
                __m512i v_m = _mm512_max_epi16(v_p, v_zero);
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));

                __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_subs_epi16(v_m, v_xdrop16));
                if (__builtin_expect(dropped != 0u, 1)) {
                    int stop_k = __builtin_ctz((uint32_t)dropped);
                    rightScanned = (uint32_t)stop_k + 1u;
                    uint32_t extent = pos2 + rightScanned;
                    diag_tab[hDiag] = ep_hi | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                    __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)stop_k), v_m);
                    rightScore = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
                    r_done32 = 1;
                } else {
                    int16_t m31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_m, 3), 7);
                    int16_t p31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_p, 3), 7);
                    rightScore = (score)m31;
                    rel0 = (int32_t)p31 - (int32_t)m31;
                }
            }
        }

        if (__builtin_expect(!r_done32, 0)) {
            uint32_t sc = 32u;
            while (sc + 32u <= max_right) {
                __m256i vr2 = _mm256_or_si256(cli_load_tcls32_4b(t_cls, pos1 + sc, v_nib_0f, v_nib_38),
                                              _mm256_loadu_si256((const __m256i *)(q_cls + pos2 + sc)));
                __m512i vp2 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr2), v_sub_hi);
                if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(vp2, v_sent_thr) != 0u)
                    goto sentinel_fallback;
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

                __mmask32 dr2 = _mm512_cmplt_epi16_mask(vp2, _mm512_subs_epi16(vm2, v_xdrop16));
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
                    int16_t sv = msub64[cli_tcls4_scalar(t_cls, pos1 + sc) | q_cls[pos2 + sc]];
                    if (__builtin_expect(has_sentinel, 0) && __builtin_expect(sv > 16384, 0)) goto sentinel_fallback;
                    runScore += sv;
                    sc++;
                    if (runScore > rightScore) rightScore = runScore;
                }
                rightScanned = sc;
            }
            r_fast_done:;
            uint32_t extent = pos2 + rightScanned;
            diag_tab[hDiag] = ep_hi | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
        }

        score need_left = hsp_s - rightScore;
        if (__builtin_expect(need_left <= 0, 0)) goto emit_cand;

        score leftScore = 0;
        int32_t lrel    = 0;
        __m256i vl0_8, vl1_8;
        if (__builtin_expect(xdrop8_safe != 0, 1)) {
            __m512i vl64_pre = v_zero;
            int32_t lscore64 = 0, lrel64 = 0;
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
            int32_t dbg_ub = 0;
            int dbg_stage  = 0;
            int vr = cli_vnni_left64_exact4_from_eo(
                v_even, v_odd, p1_odd, q_cls, pos2, v_zero,
                CLI_P15_ARGS hard_stop_exact, max_sub, need_left,
                &lscore64, &lrel64, &vl64_pre, &dbg_ub, &dbg_stage);
#else
            int vr = cli_vnni_left64_exact4_from_eo(
                v_even, v_odd, p1_odd, q_cls, pos2, v_zero,
                CLI_P15_ARGS hard_stop_exact, max_sub, need_left,
                &lscore64, &lrel64, &vl64_pre);
#endif
            if (__builtin_expect(vr == 0, 1)) {
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
                score dbg_run = 0, dbg_best = 0;
                int dbg_sent = 0;
                for (uint32_t du = 0; du < max_left && dbg_run >= dbg_best - xDrop; du++) {
                    int16_t dsv = msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - du) | q_cls[pos2 - 1u - du]];
                    if (has_sentinel && dsv > 16384) { dbg_sent = 1; break; }
                    dbg_run += dsv;
                    if (dbg_run > dbg_best) dbg_best = dbg_run;
                }
                if (dbg_sent || dbg_best >= need_left ||
                    (dbg_stage <= 1 && (int32_t)dbg_best > dbg_ub) ||
                    (dbg_stage == 2 && (int32_t)dbg_best != dbg_ub)) {
                    fprintf(stderr,
                            "[FATAL::ub_verify] Stage %d violation at pos1=%u pos2=%u max_left=%u "
                            "need_left=%d dbg_ub=%d exact_best=%d sent=%d\n",
                            dbg_stage, pos1, pos2, max_left, (int)need_left, (int)dbg_ub, (int)dbg_best, dbg_sent);
                    abort();
                }
                if (dbg_stage == 0)      atomic_fetch_add_explicit(&g_dbg_ub_stage0_verified, 1ULL, memory_order_relaxed);
                else if (dbg_stage == 1) atomic_fetch_add_explicit(&g_dbg_ub_stageA_verified, 1ULL, memory_order_relaxed);
                else                     atomic_fetch_add_explicit(&g_dbg_ub_stageB_verified, 1ULL, memory_order_relaxed);
#endif
                return 0;
            }
            if (__builtin_expect(vr == 2, 1)) {
                leftScore = (score)lscore64;
                lrel      = lrel64;
                goto left_past_64;
            }
            if (hard_stop_exact || vr == 1) {
                goto emit_cand;
            }
            vl0_8 = _mm512_extracti64x4_epi64(vl64_pre, 1);
            vl1_8 = _mm512_castsi512_si256(vl64_pre);
        } else {
            __m512i vl64_fb = _mm512_or_si512(cli_unpack_eo_l64(v_even, v_odd, p1_odd),
                                              _mm512_loadu_si512((const void *)(q_cls + pos2 - 64u)));
            vl0_8 = _mm512_extracti64x4_epi64(vl64_fb, 1);
            vl1_8 = _mm512_castsi512_si256(vl64_fb);
        }

        // Exact in-register 32-lane reverse Kogge-Stone scan (+0-slack hard-stop prefilter on pure AVX-512BW)
        __m512i v_l0 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl0_8), v_sub_hi);
        if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(v_l0, v_sent_thr) != 0u)
            goto sentinel_fallback;
        {
            uint32_t hs32 = (uint32_t)_mm512_cmplt_epi16_mask(v_l0, v_neg_xdrop16);
            if (hs32 != 0u) {
                uint32_t u_stop = (uint32_t)__builtin_clz(hs32);
                if (__builtin_expect((int64_t)u_stop * (int64_t)max_sub < (int64_t)need_left, 1))
                    return 0;
            }
        }

        __m512i v_lp0 = _mm512_permutexvar_epi16(v_rev32, v_l0);
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 2));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 4));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 8));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lp0));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lp0));

        __m512i v_lm0 = _mm512_max_epi16(v_lp0, v_zero);
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 2));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 4));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 8));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lm0));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lm0));

        __mmask32 ldr0 = _mm512_cmplt_epi16_mask(v_lp0, _mm512_subs_epi16(v_lm0, v_xdrop16));
        if (ldr0 != 0u) {
            int lk0 = __builtin_ctz((uint32_t)ldr0);
            __m512i v_lmb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk0), v_lm0);
            leftScore = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb), 0);
            if (__builtin_expect(leftScore >= need_left, 0)) goto emit_cand;
            return 0;
        }

        int16_t lm31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lm0, 3), 7);
        if (__builtin_expect((score)lm31 >= need_left, 0)) goto emit_cand;
        int16_t lp31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lp0, 3), 7);
        lrel = (int32_t)lp31 - (int32_t)lm31;
        leftScore = (score)lm31;

        __m512i v_l1  = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl1_8), v_sub_hi);
        if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(v_l1, v_sent_thr) != 0u)
            goto sentinel_fallback;
        {
            uint32_t hs32_1 = (uint32_t)_mm512_cmplt_epi16_mask(v_l1, v_neg_xdrop16);
            if (hs32_1 != 0u) {
                uint32_t u1 = (uint32_t)__builtin_clz(hs32_1);
                if (__builtin_expect((int64_t)lm31 + (int64_t)lrel + (int64_t)u1 * (int64_t)max_sub < (int64_t)need_left, 1))
                    return 0;
            }
        }
        __m512i v_lp1 = _mm512_permutexvar_epi16(v_rev32, v_l1);
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 2));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 4));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 8));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lp1));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lp1));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_set1_epi16((int16_t)lrel));

        __m512i v_lm1 = _mm512_max_epi16(v_lp1, v_zero);
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 2));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 4));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 8));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lm1));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lm1));

        __mmask32 ldr1 = _mm512_cmplt_epi16_mask(v_lp1, _mm512_subs_epi16(v_lm1, v_xdrop16));
        if (ldr1 != 0u) {
            int lk1 = __builtin_ctz((uint32_t)ldr1);
            __m512i v_lmb1 = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk1), v_lm1);
            leftScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb1), 0);
            if (__builtin_expect(leftScore >= need_left, 0)) goto emit_cand;
            return 0;
        }

        int16_t lm63 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lm1, 3), 7);
        leftScore += (score)lm63;
        if (__builtin_expect(leftScore >= need_left, 0)) goto emit_cand;
        int16_t lp63 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lp1, 3), 7);
        lrel = (int32_t)lp63 - (int32_t)lm63;

    left_past_64:;
        uint32_t sc = 64u;
        while (sc + 32u <= max_left) {
            __m256i vl8  = _mm256_or_si256(cli_load_tcls32_4b(t_cls, pos1 - sc - 32u, v_nib_0f, v_nib_38),
                                           _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - sc - 32u)));
            __m512i v_sc = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl8), v_sub_hi);
            if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(v_sc, v_sent_thr) != 0u)
                goto sentinel_fallback;
            __m512i vlp2 = _mm512_permutexvar_epi16(v_rev32, v_sc);
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_bslli_epi128(vlp2, 2));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_bslli_epi128(vlp2, 4));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_bslli_epi128(vlp2, 8));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vlp2));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vlp2));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_set1_epi16((int16_t)lrel));

            __m512i vlm2 = _mm512_max_epi16(vlp2, v_zero);
            vlm2 = _mm512_max_epi16(vlm2, _mm512_bslli_epi128(vlm2, 2));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_bslli_epi128(vlm2, 4));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_bslli_epi128(vlm2, 8));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vlm2));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vlm2));

            __mmask32 ldr2 = _mm512_cmplt_epi16_mask(vlp2, _mm512_subs_epi16(vlm2, v_xdrop16));
            if (ldr2 != 0u) {
                int lk2 = __builtin_ctz((uint32_t)ldr2);
                __m512i v_lmb2 = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk2), vlm2);
                leftScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb2), 0);
                if (leftScore >= need_left) goto emit_cand;
                return 0;
            }
            int16_t lmb = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vlm2, 3), 7);
            int16_t lp2 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vlp2, 3), 7);
            leftScore += (score)lmb;
            if (leftScore >= need_left) goto emit_cand;
            lrel = (int32_t)lp2 - (int32_t)lmb;
            sc += 32u;
        }
        if (sc < max_left) {
            score runS = leftScore + lrel;
            while (sc < max_left && runS >= leftScore - xDrop) {
                int16_t sv = msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - sc) | q_cls[pos2 - 1u - sc]];
                if (__builtin_expect(has_sentinel, 0) && __builtin_expect(sv > 16384, 0)) goto sentinel_fallback;
                runS += sv;
                sc++;
                if (runS > leftScore) {
                    leftScore = runS;
                    if (leftScore >= need_left) goto emit_cand;
                }
            }
        }
        return 0;
    } else {
        if (__builtin_expect(has_sentinel, 0)) goto sentinel_fallback;
        score rightScore = 0;
        uint32_t rightScanned = 0;
        int32_t rel0 = 0;
        uint32_t sc = 0;
        while (sc + 32u <= max_right) {
            __m256i vr8 = _mm256_or_si256(cli_load_tcls32_4b(t_cls, pos1 + sc, v_nib_0f, v_nib_38),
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
            __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_subs_epi16(v_m, v_xdrop16));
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
                runScore += msub64[cli_tcls4_scalar(t_cls, pos1 + sc) | q_cls[pos2 + sc]];
                sc++;
                if (runScore > rightScore) rightScore = runScore;
            }
            rightScanned = sc;
        }
        bnd_r_done:;
        uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
        diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
        score need_left = hsp_s - rightScore;
        if (need_left <= 0) goto emit_cand;
        if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) {
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
            score dbg_run = 0, dbg_best = 0;
            for (uint32_t du = 0; du < max_left && dbg_run >= dbg_best - xDrop; du++) {
                dbg_run += msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - du) | q_cls[pos2 - 1u - du]];
                if (dbg_run > dbg_best) dbg_best = dbg_run;
            }
            if ((int64_t)dbg_best > (int64_t)max_left * (int64_t)max_sub || dbg_best >= need_left) {
                fprintf(stderr, "[FATAL::ub_verify] Short max_left UB violation pos1=%u pos2=%u max_left=%u need_left=%d best=%d\n",
                        pos1, pos2, max_left, (int)need_left, (int)dbg_best);
                abort();
            }
            atomic_fetch_add_explicit(&g_dbg_ub_short_verified, 1ULL, memory_order_relaxed);
#endif
            return 0;
        }
        score runS = 0, bestS = 0;
        for (uint32_t lsc = 0; lsc < max_left && runS >= bestS - xDrop; lsc++) {
            runS += msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - lsc) | q_cls[pos2 - 1u - lsc]];
            if (runS > bestS) {
                bestS = runS;
                if (bestS >= need_left) goto emit_cand;
            }
        }
        return 0;
    }

sentinel_fallback:
    if (has_sentinel) {
        if (!cli_sentinel_hit_exact(diag_tab, ep, t_v, q_v, raw_sub,
                                    pos1, pos2, diag, hDiag, entry, oldDiagEnd,
                                    stop_l_pos, stop_r_pos, xDrop, hsp_s)) {
            return 0;
        }
    }

emit_cand:
    *out_stop_l = stop_l_pos;
    *out_stop_r = stop_r_pos;
    return 1;
}

static inline __attribute__((always_inline)) uint32_t cli_run_xdrop_batch_leaf_avx512(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    const int xdrop8_safe,
    const int has_sentinel,
    const int batch_mode,
    const int defer_right_vm,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const scorerow * restrict raw_sub,
    const u8 * restrict t_v, const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_v, const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base,
    const CliPackedHit * restrict sorted, uint32_t n_hits,
    uint32_t * restrict cur_h,
    CliHspCand * restrict cand_buf
) {
    static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
         0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
    static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};
    static const int16_t rev32_idx_arr[32] __attribute__((aligned(64))) = {
        31,30,29,28,27,26,25,24, 23,22,21,20,19,18,17,16,
        15,14,13,12,11,10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0};

    const __m512i v_sub_lo      = _mm512_load_si512((const void *)(msub64 +  0));
    const __m512i v_sub_hi      = _mm512_load_si512((const void *)(msub64 + 32));
    const __m512i v_idx_c02     = _mm512_load_si512((const void *)idx_c02_arr);
    const __m512i v_idx_c1      = _mm512_load_si512((const void *)idx_c1_arr);
    const __m512i v_rev32       = _mm512_load_si512((const void *)rev32_idx_arr);
    const __m512i v_nib_0f      = _mm512_set1_epi8(0x0F);
    const __m512i v_nib_38      = _mm512_set1_epi8(0x38);
    const __m512i v_zero        = _mm512_setzero_si512();
    const __m512i v_xdrop16     = _mm512_set1_epi16((int16_t)xDrop);
    const __m512i v_neg_xdrop16 = _mm512_set1_epi16((int16_t)(-xDrop));
    const __m512i v_sent_thr    = _mm512_set1_epi16(16384);
    const uint64_t ep_hi        = (uint64_t)ep << 32;
    CLI_P15_INIT_LOCALS(msub8, xDrop)
#if !defined(__AVX512CD__)
    (void)batch_mode;
#endif

    uint32_t n_cand = 0;
    const CliPackedHit *hp        = sorted + (*cur_h);
    const CliPackedHit *hend      = sorted + n_hits;
    const CliPackedHit *hend_pf28 = (n_hits > 28u) ? (sorted + (n_hits - 28u)) : sorted;
    const CliPackedHit *hend_pf8  = (n_hits > 8u)  ? (sorted + (n_hits - 8u))  : sorted;

#if defined(__AVX512CD__) && defined(__AVX512BW__)
    if (!has_sentinel && xdrop8_safe == 2 && batch_mode != 0) {
        static const int32_t perm_even32_arr[16] __attribute__((aligned(64))) = {
             0, 2, 4, 6, 8,10,12,14, 16,18,20,22,24,26,28,30};
        static const int32_t perm_odd32_arr[16] __attribute__((aligned(64))) = {
             1, 3, 5, 7, 9,11,13,15, 17,19,21,23,25,27,29,31};
        const __m512i v_pe32   = _mm512_load_si512((const void *)perm_even32_arr);
        const __m512i v_po32   = _mm512_load_si512((const void *)perm_odd32_arr);
        const __m512i v_p2base = _mm512_set1_epi32((int32_t)pos2_base);
        const __m512i v_dmask  = _mm512_set1_epi32((int32_t)CLI_DIAG_HASH_MASK);
        const __m512i v_ep32   = _mm512_set1_epi32((int32_t)ep);
        const __m512i v_seed32 = _mm512_set1_epi32((int32_t)seed_len);
        const CliPackedHit *hend_pf44 = (n_hits > 44u) ? (sorted + (n_hits - 44u)) : sorted;

        uint32_t u_p1 [16] __attribute__((aligned(64)));
        uint32_t u_p2 [16] __attribute__((aligned(64)));
        uint32_t u_old[16] __attribute__((aligned(64)));
        uint32_t hd_sc[16] __attribute__((aligned(64)));
        uint64_t en_sc[16] __attribute__((aligned(64)));

        while (hp < hend) {
            uint32_t rem      = (uint32_t)(hend - hp);
            uint32_t max_step = (rem < 16u) ? rem : 16u;
            uint32_t cap_cand = CLI_HSP_CAND_BATCH - n_cand;
            if (__builtin_expect(cap_cand < max_step, 0)) {
                if (cap_cand == 0u) break;
                max_step = cap_cand;
            }

            __m512i vh0, vh1;
            __mmask16 m_valid;
            if (__builtin_expect(max_step == 16u, 1)) {
                vh0     = _mm512_loadu_si512((const void *)(hp + 0));
                vh1     = _mm512_loadu_si512((const void *)(hp + 8));
                m_valid = (__mmask16)0xFFFFu;
            } else {
                uint32_t mv = (1u << max_step) - 1u;
                vh0     = _mm512_maskz_loadu_epi64((__mmask8)(mv & 0xFFu), (const void *)(hp + 0));
                vh1     = _mm512_maskz_loadu_epi64((__mmask8)(mv >> 8),    (const void *)(hp + 8));
                m_valid = (__mmask16)mv;
            }

            __m512i vkey = _mm512_permutex2var_epi32(vh0, v_pe32, vh1);
            __m512i vp1  = _mm512_permutex2var_epi32(vh0, v_po32, vh1);
            __m512i vp2  = _mm512_add_epi32(v_p2base, _mm512_srli_epi32(vkey, 4));
            __m512i vhd  = _mm512_and_si512(_mm512_sub_epi32(vp1, vp2), v_dmask);

            __m512i vent0, vent1;
            if (batch_mode == 1) {
                vent0 = _mm512_mask_i32gather_epi64(v_zero, (__mmask8)(m_valid & 0xFFu),
                                                    _mm512_castsi512_si256(vhd),       (const void *)diag_tab, 8);
                vent1 = _mm512_mask_i32gather_epi64(v_zero, (__mmask8)(m_valid >> 8),
                                                    _mm512_extracti32x8_epi32(vhd, 1), (const void *)diag_tab, 8);
            } else {
                _mm512_store_si512((void *)hd_sc, vhd);
                en_sc[ 0] = diag_tab[hd_sc[ 0]]; en_sc[ 1] = diag_tab[hd_sc[ 1]];
                en_sc[ 2] = diag_tab[hd_sc[ 2]]; en_sc[ 3] = diag_tab[hd_sc[ 3]];
                en_sc[ 4] = diag_tab[hd_sc[ 4]]; en_sc[ 5] = diag_tab[hd_sc[ 5]];
                en_sc[ 6] = diag_tab[hd_sc[ 6]]; en_sc[ 7] = diag_tab[hd_sc[ 7]];
                en_sc[ 8] = diag_tab[hd_sc[ 8]]; en_sc[ 9] = diag_tab[hd_sc[ 9]];
                en_sc[10] = diag_tab[hd_sc[10]]; en_sc[11] = diag_tab[hd_sc[11]];
                en_sc[12] = diag_tab[hd_sc[12]]; en_sc[13] = diag_tab[hd_sc[13]];
                en_sc[14] = diag_tab[hd_sc[14]]; en_sc[15] = diag_tab[hd_sc[15]];
                vent0 = _mm512_load_si512((const void *)(en_sc + 0));
                vent1 = _mm512_load_si512((const void *)(en_sc + 8));
            }
            __m512i vend   = _mm512_permutex2var_epi32(vent0, v_pe32, vent1);
            __m512i vepx   = _mm512_permutex2var_epi32(vent0, v_po32, vent1);
            __mmask16 mep  = _mm512_cmpeq_epi32_mask(vepx, v_ep32);
            __m512i vold   = _mm512_maskz_mov_epi32(mep, vend);
            __mmask16 munc = m_valid & _mm512_cmple_epu32_mask(vold, _mm512_sub_epi32(vp2, v_seed32));

            if (munc == 0u) {
                hp += max_step;
                continue;
            }

            // Check hDiag conflicts ONLY among uncovered hits (`munc`): if lane `step >= 1` conflicts with an earlier
            // uncovered lane `k < step`, truncate this batch cleanly to `0 .. step - 1` (100% conflict-free!) and
            // re-read `diag_tab` starting at `hp + step` on the next iteration — keeping ONE single X-drop loop body!
            __m512i vconf   = _mm512_maskz_conflict_epi32(munc, vhd);
            uint32_t c_mask = (uint32_t)_mm512_test_epi32_mask(vconf, vconf);
            uint32_t step   = max_step;
            if (__builtin_expect(c_mask != 0u, 0)) {
                step  = (uint32_t)__builtin_ctz(c_mask);
                munc &= (__mmask16)((1u << step) - 1u);
            }

            uint32_t nu = (uint32_t)_mm_popcnt_u32((uint32_t)munc);
            _mm512_store_si512((void *)u_p1,  _mm512_maskz_compress_epi32(munc, vp1));
            _mm512_store_si512((void *)u_p2,  _mm512_maskz_compress_epi32(munc, vp2));
            _mm512_store_si512((void *)u_old, _mm512_maskz_compress_epi32(munc, vold));

            const int do_pf = (hp < hend_pf44);
            #pragma GCC unroll 1
            for (uint32_t j = 0; j < nu; j++) {
                if (__builtin_expect(do_pf, 1)) {
                    int32_t  s28     = (int32_t)(hp[28u + j].pos1 >> 1) - 32;
                    uint32_t noff_28 = (uint32_t)(s28 > 0 ? s28 : 0);
                    _mm_prefetch((const char *)(t_cls + noff_28),       _MM_HINT_T1);
                    _mm_prefetch((const char *)(t_cls + noff_28 + 48u), _MM_HINT_T1);
                    int32_t  s12     = (int32_t)(hp[12u + j].pos1 >> 1) - 32;
                    uint32_t noff_12 = (uint32_t)(s12 > 0 ? s12 : 0);
                    _mm_prefetch((const char *)(t_cls + noff_12),       _MM_HINT_T0);
                    _mm_prefetch((const char *)(t_cls + noff_12 + 48u), _MM_HINT_T0);
                }

                uint32_t pos1  = u_p1[j];
                uint32_t pos2  = u_p2[j];
                int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
                uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;
                uint32_t stop_l_pos = 0, stop_r_pos = 0;
                if (__builtin_expect(cli_eval_uncovered_hit_avx512(
                        diag_tab, ep, ep_hi, xDrop, hsp_s, max_sub, 2, 0, defer_right_vm,
                        msub64, NULL, NULL, t_cls, t_len, NULL, q_cls, q_len,
                        pos1, pos2, diag, hDiag, 0ULL, u_old[j],
                        v_sub_lo, v_sub_hi, v_idx_c02, v_idx_c1, v_rev32,
                        v_nib_0f, v_nib_38, v_zero,
                        v_xdrop16, v_neg_xdrop16, v_sent_thr,
                        CLI_P15_ARGS
                        &stop_l_pos, &stop_r_pos), 0)) {
                    uint32_t lane = (uint32_t)__builtin_ctz(_pdep_u32(1u << j, (uint32_t)munc));
                    cand_buf[n_cand].pos1       = pos1;
                    cand_buf[n_cand].pos2       = pos2;
                    cand_buf[n_cand].stop_l_pos = stop_l_pos;
                    cand_buf[n_cand].stop_r_pos = stop_r_pos;
                    cand_buf[n_cand].hit_idx    = (uint32_t)(hp - sorted) + lane;
                    n_cand++;
                }
            }
            hp += step;
        }
        *cur_h = (uint32_t)(hp - sorted);
        return n_cand;
    }
#endif

    for (; hp < hend; hp++) {
        // Each thread's diag_tab shard is <= 14.2 KiB (permanently L1d-resident); use 2-level L2 (_MM_HINT_T1, 32-entry
        // SuperQueue) + L1d (_MM_HINT_T0, 12 LFBs) prefetch exclusively for 47.7 MiB t_cls4 random accesses!
        if (__builtin_expect(hp < hend_pf28, 1)) {
            int32_t  s28     = (int32_t)(hp[28].pos1 >> 1) - 32;
            uint32_t noff_28 = (uint32_t)(s28 > 0 ? s28 : 0);
            _mm_prefetch((const char *)(t_cls + noff_28),       _MM_HINT_T1);
            _mm_prefetch((const char *)(t_cls + noff_28 + 48u), _MM_HINT_T1);
            uint32_t np1_8   = hp[8].pos1;
            uint32_t np2_8   = pos2_base + (hp[8].key >> 4);
            uint32_t nhd_8   = ((uint32_t)((int32_t)np1_8 - (int32_t)np2_8)) & CLI_DIAG_HASH_MASK;
            int32_t  s8      = (int32_t)(np1_8 >> 1) - 32;
            uint32_t noff_8  = (uint32_t)(s8 > 0 ? s8 : 0);
            _mm_prefetch((const char *)&diag_tab[nhd_8],        _MM_HINT_T0);
            _mm_prefetch((const char *)(t_cls + noff_8),        _MM_HINT_T0);
            _mm_prefetch((const char *)(t_cls + noff_8 + 48u),  _MM_HINT_T0);
        } else if (hp < hend_pf8) {
            uint32_t np1_8   = hp[8].pos1;
            uint32_t np2_8   = pos2_base + (hp[8].key >> 4);
            uint32_t nhd_8   = ((uint32_t)((int32_t)np1_8 - (int32_t)np2_8)) & CLI_DIAG_HASH_MASK;
            int32_t  s8      = (int32_t)(np1_8 >> 1) - 32;
            uint32_t noff_8  = (uint32_t)(s8 > 0 ? s8 : 0);
            _mm_prefetch((const char *)&diag_tab[nhd_8],        _MM_HINT_T0);
            _mm_prefetch((const char *)(t_cls + noff_8),        _MM_HINT_T0);
            _mm_prefetch((const char *)(t_cls + noff_8 + 48u),  _MM_HINT_T0);
        }

        uint32_t pos1 = hp->pos1;
        uint32_t pos2 = pos2_base + (hp->key >> 4);
        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;

        // Monotonic epoch invariant (`entry >> 32 <= ep` always): single 64-bit unsigned compare + `cmovae`
        // replaces the mispredicting `entry >> 32 == ep` conditional jump (`jne`)!
        uint64_t entry = diag_tab[hDiag];
        if (entry > (ep_hi | (uint64_t)(uint32_t)(pos2 - seed_len)))
            continue;
        uint32_t oldDiagEnd = (uint32_t)entry & (0u - (uint32_t)(entry >= ep_hi));

        uint32_t stop_l_pos = 0, stop_r_pos = 0;
        if (!cli_eval_uncovered_hit_avx512(
                diag_tab, ep, ep_hi, xDrop, hsp_s, max_sub, xdrop8_safe, has_sentinel, defer_right_vm,
                msub64, raw_sub, t_v, t_cls, t_len, q_v, q_cls, q_len,
                pos1, pos2, diag, hDiag, entry, oldDiagEnd,
                v_sub_lo, v_sub_hi, v_idx_c02, v_idx_c1, v_rev32,
                v_nib_0f, v_nib_38, v_zero,
                v_xdrop16, v_neg_xdrop16, v_sent_thr,
                CLI_P15_ARGS
                &stop_l_pos, &stop_r_pos)) {
            continue;
        }

        cand_buf[n_cand].pos1       = pos1;
        cand_buf[n_cand].pos2       = pos2;
        cand_buf[n_cand].stop_l_pos = stop_l_pos;
        cand_buf[n_cand].stop_r_pos = stop_r_pos;
        cand_buf[n_cand].hit_idx    = (uint32_t)(hp - sorted);
        n_cand++;
        if (__builtin_expect(n_cand == CLI_HSP_CAND_BATCH, 0)) {
            hp++;
            break;
        }
    }

    *cur_h = (uint32_t)(hp - sorted);
    return n_cand;
}

#define CLI_DEFINE_HOT_XDROP_KERNEL(fn_name, b_mode, def_vm) \
static __attribute__((hot, noinline, flatten)) uint32_t fn_name( \
    uint64_t * restrict diag_tab, \
    const CliPackedHit * restrict sorted, \
    uint32_t n_hits, \
    uint32_t * restrict cur_h, \
    const u8 * restrict t_cls, \
    const u8 * restrict q_cls, \
    uint32_t ep, \
    uint32_t seed_len, \
    score xDrop, \
    score hsp_s, \
    int32_t max_sub, \
    const int16_t * restrict msub64, \
    const int8_t  * restrict msub8, \
    uint32_t t_len, \
    uint32_t q_len, \
    uint32_t pos2_base, \
    CliHspCand * restrict cand_buf \
) { \
    return cli_run_xdrop_batch_leaf_avx512( \
        diag_tab, ep, seed_len, xDrop, hsp_s, max_sub, 2, 0, (b_mode), (def_vm), \
        msub64, msub8, NULL, NULL, t_cls, t_len, NULL, q_cls, q_len, \
        pos2_base, sorted, n_hits, cur_h, cand_buf); \
}

CLI_DEFINE_HOT_XDROP_KERNEL(cli_run_xdrop_batch_hot_avx512,        0, 0)
CLI_DEFINE_HOT_XDROP_KERNEL(cli_run_xdrop_batch_b16g_avx512,       1, 0)
CLI_DEFINE_HOT_XDROP_KERNEL(cli_run_xdrop_batch_b16l_avx512,       2, 0)
CLI_DEFINE_HOT_XDROP_KERNEL(cli_run_xdrop_batch_defvm_avx512,      0, 1)
CLI_DEFINE_HOT_XDROP_KERNEL(cli_run_xdrop_batch_b16g_defvm_avx512, 1, 1)
CLI_DEFINE_HOT_XDROP_KERNEL(cli_run_xdrop_batch_b16l_defvm_avx512, 2, 1)
#undef CLI_DEFINE_HOT_XDROP_KERNEL

static __attribute__((cold, noinline)) uint32_t cli_run_xdrop_batch_slow_avx512(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    int xdrop8_safe,
    int has_sentinel,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const scorerow * restrict raw_sub,
    const u8 * restrict t_v, const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_v, const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base,
    const CliPackedHit * restrict sorted, uint32_t n_hits,
    uint32_t * restrict cur_h,
    CliHspCand * restrict cand_buf
) {
    return cli_run_xdrop_batch_leaf_avx512(
        diag_tab, ep, seed_len, xDrop, hsp_s, max_sub, xdrop8_safe, has_sentinel, 0, 0,
        msub64, msub8, raw_sub, t_v, t_cls, t_len, q_v, q_cls, q_len,
        pos2_base, sorted, n_hits, cur_h, cand_buf);
}
#else
static __attribute__((hot, noinline)) uint32_t cli_run_xdrop_batch_avx2(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    int xdrop8_safe,
    int has_sentinel,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const scorerow * restrict raw_sub,
    const u8 * restrict t_v, const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_v, const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base,
    const CliPackedHit * restrict sorted, uint32_t n_hits,
    uint32_t * restrict cur_h,
    CliHspCand * restrict cand_buf
) {
    (void)xdrop8_safe; (void)msub8;
    const __m256i v_zero     = _mm256_setzero_si256();
    const __m256i v_xdrop16  = _mm256_set1_epi16((int16_t)xDrop);
    const __m256i v_sent_thr = _mm256_set1_epi16(16384);
    const __m128i v_bcast7   = _mm_set1_epi16(0x0F0E);
    int16_t sc_tmp[16] __attribute__((aligned(32)));
    int16_t m_tmp[16]  __attribute__((aligned(32)));

    uint32_t n_cand = 0;
    uint32_t h = *cur_h;

    for (; h < n_hits; h++) {
        if (__builtin_expect(h + 8u < n_hits, 1)) {
            uint32_t np1_8  = sorted[h + 8u].pos1;
            uint32_t np2_8  = pos2_base + (sorted[h + 8u].key >> 4);
            uint32_t nhd_8  = ((uint32_t)((int32_t)np1_8 - (int32_t)np2_8)) & CLI_DIAG_HASH_MASK;
            int32_t  s8     = (int32_t)(np1_8 >> 1) - 32;
            uint32_t noff_8 = (uint32_t)(s8 > 0 ? s8 : 0);
            _mm_prefetch((const char *)&diag_tab[nhd_8],       _MM_HINT_T0);
            _mm_prefetch((const char *)(t_cls + noff_8),       _MM_HINT_T0);
            _mm_prefetch((const char *)(t_cls + noff_8 + 48u), _MM_HINT_T0);
        }
        uint32_t pos1 = sorted[h].pos1;
        uint32_t pos2 = pos2_base + (sorted[h].key >> 4);
        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;

        uint64_t entry = diag_tab[hDiag];
        uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
        if (oldDiagEnd > pos2 - seed_len) continue;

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
            const u8 *qc = q_cls + pos2 + sc;
            for (int k = 0; k < 16; k++) sc_tmp[k] = msub64[cli_tcls4_scalar(t_cls, pos1 + sc + (uint32_t)k) | qc[k]];
            __m256i v_p = _mm256_load_si256((const __m256i *)sc_tmp);
            if (__builtin_expect(has_sentinel, 0) &&
                _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_p, v_sent_thr)) != 0)
                goto avx2_sentinel_fallback;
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
                int16_t sv = msub64[cli_tcls4_scalar(t_cls, pos1 + sc) | q_cls[pos2 + sc]];
                if (__builtin_expect(sv > 16384, 0)) goto avx2_sentinel_fallback;
                runScore += sv;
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
            int16_t sv = msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - lsc) | q_cls[pos2 - 1u - lsc]];
            if (__builtin_expect(sv > 16384, 0)) goto avx2_sentinel_fallback;
            runS += sv;
            if (runS > bestS) {
                bestS = runS;
                if (bestS >= need_left) goto avx2_emit;
            }
        }
        continue;

    avx2_sentinel_fallback:
        if (!cli_sentinel_hit_exact(diag_tab, ep, t_v, q_v, raw_sub,
                                    pos1, pos2, diag, hDiag, entry, oldDiagEnd,
                                    stop_l_pos, stop_r_pos, xDrop, hsp_s)) {
            continue;
        }

    avx2_emit:
        cand_buf[n_cand].pos1       = pos1;
        cand_buf[n_cand].pos2       = pos2;
        cand_buf[n_cand].stop_l_pos = stop_l_pos;
        cand_buf[n_cand].stop_r_pos = stop_r_pos;
        cand_buf[n_cand].hit_idx    = h;
        n_cand++;
        if (__builtin_expect(n_cand == CLI_HSP_CAND_BATCH, 0)) {
            h++;
            break;
        }
    }
    *cur_h = h;
    return n_cand;
}
#endif

static inline uint32_t cli_run_xdrop_batch_leaf(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    int xdrop8_safe,
    int has_sentinel,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const scorerow * restrict raw_sub,
    const u8 * restrict t_v, const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_v, const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base,
    const CliPackedHit * restrict sorted, uint32_t n_hits,
    uint32_t * restrict cur_h,
    CliHspCand * restrict cand_buf
) {
#if defined(__AVX512BW__)
    if (__builtin_expect(!has_sentinel && xdrop8_safe == 2, 1)) {
        int fl = cli_get_p16_flags() & 7;
        if (__builtin_expect(n_hits - (*cur_h) < 16u, 0)) fl &= 4;
        switch (fl) {
            case 0:
                return cli_run_xdrop_batch_hot_avx512(
                    diag_tab, sorted, n_hits, cur_h, t_cls, q_cls,
                    ep, seed_len, xDrop, hsp_s, max_sub,
                    msub64, msub8, t_len, q_len, pos2_base, cand_buf);
            case 1:
                return cli_run_xdrop_batch_b16g_avx512(
                    diag_tab, sorted, n_hits, cur_h, t_cls, q_cls,
                    ep, seed_len, xDrop, hsp_s, max_sub,
                    msub64, msub8, t_len, q_len, pos2_base, cand_buf);
            case 2:
            case 3:
                return cli_run_xdrop_batch_b16l_avx512(
                    diag_tab, sorted, n_hits, cur_h, t_cls, q_cls,
                    ep, seed_len, xDrop, hsp_s, max_sub,
                    msub64, msub8, t_len, q_len, pos2_base, cand_buf);
            case 4:
                return cli_run_xdrop_batch_defvm_avx512(
                    diag_tab, sorted, n_hits, cur_h, t_cls, q_cls,
                    ep, seed_len, xDrop, hsp_s, max_sub,
                    msub64, msub8, t_len, q_len, pos2_base, cand_buf);
            case 5:
                return cli_run_xdrop_batch_b16g_defvm_avx512(
                    diag_tab, sorted, n_hits, cur_h, t_cls, q_cls,
                    ep, seed_len, xDrop, hsp_s, max_sub,
                    msub64, msub8, t_len, q_len, pos2_base, cand_buf);
            default:
                return cli_run_xdrop_batch_b16l_defvm_avx512(
                    diag_tab, sorted, n_hits, cur_h, t_cls, q_cls,
                    ep, seed_len, xDrop, hsp_s, max_sub,
                    msub64, msub8, t_len, q_len, pos2_base, cand_buf);
        }
    }
    return cli_run_xdrop_batch_slow_avx512(
        diag_tab, ep, seed_len, xDrop, hsp_s, max_sub, xdrop8_safe, has_sentinel,
        msub64, msub8, raw_sub, t_v, t_cls, t_len, q_v, q_cls, q_len,
        pos2_base, sorted, n_hits, cur_h, cand_buf);
#else
    return cli_run_xdrop_batch_avx2(
        diag_tab, ep, seed_len, xDrop, hsp_s, max_sub, xdrop8_safe, has_sentinel,
        msub64, msub8, raw_sub, t_v, t_cls, t_len, q_v, q_cls, q_len,
        pos2_base, sorted, n_hits, cur_h, cand_buf);
#endif
}

static CliPackedHit *cli_radix_sort_hits(CliPackedHit *a, CliPackedHit *b, uint32_t n, uint32_t max_key) {
    if (n <= 32u) {
        for (uint32_t i = 1; i < n; i++) {
            CliPackedHit x = a[i];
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
        CliPackedHit *src = a, *dst = b;
        uint32_t sum = 0;
        for (uint32_t i = 0; i < 512u; i++) { uint32_t c = cnt0[i]; cnt0[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt0[src[i].key & 511u]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
        if (cnt1[src[0].key >> 9] != n) {
            sum = 0;
            for (uint32_t i = 0; i < 512u; i++) { uint32_t c = cnt1[i]; cnt1[i] = sum; sum += c; }
            for (uint32_t i = 0; i < n; i++) dst[cnt1[src[i].key >> 9]++] = src[i];
            { CliPackedHit *t = src; src = dst; dst = t; }
        }
        return src;
    }
    if (max_key < (1u << 22)) {
        uint32_t cnt0[2048], cnt1[2048];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 2047u]++;
            cnt1[k >> 11]++;
        }
        CliPackedHit *src = a, *dst = b;
        uint32_t sum = 0;
        for (uint32_t i = 0; i < 2048u; i++) { uint32_t c = cnt0[i]; cnt0[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt0[src[i].key & 2047u]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
        if (cnt1[src[0].key >> 11] != n) {
            sum = 0;
            for (uint32_t i = 0; i < 2048u; i++) { uint32_t c = cnt1[i]; cnt1[i] = sum; sum += c; }
            for (uint32_t i = 0; i < n; i++) dst[cnt1[src[i].key >> 11]++] = src[i];
            { CliPackedHit *t = src; src = dst; dst = t; }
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
    CliPackedHit *src = a, *dst = b;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt0[i]; cnt0[i] = sum; sum += c; }
    for (uint32_t i = 0; i < n; i++) dst[cnt0[src[i].key & 255u]++] = src[i];
    { CliPackedHit *t = src; src = dst; dst = t; }
    if (cnt1[(src[0].key >> 8) & 255u] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt1[i]; cnt1[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt1[(src[i].key >> 8) & 255u]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
    }
    if (cnt2[(src[0].key >> 16) & 255u] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt2[i]; cnt2[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt2[(src[i].key >> 16) & 255u]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
    }
    if (need_p3 && cnt3[src[0].key >> 24] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt3[i]; cnt3[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt3[src[i].key >> 24]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
    }
    return src;
}

// ============================================================================
// 4. Zero-Sort CSR Streaming Search (Single-Thread & Exact Multi-Thread!)
// ============================================================================

static inline void cli_flush_stream_hits(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint32_t st_base, uint32_t n_hits,
    hitprocinfo *hp
) {
    if (n_hits == 0u) return;
    const int prof = g_cli_prof_on;
    if (__builtin_expect(prof, 0)) g_prof_raw_hits += n_hits;
    if (__builtin_expect(g_cli_stats_on, 0)) {
        cli_stats_observe_hits(0, ctx->cur_epoch, ctx->seed_len, hp, ctx->max_sub, ctx->xdrop8_safe, ctx->msub8,
                               t_v, t_cls, t_len, q_v, q_cls, q_len, st_base, ctx->stream_hits, n_hits);
    }
    if (t_cls != NULL) {
        const int has_sent = (ctx->t_has_sent | ctx->q_has_sent);
        uint32_t cur_h = 0;
        while (cur_h < n_hits) {
            double _tx0 = __builtin_expect(prof, 0) ? cli_now_sec() : 0.0;
            uint32_t nc = cli_run_xdrop_batch_leaf(
                ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, has_sent,
                ctx->msub64, ctx->msub8, hp->scoring->sub,
                t_v, t_cls, t_len, q_v, q_cls, q_len, st_base,
                ctx->stream_hits, n_hits, &cur_h, ctx->cand_buf);
            double _tx1 = __builtin_expect(prof, 0) ? cli_now_sec() : 0.0;
            if (__builtin_expect(prof, 0)) {
                g_prof_xdrop_s += (_tx1 - _tx0);
                g_prof_xdrop_cand += nc;
            }
            for (uint32_t c = 0; c < nc; c++) {
                CliHspCand hc = ctx->cand_buf[c];
                cli_finalize_hsp_candidate(t_v, q_v,
                                           hc.pos1, hc.pos2,
                                           (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                           hc.stop_l_pos, hc.stop_r_pos, hp);
            }
            if (__builtin_expect(prof, 0)) g_prof_cand_s += (cli_now_sec() - _tx1);
        }
    } else {
        for (uint32_t h = 0; h < n_hits; h++) {
            cli_process_seed_hit_scalar(ctx, t_v, t_len, q_v, q_len,
                                        ctx->stream_hits[h].pos1,
                                        st_base + (ctx->stream_hits[h].key >> 4), hp);
        }
    }
}

static void cli_search_csr_st(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp
) {
    cli_reset_diag_hash(ctx);
    cli_ensure_stream(ctx, CLI_STREAM_BATCH * 2u);

    const uint32_t seed_len   = ctx->seed_len;
    const uint32_t ag_bits    = ctx->ag_bits;
    const uint32_t with_trans = ctx->with_trans;
    const uint64_t mask_ry    = ctx->mask_ry;
    const uint64_t mask_ag    = ctx->mask_ag;
    const uint64_t * restrict bm   = ctx->csr_bm;
    const uint32_t * restrict rnk  = ctx->csr_rank;
    const uint32_t * restrict coff = ctx->csr_off;
    const uint32_t * restrict parr = ctx->pos_arr;
    const uint16_t * restrict r2b  = ctx->rank_to_ag_bit;

    uint32_t n_sh    = 0;
    uint32_t st_base = 0;

#define CSR_PROBE_ONE(ry_val, qag_val, pos2_val) \
    do { \
        uint32_t _ry_sh = (uint32_t)(ry_val) << ag_bits; \
        uint32_t _qag   = (uint32_t)(qag_val); \
        uint32_t _p2    = (uint32_t)(pos2_val); \
        if (__builtin_expect(_p2 - st_base >= (1u << 24), 0)) { \
            if (n_sh > 0u) { \
                cli_flush_stream_hits(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, st_base, n_sh, hp); \
                n_sh = 0; \
            } \
            st_base = _p2; \
        } \
        uint32_t _p2sh  = (_p2 - st_base) << 4; \
        uint32_t _k0    = _ry_sh | _qag; \
        if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) { \
            uint32_t _g = cli_csr_gid(bm, rnk, _k0); \
            uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
            if (__builtin_expect(n_sh + (_e - _b) > ctx->stream_cap, 0)) \
                cli_ensure_stream(ctx, n_sh + (_e - _b) + 4096u); \
            CliPackedHit * restrict _sh = ctx->stream_hits; \
            for (uint32_t _x = _b; _x < _e; _x++) { \
                _sh[n_sh].key  = _p2sh; \
                _sh[n_sh].pos1 = parr[_x]; \
                n_sh++; \
            } \
        } \
        if (with_trans == 1u) { \
            for (uint32_t _r = 0; _r < ag_bits; _r++) { \
                uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]); \
                if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) { \
                    uint32_t _g = cli_csr_gid(bm, rnk, _kt); \
                    uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
                    if (__builtin_expect(n_sh + (_e - _b) > ctx->stream_cap, 0)) \
                        cli_ensure_stream(ctx, n_sh + (_e - _b) + 4096u); \
                    CliPackedHit * restrict _sh = ctx->stream_hits; \
                    for (uint32_t _x = _b; _x < _e; _x++) { \
                        _sh[n_sh].key  = _p2sh; \
                        _sh[n_sh].pos1 = parr[_x]; \
                        n_sh++; \
                    } \
                } \
            } \
        } \
        if (__builtin_expect(n_sh >= CLI_STREAM_BATCH, 0)) { \
            cli_flush_stream_hits(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, st_base, n_sh, hp); \
            n_sh    = 0; \
            st_base = _p2; \
        } \
    } while (0)

    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t i = 0;

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_u2b0 = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
    const __m512i v_u2b1 = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
    uint8_t bbuf[64] __attribute__((aligned(64)));
#if defined(__AVX512BITALG__)
    const __m512i v_bit0   = _mm512_set1_epi8(1);
    const __m512i v_bit1   = _mm512_set1_epi8(2);
    const __m512i v_ctl_ry = _mm512_load_si512((const void *)ctx->ctl_ry);
    const __m512i v_ctl_ag = _mm512_load_si512((const void *)ctx->ctl_ag);
    const uint64_t rym4    = ctx->ry_mask4;
    const uint64_t agm4    = ctx->ag_mask4;
    static const uint64_t sh_init[8] __attribute__((aligned(64))) = { 0,0, 1,1, 2,2, 3,3 };
    const __m512i v_sh0 = _mm512_load_si512((const void *)sh_init);
    const __m512i v_sh4 = _mm512_set1_epi64(4);
    uint64_t ry_prev = 0, ag_prev = 0;
    uint32_t bitalg_ready = 0;
#endif

    for (; i + 64u <= q_len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(q_v + i));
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
        if (bad == 0ULL && run >= seed_len - 1u && bitalg_ready) {
            uint64_t ry_lo = (ry_prev >> 32) | (ry_cur << 32);
            uint64_t ag_lo = (ag_prev >> 32) | (ag_cur << 32);
            __m512i v_ry_lo = _mm512_set1_epi64((long long)ry_lo);
            __m512i v_ag_lo = _mm512_set1_epi64((long long)ag_lo);
            __m512i v_sh = v_sh0;
            for (uint32_t k = 0; k < 32u; k += 4u) {
                uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_lo, v_sh), v_ctl_ry) & rym4;
                uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_lo, v_sh), v_ctl_ag) & agm4;
                v_sh = _mm512_add_epi64(v_sh, v_sh4);
                CSR_PROBE_ONE(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                CSR_PROBE_ONE((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                CSR_PROBE_ONE((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                CSR_PROBE_ONE(r4 >> 48,             a4 >> 48,             i + k + 4u);
            }
            __m512i v_ry_hi = _mm512_set1_epi64((long long)ry_cur);
            __m512i v_ag_hi = _mm512_set1_epi64((long long)ag_cur);
            v_sh = v_sh0;
            for (uint32_t k = 32u; k < 64u; k += 4u) {
                uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_hi, v_sh), v_ctl_ry) & rym4;
                uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_hi, v_sh), v_ctl_ag) & agm4;
                v_sh = _mm512_add_epi64(v_sh, v_sh4);
                CSR_PROBE_ONE(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                CSR_PROBE_ONE((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                CSR_PROBE_ONE((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                CSR_PROBE_ONE(r4 >> 48,             a4 >> 48,             i + k + 4u);
            }
            _mm512_store_si512((void *)bbuf, v_b2);
            for (uint32_t k = 64u - (seed_len - 1u); k < 64u; k++) w = (w << 2) | (uint64_t)bbuf[k];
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
            if (run < seed_len - 1u) {
                uint32_t need = (seed_len - 1u) - run;
                for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
            }
            for (; k < 64u; k++) {
                w = (w << 2) | (uint64_t)bbuf[k];
                CSR_PROBE_ONE(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
            }
            run += 64u;
        } else {
            uint64_t bm_bad = (uint64_t)bad;
            for (uint32_t k = 0; k < 64u; k++) {
                if ((bm_bad >> k) & 1ULL) {
                    run = 0; w = 0;
                    k += (uint32_t)__builtin_ctzll(~(bm_bad >> k)) - 1u;
                } else {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    run++;
                    if (run >= seed_len) {
                        CSR_PROBE_ONE(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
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

    const s8 *u2b = upper_nuc_to_bits;
    for (; i < q_len; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0; w = 0; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= seed_len) {
            CSR_PROBE_ONE(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + 1u);
        }
    }

    if (n_sh > 0u) {
        cli_flush_stream_hits(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, st_base, n_sh, hp);
    }
#undef CSR_PROBE_ONE
}

// ---------- Exact --self Upper-Triangle Helpers & Specialized CSR Search ----------
// RC_P14_FLAGS bitmask (default 3):
//   bit 0 (1): 16 KiB L1d-resident per-RY-bucket monotonic AG offset table ag_off[4097] (2x16 KiB < 48 KiB SMT L1d)
//   bit 1 (2): Branchless 13-probe (b, e, kr) compaction + 2-probe-ahead pos_arr _mm_prefetch
static inline int cli_get_p14_flags(void) {
    static int checked = 0;
    static int flags   = 3;
    if (__builtin_expect(!checked, 0)) {
        const char *env = getenv("RC_P14_FLAGS");
        if (env && env[0]) flags = atoi(env);
        checked = 1;
    }
    return flags;
}

// In pos_arr[b .. e), positions are stored in strictly descending pos1 order.
// Returns the first index x in [b, e] such that parr[x] < lim1 (or e if none).
static inline uint32_t cli_csr_first_lt(
    const uint32_t * restrict parr,
    uint32_t b, uint32_t e, uint32_t lim1
) {
    if (parr[e - 1u] >= lim1) return e;
    if (parr[b] < lim1)       return b;
    uint32_t lo = b, hi = e - 1u;
    while (hi - lo > 1u) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (parr[mid] >= lim1) lo = mid;
        else                   hi = mid;
    }
    return hi;
}

static inline uint32_t cli_self_part_lim1(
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

static inline uint32_t cli_self_lim1(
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
    return cli_self_part_lim1(sp, pos2 - seed_len, seed_len, p_ix);
}

static uint32_t cli_filter_self_packed_hits(
    CliPackedHit * restrict hits,
    uint32_t n_hits,
    uint32_t pos2_base,
    int self_mode,
    uint64_t opp_sum,
    uint32_t seed_len,
    const seqpartition *q_sp
) {
    uint32_t dst = 0;
    if (self_mode == 1) {
        for (uint32_t i = 0; i < n_hits; i++) {
            uint32_t p2 = pos2_base + (hits[i].key >> 4);
            if (hits[i].pos1 < p2) hits[dst++] = hits[i];
        }
    } else if (self_mode == 2) {
        for (uint32_t i = 0; i < n_hits; i++) {
            uint32_t p2 = pos2_base + (hits[i].key >> 4);
            uint64_t v  = opp_sum - (uint64_t)p2;
            uint32_t lim1 = (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
            if (hits[i].pos1 < lim1) hits[dst++] = hits[i];
        }
    } else {
        uint32_t part_ix = 0;
        for (uint32_t i = 0; i < n_hits; i++) {
            uint32_t p2 = pos2_base + (hits[i].key >> 4);
            uint32_t lim1 = cli_self_part_lim1(q_sp, p2 - seed_len, seed_len, &part_ix);
            if (hits[i].pos1 < lim1) hits[dst++] = hits[i];
        }
    }
    return dst;
}

static inline uint32_t cli_tile_max_lim1(
    uint32_t tb, uint32_t te,
    int self_mode,
    uint64_t opp_sum,
    uint32_t seed_len,
    const seqpartition *q_sp
) {
    if (self_mode == 0) return UINT32_MAX;
    if (self_mode == 1) return te;
    if (self_mode == 2) {
        uint32_t p2_min = (tb + 1u > seed_len) ? (tb + 1u) : seed_len;
        uint64_t v = opp_sum - (uint64_t)p2_min;
        return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
    }
    if (te <= seed_len || q_sp == NULL || q_sp->p == NULL || q_sp->len == 0u) return UINT32_MAX;
    uint32_t s2_max = te - seed_len;
    const partition * restrict pp = q_sp->p;
    uint32_t lo = 0u, hi = q_sp->len;
    while (hi - lo > 1u) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (s2_max <= pp[mid].sepBefore) hi = mid;
        else                             lo = mid;
    }
    uint64_t v = (uint64_t)pp[lo].sepAfter + (uint64_t)seed_len;
    return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
}

static void cli_search_csr_st_self(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    int self_mode,
    uint64_t opp_sum,
    const seqpartition *q_sp
) {
    cli_reset_diag_hash(ctx);
    cli_ensure_stream(ctx, CLI_STREAM_BATCH * 2u);

    const uint32_t seed_len   = ctx->seed_len;
    const uint32_t ag_bits    = ctx->ag_bits;
    const uint32_t with_trans = ctx->with_trans;
    const uint64_t mask_ry    = ctx->mask_ry;
    const uint64_t mask_ag    = ctx->mask_ag;
    const uint64_t * restrict bm   = ctx->csr_bm;
    const uint32_t * restrict rnk  = ctx->csr_rank;
    const uint32_t * restrict coff = ctx->csr_off;
    const uint32_t * restrict parr = ctx->pos_arr;
    const uint16_t * restrict r2b  = ctx->rank_to_ag_bit;

    uint32_t n_sh    = 0;
    uint32_t st_base = 0;
    uint32_t part_ix = 0;

#define CSR_PROBE_ONE_SELF(ry_val, qag_val, pos2_val) \
    do { \
        uint32_t _ry_sh = (uint32_t)(ry_val) << ag_bits; \
        uint32_t _qag   = (uint32_t)(qag_val); \
        uint32_t _p2    = (uint32_t)(pos2_val); \
        uint32_t _lim1  = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix); \
        if (__builtin_expect(_p2 - st_base >= (1u << 24), 0)) { \
            if (n_sh > 0u) { \
                cli_flush_stream_hits(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, st_base, n_sh, hp); \
                n_sh = 0; \
            } \
            st_base = _p2; \
        } \
        uint32_t _p2sh  = (_p2 - st_base) << 4; \
        uint32_t _k0    = _ry_sh | _qag; \
        if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) { \
            uint32_t _g = cli_csr_gid(bm, rnk, _k0); \
            uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
            uint32_t _s = cli_csr_first_lt(parr, _b, _e, _lim1); \
            if (_s < _e) { \
                if (__builtin_expect(n_sh + (_e - _s) > ctx->stream_cap, 0)) \
                    cli_ensure_stream(ctx, n_sh + (_e - _s) + 4096u); \
                CliPackedHit * restrict _sh = ctx->stream_hits; \
                for (uint32_t _x = _s; _x < _e; _x++) { \
                    _sh[n_sh].key  = _p2sh; \
                    _sh[n_sh].pos1 = parr[_x]; \
                    n_sh++; \
                } \
            } \
        } \
        if (with_trans == 1u) { \
            for (uint32_t _r = 0; _r < ag_bits; _r++) { \
                uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]); \
                if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) { \
                    uint32_t _g = cli_csr_gid(bm, rnk, _kt); \
                    uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
                    uint32_t _s = cli_csr_first_lt(parr, _b, _e, _lim1); \
                    if (_s < _e) { \
                        if (__builtin_expect(n_sh + (_e - _s) > ctx->stream_cap, 0)) \
                            cli_ensure_stream(ctx, n_sh + (_e - _s) + 4096u); \
                        CliPackedHit * restrict _sh = ctx->stream_hits; \
                        for (uint32_t _x = _s; _x < _e; _x++) { \
                            _sh[n_sh].key  = _p2sh; \
                            _sh[n_sh].pos1 = parr[_x]; \
                            n_sh++; \
                        } \
                    } \
                } \
            } \
        } \
        if (__builtin_expect(n_sh >= CLI_STREAM_BATCH, 0)) { \
            cli_flush_stream_hits(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, st_base, n_sh, hp); \
            n_sh    = 0; \
            st_base = _p2; \
        } \
    } while (0)

    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t i = 0;

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_u2b0 = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
    const __m512i v_u2b1 = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
    uint8_t bbuf[64] __attribute__((aligned(64)));
#if defined(__AVX512BITALG__)
    const __m512i v_bit0   = _mm512_set1_epi8(1);
    const __m512i v_bit1   = _mm512_set1_epi8(2);
    const __m512i v_ctl_ry = _mm512_load_si512((const void *)ctx->ctl_ry);
    const __m512i v_ctl_ag = _mm512_load_si512((const void *)ctx->ctl_ag);
    const uint64_t rym4    = ctx->ry_mask4;
    const uint64_t agm4    = ctx->ag_mask4;
    static const uint64_t sh_init[8] __attribute__((aligned(64))) = { 0,0, 1,1, 2,2, 3,3 };
    const __m512i v_sh0 = _mm512_load_si512((const void *)sh_init);
    const __m512i v_sh4 = _mm512_set1_epi64(4);
    uint64_t ry_prev = 0, ag_prev = 0;
    uint32_t bitalg_ready = 0;
#endif

    for (; i + 64u <= q_len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(q_v + i));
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
        if (bad == 0ULL && run >= seed_len - 1u && bitalg_ready) {
            uint64_t ry_lo = (ry_prev >> 32) | (ry_cur << 32);
            uint64_t ag_lo = (ag_prev >> 32) | (ag_cur << 32);
            __m512i v_ry_lo = _mm512_set1_epi64((long long)ry_lo);
            __m512i v_ag_lo = _mm512_set1_epi64((long long)ag_lo);
            __m512i v_sh = v_sh0;
            for (uint32_t k = 0; k < 32u; k += 4u) {
                uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_lo, v_sh), v_ctl_ry) & rym4;
                uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_lo, v_sh), v_ctl_ag) & agm4;
                v_sh = _mm512_add_epi64(v_sh, v_sh4);
                CSR_PROBE_ONE_SELF(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                CSR_PROBE_ONE_SELF((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                CSR_PROBE_ONE_SELF((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                CSR_PROBE_ONE_SELF(r4 >> 48,             a4 >> 48,             i + k + 4u);
            }
            __m512i v_ry_hi = _mm512_set1_epi64((long long)ry_cur);
            __m512i v_ag_hi = _mm512_set1_epi64((long long)ag_cur);
            v_sh = v_sh0;
            for (uint32_t k = 32u; k < 64u; k += 4u) {
                uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_hi, v_sh), v_ctl_ry) & rym4;
                uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_hi, v_sh), v_ctl_ag) & agm4;
                v_sh = _mm512_add_epi64(v_sh, v_sh4);
                CSR_PROBE_ONE_SELF(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                CSR_PROBE_ONE_SELF((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                CSR_PROBE_ONE_SELF((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                CSR_PROBE_ONE_SELF(r4 >> 48,             a4 >> 48,             i + k + 4u);
            }
            _mm512_store_si512((void *)bbuf, v_b2);
            for (uint32_t k = 64u - (seed_len - 1u); k < 64u; k++) w = (w << 2) | (uint64_t)bbuf[k];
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
            if (run < seed_len - 1u) {
                uint32_t need = (seed_len - 1u) - run;
                for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
            }
            for (; k < 64u; k++) {
                w = (w << 2) | (uint64_t)bbuf[k];
                CSR_PROBE_ONE_SELF(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
            }
            run += 64u;
        } else {
            uint64_t bm_bad = (uint64_t)bad;
            for (uint32_t k = 0; k < 64u; k++) {
                if ((bm_bad >> k) & 1ULL) {
                    run = 0; w = 0;
                    k += (uint32_t)__builtin_ctzll(~(bm_bad >> k)) - 1u;
                } else {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    run++;
                    if (run >= seed_len) {
                        CSR_PROBE_ONE_SELF(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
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

    const s8 *u2b = upper_nuc_to_bits;
    for (; i < q_len; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0; w = 0; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= seed_len) {
            CSR_PROBE_ONE_SELF(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + 1u);
        }
    }

    if (n_sh > 0u) {
        cli_flush_stream_hits(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, st_base, n_sh, hp);
    }
#undef CSR_PROBE_ONE_SELF
}

// ---------- Deterministic Multi-Threaded CSR Search (Exact hDiag-Cacheline Partitioning) ----------
typedef struct {
    CliPackedHit *data;
    uint32_t      len;
    uint32_t      cap;
} MtHitVec;

typedef struct {
    uint64_t ord;
    uint32_t hsp_pos1;
    uint32_t hsp_pos2;
    uint32_t hsp_len;
    score    sim;
} MtHspOut;

typedef struct {
    MtHspOut *data;
    uint32_t  len;
    uint32_t  cap;
} MtHspVec;

#define CLI_MT_OUTBOX_SB 16u

static inline void mt_hitvec_push(MtHitVec *v, uint32_t key, uint32_t pos1) {
    if (__builtin_expect(v->len >= v->cap, 0)) {
        uint32_t nc = v->cap ? v->cap * 2u : 4096u;
        v->data = (CliPackedHit *)realloc(v->data, (size_t)nc * sizeof(CliPackedHit));
        if (!v->data) { perror("realloc MtHitVec"); exit(1); }
        v->cap = nc;
    }
    v->data[v->len].key  = key;
    v->data[v->len].pos1 = pos1;
    v->len++;
}

typedef struct {
    CliPackedHit slot[CLI_MT_OUTBOX_SB][CLI_MAX_THREADS][8] __attribute__((aligned(64)));
    uint8_t      cnt [CLI_MT_OUTBOX_SB][CLI_MAX_THREADS];
} MtSbWcStaging;

static void mt_hitvec_grow_sb64(MtHitVec *v) {
    _mm_sfence();
    uint32_t nc = v->cap ? (v->cap * 2u) : 512u;
    CliPackedHit *nd = (CliPackedHit *)cli_alloc64((size_t)nc * sizeof(CliPackedHit));
    if (v->data && v->len > 0u) {
        memcpy(nd, v->data, (size_t)v->len * sizeof(CliPackedHit));
    }
    free(v->data);
    v->data = nd;
    v->cap  = nc;
}

static inline void mt_hitvec_push_sb_wc(
    MtHitVec * restrict my_sb,
    CliPackedHit (* restrict wc_sb)[8],
    uint8_t * restrict wc_cnt,
    uint32_t ow,
    uint32_t key,
    uint32_t pos1
) {
    uint8_t c = wc_cnt[ow];
    wc_sb[ow][c].key  = key;
    wc_sb[ow][c].pos1 = pos1;
    c++;
    if (__builtin_expect(c == 8u, 0)) {
        MtHitVec *v = &my_sb[ow];
        if (__builtin_expect(v->len + 8u > v->cap, 0)) {
            mt_hitvec_grow_sb64(v);
        }
#if defined(__AVX512F__)
        __m512i vline = _mm512_load_si512((const void *)wc_sb[ow]);
        _mm512_stream_si512((__m512i *)(v->data + v->len), vline);
#elif defined(__AVX2__)
        __m256i vl0 = _mm256_load_si256((const __m256i *)&wc_sb[ow][0]);
        __m256i vl1 = _mm256_load_si256((const __m256i *)&wc_sb[ow][4]);
        _mm256_stream_si256((__m256i *)(v->data + v->len),      vl0);
        _mm256_stream_si256((__m256i *)(v->data + v->len + 4u), vl1);
#else
        memcpy(v->data + v->len, wc_sb[ow], 8u * sizeof(CliPackedHit));
#endif
        v->len += 8u;
        c = 0u;
    }
    wc_cnt[ow] = c;
}

static inline void mt_hitvec_flush_sb_wc(
    MtHitVec (* restrict my_out_sb)[CLI_MAX_THREADS],
    MtSbWcStaging * restrict wc,
    uint32_t n_sb,
    uint32_t nth
) {
    for (uint32_t sb = 0; sb < n_sb; sb++) {
        for (uint32_t w = 0; w < nth; w++) {
            uint8_t c = wc->cnt[sb][w];
            if (c > 0u) {
                MtHitVec *v = &my_out_sb[sb][w];
                if (__builtin_expect(v->len + (uint32_t)c > v->cap, 0)) {
                    mt_hitvec_grow_sb64(v);
                }
                memcpy(v->data + v->len, wc->slot[sb][w], (size_t)c * sizeof(CliPackedHit));
                v->len += (uint32_t)c;
                wc->cnt[sb][w] = 0u;
            }
        }
    }
    _mm_sfence();
}

static inline void mt_hspvec_push(MtHspVec *v, uint64_t ord, uint32_t p1, uint32_t p2, uint32_t len, score sim) {
    if (__builtin_expect(v->len >= v->cap, 0)) {
        uint32_t nc = v->cap ? v->cap * 2u : 256u;
        v->data = (MtHspOut *)realloc(v->data, (size_t)nc * sizeof(MtHspOut));
        if (!v->data) { perror("realloc MtHspVec"); exit(1); }
        v->cap = nc;
    }
    v->data[v->len].ord      = ord;
    v->data[v->len].hsp_pos1 = p1;
    v->data[v->len].hsp_pos2 = p2;
    v->data[v->len].hsp_len  = len;
    v->data[v->len].sim      = sim;
    v->len++;
}

static int cmp_mt_hsp_ord(const void *pa, const void *pb) {
    uint64_t a = ((const MtHspOut *)pa)->ord;
    uint64_t b = ((const MtHspOut *)pb)->ord;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static __attribute__((noinline)) uint32_t cli_s2_join_tiled_buf(
    const FastCliEngine *ctx,
    const uint32_t * restrict q_ry_off,
    const uint32_t * restrict q_pk32,
    uint32_t * restrict ag_head32,
    uint32_t * restrict ag_next32,
    CliPackedHit **p_hits_a,
    CliPackedHit **p_hits_b,
    uint32_t *p_hits_cap,
    uint32_t tile_max_lim1
);

#define CLI_MAX_L3_TILES 512u

static int cli_get_tile_lockstep(void) {
    const char *env = getenv("RC_LASTZ_TILE_LOCKSTEP");
    if (env && env[0]) return (env[0] != '0') ? 1 : 0;
    return 0;
}

static uint32_t cli_get_l3_tile_bases(uint32_t t_len) {
    static _Atomic uint64_t cached_llc = 0ULL;
    const char *env_mbp = getenv("RC_LASTZ_TILE_MBP");
    if (env_mbp && env_mbp[0]) {
        long long mb = atoll(env_mbp);
        if (mb <= 0) return 0u;
        long long bp = mb << 20;
        return (bp < 65536LL ? 65536u : (bp > (1LL << 28) ? (1u << 28) : (uint32_t)bp));
    }
    const char *env = getenv("RC_LASTZ_TILE_BP");
    if (env && env[0]) {
        long long ev = atoll(env);
        return (ev <= 0) ? 0u : (ev < 65536LL ? 65536u : (ev > (1LL << 28) ? (1u << 28) : (uint32_t)ev));
    }

    uint64_t llc_bytes = atomic_load_explicit(&cached_llc, memory_order_relaxed);
    if (llc_bytes == 0ULL) {
        llc_bytes = 54ULL * 1024ULL * 1024ULL;
        FILE *fp = fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r");
        if (fp) {
            unsigned long long val = 0;
            char unit = 0;
            if (fscanf(fp, "%llu%c", &val, &unit) >= 1 && val > 0ULL) {
                if (unit == 'K' || unit == 'k')      llc_bytes = val * 1024ULL;
                else if (unit == 'M' || unit == 'm') llc_bytes = val * 1024ULL * 1024ULL;
                else                                 llc_bytes = val;
            }
            fclose(fp);
        }
        atomic_store_explicit(&cached_llc, llc_bytes, memory_order_relaxed);
    }

    int wps = g_workers_per_sock;
    const char *wps_env = getenv("RC_WORKERS_PER_SOCKET");
    if (wps_env && wps_env[0]) {
        int ev = atoi(wps_env);
        if (ev >= 1 && ev <= 32) wps = ev;
    }
    if (wps < 1) wps = 1;

    /* Account for dualSub workers sharing the socket LLC:
     * Note when g_ext_shm_mode != 0 and t_cls4 is physically shared in PIPT L3 across dualSub workers,
     * only ONE physical copy of t_cls4 occupies L3; when workers hold distinct targets (or private t_cls4),
     * each worker gets eff_llc = llc_bytes / wps. Retain targets whose per-socket t_cls4 footprint fits
     * within 2.0x eff_llc (e.g., 54 MiB/2 * 2 = 54 MiB >= 47.7 MiB for 100 Mbp chunks) on the faster
     * single-pass L2-sub-binned path (which pre-filters ~35% covered hits in 2 cycles via oldDiagEnd!),
     * and tile larger targets into L3-resident chunks. */
    uint64_t eff_llc = llc_bytes / (uint64_t)wps;
    uint64_t tcls4_bytes = (uint64_t)(t_len >> 1);
    if (tcls4_bytes <= eff_llc * 2ULL) return 0u;
    if (eff_llc >= 22ULL * 1024ULL * 1024ULL) {
        return (1u << 23); //  8,388,608 bp (4.0 MiB t_cls4 per worker -> 8 MiB across dualSub=2)
    } else if (eff_llc >= 10ULL * 1024ULL * 1024ULL) {
        return (1u << 22); //  4,194,304 bp (2.0 MiB t_cls4 per worker)
    } else {
        return (1u << 21); //  2,097,152 bp (1.0 MiB t_cls4 per worker)
    }
}

// Fused outbox gather + stable L1/L2-resident radix sort (eliminates full-buffer memcpy pass over 12.5B hits!)
static CliPackedHit *cli_gather_and_sort_outbox(
    const MtHitVec (*outbox)[CLI_MAX_THREADS],
    uint32_t nth, uint32_t tid,
    CliPackedHit *a, CliPackedHit *b,
    uint32_t tot_in, int need_sort, uint32_t max_key
) {
    if (!need_sort || tot_in <= 32u) {
        uint32_t w_off = 0u;
        for (uint32_t c = 0; c < nth; c++) {
            uint32_t cl = outbox[c][tid].len;
            if (cl > 0u) {
                memcpy(a + w_off, outbox[c][tid].data, (size_t)cl * sizeof(CliPackedHit));
                w_off += cl;
            }
        }
        return need_sort ? cli_radix_sort_hits(a, b, tot_in, max_key) : a;
    }

    if (max_key < (1u << 18)) {
        uint32_t cnt0[512], cnt1[512];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (uint32_t c = 0; c < nth; c++) {
            const CliPackedHit * restrict src = outbox[c][tid].data;
            const uint32_t cl = outbox[c][tid].len;
            for (uint32_t i = 0; i < cl; i++) {
                uint32_t k = src[i].key;
                cnt0[k & 511u]++;
                cnt1[k >> 9]++;
            }
        }
        uint32_t sum = 0u;
        for (uint32_t i = 0; i < 512u; i++) { uint32_t v = cnt0[i]; cnt0[i] = sum; sum += v; }
        for (uint32_t c = 0; c < nth; c++) {
            const CliPackedHit * restrict src = outbox[c][tid].data;
            const uint32_t cl = outbox[c][tid].len;
            for (uint32_t i = 0; i < cl; i++) {
                CliPackedHit h = src[i];
                b[cnt0[h.key & 511u]++] = h;
            }
        }
        if (cnt1[b[0].key >> 9] == tot_in) return b;
        sum = 0u;
        for (uint32_t i = 0; i < 512u; i++) { uint32_t v = cnt1[i]; cnt1[i] = sum; sum += v; }
        for (uint32_t i = 0; i < tot_in; i++) {
            CliPackedHit h = b[i];
            a[cnt1[h.key >> 9]++] = h;
        }
        return a;
    }

    if (max_key < (1u << 22)) {
        uint32_t cnt0[2048], cnt1[2048];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (uint32_t c = 0; c < nth; c++) {
            const CliPackedHit * restrict src = outbox[c][tid].data;
            const uint32_t cl = outbox[c][tid].len;
            for (uint32_t i = 0; i < cl; i++) {
                uint32_t k = src[i].key;
                cnt0[k & 2047u]++;
                cnt1[k >> 11]++;
            }
        }
        uint32_t sum = 0u;
        for (uint32_t i = 0; i < 2048u; i++) { uint32_t v = cnt0[i]; cnt0[i] = sum; sum += v; }
        for (uint32_t c = 0; c < nth; c++) {
            const CliPackedHit * restrict src = outbox[c][tid].data;
            const uint32_t cl = outbox[c][tid].len;
            for (uint32_t i = 0; i < cl; i++) {
                CliPackedHit h = src[i];
                b[cnt0[h.key & 2047u]++] = h;
            }
        }
        if (cnt1[b[0].key >> 11] == tot_in) return b;
        sum = 0u;
        for (uint32_t i = 0; i < 2048u; i++) { uint32_t v = cnt1[i]; cnt1[i] = sum; sum += v; }
        for (uint32_t i = 0; i < tot_in; i++) {
            CliPackedHit h = b[i];
            a[cnt1[h.key >> 11]++] = h;
        }
        return a;
    }

    uint32_t w_off = 0u;
    for (uint32_t c = 0; c < nth; c++) {
        uint32_t cl = outbox[c][tid].len;
        if (cl > 0u) {
            memcpy(a + w_off, outbox[c][tid].data, (size_t)cl * sizeof(CliPackedHit));
            w_off += cl;
        }
    }
    return cli_radix_sort_hits(a, b, tot_in, max_key);
}

#if defined(__AVX512BW__)
// Pass A of Virtual Target L3 Tiling:
// All socket threads evaluate one 8 MiB t_cls4 tile at a time (100% L3 + STLB hit rate!).
// Writes xres[h] in [1..32] (= exact rightScanned) when rightward X-drop drops within 32 bp AND
// unblocked leftward X-drop drops within 64 bp with score < hsp_s - rightScore (99.85% of hits);
// writes 0xFFFFu for the <0.15% boundary/long-right/candidate/sentinel hits for exact Pass B evaluation.
static __attribute__((noinline)) void cli_eval_virtual_tile_unblocked_avx512(
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    int xdrop8_safe,
    int has_sentinel,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base,
    const CliPackedHit * restrict tile_hits,
    const uint32_t * restrict tile_hidx,
    uint32_t n_tile_hits,
    uint16_t * restrict xres
) {
    static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
         0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
    static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};
    static const int16_t rev32_idx_arr[32] __attribute__((aligned(64))) = {
        31,30,29,28,27,26,25,24, 23,22,21,20,19,18,17,16,
        15,14,13,12,11,10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0};

    const __m512i v_sub_lo   = _mm512_load_si512((const void *)(msub64 +  0));
    const __m512i v_sub_hi   = _mm512_load_si512((const void *)(msub64 + 32));
    const __m512i v_idx_c02  = _mm512_load_si512((const void *)idx_c02_arr);
    const __m512i v_idx_c1   = _mm512_load_si512((const void *)idx_c1_arr);
    const __m512i v_rev32    = _mm512_load_si512((const void *)rev32_idx_arr);
    const __m512i v_nib_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_nib_38   = _mm512_set1_epi8(0x38);
    const __m512i v_zero        = _mm512_setzero_si512();
    const __m512i v_xdrop16     = _mm512_set1_epi16((int16_t)xDrop);
    const __m512i v_neg_xdrop16 = _mm512_set1_epi16((int16_t)(-xDrop));
    const __m512i v_sent_thr    = _mm512_set1_epi16(16384);
    CLI_P15_INIT_LOCALS(msub8, xDrop)
    const int hard_stop_exact = (xdrop8_safe == 2) && !has_sentinel;

    for (uint32_t i = 0; i < n_tile_hits; i++) {
        if (__builtin_expect(i + 12u < n_tile_hits, 1)) {
            uint32_t np1 = tile_hits[i + 12u].pos1;
            int32_t  spf = (int32_t)(np1 >> 1) - 32;
            _mm_prefetch((const char *)&t_cls[spf > 0 ? spf : 0], _MM_HINT_T0);
        }

        uint32_t h    = tile_hidx[i];
        uint32_t pos1 = tile_hits[i].pos1;
        uint32_t pos2 = pos2_base + (tile_hits[i].key >> 4);

        uint32_t max_left_ub = (pos1 < pos2) ? pos1 : pos2;
        uint32_t rem1 = t_len - pos1;
        uint32_t rem2 = q_len - pos2;
        uint32_t max_right = (rem1 < rem2) ? rem1 : rem2;

        if (__builtin_expect((max_right < 32u) | (max_left_ub < 64u), 0)) {
            xres[h] = 0xFFFFu;
            continue;
        }

        const uint32_t p1_odd = pos1 & 1u;
        __m512i vraw96  = _mm512_loadu_si512((const void *)(t_cls + ((pos1 - 64u) >> 1)));
        __m512i v_even  = _mm512_slli_epi16(_mm512_and_si512(vraw96, v_nib_0f), 3);
        __m512i v_odd   = _mm512_and_si512(_mm512_srli_epi16(vraw96, 1), v_nib_38);

        __m256i vr_t = cli_unpack_eo_r32(v_even, v_odd, p1_odd);
        __m256i vr8  = _mm256_or_si256(vr_t, _mm256_loadu_si256((const __m256i *)(q_cls + pos2)));
        __m512i v_p  = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);
        if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(v_p, v_sent_thr) != 0u) {
            xres[h] = 0xFFFFu;
            continue;
        }

        v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
        v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
        v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));
        v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
        v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));

        __m512i v_m = _mm512_max_epi16(v_p, v_zero);
        v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
        v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
        v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
        v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
        v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));

        __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_subs_epi16(v_m, v_xdrop16));
        if (__builtin_expect(dropped == 0u, 0)) {
            xres[h] = 0xFFFFu;
            continue;
        }

        int stop_k = __builtin_ctz((uint32_t)dropped);
        uint16_t rightScanned = (uint16_t)(stop_k + 1);
        __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)stop_k), v_m);
        score rightScore = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
        score need_left = hsp_s - rightScore;
        if (__builtin_expect(need_left <= 0, 0)) {
            xres[h] = 0xFFFFu;
            continue;
        }

        __m256i vl0_8, vl1_8;
        if (__builtin_expect(xdrop8_safe != 0, 1)) {
            __m512i vl64 = v_zero;
            int32_t lscore64 = 0, lrel64 = 0;
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
            int32_t dbg_ub = 0;
            int dbg_stage  = 0;
            int vr = cli_vnni_left64_exact4_from_eo(
                v_even, v_odd, p1_odd, q_cls, pos2, v_zero,
                CLI_P15_ARGS hard_stop_exact, max_sub, need_left,
                &lscore64, &lrel64, &vl64, &dbg_ub, &dbg_stage);
            (void)dbg_ub; (void)dbg_stage;
#else
            int vr = cli_vnni_left64_exact4_from_eo(
                v_even, v_odd, p1_odd, q_cls, pos2, v_zero,
                CLI_P15_ARGS hard_stop_exact, max_sub, need_left,
                &lscore64, &lrel64, &vl64);
#endif
            if (__builtin_expect(vr == 0, 1)) {
                xres[h] = rightScanned;
                continue;
            }
            if (__builtin_expect(vr > 0, 1)) {
                xres[h] = 0xFFFFu;
                continue;
            }
            vl0_8 = _mm512_extracti64x4_epi64(vl64, 1);
            vl1_8 = _mm512_castsi512_si256(vl64);
        } else {
            __m512i vl64_fb = _mm512_or_si512(cli_unpack_eo_l64(v_even, v_odd, p1_odd),
                                              _mm512_loadu_si512((const void *)(q_cls + pos2 - 64u)));
            vl0_8 = _mm512_extracti64x4_epi64(vl64_fb, 1);
            vl1_8 = _mm512_castsi512_si256(vl64_fb);
        }

        __m512i v_l0 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl0_8), v_sub_hi);
        if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(v_l0, v_sent_thr) != 0u) {
            xres[h] = 0xFFFFu;
            continue;
        }
        {
            uint32_t hs32 = (uint32_t)_mm512_cmplt_epi16_mask(v_l0, v_neg_xdrop16);
            if (hs32 != 0u) {
                uint32_t u_stop = (uint32_t)__builtin_clz(hs32);
                if (__builtin_expect((int64_t)u_stop * (int64_t)max_sub < (int64_t)need_left, 1)) {
                    xres[h] = rightScanned;
                    continue;
                }
            }
        }

        __m512i v_lp0 = _mm512_permutexvar_epi16(v_rev32, v_l0);
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 2));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 4));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 8));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lp0));
        v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lp0));

        __m512i v_lm0 = _mm512_max_epi16(v_lp0, v_zero);
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 2));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 4));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 8));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lm0));
        v_lm0 = _mm512_max_epi16(v_lm0, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lm0));

        __mmask32 ldr0 = _mm512_cmplt_epi16_mask(v_lp0, _mm512_subs_epi16(v_lm0, v_xdrop16));
        if (__builtin_expect(ldr0 != 0u, 1)) {
            int lk0 = __builtin_ctz((uint32_t)ldr0);
            __m512i v_lmb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk0), v_lm0);
            score ubLeft = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb), 0);
            xres[h] = (__builtin_expect(ubLeft < need_left, 1)) ? rightScanned : 0xFFFFu;
            continue;
        }

        int16_t lm31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lm0, 3), 7);
        if (__builtin_expect((score)lm31 >= need_left, 0)) {
            xres[h] = 0xFFFFu;
            continue;
        }
        int16_t lp31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lp0, 3), 7);
        int32_t lrel = (int32_t)lp31 - (int32_t)lm31;

        __m512i v_l1  = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl1_8), v_sub_hi);
        if (__builtin_expect(has_sentinel, 0) && _mm512_cmpgt_epi16_mask(v_l1, v_sent_thr) != 0u) {
            xres[h] = 0xFFFFu;
            continue;
        }
        {
            uint32_t hs32_1 = (uint32_t)_mm512_cmplt_epi16_mask(v_l1, v_neg_xdrop16);
            if (hs32_1 != 0u) {
                uint32_t u1 = (uint32_t)__builtin_clz(hs32_1);
                if (__builtin_expect((int64_t)lm31 + (int64_t)lrel + (int64_t)u1 * (int64_t)max_sub < (int64_t)need_left, 1)) {
                    xres[h] = rightScanned;
                    continue;
                }
            }
        }

        __m512i v_lp1 = _mm512_permutexvar_epi16(v_rev32, v_l1);
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 2));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 4));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 8));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lp1));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lp1));
        v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_set1_epi16((int16_t)lrel));

        __m512i v_lm1 = _mm512_max_epi16(v_lp1, v_zero);
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 2));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 4));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 8));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lm1));
        v_lm1 = _mm512_max_epi16(v_lm1, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lm1));

        __mmask32 ldr1 = _mm512_cmplt_epi16_mask(v_lp1, _mm512_subs_epi16(v_lm1, v_xdrop16));
        if (__builtin_expect(ldr1 != 0u, 1)) {
            int lk1 = __builtin_ctz((uint32_t)ldr1);
            __m512i v_lmb1 = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk1), v_lm1);
            score ubLeft = (score)lm31 + (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb1), 0);
            xres[h] = (__builtin_expect(ubLeft < need_left, 1)) ? rightScanned : 0xFFFFu;
            continue;
        }

        xres[h] = 0xFFFFu;
    }
}
#endif

// Low-latency user-space sense-reversing barrier (eliminates ~400,000 kernel futex syscalls across super-tiles!)
typedef struct {
    _Atomic uint32_t arrived __attribute__((aligned(64)));
    _Atomic uint32_t sense   __attribute__((aligned(64)));
    uint32_t         nth;
} CliSpinBarrier;

static inline void cli_spin_barrier_init(CliSpinBarrier *b, uint32_t nth) {
    atomic_store_explicit(&b->arrived, 0u, memory_order_relaxed);
    atomic_store_explicit(&b->sense,   0u, memory_order_relaxed);
    b->nth = nth;
}

static inline void cli_spin_barrier_wait(CliSpinBarrier *b) {
    if (b->nth <= 1u) return;
    uint32_t s = atomic_load_explicit(&b->sense, memory_order_acquire);
    if (atomic_fetch_add_explicit(&b->arrived, 1u, memory_order_acq_rel) + 1u == b->nth) {
        atomic_store_explicit(&b->arrived, 0u, memory_order_relaxed);
        atomic_store_explicit(&b->sense, s ^ 1u, memory_order_release);
    } else {
        uint32_t spins = 0u;
        while (atomic_load_explicit(&b->sense, memory_order_acquire) == s) {
            _mm_pause();
            if (__builtin_expect(++spins >= 8192u, 0)) {
                spins = 0u;
                sched_yield();
            }
        }
    }
}

static inline void cli_futex_wait_eq(const _Atomic uint32_t *futex_word, uint32_t target_val) {
    for (;;) {
        uint32_t cur = atomic_load_explicit((_Atomic uint32_t *)futex_word, memory_order_acquire);
        if (cur == target_val) return;
#ifdef FUTEX_WAIT_PRIVATE
        (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAIT_PRIVATE, (int)cur, NULL, NULL, 0);
#else
        (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAIT, (int)cur, NULL, NULL, 0);
#endif
    }
}

static inline void cli_futex_wake_all(_Atomic uint32_t *futex_word, uint32_t new_val) {
    atomic_store_explicit(futex_word, new_val, memory_order_release);
#ifdef FUTEX_WAKE_PRIVATE
    (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#else
    (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAKE, INT_MAX, NULL, NULL, 0);
#endif
}

typedef struct {
    FastCliEngine       *ctx;
    const u8            *t_v;
    const u8            *t_cls;
    uint32_t             t_len;
    const u8            *q_v;
    const u8            *q_cls;
    uint32_t             q_len;
    hitprocinfo         *hp;
    int                  nth;
    int                  nth_p2;
    int                  job_mode; // 0 = single long query, 1 = multi-query short batch, 2 = generic par_fn
    int                  use_tiled;
    int                  self_mode;
    int                  has_sentinel;
    uint64_t             opp_sum;
    const seqpartition  *q_sp;
    CliSpinBarrier       bar;
    CliSpinBarrier       bar_p2;
    _Atomic uint32_t     p2_futex_gen __attribute__((aligned(64)));
    void               (*par_fn)(int tid, int nth, void *arg);
    void                *par_arg;

    // Persistent worker pool state (eliminates repeated pthread_create & 64x64 outbox malloc/free!)
    int                  pool_nth;
    int                  n_phys_in_pool;
    int                  ordered_cpus[CLI_MAX_THREADS];
    int                  n_ordered_cpus;
    int                  pinned_1to1;
    _Atomic int          shutdown;
    _Atomic uint32_t     job_gen          __attribute__((aligned(64)));
    _Atomic int          sleeping_workers;
    _Atomic int          done_workers     __attribute__((aligned(64)));
    _Atomic int          main_waiting;
    _Atomic uint32_t     next_ry  __attribute__((aligned(64)));
    _Atomic uint32_t     next_wbk __attribute__((aligned(64)));
    pthread_mutex_t      mtx;
    pthread_cond_t       cv_start;
    pthread_cond_t       cv_done;
    pthread_t            ths[CLI_MAX_THREADS];
    CliHspCand          *w_local_cand[CLI_MAX_THREADS];
    CliPackedHit        *w_hits_a    [CLI_MAX_THREADS];
    CliPackedHit        *w_hits_b    [CLI_MAX_THREADS];
    uint32_t             w_hits_cap  [CLI_MAX_THREADS];
    uint16_t            *w_xres      [CLI_MAX_THREADS];
    uint32_t            *w_tile_idx  [CLI_MAX_THREADS];
    uint32_t             w_tile_cap  [CLI_MAX_THREADS];
    uint32_t            *w_tile_off  [CLI_MAX_THREADS];
    uint64_t            *w_qpack     [CLI_MAX_THREADS];
    uint32_t            *w_qpk32     [CLI_MAX_THREADS];
    uint64_t            *w_b_qpk64   [CLI_MAX_THREADS];
    uint32_t             w_b_qpk64_cap[CLI_MAX_THREADS];
    uint32_t             w_qcap      [CLI_MAX_THREADS];
    uint32_t            *w_ry_off    [CLI_MAX_THREADS];
    uint32_t            *w_ry_cur    [CLI_MAX_THREADS];
    uint32_t            *w_ry_tmp    [CLI_MAX_THREADS];
    uint64_t            *w_diag_tab  [CLI_MAX_THREADS];
    uint32_t             w_diag_epoch[CLI_MAX_THREADS];
    MtSbWcStaging       *w_sb_wc     [CLI_MAX_THREADS];

    // Multi-query short/medium batch state (up to CLI_BATCH_MAX_SLOTS = 65536 strand slots via unified Q_cat stream)
    uint32_t             b_n_slots;
    u8                  *b_slot_rc     [CLI_BATCH_MAX_SLOTS];
    uint32_t             b_slot_cat_off[CLI_BATCH_MAX_SLOTS + 1u];
    uint32_t             b_slot_hsp_off[CLI_BATCH_MAX_SLOTS];
    uint32_t             b_slot_hsp_cnt[CLI_BATCH_MAX_SLOTS];
    MtHspVec             b_out_hsps;

    MtHitVec             outbox   [CLI_MAX_THREADS][CLI_MAX_THREADS];
    MtHitVec             outbox_sb[CLI_MAX_THREADS][CLI_MT_OUTBOX_SB][CLI_MAX_THREADS];
    MtHspVec             whsps[CLI_MAX_THREADS];
    MtHspOut            *merge_buf;
    uint32_t             merge_cap;
} MtCsrShared;

typedef struct {
    int          tid;
    MtCsrShared *sh;
} MtCsrWorkerArg;

static __attribute__((hot, noinline)) void cli_csr_mt_run_job(int tid, MtCsrShared *sh) {
    FastCliEngine *ctx = sh->ctx;

    const uint32_t nth        = (uint32_t)sh->nth;
    const uint32_t nth_p2     = (sh->nth_p2 >= 1 && (uint32_t)sh->nth_p2 <= nth) ? (uint32_t)sh->nth_p2 : nth;
    uint32_t       p2_step    = 0u;
    const uint32_t seed_len   = ctx->seed_len;
    const uint32_t ag_bits    = ctx->ag_bits;
    const uint32_t ry_buckets = ctx->ry_buckets;
    const uint32_t ag_mask    = (1u << ag_bits) - 1u;
    const uint32_t with_trans = ctx->with_trans;
    const uint64_t mask_ry    = ctx->mask_ry;
    const uint64_t mask_ag    = ctx->mask_ag;
    const uint64_t * restrict bm   = ctx->csr_bm;
    const uint32_t * restrict rnk  = ctx->csr_rank;
    const uint32_t * restrict coff = ctx->csr_off;
    const uint32_t * restrict parr = ctx->pos_arr;
    const uint16_t * restrict r2b  = ctx->rank_to_ag_bit;
    const u8 *q_v   = sh->q_v;
    const uint32_t q_len = sh->q_len;
    const s8 *u2b   = upper_nuc_to_bits;

    CliHspCand *local_cand = sh->w_local_cand[tid];

    // Use L2/L3 cache-tiled RY-bucket partitioned CSR join whenever target CSR exceeds L2 (>= 256K target seeds)
    const int use_ry_join = (!sh->use_tiled && ctx->n_t_seeds >= 262144u) ? 1 : 0;
    uint32_t tile_span = CLI_MT_SUPER_TILE;
    if (use_ry_join) {
        // 256 Kbp super-tiles (16 x 16 Kbp L2-resident sub-bins) amortize 360 MiB pos_arr scans 16x
        // while keeping each 16 Kbp sub-bin's (w_hits_a + w_hits_b = 560 KiB) strictly inside 1.25 MiB L2!
        tile_span = 262144u;
        uint32_t max_span_bits = (32u - ag_bits < 18u) ? (32u - ag_bits) : 18u;
        if (tile_span > (1u << max_span_bits)) tile_span = (1u << max_span_bits);
    }

    // Thread-local RY-tile scratch buffers when running >24-bit heavy seeds (e.g. 14of22)
    uint32_t     *l_ry_off    = NULL;
    uint32_t     *l_ry_cur    = NULL;
    uint64_t     *l_tmp_pack  = NULL;
    uint32_t     *l_pk32      = NULL;
    uint32_t     *l_ag_head32 = NULL;
    uint32_t     *l_ag_next32 = NULL;
    CliPackedHit *l_hits_a    = NULL;
    CliPackedHit *l_hits_b    = NULL;
    uint32_t      l_hits_cap  = 0;

    if (sh->use_tiled) {
        l_ry_off    = (uint32_t *)cli_alloc64((size_t)(ctx->ry_buckets + 16u) * sizeof(uint32_t));
        l_ry_cur    = (uint32_t *)cli_alloc64((size_t)(ctx->ry_buckets + 16u) * sizeof(uint32_t));
        l_tmp_pack  = (uint64_t *)cli_alloc64((16384u + 64u) * sizeof(uint64_t));
        l_pk32      = (uint32_t *)cli_alloc64((16384u + 64u) * sizeof(uint32_t));
        l_ag_head32 = (uint32_t *)cli_alloc64((size_t)ctx->ag_space * sizeof(uint32_t));
        memset(l_ag_head32, 0xFF, (size_t)ctx->ag_space * sizeof(uint32_t));
        if (ctx->max_ry_tn > 64u) {
            l_ag_next32 = (uint32_t *)cli_alloc64((size_t)(ctx->max_ry_tn + 64u) * sizeof(uint32_t));
        }
        cli_ensure_hits_buf(&l_hits_a, &l_hits_b, &l_hits_cap, 32768u);
    }

    for (uint32_t st_beg = seed_len - 1u; st_beg < q_len; ) {
        double _mp0 = (tid == 0 && g_cli_prof_on) ? cli_now_sec() : 0.0;
        uint32_t st_end  = (st_beg + tile_span < q_len) ? (st_beg + tile_span) : q_len;
        uint32_t span    = st_end - st_beg;
        uint32_t p2_base = st_beg + 1u;

        // 1. Phase 1: Extract & join seeds in [st_beg, st_end), routing hits by (16 Kbp sub-bin, 64B diag_tab owner)
        const uint32_t max_key  = ((st_end - p2_base) << 4) | 15u;
        const uint32_t n_sb     = use_ry_join ? ((max_key >> 18) + 1u) : 1u;
        if (use_ry_join) {
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                for (uint32_t w = 0; w < nth_p2; w++) sh->outbox_sb[tid][sb][w].len = 0;
            }
        } else {
            for (uint32_t w = 0; w < nth_p2; w++) sh->outbox[tid][w].len = 0;
        }

        uint32_t c_beg = st_beg + (uint32_t)(((uint64_t)tid * span) / nth);
        uint32_t c_end = st_beg + (uint32_t)(((uint64_t)(tid + 1u) * span) / nth);

        if (use_ry_join) {
            // Stage 1a: Each thread extracts its [c_beg, c_end) query slice and scatters into its L1/L2 RY buckets
            if (c_beg < c_end) {
                uint32_t need_q = (c_end - c_beg) + 64u;
                if (need_q > sh->w_qcap[tid]) {
                    uint32_t nc = sh->w_qcap[tid] ? sh->w_qcap[tid] * 2u : 16384u;
                    while (nc < need_q) nc *= 2u;
                    free(sh->w_qpack[tid]);
                    free(sh->w_qpk32[tid]);
                    sh->w_qpack[tid] = (uint64_t *)cli_alloc64((size_t)nc * sizeof(uint64_t));
                    sh->w_qpk32[tid] = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                    sh->w_qcap [tid] = nc;
                }
                uint32_t n_q = cli_extract_seeds_range(ctx, q_v, c_beg, c_end, p2_base, 1u,
                                                       sh->w_qpack[tid], sh->w_ry_cur[tid]);
                if (n_q > 0u) {
                    cli_scatter_pk32(sh->w_qpack[tid], n_q, ry_buckets, ag_bits,
                                     sh->w_ry_off[tid], sh->w_ry_cur[tid], sh->w_qpk32[tid]);
                } else {
                    memset(sh->w_ry_off[tid], 0, (size_t)(ry_buckets + 1u) * sizeof(uint32_t));
                }
            } else {
                memset(sh->w_ry_off[tid], 0, (size_t)(ry_buckets + 1u) * sizeof(uint32_t));
            }

            cli_spin_barrier_wait(&sh->bar);

            // Stage 1b: Dynamic 16-RY-bucket L2 cache-tiled CSR join + 16 KiB L1d flat AG offset table + WC outbox bypass!
            MtHitVec (*my_out_sb)[CLI_MAX_THREADS] = sh->outbox_sb[tid];
            MtSbWcStaging * restrict my_wc         = sh->w_sb_wc[tid];
            const uint32_t csr_words     = ctx->csr_words;
            const uint32_t csr_groups    = ctx->csr_groups;
            const int      self_mode     = sh->self_mode;
            const uint64_t opp_sum       = sh->opp_sum;
            const seqpartition *q_sp     = sh->q_sp;
            const int      p14           = cli_get_p14_flags();
            const int      use_flat_ag   = ((p14 & 1) != 0) && (ag_bits >= 6u && ag_bits <= 12u);
            const int      use_brless_13 = use_flat_ag && ((p14 & 2) != 0) && (with_trans == 1u && ag_bits == 12u);

            typedef struct { uint32_t b, e, kr; } CliProbeTriple;
            uint32_t ag_off[4097] __attribute__((aligned(64)));
            const uint32_t x0  = r2b[0],  x1  = r2b[1],  x2  = r2b[2],  x3  = r2b[3];
            const uint32_t x4  = r2b[4],  x5  = r2b[5],  x6  = r2b[6],  x7  = r2b[7];
            const uint32_t x8  = r2b[8],  x9  = r2b[9],  x10 = r2b[10], x11 = r2b[11];

            for (;;) {
                uint32_t ry0 = atomic_fetch_add_explicit(&sh->next_ry, 16u, memory_order_relaxed);
                if (ry0 >= ry_buckets) break;
                uint32_t ry1 = (ry0 + 16u < ry_buckets) ? (ry0 + 16u) : ry_buckets;

                for (uint32_t ry = ry0; ry < ry1; ry++) {
                    uint32_t _ry_sh = ry << ag_bits;
                    uint32_t w0 = _ry_sh >> 6;
                    if (ag_bits >= 6u) {
                        uint32_t w1 = (ry + 1u) << (ag_bits - 6u);
                        uint32_t g1 = (w1 < csr_words) ? rnk[w1] : csr_groups;
                        if (rnk[w0] == g1) continue;
                    }
                    uint32_t any_q = 0u;
                    for (uint32_t c = 0; c < nth; c++) {
                        if (sh->w_ry_off[c][ry] != sh->w_ry_off[c][ry + 1u]) { any_q = 1u; break; }
                    }
                    if (!any_q) continue;

                    if (use_flat_ag) {
                        // Monotonic 16 KiB offset table: [ag_off[s], ag_off[s+1]) == [coff[g], coff[g+1]) for present s,
                        // and empty [coff[g_cur], coff[g_cur]) for absent s. Fits 2x16 KiB = 32 KiB < 48 KiB L1d under 2-way SMT!
                        const uint32_t nw = 1u << (ag_bits - 6u);
                        uint32_t g_cur = rnk[w0];
                        for (uint32_t w = 0; w < nw; w++) {
                            uint64_t word = bm[w0 + w];
                            uint32_t * restrict dst = &ag_off[w << 6];
                            if (word == ~0ULL) {
                                memcpy(dst, &coff[g_cur], 64u * sizeof(uint32_t));
                                g_cur += 64u;
                            } else if (word == 0ULL) {
                                uint32_t cur_p = coff[g_cur];
                                for (uint32_t b = 0; b < 64u; b++) dst[b] = cur_p;
                            } else {
                                for (uint32_t b = 0; b < 64u; b++) {
                                    dst[b] = coff[g_cur];
                                    g_cur += (uint32_t)((word >> b) & 1ULL);
                                }
                            }
                        }
                        ag_off[1u << ag_bits] = coff[g_cur];
                    }

                    if (self_mode == 0) {
                        if (use_brless_13) {
                            for (uint32_t c = 0; c < nth; c++) {
                                uint32_t qb = sh->w_ry_off[c][ry];
                                uint32_t qe = sh->w_ry_off[c][ry + 1u];
                                if (qb == qe) continue;
                                const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                                for (uint32_t qi = qb; qi < qe; qi++) {
                                    uint32_t qpk     = qpk_arr[qi];
                                    uint32_t _qag    = qpk & ag_mask;
                                    uint32_t _rel    = qpk >> ag_bits;
                                    uint32_t _p2     = p2_base + _rel;
                                    uint32_t _kbase  = _rel << 4;
                                    uint32_t _sb_ix  = _kbase >> 18;
                                    MtHitVec *my_out = my_out_sb[_sb_ix];
                                    CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                    uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];

                                    CliProbeTriple pr[15];
                                    uint32_t np = 0u;
#define P14_GATHER_OFF16(slot_expr, rk_val) do { \
    uint32_t _sl = (slot_expr); \
    uint32_t _rb = ag_off[_sl], _re = ag_off[_sl + 1u]; \
    pr[np].b = _rb; pr[np].e = _re; pr[np].kr = _kbase | (rk_val); \
    np += (_rb < _re); \
} while (0)
                                    P14_GATHER_OFF16(_qag,       0u);
                                    P14_GATHER_OFF16(_qag ^ x0,  1u);
                                    P14_GATHER_OFF16(_qag ^ x1,  2u);
                                    P14_GATHER_OFF16(_qag ^ x2,  3u);
                                    P14_GATHER_OFF16(_qag ^ x3,  4u);
                                    P14_GATHER_OFF16(_qag ^ x4,  5u);
                                    P14_GATHER_OFF16(_qag ^ x5,  6u);
                                    P14_GATHER_OFF16(_qag ^ x6,  7u);
                                    P14_GATHER_OFF16(_qag ^ x7,  8u);
                                    P14_GATHER_OFF16(_qag ^ x8,  9u);
                                    P14_GATHER_OFF16(_qag ^ x9,  10u);
                                    P14_GATHER_OFF16(_qag ^ x10, 11u);
                                    P14_GATHER_OFF16(_qag ^ x11, 12u);
#undef P14_GATHER_OFF16
                                    pr[np].b = 0u; pr[np + 1u].b = 0u;
                                    for (uint32_t p = 0u; p < np; p++) {
                                        _mm_prefetch((const char *)(parr + pr[p + 2u].b), _MM_HINT_T0);
                                        uint32_t _b  = pr[p].b, _e = pr[p].e, _kr = pr[p].kr;
                                        for (uint32_t _x = _b; _x < _e; _x++) {
                                            uint32_t _p1 = parr[_x];
                                            uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                            uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                            mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                        }
                                    }
                                }
                            }
                        } else if (use_flat_ag) {
                            for (uint32_t c = 0; c < nth; c++) {
                                uint32_t qb = sh->w_ry_off[c][ry];
                                uint32_t qe = sh->w_ry_off[c][ry + 1u];
                                if (qb == qe) continue;
                                const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                                for (uint32_t qi = qb; qi < qe; qi++) {
                                    uint32_t qpk     = qpk_arr[qi];
                                    uint32_t _qag    = qpk & ag_mask;
                                    uint32_t _rel    = qpk >> ag_bits;
                                    uint32_t _p2     = p2_base + _rel;
                                    uint32_t _kbase  = _rel << 4;
                                    uint32_t _sb_ix  = _kbase >> 18;
                                    MtHitVec *my_out = my_out_sb[_sb_ix];
                                    CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                    uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                    uint32_t r0b = ag_off[_qag], r0e = ag_off[_qag + 1u];
                                    for (uint32_t _x = r0b; _x < r0e; _x++) {
                                        uint32_t _p1 = parr[_x];
                                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                        uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                        mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                    }
                                    if (with_trans == 1u) {
                                        for (uint32_t _r = 0; _r < ag_bits; _r++) {
                                            uint32_t _sl = _qag ^ (uint32_t)r2b[_r];
                                            uint32_t rtb = ag_off[_sl], rte = ag_off[_sl + 1u];
                                            uint32_t _kr = _kbase | (_r + 1u);
                                            for (uint32_t _x = rtb; _x < rte; _x++) {
                                                uint32_t _p1 = parr[_x];
                                                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                                uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                                mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for (uint32_t c = 0; c < nth; c++) {
                                uint32_t qb = sh->w_ry_off[c][ry];
                                uint32_t qe = sh->w_ry_off[c][ry + 1u];
                                if (qb == qe) continue;
                                const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                                for (uint32_t qi = qb; qi < qe; qi++) {
                                    uint32_t qpk     = qpk_arr[qi];
                                    uint32_t _qag    = qpk & ag_mask;
                                    uint32_t _rel    = qpk >> ag_bits;
                                    uint32_t _p2     = p2_base + _rel;
                                    uint32_t _kbase  = _rel << 4;
                                    uint32_t _sb_ix  = _kbase >> 18;
                                    MtHitVec *my_out = my_out_sb[_sb_ix];
                                    CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                    uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                    uint32_t _k0     = _ry_sh | _qag;
                                    if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) {
                                        uint32_t _g = cli_csr_gid(bm, rnk, _k0);
                                        uint32_t _b = coff[_g], _e = coff[_g + 1u];
                                        for (uint32_t _x = _b; _x < _e; _x++) {
                                            uint32_t _p1 = parr[_x];
                                            uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                            uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                            mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                        }
                                    }
                                    if (with_trans == 1u) {
                                        for (uint32_t _r = 0; _r < ag_bits; _r++) {
                                            uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]);
                                            if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) {
                                                uint32_t _g  = cli_csr_gid(bm, rnk, _kt);
                                                uint32_t _b  = coff[_g], _e = coff[_g + 1u];
                                                uint32_t _kr = _kbase | (_r + 1u);
                                                for (uint32_t _x = _b; _x < _e; _x++) {
                                                    uint32_t _p1 = parr[_x];
                                                    uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                                    uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                                    mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        uint32_t part_ix = 0;
                        if (use_brless_13) {
                            for (uint32_t c = 0; c < nth; c++) {
                                uint32_t qb = sh->w_ry_off[c][ry];
                                uint32_t qe = sh->w_ry_off[c][ry + 1u];
                                if (qb == qe) continue;
                                const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                                for (uint32_t qi = qb; qi < qe; qi++) {
                                    uint32_t qpk     = qpk_arr[qi];
                                    uint32_t _qag    = qpk & ag_mask;
                                    uint32_t _rel    = qpk >> ag_bits;
                                    uint32_t _p2     = p2_base + _rel;
                                    uint32_t _kbase  = _rel << 4;
                                    uint32_t _sb_ix  = _kbase >> 18;
                                    MtHitVec *my_out = my_out_sb[_sb_ix];
                                    CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                    uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                    uint32_t _lim1   = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix);

                                    CliProbeTriple pr[15];
                                    uint32_t np = 0u;
#define P14_GATHER_SELF_OFF16(slot_expr, rk_val) do { \
    uint32_t _sl = (slot_expr); \
    uint32_t _rb = ag_off[_sl], _re = ag_off[_sl + 1u]; \
    pr[np].b = _rb; pr[np].e = _re; pr[np].kr = _kbase | (rk_val); \
    np += (_rb < _re); \
} while (0)
                                    P14_GATHER_SELF_OFF16(_qag,       0u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x0,  1u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x1,  2u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x2,  3u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x3,  4u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x4,  5u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x5,  6u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x6,  7u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x7,  8u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x8,  9u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x9,  10u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x10, 11u);
                                    P14_GATHER_SELF_OFF16(_qag ^ x11, 12u);
#undef P14_GATHER_SELF_OFF16
                                    pr[np].b = 0u; pr[np + 1u].b = 0u;
                                    for (uint32_t p = 0u; p < np; p++) {
                                        _mm_prefetch((const char *)(parr + pr[p + 2u].b), _MM_HINT_T0);
                                        uint32_t _b  = pr[p].b, _e = pr[p].e, _kr = pr[p].kr;
                                        uint32_t _s  = cli_csr_first_lt(parr, _b, _e, _lim1);
                                        for (uint32_t _x = _s; _x < _e; _x++) {
                                            uint32_t _p1 = parr[_x];
                                            uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                            uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                            mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                        }
                                    }
                                }
                            }
                        } else if (use_flat_ag) {
                            for (uint32_t c = 0; c < nth; c++) {
                                uint32_t qb = sh->w_ry_off[c][ry];
                                uint32_t qe = sh->w_ry_off[c][ry + 1u];
                                if (qb == qe) continue;
                                const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                                for (uint32_t qi = qb; qi < qe; qi++) {
                                    uint32_t qpk     = qpk_arr[qi];
                                    uint32_t _qag    = qpk & ag_mask;
                                    uint32_t _rel    = qpk >> ag_bits;
                                    uint32_t _p2     = p2_base + _rel;
                                    uint32_t _kbase  = _rel << 4;
                                    uint32_t _sb_ix  = _kbase >> 18;
                                    MtHitVec *my_out = my_out_sb[_sb_ix];
                                    CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                    uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                    uint32_t _lim1   = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix);
                                    uint32_t r0b = ag_off[_qag], r0e = ag_off[_qag + 1u];
                                    if (r0b < r0e) {
                                        uint32_t _s = cli_csr_first_lt(parr, r0b, r0e, _lim1);
                                        for (uint32_t _x = _s; _x < r0e; _x++) {
                                            uint32_t _p1 = parr[_x];
                                            uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                            uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                            mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                        }
                                    }
                                    if (with_trans == 1u) {
                                        for (uint32_t _r = 0; _r < ag_bits; _r++) {
                                            uint32_t _sl = _qag ^ (uint32_t)r2b[_r];
                                            uint32_t rtb = ag_off[_sl], rte = ag_off[_sl + 1u];
                                            if (rtb < rte) {
                                                uint32_t _s  = cli_csr_first_lt(parr, rtb, rte, _lim1);
                                                uint32_t _kr = _kbase | (_r + 1u);
                                                for (uint32_t _x = _s; _x < rte; _x++) {
                                                    uint32_t _p1 = parr[_x];
                                                    uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                                    uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                                    mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for (uint32_t c = 0; c < nth; c++) {
                                uint32_t qb = sh->w_ry_off[c][ry];
                                uint32_t qe = sh->w_ry_off[c][ry + 1u];
                                if (qb == qe) continue;
                                const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                                for (uint32_t qi = qb; qi < qe; qi++) {
                                    uint32_t qpk     = qpk_arr[qi];
                                    uint32_t _qag    = qpk & ag_mask;
                                    uint32_t _rel    = qpk >> ag_bits;
                                    uint32_t _p2     = p2_base + _rel;
                                    uint32_t _kbase  = _rel << 4;
                                    uint32_t _sb_ix  = _kbase >> 18;
                                    MtHitVec *my_out = my_out_sb[_sb_ix];
                                    CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                    uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                    uint32_t _lim1   = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix);
                                    uint32_t _k0     = _ry_sh | _qag;
                                    if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) {
                                        uint32_t _g = cli_csr_gid(bm, rnk, _k0);
                                        uint32_t _b = coff[_g], _e = coff[_g + 1u];
                                        uint32_t _s = cli_csr_first_lt(parr, _b, _e, _lim1);
                                        for (uint32_t _x = _s; _x < _e; _x++) {
                                            uint32_t _p1 = parr[_x];
                                            uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                            uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                            mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                        }
                                    }
                                    if (with_trans == 1u) {
                                        for (uint32_t _r = 0; _r < ag_bits; _r++) {
                                            uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]);
                                            if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) {
                                                uint32_t _g  = cli_csr_gid(bm, rnk, _kt);
                                                uint32_t _b  = coff[_g], _e = coff[_g + 1u];
                                                uint32_t _s  = cli_csr_first_lt(parr, _b, _e, _lim1);
                                                uint32_t _kr = _kbase | (_r + 1u);
                                                for (uint32_t _x = _s; _x < _e; _x++) {
                                                    uint32_t _p1 = parr[_x];
                                                    uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                                    uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                                                    mt_hitvec_push_sb_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            mt_hitvec_flush_sb_wc(my_out_sb, my_wc, n_sb, nth_p2);
        } else if (c_beg < c_end) {
            MtHitVec *my_out = sh->outbox[tid];

            if (sh->use_tiled) {
                for (uint32_t tb = c_beg; tb < c_end; tb += 16384u) {
                    uint32_t te = (tb + 16384u < c_end) ? (tb + 16384u) : c_end;
                    if (te < seed_len) continue;
                    uint32_t tb_p2_base = tb + 1u;
                    uint32_t n_q = cli_extract_seeds_range(ctx, q_v, tb, te, tb_p2_base, 1u, l_tmp_pack, l_ry_cur);
                    if (n_q == 0u) continue;
                    cli_scatter_pk32(l_tmp_pack, n_q, ctx->ry_buckets, ag_bits, l_ry_off, l_ry_cur, l_pk32);
                    uint32_t tmax_lim1 = cli_tile_max_lim1(tb, te, sh->self_mode, sh->opp_sum, seed_len, sh->q_sp);
                    uint32_t n_hits = cli_s2_join_tiled_buf(ctx, l_ry_off, l_pk32, l_ag_head32, l_ag_next32,
                                                            &l_hits_a, &l_hits_b, &l_hits_cap, tmax_lim1);
                    if (n_hits == 0u) continue;
                    if (__builtin_expect(sh->self_mode != 0, 0)) {
                        n_hits = cli_filter_self_packed_hits(l_hits_a, n_hits, tb_p2_base,
                                                             sh->self_mode, sh->opp_sum, seed_len, sh->q_sp);
                        if (n_hits == 0u) continue;
                    }
                    CliPackedHit *sorted = cli_radix_sort_hits(l_hits_a, l_hits_b, n_hits, ((te - tb_p2_base) << 4) | 15u);
                    uint32_t key_off = (tb_p2_base - p2_base) << 4;
                    for (uint32_t h = 0; h < n_hits; h++) {
                        uint32_t _p1 = sorted[h].pos1;
                        uint32_t _p2 = tb_p2_base + (sorted[h].key >> 4);
                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                        uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13;
                        mt_hitvec_push(&my_out[_ow], sorted[h].key + key_off, _p1);
                    }
                }
            } else if (sh->self_mode == 0) {
                uint64_t w = 0;
                uint32_t run = 0;
                uint32_t i = (c_beg >= seed_len - 1u) ? (c_beg - (seed_len - 1u)) : 0u;
                for (; i < c_beg; i++) {
                    int8_t b = u2b[q_v[i]];
                    if (b < 0) { run = 0; w = 0; }
                    else       { w = (w << 2) | (uint64_t)(uint8_t)b; run++; }
                }

#define MT_CSR_EMIT(ry_val, qag_val, pos2_val) \
    do { \
        uint32_t _ry_sh = (uint32_t)(ry_val) << ag_bits; \
        uint32_t _qag   = (uint32_t)(qag_val); \
        uint32_t _p2    = (uint32_t)(pos2_val); \
        uint32_t _kbase = (_p2 - p2_base) << 4; \
        uint32_t _k0    = _ry_sh | _qag; \
        if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) { \
            uint32_t _g = cli_csr_gid(bm, rnk, _k0); \
            uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
            for (uint32_t _x = _b; _x < _e; _x++) { \
                uint32_t _p1 = parr[_x]; \
                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13; \
                mt_hitvec_push(&my_out[_ow], _kbase, _p1); \
            } \
        } \
        if (with_trans == 1u) { \
            for (uint32_t _r = 0; _r < ag_bits; _r++) { \
                uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]); \
                if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) { \
                    uint32_t _g  = cli_csr_gid(bm, rnk, _kt); \
                    uint32_t _b  = coff[_g], _e = coff[_g + 1u]; \
                    uint32_t _kr = _kbase | (_r + 1u); \
                    for (uint32_t _x = _b; _x < _e; _x++) { \
                        uint32_t _p1 = parr[_x]; \
                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                        uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13; \
                        mt_hitvec_push(&my_out[_ow], _kr, _p1); \
                    } \
                } \
            } \
        } \
    } while (0)

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
                const __m512i v_u2b0 = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
                const __m512i v_u2b1 = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
                uint8_t bbuf[64] __attribute__((aligned(64)));
#if defined(__AVX512BITALG__)
                const __m512i v_bit0   = _mm512_set1_epi8(1);
                const __m512i v_bit1   = _mm512_set1_epi8(2);
                const __m512i v_ctl_ry = _mm512_load_si512((const void *)ctx->ctl_ry);
                const __m512i v_ctl_ag = _mm512_load_si512((const void *)ctx->ctl_ag);
                const uint64_t rym4    = ctx->ry_mask4;
                const uint64_t agm4    = ctx->ag_mask4;
                static const uint64_t sh_init[8] __attribute__((aligned(64))) = { 0,0, 1,1, 2,2, 3,3 };
                const __m512i v_sh0 = _mm512_load_si512((const void *)sh_init);
                const __m512i v_sh4 = _mm512_set1_epi64(4);
                uint64_t ry_prev = 0, ag_prev = 0;
                uint32_t bitalg_ready = 0;
#endif
                for (; i + 64u <= c_end; i += 64u) {
                    __m512i v_in  = _mm512_loadu_si512((const void *)(q_v + i));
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
                    if (bad == 0ULL && run >= seed_len - 1u && bitalg_ready) {
                        uint64_t ry_lo = (ry_prev >> 32) | (ry_cur << 32);
                        uint64_t ag_lo = (ag_prev >> 32) | (ag_cur << 32);
                        __m512i v_ry_lo = _mm512_set1_epi64((long long)ry_lo);
                        __m512i v_ag_lo = _mm512_set1_epi64((long long)ag_lo);
                        __m512i v_sh = v_sh0;
                        for (uint32_t k = 0; k < 32u; k += 4u) {
                            uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_lo, v_sh), v_ctl_ry) & rym4;
                            uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_lo, v_sh), v_ctl_ag) & agm4;
                            v_sh = _mm512_add_epi64(v_sh, v_sh4);
                            MT_CSR_EMIT(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                            MT_CSR_EMIT((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                            MT_CSR_EMIT((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                            MT_CSR_EMIT(r4 >> 48,             a4 >> 48,             i + k + 4u);
                        }
                        __m512i v_ry_hi = _mm512_set1_epi64((long long)ry_cur);
                        __m512i v_ag_hi = _mm512_set1_epi64((long long)ag_cur);
                        v_sh = v_sh0;
                        for (uint32_t k = 32u; k < 64u; k += 4u) {
                            uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_hi, v_sh), v_ctl_ry) & rym4;
                            uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_hi, v_sh), v_ctl_ag) & agm4;
                            v_sh = _mm512_add_epi64(v_sh, v_sh4);
                            MT_CSR_EMIT(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                            MT_CSR_EMIT((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                            MT_CSR_EMIT((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                            MT_CSR_EMIT(r4 >> 48,             a4 >> 48,             i + k + 4u);
                        }
                        _mm512_store_si512((void *)bbuf, v_b2);
                        for (uint32_t k = 64u - (seed_len - 1u); k < 64u; k++) w = (w << 2) | (uint64_t)bbuf[k];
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
                        if (run < seed_len - 1u) {
                            uint32_t need = (seed_len - 1u) - run;
                            for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
                        }
                        for (; k < 64u; k++) {
                            w = (w << 2) | (uint64_t)bbuf[k];
                            MT_CSR_EMIT(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
                        }
                        run += 64u;
                    } else {
                        uint64_t bm_bad = (uint64_t)bad;
                        for (uint32_t k = 0; k < 64u; k++) {
                            if ((bm_bad >> k) & 1ULL) {
                                run = 0; w = 0;
                                k += (uint32_t)__builtin_ctzll(~(bm_bad >> k)) - 1u;
                            } else {
                                w = (w << 2) | (uint64_t)bbuf[k];
                                run++;
                                if (run >= seed_len) MT_CSR_EMIT(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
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
                for (; i < c_end; i++) {
                    int8_t b = u2b[q_v[i]];
                    if (b < 0) { run = 0; w = 0; continue; }
                    w = (w << 2) | (uint64_t)(uint8_t)b;
                    run++;
                    if (run >= seed_len) {
                        MT_CSR_EMIT(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + 1u);
                    }
                }
#undef MT_CSR_EMIT
            } else {
                const int      self_mode = sh->self_mode;
                const uint64_t opp_sum   = sh->opp_sum;
                const seqpartition *q_sp = sh->q_sp;
                uint32_t part_ix = 0;
                uint64_t w = 0;
                uint32_t run = 0;
                uint32_t i = (c_beg >= seed_len - 1u) ? (c_beg - (seed_len - 1u)) : 0u;
                for (; i < c_beg; i++) {
                    int8_t b = u2b[q_v[i]];
                    if (b < 0) { run = 0; w = 0; }
                    else       { w = (w << 2) | (uint64_t)(uint8_t)b; run++; }
                }

#define MT_CSR_EMIT_SELF(ry_val, qag_val, pos2_val) \
    do { \
        uint32_t _ry_sh = (uint32_t)(ry_val) << ag_bits; \
        uint32_t _qag   = (uint32_t)(qag_val); \
        uint32_t _p2    = (uint32_t)(pos2_val); \
        uint32_t _kbase = (_p2 - p2_base) << 4; \
        uint32_t _lim1  = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix); \
        uint32_t _k0    = _ry_sh | _qag; \
        if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) { \
            uint32_t _g = cli_csr_gid(bm, rnk, _k0); \
            uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
            uint32_t _s = cli_csr_first_lt(parr, _b, _e, _lim1); \
            for (uint32_t _x = _s; _x < _e; _x++) { \
                uint32_t _p1 = parr[_x]; \
                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13; \
                mt_hitvec_push(&my_out[_ow], _kbase, _p1); \
            } \
        } \
        if (with_trans == 1u) { \
            for (uint32_t _r = 0; _r < ag_bits; _r++) { \
                uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]); \
                if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) { \
                    uint32_t _g  = cli_csr_gid(bm, rnk, _kt); \
                    uint32_t _b  = coff[_g], _e = coff[_g + 1u]; \
                    uint32_t _s  = cli_csr_first_lt(parr, _b, _e, _lim1); \
                    uint32_t _kr = _kbase | (_r + 1u); \
                    for (uint32_t _x = _s; _x < _e; _x++) { \
                        uint32_t _p1 = parr[_x]; \
                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                        uint32_t _ow = ((_hd >> 3) * nth_p2) >> 13; \
                        mt_hitvec_push(&my_out[_ow], _kr, _p1); \
                    } \
                } \
            } \
        } \
    } while (0)

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
                const __m512i v_u2b0 = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
                const __m512i v_u2b1 = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
                uint8_t bbuf[64] __attribute__((aligned(64)));
#if defined(__AVX512BITALG__)
                const __m512i v_bit0   = _mm512_set1_epi8(1);
                const __m512i v_bit1   = _mm512_set1_epi8(2);
                const __m512i v_ctl_ry = _mm512_load_si512((const void *)ctx->ctl_ry);
                const __m512i v_ctl_ag = _mm512_load_si512((const void *)ctx->ctl_ag);
                const uint64_t rym4    = ctx->ry_mask4;
                const uint64_t agm4    = ctx->ag_mask4;
                static const uint64_t sh_init[8] __attribute__((aligned(64))) = { 0,0, 1,1, 2,2, 3,3 };
                const __m512i v_sh0 = _mm512_load_si512((const void *)sh_init);
                const __m512i v_sh4 = _mm512_set1_epi64(4);
                uint64_t ry_prev = 0, ag_prev = 0;
                uint32_t bitalg_ready = 0;
#endif
                for (; i + 64u <= c_end; i += 64u) {
                    __m512i v_in  = _mm512_loadu_si512((const void *)(q_v + i));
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
                    if (bad == 0ULL && run >= seed_len - 1u && bitalg_ready) {
                        uint64_t ry_lo = (ry_prev >> 32) | (ry_cur << 32);
                        uint64_t ag_lo = (ag_prev >> 32) | (ag_cur << 32);
                        __m512i v_ry_lo = _mm512_set1_epi64((long long)ry_lo);
                        __m512i v_ag_lo = _mm512_set1_epi64((long long)ag_lo);
                        __m512i v_sh = v_sh0;
                        for (uint32_t k = 0; k < 32u; k += 4u) {
                            uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_lo, v_sh), v_ctl_ry) & rym4;
                            uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_lo, v_sh), v_ctl_ag) & agm4;
                            v_sh = _mm512_add_epi64(v_sh, v_sh4);
                            MT_CSR_EMIT_SELF(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                            MT_CSR_EMIT_SELF((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                            MT_CSR_EMIT_SELF((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                            MT_CSR_EMIT_SELF(r4 >> 48,             a4 >> 48,             i + k + 4u);
                        }
                        __m512i v_ry_hi = _mm512_set1_epi64((long long)ry_cur);
                        __m512i v_ag_hi = _mm512_set1_epi64((long long)ag_cur);
                        v_sh = v_sh0;
                        for (uint32_t k = 32u; k < 64u; k += 4u) {
                            uint64_t r4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ry_hi, v_sh), v_ctl_ry) & rym4;
                            uint64_t a4 = (uint64_t)_mm512_bitshuffle_epi64_mask(_mm512_srlv_epi64(v_ag_hi, v_sh), v_ctl_ag) & agm4;
                            v_sh = _mm512_add_epi64(v_sh, v_sh4);
                            MT_CSR_EMIT_SELF(r4 & 0xFFFFu,         a4 & 0xFFFFu,         i + k + 1u);
                            MT_CSR_EMIT_SELF((r4 >> 16) & 0xFFFFu, (a4 >> 16) & 0xFFFFu, i + k + 2u);
                            MT_CSR_EMIT_SELF((r4 >> 32) & 0xFFFFu, (a4 >> 32) & 0xFFFFu, i + k + 3u);
                            MT_CSR_EMIT_SELF(r4 >> 48,             a4 >> 48,             i + k + 4u);
                        }
                        _mm512_store_si512((void *)bbuf, v_b2);
                        for (uint32_t k = 64u - (seed_len - 1u); k < 64u; k++) w = (w << 2) | (uint64_t)bbuf[k];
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
                        if (run < seed_len - 1u) {
                            uint32_t need = (seed_len - 1u) - run;
                            for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
                        }
                        for (; k < 64u; k++) {
                            w = (w << 2) | (uint64_t)bbuf[k];
                            MT_CSR_EMIT_SELF(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
                        }
                        run += 64u;
                    } else {
                        uint64_t bm_bad = (uint64_t)bad;
                        for (uint32_t k = 0; k < 64u; k++) {
                            if ((bm_bad >> k) & 1ULL) {
                                run = 0; w = 0;
                                k += (uint32_t)__builtin_ctzll(~(bm_bad >> k)) - 1u;
                            } else {
                                w = (w << 2) | (uint64_t)bbuf[k];
                                run++;
                                if (run >= seed_len) MT_CSR_EMIT_SELF(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + k + 1u);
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
                for (; i < c_end; i++) {
                    int8_t b = u2b[q_v[i]];
                    if (b < 0) { run = 0; w = 0; continue; }
                    w = (w << 2) | (uint64_t)(uint8_t)b;
                    run++;
                    if (run >= seed_len) {
                        MT_CSR_EMIT_SELF(_pext_u64(w, mask_ry), _pext_u64(w, mask_ag), i + 1u);
                    }
                }
#undef MT_CSR_EMIT_SELF
            }
        }

        cli_spin_barrier_wait(&sh->bar);
        double _mp1 = (tid == 0 && g_cli_prof_on) ? cli_now_sec() : 0.0;
        if (tid == 0 && g_cli_prof_on) g_prof_mtp1_s += (_mp1 - _mp0);
        p2_step++;

        // When Phase-2 runs at 1T/core (nth_p2 < nth), SMT sibling threads sleep in kernel HLT via futex
        // so physical cores recombine 100% of ROB/LB/SB/Port-5 resources during X-drop!
        if (nth_p2 < nth && (uint32_t)tid >= nth_p2) {
            sh->whsps[tid].len = 0;
            cli_futex_wait_eq(&sh->p2_futex_gen, p2_step);
            cli_spin_barrier_wait(&sh->bar);
            st_beg = st_end;
            continue;
        }

        // 2. Phase 2: Zero-coarse-pass L1/L2-resident 16 Kbp sub-bin radix sort + X-drop / Virtual Target L3 Tiling!
        MtHspVec *my_hsps = &sh->whsps[tid];
        my_hsps->len = 0;

        uint32_t n_l3_tiles = 0u;
#if defined(__AVX512BW__)
        uint32_t l3_tile_bp = cli_get_l3_tile_bases(sh->t_len);
        n_l3_tiles = (l3_tile_bp > 0u && sh->t_cls != NULL && ctx->xdrop16_safe && sh->t_len > l3_tile_bp)
                     ? ((sh->t_len + l3_tile_bp - 1u) / l3_tile_bp) : 0u;
        if (n_l3_tiles > CLI_MAX_L3_TILES) {
            l3_tile_bp = (sh->t_len + CLI_MAX_L3_TILES - 1u) / CLI_MAX_L3_TILES;
            n_l3_tiles = (sh->t_len + l3_tile_bp - 1u) / l3_tile_bp;
        }
#endif

        uint32_t tot_in = 0;
        const CliPackedHit *sorted = NULL;
        int sub_xdrop_done = 0;

        if (use_ry_join) {
            uint32_t sb_cnt[CLI_MT_OUTBOX_SB];
            uint32_t max_sb_len = 0u;
            for (uint32_t sb = 0; sb < n_sb; sb++) {
                uint32_t cnt = 0u;
                for (uint32_t c = 0; c < nth; c++) cnt += sh->outbox_sb[c][sb][tid].len;
                sb_cnt[sb] = cnt;
                tot_in += cnt;
                if (cnt > max_sb_len) max_sb_len = cnt;
            }
            if (tot_in > 0u) {
                if (n_l3_tiles <= 1u) {
                    // w_hits_a & w_hits_b ONLY allocate max_sb_len (~280 KiB each -> 560 KiB in private L2, ZERO L3 spill!)
                    cli_ensure_hits_buf(&sh->w_hits_a[tid], &sh->w_hits_b[tid], &sh->w_hits_cap[tid], max_sb_len);
                    CliPackedHit * restrict ha = sh->w_hits_a[tid];
                    CliPackedHit * restrict hb = sh->w_hits_b[tid];
                    for (uint32_t sb = 0; sb < n_sb; sb++) {
                        uint32_t b_len = sb_cnt[sb];
                        if (b_len == 0u) continue;
                        const CliPackedHit *sub_sorted = ha;
                        if (b_len <= 32u) {
                            uint32_t w_off = 0u;
                            for (uint32_t c = 0; c < nth; c++) {
                                uint32_t cl = sh->outbox_sb[c][sb][tid].len;
                                if (cl > 0u) {
                                    memcpy(ha + w_off, sh->outbox_sb[c][sb][tid].data, (size_t)cl * sizeof(CliPackedHit));
                                    w_off += cl;
                                }
                            }
                            if (b_len > 1u) sub_sorted = cli_radix_sort_hits(ha, hb, b_len, max_key);
                        } else {
                            uint32_t cnt0[512], cnt1[512];
                            memset(cnt0, 0, sizeof(cnt0));
                            memset(cnt1, 0, sizeof(cnt1));
                            for (uint32_t c = 0; c < nth; c++) {
                                const CliPackedHit * restrict src = sh->outbox_sb[c][sb][tid].data;
                                const uint32_t cl = sh->outbox_sb[c][sb][tid].len;
                                for (uint32_t i = 0; i < cl; i++) {
                                    uint32_t k = src[i].key;
                                    cnt0[k & 511u]++;
                                    cnt1[(k >> 9) & 511u]++;
                                }
                            }
                            uint32_t rsum = 0u;
                            for (uint32_t i = 0; i < 512u; i++) { uint32_t v = cnt0[i]; cnt0[i] = rsum; rsum += v; }
                            for (uint32_t c = 0; c < nth; c++) {
                                const CliPackedHit * restrict src = sh->outbox_sb[c][sb][tid].data;
                                const uint32_t cl = sh->outbox_sb[c][sb][tid].len;
                                for (uint32_t i = 0; i < cl; i++) {
                                    CliPackedHit h = src[i];
                                    hb[cnt0[h.key & 511u]++] = h;
                                }
                            }
                            if (cnt1[(hb[0].key >> 9) & 511u] == b_len) {
                                sub_sorted = hb;
                            } else {
                                rsum = 0u;
                                for (uint32_t i = 0; i < 512u; i++) { uint32_t v = cnt1[i]; cnt1[i] = rsum; rsum += v; }
                                for (uint32_t i = 0; i < b_len; i++) {
                                    CliPackedHit h = hb[i];
                                    ha[cnt1[(h.key >> 9) & 511u]++] = h;
                                }
                                sub_sorted = ha;
                            }
                        }
                        if (__builtin_expect(g_cli_stats_on, 0)) {
                            cli_stats_observe_hits(tid, ctx->cur_epoch, seed_len, sh->hp, ctx->max_sub, ctx->xdrop8_safe, ctx->msub8,
                                                   sh->t_v, sh->t_cls, sh->t_len, q_v, sh->q_cls, q_len, p2_base, sub_sorted, b_len);
                        }
                        uint32_t cur_h = 0;
                        while (cur_h < b_len) {
                            uint32_t nc = cli_run_xdrop_batch_leaf(
                                ctx->diag_tab, ctx->cur_epoch, seed_len,
                                sh->hp->xDrop, sh->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, sh->has_sentinel,
                                ctx->msub64, ctx->msub8, sh->hp->scoring->sub,
                                sh->t_v, sh->t_cls, sh->t_len, q_v, sh->q_cls, q_len, p2_base,
                                sub_sorted, b_len, &cur_h, local_cand);
                            for (uint32_t m = 0; m < nc; m++) {
                                CliHspCand hc = local_cand[m];
                                uint32_t hp1, hp2, hln;
                                score hsim;
                                if (cli_eval_hsp_candidate(sh->t_v, q_v, hc.pos1, hc.pos2,
                                                           (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                                           hc.stop_l_pos, hc.stop_r_pos,
                                                           sh->hp, &hp1, &hp2, &hln, &hsim)) {
                                    uint64_t ord = ((uint64_t)sub_sorted[hc.hit_idx].key << 32) | (uint64_t)(0xFFFFFFFFu - hc.pos1);
                                    mt_hspvec_push(my_hsps, ord, hp1, hp2, hln, hsim);
                                }
                            }
                        }
                    }
                    sub_xdrop_done = 1;
                } else {
                    cli_ensure_hits_buf(&sh->w_hits_a[tid], &sh->w_hits_b[tid], &sh->w_hits_cap[tid], tot_in);
                    CliPackedHit * restrict ha = sh->w_hits_a[tid];
                    CliPackedHit * restrict hb = sh->w_hits_b[tid];
                    uint32_t dst_off = 0u;
                    for (uint32_t sb = 0; sb < n_sb; sb++) {
                        uint32_t b_len = sb_cnt[sb];
                        if (b_len == 0u) continue;
                        CliPackedHit * restrict sub_dst = ha + dst_off;
                        uint32_t cnt0[512], cnt1[512];
                        memset(cnt0, 0, sizeof(cnt0));
                        memset(cnt1, 0, sizeof(cnt1));
                        for (uint32_t c = 0; c < nth; c++) {
                            const CliPackedHit * restrict src = sh->outbox_sb[c][sb][tid].data;
                            const uint32_t cl = sh->outbox_sb[c][sb][tid].len;
                            for (uint32_t i = 0; i < cl; i++) {
                                uint32_t k = src[i].key;
                                cnt0[k & 511u]++;
                                cnt1[(k >> 9) & 511u]++;
                            }
                        }
                        uint32_t rsum = 0u;
                        for (uint32_t i = 0; i < 512u; i++) { uint32_t v = cnt0[i]; cnt0[i] = rsum; rsum += v; }
                        for (uint32_t c = 0; c < nth; c++) {
                            const CliPackedHit * restrict src = sh->outbox_sb[c][sb][tid].data;
                            const uint32_t cl = sh->outbox_sb[c][sb][tid].len;
                            for (uint32_t i = 0; i < cl; i++) {
                                CliPackedHit h = src[i];
                                hb[cnt0[h.key & 511u]++] = h;
                            }
                        }
                        rsum = 0u;
                        for (uint32_t i = 0; i < 512u; i++) { uint32_t v = cnt1[i]; cnt1[i] = rsum; rsum += v; }
                        for (uint32_t i = 0; i < b_len; i++) {
                            CliPackedHit h = hb[i];
                            sub_dst[cnt1[(h.key >> 9) & 511u]++] = h;
                        }
                        dst_off += b_len;
                    }
                    sorted = ha;
                }
            }
        } else {
            for (uint32_t c = 0; c < nth; c++) tot_in += sh->outbox[c][tid].len;
            if (tot_in > 0u) {
                cli_ensure_hits_buf(&sh->w_hits_a[tid], &sh->w_hits_b[tid], &sh->w_hits_cap[tid], tot_in);
                sorted = cli_gather_and_sort_outbox(
                    (const MtHitVec (*)[CLI_MAX_THREADS])sh->outbox, nth, (uint32_t)tid,
                    sh->w_hits_a[tid], sh->w_hits_b[tid], tot_in, 0, max_key);
            }
        }

#if defined(__AVX512BW__)
        if (n_l3_tiles > 1u) {
            const int is_pow2   = ((l3_tile_bp & (l3_tile_bp - 1u)) == 0u);
            const uint32_t tsh  = is_pow2 ? (uint32_t)__builtin_ctz(l3_tile_bp) : 0u;

            if (!sh->w_tile_off[tid]) {
                sh->w_tile_off[tid] = (uint32_t *)cli_alloc64((CLI_MAX_L3_TILES + 16u) * sizeof(uint32_t));
            }
            uint32_t *toff = sh->w_tile_off[tid];
            uint32_t tcur[CLI_MAX_L3_TILES];
            memset(toff, 0, (size_t)(n_l3_tiles + 1u) * sizeof(uint32_t));

            if (tot_in > 0u) {
                if (tot_in > sh->w_tile_cap[tid]) {
                    uint32_t nc = sh->w_tile_cap[tid] ? sh->w_tile_cap[tid] * 2u : 65536u;
                    while (nc < tot_in) nc *= 2u;
                    free(sh->w_xres    [tid]);
                    free(sh->w_tile_idx[tid]);
                    sh->w_xres    [tid] = (uint16_t *)cli_alloc64((size_t)nc * sizeof(uint16_t));
                    sh->w_tile_idx[tid] = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                    sh->w_tile_cap[tid] = nc;
                }
                if (is_pow2) {
                    for (uint32_t h = 0; h < tot_in; h++) toff[sorted[h].pos1 >> tsh]++;
                } else {
                    for (uint32_t h = 0; h < tot_in; h++) toff[sorted[h].pos1 / l3_tile_bp]++;
                }
                uint32_t sum = 0u;
                for (uint32_t tl = 0; tl < n_l3_tiles; tl++) {
                    uint32_t c = toff[tl];
                    toff[tl] = sum;
                    tcur[tl] = sum;
                    sum += c;
                }
                toff[n_l3_tiles] = sum;

                uint32_t * restrict tidx = sh->w_tile_idx[tid];
                CliPackedHit * restrict thits = (sorted == sh->w_hits_a[tid]) ? sh->w_hits_b[tid] : sh->w_hits_a[tid];
                if (is_pow2) {
                    for (uint32_t h = 0; h < tot_in; h++) {
                        uint32_t d = tcur[sorted[h].pos1 >> tsh]++;
                        thits[d] = sorted[h];
                        tidx[d]  = h;
                    }
                } else {
                    for (uint32_t h = 0; h < tot_in; h++) {
                        uint32_t d = tcur[sorted[h].pos1 / l3_tile_bp]++;
                        thits[d] = sorted[h];
                        tidx[d]  = h;
                    }
                }
            }

            // Pass A: Virtual L3 Target-Tile scan (contiguous L1d-streaming thits; optional lockstep barrier)
            const int lockstep = cli_get_tile_lockstep();
            CliSpinBarrier *p2_bar = (nth_p2 < nth) ? &sh->bar_p2 : &sh->bar;
            CliPackedHit * restrict thits = (sorted == sh->w_hits_a[tid]) ? sh->w_hits_b[tid] : sh->w_hits_a[tid];
            if (lockstep) cli_spin_barrier_wait(p2_bar);
            for (uint32_t tl = 0; tl < n_l3_tiles; tl++) {
                uint32_t ib = toff[tl];
                uint32_t ie = toff[tl + 1u];
                if (ib < ie) {
                    cli_eval_virtual_tile_unblocked_avx512(
                        sh->hp->xDrop, sh->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, sh->has_sentinel,
                        ctx->msub64, ctx->msub8, sh->t_cls, sh->t_len, sh->q_cls, q_len, p2_base,
                        thits + ib, sh->w_tile_idx[tid] + ib, ie - ib, sh->w_xres[tid]);
                }
                if (lockstep) cli_spin_barrier_wait(p2_bar);
            }

            // Pass B: L1-resident chronological diag_tab state machine (ZERO random t_cls loads for 99.85% of hits!)
            if (tot_in > 0u) {
                if (__builtin_expect(g_cli_stats_on, 0)) {
                    cli_stats_observe_hits(tid, ctx->cur_epoch, seed_len, sh->hp, ctx->max_sub, ctx->xdrop8_safe, ctx->msub8,
                                           sh->t_v, sh->t_cls, sh->t_len, q_v, sh->q_cls, q_len, p2_base, sorted, tot_in);
                }
                uint64_t * restrict diag_tab = ctx->diag_tab;
                const uint32_t ep    = ctx->cur_epoch;
                const uint64_t ep_hi = (uint64_t)ep << 32;
                const uint16_t * restrict xres = sh->w_xres[tid];
                for (uint32_t h = 0; h < tot_in; h++) {
                    uint16_t xr = xres[h];
                    if (__builtin_expect(xr != 0xFFFFu, 1)) {
                        uint32_t pos1  = sorted[h].pos1;
                        uint32_t pos2  = p2_base + (sorted[h].key >> 4);
                        uint32_t hDiag = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        uint64_t entry = diag_tab[hDiag];
                        if (entry > (ep_hi | (uint64_t)(uint32_t)(pos2 - seed_len))) continue;
                        uint64_t cand_entry = ep_hi | (uint64_t)(pos2 + (uint32_t)xr);
                        if (cand_entry > entry) diag_tab[hDiag] = cand_entry;
                        continue;
                    }
                    uint32_t cur_h = h;
                    uint32_t nc = cli_run_xdrop_batch_leaf(
                        diag_tab, ep, seed_len,
                        sh->hp->xDrop, sh->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, sh->has_sentinel,
                        ctx->msub64, ctx->msub8, sh->hp->scoring->sub,
                        sh->t_v, sh->t_cls, sh->t_len, q_v, sh->q_cls, q_len, p2_base,
                        sorted, h + 1u, &cur_h, local_cand);
                    if (nc > 0u) {
                        CliHspCand hc = local_cand[0];
                        uint32_t hp1, hp2, hln;
                        score hsim;
                        if (cli_eval_hsp_candidate(sh->t_v, q_v, hc.pos1, hc.pos2,
                                                   (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                                   hc.stop_l_pos, hc.stop_r_pos,
                                                   sh->hp, &hp1, &hp2, &hln, &hsim)) {
                            uint64_t ord = ((uint64_t)sorted[h].key << 32) | (uint64_t)(0xFFFFFFFFu - hc.pos1);
                            mt_hspvec_push(my_hsps, ord, hp1, hp2, hln, hsim);
                        }
                    }
                }
            }
        } else
#endif
        if (tot_in > 0u && !sub_xdrop_done) {
            if (__builtin_expect(g_cli_stats_on, 0)) {
                cli_stats_observe_hits(tid, ctx->cur_epoch, seed_len, sh->hp, ctx->max_sub, ctx->xdrop8_safe, ctx->msub8,
                                       sh->t_v, sh->t_cls, sh->t_len, q_v, sh->q_cls, q_len, p2_base, sorted, tot_in);
            }
            uint32_t cur_h = 0;
            while (cur_h < tot_in) {
                uint32_t nc = cli_run_xdrop_batch_leaf(
                    ctx->diag_tab, ctx->cur_epoch, seed_len,
                    sh->hp->xDrop, sh->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, sh->has_sentinel,
                    ctx->msub64, ctx->msub8, sh->hp->scoring->sub,
                    sh->t_v, sh->t_cls, sh->t_len, q_v, sh->q_cls, q_len, p2_base,
                    sorted, tot_in, &cur_h, local_cand);
                for (uint32_t m = 0; m < nc; m++) {
                    CliHspCand hc = local_cand[m];
                    uint32_t hp1, hp2, hln;
                    score hsim;
                    if (cli_eval_hsp_candidate(sh->t_v, q_v, hc.pos1, hc.pos2,
                                               (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                               hc.stop_l_pos, hc.stop_r_pos,
                                               sh->hp, &hp1, &hp2, &hln, &hsim)) {
                        uint64_t ord = ((uint64_t)sorted[hc.hit_idx].key << 32) | (uint64_t)(0xFFFFFFFFu - hc.pos1);
                        mt_hspvec_push(my_hsps, ord, hp1, hp2, hln, hsim);
                    }
                }
            }
        }

        if (nth_p2 < nth) cli_spin_barrier_wait(&sh->bar_p2);
        else              cli_spin_barrier_wait(&sh->bar);
        if (tid == 0 && g_cli_prof_on) {
            double _mp2 = cli_now_sec();
            g_prof_mtp2_s += (_mp2 - _mp1);
        }

        // 3. Phase 3: Deterministic commit of surviving HSPs in exact single-thread ord order
        if (tid == 0) {
            atomic_store_explicit(&sh->next_ry, 0u, memory_order_relaxed);
            uint32_t tot_hsps = 0;
            for (uint32_t w = 0; w < nth_p2; w++) tot_hsps += sh->whsps[w].len;
            if (tot_hsps > 0u) {
                if (tot_hsps > sh->merge_cap) {
                    uint32_t nc = sh->merge_cap ? sh->merge_cap * 2u : 1024u;
                    while (nc < tot_hsps) nc *= 2u;
                    sh->merge_buf = (MtHspOut *)realloc(sh->merge_buf, (size_t)nc * sizeof(MtHspOut));
                    if (!sh->merge_buf) { perror("realloc merge_buf"); exit(1); }
                    sh->merge_cap = nc;
                }
                uint32_t off = 0;
                for (uint32_t w = 0; w < nth_p2; w++) {
                    uint32_t wl = sh->whsps[w].len;
                    if (wl > 0u) {
                        memcpy(sh->merge_buf + off, sh->whsps[w].data, (size_t)wl * sizeof(MtHspOut));
                        off += wl;
                    }
                }
                if (tot_hsps > 1u) {
                    qsort(sh->merge_buf, tot_hsps, sizeof(MtHspOut), cmp_mt_hsp_ord);
                }
                hitprocinfo *hp = sh->hp;
                if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                    (*(hp->anchors))->haveScores = true;
                }
                for (uint32_t k = 0; k < tot_hsps; k++) {
                    (*hp->reporter)(hp->reporterInfo,
                                    sh->merge_buf[k].hsp_pos1,
                                    sh->merge_buf[k].hsp_pos2,
                                    sh->merge_buf[k].hsp_len,
                                    sh->merge_buf[k].sim);
                }
            }
            if (nth_p2 < nth) {
                cli_futex_wake_all(&sh->p2_futex_gen, p2_step);
            }
        }

        cli_spin_barrier_wait(&sh->bar);
        st_beg = st_end;
    }

    if (sh->use_tiled) {
        free(l_ry_off); free(l_ry_cur);
        free(l_tmp_pack); free(l_pk32);
        free(l_ag_head32); free(l_ag_next32);
        free(l_hits_a); free(l_hits_b);
    }
}

static MtCsrWorkerArg g_mt_wargs[CLI_MAX_THREADS];

static inline void cli_futex_wait_val(const _Atomic uint32_t *futex_word, uint32_t expected_val) {
#ifdef FUTEX_WAIT_PRIVATE
    (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAIT_PRIVATE, (int)expected_val, NULL, NULL, 0);
#else
    (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAIT, (int)expected_val, NULL, NULL, 0);
#endif
}

static inline void cli_futex_wake_n(_Atomic uint32_t *futex_word, int n_wake) {
#ifdef FUTEX_WAKE_PRIVATE
    (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAKE_PRIVATE, n_wake, NULL, NULL, 0);
#else
    (void)syscall(SYS_futex, (int *)futex_word, FUTEX_WAKE, n_wake, NULL, NULL, 0);
#endif
}

static void *cli_csr_mt_pool_main(void *arg) {
    MtCsrWorkerArg *wa = (MtCsrWorkerArg *)arg;
    const int tid      = wa->tid;
    MtCsrShared *sh    = wa->sh;
    const int target_done = sh->pool_nth - 1;
    uint32_t seen_gen  = 0u;

    for (;;) {
        uint32_t cur_gen = atomic_load_explicit(&sh->job_gen, memory_order_acquire);
        if (cur_gen == seen_gen) {
            const uint32_t max_spins = (tid < sh->n_phys_in_pool) ? 128u : 0u;
            uint32_t spins = 0u;
            while ((cur_gen = atomic_load_explicit(&sh->job_gen, memory_order_acquire)) == seen_gen &&
                   !atomic_load_explicit(&sh->shutdown, memory_order_relaxed)) {
                if (spins < max_spins) {
                    spins++;
                    _mm_pause();
                    continue;
                }
                atomic_fetch_add_explicit(&sh->sleeping_workers, 1, memory_order_seq_cst);
                cur_gen = atomic_load_explicit(&sh->job_gen, memory_order_seq_cst);
                if (cur_gen == seen_gen && !atomic_load_explicit(&sh->shutdown, memory_order_relaxed)) {
                    cli_futex_wait_val(&sh->job_gen, seen_gen);
                }
                atomic_fetch_sub_explicit(&sh->sleeping_workers, 1, memory_order_relaxed);
            }
        }
        if (atomic_load_explicit(&sh->shutdown, memory_order_relaxed)) {
            if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
            gapped_extend_tls_cleanup();
            return NULL;
        }
        seen_gen = cur_gen;
        int active_nth = sh->nth;
        int mode       = sh->job_mode;

        if (tid < active_nth) {
            if (mode == 2) sh->par_fn(tid, active_nth, sh->par_arg);
            else           cli_csr_mt_run_job(tid, sh);
        }
        if (atomic_fetch_add_explicit(&sh->done_workers, 1, memory_order_seq_cst) + 1 == target_done) {
            if (atomic_load_explicit(&sh->main_waiting, memory_order_seq_cst) != 0) {
                cli_futex_wake_n((_Atomic uint32_t *)&sh->done_workers, 1);
            }
        }
    }
}

static void cli_destroy_mt_pool(FastCliEngine *ctx) {
    MtCsrShared *sh = (MtCsrShared *)ctx->mt_pool;
    if (!sh) return;
    atomic_store_explicit(&sh->shutdown, 1, memory_order_seq_cst);
    atomic_fetch_add_explicit(&sh->job_gen, 1u, memory_order_seq_cst);
    cli_futex_wake_n(&sh->job_gen, INT_MAX);
    for (int t = 1; t < sh->pool_nth; t++) {
        pthread_join(sh->ths[t], NULL);
    }
    pthread_mutex_destroy(&sh->mtx);
    pthread_cond_destroy(&sh->cv_start);
    pthread_cond_destroy(&sh->cv_done);
    for (int c = 0; c < sh->pool_nth; c++) {
        for (int w = 0; w < CLI_MAX_THREADS; w++) free(sh->outbox[c][w].data);
        for (uint32_t sb = 0; sb < CLI_MT_OUTBOX_SB; sb++) {
            for (int w = 0; w < CLI_MAX_THREADS; w++) free(sh->outbox_sb[c][sb][w].data);
        }
        free(sh->whsps[c].data);
        free(sh->w_local_cand[c]);
        free(sh->w_hits_a    [c]);
        free(sh->w_hits_b    [c]);
        free(sh->w_xres      [c]);
        free(sh->w_tile_idx  [c]);
        free(sh->w_tile_off  [c]);
        free(sh->w_qpack     [c]);
        free(sh->w_qpk32     [c]);
        free(sh->w_b_qpk64   [c]);
        free(sh->w_ry_off    [c]);
        free(sh->w_ry_cur    [c]);
        free(sh->w_ry_tmp    [c]);
        free(sh->w_diag_tab  [c]);
        free(sh->w_sb_wc     [c]);
    }
    free(sh->b_out_hsps.data);
    free(sh->merge_buf);
    free(sh);
    ctx->mt_pool = NULL;
}

static int cli_cpu_phys_leader(int cpu) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    FILE *fp = fopen(path, "r");
    if (!fp) return cpu;
    int leader = cpu;
    if (fscanf(fp, "%d", &leader) != 1 || leader < 0) leader = cpu;
    fclose(fp);
    return leader;
}

static void cli_compute_pool_topology(MtCsrShared *sh) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (g_pool_has_cpuset) {
        mask = g_pool_cpuset;
    } else if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        sh->n_ordered_cpus = 0;
        sh->n_phys_in_pool = sh->pool_nth;
        return;
    }
    int prim[CLI_MAX_THREADS], sec[CLI_MAX_THREADS];
    int np = 0, ns = 0;
    uint8_t seen_leader[1024];
    memset(seen_leader, 0, sizeof(seen_leader));
    for (int c = 0; c < CPU_SETSIZE && (np + ns) < CLI_MAX_THREADS; c++) {
        if (!CPU_ISSET(c, &mask)) continue;
        int ldr = cli_cpu_phys_leader(c);
        if (ldr >= 0 && ldr < 1024 && !seen_leader[ldr]) {
            seen_leader[ldr] = 1u;
            prim[np++] = c;
        } else {
            sec[ns++] = c;
        }
    }
    int tot = 0;
    for (int i = 0; i < np && tot < CLI_MAX_THREADS; i++) sh->ordered_cpus[tot++] = prim[i];
    for (int i = 0; i < ns && tot < CLI_MAX_THREADS; i++) sh->ordered_cpus[tot++] = sec[i];
    sh->n_ordered_cpus = tot;
    sh->n_phys_in_pool = np > 0 ? np : sh->pool_nth;

    const int p16_fl = cli_get_p16_flags();
    // In standalone rabbitlastz (g_pool_has_cpuset == 0), pin ALL threads tid=0..pool_nth-1 1-to-1
    // physical-core-first; inside multi-process companion pools (g_pool_has_cpuset == 1, where parent
    // OpenMP paffy/CAF threads share the socket), keep half-socket pool affinity unless bit 4 (16) or
    // bit 5 (32) is set so spin-barriers never suffer OS timeslice convoy stalls!
    // Never self-pin a single-thread (-t 1) process to ordered_cpus[0], so N concurrent `rabbitlastz -t 1`
    // worker processes can be scheduled freely across all cores by the OS kernel.
    const int want_pin = (sh->pool_nth > 1) &&
                         (g_pool_has_cpuset ? (((p16_fl & 48) != 0) && tot >= 2)
                                            : (((p16_fl & 24) != 0) && tot >= sh->pool_nth));
    if (want_pin) {
        cpu_set_t one0;
        CPU_ZERO(&one0);
        CPU_SET(sh->ordered_cpus[0], &one0);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(one0), &one0);

        const int n_pin = (tot < sh->pool_nth) ? tot : sh->pool_nth;
        for (int t = 1; t < n_pin; t++) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(sh->ordered_cpus[t], &one);
            (void)pthread_setaffinity_np(sh->ths[t], sizeof(one), &one);
        }
        sh->pinned_1to1 = (tot >= sh->pool_nth) ? 1 : 0;
    } else {
        sh->pinned_1to1 = 0;
    }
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
    MtCsrShared *sh = (MtCsrShared *)g_cli.mt_pool;
    if (sh) {
        for (int t = 1; t < sh->pool_nth; t++) {
            (void)pthread_setaffinity_np(sh->ths[t], sizeof(cs), &cs);
        }
        cli_compute_pool_topology(sh);
    }
}

static MtCsrShared *cli_ensure_mt_pool(FastCliEngine *ctx, int nth) {
    int max_pool = fast_lastz_cli_get_threads();
    if (max_pool > CLI_MAX_THREADS) max_pool = CLI_MAX_THREADS;
    MtCsrShared *sh = (MtCsrShared *)ctx->mt_pool;
    if (sh && sh->pool_nth < nth) {
        cli_destroy_mt_pool(ctx);
        sh = NULL;
    }
    if (!sh) {
        int pnth = max_pool < nth ? nth : max_pool;
        sh = (MtCsrShared *)cli_alloc64(sizeof(MtCsrShared));
        memset(sh, 0, sizeof(MtCsrShared));
        sh->ctx      = ctx;
        sh->pool_nth = pnth;
        pthread_mutex_init(&sh->mtx, NULL);
        pthread_cond_init(&sh->cv_start, NULL);
        pthread_cond_init(&sh->cv_done, NULL);
        for (int c = 0; c < pnth; c++) {
            sh->w_local_cand[c] = (CliHspCand *)cli_alloc64(CLI_HSP_CAND_BATCH * sizeof(CliHspCand));
            sh->w_ry_off    [c] = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
            sh->w_ry_cur    [c] = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
            sh->w_sb_wc     [c] = (MtSbWcStaging *)cli_alloc64(sizeof(MtSbWcStaging));
            memset(sh->w_sb_wc[c], 0, sizeof(MtSbWcStaging));
        }
        for (int t = 1; t < pnth; t++) {
            g_mt_wargs[t].tid = t;
            g_mt_wargs[t].sh  = sh;
            pthread_create(&sh->ths[t], NULL, cli_csr_mt_pool_main, &g_mt_wargs[t]);
            if (g_pool_has_cpuset) {
                (void)pthread_setaffinity_np(sh->ths[t], sizeof(g_pool_cpuset), &g_pool_cpuset);
            }
        }
        cli_compute_pool_topology(sh);
        ctx->mt_pool = sh;
    }
    return sh;
}

static inline void cli_pool_dispatch_and_wait_workers(MtCsrShared *sh, void (*run0)(MtCsrShared *sh, int nth, void *arg), int nth, void *arg) {
    const int target_done = sh->pool_nth - 1;
    atomic_store_explicit(&sh->done_workers, 0, memory_order_relaxed);
    uint32_t next_gen = atomic_load_explicit(&sh->job_gen, memory_order_relaxed) + 1u;
    atomic_store_explicit(&sh->job_gen, next_gen, memory_order_seq_cst);
    if (atomic_load_explicit(&sh->sleeping_workers, memory_order_seq_cst) > 0) {
        cli_futex_wake_n(&sh->job_gen, INT_MAX);
    }

    run0(sh, nth, arg);

    if (target_done > 0) {
        uint32_t spins = 0u;
        int cur_done;
        while ((cur_done = atomic_load_explicit(&sh->done_workers, memory_order_acquire)) < target_done) {
            if (spins < 128u) {
                spins++;
                _mm_pause();
                continue;
            }
            atomic_store_explicit(&sh->main_waiting, 1, memory_order_seq_cst);
            cur_done = atomic_load_explicit(&sh->done_workers, memory_order_seq_cst);
            if (cur_done < target_done) {
                cli_futex_wait_val((const _Atomic uint32_t *)&sh->done_workers, (uint32_t)cur_done);
            }
            atomic_store_explicit(&sh->main_waiting, 0, memory_order_relaxed);
        }
    }
}

static void cli_run0_par_fn(MtCsrShared *sh, int nth, void *arg) {
    sh->par_fn(0, nth, arg);
}

static void cli_run0_csr_job(MtCsrShared *sh, int nth, void *arg) {
    (void)nth; (void)arg;
    cli_csr_mt_run_job(0, sh);
}

static void cli_pool_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth) {
    if (nth <= 1) {
        fn(0, 1, arg);
        return;
    }
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    FastCliEngine *ctx = &g_cli;
    cli_ensure_init(ctx);
    MtCsrShared *sh = cli_ensure_mt_pool(ctx, nth);

    sh->nth      = nth;
    sh->job_mode = 2;
    sh->par_fn   = fn;
    sh->par_arg  = arg;
    cli_pool_dispatch_and_wait_workers(sh, cli_run0_par_fn, nth, arg);
}

void fast_lastz_cli_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth) {
    cli_pool_parallel_run(fn, arg, nth);
}

static void cli_search_mt(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    int nth,
    int use_tiled,
    int self_mode,
    uint64_t opp_sum,
    const seqpartition *q_sp
) {
    cli_reset_diag_hash(ctx);

    int max_pool = fast_lastz_cli_get_threads();
    if (max_pool > CLI_MAX_THREADS) max_pool = CLI_MAX_THREADS;
    if (nth > max_pool) nth = max_pool;
    if ((uint32_t)nth > (q_len - ctx->seed_len + 1u) / 4096u)
        nth = (int)((q_len - ctx->seed_len + 1u) / 4096u);
    if (nth < 2) nth = 2;

    MtCsrShared *sh = cli_ensure_mt_pool(ctx, nth);
    const int p16 = cli_get_p16_flags();
    int nth_p2 = nth;
    if ((p16 & 16) != 0 && nth >= 4 && sh->pinned_1to1 && sh->n_phys_in_pool >= 2 && sh->n_phys_in_pool < nth) {
        nth_p2 = sh->n_phys_in_pool;
    }

    cpu_set_t saved_t0;
    int restore_t0 = 0;
    if (sh->pinned_1to1 && sh->n_ordered_cpus >= nth) {
        if (pthread_getaffinity_np(pthread_self(), sizeof(saved_t0), &saved_t0) == 0) {
            cpu_set_t one0;
            CPU_ZERO(&one0);
            CPU_SET(sh->ordered_cpus[0], &one0);
            if (pthread_setaffinity_np(pthread_self(), sizeof(one0), &one0) == 0) {
                restore_t0 = 1;
            }
        }
    }

    cli_spin_barrier_init(&sh->bar, (uint32_t)nth);
    cli_spin_barrier_init(&sh->bar_p2, (uint32_t)nth_p2);
    atomic_store_explicit(&sh->p2_futex_gen, 0u, memory_order_relaxed);
    sh->ctx          = ctx;
    sh->t_v          = t_v;
    sh->t_cls        = t_cls;
    sh->t_len        = t_len;
    sh->q_v          = q_v;
    sh->q_cls        = q_cls;
    sh->q_len        = q_len;
    sh->hp           = hp;
    sh->nth          = nth;
    sh->nth_p2       = nth_p2;
    sh->job_mode     = 0;
    sh->use_tiled    = use_tiled;
    sh->self_mode    = self_mode;
    sh->has_sentinel = (ctx->t_has_sent | ctx->q_has_sent);
    sh->opp_sum      = opp_sum;
    sh->q_sp         = q_sp;
    atomic_store_explicit(&sh->next_ry, 0u, memory_order_relaxed);
    cli_pool_dispatch_and_wait_workers(sh, cli_run0_csr_job, nth, NULL);
    if (restore_t0) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(saved_t0), &saved_t0);
    }
}

// ============================================================================
// 5. Tiled RY-Bucket Stage-2 Join (for >24-bit heavy seeds like 14of22)
// ============================================================================

static __attribute__((noinline)) uint32_t cli_s2_join_tiled_buf(
    const FastCliEngine *ctx,
    const uint32_t * restrict q_ry_off,
    const uint32_t * restrict q_pk32,
    uint32_t * restrict ag_head32,
    uint32_t * restrict ag_next32,
    CliPackedHit **p_hits_a,
    CliPackedHit **p_hits_b,
    uint32_t *p_hits_cap,
    uint32_t tile_max_lim1
) {
    const uint32_t   ry_buckets  = ctx->ry_buckets;
    const uint32_t   ag_bits     = ctx->ag_bits;
    const uint32_t   ag_mask     = (1u << ag_bits) - 1u;
    const uint32_t   with_trans  = ctx->with_trans;
    const uint32_t * restrict ry_off   = ctx->ry_off;
    const uint16_t * restrict ag_arr   = ctx->ag_arr;
    const uint32_t * restrict pos_arr  = ctx->pos_arr;
    const uint8_t  * restrict lz_rank  = ctx->lz_rank;
    const uint16_t * restrict r2bit    = ctx->rank_to_ag_bit;

#if defined(__AVX512BW__)
    const __m512i v_one16 = _mm512_set1_epi16(1);
#else
    const __m256i v_one16_256 = _mm256_set1_epi16(1);
    const __m256i v_zero_256  = _mm256_setzero_si256();
#endif

    uint32_t      n_hits   = 0;
    CliPackedHit *hits     = *p_hits_a;
    uint32_t      hits_cap = *p_hits_cap;

    for (uint32_t ry = 0; ry < ry_buckets; ry++) {
        uint32_t tbeg = ry_off[ry],   tend = ry_off[ry + 1u];
        uint32_t qbeg = q_ry_off[ry], qend = q_ry_off[ry + 1u];
        if (tbeg == tend || qbeg == qend) continue;
        if (__builtin_expect(tile_max_lim1 != UINT32_MAX, 0)) {
            tbeg = cli_csr_first_lt(pos_arr, tbeg, tend, tile_max_lim1);
            if (tbeg == tend) continue;
        }
        uint32_t tn = tend - tbeg;

#if defined(__AVX512BW__)
#define CLI_MATCH32(vt_reg, vq_reg, m_out) \
    do { \
        if (with_trans == 1u) { \
            __m512i _vx = _mm512_xor_si512((vt_reg), (vq_reg)); \
            (m_out) = _mm512_testn_epi16_mask(_vx, _mm512_sub_epi16(_vx, v_one16)); \
        } else { \
            (m_out) = _mm512_cmpeq_epi16_mask((vt_reg), (vq_reg)); \
        } \
    } while (0)

#define CLI_EMIT_MASK64(mm_val, base_idx, qag_val, pos2sh_val) \
    do { \
        uint64_t _mm = (mm_val); \
        uint32_t _base = (base_idx); \
        while (_mm) { \
            uint32_t _lane = (uint32_t)__builtin_ctzll(_mm); \
            _mm &= _mm - 1ULL; \
            uint32_t _idx = _base + _lane; \
            uint32_t _rk  = (with_trans == 1u) ? (uint32_t)lz_rank[cli_lzcnt32_safe((uint32_t)(ag_arr[_idx] ^ (qag_val)))] : 0u; \
            hits[n_hits].key  = (pos2sh_val) | _rk; \
            hits[n_hits].pos1 = pos_arr[_idx]; \
            n_hits++; \
        } \
    } while (0)

        if (tn <= 32u) {
            __m512i vt0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg));
            uint32_t vm0 = (tn == 32u) ? 0xFFFFFFFFu : ((1u << tn) - 1u);
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & ag_mask);
                uint32_t pos2_sh = (qpk >> ag_bits) << 4;
                __m512i vq = _mm512_set1_epi16((short)qag);
                __mmask32 m0;
                CLI_MATCH32(vt0, vq, m0);
                uint32_t mm = ((uint32_t)m0) & vm0;
                if (__builtin_expect(mm != 0u, 0)) {
                    if (__builtin_expect(n_hits + 32u > hits_cap, 0)) {
                        cli_ensure_hits_buf(p_hits_a, p_hits_b, p_hits_cap, n_hits + 4096u);
                        hits = *p_hits_a; hits_cap = *p_hits_cap;
                    }
                    CLI_EMIT_MASK64((uint64_t)mm, tbeg, qag, pos2_sh);
                }
            }
        } else if (tn <= 128u) {
            __m512i vt0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg +  0u));
            __m512i vt1 = (tn > 32u) ? _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u)) : _mm512_setzero_si512();
            __m512i vt2 = (tn > 64u) ? _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u)) : _mm512_setzero_si512();
            __m512i vt3 = (tn > 96u) ? _mm512_loadu_si512((const void *)(ag_arr + tbeg + 96u)) : _mm512_setzero_si512();
            uint64_t vm0 = (tn >= 64u) ? ~0ULL : ((1ULL << tn) - 1ULL);
            uint64_t vm1 = (tn <= 64u) ?  0ULL : ((tn == 128u) ? ~0ULL : ((1ULL << (tn - 64u)) - 1ULL));
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & ag_mask);
                uint32_t pos2_sh = (qpk >> ag_bits) << 4;
                __m512i vq = _mm512_set1_epi16((short)qag);
                __mmask32 m0, m1, m2, m3;
                CLI_MATCH32(vt0, vq, m0); CLI_MATCH32(vt1, vq, m1);
                CLI_MATCH32(vt2, vq, m2); CLI_MATCH32(vt3, vq, m3);
                uint64_t mm0 = ((uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32)) & vm0;
                uint64_t mm1 = ((uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32)) & vm1;
                if (__builtin_expect((mm0 | mm1) != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 128u > hits_cap, 0)) {
                        cli_ensure_hits_buf(p_hits_a, p_hits_b, p_hits_cap, n_hits + 4096u);
                        hits = *p_hits_a; hits_cap = *p_hits_cap;
                    }
                    CLI_EMIT_MASK64(mm0, tbeg,       qag, pos2_sh);
                    CLI_EMIT_MASK64(mm1, tbeg + 64u, qag, pos2_sh);
                }
            }
        } else
#undef CLI_MATCH32
#undef CLI_EMIT_MASK64
#else
        if (tn <= 64u) {
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint32_t qpk = q_pk32[qi];
                uint16_t qag = (uint16_t)(qpk & ag_mask);
                uint32_t pos2_sh = (qpk >> ag_bits) << 4;
                __m256i v_qag = _mm256_set1_epi16((short)qag);
                uint32_t j = tbeg;
                for (; j + 16u <= tend; j += 16u) {
                    __m256i vt = _mm256_loadu_si256((const __m256i *)(ag_arr + j));
                    __m256i cmp;
                    if (with_trans == 1u) {
                        __m256i vx = _mm256_xor_si256(vt, v_qag);
                        cmp = _mm256_cmpeq_epi16(_mm256_and_si256(vx, _mm256_sub_epi16(vx, v_one16_256)), v_zero_256);
                    } else {
                        cmp = _mm256_cmpeq_epi16(vt, v_qag);
                    }
                    uint32_t mb = (uint32_t)_mm256_movemask_epi8(cmp);
                    if (mb) {
                        if (__builtin_expect(n_hits + 16u > hits_cap, 0)) {
                            cli_ensure_hits_buf(p_hits_a, p_hits_b, p_hits_cap, n_hits + 4096u);
                            hits = *p_hits_a; hits_cap = *p_hits_cap;
                        }
                        while (mb) {
                            uint32_t lane = (uint32_t)__builtin_ctz(mb) >> 1;
                            mb &= ~(3u << (lane << 1));
                            uint32_t idx = j + lane;
                            uint32_t rk  = (with_trans == 1u) ? (uint32_t)lz_rank[cli_lzcnt32_safe((uint32_t)(ag_arr[idx] ^ qag))] : 0u;
                            hits[n_hits].key  = pos2_sh | rk;
                            hits[n_hits].pos1 = pos_arr[idx];
                            n_hits++;
                        }
                    }
                }
                for (; j < tend; j++) {
                    uint32_t xv = (uint32_t)(ag_arr[j] ^ qag);
                    int match = (with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
                    if (match) {
                        if (__builtin_expect(n_hits + 4u > hits_cap, 0)) {
                            cli_ensure_hits_buf(p_hits_a, p_hits_b, p_hits_cap, n_hits + 4096u);
                            hits = *p_hits_a; hits_cap = *p_hits_cap;
                        }
                        uint32_t rk = (with_trans == 1u) ? (uint32_t)lz_rank[cli_lzcnt32_safe(xv)] : 0u;
                        hits[n_hits].key  = pos2_sh | rk;
                        hits[n_hits].pos1 = pos_arr[j];
                        n_hits++;
                    }
                }
            }
        } else
#endif
        {
            uint64_t bm[512] __attribute__((aligned(64)));
            uint32_t bm_words = (ctx->ag_space + 63u) >> 6;
            memset(bm, 0, (size_t)bm_words * sizeof(uint64_t));

            const uint16_t *t_ag_b  = ag_arr + tbeg;
            const uint32_t *t_pos_b = pos_arr + tbeg;
            for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                uint32_t ag = t_ag_b[k];
                bm[ag >> 6] |= 1ULL << (ag & 63u);
                ag_next32[k] = ag_head32[ag];
                ag_head32[ag] = (uint32_t)k;
            }

            if (with_trans == 1u) {
                for (uint32_t qi = qbeg; qi < qend; qi++) {
                    uint32_t qpk     = q_pk32[qi];
                    uint32_t qag     = qpk & ag_mask;
                    uint32_t pos2_sh = (qpk >> ag_bits) << 4;
                    if ((bm[qag >> 6] >> (qag & 63u)) & 1ULL) {
                        if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                            cli_ensure_hits_buf(p_hits_a, p_hits_b, p_hits_cap, n_hits + tn + 4096u);
                            hits = *p_hits_a; hits_cap = *p_hits_cap;
                        }
                        for (uint32_t idx = ag_head32[qag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                            hits[n_hits].key  = pos2_sh;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                    for (uint32_t r = 0; r < ag_bits; r++) {
                        uint32_t t_ag = qag ^ (uint32_t)r2bit[r];
                        if ((bm[t_ag >> 6] >> (t_ag & 63u)) & 1ULL) {
                            if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                                cli_ensure_hits_buf(p_hits_a, p_hits_b, p_hits_cap, n_hits + tn + 4096u);
                                hits = *p_hits_a; hits_cap = *p_hits_cap;
                            }
                            uint32_t key = pos2_sh | (r + 1u);
                            for (uint32_t idx = ag_head32[t_ag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                                hits[n_hits].key  = key;
                                hits[n_hits].pos1 = t_pos_b[idx];
                                n_hits++;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t qi = qbeg; qi < qend; qi++) {
                    uint32_t qpk     = q_pk32[qi];
                    uint32_t qag     = qpk & ag_mask;
                    uint32_t pos2_sh = (qpk >> ag_bits) << 4;
                    if ((bm[qag >> 6] >> (qag & 63u)) & 1ULL) {
                        if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                            cli_ensure_hits_buf(p_hits_a, p_hits_b, p_hits_cap, n_hits + tn + 4096u);
                            hits = *p_hits_a; hits_cap = *p_hits_cap;
                        }
                        for (uint32_t idx = ag_head32[qag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                            hits[n_hits].key  = pos2_sh;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                }
            }

            for (uint32_t k = 0; k < tn; k++) ag_head32[t_ag_b[k]] = UINT32_MAX;
        }
    }
    return n_hits;
}

static inline void cli_process_single_hit(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    hitprocinfo *hp
) {
    if (__builtin_expect(g_cli_stats_on, 0)) {
        CliPackedHit one = { 0u, pos1 };
        cli_stats_observe_hits(0, ctx->cur_epoch, ctx->seed_len, hp, ctx->max_sub, ctx->xdrop8_safe, ctx->msub8,
                               t_v, t_cls, t_len, q_v, q_cls, q_len, pos2, &one, 1u);
    }
    if (t_cls != NULL) {
        CliPackedHit ph = { 0u, pos1 };
        uint32_t cur = 0;
        if (cli_run_xdrop_batch_leaf(ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                                     hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe,
                                     (ctx->t_has_sent | ctx->q_has_sent),
                                     ctx->msub64, ctx->msub8, hp->scoring->sub,
                                     t_v, t_cls, t_len, q_v, q_cls, q_len, pos2, &ph, 1u, &cur, ctx->cand_buf) != 0u) {
            CliHspCand c = ctx->cand_buf[0];
            cli_finalize_hsp_candidate(t_v, q_v, c.pos1, c.pos2,
                                       (int32_t)c.pos1 - (int32_t)c.pos2,
                                       c.stop_l_pos, c.stop_r_pos, hp);
        }
    } else {
        cli_process_seed_hit_scalar(ctx, t_v, t_len, q_v, q_len, pos1, pos2, hp);
    }
}

static void cli_probe_direct_seed(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint64_t w, uint32_t pos2, uint32_t lim1,
    hitprocinfo *hp
) {
    uint32_t ry  = (uint32_t)_pext_u64(w, ctx->mask_ry);
    uint32_t beg = ctx->ry_off[ry];
    uint32_t end = ctx->ry_off[ry + 1u];
    if (beg == end) return;

    const uint16_t *ag_arr  = ctx->ag_arr;
    const uint32_t *pos_arr = ctx->pos_arr;
    if (__builtin_expect(lim1 != UINT32_MAX, 0)) {
        beg = cli_csr_first_lt(pos_arr, beg, end, lim1);
        if (beg == end) return;
    }
    uint16_t qag  = (uint16_t)_pext_u64(w, ctx->mask_ag);
    uint32_t n_hits = 0;
    CliRawHit *hits = ctx->hit_buf;
    uint32_t j = beg;

#if defined(__AVX512BW__)
    const __m512i v_one16 = _mm512_set1_epi16(1);
    __m512i v_qag = _mm512_set1_epi16((short)qag);
    if (ctx->with_trans == 1u) {
        for (; j + 32u <= end; j += 32u) {
            __m512i v_t   = _mm512_loadu_si512((const void *)(ag_arr + j));
            __m512i v_xor = _mm512_xor_si512(v_t, v_qag);
            __mmask32 m   = _mm512_testn_epi16_mask(v_xor, _mm512_sub_epi16(v_xor, v_one16));
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = (uint16_t)ctx->lz_rank[cli_lzcnt32_safe((uint32_t)(ag_arr[idx] ^ qag))];
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
        uint32_t rem = end - j;
        if (rem > 0u) {
            __m512i v_t   = _mm512_loadu_si512((const void *)(ag_arr + j));
            __m512i v_xor = _mm512_xor_si512(v_t, v_qag);
            __mmask32 tail_mask = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            __mmask32 m   = _mm512_mask_testn_epi16_mask(tail_mask, v_xor, _mm512_sub_epi16(v_xor, v_one16));
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = (uint16_t)ctx->lz_rank[cli_lzcnt32_safe((uint32_t)(ag_arr[idx] ^ qag))];
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
    } else {
        for (; j + 32u <= end; j += 32u) {
            __m512i v_t = _mm512_loadu_si512((const void *)(ag_arr + j));
            __mmask32 m = _mm512_cmpeq_epi16_mask(v_t, v_qag);
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = 0u;
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
        uint32_t rem = end - j;
        if (rem > 0u) {
            __m512i v_t = _mm512_loadu_si512((const void *)(ag_arr + j));
            __mmask32 tail_mask = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            __mmask32 m = _mm512_mask_cmpeq_epi16_mask(tail_mask, v_t, v_qag);
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = 0u;
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
    }
#else
    for (; j < end; j++) {
        uint32_t xv = (uint32_t)(ag_arr[j] ^ qag);
        int match = (ctx->with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
        if (match) {
            if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                ctx->hit_cap *= 2u;
                ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                hits = ctx->hit_buf;
            }
            hits[n_hits].xor_val = (ctx->with_trans == 1u) ? (uint16_t)ctx->lz_rank[cli_lzcnt32_safe(xv)] : 0u;
            hits[n_hits].pos1    = pos_arr[j];
            n_hits++;
        }
    }
#endif

    if (n_hits == 0u) return;
    if (n_hits == 1u || ctx->with_trans == 0u) {
        for (uint32_t a = 0; a < n_hits; a++) {
            cli_process_single_hit(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[a].pos1, pos2, hp);
        }
    } else {
        for (uint32_t a = 1; a < n_hits; a++) {
            CliRawHit key = hits[a];
            int32_t k = (int32_t)a - 1;
            while (k >= 0 && hits[k].xor_val > key.xor_val) {
                hits[k + 1] = hits[k];
                k--;
            }
            hits[k + 1] = key;
        }
        for (uint32_t a = 0; a < n_hits; a++) {
            cli_process_single_hit(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[a].pos1, pos2, hp);
        }
    }
}

static void cli_search_direct(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    int self_mode,
    uint64_t opp_sum,
    const seqpartition *q_sp
) {
    const uint32_t seed_len = ctx->seed_len;
    if (q_len < seed_len) return;
    cli_reset_diag_hash(ctx);

    uint32_t part_ix = 0;
    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t i = 0;

#define CLI_DIRECT_LIM1(p2_val) \
    ((self_mode == 0) ? UINT32_MAX : cli_self_lim1((p2_val), self_mode, opp_sum, seed_len, q_sp, &part_ix))

#if defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const __m512i v_u2b0  = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
    const __m512i v_u2b1  = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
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
            if (run < seed_len - 1u) {
                uint32_t need = (seed_len - 1u) - run;
                for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
            }
            for (; k < 64u; k++) {
                uint32_t p2 = i + k + 1u;
                w = (w << 2) | (uint64_t)bbuf[k];
                cli_probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, p2, CLI_DIRECT_LIM1(p2), hp);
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
                    if (run >= seed_len) {
                        uint32_t p2 = i + k + 1u;
                        cli_probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, p2, CLI_DIRECT_LIM1(p2), hp);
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
        if (run >= seed_len) {
            uint32_t p2 = i + 1u;
            cli_probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, p2, CLI_DIRECT_LIM1(p2), hp);
        }
    }
#undef CLI_DIRECT_LIM1
}

#include "p2_tiled_search.h"

static void fast_lastz_cli_search_strand_impl(seq *target, seq *query, control *p, void *hitProcInfo) {
    FastCliEngine *ctx = &g_cli;
    if (!ctx->active || ctx->n_t_seeds == 0u) return;

    uint32_t t_len = target->len;
    uint32_t q_len = query->len;
    if (t_len < ctx->seed_len || q_len < ctx->seed_len) return;

    int self_mode = 0;
    uint64_t opp_sum = 0;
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

    // If query is partitioned ([multiple]) and target was not, NUL separator in query needs exact class 0
    if (query->partition.p != NULL && ctx->mcls_q[0] >= 7u && ctx->xdrop16_safe) {
        build_dynamic_xdrop_lut(ctx, p->maskedScoring, p->xDrop, 1);
        cli_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, (t_len >> 1) + 128u);
        ctx->t_cls_ok = cli_encode_mcls_4b(ctx->t_cls, target->v, t_len, ctx->mcls_t, &ctx->t_has_sent);
    }

    hitprocinfo *hp = (hitprocinfo *)hitProcInfo;
    int q_cls_ok = 0;
    ctx->q_has_sent = 0;
    if (ctx->t_cls_ok) {
        cli_ensure_u8(&ctx->q_cls, &ctx->q_cls_cap, q_len + 128u);
        q_cls_ok = cli_encode_mcls(ctx->q_cls, query->v, q_len, ctx->mcls_q, 7u, &ctx->q_has_sent);
    }
    const u8 *t_cls = (ctx->t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL;
    if (g_cli_prof_on) {
        g_prof_flags_info = (ctx->use_csr ? 1 : 0) | (ctx->xdrop16_safe ? 2 : 0) |
                            (ctx->xdrop8_safe ? 4 : 0) | (ctx->t_cls_ok ? 8 : 0) |
                            (q_cls_ok ? 16 : 0) | ((ctx->t_has_sent | ctx->q_has_sent) ? 32 : 0) |
                            (ctx->shm_hit ? 64 : 0);
    }

    int p2_set = p2_mode_setting();
    int full_nth = fast_lastz_cli_get_threads();
    if (full_nth > CLI_MAX_THREADS) full_nth = CLI_MAX_THREADS;
    int p2_want_nth = full_nth;
    if (q_len > ctx->seed_len && (uint32_t)p2_want_nth > (q_len - ctx->seed_len + 1u) / 4096u) {
        p2_want_nth = (int)((q_len - ctx->seed_len + 1u) / 4096u);
    }
    const int use_p2_shadow = p2_shadow_enabled() && !g_cli_stats_on &&
                              (ctx->ry_bits <= 15u && ctx->ag_bits <= 15u);
#ifdef RC_ENABLE_CUDA
    if (!use_p2_shadow && !g_cli_stats_on && p2_set > 0 &&
        ctx->use_csr && t_cls != NULL && (ctx->ry_bits <= 15u && ctx->ag_bits <= 15u)) {
        if (p2_try_cuda_hybrid_search(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                                      full_nth, self_mode, opp_sum, &query->partition, NULL)) {
            return;
        }
    }
#endif
    const int p2_auto_ok = (ctx->use_csr && p2_want_nth >= 1 && q_len >= 65536u &&
                            t_len >= 65536u && t_cls != NULL && ctx->n_t_seeds >= 4096u &&
                            (uint64_t)t_len * (uint64_t)q_len >= 4000000000000ULL);
    const int use_p2_direct = !use_p2_shadow && !g_cli_stats_on &&
                              (ctx->ry_bits <= 15u && ctx->ag_bits <= 15u) &&
                              ((p2_set == 1) || (p2_set == 2 && p2_auto_ok));
    if (use_p2_direct) {
        if (p2_want_nth >= 1 && (p2_set == 1 || q_len >= 65536u) && t_cls != NULL) {
            p2_search_strand_mt(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                                p2_want_nth, self_mode, opp_sum, &query->partition, NULL);
        } else {
            p2_search_strand_st(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                                self_mode, opp_sum, &query->partition, NULL);
        }
        return;
    }
    P2HspVec p2_sh_ref = { NULL, 0u, 0u };
    P2ShadowSink p2_sink = { &p2_sh_ref, hp, 1 };
    hitprocinfo hp_shadow;
    if (use_p2_shadow) {
        hp_shadow = *hp;
        hp_shadow.reporter     = p2_shadow_reporter_cb;
        hp_shadow.reporterInfo = &p2_sink;
        hp = &hp_shadow;
    }

    // 1. Succinct CSR zero-sort streaming mode (all <=24-bit seeds on >= 128 kbp targets)
    if (ctx->use_csr) {
        int want_nth = fast_lastz_cli_get_threads();
        if (want_nth > CLI_MAX_THREADS) want_nth = CLI_MAX_THREADS;
        if ((uint32_t)want_nth > (q_len - ctx->seed_len + 1u) / 4096u)
            want_nth = (int)((q_len - ctx->seed_len + 1u) / 4096u);
        if (want_nth > 1 && q_len >= 65536u && t_cls != NULL) {
            cli_search_mt(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                          want_nth, 0, self_mode, opp_sum, &query->partition);
        } else if (self_mode == 0) {
            cli_search_csr_st(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp);
        } else {
            cli_search_csr_st_self(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                                   self_mode, opp_sum, &query->partition);
        }
        goto strand_done_check_shadow;
    }

    // 2. Bounded-memory L1/L2 query-tiled RY-bucket join (for >24-bit heavy seeds like 14of22 or medium targets)
    if (ctx->n_t_seeds >= 4096u && q_len >= 2048u) {
        int want_nth = fast_lastz_cli_get_threads();
        if (want_nth > CLI_MAX_THREADS) want_nth = CLI_MAX_THREADS;
        if ((uint32_t)want_nth > (q_len - ctx->seed_len + 1u) / 4096u)
            want_nth = (int)((q_len - ctx->seed_len + 1u) / 4096u);
        if (want_nth > 1 && q_len >= 65536u && t_cls != NULL) {
            cli_search_mt(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                          want_nth, 1, self_mode, opp_sum, &query->partition);
            goto strand_done_check_shadow;
        }

        cli_reset_diag_hash(ctx);

        uint32_t tile_sz = (ctx->n_t_seeds >= 131072u) ? 16384u : CLI_Q_TILE;
        if (ctx->q_seed_cap < tile_sz + 64u) {
            free(ctx->q_tmp_pack); free(ctx->q_pk32);
            ctx->q_seed_cap = tile_sz + 64u;
            ctx->q_tmp_pack = (uint64_t *)cli_alloc64((size_t)ctx->q_seed_cap * sizeof(uint64_t));
            ctx->q_pk32     = (uint32_t *)cli_alloc64((size_t)ctx->q_seed_cap * sizeof(uint32_t));
        }
        if (ctx->hits_cap == 0u) {
            cli_ensure_hits(ctx, 131072u);
        }

        for (uint32_t tile_beg = 0; tile_beg < q_len; tile_beg += tile_sz) {
            uint32_t tile_end = (tile_beg + tile_sz < q_len) ? (tile_beg + tile_sz) : q_len;
            if (tile_end < ctx->seed_len) continue;
            uint32_t pos2_base = tile_beg + 1u;

            uint32_t n_q = cli_extract_seeds_range(ctx, query->v, tile_beg, tile_end, pos2_base, 1u,
                                                   ctx->q_tmp_pack, ctx->q_ry_cur);
            if (n_q == 0u) continue;

            cli_scatter_pk32(ctx->q_tmp_pack, n_q, ctx->ry_buckets, ctx->ag_bits,
                             ctx->q_ry_off, ctx->q_ry_cur, ctx->q_pk32);

            uint32_t tmax_lim1 = cli_tile_max_lim1(tile_beg, tile_end, self_mode, opp_sum, ctx->seed_len, &query->partition);
            uint32_t n_hits = cli_s2_join_tiled_buf(ctx, ctx->q_ry_off, ctx->q_pk32,
                                                    ctx->ag_head32, ctx->ag_next32,
                                                    &ctx->hits_a, &ctx->hits_b, &ctx->hits_cap, tmax_lim1);
            if (n_hits == 0u) continue;

            if (__builtin_expect(self_mode != 0, 0)) {
                n_hits = cli_filter_self_packed_hits(ctx->hits_a, n_hits, pos2_base,
                                                     self_mode, opp_sum, ctx->seed_len, &query->partition);
                if (n_hits == 0u) continue;
            }

            uint32_t max_key = ((tile_end - pos2_base) << 4) | 15u;
            CliPackedHit *sorted = cli_radix_sort_hits(ctx->hits_a, ctx->hits_b, n_hits, max_key);

            if (__builtin_expect(g_cli_stats_on, 0)) {
                cli_stats_observe_hits(0, ctx->cur_epoch, ctx->seed_len, hp, ctx->max_sub, ctx->xdrop8_safe, ctx->msub8,
                                       target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, pos2_base, sorted, n_hits);
            }
            if (t_cls != NULL) {
                const int has_sent = (ctx->t_has_sent | ctx->q_has_sent);
                uint32_t cur_h = 0;
                while (cur_h < n_hits) {
                    uint32_t nc = cli_run_xdrop_batch_leaf(
                        ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                        hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, has_sent,
                        ctx->msub64, ctx->msub8, hp->scoring->sub,
                        target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, pos2_base,
                        sorted, n_hits, &cur_h, ctx->cand_buf);
                    for (uint32_t c = 0; c < nc; c++) {
                        CliHspCand hc = ctx->cand_buf[c];
                        cli_finalize_hsp_candidate(target->v, query->v,
                                                   hc.pos1, hc.pos2,
                                                   (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                                   hc.stop_l_pos, hc.stop_r_pos, hp);
                    }
                }
            } else {
                for (uint32_t h = 0; h < n_hits; h++) {
                    cli_process_seed_hit_scalar(ctx, target->v, t_len, query->v, q_len,
                                                sorted[h].pos1, pos2_base + (sorted[h].key >> 4), hp);
                }
            }
        }
        goto strand_done_check_shadow;
    }

    // 3. Direct search for small windows (< 4096 target seeds or < 2048 bp query)
    cli_search_direct(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                      self_mode, opp_sum, &query->partition);

strand_done_check_shadow:
    if (use_p2_shadow) {
        P2HspVec p2_sh_got = { NULL, 0u, 0u };
        if (p2_want_nth >= 1 && q_len >= 65536u && t_cls != NULL) {
            p2_search_strand_mt(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len,
                                p2_sink.inner_hp, p2_want_nth, self_mode, opp_sum, &query->partition, &p2_sh_got);
        } else {
            p2_search_strand_st(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len,
                                p2_sink.inner_hp, self_mode, opp_sum, &query->partition, &p2_sh_got);
        }
        p2_verify_shadow_hsps("strand", t_len, q_len, self_mode, &p2_sh_ref, &p2_sh_got);
        free(p2_sh_got.data);
        free(p2_sh_ref.data);
    }
}

int fast_lastz_cli_can_batch_short_queries(const control *p, const seq *query) {
    FastCliEngine *ctx = &g_cli;
    if (!ctx->active || !ctx->use_csr || !ctx->t_cls_ok || ctx->n_t_seeds == 0u) return 0;
    if (ctx->ag_bits > 15u || ctx->ry_bits > 15u) return 0;
    if (fast_lastz_cli_get_threads() < 2) return 0;
    if (!p || p->selfCompare || p->whichStrand < 0 || p->anchorsFile != NULL || p->hspImmediate) return 0;
    if (!query || query->partition.p != NULL || query->vq != NULL ||
        query->choresFile != NULL || query->fileType == seq_type_qdna) return 0;
    return 1;
}

void fast_lastz_cli_set_active_batch_slot(int32_t slot_idx) {
    g_cli.batch_active_slot = slot_idx;
}

uint32_t fast_lastz_cli_get_batch_slot_count(int32_t slot_idx) {
    if (slot_idx < 0) return 0u;
    MtCsrShared *sh = (MtCsrShared *)g_cli.mt_pool;
    if (!sh || (uint32_t)slot_idx >= sh->b_n_slots) return 0u;
    return sh->b_slot_hsp_cnt[slot_idx];
}

segtable *fast_lastz_cli_fill_batch_slot_anchors(int32_t slot_idx, segtable *dst_anchors, int rcf_id, const u8 **out_rc) {
    if (out_rc) *out_rc = NULL;
    if (slot_idx < 0) return dst_anchors;
    MtCsrShared *sh = (MtCsrShared *)g_cli.mt_pool;
    if (!sh || (uint32_t)slot_idx >= sh->b_n_slots) return dst_anchors;
    if (out_rc) *out_rc = sh->b_slot_rc[slot_idx];
    uint32_t cnt = sh->b_slot_hsp_cnt[slot_idx];
    if (cnt > 0u && dst_anchors != NULL) {
        dst_anchors->haveScores = true;
        const MtHspOut *arr = sh->b_out_hsps.data + sh->b_slot_hsp_off[slot_idx];
        for (uint32_t k = 0; k < cnt; k++) {
            unspos len = arr[k].hsp_len;
            dst_anchors = add_segment(dst_anchors,
                                      arr[k].hsp_pos1 - len,
                                      arr[k].hsp_pos2 - len,
                                      len,
                                      arr[k].sim,
                                      rcf_id,
                                      0);
        }
    }
    return dst_anchors;
}

typedef struct {
    FastCliEngine                *ctx;
    MtCsrShared                  *sh;
    const FastCliShortQueryInput *queries;
    const u8                     *cmap;
    u8                           *q_cat;
    u8                           *q_cat_cls;
    uint32_t                      n_slots;
    int                           both_strands;
    int                           t_qok [CLI_MAX_THREADS];
    int                           t_sent[CLI_MAX_THREADS];
} CliBatchCatPrepArg;

static void cli_batch_cat_prep_worker(int tid, int nth, void *varg) {
    CliBatchCatPrepArg *a = (CliBatchCatPrepArg *)varg;
    const uint32_t s_beg = (uint32_t)(((uint64_t)(uint32_t)tid * a->n_slots) / (uint32_t)nth);
    const uint32_t s_end = (uint32_t)(((uint64_t)(uint32_t)(tid + 1) * a->n_slots) / (uint32_t)nth);
    a->t_qok [tid] = 1;
    a->t_sent[tid] = 0;
    if (s_beg >= s_end) return;

    u8       *q_cat = a->q_cat;
    const u8 *cmap  = a->cmap;
    const int both  = a->both_strands;
    MtCsrShared *sh = a->sh;

    for (uint32_t s = s_beg; s < s_end; s++) {
        uint32_t qi   = both ? (s >> 1) : s;
        uint32_t slen = a->queries[qi].len;
        uint32_t off  = sh->b_slot_cat_off[s];
        uint32_t noff = sh->b_slot_cat_off[s + 1u];
        u8 *dst       = q_cat + off;
        const u8 *src = a->queries[qi].fwd_v;
        if (both && (s & 1u)) {
            for (uint32_t k = 0; k < slen; k++) dst[k] = cmap[src[slen - 1u - k]];
        } else if (slen > 0u) {
            memcpy(dst, src, slen);
        }
        memset(dst + slen, 0, noff - (off + slen));
    }

    if (a->ctx->t_cls_ok) {
        uint32_t b0 = sh->b_slot_cat_off[s_beg];
        uint32_t b1 = sh->b_slot_cat_off[s_end];
        int l_sent  = 0;
        int l_ok    = cli_encode_mcls(a->q_cat_cls + b0, q_cat + b0, b1 - b0, a->ctx->mcls_q, 7u, &l_sent);
        a->t_qok [tid] = l_ok;
        a->t_sent[tid] = l_sent;
    }
}

typedef struct {
    MtCsrShared *sh;
    uint32_t     n_slots;
    uint32_t     cur_slot;
} CliBatchCatReporterCtx;

static u32 cli_batch_cat_hsp_reporter(void *info, unspos pos1, unspos cat_pos2, unspos len, score sim) {
    CliBatchCatReporterCtx *rc = (CliBatchCatReporterCtx *)info;
    MtCsrShared *sh  = rc->sh;
    uint32_t     cur = rc->cur_slot;
    const uint32_t n = rc->n_slots;
    while (cur + 1u < n && cat_pos2 > sh->b_slot_cat_off[cur + 1u]) {
        cur++;
    }
    rc->cur_slot = cur;
    uint32_t local_pos2 = cat_pos2 - sh->b_slot_cat_off[cur];
    if (sh->b_slot_hsp_cnt[cur] == 0u) {
        sh->b_slot_hsp_off[cur] = sh->b_out_hsps.len;
    }
    sh->b_slot_hsp_cnt[cur]++;
    mt_hspvec_push(&sh->b_out_hsps, 0ULL, pos1, local_pos2, len, sim);
    return len;
}

void fast_lastz_cli_presearch_short_batch(
    seq *target, control *p, void *hitProcInfo,
    const FastCliShortQueryInput *queries, uint32_t n_queries,
    int both_strands
) {
    double _ts0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    FastCliEngine *ctx = &g_cli;
    ctx->batch_active_slot = -1;
    if (!ctx->active || ctx->n_t_seeds == 0u || n_queries == 0u || target->len < ctx->seed_len) return;

    const uint32_t n_slots = both_strands ? (2u * n_queries) : n_queries;
    if (n_slots > CLI_BATCH_MAX_SLOTS) {
        fprintf(stderr, "[E::rabbitlastz] n_slots %u exceeds CLI_BATCH_MAX_SLOTS\n", n_slots);
        exit(1);
    }

    int nth = fast_lastz_cli_get_threads();
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    if (nth < 1) nth = 1;

    // Ensure NUL separator has exact class 0 in mcls_q / mcls_t (lazy one-time upgrade if target was unpartitioned)
    if (ctx->mcls_q[0] >= 7u && ctx->xdrop16_safe) {
        build_dynamic_xdrop_lut(ctx, p->maskedScoring, p->xDrop, 1);
        cli_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, (target->len >> 1) + 128u);
        memset(ctx->t_cls + (target->len >> 1), 0, 128u);
        ctx->t_cls_ok = cli_encode_mcls_4b(ctx->t_cls, target->v, target->len, ctx->mcls_t, &ctx->t_has_sent);
    }

    MtCsrShared *sh = cli_ensure_mt_pool(ctx, nth < 2 ? 2 : nth);

    // Pack all strand slots into one unified 64B-aligned NUL-padded Q_cat stream (>=64 NUL bytes between every slot!)
    uint64_t cur_off = 64ULL;
    for (uint32_t s = 0; s < n_slots; s++) {
        uint32_t qi   = both_strands ? (s >> 1) : s;
        uint32_t slen = queries[qi].len;
        sh->b_slot_cat_off[s] = (uint32_t)cur_off;
        sh->b_slot_hsp_off[s] = 0u;
        sh->b_slot_hsp_cnt[s] = 0u;
        cur_off = (cur_off + (uint64_t)slen + 64ULL + 63ULL) & ~63ULL;
    }
    sh->b_slot_cat_off[n_slots] = (uint32_t)cur_off;
    uint64_t total_alloc = cur_off + 128ULL;
    if (total_alloc > 0x7FFFFFFFULL) {
        fprintf(stderr, "[E::rabbitlastz] short batch unified Q_cat arena overflow\n");
        exit(1);
    }
    const uint32_t cat_len = (uint32_t)cur_off;
    cli_ensure_u8(&ctx->b_rc_arena,   &ctx->b_rc_cap,   (uint32_t)total_alloc);
    cli_ensure_u8(&ctx->b_qcls_arena, &ctx->b_qcls_cap, (uint32_t)total_alloc);

    u8 *q_cat     = ctx->b_rc_arena;
    u8 *q_cat_cls = ctx->b_qcls_arena;
    memset(q_cat, 0, 64u);
    memset(q_cat_cls, ctx->mcls_q[0], 64u);
    memset(q_cat + cat_len, 0, 128u);
    memset(q_cat_cls + cat_len, ctx->mcls_q[0], 128u);

    for (uint32_t s = 0; s < n_slots; s++) {
        sh->b_slot_rc[s] = (both_strands && (s & 1u)) ? (q_cat + sh->b_slot_cat_off[s]) : NULL;
    }
    sh->b_n_slots      = n_slots;
    sh->b_out_hsps.len = 0u;

    int prep_nth = nth;
    if ((uint32_t)prep_nth > n_slots) prep_nth = (int)n_slots;
    if (prep_nth < 1) prep_nth = 1;

    CliBatchCatPrepArg prep;
    prep.ctx          = ctx;
    prep.sh           = sh;
    prep.queries      = queries;
    prep.cmap         = (p->scoring && p->scoring->qToComplement) ? p->scoring->qToComplement : nuc_to_complement;
    prep.q_cat        = q_cat;
    prep.q_cat_cls    = q_cat_cls;
    prep.n_slots      = n_slots;
    prep.both_strands = both_strands;
    cli_pool_parallel_run(cli_batch_cat_prep_worker, &prep, prep_nth);

    int q_cls_ok   = ctx->t_cls_ok ? 1 : 0;
    int q_has_sent = (ctx->mcls_q[0] == 7u) ? 1 : 0;
    for (int t = 0; t < prep_nth; t++) {
        q_cls_ok   &= prep.t_qok[t];
        q_has_sent |= prep.t_sent[t];
    }
    ctx->q_has_sent = q_has_sent;
    const u8 *t_cls = (ctx->t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL;

    CliBatchCatReporterCtx rctx = { sh, n_slots, 0u };
    hitprocinfo hp_wrap         = *(hitprocinfo *)hitProcInfo;
    hp_wrap.reporter            = cli_batch_cat_hsp_reporter;
    hp_wrap.reporterInfo        = &rctx;
    hp_wrap.anchors             = NULL;

    int want_nth = nth;
    if (cat_len > ctx->seed_len && (uint32_t)want_nth > (cat_len - ctx->seed_len + 1u) / 4096u) {
        want_nth = (int)((cat_len - ctx->seed_len + 1u) / 4096u);
    }
    int p2_set = p2_mode_setting();
    const int use_p2_shadow = p2_shadow_enabled() && !g_cli_stats_on &&
                              (ctx->ry_bits <= 15u && ctx->ag_bits <= 15u);
    const int p2_auto_ok = (ctx->use_csr && want_nth >= 1 && cat_len >= 16384u &&
                            target->len >= 65536u && t_cls != NULL && ctx->n_t_seeds >= 4096u &&
                            (uint64_t)target->len * (uint64_t)cat_len >= 4000000000000ULL);
    const int use_p2_direct = !use_p2_shadow && !g_cli_stats_on &&
                              (ctx->ry_bits <= 15u && ctx->ag_bits <= 15u) &&
                              ((p2_set == 1) || (p2_set == 2 && p2_auto_ok));
#ifdef RC_ENABLE_CUDA
    if (!use_p2_shadow && !g_cli_stats_on && p2_set > 0 &&
        ctx->use_csr && t_cls != NULL && (ctx->ry_bits <= 15u && ctx->ag_bits <= 15u) &&
        p2_try_cuda_hybrid_search(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len,
                                  &hp_wrap, nth, 0, 0, NULL, NULL)) {
        /* Handled by CUDA + CPU hybrid engine */
    } else
#endif
    if (use_p2_direct) {
        if (want_nth >= 1 && (p2_set == 1 || cat_len >= 16384u) && t_cls != NULL) {
            p2_search_strand_mt(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len,
                                &hp_wrap, want_nth, 0, 0, NULL, NULL);
        } else {
            p2_search_strand_st(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len,
                                &hp_wrap, 0, 0, NULL, NULL);
        }
    } else if (use_p2_shadow) {
        P2HspVec p2_sh_ref = { NULL, 0u, 0u };
        P2ShadowSink p2_sink = { &p2_sh_ref, &hp_wrap, 1 };
        hitprocinfo hp_shadow = hp_wrap;
        hp_shadow.reporter     = p2_shadow_reporter_cb;
        hp_shadow.reporterInfo = &p2_sink;
        if (want_nth > 1 && cat_len >= 16384u && t_cls != NULL) {
            cli_search_mt(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len,
                          &hp_shadow, want_nth, 0, 0, 0, NULL);
        } else {
            cli_search_csr_st(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len, &hp_shadow);
        }
        P2HspVec p2_sh_got = { NULL, 0u, 0u };
        if (want_nth >= 1 && cat_len >= 16384u && t_cls != NULL) {
            p2_search_strand_mt(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len,
                                &hp_wrap, want_nth, 0, 0, NULL, &p2_sh_got);
        } else {
            p2_search_strand_st(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len,
                                &hp_wrap, 0, 0, NULL, &p2_sh_got);
        }
        p2_verify_shadow_hsps("Q_cat", target->len, cat_len, 0, &p2_sh_ref, &p2_sh_got);
        free(p2_sh_got.data);
        free(p2_sh_ref.data);
    } else if (want_nth > 1 && cat_len >= 16384u && t_cls != NULL) {
        cli_search_mt(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len,
                      &hp_wrap, want_nth, 0, 0, 0, NULL);
    } else {
        cli_search_csr_st(ctx, target->v, t_cls, target->len, q_cat, q_cat_cls, cat_len, &hp_wrap);
    }

    if (g_cli_prof_on) {
        g_prof_flags_info = (ctx->use_csr ? 1 : 0) | (ctx->xdrop16_safe ? 2 : 0) |
                            (ctx->xdrop8_safe ? 4 : 0) | (ctx->t_cls_ok ? 8 : 0) |
                            (q_cls_ok ? 16 : 0) | ((ctx->t_has_sent | ctx->q_has_sent) ? 32 : 0) |
                            (ctx->shm_hit ? 64 : 0);
        g_prof_seed_s += cli_now_sec() - _ts0;
    }
}

void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo) {
    FastCliEngine *ctx = &g_cli;
    if (ctx->batch_active_slot >= 0) {
        int32_t s = ctx->batch_active_slot;
        MtCsrShared *sh = (MtCsrShared *)ctx->mt_pool;
        if (sh && (uint32_t)s < sh->b_n_slots) {
            uint32_t cnt = sh->b_slot_hsp_cnt[s];
            if (cnt > 0u) {
                hitprocinfo *hp = (hitprocinfo *)hitProcInfo;
                if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                    (*(hp->anchors))->haveScores = true;
                }
                const MtHspOut *arr = sh->b_out_hsps.data + sh->b_slot_hsp_off[s];
                for (uint32_t k = 0; k < cnt; k++) {
                    (*hp->reporter)(hp->reporterInfo,
                                    arr[k].hsp_pos1,
                                    arr[k].hsp_pos2,
                                    arr[k].hsp_len,
                                    arr[k].sim);
                }
            }
        }
        return;
    }
    double _ts0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    fast_lastz_cli_search_strand_impl(target, query, p, hitProcInfo);
    if (g_cli_prof_on) g_prof_seed_s += cli_now_sec() - _ts0;
}

void fast_lastz_cli_cleanup(void) {
    cli_prof_report_dtor();
    cli_stats_report_dtor();
    FastCliEngine *ctx = &g_cli;
    ctx->batch_active_slot = -1;
    cli_destroy_mt_pool(ctx);
    cli_unmap_shm_target(ctx);
    p2_free_target_tiles(ctx);
    p2_free_mt_state(ctx);
    if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
    gapped_extend_tls_cleanup();
    if (ctx->b_rc_cap > 0u)     { free(ctx->b_rc_arena);   ctx->b_rc_arena   = NULL; ctx->b_rc_cap   = 0; }
    if (ctx->b_qcls_cap > 0u)   { free(ctx->b_qcls_arena); ctx->b_qcls_arena = NULL; ctx->b_qcls_cap = 0; }
    if (ctx->t_cls_cap > 0u)    { free(ctx->t_cls);    ctx->t_cls = NULL;    ctx->t_cls_cap = 0; }
    if (ctx->q_cls_cap > 0u)    { free(ctx->q_cls);    ctx->q_cls = NULL;    ctx->q_cls_cap = 0; }
    if (ctx->csr_bm_cap > 0u)   { free(ctx->csr_bm);   ctx->csr_bm = NULL;   ctx->csr_bm_cap = 0; }
    if (ctx->csr_rank_cap > 0u) { free(ctx->csr_rank); ctx->csr_rank = NULL; ctx->csr_rank_cap = 0; }
    if (ctx->csr_off_cap > 0u)  { free(ctx->csr_off);  ctx->csr_off = NULL;  ctx->csr_off_cap = 0; }
    free(ctx->tmp_pack);    ctx->tmp_pack = NULL;    ctx->seed_cap = 0;
    free(ctx->ry_off);      ctx->ry_off = NULL;
    free(ctx->ry_cur);      ctx->ry_cur = NULL;
    if (ctx->ag_cap > 0u)       { free(ctx->ag_arr);   ctx->ag_arr = NULL;   ctx->ag_cap = 0; }
    if (ctx->pos_cap > 0u)      { free(ctx->pos_arr);  ctx->pos_arr = NULL;  ctx->pos_cap = 0; }
    free(ctx->ag_next32);   ctx->ag_next32 = NULL;   ctx->next_cap = 0;
    free(ctx->q_ry_off);    ctx->q_ry_off = NULL;
    free(ctx->q_ry_cur);    ctx->q_ry_cur = NULL;
    free(ctx->q_tmp_pack);  ctx->q_tmp_pack = NULL;
    free(ctx->q_pk32);      ctx->q_pk32 = NULL;      ctx->q_seed_cap = 0;
    free(ctx->ag_head32);   ctx->ag_head32 = NULL;
    free(ctx->hit_buf);     ctx->hit_buf = NULL;     ctx->hit_cap = 0;
    free(ctx->hits_a);      ctx->hits_a = NULL;
    free(ctx->hits_b);      ctx->hits_b = NULL;      ctx->hits_cap = 0;
    free(ctx->stream_hits); ctx->stream_hits = NULL; ctx->stream_cap = 0;
    free(ctx->diag_tab);    ctx->diag_tab = NULL;
    ctx->active = 0;
}

#endif // AVX-512 or AVX2+BMI2
