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
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <immintrin.h>

#include "fast_cli_bridge.h"
#include "fast_red.h"
#include "fasta_io.h"

#include "utilities.h"
#include "dna_utilities.h"
#include "sequences.h"
#include "seeds.h"
#include "segment.h"
#include "seed_search.h"
#include "diag_hash.h"
#include "gapped_extend.h"
#include "lastz.h"

// ============================================================================
// 0. Thread Count Configuration
// ============================================================================

#define CLI_MAX_THREADS 64

static int g_cli_threads = 1;
static int g_cli_prof_checked     = 0;
static int g_cli_prof_on          = 0;
static double g_prof_t0           = 0.0;
static double g_prof_open_s       = 0.0;
static double g_prof_build_s      = 0.0;
static double g_prof_seed_s       = 0.0;
static double g_prof_gap_arr[4]   = { 0.0, 0.0, 0.0, 0.0 };
static _Atomic uint32_t g_prof_gap_cnt = 0;
static _Atomic uint64_t g_prof_anc     = 0;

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
        "[M::rabbitlastz_profile] wall=%.3fs | gz_open=%.3fs build_idx=%.3fs seed_xdrop=%.3fs gapped_sum=%.3fs(+=%.3fs,-=%.3fs) | anchors=%llu\n",
        tot, g_prof_open_s, g_prof_build_s, g_prof_seed_s,
        g_sum, g0, g1,
        (unsigned long long)atomic_load_explicit(&g_prof_anc, memory_order_relaxed));
}

void fast_lastz_cli_set_threads(int n) {
    if (n < 1) n = 1;
    if (n > CLI_MAX_THREADS) n = CLI_MAX_THREADS;
    g_cli_threads = n;
}

int fast_lastz_cli_get_threads(void) {
    return g_cli_threads;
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
    fast_red_default_config(&cfg, g_cli_threads);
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

static inline uint32_t cli_lzcnt32_safe(uint32_t x) {
    return x ? (uint32_t)__builtin_clz(x) : 32u;
}

static void *cli_alloc64(size_t bytes) {
    size_t sz = bytes < 64 ? 64 : bytes;
    void *p = NULL;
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

FILE *fast_lastz_open_seq_stream(const char *filename) {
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

static void *ge_mt_worker(void *arg) {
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
    return NULL;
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
            // Check first & middle byte quickly before memcmp
            if (qlen == 0 || (seq1->v[b1] == seq2->v[0] && seq1->v[b1 + (qlen >> 1)] == seq2->v[qlen >> 1]))
                return 1;
        }
    }
    return 0;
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

    int nth = g_cli_threads;
    seqpartition *sp1 = &seq1->partition;
    if (nth <= 1 || sp1->p == NULL || sp1->len < 2u || anchors->len < 16u ||
        maxPairedBases > 0 || seq2->choresFile != NULL || scoreThresh.t != 'S' ||
        gapped_extend_verbosity != 0 || gapped_extend_dbgAnchorsProgress != 0 ||
        gapped_extend_dbgAllowBatches || has_any_identical_partition(seq1, seq2))
    {
        tback *use_tb = tb_main ? tb_main : ensure_tls_ge_tb(tb_bytes);
        alignel *r1 = gapped_extend(seq1, rev1, seq2, rev2, inhibitTrivial, scoring, anchors,
                                    use_tb, allBounds, yDrop, trimToPeak, scoreThresh,
                                    maxPairedBases, overlyPairedWarn, overlyPairedKeep);
        if (g_cli_prof_on) cli_prof_record_gap(cli_now_sec() - _tg0);
        return r1;
    }

    // Group anchors (already sorted by increasing pos1 after reduce_to_points!) into target partitions
    GePartSlice *slices = (GePartSlice *)malloc((size_t)sp1->len * sizeof(GePartSlice));
    if (!slices) { perror("malloc GePartSlice"); exit(1); }
    u32 n_slices = 0;
    u32 p_ix = 0;
    u32 a_ix = 0;
    // Sort anchors by increasing pos1 so each target partition forms a contiguous slice.
    // Within each partition, gapped_extend() sorts by qSegmentsByDecreasingScore (a strict
    // total order on s, length, pos2, pos1, id), and partition NUL boundaries are hard walls.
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
        slices[n_slices].start_ix = beg;
        slices[n_slices].count    = a_ix - beg;
        n_slices++;
        p_ix++;
    }

    if (n_slices <= 1u) {
        free(slices);
        tback *use_tb = tb_main ? tb_main : ensure_tls_ge_tb(tb_bytes);
        alignel *r2 = gapped_extend(seq1, rev1, seq2, rev2, inhibitTrivial, scoring, anchors,
                                    use_tb, allBounds, yDrop, trimToPeak, scoreThresh,
                                    maxPairedBases, overlyPairedWarn, overlyPairedKeep);
        if (g_cli_prof_on) cli_prof_record_gap(cli_now_sec() - _tg0);
        return r2;
    }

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
    pthread_t ths[CLI_MAX_THREADS];
    for (int t = 1; t < use_nth; t++) {
        pthread_create(&ths[t], NULL, ge_mt_worker, &pool);
    }
    ge_mt_worker(&pool);
    for (int t = 1; t < use_nth; t++) {
        pthread_join(ths[t], NULL);
    }

    // Concatenate partition alignment lists in exact orderBegInc (increasing target partition) order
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

// ============================================================================
// 3. Multi-ISA Parameterized Seed + X-Drop Engine (AVX-512 & AVX2+BMI2)
// ============================================================================

#if !((defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__BMI2__)) || (defined(__AVX2__) && defined(__BMI2__)))

int  fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats) {
    (void)p; (void)target; (void)query; (void)has_debug_or_stats;
    return 0;
}
void fast_lastz_cli_build_target(seq *target, control *p) { (void)target; (void)p; }
int  fast_lastz_cli_is_active(void) { return 0; }
void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo) {
    (void)target; (void)query; (void)p; (void)hitProcInfo;
}
void fast_lastz_cli_cleanup(void) {
    if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
}

#else

#define CLI_DIAG_HASH_SIZE  diagHashSize
#define CLI_DIAG_HASH_MASK  (CLI_DIAG_HASH_SIZE - 1u)
#define CLI_MAX_RY_BUCKETS  32768u
#define CLI_HSP_CAND_BATCH  4096u
#define CLI_Q_TILE          65536u
#define CLI_STREAM_BATCH    16384u
#define CLI_MT_SUPER_TILE   1048576u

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

    // X-drop 8-class SIMD scoring tables
    int       xdrop16_safe;
    int       xdrop8_safe;
    int       t_cls_ok;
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
} FastCliEngine;

static FastCliEngine g_cli = { 0 };

static inline uint32_t cli_next_pow2(uint32_t x) {
    if (x <= 1u) return 1u;
    return 1u << (32 - __builtin_clz(x - 1u));
}

static void cli_ensure_u8(u8 **p, uint32_t *cap, uint32_t need) {
    if (need > *cap) {
        uint32_t nc = *cap ? *cap * 2u : 65536u;
        while (nc < need) nc *= 2u;
        free(*p);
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

    uint8_t accepted[64];
    int     n_acc = 0;
    uint8_t cls_reps[8];
    int     n_cls = 0;

    // When neither target nor query has NUL internal partition separators, skip prio_chars[0] (NUL)
    // so all active classes represent real sequence characters (enabling int8 VNNI when scores in [-127, 127]!)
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
            if (n_cls >= 8) continue;
            matched_c = n_cls++;
            cls_reps[matched_c] = ch;
        }

        accepted[n_acc++] = ch;
        ctx->mcls_q[ch]   = (uint8_t)matched_c;
        ctx->mcls_t[ch]   = (uint8_t)(matched_c << 3);
    }

    if (n_cls == 0 || ctx->mcls_q['A'] >= 8u || ctx->mcls_q['C'] >= 8u ||
        ctx->mcls_q['G'] >= 8u || ctx->mcls_q['T'] >= 8u) {
        return;
    }

    score max_s = 1, min_non_nul = 0, max_non_nul = 1;
    for (int a = 0; a < n_cls; a++) {
        for (int b = 0; b < n_cls; b++) {
            score sv = clamp_xdrop_sub(ms->sub[cls_reps[a]][cls_reps[b]], bad_clamp);
            if (sv > max_s) max_s = sv;
            ctx->msub64[(a << 3) | b] = (int16_t)sv;
            if (cls_reps[a] == 0 || cls_reps[b] == 0) {
                ctx->msub8[(a << 3) | b] = (int8_t)-128; // NUL wall sentinel for VNNI guard
            } else {
                if (sv > max_non_nul) max_non_nul = sv;
                if (sv < min_non_nul) min_non_nul = sv;
                if (sv >= -127 && sv <= 127) ctx->msub8[(a << 3) | b] = (int8_t)sv;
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

    ctx->max_sub      = (int32_t)max_s;
    ctx->xdrop16_safe = 1;
    ctx->xdrop8_safe  = (min_non_nul >= -127 && max_non_nul <= 127);
}

static inline int cli_encode_mcls(u8 *dst, const u8 *src, uint32_t len, const uint8_t *lut) {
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
}

void fast_lastz_cli_build_target(seq *target, control *p) {
    double _tb0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    FastCliEngine *ctx = &g_cli;
    cli_ensure_init(ctx);

    if (!parse_seed_masks_and_ranks(p->hitSeed,
                                    &ctx->mask_ry, &ctx->mask_ag,
                                    &ctx->ry_bits, &ctx->ag_bits,
                                    ctx->lz_rank, ctx->rank_to_ag_bit,
                                    ctx->ctl_ry, ctx->ctl_ag,
                                    &ctx->ry_mask4, &ctx->ag_mask4)) {
        ctx->active = 0;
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
        return;
    }

    uint32_t max_t_seeds = (t_len / ctx->step) + 64u;
    if (max_t_seeds > ctx->seed_cap) {
        uint32_t nc = cli_next_pow2(max_t_seeds);
        free(ctx->tmp_pack);
        ctx->tmp_pack = (uint64_t *)cli_alloc64((size_t)nc * sizeof(uint64_t));
        ctx->seed_cap = nc;
    }

    uint32_t n_seeds = cli_extract_seeds_range(ctx, target->v, 0u, t_len, 0u, ctx->step, ctx->tmp_pack, ctx->ry_cur);
    ctx->n_t_seeds = n_seeds;
    if (n_seeds == 0u) {
        ctx->t_cls_ok = 0;
        if (ctx->seed_cap > 262144u) { free(ctx->tmp_pack); ctx->tmp_pack = NULL; ctx->seed_cap = 0; }
        return;
    }

    if (n_seeds + 320u > ctx->pos_cap) {
        uint32_t nc = cli_next_pow2(n_seeds + 320u);
        free(ctx->pos_arr);
        ctx->pos_arr = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->pos_cap = nc;
    }

    const uint32_t tot_bits = ctx->ry_bits + ctx->ag_bits;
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
        cli_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, t_len + 128u);
        ctx->t_cls_ok = cli_encode_mcls(ctx->t_cls, target->v, t_len, ctx->mcls_t);
    } else {
        ctx->t_cls_ok = 0;
    }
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

// Parameterized zero-call leaf SIMD X-drop batch kernel (AVX-512BW+VBMI+VNNI / AVX-512BW / AVX2)
static __attribute__((noinline)) uint32_t cli_run_xdrop_batch_leaf(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    int xdrop8_safe,
    const int16_t * restrict msub64,
    const int8_t  * restrict msub8,
    const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos2_base,
    const CliPackedHit * restrict sorted, uint32_t n_hits,
    uint32_t * restrict cur_h,
    CliHspCand * restrict cand_buf
) {
#if defined(__AVX512BW__)
    static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
         0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
    static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};

    const __mmask32 nonseed_l0 = (__mmask32)((1u << (32u - seed_len)) - 1u);
    const __m512i v_sub_lo  = _mm512_load_si512((const void *)(msub64 +  0));
    const __m512i v_sub_hi  = _mm512_load_si512((const void *)(msub64 + 32));
    const __m512i v_idx_c02 = _mm512_load_si512((const void *)idx_c02_arr);
    const __m512i v_idx_c1  = _mm512_load_si512((const void *)idx_c1_arr);
    const __m512i v_zero    = _mm512_setzero_si512();
    const __m512i v_xdrop16 = _mm512_set1_epi16((int16_t)xDrop);
    const __m512i v_ones    = _mm512_set1_epi16(1);
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
    const __mmask64 nonseed64 = 0xFFFFFFFFULL | (((uint64_t)(uint32_t)nonseed_l0) << 32);
    const __m512i v_sub8      = _mm512_load_si512((const void *)msub8);
    const __m512i v_ones_u8   = _mm512_set1_epi8(1);
    const __m512i v_neg128    = _mm512_set1_epi8((char)-128);
#else
    (void)xdrop8_safe; (void)msub8;
#endif

    uint32_t n_cand = 0;
    uint32_t h = *cur_h;

    for (; h < n_hits; h++) {
        if (__builtin_expect(h + 12u < n_hits, 1)) {
            uint32_t np2 = pos2_base + (sorted[h + 12u].key >> 4);
            uint32_t np1 = sorted[h + 12u].pos1;
            uint32_t nhd = ((uint32_t)((int32_t)np1 - (int32_t)np2)) & CLI_DIAG_HASH_MASK;
            _mm_prefetch((const char *)&diag_tab[nhd], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 >= 64u ? np1 - 64u : 0u], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 + 31u], _MM_HINT_T0);
        }

        uint32_t pos1 = sorted[h].pos1;
        uint32_t pos2 = pos2_base + (sorted[h].key >> 4);
        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;

        uint64_t entry = diag_tab[hDiag];
        uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
        if (oldDiagEnd > pos2 - seed_len)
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

            int32_t m_ub_64, drop64;
            __m512i v_l0 = v_zero, v_l1 = v_zero;
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
            int used_vnni = 0;
            __m512i vs8 = v_zero;
            __m256i vp_hi = _mm256_setzero_si256(), vd_hi = _mm256_setzero_si256();
            if (__builtin_expect(xdrop8_safe, 1)) {
                __m512i vl64 = _mm512_or_si512(_mm512_loadu_si512((const void *)(t_cls + pos1 - 64u)),
                                               _mm512_loadu_si512((const void *)(q_cls + pos2 - 64u)));
                vs8 = _mm512_permutexvar_epi8(vl64, v_sub8);
                if (__builtin_expect(_mm512_cmpeq_epi8_mask(vs8, v_neg128) == 0ULL, 1)) {
                    used_vnni = 1;
                    __m512i vp32 = _mm512_dpbusd_epi32(v_zero, v_ones_u8, _mm512_max_epi8(vs8, v_zero));
                    __m512i vd32 = _mm512_dpbusd_epi32(v_zero, v_ones_u8, _mm512_maskz_mov_epi8(nonseed64, vs8));
                    vp_hi = _mm512_extracti64x4_epi64(vp32, 1);
                    vd_hi = _mm512_extracti64x4_epi64(vd32, 1);
                    cli_hsum_pair_epi32_256(_mm256_add_epi32(_mm512_castsi512_si256(vp32), vp_hi),
                                            _mm256_add_epi32(_mm512_castsi512_si256(vd32), vd_hi),
                                            &m_ub_64, &drop64);
                }
            }
            if (__builtin_expect(!used_vnni, 0))
#endif
            {
                __m256i vl1_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 64u)),
                                                _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 64u)));
                __m256i vl0_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 32u)),
                                                _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 32u)));
                v_l1 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl1_8), v_sub_hi);
                v_l0 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl0_8), v_sub_hi);
                __m512i v_pos64 = _mm512_adds_epi16(_mm512_max_epi16(v_l0, v_zero), _mm512_max_epi16(v_l1, v_zero));
                __m512i v_drp64 = _mm512_adds_epi16(_mm512_maskz_mov_epi16(nonseed_l0, v_l0), v_l1);
                cli_hsum_pair_epi16_512(v_pos64, v_drp64, v_ones, &m_ub_64, &drop64);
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
                if (__builtin_expect(used_vnni, 1)) {
                    cli_hsum_pair_epi32_256(vp_hi, vd_hi, &pos0, &drop0);
                } else
#endif
                {
                    cli_hsum_pair_epi16_512(_mm512_max_epi16(v_l0, v_zero),
                                            _mm512_maskz_mov_epi16(nonseed_l0, v_l0), v_ones, &pos0, &drop0);
                }
                if (pos0 >= need_left) goto emit_cand;
                if (drop0 < -xDrop) continue;
                goto emit_cand;
            }

            int32_t s_prev, d_seed;
#if defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
            if (__builtin_expect(used_vnni, 1)) {
                s_prev = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(v_zero, v_ones_u8, vs8));
                d_seed = drop64;
            } else
#endif
            {
                s_prev = _mm512_reduce_add_epi32(_mm512_madd_epi16(v_l0, v_ones))
                       + _mm512_reduce_add_epi32(_mm512_madd_epi16(v_l1, v_ones));
                d_seed = _mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_maskz_mov_epi16(nonseed_l0, v_l0), v_ones))
                       + _mm512_reduce_add_epi32(_mm512_madd_epi16(v_l1, v_ones));
            }
            int32_t s_seed = s_prev - d_seed;
            int32_t m_lb   = s_seed > 0 ? s_seed : 0;
            if (s_prev > m_lb) m_lb = s_prev;
            if (s_prev < m_lb - xDrop) continue;
            int32_t m_ub   = m_ub_64;
            uint32_t sc    = 64u;
            while (sc + 32u <= max_left) {
                __m256i vl8  = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - sc - 32u)),
                                               _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - sc - 32u)));
                __m512i v_sc = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl8), v_sub_hi);
                int32_t pos_sum, tot_sum;
                cli_hsum_pair_epi16_512(_mm512_max_epi16(v_sc, v_zero), v_sc, v_ones, &pos_sum, &tot_sum);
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
        cand_buf[n_cand].hit_idx    = h;
        n_cand++;
        if (__builtin_expect(n_cand == CLI_HSP_CAND_BATCH, 0)) {
            h++;
            break;
        }
    next_hit:;
    }

    *cur_h = h;
    return n_cand;

#else // AVX2 + BMI2 16-lane Kogge-Stone int16 X-drop batch kernel
    (void)xdrop8_safe; (void)msub8;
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
        cand_buf[n_cand].hit_idx    = h;
        n_cand++;
        if (__builtin_expect(n_cand == CLI_HSP_CAND_BATCH, 0)) {
            h++;
            break;
        }
    }
    *cur_h = h;
    return n_cand;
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
    if (t_cls != NULL) {
        uint32_t cur_h = 0;
        while (cur_h < n_hits) {
            uint32_t nc = cli_run_xdrop_batch_leaf(
                ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe,
                ctx->msub64, ctx->msub8,
                t_cls, t_len, q_cls, q_len, st_base,
                ctx->stream_hits, n_hits, &cur_h, ctx->cand_buf);
            for (uint32_t c = 0; c < nc; c++) {
                CliHspCand hc = ctx->cand_buf[c];
                cli_finalize_hsp_candidate(t_v, q_v,
                                           hc.pos1, hc.pos2,
                                           (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                           hc.stop_l_pos, hc.stop_r_pos, hp);
            }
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
    uint32_t pos1;
    uint32_t pos2;
    uint32_t ord_lo;
} MtDiagHit;

typedef struct {
    MtDiagHit *data;
    uint32_t   len;
    uint32_t   cap;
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

static inline void mt_hitvec_push(MtHitVec *v, uint32_t pos1, uint32_t pos2, uint32_t ord_lo) {
    if (__builtin_expect(v->len >= v->cap, 0)) {
        uint32_t nc = v->cap ? v->cap * 2u : 4096u;
        v->data = (MtDiagHit *)realloc(v->data, (size_t)nc * sizeof(MtDiagHit));
        if (!v->data) { perror("realloc MtHitVec"); exit(1); }
        v->cap = nc;
    }
    v->data[v->len].pos1   = pos1;
    v->data[v->len].pos2   = pos2;
    v->data[v->len].ord_lo = ord_lo;
    v->len++;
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
    int                  use_tiled;
    int                  self_mode;
    uint64_t             opp_sum;
    const seqpartition  *q_sp;
    pthread_barrier_t    bar;
    MtHitVec             outbox[CLI_MAX_THREADS][CLI_MAX_THREADS];
    MtHspVec             whsps[CLI_MAX_THREADS];
    MtHspOut            *merge_buf;
    uint32_t             merge_cap;
} MtCsrShared;

typedef struct {
    int          tid;
    MtCsrShared *sh;
} MtCsrWorkerArg;

static void *cli_csr_mt_worker(void *arg) {
    MtCsrWorkerArg *wa = (MtCsrWorkerArg *)arg;
    const int tid      = wa->tid;
    MtCsrShared *sh    = wa->sh;
    FastCliEngine *ctx = sh->ctx;

    const uint32_t nth        = (uint32_t)sh->nth;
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
    const u8 *q_v   = sh->q_v;
    const uint32_t q_len = sh->q_len;
    const s8 *u2b   = upper_nuc_to_bits;

    CliPackedHit *batch_hits = (CliPackedHit *)cli_alloc64(CLI_HSP_CAND_BATCH * sizeof(CliPackedHit));
    uint64_t     *batch_ord  = (uint64_t *)cli_alloc64(CLI_HSP_CAND_BATCH * sizeof(uint64_t));
    CliHspCand   *local_cand = (CliHspCand *)cli_alloc64(CLI_HSP_CAND_BATCH * sizeof(CliHspCand));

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
        uint32_t st_end = (st_beg + CLI_MT_SUPER_TILE < q_len) ? (st_beg + CLI_MT_SUPER_TILE) : q_len;
        uint32_t span   = st_end - st_beg;

        // 1. Phase 1: Scan slice [c_beg, c_end) and partition hits by 64B diag_tab cacheline owner
        for (uint32_t w = 0; w < nth; w++) sh->outbox[tid][w].len = 0;

        uint32_t c_beg = st_beg + (uint32_t)(((uint64_t)tid * span) / nth);
        uint32_t c_end = st_beg + (uint32_t)(((uint64_t)(tid + 1u) * span) / nth);

        if (c_beg < c_end) {
            MtHitVec *my_out = sh->outbox[tid];
            uint32_t ord_lo = 0;

            if (sh->use_tiled) {
                for (uint32_t tb = c_beg; tb < c_end; tb += 16384u) {
                    uint32_t te = (tb + 16384u < c_end) ? (tb + 16384u) : c_end;
                    if (te < seed_len) continue;
                    uint32_t p2_base = tb + 1u;
                    uint32_t n_q = cli_extract_seeds_range(ctx, q_v, tb, te, p2_base, 1u, l_tmp_pack, l_ry_cur);
                    if (n_q == 0u) continue;
                    cli_scatter_pk32(l_tmp_pack, n_q, ctx->ry_buckets, ag_bits, l_ry_off, l_ry_cur, l_pk32);
                    uint32_t tmax_lim1 = cli_tile_max_lim1(tb, te, sh->self_mode, sh->opp_sum, seed_len, sh->q_sp);
                    uint32_t n_hits = cli_s2_join_tiled_buf(ctx, l_ry_off, l_pk32, l_ag_head32, l_ag_next32,
                                                            &l_hits_a, &l_hits_b, &l_hits_cap, tmax_lim1);
                    if (n_hits == 0u) continue;
                    if (__builtin_expect(sh->self_mode != 0, 0)) {
                        n_hits = cli_filter_self_packed_hits(l_hits_a, n_hits, p2_base,
                                                             sh->self_mode, sh->opp_sum, seed_len, sh->q_sp);
                        if (n_hits == 0u) continue;
                    }
                    CliPackedHit *sorted = cli_radix_sort_hits(l_hits_a, l_hits_b, n_hits, ((te - p2_base) << 4) | 15u);
                    for (uint32_t h = 0; h < n_hits; h++) {
                        uint32_t _p1 = sorted[h].pos1;
                        uint32_t _p2 = p2_base + (sorted[h].key >> 4);
                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                        uint32_t _ow = ((_hd >> 3) * nth) >> 13;
                        mt_hitvec_push(&my_out[_ow], _p1, _p2, ord_lo++);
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
        uint32_t _k0    = _ry_sh | _qag; \
        if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) { \
            uint32_t _g = cli_csr_gid(bm, rnk, _k0); \
            uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
            for (uint32_t _x = _b; _x < _e; _x++) { \
                uint32_t _p1 = parr[_x]; \
                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                uint32_t _ow = ((_hd >> 3) * nth) >> 13; \
                mt_hitvec_push(&my_out[_ow], _p1, _p2, ord_lo++); \
            } \
        } \
        if (with_trans == 1u) { \
            for (uint32_t _r = 0; _r < ag_bits; _r++) { \
                uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]); \
                if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) { \
                    uint32_t _g = cli_csr_gid(bm, rnk, _kt); \
                    uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
                    for (uint32_t _x = _b; _x < _e; _x++) { \
                        uint32_t _p1 = parr[_x]; \
                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                        uint32_t _ow = ((_hd >> 3) * nth) >> 13; \
                        mt_hitvec_push(&my_out[_ow], _p1, _p2, ord_lo++); \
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
        uint32_t _lim1  = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix); \
        uint32_t _k0    = _ry_sh | _qag; \
        if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) { \
            uint32_t _g = cli_csr_gid(bm, rnk, _k0); \
            uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
            uint32_t _s = cli_csr_first_lt(parr, _b, _e, _lim1); \
            for (uint32_t _x = _s; _x < _e; _x++) { \
                uint32_t _p1 = parr[_x]; \
                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                uint32_t _ow = ((_hd >> 3) * nth) >> 13; \
                mt_hitvec_push(&my_out[_ow], _p1, _p2, ord_lo++); \
            } \
        } \
        if (with_trans == 1u) { \
            for (uint32_t _r = 0; _r < ag_bits; _r++) { \
                uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]); \
                if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) { \
                    uint32_t _g = cli_csr_gid(bm, rnk, _kt); \
                    uint32_t _b = coff[_g], _e = coff[_g + 1u]; \
                    uint32_t _s = cli_csr_first_lt(parr, _b, _e, _lim1); \
                    for (uint32_t _x = _s; _x < _e; _x++) { \
                        uint32_t _p1 = parr[_x]; \
                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK; \
                        uint32_t _ow = ((_hd >> 3) * nth) >> 13; \
                        mt_hitvec_push(&my_out[_ow], _p1, _p2, ord_lo++); \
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

        pthread_barrier_wait(&sh->bar);

        // 2. Phase 2: Process all hits in outbox[0 .. nth-1][tid] in exact chronological pos2 order!
        MtHspVec *my_hsps = &sh->whsps[tid];
        my_hsps->len = 0;
        uint32_t nb = 0;

        for (uint32_t c = 0; c < nth; c++) {
            const MtHitVec *iv = &sh->outbox[c][tid];
            const MtDiagHit *hd = iv->data;
            const uint32_t hlen = iv->len;
            const uint64_t c_hi = (uint64_t)c << 36;
            uint32_t idx = 0;
            while (idx < hlen) {
                uint32_t take = CLI_HSP_CAND_BATCH - nb;
                if (take > hlen - idx) take = hlen - idx;
                for (uint32_t k = 0; k < take; k++) {
                    batch_hits[nb + k].key  = (hd[idx + k].pos2 - st_beg) << 4;
                    batch_hits[nb + k].pos1 = hd[idx + k].pos1;
                    batch_ord [nb + k]      = c_hi | (uint64_t)hd[idx + k].ord_lo;
                }
                nb  += take;
                idx += take;
                if (nb == CLI_HSP_CAND_BATCH) {
                    uint32_t cur_h = 0;
                    while (cur_h < nb) {
                        uint32_t nc = cli_run_xdrop_batch_leaf(
                            ctx->diag_tab, ctx->cur_epoch, seed_len,
                            sh->hp->xDrop, sh->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe,
                            ctx->msub64, ctx->msub8,
                            sh->t_cls, sh->t_len, sh->q_cls, q_len, st_beg,
                            batch_hits, nb, &cur_h, local_cand);
                        for (uint32_t m = 0; m < nc; m++) {
                            CliHspCand hc = local_cand[m];
                            uint32_t hp1, hp2, hln;
                            score hsim;
                            if (cli_eval_hsp_candidate(sh->t_v, q_v, hc.pos1, hc.pos2,
                                                       (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                                       hc.stop_l_pos, hc.stop_r_pos,
                                                       sh->hp, &hp1, &hp2, &hln, &hsim)) {
                                mt_hspvec_push(my_hsps, batch_ord[hc.hit_idx], hp1, hp2, hln, hsim);
                            }
                        }
                    }
                    nb = 0;
                }
            }
        }
        if (nb > 0u) {
            uint32_t cur_h = 0;
            while (cur_h < nb) {
                uint32_t nc = cli_run_xdrop_batch_leaf(
                    ctx->diag_tab, ctx->cur_epoch, seed_len,
                    sh->hp->xDrop, sh->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe,
                    ctx->msub64, ctx->msub8,
                    sh->t_cls, sh->t_len, sh->q_cls, q_len, st_beg,
                    batch_hits, nb, &cur_h, local_cand);
                for (uint32_t m = 0; m < nc; m++) {
                    CliHspCand hc = local_cand[m];
                    uint32_t hp1, hp2, hln;
                    score hsim;
                    if (cli_eval_hsp_candidate(sh->t_v, q_v, hc.pos1, hc.pos2,
                                               (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                               hc.stop_l_pos, hc.stop_r_pos,
                                               sh->hp, &hp1, &hp2, &hln, &hsim)) {
                        mt_hspvec_push(my_hsps, batch_ord[hc.hit_idx], hp1, hp2, hln, hsim);
                    }
                }
            }
        }

        pthread_barrier_wait(&sh->bar);

        // 3. Phase 3: Deterministic commit of surviving HSPs in exact single-thread ord order
        if (tid == 0) {
            uint32_t tot_hsps = 0;
            for (uint32_t w = 0; w < nth; w++) tot_hsps += sh->whsps[w].len;
            if (tot_hsps > 0u) {
                if (tot_hsps > sh->merge_cap) {
                    uint32_t nc = sh->merge_cap ? sh->merge_cap * 2u : 1024u;
                    while (nc < tot_hsps) nc *= 2u;
                    sh->merge_buf = (MtHspOut *)realloc(sh->merge_buf, (size_t)nc * sizeof(MtHspOut));
                    if (!sh->merge_buf) { perror("realloc merge_buf"); exit(1); }
                    sh->merge_cap = nc;
                }
                uint32_t off = 0;
                for (uint32_t w = 0; w < nth; w++) {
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
        }

        pthread_barrier_wait(&sh->bar);
        st_beg = st_end;
    }

    if (sh->use_tiled) {
        free(l_ry_off); free(l_ry_cur);
        free(l_tmp_pack); free(l_pk32);
        free(l_ag_head32); free(l_ag_next32);
        free(l_hits_a); free(l_hits_b);
    }
    free(batch_hits);
    free(batch_ord);
    free(local_cand);
    return NULL;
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

    if (nth > 32) nth = 32; // Cap 2D outbox fan-out to 32x32 for optimal cache locality
    if ((uint32_t)nth > (q_len - ctx->seed_len + 1u) / 16384u)
        nth = (int)((q_len - ctx->seed_len + 1u) / 16384u);

    MtCsrShared *sh = (MtCsrShared *)calloc(1, sizeof(MtCsrShared));
    if (!sh) { perror("calloc MtCsrShared"); exit(1); }
    sh->ctx       = ctx;
    sh->t_v       = t_v;
    sh->t_cls     = t_cls;
    sh->t_len     = t_len;
    sh->q_v       = q_v;
    sh->q_cls     = q_cls;
    sh->q_len     = q_len;
    sh->hp        = hp;
    sh->nth       = nth;
    sh->use_tiled = use_tiled;
    sh->self_mode = self_mode;
    sh->opp_sum   = opp_sum;
    sh->q_sp      = q_sp;
    pthread_barrier_init(&sh->bar, NULL, (unsigned)nth);

    MtCsrWorkerArg wargs[CLI_MAX_THREADS];
    pthread_t ths[CLI_MAX_THREADS];
    for (int t = 1; t < nth; t++) {
        wargs[t].tid = t;
        wargs[t].sh  = sh;
        pthread_create(&ths[t], NULL, cli_csr_mt_worker, &wargs[t]);
    }
    wargs[0].tid = 0;
    wargs[0].sh  = sh;
    cli_csr_mt_worker(&wargs[0]);
    for (int t = 1; t < nth; t++) {
        pthread_join(ths[t], NULL);
    }

    pthread_barrier_destroy(&sh->bar);
    for (int c = 0; c < nth; c++) {
        for (int w = 0; w < nth; w++) free(sh->outbox[c][w].data);
        free(sh->whsps[c].data);
    }
    free(sh->merge_buf);
    free(sh);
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
    if (t_cls != NULL) {
        CliPackedHit ph = { 0u, pos1 };
        uint32_t cur = 0;
        if (cli_run_xdrop_batch_leaf(ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                                     hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe,
                                     ctx->msub64, ctx->msub8,
                                     t_cls, t_len, q_cls, q_len, pos2, &ph, 1u, &cur, ctx->cand_buf) != 0u) {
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

    // If query is partitioned ([multiple]) and target was not, NUL separator in query needs NUL class
    if (query->partition.p != NULL && ctx->mcls_q[0] >= 8u && ctx->xdrop16_safe) {
        build_dynamic_xdrop_lut(ctx, p->maskedScoring, p->xDrop, 1);
        cli_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, t_len + 128u);
        ctx->t_cls_ok = cli_encode_mcls(ctx->t_cls, target->v, t_len, ctx->mcls_t);
    }

    hitprocinfo *hp = (hitprocinfo *)hitProcInfo;
    int q_cls_ok = 0;
    if (ctx->t_cls_ok) {
        cli_ensure_u8(&ctx->q_cls, &ctx->q_cls_cap, q_len + 128u);
        q_cls_ok = cli_encode_mcls(ctx->q_cls, query->v, q_len, ctx->mcls_q);
    }
    const u8 *t_cls = (ctx->t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL;

    // 1. Succinct CSR zero-sort streaming mode (all <=24-bit seeds on >= 128 kbp targets)
    if (ctx->use_csr) {
        int want_nth = g_cli_threads;
        if (want_nth > 32) want_nth = 32;
        if ((uint32_t)want_nth > (q_len - ctx->seed_len + 1u) / 16384u)
            want_nth = (int)((q_len - ctx->seed_len + 1u) / 16384u);
        if (want_nth > 1 && q_len >= 65536u && t_cls != NULL) {
            cli_search_mt(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                          want_nth, 0, self_mode, opp_sum, &query->partition);
        } else if (self_mode == 0) {
            cli_search_csr_st(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp);
        } else {
            cli_search_csr_st_self(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                                   self_mode, opp_sum, &query->partition);
        }
        return;
    }

    // 2. Bounded-memory L1/L2 query-tiled RY-bucket join (for >24-bit heavy seeds like 14of22 or medium targets)
    if (ctx->n_t_seeds >= 4096u && q_len >= 2048u) {
        int want_nth = g_cli_threads;
        if (want_nth > 32) want_nth = 32;
        if ((uint32_t)want_nth > (q_len - ctx->seed_len + 1u) / 16384u)
            want_nth = (int)((q_len - ctx->seed_len + 1u) / 16384u);
        if (want_nth > 1 && q_len >= 65536u && t_cls != NULL) {
            cli_search_mt(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                          want_nth, 1, self_mode, opp_sum, &query->partition);
            return;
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

            if (t_cls != NULL) {
                uint32_t cur_h = 0;
                while (cur_h < n_hits) {
                    uint32_t nc = cli_run_xdrop_batch_leaf(
                        ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                        hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe,
                        ctx->msub64, ctx->msub8,
                        t_cls, t_len, ctx->q_cls, q_len, pos2_base,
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
        return;
    }

    // 3. Direct search for small windows (< 4096 target seeds or < 2048 bp query)
    cli_search_direct(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp,
                      self_mode, opp_sum, &query->partition);
}

void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo) {
    double _ts0 = cli_prof_enabled() ? cli_now_sec() : 0.0;
    fast_lastz_cli_search_strand_impl(target, query, p, hitProcInfo);
    if (g_cli_prof_on) g_prof_seed_s += cli_now_sec() - _ts0;
}

void fast_lastz_cli_cleanup(void) {
    cli_prof_report_dtor();
    FastCliEngine *ctx = &g_cli;
    if (tls_ge_tb) { free_traceback(tls_ge_tb); tls_ge_tb = NULL; tls_ge_tb_bytes = 0; }
    free(ctx->t_cls);       ctx->t_cls = NULL;       ctx->t_cls_cap = 0;
    free(ctx->q_cls);       ctx->q_cls = NULL;       ctx->q_cls_cap = 0;
    free(ctx->csr_bm);      ctx->csr_bm = NULL;      ctx->csr_bm_cap = 0;
    free(ctx->csr_rank);    ctx->csr_rank = NULL;    ctx->csr_rank_cap = 0;
    free(ctx->csr_off);     ctx->csr_off = NULL;     ctx->csr_off_cap = 0;
    free(ctx->tmp_pack);    ctx->tmp_pack = NULL;    ctx->seed_cap = 0;
    free(ctx->ry_off);      ctx->ry_off = NULL;
    free(ctx->ry_cur);      ctx->ry_cur = NULL;
    free(ctx->ag_arr);      ctx->ag_arr = NULL;      ctx->ag_cap = 0;
    free(ctx->pos_arr);     ctx->pos_arr = NULL;     ctx->pos_cap = 0;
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
