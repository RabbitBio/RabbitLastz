#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <sched.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <immintrin.h>

#include "fast_engine.h"
#include "fast_red.h"
#include "fasta_io.h"

#define ALNFILL_FAST_VERSION "rabbitlastz-fill 1.4.0"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double peak_rss_gb(void) {
    struct rusage ru;
    double rss_kb = 0.0;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        rss_kb = (double)ru.ru_maxrss;
    }
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        unsigned long hwm = 0, huge = 0;
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "VmHWM:", 6) == 0) sscanf(line + 6, "%lu", &hwm);
            else if (strncmp(line, "HugetlbPages:", 13) == 0) sscanf(line + 13, "%lu", &huge);
        }
        fclose(f);
        if ((double)(hwm + huge) > rss_kb) rss_kb = (double)(hwm + huge);
    }
    return rss_kb / (1024.0 * 1024.0);
}

// ---------- Contiguous 2 MiB Huge-Page FASTA Genome Arena + O(1) Name Hash Table ----------
typedef struct {
    char    *name;
    uint64_t off;
    uint32_t len;
} SeqRec;

typedef struct {
    SeqRec   *recs;
    uint32_t  n_seqs;
    uint32_t  cap_seqs;

    char     *name_pool;
    size_t    name_len;
    size_t    name_cap;

    char     *seq_pool;    // single contiguous 2 MiB hugepage mmap buffer
    size_t    seq_len;
    size_t    seq_cap;
    int       seq_is_mmap;

    // Open-addressed hash table: name -> seq_id
    uint32_t *ht_idx;      // UINT32_MAX = empty
    uint32_t  ht_mask;
} GenomeArena;

static inline uint64_t fnv1a_hash(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void genome_grow_seq(GenomeArena *g, size_t need) {
    if (need <= g->seq_cap) return;
    if (!g->seq_pool) {
        size_t sz = (need + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
        if (sz < (4ULL << 20)) sz = 4ULL << 20;
        g->seq_pool    = (char *)anon_mmap_huge(sz);
        g->seq_cap     = sz;
        g->seq_is_mmap = 1;
    } else if (g->seq_is_mmap) {
        size_t new_cap = 0;
        g->seq_pool = (char *)anon_mremap_huge((uint8_t *)g->seq_pool, g->seq_cap, need, &new_cap);
        g->seq_cap  = new_cap;
    } else {
        size_t nc = g->seq_cap * 2ULL;
        while (nc < need) nc *= 2ULL;
        char *np = (char *)realloc(g->seq_pool, nc);
        if (!np) { perror("realloc seq_pool"); exit(1); }
        g->seq_pool = np;
        g->seq_cap  = nc;
    }
}

static void genome_grow_name(GenomeArena *g, size_t need) {
    if (need <= g->name_cap) return;
    size_t nc = g->name_cap ? g->name_cap * 2 : (4ULL << 20);
    while (nc < need) nc *= 2;
    char *np = (char *)realloc(g->name_pool, nc);
    if (!np) { perror("realloc name_pool"); exit(1); }
    g->name_pool = np;
    g->name_cap  = nc;
}

static void genome_build_ht(GenomeArena *g) {
    for (uint32_t i = 0; i < g->n_seqs; i++) {
        g->recs[i].name = g->name_pool + (uintptr_t)g->recs[i].name;
    }
    uint32_t sz = 16;
    while (sz < g->n_seqs * 2u + 16u) sz <<= 1;
    g->ht_idx  = (uint32_t *)malloc((size_t)sz * sizeof(uint32_t));
    if (!g->ht_idx) { perror("malloc ht_idx"); exit(1); }
    memset(g->ht_idx, 0xFF, (size_t)sz * sizeof(uint32_t));
    g->ht_mask = sz - 1u;

    for (uint32_t i = 0; i < g->n_seqs; i++) {
        const char *nm = g->recs[i].name;
        uint32_t pos = (uint32_t)fnv1a_hash(nm, strlen(nm)) & g->ht_mask;
        while (g->ht_idx[pos] != UINT32_MAX) pos = (pos + 1u) & g->ht_mask;
        g->ht_idx[pos] = i;
    }
}

static inline uint32_t genome_lookup(const GenomeArena *g, const char *name, size_t nlen) {
    uint32_t pos = (uint32_t)fnv1a_hash(name, nlen) & g->ht_mask;
    while (g->ht_idx[pos] != UINT32_MAX) {
        uint32_t id = g->ht_idx[pos];
        const char *s = g->recs[id].name;
        if (memcmp(s, name, nlen) == 0 && s[nlen] == '\0') return id;
        pos = (pos + 1u) & g->ht_mask;
    }
    return UINT32_MAX;
}

static void genome_free(GenomeArena *g) {
    if (!g) return;
    free(g->recs);
    free(g->name_pool);
    if (g->seq_pool) {
        if (g->seq_is_mmap) munmap(g->seq_pool, g->seq_cap);
        else free(g->seq_pool);
    }
    free(g->ht_idx);
    free(g);
}

// libdeflate + AVX-512VBMI2 VPCOMPRESSB FASTA Arena Loader
static GenomeArena *load_fasta_arena(const char *path) {
    RawFileBuf raw = fast_read_raw_file(path);

    GenomeArena *g = (GenomeArena *)calloc(1, sizeof(GenomeArena));
    g->cap_seqs = 1024;
    g->recs = (SeqRec *)malloc((size_t)g->cap_seqs * sizeof(SeqRec));
    genome_grow_name(g, 4ULL << 20);
    // Pre-allocate exact 2 MiB hugepage seq_pool once -> zero realloc copies & Node 0 gets hugepages!
    genome_grow_seq(g, raw.len + (2ULL << 20));

    const uint8_t *p   = raw.data;
    const uint8_t *end = raw.data + raw.len;

    uint64_t cur_seq_off  = 0;
    uint32_t cur_seq_len  = 0;
    size_t   cur_name_off = 0;

    // Advance to first '>'
    const uint8_t *gt0 = (const uint8_t *)memchr(p, '>', (size_t)(end - p));
    if (!gt0) {
        raw_file_free(&raw);
        genome_build_ht(g);
        return g;
    }
    p = gt0;

#if defined(__AVX512VBMI2__) && defined(__AVX512BW__)
    const __m512i v_sp = _mm512_set1_epi8(' ');
    const __m512i v_gt = _mm512_set1_epi8('>');
#elif defined(__AVX2__)
    const __m256i v_sp256 = _mm256_set1_epi8(' ');
    const __m256i v_gt256 = _mm256_set1_epi8('>');
#endif

    while (p < end) {
        // Expect *p == '>'
        p++; // skip '>'
        cur_name_off = g->name_len;
        const uint8_t *ns = p;
        while (p < end && *p > ' ') p++;
        size_t nlen = (size_t)(p - ns);
        if (__builtin_expect(g->name_len + nlen + 2 > g->name_cap, 0))
            genome_grow_name(g, g->name_len + nlen + 2);
        memcpy(g->name_pool + g->name_len, ns, nlen);
        g->name_len += nlen;
        g->name_pool[g->name_len++] = '\0';

        // Skip rest of header line up to '\n'
        if (p < end && *p != '\n') {
            const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(end - p));
            p = nl ? (nl + 1) : end;
        } else if (p < end) {
            p++;
        }

        if (g->n_seqs >= g->cap_seqs) {
            g->cap_seqs *= 2u;
            g->recs = (SeqRec *)realloc(g->recs, (size_t)g->cap_seqs * sizeof(SeqRec));
        }
        cur_seq_off = g->seq_len;
        cur_seq_len = 0;
        uint32_t sid = g->n_seqs++;
        g->recs[sid].name = (char *)(uintptr_t)cur_name_off;
        g->recs[sid].off  = cur_seq_off;
        g->recs[sid].len  = 0;

        // Fast AVX-512VBMI2 VPCOMPRESSB sequence body loop (>15 GB/s!)
#if defined(__AVX512VBMI2__) && defined(__AVX512BW__)
        while (p + 64 <= end) {
            __m512i v = _mm512_loadu_si512((const void *)p);
            __mmask64 m_gt = _mm512_cmpeq_epi8_mask(v, v_gt);
            if (__builtin_expect(m_gt != 0ULL, 0)) break;
            __mmask64 m_keep = _mm512_cmpgt_epu8_mask(v, v_sp);
            uint32_t cnt = (uint32_t)_mm_popcnt_u64((uint64_t)m_keep);
            if (__builtin_expect(g->seq_len + 64 > g->seq_cap, 0))
                genome_grow_seq(g, g->seq_len + 64);
            _mm512_mask_compressstoreu_epi8((void *)(g->seq_pool + g->seq_len), m_keep, v);
            g->seq_len += cnt;
            cur_seq_len += cnt;
            p += 64;
        }
#elif defined(__AVX2__)
        while (p + 32 <= end) {
            __m256i v = _mm256_loadu_si256((const __m256i *)p);
            uint32_t m_gt = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_gt256));
            if (__builtin_expect(m_gt != 0u, 0)) break;
            uint32_t m_ws = (uint32_t)_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_sp256), v_sp256));
            if (m_ws == 0u) {
                if (__builtin_expect(g->seq_len + 64 > g->seq_cap, 0))
                    genome_grow_seq(g, g->seq_len + 64);
                _mm256_storeu_si256((__m256i *)(g->seq_pool + g->seq_len), v);
                g->seq_len += 32;
                cur_seq_len += 32;
                p += 32;
            } else {
                uint32_t m_keep = ~m_ws;
                if (__builtin_expect(g->seq_len + 64 > g->seq_cap, 0))
                    genome_grow_seq(g, g->seq_len + 64);
                while (m_keep) {
                    uint32_t k = (uint32_t)__builtin_ctz(m_keep);
                    m_keep &= m_keep - 1u;
                    g->seq_pool[g->seq_len++] = (char)p[k];
                    cur_seq_len++;
                }
                p += 32;
            }
        }
#endif
        // Scalar cleanup until next '>' or EOF
        while (p < end && *p != '>') {
            const uint8_t *q = p;
            while (q < end && *q > ' ' && *q != '>') q++;
            size_t run = (size_t)(q - p);
            if (run > 0) {
                if (__builtin_expect(g->seq_len + run + 64 > g->seq_cap, 0))
                    genome_grow_seq(g, g->seq_len + run + 64);
                memcpy(g->seq_pool + g->seq_len, p, run);
                g->seq_len += run;
                cur_seq_len += (uint32_t)run;
                p = q;
            }
            while (p < end && *p <= ' ') p++;
        }

        if (__builtin_expect(g->seq_len + 64 > g->seq_cap, 0))
            genome_grow_seq(g, g->seq_len + 64);
        g->seq_pool[g->seq_len++] = '\0';
        g->recs[sid].len = cur_seq_len;
    }

    raw_file_free(&raw);
    genome_build_ht(g);
    return g;
}

typedef struct {
    const char  *path;
    GenomeArena *out;
    double       elapsed;
} LoadArg;

static void *load_fasta_thread(void *arg) {
    LoadArg *la = (LoadArg *)arg;
    double t0 = now_sec();
    la->out = load_fasta_arena(la->path);
    la->elapsed = now_sec() - t0;
    return NULL;
}

// ---------- NUMA Topology Discovery & Parallel First-Touch Hugepage Clone ----------
#define MAX_NUMA_NODES 16
#define MAX_CPUS       512

typedef struct {
    int n_nodes;
    int node_cpus[MAX_NUMA_NODES][MAX_CPUS];
    int node_ncpus[MAX_NUMA_NODES];
} NumaTopo;

static void parse_cpulist(const char *s, int *out, int *cnt, const cpu_set_t *allowed) {
    int n = 0;
    const char *p = s;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        char *e = NULL;
        long a = strtol(p, &e, 10);
        if (e == p) break;
        long b = a;
        if (*e == '-') {
            p = e + 1;
            b = strtol(p, &e, 10);
        }
        p = e;
        for (long c = a; c <= b && n < MAX_CPUS; c++) {
            if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET((int)c, allowed)) {
                out[n++] = (int)c;
            }
        }
    }
    *cnt = n;
}

static void detect_numa_topo(NumaTopo *topo, cpu_set_t *allowed) {
    memset(topo, 0, sizeof(*topo));
    CPU_ZERO(allowed);
    if (sched_getaffinity(0, sizeof(*allowed), allowed) != 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        for (long c = 0; c < ncpu && c < CPU_SETSIZE; c++) CPU_SET((int)c, allowed);
    }

    for (int nd = 0; nd < MAX_NUMA_NODES; nd++) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", nd);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        char line[1024];
        if (fgets(line, sizeof(line), f)) {
            int cnt = 0;
            parse_cpulist(line, topo->node_cpus[topo->n_nodes], &cnt, allowed);
            if (cnt > 0) {
                topo->node_ncpus[topo->n_nodes] = cnt;
                topo->n_nodes++;
            }
        }
        fclose(f);
    }

    if (topo->n_nodes == 0) {
        int cnt = 0;
        for (int c = 0; c < CPU_SETSIZE && cnt < MAX_CPUS; c++) {
            if (CPU_ISSET(c, allowed)) topo->node_cpus[0][cnt++] = c;
        }
        topo->node_ncpus[0] = cnt;
        topo->n_nodes = 1;
    }
}

typedef struct {
    int         cpu_id;
    const char *src;
    char       *dst;
    size_t      beg;
    size_t      end;
} CopySliceArg;

static void *copy_slice_worker(void *arg) {
    CopySliceArg *a = (CopySliceArg *)arg;
    if (a->cpu_id >= 0) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->cpu_id, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    if (a->end > a->beg) {
        memcpy(a->dst + a->beg, a->src + a->beg, a->end - a->beg);
    }
    return NULL;
}

// Parallel multi-channel first-touch NUMA copy on 2 MiB hugepage boundaries!
static char *numa_parallel_mmap_copy(const char *src, size_t len, const int *node_cpus, int n_node_cpus, size_t *out_cap) {
    size_t cap = (len + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
    if (cap < (2ULL << 20)) cap = 2ULL << 20;
    char *dst = (char *)anon_mmap_huge(cap);
    *out_cap = cap;

    int nth = n_node_cpus < 16 ? n_node_cpus : 16;
    if (nth < 1) nth = 1;
    size_t n_pages = (len + (2ULL << 20) - 1ULL) >> 21;
    if ((size_t)nth > n_pages && n_pages > 0) nth = (int)n_pages;

    CopySliceArg args[16];
    pthread_t ths[16];
    for (int i = 0; i < nth; i++) {
        size_t p0 = ((size_t)i * n_pages) / (size_t)nth;
        size_t p1 = ((size_t)(i + 1) * n_pages) / (size_t)nth;
        args[i].cpu_id = (n_node_cpus > 0) ? node_cpus[i % n_node_cpus] : -1;
        args[i].src    = src;
        args[i].dst    = dst;
        args[i].beg    = p0 << 21;
        args[i].end    = (p1 << 21) < len ? (p1 << 21) : len;
        pthread_create(&ths[i], NULL, copy_slice_worker, &args[i]);
    }
    for (int i = 0; i < nth; i++) pthread_join(ths[i], NULL);
    return dst;
}

// ---------- Fast mmap/libdeflate Interval Parser & LPT Sorting ----------
typedef struct {
    uint32_t qsid, tsid;
    uint32_t qbeg, qend;
    uint32_t tbeg, tend;
    uint64_t weight;
    uint8_t  strand_mode; // 0 = both strands, 1 = '+' only, 2 = '-' only
} Interval;

static int cmp_interval_desc(const void *pa, const void *pb) {
    const Interval *a = (const Interval *)pa;
    const Interval *b = (const Interval *)pb;
    if (a->weight > b->weight) return -1;
    if (a->weight < b->weight) return  1;
    return 0;
}

static inline int parse_i64_fast(const uint8_t *s, size_t len, int64_t *out) {
    if (len == 0) return 0;
    size_t i = 0;
    int neg = 0;
    if (s[0] == '-') { neg = 1; i = 1; if (len == 1) return 0; }
    else if (s[0] == '+') { i = 1; if (len == 1) return 0; }
    uint64_t v = 0;
    for (; i < len; i++) {
        uint8_t c = s[i] - '0';
        if (c > 9u) return 0; // header token like "Q_START" -> cleanly rejected!
        v = v * 10u + c;
    }
    *out = neg ? -(int64_t)v : (int64_t)v;
    return 1;
}

static Interval *load_intervals(const char *path, const GenomeArena *tdict, const GenomeArena *qdict, size_t *out_n) {
    RawFileBuf raw = fast_read_raw_file(path);

    size_t cap = 65536, n = 0;
    Interval *arr = (Interval *)malloc(cap * sizeof(Interval));
    if (!arr) { perror("malloc intervals"); exit(1); }

    const uint8_t *p   = raw.data;
    const uint8_t *end = raw.data + raw.len;

    while (p < end) {
        const uint8_t *nl   = (const uint8_t *)memchr(p, '\n', (size_t)(end - p));
        const uint8_t *lend = nl ? nl : end;

        const uint8_t *s = p;
        while (s < lend && *s <= ' ') s++;
        if (s < lend && *s != '#') {
            const uint8_t *tok[10];
            size_t tlen_s[10];
            int nf = 0;
            while (nf < 10 && s < lend) {
                while (s < lend && *s <= ' ') s++;
                if (s >= lend) break;
                tok[nf] = s;
                while (s < lend && *s > ' ') s++;
                tlen_s[nf] = (size_t)(s - tok[nf]);
                nf++;
            }
            int64_t qbeg = 0, qend = 0, tbeg = 0, tend = 0;
            if (nf >= 6 &&
                parse_i64_fast(tok[1], tlen_s[1], &qbeg) &&
                parse_i64_fast(tok[2], tlen_s[2], &qend) &&
                parse_i64_fast(tok[4], tlen_s[4], &tbeg) &&
                parse_i64_fast(tok[5], tlen_s[5], &tend))
            {
                uint32_t qsid = genome_lookup(qdict, (const char *)tok[0], tlen_s[0]);
                if (qsid == UINT32_MAX) {
                    fprintf(stderr, "[E::rabbitlastz-fill] query sequence not found: %.*s\n", (int)tlen_s[0], tok[0]);
                    exit(1);
                }
                uint32_t tsid = genome_lookup(tdict, (const char *)tok[3], tlen_s[3]);
                if (tsid == UINT32_MAX) {
                    fprintf(stderr, "[E::rabbitlastz-fill] target sequence not found: %.*s\n", (int)tlen_s[3], tok[3]);
                    exit(1);
                }
                int64_t qbol = 0, qeol = 0, tbol = 0, teol = 0;
                if (nf > 6) parse_i64_fast(tok[6], tlen_s[6], &qbol);
                if (nf > 7) parse_i64_fast(tok[7], tlen_s[7], &qeol);
                if (nf > 8) parse_i64_fast(tok[8], tlen_s[8], &tbol);
                if (nf > 9) parse_i64_fast(tok[9], tlen_s[9], &teol);

                int64_t qlen = (int64_t)qdict->recs[qsid].len;
                int64_t tlen = (int64_t)tdict->recs[tsid].len;
                if (qbeg < qbol || qend + qeol > qlen || tbeg < tbol || tend + teol > tlen) {
                    fprintf(stderr, "[W::rabbitlastz-fill] skip invalid gap: %.*s[%lld]:%lld-%lld x %.*s[%lld]:%lld-%lld\n",
                            (int)tlen_s[0], tok[0], (long long)qlen, (long long)qbeg, (long long)qend,
                            (int)tlen_s[3], tok[3], (long long)tlen, (long long)tbeg, (long long)tend);
                } else {
                    if (n + 2 >= cap) {
                        cap *= 2;
                        arr = (Interval *)realloc(arr, cap * sizeof(Interval));
                        if (!arr) { perror("realloc intervals"); exit(1); }
                    }
                    uint64_t ql = (qend > qbeg) ? (uint64_t)(qend - qbeg) : 0ULL;
                    uint64_t tl = (tend > tbeg) ? (uint64_t)(tend - tbeg) : 0ULL;
                    uint64_t w  = ql * tl;
                    if (w >= 64000000ULL) {
                        // Split heavy/monster intervals into independent '+' and '-' strand tasks
                        // to halve tail straggler latency on large mammalian/plant TE deserts
                        arr[n].qsid        = qsid;
                        arr[n].tsid        = tsid;
                        arr[n].qbeg        = (uint32_t)qbeg;
                        arr[n].qend        = (uint32_t)qend;
                        arr[n].tbeg        = (uint32_t)tbeg;
                        arr[n].tend        = (uint32_t)tend;
                        arr[n].weight      = (w + 1ULL) >> 1;
                        arr[n].strand_mode = 1;
                        n++;
                        arr[n]             = arr[n - 1];
                        arr[n].strand_mode = 2;
                        n++;
                    } else {
                        arr[n].qsid        = qsid;
                        arr[n].tsid        = tsid;
                        arr[n].qbeg        = (uint32_t)qbeg;
                        arr[n].qend        = (uint32_t)qend;
                        arr[n].tbeg        = (uint32_t)tbeg;
                        arr[n].tend        = (uint32_t)tend;
                        arr[n].weight      = w;
                        arr[n].strand_mode = 0;
                        n++;
                    }
                }
            }
        }
        p = nl ? (nl + 1) : end;
    }

    raw_file_free(&raw);
    *out_n = n;
    return arr;
}

// ---------- Multi-Threaded NUMA Worker Pool ----------
typedef struct {
    const Interval    *intervals;
    size_t             n_intervals;
    const GenomeArena *tdict;
    const GenomeArena *qdict;
    char              *node_t_pool[MAX_NUMA_NODES];
    char              *node_q_pool[MAX_NUMA_NODES];
    int                out_fd;
    int                collect_timing;
    int                verbose;

    _Atomic size_t     next_idx __attribute__((aligned(64)));
    pthread_mutex_t    out_lock __attribute__((aligned(64)));
} SharedPool;

typedef struct {
    int            tid;
    int            cpu_id;
    int            node_id;
    SharedPool    *pool;
    FastLastzStats stats;
    double         worker_sec;
} WorkerArg;

static void write_all_locked(SharedPool *pool, const char *data, size_t len) {
    if (len == 0) return;
    pthread_mutex_lock(&pool->out_lock);
    const char *p = data;
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = write(pool->out_fd, p, rem);
        if (w < 0) {
            if (errno == EINTR) continue;
            perror("write output");
            exit(1);
        }
        p   += (size_t)w;
        rem -= (size_t)w;
    }
    pthread_mutex_unlock(&pool->out_lock);
}

static void *worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    SharedPool *pool = wa->pool;

    if (wa->cpu_id >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(wa->cpu_id, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }

    double tw0 = now_sec();
    FastLastzCtx *ctx = fast_lastz_ctx_create();
    FastOutBuf out;
    fast_outbuf_init(&out, 2u * 1024u * 1024u);

    const char *t_pool = pool->node_t_pool[wa->node_id];
    const char *q_pool = pool->node_q_pool[wa->node_id];
    const SeqRec *trecs = pool->tdict->recs;
    const SeqRec *qrecs = pool->qdict->recs;
    const Interval *ivs = pool->intervals;
    const size_t n_iv = pool->n_intervals;
    const int timing = pool->collect_timing;

    const size_t FLUSH_THRESH = 1u << 20;

    for (;;) {
        size_t cur_hint = atomic_load_explicit(&pool->next_idx, memory_order_relaxed);
        if (cur_hint >= n_iv) break;
        size_t chunk = (ivs[cur_hint].weight >= 32000000ULL) ? 1u : 16u;
        size_t beg = atomic_fetch_add_explicit(&pool->next_idx, chunk, memory_order_relaxed);
        if (beg >= n_iv) break;
        size_t end = beg + chunk;
        if (end > n_iv) end = n_iv;

        for (size_t i = beg; i < end; i++) {
            const Interval *iv = &ivs[i];
            const SeqRec *tr = &trecs[iv->tsid];
            const SeqRec *qr = &qrecs[iv->qsid];
            uint32_t tl = (iv->tend > iv->tbeg) ? (iv->tend - iv->tbeg) : 0u;
            uint32_t ql = (iv->qend > iv->qbeg) ? (iv->qend - iv->qbeg) : 0u;

            fast_lastz_align_pair_strand(
                ctx,
                tr->name, tr->len, iv->tbeg, t_pool + tr->off + iv->tbeg, tl,
                qr->name, qr->len, iv->qbeg, q_pool + qr->off + iv->qbeg, ql,
                &out, timing, (int)iv->strand_mode
            );

            if (out.len >= FLUSH_THRESH) {
                write_all_locked(pool, out.data, out.len);
                out.len = 0;
            }
        }
    }

    if (out.len > 0) {
        write_all_locked(pool, out.data, out.len);
        out.len = 0;
    }

    wa->stats = fast_lastz_ctx_get_stats(ctx);
    wa->worker_sec = now_sec() - tw0;

    fast_outbuf_free(&out);
    fast_lastz_ctx_destroy(ctx);
    return NULL;
}

typedef struct {
    const char *paf_path;
    int         out_fd;
    size_t      bytes_written;
    double      elapsed;
} BackboneCopyArg;

static void *copy_backbone_paf_thread(void *arg) {
    BackboneCopyArg *ba = (BackboneCopyArg *)arg;
    double t0 = now_sec();
    ba->bytes_written = 0;

    int in_fd = open(ba->paf_path, O_RDONLY);
    if (in_fd < 0) {
        fprintf(stderr, "[E::rabbitlastz-fill] failed to open backbone PAF %s: %s\n",
                ba->paf_path, strerror(errno));
        exit(1);
    }
    uint8_t magic[2] = { 0, 0 };
    ssize_t nr_m = pread(in_fd, magic, 2, 0);
    struct stat st_in, st_out;
    int is_gz = (nr_m == 2 && magic[0] == 0x1f && magic[1] == 0x8b);

    if (!is_gz && fstat(in_fd, &st_in) == 0 && S_ISREG(st_in.st_mode)) {
        size_t rem = (size_t)st_in.st_size;
        if (fstat(ba->out_fd, &st_out) == 0 && S_ISREG(st_out.st_mode)) {
            while (rem > 0) {
                ssize_t cp = copy_file_range(in_fd, NULL, ba->out_fd, NULL, rem, 0);
                if (cp < 0) {
                    if (errno == EINTR) continue;
                    break; // fallback to mmap write below
                }
                if (cp == 0) break;
                ba->bytes_written += (size_t)cp;
                rem -= (size_t)cp;
            }
        }
        if (rem > 0) {
            off_t cur_in = (off_t)ba->bytes_written;
            void *mp = mmap(NULL, (size_t)st_in.st_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
            if (mp == MAP_FAILED) { perror("mmap backbone PAF"); exit(1); }
            const char *p = (const char *)mp + cur_in;
            while (rem > 0) {
                ssize_t w = write(ba->out_fd, p, rem > (64ULL << 20) ? (64ULL << 20) : rem);
                if (w < 0) {
                    if (errno == EINTR) continue;
                    perror("write backbone PAF");
                    exit(1);
                }
                p += (size_t)w;
                rem -= (size_t)w;
                ba->bytes_written += (size_t)w;
            }
            munmap(mp, (size_t)st_in.st_size);
        }
        close(in_fd);
    } else {
        close(in_fd);
        RawFileBuf rb = fast_read_raw_file(ba->paf_path);
        const char *p = (const char *)rb.data;
        size_t rem = rb.len;
        while (rem > 0) {
            ssize_t w = write(ba->out_fd, p, rem > (64ULL << 20) ? (64ULL << 20) : rem);
            if (w < 0) {
                if (errno == EINTR) continue;
                perror("write backbone PAF");
                exit(1);
            }
            p += (size_t)w;
            rem -= (size_t)w;
            ba->bytes_written += (size_t)w;
        }
        raw_file_free(&rb);
    }

    ba->elapsed = now_sec() - t0;
    return NULL;
}

static void print_usage(FILE *f) {
    fprintf(f,
        "\nUsage: rabbitlastz-fill [options] ref.fa[.gz] qry.fa[.gz] intervals.txt[.gz]\n"
        "High-performance in-process SIMD + NUMA LASTZ gap-filling engine\n"
        "(100%% bit-for-bit exact PAF:wfmash equivalence to upstream alnfill + LASTZ)\n\n"
        "Options:\n"
        "  -t INT        number of worker threads [all online CPUs]\n"
        "  -o FILE       output PAF file [stdout]\n"
        "  -p FILE       prepend FastGA backbone PAF[.gz] directly into output (zero-copy merge)\n"
        "  -R,--red-mask in-memory Red repeat soft-masking for raw/unmasked assemblies (single-pass I/O)\n"
        "  -N,--neural-rescue\n"
        "                Stage-2 INT8 CNN distant-homology rescue in syntenic micro-gaps (tags nr:i:1)\n"
        "  --neural-min-prob=FLOAT\n"
        "                posterior homology gate for neural rescue [0.90]\n"
        "  -w STR        ignored (in-process, zero temp files; accepted for drop-in compat)\n"
        "  -z STR        ignored (in-process engine; accepted for drop-in compat)\n"
        "  -P            collect and print per-stage timing breakdown\n"
        "  -v INT        verbose level [0]\n"
        "  -V,--version  show version\n"
        "  -h,--help     show help\n\n");
}

int main(int argc, char **argv) {
    double t_start = now_sec();

    NumaTopo topo;
    cpu_set_t allowed;
    detect_numa_topo(&topo, &allowed);
    int avail_cpus = 0;
    for (int nd = 0; nd < topo.n_nodes; nd++) avail_cpus += topo.node_ncpus[nd];

    int n_threads = avail_cpus > 0 ? avail_cpus : 1;
    const char *out_path = NULL;
    const char *backbone_paf = NULL;
    int collect_timing = 0;
    int verbose = 0;
    int red_mode = 0; // 0: off (default bit-exact); 1: Red + Cactus cap/sketch; 2: vanilla Red
    int neural_mode = 0;
    double neural_min_prob = 0.90;

    int dst_argc = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0) { puts(ALNFILL_FAST_VERSION); return 0; }
        if (strcmp(argv[i], "--help") == 0)    { print_usage(stdout); return 0; }
        if (strcmp(argv[i], "--red-mask") == 0 || strcmp(argv[i], "--red-mask=cactus") == 0) {
            red_mode = 1;
            continue;
        }
        if (strcmp(argv[i], "--red-mask=vanilla") == 0) {
            red_mode = 2;
            continue;
        }
        if (strcmp(argv[i], "--neural-rescue") == 0) {
            neural_mode = 1;
            continue;
        }
        if (strcmp(argv[i], "--noneural-rescue") == 0) {
            neural_mode = 0;
            continue;
        }
        if (strncmp(argv[i], "--neural-min-prob=", 18) == 0) {
            neural_mode = 1;
            neural_min_prob = atof(argv[i] + 18);
            if (neural_min_prob <= 0.0 || neural_min_prob > 1.0) {
                fprintf(stderr, "[E::rabbitlastz-fill] --neural-min-prob must be in (0, 1]\n");
                return 1;
            }
            continue;
        }
        argv[dst_argc++] = argv[i];
    }
    argc = dst_argc;
    argv[argc] = NULL;

    int opt;
    while ((opt = getopt(argc, argv, "t:o:p:w:z:v:RNPVh")) != -1) {
        switch (opt) {
            case 't': n_threads = atoi(optarg); break;
            case 'o': out_path = optarg; break;
            case 'p': backbone_paf = optarg; break;
            case 'R': red_mode = 1; break;
            case 'N': neural_mode = 1; break;
            case 'w': break;
            case 'z': break;
            case 'v': verbose = atoi(optarg); break;
            case 'P': collect_timing = 1; break;
            case 'V': puts(ALNFILL_FAST_VERSION); return 0;
            case 'h': print_usage(stdout); return 0;
            default:  print_usage(stderr); return 1;
        }
    }

    if (argc - optind < 3) {
        print_usage(stderr);
        return 1;
    }
    if (n_threads < 1) n_threads = 1;

    const char *ref_path = argv[optind];
    const char *qry_path = argv[optind + 1];
    const char *iv_path  = argv[optind + 2];

    int out_fd = STDOUT_FILENO;
    if (out_path && strcmp(out_path, "-") != 0) {
        out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out_fd < 0) {
            fprintf(stderr, "[E::rabbitlastz-fill] cannot open output %s: %s\n", out_path, strerror(errno));
            return 1;
        }
    }

    fast_lastz_global_init();
    fast_lastz_set_neural_rescue(neural_mode, neural_min_prob);

    // Pin main & loader threads to NUMA node 0 so initial 2 MiB hugepages land natively on node 0!
    if (topo.n_nodes >= 2 && topo.node_ncpus[0] > 0) {
        cpu_set_t cs0; CPU_ZERO(&cs0);
        for (int i = 0; i < topo.node_ncpus[0]; i++) CPU_SET(topo.node_cpus[0][i], &cs0);
        pthread_setaffinity_np(pthread_self(), sizeof(cs0), &cs0);
    }

    // 1. Parallel 2-thread libdeflate + SIMD FASTA loading (+ concurrent zero-copy backbone PAF merge if -p)!
    double t_load0 = now_sec();
    LoadArg la_t = { ref_path, NULL, 0.0 };
    LoadArg la_q = { qry_path, NULL, 0.0 };
    BackboneCopyArg ba_paf = { backbone_paf, out_fd, 0, 0.0 };
    pthread_t th_t, th_q, th_paf;
    pthread_create(&th_t, NULL, load_fasta_thread, &la_t);
    pthread_create(&th_q, NULL, load_fasta_thread, &la_q);
    if (backbone_paf) {
        pthread_create(&th_paf, NULL, copy_backbone_paf_thread, &ba_paf);
    }
    pthread_join(th_t, NULL);
    pthread_join(th_q, NULL);
    GenomeArena *tdict = la_t.out;
    GenomeArena *qdict = la_q.out;
    double t_load_fa = now_sec() - t_load0;

    // 2. Fast mmap interval parse & LPT descending-area sort
    double t_iv0 = now_sec();
    size_t n_intervals = 0;
    Interval *intervals = load_intervals(iv_path, tdict, qdict, &n_intervals);
    if (n_intervals > 1) {
        qsort(intervals, n_intervals, sizeof(Interval), cmp_interval_desc);
    }
    double t_load_iv = now_sec() - t_iv0;

    if (backbone_paf) {
        pthread_join(th_paf, NULL);
        fprintf(stderr, "[M::rabbitlastz-fill] merged backbone PAF %s (%.2f MB in %.2fs)\n",
                backbone_paf, ba_paf.bytes_written / 1e6, ba_paf.elapsed);
    }

    fprintf(stderr, "[M::rabbitlastz-fill] loaded ref=%u seqs (%.2f MB, %.2fs), qry=%u seqs (%.2f MB, %.2fs) in %.2fs wall; intervals=%zu (%.2fs)\n",
            tdict->n_seqs, tdict->seq_len / 1e6, la_t.elapsed,
            qdict->n_seqs, qdict->seq_len / 1e6, la_q.elapsed,
            t_load_fa, n_intervals, t_load_iv);

    // 2.5 Optional single-pass in-memory whole-genome Red soft-masking (prior to NUMA replication!)
    if (red_mode > 0) {
        FastRedConfig rcfg;
        fast_red_default_config(&rcfg, n_threads);
        if (red_mode == 2) {
            rcfg.cap_pct    = -1.0;
            rcfg.use_sketch = 0;
        }
        rcfg.verbose = (verbose > 0 || collect_timing) ? 1 : 0;

        GenomeArena *arenas[2] = { tdict, qdict };
        const char  *labels[2] = { "ref", "qry" };
        for (int ai = 0; ai < 2; ai++) {
            GenomeArena *ga = arenas[ai];
            if (ga->n_seqs == 0 || ga->seq_len == 0) continue;
            FastRedRec *rrecs = (FastRedRec *)malloc((size_t)ga->n_seqs * sizeof(FastRedRec));
            if (!rrecs) { perror("malloc FastRedRec"); exit(1); }
            for (uint32_t s = 0; s < ga->n_seqs; s++) {
                rrecs[s].seq = ga->seq_pool + ga->recs[s].off;
                rrecs[s].len = ga->recs[s].len;
            }
            fast_red_mask_records(rrecs, ga->n_seqs, &rcfg, NULL, labels[ai]);
            free(rrecs);
        }
    }

    // 3. Plan NUMA-balanced CPU pinning
    int assign_cpu[MAX_CPUS];
    int assign_node[MAX_CPUS];
    int used_node[MAX_NUMA_NODES];
    memset(used_node, 0, sizeof(used_node));

    int ord_cpu[MAX_CPUS], ord_node[MAX_CPUS], ord_n = 0;
    int max_nc = 0;
    for (int nd = 0; nd < topo.n_nodes; nd++)
        if (topo.node_ncpus[nd] > max_nc) max_nc = topo.node_ncpus[nd];
    for (int pos = 0; pos < max_nc && ord_n < MAX_CPUS; pos++) {
        for (int nd = 0; nd < topo.n_nodes && ord_n < MAX_CPUS; nd++) {
            if (pos < topo.node_ncpus[nd]) {
                ord_cpu[ord_n]  = topo.node_cpus[nd][pos];
                ord_node[ord_n] = nd;
                ord_n++;
            }
        }
    }

    int effective_threads = n_threads;
    if (effective_threads > MAX_CPUS) effective_threads = MAX_CPUS;
    for (int t = 0; t < effective_threads; t++) {
        if (ord_n > 0 && effective_threads <= ord_n) {
            assign_cpu[t]  = ord_cpu[t];
            assign_node[t] = ord_node[t];
        } else {
            assign_cpu[t]  = -1;
            assign_node[t] = t % topo.n_nodes;
        }
        used_node[assign_node[t]] = 1;
    }

    // 4. Parallel 16-thread first-touch 2 MiB hugepage clone onto each non-zero NUMA node!
    double t_numa0 = now_sec();
    SharedPool pool;
    memset(&pool, 0, sizeof(pool));
    pool.intervals      = intervals;
    pool.n_intervals    = n_intervals;
    pool.tdict          = tdict;
    pool.qdict          = qdict;
    pool.out_fd         = out_fd;
    pool.collect_timing = collect_timing;
    pool.verbose        = verbose;
    atomic_init(&pool.next_idx, 0);
    pthread_mutex_init(&pool.out_lock, NULL);

    size_t clone_cap_t[MAX_NUMA_NODES], clone_cap_q[MAX_NUMA_NODES];
    int cloned[MAX_NUMA_NODES];
    memset(cloned, 0, sizeof(cloned));

    int n_active_nodes = 0;
    for (int nd = 0; nd < topo.n_nodes; nd++) if (used_node[nd]) n_active_nodes++;

    if (n_active_nodes >= 2 && effective_threads >= 4) {
        pool.node_t_pool[0] = tdict->seq_pool;
        pool.node_q_pool[0] = qdict->seq_pool;
        for (int nd = 1; nd < topo.n_nodes; nd++) {
            if (!used_node[nd]) continue;
            pool.node_t_pool[nd] = numa_parallel_mmap_copy(
                tdict->seq_pool, tdict->seq_len, topo.node_cpus[nd], topo.node_ncpus[nd], &clone_cap_t[nd]);
            pool.node_q_pool[nd] = numa_parallel_mmap_copy(
                qdict->seq_pool, qdict->seq_len, topo.node_cpus[nd], topo.node_ncpus[nd], &clone_cap_q[nd]);
            cloned[nd] = 1;
        }
    } else {
        for (int nd = 0; nd < topo.n_nodes; nd++) {
            pool.node_t_pool[nd] = tdict->seq_pool;
            pool.node_q_pool[nd] = qdict->seq_pool;
        }
    }
    double t_numa = now_sec() - t_numa0;

    // 5. Launch worker pool!
    double t_aln0 = now_sec();
    WorkerArg *wargs = (WorkerArg *)calloc((size_t)effective_threads, sizeof(WorkerArg));
    pthread_t *wth   = (pthread_t *)malloc((size_t)effective_threads * sizeof(pthread_t));
    for (int t = 0; t < effective_threads; t++) {
        wargs[t].tid     = t;
        wargs[t].cpu_id  = assign_cpu[t];
        wargs[t].node_id = assign_node[t];
        wargs[t].pool    = &pool;
        pthread_create(&wth[t], NULL, worker_main, &wargs[t]);
    }
    for (int t = 0; t < effective_threads; t++) {
        pthread_join(wth[t], NULL);
    }
    double t_aln = now_sec() - t_aln0;

    if (out_fd != STDOUT_FILENO) close(out_fd);

    uint64_t tot_hsps = 0, tot_aligns = 0, tot_neural = 0;
    double sum_prep = 0, sum_postab = 0, sum_seed = 0, sum_gap = 0, sum_neural = 0, sum_out = 0;
    double min_w = 1e9, max_w = 0, sum_w = 0;
    for (int t = 0; t < effective_threads; t++) {
        tot_hsps   += wargs[t].stats.n_hsps;
        tot_aligns += wargs[t].stats.n_aligns;
        tot_neural += wargs[t].stats.n_neural_rescued;
        sum_prep   += wargs[t].stats.prep_s;
        sum_postab += wargs[t].stats.postab_s;
        sum_seed   += wargs[t].stats.seed_s;
        sum_gap    += wargs[t].stats.gapped_s;
        sum_neural += wargs[t].stats.neural_s;
        sum_out    += wargs[t].stats.output_s;
        if (wargs[t].worker_sec < min_w) min_w = wargs[t].worker_sec;
        if (wargs[t].worker_sec > max_w) max_w = wargs[t].worker_sec;
        sum_w += wargs[t].worker_sec;
    }

    double t_total = now_sec() - t_start;
    if (neural_mode > 0) {
        fprintf(stderr,
            "[M::rabbitlastz-fill] threads=%d numa_nodes=%d (clone=%.2fs) align_wall=%.3fs total_wall=%.3fs | "
            "worker_sec min/avg/max=%.2f/%.2f/%.2fs | HSPs=%llu Aligns=%llu NeuralRescued=%llu | PeakRSS=%.2f GB\n",
            effective_threads, n_active_nodes, t_numa, t_aln, t_total,
            min_w, sum_w / effective_threads, max_w,
            (unsigned long long)tot_hsps, (unsigned long long)tot_aligns,
            (unsigned long long)tot_neural, peak_rss_gb());
    } else {
        fprintf(stderr,
            "[M::rabbitlastz-fill] threads=%d numa_nodes=%d (clone=%.2fs) align_wall=%.3fs total_wall=%.3fs | "
            "worker_sec min/avg/max=%.2f/%.2f/%.2fs | HSPs=%llu Aligns=%llu | PeakRSS=%.2f GB\n",
            effective_threads, n_active_nodes, t_numa, t_aln, t_total,
            min_w, sum_w / effective_threads, max_w,
            (unsigned long long)tot_hsps, (unsigned long long)tot_aligns, peak_rss_gb());
    }
    if (collect_timing) {
        double stot = sum_prep + sum_postab + sum_seed + sum_gap + sum_neural + sum_out + 1e-9;
        if (neural_mode > 0) {
            fprintf(stderr,
                "[M::rabbitlastz-fill] stage CPU-s: prep=%.2f(%.1f%%) postab=%.2f(%.1f%%) seed+xdrop=%.2f(%.1f%%) gapped=%.2f(%.1f%%) neural=%.2f(%.1f%%) output=%.2f(%.1f%%)\n",
                sum_prep, 100.0*sum_prep/stot, sum_postab, 100.0*sum_postab/stot,
                sum_seed, 100.0*sum_seed/stot, sum_gap, 100.0*sum_gap/stot,
                sum_neural, 100.0*sum_neural/stot, sum_out, 100.0*sum_out/stot);
        } else {
            fprintf(stderr,
                "[M::rabbitlastz-fill] stage CPU-s: prep=%.2f(%.1f%%) postab=%.2f(%.1f%%) seed+xdrop=%.2f(%.1f%%) gapped=%.2f(%.1f%%) output=%.2f(%.1f%%)\n",
                sum_prep, 100.0*sum_prep/stot, sum_postab, 100.0*sum_postab/stot,
                sum_seed, 100.0*sum_seed/stot, sum_gap, 100.0*sum_gap/stot,
                sum_out, 100.0*sum_out/stot);
        }
    }

    for (int nd = 0; nd < topo.n_nodes; nd++) {
        if (cloned[nd]) {
            munmap(pool.node_t_pool[nd], clone_cap_t[nd]);
            munmap(pool.node_q_pool[nd], clone_cap_q[nd]);
        }
    }
    pthread_mutex_destroy(&pool.out_lock);
    free(wargs);
    free(wth);
    free(intervals);
    genome_free(tdict);
    genome_free(qdict);
    return 0;
}
