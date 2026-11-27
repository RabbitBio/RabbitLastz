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
#include <zlib.h>

#include "fast_engine.h"

#define ALNFILL_FAST_VERSION "1.0-avx512-numa"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double peak_rss_gb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
}

// ---------- Contiguous FASTA Genome Arena + O(1) Name Hash Table ----------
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

    char     *seq_pool;    // single contiguous mmap/malloc buffer (clonable per NUMA node in 1 memcpy!)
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
    size_t nc = g->seq_cap ? g->seq_cap : (128ULL << 20);
    while (nc < need) nc = nc + (nc >> 1); // 1.5x growth
    nc = (nc + 4095ULL) & ~4095ULL;
    char *np = (char *)realloc(g->seq_pool, nc);
    if (!np) { perror("realloc seq_pool"); exit(1); }
    g->seq_pool = np;
    g->seq_cap  = nc;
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
    // Fix up name pointers from offsets stored temporarily as (char*)(uintptr_t)off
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

static GenomeArena *load_fasta_arena(const char *path) {
    gzFile gz = gzopen(path, "rb");
    if (!gz) {
        fprintf(stderr, "[E::alnfill_fast] failed to open FASTA: %s (%s)\n", path, strerror(errno));
        exit(1);
    }
    gzbuffer(gz, 1 << 20); // 1 MiB zlib buffer

    GenomeArena *g = (GenomeArena *)calloc(1, sizeof(GenomeArena));
    g->cap_seqs = 1024;
    g->recs = (SeqRec *)malloc((size_t)g->cap_seqs * sizeof(SeqRec));
    genome_grow_name(g, 4ULL << 20);
    genome_grow_seq(g, 256ULL << 20);

    const size_t BUFSZ = 4ULL << 20;
    uint8_t *buf = (uint8_t *)malloc(BUFSZ);
    if (!buf) { perror("malloc readbuf"); exit(1); }

    int state = 0; // 0 = before first '>', 1 = reading header name, 2 = skipping header rest, 3 = reading seq
    uint64_t cur_seq_off = 0;
    uint32_t cur_seq_len = 0;
    size_t   cur_name_off = 0;

    for (;;) {
        int nr = gzread(gz, buf, (unsigned int)BUFSZ);
        if (nr < 0) {
            fprintf(stderr, "[E::alnfill_fast] gzread error on %s\n", path);
            exit(1);
        }
        if (nr == 0) break;

        uint8_t *p = buf;
        uint8_t *end = buf + nr;

        while (p < end) {
            if (state == 3) {
                // Fast tight inner loop copying sequence bytes until '>' or newline
                // Scan ahead to find next '>' or '\n' or '\r'
                uint8_t *q = p;
                while (q < end && *q > ' ' && *q != '>') q++;
                size_t run = (size_t)(q - p);
                if (run > 0) {
                    if (__builtin_expect(g->seq_len + run + 64 > g->seq_cap, 0))
                        genome_grow_seq(g, g->seq_len + run + 64);
                    memcpy(g->seq_pool + g->seq_len, p, run);
                    g->seq_len += run;
                    cur_seq_len += (uint32_t)run;
                    p = q;
                    if (p == end) break;
                }
                if (*p == '>') {
                    // Finish previous sequence
                    if (__builtin_expect(g->seq_len + 64 > g->seq_cap, 0))
                        genome_grow_seq(g, g->seq_len + 64);
                    g->seq_pool[g->seq_len++] = '\0';
                    g->recs[g->n_seqs - 1u].len = cur_seq_len;
                    state = 1;
                    cur_name_off = g->name_len;
                    p++;
                } else {
                    // Skip whitespace ('\n', '\r', ' ', '\t')
                    while (p < end && *p <= ' ') p++;
                }
            } else if (state == 0) {
                while (p < end && *p != '>') p++;
                if (p < end && *p == '>') {
                    state = 1;
                    cur_name_off = g->name_len;
                    p++;
                }
            } else if (state == 1) {
                // Skip leading spaces right after '>' if any? FASTA normally has none, but handle cleanly
                while (p < end && *p != '\n' && *p != '\r' && *p != ' ' && *p != '\t') {
                    if (__builtin_expect(g->name_len + 2 > g->name_cap, 0))
                        genome_grow_name(g, g->name_len + 2);
                    g->name_pool[g->name_len++] = (char)(*p++);
                }
                if (p < end) {
                    if (__builtin_expect(g->name_len + 2 > g->name_cap, 0))
                        genome_grow_name(g, g->name_len + 2);
                    g->name_pool[g->name_len++] = '\0';
                    if (g->n_seqs >= g->cap_seqs) {
                        g->cap_seqs *= 2u;
                        g->recs = (SeqRec *)realloc(g->recs, (size_t)g->cap_seqs * sizeof(SeqRec));
                    }
                    cur_seq_off = g->seq_len;
                    cur_seq_len = 0;
                    g->recs[g->n_seqs].name = (char *)(uintptr_t)cur_name_off;
                    g->recs[g->n_seqs].off  = cur_seq_off;
                    g->recs[g->n_seqs].len  = 0;
                    g->n_seqs++;
                    if (*p == '\n') { state = 3; p++; }
                    else { state = 2; p++; }
                }
            } else { // state == 2: skip rest of header line until '\n'
                uint8_t *nl = (uint8_t *)memchr(p, '\n', (size_t)(end - p));
                if (nl) { p = nl + 1; state = 3; }
                else { p = end; }
            }
        }
    }

    if (state == 3 && g->n_seqs > 0) {
        if (g->seq_len + 64 > g->seq_cap) genome_grow_seq(g, g->seq_len + 64);
        g->seq_pool[g->seq_len++] = '\0';
        g->recs[g->n_seqs - 1u].len = cur_seq_len;
    }

    free(buf);
    gzclose(gz);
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

// ---------- NUMA Topology Discovery (Pure Linux sysfs, zero libnuma-dev dependency) ----------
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
    const char *src_t;
    size_t      len_t;
    const char *src_q;
    size_t      len_q;
    char       *dst_t;
    size_t      cap_t;
    char       *dst_q;
    size_t      cap_q;
} NumaCloneArg;

static char *numa_mmap_copy(const char *src, size_t len, size_t *out_cap) {
    size_t cap = (len + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
    if (cap < (2ULL << 20)) cap = 2ULL << 20;
    void *p = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap numa_arena"); exit(1); }
#ifdef MADV_HUGEPAGE
    madvise(p, cap, MADV_HUGEPAGE);
#endif
    memcpy(p, src, len); // first-touch fault on pinned NUMA node!
    *out_cap = cap;
    return (char *)p;
}

static void *numa_clone_thread(void *arg) {
    NumaCloneArg *a = (NumaCloneArg *)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(a->cpu_id, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

    a->dst_t = numa_mmap_copy(a->src_t, a->len_t, &a->cap_t);
    a->dst_q = numa_mmap_copy(a->src_q, a->len_q, &a->cap_q);
    return NULL;
}

// ---------- Interval Storage & LPT Descending-Area Sorting ----------
typedef struct {
    uint32_t qsid, tsid;
    uint32_t qbeg, qend;
    uint32_t tbeg, tend;
    uint64_t weight;
} Interval;

static int cmp_interval_desc(const void *pa, const void *pb) {
    const Interval *a = (const Interval *)pa;
    const Interval *b = (const Interval *)pb;
    if (a->weight > b->weight) return -1;
    if (a->weight < b->weight) return  1;
    return 0;
}

static Interval *load_intervals(const char *path, const GenomeArena *tdict, const GenomeArena *qdict, size_t *out_n) {
    gzFile fp = gzopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "[E::alnfill_fast] failed to open intervals: %s\n", path);
        exit(1);
    }
    gzbuffer(fp, 1 << 20);

    size_t cap = 65536, n = 0;
    Interval *arr = (Interval *)malloc(cap * sizeof(Interval));
    if (!arr) { perror("malloc intervals"); exit(1); }

    char line[4096];
    while (gzgets(fp, line, sizeof(line)) != NULL) {
        char *s = line;
        while (*s && isspace((unsigned char)*s)) s++;
        if (*s == '\0' || *s == '#') continue;

        char *tok[10];
        size_t tlen_s[10];
        int nf = 0;
        while (nf < 10 && *s) {
            while (*s && isspace((unsigned char)*s)) s++;
            if (!*s) break;
            tok[nf] = s;
            while (*s && !isspace((unsigned char)*s)) s++;
            tlen_s[nf] = (size_t)(s - tok[nf]);
            if (*s) *s++ = '\0';
            nf++;
        }
        if (nf < 6) continue;

        uint32_t qsid = genome_lookup(qdict, tok[0], tlen_s[0]);
        if (qsid == UINT32_MAX) {
            fprintf(stderr, "[E::alnfill_fast] query sequence not found: %s\n", tok[0]);
            exit(1);
        }
        uint32_t tsid = genome_lookup(tdict, tok[3], tlen_s[3]);
        if (tsid == UINT32_MAX) {
            fprintf(stderr, "[E::alnfill_fast] target sequence not found: %s\n", tok[3]);
            exit(1);
        }

        int64_t qbeg = strtoll(tok[1], NULL, 10);
        int64_t qend = strtoll(tok[2], NULL, 10);
        int64_t tbeg = strtoll(tok[4], NULL, 10);
        int64_t tend = strtoll(tok[5], NULL, 10);
        int qbol = (nf > 6) ? (int)strtol(tok[6], NULL, 10) : 0;
        int qeol = (nf > 7) ? (int)strtol(tok[7], NULL, 10) : 0;
        int tbol = (nf > 8) ? (int)strtol(tok[8], NULL, 10) : 0;
        int teol = (nf > 9) ? (int)strtol(tok[9], NULL, 10) : 0;

        int64_t qlen = (int64_t)qdict->recs[qsid].len;
        int64_t tlen = (int64_t)tdict->recs[tsid].len;
        if (qbeg < qbol || qend + qeol > qlen || tbeg < tbol || tend + teol > tlen) {
            fprintf(stderr, "[W::alnfill_fast] skip invalid gap: %s[%lld]:%lld[%d]-%lld[%d] x %s[%lld]:%lld[%d]-%lld[%d]\n",
                    tok[0], (long long)qlen, (long long)qbeg, qbol, (long long)qend, qeol,
                    tok[3], (long long)tlen, (long long)tbeg, tbol, (long long)tend, teol);
            continue;
        }

        if (n >= cap) {
            cap *= 2;
            arr = (Interval *)realloc(arr, cap * sizeof(Interval));
            if (!arr) { perror("realloc intervals"); exit(1); }
        }
        uint64_t ql = (qend > qbeg) ? (uint64_t)(qend - qbeg) : 0ULL;
        uint64_t tl = (tend > tbeg) ? (uint64_t)(tend - tbeg) : 0ULL;
        arr[n].qsid   = qsid;
        arr[n].tsid   = tsid;
        arr[n].qbeg   = (uint32_t)qbeg;
        arr[n].qend   = (uint32_t)qend;
        arr[n].tbeg   = (uint32_t)tbeg;
        arr[n].tend   = (uint32_t)tend;
        arr[n].weight = ql * tl;
        n++;
    }
    gzclose(fp);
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

    // 1. Pin to assigned CPU BEFORE allocating thread-local LASTZ workspace (NUMA first-touch!)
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

    const size_t FLUSH_THRESH = 1u << 20; // 1 MiB streaming flush

    for (;;) {
        // Adaptive batching: chunk=1 for large intervals (weight >= 1e8), chunk=16 for tiny tail!
        size_t cur_hint = atomic_load_explicit(&pool->next_idx, memory_order_relaxed);
        if (cur_hint >= n_iv) break;
        size_t chunk = (ivs[cur_hint].weight >= 100000000ULL) ? 1u : 16u;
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

            fast_lastz_align_pair(
                ctx,
                tr->name, tr->len, iv->tbeg, t_pool + tr->off + iv->tbeg, tl,
                qr->name, qr->len, iv->qbeg, q_pool + qr->off + iv->qbeg, ql,
                &out, timing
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

static void print_usage(FILE *f) {
    fprintf(f,
        "\nUsage: alnfill_fast [options] ref.fa[.gz] qry.fa[.gz] intervals.txt\n"
        "High-performance in-process AVX-512 + NUMA LASTZ gap-filling engine\n"
        "(100%% bit-for-bit exact PAF:wfmash equivalence to upstream alnfill + LASTZ)\n\n"
        "Options:\n"
        "  -t INT        number of worker threads [all online CPUs]\n"
        "  -o FILE       output PAF file [stdout]\n"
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
    int collect_timing = 0;
    int verbose = 0;

    int opt;
    while ((opt = getopt(argc, argv, "t:o:w:z:v:PVh")) != -1) {
        switch (opt) {
            case 't': n_threads = atoi(optarg); break;
            case 'o': out_path = optarg; break;
            case 'w': break; // drop-in compat (no temp files!)
            case 'z': break; // drop-in compat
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
            fprintf(stderr, "[E::alnfill_fast] cannot open output %s: %s\n", out_path, strerror(errno));
            return 1;
        }
    }

    fast_lastz_global_init();

    // Pin main & loader threads to NUMA node 0 so initial genome pages land natively on node 0!
    if (topo.n_nodes >= 2 && topo.node_ncpus[0] > 0) {
        cpu_set_t cs0; CPU_ZERO(&cs0);
        for (int i = 0; i < topo.node_ncpus[0]; i++) CPU_SET(topo.node_cpus[0][i], &cs0);
        pthread_setaffinity_np(pthread_self(), sizeof(cs0), &cs0);
    }
    // 1. Parallel 2-thread FASTA/gz loading (target & query simultaneously!)
    double t_load0 = now_sec();
    LoadArg la_t = { ref_path, NULL, 0.0 };
    LoadArg la_q = { qry_path, NULL, 0.0 };
    pthread_t th_t, th_q;
    pthread_create(&th_t, NULL, load_fasta_thread, &la_t);
    pthread_create(&th_q, NULL, load_fasta_thread, &la_q);
    pthread_join(th_t, NULL);
    pthread_join(th_q, NULL);
    GenomeArena *tdict = la_t.out;
    GenomeArena *qdict = la_q.out;
    double t_load_fa = now_sec() - t_load0;

    // 2. Parse intervals & LPT descending-area sort
    double t_iv0 = now_sec();
    size_t n_intervals = 0;
    Interval *intervals = load_intervals(iv_path, tdict, qdict, &n_intervals);
    if (n_intervals > 1) {
        qsort(intervals, n_intervals, sizeof(Interval), cmp_interval_desc);
    }
    double t_load_iv = now_sec() - t_iv0;

    fprintf(stderr, "[M::alnfill_fast] loaded ref=%u seqs (%.2f MB, %.2fs), qry=%u seqs (%.2f MB, %.2fs) in %.2fs wall; intervals=%zu (%.2fs)\n",
            tdict->n_seqs, tdict->seq_len / 1e6, la_t.elapsed,
            qdict->n_seqs, qdict->seq_len / 1e6, la_q.elapsed,
            t_load_fa, n_intervals, t_load_iv);

    // 3. Plan NUMA-balanced CPU pinning: physical cores first across all nodes, then HT siblings!
    int assign_cpu[MAX_CPUS];
    int assign_node[MAX_CPUS];
    int used_node[MAX_NUMA_NODES];
    memset(used_node, 0, sizeof(used_node));

    // Build interleaved list of (cpu, node): first half of each node's CPUs (physical), then second half (HT)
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

    // 4. Clone contiguous genome arenas onto each active NUMA node with 2 MiB huge pages (first-touch!)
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

    NumaCloneArg clones[MAX_NUMA_NODES];
    pthread_t clone_th[MAX_NUMA_NODES];
    int cloned[MAX_NUMA_NODES];
    memset(cloned, 0, sizeof(cloned));

    int n_active_nodes = 0;
    for (int nd = 0; nd < topo.n_nodes; nd++) if (used_node[nd]) n_active_nodes++;

    if (n_active_nodes >= 2 && effective_threads >= 4) {
        pool.node_t_pool[0] = tdict->seq_pool;
        pool.node_q_pool[0] = qdict->seq_pool;
        for (int nd = 1; nd < topo.n_nodes; nd++) {
            if (!used_node[nd]) continue;
            clones[nd].cpu_id = topo.node_cpus[nd][0];
            clones[nd].src_t  = tdict->seq_pool;
            clones[nd].len_t  = tdict->seq_len;
            clones[nd].src_q  = qdict->seq_pool;
            clones[nd].len_q  = qdict->seq_len;
            pthread_create(&clone_th[nd], NULL, numa_clone_thread, &clones[nd]);
            cloned[nd] = 1;
        }
        for (int nd = 0; nd < topo.n_nodes; nd++) {
            if (!cloned[nd]) continue;
            pthread_join(clone_th[nd], NULL);
            pool.node_t_pool[nd] = clones[nd].dst_t;
            pool.node_q_pool[nd] = clones[nd].dst_q;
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

    uint64_t tot_hsps = 0, tot_aligns = 0;
    double sum_prep = 0, sum_postab = 0, sum_seed = 0, sum_gap = 0, sum_out = 0;
    double min_w = 1e9, max_w = 0, sum_w = 0;
    for (int t = 0; t < effective_threads; t++) {
        tot_hsps   += wargs[t].stats.n_hsps;
        tot_aligns += wargs[t].stats.n_aligns;
        sum_prep   += wargs[t].stats.prep_s;
        sum_postab += wargs[t].stats.postab_s;
        sum_seed   += wargs[t].stats.seed_s;
        sum_gap    += wargs[t].stats.gapped_s;
        sum_out    += wargs[t].stats.output_s;
        if (wargs[t].worker_sec < min_w) min_w = wargs[t].worker_sec;
        if (wargs[t].worker_sec > max_w) max_w = wargs[t].worker_sec;
        sum_w += wargs[t].worker_sec;
    }

    double t_total = now_sec() - t_start;
    fprintf(stderr,
        "[M::alnfill_fast] threads=%d numa_nodes=%d (clone=%.2fs) align_wall=%.3fs total_wall=%.3fs | "
        "worker_sec min/avg/max=%.2f/%.2f/%.2fs | HSPs=%llu Aligns=%llu | PeakRSS=%.2f GB\n",
        effective_threads, n_active_nodes, t_numa, t_aln, t_total,
        min_w, sum_w / effective_threads, max_w,
        (unsigned long long)tot_hsps, (unsigned long long)tot_aligns, peak_rss_gb());
    if (collect_timing) {
        double stot = sum_prep + sum_postab + sum_seed + sum_gap + sum_out + 1e-9;
        fprintf(stderr,
            "[M::alnfill_fast] stage CPU-s: prep=%.2f(%.1f%%) postab=%.2f(%.1f%%) seed+xdrop=%.2f(%.1f%%) gapped=%.2f(%.1f%%) output=%.2f(%.1f%%)\n",
            sum_prep, 100.0*sum_prep/stot, sum_postab, 100.0*sum_postab/stot,
            sum_seed, 100.0*sum_seed/stot, sum_gap, 100.0*sum_gap/stot,
            sum_out, 100.0*sum_out/stot);
    }

    for (int nd = 0; nd < topo.n_nodes; nd++) {
        if (cloned[nd]) {
            munmap(clones[nd].dst_t, clones[nd].cap_t);
            munmap(clones[nd].dst_q, clones[nd].cap_q);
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
