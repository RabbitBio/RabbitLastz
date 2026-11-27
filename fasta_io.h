#ifndef FAST_LASTZ_FASTA_IO_H
#define FAST_LASTZ_FASTA_IO_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "libdeflate.h"

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;      // mmap size when is_mmap != 0
    int      is_mmap;  // 1 = munmap(data, cap), 0 = free(data)
} RawFileBuf;

static inline void raw_file_free(RawFileBuf *b) {
    if (!b || !b->data) return;
    if (b->is_mmap) munmap(b->data, b->cap);
    else free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static inline uint8_t *anon_mmap_huge(size_t cap) {
    size_t sz = (cap + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
    if (sz < (2ULL << 20)) sz = 2ULL << 20;
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap anon_mmap_huge"); exit(1); }
#ifdef MADV_HUGEPAGE
    madvise(p, sz, MADV_HUGEPAGE);
#endif
    return (uint8_t *)p;
}

static inline uint8_t *anon_mremap_huge(uint8_t *old_p, size_t old_cap, size_t new_cap, size_t *out_cap) {
    size_t sz = (new_cap + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
    if (sz <= old_cap) sz = old_cap * 2ULL;
    void *np = mremap(old_p, old_cap, sz, MREMAP_MAYMOVE);
    if (np == MAP_FAILED) { perror("mremap anon_mremap_huge"); exit(1); }
#ifdef MADV_HUGEPAGE
    madvise(np, sz, MADV_HUGEPAGE);
#endif
    *out_cap = sz;
    return (uint8_t *)np;
}

// ---------- Parallel Multi-Threaded BGZF (bgzip) Fast Path ----------
typedef struct {
    size_t   in_off;
    uint32_t in_len;
    uint32_t out_len;
    size_t   out_off;
} BgzfBlockMeta;

typedef struct {
    const uint8_t       *in_buf;
    uint8_t             *out_buf;
    const BgzfBlockMeta *blocks;
    size_t               b_beg;
    size_t               b_end;
    int                  failed;
} BgzfWorkerArg;

static void *bgzf_decompress_worker(void *arg) {
    BgzfWorkerArg *w = (BgzfWorkerArg *)arg;
    struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
    if (!d) { w->failed = 1; return NULL; }
    for (size_t i = w->b_beg; i < w->b_end; i++) {
        const BgzfBlockMeta *bm = &w->blocks[i];
        if (bm->out_len == 0) {
            // Validate empty EOF BGZF block
            size_t actual_out = 0;
            enum libdeflate_result r = libdeflate_gzip_decompress(
                d, w->in_buf + bm->in_off, bm->in_len, w->out_buf + bm->out_off, 0, &actual_out);
            if (r != LIBDEFLATE_SUCCESS || actual_out != 0) { w->failed = 1; break; }
            continue;
        }
        size_t actual_out = 0;
        enum libdeflate_result r = libdeflate_gzip_decompress(
            d, w->in_buf + bm->in_off, bm->in_len,
            w->out_buf + bm->out_off, bm->out_len, &actual_out);
        if (r != LIBDEFLATE_SUCCESS || actual_out != bm->out_len) {
            w->failed = 1;
            break;
        }
    }
    libdeflate_free_decompressor(d);
    return NULL;
}

// Check if [b .. b + avail) starts with a valid RFC-1952 BGZF block header; returns compressed block size or 0
static inline uint32_t probe_bgzf_block_len(const uint8_t *b, size_t avail, uint32_t *out_isize) {
    if (avail < 18) return 0;
    if (b[0] != 0x1f || b[1] != 0x8b || b[2] != 8 || (b[3] & 4) == 0) return 0;
    uint16_t xlen = 0;
    memcpy(&xlen, b + 10, 2);
    if (avail < (size_t)12 + xlen + 8) return 0;
    size_t pos = 12, end = (size_t)12 + xlen;
    while (pos + 4 <= end) {
        uint8_t si1 = b[pos], si2 = b[pos + 1];
        uint16_t slen = 0;
        memcpy(&slen, b + pos + 2, 2);
        if (pos + 4 + slen > end) return 0;
        if (si1 == 'B' && si2 == 'C' && slen == 2) {
            uint16_t bsize = 0;
            memcpy(&bsize, b + pos + 4, 2);
            uint32_t c_len = (uint32_t)bsize + 1u;
            if (c_len < 18u || (size_t)c_len > avail) return 0;
            uint32_t isz = 0;
            memcpy(&isz, b + c_len - 4, 4);
            if (isz > 65536u) return 0;
            *out_isize = isz;
            return c_len;
        }
        pos += 4 + (size_t)slen;
    }
    return 0;
}

static int try_parallel_bgzf_decompress(const uint8_t *in_buf, size_t in_len, RawFileBuf *out_res) {
    if (in_len < (2ULL << 20)) return 0; // Only worth threading >= 2 MiB compressed
    uint32_t first_isz = 0;
    if (probe_bgzf_block_len(in_buf, in_len, &first_isz) == 0) return 0;

    size_t cap = (in_len / 16384ULL) + 64ULL;
    BgzfBlockMeta *blocks = (BgzfBlockMeta *)malloc(cap * sizeof(BgzfBlockMeta));
    if (!blocks) return 0;

    size_t n_blocks = 0;
    size_t in_off = 0, out_off = 0;
    while (in_off < in_len) {
        if (in_buf[in_off] == 0) {
            size_t z = in_off;
            while (z < in_len && in_buf[z] == 0) z++;
            if (z == in_len) break;
        }
        uint32_t isz = 0;
        uint32_t clen = probe_bgzf_block_len(in_buf + in_off, in_len - in_off, &isz);
        if (clen == 0) {
            free(blocks);
            return 0;
        }
        if (n_blocks >= cap) {
            cap *= 2;
            BgzfBlockMeta *nb = (BgzfBlockMeta *)realloc(blocks, cap * sizeof(BgzfBlockMeta));
            if (!nb) { free(blocks); return 0; }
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

    if (n_blocks < 8) {
        free(blocks);
        return 0;
    }

    size_t out_cap = ((out_off + 64ULL) + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
    if (out_cap < (2ULL << 20)) out_cap = 2ULL << 20;
    uint8_t *out = anon_mmap_huge(out_cap);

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
    free(blocks);

    if (any_fail) {
        munmap(out, out_cap);
        return 0;
    }

    out_res->data    = out;
    out_res->len     = out_off;
    out_res->cap     = out_cap;
    out_res->is_mmap = 1;
    return 1;
}

// Universal high-speed file/stream reader + multi-member gzip/bgzip/zlib decompressor (libdeflate)
static RawFileBuf fast_read_raw_file(const char *path) {
    RawFileBuf res = { NULL, 0, 0, 0 };
    int fd = -1;
    int close_fd = 0;

    if (!path || strcmp(path, "-") == 0 || strcmp(path, "/dev/stdin") == 0) {
        fd = STDIN_FILENO;
    } else {
        fd = open(path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[E::fasta_io] failed to open %s: %s\n", path, strerror(errno));
            exit(1);
        }
        close_fd = 1;
    }

    struct stat st;
    uint8_t *in_buf = NULL;
    size_t   in_len = 0;
    size_t   in_cap = 0;
    int      in_is_mmap = 0;

    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
        in_len = (size_t)st.st_size;
        if (in_len == 0) {
            if (close_fd) close(fd);
            res.data = (uint8_t *)calloc(1, 1);
            return res;
        }
        void *mp = mmap(NULL, in_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (close_fd) close(fd);
        if (mp == MAP_FAILED) { perror("mmap input"); exit(1); }
#ifdef MADV_SEQUENTIAL
        madvise(mp, in_len, MADV_SEQUENTIAL);
#endif
        in_buf = (uint8_t *)mp;
        in_cap = in_len;
        in_is_mmap = 1;
    } else {
        // Stream / pipe / FIFO: slurp into growable anonymous mmap
        in_cap = 8ULL << 20;
        in_buf = anon_mmap_huge(in_cap);
        in_is_mmap = 1;
        for (;;) {
            if (in_len + (1ULL << 20) > in_cap) {
                in_buf = anon_mremap_huge(in_buf, in_cap, in_cap * 2ULL, &in_cap);
            }
            ssize_t nr = read(fd, in_buf + in_len, in_cap - in_len);
            if (nr < 0) {
                if (errno == EINTR) continue;
                perror("read stream");
                exit(1);
            }
            if (nr == 0) break;
            in_len += (size_t)nr;
        }
        if (close_fd) close(fd);
        if (in_len == 0) {
            res.data = in_buf; res.len = 0; res.cap = in_cap; res.is_mmap = 1;
            return res;
        }
    }

    // Check for gzip magic (0x1f 0x8b)
    if (in_len >= 18 && in_buf[0] == 0x1f && in_buf[1] == 0x8b) {
        if (try_parallel_bgzf_decompress(in_buf, in_len, &res)) {
            if (in_is_mmap) munmap(in_buf, in_cap);
            else free(in_buf);
            return res;
        }

        uint32_t isize32 = 0;
        memcpy(&isize32, in_buf + in_len - 4, 4);
        size_t init_cap = (size_t)isize32 + (8ULL << 20);
        if (init_cap < in_len * 3ULL) init_cap = in_len * 4ULL + (8ULL << 20);
        size_t out_cap = (init_cap + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
        uint8_t *out = anon_mmap_huge(out_cap);

        struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
        if (!d) { fprintf(stderr, "[E::fasta_io] libdeflate_alloc_decompressor failed\n"); exit(1); }

        size_t in_off = 0, out_off = 0;
        while (in_off < in_len) {
            if (in_buf[in_off] == 0) {
                size_t z = in_off;
                while (z < in_len && in_buf[z] == 0) z++;
                if (z == in_len) break;
            }
            for (;;) {
                if (out_cap - out_off < (1ULL << 20)) {
                    out = anon_mremap_huge(out, out_cap, out_cap * 2ULL, &out_cap);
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
                    out = anon_mremap_huge(out, out_cap, out_cap * 2ULL, &out_cap);
                } else {
                    fprintf(stderr, "[E::fasta_io] corrupt gzip file %s (err=%d at %zu/%zu)\n",
                            path ? path : "<stdin>", (int)r, in_off, in_len);
                    exit(1);
                }
            }
        }

        libdeflate_free_decompressor(d);
        if (in_is_mmap) munmap(in_buf, in_cap);
        else free(in_buf);

        res.data    = out;
        res.len     = out_off;
        res.cap     = out_cap;
        res.is_mmap = 1;
        return res;
    }

    // Uncompressed file/stream: zero-copy return!
    res.data    = in_buf;
    res.len     = in_len;
    res.cap     = in_cap;
    res.is_mmap = in_is_mmap;
    return res;
}

#endif // FAST_LASTZ_FASTA_IO_H
