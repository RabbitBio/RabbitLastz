#ifndef FAST_LASTZ_FASTA_IO_H
#define FAST_LASTZ_FASTA_IO_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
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
