#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>

#include "fast_engine.h"
#include "fasta_io.h"

typedef struct {
    char    *name;
    char    *seq;
    uint32_t len;
} SimpleSeq;

static SimpleSeq *read_all_fasta(const char *path, uint32_t *out_n) {
    RawFileBuf raw = fast_read_raw_file(path);
    const uint8_t *p   = raw.data;
    const uint8_t *end = raw.data + raw.len;

    uint32_t cap = 16, n = 0;
    SimpleSeq *arr = (SimpleSeq *)calloc(cap, sizeof(SimpleSeq));

    const uint8_t *gt0 = (const uint8_t *)memchr(p, '>', (size_t)(end - p));
    if (!gt0) { raw_file_free(&raw); *out_n = 0; return arr; }
    p = gt0;

    while (p < end) {
        p++; // skip '>'
        const uint8_t *ns = p;
        while (p < end && *p > ' ') p++;
        size_t nlen = (size_t)(p - ns);
        if (p < end && *p != '\n') {
            const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(end - p));
            p = nl ? (nl + 1) : end;
        } else if (p < end) {
            p++;
        }

        if (n >= cap) { cap *= 2; arr = (SimpleSeq *)realloc(arr, cap * sizeof(SimpleSeq)); }
        arr[n].name = (char *)malloc(nlen + 1);
        memcpy(arr[n].name, ns, nlen);
        arr[n].name[nlen] = '\0';

        // Find next '>' to bound allocation tightly
        const uint8_t *next_gt = (const uint8_t *)memchr(p, '>', (size_t)(end - p));
        const uint8_t *seg_end = next_gt ? next_gt : end;
        size_t max_slen = (size_t)(seg_end - p);
        char *sbuf = (char *)malloc(max_slen + 1);
        size_t slen = 0;
        while (p < seg_end) {
            const uint8_t *q = p;
            while (q < seg_end && *q > ' ') q++;
            size_t run = (size_t)(q - p);
            if (run > 0) { memcpy(sbuf + slen, p, run); slen += run; p = q; }
            while (p < seg_end && *p <= ' ') p++;
        }
        sbuf[slen] = '\0';
        arr[n].seq = sbuf;
        arr[n].len = (uint32_t)slen;
        n++;
        p = seg_end;
    }

    raw_file_free(&raw);
    *out_n = n;
    return arr;
}

int main(int argc, char **argv) {
    const char *t_path = NULL, *q_path = NULL, *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--output=", 9) == 0) out_path = argv[i] + 9;
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (argv[i][0] == '-' && argv[i][1] != '\0') { /* accept --format=PAF:wfmash --ambiguous=iupac */ }
        else if (!t_path) t_path = argv[i];
        else if (!q_path) q_path = argv[i];
    }
    if (!t_path || !q_path) {
        fprintf(stderr, "Usage: fast_lastz [--format=PAF:wfmash] [--ambiguous=iupac] [--output=FILE] target.fa[.gz] query.fa[.gz]\n");
        return 1;
    }

    uint32_t nt = 0, nq = 0;
    SimpleSeq *ts = read_all_fasta(t_path, &nt);
    SimpleSeq *qs = read_all_fasta(q_path, &nq);

    fast_lastz_global_init();
    FastLastzCtx *ctx = fast_lastz_ctx_create();
    FastOutBuf out;
    fast_outbuf_init(&out, 1u << 20);

    for (uint32_t i = 0; i < nt; i++) {
        for (uint32_t j = 0; j < nq; j++) {
            fast_lastz_align_pair(
                ctx,
                ts[i].name, ts[i].len, 0, ts[i].seq, ts[i].len,
                qs[j].name, qs[j].len, 0, qs[j].seq, qs[j].len,
                &out, 0
            );
        }
    }

    FILE *of = stdout;
    if (out_path && strcmp(out_path, "-") != 0) {
        of = fopen(out_path, "wb");
        if (!of) { perror("fopen output"); return 1; }
    }
    if (out.len > 0) fwrite(out.data, 1, out.len, of);
    if (of != stdout) fclose(of);

    fast_outbuf_free(&out);
    fast_lastz_ctx_destroy(ctx);
    for (uint32_t i = 0; i < nt; i++) { free(ts[i].name); free(ts[i].seq); }
    for (uint32_t j = 0; j < nq; j++) { free(qs[j].name); free(qs[j].seq); }
    free(ts); free(qs);
    return 0;
}
