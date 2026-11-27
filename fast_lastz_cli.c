#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <zlib.h>
#include "fast_engine.h"

typedef struct {
    char    *name;
    char    *seq;
    uint32_t len;
} SimpleSeq;

static SimpleSeq *read_all_fasta(const char *path, uint32_t *out_n) {
    gzFile gz = gzopen(path, "rb");
    if (!gz) { fprintf(stderr, "Cannot open %s: %s\n", path, strerror(errno)); exit(1); }
    gzbuffer(gz, 1 << 20);
    uint32_t cap = 16, n = 0;
    SimpleSeq *arr = (SimpleSeq *)calloc(cap, sizeof(SimpleSeq));
    size_t scap = 0, slen = 0;
    char line[65536];
    while (gzgets(gz, line, sizeof(line)) != NULL) {
        if (line[0] == '>') {
            if (n > 0) { arr[n - 1].seq[slen] = '\0'; arr[n - 1].len = (uint32_t)slen; }
            if (n >= cap) { cap *= 2; arr = (SimpleSeq *)realloc(arr, cap * sizeof(SimpleSeq)); }
            char *p = line + 1;
            while (*p && !isspace((unsigned char)*p)) p++;
            *p = '\0';
            arr[n].name = strdup(line + 1);
            scap = 65536; slen = 0;
            arr[n].seq = (char *)malloc(scap);
            n++;
        } else if (n > 0) {
            for (char *p = line; *p; p++) {
                if ((unsigned char)*p > ' ') {
                    if (slen + 2 >= scap) { scap *= 2; arr[n - 1].seq = (char *)realloc(arr[n - 1].seq, scap); }
                    arr[n - 1].seq[slen++] = *p;
                }
            }
        }
    }
    if (n > 0) { arr[n - 1].seq[slen] = '\0'; arr[n - 1].len = (uint32_t)slen; }
    gzclose(gz);
    *out_n = n;
    return arr;
}

int main(int argc, char **argv) {
    const char *t_path = NULL, *q_path = NULL, *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--output=", 9) == 0) out_path = argv[i] + 9;
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (argv[i][0] == '-') { /* accept --format=PAF:wfmash --ambiguous=iupac */ }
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
