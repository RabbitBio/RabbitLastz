#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "fast_engine.h"

typedef struct {
    uint32_t tn_len, t_full_len, t_beg, t_len;
    uint32_t qn_len, q_full_len, q_beg, q_len;
    char *tn, *ts, *qn, *qs;
} Pair;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s pairs.bin out.paf [timing=1]\n", argv[0]);
        return 2;
    }
    int collect_timing = (argc >= 4) ? atoi(argv[3]) : 1;

    FILE *bf = fopen(argv[1], "rb");
    if (!bf) { perror("fopen pairs.bin"); return 1; }
    uint32_t n = 0;
    if (fread(&n, 4, 1, bf) != 1) { fprintf(stderr, "bad header\n"); return 1; }
    Pair *pairs = (Pair *)calloc(n, sizeof(Pair));
    for (uint32_t i = 0; i < n; i++) {
        uint32_t h[8];
        if (fread(h, 4, 8, bf) != 8) { fprintf(stderr, "short read\n"); return 1; }
        pairs[i].tn_len = h[0]; pairs[i].t_full_len = h[1]; pairs[i].t_beg = h[2]; pairs[i].t_len = h[3];
        pairs[i].qn_len = h[4]; pairs[i].q_full_len = h[5]; pairs[i].q_beg = h[6]; pairs[i].q_len = h[7];
        pairs[i].tn = (char *)malloc(h[0] + 1);
        pairs[i].ts = (char *)malloc(h[3] + 1);
        pairs[i].qn = (char *)malloc(h[4] + 1);
        pairs[i].qs = (char *)malloc(h[7] + 1);
        if (fread(pairs[i].tn, 1, h[0], bf) != h[0] ||
            fread(pairs[i].ts, 1, h[3], bf) != h[3] ||
            fread(pairs[i].qn, 1, h[4], bf) != h[4] ||
            fread(pairs[i].qs, 1, h[7], bf) != h[7]) {
            fprintf(stderr, "short payload\n"); return 1;
        }
        pairs[i].tn[h[0]] = 0; pairs[i].ts[h[3]] = 0;
        pairs[i].qn[h[4]] = 0; pairs[i].qs[h[7]] = 0;
    }
    fclose(bf);

    fast_lastz_global_init();
    FastLastzCtx *ctx = fast_lastz_ctx_create();
    FastOutBuf out;
    fast_outbuf_init(&out, 16u * 1024u * 1024u);

    double t0 = now_s();
    for (uint32_t i = 0; i < n; i++) {
        fast_lastz_align_pair(
            ctx,
            pairs[i].tn, pairs[i].t_full_len, pairs[i].t_beg, pairs[i].ts, pairs[i].t_len,
            pairs[i].qn, pairs[i].q_full_len, pairs[i].q_beg, pairs[i].qs, pairs[i].q_len,
            &out, collect_timing
        );
    }
    double t1 = now_s();

    FILE *of = fopen(argv[2], "wb");
    if (!of) { perror("fopen out.paf"); return 1; }
    if (out.len > 0) fwrite(out.data, 1, out.len, of);
    fclose(of);

    FastLastzStats st = fast_lastz_ctx_get_stats(ctx);
    double tot = t1 - t0;
    printf("M1 single-core (%u intervals): total=%.3fs\n", n, tot);
    printf("  prep      : %6.3fs (%4.1f%%)\n", st.prep_s,   100.0 * st.prep_s   / tot);
    printf("  postab    : %6.3fs (%4.1f%%)\n", st.postab_s, 100.0 * st.postab_s / tot);
    printf("  seed+xdrop: %6.3fs (%4.1f%%)\n", st.seed_s,   100.0 * st.seed_s   / tot);
    printf("  gapped    : %6.3fs (%4.1f%%)\n", st.gapped_s, 100.0 * st.gapped_s / tot);
    printf("  output    : %6.3fs (%4.1f%%)\n", st.output_s, 100.0 * st.output_s / tot);
    printf("  HSPs=%llu  Aligns=%llu  OutBytes=%zu\n",
           (unsigned long long)st.n_hsps, (unsigned long long)st.n_aligns, out.len);

    fast_outbuf_free(&out);
    fast_lastz_ctx_destroy(ctx);
    for (uint32_t i = 0; i < n; i++) { free(pairs[i].tn); free(pairs[i].ts); free(pairs[i].qn); free(pairs[i].qs); }
    free(pairs);
    return 0;
}
