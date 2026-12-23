#ifndef FAST_ENGINE_H
#define FAST_ENGINE_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

typedef struct FastLastzCtx FastLastzCtx;

typedef struct {
    double prep_s;
    double postab_s;
    double seed_s;
    double gapped_s;
    double neural_s;
    double output_s;
    uint64_t n_intervals;
    uint64_t n_hsps;
    uint64_t n_aligns;
    uint64_t n_neural_rescued;
} FastLastzStats;

// Call once globally before spawning worker threads
void fast_lastz_global_init(void);

// Configure optional Stage-2 syntenic micro-gap neural rescue (default off: enabled=0)
void fast_lastz_set_neural_rescue(int enabled, double min_prob);

// Per-thread reusable context (zero per-interval mmap/calloc)
FastLastzCtx *fast_lastz_ctx_create(void);
void fast_lastz_ctx_destroy(FastLastzCtx *ctx);
void fast_lastz_ctx_reset_stats(FastLastzCtx *ctx);
FastLastzStats fast_lastz_ctx_get_stats(const FastLastzCtx *ctx);

// Align one target/query window pair in memory and append translated PAF:wfmash lines to out_buf
// Returns number of alignments emitted.
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} FastOutBuf;

void fast_outbuf_init(FastOutBuf *b, size_t init_cap);
void fast_outbuf_free(FastOutBuf *b);
static inline void fast_outbuf_clear(FastOutBuf *b) { b->len = 0; }

int fast_lastz_align_pair(
    FastLastzCtx *ctx,
    const char *t_name, uint32_t t_full_len, uint32_t t_beg, const char *t_seq, uint32_t t_len,
    const char *q_name, uint32_t q_full_len, uint32_t q_beg, const char *q_seq, uint32_t q_len,
    FastOutBuf *out,
    int collect_timing
);

// strand_mode: 0 = both strands, 1 = '+' strand only, 2 = '-' strand only
int fast_lastz_align_pair_strand(
    FastLastzCtx *ctx,
    const char *t_name, uint32_t t_full_len, uint32_t t_beg, const char *t_seq, uint32_t t_len,
    const char *q_name, uint32_t q_full_len, uint32_t q_beg, const char *q_seq, uint32_t q_len,
    FastOutBuf *out,
    int collect_timing,
    int strand_mode
);

#endif
