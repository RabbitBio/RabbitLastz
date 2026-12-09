#ifndef FAST_RED_H
#define FAST_RED_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Mutable in-memory sequence record (points directly into GenomeArena.seq_pool or LASTZ seq->v)
typedef struct {
    char    *seq;
    uint32_t len;
} FastRedRec;

typedef struct {
    int    threads;      // <= 0: auto-detect online CPUs
    int    k;            // 0: auto = clamp(floor(log4(effective_bp)), 12, 15)
    int    order;        // -1: auto = floor(k / 2) - 1
    int    gau_half;     // 0: auto = (33.0 <= GC% <= 67.0) ? 20 : 40
    int    threshold;    // 0: default 2
    int    min_obs;      // 0: default 3
    double cap_pct;      // < 0: disabled; 0.0: Cactus v4.0.0 default (99.8); > 0: explicit percentile
    int    use_sketch;   // < 0: Cactus v4.0.0 default (1 = 16-mer + 32-bp R/Y sketch); 0: off; 1: on
    int    reset_upper;  // 0: union with existing lowercase (Cactus unmask=0); 1: reset uppercase first
    int    verbose;      // < 0: silent; 0: 1-line summary on stderr; > 0: per-stage timing breakdown
} FastRedConfig;

typedef struct {
    uint64_t total_bp;
    uint64_t effective_bp;
    uint64_t pre_masked_bp;
    uint64_t newly_masked_bp;
    uint64_t total_masked_bp;
    int      k_used;
    int      order_used;
    int      gau_used;
    double   gc_pct;
    double   elapsed_sec;
} FastRedStats;

void fast_red_default_config(FastRedConfig *cfg, int threads);

// Runs full whole-genome Red (+ Cactus count-cap & 16-mer / 32-bp purine-pyrimidine sketches)
// directly in-place on recs[0..n_recs-1], converting detected repeat bases to lowercase ('a'..'z').
// Returns 0 on success, non-zero on error.
int fast_red_mask_records(FastRedRec *recs, uint32_t n_recs,
                          const FastRedConfig *cfg_in,
                          FastRedStats *stats_out,
                          const char *label);

#ifdef __cplusplus
}
#endif

#endif // FAST_RED_H
