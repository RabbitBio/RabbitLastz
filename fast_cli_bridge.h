#ifndef FAST_CLI_BRIDGE_H
#define FAST_CLI_BRIDGE_H

#include <stdio.h>
#include <pthread.h>
#include "sequences.h"
#include "segment.h"
#include "gapped_extend.h"
#include "lastz.h"

FILE *fast_lastz_open_seq_stream(const char *filename);
void  fast_lastz_register_mem_fasta(int slot, const char *data, size_t len);

void fast_lastz_cli_set_threads(int n);
int  fast_lastz_cli_get_threads(void);
void fast_lastz_cli_set_red_mask(int mode);
int  fast_lastz_cli_get_red_mask(void);
void fast_lastz_cli_apply_red_mask(seq *s, const char *role);
void fast_lastz_cli_set_neural_rescue(int enabled, double min_prob);
int  fast_lastz_cli_get_neural_rescue(void);
alignel *fast_lastz_cli_neural_rescue_list(seq *target, seq *query, alignel *alignList, int use_mt);
void fast_lastz_cli_bind_ext_shm(void *arena_ptr, size_t arena_cap, int mode);
void fast_lastz_cli_bind_priv_thp(void *arena_ptr, size_t arena_cap);
void fast_lastz_cli_set_pool_affinity(const int *cpus, int num_cpus);
void fast_lastz_cli_set_workers_per_socket(int n);

void   fast_lastz_cli_parallel_run(void (*fn)(int tid, int nth, void *arg), void *arg, int nth);
tback *fast_lastz_cli_get_tls_tb(u32 tb_bytes);

typedef struct {
    const u8 *fwd_v;
    uint32_t  len;
} FastCliShortQueryInput;

int  fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats);
void fast_lastz_cli_build_target(seq *target, control *p);
int  fast_lastz_cli_is_active(void);
int  fast_lastz_cli_can_batch_short_queries(const control *p, const seq *query);
void fast_lastz_cli_presearch_short_batch(
    seq *target, control *p, void *hitProcInfo,
    const FastCliShortQueryInput *queries, uint32_t n_queries,
    int both_strands);
void fast_lastz_cli_set_active_batch_slot(int32_t slot_idx);
uint32_t fast_lastz_cli_get_batch_slot_count(int32_t slot_idx);
segtable *fast_lastz_cli_fill_batch_slot_anchors(int32_t slot_idx, segtable *dst_anchors, int rcf_id, const u8 **out_rc);
void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo);
void fast_lastz_cli_reduce_to_points_mt(seq *seq1, seq *seq2, scoreset *scoring, segtable *anchors);
alignel *fast_lastz_cli_gapped_extend_mt(
    seq *seq1, u8 *rev1, seq *seq2, u8 *rev2,
    int inhibitTrivial, scoreset *scoring, segtable *anchors,
    tback *tb_main, u32 tb_bytes, int allBounds, score yDrop, int trimToPeak,
    sthresh scoreThresh, u64 maxPairedBases, int overlyPairedWarn, int overlyPairedKeep);
void fast_lastz_cli_cleanup(void);

#endif // FAST_CLI_BRIDGE_H
