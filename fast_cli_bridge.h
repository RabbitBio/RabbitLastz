#ifndef FAST_CLI_BRIDGE_H
#define FAST_CLI_BRIDGE_H

#include <stdio.h>
#include <pthread.h>
#include "sequences.h"
#include "segment.h"
#include "gapped_extend.h"
#include "lastz.h"

FILE *fast_lastz_open_seq_stream(const char *filename);

void fast_lastz_cli_set_threads(int n);
int  fast_lastz_cli_get_threads(void);

void fast_lastz_cli_set_red_mask(int mode);
int  fast_lastz_cli_get_red_mask(void);
void fast_lastz_cli_apply_red_mask(seq *s, const char *role);

int  fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats);
void fast_lastz_cli_build_target(seq *target, control *p);
int  fast_lastz_cli_is_active(void);
void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo);
alignel *fast_lastz_cli_gapped_extend_mt(
    seq *seq1, u8 *rev1, seq *seq2, u8 *rev2,
    int inhibitTrivial, scoreset *scoring, segtable *anchors,
    tback *tb_main, u32 tb_bytes, int allBounds, score yDrop, int trimToPeak,
    sthresh scoreThresh, u64 maxPairedBases, int overlyPairedWarn, int overlyPairedKeep);
void fast_lastz_cli_cleanup(void);

#endif // FAST_CLI_BRIDGE_H
