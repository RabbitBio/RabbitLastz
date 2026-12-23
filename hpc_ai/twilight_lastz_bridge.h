#ifndef TWILIGHT_LASTZ_BRIDGE_H
#define TWILIGHT_LASTZ_BRIDGE_H

#include "sequences.h"
#include "segment.h"
#include "gapped_extend.h"
#include "chain.h"
#include "lastz.h"

void  twilight_hpc_ai_set_enabled(int enabled, double min_prob);
int   twilight_hpc_ai_is_enabled(void);
void  twilight_hpc_ai_set_hsp_floor(score floor_s);
score twilight_hpc_ai_get_hsp_floor(void);
void  twilight_hpc_ai_set_calibrate_score(int cal);
int   twilight_hpc_ai_get_calibrate_score(void);

// Returns 1 if seed search should collect ungapped HSPs down to `twilight_hpc_ai_get_hsp_floor()`
// so Engine A can rescore `[hsp_floor, params->hspThreshold.s)` before gapped extension.
int twilight_hpc_ai_should_lower_hsp(const control *params);

// Returns 1 if any HPC-AI rescue stage (Engine A, Classical ablation, Engine B, or Full A+B) is active for gapped alignment.
int twilight_hpc_ai_is_active_for_gapped(const control *params);

// Two-stage deterministic gapped extension for one strand when `--hpc-ai-rescue` (`-N`) is active:
//   Pass 1: Exact v1.3.1 main-path gapped extension on `s >= params->hspThreshold.s` HSPs (100% invariant!).
//   Pass 2: Pre-gapped multimodal INT8 GEMM Engine-A batch rescorer on `[hsp_floor, params->hspThreshold.s)` HSPs,
//           extending ONLY approved distant-homology HSPs not covered by Pass-1 alignments.
alignel *twilight_hpc_ai_gapped_extend_strand(
    seq       *target,
    u8        *targetRev,
    seq       *query,
    u8        *queryRev,
    segtable  *raw_anchors,
    control   *params,
    tback     *traceback,
    score      chainScale,
    chainer    chain_connect_penalty,
    u64        maxPairedBases
);

#endif // TWILIGHT_LASTZ_BRIDGE_H
