#ifndef FAST_NEURAL_RESCUE_H
#define FAST_NEURAL_RESCUE_H

#include <stdint.h>
#include <stddef.h>

#include "utilities.h"
#include "sequences.h"
#include "edit_script.h"

// High bit on alignel->hspId marks alignments recovered by the Stage-2 neural rescue engine
// so PAF emitters append "\tnr:i:1" while masking out the flag if numeric hspId is printed.
#define NEURAL_RESCUE_HSP_FLAG (1ULL << 63)

typedef struct FastNeuralCtx FastNeuralCtx;

typedef struct {
    int      enabled;       // 0 = disabled (default 100% bit-exact v1.3.1), 1 = enabled
    double   min_prob;      // Posterior homology probability gate (default 0.90, FDR <= 0.2%)
    uint32_t min_gap_bp;    // Minimum syntenic micro-gap span on both species (default 40)
    uint32_t max_gap_bp;    // Maximum syntenic micro-gap span on both species (default 16384)
} FastNeuralConfig;

typedef void (*FastNeuralParFn)(void (*worker)(int tid, int nth, void *arg), void *arg, int nth);

void fast_neural_default_config(FastNeuralConfig *cfg);

FastNeuralCtx *fast_neural_ctx_create(void);
void fast_neural_ctx_destroy(FastNeuralCtx *ctx);

// Encode a single DNA sequence of length L (<= max_gap_bp) into 16-dim INT8 embeddings u_out[L*16]
// and compositional self-biases b_out[L] (exposed for Python-vs-C bit-exactness unit verification).
void fast_neural_encode_sequence(
    FastNeuralCtx *ctx,
    const uint8_t *seq_ascii,
    uint32_t       len,
    int8_t        *u_out,
    int16_t       *b_out
);

// Rescue homologous element(s) inside a single syntenically bracketed micro-gap
// T[0..t_len) x Q[0..q_len) (both already oriented collinearly 5'->3').
// Returned alignel list uses 1-based coordinates offset by (t_offset0, q_offset0),
// i.e. beg1 = t_offset0 + local_b1 + 1, end1 = t_offset0 + local_e1.
alignel *fast_neural_rescue_gap(
    FastNeuralCtx          *ctx,
    const FastNeuralConfig *cfg,
    const uint8_t          *t_seq,
    uint32_t                t_len,
    uint32_t                t_offset0,
    const uint8_t          *q_seq,
    uint32_t                q_len,
    uint32_t                q_offset0,
    const uint8_t          *full_t_v,
    const uint8_t          *full_q_v,
    uint32_t               *out_count
);

// Same as fast_neural_rescue_gap, but when reuse_target != 0, reuses the target CNN
// features already encoded in `ctx` from an immediately preceding call on the same t_seq.
alignel *fast_neural_rescue_gap_ex(
    FastNeuralCtx          *ctx,
    const FastNeuralConfig *cfg,
    const uint8_t          *t_seq,
    uint32_t                t_len,
    uint32_t                t_offset0,
    const uint8_t          *q_seq,
    uint32_t                q_len,
    uint32_t                q_offset0,
    const uint8_t          *full_t_v,
    const uint8_t          *full_q_v,
    int                     reuse_target,
    uint32_t               *out_count
);

// Scan Stage-1 gapped alignments on a single strand, extract syntenic collinear micro-gaps,
// run neural rescue (optionally parallelized across nth worker threads via par_fn while
// preserving 100% deterministic thread-count-independent output order), and weave rescued
// alignel nodes seamlessly into stage1_list.
// If bracketed_outer_ends != 0 (used inside interior alngap intervals in rabbitlastz-fill),
// leading [0..first.beg) and trailing [last.end..len) sub-gaps are also eligible.
alignel *fast_neural_rescue_weave_align_list(
    FastNeuralCtx          *ctx,
    const FastNeuralConfig *cfg,
    alignel                *stage1_list,
    const uint8_t          *t_v,
    uint32_t                t_len,
    const uint8_t          *q_v,
    uint32_t                q_len,
    int                     bracketed_outer_ends,
    int                     allow_lead,
    int                     allow_trail,
    int                     nth,
    FastNeuralParFn         par_fn,
    uint64_t               *out_n_rescued
);

#endif // FAST_NEURAL_RESCUE_H
