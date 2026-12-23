#ifndef TWILIGHT_ENGINE_A_H
#define TWILIGHT_ENGINE_A_H

#include <stdint.h>
#include <stddef.h>
#include "twilight_featurizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Default Q10 threshold & probability trained by train_engine_a.py
int32_t twilight_engine_a_default_q10(void);
double  twilight_engine_a_default_prob(void);
int32_t twilight_engine_a_prob_to_q10(double prob);

// Classical Strong Baseline (Kimura GC Composition Adjust + Multi-Scale Collinear Chain Filter, NO sequence GEMM)
int32_t twilight_classical_default_q10(void);
int32_t twilight_classical_eval_one(const uint8_t *x_ctx);

// Evaluate a single HSP feature pair (seq [192*16], ctx [16]) -> exact Q10 integer logit.
// 100% bit-identical across CUDA QAT, Xeon AVX-512 VNNI, AVX2, Scalar, and LineShine LX2 ARMv9 SME SUMOPA.
int32_t twilight_engine_a_eval_one(
    const uint8_t *x_seq, // [192 * 16]
    const uint8_t *x_ctx  // [16]
);

// Portable scalar reference evaluator (always available regardless of active SIMD ISA for runtime bit-exact verification).
int32_t twilight_engine_a_eval_one_scalar(
    const uint8_t *x_seq, // [192 * 16]
    const uint8_t *x_ctx  // [16]
);

// Evaluate a batch of `n_cands` HSPs sequentially on the calling thread.
// Writes exact Q10 logits into `out_q10[0..n_cands-1]`.
void twilight_engine_a_eval_batch(
    const uint8_t *x_seq_batch, // [n_cands * 192 * 16]
    const uint8_t *x_ctx_batch, // [n_cands * 16]
    uint32_t       n_cands,
    int32_t       *out_q10      // [n_cands]
);

// Query active compiled ISA backend name ("ARMv9-SME-SUMOPA", "AVX-512-VNNI", "AVX2", or "Scalar").
const char *twilight_engine_a_isa_name(void);

#ifdef __cplusplus
}
#endif

#endif // TWILIGHT_ENGINE_A_H
