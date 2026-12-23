#ifndef TWILIGHT_FEATURIZER_B_H
#define TWILIGHT_FEATURIZER_B_H

#include <stdint.h>
#include <stddef.h>

#define TWI_B_STEP4_CH   64
#define TWI_B_EMB_DIM    128
#define TWI_B_STRIDE_BP  16

#ifdef __cplusplus
extern "C" {
#endif

// Extract 4-bp-stepped 64-channel codon/motif input features `out_x4` ([4 * n16, 64] uint8 in [0..127])
// and 16-bp-stepped repeat/low-entropy indicator `out_rep16` ([n16] uint8 in [0..127], where n16 = seq_len / 16).
// Returns `n16` (`seq_len / 16`).
uint32_t twilight_extract_seq4_u8(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint8_t       *out_x4,    // [4 * (seq_len / 16) * 64]
    uint8_t       *out_rep16  // [seq_len / 16]
);

#ifdef __cplusplus
}
#endif

#endif // TWILIGHT_FEATURIZER_B_H
