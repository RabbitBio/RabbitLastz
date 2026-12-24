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

// Range-scoped extraction for 16-bp tokens `[u_beg, u_beg + u_cnt)` inside full contig `seq[0..seq_len-1]`.
// Produces 100% bit-identical features to slicing the full-contig `twilight_extract_seq4_u8` output.
uint32_t twilight_extract_seq4_u8_range(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       u_beg,
    uint32_t       u_cnt,
    uint8_t       *out_x4,    // [4 * u_cnt * 64]
    uint8_t       *out_rep16  // [u_cnt]
);

// Same as above, with `ignore_softmask != 0` bypassing lowercase soft-mask penalties
// (used inside 3-anchor collinear syntenic gaps in Cactus where Red over-masks High-GC exons).
uint32_t twilight_extract_seq4_u8_range_ex(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       u_beg,
    uint32_t       u_cnt,
    int            ignore_softmask,
    uint8_t       *out_x4,    // [4 * u_cnt * 64]
    uint8_t       *out_rep16  // [u_cnt]
);

#ifdef __cplusplus
}
#endif

#endif // TWILIGHT_FEATURIZER_B_H
