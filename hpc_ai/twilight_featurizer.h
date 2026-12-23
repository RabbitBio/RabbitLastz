#ifndef TWILIGHT_FEATURIZER_H
#define TWILIGHT_FEATURIZER_H

#include <stdint.h>
#include <stddef.h>

#define TWI_SEQ_LEN   192
#define TWI_SEQ_CH    16
#define TWI_CTX_DIM   16

typedef struct {
    uint32_t tb;        // 0-based start on target contig
    uint32_t te;        // 0-based end on target contig (te - tb == qe - qb for ungapped HSP)
    uint32_t qb;        // 0-based start on oriented query contig (+: fwd, -: revcomp)
    uint32_t qe;        // 0-based end on oriented query contig
    int32_t  score;     // raw ungapped HOXD70 score
    uint8_t  is_main;   // 1 if score >= main_hsp_thresh (e.g. 3000), 0 if twilight candidate
    uint8_t  keep_eval; // output flag: 1 if twilight candidate not covered (>=50%) by main HSPs
    uint16_t pad;
} TwiHspRec;

// Extract bit-exact uint8 [0..127] features for all twilight candidates in `hsps[0..n_hsps-1]`
// belonging to a single (target_contig, oriented_query_contig) pair.
//   - Marks `hsps[i].keep_eval = 1` for twilight candidates (`!is_main`) that are NOT >=50% covered
//     on Target by `is_main` HSPs, and writes their features sequentially into `out_seq` and `out_ctx`,
//     recording their original index in `out_hsp_idx[0..n_out-1]`.
//   - Returns `n_out` (number of twilight candidates extracted, <= n_hsps).
uint32_t twilight_extract_contig_pair(
    const uint8_t *t_seq,
    uint32_t       t_len,
    const uint8_t *q_oriented_seq,
    uint32_t       q_len,
    TwiHspRec     *hsps,
    uint32_t       n_hsps,
    uint8_t       *out_seq,     // [max_cands * 192 * 16]
    uint8_t       *out_ctx,     // [max_cands * 16]
    uint32_t      *out_hsp_idx  // [max_cands]
);

#endif // TWILIGHT_FEATURIZER_H
