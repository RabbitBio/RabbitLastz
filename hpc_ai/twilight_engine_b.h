#ifndef TWILIGHT_ENGINE_B_H
#define TWILIGHT_ENGINE_B_H

#include <stdint.h>
#include <stddef.h>
#include "twilight_featurizer_b.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t tb;             // 0-based Target start bp (`16 * u`)
    uint32_t qb;             // 0-based Oriented-Query start bp (`16 * v`)
    uint32_t len_bp;         // corridor span in bp (e.g. 96 bp)
    int32_t  corridor_score; // exact 6-bin INT32 corridor score
} TwiSeedlessCorridor;

int32_t twilight_engine_b_default_corridor_thresh(void);

// Control whether Engine B local range encoding bypasses lowercase soft-mask penalties
// (beneficial inside 3-anchor collinear gaps in Cactus where Red over-masks High-GC avian exons).
void twilight_engine_b_set_ignore_softmask(int ignore);
int  twilight_engine_b_get_ignore_softmask(void);

// Encode a Target DNA sequence `seq[0..seq_len-1]` into `n16 = seq_len / 16` L2-resident
// `uint8 [0..127]` embeddings `out_et_u8 [n16 * 128]` (8.00 MB per 1 Mbp) and 1D self-energy
// bias `out_bt_s32 [n16]`. Returns `n16`.
uint32_t twilight_engine_b_encode_target(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint8_t       *out_et_u8,  // [(seq_len/16) * 128]
    int32_t       *out_bt_s32  // [seq_len/16]
);

// Encode an Oriented-Query DNA sequence `seq[0..seq_len-1]` into centered `int8 [-64..+63]`
// embeddings `out_cq_s8 [n16 * 128]` and 1D self-energy + mean-shift bias `out_bq_s32 [n16]`.
// Returns `n16`.
uint32_t twilight_engine_b_encode_query(
    const uint8_t *seq,
    uint32_t       seq_len,
    int8_t        *out_cq_s8,  // [(seq_len/16) * 128]
    int32_t       *out_bq_s32  // [seq_len/16]
);

// Exact-halo on-demand local window encoding (`±2` 16-bp tokens = `±8` 4-bp steps = exact receptive field).
// Outputs `u_cnt` embeddings/biases starting at `u_beg` with 100% bit-exact parity (`max |diff| == 0`)
// to encoding the entire contig, fitting entirely in L2 cache and enabling zero-overhead `[multiple]` + multi-threading!
uint32_t twilight_engine_b_encode_target_range(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       u_beg,
    uint32_t       u_cnt,
    uint8_t       *out_et_u8,  // [u_cnt * 128]
    int32_t       *out_bt_s32  // [u_cnt]
);

uint32_t twilight_engine_b_encode_query_range(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       v_beg,
    uint32_t       v_cnt,
    int8_t        *out_cq_s8,  // [v_cnt * 128]
    int32_t       *out_bq_s32  // [v_cnt]
);

// Fused L2-Tiled INT8 GEMM (`M = E_T @ C_Q^T - b_T - b_Q`) + 6-bin Diagonal Hough Corridor Peak Extractor
// over a Target token range `[u_beg, u_beg + u_cnt)` x Query token range `[v_beg, v_beg + v_cnt)`.
// Appends up to `max_out` high-scoring non-overlapping seedless corridors (`score >= corridor_thresh`)
// to `out_corridors` and returns the number of corridors written.
uint32_t twilight_engine_b_tiled_gemm_corridors(
    const uint8_t       *et_u8,      // full target embedding array [n16_t * 128]
    const int32_t       *bt_s32,     // full target bias array [n16_t]
    uint32_t             u_beg,
    uint32_t             u_cnt,
    const int8_t        *cq_s8,      // full query centered embedding array [n16_q * 128]
    const int32_t       *bq_s32,     // full query bias array [n16_q]
    uint32_t             v_beg,
    uint32_t             v_cnt,
    int32_t              corridor_thresh,
    TwiSeedlessCorridor *out_corridors,
    uint32_t             max_out
);

// Thread-safe 2 MB HugeTLB HBM allocator (`LASTZ_HBM_NODE=auto|<node_id>`) & TLS cleanup
void *twilight_engine_b_hbm_alloc(size_t bytes, size_t *out_mmap_sz);
void  twilight_engine_b_hbm_free(void *ptr, size_t *io_mmap_sz);
void  twilight_engine_b_tls_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif // TWILIGHT_ENGINE_B_H
