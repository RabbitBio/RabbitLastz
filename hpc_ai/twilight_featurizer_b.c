#include "twilight_featurizer_b.h"

#include <math.h>
#include <string.h>

static inline uint8_t twi_b_base(uint8_t c, int *is_low) {
    *is_low = 0;
    switch (c) {
        case 'A': return 0u;
        case 'a': *is_low = 1; return 0u;
        case 'C': return 1u;
        case 'c': *is_low = 1; return 1u;
        case 'G': return 2u;
        case 'g': *is_low = 1; return 2u;
        case 'T': return 3u;
        case 't': *is_low = 1; return 3u;
        default:  return 4u;
    }
}

uint32_t twilight_extract_seq4_u8_range_ex(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       u_beg,
    uint32_t       u_cnt,
    int            ignore_softmask,
    uint8_t       *out_x4,
    uint8_t       *out_rep16
) {
    const uint32_t n16 = seq_len >> 4;
    if (n16 == 0u || u_beg >= n16 || u_cnt == 0u) return 0u;
    if (u_beg + u_cnt > n16) u_cnt = n16 - u_beg;
    const uint32_t m_beg = u_beg << 2;
    const uint32_t m_cnt = u_cnt << 2;

    memset(out_x4, 0, (size_t)m_cnt * TWI_B_STEP4_CH);

    for (uint32_t ml = 0u; ml < m_cnt; ml++) {
        const uint32_t m = m_beg + ml;
        const int32_t p = (int32_t)(m << 2);
        uint8_t *dst = out_x4 + (size_t)ml * TWI_B_STEP4_CH;

        // 1. Channels 0..31: Exact positional 8-bp 1-hot window [p - 2 .. p + 5]
        for (int r = 0; r < 8; r++) {
            int32_t idx = p - 2 + r;
            if (idx >= 0 && (uint32_t)idx < seq_len) {
                int low = 0;
                uint8_t b = twi_b_base(seq[idx], &low);
                if (b < 4u) {
                    dst[(r << 2) | b] = (!ignore_softmask && low) ? 48u : 96u;
                }
            }
        }

        // 2. Channels 32..63: 3-frame RY-wobble-invariant codon classes (b0<<3)|(b1<<1)|(b2&1) over 12 3-mers [p-4 .. p+7]
        for (int t = -4; t < 8; t++) {
            int32_t i0 = p + t;
            if (i0 >= 0 && (uint32_t)(i0 + 2) < seq_len) {
                int l0 = 0, l1 = 0, l2 = 0;
                uint8_t b0 = twi_b_base(seq[i0],     &l0);
                uint8_t b1 = twi_b_base(seq[i0 + 1], &l1);
                uint8_t b2 = twi_b_base(seq[i0 + 2], &l2);
                if (b0 < 4u && b1 < 4u && b2 < 4u) {
                    uint8_t cls = (uint8_t)((b0 << 3) | (b1 << 1) | (b2 & 1u));
                    uint32_t add = (!ignore_softmask && (l0 | l1 | l2)) ? 16u : 32u;
                    uint32_t cur = (uint32_t)dst[32u + cls] + add;
                    dst[32u + cls] = (uint8_t)(cur > 127u ? 127u : cur);
                }
            }
        }
    }

    // 3. Per-16bp repeat / low-complexity / extreme-homopolymer penalty indicator [0..127]
    for (uint32_t ul = 0u; ul < u_cnt; ul++) {
        const uint32_t u = u_beg + ul;
        int32_t s0 = (int32_t)(u << 4) - 8;
        int32_t e0 = (int32_t)(u << 4) + 24;
        if (s0 < 0) s0 = 0;
        if ((uint32_t)e0 > seq_len) e0 = (int32_t)seq_len;

        uint32_t di_cnt[16];
        memset(di_cnt, 0, sizeof(di_cnt));
        uint32_t n_di = 0u, n_low = 0u, n_n = 0u, n_tot = (uint32_t)(e0 - s0);
        int prev_b = 4;
        for (int32_t i = s0; i < e0; i++) {
            int low = 0;
            uint8_t b = twi_b_base(seq[i], &low);
            if (low) n_low++;
            if (b >= 4u) {
                n_n++;
                prev_b = 4;
            } else {
                if (prev_b < 4) {
                    di_cnt[(prev_b << 2) | b]++;
                    n_di++;
                }
                prev_b = (int)b;
            }
        }
        double ent = 0.0;
        if (n_di >= 4u) {
            double inv = 1.0 / (double)n_di;
            for (int d = 0; d < 16; d++) {
                if (di_cnt[d] > 0u) {
                    double p = (double)di_cnt[d] * inv;
                    ent -= p * log2(p);
                }
            }
        }
        // Low dinucleotide entropy (< 2.6 bits out of 4.0) or softmasking or N-runs -> penalty in [0..127]
        double pen = 0.0;
        if (n_tot > 0u) {
            if (!ignore_softmask) {
                pen += 80.0 * ((double)n_low / (double)n_tot);
            }
            pen += 127.0 * ((double)n_n / (double)n_tot);
        }
        if (ent < 2.6) {
            pen += (2.6 - ent) * 48.0;
        }
        int32_t ip = (int32_t)lrint(pen);
        out_rep16[ul] = (uint8_t)(ip < 0 ? 0 : (ip > 127 ? 127 : ip));
    }

    return u_cnt;
}

uint32_t twilight_extract_seq4_u8_range(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint32_t       u_beg,
    uint32_t       u_cnt,
    uint8_t       *out_x4,
    uint8_t       *out_rep16
) {
    return twilight_extract_seq4_u8_range_ex(seq, seq_len, u_beg, u_cnt, 0, out_x4, out_rep16);
}

uint32_t twilight_extract_seq4_u8(
    const uint8_t *seq,
    uint32_t       seq_len,
    uint8_t       *out_x4,
    uint8_t       *out_rep16
) {
    return twilight_extract_seq4_u8_range(seq, seq_len, 0u, seq_len >> 4, out_x4, out_rep16);
}
