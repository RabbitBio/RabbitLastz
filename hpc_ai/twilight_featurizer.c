#include "twilight_featurizer.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline int32_t twi_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline uint8_t twi_base_idx(uint8_t c, int *is_lower) {
    *is_lower = 0;
    switch (c) {
        case 'A': return 0u;
        case 'a': *is_lower = 1; return 0u;
        case 'C': return 1u;
        case 'c': *is_lower = 1; return 1u;
        case 'G': return 2u;
        case 'g': *is_lower = 1; return 2u;
        case 'T': return 3u;
        case 't': *is_lower = 1; return 3u;
        default:  return 4u;
    }
}

typedef struct {
    uint32_t orig_idx;
    uint32_t tb, te;
    uint32_t qb, qe;
    int32_t  diag;
    int32_t  score;
    uint8_t  is_main;
} TwiSortItem;

static int cmp_by_tb(const void *pa, const void *pb) {
    const TwiSortItem *a = (const TwiSortItem *)pa;
    const TwiSortItem *b = (const TwiSortItem *)pb;
    if (a->tb != b->tb) return (a->tb < b->tb) ? -1 : 1;
    if (a->te != b->te) return (a->te < b->te) ? -1 : 1;
    if (a->qb != b->qb) return (a->qb < b->qb) ? -1 : 1;
    return (a->orig_idx < b->orig_idx) ? -1 : ((a->orig_idx > b->orig_idx) ? 1 : 0);
}

static int cmp_by_qb(const void *pa, const void *pb) {
    const TwiSortItem *a = (const TwiSortItem *)pa;
    const TwiSortItem *b = (const TwiSortItem *)pb;
    if (a->qb != b->qb) return (a->qb < b->qb) ? -1 : 1;
    if (a->qe != b->qe) return (a->qe < b->qe) ? -1 : 1;
    if (a->tb != b->tb) return (a->tb < b->tb) ? -1 : 1;
    return (a->orig_idx < b->orig_idx) ? -1 : ((a->orig_idx > b->orig_idx) ? 1 : 0);
}

// Lower-bound binary search: first index k in [0..n) with arr[k].tb >= val
static uint32_t lower_bound_tb(const TwiSortItem *arr, uint32_t n, uint32_t val) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid].tb < val) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static uint32_t lower_bound_qb(const TwiSortItem *arr, uint32_t n, uint32_t val) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid].qb < val) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

// Kimura-2-parameter transition conditional matrix M(a -> b) for ~100-Myr distant homology:
//   stay = 0.68, transition (a^b == 2) = 0.20, each transversion = 0.06
static const double g_k2p_cond[4][4] = {
    { 0.68, 0.06, 0.20, 0.06 }, // A -> A, C, G, T
    { 0.06, 0.68, 0.06, 0.20 }, // C -> A, C, G, T
    { 0.20, 0.06, 0.68, 0.06 }, // G -> A, C, G, T
    { 0.06, 0.20, 0.06, 0.68 }  // T -> A, C, G, T
};

static double dinuc_entropy_bits(const uint8_t *b_arr, int len) {
    uint32_t cnt[16];
    memset(cnt, 0, sizeof(cnt));
    uint32_t tot = 0u;
    for (int i = 0; i + 1 < len; i++) {
        uint8_t b0 = b_arr[i];
        uint8_t b1 = b_arr[i + 1];
        if (b0 < 4u && b1 < 4u) {
            cnt[(b0 << 2) | b1]++;
            tot++;
        }
    }
    if (tot < 4u) return 0.0;
    double h = 0.0;
    double inv_tot = 1.0 / (double)tot;
    for (int d = 0; d < 16; d++) {
        if (cnt[d] > 0u) {
            double p = (double)cnt[d] * inv_tot;
            h -= p * log2(p);
        }
    }
    return h; // in [0.0, 4.0] bits
}

uint32_t twilight_extract_contig_pair(
    const uint8_t *t_seq,
    uint32_t       t_len,
    const uint8_t *q_oriented_seq,
    uint32_t       q_len,
    TwiHspRec     *hsps,
    uint32_t       n_hsps,
    uint8_t       *out_seq,
    uint8_t       *out_ctx,
    uint32_t      *out_hsp_idx
) {
    if (n_hsps == 0u || t_len == 0u || q_len == 0u) return 0u;

    TwiSortItem *by_t = (TwiSortItem *)malloc((size_t)n_hsps * sizeof(TwiSortItem));
    TwiSortItem *by_q = (TwiSortItem *)malloc((size_t)n_hsps * sizeof(TwiSortItem));
    uint32_t    *mult_q_by_orig = (uint32_t *)calloc(n_hsps, sizeof(uint32_t));
    if (!by_t || !by_q || !mult_q_by_orig) {
        free(by_t); free(by_q); free(mult_q_by_orig);
        return 0u;
    }

    // Build sorted views + separate compact array of main HSPs sorted by tb for fast coverage check
    uint32_t n_main = 0u;
    for (uint32_t i = 0; i < n_hsps; i++) {
        hsps[i].keep_eval = 0u;
        by_t[i].orig_idx = i;
        by_t[i].tb       = hsps[i].tb;
        by_t[i].te       = hsps[i].te;
        by_t[i].qb       = hsps[i].qb;
        by_t[i].qe       = hsps[i].qe;
        by_t[i].diag     = (int32_t)hsps[i].tb - (int32_t)hsps[i].qb;
        by_t[i].score    = hsps[i].score;
        by_t[i].is_main  = hsps[i].is_main;
        if (hsps[i].is_main) n_main++;
    }
    memcpy(by_q, by_t, (size_t)n_hsps * sizeof(TwiSortItem));
    qsort(by_t, n_hsps, sizeof(TwiSortItem), cmp_by_tb);
    qsort(by_q, n_hsps, sizeof(TwiSortItem), cmp_by_qb);

    // Merge main-path target intervals to check >=50% coverage in O(log M)
    uint32_t *m_tb = NULL, *m_te = NULL;
    uint32_t  n_m_iv = 0u;
    if (n_main > 0u) {
        m_tb = (uint32_t *)malloc((size_t)n_main * sizeof(uint32_t));
        m_te = (uint32_t *)malloc((size_t)n_main * sizeof(uint32_t));
        for (uint32_t i = 0; i < n_hsps; i++) {
            if (!by_t[i].is_main) continue;
            uint32_t s = by_t[i].tb, e = by_t[i].te;
            if (n_m_iv == 0u || s > m_te[n_m_iv - 1u]) {
                m_tb[n_m_iv] = s;
                m_te[n_m_iv] = e;
                n_m_iv++;
            } else if (e > m_te[n_m_iv - 1u]) {
                m_te[n_m_iv - 1u] = e;
            }
        }
    }

    // Precompute Query overlap multiplicity m_Q in O(N log N)
    for (uint32_t i = 0; i < n_hsps; i++) {
        if (by_q[i].is_main) continue;
        uint32_t qb = by_q[i].qb;
        uint32_t qe = by_q[i].qe;
        uint32_t q_lo = (qb > 512u) ? (qb - 512u) : 0u;
        uint32_t k = lower_bound_qb(by_q, n_hsps, q_lo);
        uint32_t mq = 0u;
        for (; k < n_hsps && by_q[k].qb <= qe + 16u; k++) {
            if (k == i) continue;
            if (by_q[k].qe + 16u > qb && by_q[k].qb < qe + 16u) {
                // Exclude collinear shifts of the exact same diagonal (within +-32 bp)
                int32_t dd = by_q[k].diag - by_q[i].diag;
                if (dd < -32 || dd > 32) mq++;
            }
        }
        mult_q_by_orig[by_q[i].orig_idx] = mq;
    }

    double log2_space = log2((double)t_len * (double)q_len + 1.0);
    uint8_t space_u8 = (uint8_t)twi_clamp_i32((int32_t)lrint((log2_space - 16.0) * 3.5), 0, 127);

    // Preallocate temporary map from orig_idx -> position in by_t so output order follows `hsps[0..n_hsps-1]`
    uint32_t *pos_in_byt = (uint32_t *)malloc((size_t)n_hsps * sizeof(uint32_t));
    for (uint32_t idx_t = 0; idx_t < n_hsps; idx_t++) {
        pos_in_byt[by_t[idx_t].orig_idx] = idx_t;
    }

    uint32_t n_out = 0u;
    for (uint32_t orig = 0; orig < n_hsps; orig++) {
        if (hsps[orig].is_main) continue;
        uint32_t tb = hsps[orig].tb;
        uint32_t te = hsps[orig].te;
        uint32_t qb = hsps[orig].qb;
        uint32_t qe = hsps[orig].qe;
        if (te <= tb || qe <= qb) continue;
        uint32_t L_h = te - tb;
        if (L_h < 16u) continue;

        // Check if >= 50% covered on Target by merged main-path HSPs
        if (n_m_iv > 0u) {
            uint32_t lo = 0u, hi = n_m_iv;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (m_te[mid] <= tb) lo = mid + 1u;
                else hi = mid;
            }
            uint32_t cov = 0u;
            for (uint32_t m = lo; m < n_m_iv && m_tb[m] < te; m++) {
                uint32_t s = (m_tb[m] > tb) ? m_tb[m] : tb;
                uint32_t e = (m_te[m] < te) ? m_te[m] : te;
                if (e > s) cov += (e - s);
            }
            if (cov * 2u >= L_h) continue;
        }

        hsps[orig].keep_eval = 1u;
        uint8_t *dst_seq = out_seq + (size_t)n_out * (TWI_SEQ_LEN * TWI_SEQ_CH);
        uint8_t *dst_ctx = out_ctx + (size_t)n_out * TWI_CTX_DIM;
        out_hsp_idx[n_out] = orig;

        // 1. Extract 192-bp centered gap-free window
        int32_t mid_t = (int32_t)tb + (int32_t)(L_h >> 1);
        int32_t mid_q = (int32_t)qb + (int32_t)((qe - qb) >> 1);
        int32_t wt0   = mid_t - (TWI_SEQ_LEN / 2);
        int32_t wq0   = mid_q - (TWI_SEQ_LEN / 2);

        uint8_t bT_arr[TWI_SEQ_LEN], bQ_arr[TWI_SEQ_LEN];
        uint8_t lowT_arr[TWI_SEQ_LEN], lowQ_arr[TWI_SEQ_LEN];
        uint8_t gc_col[TWI_SEQ_LEN], rep_col[TWI_SEQ_LEN];
        uint32_t win_cT[4] = { 1u, 1u, 1u, 1u }; // Laplace +1
        uint32_t win_cQ[4] = { 1u, 1u, 1u, 1u };
        uint32_t win_nT = 4u, win_nQ = 4u;

        // Core contingency counts & codon 3-phase mismatch counts
        uint32_t core_nab[4][4];
        memset(core_nab, 0, sizeof(core_nab));
        uint32_t core_valid = 0u, core_exact = 0u;
        uint32_t frame_mis[3] = { 0u, 0u, 0u };

        for (int k = 0; k < TWI_SEQ_LEN; k++) {
            int32_t ti = wt0 + k;
            int32_t qi = wq0 + k;
            int lt = 0, lq = 0;
            uint8_t ct = (ti >= 0 && (uint32_t)ti < t_len) ? t_seq[ti] : (uint8_t)'N';
            uint8_t cq = (qi >= 0 && (uint32_t)qi < q_len) ? q_oriented_seq[qi] : (uint8_t)'N';
            if (ct == '\0') ct = 'N';
            if (cq == '\0') cq = 'N';
            uint8_t bt = twi_base_idx(ct, &lt);
            uint8_t bq = twi_base_idx(cq, &lq);
            bT_arr[k]   = bt;
            bQ_arr[k]   = bq;
            lowT_arr[k] = (uint8_t)lt;
            lowQ_arr[k] = (uint8_t)lq;

            if (bt < 4u) { win_cT[bt]++; win_nT++; }
            if (bq < 4u) { win_cQ[bq]++; win_nQ++; }

            gc_col[k] = (uint8_t)(((bt == 1u || bt == 2u) ? 1 : 0) + ((bq == 1u || bq == 2u) ? 1 : 0));
            int rep_t = (k >= 1 && bt < 4u && bt == bT_arr[k - 1]) ||
                        (k >= 2 && bt < 4u && bt == bT_arr[k - 2]) ||
                        (k >= 3 && bt < 4u && bt == bT_arr[k - 3]);
            int rep_q = (k >= 1 && bq < 4u && bq == bQ_arr[k - 1]) ||
                        (k >= 2 && bq < 4u && bq == bQ_arr[k - 2]) ||
                        (k >= 3 && bq < 4u && bq == bQ_arr[k - 3]);
            rep_col[k] = (uint8_t)((rep_t ? 1 : 0) + (rep_q ? 1 : 0));

            if (ti >= (int32_t)tb && ti < (int32_t)te && bt < 4u && bq < 4u) {
                core_nab[bt][bq]++;
                core_valid++;
                if (bt == bq) {
                    core_exact++;
                } else {
                    frame_mis[(uint32_t)(ti - (int32_t)tb) % 3u]++;
                }
            }
        }

        // Also scan full HSP core if L_h > TWI_SEQ_LEN so core_nab covers 100% of long HSPs
        if (L_h > (uint32_t)TWI_SEQ_LEN) {
            memset(core_nab, 0, sizeof(core_nab));
            core_valid = 0u; core_exact = 0u;
            frame_mis[0] = frame_mis[1] = frame_mis[2] = 0u;
            uint32_t lim = (L_h < (q_len - qb)) ? L_h : (q_len - qb);
            for (uint32_t u = 0; u < lim; u++) {
                int lt = 0, lq = 0;
                uint8_t bt = twi_base_idx(t_seq[tb + u], &lt);
                uint8_t bq = twi_base_idx(q_oriented_seq[qb + u], &lq);
                if (bt < 4u && bq < 4u) {
                    core_nab[bt][bq]++;
                    core_valid++;
                    if (bt == bq) core_exact++;
                    else frame_mis[u % 3u]++;
                }
            }
        }

        // Populate 192 x 16 uint8 sequence tensor
        int pref_gc[TWI_SEQ_LEN + 1];
        int pref_rep[TWI_SEQ_LEN + 1];
        pref_gc[0] = 0;
        pref_rep[0] = 0;
        for (int k = 0; k < TWI_SEQ_LEN; k++) {
            pref_gc[k + 1]  = pref_gc[k]  + (int)gc_col[k];
            pref_rep[k + 1] = pref_rep[k] + (int)rep_col[k];
        }

        for (int k = 0; k < TWI_SEQ_LEN; k++) {
            uint8_t *f = dst_seq + k * TWI_SEQ_CH;
            memset(f, 0, TWI_SEQ_CH);
            uint8_t bt = bT_arr[k];
            uint8_t bq = bQ_arr[k];
            int32_t ti = wt0 + k;

            if (bt < 4u) f[bt] = 100u;
            if (bq < 4u) f[4u + bq] = 100u;
            if (bt < 4u && bq < 4u) {
                if (bt == bq) f[8] = 100u;
                else if ((bt ^ bq) == 2u) f[9] = 100u;  // transition
                else f[10] = 100u;                       // transversion
            }
            f[11] = (uint8_t)((lowT_arr[k] + lowQ_arr[k]) * 50u);
            f[12] = (ti >= (int32_t)tb && ti < (int32_t)te) ? 100u : 0u;

            int cpg_t = (k + 1 < TWI_SEQ_LEN && bt == 1u && bT_arr[k + 1] == 2u);
            int cpg_q = (k + 1 < TWI_SEQ_LEN && bq == 1u && bQ_arr[k + 1] == 2u);
            f[13] = (cpg_t && cpg_q) ? 120u : ((cpg_t || cpg_q) ? 60u : 0u);

            int g0 = (k - 8 > 0) ? (k - 8) : 0;
            int g1 = (k + 8 < TWI_SEQ_LEN) ? (k + 8) : TWI_SEQ_LEN;
            f[14] = (uint8_t)(((pref_gc[g1] - pref_gc[g0]) * 120) / (2 * (g1 - g0)));

            int r0 = (k - 4 > 0) ? (k - 4) : 0;
            int r1 = (k + 4 < TWI_SEQ_LEN) ? (k + 4) : TWI_SEQ_LEN;
            f[15] = (uint8_t)(((pref_rep[r1] - pref_rep[r0]) * 120) / (2 * (r1 - r0)));
        }

        // 2. Populate 16-dim Global Context & Composition Vector dst_ctx[0..15]
        dst_ctx[0] = (uint8_t)twi_clamp_i32(((hsps[orig].score - 1600) * 127) / 1400, 0, 127);
        dst_ctx[1] = (uint8_t)twi_clamp_i32(((int32_t)L_h * 127) / 160, 0, 127);

        double pT[4], pQ[4];
        for (int b = 0; b < 4; b++) {
            pT[b] = (double)win_cT[b] / (double)win_nT;
            pQ[b] = (double)win_cQ[b] / (double)win_nQ;
        }
        double p_rand = pT[0]*pQ[0] + pT[1]*pQ[1] + pT[2]*pQ[2] + pT[3]*pQ[3];
        double p_obs  = (core_valid > 0u) ? ((double)core_exact / (double)core_valid) : 0.0;
        dst_ctx[2] = (uint8_t)twi_clamp_i32((int32_t)lrint((p_obs - p_rand) * 200.0 + 20.0), 0, 127);

        // Kimura-conditioned composition-adjusted log-likelihood ratio (nats)
        double llr_nats = 0.0;
        for (int a = 0; a < 4; a++) {
            for (int b = 0; b < 4; b++) {
                uint32_t nab = core_nab[a][b];
                if (nab == 0u) continue;
                double p_hom  = 0.5 * (pT[a] * g_k2p_cond[a][b] + pQ[b] * g_k2p_cond[b][a]);
                double p_null = pT[a] * pQ[b];
                llr_nats += (double)nab * log(p_hom / p_null);
            }
        }
        dst_ctx[3] = (uint8_t)twi_clamp_i32((int32_t)lrint(llr_nats * 3.0 + 16.0), 0, 127);

        // Minority-base conservation (A/T if GC >= 50%, else C/G)
        int gc_rich = ((pT[1] + pT[2] + pQ[1] + pQ[2]) >= 1.0) ? 1 : 0;
        uint32_t rare_m = gc_rich ? (core_nab[0][0] + core_nab[3][3]) : (core_nab[1][1] + core_nab[2][2]);
        uint32_t rare_tot = 0u;
        for (int x = 0; x < 4; x++) {
            if (gc_rich) {
                rare_tot += core_nab[0][x] + core_nab[3][x] + core_nab[x][0] + core_nab[x][3];
            } else {
                rare_tot += core_nab[1][x] + core_nab[2][x] + core_nab[x][1] + core_nab[x][2];
            }
        }
        // Each rare-rare pair was counted twice in row+col sum; normalize cleanly by half-sum
        uint32_t rare_denom = (rare_tot + 1u) >> 1;
        dst_ctx[4] = (rare_denom > 0u)
            ? (uint8_t)twi_clamp_i32((int32_t)((rare_m * 127u) / rare_denom), 0, 127)
            : 0u;

        // Codon 3-bp phase mismatch dominance
        uint32_t tot_mis = frame_mis[0] + frame_mis[1] + frame_mis[2];
        uint32_t max_fm  = frame_mis[0];
        if (frame_mis[1] > max_fm) max_fm = frame_mis[1];
        if (frame_mis[2] > max_fm) max_fm = frame_mis[2];
        uint32_t fm_den = (tot_mis > 4u) ? tot_mis : 4u;
        int32_t  fm_num = (int32_t)(3u * max_fm) - (int32_t)tot_mis;
        dst_ctx[5] = (uint8_t)twi_clamp_i32((fm_num * 127) / (int32_t)(2u * fm_den), 0, 127);

        // Min dinucleotide Shannon entropy (out of 4.0 bits)
        double h2_t = dinuc_entropy_bits(bT_arr, TWI_SEQ_LEN);
        double h2_q = dinuc_entropy_bits(bQ_arr, TWI_SEQ_LEN);
        double h2_min = (h2_t < h2_q) ? h2_t : h2_q;
        dst_ctx[6] = (uint8_t)twi_clamp_i32((int32_t)lrint((h2_min / 4.0) * 127.0), 0, 127);

        // Target multiplicity & Multi-scale collinear diagonal companion scan in O(log N + K)
        uint32_t idx_t  = pos_in_byt[orig];
        int32_t  my_d   = by_t[idx_t].diag;
        uint32_t t_scan = (tb > 150000u) ? (tb - 150000u) : 0u;
        uint32_t k0     = lower_bound_tb(by_t, n_hsps, t_scan);

        uint32_t mult_t = 0u;
        uint32_t main_5k = 0u, twi_5k = 0u;
        uint32_t main_30k = 0u, twi_30k = 0u;
        uint32_t main_150k = 0u;
        uint32_t comp_span_bp = 0u;
        uint32_t last_comp_te = 0u;

        for (uint32_t k = k0; k < n_hsps && by_t[k].tb <= te + 150000u; k++) {
            if (k == idx_t) continue;
            const TwiSortItem *ot = &by_t[k];

            // Target overlap multiplicity check (within +-16 bp, different diagonal)
            if (ot->te + 16u > tb && ot->tb < te + 16u) {
                int32_t dd0 = ot->diag - my_d;
                if (dd0 < -32 || dd0 > 32) mult_t++;
                continue;
            }

            // Strictly disjoint & strictly monotonic collinearity on both Target and Query
            int is_left  = (ot->te <= tb && ot->qe <= qb);
            int is_right = (ot->tb >= te && ot->qb >= qe);
            if (!is_left && !is_right) continue;

            uint32_t dt = is_left ? (tb - ot->te) : (ot->tb - te);
            int32_t  dd = ot->diag - my_d;
            if (dd < 0) dd = -dd;

            if (dt <= 150000u && dd <= 12000) {
                if (ot->is_main) main_150k++;
                // Accumulate non-overlapping target span of collinear companions
                uint32_t cs = (ot->tb > last_comp_te) ? ot->tb : last_comp_te;
                if (ot->te > cs) {
                    comp_span_bp += (ot->te - cs);
                    last_comp_te  = ot->te;
                }
                if (dt <= 30000u && dd <= 2500) {
                    if (ot->is_main) main_30k++;
                    else twi_30k++;
                    if (dt <= 5000u && dd <= 512) {
                        if (ot->is_main) main_5k++;
                        else twi_5k++;
                    }
                }
            }
        }

        dst_ctx[7]  = (uint8_t)twi_clamp_i32((int32_t)lrint(24.0 * log2(1.0 + (double)mult_t)), 0, 127);
        dst_ctx[8]  = (uint8_t)twi_clamp_i32((int32_t)lrint(24.0 * log2(1.0 + (double)mult_q_by_orig[orig])), 0, 127);
        dst_ctx[9]  = (uint8_t)twi_clamp_i32((int32_t)(main_5k   * 32u), 0, 127);
        dst_ctx[10] = (uint8_t)twi_clamp_i32((int32_t)(twi_5k    * 24u), 0, 127);
        dst_ctx[11] = (uint8_t)twi_clamp_i32((int32_t)(main_30k  * 20u), 0, 127);
        dst_ctx[12] = (uint8_t)twi_clamp_i32((int32_t)(twi_30k   * 16u), 0, 127);
        dst_ctx[13] = (uint8_t)twi_clamp_i32((int32_t)(main_150k * 12u), 0, 127);
        dst_ctx[14] = (uint8_t)twi_clamp_i32((int32_t)((comp_span_bp * 127u) / 1024u), 0, 127);
        dst_ctx[15] = space_u8;

        n_out++;
    }

    free(pos_in_byt);
    free(m_tb);
    free(m_te);
    free(mult_q_by_orig);
    free(by_q);
    free(by_t);
    return n_out;
}
