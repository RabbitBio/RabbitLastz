#include "twilight_lastz_bridge.h"
#include "twilight_featurizer.h"
#include "twilight_engine_a.h"
#include "twilight_featurizer_b.h"
#include "twilight_engine_b.h"
#include "fast_cli_bridge.h"
#include "chain.h"

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

static int     g_hpc_ai_enabled   = 0;
static int     g_hpc_ai_cli_set   = 0;
static int     g_hpc_ai_env_done  = 0;
static int     g_hpc_ai_env_mode  = 0; // 0=off, 1=rescue, 3=full, 5=engine_b, 6=cactus(A+B <=2600), 7=cactus_b(B <=2600)
static double  g_hpc_ai_min_prob  = 0.0; // <= 0 => use trained TWI_A_DEFAULT_Q10
static score   g_hpc_ai_hsp_floor = 1650;
static int     g_hpc_ai_cal_score   = 0;
static int     g_hpc_ai_unmask_b    = 0;
static int     g_hpc_ai_stats_on    = 0;

static unsigned long long g_stat_calls = 0ULL;
static unsigned long long g_stat_nr1   = 0ULL;
static unsigned long long g_stat_nr2   = 0ULL;

__attribute__((destructor))
static void twi_stats_dtor(void) {
    if (g_hpc_ai_stats_on) {
        fprintf(stderr, "[M::hpc_ai] calls=%llu nr1_rescued=%llu nr2_engine_b_rescued=%llu\n",
                g_stat_calls, g_stat_nr1, g_stat_nr2);
    }
}

static void twi_parse_env_once(void) {
    if (g_hpc_ai_env_done) return;
    g_hpc_ai_env_done = 1;
    const char *st = getenv("RLZ_HPC_AI_STATS");
    if (st && st[0] == '1') g_hpc_ai_stats_on = 1;
    if (g_hpc_ai_cli_set) return;
    const char *env = getenv("RLZ_HPC_AI");
    if (!env || env[0] == '\0' || strcmp(env, "0") == 0 || strcmp(env, "off") == 0) return;
    if (strcmp(env, "full") == 0 || strcmp(env, "1") == 0) {
        g_hpc_ai_env_mode = 3;
    } else if (strcmp(env, "rescue") == 0) {
        g_hpc_ai_env_mode = 1;
    } else if (strcmp(env, "engine_b") == 0 || strcmp(env, "b") == 0) {
        g_hpc_ai_env_mode  = 5;
        g_hpc_ai_cal_score = 1;
        g_hpc_ai_unmask_b  = 1;
    } else if (strcmp(env, "cactus") == 0) {
        g_hpc_ai_env_mode  = 6;
        g_hpc_ai_cal_score = 1;
    } else if (strcmp(env, "cactus_b") == 0) {
        g_hpc_ai_env_mode  = 7;
        g_hpc_ai_cal_score = 1;
        g_hpc_ai_unmask_b  = 1;
    }
    const char *eu = getenv("RLZ_HPC_AI_UNMASK");
    if (eu && eu[0] != '\0') {
        g_hpc_ai_unmask_b = (eu[0] == '1') ? 1 : 0;
    }
    twilight_engine_b_set_ignore_softmask(g_hpc_ai_unmask_b);
    const char *ep = getenv("RLZ_HPC_AI_MIN_PROB");
    if (ep && ep[0] != '\0') {
        double p = atof(ep);
        if (p > 0.0 && p < 1.0) g_hpc_ai_min_prob = p;
    }
}

static int twi_effective_mode(const control *params) {
    twi_parse_env_once();
    if (g_hpc_ai_cli_set) return g_hpc_ai_enabled;
    if (g_hpc_ai_env_mode == 6) {
        if (params != NULL && params->hspThreshold.t == 'S' && params->hspThreshold.s <= 2600) return 3;
        return 0;
    }
    if (g_hpc_ai_env_mode == 7) {
        if (params != NULL && params->hspThreshold.t == 'S' && params->hspThreshold.s <= 2600) return 5;
        return 0;
    }
    return g_hpc_ai_env_mode;
}

void twilight_hpc_ai_set_enabled(int enabled, double min_prob) {
    g_hpc_ai_cli_set = 1;
    if (enabled == 1 && g_hpc_ai_enabled == 3) {
        // Keep `--hpc-ai-full` active when `--hpc-ai-min-prob=<p>` is also supplied
    } else {
        g_hpc_ai_enabled = enabled; // 0=off, 1=Engine A, 2=Classical, 3=Full A+B, 4=Engine B blind, 5=Engine B gated
    }
    if (min_prob > 0.0) g_hpc_ai_min_prob = min_prob;
    else if (!enabled)  g_hpc_ai_min_prob = 0.0;
}

int twilight_hpc_ai_is_enabled(void) {
    twi_parse_env_once();
    return g_hpc_ai_cli_set ? g_hpc_ai_enabled : g_hpc_ai_env_mode;
}

void twilight_hpc_ai_set_hsp_floor(score floor_s) {
    if (floor_s >= 1000) g_hpc_ai_hsp_floor = floor_s;
}

score twilight_hpc_ai_get_hsp_floor(void) {
    return g_hpc_ai_hsp_floor;
}

void twilight_hpc_ai_set_calibrate_score(int cal) {
    g_hpc_ai_cal_score = cal ? 1 : 0;
}

int twilight_hpc_ai_get_calibrate_score(void) {
    return g_hpc_ai_cal_score;
}

int twilight_hpc_ai_should_lower_hsp(const control *params) {
    int mode = twi_effective_mode(params);
    if (!mode || mode == 4 || mode == 5 || params == NULL) return 0;
    if (params->selfCompare || !params->gappedExtend) return 0;
    if (params->hspThreshold.t != 'S') return 0;
    if (params->hspThreshold.s <= g_hpc_ai_hsp_floor) return 0;
    if (params->searchLimit > 0) return 0;
    return 1;
}

int twilight_hpc_ai_is_active_for_gapped(const control *params) {
    int mode = twi_effective_mode(params);
    if (!mode || params == NULL) return 0;
    if (params->selfCompare || !params->gappedExtend) return 0;
    if (params->hspThreshold.t != 'S') return 0;
    if (params->searchLimit > 0) return 0;
    return 1;
}

typedef struct {
    uint32_t tb;
    uint32_t te;
    uint32_t qb;
    uint32_t qe;
    uint32_t max_te;
} TwiIv2D;

static int cmp_iv2d_tb(const void *pa, const void *pb) {
    const TwiIv2D *a = (const TwiIv2D *)pa;
    const TwiIv2D *b = (const TwiIv2D *)pb;
    if (a->tb != b->tb) return (a->tb < b->tb) ? -1 : 1;
    if (a->te != b->te) return (a->te < b->te) ? -1 : 1;
    if (a->qb != b->qb) return (a->qb < b->qb) ? -1 : 1;
    return (a->qe < b->qe) ? -1 : ((a->qe > b->qe) ? 1 : 0);
}

static uint32_t build_align_boxes_2d(const alignel *al, TwiIv2D **out_ivs) {
    uint32_t cnt = 0u;
    for (const alignel *a = al; a != NULL; a = a->next) cnt++;
    if (cnt == 0u) {
        *out_ivs = NULL;
        return 0u;
    }
    TwiIv2D *ivs = (TwiIv2D *)malloc((size_t)cnt * sizeof(TwiIv2D));
    if (!ivs) {
        *out_ivs = NULL;
        return 0u;
    }
    uint32_t k = 0u;
    for (const alignel *a = al; a != NULL; a = a->next) {
        uint32_t tb = (a->beg1 > 0u) ? (uint32_t)(a->beg1 - 1u) : 0u;
        uint32_t te = (uint32_t)a->end1;
        uint32_t qb = (a->beg2 > 0u) ? (uint32_t)(a->beg2 - 1u) : 0u;
        uint32_t qe = (uint32_t)a->end2;
        if (te > tb && qe > qb) {
            ivs[k].tb = tb;
            ivs[k].te = te;
            ivs[k].qb = qb;
            ivs[k].qe = qe;
            ivs[k].max_te = te;
            k++;
        }
    }
    if (k == 0u) {
        free(ivs);
        *out_ivs = NULL;
        return 0u;
    }
    qsort(ivs, k, sizeof(TwiIv2D), cmp_iv2d_tb);
    uint32_t cur_max = 0u;
    for (uint32_t i = 0u; i < k; i++) {
        if (ivs[i].te > cur_max) cur_max = ivs[i].te;
        ivs[i].max_te = cur_max;
    }
    *out_ivs = ivs;
    return k;
}

static int is_covered_2d_50pct(
    const TwiIv2D *ivs,
    uint32_t       n_ivs,
    uint32_t       tb,
    uint32_t       te,
    uint32_t       qb,
    uint32_t       qe
) {
    if (n_ivs == 0u || te <= tb) return 0;
    const uint32_t L = te - tb;
    const uint32_t q_lo = (qb > 8192u) ? (qb - 8192u) : 0u;
    const uint32_t q_hi = qe + 8192u;
    uint32_t lo = 0u, hi = n_ivs;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (ivs[mid].max_te <= tb) lo = mid + 1u;
        else hi = mid;
    }
    uint32_t cov = 0u;
    uint32_t cur_e = tb;
    for (uint32_t i = lo; i < n_ivs && ivs[i].tb < te; i++) {
        if (ivs[i].qe <= q_lo || ivs[i].qb >= q_hi) continue;
        uint32_t s = (ivs[i].tb > cur_e) ? ivs[i].tb : cur_e;
        uint32_t e = (ivs[i].te < te) ? ivs[i].te : te;
        if (e > s) {
            cov += (e - s);
            cur_e = e;
            if (cov * 2u >= L) return 1;
        }
    }
    return (cov * 2u >= L) ? 1 : 0;
}

typedef struct {
    uint32_t t_pid;
    uint32_t q_pid;
    uint32_t seg_ix;
} TwiPartEntry;

static int cmp_part_entry(const void *pa, const void *pb) {
    const TwiPartEntry *a = (const TwiPartEntry *)pa;
    const TwiPartEntry *b = (const TwiPartEntry *)pb;
    if (a->t_pid != b->t_pid) return (a->t_pid < b->t_pid) ? -1 : 1;
    if (a->q_pid != b->q_pid) return (a->q_pid < b->q_pid) ? -1 : 1;
    return (a->seg_ix < b->seg_ix) ? -1 : ((a->seg_ix > b->seg_ix) ? 1 : 0);
}

static inline uint32_t find_seq_pid(const seq *s, unspos pos, uint32_t *out_off, uint32_t *out_len) {
    if (s->partition.p == NULL || s->partition.len == 0u) {
        *out_off = 0u;
        *out_len = (uint32_t)s->len;
        return 0u;
    }
    const partition *p = s->partition.p;
    uint32_t lo = 0u, hi = s->partition.len - 1u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (pos >= p[mid].sepAfter) lo = mid + 1u;
        else hi = mid;
    }
    uint32_t start = (uint32_t)(p[lo].sepBefore + 1u);
    uint32_t end   = (uint32_t)p[lo].sepAfter;
    *out_off = start;
    *out_len = (end > start) ? (end - start) : 0u;
    return lo;
}

typedef struct {
    const uint8_t *seq_buf;
    const uint8_t *ctx_buf;
    int32_t       *q10_out;
    uint32_t       n_cands;
} TwiMtEvalArg;

static void twi_mt_eval_worker(int tid, int nth, void *varg) {
    TwiMtEvalArg *arg = (TwiMtEvalArg *)varg;
    uint32_t n = arg->n_cands;
    uint32_t chunk = (n + (uint32_t)nth - 1u) / (uint32_t)nth;
    uint32_t beg = (uint32_t)tid * chunk;
    uint32_t end = beg + chunk;
    if (beg >= n) return;
    if (end > n) end = n;
    twilight_engine_a_eval_batch(
        arg->seq_buf + (size_t)beg * (TWI_SEQ_LEN * TWI_SEQ_CH),
        arg->ctx_buf + (size_t)beg * TWI_CTX_DIM,
        end - beg,
        arg->q10_out + beg
    );
}

static int cmp_alignel_ptr(const void *pa, const void *pb) {
    const alignel *a = *(const alignel * const *)pa;
    const alignel *b = *(const alignel * const *)pb;
    if (a->beg1 != b->beg1) return (a->beg1 < b->beg1) ? -1 : 1;
    if (a->beg2 != b->beg2) return (a->beg2 < b->beg2) ? -1 : 1;
    if (a->end1 != b->end1) return (a->end1 < b->end1) ? -1 : 1;
    if (a->end2 != b->end2) return (a->end2 < b->end2) ? -1 : 1;
    if (a->s    != b->s)    return (a->s    > b->s)    ? -1 : 1;
    return 0;
}

static alignel *weave_align_lists_deterministic(alignel *main_list, alignel *twi_list) {
    if (twi_list == NULL)  return main_list;
    if (main_list == NULL) return twi_list;

    uint32_t n = 0u;
    for (alignel *a = main_list; a != NULL; a = a->next) n++;
    for (alignel *a = twi_list;  a != NULL; a = a->next) n++;

    alignel **arr = (alignel **)malloc((size_t)n * sizeof(alignel *));
    if (!arr) {
        alignel *tail = main_list;
        while (tail->next != NULL) tail = tail->next;
        tail->next = twi_list;
        return main_list;
    }
    uint32_t k = 0u;
    for (alignel *a = main_list; a != NULL; a = a->next) arr[k++] = a;
    for (alignel *a = twi_list;  a != NULL; a = a->next) arr[k++] = a;

    qsort(arr, k, sizeof(alignel *), cmp_alignel_ptr);
    for (uint32_t i = 0u; i + 1u < k; i++) {
        arr[i]->next = arr[i + 1u];
    }
    arr[k - 1u]->next = NULL;
    alignel *head = arr[0];
    free(arr);
    return head;
}

// ============================================================================
// Pass 3: Engine B (16 MB L2-Resident CodonMotifEncoder-INT8 + Tiled INT8 GEMM)
// Discovers 0-seed distant-homology corridors in unaligned syntenic gaps (single-contig & `[multiple]`)
// using exact-halo on-demand local window encoding (`±2` 16-bp tokens = 100% bit-identical to full contig).
// ============================================================================
typedef struct {
    uint32_t t_pid, q_pid;
    uint32_t t_off, t_clen;
    uint32_t q_off, q_clen;
    uint32_t tb, te; // 0-based local within contig
    uint32_t qb, qe; // 0-based local within contig
    score    s;
} TwiSynBox;

static int cmp_syn_box(const void *pa, const void *pb) {
    const TwiSynBox *a = (const TwiSynBox *)pa;
    const TwiSynBox *b = (const TwiSynBox *)pb;
    if (a->t_pid != b->t_pid) return (a->t_pid < b->t_pid) ? -1 : 1;
    if (a->q_pid != b->q_pid) return (a->q_pid < b->q_pid) ? -1 : 1;
    if (a->tb != b->tb) return (a->tb < b->tb) ? -1 : 1;
    if (a->qb != b->qb) return (a->qb < b->qb) ? -1 : 1;
    return (a->s > b->s) ? -1 : ((a->s < b->s) ? 1 : 0);
}

typedef struct {
    uint32_t t_off, t_clen;
    uint32_t q_off, q_clen;
    uint32_t u_beg, u_cnt;
    uint32_t v_beg, v_cnt;
    TwiSeedlessCorridor *found;
    uint32_t n_found;
} TwiTileJob;

typedef struct {
    const uint8_t  *target_v;
    const uint8_t  *query_v;
    int32_t         thresh;
    TwiTileJob     *jobs;
    uint32_t        n_jobs;
    _Atomic uint32_t next_job;
} TwiMtTileArg;

static void twi_mt_tile_worker(int tid, int nth, void *varg) {
    (void)tid; (void)nth;
    TwiMtTileArg *arg = (TwiMtTileArg *)varg;

    // Reusable per-worker HBM HugeTLB buffers (zero per-job malloc/free churn & full HBM bandwidth!)
    uint8_t *et_loc = NULL; size_t et_cap = 0, et_msz = 0;
    int32_t *bt_loc = NULL; size_t bt_cap = 0;
    int8_t  *cq_loc = NULL; size_t cq_cap = 0, cq_msz = 0;
    int32_t *bq_loc = NULL; size_t bq_cap = 0;

    for (;;) {
        uint32_t j = atomic_fetch_add_explicit(&arg->next_job, 1u, memory_order_relaxed);
        if (j >= arg->n_jobs) break;
        TwiTileJob *jb = &arg->jobs[j];

        size_t need_et = (size_t)jb->u_cnt * 128u;
        size_t need_cq = (size_t)jb->v_cnt * 128u;
        if (need_et > et_cap) {
            size_t nc = (need_et < (256u << 10)) ? (256u << 10) : need_et;
            twilight_engine_b_hbm_free(et_loc, &et_msz);
            et_loc = (uint8_t *)twilight_engine_b_hbm_alloc(nc, &et_msz);
            et_cap = et_loc ? nc : 0;
        }
        if ((size_t)jb->u_cnt > bt_cap) {
            free(bt_loc);
            bt_cap = (jb->u_cnt < 2048u) ? 2048u : (size_t)jb->u_cnt;
            bt_loc = (int32_t *)malloc(bt_cap * sizeof(int32_t));
        }
        if (need_cq > cq_cap) {
            size_t nc = (need_cq < (256u << 10)) ? (256u << 10) : need_cq;
            twilight_engine_b_hbm_free(cq_loc, &cq_msz);
            cq_loc = (int8_t *)twilight_engine_b_hbm_alloc(nc, &cq_msz);
            cq_cap = cq_loc ? nc : 0;
        }
        if ((size_t)jb->v_cnt > bq_cap) {
            free(bq_loc);
            bq_cap = (jb->v_cnt < 2048u) ? 2048u : (size_t)jb->v_cnt;
            bq_loc = (int32_t *)malloc(bq_cap * sizeof(int32_t));
        }

        uint32_t max_c = 64u;
        jb->found = (TwiSeedlessCorridor *)malloc((size_t)max_c * sizeof(TwiSeedlessCorridor));
        if (!et_loc || !bt_loc || !cq_loc || !bq_loc || !jb->found) {
            free(jb->found); jb->found = NULL; jb->n_found = 0u;
            continue;
        }
        uint32_t gt = twilight_engine_b_encode_target_range(
            arg->target_v + jb->t_off, jb->t_clen, jb->u_beg, jb->u_cnt, et_loc, bt_loc
        );
        uint32_t gq = twilight_engine_b_encode_query_range(
            arg->query_v + jb->q_off, jb->q_clen, jb->v_beg, jb->v_cnt, cq_loc, bq_loc
        );
        if (gt >= 6u && gq >= 8u) {
            jb->n_found = twilight_engine_b_tiled_gemm_corridors(
                et_loc, bt_loc, 0u, gt,
                cq_loc, bq_loc, 0u, gq,
                arg->thresh, jb->found, max_c
            );
            const uint32_t base_tb = jb->t_off + (jb->u_beg << 4);
            const uint32_t base_qb = jb->q_off + (jb->v_beg << 4);
            for (uint32_t c = 0u; c < jb->n_found; c++) {
                jb->found[c].tb += base_tb;
                jb->found[c].qb += base_qb;
            }
        } else {
            jb->n_found = 0u;
        }
    }

    twilight_engine_b_hbm_free(et_loc, &et_msz);
    free(bt_loc);
    twilight_engine_b_hbm_free(cq_loc, &cq_msz);
    free(bq_loc);
    twilight_engine_b_tls_cleanup();
}

static double seq_dinuc_entropy(const u8 *s, uint32_t beg, uint32_t end) {
    if (end <= beg + 8u) return 0.0;
    uint32_t cnt[16];
    memset(cnt, 0, sizeof(cnt));
    uint32_t tot = 0u;
    int prev = -1;
    for (uint32_t i = beg; i < end; i++) {
        int b = -1;
        switch (s[i]) {
            case 'A': case 'a': b = 0; break;
            case 'C': case 'c': b = 1; break;
            case 'G': case 'g': b = 2; break;
            case 'T': case 't': b = 3; break;
            default: b = -1; break;
        }
        if (b < 0) { prev = -1; continue; }
        if (prev >= 0) { cnt[(prev << 2) | b]++; tot++; }
        prev = b;
    }
    if (tot < 6u) return 0.0;
    double h = 0.0, inv = 1.0 / (double)tot;
    for (int d = 0; d < 16; d++) {
        if (cnt[d] > 0u) {
            double p = (double)cnt[d] * inv;
            h -= p * log2(p);
        }
    }
    return h;
}

static int is_mostly_softmasked_50pct(const u8 *s, uint32_t beg, uint32_t end) {
    if (end <= beg) return 1;
    uint32_t n_low = 0u, n_tot = end - beg;
    for (uint32_t i = beg; i < end; i++) {
        u8 c = s[i];
        if ((c >= 'a' && c <= 'z') || c == 'N') n_low++;
    }
    return (n_low * 2u > n_tot) ? 1 : 0;
}

static alignel *run_engine_b_seedless_pass(
    seq       *target,
    u8        *targetRev,
    seq       *query,
    u8        *queryRev,
    alignel   *alignList_cur,
    control   *params,
    tback     *traceback,
    u64        maxPairedBases
) {
    const score main_gap_s = (params->gappedThreshold.t == 'S') ? params->gappedThreshold.s : params->hspThreshold.s;

    // Collect scan rectangles per (target_partition, query_partition):
    //   - If g_hpc_ai_enabled == 4 (`--hpc-ai-seedless-only`) and single chunk <= 1.25 Mbp x 1.25 Mbp: full blind scan!
    //   - In `--hpc-ai-full` (mode 3): works seamlessly for BOTH single-contig AND `[multiple]` multi-FASTA chunks!
    //     Requires a genuine >=3-anchor Pass-1 high-confidence (`s >= main_gap_s`) collinear chain within the same
    //     `(target_contig, query_contig)` pair (skipping tiny <5 Kbp trim fragments), scanning gaps <= 96 Kbp with
    //     exact-halo on-demand local window encoding (`100%` bit-identical to full-contig encoding!).
    uint32_t job_cap = 256u, n_jobs = 0u;
    TwiTileJob *jobs = (TwiTileJob *)calloc(job_cap, sizeof(TwiTileJob));
    if (!jobs) return alignList_cur;

    const int eff_mode = twi_effective_mode(params);
    if (alignList_cur == NULL) {
        if (eff_mode == 4 &&
            target->partition.p == NULL && query->partition.p == NULL &&
            target->len <= 1250000u && query->len <= 1250000u) {
            const uint32_t t_clen = (uint32_t)target->len;
            const uint32_t q_clen = (uint32_t)query->len;
            const uint32_t n16_t = t_clen >> 4;
            const uint32_t n16_q = q_clen >> 4;
            if (n16_t >= 8u && n16_q >= 8u) {
                const uint32_t strip = 512u;
                for (uint32_t u0 = 0u; u0 < n16_t; u0 += strip) {
                    uint32_t uc = (u0 + strip + 7u <= n16_t) ? (strip + 7u) : (n16_t - u0);
                    if (uc < 6u) break;
                    if (n_jobs == job_cap) {
                        job_cap <<= 1;
                        jobs = (TwiTileJob *)realloc(jobs, (size_t)job_cap * sizeof(TwiTileJob));
                    }
                    memset(&jobs[n_jobs], 0, sizeof(TwiTileJob));
                    jobs[n_jobs].t_off  = 0u;
                    jobs[n_jobs].t_clen = t_clen;
                    jobs[n_jobs].q_off  = 0u;
                    jobs[n_jobs].q_clen = q_clen;
                    jobs[n_jobs].u_beg  = u0;
                    jobs[n_jobs].u_cnt  = uc;
                    jobs[n_jobs].v_beg  = 0u;
                    jobs[n_jobs].v_cnt  = n16_q;
                    n_jobs++;
                }
            }
        }
    } else {
        uint32_t nb = 0u;
        for (const alignel *a = alignList_cur; a != NULL; a = a->next) nb++;
        TwiSynBox *boxes = (TwiSynBox *)malloc((size_t)nb * sizeof(TwiSynBox));
        if (boxes) {
            uint32_t k = 0u;
            for (const alignel *a = alignList_cur; a != NULL; a = a->next) {
                // Only Pass-1 main-path high-confidence anchors (`nr` bits unset and `s >= main_gap_s`) can anchor syntenic gaps!
                if ((a->hspId & ((1ULL << 63) | (1ULL << 62))) != 0ULL) continue;
                if (a->s < main_gap_s) continue;
                uint32_t g_tb = (a->beg1 > 0u) ? (uint32_t)(a->beg1 - 1u) : 0u;
                uint32_t g_te = (uint32_t)a->end1;
                uint32_t g_qb = (a->beg2 > 0u) ? (uint32_t)(a->beg2 - 1u) : 0u;
                uint32_t g_qe = (uint32_t)a->end2;
                if (g_te <= g_tb || g_qe <= g_qb) continue;

                uint32_t t_off = 0u, t_clen = 0u, q_off = 0u, q_clen = 0u;
                uint32_t t_pid = find_seq_pid(target, (unspos)g_tb, &t_off, &t_clen);
                uint32_t q_pid = find_seq_pid(query,  (unspos)g_qb, &q_off, &q_clen);
                if (t_clen < 5000u || q_clen < 5000u) continue;
                if (g_tb < t_off || g_te > t_off + t_clen || g_qb < q_off || g_qe > q_off + q_clen) continue;

                boxes[k].t_pid  = t_pid;
                boxes[k].q_pid  = q_pid;
                boxes[k].t_off  = t_off;
                boxes[k].t_clen = t_clen;
                boxes[k].q_off  = q_off;
                boxes[k].q_clen = q_clen;
                boxes[k].tb     = g_tb - t_off;
                boxes[k].te     = g_te - t_off;
                boxes[k].qb     = g_qb - q_off;
                boxes[k].qe     = g_qe - q_off;
                boxes[k].s      = a->s;
                k++;
            }
            if (k >= 3u) {
                qsort(boxes, k, sizeof(TwiSynBox), cmp_syn_box);
                uint32_t grp_beg = 0u;
                while (grp_beg < k) {
                    uint32_t grp_end = grp_beg + 1u;
                    while (grp_end < k &&
                           boxes[grp_end].t_pid == boxes[grp_beg].t_pid &&
                           boxes[grp_end].q_pid == boxes[grp_beg].q_pid) {
                        grp_end++;
                    }
                    const uint32_t n_grp = grp_end - grp_beg;
                    if (n_grp >= 3u) {
                        const TwiSynBox *gb = boxes + grp_beg;
                        const uint32_t t_off  = gb[0].t_off;
                        const uint32_t t_clen = gb[0].t_clen;
                        const uint32_t q_off  = gb[0].q_off;
                        const uint32_t q_clen = gb[0].q_clen;
                        const uint32_t n16_t  = t_clen >> 4;
                        const uint32_t n16_q  = q_clen >> 4;

                        // Extract locally collinear gap pairs (`64 bp .. 98,304 bp`) backed by >=3 collinear main-path anchors!
                        for (uint32_t i = 0u; i < n_grp; i++) {
                            for (uint32_t j = i + 1u; j < n_grp && j <= i + 12u; j++) {
                                if (gb[j].tb < gb[i].te + 64u) continue;
                                if (gb[j].qb < gb[i].qe + 64u) continue;
                                uint32_t dt = gb[j].tb - gb[i].te;
                                uint32_t dq = gb[j].qb - gb[i].qe;
                                if (dt <= 98304u && dq <= 98304u && dt <= 3u * dq + 2048u && dq <= 3u * dt + 2048u) {
                                    int has_third = 0;
                                    for (uint32_t m = (i > 24u ? i - 24u : 0u); m < i; m++) {
                                        if (gb[m].te <= gb[i].tb + 64u && gb[m].qe <= gb[i].qb + 64u) {
                                            int64_t g_t = (int64_t)gb[i].tb - (int64_t)gb[m].te;
                                            int64_t g_q = (int64_t)gb[i].qb - (int64_t)gb[m].qe;
                                            int64_t dd  = g_t - g_q;
                                            if (g_t <= 300000 && g_q <= 300000 && dd >= -49152 && dd <= 49152) {
                                                has_third = 1;
                                                break;
                                            }
                                        }
                                    }
                                    if (!has_third) {
                                        uint32_t m_hi = (j + 25u < n_grp) ? (j + 25u) : n_grp;
                                        for (uint32_t m = j + 1u; m < m_hi; m++) {
                                            if (gb[j].te <= gb[m].tb + 64u && gb[j].qe <= gb[m].qb + 64u) {
                                                int64_t g_t = (int64_t)gb[m].tb - (int64_t)gb[j].te;
                                                int64_t g_q = (int64_t)gb[m].qb - (int64_t)gb[j].qe;
                                                int64_t dd  = g_t - g_q;
                                                if (g_t <= 300000 && g_q <= 300000 && dd >= -49152 && dd <= 49152) {
                                                    has_third = 1;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if (!has_third) continue;

                                    uint32_t ub = (gb[i].te > 32u) ? ((gb[i].te - 32u) >> 4) : 0u;
                                    uint32_t ue = ((gb[j].tb + 48u) >> 4);
                                    if (ue > n16_t) ue = n16_t;
                                    uint32_t vb = (gb[i].qe > 32u) ? ((gb[i].qe - 32u) >> 4) : 0u;
                                    uint32_t ve = ((gb[j].qb + 48u) >> 4);
                                    if (ve > n16_q) ve = n16_q;
                                    if (ue > ub + 6u && ve > vb + 8u) {
                                        if (n_jobs == job_cap) {
                                            job_cap <<= 1;
                                            jobs = (TwiTileJob *)realloc(jobs, (size_t)job_cap * sizeof(TwiTileJob));
                                        }
                                        memset(&jobs[n_jobs], 0, sizeof(TwiTileJob));
                                        jobs[n_jobs].t_off  = t_off;
                                        jobs[n_jobs].t_clen = t_clen;
                                        jobs[n_jobs].q_off  = q_off;
                                        jobs[n_jobs].q_clen = q_clen;
                                        jobs[n_jobs].u_beg  = ub;
                                        jobs[n_jobs].u_cnt  = ue - ub;
                                        jobs[n_jobs].v_beg  = vb;
                                        jobs[n_jobs].v_cnt  = ve - vb;
                                        n_jobs++;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    grp_beg = grp_end;
                }
            }
            free(boxes);
        }
    }

    if (n_jobs == 0u) {
        free(jobs);
        return alignList_cur;
    }

    TwiMtTileArg marg;
    marg.target_v = (const uint8_t *)target->v;
    marg.query_v  = (const uint8_t *)query->v;
    marg.thresh   = twilight_engine_b_default_corridor_thresh();
    marg.jobs     = jobs;
    marg.n_jobs   = n_jobs;
    atomic_init(&marg.next_job, 0u);
    int nth = fast_lastz_cli_get_threads();
    if (nth > 1 && n_jobs > 1u) {
        fast_lastz_cli_parallel_run(twi_mt_tile_worker, &marg, nth);
    } else {
        twi_mt_tile_worker(0, 1, &marg);
    }

    TwiIv2D *cur_t_ivs = NULL;
    uint32_t n_cur_ivs = build_align_boxes_2d(alignList_cur, &cur_t_ivs);

    uint32_t tot_corr = 0u;
    for (uint32_t j = 0u; j < n_jobs; j++) tot_corr += jobs[j].n_found;
    if (tot_corr == 0u) {
        for (uint32_t j = 0u; j < n_jobs; j++) free(jobs[j].found);
        free(jobs);
        free(cur_t_ivs);
        return alignList_cur;
    }

    segtable *b_st = new_segment_table(tot_corr + 16u, 0u);
    b_st->haveScores = true;
    for (uint32_t j = 0u; j < n_jobs; j++) {
        const uint32_t t_end_lim = jobs[j].t_off + jobs[j].t_clen;
        const uint32_t q_end_lim = jobs[j].q_off + jobs[j].q_clen;
        for (uint32_t c = 0u; c < jobs[j].n_found; c++) {
            const TwiSeedlessCorridor *cr = &jobs[j].found[c];
            if (cr->tb < jobs[j].t_off || cr->tb + cr->len_bp > t_end_lim) continue;
            if (cr->qb < jobs[j].q_off || cr->qb + cr->len_bp > q_end_lim) continue;
            if (is_covered_2d_50pct(cur_t_ivs, n_cur_ivs, cr->tb, cr->tb + cr->len_bp, cr->qb, cr->qb + cr->len_bp)) continue;
            b_st = add_segment(b_st, cr->tb, cr->qb, cr->len_bp, 1650, 0, 0ULL);
        }
        free(jobs[j].found);
    }
    free(jobs);

    if (b_st->len == 0u) {
        free_segment_table(b_st);
        free(cur_t_ivs);
        return alignList_cur;
    }

    merge_segments(b_st);
    sthresh b_gap_th;
    b_gap_th.t = 'S';
    b_gap_th.s = 1900;

    fast_lastz_cli_reduce_to_points_mt(target, query, params->scoring, b_st);
    alignel *alignList_b = fast_lastz_cli_gapped_extend_mt(
        target, targetRev, query, queryRev,
        params->inhibitTrivial, params->scoring,
        b_st, traceback, params->tracebackMem,
        params->gappedAllBounds, params->yDrop,
        (params->yDropUntrimmed == false),
        b_gap_th,
        maxPairedBases, params->overlyPairedWarn, params->overlyPairedKeep
    );
    free_segment_table(b_st);

    alignel *b_kept = NULL;
    alignel **b_tail = &b_kept;

    while (alignList_b != NULL) {
        alignel *cur = alignList_b;
        alignList_b = cur->next;
        cur->next = NULL;

        uint32_t tb = (cur->beg1 > 0u) ? (uint32_t)(cur->beg1 - 1u) : 0u;
        uint32_t te = (uint32_t)cur->end1;
        uint32_t qb = (cur->beg2 > 0u) ? (uint32_t)(cur->beg2 - 1u) : 0u;
        uint32_t qe = (uint32_t)cur->end2;

        if (is_covered_2d_50pct(cur_t_ivs, n_cur_ivs, tb, te, qb, qe) ||
            (!g_hpc_ai_unmask_b && (is_mostly_softmasked_50pct(target->v, tb, te) ||
                                    is_mostly_softmasked_50pct(query->v,  qb, qe))) ||
            seq_dinuc_entropy(target->v, tb, te) < 1.85 ||
            seq_dinuc_entropy(query->v,  qb, qe) < 1.85) {
            free_align_list(cur);
            continue;
        }
        cur->hspId |= (1ULL << 62); // `\tnr:i:2` tag for Engine-B 0-seed discovery!
        if (g_hpc_ai_cal_score && cur->s < main_gap_s) {
            cur->s = main_gap_s;
        }
        if (g_hpc_ai_stats_on) __atomic_fetch_add(&g_stat_nr2, 1ULL, __ATOMIC_RELAXED);
        *b_tail = cur;
        b_tail = &cur->next;
    }
    free(cur_t_ivs);

    return weave_align_lists_deterministic(alignList_cur, b_kept);
}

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
) {
    const int eff_mode = twi_effective_mode(params);
    if (g_hpc_ai_stats_on) __atomic_fetch_add(&g_stat_calls, 1ULL, __ATOMIC_RELAXED);
    if (raw_anchors == NULL || raw_anchors->len == 0u) {
        if (eff_mode == 3 || eff_mode == 4 || eff_mode == 5) {
            return run_engine_b_seedless_pass(target, targetRev, query, queryRev, NULL, params, traceback, maxPairedBases);
        }
        return NULL;
    }

    const score main_hsp_s = params->hspThreshold.s;
    const score twi_floor  = g_hpc_ai_hsp_floor;

    if (!raw_anchors->haveScores) {
        score_segments(raw_anchors, target, query, params->maskedScoring);
        raw_anchors->haveScores = true;
    }

    // ========================================================================
    // Pass 1: 100% Invariant v1.3.1 Main-Path Gapped Extension (s >= main_hsp_s)
    // ========================================================================
    u32 n_main_raw = 0u;
    u32 n_twi_raw  = 0u;
    for (u32 i = 0u; i < raw_anchors->len; i++) {
        if (raw_anchors->seg[i].s >= main_hsp_s) n_main_raw++;
        else if (raw_anchors->seg[i].s >= twi_floor) n_twi_raw++;
    }

    alignel *alignList_main = NULL;
    if (n_main_raw > 0u) {
        segtable *main_st = new_segment_table(n_main_raw + 16u, raw_anchors->coverageLimit);
        main_st->haveScores = true;
        for (u32 i = 0u; i < raw_anchors->len; i++) {
            const segment *sg = &raw_anchors->seg[i];
            if (sg->s >= main_hsp_s) {
                main_st = add_segment(main_st, sg->pos1, sg->pos2, sg->length, sg->s, sg->id, sg->hspId);
            }
        }
        if (params->numBestHsps > 0u && main_st->len > params->numBestHsps) {
            sort_segments(main_st, qSegmentsByDecreasingScore);
            score cutoff = main_st->seg[params->numBestHsps - 1u].s;
            u32 keep = params->numBestHsps;
            while (keep < main_st->len && main_st->seg[keep].s >= cutoff) keep++;
            main_st->len = keep;
        }
        if (params->mergeAnchors) {
            merge_segments(main_st);
        }
        if (params->chain) {
            try_reduce_to_chain(target, query, main_st, params->chainDiag, params->chainAnti,
                                chainScale, chain_connect_penalty);
            sort_segments(main_st, qSegmentsByPos1);
        }
        if (main_st->len > 0u) {
            fast_lastz_cli_reduce_to_points_mt(target, query, params->scoring, main_st);
            alignList_main = fast_lastz_cli_gapped_extend_mt(
                target, targetRev, query, queryRev,
                params->inhibitTrivial, params->scoring,
                main_st, traceback, params->tracebackMem,
                params->gappedAllBounds, params->yDrop,
                (params->yDropUntrimmed == false),
                params->gappedThreshold,
                maxPairedBases, params->overlyPairedWarn, params->overlyPairedKeep
            );
        }
        free_segment_table(main_st);
    }

    if (n_twi_raw == 0u || eff_mode == 4 || eff_mode == 5) {
        if (eff_mode == 3 || eff_mode == 4 || eff_mode == 5) {
            return run_engine_b_seedless_pass(target, targetRev, query, queryRev, alignList_main, params, traceback, maxPairedBases);
        }
        return alignList_main;
    }

    // ========================================================================
    // Pass 2: Engine A (TwilightRescorer-INT8) Pre-Gapped Multimodal Screening
    // ========================================================================
    if (params->mergeAnchors) {
        merge_segments(raw_anchors);
    }
    if (raw_anchors->len == 0u) {
        return alignList_main;
    }

    TwiIv2D *main_t_ivs = NULL;
    uint32_t n_main_t_ivs = build_align_boxes_2d(alignList_main, &main_t_ivs);

    // Group merged HSPs by (target_partition, query_partition) so [multiple] multi-FASTA
    // matches single-contig coordinates & log2_space 100% bit-for-bit.
    const uint32_t n_tot = raw_anchors->len;
    TwiPartEntry *pe = (TwiPartEntry *)malloc((size_t)n_tot * sizeof(TwiPartEntry));
    if (!pe) {
        free(main_t_ivs);
        return alignList_main;
    }
    for (uint32_t i = 0u; i < n_tot; i++) {
        uint32_t toff, tlen, qoff, qlen;
        pe[i].t_pid  = find_seq_pid(target, raw_anchors->seg[i].pos1, &toff, &tlen);
        pe[i].q_pid  = find_seq_pid(query,  raw_anchors->seg[i].pos2, &qoff, &qlen);
        pe[i].seg_ix = i;
    }
    if (target->partition.p != NULL || query->partition.p != NULL) {
        qsort(pe, n_tot, sizeof(TwiPartEntry), cmp_part_entry);
    }

    // Collect feature tensors across all active contig pairs, then run 1 big multi-threaded INT8 GEMM batch!
    uint32_t cap_cands = 0u;
    for (uint32_t i = 0u; i < n_tot; i++) {
        score sc = raw_anchors->seg[i].s;
        if (sc >= twi_floor && sc < main_hsp_s) cap_cands++;
    }
    if (cap_cands == 0u) {
        free(pe);
        free(main_t_ivs);
        return alignList_main;
    }

    uint8_t  *all_seq   = (uint8_t  *)malloc((size_t)cap_cands * (TWI_SEQ_LEN * TWI_SEQ_CH));
    uint8_t  *all_ctx   = (uint8_t  *)malloc((size_t)cap_cands * TWI_CTX_DIM);
    uint32_t *all_segix = (uint32_t *)malloc((size_t)cap_cands * sizeof(uint32_t));
    if (!all_seq || !all_ctx || !all_segix) {
        free(all_seq); free(all_ctx); free(all_segix);
        free(pe); free(main_t_ivs);
        return alignList_main;
    }

    uint32_t total_cands = 0u;
    uint32_t grp_beg = 0u;
    while (grp_beg < n_tot) {
        uint32_t grp_end = grp_beg + 1u;
        while (grp_end < n_tot &&
               pe[grp_end].t_pid == pe[grp_beg].t_pid &&
               pe[grp_end].q_pid == pe[grp_beg].q_pid) {
            grp_end++;
        }

        uint32_t n_grp = grp_end - grp_beg;
        uint32_t grp_twi = 0u;
        for (uint32_t k = grp_beg; k < grp_end; k++) {
            score sc = raw_anchors->seg[pe[k].seg_ix].s;
            if (sc >= twi_floor && sc < main_hsp_s) grp_twi++;
        }

        if (grp_twi > 0u) {
            uint32_t t_off = 0u, t_clen = 0u, q_off = 0u, q_clen = 0u;
            find_seq_pid(target, raw_anchors->seg[pe[grp_beg].seg_ix].pos1, &t_off, &t_clen);
            find_seq_pid(query,  raw_anchors->seg[pe[grp_beg].seg_ix].pos2, &q_off, &q_clen);

            if (t_clen >= 32u && q_clen >= 32u) {
                TwiHspRec *hrecs   = (TwiHspRec *)malloc((size_t)n_grp * sizeof(TwiHspRec));
                uint32_t  *loc_map = (uint32_t  *)malloc((size_t)n_grp * sizeof(uint32_t));
                uint32_t  *idx_out = (uint32_t  *)malloc((size_t)grp_twi * sizeof(uint32_t));
                if (hrecs && loc_map && idx_out) {
                    uint32_t nh = 0u;
                    for (uint32_t k = grp_beg; k < grp_end; k++) {
                        uint32_t six = pe[k].seg_ix;
                        const segment *sg = &raw_anchors->seg[six];
                        if (sg->s < twi_floor) continue;
                        if (sg->pos1 < t_off || sg->pos2 < q_off) continue;
                        uint32_t tb = (uint32_t)(sg->pos1 - t_off);
                        uint32_t qb = (uint32_t)(sg->pos2 - q_off);
                        uint32_t L  = (uint32_t)sg->length;
                        if (tb + L > t_clen || qb + L > q_clen) continue;
                        hrecs[nh].tb        = tb;
                        hrecs[nh].te        = tb + L;
                        hrecs[nh].qb        = qb;
                        hrecs[nh].qe        = qb + L;
                        hrecs[nh].score     = (int32_t)sg->s;
                        hrecs[nh].is_main   = (sg->s >= main_hsp_s) ? 1u : 0u;
                        hrecs[nh].keep_eval = 0u;
                        hrecs[nh].pad       = 0u;
                        loc_map[nh]         = six;
                        nh++;
                    }
                    if (nh > 0u) {
                        uint32_t n_ext = twilight_extract_contig_pair(
                            (const uint8_t *)(target->v + t_off), t_clen,
                            (const uint8_t *)(query->v  + q_off), q_clen,
                            hrecs, nh,
                            all_seq + (size_t)total_cands * (TWI_SEQ_LEN * TWI_SEQ_CH),
                            all_ctx + (size_t)total_cands * TWI_CTX_DIM,
                            idx_out
                        );
                        // Keep only candidates NOT already >=50% covered on Target by Pass-1 gapped alignments!
                        uint32_t dst_off = total_cands;
                        for (uint32_t e = 0u; e < n_ext; e++) {
                            uint32_t six = loc_map[idx_out[e]];
                            const segment *sg = &raw_anchors->seg[six];
                            uint32_t g_tb = (uint32_t)sg->pos1;
                            uint32_t g_te = g_tb + (uint32_t)sg->length;
                            uint32_t g_qb = (uint32_t)sg->pos2;
                            uint32_t g_qe = g_qb + (uint32_t)sg->length;
                            if (is_covered_2d_50pct(main_t_ivs, n_main_t_ivs, g_tb, g_te, g_qb, g_qe)) {
                                continue;
                            }
                            if (dst_off != total_cands + e) {
                                memcpy(all_seq + (size_t)dst_off * (TWI_SEQ_LEN * TWI_SEQ_CH),
                                       all_seq + (size_t)(total_cands + e) * (TWI_SEQ_LEN * TWI_SEQ_CH),
                                       TWI_SEQ_LEN * TWI_SEQ_CH);
                                memcpy(all_ctx + (size_t)dst_off * TWI_CTX_DIM,
                                       all_ctx + (size_t)(total_cands + e) * TWI_CTX_DIM,
                                       TWI_CTX_DIM);
                            }
                            all_segix[dst_off] = six;
                            dst_off++;
                        }
                        total_cands = dst_off;
                    }
                }
                free(hrecs); free(loc_map); free(idx_out);
            }
        }
        grp_beg = grp_end;
    }
    free(pe);

    if (total_cands == 0u) {
        free(all_seq); free(all_ctx); free(all_segix);
        free(main_t_ivs);
        return alignList_main;
    }

    int32_t *q10_scores = (int32_t *)malloc((size_t)total_cands * sizeof(int32_t));
    if (!q10_scores) {
        free(all_seq); free(all_ctx); free(all_segix);
        free(main_t_ivs);
        return alignList_main;
    }

    int32_t thresh_q10;
    if (eff_mode == 2) {
        for (uint32_t i = 0u; i < total_cands; i++) {
            q10_scores[i] = twilight_classical_eval_one(all_ctx + (size_t)i * TWI_CTX_DIM);
        }
        thresh_q10 = twilight_classical_default_q10();
    } else {
        int nth = fast_lastz_cli_get_threads();
        if (nth > 1 && total_cands >= 64u) {
            TwiMtEvalArg mt_arg = { all_seq, all_ctx, q10_scores, total_cands };
            fast_lastz_cli_parallel_run(twi_mt_eval_worker, &mt_arg, nth);
        } else {
            twilight_engine_a_eval_batch(all_seq, all_ctx, total_cands, q10_scores);
        }
        thresh_q10 = (g_hpc_ai_min_prob > 0.0)
                   ? twilight_engine_a_prob_to_q10(g_hpc_ai_min_prob)
                   : twilight_engine_a_default_q10();
    }

    uint32_t n_pass = 0u;
    for (uint32_t i = 0u; i < total_cands; i++) {
        if (q10_scores[i] >= thresh_q10) n_pass++;
    }

    free(all_seq);
    free(all_ctx);

    if (n_pass == 0u) {
        free(all_segix);
        free(q10_scores);
        free(main_t_ivs);
        return alignList_main;
    }

    segtable *twi_st = new_segment_table(n_pass + 16u, 0u);
    twi_st->haveScores = true;
    for (uint32_t i = 0u; i < total_cands; i++) {
        if (q10_scores[i] < thresh_q10) continue;
        const segment *sg = &raw_anchors->seg[all_segix[i]];
        twi_st = add_segment(twi_st, sg->pos1, sg->pos2, sg->length, sg->s, sg->id, sg->hspId);
    }
    free(all_segix);
    free(q10_scores);

    sthresh twi_gap_th;
    twi_gap_th.t = 'S';
    twi_gap_th.s = twi_floor;
    if (params->gappedThreshold.t == 'S' && params->gappedThreshold.s < twi_gap_th.s) {
        twi_gap_th.s = params->gappedThreshold.s;
    }

    fast_lastz_cli_reduce_to_points_mt(target, query, params->scoring, twi_st);
    alignel *alignList_twi = fast_lastz_cli_gapped_extend_mt(
        target, targetRev, query, queryRev,
        params->inhibitTrivial, params->scoring,
        twi_st, traceback, params->tracebackMem,
        params->gappedAllBounds, params->yDrop,
        (params->yDropUntrimmed == false),
        twi_gap_th,
        maxPairedBases, params->overlyPairedWarn, params->overlyPairedKeep
    );
    free_segment_table(twi_st);

    // Filter out any rescued alignment whose target span is >=50% covered by Pass-1 main alignments,
    // and tag surviving rescued alignments with `nr:i:1` (`1ULL << 63` in hspId).
    alignel *kept_head = NULL;
    alignel **kept_tail = &kept_head;
    const score main_gap_s = (params->gappedThreshold.t == 'S') ? params->gappedThreshold.s : main_hsp_s;

    while (alignList_twi != NULL) {
        alignel *cur = alignList_twi;
        alignList_twi = cur->next;
        cur->next = NULL;

        uint32_t tb = (cur->beg1 > 0u) ? (uint32_t)(cur->beg1 - 1u) : 0u;
        uint32_t te = (uint32_t)cur->end1;
        uint32_t qb = (cur->beg2 > 0u) ? (uint32_t)(cur->beg2 - 1u) : 0u;
        uint32_t qe = (uint32_t)cur->end2;
        if (is_covered_2d_50pct(main_t_ivs, n_main_t_ivs, tb, te, qb, qe) ||
            (eff_mode != 2 && (is_mostly_softmasked_50pct(target->v, tb, te) ||
                               is_mostly_softmasked_50pct(query->v,  qb, qe)))) {
            free_align_list(cur);
            continue;
        }
        cur->hspId |= (1ULL << 63);
        if (g_hpc_ai_cal_score && cur->s < main_gap_s) {
            cur->s = main_gap_s;
        }
        if (g_hpc_ai_stats_on) __atomic_fetch_add(&g_stat_nr1, 1ULL, __ATOMIC_RELAXED);
        *kept_tail = cur;
        kept_tail = &cur->next;
    }
    free(main_t_ivs);

    alignel *merged_a = weave_align_lists_deterministic(alignList_main, kept_head);
    if (eff_mode == 3) {
        return run_engine_b_seedless_pass(target, targetRev, query, queryRev, merged_a, params, traceback, maxPairedBases);
    }
    return merged_a;
}
