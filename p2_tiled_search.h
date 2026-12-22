#ifndef P2_TILED_SEARCH_H
#define P2_TILED_SEARCH_H

// ============================================================================
// P2: 2D L2-Tiled Evaluation + Sparse Exact diag_tab Replay (Mode 1A)
// ============================================================================
// P2-b: Single-threaded prototype + L3 shadow-mode verifier (RC_P2_SHADOW=1).
// P2-c: SIMD (AVX-512BW/VBMI/VNNI + AVX2/scalar fallbacks) + dynamic MT pool.

typedef struct {
    uint32_t  t_len;
    uint32_t  seed_len;
    uint32_t  step;
    uint32_t  ry_buckets;
    uint32_t  ag_bits;
    uint32_t  ag_mask;
    uint32_t  with_trans;
    uint32_t  t_rel_bits;
    uint32_t  t_tile_bp;
    uint32_t  n_t_tiles;
    uint32_t  n_t_seeds;
    uint32_t *tile_ry_off;   // [n_t_tiles * (ry_buckets + 1)]
    uint16_t *t_ag;          // [n_t_seeds + 64] padded with 0xFFFFu
    uint32_t *t_pos1;        // [n_t_seeds + 64]
} P2TargetTiles;

typedef struct {
    uint32_t key;            // ((pos2 - p2_base) << 4) | trans_rank
    uint32_t pos1;
    uint32_t right_scanned;
    uint8_t  is_cand;
    uint8_t  pad[3];
} P2ReplayRec;

typedef struct {
    uint32_t hsp_pos1;
    uint32_t hsp_pos2;
    uint32_t hsp_len;
    score    sim;
    uint64_t ord;
} P2HspRec;

typedef struct {
    P2HspRec *data;
    uint32_t  len;
    uint32_t  cap;
} P2HspVec;

typedef struct {
    P2ReplayRec *data;
    uint32_t     len;
    uint32_t     cap;
} P2ReplayVec;

#define P2_WC_SZ 8u
typedef struct {
    P2ReplayRec slot[CLI_MAX_THREADS][P2_WC_SZ];
    uint8_t     cnt [CLI_MAX_THREADS];
} P2WcStaging;

typedef struct {
    CliPackedHit slot[16][144][8];
    uint8_t      cnt [16][144];
} P2CsrWc;

typedef struct {
    uint64_t        *grid;
    uint32_t         grid_words_cap;
    uint32_t        *prev_drop_ub;

    // Stage 1: per-worker extraction + shared merged query RY strip
    uint64_t        *w_qpack    [CLI_MAX_THREADS];
    uint32_t        *w_qpk32    [CLI_MAX_THREADS];
    uint32_t         w_qcap     [CLI_MAX_THREADS];
    uint32_t        *w_ry_off   [CLI_MAX_THREADS];
    uint32_t        *w_ry_cur   [CLI_MAX_THREADS];
    uint32_t         slice_cnt  [CLI_MAX_THREADS];
    uint32_t         slice_off  [CLI_MAX_THREADS];

    uint32_t        *q_pk32;
    uint32_t         q_pk32_cap;
    uint32_t        *q_ry_off;
    uint32_t         q_ry_cap;

    // Pass 1b staging + Pass 2 outboxes [producer][owner]
    P2WcStaging     *w_wc       [CLI_MAX_THREADS];
    P2ReplayVec      outbox     [CLI_MAX_THREADS][CLI_MAX_THREADS];

    // High-tn (>128) hash tables per worker
    uint32_t        *w_ag_head32[CLI_MAX_THREADS];
    uint32_t         w_ag_space [CLI_MAX_THREADS];
    uint32_t        *w_ag_next32[CLI_MAX_THREADS];
    uint32_t         w_ag_ncap  [CLI_MAX_THREADS];

    // Pass 2 per-worker radix sort scratch & HSP outputs
    P2ReplayRec     *w_ra       [CLI_MAX_THREADS];
    P2ReplayRec     *w_rb       [CLI_MAX_THREADS];
    uint32_t         w_rcap     [CLI_MAX_THREADS];
    P2HspVec         w_hsps     [CLI_MAX_THREADS];

    // CSR-fed private-L2 per-worker grid, shared partition drop_ub, and replay buffer
    uint64_t        *w_priv_grid   [CLI_MAX_THREADS];
    uint32_t         w_priv_gcap   [CLI_MAX_THREADS];
    uint32_t        *w_priv_drop_ub[CLI_MAX_THREADS];
    uint32_t         w_priv_ucap   [CLI_MAX_THREADS];
    P2ReplayVec      w_replay      [CLI_MAX_THREADS];
    CliPackedHit    *w_tg_hits     [CLI_MAX_THREADS];
    uint32_t         w_tg_cap      [CLI_MAX_THREADS];

    // CSR dynamic-partitioned outbox [producer][sb<16][part<144] & shared partition drop_ub
    uint32_t        *part_drop_ub;
    void            *csr_wc        [CLI_MAX_THREADS];
    void            *csr_outbox    [CLI_MAX_THREADS];
    uint32_t         csr_part_cnt  [CLI_MAX_THREADS][144];
    uint32_t         part_order    [144];
    uint32_t         active_parts;

    // Global commit buffer
    P2HspRec        *merge_buf;
    uint32_t         merge_cap;

    _Atomic uint32_t next_task_1a __attribute__((aligned(64)));
    _Atomic uint32_t next_task_1b __attribute__((aligned(64)));
    _Atomic uint32_t next_part    __attribute__((aligned(64)));
    _Atomic uint32_t part_ready   __attribute__((aligned(64)));
    CliSpinBarrier   bar          __attribute__((aligned(64)));
} P2MtState;

static inline int p2_shadow_enabled(void) {
#if defined(RC_P2_SHADOW) && RC_P2_SHADOW
    return 1;
#else
    static int checked = 0;
    static int on      = 0;
    if (__builtin_expect(!checked, 0)) {
        const char *e = getenv("RC_P2_SHADOW");
        if (!e) e = getenv("RABBITLASTZ_P2_SHADOW");
        on = (e != NULL && e[0] == '1');
        checked = 1;
    }
    return on;
#endif
}

// Returns: -1 = explicitly disabled (RC_P2_ENABLE=0), 1 = explicitly forced (=1), 2 = default auto ON
static inline int p2_mode_setting(void) {
    static int checked = 0;
    static int mode    = 2;
    if (__builtin_expect(!checked, 0)) {
        const char *e = getenv("RC_P2_ENABLE");
        if (!e) e = getenv("RABBITLASTZ_P2_ENABLE");
        if (e && e[0] == '0')      mode = -1;
        else if (e && e[0] == '1') mode = 1;
        else                       mode = 2;
        checked = 1;
    }
    return mode;
}

static inline uint32_t p2_cfg_t_rel_bits(void) {
    const char *e = getenv("RC_P2_T_BLOCK");
    if (e && e[0]) {
        long v = atol(e);
        if (v >= 4096L) {
            uint32_t b = 12u;
            while ((1UL << (b + 1u)) <= (unsigned long)v && b < 20u) b++;
            return b;
        }
    }
    return 18u; // 256 Kbp default (128 KiB t_cls per tile -> 100% L2 resident)
}

static inline uint32_t p2_cfg_q_super_bp(void) {
    const char *e = getenv("RC_P2_Q_SUPER");
    if (e && e[0]) {
        long v = atol(e);
        if (v >= 4096L && v <= (1L << 24)) {
            uint32_t p = 4096u;
            while ((p << 1) <= (uint32_t)v) p <<= 1;
            return p;
        }
    }
    return 131072u; // 128 Kbp default
}

static inline uint32_t p2_cfg_w_shift(void) {
    const char *e = getenv("RC_P2_W");
    if (e && e[0]) {
        int v = atoi(e);
        if (v == 32)  return 5u;
        if (v == 64)  return 6u;
        if (v == 128) return 7u;
    }
    return 6u; // W = 64 bp default
}

static void p2_free_target_tiles(FastCliEngine *ctx) {
    P2TargetTiles *pt = (P2TargetTiles *)ctx->p2_target;
    if (!pt) return;
    free(pt->tile_ry_off);
    free(pt->t_ag);
    free(pt->t_pos1);
    free(pt);
    ctx->p2_target = NULL;
}

static void p2_free_mt_state(FastCliEngine *ctx) {
    P2MtState *mt = (P2MtState *)ctx->p2_mt;
    if (!mt) return;
    free(mt->grid);
    free(mt->prev_drop_ub);
    free(mt->part_drop_ub);
    free(mt->q_pk32);
    free(mt->q_ry_off);
    free(mt->merge_buf);
    for (int t = 0; t < CLI_MAX_THREADS; t++) {
        free(mt->w_qpack[t]);
        free(mt->w_qpk32[t]);
        free(mt->w_ry_off[t]);
        free(mt->w_ry_cur[t]);
        free(mt->w_wc[t]);
        free(mt->w_ag_head32[t]);
        free(mt->w_ag_next32[t]);
        free(mt->w_ra[t]);
        free(mt->w_rb[t]);
        free(mt->w_hsps[t].data);
        free(mt->w_priv_grid[t]);
        free(mt->w_priv_drop_ub[t]);
        free(mt->w_replay[t].data);
        free(mt->w_tg_hits[t]);
        free(mt->csr_wc[t]);
        if (mt->csr_outbox[t]) {
            MtHitVec *row = (MtHitVec *)mt->csr_outbox[t];
            for (int p = 0; p < 2304; p++) free(row[p].data);
            free(row);
        }
        for (int o = 0; o < CLI_MAX_THREADS; o++) {
            free(mt->outbox[t][o].data);
        }
    }
    free(mt);
    ctx->p2_mt = NULL;
}

static P2MtState *p2_ensure_mt_state(FastCliEngine *ctx, int nth) {
    P2MtState *mt = (P2MtState *)ctx->p2_mt;
    if (!mt) {
        mt = (P2MtState *)cli_alloc64(sizeof(P2MtState));
        memset(mt, 0, sizeof(P2MtState));
        mt->prev_drop_ub = (uint32_t *)cli_alloc64(CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
        mt->part_drop_ub = (uint32_t *)cli_alloc64(CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
        ctx->p2_mt = mt;
    }
    if (!mt->part_drop_ub) {
        mt->part_drop_ub = (uint32_t *)cli_alloc64(CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
    }
    if (mt->q_ry_cap < ctx->ry_buckets + 16u) {
        free(mt->q_ry_off);
        mt->q_ry_cap = ctx->ry_buckets + 16u;
        mt->q_ry_off = (uint32_t *)cli_alloc64((size_t)mt->q_ry_cap * sizeof(uint32_t));
    }
    for (int t = 0; t < nth; t++) {
        if (!mt->w_wc[t]) {
            mt->w_wc[t] = (P2WcStaging *)cli_alloc64(sizeof(P2WcStaging));
            memset(mt->w_wc[t], 0, sizeof(P2WcStaging));
        }
        if (!mt->w_ry_off[t]) {
            mt->w_ry_off[t] = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
            mt->w_ry_cur[t] = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
        }
        if (mt->w_ag_space[t] < ctx->ag_space) {
            free(mt->w_ag_head32[t]);
            mt->w_ag_space[t]  = ctx->ag_space;
            mt->w_ag_head32[t] = (uint32_t *)cli_alloc64((size_t)ctx->ag_space * sizeof(uint32_t));
            memset(mt->w_ag_head32[t], 0xFF, (size_t)ctx->ag_space * sizeof(uint32_t));
        }
        if (!mt->w_ag_next32[t]) {
            mt->w_ag_ncap[t]   = 4096u;
            mt->w_ag_next32[t] = (uint32_t *)cli_alloc64((size_t)mt->w_ag_ncap[t] * sizeof(uint32_t));
        }
        if (!mt->csr_wc[t]) {
            mt->csr_wc[t] = cli_alloc64(sizeof(P2CsrWc));
            memset(mt->csr_wc[t], 0, sizeof(P2CsrWc));
        }
        if (!mt->csr_outbox[t]) {
            mt->csr_outbox[t] = cli_alloc64(2304u * sizeof(MtHitVec));
            memset(mt->csr_outbox[t], 0, 2304u * sizeof(MtHitVec));
        }
    }
    return mt;
}

typedef struct {
    const FastCliEngine *ctx;
    P2TargetTiles       *pt;
    const u8            *t_v;
    _Atomic uint32_t     next_ti __attribute__((aligned(64)));
    int                  phase; // 0 = count, 1 = scatter
} P2BuildTilesArg;

static void p2_build_tiles_worker(int tid, int nth, void *varg) {
    (void)tid; (void)nth;
    P2BuildTilesArg *arg = (P2BuildTilesArg *)varg;
    const FastCliEngine *ctx = arg->ctx;
    P2TargetTiles *pt        = arg->pt;
    const u8 *t_v            = arg->t_v;
    const uint32_t n_tiles   = pt->n_t_tiles;
    const uint32_t t_rel_bits = pt->t_rel_bits;
    const uint32_t t_tile_bp = pt->t_tile_bp;
    const uint32_t t_len     = pt->t_len;
    const uint32_t ry_buckets = pt->ry_buckets;
    const uint32_t ry_stride = ry_buckets + 1u;
    const uint32_t step      = pt->step;

    uint64_t *tmp_pack = (uint64_t *)cli_alloc64((size_t)(t_tile_bp + 64u) * sizeof(uint64_t));
    uint32_t *ry_cur   = (uint32_t *)cli_alloc64((size_t)(ry_buckets + 16u) * sizeof(uint32_t));

    if (arg->phase == 0) {
        for (;;) {
            uint32_t ti = atomic_fetch_add_explicit(&arg->next_ti, 1u, memory_order_relaxed);
            if (ti >= n_tiles) break;
            uint32_t t_beg = ti << t_rel_bits;
            uint32_t t_end = (t_beg + t_tile_bp < t_len) ? (t_beg + t_tile_bp) : t_len;
            uint32_t *off_arr = pt->tile_ry_off + (size_t)ti * ry_stride;
            (void)cli_extract_seeds_range(ctx, t_v, t_beg, t_end, 0u, step, tmp_pack, off_arr);
            off_arr[ry_buckets] = 0u;
        }
    } else {
        for (;;) {
            uint32_t ti = atomic_fetch_add_explicit(&arg->next_ti, 1u, memory_order_relaxed);
            if (ti >= n_tiles) break;
            uint32_t t_beg = ti << t_rel_bits;
            uint32_t t_end = (t_beg + t_tile_bp < t_len) ? (t_beg + t_tile_bp) : t_len;
            uint32_t n = cli_extract_seeds_range(ctx, t_v, t_beg, t_end, 0u, step, tmp_pack, ry_cur);
            const uint32_t *off_arr = pt->tile_ry_off + (size_t)ti * ry_stride;
            memcpy(ry_cur, off_arr, (size_t)ry_buckets * sizeof(uint32_t));
            uint16_t * restrict t_ag   = pt->t_ag;
            uint32_t * restrict t_pos1 = pt->t_pos1;
            for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
                uint64_t pk  = tmp_pack[i];
                uint32_t ry  = (uint32_t)((pk >> 15) & 0x7FFFu);
                uint16_t ag  = (uint16_t)(pk & 0x7FFFu);
                uint32_t pos1 = (uint32_t)(pk >> 30);
                uint32_t dst = ry_cur[ry]++;
                t_ag[dst]    = ag;
                t_pos1[dst]  = pos1;
            }
        }
    }

    free(ry_cur);
    free(tmp_pack);
}

static P2TargetTiles *p2_ensure_target_tiles(FastCliEngine *ctx, const u8 *t_v, uint32_t t_len, int nth) {
    P2TargetTiles *pt = (P2TargetTiles *)ctx->p2_target;
    if (pt && pt->t_len == t_len && pt->seed_len == ctx->seed_len &&
        pt->step == ctx->step && pt->ry_buckets == ctx->ry_buckets && pt->ag_bits == ctx->ag_bits) {
        return pt;
    }
    p2_free_target_tiles(ctx);

    if (ctx->ry_bits > 15u || ctx->ag_bits > 15u || t_len < ctx->seed_len) return NULL;
    uint32_t t_rel_bits = p2_cfg_t_rel_bits();
    uint32_t t_tile_bp  = 1u << t_rel_bits;
    uint32_t n_t_tiles  = (t_len + t_tile_bp - 1u) / t_tile_bp;
    if (n_t_tiles == 0u) return NULL;

    pt = (P2TargetTiles *)calloc(1, sizeof(P2TargetTiles));
    if (!pt) { perror("calloc P2TargetTiles"); exit(1); }
    pt->t_len      = t_len;
    pt->seed_len   = ctx->seed_len;
    pt->step       = ctx->step;
    pt->ry_buckets = ctx->ry_buckets;
    pt->ag_bits    = ctx->ag_bits;
    pt->ag_mask    = (1u << ctx->ag_bits) - 1u;
    pt->with_trans = ctx->with_trans;
    pt->t_rel_bits = t_rel_bits;
    pt->t_tile_bp  = t_tile_bp;
    pt->n_t_tiles  = n_t_tiles;

    uint32_t ry_stride = ctx->ry_buckets + 1u;
    pt->tile_ry_off = (uint32_t *)cli_alloc64((size_t)n_t_tiles * (size_t)ry_stride * sizeof(uint32_t));

    if (nth >= 2 && n_t_tiles >= 2u && t_len >= 65536u) {
        int build_nth = (n_t_tiles < (uint32_t)nth) ? (int)n_t_tiles : nth;
        if (build_nth > CLI_MAX_THREADS) build_nth = CLI_MAX_THREADS;
        P2BuildTilesArg arg;
        arg.ctx = ctx;
        arg.pt  = pt;
        arg.t_v = t_v;
        atomic_store_explicit(&arg.next_ti, 0u, memory_order_relaxed);
        arg.phase = 0;
        cli_pool_parallel_run(p2_build_tiles_worker, &arg, build_nth);

        uint32_t global_off = 0u;
        for (uint32_t ti = 0u; ti < n_t_tiles; ti++) {
            uint32_t *off_arr = pt->tile_ry_off + (size_t)ti * ry_stride;
            uint32_t sum = global_off;
            for (uint32_t b = 0u; b < ctx->ry_buckets; b++) {
                uint32_t c = off_arr[b];
                off_arr[b] = sum;
                sum += c;
            }
            off_arr[ctx->ry_buckets] = sum;
            global_off = sum;
        }
        pt->n_t_seeds = global_off;
        pt->t_ag   = (uint16_t *)cli_alloc64((size_t)(global_off + 64u) * sizeof(uint16_t));
        pt->t_pos1 = (uint32_t *)cli_alloc64((size_t)(global_off + 64u) * sizeof(uint32_t));
        for (uint32_t p = 0u; p < 64u; p++) {
            pt->t_ag[global_off + p]   = 0xFFFFu;
            pt->t_pos1[global_off + p] = 0u;
        }
        if (global_off > 0u) {
            atomic_store_explicit(&arg.next_ti, 0u, memory_order_relaxed);
            arg.phase = 1;
            cli_pool_parallel_run(p2_build_tiles_worker, &arg, build_nth);
        }
    } else {
        uint32_t max_seeds = (t_len / ctx->step) + n_t_tiles * 4u + 64u;
        pt->t_ag   = (uint16_t *)cli_alloc64((size_t)(max_seeds + 64u) * sizeof(uint16_t));
        pt->t_pos1 = (uint32_t *)cli_alloc64((size_t)(max_seeds + 64u) * sizeof(uint32_t));

        uint64_t *tmp_pack = (uint64_t *)cli_alloc64((size_t)(t_tile_bp + 64u) * sizeof(uint64_t));
        uint32_t *ry_cur   = (uint32_t *)cli_alloc64((size_t)(ctx->ry_buckets + 16u) * sizeof(uint32_t));

        uint32_t global_off = 0u;
        for (uint32_t ti = 0u; ti < n_t_tiles; ti++) {
            uint32_t t_beg = ti << t_rel_bits;
            uint32_t t_end = (t_beg + t_tile_bp < t_len) ? (t_beg + t_tile_bp) : t_len;
            uint32_t n = cli_extract_seeds_range(ctx, t_v, t_beg, t_end, 0u, ctx->step, tmp_pack, ry_cur);

            uint32_t *off_arr = pt->tile_ry_off + (size_t)ti * ry_stride;
            uint32_t sum = global_off;
            for (uint32_t b = 0u; b < ctx->ry_buckets; b++) {
                uint32_t c = ry_cur[b];
                off_arr[b] = sum;
                ry_cur[b]  = sum;
                sum += c;
            }
            off_arr[ctx->ry_buckets] = sum;
            global_off = sum;

            for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
                uint64_t pk   = tmp_pack[i];
                uint32_t ry   = (uint32_t)((pk >> 15) & 0x7FFFu);
                uint16_t ag   = (uint16_t)(pk & 0x7FFFu);
                uint32_t pos1 = (uint32_t)(pk >> 30);
                uint32_t dst  = ry_cur[ry]++;
                pt->t_ag[dst]   = ag;
                pt->t_pos1[dst] = pos1;
            }
        }
        pt->n_t_seeds = global_off;
        for (uint32_t p = 0u; p < 64u; p++) {
            pt->t_ag[global_off + p]   = 0xFFFFu;
            pt->t_pos1[global_off + p] = 0u;
        }
        free(tmp_pack);
        free(ry_cur);
    }

    ctx->p2_target = pt;
    return pt;
}

static inline void p2_hspvec_push(P2HspVec *v, uint64_t ord, uint32_t p1, uint32_t p2, uint32_t len, score sim) {
    if (__builtin_expect(v->len >= v->cap, 0)) {
        uint32_t nc = v->cap ? v->cap * 2u : 256u;
        v->data = (P2HspRec *)realloc(v->data, (size_t)nc * sizeof(P2HspRec));
        if (!v->data) { perror("realloc P2HspVec"); exit(1); }
        v->cap = nc;
    }
    v->data[v->len].ord      = ord;
    v->data[v->len].hsp_pos1 = p1;
    v->data[v->len].hsp_pos2 = p2;
    v->data[v->len].hsp_len  = len;
    v->data[v->len].sim      = sim;
    v->len++;
}

static inline void p2_replayvec_push(P2ReplayVec *v, P2ReplayRec r) {
    if (__builtin_expect(v->len >= v->cap, 0)) {
        uint32_t nc = v->cap ? v->cap * 2u : 4096u;
        v->data = (P2ReplayRec *)realloc(v->data, (size_t)nc * sizeof(P2ReplayRec));
        if (!v->data) { perror("realloc P2ReplayVec"); exit(1); }
        v->cap = nc;
    }
    v->data[v->len++] = r;
}

static inline void p2_replayvec_append_n(P2ReplayVec * restrict v, const P2ReplayRec * restrict src, uint32_t n) {
    if (__builtin_expect(v->len + n > v->cap, 0)) {
        uint32_t nc = v->cap ? v->cap * 2u : 4096u;
        while (nc < v->len + n) nc *= 2u;
        v->data = (P2ReplayRec *)realloc(v->data, (size_t)nc * sizeof(P2ReplayRec));
        if (!v->data) { perror("realloc P2ReplayVec append"); exit(1); }
        v->cap = nc;
    }
    memcpy(v->data + v->len, src, (size_t)n * sizeof(P2ReplayRec));
    v->len += n;
}

static inline void p2_wc_push(
    P2WcStaging * restrict wc,
    P2ReplayVec * restrict out_row,
    uint32_t ow,
    P2ReplayRec rec
) {
    uint8_t c = wc->cnt[ow];
    wc->slot[ow][c] = rec;
    if (__builtin_expect((uint32_t)c + 1u == P2_WC_SZ, 0)) {
        p2_replayvec_append_n(&out_row[ow], wc->slot[ow], P2_WC_SZ);
        wc->cnt[ow] = 0u;
    } else {
        wc->cnt[ow] = (uint8_t)(c + 1u);
    }
}

static inline void p2_wc_flush_all(
    P2WcStaging * restrict wc,
    P2ReplayVec * restrict out_row,
    uint32_t nth_p2
) {
    for (uint32_t ow = 0u; ow < nth_p2; ow++) {
        uint8_t c = wc->cnt[ow];
        if (c > 0u) {
            p2_replayvec_append_n(&out_row[ow], wc->slot[ow], (uint32_t)c);
            wc->cnt[ow] = 0u;
        }
    }
}

static int p2_cmp_replay_ord(const void *pa, const void *pb) {
    const P2ReplayRec *a = (const P2ReplayRec *)pa;
    const P2ReplayRec *b = (const P2ReplayRec *)pb;
    uint64_t oa = ((uint64_t)a->key << 32) | (uint64_t)(0xFFFFFFFFu - a->pos1);
    uint64_t ob = ((uint64_t)b->key << 32) | (uint64_t)(0xFFFFFFFFu - b->pos1);
    return (oa < ob) ? -1 : ((oa > ob) ? 1 : 0);
}

static int p2_cmp_hsp_ord(const void *pa, const void *pb) {
    uint64_t a = ((const P2HspRec *)pa)->ord;
    uint64_t b = ((const P2HspRec *)pb)->ord;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static __attribute__((noinline)) void p2_sort_hsp_ord(P2HspRec * restrict a, uint32_t n) {
    if (n <= 1u) return;
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; i++) {
            P2HspRec x = a[i];
            uint32_t j = i;
            while (j > 0u && a[j - 1u].ord > x.ord) {
                a[j] = a[j - 1u];
                j--;
            }
            a[j] = x;
        }
        return;
    }
    struct { uint32_t lo, hi; } stk[64];
    int sp = 0;
    stk[sp].lo = 0u; stk[sp].hi = n - 1u; sp++;
    while (sp > 0) {
        sp--;
        uint32_t lo = stk[sp].lo, hi = stk[sp].hi;
        while (hi - lo > 24u) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (a[mid].ord < a[lo].ord)  { P2HspRec t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
            if (a[hi].ord  < a[lo].ord)  { P2HspRec t = a[lo]; a[lo] = a[hi];  a[hi]  = t; }
            if (a[hi].ord  < a[mid].ord) { P2HspRec t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
            uint64_t piv = a[mid].ord;
            uint32_t i = lo, j = hi;
            for (;;) {
                while (a[i].ord < piv) i++;
                while (a[j].ord > piv) j--;
                if (i >= j) break;
                P2HspRec t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
            if (j - lo < hi - j) {
                if (j + 1u < hi) { stk[sp].lo = j + 1u; stk[sp].hi = hi; sp++; }
                hi = j;
            } else {
                if (lo < j) { stk[sp].lo = lo; stk[sp].hi = j; sp++; }
                lo = j + 1u;
            }
        }
        for (uint32_t i = lo + 1u; i <= hi; i++) {
            P2HspRec x = a[i];
            uint32_t j = i;
            while (j > lo && a[j - 1u].ord > x.ord) {
                a[j] = a[j - 1u];
                j--;
            }
            a[j] = x;
        }
    }
}

// Fast fused 11-bit LSD radix sort on `key` ascending, followed by descending `pos1` tie-fix on duplicate keys.
static __attribute__((noinline)) P2ReplayRec *p2_sort_replay_ord(
    P2ReplayRec * restrict a,
    P2ReplayRec * restrict b,
    uint32_t n,
    uint32_t max_key
) {
    if (n <= 64u) {
        for (uint32_t i = 1u; i < n; i++) {
            P2ReplayRec x = a[i];
            uint64_t ox = ((uint64_t)x.key << 32) | (uint64_t)(0xFFFFFFFFu - x.pos1);
            uint32_t j = i;
            while (j > 0u) {
                uint64_t oj = ((uint64_t)a[j - 1u].key << 32) | (uint64_t)(0xFFFFFFFFu - a[j - 1u].pos1);
                if (oj <= ox) break;
                a[j] = a[j - 1u];
                j--;
            }
            a[j] = x;
        }
        return a;
    }

    if (__builtin_expect(max_key < (1u << 20), 1)) {
        uint32_t cnt0[1024];
        uint32_t cnt1[1024];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 0x3FFu]++;
            cnt1[(k >> 10) & 0x3FFu]++;
        }
        uint32_t s0 = 0u, s1 = 0u;
        for (uint32_t i = 0u; i < 1024u; i++) {
            uint32_t c0 = cnt0[i]; cnt0[i] = s0; s0 += c0;
            uint32_t c1 = cnt1[i]; cnt1[i] = s1; s1 += c1;
        }
        for (uint32_t i = 0u; i < n; i++) {
            b[cnt0[a[i].key & 0x3FFu]++] = a[i];
        }
        for (uint32_t i = 0u; i < n; i++) {
            a[cnt1[(b[i].key >> 10) & 0x3FFu]++] = b[i];
        }
        for (uint32_t i = 0u; i + 1u < n; ) {
            if (__builtin_expect(a[i].key == a[i + 1u].key, 0)) {
                uint32_t k = a[i].key;
                uint32_t j = i + 2u;
                while (j < n && a[j].key == k) j++;
                for (uint32_t p = i + 1u; p < j; p++) {
                    P2ReplayRec x = a[p];
                    uint32_t q = p;
                    while (q > i && a[q - 1u].pos1 < x.pos1) {
                        a[q] = a[q - 1u];
                        q--;
                    }
                    a[q] = x;
                }
                i = j;
            } else {
                i++;
            }
        }
        return a;
    }

    uint32_t cnt0[2048];
    uint32_t cnt1[2048];
    memset(cnt0, 0, sizeof(cnt0));
    memset(cnt1, 0, sizeof(cnt1));

    const int need_p2 = (max_key >= (1u << 22)) ? 1 : 0;
    uint32_t cnt2[1024];
    if (__builtin_expect(need_p2, 0)) memset(cnt2, 0, sizeof(cnt2));

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t k = a[i].key;
        cnt0[k & 0x7FFu]++;
        cnt1[(k >> 11) & 0x7FFu]++;
        if (__builtin_expect(need_p2, 0)) cnt2[(k >> 22) & 0x3FFu]++;
    }

    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
    for (uint32_t i = 0u; i < 2048u; i++) {
        uint32_t c0 = cnt0[i]; cnt0[i] = s0; s0 += c0;
        uint32_t c1 = cnt1[i]; cnt1[i] = s1; s1 += c1;
    }
    if (__builtin_expect(need_p2, 0)) {
        for (uint32_t i = 0u; i < 1024u; i++) {
            uint32_t c2 = cnt2[i]; cnt2[i] = s2; s2 += c2;
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        b[cnt0[a[i].key & 0x7FFu]++] = a[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        a[cnt1[(b[i].key >> 11) & 0x7FFu]++] = b[i];
    }
    P2ReplayRec *out = a;
    if (__builtin_expect(need_p2, 0)) {
        for (uint32_t i = 0u; i < n; i++) {
            b[cnt2[(a[i].key >> 22) & 0x3FFu]++] = a[i];
        }
        out = b;
    }

    // Tie-break equal keys in strictly descending pos1 order
    for (uint32_t i = 0u; i + 1u < n; ) {
        if (__builtin_expect(out[i].key == out[i + 1u].key, 0)) {
            uint32_t k = out[i].key;
            uint32_t j = i + 2u;
            while (j < n && out[j].key == k) j++;
            for (uint32_t p = i + 1u; p < j; p++) {
                P2ReplayRec x = out[p];
                uint32_t q = p;
                while (q > i && out[q - 1u].pos1 < x.pos1) {
                    out[q] = out[q - 1u];
                    q--;
                }
                out[q] = x;
            }
            i = j;
        } else {
            i++;
        }
    }
    return out;
}

// Grid stores 2 bits per (hDiag, bin) packed 32 bins per uint64_t:
//   bits [0..31]  = seen1 (at least 1 hit in bin)
//   bits [32..63] = seen2 (at least 2 hits in bin)
static inline void p2_grid_mark_sh(uint64_t * restrict grid, uint32_t grid_shift, uint32_t stride_words, uint32_t hDiag, uint32_t bin) {
    uint32_t w   = bin >> 5;
    uint32_t bit = bin & 31u;
    size_t row   = (grid_shift < 32u) ? ((size_t)hDiag << grid_shift) : ((size_t)hDiag * stride_words);
    uint64_t *cell = &grid[row + w];
    uint64_t m1 = 1ULL << bit;
    uint64_t v  = *cell;
    *cell = v | m1 | ((v & m1) << 32);
}

static inline void p2_grid_mark(uint64_t * restrict grid, uint32_t stride_words, uint32_t hDiag, uint32_t bin) {
    uint32_t w   = bin >> 5;
    uint32_t bit = bin & 31u;
    uint64_t *cell = &grid[(size_t)hDiag * stride_words + w];
    uint64_t m1 = 1ULL << bit;
    uint64_t v  = *cell;
    *cell = v | m1 | ((v & m1) << 32);
}

static inline void p2_grid_mark_atomic(uint64_t * restrict grid, uint32_t stride_words, uint32_t hDiag, uint32_t bin) {
    uint32_t w   = bin >> 5;
    uint32_t bit = bin & 31u;
    _Atomic uint64_t *cell = (_Atomic uint64_t *)(&grid[(size_t)hDiag * stride_words + w]);
    uint64_t m1  = 1ULL << bit;
    uint64_t cur = atomic_load_explicit(cell, memory_order_relaxed);
    if (__builtin_expect((cur & (m1 << 32)) != 0ULL, 0)) return;
    uint64_t want_m = (cur & m1) ? (m1 << 32) : m1;
    uint64_t old = atomic_fetch_or_explicit(cell, want_m, memory_order_relaxed);
    if (__builtin_expect((old & m1) != 0ULL && (old & (m1 << 32)) == 0ULL && want_m == m1, 0)) {
        atomic_fetch_or_explicit(cell, (m1 << 32), memory_order_relaxed);
    }
}

static inline int p2_grid_has_neighbor_fast(
    const uint64_t * restrict row, uint32_t b, uint32_t n_bins
) {
    uint32_t w   = b >> 5;
    uint32_t sub = b & 31u;
    uint64_t w0  = row[w];
    if (__builtin_expect((sub - 1u) < 30u, 1)) {
        return (w0 & ((1ULL << (32u + sub)) | (5ULL << (sub - 1u)))) != 0ULL;
    }
    if ((w0 >> (sub + 32u)) & 1ULL) return 1;
    if (sub == 0u) {
        if ((w0 & 2ULL) != 0ULL) return 1;
        if (b > 0u && ((row[w - 1u] >> 31) & 1ULL)) return 1;
    } else {
        if (((w0 >> 30) & 1ULL) != 0ULL) return 1;
        if (b + 1u < n_bins && (row[w + 1u] & 1ULL)) return 1;
    }
    return 0;
}

static inline int p2_grid_has_neighbor(
    const uint64_t * restrict grid, uint32_t stride_words,
    uint32_t hDiag, uint32_t b, uint32_t n_bins
) {
    const uint64_t *row = &grid[(size_t)hDiag * stride_words];
    return p2_grid_has_neighbor_fast(row, b, n_bins);
}

static inline int p2_grid_bin_seen1(
    const uint64_t * restrict grid, uint32_t stride_words,
    uint32_t hDiag, uint32_t b
) {
    return (int)((grid[(size_t)hDiag * stride_words + (b >> 5)] >> (b & 31u)) & 1ULL);
}

static inline int p2_grid_bin_seen2(
    const uint64_t * restrict grid, uint32_t stride_words,
    uint32_t hDiag, uint32_t b
) {
    return (int)((grid[(size_t)hDiag * stride_words + (b >> 5)] >> ((b & 31u) + 32u)) & 1ULL);
}

static __attribute__((noinline)) void p2_eval_unclipped_hit_st(
    const FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    const hitprocinfo *hp,
    uint32_t *out_right_scanned,
    score    *out_right_score,
    int      *out_is_cand
) {
    const score xDrop      = hp->xDrop;
    const score hsp_s      = hp->hspThreshold.s;
    const scorerow *raw_sub = hp->scoring->sub;
    const int32_t diag     = (int32_t)pos1 - (int32_t)pos2;
    const int64_t rlim     = (int64_t)q_len + (int64_t)diag;
    const uint32_t stop_r  = ((int64_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
    const uint32_t max_r   = stop_r - pos1;
    const uint32_t unclip_stop_l = (diag > 0) ? (uint32_t)diag : 0u;
    const uint32_t unclip_max_l  = pos1 - unclip_stop_l;
    const int use_cls      = (t_cls != NULL && q_cls != NULL && ctx->xdrop16_safe);
    const int has_sent     = (ctx->t_has_sent | ctx->q_has_sent);

    score rightScore = 0, rrun = 0;
    uint32_t sc = 0u;
    if (use_cls) {
        const int16_t *msub64 = ctx->msub64;
        while (sc < max_r && rrun >= rightScore - xDrop) {
            int16_t sv16 = msub64[cli_tcls4_scalar(t_cls, pos1 + sc) | q_cls[pos2 + sc]];
            score sv = (has_sent && sv16 > 16384) ? raw_sub[t_v[pos1 + sc]][q_v[pos2 + sc]] : (score)sv16;
            rrun += sv;
            sc++;
            if (rrun > rightScore) rightScore = rrun;
        }
    } else {
        while (sc < max_r && rrun >= rightScore - xDrop) {
            rrun += raw_sub[t_v[pos1 + sc]][q_v[pos2 + sc]];
            sc++;
            if (rrun > rightScore) rightScore = rrun;
        }
    }
    *out_right_scanned = sc;
    *out_right_score   = rightScore;

    score need_left = hsp_s - rightScore;
    if (need_left <= 0) {
        *out_is_cand = 1;
        return;
    }
    if ((int64_t)unclip_max_l * (int64_t)ctx->max_sub < (int64_t)need_left) {
        *out_is_cand = 0;
        return;
    }

    score lrun = 0, lbest = 0;
    if (use_cls) {
        const int16_t *msub64 = ctx->msub64;
        for (uint32_t lsc = 0u; lsc < unclip_max_l && lrun >= lbest - xDrop; lsc++) {
            int16_t sv16 = msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - lsc) | q_cls[pos2 - 1u - lsc]];
            score sv = (has_sent && sv16 > 16384) ? raw_sub[t_v[pos1 - 1u - lsc]][q_v[pos2 - 1u - lsc]] : (score)sv16;
            lrun += sv;
            if (lrun > lbest) {
                lbest = lrun;
                if (lbest >= need_left) {
                    *out_is_cand = 1;
                    return;
                }
            }
        }
    } else {
        for (uint32_t lsc = 0u; lsc < unclip_max_l && lrun >= lbest - xDrop; lsc++) {
            lrun += raw_sub[t_v[pos1 - 1u - lsc]][q_v[pos2 - 1u - lsc]];
            if (lrun > lbest) {
                lbest = lrun;
                if (lbest >= need_left) {
                    *out_is_cand = 1;
                    return;
                }
            }
        }
    }
    *out_is_cand = 0;
}

#if defined(__AVX512BW__)
static inline __attribute__((always_inline)) void p2_eval_unclipped_avx512_preloaded(
    const FastCliEngine * restrict ctx,
    const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    uint32_t p1_odd, uint32_t max_r, uint32_t unclip_max_l,
    score xDrop, score hsp_s, int32_t max_sub,
    int xdrop8_safe,
    const int16_t * restrict msub64,
    __m512i v_even, __m512i v_odd, __m256i vr8,
    __m512i v_sub_lo, __m512i v_sub_hi,
    __m512i v_idx_c02, __m512i v_idx_c1, __m512i v_rev32,
    __m512i v_nib_0f, __m512i v_nib_38, __m512i v_zero,
    __m512i v_xdrop16, __m512i v_neg_xdrop16,
    CLI_P15_PARAMS
    int defer_right_vm, int pre_vr, score pre_need_lb, int32_t pre_lscore64, int32_t pre_lrel64,
    uint32_t * restrict out_right_scanned,
    int      * restrict out_is_cand
) {
    (void)ctx; (void)t_len; (void)q_len;
        score rightScore = 0;
        uint32_t rightScanned = 0u;
        int32_t rel0 = 0;
        int r_done32 = 0;

        {
            __m512i v_p = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));
            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));

            uint32_t early_drop0 = 0u;
            if (defer_right_vm) {
                uint32_t pos_mask     = (uint32_t)_mm512_cmpgt_epi16_mask(v_p, v_zero);
                uint32_t drop0        = (uint32_t)_mm512_cmplt_epi16_mask(v_p, v_neg_xdrop16);
                uint32_t pre_pos_mask = (~pos_mask) & (pos_mask - 1u);
                early_drop0           = drop0 & pre_pos_mask;
            }

            if (defer_right_vm && __builtin_expect(early_drop0 != 0u, 1)) {
                rightScanned = (uint32_t)__builtin_ctz(early_drop0) + 1u;
                rightScore   = 0;
                r_done32     = 1;
            } else {
                __m512i v_m = _mm512_max_epi16(v_p, v_zero);
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));

                __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_subs_epi16(v_m, v_xdrop16));
                if (__builtin_expect(dropped != 0u, 1)) {
                    int stop_k = __builtin_ctz((uint32_t)dropped);
                    rightScanned = (uint32_t)stop_k + 1u;
                    __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)stop_k), v_m);
                    rightScore = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
                    r_done32 = 1;
                } else {
                    int16_t m31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_m, 3), 7);
                    int16_t p31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_p, 3), 7);
                    rightScore = (score)m31;
                    rel0 = (int32_t)p31 - (int32_t)m31;
                }
            }
        }

        if (__builtin_expect(!r_done32, 0)) {
            uint32_t sc = 32u;
            while (sc + 32u <= max_r) {
                __m256i vr2 = _mm256_or_si256(cli_load_tcls32_4b(t_cls, pos1 + sc, v_nib_0f, v_nib_38),
                                              _mm256_loadu_si256((const __m256i *)(q_cls + pos2 + sc)));
                __m512i vp2 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr2), v_sub_hi);
                vp2 = _mm512_adds_epi16(vp2, _mm512_bslli_epi128(vp2, 2));
                vp2 = _mm512_adds_epi16(vp2, _mm512_bslli_epi128(vp2, 4));
                vp2 = _mm512_adds_epi16(vp2, _mm512_bslli_epi128(vp2, 8));
                vp2 = _mm512_adds_epi16(vp2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vp2));
                vp2 = _mm512_adds_epi16(vp2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vp2));
                vp2 = _mm512_adds_epi16(vp2, _mm512_set1_epi16((int16_t)rel0));

                __m512i vm2 = _mm512_max_epi16(vp2, v_zero);
                vm2 = _mm512_max_epi16(vm2, _mm512_bslli_epi128(vm2, 2));
                vm2 = _mm512_max_epi16(vm2, _mm512_bslli_epi128(vm2, 4));
                vm2 = _mm512_max_epi16(vm2, _mm512_bslli_epi128(vm2, 8));
                vm2 = _mm512_max_epi16(vm2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vm2));
                vm2 = _mm512_max_epi16(vm2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vm2));

                __mmask32 dr2 = _mm512_cmplt_epi16_mask(vp2, _mm512_subs_epi16(vm2, v_xdrop16));
                if (dr2 != 0u) {
                    int sk = __builtin_ctz((uint32_t)dr2);
                    __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)sk), vm2);
                    rightScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
                    rightScanned = sc + (uint32_t)sk + 1u;
                    goto p2_r_done;
                }
                int16_t mb2  = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vm2, 3), 7);
                int16_t p31b = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vp2, 3), 7);
                rightScore += (score)mb2;
                rel0 = (int32_t)p31b - (int32_t)mb2;
                sc += 32u;
            }
            {
                score runScore = rightScore + rel0;
                while (sc < max_r && runScore >= rightScore - xDrop) {
                    runScore += msub64[cli_tcls4_scalar(t_cls, pos1 + sc) | q_cls[pos2 + sc]];
                    sc++;
                    if (runScore > rightScore) rightScore = runScore;
                }
                rightScanned = sc;
            }
            p2_r_done:;
        }

        *out_right_scanned = rightScanned;
        score need_left = hsp_s - rightScore;
        if (__builtin_expect(need_left <= 0, 0)) {
            *out_is_cand = 1;
            return;
        }

        score leftScore = 0;
        int32_t lrel    = 0;
        __m256i vl0_8, vl1_8;
        if (__builtin_expect(xdrop8_safe != 0, 1)) {
            if (pre_vr == 2) {
                if (__builtin_expect((score)pre_lscore64 >= need_left, 0)) { *out_is_cand = 1; return; }
                leftScore = (score)pre_lscore64;
                lrel      = pre_lrel64;
                goto p2_left_past_64;
            }
            if (pre_vr == 1 && need_left == pre_need_lb) { *out_is_cand = 1; return; }
            __m512i vl64_pre = v_zero;
            int32_t lscore64 = 0, lrel64 = 0;
#if defined(RC_DEBUG_VERIFY_LEFT_UB) && RC_DEBUG_VERIFY_LEFT_UB
            int32_t dbg_ub = 0; int dbg_stage = 0;
            int vr = cli_vnni_left64_exact4_from_eo(
                v_even, v_odd, p1_odd, q_cls, pos2, v_zero,
                CLI_P15_ARGS (xdrop8_safe == 2), max_sub, need_left,
                &lscore64, &lrel64, &vl64_pre, &dbg_ub, &dbg_stage);
#else
            int vr = cli_vnni_left64_exact4_from_eo(
                v_even, v_odd, p1_odd, q_cls, pos2, v_zero,
                CLI_P15_ARGS (xdrop8_safe == 2), max_sub, need_left,
                &lscore64, &lrel64, &vl64_pre);
#endif
            if (__builtin_expect(vr == 0, 1)) { *out_is_cand = 0; return; }
            if (__builtin_expect(vr == 1, 0)) { *out_is_cand = 1; return; }
            if (__builtin_expect(vr == 2, 0)) {
                leftScore = (score)lscore64;
                lrel      = lrel64;
                goto p2_left_past_64;
            }
            vl0_8 = _mm512_extracti64x4_epi64(vl64_pre, 1);
            vl1_8 = _mm512_castsi512_si256(vl64_pre);
            goto p2_left_int16;
        }
        {
            __m512i vl64_fb = _mm512_or_si512(cli_unpack_eo_l64(v_even, v_odd, p1_odd),
                                              _mm512_loadu_si512((const void *)(q_cls + pos2 - 64u)));
            vl0_8 = _mm512_extracti64x4_epi64(vl64_fb, 1);
            vl1_8 = _mm512_castsi512_si256(vl64_fb);
        }

    p2_left_int16:;
        {
            __m512i v_l0  = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl0_8), v_sub_hi);
            {
                uint32_t hs32 = (uint32_t)_mm512_cmplt_epi16_mask(v_l0, v_neg_xdrop16);
                if (hs32 != 0u) {
                    uint32_t u_stop = (uint32_t)__builtin_clz(hs32);
                    if (__builtin_expect((int64_t)u_stop * (int64_t)max_sub < (int64_t)need_left, 1)) {
                        *out_is_cand = 0;
                        return;
                    }
                }
            }
            __m512i v_lp0 = _mm512_permutexvar_epi16(v_rev32, v_l0);
            v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 2));
            v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 4));
            v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_bslli_epi128(v_lp0, 8));
            v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lp0));
            v_lp0 = _mm512_adds_epi16(v_lp0, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lp0));

            __m512i v_lm0 = _mm512_max_epi16(v_lp0, v_zero);
            v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 2));
            v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 4));
            v_lm0 = _mm512_max_epi16(v_lm0, _mm512_bslli_epi128(v_lm0, 8));
            v_lm0 = _mm512_max_epi16(v_lm0, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lm0));
            v_lm0 = _mm512_max_epi16(v_lm0, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lm0));

            __mmask32 ldr0 = _mm512_cmplt_epi16_mask(v_lp0, _mm512_subs_epi16(v_lm0, v_xdrop16));
            if (ldr0 != 0u) {
                int lk0 = __builtin_ctz((uint32_t)ldr0);
                __m512i v_lmb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk0), v_lm0);
                leftScore = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb), 0);
                *out_is_cand = (leftScore >= need_left) ? 1 : 0;
                return;
            }
            int16_t lm31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lm0, 3), 7);
            if (__builtin_expect((score)lm31 >= need_left, 0)) { *out_is_cand = 1; return; }
            int16_t lp31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lp0, 3), 7);
            lrel = (int32_t)lp31 - (int32_t)lm31;
            leftScore = (score)lm31;

            __m512i v_l1  = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl1_8), v_sub_hi);
            {
                uint32_t hs32_1 = (uint32_t)_mm512_cmplt_epi16_mask(v_l1, v_neg_xdrop16);
                if (hs32_1 != 0u) {
                    uint32_t u1 = (uint32_t)__builtin_clz(hs32_1);
                    if (__builtin_expect((int64_t)lm31 + (int64_t)lrel + (int64_t)u1 * (int64_t)max_sub < (int64_t)need_left, 1)) {
                        *out_is_cand = 0;
                        return;
                    }
                }
            }
            __m512i v_lp1 = _mm512_permutexvar_epi16(v_rev32, v_l1);
            v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 2));
            v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 4));
            v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_bslli_epi128(v_lp1, 8));
            v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lp1));
            v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lp1));
            v_lp1 = _mm512_adds_epi16(v_lp1, _mm512_set1_epi16((int16_t)lrel));

            __m512i v_lm1 = _mm512_max_epi16(v_lp1, v_zero);
            v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 2));
            v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 4));
            v_lm1 = _mm512_max_epi16(v_lm1, _mm512_bslli_epi128(v_lm1, 8));
            v_lm1 = _mm512_max_epi16(v_lm1, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_lm1));
            v_lm1 = _mm512_max_epi16(v_lm1, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_lm1));

            __mmask32 ldr1 = _mm512_cmplt_epi16_mask(v_lp1, _mm512_subs_epi16(v_lm1, v_xdrop16));
            if (ldr1 != 0u) {
                int lk1 = __builtin_ctz((uint32_t)ldr1);
                __m512i v_lmb1 = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk1), v_lm1);
                leftScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb1), 0);
                *out_is_cand = (leftScore >= need_left) ? 1 : 0;
                return;
            }
            int16_t lm63 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lm1, 3), 7);
            leftScore += (score)lm63;
            if (__builtin_expect(leftScore >= need_left, 0)) { *out_is_cand = 1; return; }
            int16_t lp63 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_lp1, 3), 7);
            lrel = (int32_t)lp63 - (int32_t)lm63;
        }

    p2_left_past_64:;
        uint32_t sc = 64u;
        while (sc + 32u <= unclip_max_l) {
            __m256i vl8  = _mm256_or_si256(cli_load_tcls32_4b(t_cls, pos1 - sc - 32u, v_nib_0f, v_nib_38),
                                           _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - sc - 32u)));
            __m512i v_sc = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl8), v_sub_hi);
            __m512i vlp2 = _mm512_permutexvar_epi16(v_rev32, v_sc);
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_bslli_epi128(vlp2, 2));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_bslli_epi128(vlp2, 4));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_bslli_epi128(vlp2, 8));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vlp2));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vlp2));
            vlp2 = _mm512_adds_epi16(vlp2, _mm512_set1_epi16((int16_t)lrel));

            __m512i vlm2 = _mm512_max_epi16(vlp2, v_zero);
            vlm2 = _mm512_max_epi16(vlm2, _mm512_bslli_epi128(vlm2, 2));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_bslli_epi128(vlm2, 4));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_bslli_epi128(vlm2, 8));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, vlm2));
            vlm2 = _mm512_max_epi16(vlm2, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  vlm2));

            __mmask32 ldr2 = _mm512_cmplt_epi16_mask(vlp2, _mm512_subs_epi16(vlm2, v_xdrop16));
            if (ldr2 != 0u) {
                int lk2 = __builtin_ctz((uint32_t)ldr2);
                __m512i v_lmb2 = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)lk2), vlm2);
                leftScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_lmb2), 0);
                *out_is_cand = (leftScore >= need_left) ? 1 : 0;
                return;
            }
            int16_t lmb = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vlm2, 3), 7);
            int16_t lp2 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vlp2, 3), 7);
            leftScore += (score)lmb;
            if (leftScore >= need_left) { *out_is_cand = 1; return; }
            lrel = (int32_t)lp2 - (int32_t)lmb;
            sc += 32u;
        }
        if (sc < unclip_max_l) {
            score runS = leftScore + lrel;
            while (sc < unclip_max_l && runS >= leftScore - xDrop) {
                runS += msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - sc) | q_cls[pos2 - 1u - sc]];
                sc++;
                if (runS > leftScore) {
                    leftScore = runS;
                    if (leftScore >= need_left) { *out_is_cand = 1; return; }
                }
            }
        }
        *out_is_cand = 0;
        return;
}

static inline __attribute__((always_inline)) void p2_eval_unclipped_avx512(
    const FastCliEngine * restrict ctx,
    const u8 * restrict t_v, const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_v, const u8 * restrict q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    const hitprocinfo * restrict hp,
    score xDrop, score hsp_s, int32_t max_sub,
    int xdrop8_safe, int has_sentinel,
    const int16_t * restrict msub64,
    __m512i v_sub_lo, __m512i v_sub_hi,
    __m512i v_idx_c02, __m512i v_idx_c1, __m512i v_rev32,
    __m512i v_nib_0f, __m512i v_nib_38, __m512i v_zero,
    __m512i v_xdrop16, __m512i v_neg_xdrop16,
    CLI_P15_PARAMS
    uint32_t * restrict out_right_scanned,
    int      * restrict out_is_cand
) {
    const int32_t diag     = (int32_t)pos1 - (int32_t)pos2;
    const int64_t rlim     = (int64_t)q_len + (int64_t)diag;
    const uint32_t stop_r  = ((int64_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
    const uint32_t max_r   = stop_r - pos1;
    const uint32_t unclip_stop_l = (diag > 0) ? (uint32_t)diag : 0u;
    const uint32_t unclip_max_l  = pos1 - unclip_stop_l;

    if (__builtin_expect((max_r >= 32u) & (unclip_max_l >= 64u) & (!has_sentinel) & (t_cls != NULL), 1)) {
        const uint32_t p1_odd = pos1 & 1u;
        __m512i vraw96  = _mm512_loadu_si512((const void *)(t_cls + ((pos1 - 64u) >> 1)));
        __m512i v_even  = _mm512_slli_epi16(_mm512_and_si512(vraw96, v_nib_0f), 3);
        __m512i v_odd   = _mm512_and_si512(_mm512_srli_epi16(vraw96, 1), v_nib_38);
        __m256i vr_t    = cli_unpack_eo_r32(v_even, v_odd, p1_odd);
        __m256i vr8     = _mm256_or_si256(vr_t, _mm256_loadu_si256((const __m256i *)(q_cls + pos2)));
        p2_eval_unclipped_avx512_preloaded(
            ctx, t_cls, t_len, q_cls, q_len, pos1, pos2,
            p1_odd, max_r, unclip_max_l, xDrop, hsp_s, max_sub, xdrop8_safe, msub64,
            v_even, v_odd, vr8,
            v_sub_lo, v_sub_hi, v_idx_c02, v_idx_c1, v_rev32,
            v_nib_0f, v_nib_38, v_zero, v_xdrop16, v_neg_xdrop16,
            CLI_P15_ARGS
            1, -1, 0, 0, 0,
            out_right_scanned, out_is_cand);
        return;
    }

    score rscore_tmp = 0;
    p2_eval_unclipped_hit_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                             pos1, pos2, hp, out_right_scanned, &rscore_tmp, out_is_cand);
}
#endif

// Re-probe a query sub-range [r_beg, r_end) (0-based offsets whose pos2 = i + 1) on bucket `target_hDiag`
// in exact canonical order (pos2 asc, trans_rank asc, pos1 desc), advancing `cur_old` up to `pos2_limit`.
static void p2_reprobe_range_for_hdiag(
    const FastCliEngine *ctx,
    const P2TargetTiles *pt,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    const hitprocinfo *hp,
    int self_mode, uint64_t opp_sum, const seqpartition *q_sp,
    uint32_t r_beg, uint32_t r_end, uint32_t pos2_limit, uint32_t target_hDiag,
    uint32_t *io_cur_old
) {
    if (r_beg >= r_end || r_end < ctx->seed_len) return;

    const uint32_t seed_len   = ctx->seed_len;
    const uint32_t ag_bits    = ctx->ag_bits;
    const uint32_t with_trans = ctx->with_trans;
    const uint64_t mask_ry    = ctx->mask_ry;
    const uint64_t mask_ag    = ctx->mask_ag;
    const uint16_t * restrict r2b = ctx->rank_to_ag_bit;
    const s8 *u2b             = upper_nuc_to_bits;

    uint32_t i = (r_beg >= seed_len - 1u) ? (r_beg - (seed_len - 1u)) : 0u;
    uint64_t w = 0;
    uint32_t run = 0;
    for (; i < r_beg && i < r_end; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0; w = 0; }
        else       { w = (w << 2) | (uint64_t)(uint8_t)b; run++; }
    }

    uint32_t part_ix = 0u;
    uint32_t cur_old = *io_cur_old;
    const score xDrop = hp->xDrop;
    const scorerow *raw_sub = hp->scoring->sub;
    const int use_cls  = (t_cls != NULL && q_cls != NULL && ctx->xdrop16_safe);
    const int has_sent = (ctx->t_has_sent | ctx->q_has_sent);
    const int has_csr  = (ctx->use_csr && ctx->csr_bm != NULL);

    for (; i < r_end; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0; w = 0; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        if (++run < seed_len) continue;
        uint32_t pos2 = i + 1u;
        if (pos2 >= pos2_limit) break;

        uint32_t ry  = (uint32_t)_pext_u64(w, mask_ry);
        uint32_t qag = (uint32_t)_pext_u64(w, mask_ag);
        uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;

        uint32_t n_probes = (with_trans == 1u) ? (1u + ag_bits) : 1u;
        if (has_csr) {
            const uint64_t * restrict bm   = ctx->csr_bm;
            const uint32_t * restrict rnk  = ctx->csr_rank;
            const uint32_t * restrict coff = ctx->csr_off;
            const uint32_t * restrict parr = ctx->pos_arr;
            for (uint32_t pr = 0u; pr < n_probes; pr++) {
                uint32_t key24 = (ry << ag_bits) | ((pr == 0u) ? qag : (qag ^ (uint32_t)r2b[pr - 1u]));
                if (!((bm[key24 >> 6] >> (key24 & 63u)) & 1ULL)) continue;
                uint32_t g = cli_csr_gid(bm, rnk, key24);
                uint32_t tb = coff[g], te = coff[g + 1u];
                if (self_mode != 0) tb = cli_csr_first_lt(parr, tb, te, lim1);
                for (uint32_t x = tb; x < te; x++) {
                    uint32_t pos1 = parr[x];
                    int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
                    uint32_t hd   = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;
                    if (hd != target_hDiag) continue;
                    if (cur_old > pos2 - seed_len) continue;

                    int64_t rlim = (int64_t)q_len + (int64_t)diag;
                    uint32_t stop_r = ((int64_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
                    uint32_t max_r  = stop_r - pos1;
                    score rscore = 0, rrun = 0;
                    uint32_t sc = 0u;
                    if (use_cls) {
                        const int16_t *msub64 = ctx->msub64;
                        while (sc < max_r && rrun >= rscore - xDrop) {
                            int16_t sv16 = msub64[cli_tcls4_scalar(t_cls, pos1 + sc) | q_cls[pos2 + sc]];
                            score sv = (has_sent && sv16 > 16384) ? raw_sub[t_v[pos1 + sc]][q_v[pos2 + sc]] : (score)sv16;
                            rrun += sv;
                            sc++;
                            if (rrun > rscore) rscore = rrun;
                        }
                    } else {
                        while (sc < max_r && rrun >= rscore - xDrop) {
                            rrun += raw_sub[t_v[pos1 + sc]][q_v[pos2 + sc]];
                            sc++;
                            if (rrun > rscore) rscore = rrun;
                        }
                    }
                    uint32_t extent = pos2 + sc;
                    if (extent > cur_old) cur_old = extent;
                }
            }
        } else if (pt != NULL) {
            const uint32_t t_rel_bits = pt->t_rel_bits;
            const uint32_t ry_stride  = pt->ry_buckets + 1u;
            for (uint32_t pr = 0u; pr < n_probes; pr++) {
                uint16_t want_ag = (uint16_t)((pr == 0u) ? qag : (qag ^ (uint32_t)r2b[pr - 1u]));
                for (int32_t ti = (int32_t)pt->n_t_tiles - 1; ti >= 0; ti--) {
                    uint32_t t_beg = (uint32_t)ti << t_rel_bits;
                    if (self_mode != 0 && t_beg >= lim1) continue;
                    const uint32_t *t_ry_off = pt->tile_ry_off + (size_t)ti * ry_stride;
                    uint32_t tb = t_ry_off[ry], te = t_ry_off[ry + 1u];
                    for (uint32_t x = tb; x < te; x++) {
                        if (pt->t_ag[x] != want_ag) continue;
                        uint32_t pos1 = pt->t_pos1[x];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
                        uint32_t hd   = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;
                        if (hd != target_hDiag) continue;
                        if (cur_old > pos2 - seed_len) continue;

                        int64_t rlim = (int64_t)q_len + (int64_t)diag;
                        uint32_t stop_r = ((int64_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
                        uint32_t max_r  = stop_r - pos1;
                        score rscore = 0, rrun = 0;
                        uint32_t sc = 0u;
                        while (sc < max_r && rrun >= rscore - xDrop) {
                            rrun += raw_sub[t_v[pos1 + sc]][q_v[pos2 + sc]];
                            sc++;
                            if (rrun > rscore) rscore = rrun;
                        }
                        uint32_t extent = pos2 + sc;
                        if (extent > cur_old) cur_old = extent;
                    }
                }
            }
        }
    }
    *io_cur_old = cur_old;
}

// Replay a single P2ReplayRec against `diag_tab[hd]` and push surviving HSP to `out_hsps`
static inline void p2_replay_one_record(
    const FastCliEngine *ctx,
    const P2TargetTiles *pt,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    const hitprocinfo *hp,
    int self_mode, uint64_t opp_sum, const seqpartition *q_sp,
    const uint64_t *grid, uint32_t grid_words, const uint32_t *prev_drop_ub,
    uint32_t qs_beg, uint32_t qs_end, uint32_t p2_base,
    uint32_t w_shift, uint32_t w_size, uint32_t n_bins,
    uint32_t ep, uint64_t *diag_tab,
    P2ReplayRec rec, P2HspVec *out_hsps
) {
    const uint32_t seed_len = ctx->seed_len;
    const score xDrop       = hp->xDrop;
    const scorerow *raw_sub = hp->scoring->sub;
    const int use_cls       = (t_cls != NULL && q_cls != NULL && ctx->xdrop16_safe);
    const int has_sent      = (ctx->t_has_sent | ctx->q_has_sent);

    uint32_t pos1 = rec.pos1;
    uint32_t pos2 = p2_base + (rec.key >> 4);
    int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
    uint32_t hd   = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;

    uint64_t entry = diag_tab[hd];
    uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
    if (oldDiagEnd > pos2 - seed_len) return;

    uint32_t extent = pos2 + rec.right_scanned;
    uint32_t newDiagEnd = (extent > oldDiagEnd) ? extent : oldDiagEnd;
    diag_tab[hd] = ((uint64_t)ep << 32) | (uint64_t)newDiagEnd;

    if (!rec.is_cand) return;

    uint32_t cur_old = oldDiagEnd;
    int64_t  sl64    = (int64_t)cur_old + (int64_t)diag;
    uint32_t stop_l_cur = (sl64 > 0) ? (uint32_t)sl64 : 0u;
    uint32_t unclip_stop_l = (diag > 0) ? (uint32_t)diag : 0u;
    if (stop_l_cur < unclip_stop_l) stop_l_cur = unclip_stop_l;

    uint32_t max_l_cur = pos1 - stop_l_cur;
    score lrun = 0, lbest = 0;
    uint32_t lsc = 0u;
    if (use_cls) {
        const int16_t *msub64 = ctx->msub64;
        while (lsc < max_l_cur && lrun >= lbest - xDrop) {
            int16_t sv16 = msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - lsc) | q_cls[pos2 - 1u - lsc]];
            score sv = (has_sent && sv16 > 16384) ? raw_sub[t_v[pos1 - 1u - lsc]][q_v[pos2 - 1u - lsc]] : (score)sv16;
            lrun += sv;
            lsc++;
            if (lrun > lbest) lbest = lrun;
        }
    } else {
        while (lsc < max_l_cur && lrun >= lbest - xDrop) {
            lrun += raw_sub[t_v[pos1 - 1u - lsc]][q_v[pos2 - 1u - lsc]];
            lsc++;
            if (lrun > lbest) lbest = lrun;
        }
    }

    uint32_t l_reach = pos2 - lsc;
    if (l_reach > cur_old) {
        if (l_reach <= prev_drop_ub[hd]) {
            uint32_t r_beg = (l_reach > w_size + 1u) ? (l_reach - w_size - 1u) : (seed_len - 1u);
            if (r_beg < seed_len - 1u) r_beg = seed_len - 1u;
            p2_reprobe_range_for_hdiag(ctx, pt, t_v, t_cls, t_len, q_v, q_cls, q_len, hp,
                                       self_mode, opp_sum, q_sp,
                                       r_beg, qs_beg, pos2, hd, &cur_old);
        }
        uint32_t min_p2 = (l_reach > w_size) ? (l_reach - w_size) : p2_base;
        if (min_p2 < p2_base) min_p2 = p2_base;
        if (pos2 > p2_base + w_size) {
            uint32_t max_p2 = pos2 - w_size;
            uint32_t b_lo = (min_p2 - p2_base) >> w_shift;
            uint32_t b_hi = (max_p2 - p2_base) >> w_shift;
            if (b_hi >= n_bins) b_hi = n_bins - 1u;
            for (uint32_t bc = b_lo; bc <= b_hi; bc++) {
                if (p2_grid_bin_seen1(grid, grid_words, hd, bc) &&
                    !p2_grid_bin_seen2(grid, grid_words, hd, bc)) {
                    uint32_t rb = qs_beg + (bc << w_shift);
                    uint32_t re = rb + w_size;
                    if (re > qs_end) re = qs_end;
                    p2_reprobe_range_for_hdiag(ctx, pt, t_v, t_cls, t_len, q_v, q_cls, q_len, hp,
                                               self_mode, opp_sum, q_sp,
                                               rb, re, pos2, hd, &cur_old);
                }
            }
        }
        if (cur_old > newDiagEnd) {
            diag_tab[hd] = ((uint64_t)ep << 32) | (uint64_t)cur_old;
        }
    }

    int64_t final_sl64 = (int64_t)cur_old + (int64_t)diag;
    uint32_t stop_l_pos = (final_sl64 > 0) ? (uint32_t)final_sl64 : 0u;
    int64_t final_rl64 = (int64_t)q_len + (int64_t)diag;
    uint32_t stop_r_pos = ((int64_t)t_len <= final_rl64) ? t_len : (uint32_t)final_rl64;

    uint32_t hp1, hp2, hln;
    score hsim;
    if (cli_eval_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos,
                               hp, &hp1, &hp2, &hln, &hsim)) {
        uint64_t ord = ((uint64_t)rec.key << 32) | (uint64_t)(0xFFFFFFFFu - pos1);
        p2_hspvec_push(out_hsps, ord, hp1, hp2, hln, hsim);
    }
}

static void p2_search_strand_st(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    int self_mode, uint64_t opp_sum, const seqpartition *q_sp,
    P2HspVec *out_hsps_opt
) {
    if (t_len < ctx->seed_len || q_len < ctx->seed_len) return;
    P2TargetTiles *pt = p2_ensure_target_tiles(ctx, t_v, t_len, 1);
    if (!pt || pt->n_t_seeds == 0u) return;

    cli_reset_diag_hash(ctx);
    const uint32_t ep         = ctx->cur_epoch;
    const uint32_t seed_len   = ctx->seed_len;
    const uint32_t ry_buckets = ctx->ry_buckets;
    const uint32_t ag_bits    = ctx->ag_bits;
    const uint32_t ag_mask    = pt->ag_mask;
    const uint32_t with_trans = ctx->with_trans;
    const uint32_t t_rel_bits = pt->t_rel_bits;
    const uint32_t t_tile_bp  = pt->t_tile_bp;
    const uint32_t n_t_tiles  = pt->n_t_tiles;
    const uint32_t ry_stride  = ry_buckets + 1u;
    const uint32_t q_super_bp = p2_cfg_q_super_bp();
    const uint32_t w_shift    = p2_cfg_w_shift();
    const uint32_t w_size     = 1u << w_shift;
    const uint32_t n_bins_max = (q_super_bp >> w_shift) + 2u;
    const uint32_t grid_words = (n_bins_max + 31u) >> 5;

    uint64_t *grid = (uint64_t *)cli_alloc64((size_t)CLI_DIAG_HASH_SIZE * grid_words * sizeof(uint64_t));
    uint32_t *prev_drop_ub = (uint32_t *)cli_alloc64(CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
    uint32_t *cur_drop_ub  = (uint32_t *)cli_alloc64(CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
    memset(prev_drop_ub, 0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));

    uint64_t *q_pack   = (uint64_t *)cli_alloc64((size_t)(q_super_bp + 64u) * sizeof(uint64_t));
    uint32_t *q_pk32   = (uint32_t *)cli_alloc64((size_t)(q_super_bp + 64u) * sizeof(uint32_t));
    uint32_t *q_ry_off = (uint32_t *)cli_alloc64((size_t)(ry_buckets + 16u) * sizeof(uint32_t));
    uint32_t *q_ry_cur = (uint32_t *)cli_alloc64((size_t)(ry_buckets + 16u) * sizeof(uint32_t));

    uint32_t *ag_head32 = (uint32_t *)cli_alloc64((size_t)ctx->ag_space * sizeof(uint32_t));
    memset(ag_head32, 0xFF, (size_t)ctx->ag_space * sizeof(uint32_t));
    uint32_t  ag_next_cap = 4096u;
    uint32_t *ag_next32   = (uint32_t *)cli_alloc64((size_t)ag_next_cap * sizeof(uint32_t));

    P2ReplayVec replay_vec = { NULL, 0u, 0u };
    P2HspVec    super_hsps = { NULL, 0u, 0u };

    for (uint32_t qs_beg = seed_len - 1u; qs_beg < q_len; ) {
        uint32_t qs_end  = (qs_beg + q_super_bp < q_len) ? (qs_beg + q_super_bp) : q_len;
        uint32_t p2_base = qs_beg + 1u;
        uint32_t n_bins  = ((qs_end - p2_base) >> w_shift) + 1u;

        uint32_t n_q = cli_extract_seeds_range(ctx, q_v, qs_beg, qs_end, p2_base, 1u, q_pack, q_ry_cur);
        if (n_q == 0u) {
            qs_beg = qs_end;
            continue;
        }
        cli_scatter_pk32(q_pack, n_q, ry_buckets, ag_bits, q_ry_off, q_ry_cur, q_pk32);

        memset(grid,        0, (size_t)CLI_DIAG_HASH_SIZE * grid_words * sizeof(uint64_t));
        memset(cur_drop_ub, 0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
        replay_vec.len = 0u;
        super_hsps.len = 0u;

        uint32_t tile_max_lim1 = cli_tile_max_lim1(qs_beg, qs_end, self_mode, opp_sum, seed_len, q_sp);

        // Pass 1a: Lightweight cross-T_block (hDiag, pos2/W) occupancy grid
        for (uint32_t ti = 0u; ti < n_t_tiles; ti++) {
            uint32_t t_beg = ti << t_rel_bits;
            if (self_mode != 0 && t_beg >= tile_max_lim1) break;
            const uint32_t *t_ry_off = pt->tile_ry_off + (size_t)ti * ry_stride;
            uint32_t part_ix = 0u;

            for (uint32_t ry = 0u; ry < ry_buckets; ry++) {
                uint32_t tb = t_ry_off[ry], te = t_ry_off[ry + 1u];
                uint32_t qb = q_ry_off[ry], qe = q_ry_off[ry + 1u];
                if (tb == te || qb == qe) continue;
                uint32_t tn = te - tb;

                if (tn <= 64u) {
                    for (uint32_t qi = qb; qi < qe; qi++) {
                        uint32_t qpk  = q_pk32[qi];
                        uint32_t qag  = qpk & ag_mask;
                        uint32_t rel2 = qpk >> ag_bits;
                        uint32_t pos2 = p2_base + rel2;
                        uint32_t b    = rel2 >> w_shift;
                        uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                        for (uint32_t x = tb; x < te; x++) {
                            uint32_t tag = (uint32_t)pt->t_ag[x];
                            uint32_t xv  = tag ^ qag;
                            int match = (with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
                            if (!match) continue;
                            uint32_t pos1 = pt->t_pos1[x];
                            if (self_mode != 0 && pos1 >= lim1) continue;
                            uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            p2_grid_mark(grid, grid_words, hd, b);
                        }
                    }
                } else {
                    if (tn > ag_next_cap) {
                        uint32_t nc = cli_next_pow2(tn);
                        free(ag_next32);
                        ag_next32 = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                        ag_next_cap = nc;
                    }
                    for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                        uint32_t tag = pt->t_ag[tb + (uint32_t)k];
                        ag_next32[k] = ag_head32[tag];
                        ag_head32[tag] = (uint32_t)k;
                    }
                    for (uint32_t qi = qb; qi < qe; qi++) {
                        uint32_t qpk  = q_pk32[qi];
                        uint32_t qag  = qpk & ag_mask;
                        uint32_t rel2 = qpk >> ag_bits;
                        uint32_t pos2 = p2_base + rel2;
                        uint32_t b    = rel2 >> w_shift;
                        uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                        uint32_t n_pr = (with_trans == 1u) ? (1u + ag_bits) : 1u;
                        for (uint32_t pr = 0u; pr < n_pr; pr++) {
                            uint32_t tag = (pr == 0u) ? qag : (qag ^ (uint32_t)ctx->rank_to_ag_bit[pr - 1u]);
                            for (uint32_t idx = ag_head32[tag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                                uint32_t pos1 = pt->t_pos1[tb + idx];
                                if (self_mode != 0 && pos1 >= lim1) continue;
                                uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                                p2_grid_mark(grid, grid_words, hd, b);
                            }
                        }
                    }
                    for (uint32_t k = 0u; k < tn; k++) {
                        ag_head32[pt->t_ag[tb + k]] = UINT32_MAX;
                    }
                }
            }
        }

        // Pass 1b: 2D-tiled evaluation + sparse emission
        for (uint32_t ti = 0u; ti < n_t_tiles; ti++) {
            uint32_t t_beg = ti << t_rel_bits;
            if (self_mode != 0 && t_beg >= tile_max_lim1) break;
            const uint32_t *t_ry_off = pt->tile_ry_off + (size_t)ti * ry_stride;
            uint32_t part_ix = 0u;

            for (uint32_t ry = 0u; ry < ry_buckets; ry++) {
                uint32_t tb = t_ry_off[ry], te = t_ry_off[ry + 1u];
                uint32_t qb = q_ry_off[ry], qe = q_ry_off[ry + 1u];
                if (tb == te || qb == qe) continue;
                uint32_t tn = te - tb;

                if (tn <= 64u) {
                    for (uint32_t qi = qb; qi < qe; qi++) {
                        uint32_t qpk  = q_pk32[qi];
                        uint32_t qag  = qpk & ag_mask;
                        uint32_t rel2 = qpk >> ag_bits;
                        uint32_t pos2 = p2_base + rel2;
                        uint32_t b    = rel2 >> w_shift;
                        uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                        for (uint32_t x = tb; x < te; x++) {
                            uint32_t tag = (uint32_t)pt->t_ag[x];
                            uint32_t xv  = tag ^ qag;
                            int match = (with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
                            if (!match) continue;
                            uint32_t pos1 = pt->t_pos1[x];
                            if (self_mode != 0 && pos1 >= lim1) continue;
                            uint32_t trk = (with_trans == 1u && xv != 0u) ? (uint32_t)ctx->lz_rank[cli_lzcnt32_safe(xv)] : 0u;

                            uint32_t rscan = 0u;
                            score rscore = 0;
                            int is_cand = 0;
                            p2_eval_unclipped_hit_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                                                     pos1, pos2, hp, &rscan, &rscore, &is_cand);

                            uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            int keep = is_cand ||
                                       (rscan + seed_len > w_size) ||
                                       (b == 0u) || (b + 1u >= n_bins) ||
                                       p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins);

                            if (keep) {
                                P2ReplayRec rec;
                                rec.key           = (rel2 << 4) | trk;
                                rec.pos1          = pos1;
                                rec.right_scanned = rscan;
                                rec.is_cand       = (uint8_t)is_cand;
                                p2_replayvec_push(&replay_vec, rec);
                            } else {
                                if (__builtin_expect(p2_shadow_enabled(), 0)) {
                                    uint32_t s_hp1, s_hp2, s_hln;
                                    score s_sim;
                                    int32_t s_diag = (int32_t)pos1 - (int32_t)pos2;
                                    uint32_t s_sl = (s_diag > 0) ? (uint32_t)s_diag : 0u;
                                    int64_t  s_rl64 = (int64_t)q_len + (int64_t)s_diag;
                                    uint32_t s_sr = ((int64_t)t_len <= s_rl64) ? t_len : (uint32_t)s_rl64;
                                    if (cli_eval_hsp_candidate(t_v, q_v, pos1, pos2, s_diag, s_sl, s_sr,
                                                               hp, &s_hp1, &s_hp2, &s_hln, &s_sim)) {
                                        fprintf(stderr, "[FATAL::P2_L3_SHADOW] Dropped hit reached threshold! pos1=%u pos2=%u sim=%d\n",
                                                pos1, pos2, (int)s_sim);
                                        abort();
                                    }
                                }
                                uint32_t ext = pos2 + rscan;
                                if (ext > cur_drop_ub[hd]) cur_drop_ub[hd] = ext;
                            }
                        }
                    }
                } else {
                    for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                        uint32_t tag = pt->t_ag[tb + (uint32_t)k];
                        ag_next32[k] = ag_head32[tag];
                        ag_head32[tag] = (uint32_t)k;
                    }
                    for (uint32_t qi = qb; qi < qe; qi++) {
                        uint32_t qpk  = q_pk32[qi];
                        uint32_t qag  = qpk & ag_mask;
                        uint32_t rel2 = qpk >> ag_bits;
                        uint32_t pos2 = p2_base + rel2;
                        uint32_t b    = rel2 >> w_shift;
                        uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                        uint32_t n_pr = (with_trans == 1u) ? (1u + ag_bits) : 1u;
                        for (uint32_t pr = 0u; pr < n_pr; pr++) {
                            uint32_t tag = (pr == 0u) ? qag : (qag ^ (uint32_t)ctx->rank_to_ag_bit[pr - 1u]);
                            for (uint32_t idx = ag_head32[tag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                                uint32_t pos1 = pt->t_pos1[tb + idx];
                                if (self_mode != 0 && pos1 >= lim1) continue;

                                uint32_t rscan = 0u;
                                score rscore = 0;
                                int is_cand = 0;
                                p2_eval_unclipped_hit_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                                                         pos1, pos2, hp, &rscan, &rscore, &is_cand);

                                uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                                int keep = is_cand ||
                                           (rscan + seed_len > w_size) ||
                                           (b == 0u) || (b + 1u >= n_bins) ||
                                           p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins);

                                if (keep) {
                                    P2ReplayRec rec;
                                    rec.key           = (rel2 << 4) | pr;
                                    rec.pos1          = pos1;
                                    rec.right_scanned = rscan;
                                    rec.is_cand       = (uint8_t)is_cand;
                                    p2_replayvec_push(&replay_vec, rec);
                                } else {
                                    if (__builtin_expect(p2_shadow_enabled(), 0)) {
                                        uint32_t s_hp1, s_hp2, s_hln;
                                        score s_sim;
                                        int32_t s_diag = (int32_t)pos1 - (int32_t)pos2;
                                        uint32_t s_sl = (s_diag > 0) ? (uint32_t)s_diag : 0u;
                                        int64_t  s_rl64 = (int64_t)q_len + (int64_t)s_diag;
                                        uint32_t s_sr = ((int64_t)t_len <= s_rl64) ? t_len : (uint32_t)s_rl64;
                                        if (cli_eval_hsp_candidate(t_v, q_v, pos1, pos2, s_diag, s_sl, s_sr,
                                                                   hp, &s_hp1, &s_hp2, &s_hln, &s_sim)) {
                                            fprintf(stderr, "[FATAL::P2_L3_SHADOW] Dropped hit reached threshold! pos1=%u pos2=%u sim=%d\n",
                                                    pos1, pos2, (int)s_sim);
                                            abort();
                                        }
                                    }
                                    uint32_t ext = pos2 + rscan;
                                    if (ext > cur_drop_ub[hd]) cur_drop_ub[hd] = ext;
                                }
                            }
                        }
                    }
                    for (uint32_t k = 0u; k < tn; k++) {
                        ag_head32[pt->t_ag[tb + k]] = UINT32_MAX;
                    }
                }
            }
        }

        // Pass 2: Sort sparse records into exact canonical ord(h) and replay diag_tab
        if (replay_vec.len > 1u) {
            qsort(replay_vec.data, replay_vec.len, sizeof(P2ReplayRec), p2_cmp_replay_ord);
        }

        for (uint32_t r = 0u; r < replay_vec.len; r++) {
            p2_replay_one_record(ctx, pt, t_v, t_cls, t_len, q_v, q_cls, q_len, hp,
                                 self_mode, opp_sum, q_sp,
                                 grid, grid_words, prev_drop_ub,
                                 qs_beg, qs_end, p2_base, w_shift, w_size, n_bins,
                                 ep, ctx->diag_tab, replay_vec.data[r], &super_hsps);
        }

        if (super_hsps.len > 1u) {
            qsort(super_hsps.data, super_hsps.len, sizeof(P2HspRec), p2_cmp_hsp_ord);
        }
        if (out_hsps_opt != NULL) {
            for (uint32_t k = 0u; k < super_hsps.len; k++) {
                P2HspRec h = super_hsps.data[k];
                uint64_t glob_ord = ((uint64_t)h.hsp_pos2 << 32) | (uint64_t)k;
                p2_hspvec_push(out_hsps_opt, glob_ord, h.hsp_pos1, h.hsp_pos2, h.hsp_len, h.sim);
            }
        } else if (super_hsps.len > 0u) {
            if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                (*(hp->anchors))->haveScores = true;
            }
            for (uint32_t k = 0u; k < super_hsps.len; k++) {
                P2HspRec h = super_hsps.data[k];
                (*hp->reporter)(hp->reporterInfo, h.hsp_pos1, h.hsp_pos2, h.hsp_len, h.sim);
            }
        }

        for (uint32_t hd = 0u; hd < CLI_DIAG_HASH_SIZE; hd++) {
            if (cur_drop_ub[hd] > prev_drop_ub[hd]) prev_drop_ub[hd] = cur_drop_ub[hd];
        }
        qs_beg = qs_end;
    }

    (void)t_tile_bp;
    free(super_hsps.data);
    free(replay_vec.data);
    free(ag_next32);
    free(ag_head32);
    free(q_ry_cur);
    free(q_ry_off);
    free(q_pk32);
    free(q_pack);
    free(cur_drop_ub);
    free(prev_drop_ub);
    free(grid);
}

// ============================================================================
// P2-c: SIMD + Multithreaded Dynamic Work-Stealing Kernel
// ============================================================================
typedef struct {
    FastCliEngine       *ctx;
    const P2TargetTiles *pt;
    P2MtState           *mt;
    const u8            *t_v;
    const u8            *t_cls;
    uint32_t             t_len;
    const u8            *q_v;
    const u8            *q_cls;
    uint32_t             q_len;
    hitprocinfo         *hp;
    int                  self_mode;
    uint64_t             opp_sum;
    const seqpartition  *q_sp;
    P2HspVec            *out_hsps_opt;
    uint32_t             ep;
    uint32_t             q_super_bp;
    uint32_t             w_shift;
    uint32_t             w_size;
    uint32_t             grid_words;
    uint32_t             n_bins_max;
} P2MtJobArg;

static __attribute__((hot, noinline, flatten)) void p2_mt_pass1a_worker(
    int tid, uint32_t eff_t_tiles, uint32_t n_rc, uint32_t rc_chunk,
    uint32_t p2_base, uint32_t w_shift, uint32_t qs_beg, uint32_t qs_end,
    const P2MtJobArg *job
) {
    const FastCliEngine *ctx = job->ctx;
    const P2TargetTiles *pt  = job->pt;
    P2MtState *mt            = job->mt;
    const uint32_t ry_buckets = pt->ry_buckets;
    const uint32_t ag_bits    = pt->ag_bits;
    const uint32_t ag_mask    = pt->ag_mask;
    const uint32_t with_trans = pt->with_trans;
    const uint32_t t_rel_bits = pt->t_rel_bits;
    const uint32_t ry_stride  = ry_buckets + 1u;
    const uint32_t seed_len   = pt->seed_len;
    const uint16_t * restrict t_ag   = pt->t_ag;
    const uint32_t * restrict t_pos1 = pt->t_pos1;
    const uint32_t * restrict q_ry_off = mt->q_ry_off;
    const uint32_t * restrict q_pk32   = mt->q_pk32;
    uint64_t       * restrict grid     = mt->grid;
    const uint32_t grid_words = job->grid_words;
    const int      self_mode  = job->self_mode;
    const uint64_t opp_sum    = job->opp_sum;
    const seqpartition *q_sp  = job->q_sp;
    const uint32_t total_tasks = eff_t_tiles * n_rc;

    uint32_t * restrict ag_head32 = mt->w_ag_head32[tid];
    uint32_t * restrict ag_next32 = mt->w_ag_next32[tid];
    uint32_t ag_ncap              = mt->w_ag_ncap[tid];
    uint64_t ag_bm[512];
    const uint32_t ag_bm_words = (ctx->ag_space + 63u) >> 6;
    const uint16_t * restrict r2b = ctx->rank_to_ag_bit;

#if defined(__AVX512BW__)
    const __m512i v_one16 = _mm512_set1_epi16(1);
#elif defined(__AVX2__)
    const __m256i v_one16_256 = _mm256_set1_epi16(1);
    const __m256i v_zero_256  = _mm256_setzero_si256();
#endif
    (void)qs_beg; (void)qs_end;

    for (;;) {
        uint32_t task_id = atomic_fetch_add_explicit(&mt->next_task_1a, 1u, memory_order_relaxed);
        if (task_id >= total_tasks) break;
        uint32_t ti  = task_id / n_rc;
        uint32_t rc  = task_id - ti * n_rc;
        uint32_t ry0 = rc * rc_chunk;
        uint32_t ry1 = (ry0 + rc_chunk < ry_buckets) ? (ry0 + rc_chunk) : ry_buckets;

        const uint32_t *t_ry_off = pt->tile_ry_off + (size_t)ti * ry_stride;
        uint32_t part_ix = 0u;

        for (uint32_t ry = ry0; ry < ry1; ry++) {
            uint32_t qb = q_ry_off[ry], qe = q_ry_off[ry + 1u];
            uint32_t tb = t_ry_off[ry], te = t_ry_off[ry + 1u];
            if (qb == qe || tb == te) continue;
            uint32_t tn = te - tb;

#if defined(__AVX512BW__)
#define P2_MATCH32(vt_reg, vq_reg, m_out) \
    do { \
        if (with_trans == 1u) { \
            __m512i _vx = _mm512_xor_si512((vt_reg), (vq_reg)); \
            (m_out) = _mm512_testn_epi16_mask(_vx, _mm512_sub_epi16(_vx, v_one16)); \
        } else { \
            (m_out) = _mm512_cmpeq_epi16_mask((vt_reg), (vq_reg)); \
        } \
    } while (0)

            if (tn <= 32u) {
                __m512i vt0 = _mm512_loadu_si512((const void *)(t_ag + tb));
                uint32_t vm0 = (tn == 32u) ? 0xFFFFFFFFu : ((1u << tn) - 1u);
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint16_t qag  = (uint16_t)(qpk & ag_mask);
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    __mmask32 m0;
                    P2_MATCH32(vt0, _mm512_set1_epi16((short)qag), m0);
                    uint32_t mm = ((uint32_t)m0) & vm0;
                    while (mm) {
                        uint32_t lane = (uint32_t)__builtin_ctz(mm);
                        mm &= mm - 1u;
                        uint32_t pos1 = t_pos1[tb + lane];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        p2_grid_mark_atomic(grid, grid_words, hd, b);
                    }
                }
            } else if (tn <= 128u) {
                __m512i vt0 = _mm512_loadu_si512((const void *)(t_ag + tb +  0u));
                __m512i vt1 = (tn > 32u) ? _mm512_loadu_si512((const void *)(t_ag + tb + 32u)) : _mm512_setzero_si512();
                __m512i vt2 = (tn > 64u) ? _mm512_loadu_si512((const void *)(t_ag + tb + 64u)) : _mm512_setzero_si512();
                __m512i vt3 = (tn > 96u) ? _mm512_loadu_si512((const void *)(t_ag + tb + 96u)) : _mm512_setzero_si512();
                uint64_t vm0 = (tn >= 64u) ? ~0ULL : ((1ULL << tn) - 1ULL);
                uint64_t vm1 = (tn <= 64u) ?  0ULL : ((tn == 128u) ? ~0ULL : ((1ULL << (tn - 64u)) - 1ULL));
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint16_t qag  = (uint16_t)(qpk & ag_mask);
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    __m512i vq = _mm512_set1_epi16((short)qag);
                    __mmask32 m0, m1, m2, m3;
                    P2_MATCH32(vt0, vq, m0); P2_MATCH32(vt1, vq, m1);
                    P2_MATCH32(vt2, vq, m2); P2_MATCH32(vt3, vq, m3);
                    uint64_t mm0 = ((uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32)) & vm0;
                    uint64_t mm1 = ((uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32)) & vm1;
                    while (mm0) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm0);
                        mm0 &= mm0 - 1ULL;
                        uint32_t pos1 = t_pos1[tb + lane];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        p2_grid_mark_atomic(grid, grid_words, hd, b);
                    }
                    while (mm1) {
                        uint32_t lane = (uint32_t)__builtin_ctzll(mm1);
                        mm1 &= mm1 - 1ULL;
                        uint32_t pos1 = t_pos1[tb + 64u + lane];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        p2_grid_mark_atomic(grid, grid_words, hd, b);
                    }
                }
            } else
#undef P2_MATCH32
#elif defined(__AVX2__)
            if (tn <= 64u) {
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint16_t qag  = (uint16_t)(qpk & ag_mask);
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    __m256i vq = _mm256_set1_epi16((short)qag);
                    uint32_t x = tb;
                    for (; x + 16u <= te; x += 16u) {
                        __m256i vt = _mm256_loadu_si256((const __m256i *)(t_ag + x));
                        uint32_t mb;
                        if (with_trans == 1u) {
                            __m256i vx = _mm256_xor_si256(vt, vq);
                            mb = (uint32_t)_mm256_movemask_epi8(
                                _mm256_cmpeq_epi16(_mm256_and_si256(vx, _mm256_sub_epi16(vx, v_one16_256)), v_zero_256));
                        } else {
                            mb = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(vt, vq));
                        }
                        while (mb) {
                            uint32_t lane = (uint32_t)__builtin_ctz(mb) >> 1;
                            mb &= ~(3u << (lane << 1));
                            uint32_t pos1 = t_pos1[x + lane];
                            if (self_mode != 0 && pos1 >= lim1) continue;
                            uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            p2_grid_mark_atomic(grid, grid_words, hd, b);
                        }
                    }
                    for (; x < te; x++) {
                        uint32_t xv = (uint32_t)t_ag[x] ^ (uint32_t)qag;
                        int match = (with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
                        if (!match) continue;
                        uint32_t pos1 = t_pos1[x];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        p2_grid_mark_atomic(grid, grid_words, hd, b);
                    }
                }
            } else
#endif
            if (tn <= 64u) {
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint32_t qag  = qpk & ag_mask;
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    for (uint32_t x = tb; x < te; x++) {
                        uint32_t xv = (uint32_t)t_ag[x] ^ qag;
                        int match = (with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
                        if (!match) continue;
                        uint32_t pos1 = t_pos1[x];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        p2_grid_mark_atomic(grid, grid_words, hd, b);
                    }
                }
            } else {
                if (tn > ag_ncap) {
                    uint32_t nc = cli_next_pow2(tn);
                    free(mt->w_ag_next32[tid]);
                    ag_next32 = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                    mt->w_ag_next32[tid] = ag_next32;
                    mt->w_ag_ncap[tid]   = nc;
                    ag_ncap              = nc;
                }
                memset(ag_bm, 0, (size_t)ag_bm_words * sizeof(uint64_t));
                for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                    uint32_t tag = t_ag[tb + (uint32_t)k];
                    ag_bm[tag >> 6] |= 1ULL << (tag & 63u);
                    ag_next32[k] = ag_head32[tag];
                    ag_head32[tag] = (uint32_t)k;
                }
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint32_t qag  = qpk & ag_mask;
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    uint32_t n_pr = (with_trans == 1u) ? (1u + ag_bits) : 1u;
                    for (uint32_t pr = 0u; pr < n_pr; pr++) {
                        uint32_t tag = (pr == 0u) ? qag : (qag ^ (uint32_t)r2b[pr - 1u]);
                        if (!((ag_bm[tag >> 6] >> (tag & 63u)) & 1ULL)) continue;
                        for (uint32_t idx = ag_head32[tag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                            uint32_t pos1 = t_pos1[tb + idx];
                            if (self_mode != 0 && pos1 >= lim1) continue;
                            uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            p2_grid_mark_atomic(grid, grid_words, hd, b);
                        }
                    }
                }
                for (uint32_t w = 0u; w < ag_bm_words; w++) {
                    uint64_t bm = ag_bm[w];
                    while (bm) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(bm);
                        bm &= bm - 1ULL;
                        ag_head32[(w << 6) | bit] = UINT32_MAX;
                    }
                }
            }
        }
    }
    (void)t_rel_bits;
}

static __attribute__((hot, noinline, flatten)) void p2_mt_pass1b_worker(
    int tid, int nth_p2, uint32_t eff_t_tiles, uint32_t n_rc, uint32_t rc_chunk,
    uint32_t p2_base, uint32_t w_shift, uint32_t w_size, uint32_t n_bins,
    const P2MtJobArg *job
) {
    const FastCliEngine *ctx = job->ctx;
    const P2TargetTiles *pt  = job->pt;
    P2MtState *mt            = job->mt;
    const u8 *t_v            = job->t_v;
    const u8 *t_cls          = job->t_cls;
    const uint32_t t_len     = job->t_len;
    const u8 *q_v            = job->q_v;
    const u8 *q_cls          = job->q_cls;
    const uint32_t q_len     = job->q_len;
    const hitprocinfo *hp    = job->hp;
    const score xDrop        = hp->xDrop;
    const score hsp_s        = hp->hspThreshold.s;
    const int32_t max_sub    = ctx->max_sub;
    const int xdrop8_safe    = ctx->xdrop8_safe;
    const int has_sentinel   = (ctx->t_has_sent | ctx->q_has_sent);
    const int16_t * restrict msub64 = ctx->msub64;
#if !defined(__AVX512BW__)
    (void)xDrop; (void)hsp_s; (void)max_sub;
    (void)xdrop8_safe; (void)has_sentinel; (void)msub64;
#endif

    const uint32_t ry_buckets = pt->ry_buckets;
    const uint32_t ag_bits    = pt->ag_bits;
    const uint32_t ag_mask    = pt->ag_mask;
    const uint32_t with_trans = pt->with_trans;
    const uint32_t ry_stride  = ry_buckets + 1u;
    const uint32_t seed_len   = pt->seed_len;
    const uint16_t * restrict t_ag   = pt->t_ag;
    const uint32_t * restrict t_pos1 = pt->t_pos1;
    const uint8_t  * restrict lz_rank = ctx->lz_rank;
    const uint16_t * restrict r2b     = ctx->rank_to_ag_bit;
    const uint32_t * restrict q_ry_off = mt->q_ry_off;
    const uint32_t * restrict q_pk32   = mt->q_pk32;
    const uint64_t * restrict grid     = mt->grid;
    const uint32_t grid_words = job->grid_words;
    const int      self_mode  = job->self_mode;
    const uint64_t opp_sum    = job->opp_sum;
    const seqpartition *q_sp  = job->q_sp;
    const uint32_t total_tasks = eff_t_tiles * n_rc;

    P2WcStaging * restrict my_wc  = mt->w_wc[tid];
    P2ReplayVec * restrict my_out = mt->outbox[tid];
    uint32_t * restrict ag_head32 = mt->w_ag_head32[tid];
    uint32_t * restrict ag_next32 = mt->w_ag_next32[tid];
    uint32_t ag_ncap              = mt->w_ag_ncap[tid];
    uint64_t ag_bm[512];
    const uint32_t ag_bm_words = (ctx->ag_space + 63u) >> 6;

#if defined(__AVX512BW__)
    const __m512i v_one16 = _mm512_set1_epi16(1);
    static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
         0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
    static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};
    static const int16_t rev32_idx_arr[32] __attribute__((aligned(64))) = {
        31,30,29,28,27,26,25,24, 23,22,21,20,19,18,17,16,
        15,14,13,12,11,10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0};

    const __m512i v_sub_lo      = _mm512_load_si512((const void *)(ctx->msub64 +  0));
    const __m512i v_sub_hi      = _mm512_load_si512((const void *)(ctx->msub64 + 32));
    const __m512i v_idx_c02     = _mm512_load_si512((const void *)idx_c02_arr);
    const __m512i v_idx_c1      = _mm512_load_si512((const void *)idx_c1_arr);
    const __m512i v_rev32       = _mm512_load_si512((const void *)rev32_idx_arr);
    const __m512i v_nib_0f      = _mm512_set1_epi8(0x0F);
    const __m512i v_nib_38      = _mm512_set1_epi8(0x38);
    const __m512i v_zero        = _mm512_setzero_si512();
    const __m512i v_xdrop16     = _mm512_set1_epi16((int16_t)xDrop);
    const __m512i v_neg_xdrop16 = _mm512_set1_epi16((int16_t)(-xDrop));
    CLI_P15_INIT_LOCALS(ctx->msub8, xDrop)
#elif defined(__AVX2__)
    const __m256i v_one16_256 = _mm256_set1_epi16(1);
    const __m256i v_zero_256  = _mm256_setzero_si256();
#endif

#define P2_EVAL_AND_EMIT_HIT(pos1_val, pos2_val, rel2_val, b_val, trk_val) \
    do { \
        uint32_t _pos1 = (pos1_val); \
        uint32_t _pos2 = (pos2_val); \
        uint32_t _rscan = 0u; \
        int _is_cand = 0; \
        p2_eval_hit_dispatch(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, \
                             _pos1, _pos2, hp, &_rscan, &_is_cand); \
        uint32_t _hd = ((uint32_t)((int32_t)_pos1 - (int32_t)_pos2)) & CLI_DIAG_HASH_MASK; \
        int _keep = _is_cand || \
                    (_rscan + seed_len > w_size) || \
                    ((b_val) == 0u) || ((b_val) + 1u >= n_bins) || \
                    p2_grid_has_neighbor(grid, grid_words, _hd, (b_val), n_bins); \
        if (_keep) { \
            uint32_t _ow = (uint32_t)(((uint64_t)(_hd >> 3) * (uint64_t)(uint32_t)nth_p2) >> 13); \
            P2ReplayRec _rec; \
            _rec.key           = ((rel2_val) << 4) | (trk_val); \
            _rec.pos1          = _pos1; \
            _rec.right_scanned = _rscan; \
            _rec.is_cand       = (uint8_t)_is_cand; \
            p2_wc_push(my_wc, my_out, _ow, _rec); \
        } \
    } while (0)

    for (;;) {
        uint32_t task_id = atomic_fetch_add_explicit(&mt->next_task_1b, 1u, memory_order_relaxed);
        if (task_id >= total_tasks) break;
        uint32_t ti  = task_id / n_rc;
        uint32_t rc  = task_id - ti * n_rc;
        uint32_t ry0 = rc * rc_chunk;
        uint32_t ry1 = (ry0 + rc_chunk < ry_buckets) ? (ry0 + rc_chunk) : ry_buckets;

        const uint32_t *t_ry_off = pt->tile_ry_off + (size_t)ti * ry_stride;
        uint32_t part_ix = 0u;

        for (uint32_t ry = ry0; ry < ry1; ry++) {
            uint32_t qb = q_ry_off[ry], qe = q_ry_off[ry + 1u];
            uint32_t tb = t_ry_off[ry], te = t_ry_off[ry + 1u];
            if (qb == qe || tb == te) continue;
            uint32_t tn = te - tb;

#if defined(__AVX512BW__)
#define P2_MATCH32B(vt_reg, vq_reg, m_out) \
    do { \
        if (with_trans == 1u) { \
            __m512i _vx = _mm512_xor_si512((vt_reg), (vq_reg)); \
            (m_out) = _mm512_testn_epi16_mask(_vx, _mm512_sub_epi16(_vx, v_one16)); \
        } else { \
            (m_out) = _mm512_cmpeq_epi16_mask((vt_reg), (vq_reg)); \
        } \
    } while (0)

            if (tn <= 32u) {
                __m512i vt0 = _mm512_loadu_si512((const void *)(t_ag + tb));
                uint32_t vm0 = (tn == 32u) ? 0xFFFFFFFFu : ((1u << tn) - 1u);
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint16_t qag  = (uint16_t)(qpk & ag_mask);
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    __mmask32 m0;
                    P2_MATCH32B(vt0, _mm512_set1_epi16((short)qag), m0);
                    uint32_t mm = ((uint32_t)m0) & vm0;
                    while (mm) {
                        uint32_t lane = (uint32_t)__builtin_ctz(mm);
                        mm &= mm - 1u;
                        uint32_t idx  = tb + lane;
                        uint32_t pos1 = t_pos1[idx];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t trk = (with_trans == 1u) ? (uint32_t)lz_rank[cli_lzcnt32_safe((uint32_t)(t_ag[idx] ^ qag))] : 0u;
                        uint32_t rscan = 0u; int is_cand = 0;
                        p2_eval_unclipped_avx512(
                            ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, pos1, pos2, hp,
                            xDrop, hsp_s, max_sub, xdrop8_safe, has_sentinel, msub64,
                            v_sub_lo, v_sub_hi, v_idx_c02, v_idx_c1, v_rev32,
                            v_nib_0f, v_nib_38, v_zero, v_xdrop16, v_neg_xdrop16,
                            CLI_P15_ARGS
                            &rscan, &is_cand);
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        if (is_cand || (rscan + seed_len > w_size) || (b == 0u) || (b + 1u >= n_bins) ||
                            p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins)) {
                            uint32_t ow = (uint32_t)(((uint64_t)(hd >> 3) * (uint64_t)(uint32_t)nth_p2) >> 13);
                            P2ReplayRec rec;
                            rec.key           = (rel2 << 4) | trk;
                            rec.pos1          = pos1;
                            rec.right_scanned = rscan;
                            rec.is_cand       = (uint8_t)is_cand;
                            p2_wc_push(my_wc, my_out, ow, rec);
                        }
                    }
                }
            } else if (tn <= 128u) {
                __m512i vt0 = _mm512_loadu_si512((const void *)(t_ag + tb +  0u));
                __m512i vt1 = (tn > 32u) ? _mm512_loadu_si512((const void *)(t_ag + tb + 32u)) : _mm512_setzero_si512();
                __m512i vt2 = (tn > 64u) ? _mm512_loadu_si512((const void *)(t_ag + tb + 64u)) : _mm512_setzero_si512();
                __m512i vt3 = (tn > 96u) ? _mm512_loadu_si512((const void *)(t_ag + tb + 96u)) : _mm512_setzero_si512();
                uint64_t vm0 = (tn >= 64u) ? ~0ULL : ((1ULL << tn) - 1ULL);
                uint64_t vm1 = (tn <= 64u) ?  0ULL : ((tn == 128u) ? ~0ULL : ((1ULL << (tn - 64u)) - 1ULL));
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint16_t qag  = (uint16_t)(qpk & ag_mask);
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    __m512i vq = _mm512_set1_epi16((short)qag);
                    __mmask32 m0, m1, m2, m3;
                    P2_MATCH32B(vt0, vq, m0); P2_MATCH32B(vt1, vq, m1);
                    P2_MATCH32B(vt2, vq, m2); P2_MATCH32B(vt3, vq, m3);
                    uint64_t mm0 = ((uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32)) & vm0;
                    uint64_t mm1 = ((uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32)) & vm1;
                    for (int half = 0; half < 2; half++) {
                        uint64_t mm = (half == 0) ? mm0 : mm1;
                        uint32_t base = tb + (half == 0 ? 0u : 64u);
                        while (mm) {
                            uint32_t lane = (uint32_t)__builtin_ctzll(mm);
                            mm &= mm - 1ULL;
                            uint32_t idx  = base + lane;
                            uint32_t pos1 = t_pos1[idx];
                            if (self_mode != 0 && pos1 >= lim1) continue;
                            uint32_t trk = (with_trans == 1u) ? (uint32_t)lz_rank[cli_lzcnt32_safe((uint32_t)(t_ag[idx] ^ qag))] : 0u;
                            uint32_t rscan = 0u; int is_cand = 0;
                            p2_eval_unclipped_avx512(
                                ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, pos1, pos2, hp,
                                xDrop, hsp_s, max_sub, xdrop8_safe, has_sentinel, msub64,
                                v_sub_lo, v_sub_hi, v_idx_c02, v_idx_c1, v_rev32,
                                v_nib_0f, v_nib_38, v_zero, v_xdrop16, v_neg_xdrop16,
                                CLI_P15_ARGS
                                &rscan, &is_cand);
                            uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            if (is_cand || (rscan + seed_len > w_size) || (b == 0u) || (b + 1u >= n_bins) ||
                                p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins)) {
                                uint32_t ow = (uint32_t)(((uint64_t)(hd >> 3) * (uint64_t)(uint32_t)nth_p2) >> 13);
                                P2ReplayRec rec;
                                rec.key           = (rel2 << 4) | trk;
                                rec.pos1          = pos1;
                                rec.right_scanned = rscan;
                                rec.is_cand       = (uint8_t)is_cand;
                                p2_wc_push(my_wc, my_out, ow, rec);
                            }
                        }
                    }
                }
            } else
#undef P2_MATCH32B
#elif defined(__AVX2__)
            if (tn <= 64u) {
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint16_t qag  = (uint16_t)(qpk & ag_mask);
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    __m256i vq = _mm256_set1_epi16((short)qag);
                    uint32_t x = tb;
                    for (; x + 16u <= te; x += 16u) {
                        __m256i vt = _mm256_loadu_si256((const __m256i *)(t_ag + x));
                        uint32_t mb;
                        if (with_trans == 1u) {
                            __m256i vx = _mm256_xor_si256(vt, vq);
                            mb = (uint32_t)_mm256_movemask_epi8(
                                _mm256_cmpeq_epi16(_mm256_and_si256(vx, _mm256_sub_epi16(vx, v_one16_256)), v_zero_256));
                        } else {
                            mb = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(vt, vq));
                        }
                        while (mb) {
                            uint32_t lane = (uint32_t)__builtin_ctz(mb) >> 1;
                            mb &= ~(3u << (lane << 1));
                            uint32_t idx  = x + lane;
                            uint32_t pos1 = t_pos1[idx];
                            if (self_mode != 0 && pos1 >= lim1) continue;
                            uint32_t trk = (with_trans == 1u) ? (uint32_t)lz_rank[cli_lzcnt32_safe((uint32_t)(t_ag[idx] ^ qag))] : 0u;
                            uint32_t rscan = 0u; score rscore_tmp = 0; int is_cand = 0;
                            p2_eval_unclipped_hit_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                                                     pos1, pos2, hp, &rscan, &rscore_tmp, &is_cand);
                            uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            if (is_cand || (rscan + seed_len > w_size) || (b == 0u) || (b + 1u >= n_bins) ||
                                p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins)) {
                                uint32_t ow = (uint32_t)(((uint64_t)(hd >> 3) * (uint64_t)(uint32_t)nth_p2) >> 13);
                                P2ReplayRec rec;
                                rec.key           = (rel2 << 4) | trk;
                                rec.pos1          = pos1;
                                rec.right_scanned = rscan;
                                rec.is_cand       = (uint8_t)is_cand;
                                p2_wc_push(my_wc, my_out, ow, rec);
                            }
                        }
                    }
                    for (; x < te; x++) {
                        uint32_t xv = (uint32_t)t_ag[x] ^ (uint32_t)qag;
                        int match = (with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
                        if (!match) continue;
                        uint32_t pos1 = t_pos1[x];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t trk = (with_trans == 1u && xv != 0u) ? (uint32_t)lz_rank[cli_lzcnt32_safe(xv)] : 0u;
                        uint32_t rscan = 0u; score rscore_tmp = 0; int is_cand = 0;
                        p2_eval_unclipped_hit_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                                                 pos1, pos2, hp, &rscan, &rscore_tmp, &is_cand);
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        if (is_cand || (rscan + seed_len > w_size) || (b == 0u) || (b + 1u >= n_bins) ||
                            p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins)) {
                            uint32_t ow = (uint32_t)(((uint64_t)(hd >> 3) * (uint64_t)(uint32_t)nth_p2) >> 13);
                            P2ReplayRec rec;
                            rec.key           = (rel2 << 4) | trk;
                            rec.pos1          = pos1;
                            rec.right_scanned = rscan;
                            rec.is_cand       = (uint8_t)is_cand;
                            p2_wc_push(my_wc, my_out, ow, rec);
                        }
                    }
                }
            } else
#endif
            if (tn <= 64u) {
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint32_t qag  = qpk & ag_mask;
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    for (uint32_t x = tb; x < te; x++) {
                        uint32_t xv = (uint32_t)t_ag[x] ^ qag;
                        int match = (with_trans == 1u) ? ((xv & (xv - 1u)) == 0u) : (xv == 0u);
                        if (!match) continue;
                        uint32_t pos1 = t_pos1[x];
                        if (self_mode != 0 && pos1 >= lim1) continue;
                        uint32_t trk = (with_trans == 1u && xv != 0u) ? (uint32_t)lz_rank[cli_lzcnt32_safe(xv)] : 0u;
                        uint32_t rscan = 0u; score rscore_tmp = 0; int is_cand = 0;
                        p2_eval_unclipped_hit_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                                                 pos1, pos2, hp, &rscan, &rscore_tmp, &is_cand);
                        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                        if (is_cand || (rscan + seed_len > w_size) || (b == 0u) || (b + 1u >= n_bins) ||
                            p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins)) {
                            uint32_t ow = (uint32_t)(((uint64_t)(hd >> 3) * (uint64_t)(uint32_t)nth_p2) >> 13);
                            P2ReplayRec rec;
                            rec.key           = (rel2 << 4) | trk;
                            rec.pos1          = pos1;
                            rec.right_scanned = rscan;
                            rec.is_cand       = (uint8_t)is_cand;
                            p2_wc_push(my_wc, my_out, ow, rec);
                        }
                    }
                }
            } else {
                if (tn > ag_ncap) {
                    uint32_t nc = cli_next_pow2(tn);
                    free(mt->w_ag_next32[tid]);
                    ag_next32 = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                    mt->w_ag_next32[tid] = ag_next32;
                    mt->w_ag_ncap[tid]   = nc;
                    ag_ncap              = nc;
                }
                memset(ag_bm, 0, (size_t)ag_bm_words * sizeof(uint64_t));
                for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                    uint32_t tag = t_ag[tb + (uint32_t)k];
                    ag_bm[tag >> 6] |= 1ULL << (tag & 63u);
                    ag_next32[k] = ag_head32[tag];
                    ag_head32[tag] = (uint32_t)k;
                }
                for (uint32_t qi = qb; qi < qe; qi++) {
                    uint32_t qpk  = q_pk32[qi];
                    uint32_t qag  = qpk & ag_mask;
                    uint32_t rel2 = qpk >> ag_bits;
                    uint32_t pos2 = p2_base + rel2;
                    uint32_t b    = rel2 >> w_shift;
                    uint32_t lim1 = (self_mode != 0) ? cli_self_lim1(pos2, self_mode, opp_sum, seed_len, q_sp, &part_ix) : UINT32_MAX;
                    uint32_t n_pr = (with_trans == 1u) ? (1u + ag_bits) : 1u;
                    for (uint32_t pr = 0u; pr < n_pr; pr++) {
                        uint32_t tag = (pr == 0u) ? qag : (qag ^ (uint32_t)r2b[pr - 1u]);
                        if (!((ag_bm[tag >> 6] >> (tag & 63u)) & 1ULL)) continue;
                        for (uint32_t idx = ag_head32[tag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                            uint32_t pos1 = t_pos1[tb + idx];
                            if (self_mode != 0 && pos1 >= lim1) continue;
                            uint32_t rscan = 0u; int is_cand = 0;
#if defined(__AVX512BW__)
                            p2_eval_unclipped_avx512(
                                ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, pos1, pos2, hp,
                                xDrop, hsp_s, max_sub, xdrop8_safe, has_sentinel, msub64,
                                v_sub_lo, v_sub_hi, v_idx_c02, v_idx_c1, v_rev32,
                                v_nib_0f, v_nib_38, v_zero, v_xdrop16, v_neg_xdrop16,
                                CLI_P15_ARGS
                                &rscan, &is_cand);
#else
                            score rscore_tmp = 0;
                            p2_eval_unclipped_hit_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len,
                                                     pos1, pos2, hp, &rscan, &rscore_tmp, &is_cand);
#endif
                            uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            if (is_cand || (rscan + seed_len > w_size) || (b == 0u) || (b + 1u >= n_bins) ||
                                p2_grid_has_neighbor(grid, grid_words, hd, b, n_bins)) {
                                uint32_t ow = (uint32_t)(((uint64_t)(hd >> 3) * (uint64_t)(uint32_t)nth_p2) >> 13);
                                P2ReplayRec rec;
                                rec.key           = (rel2 << 4) | pr;
                                rec.pos1          = pos1;
                                rec.right_scanned = rscan;
                                rec.is_cand       = (uint8_t)is_cand;
                                p2_wc_push(my_wc, my_out, ow, rec);
                            }
                        }
                    }
                }
                for (uint32_t w = 0u; w < ag_bm_words; w++) {
                    uint64_t bm = ag_bm[w];
                    while (bm) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(bm);
                        bm &= bm - 1ULL;
                        ag_head32[(w << 6) | bit] = UINT32_MAX;
                    }
                }
            }
        }
    }

    p2_wc_flush_all(my_wc, my_out, (uint32_t)nth_p2);
#undef P2_EVAL_AND_EMIT_HIT
}

static __attribute__((hot, noinline)) void p2_mt_pass2_worker(
    int tid, int nth, uint32_t qs_beg, uint32_t qs_end, uint32_t p2_base, uint32_t n_bins,
    const P2MtJobArg *job
) {
    const FastCliEngine *ctx = job->ctx;
    const P2TargetTiles *pt  = job->pt;
    P2MtState *mt            = job->mt;
    const uint32_t w_shift   = job->w_shift;
    const uint32_t w_size    = job->w_size;
    const uint32_t grid_words = job->grid_words;
    uint64_t * restrict grid = mt->grid;
    uint32_t * restrict prev_drop_ub = mt->prev_drop_ub;

    uint32_t n_tot = 0u;
    for (int p = 0; p < nth; p++) n_tot += mt->outbox[p][tid].len;

    if (n_tot > 0u) {
        if (n_tot > mt->w_rcap[tid]) {
            uint32_t nc = mt->w_rcap[tid] ? mt->w_rcap[tid] * 2u : 4096u;
            while (nc < n_tot) nc *= 2u;
            free(mt->w_ra[tid]);
            free(mt->w_rb[tid]);
            mt->w_ra[tid]   = (P2ReplayRec *)cli_alloc64((size_t)nc * sizeof(P2ReplayRec));
            mt->w_rb[tid]   = (P2ReplayRec *)cli_alloc64((size_t)nc * sizeof(P2ReplayRec));
            mt->w_rcap[tid] = nc;
        }
        P2ReplayRec *ra = mt->w_ra[tid];
        uint32_t pos = 0u;
        for (int p = 0; p < nth; p++) {
            uint32_t len = mt->outbox[p][tid].len;
            if (len > 0u) {
                memcpy(ra + pos, mt->outbox[p][tid].data, (size_t)len * sizeof(P2ReplayRec));
                pos += len;
            }
        }
        uint32_t max_key = ((qs_end - p2_base) << 4) | 15u;
        P2ReplayRec *sorted = p2_sort_replay_ord(ra, mt->w_rb[tid], n_tot, max_key);
        P2HspVec *wh = &mt->w_hsps[tid];
        for (uint32_t i = 0u; i < n_tot; i++) {
            p2_replay_one_record(ctx, pt, job->t_v, job->t_cls, job->t_len,
                                 job->q_v, job->q_cls, job->q_len, job->hp,
                                 job->self_mode, job->opp_sum, job->q_sp,
                                 grid, grid_words, prev_drop_ub,
                                 qs_beg, qs_end, p2_base, w_shift, w_size, n_bins,
                                 job->ep, ctx->diag_tab, sorted[i], wh);
        }
    }

    // Update prev_drop_ub[hd] and clear grid[hd] in parallel over strictly disjoint cacheline-aligned slices
    uint32_t c0 = (uint32_t)(((uint64_t)(uint32_t)tid * 8192ULL + (uint64_t)(uint32_t)nth - 1ULL) / (uint64_t)(uint32_t)nth);
    uint32_t c1 = (uint32_t)(((uint64_t)(uint32_t)(tid + 1) * 8192ULL + (uint64_t)(uint32_t)nth - 1ULL) / (uint64_t)(uint32_t)nth);
    if (c1 > 8192u) c1 = 8192u;
    uint32_t hd_beg = c0 << 3;
    uint32_t hd_end = c1 << 3;
    if (hd_beg < hd_end) {
        uint32_t max_w = (n_bins - 1u) >> 5;
        for (uint32_t hd = hd_beg; hd < hd_end; hd++) {
            uint64_t *row = &grid[(size_t)hd * grid_words];
            for (int32_t w = (int32_t)max_w; w >= 0; w--) {
                uint32_t lo = (uint32_t)row[w];
                if (lo != 0u) {
                    uint32_t b_hi = ((uint32_t)w << 5) + (31u - (uint32_t)__builtin_clz(lo));
                    uint32_t ub   = p2_base + ((b_hi + 2u) << w_shift);
                    if (ub > prev_drop_ub[hd]) prev_drop_ub[hd] = ub;
                    break;
                }
            }
        }
        memset(&grid[(size_t)hd_beg * grid_words], 0, (size_t)(hd_end - hd_beg) * grid_words * sizeof(uint64_t));
    }
}

static void p2_mt_worker(int tid, int nth, void *varg) {
    const P2MtJobArg *job     = (const P2MtJobArg *)varg;
    const FastCliEngine *ctx  = job->ctx;
    const P2TargetTiles *pt   = job->pt;
    P2MtState *mt             = job->mt;
    const uint32_t seed_len   = pt->seed_len;
    const uint32_t ry_buckets = pt->ry_buckets;
    const uint32_t ag_bits    = pt->ag_bits;
    const uint32_t t_rel_bits = pt->t_rel_bits;
    const uint32_t t_tile_bp  = pt->t_tile_bp;
    const uint32_t n_t_tiles  = pt->n_t_tiles;
    const uint32_t q_len      = job->q_len;
    const uint32_t q_super_bp = job->q_super_bp;
    const uint32_t w_shift    = job->w_shift;
    const uint32_t w_size     = job->w_size;
    const uint32_t rc_chunk   = (ry_buckets >= 64u) ? 32u : 1u;
    const uint32_t n_rc       = (ry_buckets + rc_chunk - 1u) / rc_chunk;

    const uint32_t ry_s0 = (uint32_t)(((uint64_t)(uint32_t)tid * ry_buckets) / (uint64_t)(uint32_t)nth);
    const uint32_t ry_s1 = (uint32_t)(((uint64_t)(uint32_t)(tid + 1) * ry_buckets) / (uint64_t)(uint32_t)nth);

    // Parallel clear initial grid once
    {
        uint32_t hd0 = (uint32_t)(((uint64_t)(uint32_t)tid * CLI_DIAG_HASH_SIZE) / (uint64_t)(uint32_t)nth);
        uint32_t hd1 = (uint32_t)(((uint64_t)(uint32_t)(tid + 1) * CLI_DIAG_HASH_SIZE) / (uint64_t)(uint32_t)nth);
        if (hd0 < hd1) {
            memset(&mt->grid[(size_t)hd0 * job->grid_words], 0,
                   (size_t)(hd1 - hd0) * job->grid_words * sizeof(uint64_t));
        }
    }
    cli_spin_barrier_wait(&mt->bar);

    for (uint32_t qs_beg = seed_len - 1u; qs_beg < q_len; ) {
        uint32_t qs_end  = (qs_beg + q_super_bp < q_len) ? (qs_beg + q_super_bp) : q_len;
        uint32_t span    = qs_end - qs_beg;
        uint32_t p2_base = qs_beg + 1u;
        uint32_t n_bins  = ((qs_end - p2_base) >> w_shift) + 1u;

        // Stage A: Per-worker extraction + outbox/whsp reset
        if (tid == 0) {
            atomic_store_explicit(&mt->next_task_1a, 0u, memory_order_relaxed);
            atomic_store_explicit(&mt->next_task_1b, 0u, memory_order_relaxed);
        }
        mt->w_hsps[tid].len = 0u;
        for (int ow = 0; ow < nth; ow++) mt->outbox[tid][ow].len = 0u;

        uint32_t c_beg = qs_beg + (uint32_t)(((uint64_t)(uint32_t)tid * span) / (uint64_t)(uint32_t)nth);
        uint32_t c_end = qs_beg + (uint32_t)(((uint64_t)(uint32_t)(tid + 1) * span) / (uint64_t)(uint32_t)nth);
        if (c_beg < c_end) {
            uint32_t need_q = (c_end - c_beg) + 64u;
            if (need_q > mt->w_qcap[tid]) {
                uint32_t nc = mt->w_qcap[tid] ? mt->w_qcap[tid] * 2u : 16384u;
                while (nc < need_q) nc *= 2u;
                free(mt->w_qpack[tid]);
                free(mt->w_qpk32[tid]);
                mt->w_qpack[tid] = (uint64_t *)cli_alloc64((size_t)nc * sizeof(uint64_t));
                mt->w_qpk32[tid] = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                mt->w_qcap [tid] = nc;
            }
            uint32_t n_q = cli_extract_seeds_range(ctx, job->q_v, c_beg, c_end, p2_base, 1u,
                                                   mt->w_qpack[tid], mt->w_ry_cur[tid]);
            if (n_q > 0u) {
                cli_scatter_pk32(mt->w_qpack[tid], n_q, ry_buckets, ag_bits,
                                 mt->w_ry_off[tid], mt->w_ry_cur[tid], mt->w_qpk32[tid]);
            } else {
                memset(mt->w_ry_off[tid], 0, (size_t)(ry_buckets + 1u) * sizeof(uint32_t));
            }
        } else {
            memset(mt->w_ry_off[tid], 0, (size_t)(ry_buckets + 1u) * sizeof(uint32_t));
        }
        cli_spin_barrier_wait(&mt->bar);

        // Stage B: Sum RY counts per slice & allocate merged query buffer
        uint32_t my_slice_tot = 0u;
        for (uint32_t ry = ry_s0; ry < ry_s1; ry++) {
            uint32_t c_ry = 0u;
            for (int c = 0; c < nth; c++) c_ry += mt->w_ry_off[c][ry + 1u] - mt->w_ry_off[c][ry];
            mt->q_ry_off[ry] = c_ry;
            my_slice_tot += c_ry;
        }
        mt->slice_cnt[tid] = my_slice_tot;
        cli_spin_barrier_wait(&mt->bar);

        uint32_t total_q = 0u, my_base = 0u;
        for (int t = 0; t < nth; t++) {
            if (t == tid) my_base = total_q;
            total_q += mt->slice_cnt[t];
        }
        if (tid == 0) {
            mt->q_ry_off[ry_buckets] = total_q;
            if (total_q > mt->q_pk32_cap) {
                uint32_t nc = mt->q_pk32_cap ? mt->q_pk32_cap * 2u : (q_super_bp + 64u);
                while (nc < total_q) nc *= 2u;
                free(mt->q_pk32);
                mt->q_pk32     = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                mt->q_pk32_cap = nc;
            }
        }
        cli_spin_barrier_wait(&mt->bar);

        if (total_q == 0u) {
            qs_beg = qs_end;
            continue;
        }

        // Stage C: Parallel copy into contiguous merged q_pk32 sorted by (ry, pos2 asc)
        {
            uint32_t dst = my_base;
            uint32_t * restrict q_dst = mt->q_pk32;
            for (uint32_t ry = ry_s0; ry < ry_s1; ry++) {
                uint32_t cnt = mt->q_ry_off[ry];
                mt->q_ry_off[ry] = dst;
                if (cnt == 0u) continue;
                for (int c = 0; c < nth; c++) {
                    uint32_t qb = mt->w_ry_off[c][ry], qe = mt->w_ry_off[c][ry + 1u];
                    uint32_t n_copy = qe - qb;
                    if (n_copy > 0u) {
                        memcpy(q_dst + dst, mt->w_qpk32[c] + qb, (size_t)n_copy * sizeof(uint32_t));
                        dst += n_copy;
                    }
                }
            }
        }
        cli_spin_barrier_wait(&mt->bar);

        uint32_t eff_t_tiles = n_t_tiles;
        if (job->self_mode != 0) {
            uint32_t tile_max_lim1 = cli_tile_max_lim1(qs_beg, qs_end, job->self_mode, job->opp_sum, seed_len, job->q_sp);
            if (tile_max_lim1 != UINT32_MAX) {
                uint32_t e = (tile_max_lim1 + t_tile_bp - 1u) >> t_rel_bits;
                if (e < eff_t_tiles) eff_t_tiles = e;
            }
        }

        // Stage D: Pass 1a (2-bit occupancy grid)
        p2_mt_pass1a_worker(tid, eff_t_tiles, n_rc, rc_chunk, p2_base, w_shift, qs_beg, qs_end, job);
        cli_spin_barrier_wait(&mt->bar);

        // Stage E: Pass 1b (2D-tiled unclipped SIMD X-drop + sparse filter)
        p2_mt_pass1b_worker(tid, nth, eff_t_tiles, n_rc, rc_chunk, p2_base, w_shift, w_size, n_bins, job);
        cli_spin_barrier_wait(&mt->bar);

        // Stage F: Pass 2 (hDiag-partitioned radix sort + diag_tab replay + parallel grid clear)
        p2_mt_pass2_worker(tid, nth, qs_beg, qs_end, p2_base, n_bins, job);
        cli_spin_barrier_wait(&mt->bar);

        // Stage G: Global canonical ord(h) commit on thread 0
        if (tid == 0) {
            uint32_t tot_hsps = 0u;
            for (int w = 0; w < nth; w++) tot_hsps += mt->w_hsps[w].len;
            if (tot_hsps > 0u) {
                if (tot_hsps > mt->merge_cap) {
                    uint32_t nc = mt->merge_cap ? mt->merge_cap * 2u : 1024u;
                    while (nc < tot_hsps) nc *= 2u;
                    mt->merge_buf = (P2HspRec *)realloc(mt->merge_buf, (size_t)nc * sizeof(P2HspRec));
                    if (!mt->merge_buf) { perror("realloc P2 merge_buf"); exit(1); }
                    mt->merge_cap = nc;
                }
                uint32_t off = 0u;
                for (int w = 0; w < nth; w++) {
                    uint32_t wl = mt->w_hsps[w].len;
                    if (wl > 0u) {
                        memcpy(mt->merge_buf + off, mt->w_hsps[w].data, (size_t)wl * sizeof(P2HspRec));
                        off += wl;
                    }
                }
                if (tot_hsps > 1u) {
                    p2_sort_hsp_ord(mt->merge_buf, tot_hsps);
                }
                if (job->out_hsps_opt != NULL) {
                    for (uint32_t k = 0u; k < tot_hsps; k++) {
                        P2HspRec h = mt->merge_buf[k];
                        uint64_t glob_ord = ((uint64_t)h.hsp_pos2 << 32) | (uint64_t)k;
                        p2_hspvec_push(job->out_hsps_opt, glob_ord, h.hsp_pos1, h.hsp_pos2, h.hsp_len, h.sim);
                    }
                } else {
                    hitprocinfo *hp = job->hp;
                    if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                        (*(hp->anchors))->haveScores = true;
                    }
                    for (uint32_t k = 0u; k < tot_hsps; k++) {
                        P2HspRec h = mt->merge_buf[k];
                        (*hp->reporter)(hp->reporterInfo, h.hsp_pos1, h.hsp_pos2, h.hsp_len, h.sim);
                    }
                }
            }
        }
        cli_spin_barrier_wait(&mt->bar);

        qs_beg = qs_end;
    }
}

static inline uint32_t p2_cfg_csr_sb_shift(uint32_t max_bits) {
    const char *e = getenv("RC_P2_Q_SUPER");
    if (e && e[0]) {
        long v = atol(e);
        if (v >= 16384L) {
            uint32_t b = 14u;
            while ((1UL << (b + 1u)) <= (unsigned long)v && b < max_bits) b++;
            return b;
        }
    }
    return (16u <= max_bits) ? 16u : max_bits; // 65,536 bp default (16 strips per 1 Mbp super-tile)
}

static inline uint32_t p2_cfg_csr_w_shift(void) {
    const char *e = getenv("RC_P2_W");
    if (e && e[0]) {
        int v = atoi(e);
        if (v == 32)  return 5u;
        if (v == 64)  return 6u;
        if (v == 128) return 7u;
    }
    return 6u; // W = 64 bp default
}

typedef struct {
    FastCliEngine      *ctx;
    MtCsrShared        *sh;
    P2MtState          *mt;
    const u8           *t_v;
    const u8           *t_cls;
    uint32_t            t_len;
    const u8           *q_v;
    const u8           *q_cls;
    uint32_t            q_len;
    hitprocinfo        *hp;
    int                 self_mode;
    int                 has_sentinel;
    uint64_t            opp_sum;
    const seqpartition *q_sp;
    P2HspVec           *out_hsps_opt;
    uint32_t            ep;
    int                 use_lpt;
    uint32_t            tile_span;
    uint32_t            sb_shift;
    uint32_t            w_shift;
    uint32_t            tg_shift;
    uint32_t            n_tg;
} P2CsrMtJobArg;

typedef struct {
    const FastCliEngine *ctx;
    const u8            *t_v;
    const u8            *q_v;
    const hitprocinfo   *hp;
    const uint64_t      *my_grid;
    P2ReplayVec         *out_replay;
    uint32_t             grid_words;
    uint32_t             hd_beg;
    uint32_t             sb_p2_base;
    uint32_t             w_shift;
    uint32_t             w_size;
    uint32_t             n_bins;
} P2BatchCtx;

#if defined(__GNUC__) && !defined(__clang__) && !defined(__INTEL_LLVM_COMPILER)
#define P2_NO_PGO_UNROLL __attribute__((optimize("no-peel-loops,no-unroll-loops,no-tracer")))
#else
#define P2_NO_PGO_UNROLL
#endif

static __attribute__((hot, noinline)) P2_NO_PGO_UNROLL void p2_eval_tg_batch_leaf(
    const P2BatchCtx * restrict bctx,
    const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_cls, uint32_t q_len,
    int has_sentinel,
    const CliPackedHit * restrict hits, uint32_t n_hits
) {
    const FastCliEngine * restrict ctx = bctx->ctx;
    const hitprocinfo   * restrict hp  = bctx->hp;
    const uint32_t seed_len   = ctx->seed_len;
    const score xDrop         = hp->xDrop;
    const score hsp_s         = hp->hspThreshold.s;
    const int32_t max_sub     = ctx->max_sub;
    const int xdrop8_safe     = ctx->xdrop8_safe;
    const int16_t * restrict msub64 = ctx->msub64;
#if !defined(__AVX512BW__)
    (void)xDrop; (void)hsp_s; (void)max_sub;
    (void)xdrop8_safe; (void)msub64;
#endif
    const uint32_t sb_p2_base = bctx->sb_p2_base;
    const uint32_t w_shift    = bctx->w_shift;
    const uint32_t w_size     = bctx->w_size;
    const uint32_t n_bins     = bctx->n_bins;
    const uint32_t hd_beg     = bctx->hd_beg;
    const uint32_t grid_words = bctx->grid_words;
    const uint64_t * restrict my_grid = bctx->my_grid;

#if defined(__AVX512BW__)
    static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
         0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
    static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};
    static const int16_t rev32_idx_arr[32] __attribute__((aligned(64))) = {
        31,30,29,28,27,26,25,24, 23,22,21,20,19,18,17,16,
        15,14,13,12,11,10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0};

    const __m512i v_sub_lo      = _mm512_load_si512((const void *)(msub64 +  0));
    const __m512i v_sub_hi      = _mm512_load_si512((const void *)(msub64 + 32));
    const __m512i v_idx_c02     = _mm512_load_si512((const void *)idx_c02_arr);
    const __m512i v_idx_c1      = _mm512_load_si512((const void *)idx_c1_arr);
    const __m512i v_rev32       = _mm512_load_si512((const void *)rev32_idx_arr);
    const __m512i v_nib_0f      = _mm512_set1_epi8(0x0F);
    const __m512i v_nib_38      = _mm512_set1_epi8(0x38);
    const __m512i v_zero        = _mm512_setzero_si512();
    const __m512i v_xdrop16     = _mm512_set1_epi16((int16_t)xDrop);
    const __m512i v_neg_xdrop16 = _mm512_set1_epi16((int16_t)(-xDrop));
    CLI_P15_INIT_LOCALS(ctx->msub8, xDrop)
#if defined(__AVX512VL__)
    const __m256i v_neg128_256  = _mm512_castsi512_si256(v_neg128);
    const __m256i v_xdrop32_256 = _mm512_castsi512_si256(v_xdrop32);
    const __m256i v_zero_256    = _mm512_castsi512_si256(v_zero);
    const __m256i v_idx3_256    = _mm256_set1_epi32(3);
#if defined(__AVX512VNNI__)
    __m256i v_rw1_256           = _mm256_set1_epi32(0x00000001);
    __m256i v_rw2_256           = _mm256_set1_epi32(0x00000101);
    __m256i v_rw3_256           = _mm256_set1_epi32(0x00010101);
    __m256i v_rw4_256           = _mm256_set1_epi32(0x01010101);
#if defined(__GNUC__)
    __asm__("" : "+v"(v_rw1_256), "+v"(v_rw2_256), "+v"(v_rw3_256), "+v"(v_rw4_256));
#endif
#endif
#endif

    P2ReplayVec * const out_rep = bctx->out_replay;
    P2ReplayRec *rep_d = out_rep->data;
    uint32_t     rep_n = out_rep->len;
    uint32_t     rep_c = out_rep->cap;

    if (__builtin_expect(!has_sentinel && xdrop8_safe == 2 && t_cls != NULL, 1)) {
        const uint32_t n_pf28 = (n_hits > 28u) ? (n_hits - 28u) : 0u;
        const uint32_t n_pf12 = (n_hits > 12u) ? (n_hits - 12u) : 0u;
        const uint32_t gsh    = ((grid_words & (grid_words - 1u)) == 0u) ? (uint32_t)__builtin_ctz(grid_words) : 0xFFu;
        const uint32_t n_bins_m2 = (n_bins >= 2u) ? (n_bins - 2u) : 0u;
#if defined(__AVX512VL__)
        const int allow_vnni_r   = (w_size >= 32u + seed_len);
        const int defer_right_vm = 0;
#else
        const int defer_right_vm = 1;
#endif
        for (uint32_t i = 0u; i < n_hits; i++) {
            if (__builtin_expect(i < n_pf28, 1)) {
                int32_t  s28     = (int32_t)(hits[i + 28u].pos1 >> 1) - 32;
                uint32_t noff_28 = (uint32_t)(s28 > 0 ? s28 : 0);
                _mm_prefetch((const char *)(t_cls + noff_28),       _MM_HINT_T1);
                _mm_prefetch((const char *)(t_cls + noff_28 + 48u), _MM_HINT_T1);
                int32_t  s12     = (int32_t)(hits[i + 12u].pos1 >> 1) - 32;
                uint32_t noff_12 = (uint32_t)(s12 > 0 ? s12 : 0);
                _mm_prefetch((const char *)(t_cls + noff_12),        _MM_HINT_T0);
                _mm_prefetch((const char *)(t_cls + noff_12 + 48u),  _MM_HINT_T0);
            } else if (i < n_pf12) {
                int32_t  s12     = (int32_t)(hits[i + 12u].pos1 >> 1) - 32;
                uint32_t noff_12 = (uint32_t)(s12 > 0 ? s12 : 0);
                _mm_prefetch((const char *)(t_cls + noff_12),        _MM_HINT_T0);
                _mm_prefetch((const char *)(t_cls + noff_12 + 48u),  _MM_HINT_T0);
            }

            uint32_t pos1 = hits[i].pos1;
            uint32_t key  = hits[i].key;
            uint32_t rel2 = key >> 4;
            uint32_t pos2 = sb_p2_base + rel2;
            uint32_t b    = rel2 >> w_shift;
            uint32_t hd   = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
            uint32_t lhd  = hd - hd_beg;
            const uint64_t *row = (gsh < 32u) ? (my_grid + ((size_t)lhd << gsh))
                                              : (my_grid + (size_t)lhd * grid_words);
            int is_nbr = ((b - 1u) >= n_bins_m2) || p2_grid_has_neighbor_fast(row, b, n_bins);

            const int32_t  diag          = (int32_t)pos1 - (int32_t)pos2;
            const int64_t  rlim          = (int64_t)q_len + (int64_t)diag;
            const uint32_t stop_r        = ((int64_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
            const uint32_t max_r         = stop_r - pos1;
            const uint32_t unclip_stop_l = (diag > 0) ? (uint32_t)diag : 0u;
            const uint32_t unclip_max_l  = pos1 - unclip_stop_l;

            uint32_t rscan = 0u;
            int is_cand = 0;

            if (__builtin_expect((max_r >= 32u) & (unclip_max_l >= 64u), 1)) {
                const uint32_t p1_odd = pos1 & 1u;
                __m512i vraw96  = _mm512_loadu_si512((const void *)(t_cls + ((pos1 - 64u) >> 1)));
                __m512i v_even  = _mm512_slli_epi16(_mm512_and_si512(vraw96, v_nib_0f), 3);
                __m512i v_odd   = _mm512_and_si512(_mm512_srli_epi16(vraw96, 1), v_nib_38);
                __m256i vr_t    = cli_unpack_eo_r32(v_even, v_odd, p1_odd);
                __m256i vr8     = _mm256_or_si256(vr_t, _mm256_loadu_si256((const __m256i *)(q_cls + pos2)));
                int pre_vr = -1;
                score pre_need_lb = 0;
                int32_t pre_lscore64 = 0, pre_lrel64 = 0;

#if defined(__AVX512VL__)
                if (__builtin_expect(!is_nbr && allow_vnni_r, 1)) {
#if defined(__AVX512VBMI__)
                    __m256i vs8_r = _mm512_castsi512_si256(
                        _mm512_permutexvar_epi8(_mm512_castsi256_si512(vr8), v_sub8));
#else
                    __mmask32 kr16 = _mm256_test_epi8_mask(vr8, _mm256_set1_epi8(16));
                    __mmask32 kr32 = _mm256_test_epi8_mask(vr8, _mm256_set1_epi8(32));
                    __m256i rr01   = _mm256_mask_shuffle_epi8(
                        _mm256_shuffle_epi8(_mm512_castsi512_si256(v_s8_0), vr8), kr16,
                        _mm512_castsi512_si256(v_s8_1), vr8);
                    __m256i rr23   = _mm256_mask_shuffle_epi8(
                        _mm256_shuffle_epi8(_mm512_castsi512_si256(v_s8_2), vr8), kr16,
                        _mm512_castsi512_si256(v_s8_3), vr8);
                    __m256i vs8_r  = _mm256_mask_mov_epi8(rr01, kr32, rr23);
#endif
                    uint32_t hs32     = (uint32_t)_mm256_cmpeq_epi8_mask(vs8_r, v_neg128_256);
#ifdef __BMI__
                    uint32_t u_stop_r = _tzcnt_u32(hs32);
#else
                    uint32_t u_stop_r = hs32 ? (uint32_t)__builtin_ctz(hs32) : 32u;
#endif
                    uint32_t zmask_r  = (uint32_t)(((1ULL << u_stop_r) - 1ULL) & 0xFFFFFFFFULL);
                    uint32_t hd_bit_r = (1u << (u_stop_r >> 2)) & 0xFFu;
                    vs8_r = _mm256_maskz_mov_epi8((__mmask32)zmask_r, vs8_r);

#if defined(__AVX512VNNI__)
                    __m256i p1 = _mm256_dpbusd_epi32(v_zero_256, v_rw1_256, vs8_r);
                    __m256i p2 = _mm256_dpbusd_epi32(v_zero_256, v_rw2_256, vs8_r);
                    __m256i p3 = _mm256_dpbusd_epi32(v_zero_256, v_rw3_256, vs8_r);
                    __m256i s  = _mm256_dpbusd_epi32(v_zero_256, v_rw4_256, vs8_r);
#else
                    // Pure AVX-512BW+VL forward 4-prefix sums on Port 0/1 (0 Port-5 shuffles, bit-exact to vpdpbusd):
                    // Dword j holds [byte0=e_{4j+0}, byte1=e_{4j+1}, byte2=e_{4j+2}, byte3=e_{4j+3}].
                    __m256i p1   = _mm256_srai_epi32(_mm256_slli_epi32(vs8_r, 24), 24);
                    __m256i ps_r = _mm256_maddubs_epi16(_mm256_set1_epi8(1), vs8_r);
                    __m256i p2   = _mm256_srai_epi32(_mm256_slli_epi32(ps_r, 16), 16);
                    __m256i s    = _mm256_madd_epi16(ps_r, _mm256_set1_epi16(1));
                    __m256i e3_r = _mm256_srai_epi32(vs8_r, 24);
                    __m256i p3   = _mm256_sub_epi32(s, e3_r);
#endif
                    s = _mm256_add_epi32(s, _mm256_bslli_epi128(s, 4));
                    s = _mm256_add_epi32(s, _mm256_bslli_epi128(s, 8));
                    s = _mm256_mask_add_epi32(s, (__mmask8)0xF0u, s, _mm256_permutexvar_epi32(v_idx3_256, s));
                    __m256i s_prev = _mm256_alignr_epi32(s, v_zero_256, 7);
                    __m256i m01 = _mm256_max_epi32(_mm256_add_epi32(s_prev, p1), _mm256_add_epi32(s_prev, p2));
                    __m256i m23 = _mm256_max_epi32(_mm256_add_epi32(s_prev, p3), s);
                    __m256i m   = _mm256_max_epi32(v_zero_256, _mm256_max_epi32(m01, m23));
                    m = _mm256_max_epi32(m, _mm256_alignr_epi32(m, v_zero_256, 7));
                    m = _mm256_max_epi32(m, _mm256_alignr_epi32(m, v_zero_256, 6));
                    m = _mm256_max_epi32(m, _mm256_alignr_epi32(m, v_zero_256, 4));
                    uint32_t drc_r = (uint32_t)_mm256_cmplt_epi32_mask(s, _mm256_sub_epi32(m, v_xdrop32_256)) | hd_bit_r;
                    if (__builtin_expect(drc_r != 0u, 1)) {
                        uint32_t sb_r = (uint32_t)__builtin_ctz(drc_r);
                        int32_t  rub  = _mm_cvtsi128_si32(_mm256_castsi256_si128(
                            _mm256_permutexvar_epi32(_mm256_set1_epi32((int32_t)sb_r), m)));
                        score need_lb = hsp_s - (score)rub;
                        if (__builtin_expect(need_lb > 0, 1)) {
                            __m512i vl64_pre = v_zero;
                            int vr = cli_vnni_left64_exact4_from_eo(
                                v_even, v_odd, p1_odd, q_cls, pos2, v_zero,
                                CLI_P15_ARGS 1, max_sub, need_lb,
                                &pre_lscore64, &pre_lrel64, &vl64_pre);
                            if (__builtin_expect(vr == 0, 1)) continue;
                            pre_vr      = vr;
                            pre_need_lb = need_lb;
                        }
                    }
                }
#endif
                p2_eval_unclipped_avx512_preloaded(
                    ctx, t_cls, t_len, q_cls, q_len, pos1, pos2,
                    p1_odd, max_r, unclip_max_l, xDrop, hsp_s, max_sub, 2, msub64,
                    v_even, v_odd, vr8,
                    v_sub_lo, v_sub_hi, v_idx_c02, v_idx_c1, v_rev32,
                    v_nib_0f, v_nib_38, v_zero, v_xdrop16, v_neg_xdrop16,
                    CLI_P15_ARGS
                    defer_right_vm, pre_vr, pre_need_lb, pre_lscore64, pre_lrel64,
                    &rscan, &is_cand);
            } else {
                score rscore_tmp = 0;
                p2_eval_unclipped_hit_st(ctx, bctx->t_v, t_cls, t_len, bctx->q_v, q_cls, q_len,
                                         pos1, pos2, hp, &rscan, &rscore_tmp, &is_cand);
            }

            if (__builtin_expect(is_cand || (rscan + seed_len > w_size) || is_nbr, 0)) {
                if (__builtin_expect(rep_n >= rep_c, 0)) {
                    uint32_t nc = rep_c ? rep_c * 2u : 4096u;
                    rep_d = (P2ReplayRec *)realloc(rep_d, (size_t)nc * sizeof(P2ReplayRec));
                    if (!rep_d) { perror("realloc P2ReplayVec leaf"); exit(1); }
                    rep_c = nc;
                }
                rep_d[rep_n].key           = key;
                rep_d[rep_n].pos1          = pos1;
                rep_d[rep_n].right_scanned = rscan;
                rep_d[rep_n].is_cand       = (uint8_t)is_cand;
                rep_n++;
            }
        }
        out_rep->data = rep_d;
        out_rep->len  = rep_n;
        out_rep->cap  = rep_c;
        return;
    }
#endif

    for (uint32_t i = 0u; i < n_hits; i++) {
        uint32_t pos1 = hits[i].pos1;
        uint32_t key  = hits[i].key;
        uint32_t rel2 = key >> 4;
        uint32_t pos2 = sb_p2_base + rel2;
        uint32_t b    = rel2 >> w_shift;
        uint32_t rscan = 0u;
        score rscore_tmp = 0;
        int is_cand = 0;

        p2_eval_unclipped_hit_st(ctx, bctx->t_v, t_cls, t_len, bctx->q_v, q_cls, q_len,
                                 pos1, pos2, hp, &rscan, &rscore_tmp, &is_cand);

        uint32_t hd = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
        uint32_t lhd = hd - hd_beg;
        if (is_cand || (rscan + seed_len > w_size) || (b == 0u) || (b + 1u >= n_bins) ||
            p2_grid_has_neighbor(my_grid, grid_words, lhd, b, n_bins)) {
            P2ReplayRec rec;
            rec.key           = key;
            rec.pos1          = pos1;
            rec.right_scanned = rscan;
            rec.is_cand       = (uint8_t)is_cand;
            p2_replayvec_push(bctx->out_replay, rec);
        }
    }
    (void)max_sub; (void)xdrop8_safe; (void)has_sentinel; (void)msub64;
}

static inline __attribute__((always_inline)) uint32_t p2_csr_first_lt(
    const uint32_t * restrict parr,
    uint32_t b, uint32_t e, uint32_t lim1
) {
    if (parr[e - 1u] >= lim1) return e;
    if (parr[b] < lim1)       return b;
    uint32_t lo = b, hi = e - 1u;
    while (hi - lo > 1u) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (parr[mid] >= lim1) lo = mid;
        else                   hi = mid;
    }
    return hi;
}

static inline __attribute__((always_inline)) void p2_push_part_wc(
    MtHitVec * restrict row_out,
    CliPackedHit (* restrict wc_sb)[8],
    uint8_t * restrict wc_cnt,
    uint32_t ow,
    uint32_t key,
    uint32_t pos1
) {
    uint8_t c = wc_cnt[ow];
    wc_sb[ow][c].key  = key;
    wc_sb[ow][c].pos1 = pos1;
    c++;
    if (__builtin_expect(c == 8u, 0)) {
        MtHitVec *v = &row_out[ow];
        if (__builtin_expect(v->len + 8u > v->cap, 0)) {
            mt_hitvec_grow_sb64(v);
        }
#if defined(__AVX512F__)
        __m512i vl0 = _mm512_load_si512((const void *)wc_sb[ow]);
        _mm512_stream_si512((void *)(v->data + v->len), vl0);
#elif defined(__AVX2__)
        __m256i vl0 = _mm256_load_si256((const __m256i *)wc_sb[ow]);
        __m256i vl1 = _mm256_load_si256((const __m256i *)(wc_sb[ow] + 4));
        _mm256_stream_si256((__m256i *)(v->data + v->len), vl0);
        _mm256_stream_si256((__m256i *)(v->data + v->len + 4), vl1);
#else
        memcpy(v->data + v->len, wc_sb[ow], 8u * sizeof(CliPackedHit));
#endif
        v->len += 8u;
        c = 0u;
    }
    wc_cnt[ow] = c;
}

static inline void p2_flush_part_wc(
    MtHitVec (* restrict out_sb)[144],
    P2CsrWc * restrict wc,
    uint32_t n_sb,
    uint32_t n_parts
) {
    for (uint32_t sb = 0u; sb < n_sb; sb++) {
        for (uint32_t ow = 0u; ow < n_parts; ow++) {
            uint8_t c = wc->cnt[sb][ow];
            if (c > 0u) {
                MtHitVec *v = &out_sb[sb][ow];
                if (__builtin_expect(v->len + (uint32_t)c > v->cap, 0)) {
                    mt_hitvec_grow_sb64(v);
                }
                memcpy(v->data + v->len, wc->slot[sb][ow], (size_t)c * sizeof(CliPackedHit));
                v->len += (uint32_t)c;
                wc->cnt[sb][ow] = 0u;
            }
        }
    }
    _mm_sfence();
}

static inline uint32_t p2_cfg_csr_parts(int nth) {
    const char *e = getenv("RC_P2_PARTS");
    if (e && e[0]) {
        int v = atoi(e);
        if (v >= 1 && v <= 144) return (uint32_t)v;
    }
    if (nth <= 1) return 64u;
    uint32_t t = (uint32_t)nth;
    if (t <= 16u && (128u % t) == 0u) return 128u;
    uint32_t np;
    if (t <= 72u) {
        np = t * 2u;
        while (np < 72u) np += t;
    } else {
        np = t;
    }
    if (np > 144u) np = 144u;
    if (np < 1u) np = 1u;
    return np;
}

static inline __attribute__((always_inline)) uint32_t p2_hd_to_part(uint32_t hd, uint32_t n_parts) {
    return ((hd >> 3) * n_parts) >> 13;
}

static inline uint32_t p2_part_hd_beg(uint32_t part_id, uint32_t n_parts) {
    if (part_id == 0u) return 0u;
    if (part_id >= n_parts) return 65536u;
    uint32_t q = ((part_id << 13) + n_parts - 1u) / n_parts;
    return q << 3;
}

static __attribute__((hot, noinline)) void p2_csr_stage2_b16l(
    const P2CsrMtJobArg *job,
    int tid, int nth,
    uint32_t part_id, uint32_t sb, uint32_t n_in,
    uint32_t tile_p2_base, uint32_t sb_p2_base, uint32_t sb_qs_end,
    P2HspVec *my_hsps
) {
    FastCliEngine *ctx = job->ctx;
    MtCsrShared   *sh  = job->sh;
    P2MtState     *mt  = job->mt;
    const u8 *t_v      = job->t_v;
    const u8 *t_cls    = job->t_cls;
    const uint32_t t_len = job->t_len;
    const u8 *q_v      = job->q_v;
    const u8 *q_cls    = job->q_cls;
    const uint32_t q_len = job->q_len;
    const uint32_t seed_len = ctx->seed_len;

    cli_ensure_hits_buf(&sh->w_hits_a[tid], &sh->w_hits_b[tid], &sh->w_hits_cap[tid], n_in);
    CliPackedHit * restrict ha = sh->w_hits_a[tid];
    CliPackedHit * restrict hb = sh->w_hits_b[tid];
    CliHspCand *local_cand     = sh->w_local_cand[tid];
    uint32_t max_key_sb = ((sb_qs_end - sb_p2_base) << 4) | 15u;

    if (__builtin_expect(max_key_sb >= (1u << 20), 0)) {
        const uint32_t sub_bits = 20u;
        const uint32_t sub_mask = (1u << sub_bits) - 1u;
        const uint32_t sub_bp_s = sub_bits - 4u;
        uint32_t n_sub = (max_key_sb >> sub_bits) + 1u;
        if (n_sub <= 16u) {
            uint32_t sb_off[17], sb_cur[16];
            memset(sb_off, 0, (size_t)(n_sub + 1u) * sizeof(uint32_t));
            for (int c = 0; c < nth; c++) {
                const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
                const CliPackedHit * restrict src = c_sb[sb][part_id].data;
                const uint32_t cl = c_sb[sb][part_id].len;
                for (uint32_t i = 0u; i < cl; i++) sb_off[src[i].key >> sub_bits]++;
            }
            uint32_t sum = 0u;
            for (uint32_t s = 0u; s < n_sub; s++) {
                uint32_t cnt = sb_off[s];
                sb_off[s] = sum;
                sb_cur[s] = sum;
                sum += cnt;
            }
            sb_off[n_sub] = sum;
            for (int c = 0; c < nth; c++) {
                const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
                const CliPackedHit * restrict src = c_sb[sb][part_id].data;
                const uint32_t cl = c_sb[sb][part_id].len;
                for (uint32_t i = 0u; i < cl; i++) {
                    CliPackedHit h = src[i];
                    uint32_t s = h.key >> sub_bits;
                    h.key &= sub_mask;
                    ha[sb_cur[s]++] = h;
                }
            }
            for (uint32_t s = 0u; s < n_sub; s++) {
                uint32_t b_beg = sb_off[s];
                uint32_t b_len = sb_off[s + 1u] - b_beg;
                if (b_len == 0u) continue;
                CliPackedHit * restrict sub_a = ha + b_beg;
                const CliPackedHit *sub_sorted = sub_a;
                uint32_t s_p2_base = sb_p2_base + (s << sub_bp_s);
                if (b_len <= 64u) {
                    for (uint32_t i = 1u; i < b_len; i++) {
                        CliPackedHit v = sub_a[i];
                        uint32_t j = i;
                        while (j > 0u && sub_a[j - 1u].key > v.key) { sub_a[j] = sub_a[j - 1u]; j--; }
                        sub_a[j] = v;
                    }
                } else {
                    uint32_t cnt0[1024], cnt1[1024];
                    memset(cnt0, 0, sizeof(cnt0));
                    memset(cnt1, 0, sizeof(cnt1));
                    for (uint32_t i = 0u; i < b_len; i++) {
                        uint32_t k = sub_a[i].key;
                        cnt0[k & 1023u]++;
                        cnt1[(k >> 10) & 1023u]++;
                    }
                    uint32_t rsum = 0u;
                    for (uint32_t i = 0u; i < 1024u; i++) { uint32_t v = cnt0[i]; cnt0[i] = rsum; rsum += v; }
                    for (uint32_t i = 0u; i < b_len; i++) { CliPackedHit h = sub_a[i]; hb[cnt0[h.key & 1023u]++] = h; }
                    if (cnt1[(hb[0].key >> 10) & 1023u] == b_len) {
                        sub_sorted = hb;
                    } else {
                        rsum = 0u;
                        for (uint32_t i = 0u; i < 1024u; i++) { uint32_t v = cnt1[i]; cnt1[i] = rsum; rsum += v; }
                        for (uint32_t i = 0u; i < b_len; i++) { CliPackedHit h = hb[i]; sub_a[cnt1[(h.key >> 10) & 1023u]++] = h; }
                        sub_sorted = sub_a;
                    }
                }
                uint32_t cur_h = 0u;
                while (cur_h < b_len) {
                    uint32_t nc;
#if defined(__AVX512BW__)
                    if (__builtin_expect(!job->has_sentinel && ctx->xdrop8_safe == 2 && (b_len - cur_h) >= 16u, 1)) {
                        nc = cli_run_xdrop_batch_b16l_avx512(
                            ctx->diag_tab, sub_sorted, b_len, &cur_h, t_cls, q_cls,
                            job->ep, seed_len, job->hp->xDrop, job->hp->hspThreshold.s, ctx->max_sub,
                            ctx->msub64, ctx->msub8, t_len, q_len, s_p2_base, local_cand);
                    } else
#endif
                    {
                        nc = cli_run_xdrop_batch_leaf(
                            ctx->diag_tab, job->ep, seed_len,
                            job->hp->xDrop, job->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, job->has_sentinel,
                            ctx->msub64, ctx->msub8, job->hp->scoring->sub,
                            t_v, t_cls, t_len, q_v, q_cls, q_len, s_p2_base,
                            sub_sorted, b_len, &cur_h, local_cand);
                    }
                    for (uint32_t m = 0u; m < nc; m++) {
                        CliHspCand hc = local_cand[m];
                        uint32_t hp1, hp2, hln;
                        score hsim;
                        if (cli_eval_hsp_candidate(t_v, q_v, hc.pos1, hc.pos2,
                                                   (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                                   hc.stop_l_pos, hc.stop_r_pos,
                                                   job->hp, &hp1, &hp2, &hln, &hsim)) {
                            uint32_t rk = sub_sorted[hc.hit_idx].key;
                            uint64_t ord = ((uint64_t)((s_p2_base + (rk >> 4)) - tile_p2_base) << 36) |
                                           ((uint64_t)(rk & 15u) << 32) | (uint64_t)(0xFFFFFFFFu - hc.pos1);
                            p2_hspvec_push(my_hsps, ord, hp1, hp2, hln, hsim);
                        }
                    }
                }
            }
            return;
        }
    }

    const CliPackedHit *sub_sorted = ha;
    if (__builtin_expect(n_in <= 64u, 0)) {
        uint32_t w_off = 0u;
        for (int c = 0; c < nth; c++) {
            const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
            uint32_t cl = c_sb[sb][part_id].len;
            if (cl > 0u) {
                memcpy(ha + w_off, c_sb[sb][part_id].data, (size_t)cl * sizeof(CliPackedHit));
                w_off += cl;
            }
        }
        if (n_in > 1u) {
            for (uint32_t i = 1u; i < n_in; i++) {
                CliPackedHit v = ha[i];
                uint32_t j = i;
                while (j > 0u && ha[j - 1u].key > v.key) {
                    ha[j] = ha[j - 1u];
                    j--;
                }
                ha[j] = v;
            }
        }
    } else if (__builtin_expect(max_key_sb < (1u << 20), 1)) {
        uint32_t cnt0[1024], cnt1[1024];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (int c = 0; c < nth; c++) {
            const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
            const CliPackedHit * restrict src = c_sb[sb][part_id].data;
            const uint32_t cl = c_sb[sb][part_id].len;
            for (uint32_t i = 0u; i < cl; i++) {
                uint32_t k = src[i].key;
                cnt0[k & 1023u]++;
                cnt1[(k >> 10) & 1023u]++;
            }
        }
        uint32_t rsum = 0u;
        for (uint32_t i = 0u; i < 1024u; i++) { uint32_t v = cnt0[i]; cnt0[i] = rsum; rsum += v; }
        for (int c = 0; c < nth; c++) {
            const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
            const CliPackedHit * restrict src = c_sb[sb][part_id].data;
            const uint32_t cl = c_sb[sb][part_id].len;
            for (uint32_t i = 0u; i < cl; i++) {
                CliPackedHit h = src[i];
                hb[cnt0[h.key & 1023u]++] = h;
            }
        }
        if (cnt1[(hb[0].key >> 10) & 1023u] == n_in) {
            sub_sorted = hb;
        } else {
            rsum = 0u;
            for (uint32_t i = 0u; i < 1024u; i++) { uint32_t v = cnt1[i]; cnt1[i] = rsum; rsum += v; }
            for (uint32_t i = 0u; i < n_in; i++) {
                CliPackedHit h = hb[i];
                ha[cnt1[(h.key >> 10) & 1023u]++] = h;
            }
            sub_sorted = ha;
        }
    } else {
        uint32_t w_off = 0u;
        for (int c = 0; c < nth; c++) {
            const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
            uint32_t cl = c_sb[sb][part_id].len;
            if (cl > 0u) {
                memcpy(ha + w_off, c_sb[sb][part_id].data, (size_t)cl * sizeof(CliPackedHit));
                w_off += cl;
            }
        }
        sub_sorted = cli_radix_sort_hits(ha, hb, n_in, max_key_sb);
    }

    uint32_t cur_h = 0u;
    while (cur_h < n_in) {
        uint32_t nc;
#if defined(__AVX512BW__)
        if (__builtin_expect(!job->has_sentinel && ctx->xdrop8_safe == 2 && (n_in - cur_h) >= 16u, 1)) {
            nc = cli_run_xdrop_batch_b16l_avx512(
                ctx->diag_tab, sub_sorted, n_in, &cur_h, t_cls, q_cls,
                job->ep, seed_len, job->hp->xDrop, job->hp->hspThreshold.s, ctx->max_sub,
                ctx->msub64, ctx->msub8, t_len, q_len, sb_p2_base, local_cand);
        } else
#endif
        {
            nc = cli_run_xdrop_batch_leaf(
                ctx->diag_tab, job->ep, seed_len,
                job->hp->xDrop, job->hp->hspThreshold.s, ctx->max_sub, ctx->xdrop8_safe, job->has_sentinel,
                ctx->msub64, ctx->msub8, job->hp->scoring->sub,
                t_v, t_cls, t_len, q_v, q_cls, q_len, sb_p2_base,
                sub_sorted, n_in, &cur_h, local_cand);
        }
        for (uint32_t m = 0u; m < nc; m++) {
            CliHspCand hc = local_cand[m];
            uint32_t hp1, hp2, hln;
            score hsim;
            if (cli_eval_hsp_candidate(t_v, q_v, hc.pos1, hc.pos2,
                                       (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                       hc.stop_l_pos, hc.stop_r_pos,
                                       job->hp, &hp1, &hp2, &hln, &hsim)) {
                uint32_t rk = sub_sorted[hc.hit_idx].key;
                uint64_t ord = ((uint64_t)((sb_p2_base + (rk >> 4)) - tile_p2_base) << 36) |
                               ((uint64_t)(rk & 15u) << 32) | (uint64_t)(0xFFFFFFFFu - hc.pos1);
                p2_hspvec_push(my_hsps, ord, hp1, hp2, hln, hsim);
            }
        }
    }
}

static __attribute__((hot, noinline)) void p2_csr_mt_worker(int tid, int nth, void *varg) {
    const P2CsrMtJobArg *job = (const P2CsrMtJobArg *)varg;
    FastCliEngine *ctx       = job->ctx;
    MtCsrShared *sh          = job->sh;
    P2MtState *mt            = job->mt;

    const char *s2_b16_e  = getenv("RC_P2_S2_B16L");
    const char *w_env1    = getenv("RC_P2_CSR_W");
    const char *w_env2    = getenv("RC_P2_W");
    const int use_s2_b16l = (s2_b16_e && s2_b16_e[0]) ? (s2_b16_e[0] != '0')
                                                      : !((w_env1 && w_env1[0]) || (w_env2 && w_env2[0]));

    const uint32_t seed_len   = ctx->seed_len;
    const uint32_t ag_bits    = ctx->ag_bits;
    const uint32_t ry_buckets = ctx->ry_buckets;
    const uint32_t ag_mask    = (1u << ag_bits) - 1u;
    const uint32_t with_trans = ctx->with_trans;
    const uint64_t * restrict bm   = ctx->csr_bm;
    const uint32_t * restrict rnk  = ctx->csr_rank;
    const uint32_t * restrict coff = ctx->csr_off;
    const uint32_t * restrict parr = ctx->pos_arr;
    const uint16_t * restrict r2b  = ctx->rank_to_ag_bit;
    const uint32_t csr_words  = ctx->csr_words;
    const uint32_t csr_groups = ctx->csr_groups;

    const u8 *t_v        = job->t_v;
    const u8 *t_cls      = job->t_cls;
    const uint32_t t_len = job->t_len;
    const u8 *q_v        = job->q_v;
    const u8 *q_cls      = job->q_cls;
    const uint32_t q_len = job->q_len;
    const uint32_t tile_span = job->tile_span;
    const uint32_t sb_shift  = job->sb_shift;
    const uint32_t sb_bp     = 1u << sb_shift;
    const uint32_t sb_mask   = sb_bp - 1u;
    const uint32_t w_shift   = job->w_shift;
    const uint32_t w_size    = 1u << w_shift;
    const uint32_t grid_words = ((sb_bp >> w_shift) + 31u) >> 5;
    const uint32_t tg_shift  = job->tg_shift;
    const uint32_t n_tg      = job->n_tg;

    const int self_mode      = job->self_mode;
    const uint64_t opp_sum   = job->opp_sum;
    const seqpartition *q_sp = job->q_sp;

    const uint32_t n_parts    = p2_cfg_csr_parts(nth);
    const uint32_t max_hd_cnt = (((8192u + n_parts - 1u) / n_parts) + 1u) << 3;

    const uint32_t need_gwords = max_hd_cnt * grid_words;
    uint64_t * restrict my_grid = mt->w_priv_grid[tid];
    if (!use_s2_b16l) {
        if (need_gwords > mt->w_priv_gcap[tid]) {
            free(mt->w_priv_grid[tid]);
            mt->w_priv_grid[tid] = (uint64_t *)cli_alloc64((size_t)need_gwords * sizeof(uint64_t));
            mt->w_priv_gcap[tid] = need_gwords;
        }
        my_grid = mt->w_priv_grid[tid];
        memset(my_grid, 0, (size_t)max_hd_cnt * grid_words * sizeof(uint64_t));
    }

    const int use_flat_ag   = (ag_bits >= 6u && ag_bits <= 12u);
    const int use_brless_13 = use_flat_ag && (with_trans == 1u && ag_bits == 12u);
    uint32_t ag_off[4097] __attribute__((aligned(64)));
    const uint32_t x0 = r2b[0],  x1 = r2b[1],  x2 = r2b[2],  x3  = r2b[3];
    const uint32_t x4 = r2b[4],  x5 = r2b[5],  x6 = r2b[6],  x7  = r2b[7];
    const uint32_t x8 = r2b[8],  x9 = r2b[9],  x10 = r2b[10], x11 = r2b[11];

    P2CsrWc * restrict my_wc = (P2CsrWc *)mt->csr_wc[tid];
    MtHitVec (* restrict my_out_sb)[144] = (MtHitVec (*)[144])mt->csr_outbox[tid];

    for (uint32_t st_beg = seed_len - 1u; st_beg < q_len; ) {
        uint32_t st_end  = (st_beg + tile_span < q_len) ? (st_beg + tile_span) : q_len;
        uint32_t span    = st_end - st_beg;
        uint32_t p2_base = st_beg + 1u;
        uint32_t n_sb    = ((span - 1u) >> sb_shift) + 1u;
        if (n_sb > 16u) n_sb = 16u;

        if (tid == 0) {
            atomic_store_explicit(&sh->next_ry, 0u, memory_order_relaxed);
            atomic_store_explicit(&mt->next_part, 0u, memory_order_relaxed);
            atomic_store_explicit(&mt->part_ready, 0u, memory_order_relaxed);
        }
        mt->w_hsps[tid].len = 0u;
        for (uint32_t sb = 0u; sb < n_sb; sb++) {
            for (uint32_t p = 0u; p < n_parts; p++) my_out_sb[sb][p].len = 0u;
        }
        double _mp0 = (tid == 0 && g_cli_prof_on) ? cli_now_sec() : 0.0;

        uint32_t c_beg = st_beg + (uint32_t)(((uint64_t)(uint32_t)tid * span) / (uint64_t)(uint32_t)nth);
        uint32_t c_end = st_beg + (uint32_t)(((uint64_t)(uint32_t)(tid + 1) * span) / (uint64_t)(uint32_t)nth);
        if (c_beg < c_end) {
            uint32_t need_q = (c_end - c_beg) + 64u;
            if (need_q > sh->w_qcap[tid]) {
                uint32_t nc = sh->w_qcap[tid] ? sh->w_qcap[tid] * 2u : 16384u;
                while (nc < need_q) nc *= 2u;
                free(sh->w_qpack[tid]);
                free(sh->w_qpk32[tid]);
                sh->w_qpack[tid] = (uint64_t *)cli_alloc64((size_t)nc * sizeof(uint64_t));
                sh->w_qpk32[tid] = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
                sh->w_qcap [tid] = nc;
            }
            uint32_t n_q = cli_extract_seeds_range(ctx, q_v, c_beg, c_end, p2_base, 1u,
                                                   sh->w_qpack[tid], sh->w_ry_cur[tid]);
            if (n_q > 0u) {
                cli_scatter_pk32(sh->w_qpack[tid], n_q, ry_buckets, ag_bits,
                                 sh->w_ry_off[tid], sh->w_ry_cur[tid], sh->w_qpk32[tid]);
            } else {
                memset(sh->w_ry_off[tid], 0, (size_t)(ry_buckets + 1u) * sizeof(uint32_t));
            }
        } else {
            memset(sh->w_ry_off[tid], 0, (size_t)(ry_buckets + 1u) * sizeof(uint32_t));
        }

        cli_spin_barrier_wait(&mt->bar);

        // Stage 1b: Dynamic 16-RY-bucket O(1) L1d flat-AG CSR join -> WC -> csr_outbox[tid][sb][p]
        for (;;) {
            uint32_t ry0 = atomic_fetch_add_explicit(&sh->next_ry, 16u, memory_order_relaxed);
            if (ry0 >= ry_buckets) break;
            uint32_t ry1 = (ry0 + 16u < ry_buckets) ? (ry0 + 16u) : ry_buckets;

            for (uint32_t ry = ry0; ry < ry1; ry++) {
                uint32_t _ry_sh = ry << ag_bits;
                uint32_t w0 = _ry_sh >> 6;
                if (ag_bits >= 6u) {
                    uint32_t w1 = (ry + 1u) << (ag_bits - 6u);
                    uint32_t g1 = (w1 < csr_words) ? rnk[w1] : csr_groups;
                    if (rnk[w0] == g1) continue;
                }
                uint32_t any_q = 0u;
                for (int c = 0; c < nth; c++) {
                    if (sh->w_ry_off[c][ry] != sh->w_ry_off[c][ry + 1u]) { any_q = 1u; break; }
                }
                if (!any_q) continue;

                if (use_flat_ag) {
                    const uint32_t nw = 1u << (ag_bits - 6u);
                    uint32_t g_cur = rnk[w0];
                    for (uint32_t w = 0u; w < nw; w++) {
                        uint64_t word = bm[w0 + w];
                        uint32_t * restrict dst = &ag_off[w << 6];
                        if (word == ~0ULL) {
                            memcpy(dst, &coff[g_cur], 64u * sizeof(uint32_t));
                            g_cur += 64u;
                        } else if (word == 0ULL) {
                            uint32_t cur_p = coff[g_cur];
                            for (uint32_t b = 0u; b < 64u; b++) dst[b] = cur_p;
                        } else {
                            for (uint32_t b = 0u; b < 64u; b++) {
                                dst[b] = coff[g_cur];
                                g_cur += (uint32_t)((word >> b) & 1ULL);
                            }
                        }
                    }
                    ag_off[1u << ag_bits] = coff[g_cur];
                }

                if (self_mode == 0) {
                    if (use_brless_13) {
                        typedef struct { uint32_t b, e, kr; } P2ProbeTriple;
                        for (int c = 0; c < nth; c++) {
                            uint32_t qb = sh->w_ry_off[c][ry], qe = sh->w_ry_off[c][ry + 1u];
                            if (qb == qe) continue;
                            const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                            for (uint32_t qi = qb; qi < qe; qi++) {
                                uint32_t qpk     = qpk_arr[qi];
                                uint32_t _qag    = qpk & ag_mask;
                                uint32_t _rel    = qpk >> ag_bits;
                                uint32_t _p2     = p2_base + _rel;
                                uint32_t _sb_ix  = _rel >> sb_shift;
                                uint32_t _kbase  = (_rel & sb_mask) << 4;
                                MtHitVec *my_out = my_out_sb[_sb_ix];
                                CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];

                                P2ProbeTriple pr[15];
                                uint32_t np = 0u;
#define P2_GATHER_OFF16(slot_expr, rk_val) do { \
    uint32_t _sl = (slot_expr); \
    uint32_t _rb = ag_off[_sl], _re = ag_off[_sl + 1u]; \
    pr[np].b = _rb; pr[np].e = _re; pr[np].kr = _kbase | (rk_val); \
    np += (_rb < _re); \
} while (0)
                                P2_GATHER_OFF16(_qag,       0u);
                                P2_GATHER_OFF16(_qag ^ x0,  1u);
                                P2_GATHER_OFF16(_qag ^ x1,  2u);
                                P2_GATHER_OFF16(_qag ^ x2,  3u);
                                P2_GATHER_OFF16(_qag ^ x3,  4u);
                                P2_GATHER_OFF16(_qag ^ x4,  5u);
                                P2_GATHER_OFF16(_qag ^ x5,  6u);
                                P2_GATHER_OFF16(_qag ^ x6,  7u);
                                P2_GATHER_OFF16(_qag ^ x7,  8u);
                                P2_GATHER_OFF16(_qag ^ x8,  9u);
                                P2_GATHER_OFF16(_qag ^ x9,  10u);
                                P2_GATHER_OFF16(_qag ^ x10, 11u);
                                P2_GATHER_OFF16(_qag ^ x11, 12u);
#undef P2_GATHER_OFF16
                                pr[np].b = 0u; pr[np + 1u].b = 0u;
                                for (uint32_t p = 0u; p < np; p++) {
                                    _mm_prefetch((const char *)(parr + pr[p + 2u].b), _MM_HINT_T0);
                                    uint32_t _b = pr[p].b, _e = pr[p].e, _kr = pr[p].kr;
                                    for (uint32_t _x = _b; _x < _e; _x++) {
                                        uint32_t _p1 = parr[_x];
                                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                        uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                        p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                    }
                                }
                            }
                        }
                    } else if (use_flat_ag) {
                        for (int c = 0; c < nth; c++) {
                            uint32_t qb = sh->w_ry_off[c][ry], qe = sh->w_ry_off[c][ry + 1u];
                            if (qb == qe) continue;
                            const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                            for (uint32_t qi = qb; qi < qe; qi++) {
                                uint32_t qpk     = qpk_arr[qi];
                                uint32_t _qag    = qpk & ag_mask;
                                uint32_t _rel    = qpk >> ag_bits;
                                uint32_t _p2     = p2_base + _rel;
                                uint32_t _sb_ix  = _rel >> sb_shift;
                                uint32_t _kbase  = (_rel & sb_mask) << 4;
                                MtHitVec *my_out = my_out_sb[_sb_ix];
                                CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                uint32_t r0b = ag_off[_qag], r0e = ag_off[_qag + 1u];
                                for (uint32_t _x = r0b; _x < r0e; _x++) {
                                    uint32_t _p1 = parr[_x];
                                    uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                    uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                    p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                }
                                if (with_trans == 1u) {
                                    for (uint32_t _r = 0u; _r < ag_bits; _r++) {
                                        uint32_t _sl = _qag ^ (uint32_t)r2b[_r];
                                        uint32_t rtb = ag_off[_sl], rte = ag_off[_sl + 1u];
                                        uint32_t _kr = _kbase | (_r + 1u);
                                        for (uint32_t _x = rtb; _x < rte; _x++) {
                                            uint32_t _p1 = parr[_x];
                                            uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                            uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                            p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (int c = 0; c < nth; c++) {
                            uint32_t qb = sh->w_ry_off[c][ry], qe = sh->w_ry_off[c][ry + 1u];
                            if (qb == qe) continue;
                            const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                            for (uint32_t qi = qb; qi < qe; qi++) {
                                uint32_t qpk     = qpk_arr[qi];
                                uint32_t _qag    = qpk & ag_mask;
                                uint32_t _rel    = qpk >> ag_bits;
                                uint32_t _p2     = p2_base + _rel;
                                uint32_t _sb_ix  = _rel >> sb_shift;
                                uint32_t _kbase  = (_rel & sb_mask) << 4;
                                MtHitVec *my_out = my_out_sb[_sb_ix];
                                CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                uint32_t _k0     = _ry_sh | _qag;
                                if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) {
                                    uint32_t _g = cli_csr_gid(bm, rnk, _k0);
                                    uint32_t _b = coff[_g], _e = coff[_g + 1u];
                                    for (uint32_t _x = _b; _x < _e; _x++) {
                                        uint32_t _p1 = parr[_x];
                                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                        uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                        p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                    }
                                }
                                if (with_trans == 1u) {
                                    for (uint32_t _r = 0u; _r < ag_bits; _r++) {
                                        uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]);
                                        if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) {
                                            uint32_t _g  = cli_csr_gid(bm, rnk, _kt);
                                            uint32_t _b  = coff[_g], _e = coff[_g + 1u];
                                            uint32_t _kr = _kbase | (_r + 1u);
                                    for (uint32_t _x = _b; _x < _e; _x++) {
                                                uint32_t _p1 = parr[_x];
                                                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                                uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                                p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    uint32_t part_ix = 0u;
                    if (use_brless_13) {
                        typedef struct { uint32_t b, e, kr; } P2ProbeTriple;
                        for (int c = 0; c < nth; c++) {
                            uint32_t qb = sh->w_ry_off[c][ry], qe = sh->w_ry_off[c][ry + 1u];
                            if (qb == qe) continue;
                            const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                            for (uint32_t qi = qb; qi < qe; qi++) {
                                uint32_t qpk     = qpk_arr[qi];
                                uint32_t _qag    = qpk & ag_mask;
                                uint32_t _rel    = qpk >> ag_bits;
                                uint32_t _p2     = p2_base + _rel;
                                uint32_t _sb_ix  = _rel >> sb_shift;
                                uint32_t _kbase  = (_rel & sb_mask) << 4;
                                MtHitVec *my_out = my_out_sb[_sb_ix];
                                CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                uint32_t _lim1   = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix);

                                P2ProbeTriple pr[15];
                                uint32_t np = 0u;
#define P2_GATHER_SELF16(slot_expr, rk_val) do { \
    uint32_t _sl = (slot_expr); \
    uint32_t _rb = ag_off[_sl], _re = ag_off[_sl + 1u]; \
    pr[np].b = _rb; pr[np].e = _re; pr[np].kr = _kbase | (rk_val); \
    np += (_rb < _re); \
} while (0)
                                P2_GATHER_SELF16(_qag,       0u);
                                P2_GATHER_SELF16(_qag ^ x0,  1u);
                                P2_GATHER_SELF16(_qag ^ x1,  2u);
                                P2_GATHER_SELF16(_qag ^ x2,  3u);
                                P2_GATHER_SELF16(_qag ^ x3,  4u);
                                P2_GATHER_SELF16(_qag ^ x4,  5u);
                                P2_GATHER_SELF16(_qag ^ x5,  6u);
                                P2_GATHER_SELF16(_qag ^ x6,  7u);
                                P2_GATHER_SELF16(_qag ^ x7,  8u);
                                P2_GATHER_SELF16(_qag ^ x8,  9u);
                                P2_GATHER_SELF16(_qag ^ x9,  10u);
                                P2_GATHER_SELF16(_qag ^ x10, 11u);
                                P2_GATHER_SELF16(_qag ^ x11, 12u);
#undef P2_GATHER_SELF16
                                pr[np].b = 0u; pr[np + 1u].b = 0u;
                                for (uint32_t p = 0u; p < np; p++) {
                                    _mm_prefetch((const char *)(parr + pr[p + 2u].b), _MM_HINT_T0);
                                    uint32_t _b = pr[p].b, _e = pr[p].e, _kr = pr[p].kr;
                                    uint32_t _s = p2_csr_first_lt(parr, _b, _e, _lim1);
                                    for (uint32_t _x = _s; _x < _e; _x++) {
                                        uint32_t _p1 = parr[_x];
                                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                        uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                        p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                    }
                                }
                            }
                        }
                    } else if (use_flat_ag) {
                        for (int c = 0; c < nth; c++) {
                            uint32_t qb = sh->w_ry_off[c][ry], qe = sh->w_ry_off[c][ry + 1u];
                            if (qb == qe) continue;
                            const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                            for (uint32_t qi = qb; qi < qe; qi++) {
                                uint32_t qpk     = qpk_arr[qi];
                                uint32_t _qag    = qpk & ag_mask;
                                uint32_t _rel    = qpk >> ag_bits;
                                uint32_t _p2     = p2_base + _rel;
                                uint32_t _sb_ix  = _rel >> sb_shift;
                                uint32_t _kbase  = (_rel & sb_mask) << 4;
                                MtHitVec *my_out = my_out_sb[_sb_ix];
                                CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                uint32_t _lim1   = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix);
                                uint32_t r0b = ag_off[_qag], r0e = ag_off[_qag + 1u];
                                if (r0b < r0e) {
                                    uint32_t _s = p2_csr_first_lt(parr, r0b, r0e, _lim1);
                                    for (uint32_t _x = _s; _x < r0e; _x++) {
                                        uint32_t _p1 = parr[_x];
                                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                        uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                        p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                    }
                                }
                                if (with_trans == 1u) {
                                    for (uint32_t _r = 0u; _r < ag_bits; _r++) {
                                        uint32_t _sl = _qag ^ (uint32_t)r2b[_r];
                                        uint32_t rtb = ag_off[_sl], rte = ag_off[_sl + 1u];
                                        if (rtb < rte) {
                                            uint32_t _s  = p2_csr_first_lt(parr, rtb, rte, _lim1);
                                            uint32_t _kr = _kbase | (_r + 1u);
                                            for (uint32_t _x = _s; _x < rte; _x++) {
                                                uint32_t _p1 = parr[_x];
                                                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                                uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                                p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for (int c = 0; c < nth; c++) {
                            uint32_t qb = sh->w_ry_off[c][ry], qe = sh->w_ry_off[c][ry + 1u];
                            if (qb == qe) continue;
                            const uint32_t * restrict qpk_arr = sh->w_qpk32[c];
                            for (uint32_t qi = qb; qi < qe; qi++) {
                                uint32_t qpk     = qpk_arr[qi];
                                uint32_t _qag    = qpk & ag_mask;
                                uint32_t _rel    = qpk >> ag_bits;
                                uint32_t _p2     = p2_base + _rel;
                                uint32_t _sb_ix  = _rel >> sb_shift;
                                uint32_t _kbase  = (_rel & sb_mask) << 4;
                                MtHitVec *my_out = my_out_sb[_sb_ix];
                                CliPackedHit (*wc_sb)[8] = my_wc->slot[_sb_ix];
                                uint8_t *wc_cnt          = my_wc->cnt[_sb_ix];
                                uint32_t _lim1   = cli_self_lim1(_p2, self_mode, opp_sum, seed_len, q_sp, &part_ix);
                                uint32_t _k0     = _ry_sh | _qag;
                                if ((bm[_k0 >> 6] >> (_k0 & 63u)) & 1ULL) {
                                    uint32_t _g = cli_csr_gid(bm, rnk, _k0);
                                    uint32_t _b = coff[_g], _e = coff[_g + 1u];
                                    uint32_t _s = p2_csr_first_lt(parr, _b, _e, _lim1);
                                    for (uint32_t _x = _s; _x < _e; _x++) {
                                        uint32_t _p1 = parr[_x];
                                        uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                        uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                        p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kbase, _p1);
                                    }
                                }
                                if (with_trans == 1u) {
                                    for (uint32_t _r = 0u; _r < ag_bits; _r++) {
                                        uint32_t _kt = _ry_sh | (_qag ^ (uint32_t)r2b[_r]);
                                        if ((bm[_kt >> 6] >> (_kt & 63u)) & 1ULL) {
                                            uint32_t _g  = cli_csr_gid(bm, rnk, _kt);
                                            uint32_t _b  = coff[_g], _e = coff[_g + 1u];
                                            uint32_t _s  = p2_csr_first_lt(parr, _b, _e, _lim1);
                                            uint32_t _kr = _kbase | (_r + 1u);
                                    for (uint32_t _x = _s; _x < _e; _x++) {
                                                uint32_t _p1 = parr[_x];
                                                uint32_t _hd = ((uint32_t)((int32_t)_p1 - (int32_t)_p2)) & CLI_DIAG_HASH_MASK;
                                                uint32_t _ow = p2_hd_to_part(_hd, n_parts);
                                                p2_push_part_wc(my_out, wc_sb, wc_cnt, _ow, _kr, _p1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        p2_flush_part_wc(my_out_sb, my_wc, n_sb, n_parts);
        if (job->use_lpt) {
            for (uint32_t p = 0u; p < n_parts; p++) {
                uint32_t s = 0u;
                for (uint32_t sb = 0u; sb < n_sb; sb++) s += my_out_sb[sb][p].len;
                mt->csr_part_cnt[tid][p] = s;
            }
        }

        cli_spin_barrier_wait(&mt->bar);
        double _mp1 = (tid == 0 && g_cli_prof_on) ? cli_now_sec() : 0.0;
        if (tid == 0 && g_cli_prof_on) g_prof_mtp1_s += (_mp1 - _mp0);

        if (job->use_lpt) {
            if (tid == 0) {
                uint64_t lpt[144];
                uint32_t act = 0u;
                for (uint32_t p = 0u; p < n_parts; p++) {
                    uint32_t tot_p = 0u;
                    for (int c = 0; c < nth; c++) tot_p += mt->csr_part_cnt[c][p];
                    if (tot_p > 0u) {
                        lpt[act++] = ((uint64_t)tot_p << 8) | (uint64_t)p;
                    }
                }
                for (uint32_t a = 1u; a < act; a++) {
                    uint64_t v = lpt[a];
                    uint32_t b = a;
                    while (b > 0u && lpt[b - 1u] < v) {
                        lpt[b] = lpt[b - 1u];
                        b--;
                    }
                    lpt[b] = v;
                }
                for (uint32_t a = 0u; a < act; a++) mt->part_order[a] = (uint32_t)(lpt[a] & 0xFFu);
                mt->active_parts = act;
                atomic_store_explicit(&mt->part_ready, 1u, memory_order_release);
            } else {
                while (atomic_load_explicit(&mt->part_ready, memory_order_acquire) == 0u) {
#if defined(__x86_64__) || defined(__i386__)
                    _mm_pause();
#endif
                }
            }
        }

        // Stage 2: Dynamic partition stealing directly from csr_outbox[0..nth-1][sb][p] (ZERO copy!)
        const uint32_t act_parts = job->use_lpt ? mt->active_parts : n_parts;
        const uint32_t grid_shift = ((grid_words & (grid_words - 1u)) == 0u) ? (uint32_t)__builtin_ctz(grid_words) : 0xFFu;
        P2ReplayVec *my_replay = &mt->w_replay[tid];
        P2HspVec    *my_hsps   = &mt->w_hsps[tid];
        for (;;) {
            uint32_t oidx = atomic_fetch_add_explicit(&mt->next_part, 1u, memory_order_relaxed);
            if (oidx >= act_parts) break;
            uint32_t part_id = job->use_lpt ? mt->part_order[oidx] : oidx;

            uint32_t hd_beg = p2_part_hd_beg(part_id, n_parts);
            uint32_t hd_end = p2_part_hd_beg(part_id + 1u, n_parts);
            uint32_t hd_cnt = hd_end - hd_beg;
            uint32_t * restrict my_drop_ub = mt->part_drop_ub + hd_beg;

            for (uint32_t sb = 0u; sb < n_sb; sb++) {
                uint32_t sb_qs_beg = st_beg + (sb << sb_shift);
                if (sb_qs_beg >= st_end) break;
                uint32_t n_in = 0u;
                for (int c = 0; c < nth; c++) {
                    const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
                    n_in += c_sb[sb][part_id].len;
                }
                if (n_in == 0u) continue;

                uint32_t sb_qs_end = (sb_qs_beg + sb_bp < st_end) ? (sb_qs_beg + sb_bp) : st_end;
                uint32_t sb_p2_base = sb_qs_beg + 1u;
                uint32_t n_bins = ((sb_qs_end - sb_p2_base) >> w_shift) + 1u;

                my_replay->len = 0u;
                P2BatchCtx bctx;
                bctx.ctx        = ctx;
                bctx.t_v        = t_v;
                bctx.q_v        = q_v;
                bctx.hp         = job->hp;
                bctx.my_grid    = my_grid;
                bctx.out_replay = my_replay;
                bctx.grid_words = grid_words;
                bctx.hd_beg     = hd_beg;
                bctx.sb_p2_base = sb_p2_base;
                bctx.w_shift    = w_shift;
                bctx.w_size     = w_size;
                bctx.n_bins     = n_bins;

                if (use_s2_b16l) {
                    p2_csr_stage2_b16l(job, tid, nth, part_id, sb, n_in, p2_base, sb_p2_base, sb_qs_end, my_hsps);
                    continue;
                }

                if (n_tg <= 1u) {
                    for (int c = 0; c < nth; c++) {
                        const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
                        const CliPackedHit * restrict src = c_sb[sb][part_id].data;
                        const uint32_t cl = c_sb[sb][part_id].len;
                        for (uint32_t i = 0u; i < cl; i++) {
                            uint32_t pos1 = src[i].pos1;
                            uint32_t rel2 = src[i].key >> 4;
                            uint32_t pos2 = sb_p2_base + rel2;
                            uint32_t hd   = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            p2_grid_mark_sh(my_grid, grid_shift, grid_words,
                                            hd - hd_beg, rel2 >> w_shift);
                        }
                    }
                    for (int c = 0; c < nth; c++) {
                        const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
                        const CliPackedHit * restrict src = c_sb[sb][part_id].data;
                        const uint32_t cl = c_sb[sb][part_id].len;
                        if (cl > 0u) {
                            p2_eval_tg_batch_leaf(&bctx, t_cls, t_len, q_cls, q_len, job->has_sentinel, src, cl);
                        }
                    }
                } else {
                    if (n_in > mt->w_tg_cap[tid]) {
                        uint32_t nc = mt->w_tg_cap[tid] ? mt->w_tg_cap[tid] * 2u : 16384u;
                        while (nc < n_in) nc *= 2u;
                        free(mt->w_tg_hits[tid]);
                        mt->w_tg_hits[tid] = (CliPackedHit *)cli_alloc64((size_t)nc * sizeof(CliPackedHit));
                        mt->w_tg_cap[tid]  = nc;
                    }
                    CliPackedHit * restrict tg_hits = mt->w_tg_hits[tid];

                    uint32_t tg_off[65];
                    uint32_t tg_cur[64];
                    memset(tg_off, 0, (size_t)(n_tg + 1u) * sizeof(uint32_t));

                    for (int c = 0; c < nth; c++) {
                        const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
                        const CliPackedHit * restrict src = c_sb[sb][part_id].data;
                        const uint32_t cl = c_sb[sb][part_id].len;
                        for (uint32_t i = 0u; i < cl; i++) {
                            uint32_t pos1 = src[i].pos1;
                            uint32_t rel2 = src[i].key >> 4;
                            uint32_t pos2 = sb_p2_base + rel2;
                            uint32_t hd   = ((uint32_t)((int32_t)pos1 - (int32_t)pos2)) & CLI_DIAG_HASH_MASK;
                            p2_grid_mark_sh(my_grid, grid_shift, grid_words,
                                            hd - hd_beg, rel2 >> w_shift);
                            tg_off[pos1 >> tg_shift]++;
                        }
                    }
                    uint32_t gsum = 0u;
                    for (uint32_t tg = 0u; tg < n_tg; tg++) {
                        uint32_t cnt = tg_off[tg];
                        tg_off[tg] = gsum;
                        tg_cur[tg] = gsum;
                        gsum += cnt;
                    }
                    tg_off[n_tg] = gsum;

                    for (int c = 0; c < nth; c++) {
                        const MtHitVec (*c_sb)[144] = (const MtHitVec (*)[144])mt->csr_outbox[c];
                        const CliPackedHit * restrict src = c_sb[sb][part_id].data;
                        const uint32_t cl = c_sb[sb][part_id].len;
                        for (uint32_t i = 0u; i < cl; i++) {
                            CliPackedHit h = src[i];
                            tg_hits[tg_cur[h.pos1 >> tg_shift]++] = h;
                        }
                    }
                    for (int32_t tg = (int32_t)n_tg - 1; tg >= 0; tg--) {
                        uint32_t ib = tg_off[tg];
                        uint32_t ie = tg_off[tg + 1];
                        if (ib < ie) {
                            p2_eval_tg_batch_leaf(&bctx, t_cls, t_len, q_cls, q_len, job->has_sentinel,
                                                  tg_hits + ib, ie - ib);
                        }
                    }
                }

                if (my_replay->len > 0u) {
                    uint32_t n_rep = my_replay->len;
                    if (n_rep > mt->w_rcap[tid]) {
                        uint32_t nc = mt->w_rcap[tid] ? mt->w_rcap[tid] * 2u : 4096u;
                        while (nc < n_rep) nc *= 2u;
                        free(mt->w_ra[tid]);
                        free(mt->w_rb[tid]);
                        mt->w_ra[tid]   = (P2ReplayRec *)cli_alloc64((size_t)nc * sizeof(P2ReplayRec));
                        mt->w_rb[tid]   = (P2ReplayRec *)cli_alloc64((size_t)nc * sizeof(P2ReplayRec));
                        mt->w_rcap[tid] = nc;
                    }
                    uint32_t max_key = ((sb_qs_end - sb_p2_base) << 4) | 15u;
                    P2ReplayRec *sorted = p2_sort_replay_ord(my_replay->data, mt->w_rb[tid], n_rep, max_key);
                    for (uint32_t r = 0u; r < n_rep; r++) {
                        const P2ReplayRec rec = sorted[r];
                        uint32_t pos1 = rec.pos1;
                        uint32_t pos2 = sb_p2_base + (rec.key >> 4);
                        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
                        uint32_t hd   = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;
                        uint32_t lhd  = hd - hd_beg;
                        const uint32_t ep = job->ep;

                        uint64_t entry = ctx->diag_tab[hd];
                        uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
                        if (oldDiagEnd > pos2 - seed_len) continue;

                        uint32_t extent = pos2 + rec.right_scanned;
                        uint32_t newDiagEnd = (extent > oldDiagEnd) ? extent : oldDiagEnd;
                        ctx->diag_tab[hd] = ((uint64_t)ep << 32) | (uint64_t)newDiagEnd;

                        if (!rec.is_cand) continue;

                        uint32_t cur_old = oldDiagEnd;
                        int64_t  sl64    = (int64_t)cur_old + (int64_t)diag;
                        uint32_t stop_l_cur = (sl64 > 0) ? (uint32_t)sl64 : 0u;
                        uint32_t unclip_stop_l = (diag > 0) ? (uint32_t)diag : 0u;
                        if (stop_l_cur < unclip_stop_l) stop_l_cur = unclip_stop_l;

                        uint32_t max_l_cur = pos1 - stop_l_cur;
                        const score xDrop  = job->hp->xDrop;
                        const scorerow *raw_sub = job->hp->scoring->sub;
                        const int use_cls  = (t_cls != NULL && q_cls != NULL && ctx->xdrop16_safe);
                        const int has_sent = job->has_sentinel;
                        score lrun = 0, lbest = 0;
                        uint32_t lsc = 0u;
                        if (use_cls) {
                            const int16_t *msub64 = ctx->msub64;
                            while (lsc < max_l_cur && lrun >= lbest - xDrop) {
                                int16_t sv16 = msub64[cli_tcls4_scalar(t_cls, pos1 - 1u - lsc) | q_cls[pos2 - 1u - lsc]];
                                score sv = (has_sent && sv16 > 16384) ? raw_sub[t_v[pos1 - 1u - lsc]][q_v[pos2 - 1u - lsc]] : (score)sv16;
                                lrun += sv;
                                lsc++;
                                if (lrun > lbest) lbest = lrun;
                            }
                        } else {
                            while (lsc < max_l_cur && lrun >= lbest - xDrop) {
                                lrun += raw_sub[t_v[pos1 - 1u - lsc]][q_v[pos2 - 1u - lsc]];
                                lsc++;
                                if (lrun > lbest) lbest = lrun;
                            }
                        }

                        uint32_t l_reach = pos2 - lsc;
                        if (l_reach > cur_old) {
                            if (l_reach <= my_drop_ub[lhd]) {
                                uint32_t r_beg = (l_reach > w_size + 1u) ? (l_reach - w_size - 1u) : (seed_len - 1u);
                                if (r_beg < seed_len - 1u) r_beg = seed_len - 1u;
                                p2_reprobe_range_for_hdiag(ctx, NULL, t_v, t_cls, t_len, q_v, q_cls, q_len, job->hp,
                                                           self_mode, opp_sum, q_sp,
                                                           r_beg, sb_qs_beg, pos2, hd, &cur_old);
                            }
                            uint32_t min_p2 = (l_reach > w_size) ? (l_reach - w_size) : sb_p2_base;
                            if (min_p2 < sb_p2_base) min_p2 = sb_p2_base;
                            if (pos2 > sb_p2_base + w_size) {
                                uint32_t max_p2 = pos2 - w_size;
                                uint32_t b_lo = (min_p2 - sb_p2_base) >> w_shift;
                                uint32_t b_hi = (max_p2 - sb_p2_base) >> w_shift;
                                if (b_hi >= n_bins) b_hi = n_bins - 1u;
                                for (uint32_t bc = b_lo; bc <= b_hi; bc++) {
                                    if (p2_grid_bin_seen1(my_grid, grid_words, lhd, bc) &&
                                        !p2_grid_bin_seen2(my_grid, grid_words, lhd, bc)) {
                                        uint32_t rb = sb_qs_beg + (bc << w_shift);
                                        uint32_t re = rb + w_size;
                                        if (re > sb_qs_end) re = sb_qs_end;
                                        p2_reprobe_range_for_hdiag(ctx, NULL, t_v, t_cls, t_len, q_v, q_cls, q_len, job->hp,
                                                                   self_mode, opp_sum, q_sp,
                                                                   rb, re, pos2, hd, &cur_old);
                                    }
                                }
                            }
                            if (cur_old > newDiagEnd) {
                                ctx->diag_tab[hd] = ((uint64_t)ep << 32) | (uint64_t)cur_old;
                            }
                        }

                        int64_t final_sl64 = (int64_t)cur_old + (int64_t)diag;
                        uint32_t stop_l_pos = (final_sl64 > 0) ? (uint32_t)final_sl64 : 0u;
                        int64_t final_rl64 = (int64_t)q_len + (int64_t)diag;
                        uint32_t stop_r_pos = ((int64_t)t_len <= final_rl64) ? t_len : (uint32_t)final_rl64;

                        uint32_t hp1, hp2, hln;
                        score hsim;
                        if (cli_eval_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos,
                                                   job->hp, &hp1, &hp2, &hln, &hsim)) {
                            uint64_t strip_ord = ((uint64_t)sb << 56) | ((uint64_t)rec.key << 32) | (uint64_t)(0xFFFFFFFFu - pos1);
                            p2_hspvec_push(my_hsps, strip_ord, hp1, hp2, hln, hsim);
                        }
                    }
                }

                {
                    uint32_t max_w = (n_bins - 1u) >> 5;
                    for (uint32_t lhd = 0u; lhd < hd_cnt; lhd++) {
                        uint64_t *row = &my_grid[(size_t)lhd * grid_words];
                        for (int32_t w = (int32_t)max_w; w >= 0; w--) {
                            uint32_t lo = (uint32_t)row[w];
                            if (lo != 0u) {
                                uint32_t b_hi = ((uint32_t)w << 5) + (31u - (uint32_t)__builtin_clz(lo));
                                uint32_t ub   = sb_p2_base + ((b_hi + 2u) << w_shift);
                                if (ub > my_drop_ub[lhd]) my_drop_ub[lhd] = ub;
                                break;
                            }
                        }
                    }
                    memset(my_grid, 0, (size_t)hd_cnt * grid_words * sizeof(uint64_t));
                }
            }
        }

        cli_spin_barrier_wait(&mt->bar);

        if (tid == 0) {
            uint32_t tot_hsps = 0u;
            for (int w = 0; w < nth; w++) tot_hsps += mt->w_hsps[w].len;
            if (tot_hsps > 0u) {
                if (tot_hsps > mt->merge_cap) {
                    uint32_t nc = mt->merge_cap ? mt->merge_cap * 2u : 1024u;
                    while (nc < tot_hsps) nc *= 2u;
                    mt->merge_buf = (P2HspRec *)realloc(mt->merge_buf, (size_t)nc * sizeof(P2HspRec));
                    if (!mt->merge_buf) { perror("realloc P2 csr merge_buf"); exit(1); }
                    mt->merge_cap = nc;
                }
                uint32_t off = 0u;
                for (int w = 0; w < nth; w++) {
                    uint32_t wl = mt->w_hsps[w].len;
                    if (wl > 0u) {
                        memcpy(mt->merge_buf + off, mt->w_hsps[w].data, (size_t)wl * sizeof(P2HspRec));
                        off += wl;
                    }
                }
                if (tot_hsps > 1u) {
                    p2_sort_hsp_ord(mt->merge_buf, tot_hsps);
                }
                if (job->out_hsps_opt != NULL) {
                    for (uint32_t k = 0u; k < tot_hsps; k++) {
                        P2HspRec h = mt->merge_buf[k];
                        uint64_t glob_ord = ((uint64_t)h.hsp_pos2 << 32) | (uint64_t)k;
                        p2_hspvec_push(job->out_hsps_opt, glob_ord, h.hsp_pos1, h.hsp_pos2, h.hsp_len, h.sim);
                    }
                } else {
                    hitprocinfo *hp = job->hp;
                    if (hp->anchors != NULL && *(hp->anchors) != NULL) {
                        (*(hp->anchors))->haveScores = true;
                    }
                    for (uint32_t k = 0u; k < tot_hsps; k++) {
                        P2HspRec h = mt->merge_buf[k];
                        (*hp->reporter)(hp->reporterInfo, h.hsp_pos1, h.hsp_pos2, h.hsp_len, h.sim);
                    }
                }
            }
        }
        cli_spin_barrier_wait(&mt->bar);
        if (tid == 0 && g_cli_prof_on) {
            double _mp2 = cli_now_sec();
            g_prof_mtp2_s += (_mp2 - _mp1);
        }

        st_beg = st_end;
    }
}

static void p2_search_csr_mt(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    int nth,
    int self_mode, uint64_t opp_sum, const seqpartition *q_sp,
    P2HspVec *out_hsps_opt
) {
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;
    uint32_t max_span_bits = (32u - ctx->ag_bits < 20u) ? (32u - ctx->ag_bits) : 20u;
    uint32_t sb_shift      = p2_cfg_csr_sb_shift(max_span_bits);
    uint32_t max_tile_bits = (sb_shift + 4u < max_span_bits) ? (sb_shift + 4u) : max_span_bits;
    uint32_t span_bits     = (20u < max_tile_bits) ? 20u : max_tile_bits;
    const char *span_e     = getenv("RC_P2_SPAN");
    if (span_e && span_e[0]) {
        long sv = atol(span_e);
        if (sv >= 16384L) {
            uint32_t b = 14u;
            while ((1UL << (b + 1u)) <= (unsigned long)sv && b < max_tile_bits) b++;
            span_bits = (b >= sb_shift) ? b : sb_shift;
        }
    }
    uint32_t tile_span     = 1u << span_bits;
    uint32_t w_shift       = p2_cfg_csr_w_shift();

    uint32_t l3_tile_bp = cli_get_l3_tile_bases(t_len);
    uint32_t tg_shift   = 19u;
    uint32_t n_tg       = 1u;
    const char *tg_e    = getenv("RC_P2_TG_SHIFT");
    if (tg_e && tg_e[0]) {
        int ts = atoi(tg_e);
        if (ts >= 17 && ts <= 26) {
            tg_shift = (uint32_t)ts;
            while (tg_shift < 30u && (t_len >> tg_shift) >= 64u) tg_shift++;
            n_tg = ((t_len - 1u) >> tg_shift) + 1u;
        }
    } else if (l3_tile_bp > 0u && t_len > l3_tile_bp) {
        while (tg_shift < 30u && (t_len >> tg_shift) >= 64u) tg_shift++;
        n_tg = ((t_len - 1u) >> tg_shift) + 1u;
    }

    cli_reset_diag_hash(ctx);
    MtCsrShared *sh = cli_ensure_mt_pool(ctx, nth);
    P2MtState   *mt = p2_ensure_mt_state(ctx, nth);
    const char *s2_b16_e = getenv("RC_P2_S2_B16L");
    const char *w_env1   = getenv("RC_P2_CSR_W");
    const char *w_env2   = getenv("RC_P2_W");
    const int use_s2_b16l = (s2_b16_e && s2_b16_e[0]) ? (s2_b16_e[0] != '0')
                                                      : !((w_env1 && w_env1[0]) || (w_env2 && w_env2[0]));
    if (!use_s2_b16l) {
        memset(mt->part_drop_ub, 0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
    }
    cli_spin_barrier_init(&mt->bar, (uint32_t)nth);

    P2CsrMtJobArg job;
    job.ctx          = ctx;
    job.sh           = sh;
    job.mt           = mt;
    job.t_v          = t_v;
    job.t_cls        = t_cls;
    job.t_len        = t_len;
    job.q_v          = q_v;
    job.q_cls        = q_cls;
    job.q_len        = q_len;
    job.hp           = hp;
    job.self_mode    = self_mode;
    job.has_sentinel = (ctx->t_has_sent | ctx->q_has_sent);
    job.opp_sum      = opp_sum;
    job.q_sp         = q_sp;
    job.out_hsps_opt = out_hsps_opt;
    job.ep           = ctx->cur_epoch;
    const char *lpt_e = getenv("RC_P2_LPT");
    job.use_lpt      = (lpt_e && lpt_e[0] == '0') ? 0 : 1;
    job.tile_span    = tile_span;
    job.sb_shift     = sb_shift;
    job.w_shift      = w_shift;
    job.tg_shift     = tg_shift;
    job.n_tg         = n_tg;

    cli_pool_parallel_run(p2_csr_mt_worker, &job, nth);
}

#ifdef RC_ENABLE_CUDA
#include "p2_cuda_hybrid.h"
#endif

static void p2_search_strand_mt(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp,
    int nth,
    int self_mode, uint64_t opp_sum, const seqpartition *q_sp,
    P2HspVec *out_hsps_opt
) {
    if (t_len < ctx->seed_len || q_len < ctx->seed_len) return;
#ifdef RC_ENABLE_CUDA
    if (p2_try_cuda_hybrid_search(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hp,
                                  nth, self_mode, opp_sum, q_sp, out_hsps_opt)) {
        return;
    }
#endif
    if (ctx->use_csr && ctx->csr_bm != NULL && t_cls != NULL && q_cls != NULL &&
        ctx->n_t_seeds >= 4096u && (q_len - ctx->seed_len + 1u) >= 4096u &&
        p2_cfg_q_super_bp() >= 16384u) {
        const char *no_csr = getenv("RC_P2_NO_CSR");
        if (!no_csr || no_csr[0] != '1') {
            p2_search_csr_mt(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hp,
                             nth < 1 ? 1 : nth, self_mode, opp_sum, q_sp, out_hsps_opt);
            return;
        }
    }
    if (nth <= 1) {
        p2_search_strand_st(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hp,
                            self_mode, opp_sum, q_sp, out_hsps_opt);
        return;
    }
    if (nth > CLI_MAX_THREADS) nth = CLI_MAX_THREADS;

    P2TargetTiles *pt = p2_ensure_target_tiles(ctx, t_v, t_len, nth);
    if (!pt || pt->n_t_seeds == 0u) return;

    cli_reset_diag_hash(ctx);
    P2MtState *mt = p2_ensure_mt_state(ctx, nth);

    const uint32_t q_super_bp = p2_cfg_q_super_bp();
    const uint32_t w_shift    = p2_cfg_w_shift();
    const uint32_t w_size     = 1u << w_shift;
    const uint32_t n_bins_max = (q_super_bp >> w_shift) + 2u;
    const uint32_t grid_words = (n_bins_max + 31u) >> 5;

    if (grid_words > mt->grid_words_cap) {
        free(mt->grid);
        mt->grid = (uint64_t *)cli_alloc64((size_t)CLI_DIAG_HASH_SIZE * grid_words * sizeof(uint64_t));
        mt->grid_words_cap = grid_words;
    }
    memset(mt->prev_drop_ub, 0, CLI_DIAG_HASH_SIZE * sizeof(uint32_t));
    cli_spin_barrier_init(&mt->bar, (uint32_t)nth);

    P2MtJobArg job;
    job.ctx          = ctx;
    job.pt           = pt;
    job.mt           = mt;
    job.t_v          = t_v;
    job.t_cls        = t_cls;
    job.t_len        = t_len;
    job.q_v          = q_v;
    job.q_cls        = q_cls;
    job.q_len        = q_len;
    job.hp           = hp;
    job.self_mode    = self_mode;
    job.opp_sum      = opp_sum;
    job.q_sp         = q_sp;
    job.out_hsps_opt = out_hsps_opt;
    job.ep           = ctx->cur_epoch;
    job.q_super_bp   = q_super_bp;
    job.w_shift      = w_shift;
    job.w_size       = w_size;
    job.grid_words   = grid_words;
    job.n_bins_max   = n_bins_max;

    cli_pool_parallel_run(p2_mt_worker, &job, nth);
}

// ============================================================================
// L3 Shadow Mode Comparator (v6 Baseline vs P2 2D-Tiled Sparse Replay)
// ============================================================================
typedef struct {
    P2HspVec     *vec;
    hitprocinfo  *inner_hp;
    int           forward_to_inner;
} P2ShadowSink;

static u32 p2_shadow_reporter_cb(void *info, unspos pos1, unspos pos2, unspos len, score sim) {
    P2ShadowSink *s = (P2ShadowSink *)info;
    p2_hspvec_push(s->vec, (uint64_t)s->vec->len, (uint32_t)pos1, (uint32_t)pos2, (uint32_t)len, sim);
    if (s->forward_to_inner && s->inner_hp != NULL && s->inner_hp->reporter != NULL) {
        return (*s->inner_hp->reporter)(s->inner_hp->reporterInfo, pos1, pos2, len, sim);
    }
    return len;
}

static void p2_verify_shadow_hsps(
    const char *label,
    uint32_t t_len, uint32_t q_len, int self_mode,
    const P2HspVec *ref_v6, const P2HspVec *p2_vec
) {
    if (ref_v6->len != p2_vec->len) {
        fprintf(stderr,
                "[FATAL::P2_L3_SHADOW] %s HSP count mismatch: v6=%u vs P2=%u (t_len=%u q_len=%u self_mode=%d)\n",
                label, ref_v6->len, p2_vec->len, t_len, q_len, self_mode);
        uint32_t nmin = (ref_v6->len < p2_vec->len) ? ref_v6->len : p2_vec->len;
        for (uint32_t i = 0u; i < nmin && i < 16u; i++) {
            if (ref_v6->data[i].hsp_pos1 != p2_vec->data[i].hsp_pos1 ||
                ref_v6->data[i].hsp_pos2 != p2_vec->data[i].hsp_pos2 ||
                ref_v6->data[i].hsp_len  != p2_vec->data[i].hsp_len ||
                ref_v6->data[i].sim      != p2_vec->data[i].sim) {
                fprintf(stderr, "  First diff at idx %u: v6=(%u,%u,%u,%d) vs P2=(%u,%u,%u,%d)\n",
                        i,
                        ref_v6->data[i].hsp_pos1, ref_v6->data[i].hsp_pos2, ref_v6->data[i].hsp_len, (int)ref_v6->data[i].sim,
                        p2_vec->data[i].hsp_pos1, p2_vec->data[i].hsp_pos2, p2_vec->data[i].hsp_len, (int)p2_vec->data[i].sim);
                break;
            }
        }
        abort();
    }
    for (uint32_t i = 0u; i < ref_v6->len; i++) {
        const P2HspRec a = ref_v6->data[i];
        const P2HspRec b = p2_vec->data[i];
        if (a.hsp_pos1 != b.hsp_pos1 || a.hsp_pos2 != b.hsp_pos2 ||
            a.hsp_len != b.hsp_len || a.sim != b.sim) {
            fprintf(stderr,
                    "[FATAL::P2_L3_SHADOW] %s HSP diff at idx %u/%u: v6=(%u,%u,%u,%d) vs P2=(%u,%u,%u,%d) (t_len=%u q_len=%u self=%d)\n",
                    label, i, ref_v6->len,
                    a.hsp_pos1, a.hsp_pos2, a.hsp_len, (int)a.sim,
                    b.hsp_pos1, b.hsp_pos2, b.hsp_len, (int)b.sim,
                    t_len, q_len, self_mode);
            abort();
        }
    }
}

#endif // P2_TILED_SEARCH_H
