#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <immintrin.h>

#include "fast_cli_bridge.h"
#include "fasta_io.h"

#include "utilities.h"
#include "dna_utilities.h"
#include "sequences.h"
#include "seeds.h"
#include "segment.h"
#include "seed_search.h"
#include "diag_hash.h"
#include "lastz.h"

// ============================================================================
// 1. Transparent .gz / .bgz Sequence Stream Opener (libdeflate + memfd_create)
// ============================================================================

static FILE *buf_to_seekable_file(const uint8_t *data, size_t len) {
    int mfd = -1;
#ifdef MFD_CLOEXEC
    mfd = memfd_create("fast_lastz_gz", MFD_CLOEXEC);
#endif
    if (mfd >= 0) {
        size_t off = 0;
        while (off < len) {
            size_t chunk = (len - off > (1ULL << 30)) ? (1ULL << 30) : (len - off);
            ssize_t nw = write(mfd, data + off, chunk);
            if (nw < 0) {
                if (errno == EINTR) continue;
                perror("write memfd");
                exit(1);
            }
            off += (size_t)nw;
        }
        if (lseek(mfd, 0, SEEK_SET) < 0) {
            perror("lseek memfd");
            exit(1);
        }
        FILE *fp = fdopen(mfd, "rb");
        if (!fp) {
            perror("fdopen memfd");
            exit(1);
        }
        return fp;
    }

    FILE *tf = tmpfile();
    if (!tf) {
        perror("tmpfile");
        exit(1);
    }
    if (len > 0 && fwrite(data, 1, len, tf) != len) {
        perror("fwrite tmpfile");
        exit(1);
    }
    rewind(tf);
    return tf;
}

FILE *fast_lastz_open_seq_stream(const char *filename) {
    if (filename == NULL) {
        int c0 = fgetc(stdin);
        if (c0 == EOF) return stdin;
        if (c0 != 0x1f) {
            ungetc(c0, stdin);
            return stdin;
        }
        int c1 = fgetc(stdin);
        size_t in_cap = 8ULL << 20;
        uint8_t *in_buf = anon_mmap_huge(in_cap);
        size_t in_len = 0;
        in_buf[in_len++] = (uint8_t)c0;
        if (c1 != EOF) in_buf[in_len++] = (uint8_t)c1;

        for (;;) {
            if (in_len + (1ULL << 20) > in_cap) {
                in_buf = anon_mremap_huge(in_buf, in_cap, in_cap * 2ULL, &in_cap);
            }
            size_t nr = fread(in_buf + in_len, 1, in_cap - in_len, stdin);
            in_len += nr;
            if (nr == 0) break;
        }

        if (in_len >= 18 && in_buf[0] == 0x1f && in_buf[1] == 0x8b) {
            uint32_t isize32 = 0;
            memcpy(&isize32, in_buf + in_len - 4, 4);
            size_t init_cap = (size_t)isize32 + (8ULL << 20);
            if (init_cap < in_len * 3ULL) init_cap = in_len * 4ULL + (8ULL << 20);
            size_t out_cap = (init_cap + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
            uint8_t *out = anon_mmap_huge(out_cap);

            struct libdeflate_decompressor *d = libdeflate_alloc_decompressor();
            if (!d) { fprintf(stderr, "[E::fast_lastz] libdeflate_alloc_decompressor failed\n"); exit(1); }

            size_t in_off = 0, out_off = 0;
            while (in_off < in_len) {
                if (in_buf[in_off] == 0) {
                    size_t z = in_off;
                    while (z < in_len && in_buf[z] == 0) z++;
                    if (z == in_len) break;
                }
                for (;;) {
                    if (out_cap - out_off < (1ULL << 20)) {
                        out = anon_mremap_huge(out, out_cap, out_cap * 2ULL, &out_cap);
                    }
                    size_t in_read = 0, out_written = 0;
                    enum libdeflate_result r = libdeflate_gzip_decompress_ex(
                        d, in_buf + in_off, in_len - in_off,
                        out + out_off, out_cap - out_off,
                        &in_read, &out_written);
                    if (r == LIBDEFLATE_SUCCESS) {
                        in_off  += (in_read > 0 ? in_read : 1);
                        out_off += out_written;
                        break;
                    } else if (r == LIBDEFLATE_INSUFFICIENT_SPACE) {
                        out = anon_mremap_huge(out, out_cap, out_cap * 2ULL, &out_cap);
                    } else {
                        fprintf(stderr, "[E::fast_lastz] corrupt gzip stream on stdin (err=%d)\n", (int)r);
                        exit(1);
                    }
                }
            }
            libdeflate_free_decompressor(d);
            munmap(in_buf, in_cap);
            FILE *fp = buf_to_seekable_file(out, out_off);
            munmap(out, out_cap);
            return fp;
        }

        FILE *fp = buf_to_seekable_file(in_buf, in_len);
        munmap(in_buf, in_cap);
        return fp;
    }

    int fd = open(filename, O_RDONLY);
    if (fd < 0) {
        return fopen_or_die(filename, "rb");
    }
    uint8_t magic[2] = { 0, 0 };
    ssize_t nr = read(fd, magic, 2);
    close(fd);

    if (nr == 2 && magic[0] == 0x1f && magic[1] == 0x8b) {
        RawFileBuf rb = fast_read_raw_file(filename);
        FILE *fp = buf_to_seekable_file(rb.data, rb.len);
        raw_file_free(&rb);
        return fp;
    }
    return fopen_or_die(filename, "rb");
}

// ============================================================================
// 2. Generalized Parameterized AVX-512BW/VBMI + BMI2 Seed + X-Drop Engine
// ============================================================================

#if !defined(__AVX512BW__) || !defined(__AVX512VBMI__) || !defined(__BMI2__)

int  fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats) {
    (void)p; (void)target; (void)query; (void)has_debug_or_stats;
    return 0;
}
void fast_lastz_cli_build_target(seq *target, control *p) { (void)target; (void)p; }
int  fast_lastz_cli_is_active(void) { return 0; }
void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo) {
    (void)target; (void)query; (void)p; (void)hitProcInfo;
}
void fast_lastz_cli_cleanup(void) {}

#else

#define CLI_DIAG_HASH_SIZE  diagHashSize
#define CLI_DIAG_HASH_MASK  (CLI_DIAG_HASH_SIZE - 1u)
#define CLI_MAX_RY_BUCKETS  32768u
#define CLI_HSP_CAND_BATCH  4096u

typedef struct {
    uint16_t xor_val;
    uint32_t pos1;
} CliRawHit;

typedef struct {
    uint32_t key;   // (pos2 << 4) | trans_rank (0..15)
    uint32_t pos1;
} CliPackedHit;

typedef struct {
    uint32_t pos1;
    uint32_t pos2;
    uint32_t stop_l_pos;
    uint32_t stop_r_pos;
} CliHspCand;

typedef struct {
    int       active;

    // Seed parameters
    uint32_t  seed_len;
    uint32_t  ry_bits;
    uint32_t  ag_bits;
    uint32_t  ry_buckets;
    uint32_t  ag_space;
    uint32_t  with_trans;
    uint32_t  step;
    uint64_t  mask_ry;
    uint64_t  mask_ag;
    uint8_t   lz_rank[33];        // maps _lzcnt_u32(t_ag ^ q_ag) -> 0..ag_bits in exact transFlips order
    uint16_t  rank_to_ag_bit[16]; // rank_to_ag_bit[r] = 1u << b for r = 0..ag_bits-1

    // X-drop 8-class SIMD scoring tables
    int       xdrop16_safe;
    int       t_cls_ok;
    int32_t   max_sub;
    uint8_t   u2b_128[128] __attribute__((aligned(64)));
    uint8_t   mcls_q[256]  __attribute__((aligned(64)));
    uint8_t   mcls_t[256]  __attribute__((aligned(64)));
    int16_t   msub64[64]   __attribute__((aligned(64)));

    //Encoded class buffers
    u8       *t_cls;     uint32_t t_cls_cap;
    u8       *q_cls;     uint32_t q_cls_cap;

    // Target RY-partitioned seed index
    uint32_t  n_t_seeds;
    uint64_t *tmp_pack;  uint32_t seed_cap;
    uint32_t *ry_off;
    uint32_t *ry_cur;
    uint16_t *ag_arr;
    uint32_t *pos_arr;
    uint32_t *ag_next32;
    uint32_t  arr_cap;

    // Query scratch buffers
    uint32_t *q_ry_off;
    uint32_t *q_ry_cur;
    uint64_t *q_tmp_pack;
    uint32_t *q_pk32;
    uint16_t *q_ag_arr;
    uint32_t *q_pos_arr;
    uint32_t  q_seed_cap;

    // Large-bucket lookup array
    uint32_t *ag_head32;

    CliRawHit    *hit_buf;  uint32_t hit_cap;
    CliPackedHit *hits_a;
    CliPackedHit *hits_b;   uint32_t hits_cap;
    CliHspCand    cand_buf[CLI_HSP_CAND_BATCH];

    uint64_t *diag_tab;
    uint32_t  cur_epoch;
} FastCliEngine;

static FastCliEngine g_cli = { 0 };

static void *cli_alloc64(size_t bytes) {
    size_t sz = bytes < 64 ? 64 : bytes;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) {
        perror("posix_memalign FastCliEngine");
        exit(1);
    }
#ifdef MADV_HUGEPAGE
    if (sz >= (2ULL << 20)) madvise(p, sz, MADV_HUGEPAGE);
#endif
    return p;
}

static inline uint32_t cli_next_pow2(uint32_t x) {
    if (x <= 1u) return 1u;
    return 1u << (32 - __builtin_clz(x - 1u));
}

static void cli_ensure_u8(u8 **p, uint32_t *cap, uint32_t need) {
    if (need > *cap) {
        uint32_t nc = *cap ? *cap * 2u : 65536u;
        while (nc < need) nc *= 2u;
        free(*p);
        *p = (u8 *)cli_alloc64(nc);
        *cap = nc;
    }
}

static void cli_ensure_hits(FastCliEngine *ctx, uint32_t need) {
    if (need > ctx->hits_cap) {
        uint32_t nc = ctx->hits_cap ? ctx->hits_cap * 2u : 262144u;
        while (nc < need) nc *= 2u;
        CliPackedHit *na = (CliPackedHit *)cli_alloc64((size_t)nc * sizeof(CliPackedHit));
        CliPackedHit *nb = (CliPackedHit *)cli_alloc64((size_t)nc * sizeof(CliPackedHit));
        if (ctx->hits_a && ctx->hits_cap > 0) {
            memcpy(na, ctx->hits_a, (size_t)ctx->hits_cap * sizeof(CliPackedHit));
        }
        free(ctx->hits_a);
        free(ctx->hits_b);
        ctx->hits_a = na;
        ctx->hits_b = nb;
        ctx->hits_cap = nc;
    }
}

static int parse_seed_masks_and_ranks(
    seed *s,
    uint64_t *out_ry, uint64_t *out_ag,
    uint32_t *out_ry_bits, uint32_t *out_ag_bits,
    uint8_t lz_rank[33], uint16_t rank_to_ag_bit[16]
) {
    if (!s || s->next != NULL) return 0;
    if (s->revComp || s->resolvingMask != 0 || s->type == 'R') return 0;
    if (s->length < 2 || s->length > 31) return 0;
    if (s->withTrans != 0 && s->withTrans != 1) return 0;
    if (!s->pattern || (int)strlen(s->pattern) != s->length) return 0;

    uint64_t m_ry = 0, m_ag = 0;
    uint32_t n_ones = 0, n_t = 0;
    uint32_t ag_src_bit[16];

    // Scan from rightmost location (loc = 0) to leftmost (loc = length - 1)
    // so ag_src_bit[0 .. n_ones-1] is in strictly increasing bit order, matching _pext_u64!
    for (int loc = 0; loc < s->length; loc++) {
        char ch = s->pattern[s->length - 1 - loc];
        if (ch == '1') {
            if (s->isHalfweight) return 0;
            if (n_ones >= 15u) return 0;
            m_ry |= 1ULL << (2 * loc);
            m_ag |= 1ULL << (2 * loc + 1);
            ag_src_bit[n_ones++] = (uint32_t)(2 * loc + 1);
        } else if (ch == 'T' || ch == 't') {
            m_ry |= 1ULL << (2 * loc);
            n_t++;
        } else if (ch == '0' || ch == 'X' || ch == 'x') {
            // don't-care
        } else {
            return 0;
        }
    }

    uint32_t ry_b = n_ones + n_t;
    uint32_t ag_b = n_ones;
    if (ry_b < 1u || ry_b > 15u || ag_b > 15u) return 0;
    if (s->isHalfweight && s->withTrans != 0) return 0;

    memset(lz_rank, 0, 33);
    memset(rank_to_ag_bit, 0, 16 * sizeof(uint16_t));
    lz_rank[32] = 0; // xv == 0 -> _lzcnt_u32(0) == 32 -> exact match rank 0

    if (s->withTrans == 1 && ag_b > 0) {
        if (!s->transFlips) return 0;
        uint32_t n_flips = 0;
        while (s->transFlips[n_flips] != 0) n_flips++;
        if (n_flips != ag_b) return 0;

        uint32_t seen_mask = 0;
        for (uint32_t b = 0; b < ag_b; b++) {
            u32 flip_packed = apply_seed(s, 1ULL << ag_src_bit[b]);
            int found_r = -1;
            for (uint32_t r = 0; r < n_flips; r++) {
                if (s->transFlips[r] == flip_packed) {
                    found_r = (int)r;
                    break;
                }
            }
            if (found_r < 0) return 0;
            seen_mask |= (1u << found_r);
            lz_rank[31u - b] = (uint8_t)(found_r + 1);
            rank_to_ag_bit[found_r] = (uint16_t)(1u << b);
        }
        if (seen_mask != ((1u << n_flips) - 1u)) return 0;
    }

    *out_ry = m_ry;
    *out_ag = m_ag;
    *out_ry_bits = ry_b;
    *out_ag_bits = ag_b;
    return 1;
}

int fast_lastz_cli_can_accelerate(const control *p, const seq *target, const seq *query, int has_debug_or_stats) {
#if !defined(__AVX512BW__) || !defined(__AVX512VBMI__) || !defined(__BMI2__)
    (void)p; (void)target; (void)query; (void)has_debug_or_stats;
    return 0;
#else
    if (has_debug_or_stats) return 0;
    if (!p || !target || !target->v) return 0;
    if (p->inferScores || p->capsule != NULL || p->writeCapsule || p->anchorsFile != NULL) return 0;
    if (p->showPosTable != spt_dont || !p->doSeedSearch) return 0;
    if (p->targetIsQuantum || p->queryIsQuantum) return 0;
    if (target->fileType == seq_type_qdna) return 0;
    if (query != NULL && (query->fileType == seq_type_qdna || query->choresFile != NULL)) return 0;
    if (p->choresFilename != NULL) return 0;
    if (p->upperCharToBits != upper_nuc_to_bits) return 0;
    if (p->selfCompare || p->mirrorHSP) return 0;
#ifndef forbidBandWidth
    if (p->bandWidth != 0) return 0;
#endif
#ifdef densityFiltering
    if (p->maxDensity != 0) return 0;
#endif
    if (p->wordCountKeep > 0 || p->wordCountLimit > 0 || p->dynamicMasking > 0 || p->reportCensus) return 0;
    if (p->twinMinSpan > 0 || p->basicHitType != hitSimple || p->minMatches >= 0 || p->noHitFiltering) return 0;
    if (p->gfExtend != gfexXDrop || p->xDropUntrimmed) return 0;
    if (p->hspThreshold.t != 'S' || p->reportEntropy || p->hspImmediate || p->searchLimit > 0) return 0;
    if (p->showStats || p->reportStats || p->statsFilename != NULL) return 0;
    if (seed_search_dbgDumpRawHits || seed_search_dbgShowHits || seed_search_dbgShowCoverage || seed_search_dbgShowRejections) return 0;
    if (p->step < 1u) return 0;

    uint64_t m_ry, m_ag;
    uint32_t ry_b, ag_b;
    uint8_t  tmp_lz[33];
    uint16_t tmp_r2b[16];
    return parse_seed_masks_and_ranks(p->hitSeed, &m_ry, &m_ag, &ry_b, &ag_b, tmp_lz, tmp_r2b);
#endif
}

int fast_lastz_cli_is_active(void) {
    return g_cli.active;
}

static inline score clamp_xdrop_sub(score sv, score bad_clamp) {
    return (sv < bad_clamp) ? bad_clamp : sv;
}

static void build_dynamic_xdrop_lut(FastCliEngine *ctx, const scoreset *ms, score xDrop) {
    memset(ctx->mcls_q, 0x80, sizeof(ctx->mcls_q));
    memset(ctx->mcls_t, 0x80, sizeof(ctx->mcls_t));
    memset(ctx->msub64, 0, sizeof(ctx->msub64));
    ctx->xdrop16_safe = 0;
    ctx->max_sub = 100;

    if (!ms || xDrop < 0 || xDrop > 15000) return;

    const score bad_clamp = -(xDrop + 256); // <= -256, >= -15256, mathematically guaranteed immediate X-drop

    // Priority order so common DNA/softmask/N/X/partition-NUL chars always claim the 8 classes first
    static const uint8_t prio_chars[] = {
        0,
        'A', 'C', 'G', 'T',
        'a', 'c', 'g', 't',
        'N', 'n', 'X', 'x',
        'B', 'D', 'H', 'K', 'M', 'R', 'S', 'V', 'W', 'Y',
        'b', 'd', 'h', 'k', 'm', 'r', 's', 'v', 'w', 'y'
    };

    uint8_t accepted[64];
    uint8_t acc_cls[64];
    int     n_acc = 0;
    uint8_t cls_reps[8];
    int     n_cls = 0;

    for (size_t pi = 0; pi < sizeof(prio_chars); pi++) {
        uint8_t ch = prio_chars[pi];
        // Check score range of ch with itself and all already-accepted chars
        int range_ok = 1;
        score self_s = clamp_xdrop_sub(ms->sub[ch][ch], bad_clamp);
        if (self_s < -16000 || self_s > 900) range_ok = 0;
        for (int a = 0; a < n_acc && range_ok; a++) {
            uint8_t other = accepted[a];
            score s1 = clamp_xdrop_sub(ms->sub[ch][other], bad_clamp);
            score s2 = clamp_xdrop_sub(ms->sub[other][ch], bad_clamp);
            if (s1 < -16000 || s1 > 900 || s2 < -16000 || s2 > 900) range_ok = 0;
        }
        if (!range_ok) continue;

        // Try to match an existing class representative
        int matched_c = -1;
        for (int c = 0; c < n_cls; c++) {
            uint8_t rep = cls_reps[c];
            if (clamp_xdrop_sub(ms->sub[ch][ch], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp))
                continue;
            if (clamp_xdrop_sub(ms->sub[ch][rep], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp))
                continue;
            if (clamp_xdrop_sub(ms->sub[rep][ch], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][rep], bad_clamp))
                continue;
            int eq = 1;
            for (int a = 0; a < n_acc; a++) {
                uint8_t other = accepted[a];
                if (clamp_xdrop_sub(ms->sub[ch][other], bad_clamp) != clamp_xdrop_sub(ms->sub[rep][other], bad_clamp) ||
                    clamp_xdrop_sub(ms->sub[other][ch], bad_clamp) != clamp_xdrop_sub(ms->sub[other][rep], bad_clamp)) {
                    eq = 0;
                    break;
                }
            }
            if (eq) { matched_c = c; break; }
        }

        if (matched_c < 0) {
            if (n_cls >= 8) continue; // Leave rare char as 0x80 (triggers exact scalar fallback if encountered)
            matched_c = n_cls++;
            cls_reps[matched_c] = ch;
        }

        accepted[n_acc] = ch;
        acc_cls[n_acc]  = (uint8_t)matched_c;
        n_acc++;
        ctx->mcls_q[ch] = (uint8_t)matched_c;
        ctx->mcls_t[ch] = (uint8_t)(matched_c << 3);
    }

    if (n_cls == 0 || ctx->mcls_q['A'] >= 8u || ctx->mcls_q['C'] >= 8u ||
        ctx->mcls_q['G'] >= 8u || ctx->mcls_q['T'] >= 8u) {
        return;
    }

    score max_s = 1;
    for (int a = 0; a < n_cls; a++) {
        for (int b = 0; b < n_cls; b++) {
            score sv = clamp_xdrop_sub(ms->sub[cls_reps[a]][cls_reps[b]], bad_clamp);
            if (sv > max_s) max_s = sv;
            ctx->msub64[(a << 3) | b] = (int16_t)sv;
        }
    }

    // Self-verify 100% exactness across all accepted pairs
    for (int i = 0; i < n_acc; i++) {
        uint8_t ci = accepted[i];
        for (int j = 0; j < n_acc; j++) {
            uint8_t cj = accepted[j];
            score want = clamp_xdrop_sub(ms->sub[ci][cj], bad_clamp);
            if ((score)ctx->msub64[ctx->mcls_t[ci] | ctx->mcls_q[cj]] != want) {
                return;
            }
        }
    }

    ctx->max_sub = (int32_t)max_s;
    ctx->xdrop16_safe = 1;
}

static inline int cli_encode_mcls(u8 *dst, const u8 *src, uint32_t len, const uint8_t *lut) {
    const __m512i v_lut0 = _mm512_load_si512((const void *)(lut +  0));
    const __m512i v_lut1 = _mm512_load_si512((const void *)(lut + 64));
    __m512i v_or = _mm512_setzero_si512();
    uint32_t i = 0;
    for (; i + 64u <= len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(src + i));
        __m512i v_out = _mm512_permutex2var_epi8(v_lut0, v_in, v_lut1);
        v_or = _mm512_or_si512(v_or, _mm512_or_si512(v_out, v_in));
        _mm512_storeu_si512((void *)(dst + i), v_out);
    }
    uint64_t bad = (uint64_t)_mm512_movepi8_mask(v_or);
    uint8_t or_s = 0;
    for (; i < len; i++) {
        uint8_t c = lut[src[i]];
        dst[i] = c;
        or_s |= c;
    }
    return (bad == 0ULL) && ((or_s & 0x80u) == 0u);
}

// Packed u64 layout: ((uint64_t)pos << 30) | ((uint64_t)ry << 15) | (uint64_t)ag
static uint32_t cli_extract_seeds_packed(
    const FastCliEngine *ctx,
    const u8 *seq, uint32_t len, uint32_t step,
    uint64_t *pack_out, uint32_t *ry_cnt
) {
    const uint32_t seed_len = ctx->seed_len;
    const uint64_t mask_ry  = ctx->mask_ry;
    const uint64_t mask_ag  = ctx->mask_ag;

    memset(ry_cnt, 0, (size_t)ctx->ry_buckets * sizeof(uint32_t));
    const __m512i v_u2b0 = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
    const __m512i v_u2b1 = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
    uint8_t bbuf[64] __attribute__((aligned(64)));

    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t n = 0;
    uint32_t i = 0;

    if (step == 1u) {
        for (; i + 64u <= len; i += 64u) {
            __m512i v_in  = _mm512_loadu_si512((const void *)(seq + i));
            __m512i v_b2  = _mm512_permutex2var_epi8(v_u2b0, v_in, v_u2b1);
            __mmask64 bad = _mm512_movepi8_mask(_mm512_or_si512(v_b2, v_in));
            if (bad == 0xFFFFFFFFFFFFFFFFULL) {
                run = 0; w = 0;
                continue;
            }
            _mm512_store_si512((void *)bbuf, v_b2);
            if (bad == 0ULL) {
                uint32_t k = 0;
                if (run < seed_len - 1u) {
                    uint32_t need = (seed_len - 1u) - run;
                    for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
                }
                for (; k < 64u; k++) {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                    uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                    pack_out[n++] = ((uint64_t)(i + k + 1u) << 30) | (uint64_t)((ry << 15) | ag);
                    ry_cnt[ry]++;
                }
                run += 64u;
            } else {
                uint64_t bm = (uint64_t)bad;
                for (uint32_t k = 0; k < 64u; k++) {
                    if ((bm >> k) & 1ULL) {
                        run = 0; w = 0;
                    } else {
                        w = (w << 2) | (uint64_t)bbuf[k];
                        run++;
                        if (run >= seed_len) {
                            uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                            uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                            pack_out[n++] = ((uint64_t)(i + k + 1u) << 30) | (uint64_t)((ry << 15) | ag);
                            ry_cnt[ry]++;
                        }
                    }
                }
            }
        }
        const s8 *u2b = upper_nuc_to_bits;
        for (; i < len; i++) {
            int8_t b = u2b[seq[i]];
            if (b < 0) { run = 0; w = 0; continue; }
            w = (w << 2) | (uint64_t)(uint8_t)b;
            run++;
            if (run >= seed_len) {
                uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                pack_out[n++] = ((uint64_t)(i + 1u) << 30) | (uint64_t)((ry << 15) | ag);
                ry_cnt[ry]++;
            }
        }
    } else {
        for (; i + 64u <= len; i += 64u) {
            __m512i v_in  = _mm512_loadu_si512((const void *)(seq + i));
            __m512i v_b2  = _mm512_permutex2var_epi8(v_u2b0, v_in, v_u2b1);
            __mmask64 bad = _mm512_movepi8_mask(_mm512_or_si512(v_b2, v_in));
            if (bad == 0xFFFFFFFFFFFFFFFFULL) {
                run = 0; w = 0;
                continue;
            }
            _mm512_store_si512((void *)bbuf, v_b2);
            if (bad == 0ULL) {
                uint32_t k = 0;
                if (run < seed_len - 1u) {
                    uint32_t need = (seed_len - 1u) - run;
                    for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
                }
                for (; k < 64u; k++) {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    uint32_t pos = i + k + 1u;
                    if ((pos % step) == 0u) {
                        uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                        uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                        pack_out[n++] = ((uint64_t)pos << 30) | (uint64_t)((ry << 15) | ag);
                        ry_cnt[ry]++;
                    }
                }
                run += 64u;
            } else {
                uint64_t bm = (uint64_t)bad;
                for (uint32_t k = 0; k < 64u; k++) {
                    if ((bm >> k) & 1ULL) {
                        run = 0; w = 0;
                    } else {
                        w = (w << 2) | (uint64_t)bbuf[k];
                        run++;
                        if (run >= seed_len) {
                            uint32_t pos = i + k + 1u;
                            if ((pos % step) == 0u) {
                                uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                                uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                                pack_out[n++] = ((uint64_t)pos << 30) | (uint64_t)((ry << 15) | ag);
                                ry_cnt[ry]++;
                            }
                        }
                    }
                }
            }
        }
        const s8 *u2b = upper_nuc_to_bits;
        for (; i < len; i++) {
            int8_t b = u2b[seq[i]];
            if (b < 0) { run = 0; w = 0; continue; }
            w = (w << 2) | (uint64_t)(uint8_t)b;
            run++;
            if (run >= seed_len) {
                uint32_t pos = i + 1u;
                if ((pos % step) == 0u) {
                    uint32_t ry = (uint32_t)_pext_u64(w, mask_ry);
                    uint32_t ag = (uint32_t)_pext_u64(w, mask_ag);
                    pack_out[n++] = ((uint64_t)pos << 30) | (uint64_t)((ry << 15) | ag);
                    ry_cnt[ry]++;
                }
            }
        }
    }
    return n;
}

static void cli_scatter_split(
    const uint64_t *src, uint32_t n, uint32_t ry_buckets,
    uint32_t *ry_off, uint32_t *ry_cur,
    uint16_t *ag_arr, uint32_t *pos_arr,
    int reverse_order
) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < ry_buckets; b++) {
        uint32_t c = ry_cur[b];
        ry_off[b] = sum;
        ry_cur[b] = sum;
        sum += c;
    }
    ry_off[ry_buckets] = sum;
    if (reverse_order) {
        for (int32_t i = (int32_t)n - 1; i >= 0; i--) {
            uint64_t pk  = src[i];
            uint32_t dst = ry_cur[(pk >> 15) & 0x7FFFu]++;
            ag_arr[dst]  = (uint16_t)(pk & 0x7FFFu);
            pos_arr[dst] = (uint32_t)(pk >> 30);
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            uint64_t pk  = src[i];
            uint32_t dst = ry_cur[(pk >> 15) & 0x7FFFu]++;
            ag_arr[dst]  = (uint16_t)(pk & 0x7FFFu);
            pos_arr[dst] = (uint32_t)(pk >> 30);
        }
    }
}

static void cli_scatter_pk32(
    const uint64_t *src, uint32_t n, uint32_t ry_buckets, uint32_t ag_bits,
    uint32_t *ry_off, uint32_t *ry_cur,
    uint32_t *q_pk32
) {
    uint32_t sum = 0;
    for (uint32_t b = 0; b < ry_buckets; b++) {
        uint32_t c = ry_cur[b];
        ry_off[b] = sum;
        ry_cur[b] = sum;
        sum += c;
    }
    ry_off[ry_buckets] = sum;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t pk  = src[i];
        uint32_t dst = ry_cur[(pk >> 15) & 0x7FFFu]++;
        q_pk32[dst]  = (uint32_t)(((pk >> 30) << ag_bits) | (pk & 0x7FFFULL));
    }
}

static void cli_ensure_init(FastCliEngine *ctx) {
    if (ctx->diag_tab != NULL) return;
    for (int i = 0; i < 128; i++) {
        int8_t b = upper_nuc_to_bits[i];
        ctx->u2b_128[i] = (b < 0) ? 0xFFu : (uint8_t)b;
    }
    ctx->ry_off    = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->ry_cur    = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->q_ry_off  = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->q_ry_cur  = (uint32_t *)cli_alloc64((CLI_MAX_RY_BUCKETS + 16u) * sizeof(uint32_t));
    ctx->ag_head32 = (uint32_t *)cli_alloc64(CLI_MAX_RY_BUCKETS * sizeof(uint32_t));
    memset(ctx->ag_head32, 0xFF, CLI_MAX_RY_BUCKETS * sizeof(uint32_t));

    ctx->diag_tab  = (uint64_t *)cli_alloc64(CLI_DIAG_HASH_SIZE * sizeof(uint64_t));
    memset(ctx->diag_tab, 0, CLI_DIAG_HASH_SIZE * sizeof(uint64_t));
    ctx->cur_epoch = 0;

    ctx->hit_cap   = 4096u;
    ctx->hit_buf   = (CliRawHit *)cli_alloc64((size_t)ctx->hit_cap * sizeof(CliRawHit));

    ctx->hits_cap  = 524288u;
    ctx->hits_a    = (CliPackedHit *)cli_alloc64((size_t)ctx->hits_cap * sizeof(CliPackedHit));
    ctx->hits_b    = (CliPackedHit *)cli_alloc64((size_t)ctx->hits_cap * sizeof(CliPackedHit));
}

void fast_lastz_cli_build_target(seq *target, control *p) {
    FastCliEngine *ctx = &g_cli;
    cli_ensure_init(ctx);

    if (!parse_seed_masks_and_ranks(p->hitSeed,
                                    &ctx->mask_ry, &ctx->mask_ag,
                                    &ctx->ry_bits, &ctx->ag_bits,
                                    ctx->lz_rank, ctx->rank_to_ag_bit)) {
        ctx->active = 0;
        return;
    }

    ctx->seed_len   = (uint32_t)p->hitSeed->length;
    ctx->ry_buckets = 1u << ctx->ry_bits;
    ctx->ag_space   = 1u << ctx->ag_bits;
    ctx->with_trans = (uint32_t)p->hitSeed->withTrans;
    ctx->step       = p->step;
    ctx->active     = 1;

    build_dynamic_xdrop_lut(ctx, p->maskedScoring, p->xDrop);

    uint32_t t_len = target->len;
    if (t_len < ctx->seed_len) {
        ctx->n_t_seeds = 0;
        ctx->t_cls_ok  = 0;
        return;
    }

    uint32_t max_t_seeds = (t_len / ctx->step) + 64u;
    if (max_t_seeds > ctx->seed_cap) {
        uint32_t nc = cli_next_pow2(max_t_seeds);
        free(ctx->tmp_pack);
        ctx->tmp_pack = (uint64_t *)cli_alloc64((size_t)nc * sizeof(uint64_t));
        ctx->seed_cap = nc;
    }

    uint32_t n_seeds = cli_extract_seeds_packed(ctx, target->v, t_len, ctx->step, ctx->tmp_pack, ctx->ry_cur);
    ctx->n_t_seeds = n_seeds;
    if (n_seeds == 0u) {
        ctx->t_cls_ok = 0;
        return;
    }

    if (n_seeds + 320u > ctx->arr_cap) {
        uint32_t nc = cli_next_pow2(n_seeds + 320u);
        free(ctx->ag_arr); free(ctx->pos_arr); free(ctx->ag_next32);
        ctx->ag_arr    = (uint16_t *)cli_alloc64((size_t)nc * sizeof(uint16_t));
        ctx->pos_arr   = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->ag_next32 = (uint32_t *)cli_alloc64((size_t)nc * sizeof(uint32_t));
        ctx->arr_cap   = nc;
    }

    cli_scatter_split(ctx->tmp_pack, n_seeds, ctx->ry_buckets,
                      ctx->ry_off, ctx->ry_cur, ctx->ag_arr, ctx->pos_arr, 1);

    for (uint32_t i = 0; i < 256u; i++) ctx->ag_arr[n_seeds + i] = 0xFFFFu;

    if (ctx->xdrop16_safe) {
        cli_ensure_u8(&ctx->t_cls, &ctx->t_cls_cap, t_len + 128u);
        ctx->t_cls_ok = cli_encode_mcls(ctx->t_cls, target->v, t_len, ctx->mcls_t);
    } else {
        ctx->t_cls_ok = 0;
    }
}

static inline void cli_reset_diag_hash(FastCliEngine *ctx) {
    ctx->cur_epoch++;
    if (__builtin_expect(ctx->cur_epoch == 0u, 0)) {
        memset(ctx->diag_tab, 0, CLI_DIAG_HASH_SIZE * sizeof(uint64_t));
        ctx->cur_epoch = 1u;
    }
}

static inline void cli_hsum_pair_epi16_512(__m512i va, __m512i vb, const __m512i ones, int32_t *out_a, int32_t *out_b) {
    __m512i sa = _mm512_madd_epi16(va, ones);
    __m512i sb = _mm512_madd_epi16(vb, ones);
    __m256i a2 = _mm256_add_epi32(_mm512_castsi512_si256(sa), _mm512_extracti64x4_epi64(sa, 1));
    __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(sb), _mm512_extracti64x4_epi64(sb, 1));
    __m128i a1 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i b1 = _mm_add_epi32(_mm256_castsi256_si128(b2), _mm256_extracti128_si256(b2, 1));
    __m128i s1 = _mm_add_epi32(_mm_unpacklo_epi64(a1, b1), _mm_unpackhi_epi64(a1, b1));
    __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1));
    *out_a = _mm_cvtsi128_si32(s2);
    *out_b = _mm_extract_epi32(s2, 2);
}

static __attribute__((noinline)) void cli_finalize_hsp_candidate(
    const u8 *t_v, const u8 *q_v,
    uint32_t pos1, uint32_t pos2, int32_t diag,
    uint32_t stop_l_pos, uint32_t stop_r_pos,
    hitprocinfo *hp
) {
    const score xDrop = hp->xDrop;
    const scorerow *sub = hp->scoring->sub;

    const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *stop_l = t_v + stop_l_pos;
    const u8 *ls = s1;
    score rs = 0, leftScore = 0;
    while (s1 > stop_l && rs >= leftScore - xDrop) {
        rs += sub[*(--s1)][*(--s2)];
        if (rs > leftScore) { ls = s1; leftScore = rs; }
    }
    uint32_t leftLen = (uint32_t)((t_v + pos1) - ls);

    s1 = t_v + pos1; s2 = q_v + pos2;
    const u8 *stop_r = t_v + stop_r_pos, *rst = s1;
    score rightScore = 0; rs = 0;
    while (s1 < stop_r && rs >= rightScore - xDrop) {
        rs += sub[*(s1++)][*(s2++)];
        if (rs > rightScore) { rst = s1; rightScore = rs; }
    }
    uint32_t rightLen = (uint32_t)(rst - (t_v + pos1));

    score similarity = leftScore + rightScore;
    if (similarity < hp->hspThreshold.s) return;

    uint32_t hsp_pos1 = pos1 + rightLen;
    uint32_t hsp_pos2 = (uint32_t)((int32_t)hsp_pos1 - diag);
    uint32_t hsp_len  = leftLen + rightLen;

    if (hp->entropicHsp && similarity >= hp->hspZeroThreshold && similarity <= 3 * hp->hspThreshold.s) {
        double q = entropy((u8 *)(t_v + hsp_pos1 - hsp_len),
                           (u8 *)(q_v + hsp_pos2 - hsp_len),
                           (int)hsp_len);
        similarity = (score)(similarity * q);
        if (similarity < hp->hspThreshold.s) return;
    }

    if (hp->anchors != NULL && *(hp->anchors) != NULL) {
        (*(hp->anchors))->haveScores = true;
    }
    (*hp->reporter)(hp->reporterInfo, hsp_pos1, hsp_pos2, hsp_len, similarity);
}

static __attribute__((noinline)) void cli_process_seed_hit_scalar(
    FastCliEngine *ctx,
    const u8 *t_v, uint32_t t_len,
    const u8 *q_v, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    hitprocinfo *hp
) {
    int32_t  diag  = (int32_t)pos1 - (int32_t)pos2;
    uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;
    uint32_t ep    = ctx->cur_epoch;

    uint64_t entry = ctx->diag_tab[hDiag];
    uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
    if (oldDiagEnd > pos2 - ctx->seed_len) return;

    const score xDrop = hp->xDrop;
    const scorerow *sub = hp->scoring->sub;
    int32_t block2 = (int32_t)oldDiagEnd;
    uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
    int32_t rlim = (int32_t)q_len + diag;
    uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;

    score rightScore = 0, runScore = 0;
    const u8 *s1 = t_v + pos1, *s2 = q_v + pos2, *s1_end = t_v + stop_r_pos;
    while (s1 < s1_end && runScore >= rightScore - xDrop) {
        runScore += sub[*s1++][*s2++];
        if (runScore > rightScore) rightScore = runScore;
    }
    uint32_t rightScanned = (uint32_t)(s1 - (t_v + pos1));
    uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
    if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
        ctx->diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
    }
    score need_left = hp->hspThreshold.s - rightScore;
    if (need_left <= 0) {
        cli_finalize_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos, hp);
        return;
    }
    score lrun = 0, lbest = 0;
    const u8 *l1 = t_v + pos1, *l2 = q_v + pos2, *l1_stop = t_v + stop_l_pos;
    while (l1 > l1_stop && lrun >= lbest - xDrop) {
        lrun += sub[*--l1][*--l2];
        if (lrun > lbest) {
            lbest = lrun;
            if (lbest >= need_left) {
                cli_finalize_hsp_candidate(t_v, q_v, pos1, pos2, diag, stop_l_pos, stop_r_pos, hp);
                return;
            }
        }
    }
}

// Parameterized zero-call leaf AVX-512BW X-drop batch kernel (works for ANY 2 <= seed_len <= 31 and ANY 8-class matrix!)
static __attribute__((noinline)) uint32_t cli_run_xdrop_batch_leaf(
    uint64_t * restrict diag_tab,
    uint32_t ep,
    uint32_t seed_len,
    score xDrop,
    score hsp_s,
    int32_t max_sub,
    const int16_t * restrict msub64,
    const u8 * restrict t_cls, uint32_t t_len,
    const u8 * restrict q_cls, uint32_t q_len,
    const CliPackedHit * restrict sorted, uint32_t n_hits,
    uint32_t * restrict cur_h,
    CliHspCand * restrict cand_buf
) {
    static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
         0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
    static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
         0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};

    const __mmask32 nonseed_l0 = (__mmask32)((1u << (32u - seed_len)) - 1u);
    const __m512i v_sub_lo  = _mm512_load_si512((const void *)(msub64 +  0));
    const __m512i v_sub_hi  = _mm512_load_si512((const void *)(msub64 + 32));
    const __m512i v_idx_c02 = _mm512_load_si512((const void *)idx_c02_arr);
    const __m512i v_idx_c1  = _mm512_load_si512((const void *)idx_c1_arr);
    const __m512i v_zero    = _mm512_setzero_si512();
    const __m512i v_xdrop16 = _mm512_set1_epi16((int16_t)xDrop);
    const __m512i v_ones    = _mm512_set1_epi16(1);

    uint32_t n_cand = 0;
    uint32_t h = *cur_h;

    for (; h < n_hits; h++) {
        if (__builtin_expect(h + 12u < n_hits, 1)) {
            uint32_t np2 = sorted[h + 12u].key >> 4;
            uint32_t np1 = sorted[h + 12u].pos1;
            uint32_t nhd = ((uint32_t)((int32_t)np1 - (int32_t)np2)) & CLI_DIAG_HASH_MASK;
            _mm_prefetch((const char *)&diag_tab[nhd], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 >= 64u ? np1 - 64u : 0u], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1], _MM_HINT_T0);
            _mm_prefetch((const char *)&t_cls[np1 + 31u], _MM_HINT_T0);
        }

        uint32_t pos1 = sorted[h].pos1;
        uint32_t pos2 = sorted[h].key >> 4;
        int32_t  diag = (int32_t)pos1 - (int32_t)pos2;
        uint32_t hDiag = ((uint32_t)diag) & CLI_DIAG_HASH_MASK;

        uint64_t entry = diag_tab[hDiag];
        uint32_t oldDiagEnd = ((uint32_t)(entry >> 32) == ep) ? (uint32_t)entry : 0u;
        if (oldDiagEnd > pos2 - seed_len)
            continue;

        int32_t  block2     = (int32_t)oldDiagEnd;
        uint32_t stop_l_pos = (block2 + diag > 0) ? (uint32_t)(block2 + diag) : 0u;
        uint32_t max_left   = pos1 - stop_l_pos;

        int32_t  rlim       = (int32_t)q_len + diag;
        uint32_t stop_r_pos = ((int32_t)t_len <= rlim) ? t_len : (uint32_t)rlim;
        uint32_t max_right  = stop_r_pos - pos1;

        if (__builtin_expect(max_right >= 32u && max_left >= 64u, 1)) {
            __m256i vr8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1)),
                                          _mm256_loadu_si256((const __m256i *)(q_cls + pos2)));
            __m512i v_p = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);

            __m256i vl1_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 64u)),
                                            _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 64u)));
            __m256i vl0_8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - 32u)),
                                            _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - 32u)));

            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
            v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));

            __m512i v_l1 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl1_8), v_sub_hi);
            __m512i v_l0 = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl0_8), v_sub_hi);

            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
            v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));

            __m512i v_pos64 = _mm512_adds_epi16(_mm512_max_epi16(v_l0, v_zero), _mm512_max_epi16(v_l1, v_zero));
            __m512i v_drp64 = _mm512_adds_epi16(_mm512_maskz_mov_epi16(nonseed_l0, v_l0), v_l1);

            __m512i v_m = _mm512_max_epi16(v_p, v_zero);
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
            v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
            v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
            v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));

            int32_t m_ub_64, drop64;
            cli_hsum_pair_epi16_512(v_pos64, v_drp64, v_ones, &m_ub_64, &drop64);

            __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_subs_epi16(v_m, v_xdrop16));
            int16_t m31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_m, 3), 7);

            score rightScore;
            uint32_t rightScanned;

            if (__builtin_expect(dropped != 0u, 1)) {
                int stop_k = __builtin_ctz((uint32_t)dropped);
                rightScanned = (uint32_t)stop_k + 1u;
                uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
                if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                    diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                }
                if (__builtin_expect(drop64 < -xDrop && m_ub_64 + (int32_t)m31 < hsp_s, 1)) {
                    continue;
                }
                __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)stop_k), v_m);
                rightScore = (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
            } else {
                int16_t p31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_p, 3), 7);
                rightScore = (score)m31;
                int32_t rel0 = (int32_t)p31 - (int32_t)m31;
                uint32_t sc = 32u;
                while (sc + 32u <= max_right) {
                    __m256i vr2 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 + sc)),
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
                        goto r_fast_done;
                    }
                    int16_t mb2  = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vm2, 3), 7);
                    int16_t p31b = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(vp2, 3), 7);
                    rightScore += (score)mb2;
                    rel0 = (int32_t)p31b - (int32_t)mb2;
                    sc += 32u;
                }
                {
                    score runScore = rightScore + rel0;
                    while (sc < max_right && runScore >= rightScore - xDrop) {
                        runScore += msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
                        sc++;
                        if (runScore > rightScore) rightScore = runScore;
                    }
                    rightScanned = sc;
                }
                r_fast_done:;
                uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
                if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                    diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
                }
            }

            score need_left = hsp_s - rightScore;
            if (__builtin_expect(need_left <= 0, 0)) goto emit_cand;
            if (drop64 < -xDrop && m_ub_64 < need_left) continue;
            if (m_ub_64 >= need_left) {
                int32_t pos0, drop0;
                cli_hsum_pair_epi16_512(_mm512_max_epi16(v_l0, v_zero),
                                        _mm512_maskz_mov_epi16(nonseed_l0, v_l0), v_ones, &pos0, &drop0);
                if (pos0 >= need_left) goto emit_cand;
                if (drop0 < -xDrop) continue;
                goto emit_cand;
            }

            int32_t s_prev = _mm512_reduce_add_epi32(_mm512_madd_epi16(v_l0, v_ones))
                           + _mm512_reduce_add_epi32(_mm512_madd_epi16(v_l1, v_ones));
            int32_t d_seed = _mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_maskz_mov_epi16(nonseed_l0, v_l0), v_ones))
                           + _mm512_reduce_add_epi32(_mm512_madd_epi16(v_l1, v_ones));
            int32_t s_seed = s_prev - d_seed;
            int32_t m_lb   = s_seed > 0 ? s_seed : 0;
            if (s_prev > m_lb) m_lb = s_prev;
            if (s_prev < m_lb - xDrop) continue;
            int32_t m_ub   = m_ub_64;
            uint32_t sc    = 64u;
            while (sc + 32u <= max_left) {
                __m256i vl8  = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 - sc - 32u)),
                                               _mm256_loadu_si256((const __m256i *)(q_cls + pos2 - sc - 32u)));
                __m512i v_sc = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vl8), v_sub_hi);
                int32_t pos_sum, tot_sum;
                cli_hsum_pair_epi16_512(_mm512_max_epi16(v_sc, v_zero), v_sc, v_ones, &pos_sum, &tot_sum);
                int32_t c_ub = s_prev + pos_sum;
                if (c_ub > m_ub) {
                    m_ub = c_ub;
                    if (__builtin_expect(m_ub >= need_left, 0)) goto emit_cand;
                }
                s_prev += tot_sum;
                if (s_prev < m_lb - xDrop) goto next_hit;
                if (s_prev > m_lb) m_lb = s_prev;
                sc += 32u;
            }
            if (sc < max_left) {
                score runS = s_prev;
                while (sc < max_left && runS >= m_lb - xDrop) {
                    runS += msub64[t_cls[pos1 - 1u - sc] | q_cls[pos2 - 1u - sc]];
                    sc++;
                    if (runS > m_ub) {
                        m_ub = runS;
                        if (m_ub >= need_left) goto emit_cand;
                    }
                    if (runS > m_lb) m_lb = runS;
                }
            }
            goto next_hit;
        } else {
            score rightScore = 0;
            uint32_t rightScanned = 0;
            int32_t rel0 = 0;
            uint32_t sc = 0;
            while (sc + 32u <= max_right) {
                __m256i vr8 = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(t_cls + pos1 + sc)),
                                              _mm256_loadu_si256((const __m256i *)(q_cls + pos2 + sc)));
                __m512i v_p = _mm512_permutex2var_epi16(v_sub_lo, _mm512_cvtepu8_epi16(vr8), v_sub_hi);
                v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 2));
                v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 4));
                v_p = _mm512_adds_epi16(v_p, _mm512_bslli_epi128(v_p, 8));
                v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_p));
                v_p = _mm512_adds_epi16(v_p, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_p));
                v_p = _mm512_adds_epi16(v_p, _mm512_set1_epi16((int16_t)rel0));
                __m512i v_m = _mm512_max_epi16(v_p, v_zero);
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 2));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 4));
                v_m = _mm512_max_epi16(v_m, _mm512_bslli_epi128(v_m, 8));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_m));
                v_m = _mm512_max_epi16(v_m, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_m));
                __mmask32 dropped = _mm512_cmplt_epi16_mask(v_p, _mm512_subs_epi16(v_m, v_xdrop16));
                if (dropped != 0u) {
                    int stop_k = __builtin_ctz((uint32_t)dropped);
                    __m512i v_mb = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)stop_k), v_m);
                    rightScore += (score)(int16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_mb), 0);
                    rightScanned = sc + (uint32_t)stop_k + 1u;
                    goto bnd_r_done;
                }
                int16_t mb  = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_m, 3), 7);
                int16_t p31 = (int16_t)_mm_extract_epi16(_mm512_extracti32x4_epi32(v_p, 3), 7);
                rightScore += (score)mb;
                rel0 = (int32_t)p31 - (int32_t)mb;
                sc += 32u;
            }
            {
                score runScore = rightScore + rel0;
                while (sc < max_right && runScore >= rightScore - xDrop) {
                    runScore += msub64[t_cls[pos1 + sc] | q_cls[pos2 + sc]];
                    sc++;
                    if (runScore > rightScore) rightScore = runScore;
                }
                rightScanned = sc;
            }
            bnd_r_done:;
            uint32_t extent = (uint32_t)((int32_t)(pos1 + rightScanned) - diag);
            if (extent > oldDiagEnd || (uint32_t)(entry >> 32) != ep) {
                diag_tab[hDiag] = ((uint64_t)ep << 32) | (uint64_t)(extent > oldDiagEnd ? extent : oldDiagEnd);
            }
            score need_left = hsp_s - rightScore;
            if (need_left <= 0) goto emit_cand;
            if ((int64_t)max_left * (int64_t)max_sub < (int64_t)need_left) continue;
            score runS = 0, bestS = 0;
            for (uint32_t lsc = 0; lsc < max_left && runS >= bestS - xDrop; lsc++) {
                runS += msub64[t_cls[pos1 - 1u - lsc] | q_cls[pos2 - 1u - lsc]];
                if (runS > bestS) {
                    bestS = runS;
                    if (bestS >= need_left) goto emit_cand;
                }
            }
            continue;
        }

    emit_cand:
        cand_buf[n_cand].pos1       = pos1;
        cand_buf[n_cand].pos2       = pos2;
        cand_buf[n_cand].stop_l_pos = stop_l_pos;
        cand_buf[n_cand].stop_r_pos = stop_r_pos;
        n_cand++;
        if (__builtin_expect(n_cand == CLI_HSP_CAND_BATCH, 0)) {
            h++;
            break;
        }
    next_hit:;
    }

    *cur_h = h;
    return n_cand;
}

static CliPackedHit *cli_radix_sort_hits(CliPackedHit *a, CliPackedHit *b, uint32_t n, uint32_t max_key) {
    if (n <= 32u) {
        for (uint32_t i = 1; i < n; i++) {
            CliPackedHit x = a[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && a[j].key > x.key) { a[j + 1] = a[j]; j--; }
            a[j + 1] = x;
        }
        return a;
    }
    if (max_key < (1u << 18)) {
        uint32_t cnt0[512], cnt1[512];
        memset(cnt0, 0, sizeof(cnt0));
        memset(cnt1, 0, sizeof(cnt1));
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 511u]++;
            cnt1[k >> 9]++;
        }
        CliPackedHit *src = a, *dst = b;
        uint32_t sum = 0;
        for (uint32_t i = 0; i < 512u; i++) { uint32_t c = cnt0[i]; cnt0[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt0[src[i].key & 511u]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
        if (cnt1[src[0].key >> 9] != n) {
            sum = 0;
            for (uint32_t i = 0; i < 512u; i++) { uint32_t c = cnt1[i]; cnt1[i] = sum; sum += c; }
            for (uint32_t i = 0; i < n; i++) dst[cnt1[src[i].key >> 9]++] = src[i];
            { CliPackedHit *t = src; src = dst; dst = t; }
        }
        return src;
    }

    uint32_t cnt0[256], cnt1[256], cnt2[256], cnt3[256];
    memset(cnt0, 0, sizeof(cnt0));
    memset(cnt1, 0, sizeof(cnt1));
    memset(cnt2, 0, sizeof(cnt2));
    int need_p3 = (max_key >= (1u << 24));
    if (need_p3) {
        memset(cnt3, 0, sizeof(cnt3));
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 255u]++; cnt1[(k >> 8) & 255u]++; cnt2[(k >> 16) & 255u]++; cnt3[k >> 24]++;
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = a[i].key;
            cnt0[k & 255u]++; cnt1[(k >> 8) & 255u]++; cnt2[(k >> 16) & 255u]++;
        }
    }
    CliPackedHit *src = a, *dst = b;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt0[i]; cnt0[i] = sum; sum += c; }
    for (uint32_t i = 0; i < n; i++) dst[cnt0[src[i].key & 255u]++] = src[i];
    { CliPackedHit *t = src; src = dst; dst = t; }
    if (cnt1[(src[0].key >> 8) & 255u] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt1[i]; cnt1[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt1[(src[i].key >> 8) & 255u]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
    }
    if (cnt2[(src[0].key >> 16) & 255u] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt2[i]; cnt2[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt2[(src[i].key >> 16) & 255u]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
    }
    if (need_p3 && cnt3[src[0].key >> 24] != n) {
        sum = 0;
        for (uint32_t i = 0; i < 256u; i++) { uint32_t c = cnt3[i]; cnt3[i] = sum; sum += c; }
        for (uint32_t i = 0; i < n; i++) dst[cnt3[src[i].key >> 24]++] = src[i];
        { CliPackedHit *t = src; src = dst; dst = t; }
    }
    return src;
}

// Unified generalized Stage-2 join supporting:
// - ANY ry_buckets <= 32768, ANY ag_bits <= 15
// - BOTH with_trans == 1 (VPTESTNMW + exact transFlips lz_rank) AND with_trans == 0 (VPCMPEQW)
// - BOTH packed q_pk32 (single stream) AND split (q_ag_arr + q_pos_arr for whole-chromosome queries!)
// - Pinned ZMM tiers for tn <= 256 AND L1d bitmap + linked-list exact-order probe for tn > 256!
static __attribute__((noinline)) uint32_t cli_s2_join_general(FastCliEngine *ctx, int use_pk32) {
    const uint32_t   ry_buckets  = ctx->ry_buckets;
    const uint32_t   ag_bits     = ctx->ag_bits;
    const uint32_t   ag_mask     = (1u << ag_bits) - 1u;
    const uint32_t   with_trans  = ctx->with_trans;
    const uint32_t * restrict ry_off    = ctx->ry_off;
    const uint32_t * restrict q_ry_off  = ctx->q_ry_off;
    const uint16_t * restrict ag_arr    = ctx->ag_arr;
    const uint32_t * restrict pos_arr   = ctx->pos_arr;
    const uint32_t * restrict q_pk32    = ctx->q_pk32;
    const uint16_t * restrict q_ag_arr  = ctx->q_ag_arr;
    const uint32_t * restrict q_pos_arr = ctx->q_pos_arr;
    const uint8_t  * restrict lz_rank   = ctx->lz_rank;
    const uint16_t * restrict r2bit     = ctx->rank_to_ag_bit;
    uint32_t * restrict ag_head32       = ctx->ag_head32;
    uint32_t * restrict ag_next32       = ctx->ag_next32;

    const __m512i v_one16 = _mm512_set1_epi16(1);

    uint32_t      n_hits   = 0;
    CliPackedHit *hits     = ctx->hits_a;
    uint32_t      hits_cap = ctx->hits_cap;

    for (uint32_t ry = 0; ry < ry_buckets; ry++) {
        uint32_t tbeg = ry_off[ry],   tend = ry_off[ry + 1u];
        uint32_t qbeg = q_ry_off[ry], qend = q_ry_off[ry + 1u];
        uint32_t tn = tend - tbeg;
        uint32_t qn = qend - qbeg;
        if (tn == 0u || qn == 0u) continue;

#define CLI_LOAD_Q(qi_idx, qag_var, pos2sh_var) \
    do { \
        if (use_pk32) { \
            uint32_t _qpk = q_pk32[(qi_idx)]; \
            (qag_var)    = (uint16_t)(_qpk & ag_mask); \
            (pos2sh_var) = (_qpk >> ag_bits) << 4; \
        } else { \
            (qag_var)    = q_ag_arr[(qi_idx)]; \
            (pos2sh_var) = q_pos_arr[(qi_idx)] << 4; \
        } \
    } while (0)

#define CLI_MATCH32(vt_reg, vq_reg, m_out) \
    do { \
        if (with_trans == 1u) { \
            __m512i _vx = _mm512_xor_si512((vt_reg), (vq_reg)); \
            (m_out) = _mm512_testn_epi16_mask(_vx, _mm512_sub_epi16(_vx, v_one16)); \
        } else { \
            (m_out) = _mm512_cmpeq_epi16_mask((vt_reg), (vq_reg)); \
        } \
    } while (0)

#define CLI_EMIT_MASK64(mm_val, base_idx, qag_val, pos2sh_val) \
    do { \
        uint64_t _mm = (mm_val); \
        uint32_t _base = (base_idx); \
        while (_mm) { \
            uint32_t _lane = (uint32_t)__builtin_ctzll(_mm); \
            _mm &= _mm - 1ULL; \
            uint32_t _idx = _base + _lane; \
            uint32_t _rk  = (with_trans == 1u) ? (uint32_t)lz_rank[_lzcnt_u32((uint32_t)(ag_arr[_idx] ^ (qag_val)))] : 0u; \
            hits[n_hits].key  = (pos2sh_val) | _rk; \
            hits[n_hits].pos1 = pos_arr[_idx]; \
            n_hits++; \
        } \
    } while (0)

        if (tn <= 32u) {
            __m512i vt0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg));
            uint32_t vm0 = (tn == 32u) ? 0xFFFFFFFFu : ((1u << tn) - 1u);
            uint32_t qi = qbeg;
            for (; qi + 1u < qend; qi += 2u) {
                uint16_t qagA, qagB;
                uint32_t pos2A, pos2B;
                CLI_LOAD_Q(qi,      qagA, pos2A);
                CLI_LOAD_Q(qi + 1u, qagB, pos2B);
                __m512i vqA = _mm512_set1_epi16((short)qagA);
                __m512i vqB = _mm512_set1_epi16((short)qagB);
                __mmask32 mA0, mB0;
                CLI_MATCH32(vt0, vqA, mA0);
                CLI_MATCH32(vt0, vqB, mB0);
                uint32_t mmA = ((uint32_t)mA0) & vm0;
                uint32_t mmB = ((uint32_t)mB0) & vm0;
                if (__builtin_expect((mmA | mmB) != 0u, 0)) {
                    if (__builtin_expect(n_hits + 64u > hits_cap, 0)) {
                        cli_ensure_hits(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    CLI_EMIT_MASK64((uint64_t)mmA, tbeg, qagA, pos2A);
                    CLI_EMIT_MASK64((uint64_t)mmB, tbeg, qagB, pos2B);
                }
            }
            for (; qi < qend; qi++) {
                uint16_t qag; uint32_t pos2_sh;
                CLI_LOAD_Q(qi, qag, pos2_sh);
                __m512i vq = _mm512_set1_epi16((short)qag);
                __mmask32 m0;
                CLI_MATCH32(vt0, vq, m0);
                uint32_t mm = ((uint32_t)m0) & vm0;
                if (__builtin_expect(mm != 0u, 0)) {
                    if (__builtin_expect(n_hits + 32u > hits_cap, 0)) {
                        cli_ensure_hits(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    CLI_EMIT_MASK64((uint64_t)mm, tbeg, qag, pos2_sh);
                }
            }
        } else if (tn <= 64u) {
            __m512i vt0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg +  0u));
            __m512i vt1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            uint64_t vm0 = (tn == 64u) ? ~0ULL : ((1ULL << tn) - 1ULL);
            uint32_t qi = qbeg;
            for (; qi + 1u < qend; qi += 2u) {
                uint16_t qagA, qagB;
                uint32_t pos2A, pos2B;
                CLI_LOAD_Q(qi,      qagA, pos2A);
                CLI_LOAD_Q(qi + 1u, qagB, pos2B);
                __m512i vqA = _mm512_set1_epi16((short)qagA);
                __m512i vqB = _mm512_set1_epi16((short)qagB);
                __mmask32 mA0, mA1, mB0, mB1;
                CLI_MATCH32(vt0, vqA, mA0); CLI_MATCH32(vt1, vqA, mA1);
                CLI_MATCH32(vt0, vqB, mB0); CLI_MATCH32(vt1, vqB, mB1);
                uint64_t mmA = ((uint64_t)(uint32_t)mA0 | ((uint64_t)(uint32_t)mA1 << 32)) & vm0;
                uint64_t mmB = ((uint64_t)(uint32_t)mB0 | ((uint64_t)(uint32_t)mB1 << 32)) & vm0;
                if (__builtin_expect((mmA | mmB) != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 128u > hits_cap, 0)) {
                        cli_ensure_hits(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    CLI_EMIT_MASK64(mmA, tbeg, qagA, pos2A);
                    CLI_EMIT_MASK64(mmB, tbeg, qagB, pos2B);
                }
            }
            for (; qi < qend; qi++) {
                uint16_t qag; uint32_t pos2_sh;
                CLI_LOAD_Q(qi, qag, pos2_sh);
                __m512i vq = _mm512_set1_epi16((short)qag);
                __mmask32 m0, m1;
                CLI_MATCH32(vt0, vq, m0); CLI_MATCH32(vt1, vq, m1);
                uint64_t mm = ((uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32)) & vm0;
                if (__builtin_expect(mm != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 64u > hits_cap, 0)) {
                        cli_ensure_hits(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    CLI_EMIT_MASK64(mm, tbeg, qag, pos2_sh);
                }
            }
        } else if (tn <= 128u) {
            __m512i vt0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg +  0u));
            __m512i vt1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 32u));
            __m512i vt2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 64u));
            __m512i vt3 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 96u));
            uint64_t vm1 = (tn == 128u) ? ~0ULL : ((1ULL << (tn - 64u)) - 1ULL);
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint16_t qag; uint32_t pos2_sh;
                CLI_LOAD_Q(qi, qag, pos2_sh);
                __m512i vq = _mm512_set1_epi16((short)qag);
                __mmask32 m0, m1, m2, m3;
                CLI_MATCH32(vt0, vq, m0); CLI_MATCH32(vt1, vq, m1);
                CLI_MATCH32(vt2, vq, m2); CLI_MATCH32(vt3, vq, m3);
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = ((uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32)) & vm1;
                if (__builtin_expect((mm0 | mm1) != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 128u > hits_cap, 0)) {
                        cli_ensure_hits(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    CLI_EMIT_MASK64(mm0, tbeg,       qag, pos2_sh);
                    CLI_EMIT_MASK64(mm1, tbeg + 64u, qag, pos2_sh);
                }
            }
        } else if (tn <= 256u) {
            __m512i vt0 = _mm512_loadu_si512((const void *)(ag_arr + tbeg +   0u));
            __m512i vt1 = _mm512_loadu_si512((const void *)(ag_arr + tbeg +  32u));
            __m512i vt2 = _mm512_loadu_si512((const void *)(ag_arr + tbeg +  64u));
            __m512i vt3 = _mm512_loadu_si512((const void *)(ag_arr + tbeg +  96u));
            __m512i vt4 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 128u));
            __m512i vt5 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 160u));
            __m512i vt6 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 192u));
            __m512i vt7 = _mm512_loadu_si512((const void *)(ag_arr + tbeg + 224u));
            uint64_t vm2 = (tn >= 192u) ? ~0ULL : ((1ULL << (tn - 128u)) - 1ULL);
            uint64_t vm3 = (tn <= 192u) ?  0ULL : ((tn == 256u) ? ~0ULL : ((1ULL << (tn - 192u)) - 1ULL));
            for (uint32_t qi = qbeg; qi < qend; qi++) {
                uint16_t qag; uint32_t pos2_sh;
                CLI_LOAD_Q(qi, qag, pos2_sh);
                __m512i vq = _mm512_set1_epi16((short)qag);
                __mmask32 m0, m1, m2, m3, m4, m5, m6, m7;
                CLI_MATCH32(vt0, vq, m0); CLI_MATCH32(vt1, vq, m1);
                CLI_MATCH32(vt2, vq, m2); CLI_MATCH32(vt3, vq, m3);
                CLI_MATCH32(vt4, vq, m4); CLI_MATCH32(vt5, vq, m5);
                CLI_MATCH32(vt6, vq, m6); CLI_MATCH32(vt7, vq, m7);
                uint64_t mm0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
                uint64_t mm1 = (uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32);
                uint64_t mm2 = ((uint64_t)(uint32_t)m4 | ((uint64_t)(uint32_t)m5 << 32)) & vm2;
                uint64_t mm3 = ((uint64_t)(uint32_t)m6 | ((uint64_t)(uint32_t)m7 << 32)) & vm3;
                if (__builtin_expect((mm0 | mm1 | mm2 | mm3) != 0ULL, 0)) {
                    if (__builtin_expect(n_hits + 256u > hits_cap, 0)) {
                        cli_ensure_hits(ctx, n_hits + 4096u);
                        hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                    }
                    CLI_EMIT_MASK64(mm0, tbeg,        qag, pos2_sh);
                    CLI_EMIT_MASK64(mm1, tbeg +  64u, qag, pos2_sh);
                    CLI_EMIT_MASK64(mm2, tbeg + 128u, qag, pos2_sh);
                    CLI_EMIT_MASK64(mm3, tbeg + 192u, qag, pos2_sh);
                }
            }
        } else {
#undef CLI_LOAD_Q
#undef CLI_MATCH32
#undef CLI_EMIT_MASK64
            // Large bucket (tn > 256): L1d bitmap (<= 4 KiB) + linked list in exact transFlips order
            uint64_t bm[512] __attribute__((aligned(64)));
            uint32_t bm_words = (ctx->ag_space + 63u) >> 6;
            memset(bm, 0, (size_t)bm_words * sizeof(uint64_t));

            const uint16_t *t_ag_b  = ag_arr + tbeg;
            const uint32_t *t_pos_b = pos_arr + tbeg;
            for (int32_t k = (int32_t)tn - 1; k >= 0; k--) {
                uint32_t ag = t_ag_b[k];
                bm[ag >> 6] |= 1ULL << (ag & 63u);
                ag_next32[k] = ag_head32[ag];
                ag_head32[ag] = (uint32_t)k;
            }

            if (with_trans == 1u) {
                for (uint32_t qi = qbeg; qi < qend; qi++) {
                    uint32_t qag, pos2_sh;
                    if (use_pk32) {
                        uint32_t qpk = q_pk32[qi];
                        qag     = qpk & ag_mask;
                        pos2_sh = (qpk >> ag_bits) << 4;
                    } else {
                        qag     = q_ag_arr[qi];
                        pos2_sh = q_pos_arr[qi] << 4;
                    }
                    // Exact match (rank 0)
                    if ((bm[qag >> 6] >> (qag & 63u)) & 1ULL) {
                        if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                            cli_ensure_hits(ctx, n_hits + tn + 4096u);
                            hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                        }
                        for (uint32_t idx = ag_head32[qag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                            hits[n_hits].key  = pos2_sh;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                    // 1-transition matches in exact transFlips order (rank 1..ag_bits)
                    for (uint32_t r = 0; r < ag_bits; r++) {
                        uint32_t t_ag = qag ^ (uint32_t)r2bit[r];
                        if ((bm[t_ag >> 6] >> (t_ag & 63u)) & 1ULL) {
                            if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                                cli_ensure_hits(ctx, n_hits + tn + 4096u);
                                hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                            }
                            uint32_t key = pos2_sh | (r + 1u);
                            for (uint32_t idx = ag_head32[t_ag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                                hits[n_hits].key  = key;
                                hits[n_hits].pos1 = t_pos_b[idx];
                                n_hits++;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t qi = qbeg; qi < qend; qi++) {
                    uint32_t qag, pos2_sh;
                    if (use_pk32) {
                        uint32_t qpk = q_pk32[qi];
                        qag     = qpk & ag_mask;
                        pos2_sh = (qpk >> ag_bits) << 4;
                    } else {
                        qag     = q_ag_arr[qi];
                        pos2_sh = q_pos_arr[qi] << 4;
                    }
                    if ((bm[qag >> 6] >> (qag & 63u)) & 1ULL) {
                        if (__builtin_expect(n_hits + tn > hits_cap, 0)) {
                            cli_ensure_hits(ctx, n_hits + tn + 4096u);
                            hits = ctx->hits_a; hits_cap = ctx->hits_cap;
                        }
                        for (uint32_t idx = ag_head32[qag]; idx != UINT32_MAX; idx = ag_next32[idx]) {
                            hits[n_hits].key  = pos2_sh;
                            hits[n_hits].pos1 = t_pos_b[idx];
                            n_hits++;
                        }
                    }
                }
            }

            for (uint32_t k = 0; k < tn; k++) ag_head32[t_ag_b[k]] = UINT32_MAX;
        }
    }
    return n_hits;
}

static inline void cli_process_single_hit(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint32_t pos1, uint32_t pos2,
    hitprocinfo *hp
) {
    if (t_cls != NULL && q_len < (1u << 28)) {
        CliPackedHit ph = { pos2 << 4, pos1 };
        uint32_t cur = 0;
        if (cli_run_xdrop_batch_leaf(ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                                     hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->msub64,
                                     t_cls, t_len, q_cls, q_len, &ph, 1u, &cur, ctx->cand_buf) != 0u) {
            CliHspCand c = ctx->cand_buf[0];
            cli_finalize_hsp_candidate(t_v, q_v, c.pos1, c.pos2,
                                       (int32_t)c.pos1 - (int32_t)c.pos2,
                                       c.stop_l_pos, c.stop_r_pos, hp);
        }
    } else {
        cli_process_seed_hit_scalar(ctx, t_v, t_len, q_v, q_len, pos1, pos2, hp);
    }
}

static void cli_probe_direct_seed(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    uint64_t w, uint32_t pos2, const __m512i v_one16,
    hitprocinfo *hp
) {
    uint32_t ry  = (uint32_t)_pext_u64(w, ctx->mask_ry);
    uint32_t beg = ctx->ry_off[ry];
    uint32_t end = ctx->ry_off[ry + 1u];
    if (beg == end) return;

    uint16_t qag  = (uint16_t)_pext_u64(w, ctx->mask_ag);
    __m512i v_qag = _mm512_set1_epi16((short)qag);

    const uint16_t *ag_arr  = ctx->ag_arr;
    const uint32_t *pos_arr = ctx->pos_arr;
    uint32_t n_hits = 0;
    CliRawHit *hits = ctx->hit_buf;
    uint32_t j = beg;

    if (ctx->with_trans == 1u) {
        for (; j + 32u <= end; j += 32u) {
            __m512i v_t   = _mm512_loadu_si512((const void *)(ag_arr + j));
            __m512i v_xor = _mm512_xor_si512(v_t, v_qag);
            __mmask32 m   = _mm512_testn_epi16_mask(v_xor, _mm512_sub_epi16(v_xor, v_one16));
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = (uint16_t)ctx->lz_rank[_lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag))];
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
        uint32_t rem = end - j;
        if (rem > 0u) {
            __m512i v_t   = _mm512_loadu_si512((const void *)(ag_arr + j));
            __m512i v_xor = _mm512_xor_si512(v_t, v_qag);
            __mmask32 tail_mask = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            __mmask32 m   = _mm512_mask_testn_epi16_mask(tail_mask, v_xor, _mm512_sub_epi16(v_xor, v_one16));
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = (uint16_t)ctx->lz_rank[_lzcnt_u32((uint32_t)(ag_arr[idx] ^ qag))];
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
    } else {
        for (; j + 32u <= end; j += 32u) {
            __m512i v_t = _mm512_loadu_si512((const void *)(ag_arr + j));
            __mmask32 m = _mm512_cmpeq_epi16_mask(v_t, v_qag);
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = 0u;
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
        uint32_t rem = end - j;
        if (rem > 0u) {
            __m512i v_t = _mm512_loadu_si512((const void *)(ag_arr + j));
            __mmask32 tail_mask = (rem == 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            __mmask32 m = _mm512_mask_cmpeq_epi16_mask(tail_mask, v_t, v_qag);
            if (__builtin_expect(m != 0u, 0)) {
                uint32_t mm = (uint32_t)m;
                do {
                    uint32_t lane = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    uint32_t idx = j + lane;
                    if (__builtin_expect(n_hits >= ctx->hit_cap, 0)) {
                        ctx->hit_cap *= 2u;
                        ctx->hit_buf = (CliRawHit *)realloc(ctx->hit_buf, (size_t)ctx->hit_cap * sizeof(CliRawHit));
                        hits = ctx->hit_buf;
                    }
                    hits[n_hits].xor_val = 0u;
                    hits[n_hits].pos1    = pos_arr[idx];
                    n_hits++;
                } while (mm);
            }
        }
    }

    if (n_hits == 0u) return;
    if (n_hits == 1u || ctx->with_trans == 0u) {
        for (uint32_t a = 0; a < n_hits; a++) {
            cli_process_single_hit(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[a].pos1, pos2, hp);
        }
    } else {
        for (uint32_t a = 1; a < n_hits; a++) {
            CliRawHit key = hits[a];
            int32_t k = (int32_t)a - 1;
            while (k >= 0 && hits[k].xor_val > key.xor_val) {
                hits[k + 1] = hits[k];
                k--;
            }
            hits[k + 1] = key;
        }
        for (uint32_t a = 0; a < n_hits; a++) {
            cli_process_single_hit(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, hits[a].pos1, pos2, hp);
        }
    }
}

static void cli_search_direct(
    FastCliEngine *ctx,
    const u8 *t_v, const u8 *t_cls, uint32_t t_len,
    const u8 *q_v, const u8 *q_cls, uint32_t q_len,
    hitprocinfo *hp
) {
    const uint32_t seed_len = ctx->seed_len;
    if (q_len < seed_len) return;
    cli_reset_diag_hash(ctx);

    const __m512i v_u2b0  = _mm512_load_si512((const void *)(ctx->u2b_128 +  0));
    const __m512i v_u2b1  = _mm512_load_si512((const void *)(ctx->u2b_128 + 64));
    const __m512i v_one16 = _mm512_set1_epi16(1);
    uint8_t bbuf[64] __attribute__((aligned(64)));

    uint64_t w = 0;
    uint32_t run = 0;
    uint32_t i = 0;

    for (; i + 64u <= q_len; i += 64u) {
        __m512i v_in  = _mm512_loadu_si512((const void *)(q_v + i));
        __m512i v_b2  = _mm512_permutex2var_epi8(v_u2b0, v_in, v_u2b1);
        __mmask64 bad = _mm512_movepi8_mask(_mm512_or_si512(v_b2, v_in));
        if (bad == 0xFFFFFFFFFFFFFFFFULL) {
            run = 0; w = 0;
            continue;
        }
        _mm512_store_si512((void *)bbuf, v_b2);
        if (bad == 0ULL) {
            uint32_t k = 0;
            if (run < seed_len - 1u) {
                uint32_t need = (seed_len - 1u) - run;
                for (; k < need; k++) w = (w << 2) | (uint64_t)bbuf[k];
            }
            for (; k < 64u; k++) {
                w = (w << 2) | (uint64_t)bbuf[k];
                cli_probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, i + k + 1u, v_one16, hp);
            }
            run += 64u;
        } else {
            uint64_t bm = (uint64_t)bad;
            for (uint32_t k = 0; k < 64u; k++) {
                if ((bm >> k) & 1ULL) {
                    run = 0; w = 0;
                } else {
                    w = (w << 2) | (uint64_t)bbuf[k];
                    run++;
                    if (run >= seed_len) {
                        cli_probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, i + k + 1u, v_one16, hp);
                    }
                }
            }
        }
    }
    const s8 *u2b = upper_nuc_to_bits;
    for (; i < q_len; i++) {
        int8_t b = u2b[q_v[i]];
        if (b < 0) { run = 0; w = 0; continue; }
        w = (w << 2) | (uint64_t)(uint8_t)b;
        run++;
        if (run >= seed_len) {
            cli_probe_direct_seed(ctx, t_v, t_cls, t_len, q_v, q_cls, q_len, w, i + 1u, v_one16, hp);
        }
    }
}

void fast_lastz_cli_search_strand(seq *target, seq *query, control *p, void *hitProcInfo) {
    (void)p;
    FastCliEngine *ctx = &g_cli;
    if (!ctx->active || ctx->n_t_seeds == 0u) return;

    uint32_t t_len = target->len;
    uint32_t q_len = query->len;
    if (t_len < ctx->seed_len || q_len < ctx->seed_len) return;

    hitprocinfo *hp = (hitprocinfo *)hitProcInfo;
    int q_cls_ok = 0;
    if (ctx->t_cls_ok) {
        cli_ensure_u8(&ctx->q_cls, &ctx->q_cls_cap, q_len + 128u);
        q_cls_ok = cli_encode_mcls(ctx->q_cls, query->v, q_len, ctx->mcls_q);
    }
    const u8 *t_cls = (ctx->t_cls_ok && q_cls_ok) ? ctx->t_cls : NULL;

    if (ctx->n_t_seeds >= 4096u && q_len >= 2048u && q_len < (1u << 28)) {
        cli_reset_diag_hash(ctx);

        if (q_len > ctx->q_seed_cap) {
            uint32_t nc = cli_next_pow2(q_len);
            free(ctx->q_tmp_pack); free(ctx->q_pk32); free(ctx->q_ag_arr); free(ctx->q_pos_arr);
            ctx->q_tmp_pack = (uint64_t *)cli_alloc64((size_t)nc * sizeof(uint64_t));
            ctx->q_pk32     = (uint32_t *)cli_alloc64((size_t)(nc + 64u) * sizeof(uint32_t));
            ctx->q_ag_arr   = (uint16_t *)cli_alloc64((size_t)(nc + 64u) * sizeof(uint16_t));
            ctx->q_pos_arr  = (uint32_t *)cli_alloc64((size_t)(nc + 64u) * sizeof(uint32_t));
            ctx->q_seed_cap = nc;
        }

        uint32_t n_q = cli_extract_seeds_packed(ctx, query->v, q_len, 1u, ctx->q_tmp_pack, ctx->q_ry_cur);
        if (n_q == 0u) return;

        int use_pk32 = (ctx->ag_bits <= 15u && q_len < (1u << (32u - ctx->ag_bits)));
        if (use_pk32) {
            cli_scatter_pk32(ctx->q_tmp_pack, n_q, ctx->ry_buckets, ctx->ag_bits,
                             ctx->q_ry_off, ctx->q_ry_cur, ctx->q_pk32);
        } else {
            cli_scatter_split(ctx->q_tmp_pack, n_q, ctx->ry_buckets,
                              ctx->q_ry_off, ctx->q_ry_cur, ctx->q_ag_arr, ctx->q_pos_arr, 0);
        }

        uint32_t n_hits = cli_s2_join_general(ctx, use_pk32);
        if (n_hits == 0u) return;

        CliPackedHit *sorted = cli_radix_sort_hits(ctx->hits_a, ctx->hits_b, n_hits, (q_len << 4) | 15u);

        if (t_cls != NULL) {
            uint32_t cur_h = 0;
            while (cur_h < n_hits) {
                uint32_t nc = cli_run_xdrop_batch_leaf(
                    ctx->diag_tab, ctx->cur_epoch, ctx->seed_len,
                    hp->xDrop, hp->hspThreshold.s, ctx->max_sub, ctx->msub64,
                    t_cls, t_len, ctx->q_cls, q_len,
                    sorted, n_hits, &cur_h, ctx->cand_buf);
                for (uint32_t c = 0; c < nc; c++) {
                    CliHspCand hc = ctx->cand_buf[c];
                    cli_finalize_hsp_candidate(target->v, query->v,
                                               hc.pos1, hc.pos2,
                                               (int32_t)hc.pos1 - (int32_t)hc.pos2,
                                               hc.stop_l_pos, hc.stop_r_pos, hp);
                }
            }
        } else {
            for (uint32_t h = 0; h < n_hits; h++) {
                cli_process_seed_hit_scalar(ctx, target->v, t_len, query->v, q_len,
                                            sorted[h].pos1, sorted[h].key >> 4, hp);
            }
        }
    } else {
        cli_search_direct(ctx, target->v, t_cls, t_len, query->v, ctx->q_cls, q_len, hp);
    }
}

void fast_lastz_cli_cleanup(void) {
    FastCliEngine *ctx = &g_cli;
    free(ctx->t_cls);      ctx->t_cls = NULL;      ctx->t_cls_cap = 0;
    free(ctx->q_cls);      ctx->q_cls = NULL;      ctx->q_cls_cap = 0;
    free(ctx->tmp_pack);   ctx->tmp_pack = NULL;   ctx->seed_cap = 0;
    free(ctx->ry_off);     ctx->ry_off = NULL;
    free(ctx->ry_cur);     ctx->ry_cur = NULL;
    free(ctx->ag_arr);     ctx->ag_arr = NULL;
    free(ctx->pos_arr);    ctx->pos_arr = NULL;
    free(ctx->ag_next32);  ctx->ag_next32 = NULL;  ctx->arr_cap = 0;
    free(ctx->q_ry_off);   ctx->q_ry_off = NULL;
    free(ctx->q_ry_cur);   ctx->q_ry_cur = NULL;
    free(ctx->q_tmp_pack); ctx->q_tmp_pack = NULL;
    free(ctx->q_pk32);     ctx->q_pk32 = NULL;
    free(ctx->q_ag_arr);   ctx->q_ag_arr = NULL;
    free(ctx->q_pos_arr);  ctx->q_pos_arr = NULL;  ctx->q_seed_cap = 0;
    free(ctx->ag_head32);  ctx->ag_head32 = NULL;
    free(ctx->hit_buf);    ctx->hit_buf = NULL;    ctx->hit_cap = 0;
    free(ctx->hits_a);     ctx->hits_a = NULL;
    free(ctx->hits_b);     ctx->hits_b = NULL;     ctx->hits_cap = 0;
    free(ctx->diag_tab);   ctx->diag_tab = NULL;
    ctx->active = 0;
}

#endif // __AVX512BW__ && __AVX512VBMI__ && __BMI2__

