#!/usr/bin/env python3
"""
Step 1 (Engine A) Dataset Miner on p2:
Mines real LASTZ [1650, 3000) ungapped Twilight HSPs + >=3000 Main HSPs across strictly
chromosome-isolated TRAIN, VAL, and HOLDOUT splits of galGal6 x taeGut2 (both whole-chromosome
and 1 Mbp x 1 Mbp Progressive-Cactus chunk pairs), labels them via 4-path phylogenetic
stepping-stone base-level projection, and extracts 100% C-bit-exact (X_seq [192,16], X_ctx [16])
uint8 tensors via `twilight_featurizer.c`.
"""

import argparse
import collections
import concurrent.futures
import ctypes
import gzip
import json
import os
import subprocess
import tempfile
import time
import numpy as np

HOLDOUT_CHRS = ["chr15", "chr19", "chr21", "chr23", "chr24"]
VAL_CHRS     = ["chr14", "chr18", "chr20", "chr22", "chr26", "chr28"]
TRAIN_CHRS   = [
    "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9",
    "chr10", "chr11", "chr12", "chr13", "chr16", "chr17", "chr25", "chr27", "chrZ"
]
# Extra avian macro-fission pairs strictly inside TRAIN
TRAIN_EXTRA_HOM_PAIRS = [("chr1", "chr1"), ("chr1", "chr1A"), ("chr4", "chr4A")]

COMP_TABLE = str.maketrans("ACGTacgtNnRrYySsWwKkMmBbDdHhVv", "TGCAtgcaNnYyRrSsWwMmKkVvHhDdBb")

_CIGAR_C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <zlib.h>
#include <omp.h>

typedef struct {
    const char *name;
    int64_t     off;
} ContigEnt;

static int find_contig_off(const ContigEnt *arr, int n, const char *nm, size_t nm_len, int64_t *out_off) {
    // Fast linear/hash scan over ~40-500 contigs; let's binary-search sorted ContigEnt!
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c = strncmp(arr[mid].name, nm, nm_len);
        if (c == 0 && arr[mid].name[nm_len] == '\0') {
            *out_off = arr[mid].off;
            return 1;
        }
        if (c < 0 || (c == 0 && arr[mid].name[nm_len] != '\0')) {
            //Wait: if c==0 and arr[mid].name[nm_len] != '\0', arr[mid].name is longer -> arr[mid].name > nm!
            if (c == 0) hi = mid - 1;
            else lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return 0;
}

static int cmp_contig_ent(const void *pa, const void *pb) {
    const ContigEnt *a = (const ContigEnt *)pa;
    const ContigEnt *b = (const ContigEnt *)pb;
    return strcmp(a->name, b->name);
}

typedef struct {
    int64_t score;
    int64_t tsg;
    int64_t qsg;
    int64_t qeg;
    int32_t sbit;
    size_t  cg_off;
} PafRec;

static int cmp_paf_rec_desc(const void *pa, const void *pb) {
    const PafRec *a = (const PafRec *)pa;
    const PafRec *b = (const PafRec *)pb;
    if (a->score != b->score) return (a->score > b->score) ? -1 : 1;
    return (a->tsg < b->tsg) ? -1 : ((a->tsg > b->tsg) ? 1 : 0);
}

static void project_cigar_one(
    int64_t *proj,
    int64_t ts_g,
    int64_t qs_g,
    int64_t qe_g,
    int32_t sbit,
    const char *cg
) {
    int64_t t_cur = ts_g;
    int64_t q_cur = (sbit == 0) ? qs_g : (qe_g - 1);
    int64_t q_step = (sbit == 0) ? 1 : -1;
    const unsigned char *p = (const unsigned char *)cg;
    while (*p) {
        int64_t L = 0;
        while (*p >= '0' && *p <= '9') {
            L = L * 10 + (*p - '0');
            p++;
        }
        unsigned char op = *p;
        if (!op) break;
        p++;
        if (op == '=' || op == 'X' || op == 'M') {
            for (int64_t k = 0; k < L; k++) {
                if (proj[t_cur] < 0) {
                    proj[t_cur] = (q_cur << 1) | (int64_t)sbit;
                }
                t_cur++;
                q_cur += q_step;
            }
        } else if (op == 'D') {
            t_cur += L;
        } else if (op == 'I') {
            q_cur += L * q_step;
        }
    }
}

int build_paf_projection_fast(
    const char *paf_gz_path,
    int n_t, const char **t_names, const int64_t *t_offs, int64_t t_tot,
    int n_q, const char **q_names, const int64_t *q_offs,
    int64_t *out_proj
) {
    for (int64_t i = 0; i < t_tot; i++) out_proj[i] = -1;

    gzFile gz = gzopen(paf_gz_path, "rb");
    if (!gz) return -1;
    gzbuffer(gz, 1 << 20);

    ContigEnt *t_tab = (ContigEnt *)malloc((size_t)n_t * sizeof(ContigEnt));
    ContigEnt *q_tab = (ContigEnt *)malloc((size_t)n_q * sizeof(ContigEnt));
    for (int i = 0; i < n_t; i++) { t_tab[i].name = t_names[i]; t_tab[i].off = t_offs[i]; }
    for (int i = 0; i < n_q; i++) { q_tab[i].name = q_names[i]; q_tab[i].off = q_offs[i]; }
    qsort(t_tab, (size_t)n_t, sizeof(ContigEnt), cmp_contig_ent);
    qsort(q_tab, (size_t)n_q, sizeof(ContigEnt), cmp_contig_ent);

    size_t line_cap = 1 << 20;
    char *line = (char *)malloc(line_cap);
    size_t rec_cap = 65536, rec_len = 0;
    PafRec *recs = (PafRec *)malloc(rec_cap * sizeof(PafRec));
    size_t cg_cap = 1 << 26, cg_len = 0;
    char *cg_arena = (char *)malloc(cg_cap);

    while (1) {
        size_t pos = 0;
        line[0] = '\0';
        while (1) {
            if (!gzgets(gz, line + pos, (int)(line_cap - pos))) break;
            size_t got = strlen(line + pos);
            pos += got;
            if (pos > 0 && line[pos - 1] == '\n') break;
            if (pos + 2 >= line_cap) {
                line_cap <<= 1;
                line = (char *)realloc(line, line_cap);
            }
        }
        if (pos == 0) break;
        if (line[pos - 1] == '\n') line[--pos] = '\0';

        // Parse tab fields 0..12+ without copying
        const char *f_ptr[12];
        size_t f_len[12];
        int nf = 0;
        const char *cur = line;
        while (nf < 12) {
            const char *tb = strchr(cur, '\t');
            if (!tb) break;
            f_ptr[nf] = cur;
            f_len[nf] = (size_t)(tb - cur);
            nf++;
            cur = tb + 1;
        }
        if (nf < 12) continue;

        int64_t q_base = 0, t_base = 0;
        if (!find_contig_off(q_tab, n_q, f_ptr[0], f_len[0], &q_base)) continue;
        if (!find_contig_off(t_tab, n_t, f_ptr[5], f_len[5], &t_base)) continue;

        int64_t qs = strtoll(f_ptr[2], NULL, 10);
        int64_t qe = strtoll(f_ptr[3], NULL, 10);
        int32_t sb = (f_ptr[4][0] == '-') ? 1 : 0;
        int64_t ts = strtoll(f_ptr[7], NULL, 10);

        int64_t as_i = 0;
        const char *cg_s = NULL;
        size_t cg_l = 0;

        // Scan optional tags starting at `cur` (field 12+)
        const char *tk = cur;
        while (*tk) {
            const char *tb = strchr(tk, '\t');
            size_t tlen = tb ? (size_t)(tb - tk) : strlen(tk);
            if (tlen > 5 && memcmp(tk, "AS:i:", 5) == 0) {
                as_i = strtoll(tk + 5, NULL, 10);
            } else if (tlen > 5 && memcmp(tk, "cg:Z:", 5) == 0) {
                cg_s = tk + 5;
                cg_l = tlen - 5;
            }
            if (!tb) break;
            tk = tb + 1;
        }
        if (!cg_s) continue;

        if (rec_len == rec_cap) {
            rec_cap <<= 1;
            recs = (PafRec *)realloc(recs, rec_cap * sizeof(PafRec));
        }
        while (cg_len + cg_l + 1 > cg_cap) {
            cg_cap <<= 1;
            cg_arena = (char *)realloc(cg_arena, cg_cap);
        }
        memcpy(cg_arena + cg_len, cg_s, cg_l);
        cg_arena[cg_len + cg_l] = '\0';

        recs[rec_len].score  = as_i;
        recs[rec_len].tsg    = t_base + ts;
        recs[rec_len].qsg    = q_base + qs;
        recs[rec_len].qeg    = q_base + qe;
        recs[rec_len].sbit   = sb;
        recs[rec_len].cg_off = cg_len;
        rec_len++;
        cg_len += cg_l + 1;
    }
    gzclose(gz);

    if (rec_len > 1) {
        qsort(recs, rec_len, sizeof(PafRec), cmp_paf_rec_desc);
    }
    for (size_t i = 0; i < rec_len; i++) {
        project_cigar_one(out_proj, recs[i].tsg, recs[i].qsg, recs[i].qeg, recs[i].sbit, cg_arena + recs[i].cg_off);
    }

    free(cg_arena);
    free(recs);
    free(line);
    free(t_tab);
    free(q_tab);
    return 0;
}

static inline int64_t compose_step(int64_t v1, const int64_t *p2) {
    if (v1 < 0) return -1;
    int64_t v2 = p2[v1 >> 1];
    if (v2 < 0) return -1;
    return ((v2 >> 1) << 1) | ((v1 & 1) ^ (v2 & 1));
}

int64_t compose_and_vote_4path_omp(
    const int64_t *p_g_aqu,
    const int64_t *p_g_fal,
    const int64_t *p_aqu_m,
    const int64_t *p_aqu_g,
    const int64_t *p_fal_m,
    const int64_t *p_fal_g,
    const int64_t *p_m_tae,
    const int64_t *p_g_tae,
    int64_t N,
    int64_t *out_cons,
    int n_threads
) {
    int64_t n_cov = 0;
    #pragma omp parallel for schedule(static, 65536) num_threads(n_threads) reduction(+:n_cov)
    for (int64_t idx = 0; idx < N; idx++) {
        int64_t ga = p_g_aqu[idx];
        int64_t gf = p_g_fal[idx];
        int64_t v[4];
        v[0] = compose_step(compose_step(ga, p_aqu_m), p_m_tae);
        v[1] = compose_step(compose_step(ga, p_aqu_g), p_g_tae);
        v[2] = compose_step(compose_step(gf, p_fal_m), p_m_tae);
        v[3] = compose_step(compose_step(gf, p_fal_g), p_g_tae);

        int64_t chosen = -1;
        for (int i = 0; i < 4; i++) {
            if (v[i] < 0) continue;
            int64_t pi = v[i] >> 1;
            int64_t si = v[i] & 1;
            for (int j = 0; j < 4; j++) {
                if (i == j || v[j] < 0) continue;
                if ((v[j] & 1) == si) {
                    int64_t d = (v[j] >> 1) - pi;
                    if (d >= -4 && d <= 4) {
                        chosen = v[i];
                        break;
                    }
                }
            }
            if (chosen >= 0) break;
        }
        out_cons[idx] = chosen;
        if (chosen >= 0) n_cov++;
    }
    return n_cov;
}
"""


class TwiHspRecC(ctypes.Structure):
    _fields_ = [
        ("tb", ctypes.c_uint32),
        ("te", ctypes.c_uint32),
        ("qb", ctypes.c_uint32),
        ("qe", ctypes.c_uint32),
        ("score", ctypes.c_int32),
        ("is_main", ctypes.c_uint8),
        ("keep_eval", ctypes.c_uint8),
        ("pad", ctypes.c_uint16),
    ]


class GenomeIndex:
    def __init__(self, fa_gz_path: str, keep_seqs: set = None):
        self.names = []
        self.name_to_id = {}
        self.lens = []
        self.offs = []
        self.seqs = {}
        cur_nm = None
        chunks = []
        cur_len = 0
        off = 0
        proc = subprocess.Popen(["gzip", "-dc", fa_gz_path], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
        for line in proc.stdout:
            if line.startswith(">"):
                if cur_nm is not None:
                    cid = len(self.names)
                    self.name_to_id[cur_nm] = cid
                    self.names.append(cur_nm)
                    self.lens.append(cur_len)
                    self.offs.append(off)
                    off += cur_len
                    if keep_seqs is None or cur_nm in keep_seqs:
                        self.seqs[cur_nm] = "".join(chunks)
                cur_nm = line[1:].split()[0]
                chunks = []
                cur_len = 0
            else:
                st = line.strip()
                cur_len += len(st)
                if keep_seqs is None or cur_nm in keep_seqs:
                    chunks.append(st)
        proc.wait()
        if cur_nm is not None:
            cid = len(self.names)
            self.name_to_id[cur_nm] = cid
            self.names.append(cur_nm)
            self.lens.append(cur_len)
            self.offs.append(off)
            off += cur_len
            if keep_seqs is None or cur_nm in keep_seqs:
                self.seqs[cur_nm] = "".join(chunks)
        self.total_bp = off
        self.offs_np = np.array(self.offs, dtype=np.int64)
        self.lens_np = np.array(self.lens, dtype=np.int64)

    def global_to_contig(self, gpos: int):
        cid = int(np.searchsorted(self.offs_np, gpos, side="right") - 1)
        return cid, int(gpos - int(self.offs_np[cid]))


def compile_helpers(featurizer_c_path: str, out_dir: str):
    cigar_c = os.path.join(out_dir, "proj_cigar.c")
    cigar_so = os.path.join(out_dir, "libproj_cigar.so")
    with open(cigar_c, "w") as f:
        f.write(_CIGAR_C_SRC)
    subprocess.check_call(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cigar_c, "-lz", "-o", cigar_so])
    clib = ctypes.CDLL(cigar_so)
    clib.build_paf_projection_fast.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    clib.build_paf_projection_fast.restype = ctypes.c_int
    clib.compose_and_vote_4path_omp.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
    ]
    clib.compose_and_vote_4path_omp.restype = ctypes.c_int64

    feat_so = os.path.join(out_dir, "libtwi_feat.so")
    inc_dir = os.path.dirname(os.path.abspath(featurizer_c_path))
    subprocess.check_call(["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
                           "-shared", "-fPIC", f"-I{inc_dir}", featurizer_c_path, "-lm", "-o", feat_so])
    flib = ctypes.CDLL(feat_so)
    flib.twilight_extract_contig_pair.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.POINTER(TwiHspRecC), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    flib.twilight_extract_contig_pair.restype = ctypes.c_uint32
    return clib, flib


def build_paf_projection(paf_gz: str, tgt: GenomeIndex, qry: GenomeIndex, clib) -> np.ndarray:
    t_names_b = [nm.encode("ascii") for nm in tgt.names]
    q_names_b = [nm.encode("ascii") for nm in qry.names]
    t_arr = (ctypes.c_char_p * len(t_names_b))(*t_names_b)
    q_arr = (ctypes.c_char_p * len(q_names_b))(*q_names_b)
    proj = np.empty(tgt.total_bp, dtype=np.int64)
    rc = clib.build_paf_projection_fast(
        paf_gz.encode("ascii"),
        len(t_names_b), t_arr, tgt.offs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), tgt.total_bp,
        len(q_names_b), q_arr, qry.offs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        proj.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    assert rc == 0, f"Failed reading {paf_gz}"
    return proj


def build_4path_consensus_gal_to_tae(work_root: str, out_dir: str, gal: GenomeIndex, tae: GenomeIndex, clib) -> np.ndarray:
    cache_npy = os.path.join(out_dir, "cons_gal_to_tae.npy")
    if os.path.exists(cache_npy):
        print(f"=== Loading Cached 4-Path Consensus {cache_npy} ===", flush=True)
        cons = np.load(cache_npy)
        if len(cons) == gal.total_bp:
            return cons

    bdir = os.path.join(work_root, "birds10")
    pdir = os.path.join(work_root, "pafs")
    print("=== Building 4-Path Phylogenetic Stepping-Stone Consensus in Parallel C+OpenMP (galGal6 -> taeGut2) ===", flush=True)
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_aqu = ex.submit(GenomeIndex, f"{bdir}/aquChr2.fa.gz", set())
        f_fal = ex.submit(GenomeIndex, f"{bdir}/falPer1.fa.gz", set())
        f_mel = ex.submit(GenomeIndex, f"{bdir}/melUnd1.fa.gz", set())
        f_geo = ex.submit(GenomeIndex, f"{bdir}/geoFor1.fa.gz", set())
        aqu, fal, mel, geo = f_aqu.result(), f_fal.result(), f_mel.result(), f_geo.result()
    print(f"  Loaded 4 bridge genome indices in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    jobs = [
        ("g_aqu", f"{pdir}/galGal6__aquChr2.bridge.paf.gz", gal, aqu),
        ("g_fal", f"{pdir}/galGal6__falPer1.bridge.paf.gz", gal, fal),
        ("aqu_m", f"{pdir}/aquChr2__melUnd1.bridge.paf.gz", aqu, mel),
        ("aqu_g", f"{pdir}/aquChr2__geoFor1.bridge.paf.gz", aqu, geo),
        ("fal_m", f"{pdir}/falPer1__melUnd1.bridge.paf.gz", fal, mel),
        ("fal_g", f"{pdir}/falPer1__geoFor1.bridge.paf.gz", fal, geo),
        ("m_tae", f"{pdir}/melUnd1__taeGut2.bridge.paf.gz", mel, tae),
        ("g_tae", f"{pdir}/geoFor1__taeGut2.bridge.paf.gz", geo, tae),
    ]
    pmap = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(build_paf_projection, pth, tg, qr, clib): k for (k, pth, tg, qr) in jobs}
        for fut in concurrent.futures.as_completed(futs):
            pmap[futs[fut]] = fut.result()
    print(f"  Projected all 8 whole-genome PAFs in parallel C+zlib in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    N = gal.total_bp
    cons = np.empty(N, dtype=np.int64)
    p_ptr = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    n_cov = int(clib.compose_and_vote_4path_omp(
        p_ptr(pmap["g_aqu"]), p_ptr(pmap["g_fal"]),
        p_ptr(pmap["aqu_m"]), p_ptr(pmap["aqu_g"]),
        p_ptr(pmap["fal_m"]), p_ptr(pmap["fal_g"]),
        p_ptr(pmap["m_tae"]), p_ptr(pmap["g_tae"]),
        N, p_ptr(cons), 32
    ))
    pmap.clear()
    np.save(cache_npy, cons)
    print(f"  32-thread OpenMP 4-path consensus + cache save in {time.time()-t2:.1f}s "
          f"(total {time.time()-t0:.1f}s): {n_cov:,} / {N:,} bp ({100*n_cov/N:.2f}%)", flush=True)
    return cons


def run_ungapped_lastz(rlz_bin: str, t_seq: str, q_seq: str, tmp_dir: str, tag: str, threads: int = 8):
    tf = os.path.join(tmp_dir, f"{tag}_t.fa")
    qf = os.path.join(tmp_dir, f"{tag}_q.fa")
    with open(tf, "w") as f:
        f.write(f">T\n{t_seq}\n")
    with open(qf, "w") as f:
        f.write(f">Q\n{q_seq}\n")
    cmd = ["taskset", "-c", "0-31", rlz_bin, tf, qf,
           "--nogapped", "--hspthresh=1650", "--format=PAF:wfmash", "-t", str(threads)]
    out = subprocess.check_output(cmd, text=True)
    os.remove(tf)
    os.remove(qf)

    plus_hsps = []
    minus_hsps = []
    q_len = len(q_seq)
    for ln in out.splitlines():
        p = ln.split("\t")
        if len(p) < 13:
            continue
        qb, qe, st, tb, te = int(p[2]), int(p[3]), p[4], int(p[7]), int(p[8])
        sc = 0
        for tk in p[12:]:
            if tk.startswith("AS:i:"):
                sc = int(tk[5:])
                break
        if sc < 1650 or (te - tb) != (qe - qb):
            continue
        if st == "+":
            plus_hsps.append((tb, te, qb, qe, sc))
        else:
            # Convert PAF forward [qb, qe) to oriented reverse-complement coordinates [q_len-qe, q_len-qb)
            minus_hsps.append((tb, te, q_len - qe, q_len - qb, sc))
    return plus_hsps, minus_hsps


def extract_and_label_pair(
    flib, t_seq: str, q_seq: str, q_rc_seq: str,
    plus_hsps: list, minus_hsps: list,
    is_homologous_pair: bool,
    t_global_off: int, q_global_off: int, q_contig_len: int,
    cons_map: np.ndarray,
    gal_cds_cov: np.ndarray,
):
    """
    Extracts C-exact features for all [1650, 3000) twilight candidates on + and - strands,
    and labels them:
      label = 1: stepping-stone confirmed true ortholog (>=40% & >=12 bp matching within +-16 bp)
      label = 0, neg_type = 0: cross-chromosome false HSP (when is_homologous_pair == False)
      label = 0, neg_type = 1: same-chromosome wrong-diagonal ectopic false HSP
      label = -1: unbridged ambiguous on homologous pair -> skip during training!
    """
    t_bytes   = t_seq.encode("ascii")
    qp_bytes  = q_seq.encode("ascii")
    qm_bytes  = q_rc_seq.encode("ascii")
    t_len     = len(t_bytes)
    q_len     = len(qp_bytes)

    out_seqs, out_ctxs, out_labels, out_negtypes, out_meta = [], [], [], [], []

    for sbit, q_b, hlist in [(0, qp_bytes, plus_hsps), (1, qm_bytes, minus_hsps)]:
        n_h = len(hlist)
        if n_h == 0:
            continue
        arr = (TwiHspRecC * n_h)()
        n_twi_est = 0
        for i, (tb, te, qb, qe, sc) in enumerate(hlist):
            im = 1 if sc >= 3000 else 0
            arr[i].tb = tb
            arr[i].te = te
            arr[i].qb = qb
            arr[i].qe = qe
            arr[i].score = sc
            arr[i].is_main = im
            arr[i].keep_eval = 0
            arr[i].pad = 0
            if not im:
                n_twi_est += 1
        if n_twi_est == 0:
            continue

        seq_buf = np.zeros((n_twi_est, 192, 16), dtype=np.uint8)
        ctx_buf = np.zeros((n_twi_est, 16), dtype=np.uint8)
        idx_buf = np.zeros(n_twi_est, dtype=np.uint32)

        n_ext = flib.twilight_extract_contig_pair(
            t_bytes, t_len, q_b, q_len,
            arr, n_h,
            seq_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctx_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            idx_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        if n_ext == 0:
            continue

        for k in range(n_ext):
            orig = int(idx_buf[k])
            tb, te, qb_ori, qe_ori, sc = hlist[orig]
            L_h = te - tb
            is_cds = int(np.sum(gal_cds_cov[t_global_off + tb : t_global_off + te]) >= max(12, L_h // 2))
            gc_u8  = int(ctx_buf[k, 14])  #wait: ch14 in seq is local GC! Let's compute exact core GC%

            if not is_homologous_pair:
                lbl = 0
                ntype = 0  # cross-chromosome decoy
            else:
                # Compare against 4-path stepping-stone consensus at [t_global_off+tb .. t_global_off+te)
                c_slice = cons_map[t_global_off + tb : t_global_off + te]
                valid_m = c_slice >= 0
                n_val = int(np.sum(valid_m))
                if n_val >= max(12, int(0.40 * L_h)):
                    offs_local = np.nonzero(valid_m)[0]
                    c_vals = c_slice[valid_m]
                    c_qpos = c_vals >> 1
                    c_sbit = c_vals & 1
                    # Expected global query coordinate of this HSP at offset u:
                    if sbit == 0:
                        exp_qpos = q_global_off + qb_ori + offs_local
                    else:
                        # qb_ori = q_contig_len - qe_fwd -> q_fwd(u) = (q_contig_len - 1) - (qb_ori + u)
                        exp_qpos = q_global_off + (q_contig_len - 1) - (qb_ori + offs_local)
                    same_st = (c_sbit == sbit)
                    close_q = same_st & (np.abs(c_qpos - exp_qpos) <= 16)
                    n_match = int(np.sum(close_q))
                    if n_match >= max(12, int(0.40 * L_h)):
                        lbl = 1
                        ntype = -1
                    else:
                        # Far away (>50 Kbp or different chr or opposite strand) -> proven wrong-diagonal ectopic decoy!
                        far_q = (~same_st) | (np.abs(c_qpos - exp_qpos) > 50000)
                        if int(np.sum(far_q)) >= max(12, int(0.40 * L_h)):
                            lbl = 0
                            ntype = 1  # ectopic same-chr hard negative!
                        else:
                            lbl = -1
                            ntype = -1
                else:
                    # Check +-40 Kbp neighborhood on Target to see if this HSP is >2 Mbp off the local syntenic diagonal
                    nb_lo = max(t_global_off, t_global_off + tb - 40000)
                    nb_hi = min(len(cons_map), t_global_off + te + 40000)
                    nb_c  = cons_map[nb_lo:nb_hi]
                    nb_v  = nb_c[nb_c >= 0]
                    if len(nb_v) >= 200:
                        med_qg = int(np.median(nb_v >> 1))
                        hsp_qg = q_global_off + (qb_ori if sbit == 0 else (q_contig_len - qe_ori))
                        if abs(hsp_qg - med_qg) > 2000000:
                            lbl = 0
                            ntype = 1
                        else:
                            lbl = -1
                            ntype = -1
                    else:
                        lbl = -1
                        ntype = -1

            if lbl >= 0:
                gc_pct = int(round(100.0 * np.mean(seq_buf[k, :, 14]) / 120.0))
                out_seqs.append(seq_buf[k].copy())
                out_ctxs.append(ctx_buf[k].copy())
                out_labels.append(lbl)
                out_negtypes.append(ntype)
                out_meta.append((sc, L_h, is_cds, gc_pct))

    if not out_labels:
        return None
    return (
        np.stack(out_seqs, axis=0),
        np.stack(out_ctxs, axis=0),
        np.array(out_labels, dtype=np.int8),
        np.array(out_negtypes, dtype=np.int8),
        np.array(out_meta, dtype=np.int32),
    )


def build_gal_cds_mask(refseq_gz: str, gal: GenomeIndex) -> np.ndarray:
    mask = np.zeros(gal.total_bp, dtype=np.uint8)
    with gzip.open(refseq_gz, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            chrom = p[2]
            if chrom not in gal.name_to_id:
                continue
            coff = gal.offs[gal.name_to_id[chrom]]
            cs, ce = int(p[6]), int(p[7])
            if cs >= ce:
                continue
            starts = [int(x) for x in p[9].rstrip(",").split(",") if x]
            ends   = [int(x) for x in p[10].rstrip(",").split(",") if x]
            for s, e in zip(starts, ends):
                a, b = max(s, cs), min(e, ce)
                if b > a:
                    mask[coff + a : coff + b] = 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default="/home/user_home/yzk/neural_rescue_work")
    ap.add_argument("--featurizer-c", required=True)
    ap.add_argument("--rlz-bin", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    want_gal = set(HOLDOUT_CHRS + VAL_CHRS + TRAIN_CHRS + ["chr1"])
    want_tae = set(HOLDOUT_CHRS + VAL_CHRS + TRAIN_CHRS + ["chr1", "chr1A", "chr4A"])

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="yzk_mine_twi_") as shm:
        clib, flib = compile_helpers(args.featurizer_c, shm)

        print("=== Loading galGal6 & taeGut2 Genomes ===", flush=True)
        gal = GenomeIndex(f"{args.work_root}/birds10/galGal6.fa.gz", keep_seqs=want_gal)
        tae = GenomeIndex(f"{args.work_root}/birds10/taeGut2.fa.gz", keep_seqs=want_tae)
        tae_rc = {c: s.translate(COMP_TABLE)[::-1] for c, s in tae.seqs.items()}

        cons_map = build_4path_consensus_gal_to_tae(args.work_root, args.out_dir, gal, tae, clib)
        cds_mask = build_gal_cds_mask(f"{args.work_root}/annotations/galGal6.ncbiRefSeq.txt.gz", gal)

        splits = {
            "HOLDOUT": {
                "hom": [(c, c) for c in HOLDOUT_CHRS if c in gal.seqs and c in tae.seqs],
                "dec": [(HOLDOUT_CHRS[i], HOLDOUT_CHRS[(i + 1) % len(HOLDOUT_CHRS)]) for i in range(len(HOLDOUT_CHRS))],
            },
            "VAL": {
                "hom": [(c, c) for c in VAL_CHRS if c in gal.seqs and c in tae.seqs],
                "dec": [(VAL_CHRS[i], VAL_CHRS[(i + 1) % len(VAL_CHRS)]) for i in range(len(VAL_CHRS))]
                     + [(VAL_CHRS[i], VAL_CHRS[(i + 2) % len(VAL_CHRS)]) for i in range(len(VAL_CHRS))],
            },
            "TRAIN": {
                "hom": [(c, c) for c in TRAIN_CHRS if c in gal.seqs and c in tae.seqs] + TRAIN_EXTRA_HOM_PAIRS,
                "dec": [(TRAIN_CHRS[i], TRAIN_CHRS[(i + 1) % len(TRAIN_CHRS)]) for i in range(len(TRAIN_CHRS))]
                     + [(TRAIN_CHRS[i], TRAIN_CHRS[(i + 3) % len(TRAIN_CHRS)]) for i in range(0, len(TRAIN_CHRS), 2)],
            },
        }

        rng = np.random.default_rng(20261223)
        summary = {}
        split_arrays = {}

        for sname, cfg in splits.items():
            t_s0 = time.time()
            print(f"\n=== Mining Split [{sname}] ({len(cfg['hom'])} hom pairs, {len(cfg['dec'])} cross-chr pairs) ===", flush=True)
            s_seqs, s_ctxs, s_lbls, s_ntypes, s_metas = [], [], [], [], []

            # 1. Homologous whole-chromosome pairs (yields Positives + Same-Chr Wrong-Diagonal Negatives!)
            for tc, qc in cfg["hom"]:
                t_seq = gal.seqs[tc]
                q_seq = tae.seqs[qc]
                q_rc  = tae_rc[qc]
                # Cap huge macrochromosomes (chr1/chr2/chr3 > 90 Mbp) into 25 Mbp windows so --nogapped stays fast
                step_w = 25000000
                if len(t_seq) <= 35000000 and len(q_seq) <= 35000000:
                    ph, mh = run_ungapped_lastz(args.rlz_bin, t_seq, q_seq, shm, f"{sname}_{tc}_{qc}", threads=32)
                    res = extract_and_label_pair(
                        flib, t_seq, q_seq, q_rc, ph, mh, True,
                        gal.offs[gal.name_to_id[tc]], tae.offs[tae.name_to_id[qc]], len(q_seq),
                        cons_map, cds_mask
                    )
                    if res is not None:
                        s_seqs.append(res[0]); s_ctxs.append(res[1]); s_lbls.append(res[2])
                        s_ntypes.append(res[3]); s_metas.append(res[4])
                else:
                    # Also mine matched 2 Mbp Cactus-style syntenic chunk pairs via cons_map projection!
                    t_goff = gal.offs[gal.name_to_id[tc]]
                    q_goff = tae.offs[tae.name_to_id[qc]]
                    q_cid  = tae.name_to_id[qc]
                    chunk_sz = 2000000 if sname == "TRAIN" else len(t_seq)
                    for tb_w in range(0, len(t_seq), chunk_sz):
                        te_w = min(len(t_seq), tb_w + chunk_sz)
                        if te_w - tb_w < 200000:
                            continue
                        c_sl = cons_map[t_goff + tb_w : t_goff + te_w]
                        v_sl = c_sl[c_sl >= 0] >> 1
                        in_q = v_sl[(v_sl >= q_goff) & (v_sl < q_goff + len(q_seq))] - q_goff
                        if len(in_q) < 500:
                            continue
                        q_med = int(np.median(in_q))
                        qb_w = max(0, q_med - chunk_sz // 2)
                        qe_w = min(len(q_seq), qb_w + chunk_sz)
                        ts_sub = t_seq[tb_w:te_w]
                        qs_sub = q_seq[qb_w:qe_w]
                        qrc_sub = qs_sub.translate(COMP_TABLE)[::-1]
                        ph, mh = run_ungapped_lastz(args.rlz_bin, ts_sub, qs_sub, shm, f"{sname}_{tc}_{tb_w}", threads=32)
                        res = extract_and_label_pair(
                            flib, ts_sub, qs_sub, qrc_sub, ph, mh, True,
                            t_goff + tb_w, q_goff + qb_w, len(qs_sub),
                            cons_map, cds_mask
                        )
                        if res is not None:
                            s_seqs.append(res[0]); s_ctxs.append(res[1]); s_lbls.append(res[2])
                            s_ntypes.append(res[3]); s_metas.append(res[4])

            # 2. Cross-chromosome non-homologous pairs strictly within this split (scale-matched to hom!)
            for tc, qc in cfg["dec"]:
                t_full = gal.seqs[tc]
                q_full = tae.seqs[qc]
                if len(t_full) <= 35000000 and len(q_full) <= 35000000:
                    t_seq, q_seq = t_full, q_full
                    q_rc = tae_rc[qc]
                    ph, mh = run_ungapped_lastz(args.rlz_bin, t_seq, q_seq, shm, f"dec_{sname}_{tc}_{qc}", threads=32)
                    res = extract_and_label_pair(
                        flib, t_seq, q_seq, q_rc, ph, mh, False,
                        gal.offs[gal.name_to_id[tc]], tae.offs[tae.name_to_id[qc]], len(q_seq),
                        cons_map, cds_mask
                    )
                    if res is not None:
                        s_seqs.append(res[0]); s_ctxs.append(res[1]); s_lbls.append(res[2])
                        s_ntypes.append(res[3]); s_metas.append(res[4])
                else:
                    # Matched 2 Mbp x 2 Mbp cross-chromosome chunks so search-space feature ctx[15] has zero scale bias!
                    chunk_sz = 2000000
                    lim = min(len(t_full), len(q_full), 30000000)
                    for off_w in range(0, lim, chunk_sz):
                        ts_sub = t_full[off_w : off_w + chunk_sz]
                        qs_sub = q_full[off_w : off_w + chunk_sz]
                        if len(ts_sub) < 500000 or len(qs_sub) < 500000:
                            continue
                        qrc_sub = qs_sub.translate(COMP_TABLE)[::-1]
                        ph, mh = run_ungapped_lastz(args.rlz_bin, ts_sub, qs_sub, shm, f"dec2m_{sname}_{tc}_{qc}_{off_w}", threads=32)
                        res = extract_and_label_pair(
                            flib, ts_sub, qs_sub, qrc_sub, ph, mh, False,
                            gal.offs[gal.name_to_id[tc]] + off_w, tae.offs[tae.name_to_id[qc]] + off_w, len(qs_sub),
                            cons_map, cds_mask
                        )
                        if res is not None:
                            s_seqs.append(res[0]); s_ctxs.append(res[1]); s_lbls.append(res[2])
                            s_ntypes.append(res[3]); s_metas.append(res[4])

            X_seq = np.concatenate(s_seqs, axis=0)
            X_ctx = np.concatenate(s_ctxs, axis=0)
            Y_lbl = np.concatenate(s_lbls, axis=0)
            Y_ntp = np.concatenate(s_ntypes, axis=0)
            M_inf = np.concatenate(s_metas, axis=0)

            pos_idx   = np.nonzero(Y_lbl == 1)[0]
            neg0_idx  = np.nonzero((Y_lbl == 0) & (Y_ntp == 0))[0]
            neg1_idx  = np.nonzero((Y_lbl == 0) & (Y_ntp == 1))[0]

            # Subsample excessive cross-chr decoys in TRAIN to keep ~1 : 5 Pos:Neg (preserving ALL same-chr ectopic hard negs!)
            if sname == "TRAIN" and len(neg0_idx) > 4 * len(pos_idx):
                keep_n0 = rng.choice(neg0_idx, size=4 * len(pos_idx), replace=False)
                sel = np.sort(np.concatenate([pos_idx, neg1_idx, keep_n0]))
                X_seq, X_ctx, Y_lbl, Y_ntp, M_inf = X_seq[sel], X_ctx[sel], Y_lbl[sel], Y_ntp[sel], M_inf[sel]

            n_pos  = int(np.sum(Y_lbl == 1))
            n_neg0 = int(np.sum((Y_lbl == 0) & (Y_ntp == 0)))
            n_neg1 = int(np.sum((Y_lbl == 0) & (Y_ntp == 1)))
            n_cds  = int(np.sum((Y_lbl == 1) & (M_inf[:, 2] == 1)))
            n_hgc  = int(np.sum((Y_lbl == 1) & (M_inf[:, 3] >= 70)))

            summary[sname] = {
                "n_total": int(len(Y_lbl)),
                "n_pos": n_pos,
                "n_neg_cross_chr": n_neg0,
                "n_neg_same_chr_ectopic": n_neg1,
                "n_pos_cds": n_cds,
                "n_pos_high_gc70": n_hgc,
                "wall_s": round(time.time() - t_s0, 2),
            }
            print(f"  [{sname}] Done in {summary[sname]['wall_s']}s: pos={n_pos:,} (CDS={n_cds:,}, HighGC={n_hgc:,}), "
                  f"neg_cross={n_neg0:,}, neg_same_chr_ectopic={n_neg1:,}", flush=True)
            split_arrays[sname] = (X_seq, X_ctx, Y_lbl, Y_ntp, M_inf)

        # Save TRAIN + VAL package (for a6000 training) and frozen HOLDOUT package (stays on p2!)
        tv_path = os.path.join(args.out_dir, "twilight_train_val_v1.npz")
        ho_path = os.path.join(args.out_dir, "twilight_blind_holdout_v1.npz")
        np.savez_compressed(
            tv_path,
            tr_seq=split_arrays["TRAIN"][0], tr_ctx=split_arrays["TRAIN"][1],
            tr_lbl=split_arrays["TRAIN"][2], tr_ntp=split_arrays["TRAIN"][3], tr_meta=split_arrays["TRAIN"][4],
            va_seq=split_arrays["VAL"][0],   va_ctx=split_arrays["VAL"][1],
            va_lbl=split_arrays["VAL"][2],   va_ntp=split_arrays["VAL"][3],   va_meta=split_arrays["VAL"][4],
        )
        np.savez_compressed(
            ho_path,
            ho_seq=split_arrays["HOLDOUT"][0], ho_ctx=split_arrays["HOLDOUT"][1],
            ho_lbl=split_arrays["HOLDOUT"][2], ho_ntp=split_arrays["HOLDOUT"][3], ho_meta=split_arrays["HOLDOUT"][4],
        )
        rep_path = os.path.join(args.out_dir, "twilight_dataset_report.json")
        with open(rep_path, "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== Saved Step-1 Twilight-HSP Dataset ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
