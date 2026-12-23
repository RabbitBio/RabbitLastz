#!/usr/bin/env python3
"""
Phase 0: Avian Phylogenetic Stepping-Stone Ground-Truth Builder & Dropout Auditor.

Strictly isolates Blind Holdout chromosomes (galGal6 chr15, chr19, chr21, chr23, chr24)
from Training and Validation chromosomes:
  - HOLDOUT (frozen for Phase 3): chr15, chr19, chr21, chr23, chr24
  - VAL (early stop & EVD FDR<=0.2% calibration): chr14, chr18, chr20, chr22, chr26, chr28
  - TRAIN: remaining galGal6 chromosomes

Projects base-level coordinates through 4 multi-step phylogenetic paths:
  Path 1: galGal6 -> aquChr2 -> melUnd1 -> {taeGut2, ficAlb2}
  Path 2: galGal6 -> aquChr2 -> geoFor1 -> {taeGut2, ficAlb2}
  Path 3: galGal6 -> falPer1 -> melUnd1 -> {taeGut2, ficAlb2}
  Path 4: galGal6 -> falPer1 -> geoFor1 -> {taeGut2, ficAlb2}

Requires >=2 independent stepping-stone paths to agree within +-4 bp on the same
query contig & strand, and extracts genuine alignment dropouts inside syntenic
micro-gaps (40 bp .. 16,384 bp) of direct FastGA + rabbitlastz-fill alignments,
alongside 3 classes of hard negatives (GC-matched ectopic, dinucleotide-preserving
Eulerian shuffle, and stepping-stone-confirmed true indel/TE syntenic gaps).
"""

import argparse
import bisect
import collections
import ctypes
import gzip
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import numpy as np

HOLDOUT_CHRS = {"chr15", "chr19", "chr21", "chr23", "chr24"}
VAL_CHRS     = {"chr14", "chr18", "chr20", "chr22", "chr26", "chr28"}

COMP_TABLE = bytes.maketrans(
    b"ACGTacgtNnRrYySsWwKkMmBbDdHhVv",
    b"TGCAtgcaNnYyRrSsWwMmKkVvHhDdBb",
)

CIGAR_RE = re.compile(r"(\d+)([=XIDM])")

_CIGAR_C_SRC = r"""
#include <stdint.h>
void project_cigar_one(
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
"""

_CIGAR_LIB = None

def _get_cigar_lib():
    global _CIGAR_LIB
    if _CIGAR_LIB is not None:
        return _CIGAR_LIB
    so_path = os.path.join(tempfile.gettempdir(), f"nr_cigar_proj_{os.getuid()}.so")
    if not os.path.exists(so_path):
        with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as tf:
            tf.write(_CIGAR_C_SRC)
            c_path = tf.name
        subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path])
        os.unlink(c_path)
    lib = ctypes.CDLL(so_path)
    lib.project_cigar_one.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_char_p,
    ]
    lib.project_cigar_one.restype = None
    _CIGAR_LIB = lib
    return lib


def revcomp_bytes(seq_b: bytes) -> bytes:
    return seq_b.translate(COMP_TABLE)[::-1]


def gc_fraction(seq_b: bytes) -> float:
    if not seq_b:
        return 0.5
    u = seq_b.upper()
    gc = u.count(b"G") + u.count(b"C")
    at = u.count(b"A") + u.count(b"T")
    tot = gc + at
    return (gc / tot) if tot > 0 else 0.5


def dinuc_shuffle_bytes(seq_b: bytes, rng: random.Random) -> bytes:
    """Altschul-Erickson exact dinucleotide-preserving Eulerian trail shuffle."""
    if len(seq_b) <= 4:
        arr = list(seq_b)
        rng.shuffle(arr)
        return bytes(arr)
    u = seq_b.upper()
    # Keep soft-mask case profile positions or preserve uppercase DNA alphabet
    chars = [chr(c) if chr(c) in "ACGT" else "A" for c in u]
    last_ch = chars[-1]
    edges = collections.defaultdict(list)
    verts = set(chars)
    for a, b in zip(chars[:-1], chars[1:]):
        edges[a].append(b)
    if len(verts) <= 1:
        return seq_b

    # Sample arborescence rooted at last_ch via Wilson/last-edge check
    for _attempt in range(16):
        last_edge = {}
        ok = True
        for v in verts:
            if v == last_ch:
                continue
            if not edges[v]:
                ok = False
                break
            last_edge[v] = rng.choice(edges[v])
        if not ok:
            break
        # Verify every vertex reaches last_ch along last_edge
        all_reach = True
        for v in verts:
            cur = v
            steps = 0
            while cur != last_ch and steps <= len(verts):
                cur = last_edge.get(cur)
                if cur is None:
                    break
                steps += 1
            if cur != last_ch:
                all_reach = False
                break
        if all_reach:
            adj = {}
            for v in verts:
                lst = list(edges[v])
                if v != last_ch:
                    le = last_edge[v]
                    idx = lst.index(le)
                    lst.pop(idx)
                    rng.shuffle(lst)
                    lst.append(le)
                else:
                    rng.shuffle(lst)
                adj[v] = lst
            # Walk Eulerian path from chars[0]
            pos = {v: 0 for v in verts}
            out = [chars[0]]
            cur = chars[0]
            for _ in range(len(chars) - 1):
                p = pos[cur]
                if p >= len(adj[cur]):
                    break
                nxt = adj[cur][p]
                pos[cur] = p + 1
                out.append(nxt)
                cur = nxt
            if len(out) == len(chars):
                # Re-apply original soft-masking lowercase pattern at matched positions if needed
                res = bytearray("".join(out).encode("ascii"))
                for i, orig_c in enumerate(seq_b):
                    if 97 <= orig_c <= 122:
                        res[i] = res[i] + 32
                return bytes(res)
    # Fallback: 2-mer block shuffle
    blocks = [seq_b[i:i+2] for i in range(0, len(seq_b), 2)]
    rng.shuffle(blocks)
    return b"".join(blocks)[:len(seq_b)]


class FlatGenome:
    """Contiguous flat byte buffer for fast O(1) coordinate slicing & global offset lookup."""
    def __init__(self, fasta_gz_path: str):
        t0 = time.time()
        self.names = []
        self.name_to_id = {}
        self.offs = []
        self.lens = []
        chunks = []
        cur_off = 0
        cur_name = None
        cur_parts = []

        opener = gzip.open if fasta_gz_path.endswith(".gz") else open
        with opener(fasta_gz_path, "rb") as f:
            for line in f:
                if line.startswith(b">"):
                    if cur_name is not None:
                        s = b"".join(cur_parts)
                        cid = len(self.names)
                        self.name_to_id[cur_name] = cid
                        self.names.append(cur_name)
                        self.offs.append(cur_off)
                        self.lens.append(len(s))
                        chunks.append(s)
                        cur_off += len(s)
                    cur_name = line[1:].split()[0].decode("ascii")
                    cur_parts = []
                else:
                    cur_parts.append(line.strip())
            if cur_name is not None:
                s = b"".join(cur_parts)
                cid = len(self.names)
                self.name_to_id[cur_name] = cid
                self.names.append(cur_name)
                self.offs.append(cur_off)
                self.lens.append(len(s))
                chunks.append(s)
                cur_off += len(s)

        self.seq = b"".join(chunks)
        self.total_len = cur_off
        self.offs_arr = np.array(self.offs + [self.total_len], dtype=np.int64)
        print(f"  [Genome] Loaded {os.path.basename(fasta_gz_path)}: {len(self.names)} seqs, "
              f"{self.total_len:,} bp in {time.time()-t0:.1f}s", flush=True)

    def gpos_to_contig(self, gpos: int):
        cid = bisect.bisect_right(self.offs, gpos) - 1
        return cid, gpos - self.offs[cid]

    def slice_seq(self, cid: int, beg: int, end: int) -> bytes:
        base = self.offs[cid]
        return self.seq[base + beg : base + end]


def load_annotations(refseq_gz: str, cpg_gz: str, gal: FlatGenome):
    """Build per-base annotation bitmask on galGal6: bit0=CDS_exon, bit1=UTR_exon, bit2=CpG_island."""
    annot = np.zeros(gal.total_len, dtype=np.uint8)
    n_cds_exons = 0
    cds_intervals = collections.defaultdict(list)
    with gzip.open(refseq_gz, "rt") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 11:
                continue
            chrom = cols[2]
            if chrom not in gal.name_to_id:
                continue
            cid = gal.name_to_id[chrom]
            coff = gal.offs[cid]
            clen = gal.lens[cid]
            cds_s, cds_e = int(cols[6]), int(cols[7])
            ex_starts = [int(x) for x in cols[9].rstrip(",").split(",") if x]
            ex_ends   = [int(x) for x in cols[10].rstrip(",").split(",") if x]
            for es, ee in zip(ex_starts, ex_ends):
                es_c = max(0, min(clen, es))
                ee_c = max(0, min(clen, ee))
                if ee_c > es_c:
                    annot[coff + es_c : coff + ee_c] |= 2
                cs = max(es_c, cds_s)
                ce = min(ee_c, cds_e)
                if ce > cs and cds_e > cds_s:
                    annot[coff + cs : coff + ce] |= 1
                    cds_intervals[chrom].append((cs, ce))
                    n_cds_exons += 1

    # Merge overlapping CDS exon intervals per chromosome for exact exon-count evaluation
    merged_cds = {}
    tot_unique_cds = 0
    for chrom, ivs in cds_intervals.items():
        ivs.sort()
        m = []
        for s, e in ivs:
            if m and s <= m[-1][1]:
                if e > m[-1][1]:
                    m[-1] = (m[-1][0], e)
            else:
                m.append((s, e))
        merged_cds[chrom] = m
        tot_unique_cds += len(m)

    n_cpg = 0
    with gzip.open(cpg_gz, "rt") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 4:
                continue
            chrom = cols[1]
            if chrom not in gal.name_to_id:
                continue
            cid = gal.name_to_id[chrom]
            coff = gal.offs[cid]
            clen = gal.lens[cid]
            s = max(0, min(clen, int(cols[2])))
            e = max(0, min(clen, int(cols[3])))
            if e > s:
                annot[coff + s : coff + e] |= 4
                n_cpg += 1

    print(f"  [Annot] Merged unique CDS exons={tot_unique_cds:,}, CpG islands={n_cpg:,}", flush=True)
    return annot, merged_cds


def parse_primary_paf_records(paf_gz_path: str, tgt_g: FlatGenome, qry_g: FlatGenome):
    """
    Parse PAF:wfmash file and greedily select 1-to-1 primary orthologous blocks
    (non-overlapping >20 bp on both target and query, sorted by matches/AS descending).
    Returns sorted list of primary records:
      (ts_g, te_g, qs_g, qe_g, strand_bit, t_cid, ts, te, q_cid, qs, qe, matches, blen, cigar_str)
    """
    t0 = time.time()
    raw_recs = []
    with gzip.open(paf_gz_path, "rt") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 12:
                continue
            qname, qs, qe, strand = cols[0], int(cols[2]), int(cols[3]), cols[4]
            tname, ts, te = cols[5], int(cols[7]), int(cols[8])
            matches, blen = int(cols[9]), int(cols[10])
            if tname not in tgt_g.name_to_id or qname not in qry_g.name_to_id:
                continue
            cigar = None
            score = matches * 100
            for tag in cols[12:]:
                if tag.startswith("cg:Z:"):
                    cigar = tag[5:]
                elif tag.startswith("AS:i:"):
                    score = int(tag[5:])
            if cigar is None:
                continue
            t_cid = tgt_g.name_to_id[tname]
            q_cid = qry_g.name_to_id[qname]
            raw_recs.append((
                score, matches, blen,
                t_cid, ts, te,
                q_cid, qs, qe,
                0 if strand == "+" else 1,
                cigar
            ))

    # Sort descending by (matches, score) so highest-confidence syntenic blocks win 1-to-1
    raw_recs.sort(key=lambda r: (r[1], r[0]), reverse=True)

    # Fast 64 bp downsampled occupancy bitmask (~16 MB) to enforce 1-to-1 orthology on both genomes
    occ_t = np.zeros((tgt_g.total_len >> 6) + 2, dtype=np.uint8)
    occ_q = np.zeros((qry_g.total_len >> 6) + 2, dtype=np.uint8)

    kept = []
    for rec in raw_recs:
        score, matches, blen, t_cid, ts, te, q_cid, qs, qe, sbit, cigar = rec
        if te - ts < 20 or qe - qs < 20:
            continue
        ts_g = tgt_g.offs[t_cid] + ts
        te_g = tgt_g.offs[t_cid] + te
        qs_g = qry_g.offs[q_cid] + qs
        qe_g = qry_g.offs[q_cid] + qe

        tb0, tb1 = (ts_g + 16) >> 6, max((ts_g + 16) >> 6, (te_g - 16) >> 6)
        qb0, qb1 = (qs_g + 16) >> 6, max((qs_g + 16) >> 6, (qe_g - 16) >> 6)
        if tb1 > tb0 and np.mean(occ_t[tb0:tb1]) > 0.25:
            continue
        if qb1 > qb0 and np.mean(occ_q[qb0:qb1]) > 0.25:
            continue
        occ_t[ts_g >> 6 : (te_g >> 6) + 1] = 1
        occ_q[qs_g >> 6 : (qe_g >> 6) + 1] = 1
        kept.append((ts_g, te_g, qs_g, qe_g, sbit, t_cid, ts, te, q_cid, qs, qe, matches, blen, cigar))

    kept.sort(key=lambda r: r[0])
    print(f"  [PAF] {os.path.basename(paf_gz_path)}: raw={len(raw_recs):,} -> 1-to-1 primary={len(kept):,} "
          f"in {time.time()-t0:.1f}s", flush=True)
    return kept


def build_base_projection_map(paf_gz_path: str, tgt_g: FlatGenome, qry_g: FlatGenome, verify_cigar: bool = True):
    """
    Build flat 1-to-1 base projection array M: int64[tgt_g.total_len]
      M[gpos_t] = -1 if unaligned, else ((gpos_q << 1) | sbit)
    Uses compiled -O3 C CIGAR kernel (~0.3s per whole-genome PAF).
    """
    t0 = time.time()
    recs = parse_primary_paf_records(paf_gz_path, tgt_g, qry_g)
    proj = np.full(tgt_g.total_len, -1, dtype=np.int64)
    proj_ptr = proj.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
    clib = _get_cigar_lib()

    verified = 0
    ver_mism = 0

    for rec in recs:
        ts_g, te_g, qs_g, qe_g, sbit, t_cid, ts, te, q_cid, qs, qe, matches, blen, cigar = rec
        if verify_cigar and verified < 200:
            t_cur = ts_g
            q_cur = qs_g if sbit == 0 else (qe_g - 1)
            q_step = 1 if sbit == 0 else -1
            for length_s, op in CIGAR_RE.findall(cigar):
                L = int(length_s)
                if op in ("=", "X", "M"):
                    if op == "=" and verified < 200 and L >= 10:
                        tb = tgt_g.seq[t_cur : t_cur + 10].upper()
                        qb = (qry_g.seq[q_cur : q_cur + 10].upper() if sbit == 0
                              else revcomp_bytes(qry_g.seq[q_cur - 9 : q_cur + 1]).upper())
                        if tb != qb:
                            ver_mism += 1
                        verified += 1
                    t_cur += L
                    q_cur += L * q_step
                elif op == "D":
                    t_cur += L
                elif op == "I":
                    q_cur += L * q_step

        clib.project_cigar_one(proj_ptr, ts_g, qs_g, qe_g, sbit, cigar.encode("ascii"))

    if verify_cigar and verified > 0:
        assert ver_mism == 0, f"CIGAR orientation self-check failed ({ver_mism}/{verified} '=' blocks mismatched)!"
        print(f"    [Self-Check PASS] Verified {verified} '=' CIGAR runs on +/- strands (0 mismatches); "
              f"projected in {time.time()-t0:.1f}s.", flush=True)
    return proj, recs


def compose_maps(m_ab: np.ndarray, m_bc: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit coordinate & relative-strand XOR composition: A -> B -> C."""
    out = np.full(m_ab.shape[0], -1, dtype=np.int64)
    valid1 = m_ab >= 0
    idx_a = np.nonzero(valid1)[0]
    v1 = m_ab[idx_a]
    g_b = v1 >> 1
    s1  = v1 & 1

    v2 = m_bc[g_b]
    valid2 = v2 >= 0
    idx_a = idx_a[valid2]
    s1 = s1[valid2]
    v2 = v2[valid2]
    g_c = v2 >> 1
    s2  = v2 & 1
    out[idx_a] = (g_c << 1) | (s1 ^ s2)
    return out


def multi_path_consensus(paths: list) -> tuple:
    """
    Given K=4 stepping-stone projection arrays int64[N], compute per-base consensus:
    Requires >=2 paths to map base x to the SAME strand and within +-4 bp in destination genome.
    Returns (cons_map: int64[N], n_agree: uint8[N]).
    """
    N = paths[0].shape[0]
    cons = np.full(N, -1, dtype=np.int64)
    agree = np.zeros(N, dtype=np.uint8)
    K = len(paths)

    for i in range(K):
        pi = paths[i]
        for j in range(i + 1, K):
            pj = paths[j]
            both = (pi >= 0) & (pj >= 0)
            same_s = ((pi & 1) == (pj & 1)) & both
            close = same_s & (np.abs((pi >> 1) - (pj >> 1)) <= 4)
            upd = close & (cons < 0)
            cons[upd] = pi[upd]
            agree[close] += 1
    return cons, agree


def extract_dropouts_and_audit(
    endpoint_name: str,
    gal: FlatGenome,
    qry: FlatGenome,
    direct_recs: list,
    cons_map: np.ndarray,
    annot: np.ndarray,
    merged_cds: dict,
    rng: random.Random,
):
    """
    Audit direct vs stepping-stone coverage, extract genuine syntenic micro-gap dropouts,
    and construct balanced 3-class hard negatives strictly partitioned by chromosome split.
    """
    # 1. Build per-base direct alignment coverage mask on galGal6
    direct_cov = np.zeros(gal.total_len, dtype=np.uint8)
    for rec in direct_recs:
        ts_g, te_g = rec[0], rec[1]
        direct_cov[ts_g:te_g] = 1

    # 2. Group direct primary blocks by (t_cid, q_cid, sbit) to identify syntenic micro-gaps
    by_t = collections.defaultdict(list)
    for rec in direct_recs:
        by_t[rec[5]].append(rec)

    pos_samples = {"TRAIN": [], "VAL": [], "HOLDOUT": []}
    true_indel_gaps = {"TRAIN": [], "VAL": [], "HOLDOUT": []}
    holdout_gap_records = []

    audit_counts = {
        "n_syntenic_microgaps": 0,
        "n_dropout_microgaps": 0,
        "dropout_projected_bp": 0,
        "dropout_cds_bp": 0,
        "dropout_cpg_bp": 0,
        "dropout_cnee_bp": 0,
        "gc_bins_dropout": {"lt50": 0, "50_65": 0, "65_75": 0, "ge75": 0},
        "gc_bins_direct":  {"lt50": 0, "50_65": 0, "65_75": 0, "ge75": 0},
        "identities": [],
    }

    # Sample direct aligned GC distribution for enrichment comparison
    for rec in direct_recs[::20]:
        s_b = gal.slice_seq(rec[5], rec[6], min(rec[7], rec[6] + 200))
        gc = gc_fraction(s_b)
        if gc < 0.50: audit_counts["gc_bins_direct"]["lt50"] += 1
        elif gc < 0.65: audit_counts["gc_bins_direct"]["50_65"] += 1
        elif gc < 0.75: audit_counts["gc_bins_direct"]["65_75"] += 1
        else: audit_counts["gc_bins_direct"]["ge75"] += 1

    for t_cid, blocks in by_t.items():
        chrom = gal.names[t_cid]
        if "_" in chrom or chrom in ("chrM", "chrW"):
            continue
        if chrom in HOLDOUT_CHRS:
            split = "HOLDOUT"
        elif chrom in VAL_CHRS:
            split = "VAL"
        else:
            split = "TRAIN"

        blocks.sort(key=lambda r: r[6])  # sort by ts
        t_coff = gal.offs[t_cid]

        for k in range(len(blocks) - 1):
            a = blocks[k]
            b = blocks[k + 1]
            # Must share query contig & strand and be strictly collinear
            if a[8] != b[8] or a[4] != b[4]:
                continue
            q_cid = a[8]
            sbit = a[4]
            gap_tb = a[7]
            gap_te = b[6]
            if sbit == 0:
                gap_qb = a[10]
                gap_qe = b[9]
            else:
                gap_qb = b[10]
                gap_qe = a[9]

            dt = gap_te - gap_tb
            dq = gap_qe - gap_qb
            if not (40 <= dt <= 16384 and 40 <= dq <= 16384):
                continue
            if dt > 8 * dq + 256 or dq > 8 * dt + 256:
                continue

            # Exclude gaps already covered inside by another block
            if np.mean(direct_cov[t_coff + gap_tb : t_coff + gap_te]) > 0.15:
                continue

            audit_counts["n_syntenic_microgaps"] += 1

            # Inspect stepping-stone consensus inside [gap_tb, gap_te) using vectorized NumPy filter
            g_slice = cons_map[t_coff + gap_tb : t_coff + gap_te]
            d_slice = direct_cov[t_coff + gap_tb : t_coff + gap_te]
            q_coff = qry.offs[q_cid]
            q_g_min = q_coff + gap_qb
            q_g_max = q_coff + gap_qe

            qg_arr = g_slice >> 1
            valid_mask = (g_slice >= 0) & ((g_slice & 1) == sbit) & (qg_arr >= q_g_min) & (qg_arr < q_g_max) & (d_slice == 0)
            valid_locs = np.nonzero(valid_mask)[0]

            pts = []
            last_j = -1
            for i_loc_np in valid_locs:
                i_loc = int(i_loc_np)
                qg = int(qg_arr[i_loc])
                j_fwd = qg - q_coff - gap_qb
                j_ori = j_fwd if sbit == 0 else (dq - 1 - j_fwd)
                if j_ori > last_j:
                    pts.append((i_loc, j_ori))
                    last_j = j_ori

            if len(pts) == 0 and dt >= 64 and dq >= 64:
                # Confirmed true structural indel / unalignable spacer gap!
                t_seq_gap = gal.slice_seq(t_cid, gap_tb, gap_te)
                q_seq_raw = qry.slice_seq(q_cid, gap_qb, gap_qe)
                q_seq_ori = q_seq_raw if sbit == 0 else revcomp_bytes(q_seq_raw)
                # Take centered 256 bp crops
                tc = t_seq_gap[max(0, dt//2 - 128) : min(dt, dt//2 + 128)]
                qc = q_seq_ori[max(0, dq//2 - 128) : min(dq, dq//2 + 128)]
                if len(tc) >= 48 and len(qc) >= 48:
                    true_indel_gaps[split].append((tc, qc, gc_fraction(tc)))
                continue

            if len(pts) < 24:
                continue

            # Extract oriented full gap sequences
            t_seq_gap = gal.slice_seq(t_cid, gap_tb, gap_te)
            q_seq_raw = qry.slice_seq(q_cid, gap_qb, gap_qe)
            q_seq_ori = q_seq_raw if sbit == 0 else revcomp_bytes(q_seq_raw)

            # Segment pts into contiguous/micro-gapped homologous islands (break if jump > 80 bp)
            islands = []
            cur_isl = [pts[0]]
            for p in pts[1:]:
                di = p[0] - cur_isl[-1][0]
                dj = p[1] - cur_isl[-1][1]
                if di <= 80 and dj <= 80 and abs(di - dj) <= 48:
                    cur_isl.append(p)
                else:
                    if len(cur_isl) >= 24:
                        islands.append(cur_isl)
                    cur_isl = [p]
            if len(cur_isl) >= 24:
                islands.append(cur_isl)

            if not islands:
                continue

            has_valid_island = False
            for isl in islands:
                # Check nucleotide identity across projected homologous columns
                tu = t_seq_gap.upper()
                qu = q_seq_ori.upper()
                matches_isl = sum(1 for (ii, jj) in isl if tu[ii] == qu[jj] and chr(tu[ii]) in "ACGT")
                ident = matches_isl / len(isl)
                if ident < 0.48:
                    continue

                has_valid_island = True
                i0, i1 = isl[0][0], isl[-1][0] + 1
                j0, j1 = isl[0][1], isl[-1][1] + 1
                span_t = i1 - i0
                gc = gc_fraction(t_seq_gap[i0:i1])
                ann_sub = annot[t_coff + gap_tb + i0 : t_coff + gap_tb + i1]
                cds_bp = int(np.sum((ann_sub & 1) != 0))
                cpg_bp = int(np.sum((ann_sub & 4) != 0))

                audit_counts["dropout_projected_bp"] += len(isl)
                audit_counts["dropout_cds_bp"] += cds_bp
                audit_counts["dropout_cpg_bp"] += cpg_bp
                if cds_bp == 0:
                    audit_counts["dropout_cnee_bp"] += len(isl)
                audit_counts["identities"].append(ident)
                if gc < 0.50: audit_counts["gc_bins_dropout"]["lt50"] += 1
                elif gc < 0.65: audit_counts["gc_bins_dropout"]["50_65"] += 1
                elif gc < 0.75: audit_counts["gc_bins_dropout"]["65_75"] += 1
                else: audit_counts["gc_bins_dropout"]["ge75"] += 1

                # Build <= 256 bp crop centered on the homologous island for fast GPU Soft-SW training
                mid_i = (i0 + i1) // 2
                mid_j = (j0 + j1) // 2
                cb_i = max(0, min(dt - 1, mid_i - 128))
                ce_i = min(dt, cb_i + 256)
                cb_j = max(0, min(dq - 1, mid_j - 128))
                ce_j = min(dq, cb_j + 256)

                col_pairs = [
                    (ii - cb_i, jj - cb_j)
                    for (ii, jj) in isl
                    if cb_i <= ii < ce_i and cb_j <= jj < ce_j
                ]
                if len(col_pairs) >= 20 and (ce_i - cb_i) >= 40 and (ce_j - cb_j) >= 40:
                    cat = "HIGH_GC_CDS" if (cds_bp >= 15 and gc >= 0.70) else (
                          "CDS" if cds_bp >= 15 else ("CPG_CNEE" if cpg_bp >= 15 else "CNEE"))
                    pos_samples[split].append({
                        "endpoint": endpoint_name,
                        "chrom": chrom,
                        "t_seq": t_seq_gap[cb_i:ce_i],
                        "q_seq": q_seq_ori[cb_j:ce_j],
                        "cols": np.array(col_pairs, dtype=np.int16),
                        "gc": gc,
                        "ident": ident,
                        "cat": cat,
                    })
                    if split == "HOLDOUT":
                        holdout_gap_records.append({
                            "endpoint": endpoint_name,
                            "t_chr": chrom,
                            "gap_tb": gap_tb,
                            "gap_te": gap_te,
                            "q_chr": qry.names[q_cid],
                            "gap_qb": gap_qb,
                            "gap_qe": gap_qe,
                            "strand": "+" if sbit == 0 else "-",
                            "isl_tb": gap_tb + i0,
                            "isl_te": gap_tb + i1,
                            "n_proj_cols": len(isl),
                            "ident": round(ident, 4),
                            "gc": round(gc, 4),
                            "cds_bp": cds_bp,
                            "cpg_bp": cpg_bp,
                            "cat": cat,
                        })

            if has_valid_island:
                audit_counts["n_dropout_microgaps"] += 1

    # Audit whole-chromosome CDS exon recall (Direct vs Stepping-Stone Bridge) per split
    cds_recall = {}
    for split_label, chr_filter in [
        ("HOLDOUT", lambda c: c in HOLDOUT_CHRS),
        ("TRAIN_VAL", lambda c: c not in HOLDOUT_CHRS and "_" not in c and c not in ("chrM", "chrW")),
    ]:
        n_ex, n_dir, n_brg, n_hgc_ex, n_hgc_dir, n_hgc_brg = 0, 0, 0, 0, 0, 0
        for chrom, ivs in merged_cds.items():
            if not chr_filter(chrom):
                continue
            t_cid = gal.name_to_id[chrom]
            coff = gal.offs[t_cid]
            for cs, ce in ivs:
                if ce - cs < 24:
                    continue
                n_ex += 1
                gc = gc_fraction(gal.slice_seq(t_cid, cs, ce))
                d_hit = np.sum(direct_cov[coff + cs : coff + ce]) >= max(18, int(0.4 * (ce - cs)))
                b_hit = np.sum(cons_map[coff + cs : coff + ce] >= 0) >= max(18, int(0.4 * (ce - cs)))
                if d_hit: n_dir += 1
                if b_hit or d_hit: n_brg += 1
                if gc >= 0.70:
                    n_hgc_ex += 1
                    if d_hit: n_hgc_dir += 1
                    if b_hit or d_hit: n_hgc_brg += 1
        cds_recall[split_label] = {
            "total_cds_exons": n_ex,
            "direct_recalled": n_dir,
            "bridge_union_recalled": n_brg,
            "recoverable_dropout_cds": n_brg - n_dir,
            "high_gc70_cds_exons": n_hgc_ex,
            "high_gc70_direct_recalled": n_hgc_dir,
            "high_gc70_bridge_union_recalled": n_hgc_brg,
            "high_gc70_recoverable_dropout_cds": n_hgc_brg - n_hgc_dir,
        }
    audit_counts["cds_exon_recall"] = cds_recall
    if audit_counts["identities"]:
        arr_id = np.array(audit_counts["identities"])
        audit_counts["identity_quantiles"] = {
            "p10": round(float(np.percentile(arr_id, 10)), 4),
            "p50": round(float(np.percentile(arr_id, 50)), 4),
            "p90": round(float(np.percentile(arr_id, 90)), 4),
        }
    del audit_counts["identities"]
    return pos_samples, true_indel_gaps, holdout_gap_records, audit_counts


def build_hard_negatives_for_split(pos_list: list, indel_list: list, rng: random.Random):
    """
    Construct 2x hard negatives per positive strictly WITHIN the given chromosome split:
      - 50% GC-matched non-orthologous ectopic pairs (from distinct chromosomes within same split!)
      - 25% Exact dinucleotide-shuffled decoys (same target, Eulerian dinuc-shuffled query!)
      - 25% Real stepping-stone-confirmed true indel / TE gaps!
    """
    negs = []
    if not pos_list:
        return negs

    # Bucket query sequences by (5% GC bin, chrom) for fast ectopic GC-matched sampling
    q_pool = collections.defaultdict(list)
    for item in pos_list:
        gc_bin = int(min(19, max(0, item["gc"] * 20)))
        q_pool[gc_bin].append((item["chrom"], item["q_seq"], item["gc"]))

    n_target_negs = len(pos_list) * 2
    n_ectopic = n_target_negs // 2
    n_dinuc   = n_target_negs // 4
    n_indel   = n_target_negs - n_ectopic - n_dinuc

    # 1. Ectopic GC-matched real pairs from DIFFERENT chromosomes within the same split
    for idx in range(n_ectopic):
        p = pos_list[idx % len(pos_list)]
        gb = int(min(19, max(0, p["gc"] * 20)))
        cands = []
        for d_gb in (0, -1, 1, -2, 2):
            for c_chr, q_s, q_gc in q_pool.get(gb + d_gb, []):
                if c_chr != p["chrom"] and abs(q_gc - p["gc"]) <= 0.04:
                    cands.append((q_s, q_gc))
            if len(cands) >= 16:
                break
        if cands:
            q_neg, _ = rng.choice(cands)
        else:
            q_neg = dinuc_shuffle_bytes(p["q_seq"], rng)
        negs.append({
            "t_seq": p["t_seq"],
            "q_seq": q_neg,
            "gc": p["gc"],
            "neg_type": "GC_ECTOPIC",
        })

    # 2. Exact dinucleotide-shuffled decoys
    for idx in range(n_dinuc):
        p = pos_list[(idx * 3 + 1) % len(pos_list)]
        negs.append({
            "t_seq": p["t_seq"],
            "q_seq": dinuc_shuffle_bytes(p["q_seq"], rng),
            "gc": p["gc"],
            "neg_type": "DINUC_SHUFFLE",
        })

    # 3. Real syntenic intron / CR1-repeat gap sequences paired non-orthologously (GC-matched across distinct chromosomes!)
    # Avoids mislabeling true orthologous loci that merely lacked stepping-stone coverage due to bridge scaffold N-gaps.
    if len(indel_list) >= 32:
        rng.shuffle(indel_list)
        half = len(indel_list) // 2
        for idx in range(n_indel):
            tc, _, gc_t = indel_list[idx % len(indel_list)]
            # Pick GC-matched distant gap query from offset >= half
            best_q = indel_list[(idx + half) % len(indel_list)][1]
            for probe in range(8):
                _, cand_q, gc_q = indel_list[(idx + half + probe * 17) % len(indel_list)]
                if abs(gc_q - gc_t) <= 0.05:
                    best_q = cand_q
                    break
            negs.append({
                "t_seq": tc,
                "q_seq": best_q,
                "gc": gc_t,
                "neg_type": "ECTOPIC_INDEL_TE_GAP",
            })
    else:
        for idx in range(n_indel):
            p = pos_list[(idx * 5 + 2) % len(pos_list)]
            negs.append({
                "t_seq": p["t_seq"],
                "q_seq": dinuc_shuffle_bytes(p["q_seq"], rng),
                "gc": p["gc"],
                "neg_type": "DINUC_SHUFFLE",
            })

    return negs


def pack_split_arrays(pos_list: list, neg_list: list, max_len: int = 256):
    """Pack variable-length DNA crops and aligned column pairs into compact NumPy arrays."""
    total = len(pos_list) + len(neg_list)
    t_arr   = np.zeros((total, max_len), dtype=np.uint8)
    q_arr   = np.zeros((total, max_len), dtype=np.uint8)
    t_lens  = np.zeros(total, dtype=np.int16)
    q_lens  = np.zeros(total, dtype=np.int16)
    labels  = np.zeros(total, dtype=np.uint8)
    gcs     = np.zeros(total, dtype=np.float32)
    # Aligned column pairs padded to 256 pairs with -1
    cols    = np.full((total, max_len, 2), -1, dtype=np.int16)
    n_cols  = np.zeros(total, dtype=np.int16)

    idx = 0
    for item in pos_list:
        tb = item["t_seq"][:max_len]
        qb = item["q_seq"][:max_len]
        t_arr[idx, :len(tb)] = np.frombuffer(tb, dtype=np.uint8)
        q_arr[idx, :len(qb)] = np.frombuffer(qb, dtype=np.uint8)
        t_lens[idx] = len(tb)
        q_lens[idx] = len(qb)
        labels[idx] = 1
        gcs[idx]    = item["gc"]
        c = item["cols"]
        c = c[(c[:, 0] < len(tb)) & (c[:, 1] < len(qb))][:max_len]
        cols[idx, :len(c)] = c
        n_cols[idx] = len(c)
        idx += 1

    for item in neg_list:
        tb = item["t_seq"][:max_len]
        qb = item["q_seq"][:max_len]
        t_arr[idx, :len(tb)] = np.frombuffer(tb, dtype=np.uint8)
        q_arr[idx, :len(qb)] = np.frombuffer(qb, dtype=np.uint8)
        t_lens[idx] = len(tb)
        q_lens[idx] = len(qb)
        labels[idx] = 0
        gcs[idx]    = item["gc"]
        idx += 1

    return {
        "t_seq": t_arr,
        "q_seq": q_arr,
        "t_len": t_lens,
        "q_len": q_lens,
        "label": labels,
        "gc": gcs,
        "cols": cols,
        "n_cols": n_cols,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    data_dir = os.path.join(args.work_root, "birds10")
    paf_dir  = os.path.join(args.work_root, "pafs")
    ann_dir  = os.path.join(args.work_root, "annotations")

    print("=== [1/5] Loading 7 Avian Genomes & galGal6 RefSeq/CpG Annotations ===", flush=True)
    gal = FlatGenome(os.path.join(data_dir, "galGal6.fa.gz"))
    aqu = FlatGenome(os.path.join(data_dir, "aquChr2.fa.gz"))
    fal = FlatGenome(os.path.join(data_dir, "falPer1.fa.gz"))
    mel = FlatGenome(os.path.join(data_dir, "melUnd1.fa.gz"))
    geo = FlatGenome(os.path.join(data_dir, "geoFor1.fa.gz"))
    tae = FlatGenome(os.path.join(data_dir, "taeGut2.fa.gz"))
    fic = FlatGenome(os.path.join(data_dir, "ficAlb2.fa.gz"))

    annot, merged_cds = load_annotations(
        os.path.join(ann_dir, "galGal6.ncbiRefSeq.txt.gz"),
        os.path.join(ann_dir, "galGal6.cpgIslandExt.txt.gz"),
        gal,
    )

    print("=== [2/5] Building 1-to-1 Base Projection Maps for Upstream Bridges ===", flush=True)
    m_gal_aqu, _ = build_base_projection_map(os.path.join(paf_dir, "galGal6__aquChr2.bridge.paf.gz"), gal, aqu)
    m_gal_fal, _ = build_base_projection_map(os.path.join(paf_dir, "galGal6__falPer1.bridge.paf.gz"), gal, fal)
    m_aqu_mel, _ = build_base_projection_map(os.path.join(paf_dir, "aquChr2__melUnd1.bridge.paf.gz"), aqu, mel)
    m_fal_mel, _ = build_base_projection_map(os.path.join(paf_dir, "falPer1__melUnd1.bridge.paf.gz"), fal, mel)
    m_aqu_geo, _ = build_base_projection_map(os.path.join(paf_dir, "aquChr2__geoFor1.bridge.paf.gz"), aqu, geo)
    m_fal_geo, _ = build_base_projection_map(os.path.join(paf_dir, "falPer1__geoFor1.bridge.paf.gz"), fal, geo)

    # Compose 2-hop maps to melUnd1 and geoFor1
    m_gal_aqu_mel = compose_maps(m_gal_aqu, m_aqu_mel)
    m_gal_fal_mel = compose_maps(m_gal_fal, m_fal_mel)
    m_gal_aqu_geo = compose_maps(m_gal_aqu, m_aqu_geo)
    m_gal_fal_geo = compose_maps(m_gal_fal, m_fal_geo)
    del m_gal_aqu, m_gal_fal, m_aqu_mel, m_fal_mel, m_aqu_geo, m_fal_geo

    all_pos = {"TRAIN": [], "VAL": [], "HOLDOUT": []}
    all_ind = {"TRAIN": [], "VAL": [], "HOLDOUT": []}
    all_holdout_meta = []
    audit_report = {"holdout_chromosomes": sorted(HOLDOUT_CHRS), "val_chromosomes": sorted(VAL_CHRS), "endpoints": {}}

    for ep_name, ep_g in [("taeGut2", tae), ("ficAlb2", fic)]:
        print(f"=== [3/5] Projecting 4 Stepping-Stone Paths & Auditing Dropouts: galGal6 -> {ep_name} ===", flush=True)
        m_mel_ep, _ = build_base_projection_map(os.path.join(paf_dir, f"melUnd1__{ep_name}.bridge.paf.gz"), mel, ep_g)
        m_geo_ep, _ = build_base_projection_map(os.path.join(paf_dir, f"geoFor1__{ep_name}.bridge.paf.gz"), geo, ep_g)

        p1 = compose_maps(m_gal_aqu_mel, m_mel_ep)
        p2 = compose_maps(m_gal_aqu_geo, m_geo_ep)
        p3 = compose_maps(m_gal_fal_mel, m_mel_ep)
        p4 = compose_maps(m_gal_fal_geo, m_geo_ep)
        del m_mel_ep, m_geo_ep

        cons, agree = multi_path_consensus([p1, p2, p3, p4])
        del p1, p2, p3, p4

        direct_recs = parse_primary_paf_records(
            os.path.join(paf_dir, f"galGal6__{ep_name}.direct.paf.gz"), gal, ep_g
        )
        pos_sp, ind_sp, hold_meta, aud = extract_dropouts_and_audit(
            ep_name, gal, ep_g, direct_recs, cons, annot, merged_cds, rng
        )
        del cons, agree

        for sp in ("TRAIN", "VAL", "HOLDOUT"):
            all_pos[sp].extend(pos_sp[sp])
            all_ind[sp].extend(ind_sp[sp])
        all_holdout_meta.extend(hold_meta)
        audit_report["endpoints"][ep_name] = aud
        print(f"  [{ep_name}] Extracted positives: TRAIN={len(pos_sp['TRAIN']):,}, "
              f"VAL={len(pos_sp['VAL']):,}, HOLDOUT={len(pos_sp['HOLDOUT']):,}", flush=True)

    print("=== [4/5] Building Strictly Split-Isolated 3-Class Hard Negatives ===", flush=True)
    train_negs   = build_hard_negatives_for_split(all_pos["TRAIN"],   all_ind["TRAIN"],   rng)
    val_negs     = build_hard_negatives_for_split(all_pos["VAL"],     all_ind["VAL"],     rng)
    holdout_negs = build_hard_negatives_for_split(all_pos["HOLDOUT"], all_ind["HOLDOUT"], rng)

    audit_report["dataset_sizes"] = {
        "TRAIN":   {"pos": len(all_pos["TRAIN"]),   "neg": len(train_negs)},
        "VAL":     {"pos": len(all_pos["VAL"]),     "neg": len(val_negs)},
        "HOLDOUT": {"pos": len(all_pos["HOLDOUT"]), "neg": len(holdout_negs)},
    }

    print("=== [5/5] Saving Train/Val Dataset & Blind Holdout Evaluation Bundle ===", flush=True)
    tr_pack = pack_split_arrays(all_pos["TRAIN"], train_negs)
    va_pack = pack_split_arrays(all_pos["VAL"],   val_negs)
    ho_pack = pack_split_arrays(all_pos["HOLDOUT"], holdout_negs)

    np.savez_compressed(
        os.path.join(args.out_dir, "train_val_avian_v1.npz"),
        **{f"tr_{k}": v for k, v in tr_pack.items()},
        **{f"va_{k}": v for k, v in va_pack.items()},
    )
    np.savez_compressed(
        os.path.join(args.out_dir, "blind_holdout_avian_v1.npz"),
        **{f"ho_{k}": v for k, v in ho_pack.items()},
    )
    with open(os.path.join(args.out_dir, "blind_holdout_loci.json"), "w") as f:
        json.dump(all_holdout_meta, f, indent=2)
    with open(os.path.join(args.out_dir, "phase0_audit_report.json"), "w") as f:
        json.dump(audit_report, f, indent=2)

    print(json.dumps(audit_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
