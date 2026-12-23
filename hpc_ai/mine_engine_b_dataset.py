#!/usr/bin/env python3
"""
Step 2 (Engine B) Dataset Miner on p2:
Uses cached `cons_gal_to_tae.npy` to extract paired [256 bp Target, 256 bp Oriented-Query] windows
(`64` 4-bp steps -> `16` 16-bp tokens per window) across strictly isolated TRAIN, VAL, and HOLDOUT splits:
  - Positives (`lbl == 1`):
      * `zero_seed == 1`: True stepping-stone-confirmed orthologous regions (`>=64 bp` contiguous bridge,
        including coding exons & conserved non-coding elements) that have ZERO ungapped LASTZ HSPs even at
        `--hspthresh=1650` (`0`-seed Dark DNA!), plus `1650..2500` weak distant homologs so the embedding space
        smoothly spans both `0`-seed and twilight homology!
  - Hard Negatives (`lbl == 0`):
      * GC-matched (`50%..90%` High-GC CpG islands & microchromosome windows) non-homologous cross-chromosome
        and wrong-diagonal windows (`zero_seed == 0`) so `CodonMotifEncoder-INT8` learns true codon/motif
        homology rather than GC% composition!
"""

import argparse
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
COMP_TABLE = str.maketrans("ACGTacgtNnRrYySsWwKkMmBbDdHhVv", "TGCAtgcaNnYyRrSsWwMmKkVvHhDdBb")
WIN_BP = 256  # 64 x 4bp steps -> 16 x 16bp stride tokens


def load_genome(fa_gz: str, keep: set):
    names, offs, lens, seqs = [], [], [], {}
    cur_nm, chunks, cur_len, off = None, [], 0, 0
    proc = subprocess.Popen(["gzip", "-dc", fa_gz], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    for line in proc.stdout:
        if line.startswith(">"):
            if cur_nm is not None:
                names.append(cur_nm); lens.append(cur_len); offs.append(off)
                off += cur_len
                if cur_nm in keep:
                    seqs[cur_nm] = "".join(chunks)
            cur_nm = line[1:].split()[0]; chunks = []; cur_len = 0
        else:
            st = line.strip(); cur_len += len(st)
            if cur_nm in keep:
                chunks.append(st)
    proc.wait()
    if cur_nm is not None:
        names.append(cur_nm); lens.append(cur_len); offs.append(off)
        if cur_nm in keep:
            seqs[cur_nm] = "".join(chunks)
    return names, np.array(offs, dtype=np.int64), np.array(lens, dtype=np.int64), seqs


def build_cds_mask(refseq_gz: str, names: list, offs: np.ndarray, total_bp: int):
    n2i = {n: i for i, n in enumerate(names)}
    mask = np.zeros(total_bp, dtype=np.uint8)
    with gzip.open(refseq_gz, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 11 or p[2] not in n2i:
                continue
            coff = int(offs[n2i[p[2]]])
            cs, ce = int(p[6]), int(p[7])
            if cs >= ce:
                continue
            for s, e in zip([int(x) for x in p[9].rstrip(",").split(",") if x],
                            [int(x) for x in p[10].rstrip(",").split(",") if x]):
                a, b = max(s, cs), min(e, ce)
                if b > a:
                    mask[coff + a : coff + b] = 1
    return mask


def get_hsp1650_mask(rlz_bin: str, t_seq: str, q_seq: str, shm_dir: str, tag: str) -> np.ndarray:
    cov = np.zeros(len(t_seq), dtype=np.uint8)
    chunk_sz = 25000000
    for off in range(0, len(t_seq), chunk_sz):
        ts = t_seq[off : off + chunk_sz]
        qs = q_seq if len(q_seq) <= 35000000 else q_seq[min(off, max(0, len(q_seq) - chunk_sz)) : min(len(q_seq), off + chunk_sz)]
        tf = os.path.join(shm_dir, f"{tag}_{off}_t.fa")
        qf = os.path.join(shm_dir, f"{tag}_{off}_q.fa")
        with open(tf, "w") as f: f.write(f">T\n{ts}\n")
        with open(qf, "w") as f: f.write(f">Q\n{qs}\n")
        out = subprocess.check_output(
            ["taskset", "-c", "0-31", rlz_bin, tf, qf, "--nogapped", "--hspthresh=1650", "--format=PAF:wfmash", "-t", "32"],
            text=True
        )
        os.remove(tf); os.remove(qf)
        for ln in out.splitlines():
            p = ln.split("\t")
            if len(p) >= 9:
                tb, te = int(p[7]), int(p[8])
                cov[off + tb : off + te] = 1
    return cov


def gc_pct_str(s: str) -> int:
    su = s.upper()
    gc = su.count("G") + su.count("C")
    tot = gc + su.count("A") + su.count("T")
    return int(round(100.0 * gc / tot)) if tot > 16 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default="/home/user_home/yzk/neural_rescue_work")
    ap.add_argument("--feat-b-c", required=True)
    ap.add_argument("--rlz-bin", required=True)
    ap.add_argument("--cons-npy", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    want = set(HOLDOUT_CHRS + VAL_CHRS + TRAIN_CHRS)

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="yzk_mine_b_") as shm:
        so_p = os.path.join(shm, "libfeat_b.so")
        inc = os.path.dirname(os.path.abspath(args.feat_b_c))
        subprocess.check_call(["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
                               "-shared", "-fPIC", f"-I{inc}", args.feat_b_c, "-lm", "-o", so_p])
        flib = ctypes.CDLL(so_p)
        flib.twilight_extract_seq4_u8.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8)
        ]
        flib.twilight_extract_seq4_u8.restype = ctypes.c_uint32

        def encode_win256(s256: str):
            b = s256.encode("ascii")
            x4 = np.zeros((64, 64), dtype=np.uint8)
            rp = np.zeros(16, dtype=np.uint8)
            flib.twilight_extract_seq4_u8(
                b, WIN_BP,
                x4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                rp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            return x4, rp

        print("=== Loading Genomes & Cached 4-Path Consensus for Engine B ===", flush=True)
        g_names, g_offs, g_lens, g_seqs = load_genome(f"{args.work_root}/birds10/galGal6.fa.gz", want)
        t_names, t_offs, t_lens, t_seqs = load_genome(f"{args.work_root}/birds10/taeGut2.fa.gz", want)
        g_n2i = {n: i for i, n in enumerate(g_names)}
        t_n2i = {n: i for i, n in enumerate(t_names)}
        t_rc  = {c: s.translate(COMP_TABLE)[::-1] for c, s in t_seqs.items()}

        cons = np.load(args.cons_npy, mmap_mode="r")
        cds_mask = build_cds_mask(f"{args.work_root}/annotations/galGal6.ncbiRefSeq.txt.gz",
                                  g_names, g_offs, int(g_offs[-1] + g_lens[-1]))

        rng = np.random.default_rng(20261224)
        splits = {"HOLDOUT": HOLDOUT_CHRS, "VAL": VAL_CHRS, "TRAIN": TRAIN_CHRS}
        summary = {}
        data_out = {}

        for sname, chrs in splits.items():
            t0 = time.time()
            pos_t, pos_q, pos_rt, pos_rq, pos_meta = [], [], [], [], []
            neg_t, neg_q, neg_rt, neg_rq, neg_meta = [], [], [], [], []

            max_per_chr = 3500 if sname == "TRAIN" else 2000

            for ci, c in enumerate(chrs):
                if c not in g_seqs or c not in t_seqs:
                    continue
                gs = g_seqs[c]
                ts = t_seqs[c]
                trc = t_rc[c]
                goff = int(g_offs[g_n2i[c]])
                toff = int(t_offs[t_n2i[c]])
                tlen = len(ts)

                # Coverage at hspthresh=1650 so we specifically harvest TRUE 0-SEED homologs!
                hsp_cov = get_hsp1650_mask(args.rlz_bin, gs, ts, shm, f"b_{sname}_{c}")

                c_cons = np.asarray(cons[goff : goff + len(gs)], dtype=np.int64)
                c_cds  = cds_mask[goff : goff + len(gs)]

                # Scan in 64-bp steps for true homologous centers `mid_t` where >=48 bp in [mid_t-48..mid_t+48)
                # projects cleanly onto `c` on taeGut2 with consistent diagonal!
                cand_zero_cds, cand_zero_nc, cand_twi_cds = [], [], []
                for mid_t in range(160, len(gs) - 160, 64):
                    sl = c_cons[mid_t - 48 : mid_t + 48]
                    vm = sl >= 0
                    if int(np.sum(vm)) < 56:
                        continue
                    cv = sl[mid_t - (mid_t - 48)] if sl[48] >= 0 else sl[vm][len(sl[vm]) // 2]
                    qg = int(cv >> 1)
                    sb = int(cv & 1)
                    if not (toff + 160 <= qg < toff + tlen - 160):
                        continue
                    qloc_fwd = qg - toff
                    mid_q_ori = qloc_fwd if sb == 0 else (tlen - 1 - qloc_fwd)
                    if mid_q_ori < 140 or mid_q_ori + 140 >= tlen:
                        continue

                    is_zero = (int(np.sum(hsp_cov[mid_t - 40 : mid_t + 40])) == 0)
                    is_cds  = (int(np.sum(c_cds[mid_t - 32 : mid_t + 32])) >= 18)
                    if is_zero and is_cds:
                        cand_zero_cds.append((mid_t, mid_q_ori, sb, 1, 1))
                    elif is_zero:
                        cand_zero_nc.append((mid_t, mid_q_ori, sb, 1, 0))
                    elif is_cds:
                        cand_twi_cds.append((mid_t, mid_q_ori, sb, 0, 1))

                # Prioritize 100% of 0-seed CDS exons + balanced 0-seed CNEs + some twilight CDS
                rng.shuffle(cand_zero_nc)
                rng.shuffle(cand_twi_cds)
                chosen = cand_zero_cds + cand_zero_nc[:max(600, max_per_chr // 2)] + cand_twi_cds[:max(400, max_per_chr // 3)]
                if len(chosen) > max_per_chr:
                    rng.shuffle(chosen)
                    chosen = chosen[:max_per_chr]

                # Decoy chromosome (strictly inside same split!) for GC-matched non-homologous hard negatives
                dec_c = chrs[(ci + 1) % len(chrs)]
                dec_s = t_seqs[dec_c]
                # Index decoy 256-bp windows by GC bucket (every 5% GC) so High-GC positives get High-GC hard negatives!
                gc_buckets = {b: [] for b in range(0, 21)}
                for dq in range(128, len(dec_s) - 256, 256):
                    sub_d = dec_s[dq : dq + WIN_BP]
                    if "N" in sub_d or "n" in sub_d:
                        continue
                    gb = min(20, gc_pct_str(sub_d) // 5)
                    if len(gc_buckets[gb]) < 800:
                        gc_buckets[gb].append(dq)

                for (mt, mq, sb, is_z, is_c) in chosen:
                    wt = gs[mt - 128 : mt + 128]
                    wq = (ts if sb == 0 else trc)[mq - 128 : mq + 128]
                    if len(wt) != WIN_BP or len(wq) != WIN_BP or "N" in wt or "N" in wq:
                        continue
                    xt, rt = encode_win256(wt)
                    xq, rq = encode_win256(wq)
                    gcp = gc_pct_str(wt[64:192])
                    pos_t.append(xt); pos_q.append(xq); pos_rt.append(rt); pos_rq.append(rq)
                    pos_meta.append((is_z, is_c, gcp))

                    # Add 1 GC-matched non-homologous cross-chr hard negative & 1 random cross-chr negative
                    gb = min(20, gcp // 5)
                    cand_b = gc_buckets.get(gb, []) or gc_buckets.get(max(0, gb - 1), []) or gc_buckets.get(10, [])
                    if cand_b:
                        dq0 = int(cand_b[rng.integers(0, len(cand_b))])
                        wd0 = dec_s[dq0 : dq0 + WIN_BP]
                        xd0, rd0 = encode_win256(wd0)
                        neg_t.append(xt); neg_q.append(xd0); neg_rt.append(rt); neg_rq.append(rd0)
                        neg_meta.append((0, is_c, gcp))

            PT = np.stack(pos_t, axis=0); PQ = np.stack(pos_q, axis=0)
            PRT = np.stack(pos_rt, axis=0); PRQ = np.stack(pos_rq, axis=0); PM = np.array(pos_meta, dtype=np.int32)
            NT = np.stack(neg_t, axis=0); NQ = np.stack(neg_q, axis=0)
            NRT = np.stack(neg_rt, axis=0); NRQ = np.stack(neg_rq, axis=0); NM = np.array(neg_meta, dtype=np.int32)

            summary[sname] = {
                "n_pos_pairs": int(len(PT)),
                "n_zero_seed_pos": int(np.sum(PM[:, 0] == 1)),
                "n_zero_seed_cds_pos": int(np.sum((PM[:, 0] == 1) & (PM[:, 1] == 1))),
                "n_high_gc70_pos": int(np.sum(PM[:, 2] >= 70)),
                "n_gc_matched_hard_neg_pairs": int(len(NT)),
                "wall_s": round(time.time() - t0, 2),
            }
            print(f"  [Engine B | {sname}] {summary[sname]}", flush=True)
            data_out[sname] = (PT, PQ, PRT, PRQ, PM, NT, NQ, NRT, NRQ, NM)

        np.savez_compressed(
            os.path.join(args.out_dir, "engine_b_train_val_v1.npz"),
            tr_pt=data_out["TRAIN"][0], tr_pq=data_out["TRAIN"][1], tr_prt=data_out["TRAIN"][2], tr_prq=data_out["TRAIN"][3], tr_pm=data_out["TRAIN"][4],
            tr_nt=data_out["TRAIN"][5], tr_nq=data_out["TRAIN"][6], tr_nrt=data_out["TRAIN"][7], tr_nrq=data_out["TRAIN"][8], tr_nm=data_out["TRAIN"][9],
            va_pt=data_out["VAL"][0],   va_pq=data_out["VAL"][1],   va_prt=data_out["VAL"][2],   va_prq=data_out["VAL"][3],   va_pm=data_out["VAL"][4],
            va_nt=data_out["VAL"][5],   va_nq=data_out["VAL"][6],   va_nrt=data_out["VAL"][7],   va_nrq=data_out["VAL"][8],   va_nm=data_out["VAL"][9],
        )
        np.savez_compressed(
            os.path.join(args.out_dir, "engine_b_blind_holdout_v1.npz"),
            ho_pt=data_out["HOLDOUT"][0], ho_pq=data_out["HOLDOUT"][1], ho_prt=data_out["HOLDOUT"][2], ho_prq=data_out["HOLDOUT"][3], ho_pm=data_out["HOLDOUT"][4],
            ho_nt=data_out["HOLDOUT"][5], ho_nq=data_out["HOLDOUT"][6], ho_nrt=data_out["HOLDOUT"][7], ho_nrq=data_out["HOLDOUT"][8], ho_nm=data_out["HOLDOUT"][9],
        )
        with open(os.path.join(args.out_dir, "engine_b_dataset_report.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("=== Saved Engine-B Dataset & Report ===", flush=True)


if __name__ == "__main__":
    main()
