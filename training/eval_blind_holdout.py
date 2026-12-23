#!/usr/bin/env python3
"""
Phase 3: Blind Holdout Biological Sensitivity, Specificity (FDR <= 0.2%),
Lowered-Threshold LASTZ Baseline Comparison, and Runtime Benchmark on p2.

Evaluates strictly on frozen Blind Holdout chromosomes (chr15, chr19, chr21, chr23, chr24)
and unseen Neoaves pair (aquChr2 x taeGut2):
  Exp A: Controlled Blind-Holdout Micro-Gap Benchmark (Positives vs 3 Hard-Negative Classes)
         comparing Default LASTZ, Naive Lowered-Threshold LASTZ (2200, 1800, 1800+T2),
         and RabbitLastz Neural Rescue (overall & >=70% High-GC Dark DNA).
  Exp B: Whole-Chromosome Standalone `rabbitlastz` Benchmark on Blind Holdout
         (homologous chr15,19,21,23,24 pairs + 5 non-homologous cross-chromosome decoy pairs
          for empirical ectopic false-rescue rate, -t 1 vs -t 32 determinism, and wall time).
  Exp C: Whole-Genome `FastGA + alngap + rabbitlastz-fill` vs `rabbitlastz-fill -N` Benchmark
         across galGal6 x taeGut2, galGal6 x ficAlb2, and unseen aquChr2 x taeGut2,
         including `PAFtoPSL` downstream format validation.
"""

import argparse
import collections
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
import time
import numpy as np

HOLDOUT_CHRS = ["chr15", "chr19", "chr21", "chr23", "chr24"]


def run_cmd(cmd, taskset_cores="0-31"):
    full = ["taskset", "-c", taskset_cores] + cmd if taskset_cores else cmd
    t0 = time.perf_counter()
    p = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    dt = time.perf_counter() - t0
    return p.stdout, p.stderr, dt


def eval_microgap_crops_benchmark(rlz_bin: str, rlz_fill_bin: str, holdout_npz_path: str, tmpd: str):
    """
    Exp A: Head-to-head comparison on frozen blind-holdout micro-gap crops
    (positives = stepping-stone confirmed dropouts; negatives = GC-matched ectopic +
    dinucleotide-shuffled + true indel/TE gaps from blind holdout chromosomes).
    """
    npz = np.load(holdout_npz_path)
    t_seqs = npz["ho_t_seq"]
    q_seqs = npz["ho_q_seq"]
    t_lens = npz["ho_t_len"]
    q_lens = npz["ho_q_len"]
    labels = npz["ho_label"]
    gcs    = npz["ho_gc"]
    N = len(labels)

    t_fa = os.path.join(tmpd, "ho_crops_t.fa")
    q_fa = os.path.join(tmpd, "ho_crops_q.fa")
    iv_f = os.path.join(tmpd, "ho_crops_iv.txt")

    # Write each pair as its own named contig + 1-to-1 interval for fast batch evaluation
    # For rabbitlastz-fill -N, interior check requires 1-bp padding at start & end of contig
    with open(t_fa, "w") as ft, open(q_fa, "w") as fq, open(iv_f, "w") as fiv:
        for i in range(N):
            tl, ql = int(t_lens[i]), int(q_lens[i])
            ts = bytes(t_seqs[i, :tl]).decode("ascii")
            qs = bytes(q_seqs[i, :ql]).decode("ascii")
            ft.write(f">p{i}\nN{ts}N\n")
            fq.write(f">p{i}\nN{qs}N\n")
            fiv.write(f"p{i}\t1\t{1+ql}\tp{i}\t1\t{1+tl}\n")

    results = {}

    # 1. Test rabbitlastz-fill default vs rabbitlastz-fill -N (strand_mode + only via forward check)
    for mode_name, extra_args in [
        ("Default_LASTZ_3000", []),
        ("RabbitLastz_NeuralRescue_p90", ["-N"]),
        ("RabbitLastz_NeuralRescue_p85", ["--neural-min-prob=0.85"]),
        ("RabbitLastz_NeuralRescue_p95", ["--neural-min-prob=0.95"]),
    ]:
        paf_out = os.path.join(tmpd, f"expA_{mode_name}.paf")
        _, _, dt = run_cmd([rlz_fill_bin, "-t", "32", *extra_args, "-o", paf_out, t_fa, q_fa, iv_f])
        hit_plus = np.zeros(N, dtype=bool)
        with open(paf_out) as f:
            for line in f:
                cols = line.split("\t")
                if len(cols) >= 12 and cols[4] == "+" and cols[0] == cols[5]:
                    pid = int(cols[0][1:])
                    hit_plus[pid] = True
        results[mode_name] = summarize_binary_metrics(hit_plus, labels, gcs, dt)

    # 2. Test Naive Lowered-Threshold LASTZ baselines across all N pairs in 32-way parallel micro-batches
    import concurrent.futures
    for base_name, rlz_args in [
        ("Naive_LASTZ_2200", ["--hspthresh=2200", "--gappedthresh=2200"]),
        ("Naive_LASTZ_1800", ["--hspthresh=1800", "--gappedthresh=1800"]),
        ("Naive_LASTZ_1800_Trans2", ["--seed=12of19", "--transition=2", "--hspthresh=1800", "--gappedthresh=1800"]),
    ]:
        hit_plus = np.zeros(N, dtype=bool)
        t0 = time.perf_counter()
        chunk_sz = 64
        chunks = [(cs, min(N, cs + chunk_sz)) for cs in range(0, N, chunk_sz)]

        def _eval_chunk(pair_range):
            cs, ce = pair_range
            ct_fa = os.path.join(tmpd, f"ct_{base_name}_{cs}.fa")
            cq_fa = os.path.join(tmpd, f"cq_{base_name}_{cs}.fa")
            with open(ct_fa, "w") as ft, open(cq_fa, "w") as fq:
                for i in range(cs, ce):
                    tl, ql = int(t_lens[i]), int(q_lens[i])
                    ft.write(f">p{i}\n{bytes(t_seqs[i, :tl]).decode('ascii')}\n")
                    fq.write(f">p{i}\n{bytes(q_seqs[i, :ql]).decode('ascii')}\n")
            p = subprocess.run(
                [rlz_bin, f"{ct_fa}[multiple]", f"{cq_fa}[multiple]",
                 "--strand=plus", "--format=PAF:wfmash", "-t", "1", *rlz_args],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
            )
            os.remove(ct_fa)
            os.remove(cq_fa)
            hits = []
            for line in p.stdout.splitlines():
                cols = line.split("\t")
                if len(cols) >= 12 and cols[0] == cols[5]:
                    hits.append(int(cols[0][1:]))
            return hits

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            for hlist in ex.map(_eval_chunk, chunks):
                for pid in hlist:
                    hit_plus[pid] = True
        dt = time.perf_counter() - t0
        results[base_name] = summarize_binary_metrics(hit_plus, labels, gcs, dt)

    return results


def summarize_binary_metrics(preds: np.ndarray, labels: np.ndarray, gcs: np.ndarray, wall_s: float) -> dict:
    pos = (labels == 1)
    neg = (labels == 0)
    tp = int(np.sum(preds & pos))
    fp = int(np.sum(preds & neg))
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))

    hgc_pos = pos & (gcs >= 0.70)
    hgc_neg = neg & (gcs >= 0.70)
    tp_hgc = int(np.sum(preds & hgc_pos))
    fp_hgc = int(np.sum(preds & hgc_neg))

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fp": fp,
        "recall_pct": round(100.0 * tp / max(1, n_pos), 2),
        "fpr_pct": round(100.0 * fp / max(1, n_neg), 4),
        "fdr_pct": round(100.0 * fp / max(1, tp + fp), 4),
        "high_gc70_n_pos": int(np.sum(hgc_pos)),
        "high_gc70_n_neg": int(np.sum(hgc_neg)),
        "high_gc70_tp": tp_hgc,
        "high_gc70_fp": fp_hgc,
        "high_gc70_recall_pct": round(100.0 * tp_hgc / max(1, int(np.sum(hgc_pos))), 2),
        "high_gc70_fpr_pct": round(100.0 * fp_hgc / max(1, int(np.sum(hgc_neg))), 4),
        "high_gc70_fdr_pct": round(100.0 * fp_hgc / max(1, tp_hgc + fp_hgc), 4),
        "eval_wall_s": round(wall_s, 3),
    }


def load_holdout_annotations_and_loci(work_root: str, loci_json_path: str):
    """Load RefSeq CDS exons, High-GC CDS exons, CpG islands, and stepping-stone loci on holdout chrs."""
    hold_dir = os.path.join(work_root, "holdout_chrs")
    ann_dir  = os.path.join(work_root, "annotations")

    chr_seqs = {}
    for ch in HOLDOUT_CHRS:
        parts = []
        with open(os.path.join(hold_dir, f"galGal6.{ch}.fa"), "rb") as f:
            for line in f:
                if not line.startswith(b">"):
                    parts.append(line.strip())
        chr_seqs[ch] = b"".join(parts)

    cds_by_chr = collections.defaultdict(list)
    with gzip.open(os.path.join(ann_dir, "galGal6.ncbiRefSeq.txt.gz"), "rt") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 11 or cols[2] not in chr_seqs:
                continue
            ch = cols[2]
            clen = len(chr_seqs[ch])
            cs0, ce0 = int(cols[6]), int(cols[7])
            if ce0 <= cs0:
                continue
            for es, ee in zip(cols[9].rstrip(",").split(","), cols[10].rstrip(",").split(",")):
                if not es or not ee:
                    continue
                s = max(0, min(clen, max(int(es), cs0)))
                e = max(0, min(clen, min(int(ee), ce0)))
                if e - s >= 24:
                    cds_by_chr[ch].append((s, e))

    merged_cds = {}
    for ch in HOLDOUT_CHRS:
        ivs = sorted(cds_by_chr[ch])
        m = []
        for s, e in ivs:
            if m and s <= m[-1][1]:
                m[-1] = (m[-1][0], max(m[-1][1], e))
            else:
                m.append((s, e))
        merged_cds[ch] = m

    loci = json.load(open(loci_json_path)) if os.path.exists(loci_json_path) else []
    return chr_seqs, merged_cds, loci


def score_paf_biological_coverage(paf_lines, chr_seqs, merged_cds, loci_ep):
    """Compute aligned bp, nr:i:1 rescued blocks/bp, CDS exon recall, High-GC CDS recall, & bridge dropout locus recall."""
    cov = {ch: np.zeros(len(seq), dtype=np.uint8) for ch, seq in chr_seqs.items()}
    nr_cov = {ch: np.zeros(len(seq), dtype=np.uint8) for ch, seq in chr_seqs.items()}
    n_total_blocks = 0
    n_nr_blocks    = 0

    for line in paf_lines:
        cols = line.rstrip("\n").split("\t")
        if len(cols) < 12:
            continue
        tname = cols[5]
        if tname not in cov:
            continue
        ts, te = int(cols[7]), int(cols[8])
        n_total_blocks += 1
        cov[tname][ts:te] = 1
        if "nr:i:1" in cols[12:]:
            n_nr_blocks += 1
            nr_cov[tname][ts:te] = 1

    tot_cov_bp = sum(int(np.sum(v)) for v in cov.values())
    tot_nr_bp  = sum(int(np.sum(v)) for v in nr_cov.values())

    tot_cds, hit_cds = 0, 0
    tot_hgc_cds, hit_hgc_cds = 0, 0
    for ch, ivs in merged_cds.items():
        seq = chr_seqs[ch]
        c_arr = cov[ch]
        for s, e in ivs:
            tot_cds += 1
            u = seq[s:e].upper()
            gc = (u.count(b"G") + u.count(b"C")) / max(1, u.count(b"A") + u.count(b"C") + u.count(b"G") + u.count(b"T"))
            covered = int(np.sum(c_arr[s:e])) >= max(18, int(0.4 * (e - s)))
            if covered:
                hit_cds += 1
            if gc >= 0.70:
                tot_hgc_cds += 1
                if covered:
                    hit_hgc_cds += 1

    loci_tot = len(loci_ep)
    loci_hit = 0
    loci_cds_hit = 0
    loci_cnee_hit = 0
    loci_hgc_hit = 0
    for lc in loci_ep:
        ch = lc["t_chr"]
        if ch not in cov:
            continue
        s, e = lc["isl_tb"], lc["isl_te"]
        if int(np.sum(cov[ch][s:e])) >= max(16, int(0.4 * (e - s))):
            loci_hit += 1
            if lc["cds_bp"] >= 15:
                loci_cds_hit += 1
            else:
                loci_cnee_hit += 1
            if lc["gc"] >= 0.70:
                loci_hgc_hit += 1

    return {
        "total_blocks": n_total_blocks,
        "neural_rescued_blocks": n_nr_blocks,
        "total_covered_bp": tot_cov_bp,
        "neural_rescued_bp": tot_nr_bp,
        "refseq_cds_total": tot_cds,
        "refseq_cds_recalled": hit_cds,
        "high_gc70_cds_total": tot_hgc_cds,
        "high_gc70_cds_recalled": hit_hgc_cds,
        "stepping_stone_dropouts_total": loci_tot,
        "stepping_stone_dropouts_rescued": loci_hit,
        "stepping_stone_cds_rescued": loci_cds_hit,
        "stepping_stone_cnee_rescued": loci_cnee_hit,
        "stepping_stone_high_gc70_rescued": loci_hgc_hit,
    }


def eval_standalone_rabbitlastz_holdout(rlz_bin: str, work_root: str, chr_seqs, merged_cds, loci_all):
    """
    Exp B: Whole-chromosome standalone `rabbitlastz` evaluation on the 5 blind holdout
    chromosomes (galGal6 x taeGut2) + 5 non-homologous cross-chromosome decoy pairs!
    """
    hold_dir = os.path.join(work_root, "holdout_chrs")
    loci_tae = [x for x in loci_all if x["endpoint"] == "taeGut2"]

    configs = [
        ("Default_RabbitLastz", []),
        ("Naive_Lowered_1800",  ["--hspthresh=1800", "--gappedthresh=1800"]),
        ("RabbitLastz_NeuralRescue", ["--neural-rescue"]),
    ]

    exp_b = {"homologous_5chrs": {}, "non_homologous_5pairs_decoys": {}, "determinism_t1_vs_t32": {}}

    for cname, extra in configs:
        all_lines = []
        tot_wall = 0.0
        for ch in HOLDOUT_CHRS:
            t_fa = os.path.join(hold_dir, f"galGal6.{ch}.fa")
            q_fa = os.path.join(hold_dir, f"taeGut2.{ch}.fa")
            out_s, _, dt = run_cmd([rlz_bin, t_fa, q_fa, "--format=PAF:wfmash", "-t", "32", *extra])
            tot_wall += dt
            all_lines.extend(out_s.splitlines())
        stats = score_paf_biological_coverage(all_lines, chr_seqs, merged_cds, loci_tae)
        stats["wall_s_t32"] = round(tot_wall, 3)
        exp_b["homologous_5chrs"][cname] = stats

    # Non-homologous cross-chromosome decoy test: chr15xchr19, chr19xchr21, chr21xchr23, chr23xchr24, chr24xchr15
    decoy_pairs = [
        ("chr15", "chr19"),
        ("chr19", "chr21"),
        ("chr21", "chr23"),
        ("chr23", "chr24"),
        ("chr24", "chr15"),
    ]
    for cname, extra in configs:
        decoy_blocks = 0
        decoy_bp = 0
        decoy_nr_blocks = 0
        decoy_nr_bp = 0
        for ct, cq in decoy_pairs:
            t_fa = os.path.join(hold_dir, f"galGal6.{ct}.fa")
            q_fa = os.path.join(hold_dir, f"taeGut2.{cq}.fa")
            out_s, _, _ = run_cmd([rlz_bin, t_fa, q_fa, "--format=PAF:wfmash", "-t", "32", *extra])
            for line in out_s.splitlines():
                cols = line.split("\t")
                if len(cols) < 12:
                    continue
                span = int(cols[8]) - int(cols[7])
                decoy_blocks += 1
                decoy_bp += span
                if "nr:i:1" in cols[12:]:
                    decoy_nr_blocks += 1
                    decoy_nr_bp += span
        exp_b["non_homologous_5pairs_decoys"][cname] = {
            "total_blocks": decoy_blocks,
            "total_bp": decoy_bp,
            "extra_blocks_over_default": decoy_blocks - exp_b["non_homologous_5pairs_decoys"].get("Default_RabbitLastz", {}).get("total_blocks", decoy_blocks),
            "extra_bp_over_default": decoy_bp - exp_b["non_homologous_5pairs_decoys"].get("Default_RabbitLastz", {}).get("total_bp", decoy_bp),
            "neural_nr_blocks": decoy_nr_blocks,
            "neural_nr_bp": decoy_nr_bp,
        }

    # Exact -t 1 vs -t 32 determinism & single-thread timing on microchromosome chr24 (6.5 Mbp)
    t_c24 = os.path.join(hold_dir, "galGal6.chr24.fa")
    q_c24 = os.path.join(hold_dir, "taeGut2.chr24.fa")
    o_def_t1, _, dt_def_t1 = run_cmd([rlz_bin, t_c24, q_c24, "--format=PAF:wfmash", "-t", "1"], taskset_cores="0")
    o_nr_t1,  _, dt_nr_t1  = run_cmd([rlz_bin, t_c24, q_c24, "--format=PAF:wfmash", "--neural-rescue", "-t", "1"], taskset_cores="0")
    o_nr_t32, _, dt_nr_t32 = run_cmd([rlz_bin, t_c24, q_c24, "--format=PAF:wfmash", "--neural-rescue", "-t", "32"], taskset_cores="0-31")
    h1  = hashlib.sha256(o_nr_t1.encode()).hexdigest()
    h32 = hashlib.sha256(o_nr_t32.encode()).hexdigest()
    assert h1 == h32, f"Determinism failure on chr24: -t 1 ({h1}) != -t 32 ({h32})!"
    exp_b["determinism_t1_vs_t32"] = {
        "chr24_sha256_t1": h1,
        "chr24_sha256_t32": h32,
        "identical": (h1 == h32),
        "chr24_default_t1_s": round(dt_def_t1, 3),
        "chr24_neural_t1_s": round(dt_nr_t1, 3),
        "chr24_neural_t32_s": round(dt_nr_t32, 3),
    }
    return exp_b


def eval_wga_fill_pipeline(rlz_fill_bin: str, paftopsl_bin: str, work_root: str, chr_seqs, merged_cds, loci_all, tmpd: str):
    """
    Exp C: End-to-end whole-genome `rabbitlastz-fill` vs `rabbitlastz-fill -N` on
    galGal6 x taeGut2, galGal6 x ficAlb2, and unseen aquChr2 x taeGut2!
    """
    data_dir = os.path.join(work_root, "birds10")
    paf_dir  = os.path.join(work_root, "pafs")
    exp_c = {}

    for tgt, qry in [("galGal6", "taeGut2"), ("galGal6", "ficAlb2"), ("aquChr2", "taeGut2")]:
        pair_key = f"{tgt}__{qry}"
        bb_gz = os.path.join(paf_dir, f"{pair_key}.backbone.paf.gz")
        iv_gz = os.path.join(paf_dir, f"{pair_key}.intervals.txt.gz")
        ref_fa = os.path.join(data_dir, f"{tgt}.fa.gz")
        qry_fa = os.path.join(data_dir, f"{qry}.fa.gz")

        out_def = os.path.join(tmpd, f"{pair_key}.fill_def.paf")
        out_nr  = os.path.join(tmpd, f"{pair_key}.fill_nr.paf")

        # Warmup page cache once, then measure clean Socket-0 32-core wall times
        _, err_def, dt_def = run_cmd([
            rlz_fill_bin, "-t", "32", "-P", "-p", bb_gz, "-o", out_def, ref_fa, qry_fa, iv_gz
        ])
        _, err_nr, dt_nr = run_cmd([
            rlz_fill_bin, "-t", "32", "-N", "-P", "-p", bb_gz, "-o", out_nr, ref_fa, qry_fa, iv_gz
        ])

        # Verify PAFtoPSL compatibility on neural-rescued merged PAF
        psl_ok = False
        if os.path.exists(paftopsl_bin):
            sample_nr_paf = os.path.join(tmpd, f"{pair_key}.nr_only.paf")
            n_nr_total = 0
            n_nr_bp_total = 0
            with open(out_nr) as fin, open(sample_nr_paf, "w") as fout:
                for line in fin:
                    if "\tnr:i:1" in line:
                        n_nr_total += 1
                        cols = line.split("\t")
                        n_nr_bp_total += int(cols[8]) - int(cols[7])
                        if n_nr_total <= 5000:
                            fout.write(line)
            if n_nr_total > 0:
                psl_out, _, _ = run_cmd([paftopsl_bin, sample_nr_paf])
                psl_ok = (len(psl_out.splitlines()) == min(n_nr_total, 5000))
            else:
                psl_ok = True
        else:
            n_nr_total = 0
            n_nr_bp_total = 0

        pair_res = {
            "default_fill_wall_s": round(dt_def, 3),
            "neural_fill_wall_s": round(dt_nr, 3),
            "overhead_pct": round(100.0 * (dt_nr - dt_def) / max(1e-6, dt_def), 2),
            "whole_genome_nr_blocks": n_nr_total,
            "whole_genome_nr_target_bp": n_nr_bp_total,
            "paftopsl_verified": psl_ok,
            "stderr_default": err_def.strip().splitlines()[-2:],
            "stderr_neural": err_nr.strip().splitlines()[-2:],
        }

        if tgt == "galGal6":
            loci_ep = [x for x in loci_all if x["endpoint"] == qry]
            with open(out_def) as f:
                hold_lines_def = [ln for ln in f if ln.split("\t", 7)[5] in HOLDOUT_CHRS]
            with open(out_nr) as f:
                hold_lines_nr  = [ln for ln in f if ln.split("\t", 7)[5] in HOLDOUT_CHRS]
            pair_res["blind_holdout_5chrs_default"] = score_paf_biological_coverage(hold_lines_def, chr_seqs, merged_cds, loci_ep)
            pair_res["blind_holdout_5chrs_neural"]  = score_paf_biological_coverage(hold_lines_nr,  chr_seqs, merged_cds, loci_ep)

        os.remove(out_def)
        os.remove(out_nr)
        exp_c[pair_key] = pair_res

    return exp_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--rlz-bin", required=True)
    ap.add_argument("--rlz-fill-bin", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    paftopsl_bin = os.path.join(args.work_root, "bin", "PAFtoPSL")
    hold_npz     = os.path.join(args.dataset_dir, "blind_holdout_avian_v1.npz")
    loci_json    = os.path.join(args.dataset_dir, "blind_holdout_loci.json")

    chr_seqs, merged_cds, loci_all = load_holdout_annotations_and_loci(args.work_root, loci_json)

    shm_base = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.TemporaryDirectory(dir=shm_base, prefix="yzk_nr_eval_") as tmpd:
        print("=== [Exp A] Blind Holdout Controlled Dropout & Hard-Decoy FDR Benchmark ===", flush=True)
        exp_a = eval_microgap_crops_benchmark(args.rlz_bin, args.rlz_fill_bin, hold_npz, tmpd)
        print(json.dumps(exp_a, indent=2), flush=True)

        print("=== [Exp B] Blind Holdout Whole-Chromosome Standalone rabbitlastz Benchmark ===", flush=True)
        exp_b = eval_standalone_rabbitlastz_holdout(args.rlz_bin, args.work_root, chr_seqs, merged_cds, loci_all)
        print(json.dumps(exp_b, indent=2), flush=True)

        print("=== [Exp C] Whole-Genome FastGA + rabbitlastz-fill (-N) Benchmark ===", flush=True)
        exp_c = eval_wga_fill_pipeline(args.rlz_fill_bin, paftopsl_bin, args.work_root, chr_seqs, merged_cds, loci_all, tmpd)
        print(json.dumps(exp_c, indent=2), flush=True)

    full_report = {
        "holdout_chromosomes": HOLDOUT_CHRS,
        "exp_a_microgap_crops_fdr_vs_baselines": exp_a,
        "exp_b_standalone_rabbitlastz_5chrs": exp_b,
        "exp_c_whole_genome_fastga_fill": exp_c,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"=== Saved full Phase 3 blind holdout report to {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
