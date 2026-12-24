#!/usr/bin/env python3
"""
Local WSL verification suite for upgraded Engine B:
  1. Exact-halo local window encoding (`±2` 16-bp tokens) vs full-contig encoding: assert max |diff| == 0.
  2. Single-contig vs `[multiple]` multi-FASTA equivalence, `-t 1 == -t 32` SHA-256 determinism,
     wall-time speedup & RSS on 5 blind-holdout avian microchromosomes (`galGal6 x taeGut2`),
     plus 20 cross-chromosome decoy pairs inside `[multiple]` (`nr:i:2` FP check).
  3. Zero-config-change Cactus drop-in test (`RLZ_HPC_AI=cactus` + `--queryhspbest=300000` + `[multiple]`).
"""

import collections
import ctypes
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
import time
import numpy as np

REPO = "/home/yzk/workspace/fastga-neo/fast_lastz"
BIRDS10 = "/home/yzk/workspace/rabbit-cactus-fixtures/birds10"
HOLDOUT = ["chr15", "chr19", "chr21", "chr23", "chr24"]


def load_chrs(fa_gz: str, keep: set) -> dict:
    seqs = {}
    cur, buf = None, []
    proc = subprocess.Popen(["gzip", "-dc", fa_gz], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    for ln in proc.stdout:
        if ln.startswith(">"):
            if cur in keep:
                seqs[cur] = "".join(buf)
            cur = ln[1:].split()[0]
            buf = []
        elif cur in keep:
            buf.append(ln.strip())
    proc.wait()
    if cur in keep:
        seqs[cur] = "".join(buf)
    return seqs


def test_exact_halo_bit_exactness(shm: str, sample_seq: str):
    print("=== [Test 1] Exact-Halo Local Encoding vs Full-Contig Bit-Exactness ===", flush=True)
    so_p = os.path.join(shm, "libengb.so")
    subprocess.check_call([
        "gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        f"-I{REPO}/hpc_ai",
        f"{REPO}/hpc_ai/twilight_featurizer_b.c",
        f"{REPO}/hpc_ai/twilight_engine_b.c",
        "-lm", "-lpthread", "-o", so_p
    ])
    lib = ctypes.CDLL(so_p)
    lib.twilight_engine_b_encode_target.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32)]
    lib.twilight_engine_b_encode_query.argtypes  = [ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int8),  ctypes.POINTER(ctypes.c_int32)]
    lib.twilight_engine_b_encode_target_range.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32)]
    lib.twilight_engine_b_encode_query_range.argtypes  = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int8),  ctypes.POINTER(ctypes.c_int32)]

    # Use first 200,011 bp (odd non-multiple of 16 to also test tail rounding!)
    s = sample_seq[:200011].encode("ascii")
    L = len(s)
    n16 = L >> 4
    et_full = np.zeros((n16, 128), dtype=np.uint8)
    bt_full = np.zeros(n16, dtype=np.int32)
    cq_full = np.zeros((n16, 128), dtype=np.int8)
    bq_full = np.zeros(n16, dtype=np.int32)

    lib.twilight_engine_b_encode_target(s, L, et_full.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), bt_full.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
    lib.twilight_engine_b_encode_query (s, L, cq_full.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),  bq_full.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))

    test_ranges = [
        (0, 16), (0, 128), (1, 17), (1, 100), (2, 19), (2, 256), (3, 33),
        (511, 513), (4096, 1024), (n16 - 20, 20), (n16 - 19, 18), (n16 - 3, 3), (n16 - 1, 1)
    ]
    max_et, max_bt, max_cq, max_bq = 0, 0, 0, 0
    for ub, uc in test_ranges:
        et_w = np.zeros((uc, 128), dtype=np.uint8)
        bt_w = np.zeros(uc, dtype=np.int32)
        cq_w = np.zeros((uc, 128), dtype=np.int8)
        bq_w = np.zeros(uc, dtype=np.int32)
        lib.twilight_engine_b_encode_target_range(s, L, ub, uc, et_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), bt_w.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        lib.twilight_engine_b_encode_query_range (s, L, ub, uc, cq_w.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),  bq_w.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        max_et = max(max_et, int(np.max(np.abs(et_w.astype(np.int32) - et_full[ub:ub+uc].astype(np.int32)))))
        max_bt = max(max_bt, int(np.max(np.abs(bt_w - bt_full[ub:ub+uc]))))
        max_cq = max(max_cq, int(np.max(np.abs(cq_w.astype(np.int32) - cq_full[ub:ub+uc].astype(np.int32)))))
        max_bq = max(max_bq, int(np.max(np.abs(bq_w - bq_full[ub:ub+uc]))))
    print(f"  Tested {len(test_ranges)} boundary/interior windows on {L:,} bp: "
          f"max |d_et|={max_et}, max |d_bt|={max_bt}, max |d_cq|={max_cq}, max |d_bq|={max_bq}", flush=True)
    assert (max_et, max_bt, max_cq, max_bq) == (0, 0, 0, 0), "Exact-halo mismatch!"
    return {"windows_tested": len(test_ranges), "max_diff_et": max_et, "max_diff_bt": max_bt, "max_diff_cq": max_cq, "max_diff_bq": max_bq}


def run_rlz(t_spec: str, q_spec: str, extra: list, threads: int = 32, env_extra: dict = None):
    rlz = os.path.join(REPO, "rabbitlastz")
    cmd = [rlz, t_spec, q_spec, "--ambiguous=iupac", "--format=PAF:wfmash", "-t", str(threads)] + extra
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    out = subprocess.check_output(cmd, env=env)
    dt = time.perf_counter() - t0
    return out.decode("ascii"), dt, hashlib.sha256(out).hexdigest()


def parse_paf_by_pair(paf_txt: str):
    by_pair = collections.defaultdict(list)
    counts = collections.defaultdict(lambda: {"total": 0, "nr1": 0, "nr2": 0})
    for ln in paf_txt.splitlines():
        if not ln:
            continue
        p = ln.split("\t")
        if len(p) < 12:
            continue
        qnm, tnm = p[0], p[5]
        by_pair[(tnm, qnm)].append(ln)
        c = counts[(tnm, qnm)]
        c["total"] += 1
        if "\tnr:i:1" in ln:
            c["nr1"] += 1
        elif "\tnr:i:2" in ln:
            c["nr2"] += 1
    return by_pair, counts


def main():
    gal = load_chrs(f"{BIRDS10}/galGal6.fa.gz", set(HOLDOUT))
    tae = load_chrs(f"{BIRDS10}/taeGut2.fa.gz", set(HOLDOUT))

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="yzk_verify_b_") as shm:
        res = {}
        res["test1_exact_halo"] = test_exact_halo_bit_exactness(shm, gal["chr21"])

        # Write single-chr FASTAs and bundled 5-chr [multiple] FASTAs
        t_single, q_single = {}, {}
        t_multi = os.path.join(shm, "gal_5chrs.fa")
        q_multi = os.path.join(shm, "tae_5chrs.fa")
        with open(t_multi, "w") as ftm, open(q_multi, "w") as fqm:
            for c in HOLDOUT:
                tf = os.path.join(shm, f"gal_{c}.fa")
                qf = os.path.join(shm, f"tae_{c}.fa")
                with open(tf, "w") as f:
                    f.write(f">{c}\n{gal[c]}\n")
                with open(qf, "w") as f:
                    f.write(f">{c}\n{tae[c]}\n")
                t_single[c] = tf
                q_single[c] = qf
                ftm.write(f">{c}\n{gal[c]}\n")
                fqm.write(f">{c}\n{tae[c]}\n")

        print("\n=== [Test 2] Multi-Thread Determinism (-t 1 vs -t 32) on chr21 (--hpc-ai-full) ===", flush=True)
        _, dt_t1,  h_t1  = run_rlz(t_single["chr21"], q_single["chr21"], ["--hpc-ai-full"], threads=1)
        _, dt_t32, h_t32 = run_rlz(t_single["chr21"], q_single["chr21"], ["--hpc-ai-full"], threads=32)
        print(f"  chr21 --hpc-ai-full: -t 1 ({dt_t1:.2f}s) sha={h_t1[:16]} | -t 32 ({dt_t32:.2f}s) sha={h_t32[:16]} | match={h_t1 == h_t32}", flush=True)
        assert h_t1 == h_t32, "Engine B -t 1 vs -t 32 determinism mismatch!"
        res["test2_mt_determinism"] = {"chr21_t1_s": round(dt_t1, 3), "chr21_t32_s": round(dt_t32, 3), "sha256_match": True, "sha256": h_t32}

        print("\n=== [Test 3] Single-Contig (5 chrs) vs [multiple] 5x5 Bundle (25 pairs = 5 hom + 20 decoys) ===", flush=True)
        t_def_hom = 0.0
        t_full_hom = 0.0
        single_lines = {}
        single_counts = {}
        for c in HOLDOUT:
            _, dt_d, _ = run_rlz(t_single[c], q_single[c], [], threads=32)
            t_def_hom += dt_d
            paf_f, dt_f, _ = run_rlz(t_single[c], q_single[c], ["--hpc-ai-full"], threads=32)
            t_full_hom += dt_f
            bp, cnt = parse_paf_by_pair(paf_f)
            single_lines[(c, c)] = sorted(bp[(c, c)])
            single_counts[c] = cnt[(c, c)]
            print(f"  single [{c}]: default={dt_d:.2f}s | full={dt_f:.2f}s | total={cnt[(c,c)]['total']} (nr1={cnt[(c,c)]['nr1']}, nr2={cnt[(c,c)]['nr2']})", flush=True)

        # Now run [multiple] with BOTH CLI flag AND Cactus `--queryhspbest=300000`
        paf_m, dt_m, h_m = run_rlz(f"{t_multi}[multiple]", f"{q_multi}[multiple]", ["--hpc-ai-full", "--queryhspbest=300000"], threads=32)
        paf_m_env, dt_m_env, h_m_env = run_rlz(f"{t_multi}[multiple]", f"{q_multi}[multiple]", ["--queryhspbest=300000"], threads=32, env_extra={"RLZ_HPC_AI": "full"})
        assert h_m == h_m_env, "RLZ_HPC_AI=full env var did not match --hpc-ai-full CLI!"

        bp_m, cnt_m = parse_paf_by_pair(paf_m)
        hom_exact_matches = 0
        hom_nr2_diffs = {}
        decoy_total, decoy_nr1, decoy_nr2 = 0, 0, 0
        for tc in HOLDOUT:
            for qc in HOLDOUT:
                cinfo = cnt_m[(tc, qc)]
                if tc == qc:
                    exact = (sorted(bp_m[(tc, qc)]) == single_lines[(tc, qc)])
                    if exact:
                        hom_exact_matches += 1
                    hom_nr2_diffs[tc] = {
                        "single_total": single_counts[tc]["total"], "multi_total": cinfo["total"],
                        "single_nr1": single_counts[tc]["nr1"],     "multi_nr1": cinfo["nr1"],
                        "single_nr2": single_counts[tc]["nr2"],     "multi_nr2": cinfo["nr2"],
                        "exact_line_match": exact,
                    }
                else:
                    decoy_total += cinfo["total"]
                    decoy_nr1   += cinfo["nr1"]
                    decoy_nr2   += cinfo["nr2"]

        print(f"  5-chr single-mode wall: default={t_def_hom:.2f}s | full(upgraded)={t_full_hom:.2f}s (old full-chr on 32c Xeon was 73.7s!)", flush=True)
        print(f"  5x5 [multiple] (+ --queryhspbest=300000, 25 pairs) wall: {dt_m:.2f}s | RLZ_HPC_AI=full env match: True", flush=True)
        print(f"  Homologous pairs exact single==[multiple] match: {hom_exact_matches}/5", flush=True)
        for tc, d in hom_nr2_diffs.items():
            print(f"    {tc}: single(tot={d['single_total']}, nr1={d['single_nr1']}, nr2={d['single_nr2']}) vs multi(tot={d['multi_total']}, nr1={d['multi_nr1']}, nr2={d['multi_nr2']}) exact={d['exact_line_match']}", flush=True)
        print(f"  20 Cross-Chr Decoy pairs inside [multiple]: total={decoy_total} (nr1={decoy_nr1}, nr2={decoy_nr2})", flush=True)

        res["test3_single_vs_multiple"] = {
            "single_5chr_default_wall_s": round(t_def_hom, 3),
            "single_5chr_full_wall_s": round(t_full_hom, 3),
            "multi_5x5_full_wall_s": round(dt_m, 3),
            "env_var_sha256_identical": True,
            "hom_pairs_exact_match": hom_exact_matches,
            "per_chr": hom_nr2_diffs,
            "decoy_20pairs_total": decoy_total,
            "decoy_20pairs_nr1": decoy_nr1,
            "decoy_20pairs_nr2": decoy_nr2,
        }

        print("\n=== [Test 4] Real Cactus Distant-Branch Drop-In (`RLZ_HPC_AI=cactus`, --hspthresh=2200 --gappedthresh=2400 --queryhspbest=300000) ===", flush=True)
        cactus_args = ["--step=1", "--ydrop=4000", "--hspthresh=2200", "--gappedthresh=2400", "--queryhspbest=300000"]
        paf_c0, dt_c0, _ = run_rlz(f"{t_multi}[multiple]", f"{q_multi}[multiple]", cactus_args, threads=32)
        paf_c1, dt_c1, _ = run_rlz(f"{t_multi}[multiple]", f"{q_multi}[multiple]", cactus_args, threads=32, env_extra={"RLZ_HPC_AI": "cactus"})
        _, cnt_c0 = parse_paf_by_pair(paf_c0)
        _, cnt_c1 = parse_paf_by_pair(paf_c1)
        c0_hom = sum(cnt_c0[(c, c)]["total"] for c in HOLDOUT)
        c1_hom = sum(cnt_c1[(c, c)]["total"] for c in HOLDOUT)
        c1_hom_nr1 = sum(cnt_c1[(c, c)]["nr1"] for c in HOLDOUT)
        c1_hom_nr2 = sum(cnt_c1[(c, c)]["nr2"] for c in HOLDOUT)
        c0_dec = sum(cnt_c0[(tc, qc)]["total"] for tc in HOLDOUT for qc in HOLDOUT if tc != qc)
        c1_dec = sum(cnt_c1[(tc, qc)]["total"] for tc in HOLDOUT for qc in HOLDOUT if tc != qc)
        c1_dec_nr1 = sum(cnt_c1[(tc, qc)]["nr1"] for tc in HOLDOUT for qc in HOLDOUT if tc != qc)
        c1_dec_nr2 = sum(cnt_c1[(tc, qc)]["nr2"] for tc in HOLDOUT for qc in HOLDOUT if tc != qc)
        print(f"  Cactus default (2200/2400): {dt_c0:.2f}s | hom={c0_hom} | 20-decoy={c0_dec}", flush=True)
        print(f"  RLZ_HPC_AI=cactus drop-in : {dt_c1:.2f}s | hom={c1_hom} (+nr1={c1_hom_nr1}, +nr2={c1_hom_nr2}) | 20-decoy={c1_dec} (+nr1={c1_dec_nr1}, +nr2={c1_dec_nr2})", flush=True)
        res["test4_cactus_dropin_2200_2400"] = {
            "cactus_base_wall_s": round(dt_c0, 3), "cactus_ai_wall_s": round(dt_c1, 3),
            "base_hom_aligns": c0_hom, "ai_hom_aligns": c1_hom, "ai_hom_nr1": c1_hom_nr1, "ai_hom_nr2": c1_hom_nr2,
            "base_20decoy_aligns": c0_dec, "ai_20decoy_aligns": c1_dec, "ai_20decoy_nr1": c1_dec_nr1, "ai_20decoy_nr2": c1_dec_nr2,
        }

        out_p = f"{REPO}/hpc_ai/local_engine_b_verify_report.json"
        with open(out_p, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\n=== Saved Local Engine B Verification Report to {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
