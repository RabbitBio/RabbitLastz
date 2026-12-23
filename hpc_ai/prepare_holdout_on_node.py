#!/usr/bin/env python3
"""
Builds the exact 4-path phylogenetic stepping-stone consensus (`galGal6 -> aquChr2/falPer1 -> melUnd1/geoFor1 -> taeGut2`)
and frozen blind-holdout `.npz` bundles for the 5 blind-holdout microchromosomes (`chr15, chr19, chr21, chr23, chr24`)
using 100% pure classical `LASTZ-3000` (zero neural circularity!), then invokes `eval_step1_standalone.py`.
"""

import collections
import concurrent.futures
import ctypes
import gzip
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

HOLDOUT_CHRS = ["chr15", "chr19", "chr21", "chr23", "chr24"]
COMP_TABLE = str.maketrans("ACGTacgtNnRrYySsWwKkMmBbDdHhVv", "TGCAtgcaNnYyRrSsWwMmKkVvHhDdBb")


def extract_homologous_scaffolds(rlz_bin: str, anchor_fa: str, full_fa_gz: str, out_sub_fa: str, shm_dir: str, tag: str):
    """
    Uses pure classical ungapped LASTZ (`--nogapped --hspthresh=6500`) against `anchor_fa[multiple]`
    to select all scaffolds in `full_fa_gz` carrying >= 1,500 bp of high-confidence synteny to the 5 holdout chrs.
    """
    t0 = time.time()
    tmp_full = os.path.join(shm_dir, f"{tag}_full.fa")
    subprocess.check_call(f"gzip -dc {full_fa_gz} > {tmp_full}", shell=True)

    cmd = [
        "taskset", "-c", "36-67", rlz_bin,
        f"{anchor_fa}[multiple]", f"{tmp_full}[multiple]",
        "--ambiguous=iupac", "--notransition", "--step=20", "--nogapped", "--hspthresh=5000", "--format=PAF:wfmash", "-t", "32"
    ]
    out = subprocess.check_output(cmd, text=True)
    hit_bp = collections.Counter()
    scaf_len = {}
    for ln in out.splitlines():
        p = ln.split("\t")
        if len(p) >= 9:
            hit_bp[p[0]] += (int(p[3]) - int(p[2]))
            scaf_len[p[0]] = int(p[1])

    keep = {sc for sc, bp in hit_bp.items() if bp >= 10000 and bp >= int(0.012 * scaf_len.get(sc, 1))}
    kept_bp = 0
    kept_n = 0
    with open(tmp_full, "r") as fin, open(out_sub_fa, "w") as fout:
        on = False
        for ln in fin:
            if ln.startswith(">"):
                nm = ln[1:].split()[0]
                on = (nm in keep)
                if on:
                    kept_n += 1
                    fout.write(f">{nm}\n")
            elif on:
                kept_bp += len(ln.strip())
                fout.write(ln)
    os.remove(tmp_full)
    print(f"  [{tag}] Selected {kept_n} homologous scaffolds ({kept_bp:,} bp) in {time.time()-t0:.1f}s", flush=True)


def run_gapped_bridge_paf_gz(rlz_bin: str, t_fa: str, q_fa: str, out_paf_gz: str):
    t0 = time.time()
    cmd = f"taskset -c 36-67 {rlz_bin} '{t_fa}[multiple]' '{q_fa}[multiple]' --ambiguous=iupac --format=PAF:wfmash -t 32 | gzip -n -1 > {out_paf_gz}"
    subprocess.check_call(cmd, shell=True)
    print(f"  Built classical bridge {os.path.basename(out_paf_gz)} in {time.time()-t0:.1f}s", flush=True)


def main():
    bw = "/home/user_home/yzk/neural_rescue_train/hpc_ai/bench_work"
    repo = os.path.join(bw, "repo")
    sys.path.insert(0, os.path.join(repo, "hpc_ai"))
    import mine_twilight_dataset as mtd

    os.makedirs(os.path.join(bw, "birds10"), exist_ok=True)
    os.makedirs(os.path.join(bw, "pafs"), exist_ok=True)
    os.makedirs(os.path.join(bw, "dataset_a"), exist_ok=True)
    os.makedirs(os.path.join(bw, "dataset_b"), exist_ok=True)
    if not os.path.exists(os.path.join(bw, "ext_birds3")):
        os.symlink(os.path.join(bw, "ext_birds"), os.path.join(bw, "ext_birds3"))

    print("=== [1/4] Building rabbitlastz on Xeon Platinum 8373C ===", flush=True)
    subprocess.check_call(["make", "-C", repo, "clean"], stdout=subprocess.DEVNULL)
    subprocess.check_call(["make", "-C", repo, "-j16", "rabbitlastz"], stdout=subprocess.DEVNULL)
    rlz = os.path.join(repo, "rabbitlastz")

    gal_fa = os.path.join(bw, "galGal6_holdout5.fa")
    tae_fa = os.path.join(bw, "taeGut2_holdout5.fa")
    subprocess.check_call(f"gzip -n -1 -c {gal_fa} > {bw}/birds10/galGal6.fa.gz", shell=True)
    subprocess.check_call(f"gzip -n -1 -c {tae_fa} > {bw}/birds10/taeGut2.fa.gz", shell=True)

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="yzk_prep_ho_") as shm:
        print("=== [2/4] Extracting Homologous Bridge Scaffolds & Building 8 Classical Stepping-Stone PAFs ===", flush=True)
        sub_fas = {}
        for sp, anchor in [("aquChr2", gal_fa), ("falPer1", gal_fa), ("melUnd1", tae_fa), ("geoFor1", tae_fa)]:
            sfa = os.path.join(shm, f"{sp}_sub.fa")
            extract_homologous_scaffolds(rlz, anchor, os.path.join(bw, f"{sp}.fa.gz"), sfa, shm, sp)
            subprocess.check_call(f"gzip -n -1 -c {sfa} > {bw}/birds10/{sp}.fa.gz", shell=True)
            sub_fas[sp] = sfa

        hops = [
            (gal_fa, sub_fas["aquChr2"], "galGal6__aquChr2.bridge.paf.gz"),
            (gal_fa, sub_fas["falPer1"], "galGal6__falPer1.bridge.paf.gz"),
            (sub_fas["aquChr2"], sub_fas["melUnd1"], "aquChr2__melUnd1.bridge.paf.gz"),
            (sub_fas["aquChr2"], sub_fas["geoFor1"], "aquChr2__geoFor1.bridge.paf.gz"),
            (sub_fas["falPer1"], sub_fas["melUnd1"], "falPer1__melUnd1.bridge.paf.gz"),
            (sub_fas["falPer1"], sub_fas["geoFor1"], "falPer1__geoFor1.bridge.paf.gz"),
            (sub_fas["melUnd1"], tae_fa, "melUnd1__taeGut2.bridge.paf.gz"),
            (sub_fas["geoFor1"], tae_fa, "geoFor1__taeGut2.bridge.paf.gz"),
        ]
        for tf, qf, pnm in hops:
            run_gapped_bridge_paf_gz(rlz, tf, qf, os.path.join(bw, "pafs", pnm))

        print("=== [3/4] Projecting 4-Path Consensus & Building Blind-Holdout Feature Bundles ===", flush=True)
        clib, flib = mtd.compile_helpers(os.path.join(repo, "hpc_ai/twilight_featurizer.c"), shm)
        gal = mtd.GenomeIndex(f"{bw}/birds10/galGal6.fa.gz", keep_seqs=set(HOLDOUT_CHRS))
        tae = mtd.GenomeIndex(f"{bw}/birds10/taeGut2.fa.gz", keep_seqs=set(HOLDOUT_CHRS))
        tae_rc = {c: s.translate(COMP_TABLE)[::-1] for c, s in tae.seqs.items()}

        cons_map = mtd.build_4path_consensus_gal_to_tae(bw, os.path.join(bw, "dataset_a"), gal, tae, clib)
        cds_mask = mtd.build_gal_cds_mask(f"{bw}/annotations/galGal6.ncbiRefSeq.txt.gz", gal)

        # Build twilight_blind_holdout_v1.npz (for 2048-HSP 4-ISA bit-exactness verification)
        s_seqs, s_ctxs, s_lbls, s_ntypes, s_metas = [], [], [], [], []
        for c in HOLDOUT_CHRS:
            t_seq, q_seq, q_rc = gal.seqs[c], tae.seqs[c], tae_rc[c]
            ph, mh = mtd.run_ungapped_lastz(rlz, t_seq, q_seq, shm, f"ho_{c}", threads=32)
            res = mtd.extract_and_label_pair(
                flib, t_seq, q_seq, q_rc, ph, mh, True,
                gal.offs[gal.name_to_id[c]], tae.offs[tae.name_to_id[c]], len(q_seq),
                cons_map, cds_mask
            )
            if res is not None:
                s_seqs.append(res[0]); s_ctxs.append(res[1]); s_lbls.append(res[2])
                s_ntypes.append(res[3]); s_metas.append(res[4])
        np.savez_compressed(
            os.path.join(bw, "dataset_a/twilight_blind_holdout_v1.npz"),
            ho_seq=np.concatenate(s_seqs), ho_ctx=np.concatenate(s_ctxs),
            ho_lbl=np.concatenate(s_lbls), ho_ntp=np.concatenate(s_ntypes), ho_meta=np.concatenate(s_metas),
        )

        # Build engine_b_blind_holdout_v1.npz (for Part 3 0-seed Holdout evaluation)
        so_b = os.path.join(shm, "libfeat_b.so")
        subprocess.check_call(["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
                               "-shared", "-fPIC", f"-I{repo}/hpc_ai", f"{repo}/hpc_ai/twilight_featurizer_b.c", "-lm", "-o", so_b])
        flib_b = ctypes.CDLL(so_b)
        flib_b.twilight_extract_seq4_u8.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8)]
        flib_b.twilight_extract_seq4_u8.restype = ctypes.c_uint32

        def enc256(s256):
            x4 = np.zeros((64, 64), dtype=np.uint8); rp = np.zeros(16, dtype=np.uint8)
            flib_b.twilight_extract_seq4_u8(s256.encode("ascii"), 256, x4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), rp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            return x4, rp

        def gc_pct(s):
            u = s.upper(); gc = u.count("G") + u.count("C"); tot = gc + u.count("A") + u.count("T")
            return int(round(100.0 * gc / tot)) if tot > 16 else 0

        rng = np.random.default_rng(20261224)
        pt, pq, prt, prq, pm, nt, nq, nrt, nrq, nm = [], [], [], [], [], [], [], [], [], []
        for ci, c in enumerate(HOLDOUT_CHRS):
            gs, ts, trc = gal.seqs[c], tae.seqs[c], tae_rc[c]
            goff, toff, tlen = gal.offs[gal.name_to_id[c]], tae.offs[tae.name_to_id[c]], len(ts)
            # Get hspthresh=1650 coverage to mark true 0-seed windows
            tf = os.path.join(shm, f"b_{c}_t.fa"); qf = os.path.join(shm, f"b_{c}_q.fa")
            with open(tf, "w") as f: f.write(f">T\n{gs}\n")
            with open(qf, "w") as f: f.write(f">Q\n{ts}\n")
            out = subprocess.check_output(["taskset", "-c", "36-67", rlz, tf, qf, "--ambiguous=iupac", "--nogapped", "--hspthresh=1650", "--format=PAF:wfmash", "-t", "32"], text=True)
            os.remove(tf); os.remove(qf)
            hcov = np.zeros(len(gs), dtype=np.uint8)
            for ln in out.splitlines():
                p = ln.split("\t")
                if len(p) >= 9: hcov[int(p[7]):int(p[8])] = 1
            ccons = cons_map[goff : goff + len(gs)]
            ccds  = cds_mask[goff : goff + len(gs)]

            dec_s = tae.seqs[HOLDOUT_CHRS[(ci + 1) % len(HOLDOUT_CHRS)]]
            gcb = {b: [] for b in range(21)}
            for dq in range(128, len(dec_s) - 256, 256):
                sd = dec_s[dq : dq + 256]
                if "N" not in sd and "n" not in sd:
                    gb = min(20, gc_pct(sd) // 5)
                    if len(gcb[gb]) < 800: gcb[gb].append(dq)

            c_zcds, c_znc = [], []
            for mt in range(160, len(gs) - 160, 64):
                sl = ccons[mt - 48 : mt + 48]
                vm = sl >= 0
                if int(np.sum(vm)) < 56: continue
                cv = sl[48] if sl[48] >= 0 else sl[vm][len(sl[vm]) // 2]
                qg, sb = int(cv >> 1), int(cv & 1)
                if not (toff + 160 <= qg < toff + tlen - 160): continue
                mq = (qg - toff) if sb == 0 else (tlen - 1 - (qg - toff))
                if mq < 140 or mq + 140 >= tlen: continue
                isz = (int(np.sum(hcov[mt - 40 : mt + 40])) == 0)
                isc = (int(np.sum(ccds[mt - 32 : mt + 32])) >= 18)
                if isz and isc: c_zcds.append((mt, mq, sb, 1, 1))
                elif isz:       c_znc.append((mt, mq, sb, 1, 0))
            rng.shuffle(c_znc)
            for (mt, mq, sb, isz, isc) in (c_zcds + c_znc[:1200]):
                wt = gs[mt - 128 : mt + 128]
                wq = (ts if sb == 0 else trc)[mq - 128 : mq + 128]
                if len(wt) != 256 or len(wq) != 256 or "N" in wt or "N" in wq: continue
                xt, rt = enc256(wt); xq, rq = enc256(wq)
                gp = gc_pct(wt[64:192])
                pt.append(xt); pq.append(xq); prt.append(rt); prq.append(rq); pm.append((isz, isc, gp))
                cb = gcb.get(min(20, gp // 5), []) or gcb.get(10, [])
                if cb:
                    dq0 = int(cb[rng.integers(0, len(cb))])
                    xd, rd = enc256(dec_s[dq0 : dq0 + 256])
                    nt.append(xt); nq.append(xd); nrt.append(rt); nrq.append(rd); nm.append((0, isc, gp))

        np.savez_compressed(
            os.path.join(bw, "dataset_b/engine_b_blind_holdout_v1.npz"),
            ho_pt=np.stack(pt), ho_pq=np.stack(pq), ho_prt=np.stack(prt), ho_prq=np.stack(prq), ho_pm=np.array(pm, dtype=np.int32),
            ho_nt=np.stack(nt), ho_nq=np.stack(nq), ho_nrt=np.stack(nrt), ho_nrq=np.stack(nrq), ho_nm=np.array(nm, dtype=np.int32),
        )

    print("=== [4/4] Running Full 5-Method Standalone RabbitLastz Evaluation ===", flush=True)
    subprocess.check_call([
        sys.executable, "-u", os.path.join(repo, "hpc_ai/eval_step1_standalone.py"),
        "--work-root", bw,
        "--repo-dir", repo,
        "--dataset-dir", os.path.join(bw, "dataset_a"),
        "--out-json", os.path.join(bw, "hpc_ai_standalone_eval_report.json"),
    ])


if __name__ == "__main__":
    main()
