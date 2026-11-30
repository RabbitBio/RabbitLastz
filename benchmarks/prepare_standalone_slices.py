#!/usr/bin/env python3
"""Deterministically extract all standalone benchmark slices used in Table 1 and Table S2.

Usage:
    python3 benchmarks/prepare_standalone_slices.py --genomes-dir /path/to/genomes --out-dir /path/to/slices

Expected assemblies in --genomes-dir (plain .fa/.fna or .gz):
  - hg38.fa[.gz]            (UCSC GRCh38/hg38, RepeatMasker soft-masked)
  - mm39.fa[.gz]            (UCSC GRCm39/mm39, RepeatMasker soft-masked)
  - melGal5.fa[.gz]         (UCSC Turkey_5.0/melGal5, RepeatMasker soft-masked)
  - galGal6.fa[.gz]         (UCSC GRCg6a/galGal6, RepeatMasker soft-masked)
  - sorghum_v3.fna[.gz]     (NCBI RefSeq GCF_000003195.3, Sorghum_bicolor_NCBIv3)
  - rice_irgsp1.fna[.gz]    (NCBI RefSeq GCF_001433935.1, IRGSP-1.0)
  - dm6.fa[.gz]             (UCSC BDGP Release 6 / dm6, RepeatMasker soft-masked)
  - dyak_v2.fna[.gz]        (NCBI RefSeq GCF_016746365.2, Prin_Dyak_Tai18E2_2.1)

Exact 0-based half-open slice coordinates produced:
  - hg38_20m.fa:        hg38 chr20[11396325 : 31396325] (centered on top FastGA syntenic anchor)
  - hg38_10m.fa:        hg38 chr20[16396325 : 26396325]
  - mm39_20m.fa:        mm39 chr2[136926150 : 156926150]
  - mm39_10m.fa:        mm39 chr2[141926150 : 151926150]
  - sorghum_20m.fa:     NC_012870.2[0 : 20000000]  (sorghum_5m.fa: [0 : 5000000])
  - rice_20m.fa:        NC_029258.1[0 : 20000000]  (rice_5m.fa:    [0 : 5000000])
  - dm6_chr2L.fa:       chr2L[0 : 23513712] (full; dm6_5m_multi.fa: 10 x 500 kbp of [0 : 5000000])
  - dyak_chr2L.fa:      NC_052527.2[0 : 31144752] (full; dyak_5m.fa: [0 : 5000000])
  - melGal5_10m.fa:     chr1[5000000 : 15000000]   (melGal5_5m_multi.fa: 10 x 500 kbp of [5000000 : 10000000])
  - galGal6_10m.fa:     chr1[5000000 : 15000000]   (galGal6_5m.fa: [5000000 : 10000000])
  - mg0_5m.fa(.gz):     melGal5 chr1[0 : 5000000]  (mg0_15m.fa: [0 : 15000000])
  - gg0_5m.fa(.gz):     galGal6 chr1[0 : 5000000]  (gg0_15m.fa: [0 : 15000000])
"""

import argparse
import gzip
from pathlib import Path


def resolve_assembly(gdir: Path, candidates):
    for name in candidates:
        p = gdir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find any of {candidates} under {gdir}")


def open_fa(path: Path):
    return gzip.open(path, "rt") if path.name.endswith(".gz") else open(path, "r")


def extract_seq(path: Path, want_prefix: str, max_len=None, start: int = 0) -> str:
    chunks = []
    cur_len = 0
    found = False
    with open_fa(path) as f:
        for line in f:
            if line.startswith(">"):
                if found:
                    break
                tok = line[1:].strip().split()[0]
                if want_prefix == "__FIRST__" or tok == want_prefix or tok.startswith(want_prefix):
                    found = True
            elif found:
                s = line.strip()
                if not s:
                    continue
                end_pos = cur_len + len(s)
                if end_pos > start:
                    b = max(0, start - cur_len)
                    e = len(s) if max_len is None else min(len(s), start + max_len - cur_len)
                    if e > b:
                        chunks.append(s[b:e])
                cur_len = end_pos
                if max_len is not None and cur_len >= start + max_len:
                    break
    if not found:
        raise ValueError(f"Sequence '{want_prefix}' not found in {path}")
    return "".join(chunks)


def write_fa(out_path: Path, name: str, seq: str, width: int = 80):
    with open(out_path, "w") as out:
        out.write(f">{name}\n")
        for i in range(0, len(seq), width):
            out.write(seq[i : i + width] + "\n")


def write_multi_fa(out_path: Path, prefix: str, seq: str, chunk_sz: int = 500_000):
    with open(out_path, "w") as out:
        idx = 0
        for off in range(0, len(seq), chunk_sz):
            sub = seq[off : off + chunk_sz]
            if not sub:
                break
            idx += 1
            out.write(f">{prefix}_part{idx}\n")
            for i in range(0, len(sub), 80):
                out.write(sub[i : i + 80] + "\n")


def write_gz_copy(src_fa: Path):
    with open(src_fa, "rb") as src, gzip.open(str(src_fa) + ".gz", "wb") as dst:
        dst.write(src.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genomes-dir", type=Path, required=True, help="Directory containing input FASTA(.gz) assemblies")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for extracted benchmark slices")
    args = ap.parse_args()

    gdir = args.genomes_dir
    sdir = args.out_dir
    sdir.mkdir(parents=True, exist_ok=True)

    # 1. Mammal (hg38 chr20 [11,396,325 : 31,396,325] x mm39 chr2 [136,926,150 : 156,926,150])
    hg38_p = resolve_assembly(gdir, ["hg38.fa", "hg38.fa.gz"])
    mm39_p = resolve_assembly(gdir, ["mm39.fa.gz", "mm39.fa"])
    hg20 = extract_seq(hg38_p, "chr20", max_len=20_000_000, start=11_396_325)
    mm20 = extract_seq(mm39_p, "chr2", max_len=20_000_000, start=136_926_150)
    write_fa(sdir / "hg38_20m.fa", "hg38_20m", hg20)
    write_fa(sdir / "mm39_20m.fa", "mm39_20m", mm20)
    write_fa(sdir / "hg38_10m.fa", "hg38_10m", hg20[5_000_000:15_000_000])
    write_fa(sdir / "mm39_10m.fa", "mm39_10m", mm20[5_000_000:15_000_000])

    # 2. Plant (Sorghum NC_012870.2 x Rice NC_029258.1)
    sb_p = resolve_assembly(gdir, ["sorghum_v3.fna.gz", "sorghum_v3.fna", "GCF_000003195.3_Sorghum_bicolor_NCBIv3_genomic.fna.gz"])
    os_p = resolve_assembly(gdir, ["rice_irgsp1.fna.gz", "rice_irgsp1.fna", "GCF_001433935.1_IRGSP-1.0_genomic.fna.gz"])
    sb_20m = extract_seq(sb_p, "NC_012870.2", max_len=20_000_000, start=0)
    os_20m = extract_seq(os_p, "NC_029258.1", max_len=20_000_000, start=0)
    write_fa(sdir / "sorghum_20m.fa", "sorghum_chr1_20m", sb_20m)
    write_fa(sdir / "rice_20m.fa", "rice_chr3_20m", os_20m)
    write_fa(sdir / "sorghum_5m.fa", "sorghum_5m", sb_20m[:5_000_000])
    write_fa(sdir / "rice_5m.fa", "rice_5m", os_20m[:5_000_000])

    # 3. Insect (dm6 chr2L x D. yakuba NC_052527.2)
    dm_p = resolve_assembly(gdir, ["dm6.fa.gz", "dm6.fa"])
    dy_p = resolve_assembly(gdir, ["dyak_v2.fna.gz", "dyak_v2.fna", "GCF_016746365.2_Prin_Dyak_Tai18E2_2.1_genomic.fna.gz"])
    dm_2l = extract_seq(dm_p, "chr2L")
    dy_2l = extract_seq(dy_p, "NC_052527.2")
    write_fa(sdir / "dm6_chr2L.fa", "dm6_chr2L", dm_2l)
    write_fa(sdir / "dyak_chr2L.fa", "dyak_chr2L", dy_2l)
    write_multi_fa(sdir / "dm6_5m_multi.fa", "dm6", dm_2l[:5_000_000], 500_000)
    write_fa(sdir / "dyak_5m.fa", "dyak_5m", dy_2l[:5_000_000])

    # 4. Bird (melGal5 chr1 x galGal6 chr1: offset 5 Mbp for Table 1; offset 0 for Table S2 5M/15M)
    mg_p = resolve_assembly(gdir, ["melGal5.fa.gz", "melGal5.fa"])
    gg_p = resolve_assembly(gdir, ["galGal6.fa.gz", "galGal6.fa"])
    mg_off5 = extract_seq(mg_p, "__FIRST__", max_len=20_000_000, start=5_000_000)
    gg_off5 = extract_seq(gg_p, "__FIRST__", max_len=20_000_000, start=5_000_000)
    write_fa(sdir / "melGal5_10m.fa", "melGal5_10m", mg_off5[:10_000_000])
    write_fa(sdir / "galGal6_10m.fa", "galGal6_10m", gg_off5[:10_000_000])
    write_fa(sdir / "melGal5_5m.fa", "melGal5_5m", mg_off5[:5_000_000])
    write_fa(sdir / "galGal6_5m.fa", "galGal6_5m", gg_off5[:5_000_000])
    write_multi_fa(sdir / "melGal5_5m_multi.fa", "melGal5", mg_off5[:5_000_000], 500_000)

    mg0_15 = extract_seq(mg_p, "__FIRST__", max_len=15_000_000, start=0)
    gg0_15 = extract_seq(gg_p, "__FIRST__", max_len=15_000_000, start=0)
    write_fa(sdir / "mg0_5m.fa", "melGal5_chr1_5m", mg0_15[:5_000_000])
    write_fa(sdir / "gg0_5m.fa", "galGal6_chr1_5m", gg0_15[:5_000_000])
    write_fa(sdir / "mg0_15m.fa", "melGal5_chr1_15m", mg0_15)
    write_fa(sdir / "gg0_15m.fa", "galGal6_chr1_15m", gg0_15)
    write_gz_copy(sdir / "mg0_5m.fa")
    write_gz_copy(sdir / "gg0_5m.fa")

    # 32 x 500 kbp independent query chunks for 32-core equal-core throughput test
    write_multi_fa(sdir / "galGal6_16m_32q.fa", "galGal6_q", gg_off5[:16_000_000], 500_000)
    write_multi_fa(sdir / "mm39_16m_32q.fa", "mm39_q", mm20[:16_000_000], 500_000)
    for sub_name, seq16, pfx in [("bird_32q", gg_off5[:16_000_000], "galGal6_q"), ("mammal_32q", mm20[:16_000_000], "mm39_q")]:
        qdir = sdir / sub_name
        qdir.mkdir(exist_ok=True)
        for idx in range(32):
            write_fa(qdir / f"q_{idx+1:02d}.fa", f"{pfx}_part{idx+1}", seq16[idx * 500_000 : (idx + 1) * 500_000])

    print(f"All benchmark slices written to {sdir}")


if __name__ == "__main__":
    main()
