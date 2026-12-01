# RabbitLastz Benchmark & Reproducibility Guide

This directory provides exact assembly provenance, deterministic slice-extraction scripts, command lines, software versions, and output verification checksums for reproducing **Table 1** and **Supplementary Tables S2–S5** of the RabbitLastz manuscript.

---

## 1. Software Versions & Compilation

- **Hardware / OS used in paper:** Dual-socket Intel Xeon Platinum 8373C (2 × 36 physical cores = 72 physical cores / 144 hardware threads, 250 GiB DDR4 RAM), Rocky Linux 8.9 (kernel `4.18.0-513.el8`), Transparent Huge Pages (`always`).
- **Compiler:** `GCC 14.2.1` (`gcc-toolset-14`, `-O3 -march=native -flto=auto`). Note: Because the top-level `Makefile` checks for `icx` and `clang` before `gcc` when `CC` is unset, pass `CC=gcc` explicitly to compile with GCC:
  ```bash
  make clean && make CC=gcc -j          # AVX-512 native build (rabbitlastz, rabbitlastz-fill, dropin/)
  make clean && make CC=gcc ISA=avx2 -j # Portable x86-64-v3 AVX2 build
  ```
- **Baselines:**
  - **Standalone LASTZ:** Upstream [`lastz/lastz`](https://github.com/lastz/lastz) release `1.04.60` (commit `4a9267f9463b5fa1a40c8e1e92bec3227dfe281b`), compiled with `-Dscore_type=I -O3 -march=native -flto=auto`.
  - **Whole-Genome Gap Filling:** [`thegenemyers/FASTGA`](https://github.com/thegenemyers/FASTGA) (`FastGA`) and [`c-zhou/alnfill`](https://github.com/c-zhou/alnfill) (`alngap`, `alnfill`, DOI `10.5281/zenodo.14641762`), compiled with `GCC 14.2.1 -O3 -march=native`.
  - **Multi-Genome Alignment:** Official [`ComparativeGenomicsToolkit/cactus`](https://github.com/ComparativeGenomicsToolkit/cactus) `v4.0.0` release binary bundle (`cactus-bin-v4.0.0`), which statically bundles `lastz 1.04.58`.

---

## 2. Public Genome Assemblies & Soft-Masking Status

All 16 assemblies are publicly downloadable from UCSC `goldenPath` (RepeatMasker lowercase soft-masked `.fa.gz`) and NCBI RefSeq (lowercase soft-masked `_genomic.fna.gz`):

| Clade | Species | Assembly / Accession | Size | RepeatMasker Masking & Source |
|---|---|---|---:|---|
| Mammal | *Homo sapiens* | `GRCh38` / `hg38` | 3.21 Gbp | UCSC soft-masked (`hg38.fa.gz`) |
| Mammal | *Mus musculus* | `GRCm39` / `mm39` | 2.73 Gbp | UCSC soft-masked (`mm39.fa.gz`) |
| Bird | *Meleagris gallopavo* | `Turkey_5.0` / `melGal5` | 1.13 Gbp | UCSC soft-masked (`melGal5.fa.gz`) |
| Bird | *Gallus gallus* | `GRCg6a` / `galGal6` | 1.07 Gbp | UCSC soft-masked (`galGal6.fa.gz`) |
| Bird (Cactus) | *Coturnix japonica* | `cotJap2` (`GCF_001577835.1`) | 0.93 Gbp | UCSC/RefSeq soft-masked (`cotJap2.fa.gz`) |
| Bird (Cactus) | *Aquila chrysaetos* | `aquChr2` (`GCA_900496995.2`) | 1.19 Gbp | UCSC/Ensembl soft-masked (`aquChr2.fa.gz`) |
| Bird (Cactus) | *Falco cherrug* | `falChe1` (`GCF_000337975.1`) | 1.17 Gbp | UCSC/RefSeq soft-masked (`falChe1.fa.gz`) |
| Bird (Cactus) | *Falco peregrinus* | `falPer1` (`GCF_000337955.1`) | 1.17 Gbp | UCSC/RefSeq soft-masked (`falPer1.fa.gz`) |
| Bird (Cactus) | *Ficedula albicollis* | `ficAlb2` (`GCF_000247815.1`) | 1.12 Gbp | UCSC/RefSeq soft-masked (`ficAlb2.fa.gz`) |
| Bird (Cactus) | *Taeniopygia guttata* | `taeGut2` (`GCF_000151805.1`) | 1.23 Gbp | UCSC/RefSeq soft-masked (`taeGut2.fa.gz`) |
| Bird (Cactus) | *Geospiza fortis* | `geoFor1` (`GCF_000277835.1`) | 1.07 Gbp | UCSC/RefSeq soft-masked (`geoFor1.fa.gz`) |
| Bird (Cactus) | *Melopsittacus undulatus* | `melUnd1` (`GCF_000238935.1`) | 1.12 Gbp | UCSC/RefSeq soft-masked (`melUnd1.fa.gz`) |
| Plant | *Sorghum bicolor* | `Sorghum_bicolor_NCBIv3` (`GCF_000003195.3`) | 709 Mbp | NCBI RefSeq soft-masked (`sorghum_v3.fna.gz`) |
| Plant | *Oryza sativa* | `IRGSP-1.0` (`GCF_001433935.1`) | 374 Mbp | NCBI RefSeq soft-masked (`rice_irgsp1.fna.gz`) |
| Insect | *Drosophila melanogaster* | `BDGP Release 6` / `dm6` | 144 Mbp | UCSC soft-masked (`dm6.fa.gz`) |
| Insect | *Drosophila yakuba* | `Prin_Dyak_Tai18E2_2.1` (`GCF_016746365.2`) | 148 Mbp | NCBI RefSeq soft-masked (`dyak_v2.fna.gz`) |

---

## 3. Standalone Pairwise Benchmarks (Table 1 Top Panel & Supplementary Table S2)

### 3.1 Deterministic Slice Extraction (`prepare_standalone_slices.py`)

Run `prepare_standalone_slices.py` to extract all chromosomal slices with exact 0-based half-open coordinates:

```bash
python3 benchmarks/prepare_standalone_slices.py --genomes-dir /path/to/genomes --out-dir ./slices
```

| Benchmark Row (Table 1 / S2) | Target Slice (0-based `[start, end)`) | Query Slice (0-based `[start, end)`) | Exact CLI Flags |
|---|---|---|---|
| **Bird syntenic** (`10M x 10M`) | `melGal5 chr1[5,000,000 : 15,000,000)` | `galGal6 chr1[5,000,000 : 15,000,000)` | `K=3000 L=3000 --format=PAF:wfmash` |
| **Bird `[multiple]`** (PAF / `general-`) | `melGal5 chr1[5,000,000 : 10,000,000)` (`10 x 500k` `[multiple]`) | `galGal6 chr1[5,000,000 : 10,000,000)` | `K=3000 L=3000 --format=general-` |
| **Bird `[multiple]` MAF** (Table S2) | `melGal5 chr1[5,000,000 : 10,000,000)` (`10 x 500k` `[multiple]`) | `galGal6 chr1[5,000,000 : 10,000,000)` | `--format=maf` |
| **Bird `5M x 5M` MAF / FastGA / `.fa.gz` / `14of22`** (Table S2) | `melGal5 chr1[0 : 5,000,000)` | `galGal6 chr1[0 : 5,000,000)` | `--format=maf` / `--ambiguous=iupac --ambiguous=n --format=PAF:wfmash` / `--seed=14of22 --format=PAF:wfmash` |
| **Bird `15M x 15M` chain** (Table S2) | `melGal5 chr1[0 : 15,000,000)` | `galGal6 chr1[0 : 15,000,000)` | `--step=10 --chain --format=maf` |
| **Insect `chr2L`** (`23.5M x 31.1M`) | `dm6 chr2L[0 : 23,513,712)` (full) | `dyak NC_052527.2[0 : 31,144,752)` (full) | `K=3000 L=3000 --format=PAF:wfmash` |
| **Insect `[multiple]`** (`10x500k x 5M`) | `dm6 chr2L[0 : 5,000,000)` (`10 x 500k` `[multiple]`) | `dyak NC_052527.2[0 : 5,000,000)` | `K=3000 L=3000 --format=PAF:wfmash` |
| **Mammal syntenic** (`10M x 10M`) | `hg38 chr20[16,396,325 : 26,396,325)` | `mm39 chr2[141,926,150 : 151,926,150)` | `K=3000 L=3000 --format=PAF:wfmash` |
| **Mammal heavy seed** (`20M x 20M`) | `hg38 chr20[11,396,325 : 31,396,325)` | `mm39 chr2[136,926,150 : 156,926,150)` | `--seed=14of22 K=3000 L=3000 --format=PAF:wfmash` |
| **Plant LTR region** (`20M x 20M`) | `Sorghum NC_012870.2[0 : 20,000,000)` | `Rice NC_029258.1[0 : 20,000,000)` | `K=3000 L=3000 --format=PAF:wfmash` |
| **Plant unmasked** (`5M x 5M`) | `Sorghum NC_012870.2[0 : 5,000,000)` (`[unmask]`) | `Rice NC_029258.1[0 : 5,000,000)` (`[unmask]`) | `--seed=14of22 K=4500 L=4500 --format=PAF:wfmash` |

### 3.2 Execute & Verify Byte-Identical (`cmp -s`) Parity

```bash
LASTZ_BIN=/path/to/lastz RLZ_BIN=./rabbitlastz RLZ_AVX2_BIN=./rabbitlastz_avx2 \
    ./benchmarks/run_standalone_benchmarks.sh ./slices standalone_results.tsv
```

---

## 4. Whole-Genome `FastGA + alngap` Gap Filling (Table 1 Middle Panel, Table S3, Table S4)

```bash
./benchmarks/run_wga_benchmarks.sh /path/to/genomes ./wga_work wga_results.tsv
```

- **Note on `alngap -e0`:** Both `alnfill` and `rabbitlastz-fill` are evaluated on the exact same `intervals.txt` extracted via `alngap -t32 -e0 Query_Target.paf` (`0 bp` anchor flank extension, isolating pure inter-anchor unaligned gaps without re-aligning flanking FastGA anchor sequences).
- **Expected Sorted Gap-Fill PAF SHA-256 (`LC_ALL=C sort out.paf | sha256sum`) & Simultaneous 72-Worker Process-Tree RSS:**
  - **Mammal (`hg38 x mm39`, 130,714 gaps, 539,930 PAF rows):** `6f73310194c6922f035ae12803f85e86de27ac08f718f9a4b5b7c372bd96e952` (`alnfill -t 72` tree RSS `9.91 GiB` [single-child `5.71 GiB`] vs. `rabbitlastz-fill -t 72` `13.69 GiB`)
  - **Bird (`melGal5 x galGal6`, 651,930 gaps, 1,275,643 PAF rows):** `d7be776b950d264b360219cb2bcc3fc3a0df451d79787bce994c9862f14a1628` (`alnfill -t 72` tree RSS `7.81 GiB` [single-child `2.25 GiB`] vs. `rabbitlastz-fill -t 72` `7.05 GiB`)
  - **Plant (*Sorghum* x *Rice*, 42,930 gaps, 109,026 PAF rows):** `c999012323faa17d57344e2886233f6c264b8dd0e3f3ecdb140f4813978726c2` (`alnfill -t 72` tree RSS `6.05 GiB` [single-child `1.05 GiB`] vs. `rabbitlastz-fill -t 72` `4.05 GiB`)
  - **Insect (`dm6 x dyak`, 37,362 gaps, 211,715 PAF rows):** `67b80a0d29931558f0aabcf09b4a04bfa8e3253e766cda67c0cb91f048981cac` (`alnfill -t 72` tree RSS `5.25 GiB` [single-child `0.30 GiB`] vs. `rabbitlastz-fill -t 72` `3.41 GiB`)

---

## 5. Progressive Cactus `v4.0.0` Benchmarks & Verification (Table 1 Bottom Panel, Tables S5A–S5C)

### 5.1 Input Species Tree & Sequence File (`birds10.seqfile`)

[`birds10.seqfile`](birds10.seqfile) contains the exact 10-species avian Newick tree and sequence list (`galGal6`, `melGal5`, `cotJap2`, `aquChr2`, `falChe1`, `falPer1`, `ficAlb2`, `taeGut2`, `geoFor1`, `melUnd1`).

### 5.2 Deterministic Whole-Genome Execution (`PYTHONHASHSEED=0`)

Progressive Cactus uses Python set iteration when ordering outgroups in ancestral subproblems. Pin `PYTHONHASHSEED=0` in both stock and RabbitLastz runs for deterministic Toil task generation:

```bash
export PYTHONHASHSEED=0
export LC_ALL=C
# For RabbitLastz drop-in run, prepend dropin/ to PATH (omit for stock Cactus v4.0.0 run):
export PATH="/path/to/RabbitLastz/dropin:${PATH}"

cactus ./js-align benchmarks/birds10.seqfile ./outputs/birds.hal \
    --binariesMode local --batchSystem single_machine \
    --maxCores 72 --consCores 24 --maxMemory 210Gi --validate --stats

cactus-hal2maf ./js-maf ./outputs/birds.hal ./outputs/chicken.maf.gz \
    --binariesMode local --batchSystem single_machine \
    --maxCores 72 --maxMemory 210Gi --refGenome galGal6 --noAncestors --outType norm \
    --chunkSize 1000000 --batchCount 12 --batchCores 6
```

### 5.3 HAL Array & MAF Concordance Verification Scripts

1. **Exact HAL Alignment-Array SHA-256 Comparison (`compare_hal_arrays.py`):**
   ```bash
   python3 benchmarks/compare_hal_arrays.py stock_outputs/birds.hal rl_outputs/birds.hal > hal_cmp.json
   ```
   Hashes `DNA_ARRAY`, `TOP_ARRAY`, `BOTTOM_ARRAY`, `SEQIDX_ARRAY`, and `halStats --bedSequences` across every extant and ancestral genome (`"same_alignment_arrays": true` between stock Cactus `v4.0.0` and Cactus + RabbitLastz on both the 4-species Chromosome-1 and complete 10-species whole-genome `PYTHONHASHSEED=0` runs).
2. **MAF Integrity & Record Hash (`verify_maf_summary.py`):**
   ```bash
   python3 benchmarks/verify_maf_summary.py ./outputs/chicken.maf.gz > maf_summary.json
   ```
   Expected 10-bird `PYTHONHASHSEED=0` `chicken.maf.gz` (`2,325,393` blocks, `1,065,365,425` chicken reference bases — **100% byte-identical via `gzip -dc | cmp -s` between stock Cactus `v4.0.0` and Cactus + RabbitLastz**):
   - `raw_uncompressed_sha256`: `0c0ebb6834d0c8614b5a0013304056771c461f6515a58b5a2980b1c98f843048`
   - `ordered_alignment_record_sha256`: `48bda2a238637ea48eed3cda8a13740aa4c77ce35dab439a5b8c99febf9e086e`
3. **100,000-Site Reference Mapping Concordance (`sample_maf_concordance.py`, Table S5C):**
   ```bash
   python3 benchmarks/sample_maf_concordance.py \
       stock_outputs/chicken.maf.gz rl_outputs/chicken.maf.gz \
       --reference-hal rl_outputs/birds.hal --reference galGal6 \
       --samples 100000 --seed 20261127 > maf_concordance_100k.json
   ```
