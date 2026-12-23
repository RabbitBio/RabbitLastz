# RabbitLastz

**Bit-Exact Acceleration of LASTZ on Multicore CPUs**

[![Release: v1.3.1](https://img.shields.io/badge/Release-v1.3.1-green.svg)](https://github.com/RabbitBio/RabbitLastz/releases/tag/v1.3.1)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Documentation: **[English User Manual](docs/MANUAL.md)** | **[中文用户手册](docs/MANUAL_ZH.md)** | **[Benchmarks & Reproducibility](benchmarks/README.md)**

**RabbitLastz** is a high-performance pairwise DNA sequence alignment suite compatible with standard 32-bit integer-scoring **LASTZ (`1.04.60`, `score_type=I`)** for modern multicore CPUs (`AVX-512` Ice Lake+/Zen 4+, pure `AVX-512BW` Skylake/Cascade Lake, portable `AVX2`, and baseline `Scalar` instruction sets). It accelerates sensitive local alignment through cache-tiled `(RY, AG)` seed indexing (P2), lock-free deterministic diagonal partitioning, asymmetric SIMD 4-Prefix ungapped X-drop filtering (P1-5), exact wave-parallel gapped extension, horizontal intra-row Segmented Kogge-Stone Y-drop dynamic programming, and NUMA-aware whole-genome gap scheduling.

RabbitLastz provides two executables and zero-configuration drop-in wrappers with **zero external library dependencies** beyond standard `-lm -lpthread` (`libdeflate v1.22` is vendored):

1. **`rabbitlastz`** — Standalone multi-threaded CLI supporting standard `lastz 1.04.60` integer-scoring command-line options, sequence actions (`[multiple]`, `[start..end]`, `[unmask]`, `[revcomp]`, `[nameparse=...]`), input formats (`.fa`, `.fq`, `.2bit`, `.nib`, `.hsx`, `.qdna`, plus transparent in-memory `.gz` and parallel `bgzip` decompression), and output formats (`LAV`, `MAF`, `AXT`, `PAF`, `PAF:wfmash`, `CIGAR`, `SAM`, `softsam`, `GFA`, `BLASTN`, `general`), producing **byte-identical outputs (`cmp -s`)** to upstream single-threaded `lastz 1.04.60` across verified accelerated paths and automatic fallback modes (specialized flags or extreme/negative-open penalty schemes delegate transparently to embedded upstream `lastz 1.04.60` or exact 32-bit scalar routines).
2. **`rabbitlastz-fill`** — In-memory, NUMA-aware whole-genome syntenic gap-filling engine replacing `alnfill` downstream of `FastGA + alngap`, featuring 2 MiB Transparent Huge Page genome arenas, per-socket first-touch NUMA replication, area-weighted LPT scheduling with heavy-interval strand splitting, and concurrent FastGA backbone PAF merging (`-p`), guaranteeing **100% sorted PAF SHA-256 identity** to upstream `alnfill`.
3. **`dropin/` (`dropin/lastz`, `dropin/alnfill`)** — Automatically generated symlink directory enabling zero-configuration drop-in replacement in external multi-genome pipelines such as **Progressive Cactus** without overwriting system `lastz` installations.

---

## Quick Start

### 1. Prebuilt Standalone Static Release or Build from Source

**Option A — Zero-dependency Linux `x86_64` static release (no compilation or `glibc` dependencies):**

```bash
# Universal auto-dispatch bundle (CPUID auto-dispatches AVX-512 -> AVX-512BW -> AVX2 -> Scalar)
curl -LO https://github.com/RabbitBio/RabbitLastz/releases/download/v1.3.1/rabbitlastz-v1.3.1-linux-x86_64-static.tar.gz
tar -xzf rabbitlastz-v1.3.1-linux-x86_64-static.tar.gz
cd rabbitlastz-v1.3.1-linux-x86_64-static
./rabbitlastz --version
./rabbitlastz-fill --version

# Or download an individual standalone ISA tarball directly (no launcher needed):
#   - rabbitlastz-v1.3.1-linux-x86_64-avx512-static.tar.gz   (Ice Lake+ / Sapphire Rapids / Zen 4+)
#   - rabbitlastz-v1.3.1-linux-x86_64-avx512bw-static.tar.gz (Skylake / Cascade Lake, e.g. Xeon 8163)
#   - rabbitlastz-v1.3.1-linux-x86_64-avx2-static.tar.gz     (Haswell+ / Zen 2+ / x86-64-v3)
#   - rabbitlastz-v1.3.1-linux-x86_64-scalar-static.tar.gz   (Universal baseline x86-64)
```

**Option B — Build from source** (requires Linux/POSIX with `gcc` >= 9, `clang` >= 11, or Intel `icx`):

```bash
git clone https://github.com/RabbitBio/RabbitLastz.git
cd RabbitLastz

# Default build (ISA=native: targets host CPU ISA)
make CC=gcc -j

# Portable AVX-512 builds: full Ice Lake+/Zen 4+ (avx512) or Skylake/Cascade Lake (avx512bw)
make clean && make CC=gcc ISA=avx512 -j
make clean && make CC=gcc ISA=avx512bw -j

# Portable x86-64-v3 build (AVX2 + BMI2 + FMA, runs across Haswell / Skylake / Zen 2 / Zen 3+)
make clean && make CC=gcc ISA=avx2 -j

# Portable baseline scalar C build (runs on any architecture)
make clean && make CC=gcc ISA=scalar -j

# Build universal + per-ISA zero-dependency static release tarballs into ./dist/
make static-release

# Optional system/prefix installation (installs rabbitlastz and rabbitlastz-fill to $PREFIX/bin)
make install PREFIX=/usr/local
```

### 2. Standalone Pairwise Alignment (`rabbitlastz`)

`rabbitlastz` accepts all standard `lastz` options plus `-t <N>` / `--threads=<N>`, and reads uncompressed or `.gz` / `bgzip` files directly without external decompression pipes:

```bash
# Single- or multi-threaded chromosome alignment (100% byte-identical to upstream lastz 1.04.60)
./rabbitlastz -t 32 target.fa.gz query.fa.gz --format=maf > alignments.maf

# Multi-contig target alignment in PAF:wfmash format
./rabbitlastz --threads=32 "target_contigs.fa.gz[multiple]" query.fa.gz \
    --format=PAF:wfmash --ambiguous=iupac --ambiguous=n > alignments.paf

# Heavy spaced seed (14of22) with bounded memory (up to 13.1x lower peak RSS than upstream lastz)
./rabbitlastz -t 32 target.fa query.fa --seed=14of22 --format=PAF:wfmash > heavy.paf

# Chromosome or multi-contig self-alignment (--self, natively accelerated in v1.1)
./rabbitlastz -t 32 chr.fa.gz --self --format=maf > self_alignments.maf

# Raw / unmasked de-novo assemblies: single-pass in-memory Red repeat soft-masking (--red-mask)
./rabbitlastz -t 32 --red-mask "raw_target.fa.gz[multiple]" "raw_query.fa.gz[multiple]" --format=maf > raw_alignments.maf

# Distant-homology syntenic micro-gap neural rescue (--neural-rescue; PAF records carry nr:i:1)
./rabbitlastz -t 32 --neural-rescue target.fa.gz query.fa.gz --format=PAF:wfmash > rescued.paf
```

### 3. Zero-Configuration Drop-In for Progressive Cactus

Prepend `dropin/` to `PATH` before launching Progressive Cactus (`v4.0.0`+)—no XML or source changes are needed:

```bash
export PATH="/path/to/RabbitLastz/dropin:${PATH}"
which lastz   # -> /path/to/RabbitLastz/dropin/lastz

cactus ./jobStore ./seqFile.txt ./alignment.hal --maxCores 72
cactus-hal2maf ./jobStore ./alignment.hal ./alignment.maf.gz --refGenome galGal6 --noAncestors
```

### 4. Whole-Genome `FastGA + alngap` Gap Filling (`rabbitlastz-fill`)

```bash
# Direct gap filling + concurrent zero-copy FastGA backbone PAF merge (-p)
./rabbitlastz-fill -t 72 -p backbone.paf -o whole_genome.paf ref.fa.gz qry.fa.gz intervals.txt

# Or run the unified FastGA -> alngap -> rabbitlastz-fill -> PAF (and optional -m MAF) script:
./scripts/run_fastga_lastz_paf.sh -t 72 ref.fa.gz qry.fa.gz whole_genome.paf

# For raw / unmasked assemblies (no prior RepeatMasker/Red needed — single-pass in-memory Red masking via -R):
./scripts/run_fastga_lastz_paf.sh -R -t 72 raw_ref.fa.gz raw_qry.fa.gz whole_genome.paf
./rabbitlastz-fill -R -t 72 -p backbone.paf -o whole_genome.paf raw_ref.fa.gz raw_qry.fa.gz intervals.txt

# Enable Stage-2 INT8 CNN distant-homology rescue in syntenic micro-gaps (-N; rescued PAF rows carry nr:i:1):
./scripts/run_fastga_lastz_paf.sh -N -t 72 ref.fa.gz qry.fa.gz whole_genome_rescued.paf
./rabbitlastz-fill -N -t 72 -p backbone.paf -o whole_genome_rescued.paf ref.fa.gz qry.fa.gz intervals.txt
```

### 5. Automated Regression Tests & Benchmark Reproducibility

```bash
# Run built-in correctness & edge-case regression suite (-t 1,2,4,8 + upstream SHA-256 checks)
make test

# Build and test all three instruction-set tiers (scalar, avx2, native)
TEST_ALL_ISAS=1 make test
```

Full assembly accessions, deterministic chromosomal slice scripts, CLI commands, and verification hashes for reproducing all paper tables are provided in **[`benchmarks/README.md`](benchmarks/README.md)**.

For full CLI flag tables, input/output specifications, tuning guidelines, and troubleshooting, see the **[English User Manual](docs/MANUAL.md)** or **[中文用户手册](docs/MANUAL_ZH.md)**.

---

## Performance Summary

Evaluated on a dual-socket Intel Xeon Platinum 8373C server (72 physical cores / 144 threads, 250 GiB RAM; `GCC 14.2.1 -O3 -march=native -flto`):

| Workload Category | Dataset / Scale | Baseline | RabbitLastz | Speedup & Highlights |
|---|---|---:|---:|---|
| **Standalone (`12of19`)** | Bird `[multiple]` (`10x500k x 5M`) | `19.13 s` (`1t`) | `2.91 s` (`1t`) / **`0.43 s` (`32t`)** | **`6.57x` (`1t`) / `44.49x` (`32t`)**, `cmp -s` exact |
| **Standalone (`12of19`)** | Insect `chr2L` (`23.5M x 31.1M`) | `381.14 s` (`1t`) | `56.52 s` (`1t`) / **`10.86 s` (`32t`)** | **`6.74x` (`1t`) / `35.10x` (`32t`)**, `cmp -s` exact |
| **Standalone (`12of19`)** | Plant LTR (`20M x 20M`) | `154.46 s` (`1t`) | `24.77 s` (`1t`) / **`4.13 s` (`32t`)** | **`6.24x` (`1t`) / `37.40x` (`32t`)**, `cmp -s` exact |
| **Standalone (`14of22`)** | Plant unmasked (`5M x 5M`) | `135.93 s` (`1,077 MiB`) | `14.16 s` (`82 MiB`) / **`5.62 s` (`32t`)** | **`9.60x` (`1t`) / `24.19x` (`32t`)**, **`13.1x` lower RSS** |
| **Self-Alignment (`--self`)** | Insect `chr2L` (`23.5 Mbp`) | `252.99 s` (`1t`) | `46.45 s` (`1t`) / **`6.71 s` (`32t`)** | **`5.45x` (`1t`) / `37.70x` (`32t`)**, `cmp -s` exact |
| **Self-Alignment (`--self`)** | Plant unmasked (`2.0 Mbp`) | `108.40 s` (`1t`) | `10.16 s` (`1t`) / **`5.31 s` (`32t`)** | **`10.67x` (`1t`) / `20.43x` (`32t`)**, `cmp -s` exact |
| **FastGA Gap Fill (`72t`)** | Bird (`melGal5 x galGal6`, 651,930 gaps) | `962.86 s` (`alnfill`) | **`50.82 s`** (`47.49 s` at `144t`) | **`18.95x`** (`72t` vs `72t`), 100% PAF SHA-256 exact |
| **FastGA Gap Fill (`72t`)** | Mammal (`hg38 x mm39`, 130,714 gaps) | `213.18 s` (`alnfill`) | **`14.31 s`** (`13.99 s` at `144t`) | **`14.90x`** (`72t` vs `72t`), 100% PAF SHA-256 exact |
| **FastGA Gap Fill (`72t`)** | Plant (`Sorghum x Rice`, 42,930 gaps) | `86.82 s` (`alnfill`) | **`5.62 s`** (`5.59 s` at `144t`) | **`15.45x`** (`72t` vs `72t`), 100% PAF SHA-256 exact |
| **Progressive Cactus (`72c`)** | 10-Bird Whole Genome (`11.19 Gbp`, 4,250 jobs) | `16.73 h` (`800.1 CPU-h`) | **`13.84 h` (`605.7 CPU-h`)** | **`1.36x` LASTZ stage**, **`-2.89 h` wall & `-194.4 CPU-h`**, **100% HAL & MAF exact** |

---

## License & Acknowledgements

RabbitLastz is released under the [MIT License](LICENSE). It builds upon the upstream [LASTZ](https://github.com/lastz/lastz) (`1.04.60`) alignment framework developed by Bob Harris (Pennsylvania State University), embeds [libdeflate](https://github.com/ebiggers/libdeflate) (`v1.22`, MIT License) by Eric Biggers for in-memory gzip/BGZF decompression, and incorporates an in-memory multithreaded SIMD implementation of [Red](https://doi.org/10.1186/s12859-015-0654-5) (Hani Z. Girgis, NCBI/NLM/NIH, U.S. public domain) with Progressive Cactus count-cap and seed-sketch repeat masking.
