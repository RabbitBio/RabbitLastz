# RabbitLastz User Manual

**Version:** 1.1.2 (compatible with upstream `lastz 1.04.60`, `score_type=I`)  
**Repository:** https://github.com/RabbitBio/RabbitLastz  
**中文文档:** [docs/MANUAL_ZH.md](MANUAL_ZH.md)

---

## Table of Contents

1. [Overview of Components](#1-overview-of-components)
2. [System Requirements & Compilation](#2-system-requirements--compilation)
   - [2.1 Supported Platforms and Instruction Sets](#21-supported-platforms-and-instruction-sets)
   - [2.2 Build Targets and Compiler Selection](#22-build-targets-and-compiler-selection)
   - [2.3 Installation and `dropin/` Symlinks](#23-installation-and-dropin-symlinks)
   - [2.4 Optional Profile-Guided Optimization (PGO)](#24-optional-profile-guided-optimization-pgo)
3. [Standalone Pairwise Alignment (`rabbitlastz`)](#3-standalone-pairwise-alignment-rabbitlastz)
   - [3.1 Command Syntax](#31-command-syntax)
   - [3.2 Multi-Threading (`-t` / `--threads`) and Determinism](#32-multi-threading--t----threads-and-determinism)
   - [3.3 Input Formats, Sequence Actions, and Compressed Streams](#33-input-formats-sequence-actions-and-compressed-streams)
   - [3.4 Core Alignment Options Reference](#34-core-alignment-options-reference)
   - [3.5 Output Formats](#35-output-formats)
   - [3.6 Fast-Path Acceleration Scope and Automatic Upstream Fallback](#36-fast-path-acceleration-scope-and-automatic-upstream-fallback)
4. [Whole-Genome Syntenic Gap Filling (`rabbitlastz-fill`)](#4-whole-genome-syntenic-gap-filling-rabbitlastz-fill)
   - [4.1 Command Syntax and Options Reference](#41-command-syntax-and-options-reference)
   - [4.2 Input Interval Format (`alngap`) and Output `PAF:wfmash` Format](#42-input-interval-format-alngap-and-output-pafwfmash-format)
   - [4.3 Step-by-Step `FastGA + alngap + rabbitlastz-fill` Workflow](#43-step-by-step-fastga--alngap--rabbitlastz-fill-workflow)
   - [4.4 Automated End-to-End Pipeline (`scripts/run_fastga_lastz_paf.sh`)](#44-automated-end-to-end-pipeline-scriptsrun_fastga_lastz_pafsh)
5. [Using RabbitLastz in Progressive Cactus](#5-using-rabbitlastz-in-progressive-cactus)
   - [5.1 Zero-Configuration Drop-In Setup](#51-zero-configuration-drop-in-setup)
   - [5.2 Scheduling Guidance (`cpu=1` vs. `<blast cpu="N">`)](#52-scheduling-guidance-cpu1-vs-blast-cpun)
   - [5.3 Reproducible Multi-Genome Runs (`PYTHONHASHSEED=0`)](#53-reproducible-multi-genome-runs-pythonhashseed0)
6. [Performance Tuning, Profiling & Verification](#6-performance-tuning-profiling--verification)
   - [6.1 Memory Sizing Guidelines](#61-memory-sizing-guidelines)
   - [6.2 Stage-Level Profiling (`-P` and `RABBITLASTZ_PROFILE=1`)](#62-stage-level-profiling--p-and-rabbitlastz_profile1)
   - [6.3 Verifying Exact Output Equivalence](#63-verifying-exact-output-equivalence)
7. [Troubleshooting & FAQ](#7-troubleshooting--faq)

---

## 1. Overview of Components

RabbitLastz accelerates sensitive LASTZ DNA alignment on multicore CPUs while maintaining exact equivalence to upstream `lastz 1.04.60`. Building the repository produces:

| Component | Path | Purpose |
|---|---|---|
| **`rabbitlastz`** | `./rabbitlastz` | Standalone pairwise aligner supporting 100% of `lastz 1.04.60` options, transparent `.gz`/BGZF streaming, and deterministic multithreading (`-t` / `--threads`). |
| **`rabbitlastz-fill`** | `./rabbitlastz-fill` | In-memory, NUMA-aware whole-genome gap-filling engine replacing `alnfill` in `FastGA + alngap` pipelines. |
| **`dropin/lastz`** | `./dropin/lastz` | Symlink to `../rabbitlastz` for drop-in replacement in pipelines that invoke `lastz` by name (e.g., Progressive Cactus). |
| **`dropin/alnfill`** | `./dropin/alnfill` | Symlink to `../rabbitlastz-fill` for drop-in replacement in scripts that invoke `alnfill` by name. |
| **`run_fastga_lastz_paf.sh`** | `./scripts/run_fastga_lastz_paf.sh` | End-to-end driver script running `FastGA -> alngap -> rabbitlastz-fill -> PAF` (plus optional UCSC Chain/Net/MAF conversion). |

---

## 2. System Requirements & Compilation

### 2.1 Supported Platforms and Instruction Sets

- **Operating System:** Linux (x86-64 recommended; portable scalar mode supports non-x86 POSIX systems).
- **External Libraries:** **None** beyond standard C/POSIX `-lm -lpthread` (`libdeflate v1.22` is vendored in `third_party/libdeflate`).
- **Instruction Set Tiers (`ISA=`):**
  1. `ISA=native` *(default)*: Auto-detects host CPU features via `-march=native` (`-xHost` on `icx`). On Intel Ice Lake / Sapphire Rapids+ and AMD Zen 4+, activates full 512-bit kernels (`AVX-512BW`, `VBMI`, `VBMI2`, `BITALG`, `VNNI`, `BMI2`, `POPCNT`). On older x86-64 hosts, compiles for the highest ISA supported by the host CPU.
  2. `ISA=avx2`: Portable `x86-64-v3` build (`-mavx2 -mbmi2 -mlzcnt -mpopcnt -mfma -mno-avx512f`). Ideal when compiling once on a login node to run across heterogeneous cluster nodes (Intel Haswell / Broadwell / Skylake / Cascade Lake and AMD Zen 2 / Zen 3 / Zen 4).
  3. `ISA=scalar`: Portable scalar C baseline (`-mno-avx2 -mno-sse4.1`). Retains parallel BGZF/`.gz` decompression, multi-threaded `[multiple]` target-partition gapped extension, and exact 32-bit scalar DP on any CPU architecture.

### 2.2 Build Targets and Compiler Selection

By default, `Makefile` checks for `icx`, `clang`, and `gcc`. To specify a compiler explicitly (recommended on shared servers, e.g., `CC=gcc`), pass `CC=<compiler>`:

```bash
# Standard native build with GCC (recommended)
make clean && make CC=gcc -j

# Portable AVX2 build for heterogeneous x86-64 clusters
make clean && make CC=gcc ISA=avx2 -j

# Portable scalar build
make clean && make CC=gcc ISA=scalar -j

# Build with Clang or Intel oneAPI icx
make clean && make CC=clang -j
make clean && make CC=icx -j
```

Additional compiler or linker flags can be appended without overriding optimization flags via `EXTRA_CFLAGS="..."` and `EXTRA_LDFLAGS="..."`.

### 2.3 Installation and `dropin/` Symlinks

```bash
# Install rabbitlastz and rabbitlastz-fill into /usr/local/bin (or a custom conda/user prefix)
make install PREFIX=$HOME/.local

# Recreate dropin/lastz and dropin/alnfill symlinks at any time
make dropin
```

Why does RabbitLastz separate `rabbitlastz` from `dropin/lastz`?
- Installing `rabbitlastz` into `$PREFIX/bin` never overwrites an existing `lastz` or `bioconda::lastz` binary, allowing side-by-side benchmarking and coexistence.
- Prepending `/path/to/RabbitLastz/dropin` to `PATH` redirects `lastz` and `alnfill` calls in external workflows cleanly and reversibly.

### 2.4 Optional Profile-Guided Optimization (PGO)

For an additional `5–10%` throughput boost on dedicated servers:

```bash
# Example with GCC PGO
make clean
make CC=gcc -j EXTRA_CFLAGS="-fprofile-generate=/tmp/rlz_pgo" EXTRA_LDFLAGS="-fprofile-generate=/tmp/rlz_pgo"
./rabbitlastz -t 8 target.fa query.fa --format=PAF:wfmash >/dev/null
make clean
make CC=gcc -j EXTRA_CFLAGS="-fprofile-use=/tmp/rlz_pgo -fprofile-correction" EXTRA_LDFLAGS="-fprofile-use=/tmp/rlz_pgo"
```

---

## 3. Standalone Pairwise Alignment (`rabbitlastz`)

### 3.1 Command Syntax

```text
rabbitlastz <target[[start..end]]][actions] [<query[[start..end]]][actions]] [options]
```

If `<query>` is omitted and `--self` is specified, `<target>` is aligned against itself.

### 3.2 Multi-Threading (`-t` / `--threads`) and Determinism

RabbitLastz adds two equivalent flags to upstream `lastz`:

| Option | Default | Description |
|---|---|---|
| `-t <N>`, `--threads=<N>` | `1` | Number of worker threads (`1` to `64`). Seed/X-drop windows use up to `32` threads per query super-tile; `[multiple]` gapped extension uses up to `64` threads across target contigs. |

**Determinism Guarantee:** Regardless of thread count (`-t 1`, `-t 8`, `-t 32`), `rabbitlastz` emits **byte-for-byte identical output (`cmp -s`)** to `-t 1` and upstream `lastz 1.04.60`. Internally:
- Query sequences $\ge 64\text{ kbp}$ are processed in `1 Mbp` super-tiles where diagonal hash entries (`diag_tab[65536]`) are partitioned across threads in 64-byte cache-line blocks (`8` diagonals per cache line) and drained in exact chronological query order.
- On `[multiple]` multi-contig targets, gapped extension is parallelized across non-overlapping target contigs and concatenated in ascending target order.
- When aligning both strands without cross-strand top-K coupling (e.g., without `--queryhspbest`), forward-strand gapped extension overlaps concurrently with reverse-strand seed search while always emitting `+` alignments before `−` alignments.

> **Tip for multi-contig draft assemblies:** Multi-threaded seed search (`cli_search_mt`) parallelizes *within* sequences of length $\ge 64\text{ kbp}$ (reaching `N` threads at $N \times 16\text{ kbp}$). When aligning two fragmented scaffold files, place the multi-scaffold assembly with `[multiple]` on the `<target>` side and pass larger chromosomes/contigs on the `<query>` side, or run multiple single-threaded `rabbitlastz` jobs concurrently across query batches.

### 3.3 Input Formats, Sequence Actions, and Compressed Streams

**Supported Input Formats:**
- FASTA (`.fa`, `.fasta`, `.fna`) — uppercase bases are active during seeding; lowercase bases indicate soft-masked repeats (skipped during seeding unless `[unmask]` is appended, but automatically unmasked during gapped extension just as in LASTZ).
- FASTQ (`.fq`, `.fastq`)
- UCSC `.2bit` and `.nib` (including single-contig slicing such as `hg38.2bit/chr20`)
- `.hsx` hashed sequence archives and `.qdna` quantum DNA files.

**Transparent `.gz` and Multi-Threaded `bgzip` Streaming:**
- Unlike upstream `lastz` (which requires uncompressed files or external `gzip -dc <(...)` process substitution and fails when sequence actions such as `[multiple]` follow a pipe), `rabbitlastz` natively intercepts `.gz` and BGZF-compressed inputs—including specifier suffixes and `stdin`:
  ```bash
  ./rabbitlastz -t 32 "target.fa.gz[multiple]" "query.fa.gz[1..10000000]" --format=maf > out.maf
  gzip -c query.fa | ./rabbitlastz -t 16 target.fa.gz - --format=PAF:wfmash > out.paf
  ```
- Multi-block BGZF files (`>= 2 MiB`, `>= 8` blocks, created by `bgzip`) are decompressed in parallel using up to 12 threads directly into anonymous in-memory descriptors (`memfd_create`).

**Common Sequence Specifiers & Actions** (appended directly to filename; quote in shell):
- `file.fa[1..5000000]` — 1-based inclusive coordinate subrange.
- `file.fa[multiple]` — Load all FASTA records in `file.fa` into a single partitioned target buffer (enables cross-contig indexing and multi-threaded target-partition gapped extension).
- `file.fa[unmask]` — Convert lowercase soft-masked bases to uppercase before seeding.
- `file.fa[revcomp]` — Reverse-complement sequence prior to alignment.
- `file.fa[nameparse=darkspace]` — Truncate FASTA headers at the first whitespace (used by Progressive Cactus and FastGA).
- `file.fa[subsample=k/n]` — Process only the $k$-th of every $n$ sequences (`1 <= k <= n`).

### 3.4 Core Alignment Options Reference

All upstream `lastz 1.04.60` flags are supported (`./rabbitlastz --help=full` prints the exhaustive upstream list). Below are the most commonly used options:

| Category | Option | Default | Description |
|---|---|---|---|
| **Threading** | `-t <N>`, `--threads=<N>` | `1` | Number of CPU threads (`1..64`). |
| **Seeds** | `--seed=12of19` | `12of19` | Default 19-bp spaced seed (`1110100110010101111`, weight 12, `24` bits). |
| | `--seed=14of22` | — | Heavy 22-bp spaced seed (`1110101100110010101111`, weight 14, `28` bits; uses bounded-memory tiled join in RabbitLastz). |
| | `--seed=<pattern>` | — | Custom seed string of `1` (exact match), `T` (transition allowed: `A<->G`, `C<->T`), and `0` (don't care), length `2..31` on fast path. |
| | `--[no]transition[=2]` | `1` trans | Allow one (`--transition`) or two (`--transition=2`) transitions in any `1` seed position, or disable (`--notransition`). |
| | `--step=<N>` | `1` | Index every $N$-th position along the target sequence. |
| **Strands** | `--strand=both\|plus\|minus` | `both` | Search both query strands, forward only (`plus`), or reverse-complement only (`minus`). |
| **Scoring** | `--scores=<file>` | `HOXD70` | Read substitution matrix and gap/threshold defaults from file. |
| | `--match=<R>,<P>` | — | Simple match reward `+R` and mismatch penalty `-P`. |
| | `--gap=<open,extend>` | `400,30` | Affine gap-open and gap-extension penalties. |
| | `--ambiguous=iupac[,<pen>]` | reject | Accept IUPAC ambiguity codes (`R,Y,S,W,K,M,B,D,H,V,N`) with optional penalty. |
| | `--ambiguous=n[,<pen>]` | splice | Treat `N` as an ambiguous base rather than a sequence boundary. |
| **Thresholds & Extension** | `--xdrop=<S>` | `10*A:A` (`910`) | Ungapped X-drop termination dropoff score. |
| | `--hspthresh=<S>` | `3000` | Minimum ungapped HSP score (`S` can also be percentage/length). |
| | `--[no]gfextend` | on | Enable/disable gap-free X-drop extension of seed hits. |
| | `--[no]chain[=<d,a>]` | off | Collinear HSP chaining prior to gapped extension. |
| | `--[no]gapped` | on | Enable/disable gapped Y-drop Smith–Waterman–Gotoh extension. |
| | `--ydrop=<S>` | `open+300*ext` (`9400`) | Gapped Y-drop band pruning dropoff score. |
| | `--gappedthresh=<S>` | `=hspthresh` | Minimum score required to report a gapped alignment. |
| | `--[no]entropy` | on | Adjust HSP scores by compositional entropy to suppress low-complexity false positives. |
| | `--noxtrim` / `--noytrim` | off | Disable trimming back to peak score when hitting sequence ends. |
| **Filtering / Limits** | `--queryhspbest=<N>` | off | Retain only the top `N` highest-scoring HSPs per query sequence. |
| | `--queryhsplimit=<N>` | off | Discard queries exceeding `N` HSPs (e.g., `--queryhsplimit=keep,nowarn:1500`). |
| | `--maxwordcount=<N>` | off | Dynamic target seed frequency filter. |
| | `--masking=<N>` | off | Dynamically mask target bases covered more than `N` times. |
| | `--self` / `--[no]mirror` / `--notrivial` | off | Self-alignment mode (natively accelerated via upper-triangle CSR binary-search pruning, with symmetric mirroring and trivial-diagonal suppression). |
| **In-Memory Soft-Masking** | `--red-mask[=vanilla]` | off | Single-pass in-memory multithreaded + SIMD `Red` repeat soft-masking for raw/unmasked assemblies (defaults to Progressive Cactus `-cap 99.8 -sketch 1`; `=vanilla` runs standard Red without cap/sketch). |
| **Neural Homology Rescue** | `--[no]neural-rescue`, `-N`, `--neural-min-prob=<P>` | off (`0.90`) | Stage-2 embedded `INT8` 1D Dilated CNN + compositional self-bias residual Smith–Waterman rescue inside syntenically bracketed `40 bp–16 Kbp` micro-gaps with Gumbel EVD posterior gating (`P >= 0.90`, `FDR <= 0.2%`). Rescued PAF lines append `nr:i:1`. |

### 3.5 Output Formats

Select via `--format=<fmt>` and write to `stdout` or `--output=<file>`:
- `--format=lav` *(default)*: BLASTZ/LASTZ `.lav` stanza format.
- `--format=maf` / `maf-`: UCSC Multiple Alignment Format (with or without header).
- `--format=paf` / `--format=paf:wfmash`: Pairwise mApping Format (`paf:wfmash` appends `AS:i:<score>` and extended `cg:Z:` CIGAR with `=` exact match and `X` mismatch operators, required by FastGA and Progressive Cactus).
- `--format=sam` / `softsam`: SAM format (hard-clipped or soft-clipped).
- `--format=cigar`, `axt`, `gfa`, `blastn`, `differences`, `text`.
- `--format=general[:f1,f2,...]` / `general-[:f1,f2,...]`: Customizable tab-delimited columns (e.g., `name1,zstart1,end1,name2,strand2,zstart2+,end2+,score,identity`).

### 3.6 Fast-Path Acceleration Scope and Automatic Upstream Fallback

RabbitLastz checks all active parameters before alignment:
- **Accelerated Fast Path:** Pairwise and `--self` self-alignments (single-contig or `[multiple]`, gapped or `--nogapped`, mirrored or `--nomirror`) using any single spaced/exact/transition seed of length `2..31` with `<= 15` `RY` bits and `<= 15` `AG` bits (covers `12of19`, `14of22`, `111111011111`, and standard custom seeds), DNA alphabet (`HOXD70`, `--match`, custom DNA score files with `xDrop <= 15000`), and standard score thresholds.
- **Seamless Automatic Fallback:** Specialized modes (`--band` diagonal-band self mode, `--infer`, `--targetcapsule`, `--segments`, `--twins`, `--trans=2`, `--noytrim`, `--noxtrim`, `--word`/`--masking`, `--hspthresh=top:...`, `--qdna`, negative gap-open or zero gap-extend penalties, or extreme penalty matrices outside 16-bit rebasing bounds) automatically dispatch to the embedded upstream `lastz 1.04.60` engine or exact 32-bit scalar DP (`ydrop_one_sided_align_scalar32`) **transparently with zero user intervention**.
- **Sequence Coordinate Bound:** Multi-contig targets (`[multiple]`) and `rabbitlastz-fill` multi-contig genome arenas support multi-gigabase assemblies (`> 4 Gbp` total), while any **single individual contiguous chromosome/contig** must be `< 2.14 Gbp` (`2^31 - 11` bp, matching LASTZ's standard 31-bit coordinate index).

---

## 4. Whole-Genome Syntenic Gap Filling (`rabbitlastz-fill`)

In hybrid whole-genome alignment (`FastGA -> alngap -> alnfill`), `FastGA` rapidly finds high-identity syntenic anchors and `alngap` lists the hundreds of thousands of unaligned inter-anchor gap rectangles `(query_range, target_range)`. Upstream `alnfill` spawns external `lastz` processes over temporary files; **`rabbitlastz-fill`** executes all gap alignments in a single multi-threaded, NUMA-aware process.

### 4.1 Command Syntax and Options Reference

```text
rabbitlastz-fill [options] <ref.fa[.gz]> <qry.fa[.gz]> <intervals.txt[.gz]>
```

> **Argument order note:** Following `FastGA` / `alnfill` convention, positional argument 1 (`ref.fa`) is the **target** assembly, positional argument 2 (`qry.fa`) is the **query** assembly, and positional argument 3 (`intervals.txt`) is the gap list generated by `alngap`.

| Option | Default | Description |
|---|---|---|
| `-t INT` | All allowed CPUs | Number of alignment worker threads. |
| `-o FILE` | `stdout` | Output `PAF:wfmash` file path. |
| `-p FILE` | none | Concurrently prepend `FastGA` backbone `PAF[.gz]` into `-o` using zero-copy kernel `copy_file_range` (eliminates separate `cat` step). |
| `-R`, `--red-mask` | off | Single-pass in-memory whole-genome multithreaded + SIMD `Red` repeat soft-masking for raw/unmasked assemblies (executed in-place on `seq_pool` prior to NUMA replication; zero temporary files). |
| `-N`, `--neural-rescue`, `--neural-min-prob=FLOAT` | off (`0.90`) | Stage-2 embedded `INT8` 1D Dilated CNN distant-homology rescue inside syntenic `alngap` micro-gaps (`40 bp–16 Kbp`), gated by length-compensated Gumbel EVD posterior probability (`>= 0.90`); rescued PAF lines append `nr:i:1`. |
| `-P` | off | Collect and print 5-stage aggregate worker CPU-second breakdown (`prep`, `postab`, `seed+xdrop`, `gapped`, `output`) to `stderr`. |
| `-v INT` | `0` | Verbosity level. |
| `-w STR` | ignored | Accepted and ignored for command-line drop-in compatibility with `alnfill -w`. |
| `-z STR` | ignored | Accepted and ignored for command-line drop-in compatibility with `alnfill -z`. |
| `-V`, `--version` | — | Print version (`rabbitlastz-fill 1.1.2`) and exit. |
| `-h`, `--help` | — | Print usage help and exit. |

### 4.2 Input Interval Format (`alngap`) and Output `PAF:wfmash` Format

- **Input `intervals.txt[.gz]`:** Standard whitespace-delimited lines emitted by `alngap`, specifying 0-based half-open `[beg, end)` query and target coordinates:
  ```text
  <qry_name> <qry_beg> <qry_end> <ref_name> <ref_beg> <ref_end>
  ```
- **Output `PAF:wfmash`:** 12 standard PAF columns plus `AS:i:<HOXD70_score>` and `cg:Z:<extended_cigar>` (`=`, `X`, `I`, `D`), identical in alignment content to `alnfill` (`HOXD70`, `12of19`, `--ambiguous=iupac --ambiguous=n`).

### 4.3 Step-by-Step `FastGA + alngap + rabbitlastz-fill` Workflow

```bash
# 1. Build FastGA backbone alignment (PAF with extended CIGAR)
FastGA -pafx -T32 qry.fa ref.fa > backbone.paf

# 2. Extract unaligned syntenic gap intervals
alngap -t32 -e0 backbone.paf > intervals.txt

# 3. Fill all gaps in memory across 72 cores and merge backbone PAF in one pass
#    (Add -R when ref/qry are raw unmasked assemblies!)
./rabbitlastz-fill -t 72 -P -p backbone.paf -o merged_wga.paf ref.fa.gz qry.fa.gz intervals.txt
```

### 4.4 Automated End-to-End Pipeline (`scripts/run_fastga_lastz_paf.sh`)

`scripts/run_fastga_lastz_paf.sh` automates GDB/GIX index staging, `FastGA`, `alngap`, `rabbitlastz-fill -p`, and optional UCSC Chain/Net/Syntenic MAF generation:

```bash
./scripts/run_fastga_lastz_paf.sh [options] <target.fa[.gz]> <query.fa[.gz]> <out.paf>
```

| Option | Description |
|---|---|
| `-t INT` | Number of CPU threads (`FastGA`/`alngap` capped at 32; `rabbitlastz-fill` uses full `INT`). |
| `-b DIR` | Directory containing `FastGA`, `FAtoGDB`, `GIXmake`, `ALNtoPAF`, `alngap` (and `PAFtoPSL` if `-m` is used). Can also be set via `FASTGA_BIN_DIR`. |
| `-a PATH` | Custom path to `rabbitlastz-fill` binary (default: `./rabbitlastz-fill`). |
| `-w DIR` | Scratch directory for temporary GDB/GIX/interval files (default: `mktemp -d`). |
| `-m FILE` | Optional: convert merged PAF to syntenic UCSC MAF via `faToTwoBit`, `PAFtoPSL`, `pslToChain`, `chainNet`, `netSyntenic`, and `axtToMaf` (requires UCSC Kent tools in `PATH`). |
| `-R` | Enable single-pass in-memory `Red` repeat soft-masking (`rabbitlastz-fill -R`) for raw/unmasked assemblies. |
| `-k` | Keep temporary working directory after completion. |

---

## 5. Using RabbitLastz in Progressive Cactus

### 5.1 Zero-Configuration Drop-In Setup

Progressive Cactus (`v4.0.0`+) invokes `lastz` from `PATH` across up to six divergence tiers (`--step=1..5`, `--ambiguous=iupac,100,100`, `--queryhspbest=300000`, `target.fa[multiple][nameparse=darkspace]`). All tiers are natively accelerated by `rabbitlastz`:

```bash
# 1. Build RabbitLastz (creates ./rabbitlastz and ./dropin/lastz)
cd /path/to/RabbitLastz && make CC=gcc -j

# 2. Activate your Cactus virtualenv, then prepend RabbitLastz/dropin to PATH
source /path/to/cactus-bin-v4.0.0/venv/bin/activate
export PATH="/path/to/RabbitLastz/dropin:${PATH}"

# Verify Cactus will pick up RabbitLastz
which lastz   # -> /path/to/RabbitLastz/dropin/lastz

# 3. Run Progressive Cactus normally with zero XML or command changes
cactus ./jobStore ./evolverBirds.txt ./birds.hal --maxCores 72 --consCores 24
cactus-hal2maf ./jobStore ./birds.hal ./birds.maf.gz --refGenome galGal6 --noAncestors
```

### 5.2 Scheduling Guidance (`cpu=1` vs. `<blast cpu="N">`)

- **Default `cpu=1` (Recommended for multi-species & scaffold-level datasets):**  
  By default, Cactus launches thousands of concurrent single-core `lastz` Toil jobs (`cpu=1`). Keeping Cactus's default configuration packs all CPU cores at ~100% slot efficiency without idle reservations on short `< 64 kbp` draft scaffolds (saving `2.89 h` wall time and `194.4 CPU-h` on a 72-core 10-bird `11.19 Gbp` alignment with `PYTHONHASHSEED=0`, while producing 100% identical HAL arrays and byte-identical uncompressed MAF output).
- **Intra-job multithreading (Optional for small, chromosome-scale trees with few jobs):**  
  When aligning a small number of contiguous chromosome-scale assemblies on a many-core node where active `lastz` jobs are fewer than total CPU cores (e.g., `< 50` jobs on `72+` cores), you can wrap `dropin/lastz` to pass `--threads=8` and set `<blast cpu="8">` in `cactus_progressive_config.xml` to accelerate individual long-running chromosomal chunks.

### 5.3 Reproducible Multi-Genome Runs (`PYTHONHASHSEED=0`)

RabbitLastz itself is strictly deterministic. Note that Progressive Cactus iterates Python `set` objects when ordering outgroup sequences (`progressive_decomposition.py`), which causes minor tie-breaking variations (`~0.1–0.4%` of sites) across runs if Python's random hash seed is unpinned. For bit-reproducible Cactus HAL and MAF outputs across runs, export `PYTHONHASHSEED=0` prior to launching `cactus`.

---

## 6. Performance Tuning, Profiling & Verification

### 6.1 Memory Sizing Guidelines

- **Standalone `rabbitlastz` (`12of19` CSR mode):** Uses `3 MiB` L3-resident rank-select bitmaps + `4 B/group` + `4 B/target_seed` (`~150–450 MiB` on `10–30 Mbp` chromosomes; `~700–850 MiB` on `100 Mbp` Cactus chunks).
- **Standalone `rabbitlastz` (`14of22` heavy-seed tiled mode):** Sizes local bucket links to the single largest `RY` bucket rather than $4^{14}$ slots, requiring only **`82–255 MiB`** (vs. `> 1.1 GiB` in upstream `lastz`).
- **Whole-Genome `rabbitlastz-fill`:** Stores compacted target and query sequences in `2 MiB` Transparent Huge Pages and replicates them once per active NUMA socket (`~3.4–15.4 GiB` total RSS across 72–144 threads for `140 Mbp` to `3.2 Gbp` genomes). Ensure Linux Transparent Huge Pages are set to `madvise` or `always` (`/sys/kernel/mm/transparent_hugepage/enabled`) for optimal TLB efficiency.

### 6.2 Stage-Level Profiling (`-P` and `RABBITLASTZ_PROFILE=1`)

- **In `rabbitlastz-fill`:** Pass `-P` to print per-stage CPU-seconds and worker load balance:
  ```text
  [M::rabbitlastz-fill] threads=72 numa_nodes=2 (clone=0.38s) align_wall=9.560s total_wall=14.310s | worker_sec min/avg/max=9.39/9.47/9.54 | gaps=130714 aligns=539930 ...
  [M::rabbitlastz-fill] stage CPU-s: prep=9.30(1.4%) postab=42.00(6.2%) seed+xdrop=137.60(20.3%) gapped=483.10(71.4%) output=4.50(0.7%)
  ```
- **In standalone `rabbitlastz`:** Set `RABBITLASTZ_PROFILE=1` in the environment:
  ```bash
  RABBITLASTZ_PROFILE=1 ./rabbitlastz -t 16 target.fa.gz query.fa.gz --format=PAF:wfmash > out.paf
  ```

### 6.3 Verifying Exact Output Equivalence

- **Built-in Regression Suite (`make test`):** Verifies byte-identical upstream `lastz 1.04.60` SHA-256 digests (`--allocate:traceback`, negative/zero/extreme gap penalties, `--self`, `[multiple]`, and `rabbitlastz-fill`) across thread counts (`TEST_ALL_ISAS=1 make test` tests `scalar`, `avx2`, and `native` builds).
- **Standalone CLI (`rabbitlastz` vs. `lastz 1.04.60`):** Direct byte-for-byte comparison:
  ```bash
  lastz target.fa query.fa --format=PAF:wfmash > ref.paf
  ./rabbitlastz -t 32 target.fa query.fa --format=PAF:wfmash > test.paf
  cmp -s ref.paf test.paf && echo "EXACT MATCH"
  ```
- **Whole-Genome Gap Filling (`rabbitlastz-fill` vs. `alnfill`):** Dynamic LPT work-stealing permutes output line order across threads while keeping every interval's alignment records identical; verify via sorted SHA-256:
  ```bash
  LC_ALL=C sort alnfill.paf | sha256sum
  LC_ALL=C sort rabbitlastz_fill.paf | sha256sum
  ```

---

## 7. Troubleshooting & FAQ

- **Q: `Illegal instruction (core dumped)` when running on an older compute node?**  
  **A:** The binary was compiled with `ISA=native` on an `AVX-512` login node and executed on a compute node that only supports `AVX2`. Rebuild with `make clean && make CC=gcc ISA=avx2 -j`.
- **Q: Why does `rabbitlastz --version` print `lastz (version 1.04.60 ...)` and exit with status 1?**  
  **A:** Upstream LASTZ exits with status `1` on `--version` / `--help` and external pipelines (such as Progressive Cactus) parse the `lastz (version 1.04.x)` banner to verify compatibility. RabbitLastz intentionally preserves this exact behavior.
- **Q: Why did `rabbitlastz` reject sequences containing `R`, `Y`, or `N` characters?**  
  **A:** Matching upstream `lastz` defaults, non-`ACGT` IUPAC ambiguity characters are rejected unless `--ambiguous=iupac` (and/or `--ambiguous=n`) is explicitly supplied on the command line.
- **Q: How do I handle soft-masked vs. unmasked genomes?**  
  **A:** By default (matching `lastz`), lowercase letters (`a,c,g,t`) are excluded from seed extraction to avoid repeat-induced seed explosions, then automatically treated as normal bases during gapped extension. To index lowercase repeats during seeding as well, append `[unmask]` to the sequence filename (`"genome.fa[unmask]"`).
