# `fast_lastz` & `alnfill_fast`

High-performance AVX-512BW/VBMI/VBMI2 + BMI2 genome alignment engines providing:

1. **`fast_lastz`** — **100% full-featured, drop-in standalone replacement for upstream LASTZ `1.04.61`**, supporting **all** CLI flags, output formats (`LAV`, `MAF`, `AXT`, `PAF`, `PAF:wfmash`, `CIGAR`, `SAM`, `softsam`, `GFA`, `BLASTN`, `differences`, `text`, `general:...`), input formats (`.fa`, `.fastq`, `.2bit`, `.hsx`, `.nib`, `.qdna`), sequence actions (`[multiple]`, `[start..end]`, `[unmask]`, `[revcomp]`, `.2bit/contig`), arbitrary seed/transition/step/chaining/filtering/capsule options, plus **transparent in-memory `.gz` / `bgzip` decompression** on files, sequence actions (`target.fa.gz[multiple]`, `ref.2bit.gz/chr1`), and `stdin`, with **100% byte-for-byte output equivalence (`cmp -s`)** to upstream `lastz`.
2. **`alnfill_fast`** — Multi-threaded, NUMA-aware, zero-fork in-process FastGA gap-filling engine (`alnfill` drop-in replacement), maintaining **100% sorted PAF SHA-256 equivalence** to upstream `alnfill` + `lastz 1.04.61`.

Zero external library dependencies beyond standard `-lm -lpthread` (vendors `libdeflate v1.22`).

---

## Performance Highlights (Dual-Socket Intel Xeon Platinum 8373C / `icx` 2024.0 + LTO + PGO)

### 1. Standalone `fast_lastz` vs Upstream `lastz 1.04.61` (Single Core, `taskset -c 0`, `/dev/shm`)

Real orthologous chromosome alignments (`melGal5` vs `galGal6`), including full process startup, sequence parsing, target indexing, forward + reverse-complement alignment, chaining, formatting, and teardown — **100% byte-for-byte identical (`cmp -s`)**:

| Scenario | Upstream `lastz` | `fast_lastz` | Speedup | Peak RSS (`lastz` → `fast`) | `cmp -s` |
|---|---:|---:|---:|---:|---|
| 5 Mbp × 5 Mbp default (`12of19`, `--format=maf`) | `25.90 s` | **`3.81 s`** | **`6.80×`** | `137.7 MB` → `414.3 MB` | **PASS** (`6,658` lines) |
| 5 Mbp × 5 Mbp FastGA (`--format=PAF:wfmash --ambiguous=iupac,n`) | `31.37 s` | **`4.39 s`** | **`7.15×`** | `137.2 MB` → `413.5 MB` | **PASS** (`1,623` lines) |
| 5 Mbp × 5 Mbp heavy seed (`--seed=14of22 --format=PAF:wfmash`) | `20.52 s` | **`2.22 s`** | **`9.24×`** | `1,053.4 MB` → **`201.1 MB`** | **PASS** (`1,525` lines) |
| 15 Mbp × 15 Mbp stepped (`--step=10 --chain --format=maf`) | `22.26 s` | **`3.91 s`** | **`5.69×`** | `175.0 MB` → `530.9 MB` | **PASS** (`2,126` lines) |
| 10 × 500 kbp multi-contig (`target.fa[multiple]`, `--format=maf`) | `26.00 s` | **`3.51 s`** | **`7.41×`** | `120.9 MB` → `126.8 MB` | **PASS** (`6,726` lines) |
| 5 Mbp × 5 Mbp `.fa.gz` direct (`fast_lastz` vs `gzip -dc \| lastz`) | `31.43 s` | **`4.45 s`** | **`7.06×`** | `136.5 MB` → `412.8 MB` | **PASS** (`1,623` lines) |
| 1,003 FastGA intervals (`dev_1k`, single-core kernel) | `44.56 s` | **`3.13 s`** | **`14.26×`** | — | **PASS** (`1,801` aligns) |

### 2. Multi-Threaded Whole-Genome `alnfill_fast` vs Upstream `alnfill` (72c / 144t)

Verified **100% sorted PAF SHA-256 match** across **1,169,164 intervals / 2,456,570 alignments / 2.00 GB PAF**:

| Whole-Genome Pair | Intervals (Area) | Upstream `alnfill -t 72` | `alnfill_fast -t 72` | `alnfill_fast -t 144` | Total Speedup (`72t` / `144t`) |
|---|---:|---:|---:|---:|---:|
| `galGal6` × `melGal5` (Turkey) | `651,930` (`12,228 T`) | `1,208.42 s` | **`40.43 s`** | **`34.52 s`** | **`29.89×` / `35.01×`** |
| `galGal6` × `Ficedula albicollis` | `265,977` (`14,966 T`) | `496.96 s` | **`33.51 s`** | **`29.54 s`** | **`14.83×` / `16.82×`** |
| `galGal6` × `Passer domesticus` | `251,257` (`11,586 T`) | `348.78 s` | **`28.40 s`** | **`24.80 s`** | **`12.28×` / `14.06×`** |

---

## Core Architecture & Optimizations

1. **Generalized Parameterized Seed Index & Pinned-ZMM Join (`fast_cli_bridge.c`, `fast_engine.c`)**:
   - Accelerates arbitrary single seeds (`'S'` strict, `'_'` mixed `1/T/0`, `'H'` half-weight RY) with `2 <= length <= 31`, `1 <= ry_bits <= 15` (`<= 64 KiB` L2-resident `ry_off` CSR index vs upstream's `4^W` table — e.g. `64 KiB` vs `1.07 GiB` on `14of22`), `0 <= ag_bits <= 15`, `0` or `1` transition, and arbitrary `--step=Z`.
   - Maps `_lzcnt_u32(t_ag ^ q_ag)` via a 33-byte `lz_rank` table to reproduce upstream `seeds.c` shuffled `transFlips[]` ordering 100% identically for any spaced seed.
   - Supports both packed single-stream `q_pk32` (`q_len < 1M`) and split `q_ag_arr + q_pos_arr` (`q_len >= 1M` whole chromosomes), with 1–8 ZMM pinned target registers (`tn <= 256`) and adaptive `9+9` / `8+8+8`-bit LSD radix sort.
2. **Dynamic 8-Class Zero-Call Leaf AVX-512BW X-drop Kernel (`fast_cli_bridge.c`, `fast_engine.c`)**:
   - Dynamically constructs the 64-byte `msub64` AVX-512BW substitution LUT from any runtime `scoreset` (custom `--scores`, `--ambiguous=iupac/n`, plus class `7` for `[multiple]` NUL partition separators with immediate drop barrier).
   - Evaluates 64-bp left/right lookahead upper bounds inside a `callq`-free leaf loop, deferring surviving HSP candidates (`~0.35%`) to upstream-compatible entropy scoring, chaining (`--chain`), filtering, and reporting.
3. **32-Lane Segmented Kogge-Stone AVX-512BW Gapped DP + Automatic 32-Bit Exact Fallback (`lz_glue/gapped_extend.c`)**:
   - 5-step Segmented Kogge-Stone `int16`/`uint16` prefix-max scan (`>2.0 G cells/s/core`), guarded by runtime score/parameter validation (`tls_sub32_ok`) that automatically falls back to exact 32-bit `ydrop_one_sided_align_scalar32` for extreme score matrices, `--ydrop > 14000`, `--noytrim`, or `--quantum`.
4. **AVX-512VBMI Sequence Ops & Transparent `libdeflate` + `memfd_create` `.gz` Streams (`lz_glue/sequences.c`, `fast_cli_bridge.c`, `fasta_io.h`)**:
   - 64-byte/cycle `VPERMB` reverse and reverse-complement in `sequences.c`.
   - Transparent multi-member `.gz` / `bgzip` decompression into seekable in-memory descriptors (`memfd_create`), enabling random-access sequence actions (`seq.fa.gz[1000..50000]`, `multi.fa.gz[multiple]`, `genome.2bit.gz/chr1`, and `stdin` `.gz` pipes) without external `gzip -dc` processes or disk temp files.
   - Automatic exact fallback to upstream `pos_table` + `seed_search` for `--twins`, `--transition=2`, `--masking`, `--self`, `--chores`, `--targetcapsule`, `--quantum`, etc.

---

## Build

Requires an x86-64 Linux system with **BMI2 + AVX-512F/BW/VL/VBMI** (and optional AVX-512VBMI2, e.g., Intel Ice Lake / Sapphire Rapids or AMD Zen 4/5).

```bash
# Auto-detects icx -> clang -> gcc (builds fast_lastz, alnfill_fast, bench_1core)
make -j

# Explicit compiler selection
make clean && make CC=clang -j
make clean && make CC=gcc -j
```

For maximum performance on Intel servers (`icx` + `-fp-model=precise` + LTO + single-threaded PGO):

```bash
source /opt/intel/oneapi/compiler/2024.0/env/vars.sh
make clean
make -j EXTRA_CFLAGS="-fprofile-instr-generate=/tmp/pgo_%m.profraw" \
        EXTRA_LDFLAGS="-fprofile-instr-generate=/tmp/pgo_%m.profraw"

# Collect single-threaded PGO profile on representative inputs
LLVM_PROFILE_FILE="/tmp/pgo_cli.profraw" taskset -c 0 \
    ./fast_lastz target.fa.gz query.fa.gz --format=PAF:wfmash --ambiguous=iupac >/dev/null
llvm-profdata merge -output=/tmp/merged.profdata /tmp/pgo_*.profraw

make clean
make -j EXTRA_CFLAGS="-fprofile-instr-use=/tmp/merged.profdata -Wno-profile-instr-unprofiled" \
        EXTRA_LDFLAGS="-fprofile-instr-use=/tmp/merged.profdata"
```

---

## Usage

### Standalone `fast_lastz` (100% Drop-In for `lastz`)

```bash
# Standard MAF / PAF / SAM / BLASTN / general output (supports .fa, .fa.gz, .fq.gz, .2bit, .2bit.gz, stdin)
./fast_lastz target.fa.gz query.fa.gz --format=maf > out.maf
./fast_lastz target.fa.gz query.fa.gz --format=PAF:wfmash --ambiguous=iupac --ambiguous=n > out.paf

# Multi-contig target [multiple], subranges [a..b], 2bit contig selection, custom seeds & chaining
./fast_lastz "target_contigs.fa.gz[multiple]" query.fa.gz --seed=14of22 --chain --format=maf > out.maf
./fast_lastz "genome.2bit.gz/chr1[1..5000000]" reads.fq.gz --step=10 --format=sam > out.sam
```

### Multi-Threaded `alnfill_fast` (Drop-In for FastGA `alnfill`)

```bash
./alnfill_fast -t 144 -o laz.paf target.fa.gz query.fa.gz intervals.txt
```
