# `fast_lastz` & `alnfill_fast`

High-performance multi-ISA (`AVX-512` / `AVX2+BMI2` / `Scalar`) and multi-threaded genome alignment engines providing:

1. **`fast_lastz`** — **100% full-featured, drop-in standalone replacement for upstream LASTZ `1.04.61`**, supporting **all** CLI flags, output formats (`LAV`, `MAF`, `AXT`, `PAF`, `PAF:wfmash`, `CIGAR`, `SAM`, `softsam`, `GFA`, `BLASTN`, `differences`, `text`, `general:...`), input formats (`.fa`, `.fastq`, `.2bit`, `.hsx`, `.nib`, `.qdna`), sequence actions (`[multiple]`, `[start..end]`, `[unmask]`, `[revcomp]`, `.2bit/contig`), arbitrary seed/transition/step/chaining/filtering/capsule options, **deterministic multi-threading (`--threads=N` / `-t N`)**, and **transparent zero-copy in-memory `.gz` / parallel `bgzip` decompression** on files, sequence actions (`target.fa.gz[multiple]`, `ref.2bit.gz/chr1`), and `stdin` — with **100% byte-for-byte output equivalence (`cmp -s`)** to upstream single-threaded `lastz` across all ISAs and thread counts.
2. **`alnfill_fast`** — Multi-threaded, NUMA-aware, zero-fork in-process FastGA gap-filling engine (`alnfill` drop-in replacement) with concurrent zero-copy FastGA backbone PAF merging (`-p backbone.paf`), maintaining **100% sorted PAF SHA-256 equivalence** to upstream `alnfill` + `lastz 1.04.61`.
3. **`scripts/run_fastga_lastz_paf.sh`** — Unified end-to-end `FastGA -> alngap -> alnfill_fast (-p) -> PAF (-> optional Chain/Net/MAF)` whole-genome alignment pipeline.

Zero external library dependencies beyond standard `-lm -lpthread` (vendors `libdeflate v1.22`).

---

## Performance Highlights (Dual-Socket Intel Xeon Platinum 8373C / `icx` 2024.0 + LTO + PGO)

### 1. Standalone `fast_lastz` vs Upstream `lastz 1.04.61` (`/dev/shm`)

Real orthologous chromosome alignments (`melGal5` `chr1` vs `galGal6` `chr1`), including full process startup, sequence parsing, target indexing, forward + reverse-complement alignment, chaining, formatting, and teardown — **100% byte-for-byte identical (`cmp -s`)** across `1t`, `AVX2`, and `-t 32`:

| Scenario (`melGal5` × `galGal6`) | Upstream `lastz` (`1t`) | `fast_lastz` `AVX2` (`1t`) | `fast_lastz` `AVX-512` (`1t`) | `fast_lastz` `AVX-512` (`-t 32`) | Speedup (`1t` / `32t`) | Peak RSS (`lastz` → `fast 1t`) | `cmp -s` |
|---|---:|---:|---:|---:|---:|---:|---|
| 5 Mbp × 5 Mbp default (`12of19`, `--format=maf`) | `36.48 s` | `11.84 s` | **`4.08 s`** | **`2.34 s`** | **`8.94×` / `15.59×`** | `139.1 MB` → **`96.2 MB`** | **PASS** (`13,354` lines) |
| 5 Mbp × 5 Mbp FastGA (`PAF:wfmash` + `iupac,n`) | `48.95 s` | `15.14 s` | **`5.64 s`** | **`2.61 s`** | **`8.68×` / `18.75×`** | `143.5 MB` → **`103.2 MB`** | **PASS** (`3,279` lines) |
| 5 Mbp × 5 Mbp heavy seed (`--seed=14of22`, `PAF:wfmash`) | `31.14 s` | `7.65 s` | **`3.53 s`** | — | **`8.82×`** | `1,070.1 MB` → **`87.4 MB`** | **PASS** (`3,077` lines) |
| 15 Mbp × 15 Mbp stepped (`--step=10 --chain`, `maf`) | `23.67 s` | — | **`3.81 s`** | **`1.42 s`** | **`6.21×` / `16.67×`** | `175.6 MB` → **`150.1 MB`** | **PASS** (`2,494` lines) |
| 10 × 500 kbp multi-contig (`target.fa[multiple]`, `maf`) | `36.50 s` | — | **`4.03 s`** | **`0.96 s`** | **`9.06×` / `38.02×`** | `139.4 MB` → **`94.7 MB`** | **PASS** (`13,378` lines) |
| 5 Mbp × 5 Mbp `.fa.gz` / `.bgz.fa.gz` direct (`PAF:wfmash`) | `49.02 s` | — | **`5.66 s`** | **`2.65 s`** (`16t`) | **`8.66×` / `18.50×`** | `142.0 MB` → **`99.5 MB`** | **PASS** (`3,279` lines) |
| 1,003 FastGA intervals (`dev_1k`, single-core kernel) | `44.56 s` | `8.44 s` | **`3.17 s`** | — | **`14.06×`** (`5.28×` AVX2) | — | **PASS** (`1,801` aligns) |

### 2. Multi-Threaded Whole-Genome `alnfill_fast` & Joint `FastGA + LASTZ` Pipeline (72c / 144t)

Verified **100% sorted PAF SHA-256 match** across **1,169,164 intervals / 2,456,570 gap alignments / 2.92 GB merged PAF**:

| Whole-Genome Pair (~1.1 Gbp × 1.1 Gbp) | Intervals | Upstream `alnfill -t 72` | `alnfill_fast -t 72` | `alnfill_fast -t 144` (`-p` merged) | Gap-Fill Speedup (`72t` / `144t`) | End-to-End `FastGA + alngap + alnfill_fast` |
|---|---:|---:|---:|---:|---:|---:|
| `galGal6` × `melGal5` (Turkey) | `651,930` | `1,208.42 s` | **`40.57 s`** | **`34.54 s`** (`34.60 s`) | **`29.79×` / `34.99×`** | **`68.66 s`** (vs `1,242.48 s`, **`18.10×`**) |
| `galGal6` × `Ficedula albicollis` | `265,977` | `496.96 s` | **`33.83 s`** | **`29.03 s`** (`29.06 s`) | **`14.69×` / `17.12×`** | **`65.88 s`** (vs `533.78 s`, **`8.10×`**) |
| `galGal6` × `Passer domesticus` | `251,257` | `348.78 s` | **`28.76 s`** | **`24.61 s`** (`24.62 s`) | **`12.13×` / `14.17×`** | **`66.86 s`** (vs `391.02 s`, **`5.85×`**) |

---

## Core Architecture & Algorithmic Innovations

1. **Low-RSS Succinct `(RY, AG)` Rank-Select Target CSR & Zero-Sort Streaming Join (`fast_cli_bridge.c`)**:
   - Compresses chromosome-scale `<= 24`-bit spaced-seed target tables (`12of19`, custom spaced seeds) into a `2 MiB` bitmask + `1 MiB` `POPCNT` rank directory + dense `uint32_t pos_arr[]`, eliminating both upstream LASTZ's `4^W` table (`1.07 GiB` on `14of22`) and intermediate `16 B/hit` DRAM radix-sort buffers — cutting `5 Mbp × 5 Mbp` Peak RSS to **`87–103 MB` (lower than upstream `lastz`)**.
   - For `> 24`-bit seeds (`14of22`), uses a bounded-memory `64 kbp` query-tiled RY-bucket join (`87.4 MB` Peak RSS vs upstream's `1,070.1 MB`).
   - Uses `AVX-512 BITALG` (`VPSHUFBITQMB`) 4-seed/iteration parallel bit-gather alongside `BMI2` `PEXT` and `AVX2` fallback paths.
2. **Deterministic Multi-Threading (`--threads=N` / `-t N`) in Standalone `fast_lastz` (`fast_cli_bridge.c`, `lz_glue/lastz.c`)**:
   - **Diagonal-Hash-Partitioned CSR Search**: Partitions `diag_tab[]` along 64-byte cache lines across threads in `1 Mbp` query super-tiles so each diagonal's `oldDiagEnd` state is exclusively owned without locks or atomics, then sorts surviving HSPs (`~0.35%`) by `(chunk, ord_lo)` to guarantee **100% bit-exact** order with `-t 1`.
   - **Parallel `[multiple]` Target Partition Gapped Extension & Concurrent `+`/`-` Strand Execution**: Distributes target partitions across worker threads (`38.02×` speedup on multi-contig targets) and overlaps `+` strand `gapped_extend` with `-` strand `search + gapped_extend`.
3. **Dynamic 8-Class Zero-Call Leaf X-Drop (`AVX-512 VBMI+VNNI` / `AVX2`) & Segmented Kogge-Stone Gapped DP (`lz_glue/gapped_extend.c`)**:
   - Uses 64-bp `AVX-512 VNNI` (`VPDPBUSD`) `int8` left lookahead + 32-lane `int16` prefix-max right scan in a zero-call leaf loop, plus a 32-lane (`AVX-512BW`) / 16-lane (`AVX2`) Segmented Kogge-Stone `int16` Y-drop gapped DP (`> 2.0 G cells/s/core`) with automatic 32-bit exact scalar fallback (`tls_sub32_ok`) for extreme score matrices or `--ydrop > 14000`.
   - Accelerates dense gapped-extension sweep geometry via an $O(1)$ `8192-bp` vertical bitmap spatial index (`SpatialAlignIdx`), contiguous `_Thread_local` `SegArena`, vectorized Phase-A left-peeling, and run-length batched traceback.
4. **Zero-Copy `.gz` / Parallel `bgzip` I/O, Direct SIMD PAF Formatter & `-p` Backbone Merge (`fasta_io.h`, `fast_engine.c`, `alnfill_fast.c`)**:
   - Multi-threaded `libdeflate` BGZF block decompression directly into `memfd_create` `MAP_SHARED` pages, plus single-pass `AVX-512VBMI2` (`VPCOMPRESSB`) FASTA loading.
   - Single-pass direct `PAF:wfmash` formatter (`0.1–0.2%` of total CPU time) and concurrent `copy_file_range` / `mmap` FastGA backbone PAF prepending (`-p`).

---

## Build (Multi-ISA: `AVX-512`, `AVX2+BMI2`, `Scalar`)

```bash
# Default (ISA=native): AVX-512BW/VBMI/VBMI2/BITALG/VNNI + BMI2 on Ice Lake / Sapphire Rapids / Zen 4+
make -j

# Portable x86-64-v3 build (AVX2 + BMI2 + FMA, e.g. Haswell / Skylake / Zen 2 / Zen 3)
make clean && make ISA=avx2 -j

# Pure scalar C baseline (portable across any architecture)
make clean && make ISA=scalar -j
```

For maximum performance on Intel servers (`icx` + `-fp-model=precise` + LTO + PGO):

```bash
source /opt/intel/oneapi/compiler/2024.0/env/vars.sh
make clean
make -j EXTRA_CFLAGS="-fprofile-instr-generate=/tmp/pgo_%p_%m.profraw" \
        EXTRA_LDFLAGS="-fprofile-instr-generate=/tmp/pgo_%p_%m.profraw"

./fast_lastz -t 4 target.fa.gz query.fa.gz --format=PAF:wfmash --ambiguous=iupac >/dev/null
/opt/intel/oneapi/compiler/2024.0/bin/compiler/llvm-profdata merge \
    -output=/tmp/merged.profdata /tmp/pgo_*.profraw

make clean
make -j EXTRA_CFLAGS="-fprofile-instr-use=/tmp/merged.profdata -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled" \
        EXTRA_LDFLAGS="-fprofile-instr-use=/tmp/merged.profdata"
```

---

## Usage

### 1. Standalone `fast_lastz` (100% Drop-In for `lastz`, Single- or Multi-Threaded)

```bash
# Multi-threaded chromosome or multi-contig alignment (100% byte-identical to single-threaded lastz)
./fast_lastz -t 16 target.fa.gz query.fa.gz --format=maf > out.maf
./fast_lastz --threads=32 "target_contigs.fa.gz[multiple]" query.fa.gz --format=PAF:wfmash --ambiguous=iupac --ambiguous=n > out.paf

# Subranges [a..b], 2bit contig selection, custom seeds, chaining, SAM/BLASTN/general formats
./fast_lastz "genome.2bit.gz/chr1[1..5000000]" reads.fq.gz --step=10 --format=sam > out.sam
```

### 2. Multi-Threaded `alnfill_fast` & Joint `FastGA + LASTZ -> PAF (-> MAF)` Workflow

```bash
# Gap-fill only (drop-in for alnfill) or zero-copy merged PAF (-p Query_Target.paf)
./alnfill_fast -t 144 -p Query_Target.paf -o all.paf target.fa.gz query.fa.gz intervals.txt

# Complete end-to-end FastGA + alngap + alnfill_fast -> merged PAF (and optional UCSC Chain/Net/MAF)
./scripts/run_fastga_lastz_paf.sh -t 72 target.fa.gz query.fa.gz all.paf
./scripts/run_fastga_lastz_paf.sh -t 72 -m syntenic.maf target.fa.gz query.fa.gz all.paf
```
