# `fast_lastz` & `alnfill_fast`

High-performance AVX-512BW/VBMI + BMI2 + NUMA-aware in-process LASTZ gap-filling engine, maintaining **100% bit-for-bit sorted PAF equivalence** to upstream LASTZ `1.04.61` (`--format=PAF:wfmash --ambiguous=iupac`) and `alnfill`.

## Highlights

- **Single-core speedup (`10.17×`)** on 1,003 chicken (`galGal6`) vs turkey (`melGal5`) intervals (`dev_1k`, Xeon Platinum 8373C, `taskset -c 0`): `44.558 s` → **`4.382 s`** (pure compute `9.70×`, `gapped` DP `1.24 G cells/s/core`).
- **Whole-genome speedup (`25.38×`–`27.45×`)** on all **651,930 intervals** (`1,275,643` alignments, `896.86 MB` PAF):
  - Upstream `alnfill -t 72` (`.fasta.gz`, `/dev/shm`): **`1,208.42 s`** (`sys = 41,840 s`)
  - `alnfill_fast -t 72` (`.fasta.gz`): **`56.01 s`** (align `50.27 s`, `sys = 5.04 s`, Peak RSS `8.95 GB`)
  - `alnfill_fast -t 144` (`.fasta.gz`): **`47.62 s`** (align `41.89 s`, 99.90% load balance, Peak RSS `13.36 GB`)
  - `alnfill_fast -t 144` (uncompressed `.fa`): **`44.02 s`**
- **Exact correctness**: 100% matching sorted PAF SHA-256 (`d7be776b950d264b360219cb2bcc3fc3a0df451d79787bce994c9862f14a1628`) across all 651,930 intervals.

## Core Techniques

1. **`ry12` transition-invariant CSR bucketing + L1 512B exact bitmap join** (`fast_engine.c`): decomposes 12of19 (1-transition) into 4,096 L1 buckets, uses 8-ZMM AVX-512 1-transition neighborhood bitmaps (`bm_any[64]`) with zero false positives, and stable LSD radix sort to preserve exact LASTZ hit ordering.
2. **32-bp `int16` AVX-512BW X-drop with algebraic zero-scan left filter** (`fast_engine.c`): single-cache-line epoch-stamped `diag_tab` + 8-step prefetch + right-first extension + exact upper-bound left rejection (`99.96%` rejected without prefix-max scans).
3. **32-lane hardware-saturated `int16`/`uint16` AVX-512BW Kogge-Stone DP** (`lz_glue/gapped_extend.c`): Ping-Pong SoA relative scores with periodic rebase, 2-cycle loop-carried horizontal gap dependency, vectorized `active != NULL` / peak-update / contiguous-pruning / masked-tail blocks, and 2 KiB L1 substitution LUT.
4. **In-process dual-socket NUMA worker pool** (`alnfill_fast.c`): eliminates `fork/exec` and temp files, parallel 2-thread gzip/FASTA loading into contiguous arenas, first-touch 2 MiB huge-page per-NUMA-node clones, LPT descending-area adaptive scheduling, and streaming 1 MiB thread-local output buffers.

## Build

Requires an x86-64 CPU with **BMI2 + AVX-512F/BW/VL/VBMI** (e.g., Intel Ice Lake / Sapphire Rapids or AMD Zen 4/5) and `zlib`.

```bash
# Auto-detects icx -> clang -> gcc
make -j

# Explicit compiler examples
make clean && make CC=clang -j
make clean && make CC=gcc -j
```

For maximum performance on Intel servers (Intel oneAPI `icx` + LTO + PGO):
```bash
source /opt/intel/oneapi/compiler/2024.0/env/vars.sh
make clean && make CC=icx CFLAGS="-O3 -xHost -flto -qopt-zmm-usage=high -fprofile-instr-generate -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -Dscore_type=I -Ilz_glue" LDFLAGS="-O3 -flto -fprofile-instr-generate -lm -lpthread -lz" -j
LLVM_PROFILE_FILE=p.profraw ./bench_1core dev_1k.pairs.bin /dev/null 0
llvm-profdata merge -output=p.profdata p.profraw
make clean && make CC=icx CFLAGS="-O3 -xHost -flto -qopt-zmm-usage=high -fprofile-instr-use=p.profdata -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -Dscore_type=I -Ilz_glue" LDFLAGS="-O3 -flto -fprofile-instr-use=p.profdata -lm -lpthread -lz" -j
```

## Usage

Drop-in replacement for `alnfill`:
```bash
./alnfill_fast -t 144 -o laz.paf target.fasta.gz query.fasta.gz intervals.txt
```

Standalone single-pair CLI:
```bash
./fast_lastz --format=PAF:wfmash --ambiguous=iupac --output=out.paf target.fa query.fa
```
