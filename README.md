# `fast_lastz` & `alnfill_fast`

High-performance AVX-512BW/VBMI/VBMI2 + BMI2 + NUMA-aware in-process LASTZ gap-filling engine, maintaining **100% bit-for-bit sorted PAF equivalence** to upstream LASTZ `1.04.61` (`--format=PAF:wfmash --ambiguous=iupac`) and `alnfill`, with **zero external library dependencies** beyond standard `-lm -lpthread` (vendors `libdeflate v1.22`).

## Highlights (M5, Dual-Socket Intel Xeon Platinum 8373C / `icx` 2024.0 + LTO + PGO)

- **Single-core speedup (`14.26×`)** on 1,003 chicken (`galGal6`) vs turkey (`melGal5`) intervals (`dev_1k`, `taskset -c 0`): `44.558 s` → **`3.125 s`** (`seed+xdrop` `15.83×`, `gapped` DP `13.45×` ≈ **`2.04 G cells/s/core`**).
- **Whole-genome speedup on 3 avian pairs** (`.fasta.gz` input, dual-socket 72c/144t):
  - **`galGal6` × `melGal5`** (Turkey, 651,930 intervals, 12,228 T area, 1,275,643 aligns, 896.9 MB PAF):
    - Upstream `alnfill -t 72` (`/dev/shm`): **`1,208.42 s`** (`user = 43,994 s`, `sys = 41,840 s`)
    - `alnfill_fast -t 72`: **`40.43 s`** (`load = 1.84 s`, `clone = 0.06 s`, `align = 38.39 s`, `sys = 4.44 s`, **29.89×** total, Peak RSS `8.78 GB`)
    - `alnfill_fast -t 144`: **`34.52 s`** (`align = 32.46 s`, **35.01×** total / **36.89×** align, 99.85% load balance, Peak RSS `13.18 GB`)
  - **`galGal6` × `Ficedula albicollis`** (`GCA_000247815.2`, 265,977 intervals, 14,966 T area, 654,767 aligns, 543.7 MB PAF):
    - Upstream `alnfill -t 72` (`/dev/shm`): **`496.96 s`** (`user = 30,817 s`, `sys = 3,980 s`)
    - `alnfill_fast -t 72`: **`33.51 s`** (`load = 1.75 s`, `clone = 0.06 s`, `align = 31.64 s`, `sys = 4.45 s`, **14.83×** total / **15.35×** align, Peak RSS `8.26 GB`)
    - `alnfill_fast -t 144`: **`29.54 s`** (`align = 26.96 s`, **16.82×** total / **18.01×** align, 99.74% load balance, Peak RSS `12.22 GB`)
  - **`galGal6` × `Passer domesticus`** (`GCA_036417665.1`, 251,257 intervals, 11,586 T area, 526,160 aligns, 557.5 MB PAF):
    - Upstream `alnfill -t 72` (`/dev/shm`): **`348.78 s`** (`user = 21,069 s`, `sys = 3,024 s`)
    - `alnfill_fast -t 72`: **`28.40 s`** (`load = 1.85 s`, `clone = 0.07 s`, `align = 26.42 s`, `sys = 4.09 s`, **12.28×** total / **12.74×** align, Peak RSS `8.40 GB`)
    - `alnfill_fast -t 144`: **`24.80 s`** (`align = 22.49 s`, **14.06×** total / **14.97×** align, 99.0% load balance, Peak RSS `12.16 GB`)
- **100% Bit-for-Bit Exactness**: verified identical full-genome sorted PAF SHA-256 against unmodified upstream `alnfill` + `lastz 1.04.61` across **all 1,169,164 intervals / 2,456,570 alignments / 2.00 GB PAF** on all three species pairs (`melGal5`: `d7be776b...`, `F. albicollis`: `08527e32...`, `P. domesticus`: `62933a62...`).

## Core Techniques

1. **Zero-Call Leaf AVX-512BW X-drop Batch Kernel** (`fast_engine.c`):
   - Pre-shifts `t_cls` (`cls << 3`) once in `prep` (`vpor + vpmovzxbw + vpermi2w` per 32 bp) and vectorizes reverse/reverse-complement via 2-cycle AVX-512VBMI `VPERMB + VPERMI2B`.
   - Interleaves 64-bp left bounds (`M_ub_64` and `drop_after_seed = S[63] - S[18]` via zero-`PHADDD` dual horizontal sum) into the right-32bp prefix-scan latency shadow, paired with `r_ub = v_m[31] >= v_m[stop_k]` to reject **89.1%** of hits in one shot.
   - Defers the `0.35%` surviving HSP candidates into a chunked `HspCand` buffer so `run_xdrop_batch_leaf` is a **100% leaf function with zero `callq` instructions**, keeping all 7 ZMM constants and loop pointers permanently in registers across millions of hits.
2. **Single-Stream `q_pk32` CSR Bucketing + 8-Tier Pinned-ZMM Join** (`fast_engine.c`):
   - Packs query bucket entries into a single `uint32_t ((pos2 << 12) | ag12)` array (`q_len < 1M`, with automatic split-array fallback for `q_len >= 1M`), halving scatter write cache lines (`4,096` vs `8,192`) and eliminating hit-time position loads.
   - Pins 1–8 ZMM target registers (`tn <= 256`, covering **99%** of queries) with 3-instruction `VPTESTNMW`, 2-query unrolling (`tn <= 128`), branch-predictable `nz` non-zero chunk bitmasks, branchless `32 - _lzcnt_u32(xv)`, AVX-512VBMI fast-skip direct search for small windows, and adaptive L1d-resident `9+9` / `8+8+8`-bit fused LSD radix sort.
3. **32-Lane Segmented Kogge-Stone `int16`/`uint16` AVX-512BW Gapped DP** (`lz_glue/gapped_extend.c`):
   - 5-step Segmented Kogge-Stone prefix-max scan (`s1..s16` bitmask barriers) handles arbitrary non-contiguous pruning patterns in 100% pure AVX-512BW across both main blocks and masked tails, with out-of-line `noinline` scalar fallback eliminating ZMM stack spills (`>2.0 G cells/s/core`).
4. **Vendored `libdeflate` + AVX-512VBMI2 `VPCOMPRESSB` Loader + 16-Thread Hugepage NUMA Pool** (`fasta_io.h`, `alnfill_fast.c`):
   - Zero-copy `mmap` + multi-member `gzip`/`bgzip`/stream `libdeflate` decompression + `VPCOMPRESSB` sequence stripping directly into 2 MiB hugepage arenas on Node 0 (`4.8–5.3 s` → `1.75–1.85 s`), 16-thread parallel first-touch 2 MiB hugepage NUMA cloning (`0.65 s` → `0.06 s`), fast `mmap` interval parsing, and LPT descending-area scheduling.

## Build

Requires an x86-64 CPU with **BMI2 + AVX-512F/BW/VL/VBMI** (and optional AVX-512VBMI2, e.g., Intel Ice Lake / Sapphire Rapids or AMD Zen 4/5). Zero external libraries required beyond `-lm -lpthread`.

```bash
# Auto-detects icx -> clang -> gcc
make -j

# Explicit compiler examples
make clean && make CC=clang -j
make clean && make CC=gcc -j
```

For maximum performance on Intel servers (Intel oneAPI `icx` + LTO + single-thread PGO):
```bash
source /opt/intel/oneapi/compiler/2024.0/env/vars.sh
BASE="-O3 -xHost -flto -qopt-zmm-usage=high -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -Dscore_type=I -Ilz_glue -Ithird_party/libdeflate"
make clean && make CC=icx CFLAGS="$BASE -fprofile-instr-generate=pgo_%p.profraw" LDFLAGS="-O3 -flto -fprofile-instr-generate=pgo_%p.profraw -lm -lpthread" -j
./bench_1core dev_1k.pairs.bin /dev/null 0
llvm-profdata merge -output=pgo.profdata pgo_*.profraw
make clean && make CC=icx CFLAGS="$BASE -fprofile-instr-use=pgo.profdata" LDFLAGS="-O3 -flto -fprofile-instr-use=pgo.profdata -lm -lpthread" -j
```

## Usage

Drop-in replacement for `alnfill` (supports `.fa`, `.fa.gz`, `bgzip`, `.txt`, `.txt.gz`, and `-` stdin):
```bash
./alnfill_fast -t 144 -o laz.paf target.fasta.gz query.fasta.gz intervals.txt
```

Standalone single-pair CLI:
```bash
./fast_lastz --format=PAF:wfmash --ambiguous=iupac --output=out.paf target.fa[.gz] query.fa[.gz]
```
