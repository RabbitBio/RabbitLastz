# `fast_lastz` & `alnfill_fast`

High-performance AVX-512BW/VBMI + BMI2 + NUMA-aware in-process LASTZ gap-filling engine, maintaining **100% bit-for-bit sorted PAF equivalence** to upstream LASTZ `1.04.61` (`--format=PAF:wfmash --ambiguous=iupac`) and `alnfill`.

## Highlights (M4D, Intel Xeon Platinum 8373C / `icx` 2024.0 + LTO + PGO)

- **Single-core speedup (`13.28×`)** on 1,003 chicken (`galGal6`) vs turkey (`melGal5`) intervals (`dev_1k`, `taskset -c 0`): `44.558 s` → **`3.355 s`** (`seed+xdrop` `14.59×`, `gapped` DP `12.66×` ≈ `1.92 G cells/s/core`).
- **Whole-genome speedup on 3 avian pairs** (`.fasta.gz` input, dual-socket 72c/144t):
  - **`galGal6` × `melGal5`** (Turkey, 651,930 intervals, 12,228 T area, 1,275,643 aligns):
    - Upstream `alnfill -t 72` (`/dev/shm`): **`1,208.42 s`** (`sys = 41,840 s`)
    - `alnfill_fast -t 72`: **`46.55 s`** (`align = 40.98 s`, `sys = 4.42 s`, **25.96×**, Peak RSS `8.93 GB`)
    - `alnfill_fast -t 144`: **`40.55 s`** (`align = 34.94 s`, **29.80×**, 99.86% load balance, Peak RSS `13.35 GB`)
  - **`galGal6` × `Ficedula albicollis`** (`GCA_000247815.2`, 265,977 intervals, 14,966 T area, 654,767 aligns, 543.7 MB PAF):
    - Upstream `alnfill -t 72` (`/dev/shm`): **`496.96 s`** (`user = 30,817 s`, `sys = 3,980 s`)
    - `alnfill_fast -t 72`: **`39.11 s`** (`align = 33.84 s`, `sys = 4.57 s`, **12.71×** total / **14.35×** align, Peak RSS `8.33 GB`)
    - `alnfill_fast -t 144`: **`34.53 s`** (`align = 29.21 s`, **14.39×** total / **16.63×** align, 99.76% load balance, Peak RSS `12.36 GB`)
  - **`galGal6` × `Passer domesticus`** (`GCA_036417665.1`, 251,257 intervals, 11,586 T area, 526,160 aligns, 557.5 MB PAF):
    - Upstream `alnfill -t 72` (`/dev/shm`): **`348.78 s`** (`user = 21,069 s`, `sys = 3,024 s`)
    - `alnfill_fast -t 72`: **`34.12 s`** (`align = 28.10 s`, `sys = 3.76 s`, **10.22×** total / **11.98×** align, Peak RSS `8.46 GB`)
    - `alnfill_fast -t 144`: **`30.10 s`** (`align = 24.07 s`, **11.59×** total / **13.99×** align, 99.08% load balance, Peak RSS `12.40 GB`)
- **100% Bit-for-Bit Exactness**: verified identical full-genome sorted PAF SHA-256 against unmodified upstream `alnfill` + `lastz 1.04.61` across **all 1,169,164 intervals / 2,456,570 alignments / 2.00 GB PAF** on all three species pairs (`melGal5`: `d7be776b...`, `F. albicollis`: `08527e32...`, `P. domesticus`: `62933a62...`).

## Core Techniques

1. **`ry12` transition-invariant CSR bucketing + 6-tier pinned-ZMM & L1 bitmap join** (`fast_engine.c`):
   - 4,096-bucket `ry12` CSR scatter with `MADV_HUGEPAGE` on `>= 2 MiB` buffers.
   - 1–6 pinned ZMM registers (`tn <= 192`, covering ~96% of queries) using 3-instruction `vpxor + vpsubw + vptestnmw` (`_mm512_testn_epi16_mask`), 2-query unrolling on `tn <= 32`, and branchless `32 - _lzcnt_u32(xv)` transition-rank extraction.
   - Compact 8 KiB L1 `uint16_t ag_head16`/`ag_next16` + 512 B exact 8-ZMM `bm_any[64]` + branchless 6-bit high-half mask for `tn > 192`, followed by L1d-resident 8-bit (256-bin) fused single-pass histogram LSD radix sort.
2. **Pre-shifted `t_cls` + Interleaved Right-32 / Single-Shot Left-64 AVX-512BW X-drop** (`fast_engine.c`):
   - Pre-shifts `t_cls` by `<< 3` once during `prep`, cutting every 32-bp score index lookup to 1 `vpor` + 1 `vpmovzxbw` + 1 `vpermi2w`.
   - Interleaves independent 64-bp left bounds (`M_ub_64` and exact `drop_after_seed = S[63] - S[18]`, computed via zero-`PHADDD` dual horizontal sum) into the right-32bp prefix-scan latency shadow, paired with `r_ub = v_m[31] >= v_m[stop_k]` to reject **89.1%** of all seed hits in one shot without `stop_k` shuffle dependencies.
   - Single-cache-line epoch-stamped `diag_tab` with 12-step lookahead 3-line prefetching.
3. **32-lane Segmented Kogge-Stone `int16`/`uint16` AVX-512BW Gapped DP** (`lz_glue/gapped_extend.c`):
   - 5-step Segmented Kogge-Stone prefix-max scan (`s1..s16` bitmask barriers) handles arbitrary non-contiguous pruning patterns in 100% pure AVX-512BW across both main blocks and masked tails, with out-of-line `noinline` scalar fallback keeping all ZMM constants register-resident (zero stack spills).
   - Ping-Pong SoA relative scores with periodic rebase and 2 KiB L1 substitution LUT.
4. **In-process dual-socket NUMA worker pool** (`alnfill_fast.c`):
   - Eliminates `fork/exec` and temp files, parallel 2-thread gzip/FASTA loading into contiguous arenas, first-touch 2 MiB huge-page per-NUMA-node clones, LPT descending-area adaptive scheduling, and streaming 1 MiB thread-local output buffers.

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
BASE="-O3 -xHost -flto -qopt-zmm-usage=high -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -Dscore_type=I -Ilz_glue"
make clean && make CC=icx CFLAGS="$BASE -fprofile-instr-generate=pgo_%p.profraw" LDFLAGS="-O3 -flto -fprofile-instr-generate=pgo_%p.profraw -lm -lpthread -lz" -j
./bench_1core dev_1k.pairs.bin /dev/null 0
llvm-profdata merge -output=pgo.profdata pgo_*.profraw
make clean && make CC=icx CFLAGS="$BASE -fprofile-instr-use=pgo.profdata" LDFLAGS="-O3 -flto -fprofile-instr-use=pgo.profdata -lm -lpthread -lz" -j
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
