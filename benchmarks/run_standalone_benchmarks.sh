#!/usr/bin/env bash
# Reproduce all standalone pairwise benchmarks in Table 1 and Supplementary Table S2
# with automatic byte-for-byte (`cmp -s`) output equivalence verification.
#
# Usage:
#   LASTZ_BIN=/path/to/lastz \
#   RLZ_BIN=./rabbitlastz \
#   RLZ_AVX2_BIN=./rabbitlastz_avx2 \
#   ./benchmarks/run_standalone_benchmarks.sh /path/to/slices out_standalone.tsv

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <slices_dir> <output.tsv>" >&2
    exit 1
fi

SDIR="$(realpath "$1")"
OUT_TSV="$(realpath -m "$2")"
LASTZ_BIN="${LASTZ_BIN:-lastz}"
RLZ_BIN="${RLZ_BIN:-$(cd "$(dirname "$0")/.." && pwd)/rabbitlastz}"
RLZ_AVX2_BIN="${RLZ_AVX2_BIN:-}"
THREADS_MT="${THREADS_MT:-32}"
TMPD="$(mktemp -d -t rlz_standalone_bench.XXXXXX)"
trap 'rm -rf "$TMPD"' EXIT

# Warm page cache
cat "$SDIR"/*.fa* >/dev/null 2>&1 || true

echo -e "case\tlines\tlastz_1t_s\tlastz_rss_kib\tavx2_1t_s\tavx2_rss_kib\tavx512_1t_s\tavx512_1t_rss_kib\tavx512_mt_s\tavx512_mt_rss_kib" > "$OUT_TSV"

run_case() {
    local name="$1"
    local run_avx2="$2"
    local th_mt="$3"
    shift 3

    /usr/bin/time -f "%e %M" -o "$TMPD/t_ref" "$LASTZ_BIN" "$@" > "$TMPD/out_ref"
    read -r ref_s ref_rss < "$TMPD/t_ref"
    local nlines
    nlines=$(wc -l < "$TMPD/out_ref")

    local avx2_s="-" avx2_rss="-"
    if [[ "$run_avx2" == "1" && -n "$RLZ_AVX2_BIN" && -x "$RLZ_AVX2_BIN" ]]; then
        /usr/bin/time -f "%e %M" -o "$TMPD/t_avx2" "$RLZ_AVX2_BIN" "$@" > "$TMPD/out_avx2"
        read -r avx2_s avx2_rss < "$TMPD/t_avx2"
        cmp -s "$TMPD/out_ref" "$TMPD/out_avx2" || { echo "[FAIL] AVX2 mismatch on $name" >&2; exit 1; }
    fi

    /usr/bin/time -f "%e %M" -o "$TMPD/t_1t" "$RLZ_BIN" "$@" > "$TMPD/out_1t"
    read -r f1_s f1_rss < "$TMPD/t_1t"
    cmp -s "$TMPD/out_ref" "$TMPD/out_1t" || { echo "[FAIL] 1t mismatch on $name" >&2; exit 1; }

    local fmt_s="-" fmt_rss="-"
    if [[ "$th_mt" != "0" ]]; then
        /usr/bin/time -f "%e %M" -o "$TMPD/t_mt" "$RLZ_BIN" "$@" --threads="$th_mt" > "$TMPD/out_mt"
        read -r fmt_s fmt_rss < "$TMPD/t_mt"
        cmp -s "$TMPD/out_ref" "$TMPD/out_mt" || { echo "[FAIL] ${th_mt}t mismatch on $name" >&2; exit 1; }
    fi

    echo "[PASS] $name: lines=$nlines | lastz=${ref_s}s | 1t=${f1_s}s | ${th_mt}t=${fmt_s}s"
    echo -e "${name}\t${nlines}\t${ref_s}\t${ref_rss}\t${avx2_s}\t${avx2_rss}\t${f1_s}\t${f1_rss}\t${fmt_s}\t${fmt_rss}" >> "$OUT_TSV"
}

# --- Table 1 (Top Panel) & Corresponding Rows in Table S2 ---
run_case "Bird_10Mx10M"          0 "$THREADS_MT" "$SDIR/melGal5_10m.fa" "$SDIR/galGal6_10m.fa" K=3000 L=3000 --format=PAF:wfmash
run_case "Bird_multiple_general" 0 "$THREADS_MT" "$SDIR/melGal5_5m_multi.fa[multiple]" "$SDIR/galGal6_5m.fa" K=3000 L=3000 --format=general-
run_case "Insect_chr2L"          0 "$THREADS_MT" "$SDIR/dm6_chr2L.fa" "$SDIR/dyak_chr2L.fa" K=3000 L=3000 --format=PAF:wfmash
run_case "Insect_multiple"       0 "$THREADS_MT" "$SDIR/dm6_5m_multi.fa[multiple]" "$SDIR/dyak_5m.fa" K=3000 L=3000 --format=PAF:wfmash
run_case "Mammal_10Mx10M"        0 "$THREADS_MT" "$SDIR/hg38_10m.fa" "$SDIR/mm39_10m.fa" K=3000 L=3000 --format=PAF:wfmash
run_case "Mammal_20Mx20M_14of22" 0 "$THREADS_MT" "$SDIR/hg38_20m.fa" "$SDIR/mm39_20m.fa" --seed=14of22 K=3000 L=3000 --format=PAF:wfmash
run_case "Plant_LTR_20Mx20M"     0 "$THREADS_MT" "$SDIR/sorghum_20m.fa" "$SDIR/rice_20m.fa" K=3000 L=3000 --format=PAF:wfmash
run_case "Plant_unmasked_5Mx5M"  0 "$THREADS_MT" "$SDIR/sorghum_5m.fa[unmask]" "$SDIR/rice_5m.fa[unmask]" --seed=14of22 K=4500 L=4500 --format=PAF:wfmash

# --- Additional Extended Benchmarks in Supplementary Table S2 ---
run_case "Bird_5Mx5M_maf"        1 "$THREADS_MT" "$SDIR/mg0_5m.fa" "$SDIR/gg0_5m.fa" --format=maf
run_case "Bird_5Mx5M_fastga"     1 "$THREADS_MT" "$SDIR/mg0_5m.fa" "$SDIR/gg0_5m.fa" --ambiguous=iupac --ambiguous=n --format=PAF:wfmash
run_case "Bird_5Mx5M_14of22"      1 "$THREADS_MT" "$SDIR/mg0_5m.fa" "$SDIR/gg0_5m.fa" --seed=14of22 --format=PAF:wfmash
run_case "Bird_15Mx15M_step10"   0 "$THREADS_MT" "$SDIR/mg0_15m.fa" "$SDIR/gg0_15m.fa" --step=10 --chain --format=maf
run_case "Bird_multiple_maf"     0 "$THREADS_MT" "$SDIR/melGal5_5m_multi.fa[multiple]" "$SDIR/galGal6_5m.fa" --format=maf

# Direct .fa.gz streaming benchmark (16t vs gzip -dc + single-thread lastz)
/usr/bin/time -f "%e %M" -o "$TMPD/t_gz_ref" bash -c '
    gzip -dc "$1" > "$3/tmp_t.fa" && gzip -dc "$2" > "$3/tmp_q.fa" &&
    "$4" "$3/tmp_t.fa" "$3/tmp_q.fa" --ambiguous=iupac --ambiguous=n --format=PAF:wfmash &&
    rm -f "$3/tmp_t.fa" "$3/tmp_q.fa"
' _ "$SDIR/mg0_5m.fa.gz" "$SDIR/gg0_5m.fa.gz" "$TMPD" "$LASTZ_BIN" > "$TMPD/out_gz_ref"
read -r gz_ref_s gz_ref_rss < "$TMPD/t_gz_ref"
/usr/bin/time -f "%e %M" -o "$TMPD/t_gz_1t" "$RLZ_BIN" "$SDIR/mg0_5m.fa.gz" "$SDIR/gg0_5m.fa.gz" --ambiguous=iupac --ambiguous=n --format=PAF:wfmash > "$TMPD/out_gz_1t"
read -r gz_1t_s gz_1t_rss < "$TMPD/t_gz_1t"
cmp -s "$TMPD/out_gz_ref" "$TMPD/out_gz_1t"
/usr/bin/time -f "%e %M" -o "$TMPD/t_gz_16t" "$RLZ_BIN" "$SDIR/mg0_5m.fa.gz" "$SDIR/gg0_5m.fa.gz" --ambiguous=iupac --ambiguous=n --format=PAF:wfmash --threads=16 > "$TMPD/out_gz_16t"
read -r gz_16t_s gz_16t_rss < "$TMPD/t_gz_16t"
cmp -s "$TMPD/out_gz_ref" "$TMPD/out_gz_16t"
echo -e "Bird_5Mx5M_gz\t$(wc -l < "$TMPD/out_gz_ref")\t${gz_ref_s}\t${gz_ref_rss}\t-\t-\t${gz_1t_s}\t${gz_1t_rss}\t${gz_16t_s}\t${gz_16t_rss}" >> "$OUT_TSV"

echo "All standalone benchmarks completed -> $OUT_TSV"
