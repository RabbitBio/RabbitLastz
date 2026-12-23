#!/usr/bin/env bash
# Phase 0 whole-genome avian stepping-stone & direct dropout alignment runner on p2 (Socket 0: CPUs 0-31).
set -euo pipefail

WORK_ROOT="${1:-/home/user_home/yzk/neural_rescue_work}"
BIN_DIR="${WORK_ROOT}/bin"
DATA_DIR="${WORK_ROOT}/birds10"
PAF_DIR="${WORK_ROOT}/pafs"
HOLD_DIR="${WORK_ROOT}/holdout_chrs"
SHM_DIR="/dev/shm/yzk_nr_p0_$$"
THREADS=32

export PATH="${BIN_DIR}:${PATH}"
mkdir -p "${PAF_DIR}" "${HOLD_DIR}" "${SHM_DIR}/gix" "${SHM_DIR}/tmp"

cleanup() {
    rm -rf "${SHM_DIR}"
}
trap cleanup EXIT

SPECIES=(galGal6 aquChr2 falPer1 melUnd1 geoFor1 taeGut2 ficAlb2)

echo "=== [1/4] Building FastGA GDB + GIX indices in RAM (${SHM_DIR}/gix, threads=${THREADS}) ==="
T_START=$(date +%s)
for sp in "${SPECIES[@]}"; do
    echo "  -> Indexing ${sp} ..."
    t0=$(date +%s)
    taskset -c 0-31 "${BIN_DIR}/FAtoGDB" "${DATA_DIR}/${sp}.fa.gz" "${SHM_DIR}/gix/${sp}.1gdb"
    taskset -c 0-31 "${BIN_DIR}/GIXmake" -T${THREADS} -P"${SHM_DIR}/tmp" "${SHM_DIR}/gix/${sp}.1gdb"
    t1=$(date +%s)
    echo "     ${sp} indexed in $((t1 - t0))s"
done

run_wga_pair() {
    local tgt="$1"
    local qry="$2"
    local tag="$3"
    local save_gaps="$4"

    local out_paf_gz="${PAF_DIR}/${tgt}__${qry}.${tag}.paf.gz"
    if [[ -s "${out_paf_gz}" ]]; then
        echo "  [SKIP] ${out_paf_gz} already exists"
        return 0
    fi

    local ptmp="${SHM_DIR}/pair_${tgt}_${qry}"
    mkdir -p "${ptmp}"
    local t0=$(date +%s)

    # Note: FastGA takes <Query.gix> first, <Target.gix> second -> PAF cols 0..3=Query, 5..8=Target
    (
        cd "${ptmp}"
        taskset -c 0-31 "${BIN_DIR}/FastGA" -pafx -T${THREADS} -P"${ptmp}" \
            "${SHM_DIR}/gix/${qry}.gix" "${SHM_DIR}/gix/${tgt}.gix" > "${ptmp}/backbone.paf"
    )
    taskset -c 0-31 "${BIN_DIR}/alngap" -t${THREADS} -e0 "${ptmp}/backbone.paf" > "${ptmp}/intervals.txt"
    taskset -c 0-31 "${BIN_DIR}/rabbitlastz-fill" -t ${THREADS} \
        -p "${ptmp}/backbone.paf" \
        -o "${ptmp}/merged.paf" \
        "${DATA_DIR}/${tgt}.fa.gz" "${DATA_DIR}/${qry}.fa.gz" "${ptmp}/intervals.txt"

    if [[ "${save_gaps}" -eq 1 ]]; then
        taskset -c 0-31 pigz -p 16 -c "${ptmp}/backbone.paf"  > "${PAF_DIR}/${tgt}__${qry}.backbone.paf.gz" 2>/dev/null \
            || gzip -c "${ptmp}/backbone.paf"  > "${PAF_DIR}/${tgt}__${qry}.backbone.paf.gz"
        taskset -c 0-31 pigz -p 16 -c "${ptmp}/intervals.txt" > "${PAF_DIR}/${tgt}__${qry}.intervals.txt.gz" 2>/dev/null \
            || gzip -c "${ptmp}/intervals.txt" > "${PAF_DIR}/${tgt}__${qry}.intervals.txt.gz"
    fi
    taskset -c 0-31 pigz -p 16 -c "${ptmp}/merged.paf" > "${out_paf_gz}" 2>/dev/null \
        || gzip -c "${ptmp}/merged.paf" > "${out_paf_gz}"

    local n_bb n_iv n_tot t1
    n_bb=$(wc -l < "${ptmp}/backbone.paf")
    n_iv=$(wc -l < "${ptmp}/intervals.txt")
    n_tot=$(wc -l < "${ptmp}/merged.paf")
    t1=$(date +%s)
    echo "  [DONE] ${tgt} x ${qry} (${tag}): backbone=${n_bb} intervals=${n_iv} merged=${n_tot} in $((t1 - t0))s"
    rm -rf "${ptmp}"
}

echo "=== [2/4] Running 3 Direct Cross-Order Distant Target Pairs (saving FastGA backbones & alngap intervals) ==="
run_wga_pair galGal6 taeGut2 direct 1
run_wga_pair galGal6 ficAlb2 direct 1
run_wga_pair aquChr2 taeGut2 direct 1

echo "=== [3/4] Running 10 Phylogenetic Stepping-Stone Bridge Pairs ==="
run_wga_pair galGal6 aquChr2 bridge 0
run_wga_pair galGal6 falPer1 bridge 0
run_wga_pair aquChr2 melUnd1 bridge 0
run_wga_pair falPer1 melUnd1 bridge 0
run_wga_pair aquChr2 geoFor1 bridge 0
run_wga_pair falPer1 geoFor1 bridge 0
run_wga_pair melUnd1 taeGut2 bridge 0
run_wga_pair melUnd1 ficAlb2 bridge 0
run_wga_pair geoFor1 taeGut2 bridge 0
run_wga_pair geoFor1 ficAlb2 bridge 0

echo "=== [4/4] Extracting 5 Blind Holdout Chromosomes (chr15, chr19, chr21, chr23, chr24) for galGal6 & taeGut2 ==="
python3 - "${DATA_DIR}" "${HOLD_DIR}" <<'PY'
import gzip, os, sys
data_dir, hold_dir = sys.argv[1], sys.argv[2]
want = {"chr15", "chr19", "chr21", "chr23", "chr24"}
for sp in ["galGal6", "taeGut2"]:
    out_all = open(os.path.join(hold_dir, f"{sp}.holdout5.fa"), "w")
    cur_f = None
    with gzip.open(os.path.join(data_dir, f"{sp}.fa.gz"), "rt") as f:
        for line in f:
            if line.startswith(">"):
                if cur_f is not None:
                    cur_f.close()
                    cur_f = None
                nm = line[1:].split()[0]
                if nm in want:
                    cur_f = open(os.path.join(hold_dir, f"{sp}.{nm}.fa"), "w")
                    cur_f.write(f">{nm}\n")
                    out_all.write(f">{nm}\n")
            else:
                if cur_f is not None:
                    cur_f.write(line)
                    out_all.write(line)
    if cur_f is not None:
        cur_f.close()
    out_all.close()
print("Extracted blind holdout chromosome FASTAs to", hold_dir)
PY

T_END=$(date +%s)
echo "=== ALL PHASE 0 ALIGNMENTS COMPLETED IN $((T_END - T_START))s ==="
ls -lh "${PAF_DIR}" "${HOLD_DIR}"
