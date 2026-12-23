#!/usr/bin/env bash
# End-to-end joint FastGA + alngap + rabbitlastz-fill whole-genome alignment workflow
# Produces unified PAF:wfmash output (backbone + sensitive LASTZ gap-fill),
# with optional UCSC Chain/Net/MAF conversion.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FAST_LASTZ_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

THREADS="$(nproc 2>/dev/null || echo 16)"
WORKDIR=""
KEEP_TMP=0
RED_MASK=0
NEURAL_RESCUE=0
MAF_OUT=""
BIN_DIR="${FASTGA_BIN_DIR:-}"
ALNFILL_BIN="${ALNFILL_BIN:-${FAST_LASTZ_DIR}/rabbitlastz-fill}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] <target.fa[.gz]> <query.fa[.gz]> <out.paf>

Joint FastGA + alngap + rabbitlastz-fill whole-genome alignment pipeline:
  1. FastGA high-identity syntenic backbone alignment      -> backbone.paf
  2. alngap inter-anchor gap extraction                    -> intervals.txt
  3. rabbitlastz-fill in-process SIMD+NUMA LASTZ gap fill  -> merged out.paf
  4. (Optional -m) PAFtoPSL + UCSC Chain/Net/Syntenic      -> out.maf

Options:
  -t INT     Number of CPU threads [${THREADS}]
  -b DIR     Directory containing FastGA, FAtoGDB, GIXmake, ALNtoPAF, alngap, PAFtoPSL
  -a PATH    Path to rabbitlastz-fill binary [${ALNFILL_BIN}]
  -w DIR     Working directory for temporary GDB/GIX/backbone files [mktemp]
  -m FILE    Also run PAFtoPSL + UCSC Chain/Net pipeline to produce syntenic MAF
  -R         Enable single-pass in-memory Red soft-masking in rabbitlastz-fill for raw assemblies
  -N         Enable Stage-2 INT8 CNN distant-homology rescue in syntenic micro-gaps (tags nr:i:1)
  -k         Keep temporary working directory
  -h         Show this help message
EOF
}

while getopts ":t:b:a:w:m:RNkh" opt; do
    case "${opt}" in
        t) THREADS="${OPTARG}" ;;
        b) BIN_DIR="${OPTARG}" ;;
        a) ALNFILL_BIN="${OPTARG}" ;;
        w) WORKDIR="${OPTARG}" ;;
        m) MAF_OUT="${OPTARG}" ;;
        R) RED_MASK=1 ;;
        N) NEURAL_RESCUE=1 ;;
        k) KEEP_TMP=1 ;;
        h) usage; exit 0 ;;
        *) usage >&2; exit 1 ;;
    esac
done
shift $((OPTIND - 1))

if [[ $# -lt 3 ]]; then
    usage >&2
    exit 1
fi

REF_FA="$(realpath "$1")"
QRY_FA="$(realpath "$2")"
OUT_PAF="$(realpath -m "$3")"

find_tool() {
    local name="$1"
    if [[ -n "${BIN_DIR}" && -x "${BIN_DIR}/${name}" ]]; then
        echo "${BIN_DIR}/${name}"
        return 0
    fi
    if command -v "${name}" >/dev/null 2>&1; then
        command -v "${name}"
        return 0
    fi
    local fallback="${FAST_LASTZ_DIR}/../bin/${name}"
    if [[ -x "${fallback}" ]]; then
        echo "${fallback}"
        return 0
    fi
    echo "[ERROR] Required tool '${name}' not found in PATH or -b BIN_DIR." >&2
    exit 1
}

FASTGA="$(find_tool FastGA)"
ALNGAP="$(find_tool alngap)"
export PATH="$(dirname "${FASTGA}"):${PATH}"

if [[ ! -x "${ALNFILL_BIN}" && -x "${FAST_LASTZ_DIR}/alnfill_fast" ]]; then
    ALNFILL_BIN="${FAST_LASTZ_DIR}/alnfill_fast"
fi
if [[ ! -x "${ALNFILL_BIN}" ]]; then
    echo "[ERROR] rabbitlastz-fill binary not found or not executable: ${ALNFILL_BIN}" >&2
    exit 1
fi

CREATED_TMP=0
if [[ -z "${WORKDIR}" ]]; then
    WORKDIR="$(mktemp -d -t fastga_lastz_XXXXXX)"
    CREATED_TMP=1
else
    mkdir -p "${WORKDIR}"
    WORKDIR="$(realpath "${WORKDIR}")"
fi

cleanup() {
    if [[ "${CREATED_TMP}" -eq 1 && "${KEEP_TMP}" -eq 0 ]]; then
        rm -rf "${WORKDIR}"
    fi
}
trap cleanup EXIT

mkdir -p "$(dirname "${OUT_PAF}")"

stage_fastga_input() {
    local src="$1"
    local role="$2"
    local stem="${src}"
    stem="${stem%.gz}"
    stem="${stem%.fasta}"
    stem="${stem%.fna}"
    stem="${stem%.fa}"
    if [[ -f "${stem}.gix" && -f "${stem}.1gdb" ]]; then
        echo "${stem}.gix"
        return 0
    fi
    local base
    base="$(basename "${src}")"
    local ext=".fa"
    case "${base}" in
        *.gz) ext=".fa.gz" ;;
        *)    ext=".fa"    ;;
    esac
    ln -sf "${src}" "${WORKDIR}/${role}${ext}"
    echo "${WORKDIR}/${role}${ext}"
}

T0=$(date +%s.%N)
FASTGA_T=$(( THREADS < 32 ? THREADS : 32 ))
echo "[1/3] Running FastGA backbone alignment (threads=${FASTGA_T})..." >&2
REF_FGA="$(stage_fastga_input "${REF_FA}" "Target")"
QRY_FGA="$(stage_fastga_input "${QRY_FA}" "Query")"
(
    cd "${WORKDIR}"
    "${FASTGA}" -pafx -T"${FASTGA_T}" -P"${WORKDIR}" "${QRY_FGA}" "${REF_FGA}" > "${WORKDIR}/Query_Target.paf"
)
T1=$(date +%s.%N)

echo "[2/3] Extracting unaligned syntenic intervals via alngap..." >&2
ALNGAP_T=$(( THREADS < 32 ? THREADS : 32 ))
"${ALNGAP}" -t"${ALNGAP_T}" -e0 "${WORKDIR}/Query_Target.paf" > "${WORKDIR}/intervals.txt"
T2=$(date +%s.%N)

echo "[3/3] Filling gaps & merging PAF via rabbitlastz-fill..." >&2
FILL_EXTRA_ARGS=()
if [[ "${RED_MASK}" -eq 1 ]]; then
    FILL_EXTRA_ARGS+=("-R")
fi
if [[ "${NEURAL_RESCUE}" -eq 1 ]]; then
    FILL_EXTRA_ARGS+=("-N")
fi
"${ALNFILL_BIN}" "${FILL_EXTRA_ARGS[@]}" -t "${THREADS}" -p "${WORKDIR}/Query_Target.paf" -o "${OUT_PAF}" \
    "${REF_FA}" "${QRY_FA}" "${WORKDIR}/intervals.txt"
T3=$(date +%s.%N)

awk -v t0="${T0}" -v t1="${T1}" -v t2="${T2}" -v t3="${T3}" 'BEGIN {
    printf("[DONE] PAF ready: FastGA=%.2fs | alngap=%.2fs | rabbitlastz-fill=%.2fs | Total=%.2fs\n",
           t1-t0, t2-t1, t3-t2, t3-t0) > "/dev/stderr"
}'

if [[ -n "${MAF_OUT}" ]]; then
    MAF_OUT="$(realpath -m "${MAF_OUT}")"
    mkdir -p "$(dirname "${MAF_OUT}")"
    PAFTOPSL="$(find_tool PAFtoPSL)"
    PSLTOCHAIN="$(find_tool pslToChain)"
    CHAINSORT="$(find_tool chainSort)"
    CHAINNET="$(find_tool chainNet)"
    NETSYNTENIC="$(find_tool netSyntenic)"
    NETTOAXT="$(find_tool netToAxt)"
    AXTSORT="$(find_tool axtSort)"
    AXTTOMAF="$(find_tool axtToMaf)"
    FATOTWOBIT="$(find_tool faToTwoBit)"
    TWOBITINFO="$(find_tool twoBitInfo)"

    echo "[4/4] Converting merged PAF -> PSL -> Chain/Net -> MAF (${MAF_OUT})..." >&2
    "${FATOTWOBIT}" "${REF_FA}" "${WORKDIR}/Target.2bit" &
    PID_2B_T=$!
    "${FATOTWOBIT}" "${QRY_FA}" "${WORKDIR}/Query.2bit" &
    PID_2B_Q=$!
    "${PAFTOPSL}" "${OUT_PAF}" > "${WORKDIR}/all.psl"
    wait "${PID_2B_T}" "${PID_2B_Q}"
    "${TWOBITINFO}" "${WORKDIR}/Target.2bit" "${WORKDIR}/Target.sizes"
    "${TWOBITINFO}" "${WORKDIR}/Query.2bit" "${WORKDIR}/Query.sizes"

    "${PSLTOCHAIN}" "${WORKDIR}/all.psl" "${WORKDIR}/all.chain"
    "${CHAINSORT}" "${WORKDIR}/all.chain" "${WORKDIR}/all.sorted.chain"
    "${CHAINNET}" "${WORKDIR}/all.sorted.chain" "${WORKDIR}/Target.sizes" "${WORKDIR}/Query.sizes" \
        "${WORKDIR}/Target.net" /dev/null
    "${NETSYNTENIC}" "${WORKDIR}/Target.net" "${WORKDIR}/Target.syn.net"
    "${NETTOAXT}" "${WORKDIR}/Target.syn.net" "${WORKDIR}/all.sorted.chain" \
        "${WORKDIR}/Target.2bit" "${WORKDIR}/Query.2bit" "${WORKDIR}/all.axt"
    "${AXTSORT}" "${WORKDIR}/all.axt" "${WORKDIR}/all.sorted.axt"
    "${AXTTOMAF}" "${WORKDIR}/all.sorted.axt" "${WORKDIR}/Target.sizes" "${WORKDIR}/Query.sizes" \
        "${MAF_OUT}"
    echo "[DONE] Syntenic MAF written to ${MAF_OUT}" >&2
fi
