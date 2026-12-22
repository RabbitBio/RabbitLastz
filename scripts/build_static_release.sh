#!/usr/bin/env bash
# Build zero-dependency standalone Linux x86-64 static release bundles:
#   1. Universal auto-dispatch bundle containing AVX-512 (Ice Lake+ / Zen 4+),
#      AVX-512BW (Skylake / Cascade Lake), AVX2 (Haswell+ / Zen 2+), and Scalar
#      tiers behind a zero-overhead static CPUID + XGETBV execv launcher.
#   2. Individual standalone per-ISA bundles (avx512, avx512bw, avx2, scalar)
#      containing direct static rabbitlastz / rabbitlastz-fill binaries with no
#      launcher wrapper.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION="${1:-v1.3.1}"
CC_BIN="${CC:-gcc}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/dist}"
PKG_NAME="rabbitlastz-${VERSION}-linux-x86_64-static"
ISAS=(avx512 avx512bw avx2 scalar)

TMP_BUILD="$(mktemp -d -t rlz_static_rel_XXXXXX)"
cleanup() {
    rm -rf "${TMP_BUILD}"
}
trap cleanup EXIT

STAGE_DIR="${TMP_BUILD}/${PKG_NAME}"
mkdir -p "${STAGE_DIR}/libexec" "${STAGE_DIR}/dropin" "${STAGE_DIR}/scripts" "${STAGE_DIR}/docs" "${OUT_DIR}"

echo "=== Building standalone static RabbitLastz ${VERSION} (CC=${CC_BIN}, jobs=${JOBS}) ==="

for isa in "${ISAS[@]}"; do
    echo "  [1/4] Compiling static engine tier: ISA=${isa} ..."
    WDIR="${TMP_BUILD}/build_${isa}"
    mkdir -p "${WDIR}"
    tar -C "${ROOT_DIR}" \
        --exclude='.git' \
        --exclude='dist' \
        --exclude='dropin' \
        --exclude='*.o' \
        --exclude='rabbitlastz' \
        --exclude='rabbitlastz-fill' \
        --exclude='bench_1core' \
        -cf - . | tar -C "${WDIR}" -xf -

    make -C "${WDIR}" -j"${JOBS}" \
        CC="${CC_BIN}" \
        ISA="${isa}" \
        EXTRA_LDFLAGS="-static" \
        rabbitlastz rabbitlastz-fill

    strip "${WDIR}/rabbitlastz" "${WDIR}/rabbitlastz-fill"

    # Verify zero dynamic library linkage
    if ldd "${WDIR}/rabbitlastz" 2>&1 | grep -qvE "not a dynamic executable|statically linked"; then
        echo "[ERROR] ${WDIR}/rabbitlastz is not statically linked!" >&2
        ldd "${WDIR}/rabbitlastz" >&2 || true
        exit 1
    fi
    if ldd "${WDIR}/rabbitlastz-fill" 2>&1 | grep -qvE "not a dynamic executable|statically linked"; then
        echo "[ERROR] ${WDIR}/rabbitlastz-fill is not statically linked!" >&2
        ldd "${WDIR}/rabbitlastz-fill" >&2 || true
        exit 1
    fi

    # Install into universal auto-dispatch bundle
    install -m 0755 "${WDIR}/rabbitlastz"      "${STAGE_DIR}/libexec/rabbitlastz-${isa}"
    install -m 0755 "${WDIR}/rabbitlastz-fill" "${STAGE_DIR}/libexec/rabbitlastz-fill-${isa}"

    # Stage standalone per-ISA bundle (direct static binaries, no launcher)
    ISA_PKG="rabbitlastz-${VERSION}-linux-x86_64-${isa}-static"
    ISA_STAGE="${TMP_BUILD}/${ISA_PKG}"
    mkdir -p "${ISA_STAGE}/dropin" "${ISA_STAGE}/scripts" "${ISA_STAGE}/docs"
    install -m 0755 "${WDIR}/rabbitlastz"      "${ISA_STAGE}/rabbitlastz"
    install -m 0755 "${WDIR}/rabbitlastz-fill" "${ISA_STAGE}/rabbitlastz-fill"
    ln -sfn ../rabbitlastz      "${ISA_STAGE}/dropin/lastz"
    ln -sfn ../rabbitlastz-fill "${ISA_STAGE}/dropin/alnfill"
    install -m 0755 "${ROOT_DIR}/scripts/run_fastga_lastz_paf.sh" "${ISA_STAGE}/scripts/run_fastga_lastz_paf.sh"
    install -m 0644 "${ROOT_DIR}/README.md"      "${ISA_STAGE}/README.md"
    install -m 0644 "${ROOT_DIR}/LICENSE"        "${ISA_STAGE}/LICENSE"
    install -m 0644 "${ROOT_DIR}/docs/MANUAL.md"    "${ISA_STAGE}/docs/MANUAL.md"
    install -m 0644 "${ROOT_DIR}/docs/MANUAL_ZH.md" "${ISA_STAGE}/docs/MANUAL_ZH.md"
done

echo "  [2/4] Compiling baseline x86-64 static CPUID auto-dispatchers ..."
"${CC_BIN}" -O2 -mno-sse4.1 -mno-avx -Wall -Wextra -static \
    -DTARGET_PROG_NAME="\"rabbitlastz\"" \
    "${ROOT_DIR}/scripts/isa_dispatch.c" -o "${STAGE_DIR}/rabbitlastz"
"${CC_BIN}" -O2 -mno-sse4.1 -mno-avx -Wall -Wextra -static \
    -DTARGET_PROG_NAME="\"rabbitlastz-fill\"" \
    "${ROOT_DIR}/scripts/isa_dispatch.c" -o "${STAGE_DIR}/rabbitlastz-fill"
strip "${STAGE_DIR}/rabbitlastz" "${STAGE_DIR}/rabbitlastz-fill"

ln -sfn ../rabbitlastz      "${STAGE_DIR}/dropin/lastz"
ln -sfn ../rabbitlastz-fill "${STAGE_DIR}/dropin/alnfill"

install -m 0755 "${ROOT_DIR}/scripts/run_fastga_lastz_paf.sh" "${STAGE_DIR}/scripts/run_fastga_lastz_paf.sh"
install -m 0644 "${ROOT_DIR}/README.md"      "${STAGE_DIR}/README.md"
install -m 0644 "${ROOT_DIR}/LICENSE"        "${STAGE_DIR}/LICENSE"
install -m 0644 "${ROOT_DIR}/docs/MANUAL.md"    "${STAGE_DIR}/docs/MANUAL.md"
install -m 0644 "${ROOT_DIR}/docs/MANUAL_ZH.md" "${STAGE_DIR}/docs/MANUAL_ZH.md"

TARBALLS=("${PKG_NAME}.tar.gz")
echo "  [3/4] Packaging universal bundle ${OUT_DIR}/${PKG_NAME}.tar.gz ..."
tar -C "${TMP_BUILD}" -czf "${OUT_DIR}/${PKG_NAME}.tar.gz" "${PKG_NAME}"

echo "  [4/4] Packaging standalone per-ISA bundles ..."
for isa in "${ISAS[@]}"; do
    ISA_PKG="rabbitlastz-${VERSION}-linux-x86_64-${isa}-static"
    tar -C "${TMP_BUILD}" -czf "${OUT_DIR}/${ISA_PKG}.tar.gz" "${ISA_PKG}"
    TARBALLS+=("${ISA_PKG}.tar.gz")
done

(
    cd "${OUT_DIR}"
    sha256sum "${TARBALLS[@]}" > SHA256SUMS.txt
)

echo "=== Static release bundles ready ==="
(
    cd "${OUT_DIR}"
    ls -lh "${TARBALLS[@]}" SHA256SUMS.txt
)
cat "${OUT_DIR}/SHA256SUMS.txt"
