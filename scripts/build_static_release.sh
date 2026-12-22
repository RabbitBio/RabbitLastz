#!/usr/bin/env bash
# Build a zero-dependency standalone Linux x86-64 static release bundle containing
# AVX-512 (Ice Lake+ / Zen 4+), AVX-512BW (Skylake / Cascade Lake), AVX2 (Haswell+ / Zen 2+),
# and Scalar tiers behind a zero-overhead static CPUID + XGETBV execv launcher.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION="${1:-v1.2.0}"
CC_BIN="${CC:-gcc}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/dist}"
PKG_NAME="rabbitlastz-${VERSION}-linux-x86_64-static"

TMP_BUILD="$(mktemp -d -t rlz_static_rel_XXXXXX)"
cleanup() {
    rm -rf "${TMP_BUILD}"
}
trap cleanup EXIT

STAGE_DIR="${TMP_BUILD}/${PKG_NAME}"
mkdir -p "${STAGE_DIR}/libexec" "${STAGE_DIR}/dropin" "${STAGE_DIR}/scripts" "${STAGE_DIR}/docs" "${OUT_DIR}"

echo "=== Building standalone static RabbitLastz ${VERSION} (CC=${CC_BIN}, jobs=${JOBS}) ==="

for isa in avx512 avx512bw avx2 scalar; do
    echo "  [1/3] Compiling static engine tier: ISA=${isa} ..."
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

    install -m 0755 "${WDIR}/rabbitlastz"      "${STAGE_DIR}/libexec/rabbitlastz-${isa}"
    install -m 0755 "${WDIR}/rabbitlastz-fill" "${STAGE_DIR}/libexec/rabbitlastz-fill-${isa}"
done

echo "  [2/3] Compiling baseline x86-64 static CPUID auto-dispatchers ..."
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

TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"
echo "  [3/3] Packaging ${TARBALL} ..."
tar -C "${TMP_BUILD}" -czf "${TARBALL}" "${PKG_NAME}"
(
    cd "${OUT_DIR}"
    sha256sum "${PKG_NAME}.tar.gz" > SHA256SUMS.txt
)

echo "=== Static release bundle ready ==="
ls -lh "${TARBALL}" "${OUT_DIR}/SHA256SUMS.txt"
cat "${OUT_DIR}/SHA256SUMS.txt"
