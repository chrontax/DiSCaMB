#!/usr/bin/env bash
# OS-independent image provisioning, run once at image build time:
#   1. installs micromamba into $INSTALL_PREFIX/bin (default /usr/local;
#      test-wsl.sh runs this script into its per-backend cache),
#   2. for BUILD_KIND=sycl, installs the self-built DPC++ (SYCL) toolchain at
#      DPCPP_URL unless the image already put one into $DPCPP_ROOT, and checks
#      that it has the TEST_BACKEND adapter,
#   3. creates the pyDiSCaMB environment `discamb`.
# System packages (compiler, git, curl, bzip2, tar) must already be installed.
set -euo pipefail

: "${MAMBA_ROOT_PREFIX:?}" "${BUILD_KIND:?}" "${TEST_BACKEND:?}"
INSTALL_PREFIX=${INSTALL_PREFIX:-/usr/local}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH="$INSTALL_PREFIX/bin:$PATH"

echo "==> Installing micromamba"
curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C "$INSTALL_PREFIX" bin/micromamba
micromamba --version

case "$BUILD_KIND" in
    sycl)
        : "${DPCPP_ROOT:?}"
        if [ -x "$DPCPP_ROOT/bin/clang++" ]; then
            echo "==> Using the DPC++ already in ${DPCPP_ROOT}"
        else
            "$here/install-toolchain.sh" "${DPCPP_URL:?}" "$DPCPP_ROOT"
        fi
        "$DPCPP_ROOT/bin/clang++" --version
        # Adapters are either separate libraries (cuda, hip) or built into the
        # SYCL runtime (level_zero, opencl), which only the loader trace shows.
        if [ ! -f "$DPCPP_ROOT/lib/libur_adapter_${TEST_BACKEND}.so" ]; then
            trace=$(LD_LIBRARY_PATH="$DPCPP_ROOT/lib" ONEAPI_DEVICE_SELECTOR="${TEST_BACKEND}:*" \
                SYCL_UR_TRACE=1 "$DPCPP_ROOT/bin/sycl-ls" 2>&1 || true)
            grep -q "Statically loaded adapter: ur_adapter_${TEST_BACKEND}\$" <<<"$trace" \
                || { echo "DPC++ toolchain lacks the ${TEST_BACKEND} adapter" >&2; exit 1; }
        fi
        ;;
    native) ;;
    *) echo "unknown BUILD_KIND '$BUILD_KIND' (expected native or sycl)" >&2; exit 1 ;;
esac

echo "==> Creating micromamba env discamb"
micromamba create -y -n discamb -f "$here/environment.yml"
micromamba clean -a -y
