#!/usr/bin/env bash
# check-backend.sh <cuda|hip|level_zero>: checks, before pyDiSCaMB is built,
# that the GPU runtime installed here is compatible with the self-built DPC++
# toolchain in $DPCPP_ROOT, so a version mismatch stops the run with a message
# instead of failing inside the tests. run-tests.sh runs it (in the docker
# images and under WSL) through env-exec; by hand, run it with the
# LD_LIBRARY_PATH the tests use.
#
#   cuda        the adapter's driver libraries and driver-API symbols resolve
#               against the installed NVIDIA driver, and the driver supports
#               the CUDA toolkit in $CUDA_PATH (default /usr/local/cuda) that
#               compiles the kernels (PTX newer than the driver cannot be JIT-
#               compiled: CUDA_ERROR_UNSUPPORTED_PTX_VERSION).
#   hip         the adapter's HIP runtime (libamdhip64.so.7, libamd_comgr.so.3:
#               ROCm 7.x) and its versioned symbols resolve.
#   level_zero  the Level Zero loader (libze_loader.so.1) and Intel's GPU
#               driver (libze_intel_gpu.so.1) are installed; the adapter is
#               built into the SYCL runtime and loads them at run time.
set -euo pipefail

backend=${1:?usage: check-backend.sh cuda|hip|level_zero}
: "${DPCPP_ROOT:?}"
fail() { printf 'backend check (%s): %s\n' "$backend" "$*" >&2; exit 1; }

# adapter_resolves <what it needs>: every library and symbol the backend's
# adapter links against is provided by the runtime installed here.
adapter_resolves() {
    local lib="$DPCPP_ROOT/lib/libur_adapter_$backend.so" missing
    [ -f "$lib" ] || fail "DPC++ toolchain in $DPCPP_ROOT has no $backend adapter"
    missing=$(ldd -r "$lib" 2>&1 | grep -E 'not found|undefined symbol' || true)
    [ -z "$missing" ] || fail "the DPC++ $backend adapter does not load against the runtime installed here; it needs $1. Unresolved:"$'\n'"$(head -n 10 <<<"$missing")"
}

# have_lib <soname>: found on LD_LIBRARY_PATH or in the linker cache.
have_lib() {
    local dir
    for dir in ${LD_LIBRARY_PATH//:/ }; do [ -e "$dir/$1" ] && return 0; done
    "$(command -v ldconfig || echo /sbin/ldconfig)" -p | grep -q " $1 "
}

# at_least <version> <minimum>
at_least() { [ "$(printf '%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }

case "$backend" in
    cuda)
        adapter_resolves "the NVIDIA driver's libcuda.so.1 and libnvidia-ml.so.1, new enough for the CUDA version the toolchain was built with"
        cuda=${CUDA_PATH:-/usr/local/cuda}
        [ -x "$cuda/bin/nvcc" ] || fail "no CUDA toolkit in $cuda (needed to compile the kernels)"
        toolkit=$("$cuda/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p')
        # "CUDA Version: X" up to driver 6xx, "CUDA UMD Version: X" from 620 on
        driver=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9.]*\).*/\2/p' | head -n1)
        [ -n "$toolkit" ] || fail "cannot read the CUDA toolkit version from $cuda/bin/nvcc"
        [ -n "$driver" ] || fail "cannot read the CUDA version the driver supports from nvidia-smi"
        at_least "$driver" "$toolkit" \
            || fail "the NVIDIA driver supports CUDA $driver, but the kernels are compiled with the CUDA $toolkit toolkit in $cuda; update the driver (to one supporting CUDA $toolkit) or use a toolkit no newer than $driver"
        echo "backend check (cuda): driver supports CUDA $driver, toolkit $toolkit"
        ;;
    hip)
        adapter_resolves "ROCm 7.x (libamdhip64.so.7, libamd_comgr.so.3)"
        echo "backend check (hip): ROCm $(cat /opt/rocm/.info/version 2>/dev/null || echo '7.x')"
        ;;
    level_zero)
        have_lib libze_loader.so.1 || fail "no Level Zero loader (libze_loader.so.1)"
        have_lib libze_intel_gpu.so.1 || fail "no Intel GPU Level Zero driver (libze_intel_gpu.so.1, Intel compute-runtime)"
        echo "backend check (level_zero): loader and Intel GPU driver found"
        ;;
    *) fail "unknown backend (expected cuda, hip or level_zero)" ;;
esac
