#!/usr/bin/env bash
# Builds pyDiSCaMB with pip into the Python environment that runs this script,
# the way the tests expect it. run-tests.sh calls it through env-exec; by hand,
# run it with the environment activated:
#   BUILD_KIND=native build-pydiscamb.sh <pyDiSCaMB dir> [build dir]
#   BUILD_KIND=sycl DPCPP_ROOT=<DPC++> SYCL_TARGETS=nvptx64-nvidia-cuda \
#       build-pydiscamb.sh <pyDiSCaMB dir> [build dir]
# BUILD_KIND=native uses the system compiler; sycl uses DPC++'s clang++ and
# compiles Engine4 (TAAM_WITH_GPU_IMP_26) for $SYCL_TARGETS. The build dir
# (default <pyDiSCaMB dir>/build) is reused by later builds.
set -euo pipefail

usage="usage: BUILD_KIND=native|sycl $(basename "$0") <pyDiSCaMB dir> [build dir]"
src=${1:?$usage}
build_dir=${2:-$src/build}
prefix=$(python -c 'import sys; print(sys.prefix)')

args=(-v "$src"
    -C "cmake.define.DISCAMB_BUILD_TESTS=OFF"
    -C "build-dir=$build_dir")

case "${BUILD_KIND:-}" in
    native) ;;
    sycl)
        : "${DPCPP_ROOT:?sycl builds need DPCPP_ROOT}" "${SYCL_TARGETS:?sycl builds need SYCL_TARGETS}"
        args+=(
            -C "cmake.define.CMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++"
            -C "cmake.define.SYCL=ON"
            -C "cmake.define.TAAM_WITH_GPU_IMP_26=ON"
            -C "cmake.define.SYCL_INCLUDE_DIR=$DPCPP_ROOT/include"
            -C "cmake.define.SYCL_LIBRARY_DIR=$DPCPP_ROOT/lib"
            -C "cmake.define.SYCL_TARGETS=$SYCL_TARGETS"
            # without a higher inline threshold clang keeps sto_scattering::gFunction<l>
            # out of line and CPU-FP64 (Engine3) runs 1.2-1.4x slower than with gcc
            -C "cmake.define.CMAKE_CXX_FLAGS=-I$prefix/include -mllvm -inline-threshold=2000"
        )
        # clang links libomp from the env; it is not on the system linker path.
        export LIBRARY_PATH="$prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
        ;;
    *) echo "$usage" >&2; exit 2 ;;
esac

exec python -m pip install "${args[@]}"
