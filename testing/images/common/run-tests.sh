#!/usr/bin/env bash
# Container entrypoint: prepares the pyDiSCaMB source, builds it into the
# discamb environment (BUILD_KIND=native: system compiler; sycl: DPC++ for
# $SYCL_TARGETS), checks that it imports and, for sycl, that the SYCL runtime
# sees a $TEST_BACKEND device, then runs pytest over lib/discamb/testing/tests.
#
# test-wsl.sh runs it natively, outside a container, with the paths below set.
#
# Two builds exist side by side:
#   test build       installed into the discamb environment; for sycl it is
#                    the SYCL build that runs Engine4 (CPU_v4) on the GPU
#   reference build  SYCL=OFF with OpenMP, the CPU-FP64 reference (Engine3).
#                    For native it is the test build; for sycl it is a second
#                    build installed into $REF_SITE, selected by PYTHONPATH.
#
# Inputs (environment):
#   WORK_DIR       where the source is copied and built (default /work)
#   RESULTS_DIR    where results go (default /results)
#   SOURCE_DIR     the pyDiSCaMB tree for SOURCE_MODE=local (default /src)
#   SOURCE_MODE    local (default): copy the pyDiSCaMB tree at $SOURCE_DIR
#                  git: clone PYDISCAMB_REPO@PYDISCAMB_REF and replace the
#                       lib/discamb submodule with DISCAMB_REPO@DISCAMB_REF
#   PYTEST_ARGS    extra arguments passed to pytest (word-split)
#   DEBUG          1: also print the setup log (always written to
#                  /results/setup.log); otherwise only pytest output and errors
#   HOST_UID/GID   owner given to files written to /results
set -euo pipefail

SOURCE_MODE=${SOURCE_MODE:-local}
PYDISCAMB_REPO=${PYDISCAMB_REPO:-https://github.com/discamb-project/pyDiSCaMB.git}
PYDISCAMB_REF=${PYDISCAMB_REF:-main}
DISCAMB_REPO=${DISCAMB_REPO:-https://github.com/chrontax/DiSCaMB.git}
DISCAMB_REF=${DISCAMB_REF:-main}
PYTEST_ARGS=${PYTEST_ARGS:-}
DEBUG=${DEBUG:-0}

ENV_EXEC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env-exec"
ENV_PREFIX="$MAMBA_ROOT_PREFIX/envs/discamb"
SOURCE_DIR=${SOURCE_DIR:-/src}
SRC=${WORK_DIR:-/work}/src
BUILD=${WORK_DIR:-/work}/build
REF_BUILD=${WORK_DIR:-/work}/build-ref
REF_SITE=${WORK_DIR:-/work}/ref-site
RESULTS=${RESULTS_DIR:-/results}
CACHE=${CACHE:-/cache}
SETUP_LOG="$RESULTS/setup.log"
TAG="$TEST_SYSTEM-$TEST_BACKEND"

log() {
    local line
    line=$(printf '[%s %s] %s' "$(date +%H:%M:%S)" "$TAG" "$*")
    printf '%s\n' "$line" >>"$SETUP_LOG"
    if [ "$DEBUG" = 1 ]; then printf '%s\n' "$line"; fi
}
die() {
    printf '[%s] ERROR: %s\n' "$TAG" "$*" >>"$SETUP_LOG"
    printf '[%s] ERROR: %s (setup log: setup.log)\n' "$TAG" "$*" >&2
    exit 1
}

# Only when the mount shows the host user as owner (rootful docker): under
# rootless docker/podman container root already is the host user. Never fatal,
# so a failed chown cannot replace the test result as the exit status.
fix_results_owner() {
    if [ -n "${HOST_UID:-}" ] && [ -d "$RESULTS" ] \
        && [ "$(stat -c %u "$RESULTS")" = "$HOST_UID" ]; then
        chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" "$RESULTS" \
            || printf '[%s] WARNING: could not chown %s to %s\n' "$TAG" "$RESULTS" "$HOST_UID" >&2
    fi
}
trap fix_results_owner EXIT

prepare_source() {
    case "$SOURCE_MODE" in
        local)
            [ -f "$SOURCE_DIR/pyproject.toml" ] || die "no pyDiSCaMB tree at $SOURCE_DIR"
            log "copying local source tree from $SOURCE_DIR"
            mkdir -p "$SRC"
            tar -C "$SOURCE_DIR" \
                --exclude=./build \
                --exclude=./lib/discamb/build \
                --exclude=./lib/discamb/testing/results \
                --exclude=./lib/discamb/testing/cache \
                --exclude=.cache \
                --exclude=__pycache__ \
                -cf - . | tar -C "$SRC" -xf -
            ;;
        git)
            log "cloning $PYDISCAMB_REPO@$PYDISCAMB_REF"
            git clone --quiet "$PYDISCAMB_REPO" "$SRC"
            git -C "$SRC" checkout --quiet "$PYDISCAMB_REF"
            git -C "$SRC" submodule set-url lib/discamb "$DISCAMB_REPO"
            git -C "$SRC" submodule update --quiet --init --recursive data/MATTS lib/pybind11_json
            log "replacing lib/discamb with $DISCAMB_REPO@$DISCAMB_REF"
            rm -rf "$SRC/lib/discamb"
            git clone --quiet "$DISCAMB_REPO" "$SRC/lib/discamb"
            git -C "$SRC/lib/discamb" checkout --quiet "$DISCAMB_REF"
            ;;
        *)
            die "unknown SOURCE_MODE '$SOURCE_MODE' (expected local or git)"
            ;;
    esac
    grep -q 'SYCL' "$SRC/lib/discamb/src/Scattering/CMakeLists.txt" \
        || die "lib/discamb has no SYCL build option; is it the chrontax/DiSCaMB fork?"
}

# pip_build <label> <logfile> <env...> -- <pip install args...>
pip_build() {
    local label=$1 logfile=$2
    shift 2
    local -a extra_env=()
    while [ "$1" != -- ]; do extra_env+=("$1"); shift; done
    shift
    log "building pyDiSCaMB ($label) (log: $(basename "$logfile"))"
    local start=$SECONDS
    if ! env "${extra_env[@]}" "$ENV_EXEC" python -m pip install "$@" >"$logfile" 2>&1; then
        tail -n 60 "$logfile" >&2
        die "pyDiSCaMB ($label) build failed"
    fi
    log "pyDiSCaMB ($label) built in $((SECONDS - start))s"
}

build_discamb() {
    local -a common=(-v "$SRC"
        -C "cmake.define.DISCAMB_BUILD_TESTS=OFF"
        -C "cmake.define.CMAKE_EXPORT_COMPILE_COMMANDS=ON")
    local -a args=("${common[@]}" -C "build-dir=$BUILD")
    local -a extra_env=()

    if [ "$BUILD_KIND" = sycl ]; then
        args+=(
            -C "cmake.define.CMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++"
            -C "cmake.define.SYCL=ON"
            -C "cmake.define.TAAM_WITH_GPU_IMP_26=ON"
            -C "cmake.define.SYCL_INCLUDE_DIR=$DPCPP_ROOT/include"
            -C "cmake.define.SYCL_LIBRARY_DIR=$DPCPP_ROOT/lib"
            -C "cmake.define.SYCL_TARGETS=$SYCL_TARGETS"
            -C "cmake.define.CMAKE_CXX_FLAGS=-I$ENV_PREFIX/include"
        )
        # clang links libomp from the env; it is not on the system linker path.
        extra_env=(LIBRARY_PATH="$ENV_PREFIX/lib")
    fi

    pip_build "$BUILD_KIND" "$RESULTS/build.log" "${extra_env[@]}" -- "${args[@]}"

    if [ "$BUILD_KIND" = sycl ]; then
        # CPU-FP64 reference: system compiler, OpenMP, no SYCL, no Engine4.
        rm -rf "$REF_SITE"
        pip_build reference "$RESULTS/build-ref.log" -- "${common[@]}" \
            -C "build-dir=$REF_BUILD" -C "cmake.define.SYCL=OFF" \
            --no-deps --target "$REF_SITE"
        export DISCAMB_TEST_REF_SITE="$REF_SITE"
        export DISCAMB_TEST_REF_BUILD_DIR="$REF_BUILD"
    else
        export DISCAMB_TEST_REF_SITE=""
        export DISCAMB_TEST_REF_BUILD_DIR="$BUILD"
    fi
    export DISCAMB_TEST_BUILD_DIR="$BUILD"
}

check_build() {
    "$ENV_EXEC" python -c 'import pydiscamb' || die "pydiscamb does not import"
    if [ -n "$DISCAMB_TEST_REF_SITE" ]; then
        PYTHONPATH="$DISCAMB_TEST_REF_SITE" "$ENV_EXEC" python -c 'import pydiscamb' \
            || die "reference pydiscamb does not import"
    fi
    log "pydiscamb imports"
    [ "$BUILD_KIND" = sycl ] || return 0

    local devices
    devices=$("$ENV_EXEC" "$DPCPP_ROOT/bin/sycl-ls" 2>&1) \
        || die "sycl-ls failed: $devices"
    log "sycl-ls:"$'\n'"$devices"
    grep -q "^\[$TEST_BACKEND:" <<<"$devices" \
        || die "SYCL runtime sees no $TEST_BACKEND device (is the GPU passed to the container?)"
}

run_tests() {
    local tests_dir="$SRC/lib/discamb/testing/tests"
    [ -d "$tests_dir" ] || die "test directory $tests_dir does not exist"

    export DISCAMB_TEST_ENV_EXEC="$ENV_EXEC"
    export DISCAMB_TEST_SYSTEM="$TEST_SYSTEM"
    export DISCAMB_TEST_BACKEND="$TEST_BACKEND"
    export DISCAMB_TEST_BUILD="$BUILD_KIND"
    export DISCAMB_TEST_RESULTS="$RESULTS"
    export DISCAMB_TEST_SOURCE="$SRC"
    mkdir -p "$CACHE"
    export DISCAMB_TEST_CACHE="$CACHE"

    local -a extra=()
    read -r -a extra <<<"$PYTEST_ARGS"

    log "running pytest in $tests_dir"
    local rc=0
    (cd "$tests_dir" && "$ENV_EXEC" python -m pytest -v -s -p no:cacheprovider -rA \
        --junitxml="$RESULTS/junit.xml" "${extra[@]}" .) || rc=$?
    # pytest exit code 5 means no tests were collected.
    if [ "$rc" -eq 5 ]; then
        printf '[%s] no tests collected\n' "$TAG"
        rc=0
    fi
    return "$rc"
}

mkdir -p "$RESULTS"
log "build: $BUILD_KIND${DPCPP_URL:+ (DPC++ ${DPCPP_URL##*/})}, source mode: $SOURCE_MODE"
prepare_source
build_discamb
check_build
run_tests
log "all tests passed"
