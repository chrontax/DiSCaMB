#!/usr/bin/env bash
# Container entrypoint: prepares the pyDiSCaMB source, for sycl checks with
# check-backend.sh that the GPU runtime matches the DPC++ toolchain, builds it
# into the discamb environment with build-pydiscamb.sh (BUILD_KIND=native: system
# compiler; sycl: DPC++ for $SYCL_TARGETS), checks that it imports and, for
# sycl, that the SYCL runtime sees a $TEST_BACKEND device, then runs pytest over
# lib/discamb/sycl-test/tests the way it is run by hand, inside env-exec.
#
# test-wsl.sh runs it natively, outside a container, with the paths below set.
#
# pyDiSCaMB is built once. A sycl build runs Engine4 (CPU_v4) on the GPU and,
# from the same module, the CPU-FP64 reference (Engine3, OpenMP).
#
# Inputs (environment):
#   WORK_DIR       where the source is copied and built (default /work)
#   RESULTS_DIR    where results go (default /results)
#   SOURCE_DIR     the pyDiSCaMB tree for SOURCE_MODE=local (default /src)
#   SOURCE_MODE    local (default): copy the pyDiSCaMB tree at $SOURCE_DIR
#                  git: clone PYDISCAMB_REPO@PYDISCAMB_REF and replace the
#                       lib/discamb submodule with DISCAMB_REPO@DISCAMB_REF
#   PYTEST_ARGS    extra arguments passed to pytest (word-split)
#   PYTEST_COLOR   pytest --color value (default auto; the callers pass yes
#                  when their console is a terminal, which pytest cannot see)
#   DEBUG          1: also print the setup log (always written to
#                  /results/setup.log) and run pytest verbosely (-v -s -rA);
#                  otherwise only pytest's progress dots, failures (with what
#                  the failed tests printed), the speedup summary and errors
#                  are printed; what every test prints is kept in
#                  /results/junit.xml
#   HOST_UID/GID   owner given to files written to /results
set -euo pipefail

SOURCE_MODE=${SOURCE_MODE:-local}
PYDISCAMB_REPO=${PYDISCAMB_REPO:-https://github.com/discamb-project/pyDiSCaMB.git}
PYDISCAMB_REF=${PYDISCAMB_REF:-main}
DISCAMB_REPO=${DISCAMB_REPO:-https://github.com/chrontax/DiSCaMB.git}
DISCAMB_REF=${DISCAMB_REF:-main}
PYTEST_ARGS=${PYTEST_ARGS:-}
DEBUG=${DEBUG:-0}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_EXEC="$HERE/env-exec"
SOURCE_DIR=${SOURCE_DIR:-/src}
SRC=${WORK_DIR:-/work}/src
BUILD=${WORK_DIR:-/work}/build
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
                --exclude=./lib/discamb/sycl-test/results \
                --exclude=./lib/discamb/sycl-test/cache \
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

check_backend() {
    [ "$BUILD_KIND" = sycl ] || return 0
    local out
    out=$("$ENV_EXEC" "$HERE/check-backend.sh" "$TEST_BACKEND" 2>&1) || die "$out"
    log "$out"
}

build_discamb() {
    local logfile="$RESULTS/build.log" start=$SECONDS
    log "building pyDiSCaMB ($BUILD_KIND) (log: $(basename "$logfile"))"
    if ! "$ENV_EXEC" "$HERE/build-pydiscamb.sh" "$SRC" "$BUILD" >"$logfile" 2>&1; then
        tail -n 60 "$logfile" >&2
        die "pyDiSCaMB ($BUILD_KIND) build failed"
    fi
    log "pyDiSCaMB ($BUILD_KIND) built in $((SECONDS - start))s"
}

check_build() {
    "$ENV_EXEC" python -c 'import pydiscamb' || die "pydiscamb does not import"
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
    local tests_dir="$SRC/lib/discamb/sycl-test/tests"
    [ -d "$tests_dir" ] || die "test directory $tests_dir does not exist"

    local -a extra=() output=(-v -s -rA)
    read -r -a extra <<<"$PYTEST_ARGS"
    if [ "$DEBUG" != 1 ]; then
        output=(-q --tb=short --disable-warnings)
    fi

    log "running pytest in $tests_dir"
    local rc=0
    (cd "$tests_dir" && "$ENV_EXEC" python -m pytest "${output[@]}" \
        --color="${PYTEST_COLOR:-auto}" -p no:cacheprovider \
        --results-dir "$RESULTS" --cache-dir "$CACHE" \
        --junitxml="$RESULTS/junit.xml" -o junit_logging=all "${extra[@]}" .) || rc=$?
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
check_backend
build_discamb
check_build
run_tests
log "all tests passed"
