#!/usr/bin/env bash
# Runs the discamb test suite natively inside an Ubuntu WSL2 distro, without
# docker (docker tests are for Linux machines, see test-linux.sh): one run per
# backend usable here, cpu (native build) always, GPU backends (sycl build)
# when a dedicated GPU for them is present; integrated GPUs are not supported.
#
# It reuses the docker setup: a backend's settings are the ENV of its
# images/ubuntu-<backend>/Dockerfile, images/common/provision.sh installs
# micromamba, DPC++ and the environment into a per-backend cache (redone only
# when the provisioning inputs change), and images/common/run-tests.sh builds
# pyDiSCaMB and runs pytest. Installs no system packages; the prerequisites per
# backend are in README.md.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGES_DIR="$SCRIPT_DIR/images"
COMMON_DIR="$IMAGES_DIR/common"
SUPPORTED_BACKENDS=(cuda hip level_zero cpu)

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- pytest-args...]

Options:
  -b, --backends LIST     comma-separated backends to restrict to (default: all
                          detected; supported: ${SUPPORTED_BACKENDS[*]})
  -p, --pydiscamb-dir DIR pyDiSCaMB tree to test (default: $(cd "$SCRIPT_DIR/../../.." && pwd))
  -o, --output-dir DIR    where logs and results go (default: sycl-test/results/<timestamp>)
  -c, --cache-dir DIR     where micromamba, DPC++ and the environments go
                          (default: \${XDG_CACHE_HOME:-~/.cache}/discamb-testing)
  -g, --git               test sources cloned from git instead of the local tree;
                          honours PYDISCAMB_REPO, PYDISCAMB_REF, DISCAMB_REPO, DISCAMB_REF
  -d, --debug             also show progress, provisioning, setup and verbose
                          pytest output (always saved under the output directory)
  -h, --help              show this help
EOF
}

DEBUG=0
log() { if [ "$DEBUG" = 1 ]; then printf '==> %s\n' "$*"; fi; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

# Display adapter names as Windows reports them, one per line. WSL2 shows no
# PCI bus and no per-GPU device node, so these names are what tells which GPUs
# exist and whether they are dedicated.
windows_gpus=""
load_windows_gpus() {
    local ps=powershell.exe
    command -v "$ps" >/dev/null || ps=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
    windows_gpus=$("$ps" -NoProfile -NonInteractive -Command \
        '(Get-CimInstance Win32_VideoController).Name' 2>/dev/null | tr -d '\r') || true
    if [ -z "$windows_gpus" ]; then
        warn "cannot list GPUs through Windows ($ps; is WSL interop enabled?); hip and level_zero will be skipped"
        return 0
    fi
    log "Windows GPUs: $(paste -sd ';' <<<"$windows_gpus")"
}

# windows_dedicated_gpu <dedicated ERE> <vendor ERE> <backend>: succeeds when
# Windows reports a GPU whose name matches the dedicated pattern; warns when
# the vendor only has integrated GPUs here.
windows_dedicated_gpu() {
    if grep -Eq "$1" <<<"$windows_gpus"; then return 0; fi
    if grep -Eq "$2" <<<"$windows_gpus"; then
        warn "only integrated GPUs match $3 ($(grep -E "$2" <<<"$windows_gpus" | paste -sd ';')); integrated GPUs are not supported; skipping $3"
    fi
    return 1
}

# Backend convention: detect_<backend> succeeds when that backend's dedicated
# GPU and the Linux-side runtime it needs are present; otherwise it warns with
# what to install (when the GPU is there) and fails.

# The CUDA toolkit is needed at build time: DPC++ compiles for nvptx64 against
# /usr/local/cuda, which must be at least the CUDA version of the ubuntu-cuda
# image (the minimum the tests support). The driver is the Windows one
# (libcuda, nvidia-smi in /usr/lib/wsl/lib); check-backend.sh checks that it
# supports the toolkit's CUDA version.
detect_cuda() {
    local want have
    want=$(sed -n 's/^ARG CUDA_VERSION=\([0-9]*\.[0-9]*\).*/\1/p' "$IMAGES_DIR/ubuntu-cuda/Dockerfile")
    if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
        if grep -q NVIDIA <<<"$windows_gpus"; then
            warn "Windows reports an NVIDIA GPU but nvidia-smi does not work in WSL (Windows NVIDIA driver too old?); skipping cuda"
        fi
        return 1
    fi
    if [ "$DEBUG" = 1 ]; then nvidia-smi -L | sed 's/^/    /'; fi
    if [ ! -x /usr/local/cuda/bin/nvcc ]; then
        warn "NVIDIA GPU found but no CUDA toolkit in /usr/local/cuda; install cuda-toolkit-${want/./-} or newer, up to the CUDA version nvidia-smi reports (see README.md; never a Linux driver); skipping cuda"
        return 1
    fi
    have=$(/usr/local/cuda/bin/nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\),.*/\1/p')
    if [ "$(printf '%s\n' "$want" "$have" | sort -V | head -n1)" != "$want" ]; then
        warn "/usr/local/cuda is CUDA $have, older than CUDA $want, the minimum the tests support; install cuda-toolkit-${want/./-} or newer, up to the CUDA version nvidia-smi reports (see README.md), and point /usr/local/cuda at it; skipping cuda"
        return 1
    fi
}

# ROCm 7.x with librocdxg, which reaches the GPU through the Windows driver
# (/dev/dxg); 7.x because the DPC++ HIP adapter links libamdhip64.so.7 (the
# legacy ROCm 6.x WSL runtime cannot load it). HIP code is compiled ahead of
# time for the architectures rocminfo reports (amd_gpu_<gfx>, one per GPU).
hip_sycl_targets=""
detect_hip() {
    windows_dedicated_gpu 'Radeon.*\b(RX|PRO)\b' 'AMD|Radeon' hip || return 1
    if [ ! -e /opt/rocm/lib/libamdhip64.so.7 ]; then
        warn "dedicated Radeon GPU found but no ROCm 7.x in /opt/rocm (the DPC++ HIP adapter needs libamdhip64.so.7); install ROCm 7.2.x and librocdxg, see README.md; skipping hip"
        return 1
    fi
    if [ ! -e /opt/rocm/lib/librocdxg.so ]; then
        warn "dedicated Radeon GPU found but no librocdxg in /opt/rocm/lib (ROCm's WSL bridge to the Windows driver); install the rocdxg-roct package from github.com/ROCm/librocdxg releases; skipping hip"
        return 1
    fi
    hip_sycl_targets=$(/opt/rocm/bin/rocminfo 2>/dev/null \
        | awk '$1 == "Name:" && $2 ~ /^gfx[0-9a-f]+$/ { print "amd_gpu_" $2 }' | sort -u | paste -sd ',')
    if [ -z "$hip_sycl_targets" ]; then
        warn "dedicated Radeon GPU found but rocminfo sees no GPU agent (librocdxg not loaded, or the Windows Adrenalin driver older than 26.2.2?); skipping hip"
        return 1
    fi
    log "hip: SYCL_TARGETS=$hip_sycl_targets"
}

# Intel compute-runtime (Level Zero), the same packages as the ubuntu image.
detect_level_zero() {
    windows_dedicated_gpu 'Arc\(TM\) (Pro )?[AB][0-9]' 'Intel' level_zero || return 1
    if ! /sbin/ldconfig -p | grep -q 'libze_intel_gpu\.so'; then
        warn "dedicated Arc GPU found but no Level Zero GPU driver; install libze1 libze-intel-gpu1 intel-opencl-icd from ppa:kobuk-team/intel-graphics; skipping level_zero"
        return 1
    fi
}

detect_cpu() { return 0; }

# image_env <Dockerfile>: the KEY=VALUE pairs of its ENV instruction, with
# ${ARG} references replaced by the ARG defaults. These are the backend's
# settings (TEST_BACKEND, BUILD_KIND, SYCL_TARGETS, DPCPP_URL, runtime
# switches), so the docker and WSL runs cannot drift apart.
image_env() {
    awk '
        $1 == "ARG" { split($2, a, "="); arg[a[1]] = a[2]; next }
        $1 == "ENV" { inenv = 1; $1 = "" }
        inenv {
            cont = ($NF == "\\")
            if (cont) $NF = ""
            for (i = 1; i <= NF; i++) {
                eq = index($i, "=")
                if (eq == 0) continue
                key = substr($i, 1, eq - 1); value = substr($i, eq + 1)
                if (value ~ /^\$\{[A-Za-z_]+\}$/) value = arg[substr(value, 3, length(value) - 3)]
                print key "=" value
            }
            if (!cont) inenv = 0
        }' "$1"
}

backends_arg=""
PYDISCAMB_DIR="$SCRIPT_DIR/../../.."
OUTPUT_DIR="$SCRIPT_DIR/results/$(date +%Y%m%d-%H%M%S)"
CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/discamb-testing"
SOURCE_MODE=local
pytest_args=()

while [ $# -gt 0 ]; do
    case "$1" in
        -b|--backends) backends_arg=${2:?}; shift 2 ;;
        -p|--pydiscamb-dir) PYDISCAMB_DIR=${2:?}; shift 2 ;;
        -o|--output-dir) OUTPUT_DIR=${2:?}; shift 2 ;;
        -c|--cache-dir) CACHE_DIR=${2:?}; shift 2 ;;
        -g|--git) SOURCE_MODE=git; shift ;;
        -d|--debug) DEBUG=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; pytest_args=("$@"); break ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
done

grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null \
    || die "not running inside WSL2; on Linux use test-linux.sh"
os_release() { sed -n "s/^$1=//p" /etc/os-release | tr -d '"'; }
# Ubuntu 24.04 or newer: 24.04 is the system of the ubuntu docker images and
# the one the self-built DPC++ toolchain is built for.
MIN_UBUNTU=24.04
ubuntu_version=$(os_release VERSION_ID)
[ "$(os_release ID)" = ubuntu ] && [ -n "$ubuntu_version" ] \
    && [ "$(printf '%s\n' "$MIN_UBUNTU" "$ubuntu_version" | sort -V | head -n1)" = "$MIN_UBUNTU" ] \
    || die "only Ubuntu $MIN_UBUNTU or newer is supported on WSL2 (this distro: $(os_release PRETTY_NAME)); install it with: wsl --install Ubuntu-$MIN_UBUNTU"

missing=()
for tool in curl tar bzip2 zstd git gcc g++ make; do
    command -v "$tool" >/dev/null || missing+=("$tool")
done
[ ${#missing[@]} -eq 0 ] \
    || die "missing ${missing[*]}; install: sudo apt install build-essential git curl ca-certificates bzip2 tar zstd"

# nvidia-smi and the Windows drivers' libraries live here; WSL usually puts
# it on PATH, but not in every shell.
export PATH="/usr/lib/wsl/lib:$PATH"
# ROCm before 7.13 loads librocdxg (hip under WSL) only when asked to.
export HSA_ENABLE_DXG_DETECTION=1

if [ "$SOURCE_MODE" = local ]; then
    PYDISCAMB_DIR=$(cd "$PYDISCAMB_DIR" && pwd)
    grep -q '^name = "pydiscamb"' "$PYDISCAMB_DIR/pyproject.toml" 2>/dev/null \
        || die "$PYDISCAMB_DIR is not a pyDiSCaMB tree"
fi

load_windows_gpus

log "detecting GPU backends"
backends=()
for b in "${SUPPORTED_BACKENDS[@]}"; do
    if [ -n "$backends_arg" ] && [[ ",$backends_arg," != *",$b,"* ]]; then
        continue
    fi
    if "detect_$b"; then
        log "backend $b: available"
        backends+=("$b")
    fi
done
[ ${#backends[@]} -gt 0 ] || die "no usable backend found"

mkdir -p "$OUTPUT_DIR" "$CACHE_DIR"
OUTPUT_DIR=$(cd "$OUTPUT_DIR" && pwd)
CACHE_DIR=$(cd "$CACHE_DIR" && pwd)
for dir in "$OUTPUT_DIR" "$CACHE_DIR" "${PYDISCAMB_DIR:-}"; do
    case "$dir" in
        /mnt/[a-z]/*) warn "$dir is on a Windows drive, which makes builds very slow; use the WSL filesystem" ;;
    esac
done
trap 'exit 130' INT TERM

# Colors and the terminal width for pytest, whose output is piped and so sees
# no terminal: its progress dots are colored and fill the console's lines.
pytest_term_env=(PYTEST_COLOR=no)
if [ -t 1 ]; then
    pytest_term_env=(PYTEST_COLOR=yes "COLUMNS=$(tput cols 2>/dev/null || echo 80)")
fi

# run_logged <tag> <logfile> <show> <cmd...>: runs cmd with its output in
# logfile, and on the console when show=1: line by line with a [tag] prefix
# under --debug, else as it comes (pytest's progress dots arrive without a
# newline), the log then stripped of color codes.
run_logged() {
    local tag=$1 logfile=$2 show=$3 rc
    shift 3
    set +e
    if [ "$show" = 1 ] && [ "$DEBUG" = 1 ]; then
        "$@" 2>&1 | tee "$logfile" | sed -u "s/^/[$tag] /"
        rc=${PIPESTATUS[0]}
    elif [ "$show" = 1 ]; then
        "$@" 2>&1 | tee "$logfile"
        rc=${PIPESTATUS[0]}
        sed -i 's/\x1b\[[0-9;]*[mK]//g' "$logfile"
    else
        "$@" >"$logfile" 2>&1
        rc=$?
    fi
    set -e
    return "$rc"
}

# provision <tag> <prefix> <logfile>: runs provision.sh into <prefix> unless
# the stamp there matches its current inputs; a partial install is redone.
provision() {
    local tag=$1 prefix=$2 logfile=$3 stamp
    stamp=$({ cat "$COMMON_DIR/provision.sh" "$COMMON_DIR/environment.yml"
        printf '%s\n' "$BUILD_KIND" "${DPCPP_URL:-}"; } \
        | sha256sum | cut -d' ' -f1)
    if [ "$(cat "$prefix/.provisioned" 2>/dev/null)" = "$stamp" ]; then
        log "[$tag] provisioned in $prefix"
        return 0
    fi
    log "[$tag] provisioning into $prefix"
    rm -rf "$prefix"
    mkdir -p "$prefix"
    run_logged "$tag" "$logfile" "$DEBUG" "$COMMON_DIR/provision.sh" || return 1
    printf '%s\n' "$stamp" >"$prefix/.provisioned"
}

# run_backend <backend>: provisions and tests one backend with the settings
# of its ubuntu image. Runs in a subshell, so the settings stay local to it.
run_backend() {
    local backend=$1 tag="ubuntu-$1" key value
    local dockerfile="$IMAGES_DIR/ubuntu-$backend/Dockerfile"
    local prefix="$CACHE_DIR/$backend" result_dir="$OUTPUT_DIR/ubuntu-$backend"
    mkdir -p "$result_dir"
    [ -f "$dockerfile" ] || { warn "no image definition $dockerfile"; return 3; }

    while IFS='=' read -r key value; do
        case "$key" in
            MAMBA_ROOT_PREFIX|DPCPP_ROOT|DEBIAN_FRONTEND) ;;
            *) export "$key=$value" ;;
        esac
    done < <(image_env "$dockerfile")
    export INSTALL_PREFIX="$prefix" MAMBA_ROOT_PREFIX="$prefix/micromamba" \
        DPCPP_ROOT="$prefix/dpcpp" PATH="$prefix/bin:$PATH"
    if [ "$backend" = hip ]; then
        export SYCL_TARGETS="$hip_sycl_targets" \
            LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi

    if ! provision "$tag" "$prefix" "$result_dir/provision.log"; then
        if [ "$DEBUG" != 1 ]; then
            tail -n 30 "$result_dir/provision.log" | sed "s/^/[$tag] /" >&2
        fi
        return 4
    fi

    rm -rf "$prefix/work"
    log "[$tag] running tests"
    run_logged "$tag" "$result_dir/run.log" 1 env \
        WORK_DIR="$prefix/work" RESULTS_DIR="$result_dir" SOURCE_DIR="$PYDISCAMB_DIR" \
        CACHE="$prefix/cache" \
        TEST_SYSTEM=ubuntu SOURCE_MODE="$SOURCE_MODE" \
        PYTEST_ARGS="${pytest_args[*]}" "${pytest_term_env[@]}" DEBUG="$DEBUG" \
        "$COMMON_DIR/run-tests.sh"
}

declare -a summary=()
failures=0

for backend in "${backends[@]}"; do
    tag="ubuntu-$backend"
    printf '==> %s\n' "$tag"
    start=$SECONDS
    rc=0
    (run_backend "$backend") || rc=$?
    case "$rc" in
        0) summary+=("$tag: PASSED ($((SECONDS - start))s)") ;;
        3) summary+=("$tag: MISSING IMAGE DEFINITION") ;;
        4) summary+=("$tag: PROVISIONING FAILED (see $OUTPUT_DIR/$tag/provision.log)") ;;
        *) summary+=("$tag: FAILED ($((SECONDS - start))s, see $OUTPUT_DIR/$tag/run.log)") ;;
    esac
    [ "$rc" -eq 0 ] || failures=$((failures + 1))
done

printf '==> summary (wsl, results in %s)\n' "$OUTPUT_DIR"
printf '    %s\n' "${summary[@]}"
[ "$failures" -eq 0 ]
