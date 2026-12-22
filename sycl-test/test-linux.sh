#!/usr/bin/env bash
# Runs the discamb test suite in docker containers: one container per
# (linux system x backend) pair, for every backend usable on this machine: cpu
# (native build) always, GPU backends (sycl build) when their GPU is present.
# Installs nothing on the host; requires docker and, for CUDA, the NVIDIA
# driver plus NVIDIA Container Toolkit; for hip the amdgpu kernel driver
# (/dev/kfd); for level_zero the i915 or xe kernel driver (/dev/dri).
# Integrated GPUs are not supported and never passed to containers. Linux
# machines only; inside WSL2 use test-wsl.sh.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IMAGES_DIR="$SCRIPT_DIR/images"
IMAGE_PREFIX=discamb-test
SUPPORTED_BACKENDS=(cuda hip level_zero cpu)

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- pytest-args...]

Options:
  -s, --systems LIST      comma-separated systems to test (default: every
                          images/<system>-<backend> directory)
  -b, --backends LIST     comma-separated backends to restrict to (default: all
                          detected; supported: ${SUPPORTED_BACKENDS[*]})
  -p, --pydiscamb-dir DIR pyDiSCaMB tree to test (default: $(cd "$SCRIPT_DIR/../../.." && pwd))
  -o, --output-dir DIR    where logs and results go (default: sycl-test/results/<timestamp>)
  -c, --cache-dir DIR     reference results reused between runs (default: sycl-test/cache)
  -g, --git               test sources cloned from git instead of the local tree;
                          honours PYDISCAMB_REPO, PYDISCAMB_REF, DISCAMB_REPO, DISCAMB_REF
  -d, --debug             also show progress, image builds, container setup and
                          verbose pytest output (always saved under the output
                          directory)
      --gpu-counters      give GPU containers CAP_SYS_ADMIN so Nsight Compute can
                          read the GPU performance counters (test_ps7)
  -h, --help              show this help
EOF
}

DEBUG=0
log() { if [ "$DEBUG" = 1 ]; then printf '==> %s\n' "$*"; fi; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

# Backend plugin convention: detect_<backend> succeeds when that GPU backend is
# usable here; docker_gpu_args_<backend> prints the docker run flags exposing it.

pci_vendor_present() {
    command -v lspci >/dev/null && lspci -nn | grep -Eq "\[(0300|0302|0380)\]:.*\[$1:"
}

cuda_gpu_args=()

# Not `--gpus all`: Docker 29 resolves it through CDI and fails with
# "AMD CDI spec not found" unless an NVIDIA CDI spec exists, so the access
# method the toolkit set up on this host is chosen explicitly.
detect_cuda() {
    if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
        if pci_vendor_present 10de; then
            warn "NVIDIA GPU found on PCI bus but nvidia-smi does not work (driver missing?); skipping cuda"
        fi
        return 1
    fi
    if [ "$DEBUG" = 1 ]; then nvidia-smi -L | sed 's/^/    /'; fi

    if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
        cuda_gpu_args=(--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all)
    elif docker info --format '{{json .DiscoveredDevices}}' 2>/dev/null | grep -q 'nvidia.com/gpu' \
        || grep -qs 'nvidia.com/gpu' /etc/cdi/* /var/run/cdi/*; then
        cuda_gpu_args=(--device nvidia.com/gpu=all)
    else
        warn "docker has neither the 'nvidia' runtime nor an NVIDIA CDI spec; one-time setup (root):"
        warn "  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
        warn "  or: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
        warn "skipping cuda"
        return 1
    fi
    log "cuda: docker GPU access via ${cuda_gpu_args[*]}"
}

docker_gpu_args_cuda() { printf '%s\n' "${cuda_gpu_args[@]}"; }

# KFD gfx_target_version (e.g. 90012, 110000) -> LLVM name (gfx90c, gfx1100).
gfx_name() {
    local v=$1
    printf 'gfx%d%d%x\n' $((v / 10000)) $((v / 100 % 100)) $((v % 100))
}

hip_gpu_args=()

# HIP code is compiled ahead of time, so the container gets the host's GPU
# architectures as SYCL_TARGETS (amd_gpu_<gfx>, one per distinct GPU).
# Integrated GPUs (APUs) report local_mem_size 0 and are skipped; only the
# dedicated GPUs' render nodes are passed.
detect_hip() {
    local -a archs=() nodes=()
    local props v mem minor integrated=0 targets
    if [ -e /dev/kfd ]; then
        for props in /sys/class/kfd/kfd/topology/nodes/*/properties; do
            [ -r "$props" ] || continue
            read -r v mem minor < <(awk '$1 == "gfx_target_version" { v = $2 }
                $1 == "local_mem_size" { m = $2 } $1 == "drm_render_minor" { r = $2 }
                END { print v + 0, m + 0, r + 0 }' "$props")
            [ "$v" -gt 0 ] || continue
            if [ "$mem" = 0 ]; then integrated=1; continue; fi
            archs+=("$(gfx_name "$v")")
            nodes+=(--device "/dev/dri/renderD$minor")
        done
    fi
    if [ ${#archs[@]} -eq 0 ]; then
        if [ "$integrated" = 1 ]; then
            warn "only an integrated AMD GPU found; integrated GPUs are not supported; skipping hip"
        elif pci_vendor_present 1002; then
            warn "AMD GPU found on PCI bus but /dev/kfd shows no GPU (amdgpu driver missing?); skipping hip"
        fi
        return 1
    fi
    mapfile -t archs < <(printf '%s\n' "${archs[@]}" | sort -u)
    targets=$(printf 'amd_gpu_%s,' "${archs[@]}")
    hip_gpu_args=(--device /dev/kfd "${nodes[@]}" -e "SYCL_TARGETS=${targets%,}")
    log "hip: GPU architectures ${archs[*]}"
}

docker_gpu_args_hip() { printf '%s\n' "${hip_gpu_args[@]}"; }

level_zero_gpu_args=()

# Arc GPUs driven by i915 or xe; the integrated GPU, which Intel always places
# at PCI address 0000:00:02.0, is skipped. Only the Arc render nodes are passed.
detect_level_zero() {
    local dev driver pci found=0 integrated=0
    for dev in /sys/class/drm/renderD*/device; do
        [ "$(cat "$dev/vendor" 2>/dev/null)" = 0x8086 ] || continue
        driver=$(basename "$(readlink -f "$dev/driver")")
        pci=$(basename "$(readlink -f "$dev")")
        if [ "$pci" = 0000:00:02.0 ]; then integrated=1; continue; fi
        case "$driver" in
            i915|xe) found=1; log "level_zero: Intel GPU $pci ($driver)"
                level_zero_gpu_args+=(--device "/dev/dri/$(basename "$(dirname "$dev")")") ;;
        esac
    done
    if [ "$found" = 0 ]; then
        if [ "$integrated" = 1 ]; then
            warn "only an integrated Intel GPU found; integrated GPUs are not supported; skipping level_zero"
        elif pci_vendor_present 8086; then
            warn "Intel GPU found on PCI bus but no i915/xe render node; skipping level_zero"
        fi
        return 1
    fi
}

docker_gpu_args_level_zero() { printf '%s\n' "${level_zero_gpu_args[@]}"; }

detect_cpu() { return 0; }
docker_gpu_args_cpu() { :; }

systems_arg=""
backends_arg=""
PYDISCAMB_DIR="$SCRIPT_DIR/../../.."
OUTPUT_DIR="$SCRIPT_DIR/results/$(date +%Y%m%d-%H%M%S)"
CACHE_DIR="$SCRIPT_DIR/cache"
SOURCE_MODE=local
GPU_COUNTERS=0
pytest_args=()

while [ $# -gt 0 ]; do
    case "$1" in
        -s|--systems) systems_arg=${2:?}; shift 2 ;;
        -b|--backends) backends_arg=${2:?}; shift 2 ;;
        -p|--pydiscamb-dir) PYDISCAMB_DIR=${2:?}; shift 2 ;;
        -o|--output-dir) OUTPUT_DIR=${2:?}; shift 2 ;;
        -c|--cache-dir) CACHE_DIR=${2:?}; shift 2 ;;
        -g|--git) SOURCE_MODE=git; shift ;;
        -d|--debug) DEBUG=1; shift ;;
        --gpu-counters) GPU_COUNTERS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; pytest_args=("$@"); break ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
done

if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then
    die "running inside WSL2: docker tests run on Linux machines only; use test-wsl.sh"
fi
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon"

if [ "$SOURCE_MODE" = local ]; then
    PYDISCAMB_DIR=$(cd "$PYDISCAMB_DIR" && pwd)
    grep -q '^name = "pydiscamb"' "$PYDISCAMB_DIR/pyproject.toml" 2>/dev/null \
        || die "$PYDISCAMB_DIR is not a pyDiSCaMB tree"
fi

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

mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(cd "$OUTPUT_DIR" && pwd)
mkdir -p "$CACHE_DIR"
CACHE_DIR=$(cd "$CACHE_DIR" && pwd)
running_container=""
trap '[ -n "$running_container" ] && docker kill "$running_container" >/dev/null 2>&1' EXIT
trap 'exit 130' INT TERM

# Colors and the terminal width for pytest in the container, which sees no
# terminal: its progress dots are colored and fill the console's lines.
pytest_term_env=(-e PYTEST_COLOR=no)
if [ -t 1 ]; then
    pytest_term_env=(-e PYTEST_COLOR=yes -e "COLUMNS=$(tput cols 2>/dev/null || echo 80)")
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

build_image() {
    local tag=$1 image=$2 dockerfile=$3 logfile=$4
    run_logged "$tag" "$logfile" "$DEBUG" docker build -t "$image" -f "$dockerfile" "$IMAGES_DIR"
}

declare -a summary=()
failures=0

for backend in "${backends[@]}"; do
    systems=()
    if [ -n "$systems_arg" ]; then
        IFS=, read -r -a systems <<<"$systems_arg"
    else
        for d in "$IMAGES_DIR"/*-"$backend"/; do
            [ -f "$d/Dockerfile" ] && systems+=("$(basename "$d" "-$backend")")
        done
    fi

    mapfile -t gpu_args < <("docker_gpu_args_$backend")

    for system in "${systems[@]}"; do
        tag="$system-$backend"
        dockerfile="$IMAGES_DIR/$tag/Dockerfile"
        image="$IMAGE_PREFIX:$tag"
        result_dir="$OUTPUT_DIR/$tag"
        mkdir -p "$result_dir"

        if [ ! -f "$dockerfile" ]; then
            warn "no image definition $dockerfile"
            summary+=("$tag: MISSING IMAGE")
            failures=$((failures + 1))
            continue
        fi

        printf '==> %s\n' "$tag"
        log "[$tag] building image $image"
        if ! build_image "$tag" "$image" "$dockerfile" "$result_dir/image-build.log"; then
            if [ "$DEBUG" != 1 ]; then
                tail -n 30 "$result_dir/image-build.log" | sed "s/^/[$tag] /" >&2
            fi
            summary+=("$tag: IMAGE BUILD FAILED (see $result_dir/image-build.log)")
            failures=$((failures + 1))
            continue
        fi

        # label=disable: on SELinux hosts (Fedora, RHEL) the container may not
        # write to the bind mounts otherwise; it relabels nothing on the host.
        run_args=(--rm --init --security-opt label=disable "${gpu_args[@]}"
            -e SOURCE_MODE="$SOURCE_MODE"
            -e PYTEST_ARGS="${pytest_args[*]}" "${pytest_term_env[@]}"
            -e DEBUG="$DEBUG"
            -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)"
            -v "$result_dir:/results"
            -v "$CACHE_DIR/$tag:/cache")
        mkdir -p "$CACHE_DIR/$tag"
        if [ "$GPU_COUNTERS" = 1 ] && [ "$backend" != cpu ]; then
            run_args+=(--cap-add=SYS_ADMIN)
        fi
        if [ "$SOURCE_MODE" = local ]; then
            run_args+=(-v "$PYDISCAMB_DIR:/src:ro")
        else
            for var in PYDISCAMB_REPO PYDISCAMB_REF DISCAMB_REPO DISCAMB_REF; do
                [ -n "${!var:-}" ] && run_args+=(-e "$var=${!var}")
            done
        fi

        running_container="$IMAGE_PREFIX-$tag-$$"
        log "[$tag] running tests"
        start=$SECONDS
        if run_logged "$tag" "$result_dir/run.log" 1 docker run --name "$running_container" "${run_args[@]}" "$image"; then
            summary+=("$tag: PASSED ($((SECONDS - start))s)")
        else
            summary+=("$tag: FAILED ($((SECONDS - start))s, see $result_dir/run.log)")
            failures=$((failures + 1))
        fi
        running_container=""
    done
done

printf '==> summary (results in %s)\n' "$OUTPUT_DIR"
printf '    %s\n' "${summary[@]}"
[ "$failures" -eq 0 ]
