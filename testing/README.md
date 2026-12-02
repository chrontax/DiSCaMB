# discamb testing engine

End-to-end tests for discamb, run through pyDiSCaMB in docker containers. The
backend decides how pyDiSCaMB is built, once per image:

- `cpu`: native build with the system compiler, no SYCL toolchain. Always
  available, runs anywhere.
- `cuda`: SYCL build with DPC++ for NVIDIA GPUs. It runs Engine4 (`CPU_v4`) on
  the GPU and, from the same build, the CPU engines (`CPU` = Engine3), so CPU vs
  GPU comparisons happen inside this container.
- `hip`: the same for AMD GPUs through DPC++'s HIP adapter (ROCm 6.4 runtime).
  HIP code is compiled ahead of time; `test-linux.sh` reads the host's GPU
  architectures from `/sys/class/kfd` and passes them as
  `SYCL_TARGETS=amd_gpu_<gfx>[,...]`.
- `level_zero`: the same for Intel Arc A/B GPUs, through Level Zero on Intel's
  compute-runtime. Kernels ship as SPIR-V (`spir64`) and are JIT-compiled for
  the device found, so one build serves every Arc GPU. Arc A-series lacks FP64
  hardware; the images enable the driver's FP64 emulation
  (`OverrideDefaultFP64Settings=1 IGC_EnableDPEmulation=1`), which is slow.
  Arc B-series has native FP64.

Tests that need the SYCL build carry `@pytest.mark.sycl` and are skipped on
`cpu`.

Only dedicated GPUs are supported, see [Limitations](#limitations). Inside WSL2
the tests run without docker, see [Running (WSL2)](#running-wsl2).

## Running (Linux)

```bash
lib/discamb/testing/test-linux.sh                 # every detected backend x every system
lib/discamb/testing/test-linux.sh -s ubuntu       # one system
lib/discamb/testing/test-linux.sh -b cuda         # skip the cpu (native) build
lib/discamb/testing/test-linux.sh -- -k memory    # extra pytest arguments
lib/discamb/testing/test-linux.sh --git           # test git sources instead of the local tree
lib/discamb/testing/test-linux.sh -d              # also show progress, image builds, setup
```

By default the console shows only pytest output (one line per test, with what
the test prints streamed live and every line prefixed with `[<test name>]`),
errors and the final summary. Everything else is always saved: `image-build.log`,
`setup.log` (source copy, build, device check), `build.log` (pip/CMake output)
and `run.log` per `<system>-<backend>`; `-d` prints it live as well.

Host requirements: docker, plus for the `cuda` backend the NVIDIA driver and
NVIDIA Container Toolkit registered with docker, either as the `nvidia` runtime
(`sudo nvidia-ctk runtime configure --runtime=docker`, restart docker) or as a
CDI spec (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`). The
script uses whichever is present; it does not use `--gpus all`, which fails on
Docker 29 without a CDI spec. `hip` needs the amdgpu kernel driver (`/dev/kfd`
and the dedicated GPUs' render nodes are passed to the container); `level_zero`
needs the i915 or xe kernel driver (the Arc GPUs' render nodes are passed). The
script installs nothing on the host and refuses to run inside WSL2.

The sycl build enables `TAAM_WITH_GPU_IMP_26` so `HansenCoppens_SF_Engine4`
(engine `CPU_v4`) is compiled. Logs, build
logs and `junit.xml` land in `testing/results/<timestamp>/<system>-<backend>/`.

`--git` clones `PYDISCAMB_REPO@PYDISCAMB_REF` (default discamb-project/pyDiSCaMB
`main`) and swaps the `lib/discamb` submodule for `DISCAMB_REPO@DISCAMB_REF`
(default chrontax/DiSCaMB `main`).

## Running (WSL2)

Inside an Ubuntu 24.04 WSL2 distro, `test-wsl.sh` runs the same
build and tests natively, without docker, once per backend usable there. It
reuses the docker setup: a backend's settings are the `ENV` of its
`images/ubuntu-<backend>/Dockerfile`, `provision.sh` installs micromamba, DPC++
and the environment into `~/.cache/discamb-testing/<backend>` (redone only when
`provision.sh`, `environment.yml` or the DPC++ version change), and
`run-tests.sh` builds pyDiSCaMB and runs pytest. Results land in
`testing/results/<timestamp>/ubuntu-<backend>/`, with `provision.log` instead
of `image-build.log`.

```bash
lib/discamb/testing/test-wsl.sh                   # every detected backend
lib/discamb/testing/test-wsl.sh -b cuda           # one backend
lib/discamb/testing/test-wsl.sh -c /path/cache    # another cache directory
```

`-p`, `-o`, `-g`, `-d` and `-- pytest-args` work as in `test-linux.sh`.

The script installs no system packages; it checks for them and says what to
install. GPU drivers are the Windows ones (never install a Linux GPU driver in
WSL); the distro needs:

| Backend | Ubuntu packages in the WSL distro |
|---|---|
| all | `build-essential git curl ca-certificates bzip2 tar` |
| `cuda` | CUDA toolkit in `/usr/local/cuda` (`cuda-toolkit-12-9` from NVIDIA's `wsl-ubuntu` repository, the version the images use) |
| `hip` | ROCm 6.4.4 for WSL: `amdgpu-install` 6.4.4, then `sudo amdgpu-install -y --usecase=wsl,rocm --no-dkms` (installs AMD's WSL HSA runtime `hsa-runtime-rocr4wsl-amdgpu`); remove Ubuntu's own `libhsa-runtime64-1` if present, it shadows ROCm's |
| `level_zero` | `libze1 libze-intel-gpu1 intel-opencl-icd` from `ppa:kobuk-team/intel-graphics`, as in the ubuntu image |

WSL2 has no PCI bus and no per-GPU device node (every GPU is behind
`/dev/dxg`), so `hip` and `level_zero` are detected from the display adapter
names Windows reports (`powershell.exe`, needs WSL interop) and count as
dedicated by name (`Radeon ... RX/PRO`, `Arc(TM) A/B...`); `hip` takes its
`SYCL_TARGETS` from `rocminfo`. `cuda` is detected with `nvidia-smi` (in
`/usr/lib/wsl/lib`). Keep the tree, the results and the cache in the WSL
filesystem: under `/mnt/<drive>` builds are very slow; the script warns.

## Layout

- `test-linux.sh` detects the usable backends and runs one container per
  `images/<system>-<backend>` image.
- `test-wsl.sh` detects the usable backends inside WSL2 and runs
  `provision.sh` and `run-tests.sh` natively with each backend's ubuntu image
  settings.
- `images/<system>-<backend>/Dockerfile` holds the system packages and base
  image and sets `TEST_BACKEND` and `BUILD_KIND` (`native` or `sycl`). cuda
  build args: `CUDA_VERSION` (default 12.9.2), `DPCPP_VERSION` (default v6.3.0).
- `images/common/provision.sh` installs micromamba, for sycl images the DPC++
  release, and the `discamb` environment (`environment.yml`) at image build time;
  `test-wsl.sh` runs it into its cache (`INSTALL_PREFIX`, default `/usr/local`).
- `images/common/run-tests.sh` is the container entrypoint. It builds pyDiSCaMB
  once according to `BUILD_KIND`, checks that it imports and (sycl) that the
  SYCL runtime sees a backend device, then runs pytest over `tests/`.
  `test-wsl.sh` runs it natively with `WORK_DIR`, `RESULTS_DIR` and
  `SOURCE_DIR` set (defaults: the container's `/work`, `/results`, `/src`).
- `images/common/env-exec cmd...` runs a command in the `discamb` environment.
- `tests/conftest.py` provides fixtures for tests: `run_in_env(script)` runs
  Python in the test environment (timed); also `backend`, `build`, `system`,
  `results_dir`, `source_dir`, and the `sycl` marker.
- `tests/tools.py` holds diagnostics importable from tests. `GpuMemoryProfiler`
  samples GPU memory every 10 ms from the source of the detected backend
  (`cuda` -> `nvidia-smi --query-gpu=memory.used --loop-ms=10`; `hip` ->
  amdgpu sysfs `mem_info_vram_used` of the GPUs passed to the container;
  `level_zero` -> the `drm-total-*` fdinfo of every i915/xe client in the
  container, since Intel exposes no device-wide figure for Arc GPUs). Under
  WSL2 (`DISCAMB_TEST_PLATFORM=wsl`) only `cuda` has a source; for the others
  the profiler raises `MemoryProfilingUnavailable` and memory assertions are
  skipped with that reason:

  ```python
  from tools import GpuMemoryProfiler

  profiler = GpuMemoryProfiler()
  profiler.start()
  run_in_env(script)
  profile = profiler.stop()
  assert profile.peak_above_baseline_mib < 2048  # also .peak_mib, .mean_mib
  ```

  The backend comes from `DISCAMB_TEST_BACKEND`, falling back to whichever
  vendor tool is on `PATH`. Sampling covers the whole device, so it also
  measures work done by a child process started through `run_in_env`.
  `start()` takes a one-shot reading as `baseline_mib` and raises there if the
  tool does not work; `stop()` raises if the profiled window was too short for
  the sampler to produce a reading (vendor tools need ~0.1 s to start).

## Limitations

- Dedicated GPUs only. Integrated GPUs are not supported and are skipped with a
  warning: on Linux AMD APUs (KFD reports `local_mem_size 0` for them) and
  Intel iGPUs (always at PCI `0000:00:02.0`); on WSL2 a GPU counts as dedicated
  by its Windows name. Engine4 is FP64-heavy and integrated GPUs have little
  memory bandwidth and FP64 throughput for it.
- FP64 is required. Consumer GPUs run it at a fraction of FP32 speed (NVIDIA
  GeForce 1/64, Radeon RX 1/16 to 1/32), and Arc A-series only emulates it, so
  speed comparisons mean most on data-centre or workstation GPUs.
- `hip` is pinned to ROCm 6.4.4 and the prebuilt DPC++ v6.3.0, the newest
  release with a HIP adapter (it links `libamdhip64.so.6`); DPC++ is never
  built from source. GPUs ROCm 6.4 does not support cannot be tested.
- Docker tests run on Linux machines only; WSL2 runs natively and only on
  Ubuntu, so it tests one system, the distro's, with the toolkit and runtime
  versions installed in it (the docker images pin them).
- WSL2 needs Ubuntu 24.04, the system of the ubuntu images; `test-wsl.sh`
  refuses others. The prebuilt DPC++ v7.2.0 breaks on newer releases (glibc
  2.42+, Ubuntu 25.10 and 26.04): its `libumf.so.1` uses `modff` without
  linking `libm`, and `sycl-ls` aborts with "Relink libumf.so.1 with libm.so.6
  for IFUNC symbol modff".
- `hip` on WSL2 uses AMD's legacy WSL runtime for ROCm 6.4.4, which AMD
  supports on Radeon RX 7000/9000 and PRO W7000 series only. AMD's current WSL
  route (librocdxg) needs ROCm 7.1+, which the prebuilt HIP adapter cannot use.
- WSL2 cannot hide a GPU: with an Intel iGPU and an Arc GPU both present, Level
  Zero sees both.
- WSL2 has no GPU memory source for `hip` and `level_zero` (see `tools.py`);
  their memory assertions are skipped there.
- Windows-native runs (no WSL) are not implemented yet.

## Adding a backend

Add `detect_<backend>` and `docker_gpu_args_<backend>` to `test-linux.sh` and
`detect_<backend>` to `test-wsl.sh`, each accepting only dedicated GPUs,
append the backend to `SUPPORTED_BACKENDS` in both, and add
`images/<system>-<backend>/Dockerfile` setting `TEST_BACKEND` (the SYCL
`ONEAPI_DEVICE_SELECTOR` backend name), `BUILD_KIND=sycl` and `SYCL_TARGETS`. For memory
profiling, add a `_MemorySampler` subclass to `tests/tools.py` (backend name,
vendor tool, platforms it works on, command, line parser) and list it in
`SAMPLERS`.
