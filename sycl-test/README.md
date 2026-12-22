# discamb testing engine

End-to-end tests for discamb, run through pyDiSCaMB in docker containers. The
backend decides how pyDiSCaMB is built, once per image:

- `cpu`: native build with the system compiler, no SYCL toolchain. Always
  available, runs anywhere.
- `cuda`: SYCL build with DPC++ for NVIDIA GPUs. It runs Engine4 (`CPU_v4`) on
  the GPU. The same build also runs the CPU-FP64 reference (`CPU` = Engine3,
  OpenMP), so CPU vs GPU comparisons happen inside this container without a
  second build.
- `hip`: the same for AMD GPUs through DPC++'s HIP adapter (ROCm 7.2 runtime).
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
`cpu`. Tests marked `veryslow` (large structures, full timing protocols) run
only with `--run-veryslow`.

The tests follow the mixed-precision test plan in sets, one per step of the
plan that has tests:

| Set | Plan step | File |
|---|---|---|
| 1 | 1, preparation | `tests/test_set1_preparation.py` |
| 2 | 2, current GPU-FP64 port | `tests/test_set2_gpu_fp64_port.py` |
| 3 | 3, unit tests of GPU-MIX | `tests/test_set3_gpu_mix_units.py` (end to end, one piece of the kernel per test) |
| 4 | 4, minimal plan | `tests/test_set4_minimal_plan.py` (GPU-MIX and GPU-FP64) |
| 5 | 6, optimal plan | `tests/test_set5_optimal_plan.py` (structures, edge cases), `tests/test_set5_optimal_plan_accuracy.py` (O5-O8, full binning) |
| 6 | 7, performance | `tests/test_set6_performance.py` (PERF, PS1-PS9, MS1-MS2) |

Only dedicated GPUs are supported, see [Limitations](#limitations). Inside WSL2
the tests run without docker, see [Running (WSL2)](#running-wsl2). Both only
automate plain pytest, which can also be run by hand, see
[Running manually](#running-manually).

## Running (Linux)

```bash
lib/discamb/sycl-test/test-linux.sh                 # every detected backend x every system
lib/discamb/sycl-test/test-linux.sh -s ubuntu       # one system
lib/discamb/sycl-test/test-linux.sh -b cuda         # skip the cpu (native) build
lib/discamb/sycl-test/test-linux.sh -- -k memory    # extra pytest arguments
lib/discamb/sycl-test/test-linux.sh -- test_set2_gpu_fp64_port.py   # one set
lib/discamb/sycl-test/test-linux.sh -- --run-veryslow               # include veryslow tests
lib/discamb/sycl-test/test-linux.sh --git           # test git sources instead of the local tree
lib/discamb/sycl-test/test-linux.sh -d              # also show progress, image builds, setup
lib/discamb/sycl-test/test-linux.sh --gpu-counters  # CAP_SYS_ADMIN for Nsight Compute (test_ps7)
```

By default the console shows, under a `==> <system>-<backend>` header per run,
only pytest's progress dots (`pytest -q`), short tracebacks of failed tests with
what they printed, the speedup over CPU-FP64 of the session's jobs, errors and the final summary.
Everything else is always saved: `image-build.log`, `setup.log` (source copy,
build, device check), `build.log` (pip/CMake output), `run.log` (the console
output) and `junit.xml` (with what every test printed) per
`<system>-<backend>`. `-d` prints the logs live as well and runs pytest
verbosely (one line per test, with what the test prints streamed live and every
line prefixed with `[<test name>]`). Each test also writes its measurements to
`<test module>/<test name>.json` there.

CPU-FP64 reference results are cached in `sycl-test/cache/<system>-<backend>/`
(`-c` to move it), keyed by the job and a hash of the sources the reference
build depends on, so they are recomputed only after a change to those sources.
The performance tests keep their baseline (`perf-baseline.json`) there too.

Host requirements: docker, plus for the `cuda` backend the NVIDIA driver and
NVIDIA Container Toolkit registered with docker, either as the `nvidia` runtime
(`sudo nvidia-ctk runtime configure --runtime=docker`, restart docker) or as a
CDI spec (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`). The
script uses whichever is present; it does not use `--gpus all`, which fails on
Docker 29 without a CDI spec. The NVIDIA driver must support CUDA 13.0 or newer (see
[Backend versions](#backend-versions)). `hip` needs the amdgpu kernel driver (`/dev/kfd`
and the dedicated GPUs' render nodes are passed to the container); `level_zero`
needs the i915 or xe kernel driver (the Arc GPUs' render nodes are passed). The
script installs nothing on the host and refuses to run inside WSL2.

The sycl build enables `TAAM_WITH_GPU_IMP_26` so `HansenCoppens_SF_Engine4`
(engine `CPU_v4`) is compiled, and passes `-mllvm -inline-threshold=2000` so
clang inlines the Slater radial functions (`sto_scattering::gFunction<l>`) as
gcc does; without it CPU-FP64 (Engine3) runs 1.2-1.4x slower. Logs, build
logs and `junit.xml` land in `sycl-test/results/<timestamp>/<system>-<backend>/`.

`--git` clones `PYDISCAMB_REPO@PYDISCAMB_REF` (default discamb-project/pyDiSCaMB
`main`) and swaps the `lib/discamb` submodule for `DISCAMB_REPO@DISCAMB_REF`
(default chrontax/DiSCaMB `main`).

## Running (WSL2)

Inside an Ubuntu 24.04 (or newer) WSL2 distro, `test-wsl.sh` runs the same
build and tests natively, without docker, once per backend usable there. It
reuses the docker setup: a backend's settings are the `ENV` of its
`images/ubuntu-<backend>/Dockerfile`, `provision.sh` installs micromamba, DPC++
and the environment into `~/.cache/discamb-testing/<backend>` (redone only when
`provision.sh`, `environment.yml` or the DPC++ version change), and
`run-tests.sh` builds pyDiSCaMB and runs pytest. Results land in
`sycl-test/results/<timestamp>/ubuntu-<backend>/`, with `provision.log` instead
of `image-build.log`.

```bash
lib/discamb/sycl-test/test-wsl.sh                   # every detected backend
lib/discamb/sycl-test/test-wsl.sh -b cuda           # one backend
lib/discamb/sycl-test/test-wsl.sh -c /path/cache    # another cache directory
```

`-p`, `-o`, `-g`, `-d` and `-- pytest-args` work as in `test-linux.sh`.

The script installs no system packages; it checks for them and says what to
install. GPU drivers are the Windows ones (never install a Linux GPU driver in
WSL); the distro needs:

| Backend | Ubuntu packages in the WSL distro |
|---|---|
| all | `build-essential git curl ca-certificates bzip2 tar zstd` |
| `cuda` | A CUDA toolkit in `/usr/local/cuda` no older than the images' `CUDA_VERSION`, 13.0 (`test-wsl.sh` reads it from `images/ubuntu-cuda/Dockerfile` and skips `cuda` on an older toolkit), and no newer than the CUDA version the Windows driver supports (`nvidia-smi`; `check-backend.sh` stops the run otherwise, see [CUDA driver and toolkit](#cuda-driver-and-toolkit)): a `cuda-toolkit-13-<minor>` package, from NVIDIA's `wsl-ubuntu` repository (13.0 to 13.3) or, for a newer one, the `ubuntu2404` repository. Install only the toolkit package, never `cuda`, `cuda-13-<minor>` or `cuda-drivers`, which bring a Linux driver ([CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), option 2); installing it points `/usr/local/cuda` at the new toolkit |
| `hip` | ROCm 7.2.x (AMD's [ROCm on WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) route: the Windows Adrenalin driver 26.2.2 or newer, ROCm from AMD's Ubuntu repository, then the `rocdxg-roct` package from [librocdxg's releases](https://github.com/ROCm/librocdxg/releases)); the legacy ROCm 6.x WSL runtime (`hsa-runtime-rocr4wsl-amdgpu`) does not work, its `libamdhip64.so.6` is not what the toolchain links. `test-wsl.sh` sets `HSA_ENABLE_DXG_DETECTION=1`, which ROCm before 7.13 needs to use librocdxg |
| `level_zero` | `libze1 libze-intel-gpu1 intel-opencl-icd` from `ppa:kobuk-team/intel-graphics`, as in the ubuntu image |

WSL2 has no PCI bus and no per-GPU device node (every GPU is behind
`/dev/dxg`), so `hip` and `level_zero` are detected from the display adapter
names Windows reports (`powershell.exe`, needs WSL interop) and count as
dedicated by name (`Radeon ... RX/PRO`, `Arc(TM) A/B...`); `hip` takes its
`SYCL_TARGETS` from `rocminfo`. `cuda` is detected with `nvidia-smi` (in
`/usr/lib/wsl/lib`). Keep the tree, the results and the cache in the WSL
filesystem: under `/mnt/<drive>` builds are very slow; the script warns.

## Running manually

The tests are plain pytest over the pyDiSCaMB installed in the Python that
runs them; nothing has to be exported. From the pyDiSCaMB tree:

```bash
micromamba create -n discamb -f lib/discamb/sycl-test/images/common/environment.yml
micromamba activate discamb

# cpu (native) build
BUILD_KIND=native lib/discamb/sycl-test/images/common/build-pydiscamb.sh .

# or a sycl build, e.g. for an NVIDIA GPU
export DPCPP_ROOT=/path/to/dpcpp
BUILD_KIND=sycl SYCL_TARGETS=nvptx64-nvidia-cuda \
    lib/discamb/sycl-test/images/common/build-pydiscamb.sh .
export LD_LIBRARY_PATH="$DPCPP_ROOT/lib:$CONDA_PREFIX/lib" ONEAPI_DEVICE_SELECTOR='cuda:*'

cd lib/discamb/sycl-test/tests
pytest -s test_set1_preparation.py        # or any pytest selection
```

`build-pydiscamb.sh <pyDiSCaMB dir> [build dir]` builds into the active
environment, reusing `<pyDiSCaMB dir>/build`. The DPC++ toolchain is the
release asset named by `DPCPP_URL` in the sycl images' Dockerfiles;
`images/common/install-toolchain.sh <url> <dest>` unpacks it. For `hip` use
`SYCL_TARGETS=amd_gpu_<gfx>` and `ONEAPI_DEVICE_SELECTOR='hip:*'`; for
`level_zero`, `spir64` and `'level_zero:*'`. Before building, check that the
installed GPU runtime matches the toolchain (see
[Backend versions](#backend-versions)):
`images/common/check-backend.sh <backend>` with `DPCPP_ROOT` and that
`LD_LIBRARY_PATH` set.

The tests find their settings themselves: the build (`sycl` or `native`) from
whether the installed module links the SYCL runtime, the backend from
`ONEAPI_DEVICE_SELECTOR` (else the first of `nvidia-smi`, amdgpu sysfs, Intel
fdinfo found; `cpu` for a native build), the system from `/etc/os-release`,
WSL2 from `/proc/version`. Measurements go to `sycl-test/results/local/` and
CPU-FP64 results and performance baselines to `sycl-test/cache/local/`;
`--results-dir` and `--cache-dir` move them.

## Backend versions

Every sycl run, in docker and under WSL, uses the one DPC++ toolchain named by
`DPCPP_URL`, and that toolchain was built against specific GPU runtimes. A
runtime that does not match fails only when the tests reach the GPU, so the
versions below have to hold wherever the tests run:

| Backend | The toolchain needs | Kernels compiled by | Docker images | WSL distro | Host / Windows |
|---|---|---|---|---|---|
| `cuda` | built with CUDA 13.5: `libcuda.so.1` and `libnvidia-ml.so.1` with the driver-API symbols it calls (the 13.0 driver API is enough) | the CUDA toolkit in `/usr/local/cuda` (PTX, JIT-compiled by the driver) | `CUDA_VERSION` 13.0.1 (ubuntu and rocky), the minimum | `cuda-toolkit-13-0` or newer, up to the driver's CUDA version | NVIDIA driver whose `nvidia-smi` "CUDA Version" is at least the toolkit's: 13.0 or newer (driver 580+) |
| `hip` | built with ROCm Core SDK 10.2.0 (HIP 7.17): `libamdhip64.so.7` with symbol versions up to `hip_6.2` and `libamd_comgr.so.3` up to `amd_comgr_2.0`, which every ROCm from 7.0 to 10.x provides | the same ROCm (device libraries, ahead of time) | `ROCM_VERSION` 7.2.4 (ROCm 10.2 has no `rocm/dev` image or el10 repository in the layout the images use) | ROCm 7.2.x with librocdxg | amdgpu kernel driver supporting ROCm 7.2 (Linux); Adrenalin 26.2.2 or newer (WSL) |
| `level_zero` | nothing linked: the adapter is built into the SYCL runtime and loads `libze_loader.so.1` | Intel's compute-runtime (SPIR-V, JIT) | ubuntu: `ppa:kobuk-team/intel-graphics`; rocky: EPEL 10 | the same PPA | i915 or xe kernel driver (Linux); Intel Arc driver (WSL) |

`images/common/check-backend.sh <backend>` checks this before every sycl
build (`run-tests.sh` runs it, so in the images and under WSL alike) and stops
with the reason:

- `cuda`, `hip`: `ldd -r` on the toolchain's adapter must resolve every
  library and symbol against the installed runtime. A missing library or a
  driver/ROCm too old for a symbol the adapter calls is listed by name.
- `cuda`: the CUDA version the driver supports (`nvidia-smi`) must be at least
  the toolkit's (`nvcc --version`); PTX from a newer toolkit cannot be
  JIT-compiled (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`). With the pins above,
  that is a driver supporting CUDA 13.0 in docker; under WSL, one supporting
  the toolkit installed in the distro.
- `level_zero`: the Level Zero loader and Intel's GPU driver
  (`libze_intel_gpu.so.1`) must be installed.

It cannot check the kernel side (amdgpu, i915/xe against the user-space
runtime) or whether ROCm supports the GPU's architecture; `run-tests.sh`'s
`sycl-ls` device check catches those afterwards.

### CUDA driver and toolkit

- The driver comes from the host; under WSL2 it is the Windows driver
  (libraries in `/usr/lib/wsl/lib`, never install a Linux driver there).
  `nvidia-smi`'s "CUDA Version" ("CUDA UMD Version") is the newest CUDA it
  supports; only a driver update raises it.
- The toolkit (`/usr/local/cuda`) is installed separately and is needed only
  to compile.
- The kernels are PTX, JIT-compiled by the driver, so the toolkit must be no
  newer than the driver's CUDA version, else `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`
  ([CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/index.html)).
  The images therefore pin the minimum, 13.0, and run on any driver supporting
  CUDA 13.0 or newer; under WSL any toolkit from 13.0 up to the driver's CUDA
  version works.

When the toolchain or a pin changes: give the new toolchain a new asset name
and update `DPCPP_URL` in the six sycl images, keep `ROCM_VERSION` (and the
WSL ROCm) at a release that ships the HIP adapter's `libamdhip64.so.<N>`, set
both `CUDA_VERSION`s to the oldest CUDA the tests support (WSL takes it as the
minimum toolkit from the ubuntu image), which must provide every driver-API
symbol the toolchain's CUDA adapter calls, keep the test machines' drivers
new enough for it, and update this table.

## Layout

- `test-linux.sh` detects the usable backends and runs one container per
  `images/<system>-<backend>` image.
- `test-wsl.sh` detects the usable backends inside WSL2 and runs
  `provision.sh` and `run-tests.sh` natively with each backend's ubuntu image
  settings.
- `images/<system>-<backend>/Dockerfile` holds the system packages and base
  image and sets `TEST_BACKEND` and `BUILD_KIND` (`native` or `sycl`). The
  rocky images use Rocky Linux 10. cuda build arg: `CUDA_VERSION` (default
  13.0.1, the minimum CUDA the tests support; the toolchain is built with
  13.5). `rocky-level_zero` takes Intel's GPU stack from EPEL 10, as
  Intel's repository has no RHEL 10 packages.
- DPC++: every sycl image uses a self-built toolchain, a release asset of
  chrontax/DiSCaMB named by `DPCPP_URL` in its `ENV` (currently tag
  `toolchain-b76d4c4...`, the static-LLVM build for Ubuntu 24.04 with CUDA
  13.5 and ROCm Core SDK 10.2.0). Its cuda and hip adapters are
  separate libraries; the
  Level Zero and OpenCL adapters are built into the SYCL runtime. To change
  the toolchain, upload a new release asset (`*.tar.zst`, the toolchain under
  one top-level directory) and update `DPCPP_URL` in the six sycl images. The archive is not checksummed:
  docker reuses the cached download layer as long as `DPCPP_URL` is unchanged,
  so give a new toolchain a new file name (or build with `--no-cache`), and
  `test-wsl.sh` re-provisions only when `DPCPP_URL` changes.
- `images/common/install-toolchain.sh <url> <dest>` downloads that archive and
  unpacks it. The sycl images run it as its own layer, before
  `provision.sh`, so environment changes do not download it again.
- `images/common/provision.sh` installs micromamba, DPC++ for sycl images
  unless one is already in `DPCPP_ROOT` (through `install-toolchain.sh`), and
  the `discamb` environment (`environment.yml`) at image build time;
  `test-wsl.sh` runs it into its cache (`INSTALL_PREFIX`, default
  `/usr/local`). It checks that the toolchain has the `TEST_BACKEND` adapter:
  `lib/libur_adapter_<backend>.so`, or for built-in adapters the line
  "Statically loaded adapter: ur_adapter_<backend>" in `sycl-ls`'s
  `SYCL_UR_TRACE=1` output.
- `images/common/build-pydiscamb.sh <pyDiSCaMB dir> [build dir]` builds
  pyDiSCaMB with pip into the environment running it, according to
  `BUILD_KIND` (and for sycl `DPCPP_ROOT`, `SYCL_TARGETS`).
- `images/common/check-backend.sh <backend>` checks that the GPU runtime
  installed (in the image, or in the WSL distro) matches the DPC++ toolchain,
  see [Backend versions](#backend-versions).
- `images/common/run-tests.sh` is the container entrypoint. For sycl it first
  runs `check-backend.sh`, then builds pyDiSCaMB
  once with `build-pydiscamb.sh`, checks that it imports and (sycl) that the
  SYCL runtime sees a backend device, then runs pytest over `tests/` with
  `--results-dir` and `--cache-dir`, inside `env-exec`.
  `test-wsl.sh` runs it natively with `WORK_DIR`, `RESULTS_DIR` and
  `SOURCE_DIR` set (defaults: the container's `/work`, `/results`, `/src`).
- `images/common/env-exec cmd...` runs a command in the `discamb` environment
  with the library path and, for sycl, `ONEAPI_DEVICE_SELECTOR` set.
- `tests/conftest.py` provides fixtures for tests: `run_in_env(script)`
  runs Python (`sys.executable`, so the installed build) in a child process
  (timed);
  `calc` runs structure-factor jobs (`tests/sf.py`), `report(dict)` saves a
  test's measurements; also `backend`, `build`, `system`, `results_dir`,
  `source_dir`, `cache_dir`, and the `sycl` and `veryslow` markers.
- `tests/sf.py` runs `tests/workloads/sf_worker.py` (F, target gradients,
  timings) and caches CPU-FP64 results; `tests/structures.py`
  and `tests/models.py` build the test-plan structures (T0, T1, T4, T7, M1-M5,
  tyrosine in the 11 space groups, single-atom probes, dispersed tyrosines),
  `tests/metrics.py` holds e(h), r_g and delta'. Set 6 profiles with Nsight
  Systems (`nsys`, in the cuda images) and Nsight Compute (`ncu`, needs
  `--gpu-counters`).
- `tests/tools.py` holds diagnostics importable from tests. `GpuMemoryProfiler`
  samples GPU memory every 10 ms from the source of the detected backend
  (`cuda` -> `nvidia-smi --query-gpu=memory.used --loop-ms=10`; `hip` ->
  amdgpu sysfs `mem_info_vram_used` of the GPUs passed to the container;
  `level_zero` -> the `drm-total-*` fdinfo of every i915/xe client in the
  container, since Intel exposes no device-wide figure for Arc GPUs). Under
  WSL2 (detected from `/proc/version`) only `cuda` has a source; for the others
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

  The backend comes from `ONEAPI_DEVICE_SELECTOR`, falling back to whichever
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
- `hip` is pinned to ROCm 7.2.4: the self-built toolchain is built with ROCm
  Core SDK 10.2.0, but its HIP adapter only needs `libamdhip64.so.7`, which
  7.2.4 provides, and the images' install routes have no 10.2. GPUs ROCm 7.2
  does not support cannot be tested.
- The self-built toolchain needs glibc 2.38 and GCC 13's libstdc++ at least
  (Ubuntu 24.04, Rocky Linux 10).
- Docker tests run on Linux machines only; WSL2 runs natively and only on
  Ubuntu, so it tests one system, the distro's, with the toolkit and runtime
  versions installed in it (the docker images pin them).
- WSL2 needs Ubuntu 24.04 or newer; 24.04 is the system of the ubuntu images
  and the one the toolchain is built for, newer releases are accepted but
  untested. `test-wsl.sh` refuses older ones.
- `level_zero` with the self-built toolchain has not been run on an Arc GPU
  yet: the images build and its Level Zero adapter loads, but no test machine
  has an Intel GPU.
- `hip` on WSL2 (ROCm 7.2 with librocdxg) has not been run yet: no test
  machine has a supported Radeon GPU.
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
