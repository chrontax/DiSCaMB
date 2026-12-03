"""Set 6 = step 7 of the test plan: performance and memory (PERF-min,
PERF-protocol, PERF-meta, PERF-cpu, MEM-min, PS1-PS9, MS1, MS2).

PERF-min and PS2: T3 (3NIR, 0.48 A), T5 (6IPU, P2_1 2_1 2_1, 2 A), T6 (6IPU in
P1, 2 A) and 1AHO (1.0 A, downloaded once into the cache), X-ray and ED, in
GPU-FP64, GPU-MIX, the intermediate variant and CPU-FP64 with 1 thread and
with every core. Per case, in one process: the first f_calc (JIT for GPU) on
its own, then DISCAMB_PERF_REPEATS (default 5) timed calls each of f_calc, F
with all derivatives and F with each derivative class, reported as median and
IQR, with the peak host RSS and, for GPU builds, the device memory sampled by
nvidia-smi. Results carry the run metadata (spec 11.1) and are compared with a
per-machine baseline in the cache directory: a median more than 10% above it
fails the test. DISCAMB_PERF_UPDATE_BASELINE=1 replaces the baseline instead.

The PS series and MS1/MS2 report without a pass threshold unless stated. PS6
and the SYCL-buffer half of MEM-min come from Nsight Systems (kernel, transfer
and device-allocation records of the CUDA driver), PS7 from Nsight Compute,
which needs access to the GPU performance counters.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pytest

import metrics
import models
import structures
from sf import CPU_FP64, GPU_FP64, GPU_MIX, GPU_MIX_RADIAL_FP64, INTERMEDIATE, Model, Variant, random_dtarget
from tools import GpuMemoryProfiler, MemoryProfilingUnavailable

REPEATS = int(os.environ.get("DISCAMB_PERF_REPEATS", "5"))
REGRESSION = 1.10
SELECTIONS = {"site": (True, False, False), "adp": (False, True, False), "occ": (False, False, True)}
GPU_VARIANTS = (GPU_FP64, GPU_MIX, INTERMEDIATE)
ALL_CORES = Variant(f"CPU-FP64-{os.cpu_count() or 1}t", "ref", "CPU", os.cpu_count() or 1)
PDB_URL = "https://files.rcsb.org/download/{}.pdb"
NSYS = shutil.which("nsys")
NCU = shutil.which("ncu") or ("/usr/local/cuda/bin/ncu" if Path("/usr/local/cuda/bin/ncu").exists() else None)

_TIMINGS: dict = {}


def _variants():
    return [*GPU_VARIANTS, CPU_FP64, ALL_CORES]


def _pdb(code: str, cache_dir: Path) -> Path:
    path = Path(cache_dir) / "pdb" / f"{code}.pdb"
    if not path.exists():
        import urllib.request

        try:
            data = urllib.request.urlopen(PDB_URL.format(code), timeout=60).read()
        except OSError as e:
            pytest.skip(f"{code} is not in the cache and rcsb.org is unreachable: {e}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def _structure(name, source_dir, cache_dir, table="xray"):
    suffix = "" if table == "xray" else f"-{table}"
    if name in ("T0-2A", "T0-1refl"):
        model = models.t0(table)
        hkl = structures.miller_indices(model.xrs(), 2.0)
        return model, hkl[:1] if name == "T0-1refl" else hkl
    if name == "T3":
        xrs = structures.from_pdb(Path(source_dir) / "scripts/examples/3NIR/3NIR.pdb")
        return Model.of("T3" + suffix, xrs, table), structures.miller_indices(xrs, models.M1_D_MIN)
    if name == "1AHO":
        xrs = structures.from_pdb(_pdb("1AHO", cache_dir))
        return Model.of("1AHO" + suffix, xrs, table), structures.miller_indices(xrs, 1.0)
    xrs = structures.from_pdb(Path(source_dir) / "scripts/examples/6IPU/6IPU.pdb")
    if name == "T6":
        xrs = structures.expand_to_p1(xrs)
    return Model.of(name + suffix, xrs, table), structures.miller_indices(xrs, 2.0)


def _ops(repeats=REPEATS, per_class=True):
    ops = [
        {"op": "timing", "name": "first_f_calc", "what": "f_calc", "repeats": 1},
        {"op": "timing", "name": "f_calc", "what": "f_calc", "repeats": repeats},
        {"op": "timing", "name": "gradients", "what": "gradients", "dtarget": "dt", "repeats": repeats},
    ]
    if per_class:
        for name, sel in SELECTIONS.items():
            ops.append(
                {"op": "timing", "name": f"gradients_{name}", "what": "gradients", "dtarget": "dt",
                 "select": list(sel), "repeats": repeats}
            )
    return ops


def _stats(times):
    t = np.asarray(times)
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return {"median_s": float(med), "iqr_s": float(q3 - q1), "n": int(t.size), "all_s": [float(x) for x in t]}


def _cmd(*args, cwd=None):
    try:
        return subprocess.run(args, capture_output=True, text=True, cwd=cwd).stdout.strip()
    except FileNotFoundError:
        return ""


def _git(cwd: Path, *args) -> str:
    return _cmd("git", "-c", "safe.directory=*", *args, cwd=cwd)


def _commit(repo: Path) -> dict:
    commit = _git(repo, "rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(_git(repo, "status", "--porcelain", "--untracked-files=no"))}


def _compiler(build_dir: Path) -> str:
    cache = (build_dir / "CMakeCache.txt").read_text().splitlines()
    path = next(line.split("=", 1)[1] for line in cache if line.startswith("CMAKE_CXX_COMPILER:"))
    return f"{path}: {_cmd(path, '--version').splitlines()[0]}"


def _rocminfo_gpu(out: str) -> str:
    """'<marketing name>, <gfx>' of the first GPU agent rocminfo lists."""
    for agent in out.split("\nAgent ")[1:]:
        fields: dict = {}
        for line in agent.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                fields.setdefault(key.strip(), value.strip())  # first: nested ISA blocks repeat Name
        if fields.get("Device Type") == "GPU":
            return ", ".join(v for v in (fields.get("Marketing Name"), fields.get("Name")) if v)
    return ""


def _xpu_smi_gpu(out: str) -> str:
    """Device name from an ``xpu-smi discovery -d 0`` table."""
    for line in out.splitlines():
        _, sep, value = line.partition("Device Name:")
        if sep:
            return value.split("|")[0].strip()
    return ""


def _sycl_ls_gpu(out: str, backend: str) -> str:
    """'<device>, <arch or driver version>' of the first ``[<backend>:gpu]``
    line, e.g. ``[hip:gpu][hip:0] AMD HIP BACKEND, AMD Radeon RX 7900 XTX
    gfx1100 [HIP 60443.48]`` -> 'AMD Radeon RX 7900 XTX, gfx1100'."""
    for line in out.splitlines():
        m = re.match(rf"\[{backend}:gpu\]\[[^\]]*\]\s*(?:[^,]*,\s*)?(.*?)\s*(?:\[[^\]]*\])?\s*$", line.strip())
        if m and m.group(1):
            device, _, last = m.group(1).rpartition(" ")
            return f"{device}, {last}" if device else last
    return ""


def _gpu(backend: str) -> str:
    """The GPU as the backend's own tool reports it (nvidia-smi, rocminfo,
    xpu-smi), else as sycl-ls lists it; the device name comes first."""
    gpu = ""
    if backend == "cuda":
        gpu = _cmd(
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
            "--format=csv,noheader",
        )
    elif backend == "hip":
        gpu = _rocminfo_gpu(_cmd(shutil.which("rocminfo") or "/opt/rocm/bin/rocminfo"))
    elif backend == "level_zero":
        gpu = _xpu_smi_gpu(_cmd("xpu-smi", "discovery", "-d", "0"))
    dpcpp, env_exec = os.environ.get("DPCPP_ROOT"), os.environ.get("DISCAMB_TEST_ENV_EXEC")
    if not gpu and dpcpp and env_exec:
        gpu = _sycl_ls_gpu(_cmd(env_exec, f"{dpcpp}/bin/sycl-ls"), backend)
    return gpu


@pytest.fixture(scope="module")
def metadata(source_dir, build_dirs, build, system, backend):
    cpu = next(
        (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")),
        platform.processor(),
    )
    gpu = _gpu(backend)
    return {
        "system": system,
        "build": build,
        "discamb": _commit(Path(source_dir) / "lib/discamb"),
        "pydiscamb": _commit(Path(source_dir)),
        "compiler": {name: _compiler(path) for name, path in build_dirs.items()},
        "sycl": f"DPC++ {os.environ['DPCPP_VERSION']}" if os.environ.get("DPCPP_VERSION") else None,
        "gpu": gpu or None,
        "cpu": {"model": cpu, "logical_cores": os.cpu_count(), "engine": "Engine3 (CPU)", "openmp": "reference build"},
        "clocks_locked": False,
    }


def _baseline_check(cache_dir, key, medians):
    path = cache_dir / "perf-baseline.json"
    baselines = json.loads(path.read_text()) if path.exists() else {}
    previous = baselines.get(key)
    regressions = {}
    if previous and os.environ.get("DISCAMB_PERF_UPDATE_BASELINE") != "1":
        for op, median in medians.items():
            if op in previous and median > REGRESSION * previous[op]:
                regressions[op] = {"baseline_s": previous[op], "now_s": median}
    else:
        baselines[key] = medians
        path.write_text(json.dumps(baselines, indent=2) + "\n")
    return previous, regressions


def _gpu_memory_unavailable():
    """Why GPU memory cannot be sampled for this backend on this platform
    (tools.MemoryProfilingUnavailable, e.g. hip and level_zero under WSL2), or
    None when it can."""
    try:
        GpuMemoryProfiler()
    except MemoryProfilingUnavailable as error:
        return str(error)
    return None


def _timed(calc, model, hkl, variant, ops, check=True):
    """One worker process timing ``ops``, with GPU memory sampled for GPU builds
    where the platform has a GPU memory source."""
    dtarget = random_dtarget(len(hkl), models.SEED)
    profiler = GpuMemoryProfiler() if variant.build == "test" and not _gpu_memory_unavailable() else None
    if profiler:
        profiler.start()
    try:
        result = calc.run(variant, model, hkl, ops, {"dt": dtarget}, cache=False, check=check)
    finally:
        gpu = profiler.stop() if profiler else None
    return result, gpu


def _run(name, table, variant, calc, source_dir, cache_dir, metadata, report):
    model, hkl = _structure(name, source_dir, cache_dir, table)
    result, gpu = _timed(calc, model, hkl, variant, _ops())
    ops = result.info["ops"]
    timings = {op: _stats(info["times_s"]) for op, info in ops.items()}
    medians = {op: t["median_s"] for op, t in timings.items() if op != "first_f_calc"}
    device = (metadata["gpu"] or "").split(",")[0] if variant.build == "test" else metadata["cpu"]["model"]
    case = name if table == "xray" else f"{name}-{table}"
    key = f"{metadata['system']}|{device}|{case}|{variant.name}"
    baseline, regressions = _baseline_check(cache_dir, key, medians)
    xrs = model.xrs()
    out = {
        "structure": name,
        "table": table,
        "variant": variant.name,
        "reflections": int(len(hkl)),
        "atoms": len(model.base["scatterers"]),
        "symmetry_operations": int(xrs.space_group().order_z()),
        "setup_s": result.info["setup_s"],
        "first_f_calc_s": ops["first_f_calc"]["times_s"][0],
        "timings": timings,
        "host_peak_rss_mib": result.info["peak_rss_mib"],
        "metadata": metadata,
        "baseline": baseline,
        "regressions": regressions,
    }
    if gpu:
        out["gpu_memory_mib"] = {
            "peak": gpu.peak_mib, "mean": gpu.mean_mib, "baseline": gpu.baseline_mib,
            "peak_above_baseline": gpu.peak_above_baseline_mib, "samples": gpu.samples,
        }
    elif variant.build == "test":
        out["gpu_memory_unavailable"] = _gpu_memory_unavailable()
    _TIMINGS[(name, table, variant.name)] = out
    report(out)
    if gpu:
        assert gpu.peak_above_baseline_mib > 0, "GPU memory never rose: Engine4 did not run on the GPU"
    assert not regressions, f"more than {REGRESSION - 1:.0%} slower than the baseline: {regressions}"
    return out


def _params(structure, table, slow):
    marks = [pytest.mark.veryslow] if slow else []
    out = []
    for v in _variants():
        m = marks + ([pytest.mark.sycl] if v.build == "test" else [])
        if structure in ("T5", "T6") and v.build == "ref":
            m = m + [pytest.mark.veryslow]
        out.append(pytest.param(structure, table, v, marks=m, id=f"{structure}-{table}-{v.name}"))
    return out


PERF_CASES = (
    _params("T3", "xray", False) + _params("T5", "xray", True) + _params("T6", "xray", True)
    + _params("1AHO", "xray", False) + _params("T3", "electron", False) + _params("1AHO", "electron", False)
    + _params("T5", "electron", True) + _params("T6", "electron", True)
)


@pytest.mark.parametrize("structure,table,variant", PERF_CASES)
def test_perf_minimum_and_ps2_reference_set(structure, table, variant, calc, source_dir, cache_dir, metadata,
                                            report, request):
    """PERF-min (T3, T5, T6, X-ray) and PS2 (the same plus 1AHO, X-ray and ED)."""
    if variant.build == "test":
        request.getfixturevalue("sycl_warmup")
    _run(structure, table, variant, calc, source_dir, cache_dir, metadata, report)


@pytest.mark.parametrize("variant", [pytest.param(v, marks=[pytest.mark.sycl] if v.build == "test" else [], id=v.name)
                                     for v in (*GPU_VARIANTS, CPU_FP64)])
@pytest.mark.parametrize("case", ("T0-2A", "T0-1refl"))
def test_ps1_overhead(case, variant, calc, source_dir, cache_dir, metadata, report, request):
    """PS1: the lower bound set by start-up and transfers, on tyrosine (T0) at
    2 A (about 300 reflections) and on a single reflection."""
    if variant.build == "test":
        request.getfixturevalue("sycl_warmup")
    _run(case, "xray", variant, calc, source_dir, cache_dir, metadata, report)


def _scaling_point(calc, model, hkl, variant, label):
    result, gpu = _timed(calc, model, hkl, variant, _ops(repeats=3, per_class=False))
    ops = result.info["ops"]
    xrs = model.xrs()
    terms = xrs.scatterers().size() * xrs.space_group().order_z() * len(hkl)
    point = {"point": label, "atoms": int(xrs.scatterers().size()), "symmetry_operations": int(xrs.space_group().order_z()),
             "reflections": int(len(hkl)), "first_f_calc_s": ops["first_f_calc"]["times_s"][0]}
    for op in ("f_calc", "gradients"):
        med = float(np.median(ops[op]["times_s"]))
        point[op] = {"median_s": med, "terms_per_s": terms / med}
    if gpu:
        point["gpu_memory_peak_above_baseline_mib"] = gpu.peak_above_baseline_mib
    return point


def _fit(points, x_key):
    """Least-squares memory = a + b x over the points (MS1)."""
    x = np.array([p[x_key] for p in points], dtype=float)
    y = np.array([p["gpu_memory_peak_above_baseline_mib"] for p in points], dtype=float)
    b, a = np.polyfit(x, y, 1) if len(x) > 1 else (0.0, y[0])
    return {"intercept_mib": float(a), "mib_per_unit": float(b), "bytes_per_unit": float(b * 2**20)}


def _indices_for(xrs, n: int, seed: int) -> np.ndarray:
    """``n`` random reflections, from a d_min sphere holding about 2n."""
    d_min = (4.19 * xrs.unit_cell().volume() / (2 * n)) ** (1 / 3)
    return structures.random_indices(xrs.unit_cell().parameters(), d_min, n, seed)


PS3_ATOMS = (1000, 4000, 16000)
PS3_ATOMS_SLOW = (35000, 87000)
PS3_REFLECTIONS = (35000, 140000, 560000)
PS3_REFLECTIONS_SLOW = (4000000,)
PS3_GROUPS = (("P 1", 1), ("P 1 21 1", 2), ("P 21 21 21", 4), ("C 2 2 21", 8))
PS3_FIXED_REFLECTIONS = 35000
PS3_FIXED_ATOMS = 1000


def _ps3_atoms(calc, sizes):
    points = {v.name: [] for v in (GPU_FP64, GPU_MIX)}
    for n in sizes:
        xrs = structures.dispersed_tyrosines(n, seed=models.SEED)
        model = Model.of(f"PS3-tyr-{n}", xrs)
        hkl = _indices_for(xrs, PS3_FIXED_REFLECTIONS, models.SEED)
        for v in (GPU_FP64, GPU_MIX):
            points[v.name].append(_scaling_point(calc, model, hkl, v, f"{n} atoms"))
    return points


def _ps3_reflections(calc, sizes):
    xrs = structures.dispersed_tyrosines(PS3_FIXED_ATOMS, seed=models.SEED)
    model = Model.of(f"PS3-tyr-{PS3_FIXED_ATOMS}", xrs)
    points = {v.name: [] for v in (GPU_FP64, GPU_MIX)}
    for n in sizes:
        hkl = _indices_for(xrs, n, models.SEED)
        for v in (GPU_FP64, GPU_MIX):
            points[v.name].append(_scaling_point(calc, model, hkl, v, f"{n} reflections"))
    return points


def _ms1(points, x_key):
    fits = {name: _fit(p, x_key) for name, p in points.items()}
    ratio = [p_mix["gpu_memory_peak_above_baseline_mib"] / p_fp64["gpu_memory_peak_above_baseline_mib"]
             for p_fp64, p_mix in zip(points["GPU-FP64"], points["GPU-MIX"])]
    return {"fit": fits, "gpu_mix_over_gpu_fp64": ratio}


@pytest.mark.sycl
@pytest.mark.parametrize("sizes", [pytest.param(PS3_ATOMS, id="default"),
                                   pytest.param(PS3_ATOMS_SLOW, id="large", marks=pytest.mark.veryslow)])
def test_ps3_ms1_scaling_with_atoms(calc, sycl_warmup, sizes, report):
    """PS3 and MS1: dispersed tyrosines in P1, 35k reflections, atoms varied."""
    points = _ps3_atoms(calc, sizes)
    unavailable = _gpu_memory_unavailable()
    if unavailable:
        report({"points": points, "gpu_memory_unavailable": unavailable})
        pytest.skip(f"MS1 needs GPU memory, not measured: {unavailable}")
    report({"points": points, "ms1": _ms1(points, "atoms")})
    for name, pts in points.items():
        assert all(p["gpu_memory_peak_above_baseline_mib"] > 0 for p in pts), name


@pytest.mark.sycl
@pytest.mark.parametrize("sizes", [pytest.param(PS3_REFLECTIONS, id="default"),
                                   pytest.param(PS3_REFLECTIONS_SLOW, id="large", marks=pytest.mark.veryslow)])
def test_ps3_ms1_scaling_with_reflections(calc, sycl_warmup, sizes, report):
    """PS3 and MS1: 1k atoms of dispersed tyrosines in P1, reflections varied."""
    points = _ps3_reflections(calc, sizes)
    unavailable = _gpu_memory_unavailable()
    if unavailable:
        report({"points": points, "gpu_memory_unavailable": unavailable})
        pytest.skip(f"MS1 needs GPU memory, not measured: {unavailable}")
    report({"points": points, "ms1": _ms1(points, "reflections")})
    for name, pts in points.items():
        assert all(p["gpu_memory_peak_above_baseline_mib"] > 0 for p in pts), name


@pytest.mark.sycl
def test_ps3_scaling_with_symmetry_operations(calc, sycl_warmup, report):
    """PS3: 1k random atoms in the asymmetric unit ("000" types), 35k
    reflections, 1, 2, 4 and 8 symmetry operations."""
    points = {v.name: [] for v in (GPU_FP64, GPU_MIX)}
    for sg, ops in PS3_GROUPS:
        xrs = structures.random_general(sg, PS3_FIXED_ATOMS, models.SEED)
        assert xrs.space_group().order_z() == ops
        model = Model.of(f"PS3-rnd-{sg.replace(' ', '')}", xrs, bank="empty")
        hkl = _indices_for(xrs, PS3_FIXED_REFLECTIONS, models.SEED)
        for v in (GPU_FP64, GPU_MIX):
            points[v.name].append(_scaling_point(calc, model, hkl, v, f"{ops} operations"))
    report({"points": points})


@pytest.mark.sycl
@pytest.mark.parametrize("structure", [pytest.param("T3", id="T3"), pytest.param("T5", id="T5", marks=pytest.mark.veryslow)])
def test_ps4_taam_and_000_types(calc, sycl_warmup, source_dir, cache_dir, structure, report):
    """PS4: the same structure with TAAM types and with "000" types only."""
    base, hkl = _structure(structure, source_dir, cache_dir)
    out = {}
    for bank in ("matts", "empty"):
        model = Model.of(f"{structure}-{bank}", base.xrs(), bank=bank)
        for v in (GPU_FP64, GPU_MIX, INTERMEDIATE) + ((CPU_FP64,) if structure == "T3" else ()):
            result, _ = _timed(calc, model, hkl, v, _ops(repeats=3, per_class=False))
            out.setdefault(v.name, {})[bank] = {op: float(np.median(result.info["ops"][op]["times_s"]))
                                                for op in ("f_calc", "gradients")}
    for name, banks in out.items():
        banks["taam_over_000"] = {op: banks["matts"][op] / banks["empty"][op] for op in ("f_calc", "gradients")}
    report({"structure": structure, "reflections": int(len(hkl)), "median_s": out})


PS5_XRAY = (
    GPU_FP64,
    INTERMEDIATE,
    INTERMEDIATE.with_options("intermediate-radial-fp64", radial="fp64"),
    GPU_MIX.with_options("GPU-MIX-tile-1", tile_size=1),
    GPU_MIX.with_options("GPU-MIX-tile-16", tile_size=16),
    GPU_MIX,
    GPU_MIX.with_options("GPU-MIX-tile-64", tile_size=64),
    GPU_MIX_RADIAL_FP64,
)
PS5_ED = (GPU_FP64, GPU_MIX, GPU_MIX_RADIAL_FP64)


@pytest.mark.sycl
@pytest.mark.parametrize("structure,table", [pytest.param("T3", "xray", id="T3-xray"),
                                             pytest.param("T3", "electron", id="T3-electron"),
                                             pytest.param("T6", "xray", id="T6-xray", marks=pytest.mark.veryslow)])
def test_ps5_accuracy_time_tradeoffs(calc, sycl_warmup, source_dir, cache_dir, results_dir, request, structure, table,
                                     report):
    """PS5: each variant timed (F, F + gradients) together with e(h), r_g
    and delta' (FP32 u, GPU-FP64 sum t^2, K = 20) against the reference:
    CPU-FP64 for T3; GPU-FP64 for T6, whose CPU-FP64 reference takes hours
    (GPU-FP64 matches it to ~1e-13, set 2). Tile size T = 1, 16, 32, 64;
    radial functions from tables or in FP64 once per reflection (with ED this
    is also the Mott-Bethe choice); the intermediate variant."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model, hkl = _structure(structure, source_dir, cache_dir, table)
    dt = random_dtarget(len(hkl), models.SEED)
    accuracy_op = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    reference = CPU_FP64 if structure == "T3" else GPU_FP64
    ref = calc.run(reference, model, hkl, accuracy_op, {"dt": dt}, cache=True)
    sumsq = calc.run(GPU_FP64, model, hkl,
                     [{"op": "sumsq", "name": "s", "dtarget": "dt", "k": 20, "seed": models.SEED}], {"dt": dt}, cache=True)
    s = {k: sumsq[f"s.{k}"] for k in ("site", "adp", "occ")}
    s["adp_sizes"] = ref["g.adp_sizes"]
    denom = metrics.sum_f_squared(model.xrs(), hkl, table)
    rows = {}
    for v in PS5_XRAY if table == "xray" else PS5_ED:
        result = calc.run(v, model, hkl, _ops(repeats=REPEATS, per_class=False) + accuracy_op, {"dt": dt}, cache=False)
        ops = result.info["ops"]
        grads = metrics.gradient_report(result.gradient("g"), ref.gradient("g"), s, u=metrics.U_FP32)
        rows[v.name] = {
            "options": dict(v.options),
            "precision": v.precision,
            "f_calc_median_s": float(np.median(ops["f_calc"]["times_s"])),
            "gradients_median_s": float(np.median(ops["gradients"]["times_s"])),
            "e_h": metrics.summary(metrics.e_h(result["g.f"], ref["g.f"], denom)),
            "rel_l2": metrics.rel_l2(result["g.f"], ref["g.f"]),
            "r_g": grads["all"]["r_g"],
            "delta_prime_p99": {g: e["delta_prime"]["p99"] for g, e in grads.items() if "delta_prime" in e},
        }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, row in rows.items():
        ax.loglog(row["gradients_median_s"], max(row["e_h"]["p99"], 1e-16), "o")
        ax.annotate(name, (row["gradients_median_s"], max(row["e_h"]["p99"], 1e-16)), fontsize=7)
    ax.set_xlabel("F + gradients, median s")
    ax.set_ylabel(f"p99 e(h) vs {reference.name}")
    ax.set_title(f"{model.name}: accuracy against time")
    plot = results_dir / request.module.__name__ / f"{request.node.name}.png"
    plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot, dpi=120, bbox_inches="tight")
    plt.close(fig)
    report({"structure": structure, "table": table, "reference": reference.name, "variants": rows, "plot": plot.name})


NSYS_SCRIPT = """
import json, sys, time
sys.path.insert(0, {tests!r})
import numpy as np, models, structures, pydiscamb
from cctbx.array_family import flex
from sf import Model
job = json.loads(sys.argv[1])
xrs = structures.from_pdb(job["pdb"])
w = pydiscamb.DiscambWrapper(xrs, method=pydiscamb.FCalcMethod.TAAM, **job["kwargs"])
hkl = structures.miller_indices(xrs, job["d_min"])
w.set_indices(flex.miller_index([tuple(map(int, h)) for h in hkl]))
dt = [complex(x) for x in np.random.default_rng(1).standard_normal(len(hkl))]
times = []
for i in range(job["calls"] + 1):
    w.update_structure(xrs)
    t = time.perf_counter()
    if job["what"] == "f_calc":
        w.f_calc()
    else:
        w.selected_d_target_d_params(dt, True, True, True, False)
    times.append(time.perf_counter() - t)
print("TIMES " + json.dumps(times), flush=True)
"""
PS6_CALLS = 5


def _nsys_profile(run_dir, env_exec, variant, what, source_dir, tests_dir):
    report = run_dir / f"{variant.name}-{what}"
    job = {"pdb": str(Path(source_dir) / "scripts/examples/3NIR/3NIR.pdb"), "d_min": models.M1_D_MIN,
           "kwargs": {k: v for k, v in variant.kwargs().items()}, "what": what, "calls": PS6_CALLS}
    proc = subprocess.run(
        [env_exec, NSYS, "profile", "--trace=cuda", "--cuda-memory-usage=true", "--force-overwrite=true",
         "-o", str(report), "python", "-c", NSYS_SCRIPT.format(tests=str(tests_dir)), json.dumps(job)],
        capture_output=True, text=True, cwd=run_dir,
    )
    times = next((json.loads(l[6:]) for l in proc.stdout.splitlines() if l.startswith("TIMES ")), None)
    rep = report.with_suffix(".nsys-rep")
    assert times and rep.exists(), f"nsys run failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    db = report.with_suffix(".sqlite")
    subprocess.run([env_exec, NSYS, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(db), str(rep)],
                   capture_output=True, text=True, check=True)
    con = sqlite3.connect(db)
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}

    def total(table, where=""):
        if table not in tables:
            return 0.0, 0
        row = con.execute(f"select sum(end - start), count(*) from {table} {where}").fetchone()
        return (row[0] or 0) * 1e-9, row[1]

    kernel_s, kernels = total("CUPTI_ACTIVITY_KIND_KERNEL")
    h2d_s, h2d = total("CUPTI_ACTIVITY_KIND_MEMCPY", "where copyKind = 1")
    d2h_s, d2h = total("CUPTI_ACTIVITY_KIND_MEMCPY", "where copyKind = 2")
    events = con.execute("select memoryOperationType, bytes from CUDA_GPU_MEMORY_USAGE_EVENTS "
                         "where memKind = 2 order by start").fetchall() if "CUDA_GPU_MEMORY_USAGE_EVENTS" in tables else []
    live = peak = 0
    for op, size in events:
        live += size if op == 0 else -size
        peak = max(peak, live)
    con.close()
    calls = PS6_CALLS + 1
    steady = float(np.median(times[1:]))
    per_call = {"kernel_s": kernel_s / calls, "h2d_s": h2d_s / calls, "d2h_s": d2h_s / calls}
    return {
        "first_call_s": times[0],
        "steady_call_median_s": steady,
        "per_call_mean": per_call,
        "host_s": steady - sum(per_call.values()),
        "kernels": kernels, "h2d_copies": h2d, "d2h_copies": d2h,
        "device_allocations": sum(1 for op, _ in events if op == 0),
        "device_buffer_peak_mib": peak / 2**20,
    }


@pytest.mark.sycl
def test_ps6_mem_min_phase_breakdown_and_buffer_sum(tmp_path, source_dir, sycl_warmup, report):
    """PS6 and the SYCL-buffer half of MEM-min, on T3 under Nsight Systems:
    kernel time, host-to-device and device-to-host transfers per call, host
    work as the rest of the call, the first (JIT) call apart; device memory
    as the peak sum of live device allocations (the SYCL buffers; no
    Engine4 hook needed). Calls 2-6 are averaged, so the per-call kernel and
    copy times include the first call's share (1/6)."""
    if NSYS is None:
        pytest.skip("nsys is not installed in this image")
    env_exec = os.environ["DISCAMB_TEST_ENV_EXEC"]
    out = {}
    for v in GPU_VARIANTS:
        for what in ("f_calc", "gradients"):
            out.setdefault(v.name, {})[what] = _nsys_profile(tmp_path, env_exec, v, what, source_dir,
                                                            Path(__file__).parent)
    report({"structure": "T3", "calls": PS6_CALLS + 1, "breakdown": out})
    for name, whats in out.items():
        for what, r in whats.items():
            assert r["kernels"] >= PS6_CALLS and r["device_buffer_peak_mib"] > 0, (name, what, r)


NCU_METRICS = {
    "compute_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "memory_pct": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "fp64_pipe_pct": "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active",
    "fma_pipe_pct": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "duration_ns": "gpu__time_duration.sum",
}
NCU_SCRIPT = """
import sys
sys.path.insert(0, {tests!r})
import structures, pydiscamb
from cctbx.array_family import flex
xrs = structures.from_pdb({pdb!r})
w = pydiscamb.DiscambWrapper(xrs, method=pydiscamb.FCalcMethod.TAAM, **{kwargs!r})
w.set_indices(flex.miller_index([tuple(map(int, h)) for h in structures.miller_indices(xrs, {d_min})]))
w.f_calc()
"""


@pytest.mark.sycl
def test_ps7_compute_or_memory_bound(tmp_path, source_dir, backend, sycl_warmup, report):
    """PS7: Nsight Compute speed-of-light of the F kernel on T3 for GPU-FP64,
    GPU-MIX and intermediate. Needs the GPU performance counters: the host
    driver must allow them (NVreg_RestrictProfilingToAdminUsers=0) or the
    container must run with --cap-add SYS_ADMIN. Throughput against size is
    in the PS3 tests."""
    if backend != "cuda" or NCU is None:
        pytest.skip("Nsight Compute needs the CUDA backend and ncu")
    env_exec = os.environ["DISCAMB_TEST_ENV_EXEC"]
    out = {}
    for v in GPU_VARIANTS:
        script = NCU_SCRIPT.format(tests=str(Path(__file__).parent), kwargs=v.kwargs(), d_min=models.M1_D_MIN,
                                   pdb=str(Path(source_dir) / "scripts/examples/3NIR/3NIR.pdb"))
        proc = subprocess.run([NCU, "--csv", "--metrics", ",".join(NCU_METRICS.values()), "-c", "1",
                               env_exec, "python", "-c", script], capture_output=True, text=True, cwd=tmp_path)
        if "ERR_NVGPUCTRPERM" in proc.stdout + proc.stderr:
            pytest.skip("no access to the GPU performance counters (ERR_NVGPUCTRPERM); see the docstring")
        values = {}
        for line in proc.stdout.splitlines():
            cells = [c.strip('"') for c in re.findall(r'"[^"]*"', line)]
            if len(cells) >= 3 and cells[-3] in NCU_METRICS.values():
                values[next(k for k, m in NCU_METRICS.items() if m == cells[-3])] = float(cells[-1].replace(",", ""))
        assert values, f"no ncu metrics parsed:\n{proc.stdout[-3000:]}\n{proc.stderr[-2000:]}"
        values["bound"] = "compute" if values.get("compute_pct", 0) >= values.get("memory_pct", 0) else "memory"
        out[v.name] = values
    report({"structure": "T3", "kernel": "F only", "ncu": out})


@pytest.mark.sycl
@pytest.mark.parametrize("structure", [pytest.param("T3", id="T3"), pytest.param("T5", id="T5", marks=pytest.mark.veryslow)])
def test_ps8_ratios(calc, source_dir, cache_dir, metadata, structure, report, request):
    """PS8: GPU-MIX / GPU-FP64, GPU-MIX / intermediate, GPU / CPU on this
    machine, and terms (atom x symmetry operation x reflection) per second,
    from the PERF runs of this session (run here if missing)."""
    request.getfixturevalue("sycl_warmup")
    rows = {}
    for v in (*GPU_VARIANTS, CPU_FP64, ALL_CORES):
        if structure == "T5" and v.build == "ref":
            continue
        key = (structure, "xray", v.name)
        if key not in _TIMINGS:
            try:
                _run(structure, "xray", v, calc, source_dir, cache_dir, metadata, lambda d: None)
            except (Exception, pytest.fail.Exception) as e:  # n_cores > 1 throws (P3)
                rows[v.name] = {"error": str(e).strip().splitlines()[-1][:300]}
                continue
        t = _TIMINGS[key]
        terms = t["atoms"] * t["symmetry_operations"] * t["reflections"]
        rows[v.name] = {op: {"median_s": t["timings"][op]["median_s"],
                             "terms_per_s": terms / t["timings"][op]["median_s"]} for op in ("f_calc", "gradients")}

    def ratio(a, b):
        if "error" in rows.get(a, {"error": 1}) or "error" in rows.get(b, {"error": 1}):
            return None
        return {op: rows[a][op]["median_s"] / rows[b][op]["median_s"] for op in ("f_calc", "gradients")}

    ratios = {
        "GPU-MIX / GPU-FP64": ratio("GPU-MIX", "GPU-FP64"),
        "GPU-MIX / intermediate": ratio("GPU-MIX", "intermediate"),
        "GPU-FP64 / CPU-FP64": ratio("GPU-FP64", "CPU-FP64"),
        "GPU-MIX / CPU-FP64": ratio("GPU-MIX", "CPU-FP64"),
        f"GPU-MIX / {ALL_CORES.name}": ratio("GPU-MIX", ALL_CORES.name),
    }
    report({"structure": structure, "times": rows, "time_ratios": ratios})
    assert ratios["GPU-MIX / GPU-FP64"] is not None


@pytest.mark.sycl
@pytest.mark.parametrize("structure", [pytest.param("T3", id="T3"), pytest.param("T5", id="T5", marks=pytest.mark.veryslow)])
def test_ps9_empty_iam_subcalculator(calc, sycl_warmup, source_dir, cache_dir, structure, report):
    """PS9 (step 1.2, 11.1): CombinedStructureFactorCalculator skips its empty
    IAM sub-calculator since 540bf06. The time before the fix is measured
    with one Hg atom (Z > 36, so no HC parameters: it goes to the IAM
    sub-calculator), which makes that sub-calculator run its loop over all
    atoms and reflections as the empty one did before the fix."""
    base, hkl = _structure(structure, source_dir, cache_dir)
    with_iam = structures.add_ions(base.xrs(), "Hg", 1, models.SEED, min_distance=4.0)
    out = {}
    for label, xrs in (("after: IAM sub-calculator empty, skipped", base.xrs()),
                       ("before (proxy): IAM sub-calculator with one atom", with_iam)):
        model = Model.of(f"{structure}-{'iam' if xrs is with_iam else 'hc'}", xrs)
        for v in (GPU_MIX, GPU_FP64):
            result, _ = _timed(calc, model, hkl, v, _ops(repeats=REPEATS, per_class=False))
            out.setdefault(v.name, {})[label] = {op: float(np.median(result.info["ops"][op]["times_s"]))
                                                 for op in ("f_calc", "gradients")}
    for name, d in out.items():
        after, before = d.values()
        d["overhead_s"] = {op: before[op] - after[op] for op in ("f_calc", "gradients")}
    report({"structure": structure, "reflections": int(len(hkl)), "median_s": out})
    for name, d in out.items():
        assert d["overhead_s"]["gradients"] > 0, (name, d)


MS2_MARGIN_MIB = 128
MS2_RANGE = (100_000, 20_000_000)


@pytest.mark.sycl
def test_ms2_largest_job_that_fits(calc, sycl_warmup, backend, report):
    """MS2: another process leaves the context's needs plus MS2_MARGIN_MIB
    of device memory free; bisection finds the largest reflection count (1k
    atoms, GPU-MIX, F) that still runs, and checks that the next larger one
    fails with a Python exception, not a crash (E7 at the limit). The limit is
    compared with the prediction from the bytes per reflection of two free
    runs."""
    from test_set5_optimal_plan import HOG

    if backend != "cuda":
        pytest.skip("the memory hog (HOG) allocates through libcuda: CUDA backend only")
    unavailable = _gpu_memory_unavailable()
    if unavailable:
        pytest.skip(f"MS2 needs GPU memory, not measured: {unavailable}")

    env_exec = os.environ["DISCAMB_TEST_ENV_EXEC"]
    xrs = structures.dispersed_tyrosines(PS3_FIXED_ATOMS, seed=models.SEED)
    model = Model.of(f"PS3-tyr-{PS3_FIXED_ATOMS}", xrs)
    ops = [{"op": "f_calc", "name": "f"}]
    free = [_scaling_point(calc, model, _indices_for(xrs, n, models.SEED), GPU_MIX, f"{n}") for n in (100_000, 1_000_000)]
    fit = _fit(free, "reflections")
    left = fit["intercept_mib"] + MS2_MARGIN_MIB
    predicted = int(MS2_MARGIN_MIB / fit["mib_per_unit"])

    def attempt(n):
        hog = subprocess.Popen([env_exec, "python", "-c", HOG, str(left)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            line = hog.stdout.readline()
            assert line.startswith("HOLDING"), f"memory hog failed: {line}{hog.stderr.read()}"
            run = calc.run(GPU_MIX, model, _indices_for(xrs, n, models.SEED), ops, cache=False, check=False)
        finally:
            hog.stdin.close()
            hog.wait(timeout=60)
        return run

    lo, hi = MS2_RANGE
    trace = {}
    last_error = None
    while hi / lo > 1.25:
        mid = int(np.sqrt(lo * hi))
        run = attempt(mid)
        ok = bool(run.arrays)
        trace[mid] = "ok" if ok else {"returncode": run.info["returncode"],
                                      "message": run.info["stderr"].strip().splitlines()[-1][:200]}
        if ok:
            lo = mid
        else:
            hi, last_error = mid, trace[mid]
    report({"left_mib": left, "free_runs": free, "fit": fit, "predicted_limit_reflections": predicted,
            "largest_ok_reflections": lo, "smallest_failing_reflections": hi, "attempts": trace})
    assert last_error is not None, "no attempt failed: the squeeze did not limit the job"
    assert last_error["returncode"] > 0 and "Error" in last_error["message"], last_error
