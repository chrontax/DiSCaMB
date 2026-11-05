"""Set 6 = step 7 of the test plan: the performance minimum (PERF-*, MEM-min).

T3 (3NIR, 0.48 A), T5 (6IPU, P2_1 2_1 2_1, 2 A) and T6 (6IPU in P1, 2 A) in
GPU-FP64 and CPU-FP64 with 1 thread and with every core. Per case, in one
process: the first f_calc (JIT for GPU) on its own, then DISCAMB_PERF_REPEATS
(default 5) timed calls each of f_calc, F with all derivatives and F with each
derivative class, reported as median and IQR, with the peak host RSS and, for
GPU-FP64, the GPU memory sampled during the run. Results carry the run
metadata (spec 11.1) and are compared with a per-machine baseline in the
cache directory: a median more than 10% above it fails the test.
DISCAMB_PERF_UPDATE_BASELINE=1 replaces the baseline instead.
T5 and T6 are marked veryslow.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import pytest

import models
import structures
from sf import CPU_FP64, GPU_FP64, Model, Variant, random_dtarget
from tools import GpuMemoryProfiler

REPEATS = int(os.environ.get("DISCAMB_PERF_REPEATS", "5"))
REGRESSION = 1.10
SELECTIONS = {"site": (True, False, False), "adp": (False, True, False), "occ": (False, False, True)}


def _variants():
    n = os.cpu_count() or 1
    return [GPU_FP64, CPU_FP64, Variant(f"CPU-FP64-{n}t", "ref", "CPU", n)]


def _structure(name, source_dir):
    if name == "T3":
        xrs = structures.from_pdb(Path(source_dir) / "scripts/examples/3NIR/3NIR.pdb")
        return Model.of("T3", xrs), structures.miller_indices(xrs, models.M1_D_MIN)
    xrs = structures.from_pdb(Path(source_dir) / "scripts/examples/6IPU/6IPU.pdb")
    if name == "T6":
        xrs = structures.expand_to_p1(xrs)
    return Model.of(name, xrs), structures.miller_indices(xrs, 2.0)


def _ops():
    ops = [
        {"op": "timing", "name": "first_f_calc", "what": "f_calc", "repeats": 1},
        {"op": "timing", "name": "f_calc", "what": "f_calc", "repeats": REPEATS},
        {"op": "timing", "name": "gradients", "what": "gradients", "dtarget": "dt", "repeats": REPEATS},
    ]
    for name, sel in SELECTIONS.items():
        ops.append(
            {"op": "timing", "name": f"gradients_{name}", "what": "gradients", "dtarget": "dt",
             "select": list(sel), "repeats": REPEATS}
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


@pytest.fixture(scope="module")
def metadata(source_dir, build_dirs, build, system):
    cpu = next(
        (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")),
        platform.processor(),
    )
    gpu = _cmd(
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
        "--format=csv,noheader",
    )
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


def _run(name, variant, calc, source_dir, cache_dir, metadata, report):
    model, hkl = _structure(name, source_dir)
    dtarget = random_dtarget(len(hkl), models.SEED)
    profiler = GpuMemoryProfiler() if variant.build == "test" else None
    if profiler:
        profiler.start()
    result = calc.run(variant, model, hkl, _ops(), {"dt": dtarget}, cache=False)
    gpu = profiler.stop() if profiler else None

    ops = result.info["ops"]
    timings = {op: _stats(info["times_s"]) for op, info in ops.items()}
    medians = {op: t["median_s"] for op, t in timings.items() if op != "first_f_calc"}
    device = (metadata["gpu"] or "").split(",")[0] if variant.build == "test" else metadata["cpu"]["model"]
    key = f"{metadata['system']}|{device}|{name}|{variant.name}"
    baseline, regressions = _baseline_check(cache_dir, key, medians)
    out = {
        "structure": name,
        "variant": variant.name,
        "reflections": int(len(hkl)),
        "atoms": len(model.base["scatterers"]),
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
    report(out)
    if gpu:
        assert gpu.peak_above_baseline_mib > 0, "GPU memory never rose: Engine4 did not run on the GPU"
    assert not regressions, f"more than {REGRESSION - 1:.0%} slower than the baseline: {regressions}"


def _params(structure, slow):
    marks = [pytest.mark.veryslow] if slow else []
    out = []
    for v in _variants():
        m = marks + ([pytest.mark.sycl] if v.build == "test" else [])
        if structure in ("T5", "T6") and v.name == "CPU-FP64":
            m = m + [pytest.mark.veryslow]
        out.append(pytest.param(structure, v, marks=m, id=f"{structure}-{v.name}"))
    return out


@pytest.mark.parametrize(
    "structure,variant", _params("T3", False) + _params("T5", True) + _params("T6", True)
)
def test_perf_minimum(structure, variant, calc, source_dir, cache_dir, metadata, report, request):
    if variant.build == "test":
        request.getfixturevalue("sycl_warmup")
    _run(structure, variant, calc, source_dir, cache_dir, metadata, report)
