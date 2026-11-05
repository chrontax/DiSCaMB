"""Set 1 = step 1 of the test plan (preparation gates, P1-P4).

P1  both builds exist as intended and none uses fast-math
P2  cctbx-DiSCaMB conventions on CPU-FP64: absences, centric phases, h vectors
P3  CPU-FP64 with 1 and N threads gives the same result
P4  Engine4 electron scattering: GPU-FP64 matches CPU-FP64 on T0 (ED)
"""

import json
import re
import shlex
import subprocess

import numpy as np
import pytest

import metrics
import models
import structures
from sf import CPU_FP64, GPU_FP64, Model, random_dtarget

# P2: spec 12 expects ~1e-15 * sqrt(sum |f_j|^2). The FP64 phase of a term
# exp(2 pi i h.x) is off by ~u * |2 pi h.x|; measured maxima are 3.4e-14
# (screw-axis absences) and 3.0e-14 (centric phases) at d_min = 1 A.
CONVENTION_TOL = 1e-13
H_VECTOR_TOL = 1e-4
THREADS_TOL = 1e-13
GPU_TOL = 1e-11

UNSAFE_FLAGS = (
    "-ffast-math",
    "-Ofast",
    "-funsafe-math-optimizations",
    "-ffinite-math-only",
    "-fapprox-func",
    "-freciprocal-math",
    "-fassociative-math",
    "-fp-model=fast",
    "-ffp-model=fast",
)
# cc1 options the driver emits when fast-math is in effect
UNSAFE_CC1 = (
    "-ffast-math",
    "-menable-no-infs",
    "-menable-no-nans",
    "-funsafe-math-optimizations",
    "-fapprox-func",
    "-freciprocal-math",
    "-mreassociate",
    "-ffp-model=fast",
)


def _module_ldd(run_in_env, build):
    run = run_in_env(
        "import subprocess, pydiscamb._cpp_module as m;"
        "print(m.__file__);"
        "print(subprocess.run(['ldd', m.__file__], capture_output=True, text=True).stdout)",
        build=build,
    )
    path, _, ldd = run.stdout.partition("\n")
    return path, ldd


def test_p1_builds_are_separate_and_linked_as_intended(run_in_env, build, report):
    ref_path, ref_ldd = _module_ldd(run_in_env, "ref")
    test_path, test_ldd = _module_ldd(run_in_env, "test")
    report({"ref_module": ref_path, "test_module": test_path, "ref_ldd": ref_ldd, "test_ldd": test_ldd})

    assert "libsycl" not in ref_ldd, "the CPU-FP64 reference build links SYCL"
    assert "libgomp" in ref_ldd or "libomp" in ref_ldd, "the reference build has no OpenMP"
    if build == "sycl":
        assert ref_path != test_path
        assert "libsycl" in test_ldd, "the test build does not link SYCL"


def _compile_commands(build_dir):
    return json.loads((build_dir / "compile_commands.json").read_text())


def test_p1_no_fast_math(build_dirs, build, report):
    found = {}
    for name, build_dir in build_dirs.items():
        for entry in _compile_commands(build_dir):
            args = entry.get("arguments") or shlex.split(entry["command"])
            bad = [a for a in args if a in UNSAFE_FLAGS or a.startswith("-fp-model=fast")]
            if bad:
                found.setdefault(name, []).append({"file": entry["file"], "flags": bad})

    expanded = None
    if build == "sycl":
        entry = next(
            e for e in _compile_commands(build_dirs["test"]) if e["file"].endswith("HansenCoppens_SF_Engine4.cpp")
        )
        args = entry.get("arguments") or shlex.split(entry["command"])
        driver = subprocess.run(
            [*args, "-###"], cwd=entry["directory"], capture_output=True, text=True
        )
        assert driver.returncode == 0, driver.stderr
        jobs = [line for line in driver.stderr.splitlines() if '"-cc1"' in line]
        expanded = {
            "cc1_jobs": len(jobs),
            "unsafe": sorted({flag for line in jobs for flag in UNSAFE_CC1 if f'"{flag}"' in line}),
            "fp_contract": sorted(
                {tok.strip('"') for line in jobs for tok in line.split() if tok.startswith('"-ffp-contract')}
            ),
        }
        assert jobs, driver.stderr
    report({"unsafe_flags_in_compile_commands": found, "engine4_driver": expanded})

    assert not found
    if expanded is not None:
        assert not expanded["unsafe"]


@pytest.fixture(scope="module")
def convention_runs(calc):
    """One CPU-FP64 f_calc per space group: absent reflections of the P1
    hemisphere plus the asymmetric unit, tyrosine (TAAM) placed in the group."""
    from cctbx import crystal, miller

    runs = {}
    for sg in structures.SPACE_GROUPS:
        xrs = models.tyrosine_in_group(sg)
        p1 = crystal.symmetry(unit_cell=xrs.unit_cell(), space_group_symbol="P 1")
        p1_hkl = miller.build_set(p1, anomalous_flag=False, d_min=models.M3_D_MIN).indices()
        absent = miller.set(xrs.crystal_symmetry(), p1_hkl, anomalous_flag=False).sys_absent_flags().data()
        absent_hkl = np.array(p1_hkl.select(absent), dtype=np.int32).reshape(-1, 3)
        asu_hkl = structures.miller_indices(xrs, models.M3_D_MIN)
        hkl = np.concatenate([absent_hkl, asu_hkl])
        model = Model.of("P2-" + sg.replace(" ", ""), xrs)
        result = calc.run(CPU_FP64, model, hkl, [{"op": "f_calc", "name": "f"}])
        denom = metrics.sum_f_squared(xrs, hkl, "xray")
        runs[sg] = (xrs, hkl, len(absent_hkl), result["f.f"], denom)
    return runs


def test_p2a_systematic_absences(convention_runs, report):
    out = {}
    for sg, (xrs, hkl, n_absent, f, denom) in convention_runs.items():
        e = (np.abs(f) / np.sqrt(denom))[:n_absent]
        out[sg] = {"absent": n_absent, "max": float(e.max()) if n_absent else None}
    report({"tolerance": CONVENTION_TOL, "groups": out})
    assert any(v["absent"] for v in out.values())
    for sg, v in out.items():
        if v["absent"]:
            assert v["max"] <= CONVENTION_TOL, sg


def test_p2b_centric_phases(convention_runs, report):
    out = {}
    for sg, (xrs, hkl, n_absent, f, denom) in convention_runs.items():
        sg_obj = xrs.space_group()
        asu = hkl[n_absent:]
        dev = []
        for h, fh, d in zip(asu, f[n_absent:], denom[n_absent:]):
            info = sg_obj.phase_restriction(tuple(int(x) for x in h))
            if info.is_centric():
                phi0 = info.ht_angle()
                dev.append(abs((fh * np.exp(-1j * phi0)).imag) / np.sqrt(d))
        out[sg] = {"centric": len(dev), "max": float(max(dev)) if dev else None}
    report({"tolerance": CONVENTION_TOL, "groups": out})
    assert sum(v["centric"] for v in out.values()) > 0
    for sg, v in out.items():
        if v["centric"]:
            assert v["max"] <= CONVENTION_TOL, sg


def _single_atom(cell):
    from cctbx import crystal, xray
    from cctbx.array_family import flex

    symmetry = crystal.symmetry(unit_cell=cell, space_group_symbol="P 1")
    atom = xray.scatterer(label="C1", site=(0.1234, 0.3456, 0.2789), u=0.02, scattering_type="C")
    return xray.structure(crystal_symmetry=symmetry, scatterers=flex.xray_scatterer([atom]))


def test_p2c_h_vectors_give_integer_indices(calc, report):
    """For one atom in P1, dT/dF = 1 gives g = Re(dF/dr) = -2 pi h_cart Im F,
    so the Cartesian h DiSCaMB used is -g / (2 pi Im F); cctbx's
    orthogonalization matrix must map it back onto the integer hkl."""
    from cctbx import sgtbx, uctbx

    cells = {"T0": structures.tyrosine().unit_cell().parameters()}
    for sg in structures.SPACE_GROUPS:
        cells[sg] = structures.cell_params(sgtbx.space_group_info(sg), 21.0)
    rng = np.random.default_rng(models.SEED)
    hkl = rng.integers(-20, 21, size=(300, 3)).astype(np.int32)
    hkl = hkl[np.abs(hkl).sum(axis=1) > 0]

    out = {}
    for name, cell in cells.items():
        model = Model.of("P2c", _single_atom(cell), bank="empty")
        result = calc.run(CPU_FP64, model, hkl, [{"op": "per_hkl", "name": "g", "dtarget_value": [1.0, 0.0]}])
        f, g = result["g.f"], result["g.site"].reshape(-1, 3)
        usable = np.abs(f.imag) > 0.5 * np.abs(f)
        h_cart = -g[usable] / (2 * np.pi * f.imag[usable, None])
        orth = np.array(uctbx.unit_cell(cell).orthogonalization_matrix()).reshape(3, 3)
        recovered = h_cart @ orth
        residual = np.abs(recovered - hkl[usable]).max()
        out[str(name)] = {"cell": list(cell), "reflections": int(usable.sum()), "max_residual": float(residual)}
    report({"tolerance": H_VECTOR_TOL, "cells": out})
    for name, v in out.items():
        assert v["reflections"] > 50, name
        assert v["max_residual"] <= H_VECTOR_TOL, name


def _discamb_error(stderr: str) -> str:
    match = re.search(r"error has occurred:\s*\n(.+)", stderr)
    return match.group(1).strip() if match else stderr.strip().splitlines()[-1]


def _thread_models():
    return [models.t0("xray"), models.m3_tyrosine("P 61")]


def test_p3_threads_give_the_same_result(calc, report):
    out = {}
    failures = []
    for model in _thread_models():
        hkl = structures.miller_indices(model.xrs(), models.T0_D_MIN if model.name.startswith("T0") else models.M3_D_MIN)
        dtarget = random_dtarget(len(hkl), models.SEED)
        ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
        denom = metrics.sum_f_squared(model.xrs(), hkl, model.table)
        one = calc.run(CPU_FP64, model, hkl, ops, {"dt": dtarget})
        entry = {"reflections": len(hkl)}
        for n in (4, 16):
            variant = CPU_FP64.__class__(f"CPU-FP64x{n}", "ref", "CPU", n)
            run = calc.run(variant, model, hkl, ops, {"dt": dtarget}, check=False, cache=False)
            if not run.arrays:
                entry[f"n{n}"] = {"error": run.info["stderr"][-400:]}
                failures.append(f"{model.name} n_cores={n}: {_discamb_error(run.info['stderr'])}")
                continue
            e = metrics.e_h(run["g.f"], one["g.f"], denom)
            rg = metrics.gradient_report(run.gradient("g"), one.gradient("g"))["all"]["r_g"]
            entry[f"n{n}"] = {"max_e_h": float(e.max()), "r_g": rg}
            if e.max() > THREADS_TOL or rg > THREADS_TOL:
                failures.append(f"{model.name} n_cores={n}: max e(h) {e.max():.2e}, r_g {rg:.2e}")
        # fewer threads than requested: an exception or the 1-thread result
        variant = CPU_FP64.__class__("CPU-FP64x8", "ref", "CPU", 8)
        run = calc.run(
            variant, model, hkl, ops, {"dt": dtarget}, extra_env={"OMP_THREAD_LIMIT": "4"}, check=False, cache=False
        )
        if run.arrays:
            e = metrics.e_h(run["g.f"], one["g.f"], denom)
            entry["n8_limit4"] = {"max_e_h": float(e.max())}
            if e.max() > THREADS_TOL:
                failures.append(f"{model.name} n_cores=8, OMP_THREAD_LIMIT=4: max e(h) {e.max():.2e}")
        else:
            raised = run.info["returncode"] == 1 and "Traceback" in run.info["stderr"]
            entry["n8_limit4"] = {"exception": raised, "stderr": run.info["stderr"][-400:]}
            if not raised:
                failures.append(f"{model.name} n_cores=8, OMP_THREAD_LIMIT=4 crashed ({run.info['returncode']})")
        out[model.name] = entry
    report({"tolerance": THREADS_TOL, "models": out})
    assert not failures, "\n".join(failures)


@pytest.mark.sycl
def test_p4_electron_scattering_gpu_matches_cpu(calc, sycl_warmup, report):
    model = models.t0("electron")
    xrs = model.xrs()
    hkl = structures.miller_indices(xrs, models.T0_D_MIN)
    dtarget = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    ref = calc.run(CPU_FP64, model, hkl, ops, {"dt": dtarget})
    gpu = calc.run(GPU_FP64, model, hkl, ops, {"dt": dtarget})
    xray = calc.run(GPU_FP64, models.t0("xray"), hkl, [{"op": "f_calc", "name": "f"}])

    denom = metrics.sum_f_squared(xrs, hkl, "electron")
    e = metrics.e_h(gpu["g.f"], ref["g.f"], denom)
    grads = metrics.gradient_report(gpu.gradient("g"), ref.gradient("g"))
    r_xray = float(np.abs(np.abs(xray["f.f"]) - np.abs(gpu["g.f"])).sum() / np.abs(gpu["g.f"]).sum())
    report(
        {
            "reflections": len(hkl),
            "e_h": metrics.summary(e),
            "rel_l2": metrics.rel_l2(gpu["g.f"], ref["g.f"]),
            "gradients": grads,
            "R_amplitude_electron_vs_xray": r_xray,
        }
    )
    assert metrics.all_finite(gpu["g.f"], gpu["g.site"], gpu["g.adp"], gpu["g.occ"])
    assert r_xray > 0.05, "electron F equals X-ray F: Engine4 ignored electron scattering"
    assert e.max() <= GPU_TOL
    assert grads["all"]["r_g"] <= GPU_TOL
