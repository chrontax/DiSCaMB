"""Set 5 = step 6 of the test plan (optimal plan): structures, space groups,
resolutions and edge cases (O1, O2, E1-E7, T1, T4, T7; all 11 space
groups; d_min 2, 1 and 0.5 A). The accuracy statistics of O5-O8 and the full
binning are in test_set5_optimal_plan_accuracy.py.

Every comparison runs for GPU-FP64 under the step 2 bound and for GPU-MIX
under the (M) bounds of spec 9 (compare.assert_ok); O1 has its own threshold.
"""

from __future__ import annotations

import itertools
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import metrics
import models
import structures
from compare import MIX_E_TOL, PORT_TOL, assert_ok, assert_port_ok, gpu_vs_cpu
from sf import CPU_FP64, GPU_FP64, GPU_MIX, Model, random_dtarget

pytestmark = pytest.mark.sycl

VARIANTS = (GPU_FP64, GPU_MIX)
FRIEDEL_TOL = 1e-6  # spec 9, O1
REPRO_SHARE = 0.1  # O2: the run-to-run spread must stay below 10% of the difference to CPU-FP64


def _sg_id(sg: str) -> str:
    return sg.replace(" ", "").replace(":", "")


BY_VARIANT = pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.name)


@BY_VARIANT
@pytest.mark.parametrize("table", ("xray", "electron"))
@pytest.mark.parametrize("sg", structures.SPACE_GROUPS, ids=_sg_id)
def test_all_space_groups(calc, sycl_warmup, sg, table, variant, report):
    model = Model.of(f"tyr-{_sg_id(sg)}-{table}", models.tyrosine_in_group(sg), table)
    hkl = structures.miller_indices(model.xrs(), models.M3_D_MIN)
    r = gpu_vs_cpu(calc, model, hkl, test=variant)["report"]
    report(r)
    assert_ok(r, variant)


RESOLUTION_MODELS = {
    "tyr-P61": lambda table: models.m3_tyrosine("P 61", table),
    "rnd-F23": lambda table: models.m3_random("F 2 3", table),
}


@BY_VARIANT
@pytest.mark.parametrize("d_min", (2.0, 1.0, 0.5))
@pytest.mark.parametrize("name", RESOLUTION_MODELS)
def test_resolutions(calc, sycl_warmup, name, d_min, variant, report):
    model = RESOLUTION_MODELS[name]("xray")
    hkl = structures.miller_indices(model.xrs(), d_min)
    r = gpu_vs_cpu(calc, model, hkl, test=variant)["report"]
    report(r)
    assert_ok(r, variant)


FRIEDEL_MODELS = {
    "T0-xray": lambda: models.t0("xray"),
    "T0-electron": lambda: models.t0("electron"),
    "tyr-P61": lambda: models.m3_tyrosine("P 61"),
    "tyr-F23": lambda: models.m3_tyrosine("F 2 3"),
}


@BY_VARIANT
@pytest.mark.parametrize("name", FRIEDEL_MODELS)
def test_o1_friedel_consistency(calc, sycl_warmup, name, variant, report):
    model = FRIEDEL_MODELS[name]()
    xrs = model.xrs()
    hkl = structures.miller_indices(xrs, models.M3_D_MIN)
    both = np.concatenate([hkl, -hkl])
    f = calc.run(variant, model, both, [{"op": "f_calc", "name": "f"}])["f.f"]
    n = len(hkl)
    denom = metrics.sum_f_squared(xrs, hkl, model.table)
    dev = np.abs(f[n:] - np.conj(f[:n])) / np.sqrt(denom)
    report({"tolerance": FRIEDEL_TOL, "pairs": n, "deviation": metrics.summary(dev)})
    assert dev.max() <= FRIEDEL_TOL


@pytest.mark.parametrize("case", ("M1-xray", "M3-tyr-F23-electron"))
def test_o2_gpu_mix_reproducible(calc, source_dir, sycl_warmup, case, report):
    """Two GPU-MIX runs: their spread must be well below the GPU-MIX vs
    CPU-FP64 difference (F has no atomics; gradients sum FP64 atomics in a
    run-dependent order)."""
    if case == "M1-xray":
        model = models.m1(source_dir, "xray")
        hkl = structures.miller_indices(model.xrs(), models.M1_D_MIN, anomalous_flag=True)
    else:
        model = models.m3_tyrosine("F 2 3", "electron")
        hkl = structures.miller_indices(model.xrs(), models.M3_D_MIN)
    dt = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    ref = calc.run(CPU_FP64, model, hkl, ops, {"dt": dt})
    first = calc.run(GPU_MIX, model, hkl, ops, {"dt": dt}, cache=False)
    second = calc.run(GPU_MIX, model, hkl, ops, {"dt": dt}, cache=False)
    denom = metrics.sum_f_squared(model.xrs(), hkl, model.table)
    spread = metrics.gradient_report(second.gradient("g"), first.gradient("g"))
    diff = metrics.gradient_report(first.gradient("g"), ref.gradient("g"))
    r = {
        "f_identical": bool(np.array_equal(first["g.f"], second["g.f"])),
        "e_h_spread": metrics.summary(metrics.e_h(second["g.f"], first["g.f"], denom)),
        "e_h_vs_cpu": metrics.summary(metrics.e_h(first["g.f"], ref["g.f"], denom)),
        "r_g_spread": {g: v["r_g"] for g, v in spread.items()},
        "r_g_vs_cpu": {g: v["r_g"] for g, v in diff.items()},
    }
    report(r)
    assert r["e_h_spread"]["max"] <= REPRO_SHARE * r["e_h_vs_cpu"]["median"]
    for group, value in r["r_g_spread"].items():
        assert value <= REPRO_SHARE * r["r_g_vs_cpu"][group], group


@BY_VARIANT
@pytest.mark.parametrize("table", ("electron", "xray"))
def test_e1_reflection_000_and_low_angle(calc, sycl_warmup, table, variant, report):
    """Tyrosine in a 200 A P1 cell: reflection 000 and every reflection from
    d_max = 200 A down to 10 A (ED small-s range of spec 3.2 and 8). The e(h)
    bounds apply to d <= 50 A; reflections with d > 50 A and 000 are
    informational (spec 8)."""
    mol = structures.extend_adps(structures.tyrosine(), models.SEED)
    model = Model.of(f"tyr-200A-{table}", structures.in_big_cell(mol, 200.0), table)
    hkl = np.concatenate([[[0, 0, 0]], structures.miller_indices(model.xrs(), 10.0)])
    c = gpu_vs_cpu(calc, model, hkl, test=variant)
    r = c["report"]
    g = np.array(model.xrs().unit_cell().reciprocal_metrical_matrix())
    dss = structures.d_star_sq(g, hkl)
    informational = dss < 50.0**-2
    e = metrics.e_h(c["test"]["g.f"], c["ref"]["g.f"], c["denom"])
    r["e_h"] = metrics.summary(e[~informational])
    r["e_h d>50A and 000 (informational)"] = metrics.summary(e[informational])
    f000 = {"cpu": complex(c["ref"]["g.f"][0]), "gpu": complex(c["test"]["g.f"][0])}
    report({**r, "f000": {k: [v.real, v.imag] for k, v in f000.items()}})
    assert_ok(r, variant)


@BY_VARIANT
def test_e2_single_reflection(calc, sycl_warmup, variant, report):
    model = models.t0("xray")
    out = {}
    for h in ((1, 2, 3), (-7, 0, 5), (0, 0, 1)):
        r = gpu_vs_cpu(calc, model, [h], test=variant)["report"]
        out[str(h)] = r
        assert_ok(r, variant)
    report(out)


@BY_VARIANT
def test_e2_negative_and_extreme_indices(calc, sycl_warmup, variant, report):
    """T0 at 0.4 A: all eight sign combinations of every index, so the set
    reaches the extreme indices of the sphere in every octant."""
    model = models.t0("xray")
    hkl = structures.miller_indices(model.xrs(), models.T0_D_MIN)
    signs = np.array(list(itertools.product((1, -1), repeat=3)))
    rng = np.random.default_rng(models.SEED)
    full = np.unique(np.concatenate([hkl * s for s in signs]), axis=0)
    extreme = full[np.argsort(np.abs(full).max(axis=1))[-2000:]]
    sample = np.unique(np.concatenate([extreme, full[rng.choice(len(full), 20000, replace=False)]]), axis=0)
    r = gpu_vs_cpu(calc, model, sample, test=variant)["report"]
    r["max_index"] = int(np.abs(sample).max())
    report(r)
    assert_ok(r, variant)


@BY_VARIANT
@pytest.mark.parametrize("end", (7, 8, 15, 16, 17))
def test_e3_index_sets_ending_on_block_boundaries(calc, sycl_warmup, end, variant, report):
    """Engine4 grouped reflections in 8x8x8 index blocks; boxes ending just
    before, on and after a block edge."""
    model = models.m3_tyrosine("P 61")
    r_ = np.arange(-end, end + 1)
    box = np.stack(np.meshgrid(r_, r_, np.arange(0, end + 1), indexing="ij"), -1).reshape(-1, 3)
    box = box[np.abs(box).sum(axis=1) > 0]
    r = gpu_vs_cpu(calc, model, box, test=variant)["report"]
    report(r)
    assert_ok(r, variant)


@BY_VARIANT
def test_e4_all_atoms_switched_off(calc, sycl_warmup, variant, report):
    """pyDiSCaMB does not expose include_atom_contribution, so every atom is
    switched off through occupancy 0 instead: F and the site and ADP
    derivatives must be exactly 0, the occupancy derivatives must match
    CPU-FP64."""
    base = models.t0("xray").xrs()
    off = structures.with_values(base, occupancies={sc.label: 0.0 for sc in base.scatterers()})
    model = Model.of("T0-all-off", base, "xray", "matts", off)
    hkl = structures.miller_indices(base, 1.0)
    dt = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "f_calc", "name": "f"}, {"op": "gradients", "name": "g", "dtarget": "dt"}]
    ref = calc.run(CPU_FP64, model, hkl, ops, {"dt": dt})
    out = calc.run(variant, model, hkl, ops, {"dt": dt})
    occ = metrics.r_g(out["g.occ"], ref["g.occ"])
    r = {
        "max_abs_f": float(np.abs(out["f.f"]).max()),
        "max_abs_f_gradient_path": float(np.abs(out["g.f"]).max()),
        "max_abs_site_derivative": float(np.abs(out["g.site"]).max()),
        "max_abs_adp_derivative": float(np.abs(out["g.adp"]).max()),
        "occupancy_derivative_r_g": occ,
        "cpu_max_abs_f": float(np.abs(ref["f.f"]).max()),
    }
    report(r)
    assert r["max_abs_f"] == 0.0 and r["max_abs_f_gradient_path"] == 0.0
    assert r["max_abs_site_derivative"] == 0.0 and r["max_abs_adp_derivative"] == 0.0
    assert np.abs(ref["g.occ"]).max() > 0
    assert occ <= (1e-11 if variant.precision == "double" else 1e-5)


@BY_VARIANT
def test_e5_extreme_b_at_high_resolution_in_small_cell(calc, sycl_warmup, variant, report):
    """Spec 3/U1 scenario: a = 10 A, B = 0.1 and 200 A^2, d_min = 0.4 A."""
    from cctbx import crystal, xray
    from cctbx.array_family import flex

    symmetry = crystal.symmetry(unit_cell=(10, 10.5, 11, 90, 95, 90), space_group_symbol="P 1")
    scatterers = flex.xray_scatterer()
    sites = ((0.1, 0.2, 0.3), (0.6, 0.15, 0.4), (0.3, 0.7, 0.8), (0.85, 0.55, 0.1))
    for i, (site, b) in enumerate(zip(sites, (0.1, 200.0, 0.1, 200.0))):
        scatterers.append(
            xray.scatterer(label=f"C{i}", site=site, u=b * structures.B_TO_U, scattering_type="C")
        )
    xrs = xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)
    model = Model.of("small-cell-extreme-B", xrs, bank="empty")
    hkl = structures.miller_indices(xrs, 0.4)
    r = gpu_vs_cpu(calc, model, hkl, test=variant)["report"]
    report(r)
    assert_ok(r, variant)


@BY_VARIANT
def test_e5_extreme_b_t0_xray(calc, sycl_warmup, variant, report):
    model = models.t0("xray")
    r = gpu_vs_cpu(calc, model, structures.miller_indices(model.xrs(), models.T0_D_MIN), test=variant)["report"]
    report(r)
    assert_ok(r, variant)


E6_CELL = (5000.0, 5000.0, 5000.0, 90.0, 90.0, 90.0)
E6_BOXES = {"diagonal": ((6900, 7300),) * 3, "axis": ((11800, 12300), (-1500, 1500), (-1500, 1500))}
E6_REFUSAL = re.compile(r"(?i)\b(hkl|miller|ind(ex|ices)|range)\b")


@BY_VARIANT
@pytest.mark.parametrize("box", E6_BOXES)
def test_e6_indices_beyond_2048(calc, sycl_warmup, box, variant, report):
    """Spec E6 asks for a clear refusal of max(|h|,|k|,|l|) > 2048 when the
    11-bit split phase is used. GPU-MIX splits coordinates at 20 bits with
    uint32 products, exact mod 2^20 for any index, so indices
    up to 12500 must simply be right. Tyrosine in a 5000 A cell; the indices
    come in a box, see test_e6_index_range_too_large_is_refused."""
    mol = structures.extend_adps(structures.tyrosine(), models.SEED)
    model = Model.of("tyr-5000A", structures.in_big_cell(mol, E6_CELL[0]), "xray")
    rng = np.random.default_rng(models.SEED)
    hkl = np.stack([rng.integers(lo, hi + 1, 8000) for lo, hi in E6_BOXES[box]], -1)
    g = np.array(model.xrs().unit_cell().reciprocal_metrical_matrix())
    dss = structures.d_star_sq(g, hkl)
    hkl = np.unique(hkl[dss <= 0.4**-2], axis=0)[:5000].astype(np.int32)
    r = gpu_vs_cpu(calc, model, hkl, test=variant)["report"]
    r["max_index"] = int(np.abs(hkl).max())
    r["above_2048"] = int((np.abs(hkl).max(axis=1) > 2048).sum())
    # the FP64 floor of a phase 2 pi h.x (P2), twice, at these indices
    fp64_tol = max(PORT_TOL, 2 * 2 * np.pi * metrics.U_FP64 * float(np.abs(hkl).sum(axis=1).max()))
    r["fp64_tolerance"] = fp64_tol
    report(r)
    assert r["above_2048"] == len(hkl)
    if variant.precision == "double":
        assert_port_ok(r, fp64_tol)
    else:
        assert_ok(r, variant)


@BY_VARIANT
def test_e6_index_range_too_large_is_refused(calc, sycl_warmup, variant, report):
    """Engine4's host preprocessing (shared by every variant) bins the
    bounding box of the index set densely in 8x8x8 blocks (index step = gcd
    of the indices per axis), with an int bin count: a set with every index
    step 1 reaching 12500 on every axis must be refused with a message that
    names the problem, not fail inside std::vector (or, for ranges whose bin
    count wraps to a positive int, write out of bounds)."""
    model = Model.of("C-5000A", structures.single_atom(E6_CELL, "C"), bank="empty")
    r_ = np.arange(-1, 2)
    core = np.stack(np.meshgrid(r_, r_, r_, indexing="ij"), -1).reshape(-1, 3)
    far = [[12500, 0, 0], [0, 12500, 0], [0, 0, 12500]]
    hkl = np.concatenate([core[np.abs(core).sum(axis=1) > 0], far]).astype(np.int32)
    ref = calc.run(CPU_FP64, model, hkl, [{"op": "f_calc", "name": "f"}])
    run = calc.run(variant, model, hkl, [{"op": "f_calc", "name": "f"}], cache=False, check=False)
    if run.arrays:
        r = {"outcome": "finished", "max_abs_diff": float(np.abs(run["f.f"] - ref["f.f"]).max())}
    else:
        stderr = run.info["stderr"].strip()
        r = {"outcome": "error", "returncode": run.info["returncode"],
             "message": stderr.splitlines()[-1] if stderr else ""}
    report(r)
    if r["outcome"] == "finished":
        assert r["max_abs_diff"] <= 1e-6, "finished with wrong numbers"
    else:
        assert r["returncode"] > 0, "crashed"
        assert E6_REFUSAL.search(r["message"]), f"refused, but the message does not say why: {r['message']}"


HOG = r"""
import ctypes, sys
cuda = ctypes.CDLL("libcuda.so.1")
def ok(rc, what):
    if rc:
        raise SystemExit(f"{what} failed with CUDA error {rc}")
ok(cuda.cuInit(0), "cuInit")
dev = ctypes.c_int()
ok(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
ctx = ctypes.c_void_p()
ok(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
free, total = ctypes.c_size_t(), ctypes.c_size_t()
ok(cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)), "cuMemGetInfo")
# free memory is not allocatable in one block: take it in chunks, halving
# the chunk on failure, until only argv[1] MiB is left
left = int(float(sys.argv[1]) * 2**20)
chunk, held, ptrs = 1 << 30, 0, []
while chunk >= 2 << 20:
    ok(cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)), "cuMemGetInfo")
    if free.value - left < chunk:
        chunk >>= 1
        continue
    ptr = ctypes.c_uint64()
    if cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(chunk)):
        chunk >>= 1
        continue
    ptrs.append(ptr)
    held += chunk
ok(cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)), "cuMemGetInfo")
print("HOLDING", held >> 20, "LEFT", free.value >> 20, flush=True)
sys.stdin.read()
"""
E7_LEFT_MIB = (2048, 512, 256, 128, 64, 0)


@BY_VARIANT
def test_e7_job_larger_than_free_device_memory(calc, sycl_warmup, source_dir, backend, variant, report):
    """Another process takes all device memory but E7_LEFT_MIB, then M1 with
    gradients runs. Each run must either finish with the same F as without
    the squeeze, or stop with a Python exception: never a crash (signal,
    std::terminate) and never wrong numbers. The smallest margins must fail."""
    import os

    if backend != "cuda":
        pytest.skip("the memory hog (HOG) allocates through libcuda: CUDA backend only")

    model = models.m1(source_dir, "xray")
    hkl = structures.miller_indices(model.xrs(), models.M1_D_MIN, anomalous_flag=True)
    dt = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    free_run = calc.run(variant, model, hkl, ops, {"dt": dt}, cache=False)
    outcomes = {}
    env_exec = os.environ["DISCAMB_TEST_ENV_EXEC"]
    for left in E7_LEFT_MIB:
        hog = subprocess.Popen([env_exec, "python", "-c", HOG, str(left)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            line = hog.stdout.readline()
            assert line.startswith("HOLDING"), f"memory hog failed: {line}{hog.stderr.read()}"
            run = calc.run(variant, model, hkl, ops, {"dt": dt}, cache=False, check=False)
        finally:
            hog.stdin.close()
            hog.wait(timeout=60)
        if run.arrays:
            outcomes[left] = {"outcome": "finished", "hog": line.strip(),
                              "f_identical": bool(np.array_equal(run["g.f"], free_run["g.f"])),
                              "r_g_vs_unsqueezed": metrics.gradient_report(run.gradient("g"), free_run.gradient("g"))["all"]["r_g"]}
        else:
            stderr = run.info["stderr"]
            outcomes[left] = {"outcome": "error", "hog": line.strip(), "returncode": run.info["returncode"],
                              "python_exception": "Traceback" in stderr,
                              "message": stderr.strip().splitlines()[-1] if stderr.strip() else ""}
    report({"left_mib": outcomes})
    for left, o in outcomes.items():
        if o["outcome"] == "finished":
            assert o["f_identical"] and o["r_g_vs_unsqueezed"] <= 1e-9, (left, o)
        else:
            assert o["returncode"] > 0 and o["python_exception"], (left, o)
    assert outcomes[0]["outcome"] == "error", "the run finished without device memory: the squeeze did not work"


def _structure_case(name, source_dir):
    if name == "T1":
        xrs = structures.t1_iron_and_tyrosines(models.SEED + 40)
        return Model.of("T1", xrs), structures.miller_indices(xrs, 0.5, anomalous_flag=True)
    if name == "T4":
        xrs = structures.t4_with_metals(structures.from_pdb(Path(source_dir) / "scripts/examples/6IPU/6IPU.pdb"),
                                        models.SEED + 50)
        return Model.of("T4", xrs), structures.block_sample(xrs.unit_cell(), 1.2, 48, models.SEED)
    xrs = structures.t7_long_cell(seed=models.SEED + 70)
    return Model.of("T7", xrs), structures.block_sample(xrs.unit_cell(), 1.0, 24, models.SEED)


def _bijvoet(hkl, f_ref, f_test, denom):
    """Bijvoet differences |F(h)| - |F(-h)| of GPU vs CPU-FP64, as e(h)."""
    index = {tuple(h): i for i, h in enumerate(hkl)}
    pairs = np.array([(i, index[tuple(-h)]) for i, h in enumerate(hkl)
                      if tuple(-h) in index and i < index[tuple(-h)]])
    a, b = pairs.T
    d_ref = np.abs(f_ref[a]) - np.abs(f_ref[b])
    d_test = np.abs(f_test[a]) - np.abs(f_test[b])
    return np.abs(d_test - d_ref) / np.sqrt(denom[a]), np.abs(d_ref) / np.sqrt(denom[a])


STRUCTURES = [pytest.param("T1", id="T1"), pytest.param("T4", id="T4", marks=pytest.mark.veryslow),
              pytest.param("T7", id="T7", marks=pytest.mark.veryslow)]


@BY_VARIANT
@pytest.mark.parametrize("name", STRUCTURES)
def test_structures_t1_t4_t7(calc, source_dir, sycl_warmup, name, variant, report):
    """T1: Fe + 8 tyrosines, 0.5 A, f' and f'' on Fe, Friedel mates (Bijvoet
    differences checked); T4: 6IPU with SeMet and Zn, a 1.2 A block sample;
    T7: tyrosines in a 50 x 50 x 300 A, beta = 110 deg cell, a 1.0 A block
    sample reaching l = 295."""
    model, hkl = _structure_case(name, source_dir)
    c = gpu_vs_cpu(calc, model, hkl, test=variant)
    r = c["report"]
    r["atoms"] = len(model.base["scatterers"])
    r["types"] = sorted(set(c["ref"].info["types"]))
    r["max_index"] = [int(x) for x in np.abs(hkl).max(axis=0)]
    if name == "T1":
        e_b, size = _bijvoet(hkl, c["ref"]["g.f"], c["test"]["g.f"], c["denom"])
        r["bijvoet"] = {"pairs": int(e_b.size), "e": metrics.summary(e_b), "relative_size": metrics.summary(size)}
    report(r)
    assert_ok(r, variant)
    if name == "T1":
        assert r["bijvoet"]["e"]["max"] <= (1e-11 if variant.precision == "double" else MIX_E_TOL["max"])
