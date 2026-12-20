"""Set 2 = step 2 of the test plan: the current GPU-FP64 port (G1-G6).

G1  GPU-FP64 vs CPU-FP64, F and gradients, full set and subsets, M1, M3-M5;
    F and all gradients on T5 (6IPU, P2_1 2_1 2_1, 2 A)
G2  repeated calls give the same result
G3  derivatives that were not requested are zero
G4  dT/dF_calc convention: matches CPU-FP64, not the conjugated input
G5  ADP derivatives match CPU-FP64, isotropic and anisotropic
G6  two GPU-FP64 runs agree
All gradients use the far-from-minimum state (random dT/dF_calc, spec 5.3).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import metrics
import models
import structures
from models import build_case
from sf import CPU_FP64, GPU_FP64, Model, random_dtarget

pytestmark = pytest.mark.sycl

PORT_TOL = 1e-11  # max e(h) and r_g, spec step 2
REPRO_TOL = 1e-13  # spec 4.1: two GPU-FP64 runs ~1e-13
SUMSQ_K = 20
# beyond the practical experimental limit e(h) is reported, not asserted (as in set 4)
D_INFORMATIONAL = 50.0

SELECTIONS = ((True, True, True), (True, False, False), (False, True, False), (False, False, True))
SELECTION_NAMES = ("all", "site", "adp", "occ")

PDB_CASES = [(kind, bank, table) for kind in ("M1", "M4", "M5") for bank in ("matts", "empty")
             for table in ("xray", "electron")]
M3_CASES = [("M3-tyr", sg, table) for sg in models.M3_TYROSINE_GROUPS for table in ("xray", "electron")] + [
    ("M3-rnd", sg, table) for sg in models.M3_RANDOM_GROUPS for table in ("xray", "electron")
]
CASES = PDB_CASES + M3_CASES


def case_id(case) -> str:
    return "-".join(part.replace(" ", "").replace(":", "") for part in case)


def _ops():
    ops = []
    for sel, name in zip(SELECTIONS, SELECTION_NAMES):
        ops.append({"op": "gradients", "name": name, "dtarget": "dt", "select": list(sel)})
    return ops


_comparisons: dict = {}


def compare(calc, source_dir, case) -> dict:
    """CPU-FP64 and GPU-FP64 runs of one case, with metrics; cached per session."""
    if case in _comparisons:
        return _comparisons[case]
    model, hkl = build_case(case, source_dir)
    dtarget = random_dtarget(len(hkl), models.SEED)
    ref = calc.run(CPU_FP64, model, hkl, _ops(), {"dt": dtarget})
    gpu = calc.run(GPU_FP64, model, hkl, _ops(), {"dt": dtarget})
    sumsq = calc.run(
        GPU_FP64,
        model,
        hkl,
        [{"op": "sumsq", "name": "s", "dtarget": "dt", "k": SUMSQ_K, "seed": models.SEED}],
        {"dt": dtarget},
        cache=True,
    )
    xrs = model.xrs()
    denom = metrics.sum_f_squared(xrs, hkl, model.table)
    e = metrics.e_h(gpu["all.f"], ref["all.f"], denom)
    e_report, d = _e_h_report(xrs, hkl, e)
    sumsq_g = {k: sumsq[f"s.{k}"] for k in ("site", "adp", "occ")}
    sumsq_g["adp_sizes"] = ref["all.adp_sizes"]
    out = {
        "model": model,
        "hkl": hkl,
        "ref": ref,
        "gpu": gpu,
        "report": {
            "model": model.name,
            "reflections": int(len(hkl)),
            "atoms": int(xrs.scatterers().size()),
            "types": sorted(set(ref.info["types"])),
            "finite": metrics.all_finite(*gpu.arrays.values()),
            **e_report,
            "rel_l2": metrics.rel_l2(gpu["all.f"], ref["all.f"]),
            "worst": metrics.worst(hkl, e, d=d),
            "gradients": {
                name: metrics.gradient_report(
                    gpu.gradient(name),
                    ref.gradient(name),
                    sumsq_g if name == "all" else None,
                    special=xrs.special_position_indices(),
                )
                for name in SELECTION_NAMES
            },
            "times_s": {"cpu": ref.wall_s, "gpu": gpu.wall_s},
        },
    }
    _comparisons[case] = out
    return out


def _mi(hkl):
    from cctbx.array_family import flex

    return flex.miller_index([tuple(map(int, h)) for h in hkl])


def _e_h_report(xrs, hkl, e) -> tuple:
    """e(h) of the reflections with d <= D_INFORMATIONAL ("e_h", asserted) and,
    when there are any, of the rest (informational); and d of every reflection."""
    d = 1 / np.sqrt(np.array(xrs.unit_cell().d_star_sq(_mi(hkl))))
    beyond = d > D_INFORMATIONAL
    out = {"e_h": metrics.summary(e[~beyond])}
    if beyond.any():
        out[f"e_h d>{D_INFORMATIONAL:g}A (informational)"] = metrics.summary(e[beyond])
    return out, d


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_g1_gpu_matches_cpu(calc, source_dir, sycl_warmup, case, report):
    c = compare(calc, source_dir, case)
    r = c["report"]
    report(r)
    assert r["finite"], "NaN or Inf in GPU-FP64 results"
    if case[0] == "M3-rnd":
        assert all(t.endswith("000") for t in r["types"]), r["types"]
    assert r["e_h"]["max"] <= PORT_TOL
    for name in SELECTION_NAMES:
        for group, entry in r["gradients"][name].items():
            assert entry["r_g"] <= PORT_TOL, (name, group, entry)


@pytest.mark.veryslow
def test_g1_m2_gpu_matches_cpu(calc, source_dir, sycl_warmup, report):
    model = models.m2(source_dir)
    xrs = model.xrs()
    sample = models.m2_sample_hkl(model)
    hkl = np.concatenate([structures.miller_indices(xrs, models.M2_D_MIN), sample])
    dtarget = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "gradients", "name": "all", "dtarget": "dt"}]
    ref = calc.run(CPU_FP64, model, hkl, ops, {"dt": dtarget})
    gpu = calc.run(GPU_FP64, model, hkl, ops, {"dt": dtarget})
    sumsq = calc.run(
        GPU_FP64, model, hkl,
        [{"op": "sumsq", "name": "s", "dtarget": "dt", "k": SUMSQ_K, "seed": models.SEED}],
        {"dt": dtarget}, cache=True,
    )
    sumsq_g = {k: sumsq[f"s.{k}"] for k in ("site", "adp", "occ")}
    sumsq_g["adp_sizes"] = ref["all.adp_sizes"]
    denom = metrics.sum_f_squared(xrs, hkl, model.table)
    e = metrics.e_h(gpu["all.f"], ref["all.f"], denom)
    e_report, d = _e_h_report(xrs, hkl, e)
    n2 = len(hkl) - len(sample)
    r = {
        "reflections": {"d_min_2": n2, "sample_0.4": len(sample)},
        "max_index": int(np.abs(hkl).max()),
        **e_report,
        "e_h_2A": metrics.summary(e[:n2]),
        "e_h_sample": metrics.summary(e[n2:]),
        "rel_l2": metrics.rel_l2(gpu["all.f"], ref["all.f"]),
        "worst": metrics.worst(hkl, e, d=d),
        "gradients": metrics.gradient_report(gpu.gradient("all"), ref.gradient("all"), sumsq_g),
        "times_s": {"cpu": ref.wall_s, "gpu": gpu.wall_s, "sumsq_k20": sumsq.wall_s},
    }
    report(r)
    assert metrics.all_finite(*gpu.arrays.values())
    assert r["e_h"]["max"] <= PORT_TOL
    for group, entry in r["gradients"].items():
        assert entry["r_g"] <= PORT_TOL, (group, entry)


def test_g1_t5_gpu_matches_cpu(calc, source_dir, sycl_warmup, report):
    """G1 on T5 (6IPU in P2_1 2_1 2_1, 2 A), F and all gradients: the 6IPU
    CPU vs GPU check test_6ipu_sycl_matches_cpu made before set 6 replaced it."""
    xrs = structures.from_pdb(Path(source_dir) / "scripts/examples/6IPU/6IPU.pdb")
    model = Model.of("T5", xrs)
    hkl = structures.miller_indices(xrs, models.M2_D_MIN)
    dtarget = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "gradients", "name": "all", "dtarget": "dt"}]
    ref = calc.run(CPU_FP64, model, hkl, ops, {"dt": dtarget})
    gpu = calc.run(GPU_FP64, model, hkl, ops, {"dt": dtarget})
    sumsq = calc.run(
        GPU_FP64, model, hkl,
        [{"op": "sumsq", "name": "s", "dtarget": "dt", "k": SUMSQ_K, "seed": models.SEED}],
        {"dt": dtarget}, cache=True,
    )
    sumsq_g = {k: sumsq[f"s.{k}"] for k in ("site", "adp", "occ")}
    sumsq_g["adp_sizes"] = ref["all.adp_sizes"]
    e = metrics.e_h(gpu["all.f"], ref["all.f"], metrics.sum_f_squared(xrs, hkl, model.table))
    e_report, d = _e_h_report(xrs, hkl, e)
    r = {
        "reflections": int(len(hkl)),
        "atoms": int(xrs.scatterers().size()),
        **e_report,
        "rel_l2": metrics.rel_l2(gpu["all.f"], ref["all.f"]),
        "worst": metrics.worst(hkl, e, d=d),
        "gradients": metrics.gradient_report(gpu.gradient("all"), ref.gradient("all"), sumsq_g),
        "times_s": {"cpu": ref.wall_s, "gpu": gpu.wall_s, "sumsq_k20": sumsq.wall_s},
    }
    report(r)
    assert metrics.all_finite(*gpu.arrays.values())
    assert r["e_h"]["max"] <= PORT_TOL
    for group, entry in r["gradients"].items():
        assert entry["r_g"] <= PORT_TOL, (group, entry)


REGRESSION_CASES = [("M1", "matts", "xray"), ("M4", "matts", "xray"), ("M5", "matts", "xray"),
                    ("M3-tyr", "F 2 3", "xray"), ("M3-rnd", "R 3 :H", "electron")]


@pytest.mark.parametrize("case", REGRESSION_CASES, ids=case_id)
def test_g2_repeated_calls_give_the_same_result(calc, source_dir, sycl_warmup, case, report):
    model, hkl = build_case(case, source_dir)
    dtarget = random_dtarget(len(hkl), models.SEED)
    ops = [
        {"op": "f_calc", "name": "f1"},
        {"op": "gradients", "name": "g1", "dtarget": "dt"},
        {"op": "gradients", "name": "g2", "dtarget": "dt"},
        {"op": "f_calc", "name": "f2"},
    ]
    gpu = calc.run(GPU_FP64, model, hkl, ops, {"dt": dtarget})
    grads = metrics.gradient_report(gpu.gradient("g2"), gpu.gradient("g1"))
    r = {
        "f_calc_identical": bool(np.array_equal(gpu["f1.f"], gpu["f2.f"])),
        "gradient_path_f_identical": bool(np.array_equal(gpu["g1.f"], gpu["g2.f"])),
        "f_calc_equals_gradient_path_f": bool(np.array_equal(gpu["f1.f"], gpu["g1.f"])),
        "gradients": grads,
    }
    report(r)
    assert r["f_calc_identical"] and r["gradient_path_f_identical"] and r["f_calc_equals_gradient_path_f"]
    for group, entry in grads.items():
        assert entry["r_g"] <= REPRO_TOL, (group, entry)


@pytest.mark.parametrize("case", REGRESSION_CASES, ids=case_id)
def test_g3_unrequested_derivatives_are_zero(calc, source_dir, sycl_warmup, case, report):
    c = compare(calc, source_dir, case)
    gpu, ref = c["gpu"], c["ref"]
    out = {}
    for sel, name in zip(SELECTIONS[1:], SELECTION_NAMES[1:]):
        g = {"site": gpu[f"{name}.site"], "adp": gpu[f"{name}.adp"], "occ": gpu[f"{name}.occ"]}
        c_ref = {"site": ref[f"{name}.site"], "adp": ref[f"{name}.adp"], "occ": ref[f"{name}.occ"]}
        requested = dict(zip(("site", "adp", "occ"), sel))
        out[name] = {
            "gpu_max_abs_unrequested": {k: float(np.abs(v).max()) for k, v in g.items() if not requested[k]},
            "cpu_max_abs_unrequested": {k: float(np.abs(v).max()) for k, v in c_ref.items() if not requested[k]},
            "gpu_requested_vs_full_r_g": {
                k: metrics.r_g(v, gpu[f"all.{k}"]) for k, v in g.items() if requested[k]
            },
        }
    report(out)
    for name, entry in out.items():
        for k, v in entry["gpu_max_abs_unrequested"].items():
            assert v == 0.0, (name, k)
        for k, v in entry["gpu_requested_vs_full_r_g"].items():
            assert v <= REPRO_TOL, (name, k)


@pytest.mark.parametrize("case", [("T0", "", "xray"), ("M3-tyr", "P 61", "xray")], ids=case_id)
def test_g4_dtarget_convention(calc, source_dir, sycl_warmup, case, report):
    if case[0] == "T0":
        model = models.t0("xray")
        hkl = structures.miller_indices(model.xrs(), 1.0)
    else:
        model, hkl = build_case(case, source_dir)
    dtarget = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    conj_ops = [{"op": "gradients", "name": "g", "dtarget": "dt", "conj": True}]
    gpu = calc.run(GPU_FP64, model, hkl, ops, {"dt": dtarget})
    ref = calc.run(CPU_FP64, model, hkl, ops, {"dt": dtarget})
    ref_conj = calc.run(CPU_FP64, model, hkl, conj_ops, {"dt": dtarget})
    same = metrics.gradient_report(gpu.gradient("g"), ref.gradient("g"))["all"]["r_g"]
    conj = metrics.gradient_report(gpu.gradient("g"), ref_conj.gradient("g"))["all"]["r_g"]
    report({"r_g_vs_cpu": same, "r_g_vs_cpu_with_conjugated_dtarget": conj})
    assert same <= PORT_TOL
    assert conj > 1e-3, "conjugated dT/dF gives the same gradient: test is not discriminating"


# M4 (6G1T as deposited) has no anisotropic atoms
ADP_CASES = [(kind, bank, "xray") for kind in ("M1", "M5") for bank in ("matts", "empty")] + [
    ("M3-tyr", sg, "xray") for sg in models.M3_TYROSINE_GROUPS
]


@pytest.mark.parametrize("case", ADP_CASES, ids=case_id)
def test_g5_adp_derivatives_match_cpu(calc, source_dir, sycl_warmup, case, report):
    c = compare(calc, source_dir, case)
    grads = c["report"]["gradients"]
    adp = {name: {g: grads[name][g] for g in ("u_iso", "u_aniso") if g in grads[name]} for name in ("all", "adp")}
    report(adp)
    assert "u_aniso" in adp["all"] and "u_iso" in adp["all"]
    for name, groups in adp.items():
        for group, entry in groups.items():
            assert entry["r_g"] <= PORT_TOL, (name, group, entry)


@pytest.mark.parametrize("case", [("M1", "matts", "xray"), ("M4", "matts", "xray"), ("M5", "matts", "xray"),
                                  ("M3-tyr", "F 2 3", "electron")], ids=case_id)
def test_g6_two_gpu_runs_agree(calc, source_dir, sycl_warmup, case, report):
    model, hkl = build_case(case, source_dir)
    dtarget = random_dtarget(len(hkl), models.SEED)
    ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    first = calc.run(GPU_FP64, model, hkl, ops, {"dt": dtarget})
    second = calc.run(GPU_FP64, model, hkl, ops, {"dt": dtarget})
    denom = metrics.sum_f_squared(model.xrs(), hkl, model.table)
    e = metrics.e_h(second["g.f"], first["g.f"], denom)
    grads = metrics.gradient_report(second.gradient("g"), first.gradient("g"))
    report({"e_h": metrics.summary(e), "f_identical": bool(np.array_equal(first["g.f"], second["g.f"])), "gradients": grads})
    assert e.max() <= REPRO_TOL
    for group, entry in grads.items():
        assert entry["r_g"] <= REPRO_TOL, (group, entry)
