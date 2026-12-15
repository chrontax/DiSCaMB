"""A GPU variant against CPU-FP64 for one model and index set (F and gradients)."""

from __future__ import annotations

import numpy as np

import metrics
import models
from sf import CPU_FP64, GPU_FP64, Variant, random_dtarget

PORT_TOL = 1e-11  # spec step 2: max e(h) and r_g of GPU-FP64 against CPU-FP64
# spec 9, the (M) bounds of GPU-MIX: e(h) (M-e), relative L2 (M-l), r_g and
# max|dg|/max|g| far from the minimum (M-n, O3)
MIX_E_TOL = {"median": 5e-7, "p99": 2e-6, "max": 1e-5}
MIX_REL_L2_TOL = 1e-6
MIX_R_G_TOL = 1e-5


def gpu_vs_cpu(calc, model, hkl, test: Variant = GPU_FP64, seed: int = models.SEED) -> dict:
    hkl = np.asarray(hkl, dtype=np.int32).reshape(-1, 3)
    dtarget = random_dtarget(len(hkl), seed)
    ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    ref = calc.run(CPU_FP64, model, hkl, ops, {"dt": dtarget})
    out = calc.run(test, model, hkl, ops, {"dt": dtarget})
    denom = metrics.sum_f_squared(model.xrs(), hkl, model.table)
    e = metrics.e_h(out["g.f"], ref["g.f"], denom)
    return {
        "ref": ref,
        "test": out,
        "denom": denom,
        "report": {
            "model": model.name,
            "reflections": int(len(hkl)),
            "finite": metrics.all_finite(*out.arrays.values()),
            "e_h": metrics.summary(e),
            "rel_l2": metrics.rel_l2(out["g.f"], ref["g.f"]),
            "worst": metrics.worst(hkl, e, n=5),
            "gradients": metrics.gradient_report(out.gradient("g"), ref.gradient("g")),
        },
    }


def assert_port_ok(report: dict, tol: float = PORT_TOL) -> None:
    assert report["finite"], "NaN or Inf in the results"
    assert report["e_h"]["max"] <= tol, report["e_h"]
    for group, entry in report["gradients"].items():
        assert entry["r_g"] <= tol, (group, entry)


def assert_mix_ok(report: dict) -> None:
    assert report["finite"], "NaN or Inf in the results"
    for stat, tol in MIX_E_TOL.items():
        assert report["e_h"][stat] <= tol, (stat, report["e_h"])
    assert report["rel_l2"] <= MIX_REL_L2_TOL, report["rel_l2"]
    for group, entry in report["gradients"].items():
        assert entry["r_g"] <= MIX_R_G_TOL, (group, entry)
        assert entry["max_dg_over_max_g"] <= MIX_R_G_TOL, (group, entry)


def assert_ok(report: dict, variant: Variant) -> None:
    """The step 2 bound for FP64 variants, the (M) bounds for the mixed ones."""
    if variant.precision == "double":
        assert_port_ok(report)
    else:
        assert_mix_ok(report)
