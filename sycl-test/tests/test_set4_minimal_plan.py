"""Set 4 = step 4 of the test plan: the minimal plan, tests marked (M) in
spec section 9 (M-a to M-o).

They are the acceptance criteria of GPU-MIX, applied to every variant in
CANDIDATES against CPU-FP64: GPU-MIX, and GPU-FP64, which runs the same
pipeline (synthetic data, both model states, the Hessian estimate, binning,
LL) and must pass with a wide margin. delta' uses u of FP32 for both because
the criteria are defined for the mixed variant.

M-a, M-b and M-c (the GPU-FP64 port, regression and convention tests) are
sets 1 and 2; NaN/Inf is also checked here. Thresholds are the estimates of
section 9; step 4 calibrates them on M1.
"""

from __future__ import annotations

import numpy as np
import pytest

import metrics
import models
import structures
from sf import CPU_FP64, GPU_FP64, GPU_MIX, Model, random_dtarget

pytestmark = pytest.mark.sycl

CANDIDATES = (GPU_FP64, GPU_MIX)
U_CRITERIA = metrics.U_FP32

E_TOL = {"median": 5e-7, "p99": 2e-6, "max": 1e-5}
ABSENCE_TOL = 1e-6
DELTA_TOL = {"median": 3.0, "p99": 10.0, "max": 30.0}
SHIFT_TOL = {"site": 1e-5, "u_iso": 1.3e-7, "u_aniso": 1.3e-7, "occ": 1e-5}
ATOM_SHIFT_TOL = 1e-5
ADP_SHIFT_TOL = 1.3e-7
E_SIGMA_TOL = {"rms": 1e-3, "max": 1e-2}
REL_L2_TOL = 1e-6
IAM_RATIO_MIN = 1e3
R_G_FAR_TOL = 1e-5
LL_STEP_FRACTION = 0.01
LL_REL_TOL = 1e-5
WORST_SHARE_MIN = 0.75
POPULATION_SHARE_MAX = 0.25

SUMSQ_K = 20
HESSIAN_K = 20
TAU_RMS = 0.001

CASES = [
    ("M1", "matts", "xray"),
    ("M1", "matts", "electron"),
    ("M1", "empty", "xray"),
    ("M3-tyr", "P 61", "xray"),
    ("M3-tyr", "P 31", "xray"),
    ("M3-tyr", "F 2 3", "xray"),
    ("M3-tyr", "F 2 3", "electron"),
    ("M3-rnd", "F 2 3", "xray"),
]


def case_id(case) -> str:
    return "-".join(p.replace(" ", "").replace(":", "") for p in case)


# M2 (6IPU in P1, the 2 A set plus a 0.4 A block sample): hours of CPU-FP64
# reference and 60 GPU-FP64 calls for the sum t^2 and Hessian estimates
SLOW_CASES = [("M2", "P1", "xray")]

PARAMS = [
    pytest.param(case, cand, id=f"{case_id(case)}-{cand.name}") for case in CASES for cand in CANDIDATES
] + [
    pytest.param(case, cand, id=f"{case_id(case)}-{cand.name}", marks=pytest.mark.veryslow)
    for case in SLOW_CASES for cand in CANDIDATES
]


def _start(case, source_dir):
    kind, a, table = case
    if kind == "M2":
        model = models.m2(source_dir, table)
        hkl = np.concatenate([structures.miller_indices(model.xrs(), models.M2_D_MIN), models.m2_sample_hkl(model)])
        return model, hkl.astype(np.int32)
    if kind == "M1":
        model = models.m1(source_dir, table, bank=a)
        xrs = model.xrs()
        anomalous = any(sc.fdp for sc in xrs.scatterers())
        return model, structures.miller_indices(xrs, models.M1_D_MIN, anomalous_flag=anomalous)
    model = models.m3_tyrosine(a, table) if kind == "M3-tyr" else models.m3_random(a, table)
    return model, structures.miller_indices(model.xrs(), models.M3_D_MIN)


def _axial_absences(xrs, d_min):
    from cctbx import miller

    hmax = xrs.unit_cell().max_miller_indices(d_min)
    hkl = []
    for axis in range(3):
        for n in range(1, hmax[axis] + 1):
            h = [0, 0, 0]
            h[axis] = n
            hkl.append(tuple(h))
    for n in range(1, min(hmax) + 1):
        hkl.append((n, n, n))
    hkl = np.array(hkl, dtype=np.int32)
    refl = metrics.Reflections(xrs, hkl)
    keep = refl.absent & (refl.d >= d_min)
    return hkl[keep]


_pipelines: dict = {}


def pipeline(calc, source_dir, case, candidate) -> dict:
    """Everything the (M) tests need for one case and candidate; cached."""
    key = (case, candidate.name)
    if key in _pipelines:
        return _pipelines[key]
    model, hkl = _start(case, source_dir)
    xrs = model.xrs()
    refl = metrics.Reflections(xrs, hkl)
    dt_far = random_dtarget(len(hkl), models.SEED)
    start_ops = [{"op": "gradients", "name": "far", "dtarget": "dt"}]
    ref0 = calc.run(CPU_FP64, model, hkl, start_ops, {"dt": dt_far})
    cand0 = calc.run(candidate, model, hkl, start_ops, {"dt": dt_far})
    data = metrics.synthetic_data(ref0["far.f"], refl, models.SEED + 100)

    near_xrs = structures.near_minimum(xrs, models.SEED + 200)
    near = model.with_update(model.name + "-near", near_xrs, frozen_lcs=True)
    f_near = calc.run(CPU_FP64, near, hkl, [{"op": "f_calc", "name": "f"}])["f.f"]
    dt_near = metrics.ls_dtarget(f_near, data["fobs"], data["weights"])
    near_ops = [{"op": "gradients", "name": "near", "dtarget": "dt"}]
    ref1 = calc.run(CPU_FP64, near, hkl, near_ops, {"dt": dt_near})
    cand1 = calc.run(candidate, near, hkl, near_ops, {"dt": dt_near})

    def sumsq(m, dt):
        r = calc.run(
            GPU_FP64, m, hkl,
            [{"op": "sumsq", "name": "s", "dtarget": "dt", "k": SUMSQ_K, "seed": models.SEED}],
            {"dt": dt}, cache=True,
        )
        return {"site": r["s.site"], "adp": r["s.adp"], "occ": r["s.occ"], "adp_sizes": ref0["far.adp_sizes"]}

    amp = np.abs(f_near)
    gauss_newton = np.sqrt(2 * data["weights"]) * np.divide(f_near, amp, out=np.zeros_like(f_near), where=amp > 0)
    hess = calc.run(
        GPU_FP64, near, hkl,
        [{"op": "sumsq", "name": "h", "dtarget": "gn", "k": HESSIAN_K, "seed": models.SEED + 1, "blocks": True}],
        {"gn": gauss_newton}, cache=True,
    )

    absences = _axial_absences(xrs, models.M1_D_MIN if case[0] == "M1" else models.M3_D_MIN)
    absent = None
    if len(absences):
        absent = {
            "hkl": absences,
            "ref": calc.run(CPU_FP64, model, absences, [{"op": "f_calc", "name": "f"}])["f.f"],
            "cand": calc.run(candidate, model, absences, [{"op": "f_calc", "name": "f"}])["f.f"],
            "denom": metrics.sum_f_squared(xrs, absences, model.table),
        }

    out = {
        "model": model,
        "near": near,
        "xrs": xrs,
        "near_xrs": near_xrs,
        "hkl": hkl,
        "refl": refl,
        "data": data,
        "denom": metrics.sum_f_squared(xrs, hkl, model.table),
        "ref0": ref0,
        "cand0": cand0,
        "ref1": ref1,
        "cand1": cand1,
        "f_near": f_near,
        "sumsq_far": sumsq(model, dt_far),
        "sumsq_near": sumsq(near, dt_near),
        "hessian": hess,
        "absent": absent,
    }
    _pipelines[key] = out
    return out


def _bins(p) -> dict:
    refl = p["refl"]
    groups = {f"res{b:02d}": refl.resolution_bin == b for b in range(refl.n_bins)}
    groups.update({k: v for k, v in refl.special_bins().items() if v.any()})
    groups["centric"] = refl.centric
    groups["acentric"] = ~refl.centric
    return groups


def _e_check(e, groups) -> dict:
    out = {"all": metrics.summary(e)}
    for name, sel in groups.items():
        if sel.any():
            out[name] = metrics.summary(e[sel])
    return out


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mc_no_nan_or_inf(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    arrays = list(p["cand0"].arrays.values()) + list(p["cand1"].arrays.values())
    finite = metrics.all_finite(*arrays)
    report({"finite": finite})
    assert finite


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_md_delta_prime(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    out = {}
    for state, ref, cand, s in (
        ("far", p["ref0"].gradient("far"), p["cand0"].gradient("far"), p["sumsq_far"]),
        ("near", p["ref1"].gradient("near"), p["cand1"].gradient("near"), p["sumsq_near"]),
    ):
        rep = metrics.gradient_report(cand, ref, s, u=U_CRITERIA, special=p["xrs"].special_position_indices())
        out[state] = {g: v["delta_prime"] for g, v in rep.items() if g != "all"}
    report({"u": U_CRITERIA, "tolerance": DELTA_TOL, "delta_prime": out})
    for state, groups in out.items():
        for group, stats in groups.items():
            for stat, tol in DELTA_TOL.items():
                assert stats[stat] <= tol, (state, group, stat, stats)


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_me_e_h_in_bins(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    e = metrics.e_h(p["cand0"]["far.f"], p["ref0"]["far.f"], p["denom"])
    groups = _bins(p)
    stats = _e_check(e, {k: v for k, v in groups.items() if k != "d>50A"})
    if "d>50A" in groups:
        stats["d>50A (informational)"] = metrics.summary(e[groups["d>50A"]])
    report({"tolerance": E_TOL, "e_h": stats})
    for name, s in stats.items():
        if "informational" in name:
            continue
        for stat, tol in E_TOL.items():
            assert s[stat] <= tol, (name, stat, s)


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mf_worst_reflections_not_in_one_class(calc, source_dir, sycl_warmup, case, candidate, report):
    """The 20 largest e(h) must not concentrate in a reflection class (spec 8):
    a class holding >= 75% of them while < 25% of all reflections fails."""
    p = pipeline(calc, source_dir, case, candidate)
    refl = p["refl"]
    f = p["ref0"]["far.f"]
    e = metrics.e_h(p["cand0"]["far.f"], f, p["denom"])
    worst = np.argsort(e)[::-1][:20]
    classes = {
        "centric": refl.centric,
        "acentric": ~refl.centric,
        "epsilon>1": refl.epsilon > 1,
        "epsilon=1": refl.epsilon == 1,
    }
    shares = {k: {"worst": float(v[worst].mean()), "all": float(v.mean())} for k, v in classes.items()}
    rows = metrics.worst(
        p["hkl"], e, d=refl.d, centric=refl.centric, epsilon=refl.epsilon, E=refl.normalized_e(f)
    )
    rms = float(np.sqrt(np.mean(e**2)))
    report({"shares": shares, "max_over_rms": float(e.max() / rms) if rms else None,
            "two_sqrt_ln_n": float(2 * np.sqrt(np.log(len(e)))), "worst": rows})
    for name, s in shares.items():
        assert not (s["worst"] >= WORST_SHARE_MIN and s["all"] < POPULATION_SHARE_MAX), (name, s)


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mg_systematic_absences(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    a = p["absent"]
    if a is None:
        pytest.skip("no systematic absences in this space group")
    e = np.abs(a["cand"]) / np.sqrt(a["denom"])
    report({"tolerance": ABSENCE_TOL, "absences": len(e), "max_e_h": float(e.max())})
    assert e.max() <= ABSENCE_TOL


def _block_inverse(block: np.ndarray) -> np.ndarray:
    # pseudo-inverse: directions fixed by site symmetry have zero curvature
    return np.linalg.pinv(0.5 * (block + block.T), rcond=metrics.CONSTRAINED, hermitian=True)


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mh_mi_mj_minimum_shift(calc, source_dir, sycl_warmup, case, candidate, report):
    """Spec 7.2: dx = H^-1 dg near the minimum. H is the Gauss-Newton Hessian
    of the LS target, 2 sum_h w (d|F|/dp)(d|F|/dp)^T, estimated as E[g g^T]
    over K gradients with dT/dF = +-sqrt(2w) F/|F| (random signs per
    reflection), the sum_k t_k^2 trick of spec 7.2 applied to blocks."""
    p = pipeline(calc, source_dir, case, candidate)
    h = p["hessian"]
    ref, cand = p["ref1"].gradient("near"), p["cand1"].gradient("near")
    sizes = ref["adp_sizes"]
    diag = {"site": h["h.site"], "adp": h["h.adp"], "occ": h["h.occ"], "adp_sizes": sizes}
    dg = {k: cand[k] - ref[k] for k in ("site", "adp", "occ")}
    dg["adp_sizes"] = sizes
    gd, gh = metrics.gradient_groups(dg), metrics.gradient_groups(diag)
    fixed = metrics.special_position_mask(sizes, p["xrs"].special_position_indices())
    shifts, constrained = {}, {}
    for group in metrics.GRADIENT_GROUPS:
        if gh[group].size == 0:
            continue
        free = metrics.free_components(gh[group], fixed[group])
        constrained[group] = int((~free).sum())
        shifts[group] = float(np.abs(gd[group][free] / gh[group][free]).max())

    site_dg = dg["site"].reshape(-1, 3)
    atom_shift = max(float(np.linalg.norm(_block_inverse(b) @ g)) for b, g in zip(h["h.site_blocks"], site_dg))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    aniso = [s for s, n in zip(starts, sizes) if n == 6]
    adp_shift = 0.0
    for b, s in zip(h["h.u_blocks"], aniso):
        du = _block_inverse(b) @ dg["adp"][s : s + 6]
        adp_shift = max(adp_shift, float(np.abs(du).max()))
    report({
        "tolerance": {"dx": SHIFT_TOL, "atom": ATOM_SHIFT_TOL, "adp": ADP_SHIFT_TOL},
        "max_dx": shifts,
        "constrained_skipped": constrained,
        "max_atom_shift_A": atom_shift,
        "max_adp_shift_A2": adp_shift if aniso else None,
    })
    for group, value in shifts.items():
        assert value <= SHIFT_TOL[group], (group, value)
    assert atom_shift <= ATOM_SHIFT_TOL
    assert adp_shift <= ADP_SHIFT_TOL


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mk_e_sigma(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    diff = np.abs(np.abs(p["cand0"]["far.f"]) - np.abs(p["ref0"]["far.f"]))
    e_sigma = diff / p["data"]["sigma_exp"]
    e_sigma_data = diff / p["data"]["sigma"]
    r = {
        "rms": float(np.sqrt(np.mean(e_sigma**2))),
        "max": float(e_sigma.max()),
        "synthetic_sigma (informational)": {"rms": float(np.sqrt(np.mean(e_sigma_data**2))),
                                            "max": float(e_sigma_data.max())},
    }
    report({"tolerance": E_SIGMA_TOL, "e_sigma": r})
    assert r["rms"] <= E_SIGMA_TOL["rms"] and r["max"] <= E_SIGMA_TOL["max"]


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_ml_relative_l2(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    value = metrics.rel_l2(p["cand0"]["far.f"], p["ref0"]["far.f"])
    report({"tolerance": REL_L2_TOL, "rel_l2": value})
    assert value <= REL_L2_TOL


def _iam_f(xrs, hkl, table):
    from cctbx import miller
    from cctbx.array_family import flex

    xrs = xrs.deep_copy_scatterers()
    xrs.scattering_type_registry(table=table)
    ms = miller.set(xrs.crystal_symmetry(), flex.miller_index([tuple(map(int, h)) for h in hkl]),
                    anomalous_flag=True)
    # direct summation, except for M2 size (87k atoms x 650k reflections)
    algorithm = "direct" if xrs.scatterers().size() * len(hkl) < 1e10 else "fft"
    return np.array(ms.structure_factors_from_scatterers(xrs, algorithm=algorithm).f_calc().data())


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mm_iam_taam_ratio(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    refl = p["refl"]
    ref, cand = p["ref0"]["far.f"], p["cand0"]["far.f"]
    iam = _iam_f(p["xrs"], p["hkl"], p["model"].table)
    e_norm = refl.normalized_e(ref)
    groups = {f"res{b:02d}": refl.resolution_bin == b for b in range(refl.n_bins)}
    for lo, hi in zip(metrics.E_BINS[:-1], metrics.E_BINS[1:]):
        groups[f"E{lo}-{hi}"] = (e_norm >= lo) & (e_norm < hi)
    ratios = {}
    for name, sel in groups.items():
        if sel.sum() < 10:
            continue
        r_model = np.abs(np.abs(iam[sel]) - np.abs(ref[sel])).sum() / np.abs(ref[sel]).sum()
        r_cand = np.abs(np.abs(cand[sel]) - np.abs(ref[sel])).sum() / np.abs(ref[sel]).sum()
        ratios[name] = {"R_iam_taam": float(r_model), "R_candidate": float(r_cand),
                        "ratio": float(r_model / r_cand) if r_cand else float("inf")}
    report({"minimum": IAM_RATIO_MIN, "bins": ratios})
    for name, v in ratios.items():
        assert v["ratio"] >= IAM_RATIO_MIN, (name, v)


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mn_r_g_far_from_minimum(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    rep = metrics.gradient_report(p["cand0"].gradient("far"), p["ref0"].gradient("far"))
    report({"tolerance": R_G_FAR_TOL, "gradients": rep})
    for group, entry in rep.items():
        assert entry["r_g"] <= R_G_FAR_TOL, (group, entry)
        assert entry["max_dg_over_max_g"] <= R_G_FAR_TOL, (group, entry)


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mo_cctbx_log_likelihood(calc, source_dir, sycl_warmup, case, candidate, report):
    """ML target of mmtbx.f_model near the minimum, fed F_ref, F_candidate and
    F_ref at sites moved by tau = 0.001 A RMS through the same f_calc update."""
    import mmtbx.f_model
    from cctbx import miller
    from cctbx.array_family import flex

    p = pipeline(calc, source_dir, case, candidate)
    xrs = p["near_xrs"].deep_copy_scatterers()
    xrs.scattering_type_registry(table=p["model"].table)
    hkl = p["hkl"]
    anomalous = bool((p["data"]["fobs"].size and any(sc.fdp for sc in xrs.scatterers())))
    ms = miller.set(xrs.crystal_symmetry(), flex.miller_index([tuple(map(int, h)) for h in hkl]),
                    anomalous_flag=anomalous)
    fobs = ms.array(data=flex.double(p["data"]["fobs"]), sigmas=flex.double(p["data"]["sigma"]))
    fobs.set_observation_type_xray_amplitude()
    flags = fobs.generate_r_free_flags(fraction=0.05)
    fmodel = mmtbx.f_model.manager(f_obs=fobs, r_free_flags=flags, xray_structure=xrs, target_name="ml")

    def ll(f):
        fmodel.update(f_calc=ms.array(data=flex.complex_double(f)))
        return fmodel.target_w()

    shifted = structures.near_minimum(p["near_xrs"], models.SEED + 300, site_rms=TAU_RMS, adp_rel=0.0, occ_shift=0.0)
    tau_model = p["near"].with_update(p["near"].name + "-tau", shifted)
    f_tau = calc.run(CPU_FP64, tau_model, hkl, [{"op": "f_calc", "name": "f"}])["f.f"]
    ll_ref, ll_cand, ll_tau = ll(p["ref1"]["near.f"]), ll(p["cand1"]["near.f"]), ll(f_tau)
    r = {
        "ll_ref": ll_ref, "ll_candidate": ll_cand, "ll_tau": ll_tau,
        "delta": abs(ll_cand - ll_ref), "step": abs(ll_tau - ll_ref),
        "relative": abs(ll_cand - ll_ref) / abs(ll_ref),
    }
    report({"tolerance": {"step_fraction": LL_STEP_FRACTION, "relative": LL_REL_TOL}, "ll": r})
    assert ll_ref != 0.0
    assert r["delta"] <= LL_STEP_FRACTION * r["step"]
    assert r["relative"] <= LL_REL_TOL
