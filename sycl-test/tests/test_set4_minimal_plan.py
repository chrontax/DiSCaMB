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
# shift in units of the parameter's standard uncertainty (asserted); the
# absolute limits above are reported only
SHIFT_SIGMA_TOL = 1e-3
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
    ("M4", "matts", "xray"),
    ("M4", "matts", "electron"),
    ("M4", "empty", "xray"),
    ("M5", "matts", "xray"),
    ("M5", "matts", "electron"),
    ("M5", "empty", "xray"),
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
    return hkl[keep], refl.d[keep]


_pipelines: dict = {}


def pipeline(calc, source_dir, case, candidate) -> dict:
    """Everything the (M) tests need for one case and candidate; cached."""
    key = (case, candidate.name)
    if key in _pipelines:
        # every test using the pipeline reports its runtimes
        calc.log.extend(_pipelines[key]["runs"])
        return _pipelines[key]
    first_run = len(calc.log)
    model, hkl = models.build_case(case, source_dir)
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

    absences, absences_d = _axial_absences(xrs, models.D_MIN[case[0]])
    absent = None
    if len(absences):
        absent = {
            "hkl": absences,
            "d": absences_d,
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
        # the per-reflection criteria hold for d <= metrics.PRACTICAL_D_MAX
        "within": ~refl.beyond_limit,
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
    out["runs"] = calc.log[first_run:]
    _pipelines[key] = out
    return out


def _bins(p) -> dict:
    refl = p["refl"]
    groups = {f"res{b:02d}": refl.resolution_bin == b for b in range(refl.n_bins)}
    groups.update({k: v for k, v in refl.special_bins().items() if v.any() and k != "d>50A"})
    groups["centric"] = refl.centric
    groups["acentric"] = ~refl.centric
    return groups


def _informational(p, summarise) -> dict:
    """``summarise(mask)`` of the reflections beyond the practical experimental
    limit (d > 50 A), reported only; empty when there are none."""
    beyond = ~p["within"]
    return {"d>50A (informational)": summarise(beyond)} if beyond.any() else {}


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
    w = p["within"]
    stats = _e_check(e[w], {k: v[w] for k, v in _bins(p).items()})
    stats.update(_informational(p, lambda s: metrics.summary(e[s])))
    report({"tolerance": E_TOL, "e_h": stats})
    for name, s in stats.items():
        if "informational" in name:
            continue
        for stat, tol in E_TOL.items():
            assert s[stat] <= tol, (name, stat, s)


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mf_worst_reflections_not_in_one_class(calc, source_dir, sycl_warmup, case, candidate, report):
    """The 20 largest e(h) with d <= 50 A must not concentrate in a reflection
    class (spec 8): a class holding >= 75% of them while < 25% of all
    reflections fails."""
    p = pipeline(calc, source_dir, case, candidate)
    refl, w = p["refl"], p["within"]
    f = p["ref0"]["far.f"]
    e = metrics.e_h(p["cand0"]["far.f"][w], f[w], p["denom"][w])
    centric, epsilon = refl.centric[w], refl.epsilon[w]
    worst = np.argsort(e)[::-1][:20]
    classes = {
        "centric": centric,
        "acentric": ~centric,
        "epsilon>1": epsilon > 1,
        "epsilon=1": epsilon == 1,
    }
    shares = {k: {"worst": float(v[worst].mean()), "all": float(v.mean())} for k, v in classes.items()}
    rows = metrics.worst(
        p["hkl"][w], e, d=refl.d[w], centric=centric, epsilon=epsilon, E=refl.normalized_e(f)[w]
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
    w = a["d"] <= metrics.PRACTICAL_D_MAX
    r = {"tolerance": ABSENCE_TOL, "absences": int(w.sum()), "max_e_h": float(e[w].max()) if w.any() else None}
    if not w.all():
        r["d>50A (informational)"] = {"absences": int((~w).sum()), "max_e_h": float(e[~w].max())}
    report(r)
    if not w.any():
        pytest.skip("no systematic absences with d <= 50 A")
    assert e[w].max() <= ABSENCE_TOL


def _block_inverse(block: np.ndarray) -> np.ndarray:
    # pseudo-inverse: directions fixed by site symmetry have zero curvature
    return np.linalg.pinv(0.5 * (block + block.T), rcond=metrics.CONSTRAINED, hermitian=True)


def _component_atoms(sizes: np.ndarray) -> dict:
    """Per gradient group, the atom of every component and the component's
    index within the atom."""
    atoms = np.arange(len(sizes))
    return {
        "site": (np.repeat(atoms, 3), np.tile(np.arange(3), len(sizes))),
        "u_iso": (atoms[sizes == 1], np.zeros(int((sizes == 1).sum()), dtype=int)),
        "u_aniso": (np.repeat(atoms[sizes == 6], 6), np.tile(np.arange(6), int((sizes == 6).sum()))),
        "occ": (atoms, np.zeros(len(sizes), dtype=int)),
    }


def _block_report(values: np.ndarray, atoms: np.ndarray, info: list, shift: np.ndarray) -> dict:
    order = np.argsort(values)[::-1][:5]
    return {
        "shift_over_sigma": metrics.summary(values),
        "worst": [{"atom": info[atoms[j]]["label"], "element": info[atoms[j]]["element"],
                   "b": info[atoms[j]]["b"], "shift": float(shift[j]), "shift_over_sigma": float(values[j])}
                  for j in order],
    }


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mh_mi_mj_minimum_shift(calc, source_dir, sycl_warmup, case, candidate, report):
    """Spec 7.2: dx = H^-1 dg near the minimum. H is the Gauss-Newton Hessian
    of the LS target, 2 sum_h w (d|F|/dp)(d|F|/dp)^T, estimated as E[g g^T]
    over K gradients with dT/dF = +-sqrt(2w) F/|F| (random signs per
    reflection), the sum_k t_k^2 trick of spec 7.2 applied to blocks.

    Asserted: the shift in units of the parameter's standard uncertainty
    under the synthetic weights, |dx| / sigma with sigma = sqrt(2 / H_ii)
    (the normal matrix is H / 2), at most SHIFT_SIGMA_TOL; for site and ADP
    blocks sqrt(dx^T (H / 2) dx) = sqrt(dg^T H^-1 dg / 2). A shift far below
    sigma does not change a refined model. The diagonal sigma ignores
    correlations, so it is the smaller, stricter one. The absolute limits of
    spec 7.2 are reported, not asserted."""
    p = pipeline(calc, source_dir, case, candidate)
    h = p["hessian"]
    ref, cand = p["ref1"].gradient("near"), p["cand1"].gradient("near")
    sizes = np.asarray(ref["adp_sizes"])
    diag = {"site": h["h.site"], "adp": h["h.adp"], "occ": h["h.occ"], "adp_sizes": sizes}
    dg = {k: cand[k] - ref[k] for k in ("site", "adp", "occ")}
    dg["adp_sizes"] = sizes
    gd, gh = metrics.gradient_groups(dg), metrics.gradient_groups(diag)
    gs = metrics.gradient_groups(p["sumsq_near"])
    fixed = metrics.special_position_mask(sizes, p["xrs"].special_position_indices())
    owners = _component_atoms(sizes)
    info = metrics.atom_classes(p["near_xrs"])

    groups, columns, absolute = {}, [], {}
    for group in metrics.GRADIENT_GROUPS:
        if gh[group].size == 0:
            continue
        free = np.flatnonzero(metrics.free_components(gh[group], fixed[group]))
        g, hd = gd[group][free], gh[group][free]
        dx = np.abs(g / hd)
        sigma = np.sqrt(2.0 / hd)
        ratio = dx / sigma
        atoms, comp = owners[group][0][free], owners[group][1][free]
        by_class = {}
        for key, prefix in (("element_class", "element"), ("b_class", "b")):
            labels = np.array([info[a][key] for a in atoms])
            for cls in sorted(set(labels)):
                sel = labels == cls
                by_class[f"{prefix}:{cls}"] = {"n": int(sel.sum()), "max_dx": float(dx[sel].max()),
                                               "max_dx_over_sigma": float(ratio[sel].max())}
        groups[group] = {
            "constrained_skipped": int(gh[group].size - free.size),
            "dx": metrics.summary(dx),
            "dx_over_sigma": metrics.summary(ratio),
            "over_absolute_limit": int((dx > SHIFT_TOL[group]).sum()),
            "by_atom_class": by_class,
        }
        absolute[group] = {"tolerance": SHIFT_TOL[group], "max": float(dx.max()),
                           "pass": bool(dx.max() <= SHIFT_TOL[group])}
        columns.append({"group": np.full(free.size, group), "atom": atoms, "comp": comp, "dx": dx,
                        "sigma": sigma, "ratio": ratio,
                        "delta_prime": np.abs(g) / (U_CRITERIA * np.sqrt(gs[group][free]))})
    table = {k: np.concatenate([c[k] for c in columns]) for k in columns[0]}

    def rows(values):
        return [{"group": str(table["group"][j]), "atom": info[table["atom"][j]]["label"],
                 "element": info[table["atom"][j]]["element"], "b": info[table["atom"][j]]["b"],
                 "occupancy": info[table["atom"][j]]["occupancy"], "component": int(table["comp"][j]),
                 "dx": float(table["dx"][j]), "sigma": float(table["sigma"][j]),
                 "dx_over_sigma": float(table["ratio"][j]), "delta_prime": float(table["delta_prime"][j])}
                for j in np.argsort(values)[::-1][:20]]

    site_dg = dg["site"].reshape(-1, 3)
    atom_shift, atom_ratio = np.zeros(len(sizes)), np.zeros(len(sizes))
    for i, (b, g) in enumerate(zip(h["h.site_blocks"], site_dg)):
        inv = _block_inverse(b)
        atom_shift[i] = np.linalg.norm(inv @ g)
        atom_ratio[i] = np.sqrt(max(float(g @ inv @ g), 0.0) / 2)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    aniso = np.flatnonzero(sizes == 6)
    adp_shift, adp_ratio = np.zeros(aniso.size), np.zeros(aniso.size)
    for k, (b, a) in enumerate(zip(h["h.u_blocks"], aniso)):
        g = dg["adp"][starts[a] : starts[a] + 6]
        inv = _block_inverse(b)
        adp_shift[k] = np.abs(inv @ g).max()
        adp_ratio[k] = np.sqrt(max(float(g @ inv @ g), 0.0) / 2)
    absolute["atom"] = {"tolerance": ATOM_SHIFT_TOL, "max": float(atom_shift.max()),
                        "pass": bool(atom_shift.max() <= ATOM_SHIFT_TOL)}
    if aniso.size:
        absolute["adp"] = {"tolerance": ADP_SHIFT_TOL, "max": float(adp_shift.max()),
                           "pass": bool(adp_shift.max() <= ADP_SHIFT_TOL)}

    report({
        "tolerance": {"dx_over_sigma": SHIFT_SIGMA_TOL},
        "max_dx": {g: v["dx"]["max"] for g, v in groups.items()},
        "max_dx_over_sigma": {g: v["dx_over_sigma"]["max"] for g, v in groups.items()},
        "groups": groups,
        "atom_blocks": _block_report(atom_ratio, np.arange(len(sizes)), info, atom_shift),
        "adp_blocks": _block_report(adp_ratio, aniso, info, adp_shift) if aniso.size else None,
        "worst_dx_over_sigma": rows(table["ratio"]),
        "worst_dx": rows(table["dx"]),
        "spec_absolute (informational)": absolute,
    })
    failures = [(g, v["dx_over_sigma"]["max"]) for g, v in groups.items()
                if v["dx_over_sigma"]["max"] > SHIFT_SIGMA_TOL]
    if atom_ratio.max() > SHIFT_SIGMA_TOL:
        failures.append(("atom", float(atom_ratio.max())))
    if aniso.size and adp_ratio.max() > SHIFT_SIGMA_TOL:
        failures.append(("adp", float(adp_ratio.max())))
    assert not failures, failures


def _distribution(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "n": int(values.size),
        "rms": float(np.sqrt(np.mean(values**2))),
        "median": float(np.median(values)),
        "p99": float(np.percentile(values, 99)),
        "p99.9": float(np.percentile(values, 99.9)),
        "max": float(values.max()),
    }


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_mk_e_sigma(calc, source_dir, sycl_warmup, case, candidate, report):
    """e_sigma = ||F_cand| - |F_ref|| / sigma_exp (sigma model of spec 5.1).
    Besides the asserted rms and max, the report splits e_sigma by floored
    sigma (weak reflections, whose sigma comes from 0.1 <|F|>_bin), class and
    resolution bin; gives the amplification k = sqrt(sum f^2) / sigma_exp
    (an error at the scale of e(h) gives e_sigma = k e(h)), the worst
    reflections and the maximum expected from N Gaussian values; and, for
    information, e_sigma with the floor on the Wilson scale sqrt(eps sum f^2)
    instead of the bin mean."""
    p = pipeline(calc, source_dir, case, candidate)
    refl, data, w = p["refl"], p["data"], p["within"]
    f_ref, f_cand = p["ref0"]["far.f"], p["cand0"]["far.f"]
    e_sigma_all = np.abs(np.abs(f_cand) - np.abs(f_ref)) / data["sigma_exp"]
    beyond = _informational(p, lambda s: _distribution(e_sigma_all[s]))
    # from here on the reflections with d <= 50 A; bin means use every reflection
    bin_mean = refl.mean_amplitude_per_bin(f_ref)[w]
    f_ref, f_cand, denom = f_ref[w], f_cand[w], p["denom"][w]
    sigma_exp, centric = data["sigma_exp"][w], refl.centric[w]
    amp = np.abs(f_ref)
    diff = np.abs(np.abs(f_cand) - amp)
    e_sigma = diff / sigma_exp
    e_sigma_data = diff / data["sigma"][w]
    floor = np.maximum(amp, 0.1 * bin_mean)
    floored = amp < 0.1 * bin_mean
    amplification = np.sqrt(denom) / sigma_exp
    wilson_floor = np.maximum(amp, 0.1 * np.sqrt(refl.epsilon[w] * denom))
    e_sigma_wilson = diff / (sigma_exp * wilson_floor / floor)
    rms = float(np.sqrt(np.mean(e_sigma**2)))
    classes = {"floored": floored, "unfloored": ~floored, "centric": centric, "acentric": ~centric}
    bins = {name: sel[w] for name, sel in _bins(p).items() if name not in ("centric", "acentric")}
    r = {
        "rms": rms,
        "max": float(e_sigma.max()),
        "distribution": _distribution(e_sigma),
        "expected_max_gaussian": rms * float(np.sqrt(2 * np.log(len(e_sigma)))),
        "by_class": {name: _distribution(e_sigma[sel]) for name, sel in classes.items() if sel.any()},
        "by_bin": {name: _distribution(e_sigma[sel]) for name, sel in bins.items() if sel.any()},
        "amplification_k": {name: metrics.summary(amplification[sel]) for name, sel in classes.items()
                            if name in ("floored", "unfloored") and sel.any()},
        "worst": metrics.worst(p["hkl"][w], e_sigma, d=refl.d[w], f_abs=amp, f_over_bin_mean=amp / bin_mean,
                               floored=floored, centric=centric, k=amplification,
                               e_h=metrics.e_h(f_cand, f_ref, denom)),
        **beyond,
        "wilson_floor (informational)": _distribution(e_sigma_wilson),
        "synthetic_sigma (informational)": {"rms": float(np.sqrt(np.mean(e_sigma_data**2))),
                                            "max": float(e_sigma_data.max())},
    }
    report({"tolerance": E_SIGMA_TOL, "e_sigma": r})
    assert r["rms"] <= E_SIGMA_TOL["rms"] and r["max"] <= E_SIGMA_TOL["max"]


@pytest.mark.parametrize("case,candidate", PARAMS)
def test_ml_relative_l2(calc, source_dir, sycl_warmup, case, candidate, report):
    p = pipeline(calc, source_dir, case, candidate)
    f_cand, f_ref, w = p["cand0"]["far.f"], p["ref0"]["far.f"], p["within"]
    value = metrics.rel_l2(f_cand[w], f_ref[w])
    report({"tolerance": REL_L2_TOL, "rel_l2": value,
            **_informational(p, lambda s: metrics.rel_l2(f_cand[s], f_ref[s]))})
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
    w = p["within"]
    groups = {f"res{b:02d}": (refl.resolution_bin == b) & w for b in range(refl.n_bins)}
    for lo, hi in zip(metrics.E_BINS[:-1], metrics.E_BINS[1:]):
        groups[f"E{lo}-{hi}"] = (e_norm >= lo) & (e_norm < hi) & w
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
