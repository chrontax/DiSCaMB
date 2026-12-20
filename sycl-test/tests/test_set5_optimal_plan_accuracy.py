"""Set 5 = step 6 of the test plan (optimal plan), accuracy statistics without
(M): O5-O8 and the full binning of spec 8. Structures, space groups
and edge cases are in test_set5_optimal_plan.py.

O5, O6, O8 and the binning reuse the step 4 pipeline (synthetic data, both
model states, the GPU-FP64 sum_k t^2 and Hessian estimates) of
test_set4_minimal_plan.py, for GPU-MIX. O7 checks those estimators against
exact values on T0.
"""

from __future__ import annotations

import numpy as np
import pytest

import metrics
import models
import structures
from compare import MIX_E_TOL
from sf import CPU_FP64, GPU_FP64, GPU_MIX, random_dtarget
from test_set4_minimal_plan import HESSIAN_K, SUMSQ_K, U_CRITERIA, pipeline

pytestmark = pytest.mark.sycl

ML_REL_L2_TOL = 1e-5  # spec 9, O5: dLL/dF_calc
ML_PARAM_TOL = 1e-6  # spec 9, O5: D (alpha) and Sigma (beta)
RES_BIN_SIZE = 10_000  # spec 8: 20-50 bins of >= ~1e4 reflections
RES_BIN_MIN = 7_500
INDEX_BINS = (0, 50, 200, 500)
# O7 "within tens of %": K = 20 gives a chi^2_20 / 20 spread, 5-95% = 0.54-1.57
O7_MEDIAN = (0.8, 1.25)
O7_BULK = (0.4, 2.0)
O7_BULK_SHARE = 0.9
O7_D_MIN = 1.2

CASE_M1 = ("M1", "matts", "xray")
CASE_M1_ED = ("M1", "matts", "electron")
CASE_M3_TYR = ("M3-tyr", "F 2 3", "xray")
CASE_M3_RND = ("M3-rnd", "F 2 3", "xray")
CASE_M4 = ("M4", "matts", "xray")
CASE_M4_ED = ("M4", "matts", "electron")
CASE_M5 = ("M5", "matts", "xray")
CASE_M5_ED = ("M5", "matts", "electron")


def _case_id(case) -> str:
    return "-".join(p.replace(" ", "").replace(":", "") for p in case)


def _miller_set(p, anomalous=None):
    from cctbx import miller
    from cctbx.array_family import flex

    xrs = p["near_xrs"]
    if anomalous is None:
        anomalous = any(sc.fdp for sc in xrs.scatterers())
    return miller.set(xrs.crystal_symmetry(), flex.miller_index([tuple(map(int, h)) for h in p["hkl"]]),
                      anomalous_flag=anomalous)


class MlTarget:
    """mmtbx.f_model ML target on the synthetic data near the minimum, as in
    M-o, with negative synthetic |F_obs| (weak reflections plus noise) set to
    0, which the ML gradient requires; ``state(f)`` gives dLL/dF_calc (work
    set, in hkl order, 0 for free reflections), alpha and beta for F_calc = f."""

    def __init__(self, p):
        import mmtbx.f_model
        from cctbx.array_family import flex

        xrs = p["near_xrs"].deep_copy_scatterers()
        xrs.scattering_type_registry(table=p["model"].table)
        self.ms = _miller_set(p)
        fobs = self.ms.array(data=flex.double(np.maximum(p["data"]["fobs"], 0.0)),
                             sigmas=flex.double(p["data"]["sigma"]))
        fobs.set_observation_type_xray_amplitude()
        flags = fobs.generate_r_free_flags(fraction=0.05)
        self.fmodel = mmtbx.f_model.manager(f_obs=fobs, r_free_flags=flags, xray_structure=xrs, target_name="ml")
        self.position = {tuple(h): i for i, h in enumerate(p["hkl"])}

    def state(self, f):
        from cctbx.array_family import flex

        self.fmodel.update(f_calc=self.ms.array(data=flex.complex_double(f)))
        alpha, beta = self.fmodel.alpha_beta()
        d = self.fmodel.target_functor()(compute_gradients=True).d_target_d_f_calc_work()
        full = np.zeros(len(self.position), dtype=complex)
        rows = [self.position[tuple(h)] for h in d.indices()]
        full[rows] = np.array(d.data())
        return {"dll_df": full, "work": np.isin(np.arange(len(full)), rows),
                "alpha": np.array(alpha.data()), "beta": np.array(beta.data()), "target": self.fmodel.target_w()}


@pytest.mark.parametrize("case", (CASE_M1, CASE_M1_ED, CASE_M3_TYR, CASE_M4, CASE_M4_ED, CASE_M5, CASE_M5_ED),
                         ids=_case_id)
def test_o5_ml_gradient_and_parameters(calc, source_dir, sycl_warmup, case, report):
    p = pipeline(calc, source_dir, case, GPU_MIX)
    ml = MlTarget(p)
    ref, mix = ml.state(p["ref1"]["near.f"]), ml.state(p["cand1"]["near.f"])
    work = ref["work"]
    refl = p["refl"]
    by_bin = {}
    for b in range(refl.n_bins):
        sel = work & (refl.resolution_bin == b)
        if sel.any() and np.linalg.norm(ref["dll_df"][sel]):
            by_bin[f"res{b:02d}"] = metrics.rel_l2(mix["dll_df"][sel], ref["dll_df"][sel])
    rel = {k: float(np.max(np.abs(mix[k] - ref[k]) / np.abs(ref[k]))) for k in ("alpha", "beta")}
    r = {
        "tolerance": {"dll_df_rel_l2": ML_REL_L2_TOL, "alpha_beta_relative": ML_PARAM_TOL},
        "dll_df_rel_l2": metrics.rel_l2(mix["dll_df"][work], ref["dll_df"][work]),
        "dll_df_rel_l2_by_bin": by_bin,
        "alpha_beta_max_relative_difference": rel,
        "ll": {"ref": ref["target"], "mix": mix["target"]},
    }
    report(r)
    assert r["dll_df_rel_l2"] <= ML_REL_L2_TOL
    for name, value in by_bin.items():
        assert value <= ML_REL_L2_TOL, (name, value)
    for name, value in rel.items():
        assert value <= ML_PARAM_TOL, (name, value)


def _shift_report(cand, ref, p):
    """r_g, delta' (FP32 u, near-minimum sum t^2) and dx = dg / H_ii per group."""
    rep = metrics.gradient_report(cand, ref, p["sumsq_near"], u=U_CRITERIA,
                                  special=p["xrs"].special_position_indices())
    h = p["hessian"]
    sizes = ref["adp_sizes"]
    dg = {k: cand[k] - ref[k] for k in ("site", "adp", "occ")}
    dg["adp_sizes"] = sizes
    diag = {"site": h["h.site"], "adp": h["h.adp"], "occ": h["h.occ"], "adp_sizes": sizes}
    gd, gh = metrics.gradient_groups(dg), metrics.gradient_groups(diag)
    fixed = metrics.special_position_mask(sizes, p["xrs"].special_position_indices())
    for group in metrics.GRADIENT_GROUPS:
        if group in rep and gh[group].size:
            free = metrics.free_components(gh[group], fixed[group])
            rep[group]["max_dx"] = float(np.abs(gd[group][free] / gh[group][free]).max())
    return rep


@pytest.mark.parametrize("case", (CASE_M1, CASE_M3_TYR, CASE_M4, CASE_M5), ids=_case_id)
def test_o6_realistic_gradient(calc, source_dir, sycl_warmup, case, report):
    """Near the minimum, each variant takes dT/dF_calc from its own F: the LS
    target and the mmtbx ML target. Reported, no threshold (spec 9, O6)."""
    p = pipeline(calc, source_dir, case, GPU_MIX)
    near, hkl, data = p["near"], p["hkl"], p["data"]
    ops = [{"op": "gradients", "name": "g", "dtarget": "dt"}]
    f_mix = p["cand1"]["near.f"]
    dt_ls = metrics.ls_dtarget(f_mix, data["fobs"], data["weights"])
    ls_mix = calc.run(GPU_MIX, near, hkl, ops, {"dt": dt_ls})
    ml = MlTarget(p)
    dt_ml_ref = ml.state(p["ref1"]["near.f"])["dll_df"]
    dt_ml_mix = ml.state(f_mix)["dll_df"]
    ml_ref = calc.run(CPU_FP64, near, hkl, ops, {"dt": dt_ml_ref})
    ml_mix = calc.run(GPU_MIX, near, hkl, ops, {"dt": dt_ml_mix})
    r = {
        "ls_own_f": _shift_report(ls_mix.gradient("g"), p["ref1"].gradient("near"), p),
        "ls_cpu_f_dtarget (set 4)": _shift_report(p["cand1"].gradient("near"), p["ref1"].gradient("near"), p),
        "ml_own_f": metrics.gradient_report(ml_mix.gradient("g"), ml_ref.gradient("g")),
        "dtarget_rel_l2": {"ls": metrics.rel_l2(dt_ls, metrics.ls_dtarget(p["f_near"], data["fobs"], data["weights"])),
                           "ml": metrics.rel_l2(dt_ml_mix, dt_ml_ref)},
    }
    report(r)
    assert metrics.all_finite(*ls_mix.arrays.values(), *ml_mix.arrays.values())


def test_o7_estimators_against_exact_values(calc, sycl_warmup, report):
    """T0, d_min 1.2 A: the per-reflection gradient terms t_ki come from one
    gradient call per reflection with dT/dF = 1 and = i (t is real-linear in
    dT/dF), checked to sum to the full gradient. Exact sum_k t_ki^2 and the
    Gauss-Newton H_ii are compared with the K = 20 estimates of sets 2 and 4."""
    model = models.t0("xray")
    xrs = model.xrs()
    hkl = structures.miller_indices(xrs, O7_D_MIN)
    select = [True, True, True]
    unit = {}
    for name, value in (("re", [1.0, 0.0]), ("im", [0.0, 1.0])):
        r = calc.run(CPU_FP64, model, hkl, [{"op": "per_hkl", "name": "t", "dtarget_value": value, "select": select}])
        unit[name] = np.concatenate([r["t.site"].reshape(len(hkl), -1), r["t.adp"], r["t.occ"]], axis=1)
        sizes = r["t.adp_sizes"]

    def terms(dt):
        return dt.real[:, None] * unit["re"] + dt.imag[:, None] * unit["im"]

    def flat(g):
        return np.concatenate([g["site"].ravel(), g["adp"], g["occ"]])

    dt = random_dtarget(len(hkl), models.SEED)
    full = calc.run(CPU_FP64, model, hkl, [{"op": "gradients", "name": "g", "dtarget": "dt"}], {"dt": dt})
    consistency = metrics.r_g(terms(dt).sum(axis=0), flat(full.gradient("g")))

    refl = metrics.Reflections(xrs, hkl)
    data = metrics.synthetic_data(full["g.f"], refl, models.SEED + 100)
    f = full["g.f"]
    gn = np.sqrt(2 * data["weights"]) * f / np.abs(f)
    estimates = {}
    for name, target, k in (("sumsq", dt, SUMSQ_K), ("hessian", gn, HESSIAN_K)):
        est = calc.run(GPU_FP64, model, hkl,
                       [{"op": "sumsq", "name": "s", "dtarget": "dt", "k": k, "seed": models.SEED, "blocks": True}],
                       {"dt": target}, cache=True)
        exact_terms = terms(target)
        exact = (exact_terms**2).sum(axis=0)
        ratio = flat({"site": est["s.site"], "adp": est["s.adp"], "occ": est["s.occ"]}) / exact
        blocks = exact_terms[:, : 3 * len(xrs.scatterers())].reshape(len(hkl), -1, 3)
        exact_blocks = np.einsum("kai,kaj->aij", blocks, blocks)
        block_err = np.linalg.norm(est["s.site_blocks"] - exact_blocks, axis=(1, 2)) / np.linalg.norm(exact_blocks, axis=(1, 2))
        estimates[name] = {
            "k": k,
            "ratio": metrics.summary(ratio) | {"min": float(ratio.min()), "p5": float(np.percentile(ratio, 5)),
                                               "p95": float(np.percentile(ratio, 95))},
            "share_in_bulk": float(np.mean((ratio >= O7_BULK[0]) & (ratio <= O7_BULK[1]))),
            "site_block_relative_error": metrics.summary(block_err),
        }
    report({"reflections": int(len(hkl)), "parameters": int(unit["re"].shape[1]), "adp_sizes": sizes.tolist(),
            "sum_of_terms_vs_gradient_r_g": consistency,
            "tolerance": {"median": O7_MEDIAN, "bulk": O7_BULK, "bulk_share": O7_BULK_SHARE},
            "estimates": estimates})
    assert consistency <= 1e-10
    for name, e in estimates.items():
        assert O7_MEDIAN[0] <= e["ratio"]["median"] <= O7_MEDIAN[1], (name, e)
        assert e["share_in_bulk"] >= O7_BULK_SHARE, (name, e)


def _atom_groups(xrs) -> dict:
    """Spec 7.3 groups of atoms: element, B range, special position, partial occupancy."""
    special = set(xrs.special_position_indices())
    out = {}
    for i, a in enumerate(metrics.atom_classes(xrs)):
        keys = [f"element:{a['element_class']}", f"b:{a['b_class']}", "special" if i in special else "general",
                "partial_occupancy" if a["occupancy"] < 1 else "full_occupancy"]
        for key in keys:
            out.setdefault(key, []).append(i)
    return out


def _components(atoms, sizes) -> dict:
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    return {
        "site": np.concatenate([[3 * a, 3 * a + 1, 3 * a + 2] for a in atoms]),
        "adp": np.concatenate([np.arange(starts[a], starts[a] + sizes[a]) for a in atoms]),
        "occ": np.array(atoms),
    }


@pytest.mark.parametrize("case", (CASE_M1, CASE_M3_RND, CASE_M4, CASE_M5), ids=_case_id)
def test_o8_gradient_statistics_per_group(calc, source_dir, sycl_warmup, case, report):
    """Reported (spec 9, O8): r_g far from the minimum, delta' in both states
    and dx = dg / H_ii near the minimum, per group of atoms and parameter type."""
    p = pipeline(calc, source_dir, case, GPU_MIX)
    sizes = p["ref0"]["far.adp_sizes"]
    special = set(p["xrs"].special_position_indices())
    h = p["hessian"]
    out = {}
    for group, atoms in sorted(_atom_groups(p["xrs"]).items()):
        comps = _components(atoms, sizes)
        entry = {"atoms": len(atoms)}
        for kind, idx in comps.items():
            if not idx.size:
                continue
            stats = {}
            for state, ref, cand, s in (("far", p["ref0"].gradient("far"), p["cand0"].gradient("far"), p["sumsq_far"]),
                                        ("near", p["ref1"].gradient("near"), p["cand1"].gradient("near"), p["sumsq_near"])):
                key = {"site": "site", "adp": "adp", "occ": "occ"}[kind]
                g_ref, g_cand, scale = (np.asarray(x[key]).ravel()[idx] for x in (ref, cand, s))
                fixed = np.isin(np.repeat(np.arange(len(sizes)), 3)[idx] if kind == "site" else
                                np.repeat(np.arange(len(sizes)), sizes)[idx] if kind == "adp" else idx, list(special))
                free = metrics.free_components(np.sqrt(scale), fixed)
                stats[state] = {"r_g": metrics.r_g(g_cand, g_ref),
                                "delta_prime": metrics.summary(np.abs(g_cand - g_ref)[free] / (U_CRITERIA * np.sqrt(scale[free])))}
                if state == "near":
                    hd = np.asarray(h[f"h.{key}"]).ravel()[idx]
                    stats[state]["max_dx"] = float(np.abs((g_cand - g_ref)[free] / hd[free]).max())
            entry[kind] = stats
        out[group] = entry
    report({"u": U_CRITERIA, "groups": out})
    assert metrics.all_finite(*p["cand0"].arrays.values(), *p["cand1"].arrays.values())
    # M1 has the extended B range; M4 and M5 keep their deposited B (13-104
    # and 5-100 A^2), which has diffuse atoms but no sharp ones
    expected = {
        "M1": {"element:H", "element:C/N/O", "b:B<2", "b:B>50"},
        "M4": {"element:H", "element:C/N/O", "element:S/P", "b:B>50"},
        "M5": {"element:H", "element:C/N/O", "element:S/P", "b:B>50"},
    }.get(case[0], {"special", "element:heavy"})
    assert expected <= set(out), sorted(out)


def _centric_deviation(xrs, hkl, f, denom):
    from cctbx import miller
    from cctbx.array_family import flex

    sg = xrs.space_group()
    idx = [tuple(map(int, h)) for h in hkl]
    centric = np.array(miller.set(xrs.crystal_symmetry(), flex.miller_index(idx)).centric_flags().data(), dtype=bool)
    phi0 = np.array([sg.phase_restriction(h).ht_angle() if c else 0.0 for h, c in zip(idx, centric)])
    dev = np.abs(np.imag(f * np.exp(-1j * phi0))) / np.sqrt(denom)
    return dev[centric]


# not M4 and M5: at about 2 A they have fewer than 20 x RES_BIN_MIN reflections
@pytest.mark.parametrize("case", (CASE_M1, CASE_M1_ED), ids=_case_id)
def test_full_binning(calc, source_dir, sycl_warmup, results_dir, request, case, report):
    """Spec 8: e(h) of GPU-MIX far from the minimum in 20-50 resolution bins
    (~1e4 reflections each), 5 E bins, epsilon = 1 / > 1, centric /
    acentric, index magnitude; Friedel pairs and Bijvoet differences (f'' on
    S, X-ray); the centric phase deviation (without f''); a resolution x E
    table and a plot of median and p99 e(h) against 1/d^2. The e(h) bounds of
    M-e hold in every bin with d <= 50 A."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = pipeline(calc, source_dir, case, GPU_MIX)
    xrs, hkl = p["xrs"], p["hkl"]
    refl = metrics.Reflections(xrs, hkl, n_bins=int(np.clip(len(hkl) // RES_BIN_SIZE, 20, 50)))
    f_ref, f_mix = p["ref0"]["far.f"], p["cand0"]["far.f"]
    e = metrics.e_h(f_mix, f_ref, p["denom"])
    e_norm = refl.normalized_e(f_ref)
    size = np.abs(hkl).max(axis=1)
    e_bins = list(zip(metrics.E_BINS[:-1], metrics.E_BINS[1:]))
    groups = {f"res{b:02d}": refl.resolution_bin == b for b in range(refl.n_bins)}
    groups.update({f"E{lo}-{hi}": (e_norm >= lo) & (e_norm < hi) for lo, hi in e_bins})
    groups.update({"epsilon=1": refl.epsilon == 1, "epsilon>1": refl.epsilon > 1,
                   "centric": refl.centric, "acentric": ~refl.centric})
    groups.update({f"index{lo}-{hi}": (size >= lo) & (size < hi) for lo, hi in zip(INDEX_BINS[:-1], INDEX_BINS[1:])})
    groups.update(refl.special_bins())
    stats = {name: metrics.summary(e[sel]) for name, sel in groups.items() if sel.any()}

    table = {}
    for b in range(refl.n_bins):
        row = {}
        for lo, hi in e_bins:
            sel = (refl.resolution_bin == b) & (e_norm >= lo) & (e_norm < hi)
            if sel.sum() >= 10:
                row[f"E{lo}-{hi}"] = {"n": int(sel.sum()), "median": float(np.median(e[sel])),
                                      "p99": float(np.percentile(e[sel], 99))}
        table[f"res{b:02d}"] = row

    index = {tuple(h): i for i, h in enumerate(hkl)}
    pairs = np.array([(i, index[tuple(-h)]) for i, h in enumerate(hkl) if tuple(-h) in index and i < index[tuple(-h)]])
    friedel = bijvoet = centric_dev = None
    if pairs.size:
        a, b = pairs.T
        friedel = metrics.summary(np.concatenate([e[a], e[b]]))
        d_ref = np.abs(f_ref[a]) - np.abs(f_ref[b])
        d_mix = np.abs(f_mix[a]) - np.abs(f_mix[b])
        bijvoet = {"pairs": int(len(a)), "e": metrics.summary(np.abs(d_mix - d_ref) / np.sqrt(p["denom"][a])),
                   "relative_size": metrics.summary(np.abs(d_ref) / np.sqrt(p["denom"][a]))}
    if not any(sc.fdp for sc in xrs.scatterers()):
        centric_dev = {"gpu_mix": metrics.summary(_centric_deviation(xrs, hkl, f_mix, p["denom"])),
                       "cpu_fp64": metrics.summary(_centric_deviation(xrs, hkl, f_ref, p["denom"]))}

    curve = {}
    for label, sel_c in (("centric", refl.centric), ("acentric", ~refl.centric)):
        pts = []
        for b in range(refl.n_bins):
            sel = sel_c & (refl.resolution_bin == b)
            if sel.sum() >= 10:
                pts.append((float(np.mean(refl.d[sel] ** -2.0)), float(np.median(e[sel])), float(np.percentile(e[sel], 99))))
        curve[label] = pts
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, pts in curve.items():
        x, med, p99 = np.array(pts).T
        ax.semilogy(x, med, "o-", label=f"{label} median")
        ax.semilogy(x, p99, "s--", label=f"{label} p99")
    ax.set_xlabel("1/d^2 (A^-2)")
    ax.set_ylabel("e(h), GPU-MIX vs CPU-FP64")
    ax.set_title(f"{p['model'].name}, far from minimum")
    ax.legend()
    plot = results_dir / request.module.__name__ / f"{request.node.name}.png"
    plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot, dpi=120, bbox_inches="tight")
    plt.close(fig)

    report({"tolerance": MIX_E_TOL, "bins": stats, "resolution_x_E": table, "friedel_pairs": friedel,
            "bijvoet": bijvoet, "centric_phase_deviation": centric_dev, "curve_inv_d2_median_p99": curve,
            "plot": plot.name, "min_reflections_per_resolution_bin": int(np.bincount(refl.resolution_bin).min())})
    assert np.bincount(refl.resolution_bin).min() >= RES_BIN_MIN
    for name, s in stats.items():
        if name == "d>50A":
            continue
        for stat, tol in MIX_E_TOL.items():
            assert s[stat] <= tol, (name, stat, s)
    if bijvoet:
        assert bijvoet["e"]["max"] <= MIX_E_TOL["max"]
    if centric_dev:
        assert centric_dev["gpu_mix"]["max"] <= MIX_E_TOL["max"]
