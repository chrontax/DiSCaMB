"""Set 3 = step 3 of the test plan: unit tests of GPU-MIX (U1-U6).

The spec asks for C++ unit tests of pieces of the SYCL kernel in
HansenCoppens_SF_Engine4.cpp (temperature factor, radial tables, phase factor).
They are internal to that file, so each test isolates its piece end to end,
through pyDiSCaMB, with a structure built for it:

U1  one atom at the origin: the phase is 1, F = f T. With radial functions in
    FP64 (exact to FP32 rounding), F_mix / F_ref - 1 is the error of the
    temperature factor; B 0.1-200 A^2, isotropic and anisotropic, in the small
    cell of the spec (a = 10 A, d_min = 0.4 A).
U2  the kernel has no hkl-block chain: reflections on the corners
    of 8x8x8 blocks meet the U1 bound and the kernel source has no pow.
U3  radial tables against radial functions in FP64 (the same kernel
    otherwise): the interpolation error per atom type and |h|, X-ray and ED,
    for "000" types and for TAAM types with multipoles (one atom left with
    occupancy 1). Traps: s^2 f_e of a charged type at low angle in ED, and
    reflections inside the first grid interval (the q = 0 row).
U4  one atom at awkward fractional coordinates: the phase error at indices up
    to ~300 and up to 12500 (also E6: there is no 2048 limit to refuse) and on
    block edges.
U5  NaN/Inf in F and every gradient over stress structures.
U6  type checklist: -Wdouble-promotion on Engine4, and the PTX of the GPU-MIX
    kernel (no calls; inside loops FP64 only widens FP32 and accumulates).
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

import metrics
import models
import structures
from compare import MIX_E_TOL as E_TOL
from sf import CPU_FP64, GPU_MIX, GPU_MIX_RADIAL_FP64, INTERMEDIATE, Model, random_dtarget

pytestmark = pytest.mark.sycl

SMALL_CELL = (10.0, 10.5, 11.0, 90.0, 95.0, 90.0)  # spec U1: a = 10 A
D_MIN = 0.4
U1_TOL = 1e-6  # spec: "about 1e-7 relative"
RESOLVED = 1e-30  # |F_ref| below this: T is below the FP32 range, F_mix must be ~0
U3_XRAY_TOL = 3e-7  # spec 3.1: interpolation error, X-ray
U4_TOL = 4e-7  # rad, spec 3.3
ENGINE4 = "lib/discamb/src/Scattering/HansenCoppens_SF_Engine4.cpp"

U1_CASES = {f"iso-B{b:g}": {"b": b} for b in (0.1, 1.0, 10.0, 50.0, 100.0, 200.0)}
U1_CASES.update({
    "aniso-B0.1-50-200": {"u_cart": structures.u_cart_with_b((0.1, 50.0, 200.0), models.SEED)},
    "aniso-B2-20-200": {"u_cart": structures.u_cart_with_b((2.0, 20.0, 200.0), models.SEED + 1)},
})


def _gradient_ops():
    return [{"op": "gradients", "name": "g", "dtarget": "dt"}]


def _pair(calc, model, hkl, test, ops=None):
    """CPU-FP64 and ``test`` runs of ``model``, with random dT/dF."""
    ops = ops or _gradient_ops()
    dt = random_dtarget(len(hkl), models.SEED)
    return calc.run(CPU_FP64, model, hkl, ops, {"dt": dt}), calc.run(test, model, hkl, ops, {"dt": dt})


def _d(xrs, hkl):
    g = np.array(xrs.unit_cell().reciprocal_metrical_matrix())
    dss = structures.d_star_sq(g, hkl)
    return np.where(dss > 0, 1 / np.sqrt(np.where(dss > 0, dss, 1)), np.inf)


_u1_runs: dict = {}


def u1(calc, case):
    if case not in _u1_runs:
        xrs = structures.single_atom(SMALL_CELL, "C", **U1_CASES[case])
        model = Model.of(f"U1-{case}", xrs, bank="empty")
        hkl = structures.miller_indices(xrs, D_MIN)
        ref, mix = _pair(calc, model, hkl, GPU_MIX_RADIAL_FP64)
        f_ref, f_mix = ref["g.f"], mix["g.f"]
        resolved = np.abs(f_ref) >= RESOLVED
        rel = np.abs(f_mix - f_ref)[resolved] / np.abs(f_ref[resolved])
        _u1_runs[case] = {"xrs": xrs, "hkl": hkl, "ref": ref, "mix": mix, "resolved": resolved, "rel": rel}
    return _u1_runs[case]


@pytest.mark.parametrize("case", U1_CASES)
def test_u1_temperature_factor(calc, sycl_warmup, case, report):
    r = u1(calc, case)
    hkl, resolved, rel = r["hkl"], r["resolved"], r["rel"]
    f_mix = r["mix"]["g.f"]
    d = _d(r["xrs"], hkl)
    under = ~resolved
    out = {
        "tolerance": U1_TOL,
        "reflections": int(len(hkl)),
        "finite": metrics.all_finite(*r["mix"].arrays.values()),
        "relative_error": metrics.summary(rel),
        "worst": metrics.worst(hkl[resolved], rel, n=5, d=d[resolved]),
        "below_fp32_range": int(under.sum()),
        "max_abs_f_mix_below_range": float(np.abs(f_mix[under]).max()) if under.any() else None,
        "smallest_resolved_abs_f_ref": float(np.abs(r["ref"]["g.f"][resolved]).min()),
    }
    report(out)
    assert out["finite"]
    assert rel.max() <= U1_TOL
    if under.any():
        assert np.abs(f_mix[under]).max() <= RESOLVED


def _kernel_source(source_dir: Path) -> str:
    text = (Path(source_dir) / ENGINE4).read_text()
    start = text.index("void calculateSF_sycl_rebuilt(")
    return text[start : text.index("}  // namespace engine4_sycl", start)]


@pytest.mark.parametrize("case", ("iso-B200", "aniso-B0.1-50-200"))
def test_u2_block_corners_and_no_pow_chain(calc, sycl_warmup, source_dir, case, report):
    """Spec 3.3 asks for the base value of an hkl block at its smallest |h|
    and pown instead of pow. The rebuilt kernel evaluates T per reflection
    with no block chain, so the requirement becomes: reflections on 8x8x8
    block corners, where a chain would extrapolate furthest, meet the U1 bound,
    and the kernel calls no pow."""
    r = u1(calc, case)
    corner = np.all(np.isin(np.mod(r["hkl"], 8), (0, 7)), axis=1)[r["resolved"]]
    rel = r["rel"][corner]
    pows = re.findall(r"\b(?:sycl::|std::)?pow\s*\(", _kernel_source(source_dir))
    report({"tolerance": U1_TOL, "corner_reflections": int(corner.sum()),
            "relative_error": metrics.summary(rel), "pow_calls_in_kernel": len(pows)})
    assert corner.sum() > 20  # at B = 200 A^2 only low-angle T is within the FP32 range
    assert rel.max() <= U1_TOL
    assert not pows


U3_ELEMENTS = ("H", "C", "O", "S", "Fe")
U3_TAAM_ATOMS = ("N", "CZ", "OH", "OXT", "HH")


def _interp_report(xrs, hkl, ref, tab, fp64, table):
    denom = np.sqrt(metrics.sum_f_squared(xrs, hkl, table))
    diff = np.abs(tab["g.f"] - fp64["g.f"])
    interp = diff / denom
    total = np.abs(tab["g.f"] - ref["g.f"]) / denom
    d = _d(xrs, hkl)
    return diff / np.abs(ref["g.f"]).max(), total, {
        "interpolation_over_column_scale": metrics.summary(diff / np.abs(ref["g.f"]).max()),
        "interpolation_e_h": metrics.summary(interp),
        "table_vs_cpu_e_h": metrics.summary(total),
        "radial_fp64_vs_cpu_e_h": metrics.summary(np.abs(fp64["g.f"] - ref["g.f"]) / denom),
        "worst_interpolation": metrics.worst(hkl, interp, n=3, d=d, inv_d=1 / d),
        "finite": metrics.all_finite(*tab.arrays.values(), *fp64.arrays.values()),
    }


def _three(calc, model, hkl):
    ops = _gradient_ops()
    dt = random_dtarget(len(hkl), models.SEED)
    return [calc.run(v, model, hkl, ops, {"dt": dt}) for v in (CPU_FP64, GPU_MIX, GPU_MIX_RADIAL_FP64)]


def _assert_u3(table, interp, total, out):
    """The 3e-7 of spec 3.1 bounds the table error against the scale of the
    column (|f| at the lowest angle); per reflection the table must meet the
    e(h) bounds of M-e."""
    assert out["finite"]
    if table == "xray":
        assert interp.max() <= U3_XRAY_TOL, out["interpolation_over_column_scale"]
    for stat, tol in E_TOL.items():
        assert out["table_vs_cpu_e_h"][stat] <= tol, (stat, out["table_vs_cpu_e_h"])


@pytest.mark.parametrize("table", ("xray", "electron"))
@pytest.mark.parametrize("element", U3_ELEMENTS)
def test_u3_radial_table_000_types(calc, sycl_warmup, element, table, report):
    xrs = structures.single_atom(SMALL_CELL, element)
    model = Model.of(f"U3-{element}-{table}", xrs, table, bank="empty")
    hkl = structures.miller_indices(xrs, D_MIN)
    ref, tab, fp64 = _three(calc, model, hkl)
    interp, total, out = _interp_report(model.xrs(), hkl, ref, tab, fp64, table)
    report({"tolerance": {"interpolation_xray_over_column_scale": U3_XRAY_TOL, "e_h": E_TOL}, **out})
    _assert_u3(table, interp, total, out)


def _tyrosine_b0():
    return structures.with_values(structures.tyrosine(), u_iso=0.0)


def _atom_name(label: str) -> str:
    m = re.match(r'pdb="(.{4})', label)
    return m.group(1).strip() if m else label


def _only(xrs, name):
    occ = {sc.label: float(_atom_name(sc.label) == name) for sc in xrs.scatterers()}
    assert sum(occ.values()) == 1, f"no single atom named {name}"
    return structures.with_values(xrs, occupancies=occ)


@pytest.mark.parametrize("table", ("xray", "electron"))
@pytest.mark.parametrize("atom", U3_TAAM_ATOMS)
def test_u3_radial_table_taam_types(calc, sycl_warmup, atom, table, report):
    """Tyrosine typed by TAAM, every occupancy 0 but one: the error of one
    TAAM type with its multipole columns (l = 1-4)."""
    base = _tyrosine_b0()
    model = Model.of(f"U3-tyr-{atom}-{table}", base, table, "matts", _only(base, atom))
    hkl = structures.miller_indices(base, D_MIN)
    ref, tab, fp64 = _three(calc, model, hkl)
    names = [_atom_name(sc.label) for sc in base.scatterers()]
    interp, total, out = _interp_report(model.xrs(), hkl, ref, tab, fp64, table)
    report({"atom": atom, "type": ref.info["types"][names.index(atom)],
            "tolerance": {"interpolation_xray_over_column_scale": U3_XRAY_TOL, "e_h": E_TOL}, **out})
    _assert_u3(table, interp, total, out)


BIG_EDGE = 100.0


def _low_angle_set(xrs, d_low: float, edge: float):
    """Every reflection with d >= d_low, plus three at d ~ 0.4 A so that the
    table spans a real 0.4 A data set."""
    far = int(edge / D_MIN) - 1
    return np.concatenate([structures.miller_indices(xrs, d_low),
                           [[far, 0, 0], [0, far, 0], [0, 0, far]]]).astype(np.int32)


@pytest.mark.parametrize("probe", ("N", "OXT", "molecule"))
def test_u3a_charged_type_at_low_angle_ed(calc, sycl_warmup, probe, report):
    """Spec 3.1 trap: f_e of a charged type diverges as 1/s^2, so the table
    must hold s^2 f_e. Tyrosine (a zwitterion) in a 100 A cell, ED, d >= 5 A:
    one charged atom alone, and the whole molecule, whose net charge is 0."""
    base = structures.in_big_cell(_tyrosine_b0(), BIG_EDGE)
    modified = base if probe == "molecule" else _only(base, probe)
    model = Model.of(f"U3a-{probe}-electron", base, "electron", "matts", modified)
    hkl = _low_angle_set(base, 5.0, BIG_EDGE)
    ref, tab, fp64 = _three(calc, model, hkl)
    xrs = model.xrs()
    d = _d(xrs, hkl)
    low = d >= 10.0
    rel = np.abs(tab["g.f"] - ref["g.f"]) / np.abs(ref["g.f"])
    # |F| s^2 at the lowest angle over |F| s^2 at d ~ 10 A: ~1 for a charged atom
    amp = np.abs(ref["g.f"])
    lowest, ten = np.argmax(d), np.argmin(np.abs(d - 10.0))
    interp, total, out = _interp_report(xrs, hkl, ref, tab, fp64, "electron")
    if probe != "molecule":
        # one atom: sqrt(sum_j |f_j|^2) is |F_ref| itself; the spherical-IAM
        # denominator of metrics.sum_f_squared is the neutral atom's, ~300x
        # too small at d = 100 A for a charged type
        out["table_vs_cpu_e_h"] = metrics.summary(rel)
    out.update({
        "probe": probe,
        "s2_f_lowest_over_s2_f_10A": float((amp[lowest] / d[lowest] ** 2) / (amp[ten] / d[ten] ** 2)),
        "abs_f_lowest_over_abs_f_10A": float(amp[lowest] / amp[ten]),
        "relative_error_d_ge_10A": metrics.summary(rel[low]),
        "worst_low_angle": metrics.worst(hkl[low], rel[low], n=3, d=d[low]),
    })
    report({"tolerance": {"relative_d_ge_10A": E_TOL["max"], "e_h": E_TOL}, **out})
    assert out["finite"]
    if probe != "molecule":
        assert out["abs_f_lowest_over_abs_f_10A"] > 5, "probe atom is not charged: the test does not test the trap"
    assert rel[low].max() <= E_TOL["max"]
    for stat, tol in E_TOL.items():
        assert out["table_vs_cpu_e_h"][stat] <= tol, (stat, out["table_vs_cpu_e_h"])


HUGE_EDGE = 5000.0
GRID = 4096  # default "radial grid"


@pytest.mark.parametrize("table", ("xray", "electron"))
@pytest.mark.parametrize("probe", ("C-000", "tyr-N"))
def test_u3b_first_grid_interval(calc, sycl_warmup, probe, table, report):
    """Spec 3.1 trap: the q = 0 row must be the limit at |h| -> 0. In a
    5000 A cell with the table spanning d_min = 0.4 A (one reflection at
    (12500, 0, 0); a far reflection on every axis would overflow Engine4's
    dense hkl binning, see test_e6 in set 5), reflections with |hkl| <= 3
    fall inside the first interval of the |h| grid."""
    if probe == "C-000":
        base = structures.single_atom((HUGE_EDGE,) * 3 + (90.0,) * 3, "C")
        model = Model.of(f"U3b-{probe}-{table}", base, table, bank="empty")
    else:
        base = structures.in_big_cell(_tyrosine_b0(), HUGE_EDGE)
        model = Model.of(f"U3b-{probe}-{table}", base, table, "matts", _only(base, "N"))
    r = np.arange(-6, 7)
    hkl = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    far = int(HUGE_EDGE / D_MIN)
    hkl = np.concatenate([hkl, [[far, 0, 0]]]).astype(np.int32)
    ref, tab, fp64 = _three(calc, model, hkl)
    xrs = model.xrs()
    inv_d = 1 / _d(xrs, hkl)
    dh = inv_d.max() / (GRID - 3)
    interval = np.floor(inv_d / dh).astype(int)
    rel = np.abs(tab["g.f"] - ref["g.f"]) / np.abs(ref["g.f"])
    by_interval = {int(i): metrics.summary(rel[interval == i]) for i in range(4) if (interval == i).any()}
    zero = np.all(hkl == 0, axis=1)
    out = {
        "grid_step_inv_A": float(dh),
        "relative_error_by_interval": by_interval,
        "reflection_000": {"cpu": [float(ref["g.f"][zero][0].real), float(ref["g.f"][zero][0].imag)],
                           "gpu_mix": [float(tab["g.f"][zero][0].real), float(tab["g.f"][zero][0].imag)]},
        "finite": metrics.all_finite(*tab.arrays.values()),
    }
    tol = U3_XRAY_TOL if table == "xray" else E_TOL["max"]
    report({"tolerance": tol, **out})
    assert out["finite"]
    assert (interval == 1).sum() > 0 and ((interval == 0) & ~zero).sum() > 10
    first = (interval == 0)
    assert rel[first].max() <= tol, by_interval


U4_CASES = {
    # cell, index box (None: the whole d_min sphere), random reflections
    "100A-sphere": ((100.0, 110.0, 120.0, 80.0, 95.0, 105.0), None),
    "5000A-diagonal": ((HUGE_EDGE,) * 3 + (90.0,) * 3, ((6900, 7300),) * 3),
    "5000A-axis": ((HUGE_EDGE,) * 3 + (90.0,) * 3, ((11800, 12300), (-1500, 1500), (-1500, 1500))),
}
U4_SITES = {"generic": (0.1234567891, 0.7654321987, 0.3141592653), "near-edges": (0.9999999, 0.5000001, 1e-7)}
INDEX_BINS = (0, 50, 200, 500, 2048, np.inf)


def _in_sphere(cell, hkl):
    from cctbx import uctbx

    dss = structures.d_star_sq(np.array(uctbx.unit_cell(cell).reciprocal_metrical_matrix()), hkl)
    return hkl[(dss > 0) & (dss <= D_MIN**-2)]


def _u4_indices(cell, box, seed):
    """Random reflections in the d_min sphere or in an index box, plus
    reflections on 8x8x8 block corners (each index = 0 or 7 mod 8). Engine4
    bins the bounding box of the whole set densely, so large indices come in
    boxes, not spread over the sphere."""
    from cctbx import uctbx

    rng = np.random.default_rng(seed)
    if box is None:
        hmax = np.array(uctbx.unit_cell(cell).max_miller_indices(D_MIN))
        box = [(-m, m) for m in hmax]
        random = structures.random_indices(cell, D_MIN, 20000, seed)
    else:
        random = _in_sphere(cell, np.stack([rng.integers(lo, hi + 1, 40000) for lo, hi in box], -1))[:20000]
    corners = np.stack([rng.integers(lo // 8, hi // 8 + 1, 16000) * 8 + rng.choice((0, 7), 16000) for lo, hi in box], -1)
    corners = corners[np.all([(corners[:, i] >= lo) & (corners[:, i] <= hi) for i, (lo, hi) in enumerate(box)], axis=0)]
    return np.unique(np.concatenate([random, _in_sphere(cell, corners)[:4000]]), axis=0).astype(np.int32)


@pytest.mark.parametrize("site", U4_SITES)
@pytest.mark.parametrize("case", U4_CASES)
def test_u4_phase_factor(calc, sycl_warmup, case, site, report):
    cell, box = U4_CASES[case]
    xrs = structures.single_atom(cell, "C", site=U4_SITES[site])
    model = Model.of(f"U4-{case}-{site}", xrs, bank="empty")
    hkl = _u4_indices(cell, box, models.SEED)
    ref, mix = _pair(calc, model, hkl, GPU_MIX, [{"op": "f_calc", "name": "g"}])
    phase = np.abs(np.angle(mix["g.f"] * np.conj(ref["g.f"])))
    size = np.abs(hkl).max(axis=1)
    on_edge = np.all(np.isin(np.mod(hkl, 8), (0, 7)), axis=1)
    bins = {}
    for lo, hi in zip(INDEX_BINS[:-1], INDEX_BINS[1:]):
        sel = (size >= lo) & (size < hi)
        if sel.any():
            bins[f"{lo}-{hi}"] = metrics.summary(phase[sel])
    out = {
        "tolerance_rad": U4_TOL,
        "reflections": int(len(hkl)),
        "max_index": int(size.max()),
        "min_of_max_index": int(size.min()),
        "phase_error_rad": metrics.summary(phase),
        "by_max_index": bins,
        "block_edges": metrics.summary(phase[on_edge]),
        "worst": metrics.worst(hkl, phase, n=5),
        "finite": metrics.all_finite(*mix.arrays.values()),
    }
    report(out)
    assert out["finite"]
    assert on_edge.sum() > 500
    assert phase.max() <= U4_TOL
    if case == "5000A-diagonal":
        assert np.abs(hkl).min() > 2048  # E6: every component beyond 2048


def _stress_structure():
    from cctbx import adptbx, crystal, xray
    from cctbx.array_family import flex

    symmetry = crystal.symmetry(unit_cell=SMALL_CELL, space_group_symbol="P 1")
    uc = symmetry.unit_cell()
    aniso = adptbx.u_cart_as_u_star(uc, structures.u_cart_with_b((0.1, 50.0, 200.0), models.SEED))
    atoms = (  # label, site, u, occupancy, fp, fdp
        ("C1", (0.1, 0.2, 0.3), 0.1 * structures.B_TO_U, 1.0, 0.0, 0.0),
        ("O1", (0.6, 0.15, 0.4), 200 * structures.B_TO_U, 1.0, 0.0, 0.0),
        ("N1", (0.3, 0.7, 0.8), aniso, 1.0, 0.0, 0.0),
        ("S1", (0.85, 0.55, 0.1), 10 * structures.B_TO_U, 1.0, 0.33, 0.56),
        ("Fe1", (0.45, 0.4, 0.62), 2 * structures.B_TO_U, 0.3, -1.1, 3.2),
        ("H1", (0.2, 0.9, 0.55), 50 * structures.B_TO_U, 0.0, 0.0, 0.0),
    )
    scatterers = flex.xray_scatterer()
    for label, site, u, occ, fp, fdp in atoms:
        scatterers.append(xray.scatterer(label=label, site=site, u=u, occupancy=occ,
                                         scattering_type=re.sub(r"\d", "", label), fp=fp, fdp=fdp))
    return xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)


SELECTIONS = ((True, True, True), (True, False, False), (False, True, False), (False, False, True))


@pytest.mark.parametrize("variant", (GPU_MIX, GPU_MIX_RADIAL_FP64), ids=lambda v: v.name)
@pytest.mark.parametrize("table", ("xray", "electron"))
@pytest.mark.parametrize("name", ("stress", "T0"))
def test_u5_no_nan_or_inf(calc, sycl_warmup, name, table, variant, report):
    """Extreme B (0.1-200 A^2, iso and aniso), occupancy 0, f'', reflection
    000, both Friedel mates at 0.4 A; F and every derivative subset."""
    if name == "stress":
        xrs = _stress_structure()
        model = Model.of(f"U5-stress-{table}", xrs, table, bank="empty")
    else:
        model = models.t0(table)
        xrs = model.xrs()
    hkl = np.concatenate([[[0, 0, 0]], structures.miller_indices(xrs, D_MIN, anomalous_flag=True)]).astype(np.int32)
    ops = [{"op": "f_calc", "name": "f"}]
    for sel in SELECTIONS:
        ops.append({"op": "gradients", "name": "g" + "".join("sao"[i] for i, s in enumerate(sel) if s),
                    "dtarget": "dt", "select": list(sel)})
    dt = random_dtarget(len(hkl), models.SEED)
    run = calc.run(variant, model, hkl, ops, {"dt": dt})
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in run.arrays.items() if not np.isfinite(v).all()}
    ref = calc.run(CPU_FP64, model, hkl, ops[:2], {"dt": dt})
    denom = metrics.sum_f_squared(xrs, hkl, model.table)
    report({"reflections": int(len(hkl)), "arrays": len(run.arrays), "non_finite": bad,
            "e_h_vs_cpu (informational)": metrics.summary(metrics.e_h(run["f.f"], ref["f.f"], denom))})
    assert not bad


PROMOTION_CONTROL = "double f(float x) { return x * 1.0; }\n"


def _syntax_check(build_dir: Path, source: Path) -> str:
    entries = json.loads((Path(build_dir) / "compile_commands.json").read_text())
    entry = next(e for e in entries if e["file"].endswith("HansenCoppens_SF_Engine4.cpp"))
    args = entry["arguments"] if "arguments" in entry else shlex.split(entry["command"])
    out = []
    skip = False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "-o":
            skip = True
            continue
        if a in ("-c", entry["file"]):
            continue
        out.append(a)
    cmd = out + ["-fsyntax-only", "-Wdouble-promotion", str(source)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=entry["directory"])
    assert proc.returncode == 0, proc.stderr[-4000:]
    return proc.stderr


def test_u6_no_double_promotion(build_dirs, source_dir, tmp_path, report):
    """-Wdouble-promotion over Engine4 (host and device pass, every template
    instantiation), checked to fire on a control file first."""
    control = tmp_path / "control.cpp"
    control.write_text(PROMOTION_CONTROL)
    control_warnings = _syntax_check(build_dirs["test"], control).count("[-Wdouble-promotion]")
    engine = Path(source_dir) / ENGINE4
    stderr = _syntax_check(build_dirs["test"], engine)
    text = engine.read_text().splitlines()
    first = next(i for i, l in enumerate(text, 1) if "GPU-MIX (R = float)" in l)
    last = next(i for i, l in enumerate(text, 1) if i > first and "}  // namespace engine4_sycl" in l)
    lines = [int(m.group(1)) for m in re.finditer(r"HansenCoppens_SF_Engine4\.cpp:(\d+):\d+: warning: [^\n]*\[-Wdouble-promotion\]", stderr)]
    in_mix = sorted({n for n in lines if first <= n <= last})
    report({"control_warnings": control_warnings, "gpu_mix_lines": [first, last],
            "warnings_in_gpu_mix_code": in_mix, "warnings_elsewhere_in_engine4": len([n for n in lines if not first <= n <= last])})
    assert control_warnings > 0, "-Wdouble-promotion did not fire on the control file"
    assert not in_mix


PTX_SCRIPT = """
import sys
sys.path.insert(0, {tests!r})
import models, pydiscamb
from cctbx.array_family import flex
w = pydiscamb.DiscambWrapper(models.t0("xray").xrs(), method=pydiscamb.FCalcMethod.TAAM,
                             engine="CPU_v4", algorithm="macromol", precision="mixed")
w.set_indices(flex.miller_index([(1, 2, 3), (2, 3, 4)]))
w.f_calc()
"""
LABEL = re.compile(r"^(\$L__BB\d+_\d+):")
BRANCH = re.compile(r"^(?:@!?%p\d+\s+)?bra(?:\.uni)?\s+(\$L__BB\d+_\d+);")
# FP64 that the design keeps inside loops: widening FP32 tile and gradient
# sums, adding them to the FP64 accumulators, FP64 atomics
ALLOWED_IN_LOOPS = re.compile(r"^(cvt\.f64\.f32|add\.rn\.f64|atom\.[\w.]*add\.f64)$")


def ptx_kernels(ptx: str) -> dict:
    kernels = {}
    for m in re.finditer(r"^\.(?:weak|visible) \.entry (\S+)\(", ptx, re.M):
        if m.group(1).endswith("_with_offset"):
            continue
        start = ptx.index("\n{", m.end())
        kernels[m.group(1)] = [l.strip() for l in ptx[start : ptx.index("\n}", start)].splitlines()]
    return kernels


def fp64_profile(lines) -> dict:
    """FP64 instructions of a kernel, split into those outside every loop and
    those inside one (loops = backward branches of the PTX)."""
    labels = {m.group(1): i for i, l in enumerate(lines) for m in [LABEL.match(l)] if m}
    loops = [(labels[m.group(1)], i) for i, l in enumerate(lines)
             for m in [BRANCH.match(l)] if m and labels.get(m.group(1), len(lines)) < i]
    outside, inside, calls = Counter(), Counter(), []
    for i, l in enumerate(lines):
        if not l or l.startswith(("//", ".", "{", "}", "$")):
            continue
        op = l.split()[1] if l.startswith("@") else l.split()[0]
        if op.startswith("call"):
            calls.append(l)
        if "f64" in op:
            (inside if any(a <= i <= b for a, b in loops) else outside)[op] += 1
    return {"loops": len(loops), "outside_loops": dict(outside), "inside_loops": dict(inside),
            "total": sum(outside.values()) + sum(inside.values()), "calls": calls,
            "unintended_in_loops": {op: n for op, n in inside.items() if not ALLOWED_IN_LOOPS.match(op)}}


def test_u6_ptx_of_gpu_mix_kernel(run_in_env, backend, tmp_path, report):
    if backend != "cuda":
        pytest.skip("PTX inspection needs the CUDA backend")
    run_in_env(PTX_SCRIPT.format(tests=str(Path(__file__).parent)), extra_env={"SYCL_DUMP_IMAGES": "1"}, cwd=tmp_path)
    images = sorted(tmp_path.glob("*.bin"))
    assert images, "SYCL_DUMP_IMAGES wrote no device image"
    ptx = ""
    for image in images:
        ptx += subprocess.run(["cuobjdump", "-ptx", str(image)], capture_output=True, text=True).stdout
    kernels = ptx_kernels(ptx)
    names = {"GPU-MIX": "Engine4RebuiltKernelIfLb1E", "GPU-MIX radial fp64": "Engine4RebuiltKernelIfLb0E",
             "intermediate": "Engine4RebuiltKernelIdLb1E", "GPU-FP64": "calculateSF_sycl_fp64"}
    profiles = {}
    for label, key in names.items():
        found = [k for k in kernels if key in k]
        assert found, f"no {label} kernel ({key}) in the PTX"
        profiles[label] = fp64_profile(kernels[found[0]])
    mix = profiles["GPU-MIX"]
    report({"images": [p.name for p in images], "fp64": {k: {f: v[f] for f in ("total", "inside_loops", "unintended_in_loops")}
                                                         for k, v in profiles.items()},
            "gpu_mix_calls": mix["calls"]})
    assert not mix["calls"], "GPU-MIX kernel calls functions (__mulsc3, trig slow path?)"
    assert not mix["unintended_in_loops"], mix["unintended_in_loops"]
    # the check discriminates: the intermediate (FP64) kernel fails it
    assert profiles["intermediate"]["unintended_in_loops"]


def test_u6_kernel_source_checklist(source_dir, report):
    """No double-returning helpers and no std::complex in the GPU-MIX kernel body."""
    src = _kernel_source(source_dir)
    start = src.index("cgh.parallel_for<Engine4RebuiltKernel")
    body = src[start : src.index("sycl::host_accessor", start)]
    found = {name: len(re.findall(name, body)) for name in ("densityNormalizedSycl", "polynomialSycl", r"std::complex")}
    report({"occurrences_in_kernel_body": found})
    assert not any(found.values()), found
