"""Set 5 = step 6 of the test plan (optimal plan): the parts that apply to the
current GPU-FP64 engine (O1, E1, E2, E3, E5; all 11 space groups;
d_min 2, 1 and 0.5 A). Each compares GPU-FP64 with CPU-FP64 under the step 2
bound, except O1, which uses its own spec threshold.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import metrics
import models
import structures
from compare import assert_port_ok, gpu_vs_cpu
from sf import GPU_FP64, Model

pytestmark = pytest.mark.sycl

FRIEDEL_TOL = 1e-6  # spec 9, O1


def _sg_id(sg: str) -> str:
    return sg.replace(" ", "").replace(":", "")


@pytest.mark.parametrize("table", ("xray", "electron"))
@pytest.mark.parametrize("sg", structures.SPACE_GROUPS, ids=_sg_id)
def test_all_space_groups(calc, sycl_warmup, sg, table, report):
    model = Model.of(f"tyr-{_sg_id(sg)}-{table}", models.tyrosine_in_group(sg), table)
    hkl = structures.miller_indices(model.xrs(), models.M3_D_MIN)
    r = gpu_vs_cpu(calc, model, hkl)["report"]
    report(r)
    assert_port_ok(r)


RESOLUTION_MODELS = {
    "tyr-P61": lambda table: models.m3_tyrosine("P 61", table),
    "rnd-F23": lambda table: models.m3_random("F 2 3", table),
}


@pytest.mark.parametrize("d_min", (2.0, 1.0, 0.5))
@pytest.mark.parametrize("name", RESOLUTION_MODELS)
def test_resolutions(calc, sycl_warmup, name, d_min, report):
    model = RESOLUTION_MODELS[name]("xray")
    hkl = structures.miller_indices(model.xrs(), d_min)
    r = gpu_vs_cpu(calc, model, hkl)["report"]
    report(r)
    assert_port_ok(r)


FRIEDEL_MODELS = {
    "T0-xray": lambda: models.t0("xray"),
    "T0-electron": lambda: models.t0("electron"),
    "tyr-P61": lambda: models.m3_tyrosine("P 61"),
    "tyr-F23": lambda: models.m3_tyrosine("F 2 3"),
}


@pytest.mark.parametrize("name", FRIEDEL_MODELS)
def test_o1_friedel_consistency(calc, sycl_warmup, name, report):
    model = FRIEDEL_MODELS[name]()
    xrs = model.xrs()
    hkl = structures.miller_indices(xrs, models.M3_D_MIN)
    both = np.concatenate([hkl, -hkl])
    f = calc.run(GPU_FP64, model, both, [{"op": "f_calc", "name": "f"}])["f.f"]
    n = len(hkl)
    denom = metrics.sum_f_squared(xrs, hkl, model.table)
    dev = np.abs(f[n:] - np.conj(f[:n])) / np.sqrt(denom)
    report({"tolerance": FRIEDEL_TOL, "pairs": n, "deviation": metrics.summary(dev)})
    assert dev.max() <= FRIEDEL_TOL


def _big_cell_tyrosine(edge: float):
    from cctbx import crystal, xray
    from cctbx.array_family import flex

    mol = structures.extend_adps(structures.tyrosine(), models.SEED)
    symmetry = crystal.symmetry(unit_cell=(edge, edge, edge, 90, 90, 90), space_group_symbol="P 1")
    cart = np.array(mol.sites_cart())
    cart += edge / 2 - cart.mean(axis=0)
    scatterers = flex.xray_scatterer()
    for sc, site in zip(mol.scatterers(), cart):
        u = sc.u_iso if sc.flags.use_u_iso() else structures.u_star_in_cell(mol, sc, symmetry.unit_cell())
        scatterers.append(
            xray.scatterer(label=sc.label, site=symmetry.unit_cell().fractionalize(tuple(site)),
                           u=u, occupancy=sc.occupancy, scattering_type=sc.scattering_type)
        )
    return xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)


@pytest.mark.parametrize("table", ("electron", "xray"))
def test_e1_reflection_000_and_low_angle(calc, sycl_warmup, table, report):
    """Tyrosine in a 200 A P1 cell: reflection 000 and every reflection from
    d_max = 200 A down to 10 A (ED small-s range of spec 3.2 and 8)."""
    model = Model.of(f"tyr-200A-{table}", _big_cell_tyrosine(200.0), table)
    hkl = np.concatenate([[[0, 0, 0]], structures.miller_indices(model.xrs(), 10.0)])
    c = gpu_vs_cpu(calc, model, hkl)
    r = c["report"]
    r["f000"] = {"cpu": complex(c["ref"]["g.f"][0]), "gpu": complex(c["test"]["g.f"][0])}
    report({**r, "f000": {k: [v.real, v.imag] for k, v in r["f000"].items()}})
    assert_port_ok(r)


def test_e2_single_reflection(calc, sycl_warmup, report):
    model = models.t0("xray")
    out = {}
    for h in ((1, 2, 3), (-7, 0, 5), (0, 0, 1)):
        r = gpu_vs_cpu(calc, model, [h])["report"]
        out[str(h)] = r
        assert_port_ok(r)
    report(out)


def test_e2_negative_and_extreme_indices(calc, sycl_warmup, report):
    """T0 at 0.4 A: all eight sign combinations of every index, so the set
    reaches the extreme indices of the sphere in every octant."""
    model = models.t0("xray")
    hkl = structures.miller_indices(model.xrs(), models.T0_D_MIN)
    signs = np.array(list(itertools.product((1, -1), repeat=3)))
    rng = np.random.default_rng(models.SEED)
    full = np.unique(np.concatenate([hkl * s for s in signs]), axis=0)
    extreme = full[np.argsort(np.abs(full).max(axis=1))[-2000:]]
    sample = np.unique(np.concatenate([extreme, full[rng.choice(len(full), 20000, replace=False)]]), axis=0)
    r = gpu_vs_cpu(calc, model, sample)["report"]
    r["max_index"] = int(np.abs(sample).max())
    report(r)
    assert_port_ok(r)


@pytest.mark.parametrize("end", (7, 8, 15, 16, 17))
def test_e3_index_sets_ending_on_block_boundaries(calc, sycl_warmup, end, report):
    """Engine4 groups reflections in 8x8x8 index blocks; boxes ending just
    before, on and after a block edge."""
    model = models.m3_tyrosine("P 61")
    r_ = np.arange(-end, end + 1)
    box = np.stack(np.meshgrid(r_, r_, np.arange(0, end + 1), indexing="ij"), -1).reshape(-1, 3)
    box = box[np.abs(box).sum(axis=1) > 0]
    r = gpu_vs_cpu(calc, model, box)["report"]
    report(r)
    assert_port_ok(r)


def test_e5_extreme_b_at_high_resolution_in_small_cell(calc, sycl_warmup, report):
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
    r = gpu_vs_cpu(calc, model, hkl)["report"]
    report(r)
    assert_port_ok(r)


def test_e5_extreme_b_t0_xray(calc, sycl_warmup, report):
    model = models.t0("xray")
    r = gpu_vs_cpu(calc, model, structures.miller_indices(model.xrs(), models.T0_D_MIN))["report"]
    report(r)
    assert_port_ok(r)
