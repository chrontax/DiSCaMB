"""Accuracy metrics of the test plan (spec sections 6 and 7)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

U_FP64 = 2.0**-53
U_FP32 = 2.0**-24

GRADIENT_GROUPS = ("site", "u_iso", "u_aniso", "occ")
CONSTRAINED = 1e-9
# practical experimental limit (A): the per-reflection criteria hold for
# d <= PRACTICAL_D_MAX, beyond it results are reported only
PRACTICAL_D_MAX = 50.0


def sum_f_squared(xrs, hkl: np.ndarray, table: str, grid_points: int = 4096) -> np.ndarray:
    """Sum_j |f_j(h)|^2 o_j^2 |T_j(h)|^2 over every atom of the unit cell, the
    denominator of e(h) (spec 6). f_j is the spherical form factor of the
    structure's table plus f' + i f''; enough for the scale, which is all the
    metric needs. Isotropic atoms are summed on a 1/d^2 grid and interpolated,
    anisotropic atoms are summed per reflection."""
    from cctbx.array_family import flex

    p1 = xrs.expand_to_p1()
    gaussians = p1.scattering_type_registry(table=table).as_type_gaussian_dict()
    hkl = np.asarray(hkl, dtype=float)
    idx = flex.miller_index([tuple(map(int, h)) for h in hkl])
    d_star_sq = np.array(p1.unit_cell().d_star_sq(idx))
    grid = np.linspace(0.0, d_star_sq.max() * (1 + 1e-9), grid_points)
    form = {t: np.array(g.at_d_star_sq(flex.double(grid))) for t, g in gaussians.items()}

    iso_on_grid = np.zeros_like(grid)
    total = np.zeros(len(hkl))
    four_pi_sq = 4 * np.pi**2
    for sc in p1.scatterers():
        f_sq = (form[sc.scattering_type] + sc.fp) ** 2 + sc.fdp**2
        weight = sc.occupancy**2
        if sc.flags.use_u_aniso():
            u = sc.u_star
            quad = (
                hkl[:, 0] ** 2 * u[0]
                + hkl[:, 1] ** 2 * u[1]
                + hkl[:, 2] ** 2 * u[2]
                + 2 * hkl[:, 0] * hkl[:, 1] * u[3]
                + 2 * hkl[:, 0] * hkl[:, 2] * u[4]
                + 2 * hkl[:, 1] * hkl[:, 2] * u[5]
            )
            total += weight * np.interp(d_star_sq, grid, f_sq) * np.exp(-four_pi_sq * quad)
        else:
            iso_on_grid += weight * f_sq * np.exp(-four_pi_sq * sc.u_iso * grid)
    return total + np.interp(d_star_sq, grid, iso_on_grid)


def e_h(f_test: np.ndarray, f_ref: np.ndarray, sum_f_sq: np.ndarray) -> np.ndarray:
    return np.abs(f_test - f_ref) / np.sqrt(sum_f_sq)


def rel_l2(test: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(test - ref) / np.linalg.norm(ref))


def summary(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=float).ravel()
    return {
        "n": int(values.size),
        "median": float(np.median(values)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def worst(hkl: np.ndarray, values: np.ndarray, n: int = 20, **columns) -> list:
    order = np.argsort(values)[::-1][:n]
    rows = []
    for i in order:
        row = {"hkl": [int(x) for x in hkl[i]], "value": float(values[i])}
        for name, column in columns.items():
            row[name] = column[i].item() if hasattr(column[i], "item") else column[i]
        rows.append(row)
    return rows


def gradient_groups(g: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Split worker gradients into parameter groups (spec 7.3, by type)."""
    sizes = g["adp_sizes"]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    iso = np.concatenate([g["adp"][s : s + 1] for s, n in zip(starts, sizes) if n == 1] or [np.zeros(0)])
    aniso = np.concatenate([g["adp"][s : s + 6] for s, n in zip(starts, sizes) if n == 6] or [np.zeros(0)])
    return {
        "site": np.asarray(g["site"]).ravel(),
        "u_iso": iso,
        "u_aniso": aniso,
        "occ": np.asarray(g["occ"]).ravel(),
    }


def special_position_mask(adp_sizes: np.ndarray, special: Sequence[int]) -> Dict[str, np.ndarray]:
    """Per gradient group, True for the components of atoms on special positions."""
    special = set(int(i) for i in special)
    on = [i in special for i in range(len(adp_sizes))]
    return {
        "site": np.repeat(on, 3),
        "u_iso": np.array([s for s, n in zip(on, adp_sizes) if n == 1], dtype=bool),
        "u_aniso": np.repeat([s for s, n in zip(on, adp_sizes) if n == 6], 6).astype(bool),
        "occ": np.zeros(len(on), dtype=bool),
    }


def free_components(scale: np.ndarray, special: Optional[np.ndarray]) -> np.ndarray:
    """False where site symmetry fixes a component: on a special position and
    with a zero (up to rounding) scale."""
    if special is None or not special.any():
        return np.ones(scale.size, dtype=bool)
    return ~special | (scale > CONSTRAINED * scale.max())


def atom_classes(xrs) -> list:
    """Per atom: label, element, B (from U_eq for anisotropic atoms),
    occupancy, and the element and B classes of spec 7.3."""
    from cctbx import adptbx

    uc = xrs.unit_cell()
    out = []
    for sc in xrs.scatterers():
        el = sc.scattering_type
        u = adptbx.u_star_as_u_iso(uc, sc.u_star) if sc.flags.use_u_aniso() else sc.u_iso
        b = float(adptbx.u_as_b(u))
        out.append({
            "label": sc.label,
            "element": el,
            "element_class": "H" if el in ("H", "D") else "C/N/O" if el in ("C", "N", "O")
            else "S/P" if el in ("S", "P") else "heavy",
            "b": b,
            "b_class": "B<2" if b < 2 else "B>50" if b > 50 else "2<=B<=50",
            "occupancy": float(sc.occupancy),
        })
    return out


def r_g(test: np.ndarray, ref: np.ndarray) -> float:
    norm = np.linalg.norm(ref)
    return float(np.linalg.norm(test - ref) / norm) if norm else float(np.linalg.norm(test))


def max_ratio(test: np.ndarray, ref: np.ndarray) -> float:
    scale = np.abs(ref).max()
    diff = np.abs(test - ref).max()
    return float(diff / scale) if scale else float(diff)


def gradient_report(
    test: Dict[str, np.ndarray],
    ref: Dict[str, np.ndarray],
    sumsq: Optional[Dict[str, np.ndarray]] = None,
    u: float = U_FP64,
    special: Sequence[int] = (),
) -> dict:
    """r_g and max|dg|/max|g| globally and per group; delta'_i (spec 7.2) when
    the sum_k t_ki^2 estimate is given."""
    t, r = gradient_groups(test), gradient_groups(ref)
    out = {"all": {"r_g": r_g(np.concatenate(list(t.values())), np.concatenate(list(r.values())))}}
    s = gradient_groups(sumsq) if sumsq is not None else None
    fixed = special_position_mask(ref["adp_sizes"], special)
    for name in GRADIENT_GROUPS:
        if r[name].size == 0:
            continue
        diff = np.abs(t[name] - r[name])
        entry = {
            "n": int(r[name].size),
            "r_g": r_g(t[name], r[name]),
            "max_dg_over_max_g": max_ratio(t[name], r[name]),
        }
        if s is not None:
            scale = np.sqrt(s[name])
            free = free_components(scale, fixed[name])
            entry["delta_prime"] = summary(diff[free] / (u * scale[free]))
            entry["delta_prime"]["constrained_skipped"] = int((~free).sum())
        out[name] = entry
    allt = np.concatenate(list(t.values()))
    allr = np.concatenate(list(r.values()))
    out["all"]["max_dg_over_max_g"] = max_ratio(allt, allr)
    return out


def all_finite(*arrays) -> bool:
    return all(np.isfinite(np.asarray(a)).all() for a in arrays)


def ls_dtarget(f: np.ndarray, fobs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """dT/dA + i dT/dB of T = sum w (|Fobs| - |F|)^2 (spec 5.2, scale k = 1)."""
    amp = np.abs(f)
    phase = np.divide(f, amp, out=np.zeros_like(f), where=amp > 0)
    return -2 * weights * (fobs - amp) * phase


class Reflections:
    """Per-reflection classes and bins of spec section 8 for one index set."""

    def __init__(self, xrs, hkl: np.ndarray, n_bins: int = 20):
        from cctbx import miller
        from cctbx.array_family import flex

        self.hkl = np.asarray(hkl)
        indices = flex.miller_index([tuple(map(int, h)) for h in self.hkl])
        ms = miller.set(xrs.crystal_symmetry(), indices, anomalous_flag=True)
        self.d = np.array(ms.d_spacings().data())
        self.centric = np.array(ms.centric_flags().data(), dtype=bool)
        self.epsilon = np.array(ms.epsilons().data(), dtype=int)
        self.absent = np.array(ms.sys_absent_flags().data(), dtype=bool)
        self.beyond_limit = self.d > PRACTICAL_D_MAX
        d_star_cubed = self.d**-3.0
        order = np.argsort(d_star_cubed)
        n_bins = max(1, min(n_bins, len(order) // 50))
        self.resolution_bin = np.empty(len(order), dtype=int)
        for b, chunk in enumerate(np.array_split(order, n_bins)):
            self.resolution_bin[chunk] = b
        self.n_bins = n_bins

    def special_bins(self) -> dict:
        return {
            "10A<d<=50A": (self.d > 10) & ~self.beyond_limit,
            "d>50A": self.beyond_limit,
            "d<0.6A": self.d < 0.6,
        }

    def mean_amplitude_per_bin(self, f: np.ndarray) -> np.ndarray:
        amp = np.abs(f)
        means = np.array([amp[self.resolution_bin == b].mean() for b in range(self.n_bins)])
        return means[self.resolution_bin]

    def normalized_e(self, f: np.ndarray) -> np.ndarray:
        """E = |F| / sqrt(eps <|F|^2/eps>_bin) (appendix A.3)."""
        i_over_eps = np.abs(f) ** 2 / self.epsilon
        means = np.array([i_over_eps[self.resolution_bin == b].mean() for b in range(self.n_bins)])
        return np.abs(f) / np.sqrt(self.epsilon * means[self.resolution_bin])


E_BINS = (0.0, 0.3, 0.8, 1.5, 2.5, np.inf)


def synthetic_data(f_calc: np.ndarray, refl: Reflections, seed: int) -> dict:
    """Spec 5.1: |Fobs| = |Fcalc| + sigma N(0,1), sigma = 0.0125 max(|Fcalc|,
    0.1 <|F|>_bin), sigma_exp = 5e-4 max(...), weights 1/sigma^2."""
    floor = np.maximum(np.abs(f_calc), 0.1 * refl.mean_amplitude_per_bin(f_calc))
    sigma = 0.0125 * floor
    rng = np.random.default_rng(seed)
    fobs = np.abs(f_calc) + sigma * rng.standard_normal(f_calc.size)
    return {
        "fobs": fobs,
        "sigma": sigma,
        "sigma_exp": 5e-4 * floor,
        "weights": 1.0 / sigma**2,
        "seed": seed,
    }
