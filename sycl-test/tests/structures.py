"""Test structures of the mixed-precision test plan.

Everything here is deterministic for a given seed. Structures travel to the
workload processes as JSON payloads (``to_payload`` / ``from_payload``) so the
test process and the workers rebuild exactly the same ``xray.structure``.
Parameters are changed after TAAM typing: a worker types the base structure
and then applies the modified one with ``update_structure``.
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

# T0: the tyrosine of pyDiSCaMB tests/conftest.py.
TYROSINE_PDB = """\
CRYST1   16.170   14.591   15.187  90.00  90.00  90.00 P 1
ATOM      1  N   TYR A   4       8.357   9.217   8.801  1.00 10.55           N
ATOM      2  CA  TYR A   4       9.150   8.055   9.050  1.00 10.24           C
ATOM      3  C   TYR A   4      10.419   8.399   9.804  1.00  9.86           C
ATOM      4  O   TYR A   4      10.726   9.591  10.050  1.00 11.39           O
ATOM      5  CB  TYR A   4       9.496   7.352   7.737  1.00 30.00           C
ATOM      6  CG  TYR A   4       8.296   6.791   7.006  1.00 30.00           C
ATOM      7  CD1 TYR A   4       7.820   5.517   7.293  1.00 30.00           C
ATOM      8  CD2 TYR A   4       7.642   7.534   6.034  1.00 30.00           C
ATOM      9  CE1 TYR A   4       6.724   5.000   6.628  1.00 30.00           C
ATOM     10  CE2 TYR A   4       6.545   7.024   5.364  1.00 30.00           C
ATOM     11  CZ  TYR A   4       6.091   5.758   5.665  1.00 30.00           C
ATOM     12  OH  TYR A   4       5.000   5.244   5.000  1.00 30.00           O
ATOM     13  OXT TYR A   4      11.170   7.502  10.187  1.00  9.86           O
ATOM     14  H1  TYR A   4       8.254   9.323   7.923  1.00 10.55           H
ATOM     15  H2  TYR A   4       7.560   9.120   9.184  1.00 10.55           H
ATOM     16  H3  TYR A   4       8.764   9.932   9.140  1.00 10.55           H
ATOM     17  HA  TYR A   4       8.637   7.441   9.599  1.00 10.24           H
ATOM     18  HB2 TYR A   4       9.929   7.989   7.148  1.00 30.00           H
ATOM     19  HB3 TYR A   4      10.097   6.615   7.928  1.00 30.00           H
ATOM     20  HD1 TYR A   4       8.245   5.005   7.942  1.00 30.00           H
ATOM     21  HD2 TYR A   4       7.946   8.389   5.830  1.00 30.00           H
ATOM     22  HE1 TYR A   4       6.415   4.146   6.829  1.00 30.00           H
ATOM     23  HE2 TYR A   4       6.116   7.532   4.714  1.00 30.00           H
ATOM     24  HH  TYR A   4       4.712   5.804   4.444  1.00 30.00           H
END
"""

SPACE_GROUPS = (
    "P 1",
    "P 1 21 1",
    "C 1 2 1",
    "P 21 21 21",
    "P 41",
    "I 4",
    "P 31",
    "R 3 :H",
    "P 61",
    "P 21 3",
    "F 2 3",
)

LIGHT_ELEMENTS = ("C", "N", "O", "S", "P", "Fe")

B_TO_U = 1.0 / (8.0 * np.pi**2)




def to_payload(xrs) -> dict:
    scatterers = []
    for sc in xrs.scatterers():
        aniso = bool(sc.flags.use_u_aniso())
        scatterers.append(
            {
                "label": sc.label,
                "type": sc.scattering_type,
                "site": list(sc.site),
                "occupancy": sc.occupancy,
                "u": list(sc.u_star) if aniso else sc.u_iso,
                "fp": sc.fp,
                "fdp": sc.fdp,
            }
        )
    return {
        "unit_cell": list(xrs.unit_cell().parameters()),
        "hall": xrs.space_group_info().type().hall_symbol(),
        "scatterers": scatterers,
    }


def from_payload(payload: dict, table: str):
    from cctbx import crystal, xray
    from cctbx.array_family import flex

    symmetry = crystal.symmetry(
        unit_cell=payload["unit_cell"],
        space_group_symbol="Hall: " + payload["hall"],
    )
    scatterers = flex.xray_scatterer()
    for s in payload["scatterers"]:
        u = tuple(s["u"]) if isinstance(s["u"], list) else s["u"]
        scatterers.append(
            xray.scatterer(
                label=s["label"],
                site=tuple(s["site"]),
                u=u,
                occupancy=s["occupancy"],
                scattering_type=s["type"],
                fp=s["fp"],
                fdp=s["fdp"],
            )
        )
    xrs = xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)
    xrs.scattering_type_registry(table=table)
    return xrs




def tyrosine():
    import iotbx.pdb

    return iotbx.pdb.input(
        source_info=None, lines=TYROSINE_PDB.splitlines()
    ).xray_structure_simple()


def from_pdb(path: Path):
    import iotbx.pdb

    return iotbx.pdb.input(file_name=str(path)).xray_structure_simple()


def expand_to_p1(xrs):
    """P1 expansion with unique labels (copies get a ``#<op>`` suffix)."""
    p1 = xrs.expand_to_p1(sites_mod_positive=True)
    seen = {}
    for sc in p1.scatterers():
        n = seen.get(sc.label, 0)
        seen[sc.label] = n + 1
        if n:
            sc.label = f"{sc.label}#{n}"
    return p1




def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _u_cart(u_eq: float, ratio: float, rng: np.random.Generator) -> tuple:
    ev = np.array([1.0, rng.uniform(1.0, ratio), ratio])
    ev *= 3 * u_eq / ev.sum()
    q = _random_rotation(rng)
    u = q @ np.diag(ev) @ q.T
    return (u[0, 0], u[1, 1], u[2, 2], u[0, 1], u[0, 2], u[1, 2])


def extend_adps(
    xrs,
    seed: int,
    aniso_fraction: float = 0.3,
    max_ratio: float = 5.0,
    keep_anisotropy: bool = False,
):
    """Spec 10.2 ADP range: most B realistic (2-15 A^2), ~5% at 0.1-1 A^2 and
    ~5% at 50-200 A^2 (at least one atom each); a share of the atoms on general
    positions made anisotropic with eigenvalue ratio up to 1:max_ratio. With
    keep_anisotropy, anisotropic atoms stay anisotropic (their U scaled to the
    drawn B) and isotropic ones stay isotropic."""
    from cctbx import adptbx

    rng = np.random.default_rng(seed)
    xrs = xrs.deep_copy_scatterers()
    uc = xrs.unit_cell()
    special = set(xrs.special_position_indices())
    n = xrs.scatterers().size()
    order = rng.permutation(n)
    n_tail = max(1, round(0.05 * n))
    sharp, diffuse = set(order[:n_tail]), set(order[n_tail : 2 * n_tail])
    for i, sc in enumerate(xrs.scatterers()):
        if i in sharp:
            b = rng.uniform(0.1, 1.0)
        elif i in diffuse:
            b = rng.uniform(50.0, 200.0)
        else:
            b = rng.uniform(2.0, 15.0)
        if keep_anisotropy and sc.flags.use_u_aniso():
            scale = b * B_TO_U / adptbx.u_star_as_u_iso(uc, sc.u_star)
            sc.u_star = tuple(scale * x for x in sc.u_star)
            continue
        if keep_anisotropy:
            sc.u_iso = b * B_TO_U
            continue
        if i not in special and rng.random() < aniso_fraction:
            u_cart = _u_cart(b * B_TO_U, max_ratio, rng)
            sc.flags.set_use_u_iso(False)
            sc.flags.set_use_u_aniso(True)
            sc.u_star = adptbx.u_cart_as_u_star(uc, u_cart)
            sc.u_iso = 0
        else:
            sc.flags.set_use_u_aniso(False)
            sc.flags.set_use_u_iso(True)
            sc.u_iso = b * B_TO_U
            sc.u_star = (0, 0, 0, 0, 0, 0)
    return xrs


def u_star_in_cell(xrs, scatterer, unit_cell) -> tuple:
    from cctbx import adptbx

    u_cart = adptbx.u_star_as_u_cart(xrs.unit_cell(), scatterer.u_star)
    return adptbx.u_cart_as_u_star(unit_cell, u_cart)


def random_occupancies(xrs, seed: int, fraction: float = 0.3, low: float = 0.1):
    rng = np.random.default_rng(seed)
    xrs = xrs.deep_copy_scatterers()
    for sc in xrs.scatterers():
        if rng.random() < fraction:
            sc.occupancy = rng.uniform(low, 1.0)
    return xrs


def near_minimum(xrs, seed: int, site_rms: float = 0.03, adp_rel: float = 0.03, occ_shift: float = 0.02):
    """Spec 5.3 near-minimum state: sites moved by ~site_rms A (atoms on
    special positions stay), ADPs scaled by ~adp_rel, occupancies moved by up
    to occ_shift. ADP kinds are kept, so update_structure is safe."""
    from cctbx.array_family import flex

    rng = np.random.default_rng(seed)
    out = xrs.deep_copy_scatterers()
    n = out.scatterers().size()
    shift = rng.normal(0.0, site_rms / np.sqrt(3), (n, 3))
    shift[list(out.special_position_indices())] = 0.0
    sites = np.array(out.sites_cart()) + shift
    out.set_sites_cart(flex.vec3_double([tuple(x) for x in sites]))
    for sc in out.scatterers():
        scale = 1.0 + rng.normal(0.0, adp_rel)
        if sc.flags.use_u_aniso():
            sc.u_star = tuple(scale * u for u in sc.u_star)
        else:
            sc.u_iso *= scale
        sc.occupancy = float(np.clip(sc.occupancy + rng.uniform(-occ_shift, occ_shift), 0.05, 1.0))
    return out


def single_atom(cell, element: str = "C", site=(0.0, 0.0, 0.0), b: float = 0.0, u_cart=None,
                fp: float = 0.0, fdp: float = 0.0, occupancy: float = 1.0, label: Optional[str] = None):
    """One atom in a P1 cell, isotropic (B in A^2) or anisotropic (U_cart).
    At the origin its phase is 1 for every reflection (set 3 probes)."""
    from cctbx import adptbx, crystal, xray
    from cctbx.array_family import flex

    symmetry = crystal.symmetry(unit_cell=cell, space_group_symbol="P 1")
    u = adptbx.u_cart_as_u_star(symmetry.unit_cell(), tuple(u_cart)) if u_cart is not None else b * B_TO_U
    scatterers = flex.xray_scatterer(
        [xray.scatterer(label=label or f"{element}1", site=tuple(site), u=u, occupancy=occupancy,
                        scattering_type=element, fp=fp, fdp=fdp)]
    )
    return xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)


def u_cart_with_b(b_values: Sequence[float], seed: int) -> tuple:
    """U_cart with principal B values ``b_values`` along random axes."""
    q = _random_rotation(np.random.default_rng(seed))
    u = q @ np.diag(np.asarray(b_values) * B_TO_U) @ q.T
    return (u[0, 0], u[1, 1], u[2, 2], u[0, 1], u[0, 2], u[1, 2])


def in_big_cell(mol, edge: float):
    """The molecule ``mol`` centred in a cubic P1 cell of ``edge`` A, ADPs kept."""
    from cctbx import crystal, xray
    from cctbx.array_family import flex

    symmetry = crystal.symmetry(unit_cell=(edge, edge, edge, 90, 90, 90), space_group_symbol="P 1")
    cart = np.array(mol.sites_cart())
    cart += edge / 2 - cart.mean(axis=0)
    scatterers = flex.xray_scatterer()
    for sc, site in zip(mol.scatterers(), cart):
        u = sc.u_iso if sc.flags.use_u_iso() else u_star_in_cell(mol, sc, symmetry.unit_cell())
        scatterers.append(
            xray.scatterer(label=sc.label, site=symmetry.unit_cell().fractionalize(tuple(site)),
                           u=u, occupancy=sc.occupancy, scattering_type=sc.scattering_type,
                           fp=sc.fp, fdp=sc.fdp)
        )
    return xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)


def with_values(xrs, u_iso: Optional[float] = None, occupancies: Optional[dict] = None):
    """Copy of ``xrs`` with every ADP set isotropic ``u_iso`` and/or the
    occupancies of the labels in ``occupancies`` (others unchanged)."""
    xrs = xrs.deep_copy_scatterers()
    for sc in xrs.scatterers():
        if u_iso is not None:
            sc.flags.set_use_u_aniso(False)
            sc.flags.set_use_u_iso(True)
            sc.u_iso = u_iso
            sc.u_star = (0, 0, 0, 0, 0, 0)
        if occupancies is not None and sc.label in occupancies:
            sc.occupancy = occupancies[sc.label]
    return xrs


# f' and f'' at Cu K-alpha
CU_KA = {"S": (0.33, 0.56), "Fe": (-1.13, 3.20), "Zn": (-1.55, 0.68), "Se": (-0.88, 1.14)}


def _pdb_name(label: str) -> str:
    return label.split('"')[1][:4].strip() if label.startswith('pdb="') else label


def _min_image_distances(frac_a: np.ndarray, frac_b: np.ndarray, orth: np.ndarray) -> np.ndarray:
    """Distances between every point of a and of b in a P1 cell, minimum
    image over the 27 neighbouring cells (exact for cells that are not too
    oblique)."""
    delta = frac_a[:, None, :] - frac_b[None, :, :]
    delta -= np.round(delta)
    best = np.full(delta.shape[:2], np.inf)
    for shift in itertools.product((-1, 0, 1), repeat=3):
        best = np.minimum(best, np.linalg.norm((delta + shift) @ orth.T, axis=-1))
    return best


def _molecule_copies(mol, uc, placements, label_suffix: str = "_{}"):
    from cctbx import xray
    from cctbx.array_family import flex

    scatterers = flex.xray_scatterer()
    for n, frac in enumerate(placements):
        for sc, site in zip(mol.scatterers(), frac):
            scatterers.append(
                xray.scatterer(label=_pdb_name(sc.label) + label_suffix.format(n), site=tuple(site),
                               u=sc.u_iso, occupancy=sc.occupancy, scattering_type=sc.scattering_type)
            )
    return scatterers


def t1_iron_and_tyrosines(seed: int, n_tyrosines: int = 8, cell=(24.0, 25.0, 26.0, 90.0, 90.0, 90.0),
                          min_contact: float = 3.5):
    """T1 (spec 10.1): one Fe and about 200 C/H/N/O atoms. ``n_tyrosines``
    copies of tyrosine with random orientations and positions in P1, at
    least ``min_contact`` A apart (no false bonds), plus one Fe ion that far
    from every atom; f' and f'' of Cu K-alpha on Fe and on nothing else."""
    from cctbx import crystal, xray
    from cctbx.array_family import flex

    rng = np.random.default_rng(seed)
    mol = tyrosine()
    symmetry = crystal.symmetry(unit_cell=cell, space_group_symbol="P 1")
    uc = symmetry.unit_cell()
    orth = np.array(uc.orthogonalization_matrix()).reshape(3, 3)
    frac_of = np.linalg.inv(orth)
    cart = np.array(mol.sites_cart())
    cart -= cart.mean(axis=0)
    placed, all_frac = [], np.zeros((0, 3))
    for _ in range(n_tyrosines):
        for attempt in range(5000):
            frac = (cart @ _random_rotation(rng).T) @ frac_of.T + rng.random(3)
            if not len(all_frac) or _min_image_distances(frac, all_frac, orth).min() >= min_contact:
                break
        else:
            raise RuntimeError("could not place the tyrosines; enlarge the cell")
        placed.append(frac)
        all_frac = np.concatenate([all_frac, frac])
    for attempt in range(5000):
        fe = rng.random((1, 3))
        if _min_image_distances(fe, all_frac, orth).min() >= min_contact:
            break
    scatterers = _molecule_copies(mol, uc, placed)
    fp, fdp = CU_KA["Fe"]
    scatterers.append(xray.scatterer(label="FE1", site=tuple(fe[0]), u=0.15, scattering_type="Fe", fp=fp, fdp=fdp))
    xrs = xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)
    return extend_adps(xrs, seed + 1)


def t4_with_metals(xrs, seed: int, n_zn: int = 4, min_distance: float = 3.0):
    """T4 substitute (spec 10.1 asks for 10-20k atoms with Zn, Fe, Cu or Se;
    no such structure with hydrogens is at hand): ``xrs`` with every Met SD
    turned into Se (selenomethionine) and ``n_zn`` Zn ions at random sites at
    least ``min_distance`` A from every atom and symmetry copy; f' and f''
    of Cu K-alpha on Se and Zn."""
    out = xrs.deep_copy_scatterers()
    for sc in out.scatterers():
        if sc.scattering_type == "S" and " SD  MET" in sc.label:
            sc.scattering_type = "Se"
            sc.fp, sc.fdp = CU_KA["Se"]
    return add_ions(out, "Zn", n_zn, seed, min_distance, *CU_KA["Zn"])


def add_ions(xrs, element: str, n: int, seed: int, min_distance: float = 3.0, fp: float = 0.0, fdp: float = 0.0):
    """``xrs`` with ``n`` ``element`` ions at random sites at least
    ``min_distance`` A from every atom and every symmetry copy."""
    from cctbx import xray

    rng = np.random.default_rng(seed)
    out = xrs.deep_copy_scatterers()
    orth = np.array(out.unit_cell().orthogonalization_matrix()).reshape(3, 3)
    p1 = np.array(out.expand_to_p1(sites_mod_positive=True).sites_frac())
    ops = list(out.space_group())
    placed = []
    while len(placed) < n:
        site = rng.random(3)
        copies = np.array([np.array(op.r().as_double()).reshape(3, 3) @ site + np.array(op.t().as_double())
                           for op in ops]) % 1.0
        others = np.concatenate([p1, np.array(placed)]) if placed else p1
        if all(_min_image_distances(c[None, :], others, orth).min() >= min_distance for c in copies):
            placed.append(site)
    for k, site in enumerate(placed):
        out.add_scatterer(xray.scatterer(label=f"{element.upper()}{k + 1}", site=tuple(site), u=20 * B_TO_U,
                                         scattering_type=element, fp=fp, fdp=fdp))
    return out


def t7_long_cell(cell=(50.0, 50.0, 300.0, 90.0, 110.0, 90.0), clearance: float = 2.6, seed: int = 0,
                 n_atoms: int = 20000):
    """T7 (spec 10.1): about 20k atoms in a long monoclinic cell. Tyrosines
    in one orientation (principal axes along x, y, z) on a lattice whose
    spacing is their extent plus ``clearance`` A; the minimum contact between
    molecules, periodic images included, is checked afterwards."""
    from cctbx import crystal, xray
    from scipy.spatial import cKDTree

    mol, cart, extent = _aligned_tyrosine()
    symmetry = crystal.symmetry(unit_cell=cell, space_group_symbol="P 1")
    uc = symmetry.unit_cell()
    orth = np.array(uc.orthogonalization_matrix()).reshape(3, 3)
    sin_beta = np.sin(np.radians(cell[4]))
    # largest extent along a, then b, the smallest along the cell's height
    spacing = extent + clearance
    counts = [int(cell[0] // spacing[0]), int(cell[1] // spacing[1]), int(cell[2] * sin_beta // spacing[2])]
    counts[2] = min(counts[2], int(np.ceil(n_atoms / (len(cart) * counts[0] * counts[1]))))
    placed = _lattice(cart, orth, counts, int(np.prod(counts)))
    _check_clearance(placed, orth, clearance)
    scatterers = _molecule_copies(mol, uc, placed)
    return extend_adps(xray.structure(crystal_symmetry=symmetry, scatterers=scatterers), seed)


def _aligned_tyrosine():
    mol = tyrosine()
    cart = np.array(mol.sites_cart())
    cart -= cart.mean(axis=0)
    _, _, axes = np.linalg.svd(cart, full_matrices=False)
    cart = cart @ axes.T
    return mol, cart, cart.max(axis=0) - cart.min(axis=0)


def _lattice(cart, orth, counts, n_mol):
    frac_of = np.linalg.inv(orth)
    centres = [(np.array(ijk) + 0.5) / counts for ijk in itertools.product(*(range(n) for n in counts))]
    return [cart @ frac_of.T + c for c in centres[:n_mol]]


def _check_clearance(placed, orth, clearance):
    from scipy.spatial import cKDTree

    frac = np.concatenate(placed)
    n_mol = len(placed[0])
    shifts = list(itertools.product((-1, 0, 1), repeat=3))
    centre_image = shifts.index((0, 0, 0))
    tree = cKDTree(np.concatenate([frac + s for s in shifts]) @ orth.T)
    n_atoms = len(frac)
    for idx, neighbours in enumerate(tree.query_ball_point(frac @ orth.T, clearance)):
        for other in neighbours:
            image, atom = divmod(other, n_atoms)
            if image != centre_image or atom // n_mol != idx // n_mol:
                raise RuntimeError(f"atoms of different molecules closer than {clearance} A")


def dispersed_tyrosines(n_atoms: int, clearance: float = 2.6, seed: int = 0):
    """About ``n_atoms`` atoms of tyrosine copies on a near-cubic lattice in a
    P1 cell (the role of pyDiSCaMB's get_dispersed_tyrosines in spec PS3):
    one orientation, lattice spacing = extent + ``clearance`` A."""
    from cctbx import crystal, xray

    mol, cart, extent = _aligned_tyrosine()
    spacing = extent + clearance
    n_mol = max(1, round(n_atoms / len(cart)))
    side = n_mol ** (1 / 3) * np.prod(spacing) ** (1 / 3)
    counts = np.maximum(1, np.round(side / spacing)).astype(int)
    while np.prod(counts) < n_mol:
        counts[np.argmin(counts * spacing)] += 1
    cell = tuple(counts * spacing) + (90.0, 90.0, 90.0)
    symmetry = crystal.symmetry(unit_cell=cell, space_group_symbol="P 1")
    orth = np.array(symmetry.unit_cell().orthogonalization_matrix()).reshape(3, 3)
    placed = _lattice(cart, orth, counts, n_mol)
    scatterers = _molecule_copies(mol, symmetry.unit_cell(), placed)
    return extend_adps(xray.structure(crystal_symmetry=symmetry, scatterers=scatterers), seed)


def random_general(sg_symbol: str, n_atoms: int, seed: int, elements: Sequence[str] = ("C", "N", "O")):
    """Random structure with ``n_atoms`` atoms on general positions in the
    asymmetric unit, >= 1.5 A apart (no bonds: "000" types with the empty bank)."""
    from cctbx import sgtbx
    from cctbx.array_family import flex
    from cctbx.development import random_structure

    random.seed(seed)
    flex.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    return random_structure.xray_structure(
        space_group_info=sgtbx.space_group_info(sg_symbol),
        elements=[elements[i] for i in rng.integers(0, len(elements), n_atoms)],
        volume_per_atom=30,
        min_distance=1.5,
        general_positions_only=True,
        use_u_iso=True,
        random_u_iso=True,
        random_u_iso_scale=0.15,
    )


def anomalous(xrs, elements: Iterable[str] = ("S",), fp: float = 0.33, fdp: float = 0.56):
    xrs = xrs.deep_copy_scatterers()
    elements = set(elements)
    for sc in xrs.scatterers():
        if sc.scattering_type in elements:
            sc.fp = fp
            sc.fdp = fdp
    return xrs





def cell_params(sgi, edge: float) -> tuple:
    system = sgi.group().crystal_system()
    a, b, c = edge, 1.08 * edge, 1.17 * edge
    if system == "Triclinic":
        return (a, b, c, 82.0, 96.0, 104.0)
    if system == "Monoclinic":
        return (a, b, c, 90.0, 103.0, 90.0)
    if system == "Orthorhombic":
        return (a, b, c, 90.0, 90.0, 90.0)
    if system == "Tetragonal":
        return (a, a, c, 90.0, 90.0, 90.0)
    if system in ("Trigonal", "Hexagonal"):
        return (a, a, c, 90.0, 90.0, 120.0)
    if system == "Cubic":
        return (a, a, a, 90.0, 90.0, 90.0)
    raise ValueError(system)


def _min_contact(frac: np.ndarray, uc, sg) -> float:
    orth = np.array(uc.orthogonalization_matrix()).reshape(3, 3)
    base = frac @ orth.T
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    best = np.inf
    for k, op in enumerate(sg):
        r = np.array(op.r().as_double()).reshape(3, 3)
        t = np.array(op.t().as_double())
        copy = frac @ r.T + t
        copy -= np.floor(copy.mean(axis=0) - frac.mean(axis=0) + 0.5)
        for s in shifts:
            if k == 0 and not s.any():
                continue
            other = (copy + s) @ orth.T
            d = np.linalg.norm(base[:, None, :] - other[None, :, :], axis=-1).min()
            best = min(best, d)
    return best


def place_in_space_group(mol, sg_symbol: str, seed: int, min_contact: float = 3.5):
    """The molecule ``mol`` (any cell) in a cell of ``sg_symbol`` large enough
    that symmetry copies keep at least ``min_contact`` A away (no false bonds
    for TAAM typing). Labels, scattering types and ADPs are kept; anisotropic
    U_cart is carried over in the molecule's orientation."""
    from cctbx import adptbx, crystal, sgtbx, uctbx, xray
    from cctbx.array_family import flex

    rng = np.random.default_rng(seed)
    sgi = sgtbx.space_group_info(sg_symbol)
    sg = sgi.group()
    cart = np.array(mol.sites_cart())
    cart -= cart.mean(axis=0)
    radius = np.linalg.norm(cart, axis=1).max()
    span = 2 * radius + min_contact
    edge = max(span + 1.0, (span**3 * sg.order_z() * 0.6) ** (1 / 3))
    for attempt in range(400):
        if attempt and attempt % 25 == 0:
            edge *= 1.08
        uc = uctbx.unit_cell(cell_params(sgi, edge))
        rot = _random_rotation(rng)
        center = np.array(uc.orthogonalize(tuple(rng.random(3))))
        sites = cart @ rot.T + center
        frac = np.array(uc.fractionalize(flex.vec3_double(sites)))
        if _min_contact(frac, uc, sg) < min_contact:
            continue
        symmetry = crystal.symmetry(unit_cell=uc, space_group_info=sgi)
        scatterers = flex.xray_scatterer()
        for sc, site in zip(mol.scatterers(), frac):
            if sc.flags.use_u_aniso():
                u_cart = np.array(adptbx.u_star_as_u_cart(mol.unit_cell(), sc.u_star))
                m = np.array(
                    [
                        [u_cart[0], u_cart[3], u_cart[4]],
                        [u_cart[3], u_cart[1], u_cart[5]],
                        [u_cart[4], u_cart[5], u_cart[2]],
                    ]
                )
                m = rot @ m @ rot.T
                u = adptbx.u_cart_as_u_star(
                    uc, (m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2])
                )
            else:
                u = sc.u_iso
            scatterers.append(
                xray.scatterer(
                    label=sc.label,
                    site=tuple(site),
                    u=u,
                    occupancy=sc.occupancy,
                    scattering_type=sc.scattering_type,
                    fp=sc.fp,
                    fdp=sc.fdp,
                )
            )
        return xray.structure(crystal_symmetry=symmetry, scatterers=scatterers)
    raise RuntimeError(f"could not place the molecule in {sg_symbol}")


def random_with_special_positions(
    sg_symbol: str,
    n_atoms: int,
    seed: int,
    elements: Sequence[str] = LIGHT_ELEMENTS,
    min_distance: float = 2.6,
):
    """Random structure (cctbx random_structure) with at least one atom on a
    special position, elements Z <= 36 only. Atoms are >= min_distance apart so
    no bonds are perceived; with the empty databank all get "000" types."""
    from cctbx import sgtbx
    from cctbx.array_family import flex
    from cctbx.development import random_structure

    sgi = sgtbx.space_group_info(sg_symbol)
    for attempt in range(50):
        random.seed(seed + attempt)
        flex.set_random_seed(seed + attempt)
        rng = np.random.default_rng(seed + attempt)
        els = [elements[i] for i in rng.integers(0, len(elements), n_atoms)]
        xrs = random_structure.xray_structure(
            space_group_info=sgi,
            elements=els,
            volume_per_atom=40,
            min_distance=min_distance,
            general_positions_only=False,
            use_u_iso=True,
            random_u_iso=True,
            random_u_iso_scale=0.25,
            random_occupancy=True,
        )
        if xrs.special_position_indices().size() > 0:
            return xrs
    raise RuntimeError(f"no special positions in random {sg_symbol} structures")




def miller_indices(xrs, d_min: float, anomalous_flag: bool = False) -> np.ndarray:
    from cctbx import miller

    ms = miller.build_set(
        crystal_symmetry=xrs.crystal_symmetry(),
        anomalous_flag=anomalous_flag,
        d_min=d_min,
    )
    return np.array(ms.indices(), dtype=np.int32).reshape(-1, 3)


def random_indices(unit_cell, d_min: float, n: int, seed: int, d_max: float = np.inf) -> np.ndarray:
    """``n`` distinct random indices with d_min <= d <= d_max, drawn uniformly
    from the index box (so mostly at high resolution), without building the
    full set. For cells too large for ``miller.build_set``."""
    from cctbx import uctbx

    uc = uctbx.unit_cell(unit_cell)
    hmax = np.array(uc.max_miller_indices(d_min))
    g = np.array(uc.reciprocal_metrical_matrix())
    rng = np.random.default_rng(seed)
    found = np.zeros((0, 3), dtype=np.int64)
    while len(found) < n:
        h = rng.integers(-hmax, hmax + 1, size=(4 * n, 3))
        dss = d_star_sq(g, h)
        keep = (dss > 0) & (dss <= d_min**-2) & (dss >= d_max**-2)
        found = np.unique(np.concatenate([found, h[keep]]), axis=0)
    return found[rng.permutation(len(found))[:n]].astype(np.int32)


def d_star_sq(g: np.ndarray, hkl: np.ndarray) -> np.ndarray:
    """1/d^2 from the reciprocal metric (a*a*, b*b*, c*c*, a*b*, a*c*, b*c*)."""
    h, k, l = (np.asarray(hkl, dtype=float).T)
    return (g[0] * h * h + g[1] * k * k + g[2] * l * l
            + 2 * (g[3] * h * k + g[4] * h * l + g[5] * k * l))


def block_sample(
    unit_cell, d_min: float, n_blocks: int, seed: int, block: int = 8
) -> np.ndarray:
    """Whole 8x8x8 hkl blocks (cut by the d_min sphere) from one hemisphere
    (l > 0): half from the highest-resolution shell, a quarter spread over the
    rest, and the blocks at the ends of the h, k and l axes. Used for the
    P1 sample of M2 (spec 10.1)."""
    from cctbx import uctbx

    uc = uctbx.unit_cell(unit_cell) if not hasattr(unit_cell, "d") else unit_cell
    rng = np.random.default_rng(seed)
    hmax = np.array(uc.max_miller_indices(d_min))
    d_star_max = 1.0 / d_min

    origins = set()
    for axis in range(3):
        o = [0, 0, 0]
        o[axis] = (hmax[axis] // block) * block
        origins.add(tuple(o))
        o[axis] = ((hmax[axis] - block) // block) * block
        origins.add(tuple(o))

    def d_star(o):
        c = np.array(o) + block / 2
        return np.sqrt(uc.d_star_sq(tuple(int(x) for x in c)))

    shell, rest = [], []
    while len(shell) + len(rest) < 50 * n_blocks and (
        len(shell) < n_blocks // 2 or len(rest) < n_blocks // 4
    ):
        o = tuple(
            int(x)
            for x in (
                rng.integers(-hmax[0] // block - 1, hmax[0] // block + 1) * block,
                rng.integers(-hmax[1] // block - 1, hmax[1] // block + 1) * block,
                rng.integers(0, hmax[2] // block + 1) * block,
            )
        )
        ds = d_star(o)
        if ds > d_star_max * 1.02:
            continue
        (shell if ds > 0.9 * d_star_max else rest).append(o)
    origins.update(shell[: n_blocks // 2])
    origins.update(rest[: n_blocks // 4])

    out = []
    r = np.arange(block)
    for o in sorted(origins):
        hkl = np.stack(
            np.meshgrid(o[0] + r, o[1] + r, o[2] + r, indexing="ij"), -1
        ).reshape(-1, 3)
        out.append(hkl)
    hkl = np.unique(np.concatenate(out), axis=0)
    h, k, l = hkl.T
    keep = (l > 0) | ((l == 0) & ((k > 0) | ((k == 0) & (h > 0))))
    hkl = hkl[keep]
    from cctbx.array_family import flex

    dss = np.array(uc.d_star_sq(flex.miller_index([tuple(map(int, x)) for x in hkl])))
    return hkl[dss <= d_star_max**2].astype(np.int32)


