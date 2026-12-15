"""The structures of the test plan as ``sf.Model`` objects.

T0  tyrosine, P1, extreme B, anisotropic ADPs, random occupancies
M1  3NIR (P2_1, d_min 0.48 A) with extended B, random occupancies, f'/f'' on S
M2  6IPU expanded to P1 (T6): the 2 A set plus a 0.4 A sample of hkl blocks
M3  tyrosine in P6_1, P3_1 and F23; random structures with special positions
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import structures
from sf import Model

SEED = 20261101

T0_D_MIN = 0.4
M1_D_MIN = 0.48
M2_D_MIN = 2.0
M2_SAMPLE_D_MIN = 0.4
M3_D_MIN = 1.0

M3_TYROSINE_GROUPS = ("P 61", "P 31", "F 2 3")
M3_RANDOM_GROUPS = ("C 1 2 1", "R 3 :H", "F 2 3")


@lru_cache(maxsize=None)
def _t0_pair():
    base = structures.tyrosine()
    modified = structures.random_occupancies(structures.extend_adps(base, SEED), SEED + 1)
    return base, modified


def t0(table: str = "xray") -> Model:
    # Typed with the final ADPs: update_structure that turns isotropic atoms
    # anisotropic corrupts the heap. Typing does not depend on ADPs.
    _, modified = _t0_pair()
    return Model.of(f"T0-{table}", modified, table)


@lru_cache(maxsize=None)
def tyrosine_in_group(sg: str):
    mol = structures.extend_adps(structures.tyrosine(), SEED)
    return structures.place_in_space_group(mol, sg, SEED + 7)


def m3_tyrosine(sg: str, table: str = "xray") -> Model:
    name = "M3-tyr-" + sg.replace(" ", "").replace(":", "")
    return Model.of(f"{name}-{table}", tyrosine_in_group(sg), table)


@lru_cache(maxsize=None)
def random_in_group(sg: str):
    return structures.random_with_special_positions(sg, n_atoms=40, seed=SEED + 11)


def m3_random(sg: str, table: str = "xray") -> Model:
    name = "M3-rnd-" + sg.replace(" ", "").replace(":", "")
    return Model.of(f"{name}-{table}", random_in_group(sg), table, bank="empty")


@lru_cache(maxsize=None)
def _m1_pair(source_dir: Path):
    base = structures.from_pdb(Path(source_dir) / "scripts/examples/3NIR/3NIR.pdb")
    modified = structures.extend_adps(base, SEED + 2, keep_anisotropy=True)
    modified = structures.random_occupancies(modified, SEED + 3)
    return base, modified


def m1(source_dir: Path, table: str = "xray", bank: str = "matts") -> Model:
    base, modified = _m1_pair(Path(source_dir))
    if table == "xray":
        modified = structures.anomalous(modified, ("S",))
    return Model.of(f"M1-{bank}-{table}", base, table, bank, modified)


@lru_cache(maxsize=None)
def _m2_base(source_dir: Path):
    xrs = structures.from_pdb(Path(source_dir) / "scripts/examples/6IPU/6IPU.pdb")
    return structures.expand_to_p1(xrs)


def m2(source_dir: Path, table: str = "xray") -> Model:
    return Model.of(f"M2-{table}", _m2_base(Path(source_dir)), table)


def m2_sample_hkl(model: Model, n_blocks: int = 200):
    return structures.block_sample(model.base["unit_cell"], M2_SAMPLE_D_MIN, n_blocks, SEED + 5)
