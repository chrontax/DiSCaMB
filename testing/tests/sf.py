"""Running structure-factor jobs in the reference and test builds.

A ``Variant`` is one of the compared calculations (spec 4.1): CPU-FP64 runs
Engine3 from the reference build (SYCL=OFF, OpenMP), GPU-FP64 runs Engine4
(``CPU_v4``) from the SYCL build and GPU-MIX the same engine with
``precision: mixed``. ``Calculator.run`` writes the job files,
runs ``workloads/sf_worker.py`` in the variant's build and returns the arrays.
Reference-build results are cached by content (spec 5.1) under the cache
directory; the key includes a fingerprint of the sources that build depends on.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

import structures

WORKER = Path(__file__).parent / "workloads" / "sf_worker.py"

_FINGERPRINT_PATHS = (
    "src",
    "include",
    "pydiscamb",
    "CMakeLists.txt",
    "pyproject.toml",
    "data",
    "lib/discamb/src",
    "lib/discamb/include",
    "lib/discamb/cmake",
    "lib/discamb/CMakeLists.txt",
)
_ENGINE4 = "HansenCoppens_SF_Engine4"


def source_fingerprint(source_dir: Path, with_engine4: bool) -> str:
    """Hash of every source file the build reads; Engine4 is compiled only into
    the SYCL build, so the reference fingerprint leaves it out."""
    digest = hashlib.sha256()
    for rel in _FINGERPRINT_PATHS:
        root = Path(source_dir) / rel
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in files:
            if not with_engine4 and _ENGINE4 in path.name:
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            digest.update(str(path.relative_to(source_dir)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Variant:
    name: str
    build: Literal["ref", "test"]
    engine: str
    n_cores: int = 1
    precision: str = "double"
    # further Engine4 kwargs (radial, tile_size, radial_grid)
    options: Tuple[Tuple[str, object], ...] = ()

    def kwargs(self) -> dict:
        kwargs = {"engine": self.engine, "algorithm": "macromol", "n_cores": self.n_cores}
        if self.precision != "double":
            kwargs["precision"] = self.precision
        kwargs.update(dict(self.options))
        return kwargs

    def with_options(self, name: str, **options) -> "Variant":
        merged = {**dict(self.options), **options}
        return dataclasses.replace(self, name=name, options=tuple(sorted(merged.items())))


CPU_FP64 = Variant("CPU-FP64", "ref", "CPU")
GPU_FP64 = Variant("GPU-FP64", "test", "CPU_v4")
GPU_MIX = Variant("GPU-MIX", "test", "CPU_v4", precision="mixed")
# GPU-MIX with radial functions in FP64 once per reflection instead of tables
GPU_MIX_RADIAL_FP64 = GPU_MIX.with_options("GPU-MIX-radial-fp64", radial="fp64")
INTERMEDIATE = Variant("intermediate", "test", "CPU_v4", precision="intermediate")


@dataclass
class Model:
    """A structure as the engines see it: the payload typed by TAAM, the
    payload whose parameters are then applied, the table and the databank."""

    name: str
    base: dict
    table: str = "xray"
    bank: Literal["matts", "empty"] = "matts"
    update: Optional[dict] = None
    kwargs: dict = field(default_factory=dict)

    @classmethod
    def of(cls, name, xrs, table="xray", bank="matts", modified=None, **kwargs):
        return cls(
            name,
            structures.to_payload(xrs),
            table,
            bank,
            structures.to_payload(modified) if modified is not None else None,
            kwargs,
        )

    def with_update(self, name: str, modified, **kwargs) -> "Model":
        # update_structure demands an identical cell; keep the base's exact values
        payload = {**structures.to_payload(modified), "unit_cell": self.base["unit_cell"], "hall": self.base["hall"]}
        return Model(name, self.base, self.table, self.bank, payload, {**self.kwargs, **kwargs})

    def xrs(self):
        return structures.from_payload(self.update or self.base, self.table)


@dataclass
class Result:
    arrays: Dict[str, np.ndarray]
    info: dict
    wall_s: float

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]

    def gradient(self, name: str) -> Dict[str, np.ndarray]:
        return {k: self.arrays[f"{name}.{k}"] for k in ("site", "adp", "adp_sizes", "occ")}


def _hash_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes() + str(a.dtype).encode()).hexdigest()


@dataclass
class Calculator:
    run_in_env: Callable
    cache_dir: Path
    fingerprints: Dict[str, str]
    work_dir: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="sf-")))

    def run(
        self,
        variant: Variant,
        model: Model,
        hkl: np.ndarray,
        ops: Sequence[dict],
        arrays: Optional[Dict[str, np.ndarray]] = None,
        extra_env: Optional[dict] = None,
        cache: Optional[bool] = None,
        check: bool = True,
    ) -> Result:
        """Run ``ops`` (see sf_worker.py) on ``model`` with ``variant``.

        ``arrays`` maps names to complex arrays; an op field whose value is
        one of those names receives the array's file. ``cache`` defaults to
        True for the reference build."""
        arrays = arrays or {}
        hkl = np.ascontiguousarray(hkl, dtype=np.int32)
        kwargs = {**variant.kwargs(), **model.kwargs}
        if model.bank == "empty":
            kwargs["bank_path"] = "empty"
        key_doc = {
            "model": {"base": model.base, "update": model.update, "table": model.table},
            "kwargs": kwargs,
            "hkl": _hash_array(hkl),
            "arrays": {k: _hash_array(v) for k, v in sorted(arrays.items())},
            "ops": list(ops),
            "env": extra_env or {},
            "fingerprint": self.fingerprints[variant.build],
        }
        key = hashlib.sha256(json.dumps(key_doc, sort_keys=True).encode()).hexdigest()[:32]
        use_cache = (variant.build == "ref") if cache is None else cache
        cached = self.cache_dir / "sf" / f"{key}.npz"
        if use_cache and cached.exists():
            info = json.loads(cached.with_suffix(".json").read_text())
            with np.load(cached) as data:
                return Result({k: data[k] for k in data.files}, info, info["wall_s"])

        job_dir = Path(tempfile.mkdtemp(prefix=f"{model.name}-", dir=self.work_dir))
        (job_dir / "structure.json").write_text(json.dumps(model.base))
        if model.update is not None:
            (job_dir / "update.json").write_text(json.dumps(model.update))
        np.save(job_dir / "hkl.npy", hkl)
        for name, value in arrays.items():
            np.save(job_dir / f"{name}.npy", np.asarray(value, dtype=complex))
        job_ops = []
        for op in ops:
            op = {
                k: str(job_dir / f"{v}.npy") if isinstance(v, str) and v in arrays else v
                for k, v in op.items()
            }
            job_ops.append(op)
        job = {
            "structure": str(job_dir / "structure.json"),
            "update": str(job_dir / "update.json") if model.update is not None else None,
            "table": model.table,
            "kwargs": kwargs,
            "hkl": str(job_dir / "hkl.npy"),
            "ops": job_ops,
        }
        (job_dir / "job.json").write_text(json.dumps(job))
        out = job_dir / "out.npz"
        run = self.run_in_env(
            WORKER,
            args=[str(job_dir / "job.json"), str(out)],
            build=variant.build,
            extra_env=extra_env,
            check=check,
            cwd=job_dir,
        )
        if run.returncode != 0:
            return Result({}, {"returncode": run.returncode, "stderr": run.stderr}, run.wall_time_s)
        info = parse_result(run.stdout)
        info["wall_s"] = run.wall_time_s
        with np.load(out) as data:
            result = Result({k: data[k] for k in data.files}, info, run.wall_time_s)
        if use_cache:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tmp.npz")
            shutil.copyfile(out, tmp)
            os.replace(tmp, cached)
            cached.with_suffix(".json").write_text(json.dumps(info))
        shutil.rmtree(job_dir, ignore_errors=True)
        return result


def parse_result(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(f"worker printed no RESULT line:\n{stdout}")


def random_dtarget(n: int, seed: int) -> np.ndarray:
    """Seeded random complex dT/dF_calc: the far-from-minimum state (spec 5.3)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def gradient_ops(name: str, dtarget: str, selections: Sequence[Sequence[bool]] = ((True, True, True),)) -> List[dict]:
    ops = []
    for sel in selections:
        suffix = "" if all(sel) else "-" + "".join("sao"[i] for i, s in enumerate(sel) if s)
        ops.append({"op": "gradients", "name": name + suffix, "dtarget": dtarget, "select": list(sel)})
    return ops
