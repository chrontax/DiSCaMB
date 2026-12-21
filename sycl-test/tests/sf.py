"""Running structure-factor jobs in the pyDiSCaMB build.

A ``Variant`` is one of the compared calculations (spec 4.1): CPU-FP64 runs
Engine3 (OpenMP), GPU-FP64 runs Engine4 (``CPU_v4``) and GPU-MIX the same
engine with ``precision: mixed``; in GPU images all of them come from the one
SYCL build. ``Calculator.run`` writes the job files, runs
``workloads/sf_worker.py`` and returns the arrays. CPU-FP64 results are cached
by content (spec 5.1) under the cache directory; the key includes a
fingerprint of the sources the variant's engine depends on. Every run (cached
or not) is logged with its times, and ``runtime_summary`` compares the
variants that ran the same job.
"""

from __future__ import annotations

import dataclasses
import functools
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
    """Hash of every source file the build reads; Engine3 does not use Engine4,
    so the CPU fingerprint leaves it out."""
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

    @property
    def on_gpu(self) -> bool:
        """Engine4 runs on the GPU and needs the SYCL build."""
        return self.engine != "CPU"

    def with_options(self, name: str, **options) -> "Variant":
        merged = {**dict(self.options), **options}
        return dataclasses.replace(self, name=name, options=tuple(sorted(merged.items())))


CPU_FP64 = Variant("CPU-FP64", "CPU")
GPU_FP64 = Variant("GPU-FP64", "CPU_v4")
GPU_MIX = Variant("GPU-MIX", "CPU_v4", precision="mixed")
# GPU-MIX with radial functions in FP64 once per reflection instead of tables
GPU_MIX_RADIAL_FP64 = GPU_MIX.with_options("GPU-MIX-radial-fp64", radial="fp64")
INTERMEDIATE = Variant("intermediate", "CPU_v4", precision="intermediate")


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


def _digest(doc: dict) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:32]


@functools.lru_cache(maxsize=None)
def _order_z(hall: str) -> int:
    from cctbx import sgtbx

    return sgtbx.space_group_info("Hall: " + hall).group().order_z()


@dataclass
class Calculator:
    run_in_env: Callable
    cache_dir: Path
    fingerprints: Dict[str, str]
    work_dir: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="sf-")))
    # a record per run (see _log_run); conftest gives every test a new list
    log: list = field(default_factory=list)

    def _log_run(self, variant: Variant, model: Model, hkl: np.ndarray, ops: Sequence[dict], job: str,
                 info: dict, cached: bool) -> None:
        """compute_s is the sum of the worker's op times: no process start,
        imports or setup (structure, TAAM typing, indices), which setup_s and
        wall_s include. A cached run has the times measured when it ran.
        terms, the size of the job, is reflections x atoms in the unit cell."""
        op_times = [o.get("wall_s") for o in info.get("ops", {}).values()]
        self.log.append({
            "job": job,
            "variant": variant.name,
            "model": model.name,
            "reflections": int(len(hkl)),
            "terms": int(len(hkl)) * len(model.base["scatterers"]) * _order_z(model.base["hall"]),
            "ops": [o["op"] + (f" x{o.get('k', o.get('repeats'))}" if "k" in o or "repeats" in o else "")
                    for o in ops],
            "compute_s": sum(op_times) if op_times and None not in op_times else None,
            "setup_s": info.get("setup_s"),
            "wall_s": info["wall_s"],
            "cached": cached,
        })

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
        True for CPU variants."""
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
            "fingerprint": self.fingerprints[variant.engine],
        }
        key = _digest(key_doc)
        # the same job under any variant, for comparing their runtimes
        job_key = _digest({**{k: v for k, v in key_doc.items() if k not in ("kwargs", "fingerprint")},
                           "model_kwargs": model.kwargs, "bank": model.bank})
        use_cache = (not variant.on_gpu) if cache is None else cache
        cached = self.cache_dir / "sf" / f"{key}.npz"
        if use_cache and cached.exists():
            info = json.loads(cached.with_suffix(".json").read_text())
            self._log_run(variant, model, hkl, ops, job_key, info, cached=True)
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
            extra_env=extra_env,
            check=check,
            cwd=job_dir,
        )
        if run.returncode != 0:
            return Result({}, {"returncode": run.returncode, "stderr": run.stderr}, run.wall_time_s)
        info = parse_result(run.stdout)
        info["wall_s"] = run.wall_time_s
        self._log_run(variant, model, hkl, ops, job_key, info, cached=False)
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


def _speedup_stats(base: np.ndarray, t: np.ndarray) -> dict:
    ratio = base / t
    return {"jobs": int(ratio.size), "geometric_mean": float(np.exp(np.log(ratio).mean())),
            "min": float(ratio.min()), "max": float(ratio.max()), "total_time_ratio": float(base.sum() / t.sum())}


def runtime_summary(runs: Sequence[dict], baseline: str = CPU_FP64.name) -> dict:
    """The jobs run by more than one variant, with each variant's compute_s
    (the first run of a job and variant counts), and per variant its speedup
    over ``baseline`` on the jobs both ran: geometric mean, range, and the
    ratio of the summed times (which weights large jobs), over all of them
    and per decade of job size (terms), since small jobs pay the fixed cost
    of a GPU call."""
    jobs: dict = {}
    for r in runs:
        if r["compute_s"]:
            job = jobs.setdefault(r["job"], {"model": r["model"], "reflections": r["reflections"],
                                             "terms": r["terms"], "ops": r["ops"], "compute_s": {}})
            job["compute_s"].setdefault(r["variant"], r["compute_s"])
    pairs: dict = {}
    for job in jobs.values():
        times = job["compute_s"]
        for variant, t in times.items():
            if baseline in times and variant != baseline:
                pairs.setdefault(variant, []).append((times[baseline], t, job["terms"]))
    speedup = {}
    for variant, p in sorted(pairs.items()):
        base, t, terms = np.array(p, dtype=float).T
        decade = np.floor(np.log10(terms)).astype(int)
        speedup[variant] = {
            "all": _speedup_stats(base, t),
            "by_terms": {f"1e{d}-1e{d + 1}": _speedup_stats(base[decade == d], t[decade == d])
                         for d in sorted(set(decade.tolist()))},
        }
    return {"jobs": [j for j in jobs.values() if len(j["compute_s"]) > 1], f"speedup_vs_{baseline}": speedup}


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
