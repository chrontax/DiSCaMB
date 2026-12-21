"""Shared fixtures for the discamb tests.

The tests run against the pyDiSCaMB installed in the Python running pytest,
built once: natively (backend ``cpu``) or with SYCL for a GPU backend; a SYCL
build also runs the CPU engines, which is how a test compares Engine4 with
Engine3. Nothing has to be configured: the build is read from the installed
module, the backend from ``ONEAPI_DEVICE_SELECTOR`` (else the GPU tools found),
the system from /etc/os-release. ``--results-dir`` and ``--cache-dir`` move the
outputs. Tests that need the SYCL build are marked ``@pytest.mark.sycl`` and
skipped elsewhere. Tests marked ``veryslow`` run only with ``--run-veryslow``.
Every test that runs structure-factor jobs gets their runtimes in its results
file; the session's speedups over CPU-FP64 go to runtimes.json.
"""

import functools
import importlib.util
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import pytest

import tools

TESTING_DIR = Path(__file__).resolve().parent.parent

# the sf.Calculator runs of every test, for the session summary
_session_runs: list = []


@dataclass(frozen=True)
class EnvRun:
    returncode: int
    stdout: str
    stderr: str
    wall_time_s: float


def pytest_addoption(parser):
    parser.addoption(
        "--run-veryslow",
        action="store_true",
        help="also run tests marked veryslow (large structures, full protocols)",
    )
    parser.addoption(
        "--results-dir",
        type=Path,
        default=TESTING_DIR / "results" / "local",
        help="where tests write their measurements (default: sycl-test/results/local)",
    )
    parser.addoption(
        "--cache-dir",
        type=Path,
        default=TESTING_DIR / "cache" / "local",
        help="CPU-FP64 results and performance baselines kept between runs "
        "(default: sycl-test/cache/local)",
    )


@functools.lru_cache(maxsize=None)
def _installed_build() -> str:
    """'sycl' when the installed pyDiSCaMB module links the SYCL runtime,
    else 'native'. Reads the module file without importing it."""
    spec = importlib.util.find_spec("pydiscamb")
    modules = [p for d in (spec.submodule_search_locations if spec else ()) for p in Path(d).glob("_cpp_module*.so")]
    if not modules:
        raise pytest.UsageError(
            f"pyDiSCaMB is not installed for {sys.executable}; "
            "build it with sycl-test/images/common/build-pydiscamb.sh"
        )
    ldd = subprocess.run(["ldd", str(modules[0])], capture_output=True, text=True).stdout
    return "sycl" if "libsycl" in ldd else "native"


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "sycl: needs pyDiSCaMB built with SYCL (a GPU backend)"
    )
    config.addinivalue_line(
        "markers", "veryslow: runs for tens of minutes; needs --run-veryslow"
    )


def pytest_collection_modifyitems(config, items):
    build = _installed_build()
    skip_sycl = pytest.mark.skip(reason=f"needs the sycl build, the installed one is {build!r}")
    skip_slow = pytest.mark.skip(reason="veryslow; run with --run-veryslow")
    run_slow = config.getoption("--run-veryslow")
    for item in items:
        if build != "sycl" and "sycl" in item.keywords:
            item.add_marker(skip_sycl)
        if not run_slow and "veryslow" in item.keywords:
            item.add_marker(skip_slow)


class _LabeledStream:
    def __init__(self, stream, label: str) -> None:
        self._stream = stream
        self._label = label
        self._at_line_start = True
        self._written = False

    def write(self, text: str) -> int:
        parts = [] if self._written or not text else ["\n"]
        self._written = self._written or bool(text)
        for chunk in text.splitlines(keepends=True):
            if self._at_line_start:
                parts.append(self._label)
            parts.append(chunk)
            self._at_line_start = chunk.endswith("\n")
        self._stream.write("".join(parts))
        self._stream.flush()
        return len(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@pytest.fixture(autouse=True)
def _label_test_output(request, monkeypatch):
    label = f"[{request.node.name}] "
    monkeypatch.setattr(sys, "stdout", _LabeledStream(sys.stdout, label))
    monkeypatch.setattr(sys, "stderr", _LabeledStream(sys.stderr, label))


@pytest.fixture(scope="session")
def build() -> str:
    return _installed_build()


@pytest.fixture(scope="session")
def backend(build) -> str:
    return "cpu" if build == "native" else tools.detect_backend()


@pytest.fixture(scope="session")
def system() -> str:
    """ID from /etc/os-release (ubuntu, rocky, ...)."""
    for line in Path("/etc/os-release").read_text().splitlines():
        key, _, value = line.partition("=")
        if key == "ID":
            return value.strip('"')
    return "unknown"


@pytest.fixture(scope="session")
def results_dir(pytestconfig) -> Path:
    return pytestconfig.getoption("--results-dir").resolve()


@pytest.fixture(scope="session")
def source_dir() -> Path:
    """The pyDiSCaMB tree these tests belong to (sycl-test/ is in lib/discamb)."""
    return TESTING_DIR.parents[2]


@pytest.fixture(scope="session")
def cache_dir(pytestconfig) -> Path:
    path = pytestconfig.getoption("--cache-dir").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="session")
def run_in_env(tmp_path_factory):
    """Return ``run(script, args=(), timeout=None, check=True,
    extra_env=None, cwd=None) -> EnvRun``.

    ``script`` is a path to a Python file or a string of Python code.
    """
    # discamb writes scratch files (asignment_struct.xyz) to the working directory
    default_cwd = tmp_path_factory.mktemp("cwd")

    def run(
        script: Union[str, Path],
        args: Sequence[str] = (),
        timeout: Optional[float] = None,
        check: bool = True,
        extra_env: Optional[dict] = None,
        cwd: Optional[Path] = None,
    ) -> EnvRun:
        target = [str(script)] if isinstance(script, Path) else ["-c", script]
        env = dict(os.environ, **(extra_env or {}))
        start = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, *target, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=cwd or default_cwd,
        )
        result = EnvRun(
            proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - start
        )
        if check and proc.returncode != 0:
            pytest.fail(f"workload exited with {proc.returncode}:\n{proc.stderr}")
        return result

    return run


@pytest.fixture(scope="session")
def calc(run_in_env, source_dir, cache_dir, tmp_path_factory):
    """``sf.Calculator`` for running structure-factor jobs (see sf.py)."""
    import sf

    fingerprints = {
        engine: sf.source_fingerprint(source_dir, with_engine4=engine != "CPU")
        for engine in ("CPU", "CPU_v4")
    }
    return sf.Calculator(
        run_in_env, cache_dir, fingerprints, tmp_path_factory.mktemp("sf")
    )


def _result_path(request, results_dir: Path) -> Path:
    return results_dir / request.module.__name__ / f"{request.node.name}.json"


@pytest.fixture(autouse=True)
def _runtimes(request, results_dir):
    """Logs the test's structure-factor runs and adds ``runtimes`` (the runs
    and ``sf.runtime_summary``) to its results file."""
    if "calc" not in request.fixturenames:
        yield
        return
    import sf

    calc = request.getfixturevalue("calc")
    calc.log = []
    yield
    runs, calc.log = calc.log, []
    if not runs:
        return
    _session_runs.extend(runs)
    out = _result_path(request, results_dir)
    data = json.loads(out.read_text()) if out.exists() else {}
    data["runtimes"] = {"runs": runs, **sf.runtime_summary(runs)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, default=float) + "\n")


def pytest_terminal_summary(terminalreporter, config):
    """Speedups over CPU-FP64 of every job of the session run by several
    variants (each job and variant counted once), overall and per decade of
    job size, to runtimes.json."""
    if not _session_runs:
        return
    import sf

    summary = sf.runtime_summary(_session_runs)
    out = config.getoption("--results-dir").resolve() / "runtimes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    terminalreporter.write_line(f"speedup over {sf.CPU_FP64.name}, geometric mean (jobs; total-time ratio) ({out}):")
    for variant, s in summary[f"speedup_vs_{sf.CPU_FP64.name}"].items():
        cells = [("all", s["all"]), *((f"{size} terms", b) for size, b in s["by_terms"].items())]
        terminalreporter.write_line(f"  {variant}: " + ", ".join(
            f"{label} {b['geometric_mean']:.1f}x ({b['jobs']}; {b['total_time_ratio']:.1f}x)" for label, b in cells))


@pytest.fixture
def report(request, results_dir):
    """``report(data)`` saves ``data`` as results/<module>/<test>.json and prints it."""

    def save(data: dict) -> None:
        out = _result_path(request, results_dir)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(data, indent=2, default=float)
        out.write_text(text + "\n")
        print(text)

    return save


@pytest.fixture(scope="session")
def sycl_warmup(calc):
    """Run Engine4 once on a tiny structure so later SYCL runs exclude kernel JIT.

    The CUDA driver compiles the PTX module on first load and keeps the result
    in its on-disk cache, so the compile cost is paid here, once per container.
    """
    import models
    import structures
    from sf import GPU_FP64

    model = models.t0("xray")
    hkl = structures.miller_indices(model.xrs(), 2.0)
    # not one of the requesting test's runs
    log, calc.log = calc.log, []
    try:
        run = calc.run(GPU_FP64, model, hkl, [{"op": "f_calc", "name": "f"}])
    finally:
        calc.log = log
    print(
        f"\n[sycl warm-up] Engine4 on tyrosine: {run.wall_s:.1f}s (includes kernel JIT)"
    )
