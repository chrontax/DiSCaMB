"""Shared fixtures for discamb container tests.

Each image builds pyDiSCaMB once: natively for the cpu backend, with SYCL for
GPU backends. ``run_in_env`` runs Python in that build; a SYCL build also runs
the CPU engines, which is how a test compares Engine4 with Engine3. Tests that
need the SYCL build are marked ``@pytest.mark.sycl`` and skipped elsewhere.

``run_in_env(..., build="ref")`` runs in the reference build instead (SYCL=OFF,
OpenMP): a second build next to the SYCL one in GPU images, the only build in
cpu images. Tests marked ``veryslow`` run only with ``--run-veryslow``.
"""

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import pytest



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


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "sycl: needs pyDiSCaMB built with SYCL (a GPU backend)"
    )
    config.addinivalue_line(
        "markers", "veryslow: runs for tens of minutes; needs --run-veryslow"
    )


def pytest_collection_modifyitems(config, items):
    build = os.environ.get("DISCAMB_TEST_BUILD")
    skip_sycl = pytest.mark.skip(reason=f"needs the sycl build, this image has {build!r}")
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


def _setting(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set; run the tests through testing/test-linux.sh")
    return value


@pytest.fixture(scope="session")
def backend() -> str:
    return _setting("DISCAMB_TEST_BACKEND")


@pytest.fixture(scope="session")
def build() -> str:
    return _setting("DISCAMB_TEST_BUILD")


@pytest.fixture(scope="session")
def system() -> str:
    return _setting("DISCAMB_TEST_SYSTEM")


@pytest.fixture(scope="session")
def results_dir() -> Path:
    return Path(_setting("DISCAMB_TEST_RESULTS"))


@pytest.fixture(scope="session")
def source_dir() -> Path:
    return Path(_setting("DISCAMB_TEST_SOURCE"))


@pytest.fixture(scope="session")
def cache_dir() -> Path:
    path = Path(_setting("DISCAMB_TEST_CACHE"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="session")
def build_dirs() -> dict:
    return {
        "test": Path(_setting("DISCAMB_TEST_BUILD_DIR")),
        "ref": Path(_setting("DISCAMB_TEST_REF_BUILD_DIR")),
    }


@pytest.fixture(scope="session")
def run_in_env(tmp_path_factory):
    """Return ``run(script, args=(), timeout=None, check=True, build="test",
    extra_env=None, cwd=None) -> EnvRun``.

    ``script`` is a path to a Python file or a string of Python code.
    """
    env_exec = _setting("DISCAMB_TEST_ENV_EXEC")
    ref_site = os.environ.get("DISCAMB_TEST_REF_SITE", "")
    # discamb writes scratch files (asignment_struct.xyz) to the working directory
    default_cwd = tmp_path_factory.mktemp("cwd")

    def run(
        script: Union[str, Path],
        args: Sequence[str] = (),
        timeout: Optional[float] = None,
        check: bool = True,
        build: str = "test",
        extra_env: Optional[dict] = None,
        cwd: Optional[Path] = None,
    ) -> EnvRun:
        target = [str(script)] if isinstance(script, Path) else ["-c", script]
        env = dict(os.environ, **(extra_env or {}))
        if build == "ref" and ref_site:
            env["PYTHONPATH"] = ref_site
        start = time.perf_counter()
        proc = subprocess.run(
            [env_exec, "python", *target, *args],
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
    """``sf.Calculator`` for running jobs in either build (see sf.py)."""
    import sf

    fingerprints = {
        "ref": sf.source_fingerprint(source_dir, with_engine4=False),
        "test": sf.source_fingerprint(source_dir, with_engine4=True),
    }
    return sf.Calculator(
        run_in_env, cache_dir, fingerprints, tmp_path_factory.mktemp("sf")
    )


@pytest.fixture
def report(request, results_dir):
    """``report(data)`` saves ``data`` as results/<module>/<test>.json and prints it."""

    def save(data: dict) -> None:
        out = results_dir / request.module.__name__ / f"{request.node.name}.json"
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
    run = calc.run(GPU_FP64, model, hkl, [{"op": "f_calc", "name": "f"}])
    print(
        f"\n[sycl warm-up] Engine4 on tyrosine: {run.wall_s:.1f}s (includes kernel JIT)"
    )
