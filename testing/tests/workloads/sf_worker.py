"""Structure-factor worker, run in a test environment by ``sf.py``.

usage: sf_worker.py <job.json> <out.npz>

The job names a structure payload (``structures.to_payload``), the scattering
table, the DiscambWrapper kwargs (TAAM; ``bank_path: "empty"`` selects the
empty databank, i.e. "000" types only), an (n, 3) index file and a list of
operations run in order on one wrapper:

  {"op": "f_calc", "name": ...}                       F through the f_calc path
  {"op": "gradients", "name": ..., "dtarget": <.npy>,
   "select": [site, adp, occ], "conj": false}         F and target derivatives
  {"op": "sumsq", "name": ..., "dtarget": <.npy>, "k": K, "seed": s}
      mean over K sign-flipped dT/dF of g_i^2, the estimate of sum_k t_ki^2
  {"op": "ls_hessian", "name": ..., "fobs": <.npy>, "weights": <.npy>,
   "k": K, "seed": s, "eta": {"site": A, "u_iso": A^2, "u_aniso": A^2, "occ": 1}}
      Hutchinson estimate (spec 7.2) of the Hessian of the LS target
      T = sum w (|Fobs| - |F|)^2: diagonal, per-atom 3x3 site blocks and 6x6
      U_cart blocks, from K pairs of gradients at x +- eta*z
  {"op": "per_hkl", "name": ..., "dtarget_value": [re, im]}
      site derivatives for each reflection alone, dT/dF = dtarget_value
  {"op": "timing", "name": ..., "what": "f_calc"|"gradients",
   "dtarget": <.npy>, "select": [...], "repeats": n}   wall times of n calls

Every f_calc is preceded by update_structure, so it is computed, not served
from the wrapper's cache. Arrays are saved as ``<name>.<field>``; the last
stdout line is ``RESULT <json>`` with timings, peak RSS and the atom types.
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics  # noqa: E402
import structures  # noqa: E402

import pydiscamb  # noqa: E402
from cctbx.array_family import flex  # noqa: E402
from pydiscamb.taam_parameters import get_TAAM_databanks  # noqa: E402


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def pack(derivatives):
    site = np.array([d.site_derivatives for d in derivatives], dtype=float)
    adp_parts = [np.asarray(d.adp_derivatives, dtype=float) for d in derivatives]
    return {
        "site": site.reshape(-1, 3),
        "adp": np.concatenate(adp_parts) if adp_parts else np.zeros(0),
        "adp_sizes": np.array([p.size for p in adp_parts], dtype=np.int32),
        "occ": np.array([d.occupancy_derivatives for d in derivatives], dtype=float),
    }


def perturbed(xrs, delta: dict):
    from cctbx import adptbx

    out = xrs.deep_copy_scatterers()
    uc = out.unit_cell()
    sites = np.array(out.sites_cart()) + delta["site"]
    out.set_sites_cart(flex.vec3_double([tuple(s) for s in sites]))
    k = 0
    for i, sc in enumerate(out.scatterers()):
        if sc.flags.use_u_aniso():
            u_cart = np.array(adptbx.u_star_as_u_cart(uc, sc.u_star)) + delta["adp"][k : k + 6]
            sc.u_star = adptbx.u_cart_as_u_star(uc, tuple(u_cart))
            k += 6
        else:
            sc.u_iso += delta["adp"][k]
            k += 1
        sc.occupancy += delta["occ"][i]
    return out


def main(job_file: str, out_file: str) -> None:
    job = json.loads(Path(job_file).read_text())
    table = job["table"]
    kwargs = dict(job["kwargs"])
    if kwargs.get("bank_path") == "empty":
        kwargs["bank_path"] = next(b for b in get_TAAM_databanks() if "empty" in b)

    start = time.perf_counter()
    base = structures.from_payload(json.loads(Path(job["structure"]).read_text()), table)
    wrapper = pydiscamb.DiscambWrapper(base, method=pydiscamb.FCalcMethod.TAAM, **kwargs)
    current = base
    if job.get("update"):
        current = structures.from_payload(json.loads(Path(job["update"]).read_text()), table)
        wrapper.update_structure(current)
    hkl = np.load(job["hkl"])
    wrapper.set_indices(flex.miller_index([tuple(map(int, h)) for h in hkl]))
    result = {
        "setup_s": time.perf_counter() - start,
        "reflections": int(len(hkl)),
        "types": [wrapper.atom_type_assignment[sc.label][0] for sc in current.scatterers()],
        "ops": {},
    }
    arrays = {}

    def f_calc():
        wrapper.update_structure(current)
        return np.array(wrapper.f_calc(), dtype=complex)

    def gradients(dtarget, select=(True, True, True)):
        derivatives = wrapper.selected_d_target_d_params(
            [complex(x) for x in dtarget], *select, False
        )
        f = np.array(wrapper.f_calc(), dtype=complex)  # cached F of this call
        return f, pack(derivatives)

    for op in job["ops"]:
        name, kind = op["name"], op["op"]
        t0 = time.perf_counter()
        info = {}
        if kind == "f_calc":
            arrays[f"{name}.f"] = f_calc()
        elif kind == "gradients":
            dtarget = np.load(op["dtarget"])
            if op.get("conj"):
                dtarget = dtarget.conj()
            f, g = gradients(dtarget, tuple(op.get("select", (True, True, True))))
            arrays[f"{name}.f"] = f
            for key, value in g.items():
                arrays[f"{name}.{key}"] = value
        elif kind == "sumsq":
            dtarget = np.load(op["dtarget"])
            rng = np.random.default_rng(op["seed"])
            acc = None
            for _ in range(op["k"]):
                signs = rng.choice((-1.0, 1.0), size=dtarget.size)
                _, g = gradients(dtarget * signs)
                sq = {k: g[k] ** 2 for k in ("site", "adp", "occ")}
                acc = sq if acc is None else {k: acc[k] + sq[k] for k in acc}
            for key, value in acc.items():
                arrays[f"{name}.{key}"] = value / op["k"]
        elif kind == "ls_hessian":
            fobs = np.load(op["fobs"]).real
            weights = np.load(op["weights"]).real
            rng = np.random.default_rng(op["seed"])
            eta = op["eta"]
            iso = [sc.flags.use_u_iso() for sc in current.scatterers()]
            n = len(iso)
            eta_adp = np.concatenate([[eta["u_iso"]] if i else [eta["u_aniso"]] * 6 for i in iso])
            diag = {"site": np.zeros((n, 3)), "adp": np.zeros(eta_adp.size), "occ": np.zeros(n)}
            site_blocks = np.zeros((n, 3, 3))
            aniso_starts = np.concatenate([[0], np.cumsum([1 if i else 6 for i in iso])[:-1]])
            aniso_starts = aniso_starts[[not i for i in iso]]
            u_blocks = np.zeros((aniso_starts.size, 6, 6))
            origin = current
            for _ in range(op["k"]):
                z = {
                    "site": rng.choice((-1.0, 1.0), size=(n, 3)),
                    "adp": rng.choice((-1.0, 1.0), size=eta_adp.size),
                    "occ": rng.choice((-1.0, 1.0), size=n),
                }
                steps = {"site": eta["site"] * z["site"], "adp": eta_adp * z["adp"], "occ": eta["occ"] * z["occ"]}
                half_diff = None
                for sign in (1.0, -1.0):
                    current = perturbed(origin, {k: sign * v for k, v in steps.items()})
                    _, g = gradients(metrics.ls_dtarget(f_calc(), fobs, weights))
                    g = {k: sign * 0.5 * g[k] for k in ("site", "adp", "occ")}
                    half_diff = g if half_diff is None else {k: half_diff[k] + g[k] for k in g}
                diag["site"] += z["site"] * half_diff["site"] / eta["site"]
                diag["adp"] += z["adp"] * half_diff["adp"] / eta_adp
                diag["occ"] += z["occ"] * half_diff["occ"] / eta["occ"]
                site_blocks += half_diff["site"][:, :, None] * z["site"][:, None, :] / eta["site"]
                for b, s in enumerate(aniso_starts):
                    u_blocks[b] += np.outer(half_diff["adp"][s : s + 6], z["adp"][s : s + 6]) / eta["u_aniso"]
            current = origin
            wrapper.update_structure(current)
            for key, value in diag.items():
                arrays[f"{name}.{key}"] = value / op["k"]
            arrays[f"{name}.site_blocks"] = site_blocks / op["k"]
            arrays[f"{name}.u_blocks"] = u_blocks / op["k"]
        elif kind == "per_hkl":
            dtarget = complex(*op["dtarget_value"])
            fs, sites = [], []
            for h in hkl:
                wrapper.set_indices(flex.miller_index([tuple(map(int, h))]))
                f, g = gradients([dtarget], (True, False, False))
                fs.append(f[0])
                sites.append(g["site"])
            wrapper.set_indices(flex.miller_index([tuple(map(int, h)) for h in hkl]))
            arrays[f"{name}.f"] = np.array(fs)
            arrays[f"{name}.site"] = np.stack(sites)
        elif kind == "timing":
            dtarget = np.load(op["dtarget"]) if op.get("dtarget") else None
            times = []
            for _ in range(op["repeats"]):
                t = time.perf_counter()
                if op["what"] == "f_calc":
                    f_calc()
                else:
                    gradients(dtarget, tuple(op.get("select", (True, True, True))))
                times.append(time.perf_counter() - t)
            info["times_s"] = times
        else:
            raise ValueError(f"unknown op {kind!r}")
        info["wall_s"] = time.perf_counter() - t0
        info["peak_rss_mib"] = peak_rss_mib()
        result["ops"][name] = info

    np.savez(out_file, **arrays)
    result["peak_rss_mib"] = peak_rss_mib()
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
