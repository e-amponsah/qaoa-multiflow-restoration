"""
E7: Does QAOA still find the restoration optimum when the capacity constraints are
encoded with the approximate unbalanced penalty (no slack qubits) instead of the
exact minimal-overload-set penalty?

Unbalanced Hamiltonian (Montanez-Barrera et al. 2024), active links only:
    H = cost + sum_e [ -l1 * h_e + l2 * h_e^2 ],  h_e = r_e - load_e(x)  (or h_e / r_e).
Two (l1, l2) settings, both fixed BEFORE this experiment from the development-set grid
(results/p2_unbalanced_grid.csv, F in {3,4}, ranked by ground-state optimality):
    U1 = normalised h, (1, 1)    best ground-state optimality on dev (37%)
    U2 = raw h,       (10, 10)   second (36%), best feasibility among the top (78%)

Everything else is identical to E2, so results pair row-by-row with results/e2_qaoa.csv:
  * parameters trained on the same F=3 development instances with E2's procedure and
    constants (ramp grid, top-2 ramp + INTERP + extend starts, COBYLA 300, CVaR_0.2),
    on the unbalanced energy;
  * the same evaluation instances (F in {3,4}), p in {1,2,3}, transferred and refined
    (COBYLA 50 on the instance's unbalanced CVaR), the same shot seeds;
  * metrics are always computed on the TRUE problem (true capacities, MILP optimum):
    exact P(opt), P(feasible) from the state vector and best-feasible-of-1024-shots.
Also reported per instance: whether the unbalanced ground state is feasible / optimal.

Usage (from repo root): python experiments/e7_unbalanced.py [--workers 6]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import e2_benchmark as E2B                                                  # noqa: E402
import e2_train as E2T                                                      # noqa: E402
from restore.classical import milp_candidate                                # noqa: E402
from restore.encodings import ENCODINGS, build_encoding                     # noqa: E402
from restore.instance_sets import dev_keys, eval_keys, load                 # noqa: E402
from restore.metrics import distribution_metrics, sample_metrics, state_table  # noqa: E402
from restore.qaoa import QAOAProblem, interp, linear_ramp, optimize        # noqa: E402

SETTINGS = {"U1": dict(lam=(1.0, 1.0), unb_norm=True),
            "U2": dict(lam=(10.0, 10.0), unb_norm=False)}
SIZES = (3, 4)


def enc_of(key, name, setting):
    return build_encoding(load(key), name, capacity_mode="unbalanced", **SETTINGS[setting])


def train(name, setting):
    """E2's training procedure (e2_train.main), on the unbalanced energy."""
    probs = [QAOAProblem.from_encoding(enc_of(k, name, setting)) for k in dev_keys(E2T.F_TRAIN)]
    out = {}
    for p in (1, 2, 3):
        def mean_cvar(th):
            return float(np.mean([pr.cvar(pr.probs(th), E2T.ALPHA) for pr in probs]))
        starts = sorted(((mean_cvar(linear_ramp(p, g, b)), f"ramp({g},{b})", linear_ramp(p, g, b))
                         for g, b in itertools.product(E2T.DGAMMA, E2T.DBETA)), key=lambda s: s[0])
        cands = starts[:2]
        if p > 1:
            th_prev = np.array(out[p - 1]["theta"])
            q = p - 1
            extend = np.concatenate([th_prev[:q], [0.0], th_prev[q:], [0.0]])
            cands += [(mean_cvar(interp(th_prev)), "interp", interp(th_prev)),
                      (mean_cvar(extend), "extend", extend)]
        best = None
        for c0, label, th0 in cands:
            th, c1, nfev = optimize(probs, th0, E2T.ALPHA, E2T.TRAIN_ITERS)
            if best is None or c1 < best[1]:
                best = (th, c1, label)
        out[p] = dict(theta=best[0].tolist(), cvar_trained=best[1], start=best[2])
    return (name, setting), out


def run_job(args):
    key, name, setting, params = args
    inst = load(key)
    opt = milp_candidate(inst)["cost"]
    drop_all = float(inst.cost[:, inst.drop].sum())
    enc = enc_of(key, name, setting)
    pr = QAOAProblem.from_encoding(enc)
    tab = state_table(enc, opt)
    # ground state of the unbalanced Hamiltonian (within the valid / one-hot subspace for XY)
    cand = np.flatnonzero(tab.valid) if name == "onehot_xy" else np.arange(len(pr.diag))
    g = cand[np.argmin(pr.diag[cand])]
    base = dict(topo=key[0], rho=key[1], ftype=key[2], F=key[3], K=key[4], i=key[5], enc=name,
                setting=setting, n_qubits=enc.n_qubits,
                gs_feasible=bool(tab.feasible[g]), gs_optimal=bool(tab.optimal[g]))
    rows = []
    for p in E2B.DEPTHS:
        th_t = np.array(params[p]["theta"])
        th_r, _, nfev = optimize([pr], th_t, E2T.ALPHA, E2B.REFINE_ITERS)
        for stage, th in (("transfer", th_t), ("refined", th_r)):
            probs = pr.probs(th)
            rng = np.random.default_rng(E2B.seed_of(*key, name, p, stage))   # same seeds as E2
            idx = rng.choice(len(probs), size=E2B.SHOTS, p=probs / probs.sum())
            r = dict(base, p=p, stage=stage, nfev=nfev if stage == "refined" else 0)
            r.update(distribution_metrics(tab, probs))
            r.update(sample_metrics(tab, idx, drop_all))
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        trained = dict(ex.map(train_job, [(n, s) for n in ENCODINGS for s in SETTINGS]))
    (ROOT / "results" / "e7_params.json").write_text(json.dumps(
        {f"{n}|{s}|{p}": v for (n, s), d in trained.items() for p, v in d.items()}, indent=1), encoding="utf-8")
    print(f"training done ({time.time() - t0:.0f}s)", flush=True)

    jobs = [(key, n, s, trained[(n, s)]) for F in SIZES for key in eval_keys(F)
            for n in ENCODINGS for s in SETTINGS]
    jobs.sort(key=lambda j: -(j[0][3] * (4 if j[1] != "binary" else 2)))   # big first
    print(f"{len(jobs)} evaluation jobs", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, res in enumerate(ex.map(run_job, jobs, chunksize=1)):
            rows.extend(res)
            if (k + 1) % 48 == 0:
                print(f"  {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "e7_unbalanced.csv", index=False)

    # paired comparison with the exact (cover) Hamiltonian from E2
    e2 = pd.read_csv(ROOT / "results" / "e2_qaoa.csv")
    e2 = e2[(e2.method == "qaoa") & (e2.F.isin(SIZES))]
    kk = ["topo", "rho", "ftype", "F", "i", "enc", "p", "stage"]
    m = df.merge(e2[kk + ["p_opt", "p_feasible", "found_opt", "gap"]], on=kk, suffixes=("", "_cover"))
    print(f"paired rows: {len(m)} / {len(df)}")
    pd.set_option("display.width", 220)
    r = m[m.stage == "refined"]
    print(r.groupby(["setting", "enc", "F", "p"])[["gs_optimal", "p_opt", "p_opt_cover", "p_feasible",
                                                  "p_feasible_cover", "found_opt", "found_opt_cover",
                                                  "gap", "gap_cover"]].mean().round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


def train_job(args):
    return train(*args)


if __name__ == "__main__":
    main()
