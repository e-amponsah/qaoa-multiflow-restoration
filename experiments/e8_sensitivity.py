"""
E8: Is the encoding ranking an artefact of the optimization budget or the penalty weights?

Design fixed BEFORE running (18 Nov 2026); the outcome is reported whatever it is.
Question: with the exact penalty, does the median-amplification ranking
binary > one-hot + XY > one-hot + penalty, and one-hot + penalty below uniform guessing,
hold under each variant below? Secondary: how much does each variant change P(opt)?

Instances: E2's evaluation instances at F in {3, 4} (48 each), K = 4, depth p = 3, all three
encodings, i.e. exactly the E2/E7 pairing. Variants (angles always chosen by the instance's
CVaR_0.2, never by P(opt)):
  V0 base      : E2 protocol, transferred angles + COBYLA 50 (must reproduce e2_qaoa.csv)
  V1 budget    : transferred angles + COBYLA 200 (4x budget)
  V2 multistart: best CVaR among {V1} and 3 random linear-ramp starts + COBYLA 200 each;
                 random starts draw d_gamma log-uniform in [0.5, 64] and d_beta uniform in
                 [0.05, 1.5], the ranges of E2's training grid (fixed seeds)
  V3 penalty2x : P = 2.2 C_drop (and A = 2.2 max_f c_f,drop for one-hot + penalty), i.e. twice
                 the weights of the paper; transferred angles + COBYLA 200. Still satisfies the
                 Proposition (P > C_drop, A > max drop cost).
Metrics on the TRUE problem from the state vector: P(opt), P(feasible), amplification P(opt)/q.

Usage (from repo root): python experiments/e8_sensitivity.py [--workers 6]
"""

from __future__ import annotations

import argparse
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
from restore.classical import milp_candidate                                # noqa: E402
from restore.encodings import ENCODINGS, build_encoding                     # noqa: E402
from restore.instance_sets import eval_keys, load                           # noqa: E402
from restore.metrics import distribution_metrics, state_table               # noqa: E402
from restore.qaoa import QAOAProblem, linear_ramp, optimize                 # noqa: E402

SIZES, P_DEPTH, ALPHA = (3, 4), 3, 0.2
BASE_ITERS, BIG_ITERS, N_RANDOM = 50, 200, 3
PEN_MULT = 2.0


def run_job(args):
    key, name, theta_t = args
    inst = load(key)
    opt = milp_candidate(inst)["cost"]
    enc = build_encoding(inst, name)
    pr = QAOAProblem.from_encoding(enc)
    tab = state_table(enc, opt)
    base = dict(topo=key[0], rho=key[1], ftype=key[2], F=key[3], K=key[4], i=key[5], enc=name,
                p=P_DEPTH, n_opt_states=int(tab.optimal.sum()), q=float(tab.optimal.sum()) / inst.K ** inst.F)
    rows = []

    def record(variant, problem, theta, cvar, nfev):
        r = dict(base, variant=variant, cvar=cvar, nfev=nfev)
        r.update(distribution_metrics(tab, problem.probs(theta)))
        rows.append(r)

    th0, c0, n0 = optimize([pr], theta_t, ALPHA, BASE_ITERS)
    record("V0_base", pr, th0, c0, n0)
    th1, c1, n1 = optimize([pr], theta_t, ALPHA, BIG_ITERS)
    record("V1_budget", pr, th1, c1, n1)
    best_c, best_th, total_nfev = c1, th1, n1
    rng = np.random.default_rng(E2B.seed_of(*key, name, "e8_random"))
    for _ in range(N_RANDOM):
        dg = float(np.exp(rng.uniform(np.log(0.5), np.log(64.0))))
        db = float(rng.uniform(0.05, 1.5))
        th, c, n = optimize([pr], linear_ramp(P_DEPTH, dg, db), ALPHA, BIG_ITERS)
        total_nfev += n
        if c < best_c:                      # selection by CVaR only, never by P(opt)
            best_c, best_th = c, th
    record("V2_multistart", pr, best_th, best_c, total_nfev)
    enc2 = build_encoding(inst, name)
    enc2.P *= PEN_MULT
    enc2.A *= PEN_MULT
    pr2 = QAOAProblem.from_encoding(enc2)
    assert not np.allclose(pr2.diag, pr.diag), "penalty scaling had no effect"
    th3, c3, n3 = optimize([pr2], theta_t, ALPHA, BIG_ITERS)
    record("V3_penalty2x", pr2, th3, c3, n3)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    P = json.loads((ROOT / "results" / "e2_params.json").read_text(encoding="utf-8"))
    assert abs(P["alpha"] - ALPHA) < 1e-12
    jobs = [(key, name, np.array(P["params"][f"{name}|{P_DEPTH}"]["theta"]))
            for F in SIZES for key in eval_keys(F, per_cell=4) for name in ENCODINGS]
    print(f"{len(jobs)} jobs", flush=True)
    t0, rows = time.time(), []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, res in enumerate(ex.map(run_job, jobs, chunksize=1)):
            rows.extend(res)
            if (k + 1) % 24 == 0:
                print(f"  {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df["amp"] = df.p_opt / df.q
    df.to_csv(ROOT / "results" / "e8_sensitivity.csv", index=False)
    # V0 must reproduce E2 (same instances, angles, budget, deterministic COBYLA)
    e2 = pd.read_csv(ROOT / "results" / "e2_qaoa.csv")
    e2 = e2[(e2.method == "qaoa") & (e2.stage == "refined") & (e2.p == P_DEPTH) & e2.F.isin(SIZES)]
    k = ["topo", "rho", "ftype", "F", "i", "enc"]
    m = df[df.variant == "V0_base"].merge(e2[k + ["p_opt"]], on=k, suffixes=("", "_e2"))
    print(f"V0 vs E2: {len(m)} paired rows, max |dP(opt)| = {np.abs(m.p_opt - m.p_opt_e2).max():.2e}")
    print(df.groupby(["F", "enc", "variant"]).amp.median().unstack().round(3))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
