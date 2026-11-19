"""
E2: noiseless QAOA benchmark (exact statevector), paired across encodings and depths.

Per evaluation instance (instance_sets.eval_keys) and encoding:
  * QAOA, p in {1,2,3}:
      'transfer' - parameters trained on development instances (e2_params.json), unchanged;
      'refined'  - COBYLA refinement of the transferred angles on this instance's
                   CVaR_0.2, fixed budget of REFINE_ITERS evaluations (same for all encodings).
    Exact distribution metrics (p_valid, p_feasible, p_opt, TTS99) and S=1024 sampled
    shots (best feasible cost, gap, found optimum).
  * Simulated annealing on the same energy, 1024 reads x 100 sweeps (once per encoding).
Per instance (encoding-independent):
  * exact MILP (optimum, time), greedy CSPF gap, uniform random guessing:
    q = n_opt / K^F, P(hit optimum in 1024 uniform valid samples) = 1 - (1-q)^1024.

Usage (from repo root): python experiments/e2_benchmark.py [--pilot] [--workers 6]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.classical import greedy, milp_candidate                       # noqa: E402
from restore.encodings import build_encoding                               # noqa: E402
from restore.instance_sets import eval_keys, load                          # noqa: E402
from restore.metrics import distribution_metrics, sample_metrics, state_table, tts99  # noqa: E402
from restore.qaoa import QAOAProblem, optimize                             # noqa: E402
from restore.sa import anneal                                              # noqa: E402

# One-hot at F=6 (24 qubits) was added on 18 Nov 2026 so every encoding covers F=3-6; run with --resume to
# compute only the jobs missing from results/e2_qaoa.csv (existing rows are deterministic and kept as is).
SIZES = {"onehot_penalty": (3, 4, 5, 6), "onehot_xy": (3, 4, 5, 6), "binary": (3, 4, 5, 6)}
DEPTHS = (1, 2, 3)
SHOTS = 1024
REFINE_ITERS = 50
SA_READS, SA_SWEEPS = 1024, 100


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def run_job(args):
    key, name, params, alpha = args
    inst = load(key)
    opt = milp_candidate(inst)["cost"]
    drop_all = float(inst.cost[:, inst.drop].sum())
    enc = build_encoding(inst, name)
    pr = QAOAProblem.from_encoding(enc)
    tab = state_table(enc, opt)
    base = dict(topo=key[0], rho=key[1], ftype=key[2], F=key[3], K=key[4], i=key[5], enc=name,
                n_qubits=enc.n_qubits, n_covers=len(enc.covers), n_opt_states=int(tab.optimal.sum()))
    rows = []
    for p in DEPTHS:
        th_t = np.array(params[f"{name}|{p}"]["theta"])
        t0 = time.time()
        th_r, _, nfev = optimize([pr], th_t, alpha, REFINE_ITERS)
        t_ref = time.time() - t0
        for stage, th in (("transfer", th_t), ("refined", th_r)):
            probs = pr.probs(th)
            rng = np.random.default_rng(seed_of(*key, name, p, stage))
            idx = rng.choice(len(probs), size=SHOTS, p=probs / probs.sum())
            r = dict(base, method="qaoa", p=p, stage=stage, cvar=pr.cvar(probs, alpha),
                     nfev=nfev if stage == "refined" else 0,
                     refine_s=t_ref if stage == "refined" else 0.0)
            r.update(distribution_metrics(tab, probs))
            r.update(sample_metrics(tab, idx, drop_all))
            rows.append(r)
    z = anneal(enc, pr.diag, reads=SA_READS, sweeps=SA_SWEEPS,
               rng=np.random.default_rng(seed_of(*key, name, "sa")))
    r = dict(base, method="sa", p=np.nan, stage="sa")
    sm = sample_metrics(tab, z, drop_all)
    r.update(sm, p_opt=sm["frac_opt"], tts99=tts99(sm["frac_opt"]))
    rows.append(r)
    return rows


def classical_row(key):
    inst = load(key)
    m = milp_candidate(inst)
    g = greedy(inst)
    import itertools as it
    n_opt = 0
    for a in it.product(range(inst.K), repeat=inst.F):
        from restore.instance import evaluate
        ev = evaluate(inst, a)
        n_opt += ev["feasible"] and abs(ev["cost"] - m["cost"]) <= 1e-9
    q = n_opt / inst.K ** inst.F
    return dict(topo=key[0], rho=key[1], ftype=key[2], F=key[3], K=key[4], i=key[5],
                opt_cost=m["cost"], milp_s=m["time_s"], opt_dropped=m["n_dropped"],
                greedy_gap=(g["cost"] - m["cost"]) / m["cost"], greedy_optimal=abs(g["cost"] - m["cost"]) <= 1e-9,
                n_opt_assign=n_opt, uniform_p_opt=q, uniform_hit_1024=1 - (1 - q) ** SHOTS,
                uniform_tts99=tts99(q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true",
                    help="run only (instance, encoding) jobs missing from results/e2_qaoa.csv and append them")
    ap.add_argument("--reverse", action="store_true",
                    help="process the job list from the other end (to split the work with a second machine)")
    args = ap.parse_args()
    P = json.loads((ROOT / "results" / "e2_params.json").read_text(encoding="utf-8"))
    done, old_q, old_c = set(), None, None
    if args.resume:
        old_q = pd.read_csv(ROOT / "results" / "e2_qaoa.csv")
        old_c = pd.read_csv(ROOT / "results" / "e2_classical.csv")
        partial = ROOT / "results" / "e2_qaoa_resume_partial.csv"   # checkpoint of an interrupted resume
        if partial.exists():
            old_q = pd.concat([old_q, pd.read_csv(partial)], ignore_index=True)
        done = {(t, float(r), f, int(F), int(K), int(i), e) for t, r, f, F, K, i, e in
                old_q[["topo", "rho", "ftype", "F", "K", "i", "enc"]].drop_duplicates().itertuples(index=False)}
    jobs, ckeys = [], set()
    for name, Fs in SIZES.items():
        for F in Fs:
            if args.pilot and F > 4:
                continue
            keys = eval_keys(F, per_cell=4)
            if args.pilot:                       # pilot: first instance of each cell
                keys = keys[::4]
            for key in keys:
                if (key[0], float(key[1]), key[2], int(key[3]), int(key[4]), int(key[5]), name) in done:
                    continue
                jobs.append((key, name, P["params"], P["alpha"]))
                ckeys.add(key)
    if args.resume:   # classical rows are per instance; compute only instances not yet present
        have = {(t, float(r), f, int(F), int(K), int(i)) for t, r, f, F, K, i in
                old_c[["topo", "rho", "ftype", "F", "K", "i"]].itertuples(index=False)}
        ckeys = {k for k in ckeys if (k[0], float(k[1]), k[2], int(k[3]), int(k[4]), int(k[5])) not in have}
    jobs.sort(key=lambda j: -(j[0][3] * (4 if j[1] != "binary" else 2)))   # big first
    if args.reverse:
        jobs.reverse()
    print(f"{len(jobs)} QAOA/SA jobs, {len(ckeys)} instances", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, res in enumerate(ex.map(run_job, jobs, chunksize=1)):
            rows.extend(res)
            if args.resume:                      # checkpoint every finished job
                pd.DataFrame(res).to_csv(partial, mode="a", header=not partial.exists(), index=False)
                print(f"  {k + 1}/{len(jobs)} jobs ({time.time() - t0:.0f}s)", flush=True)
            elif (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(jobs)} jobs ({time.time() - t0:.0f}s)", flush=True)
        crow = list(ex.map(classical_row, sorted(ckeys)))
    tag = "_pilot" if args.pilot else ""
    new_q, new_c = pd.DataFrame(rows), pd.DataFrame(crow)
    if args.resume:
        new_q = pd.concat([old_q, new_q], ignore_index=True)
        new_c = pd.concat([old_c, new_c], ignore_index=True) if len(new_c) else old_c
    new_q.to_csv(ROOT / "results" / f"e2_qaoa{tag}.csv", index=False)
    new_c.to_csv(ROOT / "results" / f"e2_classical{tag}.csv", index=False)
    if args.resume and partial.exists():
        partial.unlink()                         # its rows are now in e2_qaoa.csv
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
