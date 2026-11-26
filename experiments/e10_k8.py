"""
E10: Does the encoding ranking hold at K = 8 candidate options per flow?

Design fixed BEFORE running (25 Nov 2026); the outcome is reported whatever it is.
Pre-stated question: at K = 8, F = 3, p = 3 (E2 protocol), does median amplification keep the order
binary > one-hot + XY > one-hot + penalty, with one-hot + penalty below uniform guessing?
Secondary: the same at p = 1, 2; P(feasible); TTS-like shot counts; MILP / greedy / SA context.

Why K = 8, F = 3: K = 8 is the other power of two in the paper (binary stays valid by construction) and the
setting where candidate-restriction loss nearly vanishes (E6) and binary's gate penalty appears (E3).
F = 3 gives 24 one-hot qubits, the largest size simulated exactly in E2.

Protocol = E2, adapted only where the qubit count forces it:
  * instances: eval_keys(F=3, K=8): 4 coupled instances per (network, rho, failure type) cell, 48 in total;
  * angles: trained with E2's procedure (ramp grid, INTERP/extend starts, COBYLA 300, CVaR_0.2) on the K = 8
    development instances at F = 2 (16 one-hot qubits) instead of F = 3, because averaging 12 instances of 24
    qubits per evaluation is impractical; they are transferred to F = 3 unchanged, as E2 transfers F = 3 to F = 6;
  * per instance: transferred angles and COBYLA 50 refinement at p = 1, 2, 3; exact statevector metrics; SA.
The job function is E2's own (experiments/e2_benchmark.run_job), so nothing else differs.

Modes (from repo root):
  python experiments/e10_k8.py all --workers 2   # everything below in order, in parallel; resumable
  python experiments/e10_k8.py selftest      # rerun one published K=4 E2 job; deterministic rows must match
  python experiments/e10_k8.py train         # -> results/e10_params.json
  python experiments/e10_k8.py jobs          # -> results/e10/jobs.txt (one line per (instance, encoding))
  python experiments/e10_k8.py job N         # -> results/e10/job_N.csv   (one job; lets several machines share the work)
  python experiments/e10_k8.py classical     # -> results/e10/classical.csv
  python experiments/e10_k8.py merge         # -> results/e10_qaoa.csv, results/e10_classical.csv + summary
"""

from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per job
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import e2_benchmark as E2B                                                   # noqa: E402
import e2_train as E2T                                                       # noqa: E402
from restore.encodings import ENCODINGS, build_encoding                      # noqa: E402
from restore.instance_sets import dev_keys, eval_keys, load                  # noqa: E402
from restore.qaoa import QAOAProblem, interp, linear_ramp, optimize          # noqa: E402

K, F_EVAL, F_TRAIN = 8, 3, 2
TAG = "e10"
OUT = ROOT / "results" / TAG
PARAMS = ROOT / "results" / f"{TAG}_params.json"


def keys():
    return list(eval_keys(F_EVAL, K=K, per_cell=4))


def job_list():
    return [(list(k), name) for k in keys() for name in ENCODINGS]


def selftest():
    """Rerun the first published K=4, F=3 E2 job for every encoding and compare with results/e2_qaoa.csv.

    Pass rule (fixed before any E10 result existed): every deterministic row
    (transferred angles, SA) must match to 1e-9. Rows after the COBYLA-50 refinement are reported, not required
    to match: last-bit floating-point differences between platforms (observed: Linux vs Windows) can move
    COBYLA to a different, equally good point of a flat CVaR landscape (|dCVaR| <= 1.1e-4, |dP(opt)| <= 8e-4)."""
    P = json.loads((ROOT / "results" / "e2_params.json").read_text(encoding="utf-8"))
    key = eval_keys(3, per_cell=4)[0]
    e2 = pd.read_csv(ROOT / "results" / "e2_qaoa.csv")
    det, ref_p, ref_c = 0.0, 0.0, 0.0
    for name in ENCODINGS:
        rows = pd.DataFrame(E2B.run_job((key, name, P["params"], P["alpha"])))
        ref = e2[(e2.topo == key[0]) & (e2.rho == key[1]) & (e2.ftype == key[2]) & (e2.F == key[3])
                 & (e2.i == key[5]) & (e2.enc == name)]
        k = ["method", "p", "stage"]
        m = rows.merge(ref, on=k, suffixes=("", "_ref"))
        assert len(m) == len(ref) == 7, (name, len(m), len(ref))
        dp = (m.p_opt - m.p_opt_ref).abs()
        refined = m.stage == "refined"
        det = max(det, float(dp[~refined].max()))
        ref_p = max(ref_p, float(dp[refined].max()))
        ref_c = max(ref_c, float((m.cvar - m.cvar_ref).abs()[refined].max()))
    print(f"selftest: deterministic rows (transfer, SA) max |dP(opt)| = {det:.2e}")
    print(f"selftest: refined rows (platform-dependent) max |dP(opt)| = {ref_p:.2e}, max |dCVaR| = {ref_c:.2e}")
    if det > 1e-9:
        raise SystemExit("selftest FAILED: deterministic rows do not reproduce the published results")
    print("selftest passed")


def train():
    """E2's training procedure, verbatim, on the K=8 development instances at F=2."""
    dk = list(dev_keys(F_TRAIN, K=K))
    print(f"{len(dk)} development instances at F={F_TRAIN}, K={K}", flush=True)
    out = {"alpha": E2T.ALPHA, "F_train": F_TRAIN, "K": K, "train_keys": [list(k) for k in dk], "params": {}}
    for name in ENCODINGS:
        probs = [QAOAProblem.from_encoding(build_encoding(load(k), name)) for k in dk]
        for p in (1, 2, 3):
            t0 = time.time()

            def mean_cvar(th):
                return float(np.mean([pr.cvar(pr.probs(th), E2T.ALPHA) for pr in probs]))
            starts = [(mean_cvar(linear_ramp(p, g, b)), f"ramp({g},{b})", linear_ramp(p, g, b))
                      for g, b in itertools.product(E2T.DGAMMA, E2T.DBETA)]
            starts.sort(key=lambda s: s[0])
            cands = starts[:2]
            if p > 1:
                th_prev = np.array(out["params"][f"{name}|{p - 1}"]["theta"])
                q = p - 1
                extend = np.concatenate([th_prev[:q], [0.0], th_prev[q:], [0.0]])
                cands.append((mean_cvar(interp(th_prev)), "interp", interp(th_prev)))
                cands.append((mean_cvar(extend), "extend", extend))
            best = None
            for c0, label, th0 in cands:
                th, c1, nfev = optimize(probs, th0, E2T.ALPHA, E2T.TRAIN_ITERS)
                if best is None or c1 < best[1]:
                    best = (th, c1, nfev, label, c0)
            th, c1, nfev, label, c0 = best
            out["params"][f"{name}|{p}"] = dict(theta=th.tolist(), cvar_start=c0, cvar_trained=c1,
                                                start=label, nfev=nfev)
            print(f"{name:15s} p={p}: {label:14s} CVaR {c0:.4f} -> {c1:.4f} [{nfev} evals, "
                  f"{time.time() - t0:.0f}s]", flush=True)
    PARAMS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {PARAMS}")


def write_jobs():
    OUT.mkdir(parents=True, exist_ok=True)
    jl = job_list()
    (OUT / "jobs.txt").write_text("\n".join(json.dumps(j) for j in jl) + "\n", encoding="utf-8")
    (OUT / "job_ids.txt").write_text("\n".join(str(i) for i in range(len(jl))) + "\n", encoding="utf-8")
    (OUT / "logs").mkdir(exist_ok=True)
    print(f"{len(jl)} jobs ({len(keys())} instances x {len(ENCODINGS)} encodings) -> {OUT / 'jobs.txt'}")


def run_one(n: int):
    P = json.loads(PARAMS.read_text(encoding="utf-8"))
    key, name = json.loads((OUT / "jobs.txt").read_text(encoding="utf-8").splitlines()[n])
    t0 = time.time()
    rows = E2B.run_job((tuple(key), name, P["params"], P["alpha"]))
    pd.DataFrame(rows).to_csv(OUT / f"job_{n}.csv", index=False)
    print(f"job {n}: {name} {key} done in {time.time() - t0:.0f}s")


def classical():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [E2B.classical_row(k) for k in keys()]
    pd.DataFrame(rows).to_csv(OUT / "classical.csv", index=False)
    print(f"{len(rows)} classical rows")


def merge():
    n = len((OUT / "jobs.txt").read_text(encoding="utf-8").splitlines())
    missing = [i for i in range(n) if not (OUT / f"job_{i}.csv").exists()]
    if missing:
        (OUT / "missing.txt").write_text("\n".join(map(str, missing)) + "\n", encoding="utf-8")
        raise SystemExit(f"{len(missing)} jobs missing (listed in results/e10/missing.txt): {missing[:20]}; "
                         "rerun: python experiments/e10_k8.py all (finished jobs are skipped)")
    q = pd.concat([pd.read_csv(OUT / f"job_{i}.csv") for i in range(n)], ignore_index=True)
    c = pd.read_csv(OUT / "classical.csv")
    assert (q.groupby(["topo", "rho", "ftype", "F", "i", "enc"]).size() == 7).all()
    q.to_csv(ROOT / "results" / f"{TAG}_qaoa.csv", index=False)
    c.to_csv(ROOT / "results" / f"{TAG}_classical.csv", index=False)
    k = ["topo", "rho", "ftype", "F", "i"]
    m = q.merge(c[k + ["uniform_p_opt"]], on=k)
    m["amp"] = m.p_opt / m.uniform_p_opt
    r = m[(m.method == "qaoa") & (m.stage == "refined")]
    med = r.groupby(["p", "enc"]).amp.median().unstack("enc")
    print(med.round(3))
    p3 = med.loc[3]
    ok = p3["binary"] > p3["onehot_xy"] > p3["onehot_penalty"] and p3["onehot_penalty"] < 1
    print(f"pre-stated question (p=3): ranking holds = {ok}")


def _work(n: int):
    t0 = time.time()
    run_one(n)
    return n, time.time() - t0


def run_all(workers: int):
    """Whole experiment on one machine: selftest, train, job list, classical baselines, all jobs in parallel
    (longest first; finished jobs are skipped, so rerunning after an interruption resumes), merge."""
    OUT.mkdir(parents=True, exist_ok=True)
    selftest()
    if not PARAMS.exists():
        train()
    if not (OUT / "jobs.txt").exists():
        write_jobs()
    if not (OUT / "classical.csv").exists():
        classical()
    jobs = [json.loads(l) for l in (OUT / "jobs.txt").read_text(encoding="utf-8").splitlines()]
    todo = sorted((i for i in range(len(jobs)) if not (OUT / f"job_{i}.csv").exists()),
                  key=lambda i: jobs[i][1] == "binary")          # one-hot (24 qubits) first, binary (9) last
    done = len(jobs) - len(todo)
    print(f"{done} of {len(jobs)} jobs already done; running {len(todo)} with {workers} workers", flush=True)
    with mp.Pool(workers, maxtasksperchild=1) as pool:
        for n, dt in pool.imap_unordered(_work, todo):
            done += 1
            print(f"{time.strftime('%H:%M:%S')}  job {n} ({jobs[n][1]}) {dt / 60:.1f} min  [{done}/{len(jobs)}]",
                  flush=True)
    merge()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "all":
        run_all(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2)
    else:
        {"selftest": selftest, "train": train, "jobs": write_jobs, "classical": classical, "merge": merge}.get(
            mode, lambda: run_one(int(sys.argv[2])) if mode == "job" else sys.exit(__doc__))()
