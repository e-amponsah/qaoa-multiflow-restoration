"""
E4: QAOA under realistic device noise (IBM Heron r2 calibration snapshot, FakeFez).

For each configuration (encoding, F) and p in {1,2}: on 12 evaluation instances
(one per cell, same keys as E2), the per-instance refined angles are recomputed with
exactly the E2 procedure (transferred angles + COBYLA, 50 evaluations; deterministic)
and checked against E2's noiseless P(opt). The circuit is transpiled to FakeFez
(optimization_level=3, fixed seed) and sampled with AerSimulator.from_backend(FakeFez())
(gate, readout and thermal-relaxation noise from the snapshot), 4096 shots, no error
mitigation. The simulation method is fixed to 'statevector' (Monte-Carlo noise
trajectories, one per shot), an unbiased sampler of the same noisy channel. Aer's
'automatic' choice is density_matrix for these sizes, which costs 4^n and is
impractical at 12 qubits. Reported: noisy P(opt), P(feasible), retention = noisy/noiseless P(opt),
amplification over uniform guessing, the transpiled two-qubit gate count, and the
estimated success probability ESP (product of calibrated gate/readout fidelities).

Circuits with more than MAX_TWOQ transpiled two-qubit gates are not noise-simulated
(simulated=False, noisy metrics empty): trajectory cost grows with gates x shots and a
single such circuit takes an estimated 17-55 h here. Their ESP is still computed and
reported (1e-22 to 1e-153), so the exclusion is visible in the results. The cap sits in a gap of the observed sizes (all
other circuits <= 8.7k gates, the four excluded binary F=6 instances >= 15.5k at p=1).

Each finished job is appended to results/e4_noise_jobs.csv immediately; a rerun skips
jobs already there (so a crashed worker costs one job, not the run). The final table
results/e4_noise.csv is assembled from that file.

Usage (from repo root): python experiments/e4_noise.py [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.circuits import estimated_success_probability, qaoa_circuit                                   # noqa: E402
from restore.classical import milp_candidate                                # noqa: E402
from restore.encodings import build_encoding                                # noqa: E402
from restore.instance_sets import eval_keys, load                           # noqa: E402
from restore.metrics import distribution_metrics, state_table               # noqa: E402
from restore.qaoa import QAOAProblem, optimize                              # noqa: E402

CONFIGS = [("binary", 3), ("binary", 4), ("binary", 5), ("binary", 6),
           ("onehot_xy", 3), ("onehot_penalty", 3)]
DEPTHS = (1, 2)
SHOTS = 4096
REFINE_ITERS = 50          # must equal e2_benchmark.REFINE_ITERS
THREADS = 4                # Aer threads per worker (4 workers x 4 = 16 logical cores)
MAX_TWOQ = 10_000          # noise-simulate only circuits up to this many two-qubit gates


def job(args):
    key, name, params, alpha, esp_only = args
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez

    inst = load(key)
    opt = milp_candidate(inst)["cost"]
    enc = build_encoding(inst, name)
    pr = QAOAProblem.from_encoding(enc)
    tab = state_table(enc, opt)
    backend = FakeFez()
    sim = AerSimulator.from_backend(backend)
    rows = []
    for p in DEPTHS:
        th, _, _ = optimize([pr], np.array(params[f"{name}|{p}"]["theta"]), alpha, REFINE_ITERS)
        ideal = distribution_metrics(tab, pr.probs(th))
        qc = qaoa_circuit(enc, th, measure=True)
        tq = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=11)
        twoq = sum(v for k, v in tq.count_ops().items() if k in ("cz", "cx", "ecr"))
        base = dict(topo=key[0], rho=key[1], ftype=key[2], F=key[3], i=key[5], enc=name, p=p,
                    n_qubits=enc.n_qubits, twoq=twoq, depth=tq.depth(),
                    esp=estimated_success_probability(tq, backend),
                    ideal_p_opt=ideal["p_opt"], ideal_p_feasible=ideal["p_feasible"])
        if esp_only or twoq > MAX_TWOQ:
            rows.append(dict(base, simulated=False, noisy_p_opt=np.nan, noisy_p_feasible=np.nan,
                             noisy_p_valid=np.nan, noisy_found_opt=np.nan))
            continue
        seed = zlib.crc32("|".join(map(str, (*key, name, p))).encode())
        counts = sim.run(tq, shots=SHOTS, seed_simulator=seed, method="statevector",
                         max_parallel_threads=THREADS).result().get_counts()
        z = np.array([int(b.replace(" ", ""), 2) for b in counts])          # bitstring -> basis index
        w = np.array(list(counts.values()), dtype=float)
        t = state_table(enc, opt, z)
        p_opt = float(w[t.optimal].sum() / SHOTS)
        rows.append(dict(base, simulated=True, noisy_p_opt=p_opt, noisy_p_feasible=float(w[t.feasible].sum() / SHOTS),
                         noisy_p_valid=float(w[t.valid].sum() / SHOTS),
                         noisy_found_opt=bool(t.optimal.any())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-config", type=int, default=12)
    args = ap.parse_args()
    P = json.loads((ROOT / "results" / "e2_params.json").read_text(encoding="utf-8"))
    part = ROOT / "results" / "e4_noise_jobs.csv"
    kk = ["topo", "rho", "ftype", "F", "i", "enc", "p"]

    def key_of(r):
        return next(k for k in eval_keys(int(r.F)) if (k[0], k[1], k[2], k[5]) == (r.topo, r.rho, r.ftype, r.i))

    done = set()
    if part.exists():
        d = pd.read_csv(part)
        # rows written before ESP existed: rebuild the identical transpiled circuit, add ESP only
        if "esp" not in d.columns:
            need = d[["topo", "rho", "ftype", "F", "i", "enc"]].drop_duplicates()
            back = [(key_of(r), r.enc, P["params"], P["alpha"], True) for r in need.itertuples()]
            print(f"computing ESP for {len(back)} earlier instances", flush=True)
            with ProcessPoolExecutor(args.workers) as ex:
                e = pd.DataFrame([r for res in ex.map(job, back) for r in res])
            chk = d.merge(e[kk + ["twoq", "esp"]], on=kk, suffixes=("", "_re"), how="left")
            assert len(chk) == len(d) and (chk.twoq == chk.twoq_re).all(),                 "rebuilt circuits differ from the simulated ones"
            d = chk.drop(columns="twoq_re")
            d["simulated"] = True
            d = d[list(e.columns)]                      # canonical column order
            d.to_csv(part, index=False)
        done = {(r.topo, r.rho, r.ftype, r.F, r.i, r.enc) for r in d.itertuples()}
    jobs = []
    for name, F in CONFIGS:
        for key in eval_keys(F)[::4][: args.per_config]:
            if (key[0], key[1], key[2], key[3], key[5], name) not in done:
                jobs.append((key, name, P["params"], P["alpha"], False))
    print(f"{len(jobs)} jobs to run ({len(done)} already done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs)):
            out = pd.DataFrame(fut.result())
            if part.exists():
                out = out[pd.read_csv(part, nrows=0).columns]   # match the file header
            out.to_csv(part, mode="a", header=not part.exists(), index=False)
            print(f"  {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.read_csv(part).sort_values(kk).reset_index(drop=True)

    # consistency check against E2 (noiseless refined P(opt) must match)
    e2 = pd.read_csv(ROOT / "results" / "e2_qaoa.csv")
    e2 = e2[(e2.method == "qaoa") & (e2.stage == "refined")][["topo", "rho", "ftype", "F", "i", "enc", "p", "p_opt"]]
    m = df.merge(e2, on=["topo", "rho", "ftype", "F", "i", "enc", "p"], how="left")
    dev = (m.ideal_p_opt - m.p_opt).abs().max()
    print(f"max |ideal P(opt) - E2 P(opt)| = {dev:.2e}  (rows matched: {m.p_opt.notna().sum()}/{len(m)})")

    c = pd.read_csv(ROOT / "results" / "e2_classical.csv")[["topo", "rho", "ftype", "F", "i", "uniform_p_opt"]]
    df = df.merge(c, on=["topo", "rho", "ftype", "F", "i"], how="left")
    df["retention"] = df.noisy_p_opt / df.ideal_p_opt
    df["noisy_amp"] = df.noisy_p_opt / df.uniform_p_opt
    df.to_csv(ROOT / "results" / "e4_noise.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.groupby(["enc", "F", "p"])[["n_qubits", "twoq", "ideal_p_opt", "noisy_p_opt", "retention",
                                         "noisy_amp", "noisy_p_valid", "noisy_p_feasible"]].median().round(4).to_string())
    print(f"{len(df)} rows, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
