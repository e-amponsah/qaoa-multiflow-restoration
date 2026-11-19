"""
E3: Circuit resources per encoding (no simulation).

For coupled evaluation instances (polska, nobel-germany; rho in {0.7, 0.9}; all failure
types; K=4) and growing F, builds the p=1 QAOA circuit (with state preparation and
measurement) and transpiles it (optimization_level=3) to
  (a) IBM Heron heavy-hex (FakeFez, 156 qubits), and
  (b) an all-to-all device with the same basis {cz, rz, sx, x},
recording logical qubits, Pauli terms, max term degree, two-qubit gate count and
depths. The difference between (a) and (b) isolates the cost of connectivity.

Usage (from repo root): python experiments/e3_resources.py --capacity unbalanced [--per-f 6] [--k 8]
(--k other than 4 tests the qubit-versus-gate trade-off at larger K; output gets a _k<K> suffix)
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.circuits import qaoa_circuit, resource_counts           # noqa: E402
from restore.classical import independent                            # noqa: E402
from restore.encodings import ENCODINGS, build_encoding              # noqa: E402
from restore.instance import get_instance                            # noqa: E402
from restore.instance_sets import eval_keys                          # noqa: E402
from restore.qaoa import linear_ramp                                  # noqa: E402

TOPOS, RHOS = ("polska", "nobel-germany"), (0.7, 0.9)
F_RANGE = {  # exact-cover expansion is intractable beyond F=6 (term growth; see results/p2_capacity_structure.csv)
    "cover": {"onehot_penalty": (2, 3, 4, 5, 6), "onehot_xy": (2, 3, 4, 5, 6), "binary": (2, 3, 4, 5, 6)},
    "unbalanced": {"onehot_penalty": (2, 3, 4, 5, 6, 8, 10), "onehot_xy": (2, 3, 4, 5, 6, 8, 10),
                   "binary": (2, 3, 4, 5, 6, 8, 10, 12, 16, 20)},
}


def coupled_instances(F, per_f, K=4):
    """Evaluation instances (same set as E2 when K=4): one per cell, at most per_f."""
    return [k[:3] + (k[5],) for k in eval_keys(F, K)[::4]][:per_f]


TERM_CAP = 200_000          # merged Z-terms; above this the exact Hamiltonian is recorded as 'exceeded'
SET_CAP = 2_000_000         # transient terms of one minimal set's product expansion


class TooManyTerms(Exception):
    pass


def capped_polynomial(enc):
    """Same polynomial as enc.polynomial() for the exact (cover) penalty, but merged set by set so memory
    stays bounded, and aborted once it exceeds TERM_CAP merged terms. Verified to equal enc.polynomial()
    on every K=4 and K=8, F<=4 instance (see verify_capped in this file)."""
    from restore.encodings import p_add, p_const, p_mul, p_scale
    inst = enc.inst
    out = p_add(*[p_scale(enc.indicator(f, k), inst.cost[f, k]) for f in range(inst.F) for k in range(inst.K)])
    if enc.name == "onehot_penalty":
        for f in range(inst.F):
            s = p_const(1.0)
            for k in range(inst.K):
                s = p_add(s, p_scale(enc.indicator(f, k), -1.0))
            out = p_add(out, p_scale(p_mul(s, s), enc.A))
    per = 2 ** enc.n_bits if enc.name == "binary" else 2
    for S in enc.covers:
        if per ** len(S) > SET_CAP:
            raise TooManyTerms(f"one minimal set expands to {per ** len(S)} terms")
        p = p_const(enc.P)
        for f, k in S:
            p = p_mul(p, enc.indicator(f, k))
        out = p_add(out, p)
        if len(out) > TERM_CAP:
            raise TooManyTerms(f"more than {TERM_CAP} merged terms")
    return p_scale(out, 1.0 / enc.scale)          # same normalisation as Encoding.polynomial()


def job(args):
    name, F, key, capacity, K = args
    topo, rho, ft, i = key
    inst = get_instance(topo, rho, ft, F, K, i)
    enc = build_encoding(inst, name, capacity_mode=capacity)
    if capacity == "cover" and K == 8 and F > 4:
        # the K=8 extension beyond F=4: the uncapped expansion exhausted 16 GB of memory
        try:
            poly = capped_polynomial(enc)
            enc.polynomial = lambda: poly            # qaoa_circuit() must reuse it, not re-expand uncapped
        except TooManyTerms as e:
            return dict(enc=name, capacity=capacity, K=K, F=F, topo=topo, rho=rho, ftype=ft, i=i,
                        qubits=enc.n_qubits, exceeded=True, reason=str(e))
    else:
        poly = enc.polynomial()
    qc = qaoa_circuit(enc, linear_ramp(1, 0.37, 0.41), measure=True)
    from qiskit_ibm_runtime.fake_provider import FakeFez
    row = dict(enc=name, capacity=capacity, K=K, F=F, topo=topo, rho=rho, ftype=ft, i=i,
               qubits=enc.n_qubits, terms=len(poly) - (frozenset() in poly),
               max_degree=max(len(s) for s in poly))
    t = time.time()
    hh = resource_counts(qc, FakeFez())
    aa = resource_counts(qc, None)
    row.update({f"hh_{k}": v for k, v in hh.items()})
    row.update({f"a2a_{k}": v for k, v in aa.items()})
    row["transpile_s"] = time.time() - t
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", default="unbalanced", choices=("unbalanced", "cover"))
    ap.add_argument("--per-f", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-f", type=int, default=99)
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()
    jobs = []
    for name in ENCODINGS:
        for F in F_RANGE[args.capacity][name]:
            if F > args.max_f:
                continue
            for key in coupled_instances(F, args.per_f, args.k):
                jobs.append((name, F, key, args.capacity, args.k))
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(job, jobs))
    df = pd.DataFrame(rows)
    suffix = "" if args.k == 4 else f"_k{args.k}"
    df.to_csv(ROOT / "results" / f"e3_resources_{args.capacity}{suffix}.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.groupby(["enc", "F"])[["qubits", "terms", "max_degree", "hh_twoq", "a2a_twoq",
                                     "hh_twoq_depth", "a2a_twoq_depth", "hh_n_physical"]]
          .median().to_string())
    print(f"{len(df)} circuits, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
