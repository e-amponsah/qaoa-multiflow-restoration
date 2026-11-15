"""
E6: Candidate-restriction loss as a function of the number of options K.

On the SAME failure scenarios as the quantum benchmark (instance_sets.eval_keys: coupled
instances, polska / nobel-germany, rho in {0.7, 0.9}, all failure types, built with K=4),
each flow's candidate set is varied while everything else is held fixed:
    K' in {2, 3, 4, 6, 8}  (K'-1 bandwidth-pruned Yen paths + 'drop').
K' < 4 truncates the instance's own candidate list; K' > 4 extends it with further paths
from the identical generator (Yen over links whose residual can carry the flow). If a
flow has fewer than K'-1 such paths, the missing slots are filled with copies of 'drop'
(which cannot change the optimum). The drop cost big_m is kept at the K=4 instance's
value, so the objective is identical for every K' and the arc-based (any-path) MILP is a
single, K-independent reference. Restriction loss = (OPT_cand(K') - OPT_arc) / OPT_arc.

Usage (from repo root): python experiments/e6_candidate_restriction.py [--workers 8]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.classical import milp_arc, milp_candidate                     # noqa: E402
from restore.instance import _yen, network_state, path_edges, path_latency  # noqa: E402
from restore.instance_sets import eval_keys, load                          # noqa: E402

K_VALUES = (2, 3, 4, 6, 8)
F_VALUES = (3, 4, 5, 6, 8)
TOL = 1e-12


def with_k(inst, Kp: int):
    """The same scenario with Kp options per flow (see module docstring)."""
    post = inst.post_graph
    st = network_state(inst.topo, inst.rho)
    d_max = inst.meta["d_max"]
    paths = []
    for f in range(inst.F):
        need = inst.load_coef[f]
        H = nx.subgraph_view(post, filter_edge=lambda u, v, nd=need: post[u][v]["residual"] >= nd - TOL)
        ps = _yen(H, int(inst.flow_src[f]), int(inst.flow_dst[f]), Kp - 1)
        m = min(len(ps), inst.K - 1)
        assert ps[:m] == inst.paths[f][:m], "regenerated candidates differ from the instance's"
        paths.append(ps)
    edges = sorted({e for ps in paths for p in ps for e in path_edges(p)})
    eidx = {e: j for j, e in enumerate(edges)}
    cost = np.tile((inst.big_m * inst.load_coef)[:, None], (1, Kp))      # every slot starts as 'drop'
    usage = np.zeros((inst.F, Kp, len(edges)))
    n_real = []
    for f, ps in enumerate(paths):
        n_real.append(len(ps))
        for k, p in enumerate(ps):
            cost[f, k] = inst.load_coef[f] * path_latency(post, p) / inst.latency_ref[f]
            for e in path_edges(p):
                usage[f, k, eidx[e]] = 1.0
    residual = np.array([post[u][v]["residual"] for u, v in edges])
    capacity = np.array([st.capacity[e] for e in edges]) / d_max
    out = replace(inst, K=Kp, paths=paths, cost=cost, edges=edges, usage=usage,
                  residual=residual, capacity=capacity)
    return out, n_real


def job(key):
    inst = load(key)
    arc = milp_arc(inst)
    base = milp_candidate(inst)["cost"]
    rows = []
    for Kp in K_VALUES:
        ik, n_real = with_k(inst, Kp)
        m = milp_candidate(ik)
        if Kp == inst.K:
            assert abs(m["cost"] - base) <= 1e-9, "K'=4 rebuild must reproduce the instance optimum"
        rows.append(dict(topo=key[0], rho=key[1], ftype=key[2], F=key[3], i=key[5], K=Kp,
                         opt_cand=m["cost"], opt_arc=arc["cost"], cand_optimal=m["optimal"],
                         arc_optimal=arc["optimal"],
                         loss=(m["cost"] - arc["cost"]) / arc["cost"],
                         n_dropped=m["n_dropped"], arc_dropped=int(sum(arc["dropped"])),
                         min_real_paths=min(n_real), mean_real_paths=float(np.mean(n_real)),
                         search_space=float(np.prod([Kp] * inst.F)), milp_s=m["time_s"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    keys = [k for F in F_VALUES for k in eval_keys(F)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame([r for res in ex.map(job, keys, chunksize=2) for r in res])
    assert df.cand_optimal.all() and df.arc_optimal.all(), "a MILP did not prove optimality"
    assert (df.loss > -1e-9).all(), "candidate optimum below the any-path optimum"
    df.to_csv(ROOT / "results" / "e6_candidate_restriction.csv", index=False)
    pd.set_option("display.width", 200)
    g = df.groupby(["F", "K"]).agg(n=("loss", "size"), loss_mean=("loss", "mean"),
                                   loss_p90=("loss", lambda x: x.quantile(0.9)), loss_max=("loss", "max"),
                                   zero_loss=("loss", lambda x: (x <= 1e-9).mean()))
    print(g.round(4).to_string())
    print(df.groupby("K").agg(loss_mean=("loss", "mean"), zero_loss=("loss", lambda x: (x <= 1e-9).mean()),
                              min_paths_mean=("min_real_paths", "mean")).round(4).to_string())
    print(f"{len(keys)} scenarios, {len(df)} rows, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
