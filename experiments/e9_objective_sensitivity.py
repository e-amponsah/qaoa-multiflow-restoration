"""
E9: Is the encoding ranking sensitive to two modelling choices of the restoration problem?

Design fixed BEFORE running (25 Nov 2026); the outcome is reported whatever it is.
Pre-stated question: with the exact penalty, does median amplification keep the order
binary > one-hot + XY > one-hot + penalty, with one-hot + penalty below uniform guessing, in every variant
and F? Secondary: how often does the variant change the restoration problem itself?

Instances: E2's evaluation instances at F in {3, 4} (48 each), K = 4. Same failure and same decision flows
in every variant. Variants:
  base      : the published instance (drop factor 2, non-decision flows pre-routed largest demand first)
  drop1p5   : drop cost factor 1.5 instead of 2 (c_{f,K} = 1.5 * d_f * max stretch); nothing else changes
  drop3     : drop cost factor 3
  order_rnd : non-decision disrupted flows pre-routed in a random order (seeded per instance) instead of
              largest demand first; residual capacities, bandwidth-pruned candidates and costs (factor 2)
              are recomputed. If a decision flow no longer has K-1 pruned candidates, the instance is
              recorded as 'lost_candidates' and not run (the draw would have been rejected).
P = 1.1 C_drop and A = 1.1 max drop follow each variant's costs, so Proposition 1 holds in every variant.
QAOA: E2 protocol at p = 3 (transferred angles + COBYLA 50, selection by CVaR); metrics on each variant's
TRUE problem (its own MILP optimum): P(opt), P(feasible), amplification P(opt)/q, q = n_opt / K^F.
Classical per instance and variant: coupled?, MILP optimum, its dropped flows and restored demand, and
(drop variants) whether the base optimal assignment is still optimal.

Check built into the script: rebuilding every instance with the ORIGINAL order must reproduce the published
instance exactly (costs, paths, residuals); otherwise the script stops.

Usage (from repo root): python experiments/e9_objective_sensitivity.py [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.classical import independent, milp_candidate                        # noqa: E402
from restore.encodings import ENCODINGS, build_encoding                          # noqa: E402
from restore.instance import (FEAS_TOL, Instance, _cspf, _yen, edge_key, evaluate,  # noqa: E402
                              network_state, path_edges, path_latency)
from restore.instance_sets import eval_keys, load                                # noqa: E402
from restore.metrics import distribution_metrics, state_table                    # noqa: E402
from restore.qaoa import QAOAProblem, optimize                                   # noqa: E402

SIZES, P_DEPTH, ALPHA, ITERS = (3, 4), 3, 0.2, 50
VARIANTS = ("base", "drop1p5", "drop3", "order_rnd")


def with_drop_factor(inst: Instance, m: float) -> Instance:
    cost = inst.cost.copy()
    cost[:, inst.drop] *= m / 2.0          # published instances use factor 2
    return replace(inst, cost=cost, big_m=inst.big_m * m / 2.0)


def rebuild(inst: Instance, order: str, seed: int) -> Instance | None:
    """Rebuild `inst` with the same failure and decision flows, pre-routing the other disrupted flows in the
    given order ('demand' = published largest-first, 'random'). Mirrors restore.instance.build_instance."""
    st = network_state(inst.topo, inst.rho)
    G = st.topo.graph
    post = G.copy()
    post.remove_edges_from(inst.failed_links)
    post.remove_nodes_from(inst.failed_nodes)
    failed_set = set(inst.failed_links)
    for v in inst.failed_nodes:
        failed_set.update(edge_key(v, w) for w in G.neighbors(v))
    affected = []
    for i, (dem, p) in enumerate(zip(st.topo.demands, st.paths)):
        hit = any(e in failed_set for e in path_edges(p)) or any(v in inst.failed_nodes for v in p)
        if not hit:
            continue
        if dem.src in inst.failed_nodes or dem.dst in inst.failed_nodes or not nx.has_path(post, dem.src, dem.dst):
            continue
        affected.append(i)
    chosen = list(inst.meta["demand_ids"])
    chosen_set = set(chosen)
    residual = {edge_key(u, v): st.capacity[edge_key(u, v)] for u, v in post.edges()}
    for i, (dem, p) in enumerate(zip(st.topo.demands, st.paths)):
        hit = any(e in failed_set for e in path_edges(p)) or any(v in inst.failed_nodes for v in p)
        if not hit:
            for e in path_edges(p):
                residual[e] -= dem.volume
    background = sorted((i for i in affected if i not in chosen_set), key=lambda i: (-st.topo.demands[i].volume, i))
    if order == "random":
        background = [background[j] for j in np.random.default_rng(seed).permutation(len(background))]
    for i in background:
        dem = st.topo.demands[i]
        p = _cspf(post, residual, dem.src, dem.dst, dem.volume)
        if p is not None:
            for e in path_edges(p):
                residual[e] -= dem.volume
    K, F = inst.K, inst.F
    dems = [st.topo.demands[i] for i in chosen]
    paths = []
    for dem in dems:
        H = nx.subgraph_view(post, filter_edge=lambda u, v, vol=dem.volume: residual[edge_key(u, v)] >= vol - FEAS_TOL)
        paths.append(_yen(H, dem.src, dem.dst, K - 1))
    if any(len(p) < K - 1 for p in paths):
        return None
    vol = np.array([d.volume for d in dems])
    d_max = float(vol.max())
    load_coef = vol / d_max
    lat_ref = np.array([path_latency(G, st.paths[i]) for i in chosen])
    ratio = np.array([[path_latency(post, p) / lat_ref[f] for p in paths[f]] for f in range(F)])
    big_m = 2.0 * float(ratio.max())
    cost = np.zeros((F, K))
    cost[:, : K - 1] = load_coef[:, None] * ratio
    cost[:, K - 1] = big_m * load_coef
    edges = sorted({e for f in range(F) for p in paths[f] for e in path_edges(p)})
    eidx = {e: j for j, e in enumerate(edges)}
    usage = np.zeros((F, K, len(edges)))
    for f in range(F):
        for k, p in enumerate(paths[f]):
            for e in path_edges(p):
                usage[f, k, eidx[e]] = 1.0
    post = post.copy()
    for u, v in post.edges():
        post[u][v]["residual"] = max(0.0, residual[edge_key(u, v)]) / d_max
    return replace(inst, paths=paths, cost=cost, big_m=big_m, edges=edges, usage=usage,
                   residual=np.array([max(0.0, residual[e]) for e in edges]) / d_max,
                   capacity=np.array([st.capacity[e] for e in edges]) / d_max, post_graph=post,
                   meta=dict(inst.meta, preroute_order=order))


def variant(inst: Instance, name: str, seed: int) -> Instance | None:
    if name == "base":
        return inst
    if name == "drop1p5":
        return with_drop_factor(inst, 1.5)
    if name == "drop3":
        return with_drop_factor(inst, 3.0)
    return rebuild(inst, "random", seed)


def run_job(args):
    key, params = args
    base = load(key)
    seed = zlib.crc32("|".join(map(str, (*key, "e9_order"))).encode())
    # built-in check: the rebuild with the published order reproduces the instance exactly
    same = rebuild(base, "demand", seed)
    assert same is not None and same.paths == base.paths and np.array_equal(same.cost, base.cost) \
        and np.allclose(same.residual, base.residual) and same.edges == base.edges, f"rebuild mismatch {key}"
    base_opt = milp_candidate(base)
    rows_c, rows_q = [], []
    for vname in VARIANTS:
        inst = variant(base, vname, seed)
        head = dict(topo=key[0], rho=key[1], ftype=key[2], F=key[3], K=key[4], i=key[5], variant=vname)
        if inst is None:
            rows_c.append(dict(head, lost_candidates=True))
            continue
        opt = milp_candidate(inst)
        assert opt["optimal"] and opt["feasible"], f"MILP failed {key} {vname}"
        rc = dict(head, lost_candidates=False, coupled=not independent(inst)["feasible"], opt_cost=opt["cost"],
                  opt_dropped=opt["n_dropped"], opt_restored=opt["restored_demand"])
        if vname.startswith("drop"):
            ev = evaluate(inst, base_opt["assign"])
            rc["base_opt_still_optimal"] = bool(ev["feasible"] and abs(ev["cost"] - opt["cost"]) <= 1e-9)
        rows_c.append(rc)
        for name in ENCODINGS:
            enc = build_encoding(inst, name)
            pr = QAOAProblem.from_encoding(enc)
            tab = state_table(enc, opt["cost"])
            n_opt = int(tab.optimal.sum())
            th, c, nfev = optimize([pr], np.array(params[f"{name}|{P_DEPTH}"]["theta"]), ALPHA, ITERS)
            r = dict(head, enc=name, p=P_DEPTH, cvar=c, nfev=nfev, n_opt=n_opt, q=n_opt / inst.K ** inst.F)
            r.update(distribution_metrics(tab, pr.probs(th)))
            rows_q.append(r)
    return rows_c, rows_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    P = json.loads((ROOT / "results" / "e2_params.json").read_text(encoding="utf-8"))
    assert abs(P["alpha"] - ALPHA) < 1e-12
    jobs = [(key, P["params"]) for F in SIZES for key in eval_keys(F, per_cell=4)]
    print(f"{len(jobs)} instances x {len(VARIANTS)} variants", flush=True)
    t0, rc, rq = time.time(), [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (c, q) in enumerate(ex.map(run_job, jobs, chunksize=1)):
            rc.extend(c)
            rq.extend(q)
            if (k + 1) % 12 == 0:
                print(f"  {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    dc, dq = pd.DataFrame(rc), pd.DataFrame(rq)
    dq["amp"] = dq.p_opt / dq.q
    dc.to_csv(ROOT / "results" / "e9_classical.csv", index=False)
    dq.to_csv(ROOT / "results" / "e9_qaoa.csv", index=False)
    # base must reproduce E2 (same instances, angles, budget, deterministic COBYLA)
    e2 = pd.read_csv(ROOT / "results" / "e2_qaoa.csv")
    e2 = e2[(e2.method == "qaoa") & (e2.stage == "refined") & (e2.p == P_DEPTH) & e2.F.isin(SIZES)]
    k = ["topo", "rho", "ftype", "F", "i", "enc"]
    m = dq[dq.variant == "base"].merge(e2[k + ["p_opt"]], on=k, suffixes=("", "_e2"))
    print(f"base vs E2: {len(m)} paired rows, max |dP(opt)| = {(m.p_opt - m.p_opt_e2).abs().max():.2e}")
    print(dc.groupby(["F", "variant"]).agg(lost=("lost_candidates", "mean"), coupled=("coupled", "mean"),
                                            still_opt=("base_opt_still_optimal", "mean")).round(3))
    print(dq.groupby(["F", "enc", "variant"]).amp.median().unstack().round(3))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
