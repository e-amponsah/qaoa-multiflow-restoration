"""
Classical reference solvers and baselines.

- milp_candidate: exact optimum of the candidate-restricted problem, HiGHS.
- milp_arc:       exact optimum over ALL loop-free paths (unsplittable arc-based
                  multi-commodity MILP with a drop variable per flow).
- greedy:         largest demand first, cheapest option that fits (operator CSPF).
- independent:    every flow takes its cheapest path, ignoring the others.
- random_best:    best feasible assignment among S uniform random samples.
- brute_force:    full enumeration (tests only).
All return an assignment over the instance's K options and use instance.evaluate().
"""

from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .instance import FEAS_TOL, Instance, edge_key, evaluate


def _result(inst: Instance, assign, elapsed: float, **extra) -> dict:
    out = evaluate(inst, assign)
    out.update(assign=np.asarray(assign, dtype=int), time_s=elapsed, **extra)
    return out


def milp_candidate(inst: Instance, time_limit: float = 60.0) -> dict:
    F, K, E = inst.F, inst.K, len(inst.edges)
    n = F * K
    t0 = time.perf_counter()
    c = inst.cost.reshape(-1)
    A_eq = np.zeros((F, n))
    for f in range(F):
        A_eq[f, f * K:(f + 1) * K] = 1.0
    A_cap = (inst.load_coef[:, None, None] * inst.usage).reshape(n, E).T
    cons = [LinearConstraint(A_eq, 1.0, 1.0)]
    if E:
        cons.append(LinearConstraint(A_cap, -np.inf, inst.residual + FEAS_TOL))
    res = milp(c, constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    elapsed = time.perf_counter() - t0
    if res.x is None:
        raise RuntimeError(f"candidate MILP failed: {res.message}")
    x = np.round(res.x).reshape(F, K)
    assign = x.argmax(axis=1)
    return _result(inst, assign, elapsed, optimal=bool(res.status == 0), objective=float(res.fun))


def milp_arc(inst: Instance, time_limit: float = 120.0) -> dict:
    """Global optimum over all paths. Returns cost, the paths, and drop flags.

    Path cost uses the same latency ratio as the candidate costs, and the same
    drop cost M*dn_f, so its objective lower-bounds milp_candidate's.
    """
    G = inst.post_graph
    nodes = sorted(G.nodes())
    nidx = {v: i for i, v in enumerate(nodes)}
    arcs = [(u, v) for u, v in G.edges()] + [(v, u) for u, v in G.edges()]
    ekeys = sorted({edge_key(u, v) for u, v in G.edges()})
    eidx = {e: i for i, e in enumerate(ekeys)}
    A, F = len(arcs), inst.F
    nvar = F * (A + 1)                      # y[f, a] then z[f]
    t0 = time.perf_counter()

    c = np.zeros(nvar)
    lat = np.array([G[u][v]["latency"] for u, v in arcs])
    for f in range(F):
        c[f * (A + 1): f * (A + 1) + A] = inst.load_coef[f] * lat / inst.latency_ref[f]
        c[f * (A + 1) + A] = inst.big_m * inst.load_coef[f]

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for f in range(F):
        base = f * (A + 1)
        s, t = int(inst.flow_src[f]), int(inst.flow_dst[f])
        for v in nodes:
            for a, (x, y) in enumerate(arcs):
                if x == v:
                    rows.append(r); cols.append(base + a); vals.append(1.0)
                elif y == v:
                    rows.append(r); cols.append(base + a); vals.append(-1.0)
            if v == s:
                rows.append(r); cols.append(base + A); vals.append(1.0)
                lo.append(1.0); hi.append(1.0)
            elif v == t:
                rows.append(r); cols.append(base + A); vals.append(-1.0)
                lo.append(-1.0); hi.append(-1.0)
            else:
                lo.append(0.0); hi.append(0.0)
            r += 1
    for e in ekeys:
        for f in range(F):
            base = f * (A + 1)
            for a, (x, y) in enumerate(arcs):
                if edge_key(x, y) == e:
                    rows.append(r); cols.append(base + a); vals.append(inst.load_coef[f])
        lo.append(-np.inf); hi.append(G[e[0]][e[1]]["residual"] + FEAS_TOL)
        r += 1
    M = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    res = milp(c, constraints=[LinearConstraint(M, lo, hi)], integrality=np.ones(nvar),
               bounds=Bounds(0, 1), options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    elapsed = time.perf_counter() - t0
    if res.x is None:
        raise RuntimeError(f"arc MILP failed: {res.message}")
    x = np.round(res.x)

    paths, dropped = [], []
    for f in range(F):
        base = f * (A + 1)
        if x[base + A] > 0.5:
            paths.append(None); dropped.append(True); continue
        nxt = {arcs[a][0]: arcs[a][1] for a in range(A) if x[base + a] > 0.5}
        p, v = [int(inst.flow_src[f])], int(inst.flow_src[f])
        while v != int(inst.flow_dst[f]):
            v = nxt[v]
            if v in p:
                raise AssertionError("arc MILP produced a non-simple path")
            p.append(v)
        paths.append(p); dropped.append(False)
    return dict(cost=float(res.fun), optimal=bool(res.status == 0), time_s=elapsed,
                paths=paths, dropped=dropped)


def independent(inst: Instance) -> dict:
    t0 = time.perf_counter()
    assign = inst.cost[:, : inst.drop].argmin(axis=1)
    return _result(inst, assign, time.perf_counter() - t0)


def greedy(inst: Instance) -> dict:
    t0 = time.perf_counter()
    residual = inst.residual.copy()
    assign = np.full(inst.F, inst.drop)
    for f in sorted(range(inst.F), key=lambda f: (-inst.load_coef[f], f)):
        for k in np.argsort(inst.cost[f, : inst.drop], kind="stable"):
            need = inst.load_coef[f] * inst.usage[f, k]
            if np.all(need <= residual + FEAS_TOL):
                residual -= need
                assign[f] = k
                break
    return _result(inst, assign, time.perf_counter() - t0)


def random_best(inst: Instance, n_samples: int, rng: np.random.Generator) -> dict:
    t0 = time.perf_counter()
    best, best_cost = np.full(inst.F, inst.drop), np.inf   # drop-all is always feasible
    for _ in range(n_samples):
        a = rng.integers(inst.K, size=inst.F)
        ev = evaluate(inst, a)
        if ev["feasible"] and ev["cost"] < best_cost:
            best, best_cost = a, ev["cost"]
    if not np.isfinite(best_cost):
        best_cost = evaluate(inst, best)["cost"]
    return _result(inst, best, time.perf_counter() - t0, found_feasible_sample=bool(best_cost < np.inf))


def brute_force(inst: Instance) -> dict:
    if inst.K ** inst.F > 2_000_000:
        raise ValueError("instance too large for enumeration")
    t0 = time.perf_counter()
    best, best_cost = None, np.inf
    for a in itertools.product(range(inst.K), repeat=inst.F):
        ev = evaluate(inst, a)
        if ev["feasible"] and ev["cost"] < best_cost - 1e-12:
            best, best_cost = np.array(a), ev["cost"]
    return _result(inst, best, time.perf_counter() - t0)
