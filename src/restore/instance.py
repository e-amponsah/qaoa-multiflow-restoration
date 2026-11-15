"""
Restoration instances (paper Sec. II).

Pipeline for one instance
-------------------------
1. Pre-failure state (deterministic per topology and rho):
   every SNDlib demand is routed on its shortest-latency path; link loads L_e
   are accumulated over both directions (undirected link capacity); capacities
   are dimensioned with modules {10, 40, 100} x b, where b = max_e L_e / (100 rho),
   choosing the smallest module >= L_e / rho. The most loaded link therefore
   runs at exactly rho before the failure.
2. A failure is sampled: one link, one node, or an SRLG (two links sharing an
   endpoint, modelling a shared conduit).
3. Affected flows = flows whose pre-failure path crosses a failed element.
   Flows that start/end at a failed node, or whose endpoints are disconnected
   after the failure, are unrestorable and excluded (counted in meta).
4. F decision flows are drawn uniformly from the affected flows that have at
   least K-1 loop-free post-failure paths. All other affected flows are first
   restored by constrained shortest-path routing (CSPF), largest demand first,
   and consume capacity (or are dropped if no path fits). Unaffected flows keep
   their paths. What remains is the residual capacity r_e >= 0.
5. Options per decision flow: K-1 Yen shortest-latency candidate paths plus a
   'drop' option (index K-1). Costs, with demand normalised by the largest
   decision-flow demand:
       c[f,k]    = dn_f * latency(p_fk) / latency_ref_f   (ratio >= 1)
       c[f,drop] = M * dn_f,  M = 2 * max_{f,k} latency(p_fk)/latency_ref_f
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache

import networkx as nx
import numpy as np

from .topology import Topology, edge_key, load_topology

MODULES = (10.0, 40.0, 100.0)
FAILURE_TYPES = ("link", "node", "srlg")
FEAS_TOL = 1e-9


# ----------------------------------------------------------------------------
# Pre-failure network state
# ----------------------------------------------------------------------------

@dataclass
class NetworkState:
    topo: Topology
    rho: float
    paths: list[list[int]]                 # pre-failure path per demand (same order)
    capacity: dict[tuple[int, int], float]  # u_e
    load: dict[tuple[int, int], float]      # L_e (pre-failure)


def path_edges(path: list[int]) -> list[tuple[int, int]]:
    return [edge_key(a, b) for a, b in zip(path[:-1], path[1:])]


def path_latency(G: nx.Graph, path: list[int]) -> float:
    return float(sum(G[a][b]["latency"] for a, b in zip(path[:-1], path[1:])))


@lru_cache(maxsize=None)
def network_state(topo_name: str, rho: float) -> NetworkState:
    if not 0.0 < rho <= 1.0:
        raise ValueError("rho must be in (0, 1]")
    topo = load_topology(topo_name)
    G = topo.graph
    load = {edge_key(u, v): 0.0 for u, v in G.edges()}
    paths = []
    for dem in topo.demands:
        p = nx.dijkstra_path(G, dem.src, dem.dst, weight="latency")
        paths.append(p)
        for e in path_edges(p):
            load[e] += dem.volume
    b = max(load.values()) / (100.0 * rho)
    capacity = {}
    for e, L in load.items():
        need = L / rho
        capacity[e] = next(m * b for m in MODULES if m * b >= need * (1 - 1e-12))
    return NetworkState(topo=topo, rho=rho, paths=paths, capacity=capacity, load=load)


# ----------------------------------------------------------------------------
# Instance
# ----------------------------------------------------------------------------

@dataclass
class Instance:
    topo: str
    rho: float
    failure_type: str
    failed_links: list[tuple[int, int]]
    failed_nodes: list[int]
    seed_key: tuple
    K: int
    flow_src: np.ndarray            # (F,)
    flow_dst: np.ndarray            # (F,)
    flow_demand: np.ndarray         # (F,) raw SNDlib units
    load_coef: np.ndarray           # (F,) demand / d_max
    latency_ref: np.ndarray         # (F,) pre-failure path latency (ms)
    paths: list[list[list[int]]]    # paths[f][k], k < K-1
    cost: np.ndarray                # (F, K); column K-1 is 'drop'
    big_m: float
    edges: list[tuple[int, int]]    # links used by at least one candidate
    usage: np.ndarray               # (F, K, E) 0/1; drop row is all zero
    residual: np.ndarray            # (E,) r_e / d_max
    capacity: np.ndarray            # (E,) u_e / d_max
    post_graph: nx.Graph = field(repr=False)  # edge attrs: latency, residual (normalised)
    meta: dict = field(default_factory=dict)

    @property
    def F(self) -> int:
        return len(self.flow_src)

    @property
    def drop(self) -> int:
        return self.K - 1


def _sample_failure(G: nx.Graph, ftype: str, rng: np.random.Generator):
    if ftype == "link":
        edges = sorted(edge_key(u, v) for u, v in G.edges())
        return [edges[rng.integers(len(edges))]], []
    if ftype == "node":
        nodes = sorted(G.nodes())
        return [], [int(nodes[rng.integers(len(nodes))])]
    if ftype == "srlg":
        pairs = []
        for v in sorted(G.nodes()):
            inc = sorted(edge_key(v, w) for w in G.neighbors(v))
            pairs.extend(itertools.combinations(inc, 2))
        e1, e2 = pairs[rng.integers(len(pairs))]
        return [e1, e2], []
    raise ValueError(f"unknown failure type {ftype}")


def _cspf(G: nx.Graph, residual: dict, s: int, t: int, vol: float):
    """Shortest-latency path using only links with residual >= vol (or None)."""
    H = nx.subgraph_view(G, filter_edge=lambda u, v: residual[edge_key(u, v)] >= vol - FEAS_TOL)
    try:
        return nx.dijkstra_path(H, s, t, weight="latency")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


CAND_MODES = ("pruned", "latency")


def _yen(G: nx.Graph, s: int, t: int, n: int) -> list[list[int]]:
    try:
        return list(itertools.islice(nx.shortest_simple_paths(G, s, t, weight="latency"), n))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def build_instance(topo_name: str, rho: float, failure_type: str, F: int, K: int,
                   seed_key: tuple, max_tries: int = 500,
                   cand_mode: str = "pruned") -> Instance | None:
    """Sample one instance; returns None if no failure yields >= F eligible flows.

    cand_mode='pruned' (default, standard TE practice): each decision flow's K-1
    candidates are the shortest-latency loop-free paths over links whose residual
    capacity can carry that flow on its own, so every candidate is individually
    feasible and difficulty comes only from flows competing for shared links.
    A draw in which some decision flow has fewer than K-1 such paths is rejected
    and redrawn. cand_mode='latency' ignores capacity when generating candidates
    (an alternative rule, not used in the paper).
    """
    if K < 2:
        raise ValueError("K must be >= 2 (at least one path plus drop)")
    if cand_mode not in CAND_MODES:
        raise ValueError(f"cand_mode must be one of {CAND_MODES}")
    st = network_state(topo_name, rho)
    G = st.topo.graph
    rng = np.random.default_rng(np.random.SeedSequence(list(seed_key)))

    for attempt in range(max_tries):
        failed_links, failed_nodes = _sample_failure(G, failure_type, rng)
        post = G.copy()
        post.remove_edges_from(failed_links)
        post.remove_nodes_from(failed_nodes)
        failed_set = set(failed_links)
        for v in failed_nodes:
            failed_set.update(edge_key(v, w) for w in G.neighbors(v))

        affected, unrestorable = [], 0
        for i, (dem, p) in enumerate(zip(st.topo.demands, st.paths)):
            hit = any(e in failed_set for e in path_edges(p)) or any(v in failed_nodes for v in p)
            if not hit:
                continue
            if dem.src in failed_nodes or dem.dst in failed_nodes or not nx.has_path(post, dem.src, dem.dst):
                unrestorable += 1
                continue
            affected.append(i)

        # Eligible decision flows need >= K-1 loop-free post-failure paths.
        cands = {}
        for i in affected:
            dem = st.topo.demands[i]
            ps = _yen(post, dem.src, dem.dst, K - 1)
            if len(ps) == K - 1:
                cands[i] = ps
        eligible = sorted(cands)
        if len(eligible) < F:
            continue

        chosen = sorted(int(x) for x in rng.choice(eligible, size=F, replace=False))
        chosen_set = set(chosen)

        # Residual after unaffected flows (kept) and background affected flows (CSPF).
        residual = {edge_key(u, v): st.capacity[edge_key(u, v)] for u, v in post.edges()}
        for i, (dem, p) in enumerate(zip(st.topo.demands, st.paths)):
            hit = any(e in failed_set for e in path_edges(p)) or any(v in failed_nodes for v in p)
            if not hit:
                for e in path_edges(p):
                    residual[e] -= dem.volume
        background = sorted((i for i in affected if i not in chosen_set),
                            key=lambda i: (-st.topo.demands[i].volume, i))
        bg_dropped = 0
        for i in background:
            dem = st.topo.demands[i]
            p = _cspf(post, residual, dem.src, dem.dst, dem.volume)
            if p is None:
                bg_dropped += 1
                continue
            for e in path_edges(p):
                residual[e] -= dem.volume
        if min(residual.values()) < -1e-6 * max(st.capacity.values()):
            raise AssertionError("negative residual capacity; dimensioning bug")

        # Decision-flow data.
        dems = [st.topo.demands[i] for i in chosen]
        if cand_mode == "pruned":
            paths = []
            for dem in dems:
                H = nx.subgraph_view(post, filter_edge=lambda u, v, vol=dem.volume:
                                     residual[edge_key(u, v)] >= vol - FEAS_TOL)
                paths.append(_yen(H, dem.src, dem.dst, K - 1))
            if any(len(p) < K - 1 for p in paths):
                continue                      # redraw (counted in meta['attempts'])
        else:
            paths = [cands[i] for i in chosen]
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

        for u, v in post.edges():
            post[u][v]["residual"] = max(0.0, residual[edge_key(u, v)]) / d_max

        return Instance(
            topo=topo_name, rho=rho, failure_type=failure_type,
            failed_links=failed_links, failed_nodes=failed_nodes, seed_key=tuple(seed_key), K=K,
            flow_src=np.array([d.src for d in dems]), flow_dst=np.array([d.dst for d in dems]),
            flow_demand=vol, load_coef=load_coef, latency_ref=lat_ref, paths=paths,
            cost=cost, big_m=big_m, edges=edges, usage=usage,
            residual=np.array([max(0.0, residual[e]) for e in edges]) / d_max,
            capacity=np.array([st.capacity[e] for e in edges]) / d_max,
            post_graph=post,
            meta=dict(cand_mode=cand_mode, attempts=attempt + 1,
                      n_affected=len(affected) + unrestorable,
                      n_unrestorable=unrestorable, n_eligible=len(eligible),
                      n_background=len(background), n_background_dropped=bg_dropped,
                      d_max=d_max, demand_ids=chosen),
        )
    return None


def instance_seed(topo: str, rho: float, ftype: str, F: int, K: int, i: int) -> tuple:
    """Seed key of the single shared instance set: every study draws from it."""
    from .topology import TOPOLOGIES
    tidx = TOPOLOGIES.index(topo) if topo in TOPOLOGIES else 99
    return (2026, tidx, int(round(rho * 100)), FAILURE_TYPES.index(ftype), F, K, i)


def get_instance(topo: str, rho: float, ftype: str, F: int, K: int, i: int,
                 cand_mode: str = "pruned") -> Instance | None:
    return build_instance(topo, rho, ftype, F, K, instance_seed(topo, rho, ftype, F, K, i),
                          cand_mode=cand_mode)


# ----------------------------------------------------------------------------
# Evaluation of an assignment (shared by every solver)
# ----------------------------------------------------------------------------

def evaluate(inst: Instance, assign) -> dict:
    a = np.asarray(assign, dtype=int)
    if a.shape != (inst.F,) or a.min() < 0 or a.max() >= inst.K:
        raise ValueError("assignment must give one option index in [0, K) per flow")
    f_idx = np.arange(inst.F)
    load = (inst.load_coef[:, None] * inst.usage[f_idx, a, :]).sum(axis=0)
    overload = np.maximum(0.0, load - inst.residual)
    served = a != inst.drop
    used_cap = inst.capacity - inst.residual + load
    return dict(
        cost=float(inst.cost[f_idx, a].sum()),
        feasible=bool(np.all(overload <= FEAS_TOL)),
        total_overload=float(overload.sum()),
        n_dropped=int((~served).sum()),
        restored_demand=float(inst.flow_demand[served].sum() / inst.flow_demand.sum()),
        max_util=float((used_cap / inst.capacity).max()) if len(inst.edges) else 0.0,
    )
