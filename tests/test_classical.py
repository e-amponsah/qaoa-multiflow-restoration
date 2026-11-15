import itertools

import networkx as nx
import numpy as np
import pytest

from restore.classical import (brute_force, greedy, independent, milp_arc,
                               milp_candidate, random_best)
from restore.instance import (FAILURE_TYPES, build_instance, evaluate,
                              network_state, path_edges)
from restore.topology import TOPOLOGIES, edge_key, load_topology


@pytest.mark.parametrize("name", TOPOLOGIES)
def test_topology_loads(name):
    t = load_topology(name)
    assert nx.is_connected(t.graph)
    assert all(d["latency"] > 0 for *_, d in t.graph.edges(data=True))
    assert len(t.demands) > 0


@pytest.mark.parametrize("name", TOPOLOGIES)
@pytest.mark.parametrize("rho", [0.5, 0.9])
def test_dimensioning(name, rho):
    st = network_state(name, rho)
    util = [st.load[e] / st.capacity[e] for e in st.load]
    assert max(util) == pytest.approx(rho, rel=1e-9)
    assert all(u <= rho + 1e-9 for u in util)


def _instances(n=8, F=3, K=4):
    out = []
    for mode, name, ftype, i in itertools.product(("pruned", "latency"), TOPOLOGIES,
                                                  FAILURE_TYPES, range(n)):
        inst = build_instance(name, 0.8, ftype, F, K, seed_key=(7, i, len(name), len(ftype)),
                              cand_mode=mode)
        if inst is not None:
            out.append(inst)
    return out


INSTANCES = _instances()


def test_enough_instances():
    assert len(INSTANCES) >= 0.8 * 2 * 8 * len(TOPOLOGIES) * len(FAILURE_TYPES)


@pytest.mark.parametrize("inst", [i for i in INSTANCES if i.meta["cand_mode"] == "pruned"])
def test_pruned_candidates_fit_individually(inst):
    for f in range(inst.F):
        for k in range(inst.K - 1):
            assert np.all(inst.load_coef[f] * inst.usage[f, k] <= inst.residual + 1e-9)


@pytest.mark.parametrize("inst", INSTANCES)
def test_instance_invariants(inst):
    assert np.all(inst.residual >= 0)
    assert np.all(inst.residual <= inst.capacity + 1e-12)
    assert inst.cost.shape == (inst.F, inst.K)
    assert np.all(inst.cost[:, :-1] >= inst.load_coef[:, None] - 1e-12)  # latency ratio >= 1
    assert np.allclose(inst.cost[:, -1], inst.big_m * inst.load_coef)
    assert np.all(inst.cost[:, -1] > inst.cost[:, :-1].max(axis=1))       # serving beats dropping
    assert np.all(inst.usage[:, -1, :] == 0)
    dead = set(inst.failed_links)   # failed-node links are covered by the node check below
    for f in range(inst.F):
        assert len({tuple(p) for p in inst.paths[f]}) == inst.K - 1      # distinct paths
        for p in inst.paths[f]:
            assert p[0] == inst.flow_src[f] and p[-1] == inst.flow_dst[f]
            assert len(set(p)) == len(p)                                   # loop-free
            assert not set(path_edges(p)) & dead
            assert not set(p) & set(inst.failed_nodes)
            assert all(inst.post_graph.has_edge(a, b) for a, b in zip(p[:-1], p[1:]))


@pytest.mark.parametrize("inst", INSTANCES)
def test_milp_matches_brute_force(inst):
    m = milp_candidate(inst)
    b = brute_force(inst)
    assert m["optimal"] and m["feasible"]
    assert m["cost"] == pytest.approx(b["cost"], abs=1e-7)


@pytest.mark.parametrize("inst", INSTANCES)
def test_arc_milp_is_lower_bound_and_valid(inst):
    m = milp_candidate(inst)
    g = milp_arc(inst)
    assert g["optimal"]
    assert g["cost"] <= m["cost"] + 1e-7
    G = inst.post_graph
    load = {}
    for f, p in enumerate(g["paths"]):
        if p is None:
            continue
        assert p[0] == inst.flow_src[f] and p[-1] == inst.flow_dst[f]
        for a, b in zip(p[:-1], p[1:]):
            assert G.has_edge(a, b)
            load[edge_key(a, b)] = load.get(edge_key(a, b), 0.0) + inst.load_coef[f]
    for e, L in load.items():
        assert L <= G[e[0]][e[1]]["residual"] + 1e-7


@pytest.mark.parametrize("inst", INSTANCES)
def test_baselines(inst):
    opt = milp_candidate(inst)["cost"]
    gr = greedy(inst)
    rb = random_best(inst, 64, np.random.default_rng(0))
    ind = independent(inst)
    assert gr["feasible"] and rb["feasible"]
    assert gr["cost"] >= opt - 1e-9 and rb["cost"] >= opt - 1e-9
    if ind["feasible"]:
        assert ind["cost"] == pytest.approx(opt, abs=1e-9)  # unconstrained optimum is feasible => optimal
    assert evaluate(inst, np.full(inst.F, inst.drop))["feasible"]


def test_determinism():
    a = build_instance("geant", 0.8, "link", 4, 4, seed_key=(1, 2, 3))
    b = build_instance("geant", 0.8, "link", 4, 4, seed_key=(1, 2, 3))
    assert a.failed_links == b.failed_links
    assert np.array_equal(a.cost, b.cost) and np.array_equal(a.usage, b.usage)
