"""
Topology loading.

SNDlib networks via TopoHub (pinned JSON files; fetch them with data/fetch_data.py, see data/README.md).
Link latency = great-circle length (km) x 5 us/km, i.e. propagation delay in fibre
with refractive index ~1.5. Great-circle length is a lower bound on the fibre route.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "sndlib_topohub"
US_PER_KM = 5.0
MS_PER_KM = US_PER_KM / 1000.0

TOPOLOGIES = ("polska", "nobel-germany", "geant", "janos-us")


def edge_key(u: int, v: int) -> tuple[int, int]:
    """Canonical key for an undirected link."""
    return (u, v) if u <= v else (v, u)


@dataclass(frozen=True)
class Demand:
    src: int
    dst: int
    volume: float


@dataclass
class Topology:
    name: str
    graph: nx.Graph            # nodes: int ids; edge attr 'latency' (ms), 'dist_km'
    demands: list[Demand]      # nonzero SNDlib demand entries, in file order


def load_topology(name: str, data_dir: Path = DATA_DIR) -> Topology:
    raw = json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8"))
    g_raw = nx.node_link_graph(raw, edges="edges")

    G = nx.Graph()
    for n, d in g_raw.nodes(data=True):
        G.add_node(int(n), name=d.get("name", str(n)), pos=tuple(d.get("pos", (0.0, 0.0))))
    for u, v, d in g_raw.edges(data=True):
        if u == v:
            continue
        dist = float(d["dist"])
        G.add_edge(int(u), int(v), dist_km=dist, latency=dist * MS_PER_KM)

    if not nx.is_connected(G):
        raise ValueError(f"{name}: topology is not connected")
    if any(d["latency"] <= 0 for _, _, d in G.edges(data=True)):
        raise ValueError(f"{name}: non-positive link latency")

    demands = []
    for s, row in raw["graph"]["demands"].items():
        for t, vol in row.items():
            s_i, t_i, vol = int(s), int(t), float(vol)
            if vol > 0 and s_i != t_i:
                demands.append(Demand(s_i, t_i, vol))
    return Topology(name=name, graph=G, demands=demands)
