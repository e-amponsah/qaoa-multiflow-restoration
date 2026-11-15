"""
Design study (development instances only, indices 1000+): how should capacity
constraints be encoded without (or with) extra qubits?

(1) Exact minimal-overload-set penalty ('cover'): number of sets, sizes, Pauli
    terms and maximum degree per encoding. Enumeration is capped at COVER_CAP sets
    (instances above the cap are recorded as 'exceeded').
(2) Unbalanced penalization (Montanez-Barrera et al.): Pauli terms/degree, and for a
    grid of (l1, l2) the fraction of instances whose ground state over valid
    assignments is the true optimum / is capacity-feasible.
(3) Slack-variable penalty: extra qubits, assuming slack h_e in [0, r_e] is
    discretised in steps of DELTA (fraction of the largest demand):
    ceil(log2(r_e/DELTA + 1)) qubits per link that can overload.

Usage (from repo root): python experiments/p2_capacity_encoding_choice.py
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore import encodings as E                                           # noqa: E402
from restore.classical import independent, milp_candidate                   # noqa: E402
from restore.instance import FAILURE_TYPES, FEAS_TOL, get_instance          # noqa: E402

TOPOS, RHOS, K = ("polska", "nobel-germany"), (0.7, 0.9), 4
DEV = range(1000, 1080)
FS = (3, 4, 5, 6, 8, 10)
L1 = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
L2 = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
COVER_CAP = 3000
TERM_BOUND_CAP = 200_000
DELTA = 0.01


def dev_instances(F, per_config=6):
    out = []
    for topo, rho, ft in itertools.product(TOPOS, RHOS, FAILURE_TYPES):
        n = 0
        for i in DEV:
            inst = get_instance(topo, rho, ft, F, K, i)
            if inst is not None and not independent(inst)["feasible"]:
                out.append(inst); n += 1
            if n == per_config:
                break
    return out


def capped_covers(inst):
    """Same as E.minimal_overload_sets but stops once COVER_CAP raw sets are found."""
    sets = set()
    for j in range(len(inst.edges)):
        r = inst.residual[j]
        users = {f: [k for k in range(inst.drop) if inst.usage[f, k, j]] for f in range(inst.F)}
        flows = sorted(f for f, ks in users.items() if ks)
        if sum(inst.load_coef[f] for f in flows) <= r + FEAS_TOL:
            continue
        for m in range(2, len(flows) + 1):
            for T in itertools.combinations(flows, m):
                load = sum(inst.load_coef[f] for f in T)
                if load <= r + FEAS_TOL or load - min(inst.load_coef[f] for f in T) > r + FEAS_TOL:
                    continue
                for ks in itertools.product(*(users[f] for f in T)):
                    sets.add(frozenset(zip(T, ks)))
                    if len(sets) > COVER_CAP:
                        return None
    keep = []
    for s in sorted(sets, key=len):
        if not any(t <= s for t in keep):
            keep.append(s)
    return keep


def active_links(inst):
    act = []
    for j in range(len(inst.edges)):
        tot = sum(inst.load_coef[f] for f in range(inst.F) if inst.usage[f, :inst.drop, j].any())
        if tot > inst.residual[j] + FEAS_TOL:
            act.append(j)
    return act


def all_assignments(inst):
    """Cost, slack on ACTIVE links (raw and normalised by r_e), feasibility."""
    A = np.array(list(itertools.product(range(inst.K), repeat=inst.F)))
    f = np.arange(inst.F)
    cost = inst.cost[f, A].sum(axis=1)
    load = (inst.load_coef[None, :, None] * inst.usage[f, A, :]).sum(axis=1)
    h_all = inst.residual[None, :] - load
    feas = (h_all >= -FEAS_TOL).all(axis=1)
    J = E.active_links(inst)
    h = h_all[:, J]
    return cost, h, h / inst.residual[None, J], feas


def main():
    rows_s, rows_u = [], []
    t0 = time.time()
    for F in FS:
        insts = dev_instances(F)
        print(f"F={F}: {len(insts)} dev instances ({time.time() - t0:.0f}s)", flush=True)
        for inst in insts:
            act = active_links(inst)
            slack_q = int(sum(np.ceil(np.log2(inst.residual[j] / DELTA + 1)) for j in act))
            covers = capped_covers(inst)
            for name in E.ENCODINGS:
                base = dict(F=F, topo=inst.topo, rho=inst.rho, enc=name)
                # unbalanced (penalty structure only depends on encoding, not on lambda values)
                unb = E.build_encoding(inst, name, capacity_mode="unbalanced")  # active links only
                up = unb.polynomial()
                rows_s.append(dict(base, method="unbalanced", qubits=unb.n_qubits,
                                   terms=len(up) - (frozenset() in up), degree=max(len(s) for s in up)))
                rows_s.append(dict(base, method="slack", qubits=unb.n_qubits + slack_q,
                                   terms=np.nan, degree=2 if name != "binary" else np.nan))
                if covers is None:
                    rows_s.append(dict(base, method="cover", qubits=unb.n_qubits, terms=np.nan,
                                       degree=np.nan, n_sets=np.nan, exceeded=True))
                    continue
                base_per = 4 if name == "binary" else 2
                bound = int(sum(base_per ** len(s) for s in covers))
                if bound > TERM_BOUND_CAP:
                    rows_s.append(dict(base, method="cover", qubits=unb.n_qubits, terms=np.nan,
                                       degree=(2 if name == "binary" else 1) * max(len(s) for s in covers),
                                       n_sets=len(covers), max_set=max(len(s) for s in covers),
                                       term_bound=bound, exceeded=True))
                    continue
                enc = E.build_encoding(inst, name, capacity_mode="unbalanced")
                enc.capacity_mode, enc.covers, enc.P = "cover", covers, E.P_FACTOR * enc.scale
                cp = enc.polynomial()
                rows_s.append(dict(base, method="cover", qubits=enc.n_qubits,
                                   terms=len(cp) - (frozenset() in cp), degree=max(len(s) for s in cp),
                                   n_sets=len(covers), max_set=max((len(s) for s in covers), default=0),
                                   term_bound=int(sum((4 if name == 'binary' else 2) ** len(s) for s in covers)),
                                   exceeded=False))
            if F <= 6:
                cost, h, hn, feas = all_assignments(inst)
                opt = milp_candidate(inst)["cost"]
                for norm, hh in (("raw", h), ("norm", hn)):
                    for l1, l2 in itertools.product(L1, L2):
                        e = cost + (-l1 * hh + l2 * hh ** 2).sum(axis=1)
                        g = int(np.argmin(e))
                        rows_u.append(dict(F=F, topo=inst.topo, norm=norm, l1=l1, l2=l2,
                                           gs_feasible=bool(feas[g]),
                                           gs_optimal=bool(feas[g] and abs(cost[g] - opt) < 1e-9),
                                           gs_gap=(cost[g] - opt) / opt))
    S, U = pd.DataFrame(rows_s), pd.DataFrame(rows_u)
    out = ROOT / "results"
    S.to_csv(out / "p2_capacity_structure.csv", index=False)
    U.to_csv(out / "p2_unbalanced_grid.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 300)
    print("\n== Structure: median [max] per F, encoding, method ==")
    agg = S.groupby(["F", "enc", "method"]).agg(
        n=("qubits", "size"), qubits_med=("qubits", "median"), qubits_max=("qubits", "max"),
        terms_med=("terms", "median"), terms_max=("terms", "max"), degree_max=("degree", "max"),
        cover_exceeded=("exceeded", lambda s: s.fillna(False).astype(bool).mean()))
    print(agg.to_string())
    print("\n== Unbalanced: ground-state optimal / feasible rate, best 3 (l1,l2) per F ==")
    g = U.groupby(["F", "norm", "l1", "l2"]).agg(optimal=("gs_optimal", "mean"), feasible=("gs_feasible", "mean"),
                                         gap_mean=("gs_gap", "mean")).reset_index()
    print(g.sort_values(["F", "optimal"], ascending=[True, False]).groupby("F").head(3).round(3).to_string(index=False))
    gg = U.groupby(["norm", "l1", "l2"]).agg(optimal=("gs_optimal", "mean"), feasible=("gs_feasible", "mean"),
                                     gap_mean=("gs_gap", "mean"))
    print("\nBest single (l1,l2) pooled over F<=6:")
    print(gg.sort_values("optimal", ascending=False).head(5).round(3).to_string())
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
