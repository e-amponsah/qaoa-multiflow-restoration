"""
E1: Hardness / coupling study (classical only).

For every (topology, rho, failure type, F) and K=4, draws N instances from the shared
instance set and records whether independent per-flow choices are infeasible
('coupled'), how far greedy CSPF restoration is from the exact optimum, and how much
the candidate restriction costs relative to the all-path optimum.

Usage (from repo root):  python experiments/e1_hardness.py [--n 50] [--workers 8]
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

from restore.classical import greedy, independent, milp_arc, milp_candidate  # noqa: E402
from restore.instance import FAILURE_TYPES, get_instance                      # noqa: E402
from restore.topology import TOPOLOGIES                                       # noqa: E402

RHOS = (0.5, 0.7, 0.9)
FS = (4, 8)
K = 4


def run_one(args):
    topo, rho, ftype, F, i, mode = args
    inst = get_instance(topo, rho, ftype, F, K, i, cand_mode=mode)
    row = dict(cand_mode=mode, topo=topo, rho=rho, ftype=ftype, F=F, K=K, i=i, built=inst is not None)
    if inst is None:
        return row
    opt = milp_candidate(inst)
    arc = milp_arc(inst)
    gr = greedy(inst)
    ind = independent(inst)
    row.update(
        coupled=not ind["feasible"],
        opt_cost=opt["cost"], opt_optimal=opt["optimal"], opt_time_s=opt["time_s"],
        opt_dropped=opt["n_dropped"], opt_restored=opt["restored_demand"], opt_max_util=opt["max_util"],
        arc_cost=arc["cost"], arc_optimal=arc["optimal"], arc_time_s=arc["time_s"],
        arc_dropped=int(sum(arc["dropped"])),
        restriction_loss=(opt["cost"] - arc["cost"]) / arc["cost"],
        greedy_cost=gr["cost"], greedy_gap=(gr["cost"] - opt["cost"]) / opt["cost"],
        greedy_optimal=abs(gr["cost"] - opt["cost"]) <= 1e-9,
        greedy_dropped=gr["n_dropped"], greedy_restored=gr["restored_demand"],
        greedy_max_util=gr["max_util"],
        n_edges=len(inst.edges), **{f"meta_{k}": v for k, v in inst.meta.items() if k != "demand_ids"},
    )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cand-mode", default="pruned", choices=("pruned", "latency"))
    args = ap.parse_args()
    suffix = "" if args.cand_mode == "pruned" else "_latencycands"

    jobs = [(*j, args.cand_mode) for j in
            itertools.product(TOPOLOGIES, RHOS, FAILURE_TYPES, FS, range(args.n))]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(run_one, jobs, chunksize=8))
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"e1_raw{suffix}.csv", index=False)

    b = df[df.built]
    g = b.groupby(["topo", "rho", "ftype", "F"])
    summ = pd.DataFrame({
        "n_built": g.size(),
        "coupled_frac": g.coupled.mean(),
        "greedy_subopt_frac": g.greedy_optimal.apply(lambda s: 1 - s.mean()),
        "greedy_gap_median_coupled": g.apply(lambda d: d.loc[d.coupled, "greedy_gap"].median()),
        "greedy_gap_mean_coupled": g.apply(lambda d: d.loc[d.coupled, "greedy_gap"].mean()),
        "opt_dropped_mean": g.opt_dropped.mean(),
        "greedy_dropped_mean": g.greedy_dropped.mean(),
        "restriction_loss_mean": g.restriction_loss.mean(),
        "restriction_loss_max": g.restriction_loss.max(),
        "opt_time_ms_median": g.opt_time_s.median() * 1e3,
        "arc_time_ms_median": g.arc_time_s.median() * 1e3,
    }).reset_index()
    built = df.groupby(["topo", "rho", "ftype", "F"]).built.mean().rename("built_frac").reset_index()
    summ = summ.merge(built, on=["topo", "rho", "ftype", "F"], how="right")
    summ.to_csv(out / f"e1_summary{suffix}.csv", index=False)
    print(f"{len(df)} jobs, {int(df.built.sum())} instances built, {time.time() - t0:.0f}s")
    assert b.opt_optimal.all() and b.arc_optimal.all(), "a MILP did not prove optimality"
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
