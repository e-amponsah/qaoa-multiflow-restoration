"""
E2 step 1: train transferable QAOA parameters on DEVELOPMENT instances.

For each encoding and depth p in {1,2,3}: on the F=3 development instances
(1 coupled instance per cell, 12 total), pick the best linear-ramp start
(d_gamma, d_beta) from a coarse grid by mean CVaR_0.2, then refine all 2p angles with
COBYLA (200 evaluations) on the mean CVaR. The result is written to
results/e2_params.json and transferred, unchanged, to every evaluation size.

Usage (from repo root): python experiments/e2_train.py
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.encodings import ENCODINGS, build_encoding        # noqa: E402
from restore.instance_sets import dev_keys, load               # noqa: E402
from restore.qaoa import QAOAProblem, interp, linear_ramp, optimize    # noqa: E402

ALPHA = 0.2
F_TRAIN = 3
DGAMMA = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
DBETA = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.2, 1.5)
TRAIN_ITERS = 300


def main():
    keys = dev_keys(F_TRAIN)
    print(f"{len(keys)} development instances at F={F_TRAIN}", flush=True)
    out = {"alpha": ALPHA, "F_train": F_TRAIN, "train_keys": [list(k) for k in keys], "params": {}}
    for name in ENCODINGS:
        probs = [QAOAProblem.from_encoding(build_encoding(load(k), name)) for k in keys]
        for p in (1, 2, 3):
            t0 = time.time()
            def mean_cvar(th):
                return float(np.mean([pr.cvar(pr.probs(th), ALPHA) for pr in probs]))
            starts = [(mean_cvar(linear_ramp(p, g, b)), f"ramp({g},{b})", linear_ramp(p, g, b))
                      for g, b in itertools.product(DGAMMA, DBETA)]
            starts.sort(key=lambda s: s[0])
            cands = starts[:2]                            # two best linear-ramp starts
            if p > 1:
                th_prev = np.array(out["params"][f"{name}|{p - 1}"]["theta"])
                q = p - 1
                extend = np.concatenate([th_prev[:q], [0.0], th_prev[q:], [0.0]])  # reproduces depth p-1
                cands.append((mean_cvar(interp(th_prev)), "interp", interp(th_prev)))
                cands.append((mean_cvar(extend), "extend", extend))
            best = None
            for c0, label, th0 in cands:
                th, c1, nfev = optimize(probs, th0, ALPHA, TRAIN_ITERS)
                if best is None or c1 < best[1]:
                    best = (th, c1, nfev, label, c0)
            th, c1, nfev, label, c0 = best
            out["params"][f"{name}|{p}"] = dict(theta=th.tolist(), cvar_start=c0, cvar_trained=c1,
                                                start=label, nfev=nfev)
            print(f"{name:15s} p={p}: {label:14s} CVaR {c0:.4f} -> trained {c1:.4f} "
                  f"[{nfev} evals, {time.time() - t0:.0f}s]", flush=True)
    (ROOT / "results" / "e2_params.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
