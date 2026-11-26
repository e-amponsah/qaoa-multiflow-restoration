"""
Classical pre-processing cost of the exact penalty: time to enumerate the minimal overloading sets and to
expand the Hamiltonian (Z-polynomial), for every E2 evaluation instance (K=4, F=3-6) and encoding.

Wall-clock times on one core of the machine that ran it (recorded in the output); they indicate scale,
not a benchmark. Usage (from repo root): python experiments/build_times.py
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from restore.encodings import ENCODINGS, build_encoding, minimal_overload_sets   # noqa: E402
from restore.instance_sets import eval_keys, load                                  # noqa: E402


def main():
    rows = []
    for F in (3, 4, 5, 6):
        for key in eval_keys(F, per_cell=4):
            inst = load(key)
            t0 = time.perf_counter()
            covers = minimal_overload_sets(inst)
            t_cov = time.perf_counter() - t0
            for name in ENCODINGS:
                enc = build_encoding(inst, name)
                t0 = time.perf_counter()
                poly = enc.polynomial()
                t_poly = time.perf_counter() - t0
                rows.append(dict(F=F, topo=key[0], rho=key[1], ftype=key[2], i=key[5], enc=name,
                                 n_covers=len(covers), terms=len(poly), cover_s=t_cov, poly_s=t_poly))
        print(f"F={F} done", flush=True)
    df = pd.DataFrame(rows)
    df["machine"] = f"{platform.processor() or platform.machine()} | {platform.system()} | Python {platform.python_version()}"
    df.to_csv(ROOT / "results" / "build_times.csv", index=False)
    print(df.groupby(["enc", "F"])[["n_covers", "terms", "cover_s", "poly_s"]].agg(["median", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
