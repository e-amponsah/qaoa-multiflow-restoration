"""
Fixed instance sets shared by all quantum experiments (paper Sec. IV).

Cells: topology in {polska, nobel-germany} x rho in {0.7, 0.9} x failure type (3) = 12.
Only COUPLED instances are kept (independent per-flow choice is capacity-infeasible).
  eval_keys(F): first `per_cell` coupled instances per cell from indices 0..999.
  dev_keys(F):  first `per_cell` coupled instances per cell from indices 1000..1999
                (parameter training / design choices only; never evaluated).
"""

from __future__ import annotations

import itertools
from functools import lru_cache

from .classical import independent
from .instance import FAILURE_TYPES, get_instance

TOPOS = ("polska", "nobel-germany")
RHOS = (0.7, 0.9)
K_DEFAULT = 4


@lru_cache(maxsize=None)
def _keys(F: int, K: int, per_cell: int, start: int, stop: int) -> tuple:
    out = []
    for topo, rho, ft in itertools.product(TOPOS, RHOS, FAILURE_TYPES):
        n = 0
        for i in range(start, stop):
            inst = get_instance(topo, rho, ft, F, K, i)
            if inst is not None and not independent(inst)["feasible"]:
                out.append((topo, rho, ft, F, K, i))
                n += 1
                if n == per_cell:
                    break
    return tuple(out)


def eval_keys(F: int, K: int = K_DEFAULT, per_cell: int = 4) -> tuple:
    return _keys(F, K, per_cell, 0, 1000)


def dev_keys(F: int, K: int = K_DEFAULT, per_cell: int = 1) -> tuple:
    return _keys(F, K, per_cell, 1000, 2000)


def load(key):
    return get_instance(*key)
