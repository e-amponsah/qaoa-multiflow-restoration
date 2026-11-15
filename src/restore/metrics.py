"""
Solution-quality metrics shared by QAOA, SA and hardware runs.

State table: for every basis state z, whether it decodes to a valid assignment, whether
that assignment is capacity-feasible, and its true (unpenalised) cost. 'Optimal' states
are feasible states whose cost equals the exact MILP optimum (within 1e-9).

Distribution metrics (exact, from probabilities):
  p_valid, p_feasible, p_opt, tts99 = ceil(ln 0.01 / ln(1 - p_opt)) shots.
Sample metrics (from S drawn basis states):
  best feasible cost (falls back to dropping every flow - always feasible - if no
  sample is feasible), relative gap to the optimum, fraction feasible / optimal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .instance import FEAS_TOL

CHUNK = 1 << 16


@dataclass
class StateTable:
    valid: np.ndarray
    feasible: np.ndarray
    cost: np.ndarray          # true cost (nan where invalid)
    optimal: np.ndarray
    opt_cost: float


def state_table(enc, opt_cost: float, z: np.ndarray | None = None) -> StateTable:
    inst = enc.inst
    if z is None:
        z = np.arange(2 ** enc.n_qubits, dtype=np.int64)
    valid = np.zeros(len(z), bool); feas = np.zeros(len(z), bool); cost = np.full(len(z), np.nan)
    f_idx = np.arange(inst.F)
    for s in range(0, len(z), CHUNK):
        zc = z[s:s + CHUNK]
        a = enc.decode(zc)                                   # (n, F), -1 invalid
        ok = (a >= 0).all(axis=1)
        aa = np.where(a >= 0, a, 0)
        c = inst.cost[f_idx, aa].sum(axis=1)
        load = (inst.load_coef[None, :, None] * inst.usage[f_idx, aa, :]).sum(axis=1)
        fe = ok & (load <= inst.residual[None, :] + FEAS_TOL).all(axis=1)
        valid[s:s + CHUNK], feas[s:s + CHUNK] = ok, fe
        cost[s:s + CHUNK] = np.where(ok, c, np.nan)
    optimal = feas & (np.abs(np.nan_to_num(cost, nan=np.inf) - opt_cost) <= 1e-9)
    return StateTable(valid, feas, cost, optimal, opt_cost)


def tts99(p: float) -> float:
    if p >= 0.99:
        return 1.0
    if p <= 0:
        return math.inf
    return math.ceil(math.log(0.01) / math.log(1 - p))


def distribution_metrics(table: StateTable, probs: np.ndarray) -> dict:
    p_opt = float(probs[table.optimal].sum())
    return dict(p_valid=float(probs[table.valid].sum()), p_feasible=float(probs[table.feasible].sum()),
                p_opt=p_opt, tts99=tts99(p_opt))


def sample_metrics(table: StateTable, idx: np.ndarray, drop_all_cost: float) -> dict:
    """idx: indices into the table (basis states) of the drawn samples."""
    feas = table.feasible[idx]
    if feas.any():
        best = float(np.nanmin(table.cost[idx][feas]))
    else:
        best = drop_all_cost
    return dict(best_cost=best, gap=(best - table.opt_cost) / table.opt_cost,
                found_opt=bool(table.optimal[idx].any()), any_feasible=bool(feas.any()),
                frac_feasible=float(feas.mean()), frac_opt=float(table.optimal[idx].mean()))
