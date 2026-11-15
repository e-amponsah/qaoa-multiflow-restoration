"""
Exact statevector QAOA simulator for diagonal cost Hamiltonians.

State convention: Qiskit little-endian (qubit i = bit i of the basis index).
Layer l applies U_C(gamma_l) = exp(-i gamma_l H_C) then the mixer U_M(beta_l).

Mixers
  'x'  : U_M = prod_q exp(-i beta X_q)                       (standard QAOA)
  'xy' : parity-partitioned XY ring mixer per flow block (Hadfield et al. 2019;
         Wang et al. 2020): for each block of K qubits, ring edges (j, j+1 mod K)
         are split into even/odd groups of disjoint pairs, and
         U_M = prod_groups prod_pairs exp(-i beta (X_a X_b + Y_a Y_b)/2).
         It preserves Hamming weight within each block, so a one-hot start stays
         one-hot.
Initial states: '+' = uniform superposition; 'w' = product of per-block W states.

Objective: CVaR_alpha of the energy distribution (Barkoutsos et al. 2020),
computed exactly from the statevector probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------
# Mixers and initial states
# ----------------------------------------------------------------------------

def apply_x_mixer(psi: np.ndarray, beta: float, n: int) -> np.ndarray:
    c, s = np.cos(beta), -1j * np.sin(beta)
    for q in range(n):
        v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
        a = v[:, 0, :].copy()
        b = v[:, 1, :]
        v[:, 0, :] = c * a + s * b
        v[:, 1, :] = c * b + s * a
    return psi


def xy_ring_groups(n_blocks: int, K: int) -> list[list[tuple[int, int]]]:
    """Pairs of qubits for the parity ring mixer, grouped so pairs in a group are disjoint."""
    ring = [(j, (j + 1) % K) for j in range(K)] if K > 2 else [(0, 1)]
    even = [e for i, e in enumerate(ring) if i % 2 == 0]
    odd = [e for i, e in enumerate(ring) if i % 2 == 1]
    groups_local = [even, odd]
    if K > 2 and K % 2 == 1:                    # last edge clashes with the first
        groups_local = [even[:-1], odd, [even[-1]]]
    groups = []
    for g in groups_local:
        if g:
            groups.append([(b * K + a, b * K + c) for b in range(n_blocks) for a, c in g])
    return groups


@lru_cache(maxsize=64)
def _pair_indices(n: int, a: int, b: int):
    z = np.arange(2 ** n, dtype=np.int64)
    i10 = z[(((z >> a) & 1) == 1) & (((z >> b) & 1) == 0)]
    i01 = i10 ^ (1 << a) ^ (1 << b)
    return i10, i01


def apply_xy_mixer(psi: np.ndarray, beta: float, n: int, groups) -> np.ndarray:
    c, s = np.cos(beta), -1j * np.sin(beta)
    for g in groups:
        for a, b in g:
            i10, i01 = _pair_indices(n, a, b)
            x, y = psi[i10].copy(), psi[i01]
            psi[i10] = c * x + s * y
            psi[i01] = c * y + s * x
    return psi


def initial_state(kind: str, n: int, n_blocks: int = 0, K: int = 0) -> np.ndarray:
    if kind == "+":
        return np.full(2 ** n, 2 ** (-n / 2), dtype=np.complex128)
    if kind == "w":
        block = np.zeros(2 ** K, dtype=np.complex128)
        block[[1 << k for k in range(K)]] = 1 / np.sqrt(K)
        psi = np.ones(1, dtype=np.complex128)
        for _ in range(n_blocks):
            psi = np.kron(block, psi)          # block b occupies qubits b*K .. b*K+K-1
        return psi
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Problem wrapper
# ----------------------------------------------------------------------------

@dataclass
class QAOAProblem:
    diag: np.ndarray           # normalised energy of every basis state
    n: int
    mixer: str                 # 'x' or 'xy'
    init: str                  # '+' or 'w'
    groups: list | None = None
    n_blocks: int = 0
    K: int = 0

    def __post_init__(self):
        self.psi0 = initial_state(self.init, self.n, self.n_blocks, self.K)
        self.order = np.argsort(self.diag, kind="stable")
        self.sorted_diag = self.diag[self.order]

    @classmethod
    def from_encoding(cls, enc) -> "QAOAProblem":
        diag = enc.diagonal()
        if enc.name == "onehot_xy":
            return cls(diag, enc.n_qubits, "xy", "w", xy_ring_groups(enc.inst.F, enc.inst.K),
                       enc.inst.F, enc.inst.K)
        return cls(diag, enc.n_qubits, "x", "+")

    def state(self, theta: np.ndarray) -> np.ndarray:
        p = len(theta) // 2
        psi = self.psi0.copy()
        for l in range(p):
            psi *= np.exp(-1j * theta[l] * self.diag)
            if self.mixer == "x":
                apply_x_mixer(psi, theta[p + l], self.n)
            else:
                apply_xy_mixer(psi, theta[p + l], self.n, self.groups)
        return psi

    def probs(self, theta) -> np.ndarray:
        return np.abs(self.state(np.asarray(theta, dtype=float))) ** 2

    def cvar(self, probs: np.ndarray, alpha: float) -> float:
        ps = probs[self.order]
        cum = np.cumsum(ps)
        take = np.clip(alpha - (cum - ps), 0.0, ps)     # mass taken from each sorted state
        return float((take * self.sorted_diag).sum() / alpha)


def linear_ramp(p: int, d_gamma: float, d_beta: float) -> np.ndarray:
    t = (np.arange(p) + 0.5) / p
    return np.concatenate([d_gamma * t, d_beta * (1 - t)])


def interp(theta_prev: np.ndarray) -> np.ndarray:
    """INTERP initialisation (Zhou et al., PRX 10, 021067, 2020): depth p-1 angles ->
    depth p angles by linear interpolation, applied to gammas and betas separately."""
    q = len(theta_prev) // 2
    out = []
    for v in (np.asarray(theta_prev[:q]), np.asarray(theta_prev[q:])):
        padded = np.concatenate([[0.0], v, [0.0]])
        p = q + 1
        out.append(np.array([(i / q) * padded[i] + ((q - i) / q) * padded[i + 1] for i in range(p)]))
    return np.concatenate(out)


def optimize(problems: list[QAOAProblem], theta0: np.ndarray, alpha: float,
             maxiter: int) -> tuple[np.ndarray, float, int]:
    """Minimise the mean CVaR over one or more problems (one problem = per-instance
    refinement; several = parameter training for transfer)."""
    def f(theta):
        return float(np.mean([pr.cvar(pr.probs(theta), alpha) for pr in problems]))
    res = minimize(f, np.asarray(theta0, float), method="COBYLA",
                   options={"maxiter": maxiter, "rhobeg": 0.2})
    return res.x, float(res.fun), int(res.nfev)
