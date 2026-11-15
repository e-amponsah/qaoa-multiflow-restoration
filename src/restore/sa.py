"""
Simulated annealing on the SAME normalised energy as QAOA (baseline).

Moves follow the encoding:
  onehot_penalty, binary : single-bit flips on the encoding's bitstring
                           (Metropolis on exactly the Hamiltonian QAOA sees);
  onehot_xy              : option changes inside one flow's one-hot block
                           (the classical analogue of the XY mixer; never leaves
                           the one-hot subspace).
R independent reads run in parallel (vectorised); each read's FINAL state is its
sample, so the per-read success probability is comparable to QAOA's per-shot one.
Schedule: geometric from T0 to T0/1000 over `sweeps` sweeps (one sweep = n_qubits
moves per read for bit flips, F moves for option changes). T0 = median |dE| of
random moves from random states, i.e. a high-temperature start.
"""

from __future__ import annotations

import numpy as np


def _random_states(enc, R, rng):
    F, K = enc.inst.F, enc.inst.K
    if enc.name == "onehot_xy":
        k = rng.integers(K, size=(R, F))
        return (1 << (np.arange(F) * K + k)).sum(axis=1).astype(np.int64)
    return rng.integers(2 ** enc.n_qubits, size=R, dtype=np.int64)


def _propose(enc, z, rng):
    R = len(z)
    if enc.name != "onehot_xy":
        q = rng.integers(enc.n_qubits, size=R)
        return z ^ (np.int64(1) << q)
    F, K = enc.inst.F, enc.inst.K
    f = rng.integers(F, size=R)
    block = (z >> (f * K)) & ((1 << K) - 1)
    cur = np.log2(block).astype(np.int64)                 # one-hot block -> option index
    new = (cur + rng.integers(1, K, size=R)) % K           # uniformly among the other options
    return z ^ (np.int64(1) << (f * K + cur)) ^ (np.int64(1) << (f * K + new))


def anneal(enc, diag: np.ndarray, reads: int = 1024, sweeps: int = 100,
           rng: np.random.Generator | None = None) -> np.ndarray:
    """Returns the final basis state of each read."""
    rng = rng or np.random.default_rng(0)
    z = _random_states(enc, reads, rng)
    probe = _random_states(enc, 2048, rng)
    dE = np.abs(diag[_propose(enc, probe, rng)] - diag[probe])
    T0 = float(np.median(dE[dE > 0])) if np.any(dE > 0) else 1.0
    moves_per_sweep = enc.inst.F if enc.name == "onehot_xy" else enc.n_qubits
    steps = sweeps * moves_per_sweep
    temps = T0 * (1e-3) ** (np.arange(steps) / max(1, steps - 1))
    e = diag[z]
    for T in temps:
        z2 = _propose(enc, z, rng)
        e2 = diag[z2]
        acc = (e2 <= e) | (rng.random(reads) < np.exp(-(e2 - e) / T))
        z = np.where(acc, z2, z)
        e = np.where(acc, e2, e)
    return z
