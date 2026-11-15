"""
Qubit encodings of the restoration problem (paper Sec. III).

Variables: x_{f,k} = 1 iff flow f uses option k (k = K-1 is 'drop').

Penalised energy (exact-cover capacity penalty, 'cover'):
    E(x) = sum_{f,k} c_{f,k} x_{f,k}
         + A * sum_f (1 - sum_k x_{f,k})^2          [one-hot penalty encoding only]
         + P * sum_{S in minimal overloading sets} prod_{(f,k) in S} x_{f,k}
An overloading set S is a set of non-drop options of distinct flows that share a
link e and whose total normalised demand exceeds the residual r_e. An assignment
violates a capacity constraint iff it contains such a set, so penalising the
inclusion-minimal sets is exact and needs no slack qubits.

Ground-state guarantee (proved in docs, checked by brute force in the tests):
with C_drop = sum_f c_{f,drop} (cost of dropping every flow, always feasible),
P > C_drop and A > max_f c_{f,drop}, the minimum of E is attained exactly at the
optimal feasible assignments. We use P = 1.1 C_drop and A = 1.1 max_f c_{f,drop}.

Alternative ('unbalanced', Montanez-Barrera et al. 2024): replace the cover term by
sum_e [ -l1 * h_e + l2 * h_e^2 ], h_e = r_e - load_e(x). Quadratic, but the ground
state is not guaranteed to be feasible/optimal; kept for comparison (E7).

Encodings (qubit index conventions follow Qiskit little-endian: qubit i = bit i
of the basis-state integer):
  onehot_penalty : N = F*K, qubit f*K+k = x_{f,k}; X mixer; |+> start.
  onehot_xy      : N = F*K, same qubits; one-hot preserved by the XY ring mixer
                   from a W-state start, so no A term.
  binary         : N = F*log2(K), qubit f*n+j = bit j of flow f's option index.

All energies are divided by C_drop so their scale is comparable across instances.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .instance import FEAS_TOL, Instance

ENCODINGS = ("onehot_penalty", "onehot_xy", "binary")
P_FACTOR = 1.1
A_FACTOR = 1.1

Poly = dict  # frozenset[int] -> float, polynomial in Pauli-Z (Z^2 = I)


# ----------------------------------------------------------------------------
# Z-polynomial algebra
# ----------------------------------------------------------------------------

def p_const(c: float) -> Poly:
    return {frozenset(): float(c)}


def p_bit(i: int, value: int = 1) -> Poly:
    """Indicator that qubit i is in |value>: x_i = (1 - Z_i)/2, 1 - x_i = (1 + Z_i)/2."""
    s = -0.5 if value == 1 else 0.5
    return {frozenset(): 0.5, frozenset([i]): s}


def p_add(*ps: Poly) -> Poly:
    out: Poly = {}
    for p in ps:
        for k, v in p.items():
            out[k] = out.get(k, 0.0) + v
    return {k: v for k, v in out.items() if abs(v) > 1e-14}


def p_mul(p: Poly, q: Poly) -> Poly:
    out: Poly = {}
    for s, a in p.items():
        for t, b in q.items():
            k = s ^ t
            out[k] = out.get(k, 0.0) + a * b
    return {k: v for k, v in out.items() if abs(v) > 1e-14}


def p_scale(p: Poly, c: float) -> Poly:
    return {k: c * v for k, v in p.items()}


# ----------------------------------------------------------------------------
# Minimal overloading sets
# ----------------------------------------------------------------------------

def minimal_overload_sets(inst: Instance) -> list[frozenset]:
    """Inclusion-minimal sets of (f, k) options (distinct flows, k != drop) that
    overload at least one link. Exact characterisation of capacity infeasibility."""
    sets: set[frozenset] = set()
    for j, e in enumerate(inst.edges):
        r = inst.residual[j]
        users = {f: [k for k in range(inst.drop) if inst.usage[f, k, j]] for f in range(inst.F)}
        users = {f: ks for f, ks in users.items() if ks}
        flows = sorted(users)
        if sum(inst.load_coef[f] for f in flows) <= r + FEAS_TOL:
            continue                                   # link can never overload
        for m in range(2, len(flows) + 1):
            for T in itertools.combinations(flows, m):
                load = sum(inst.load_coef[f] for f in T)
                if load <= r + FEAS_TOL:
                    continue
                if load - min(inst.load_coef[f] for f in T) > r + FEAS_TOL:
                    continue                           # not minimal on this link
                for ks in itertools.product(*(users[f] for f in T)):
                    sets.add(frozenset(zip(T, ks)))
        # single options never overload: pruned candidates fit individually
        for f in flows:
            if inst.load_coef[f] > r + FEAS_TOL:
                for k in users[f]:
                    sets.add(frozenset([(f, k)]))
    # keep globally inclusion-minimal sets
    ordered = sorted(sets, key=len)
    keep: list[frozenset] = []
    for s in ordered:
        if not any(t <= s for t in keep):
            keep.append(s)
    return keep


# ----------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------

@dataclass
class Encoding:
    name: str
    inst: Instance
    capacity_mode: str               # 'cover' or 'unbalanced'
    n_qubits: int
    n_bits: int                      # qubits per flow
    scale: float                     # C_drop
    covers: list = field(default_factory=list)
    A: float = 0.0
    P: float = 0.0
    lam: tuple = (0.0, 0.0)
    unb_links: list = field(default_factory=list)   # links that can overload (others are redundant)
    unb_norm: bool = False                           # penalise h_e / r_e instead of h_e

    # --- variable maps ----------------------------------------------------
    def indicator(self, f: int, k: int) -> Poly:
        if self.name == "binary":
            p = p_const(1.0)
            for j in range(self.n_bits):
                p = p_mul(p, p_bit(f * self.n_bits + j, (k >> j) & 1))
            return p
        return p_bit(f * self.inst.K + k, 1)

    def option_masks(self, z: np.ndarray) -> np.ndarray:
        """Boolean array (F, K, len(z)): option k of flow f is selected in basis state z."""
        F, K = self.inst.F, self.inst.K
        out = np.zeros((F, K, len(z)), dtype=bool)
        for f in range(F):
            if self.name == "binary":
                kf = (z >> (f * self.n_bits)) & (K - 1)
                for k in range(K):
                    out[f, k] = kf == k
            else:
                for k in range(K):
                    out[f, k] = (z >> (f * K + k)) & 1
        return out

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Assignments (len(z), F); -1 marks a flow whose one-hot block is invalid."""
        m = self.option_masks(np.asarray(z, dtype=np.int64))
        cnt = m.sum(axis=1)
        a = m.argmax(axis=1).T.astype(int)
        a[(cnt != 1).T] = -1
        return a

    # --- energy -------------------------------------------------------------
    def polynomial(self) -> Poly:
        """Full normalised energy as a Z-polynomial (used to build circuits)."""
        inst, terms = self.inst, []
        for f in range(inst.F):
            for k in range(inst.K):
                terms.append(p_scale(self.indicator(f, k), inst.cost[f, k]))
        if self.name == "onehot_penalty":
            for f in range(inst.F):
                s = p_const(1.0)
                for k in range(inst.K):
                    s = p_add(s, p_scale(self.indicator(f, k), -1.0))
                terms.append(p_scale(p_mul(s, s), self.A))
        if self.capacity_mode == "cover":
            for S in self.covers:
                p = p_const(self.P)
                for f, k in S:
                    p = p_mul(p, self.indicator(f, k))
                terms.append(p)
        else:
            l1, l2 = self.lam
            for j in self.unb_links:
                w = 1.0 / inst.residual[j] if self.unb_norm else 1.0
                h = p_const(w * inst.residual[j])
                for f in range(inst.F):
                    for k in range(inst.drop):
                        if inst.usage[f, k, j]:
                            h = p_add(h, p_scale(self.indicator(f, k), -w * inst.load_coef[f]))
                terms.append(p_add(p_scale(h, -l1), p_scale(p_mul(h, h), l2)))
        return p_scale(p_add(*terms), 1.0 / self.scale)

    def energies(self, z: np.ndarray) -> np.ndarray:
        """Normalised energy of basis states z (vectorised direct evaluation)."""
        inst = self.inst
        z = np.asarray(z, dtype=np.int64)
        m = self.option_masks(z)
        e = np.einsum("fk,fkz->z", inst.cost, m.astype(float))
        if self.name == "onehot_penalty":
            e += self.A * ((1 - m.sum(axis=1)) ** 2).sum(axis=0)
        if self.capacity_mode == "cover":
            for S in self.covers:
                hit = np.ones(len(z), dtype=bool)
                for f, k in S:
                    hit &= m[f, k]
                e += self.P * hit
        else:
            l1, l2 = self.lam
            J = np.asarray(self.unb_links, dtype=int)
            if len(J):
                load = np.einsum("f,fke,fkz->ez", inst.load_coef, inst.usage[:, :, J], m.astype(float))
                h = inst.residual[J, None] - load
                if self.unb_norm:
                    h = h / inst.residual[J, None]
                e += (-l1 * h + l2 * h ** 2).sum(axis=0)
        return e / self.scale

    def diagonal(self) -> np.ndarray:
        return self.energies(np.arange(2 ** self.n_qubits, dtype=np.int64))

    def feasible_mask(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(valid one-hot, capacity-feasible) masks for basis states z."""
        m = self.option_masks(np.asarray(z, dtype=np.int64))
        valid = (m.sum(axis=1) == 1).all(axis=0)
        load = np.einsum("f,fke,fkz->ez", self.inst.load_coef, self.inst.usage, m.astype(float))
        feas = valid & (load <= self.inst.residual[:, None] + FEAS_TOL).all(axis=0)
        return valid, feas


def active_links(inst: Instance) -> list[int]:
    """Links whose capacity can actually be exceeded by some choice of candidates.
    Constraints on all other links are redundant and are not penalised."""
    out = []
    for j in range(len(inst.edges)):
        users = [f for f in range(inst.F) if inst.usage[f, :inst.drop, j].any()]
        if sum(inst.load_coef[f] for f in users) > inst.residual[j] + FEAS_TOL:
            out.append(j)
    return out


def build_encoding(inst: Instance, name: str, capacity_mode: str = "cover",
                   lam: tuple = (1.0, 1.0), unb_norm: bool = False) -> Encoding:
    """lam = (l1, l2) and unb_norm are used only for capacity_mode='unbalanced'; the
    default lam is a placeholder, values are chosen by grid search on development
    instances, not taken from literature."""
    if name not in ENCODINGS:
        raise ValueError(f"encoding must be one of {ENCODINGS}")
    K = inst.K
    if name == "binary":
        n_bits = int(round(np.log2(K)))
        if 2 ** n_bits != K:
            raise ValueError("binary encoding requires K to be a power of two")
    else:
        n_bits = K
    c_drop = float(inst.cost[:, inst.drop].sum())
    enc = Encoding(name=name, inst=inst, capacity_mode=capacity_mode,
                   n_qubits=inst.F * n_bits, n_bits=n_bits, scale=c_drop,
                   A=A_FACTOR * float(inst.cost[:, inst.drop].max()) if name == "onehot_penalty" else 0.0,
                   P=P_FACTOR * c_drop, lam=lam, unb_norm=unb_norm)
    if capacity_mode == "cover":
        enc.covers = minimal_overload_sets(inst)
    elif capacity_mode == "unbalanced":
        enc.unb_links = active_links(inst)
    else:
        raise ValueError("capacity_mode must be 'cover' or 'unbalanced'")
    return enc
