"""
Qiskit circuits for the three encodings (used for resource counts and hardware).

- Cost layer: exp(-i gamma H_C) with H_C the encoding's Z-polynomial, synthesised by
  Qiskit's PauliEvolutionGate (terms commute, so the evolution is exact; each
  degree-m Z-string becomes a CNOT ladder with 2(m-1) two-qubit gates).
- X mixer: RX(2 beta) on every qubit.
- XY mixer: XXPlusYYGate(2 beta) = exp(-i beta (XX+YY)/2) on the parity ring pairs.
- '+' start: Hadamards. 'w' start: per-block W state via the standard linear
  cascade (X, then K-1 x [CRY(2 arccos sqrt(1/(K-j))), CX]).

Resource targets (E3): IBM Heron heavy-hex (FakeFez, basis
{cz, rz, sx, x}) and an all-to-all device with the SAME basis, so the difference
isolates connectivity.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate, XXPlusYYGate
from qiskit.quantum_info import SparsePauliOp

from .qaoa import xy_ring_groups

HERON_BASIS = ["cz", "rz", "sx", "x"]


def cost_operator(poly: dict, n: int) -> SparsePauliOp | None:
    terms = [("Z" * len(S), sorted(S), c) for S, c in poly.items() if len(S) > 0]
    if not terms:
        return None
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n).simplify(atol=1e-12)


def w_state_block(qc: QuantumCircuit, qubits: list[int]) -> None:
    K = len(qubits)
    qc.x(qubits[0])
    for j in range(K - 1):
        theta = 2 * np.arccos(np.sqrt(1.0 / (K - j)))
        qc.cry(theta, qubits[j], qubits[j + 1])
        qc.cx(qubits[j + 1], qubits[j])


def qaoa_circuit(enc, theta, measure: bool = False) -> QuantumCircuit:
    n = enc.n_qubits
    p = len(theta) // 2
    op = cost_operator(enc.polynomial(), n)
    qc = QuantumCircuit(n)
    xy = enc.name == "onehot_xy"
    if xy:
        K = enc.inst.K
        for b in range(enc.inst.F):
            w_state_block(qc, list(range(b * K, (b + 1) * K)))
        groups = xy_ring_groups(enc.inst.F, K)
    else:
        qc.h(range(n))
    for l in range(p):
        if op is not None:
            qc.append(PauliEvolutionGate(op, time=float(theta[l])), range(n))
        if xy:
            for g in groups:
                for a, b in g:
                    qc.append(XXPlusYYGate(2 * float(theta[p + l])), [a, b])
        else:
            qc.rx(2 * float(theta[p + l]), range(n))
    if measure:
        qc.measure_all()
    return qc


def resource_counts(qc: QuantumCircuit, backend=None, seed: int = 11,
                    optimization_level: int = 3) -> dict:
    """Two-qubit gate count and depth after transpilation to heavy-hex (backend)
    or to an all-to-all device with the Heron basis (backend=None)."""
    if backend is not None:
        tq = transpile(qc, backend=backend, optimization_level=optimization_level, seed_transpiler=seed)
    else:
        tq = transpile(qc, basis_gates=HERON_BASIS, optimization_level=optimization_level,
                       seed_transpiler=seed)
    ops = tq.count_ops()
    twoq = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
    return dict(twoq=int(twoq), depth=int(tq.depth()),
                twoq_depth=int(tq.depth(lambda ins: ins.operation.num_qubits == 2)),
                n_physical=len({tq.find_bit(q).index for ins in tq.data for q in ins.qubits}))


def estimated_success_probability(tq: QuantumCircuit, backend) -> float:
    """ESP = product over all gates and measurements of (1 - calibrated error) on the
    physical qubits used (backend.target). Idle decoherence is not included, so ESP is an
    optimistic (upper-bound-like) fidelity proxy. Gates without error data count as 1."""
    target = backend.target
    log_esp = 0.0
    for ins in tq.data:
        name = ins.operation.name
        if name in ("barrier", "delay") or name not in target:
            continue
        qargs = tuple(tq.find_bit(q).index for q in ins.qubits)
        props = target[name].get(qargs)
        if props is not None and props.error is not None:
            log_esp += np.log1p(-min(props.error, 1.0 - 1e-15))
    return float(np.exp(log_esp))
