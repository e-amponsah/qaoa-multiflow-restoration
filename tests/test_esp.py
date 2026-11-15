"""Estimated success probability: equals the product of calibrated fidelities."""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime.fake_provider import FakeFez

from restore.circuits import estimated_success_probability


def test_esp_matches_manual_product():
    b = FakeFez()
    qc = QuantumCircuit(3)
    qc.h(0); qc.cx(0, 1); qc.cx(1, 2); qc.measure_all()
    tq = transpile(qc, backend=b, optimization_level=1, seed_transpiler=3)
    manual = 1.0
    for ins in tq.data:
        name = ins.operation.name
        if name in b.target and name not in ("barrier", "delay"):
            pr = b.target[name].get(tuple(tq.find_bit(q).index for q in ins.qubits))
            if pr is not None and pr.error is not None:
                manual *= 1 - pr.error
    esp = estimated_success_probability(tq, b)
    assert 0 < esp < 1
    assert np.isclose(esp, manual, rtol=1e-12)


def test_esp_decreases_with_more_gates():
    b = FakeFez()
    small, big = QuantumCircuit(2), QuantumCircuit(2)
    small.cx(0, 1)
    for _ in range(20):
        big.cx(0, 1)
    ts = transpile(small, backend=b, optimization_level=0, initial_layout=[0, 1])
    tb = transpile(big, backend=b, optimization_level=0, initial_layout=[0, 1])
    assert estimated_success_probability(tb, b) < estimated_success_probability(ts, b)
