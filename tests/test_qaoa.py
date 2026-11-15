import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from restore.circuits import qaoa_circuit, resource_counts
from restore.encodings import ENCODINGS, build_encoding
from restore.instance import get_instance
from restore.qaoa import QAOAProblem, linear_ramp, optimize, xy_ring_groups

from test_encodings import COUPLED


def _small(F=2):
    for i in range(5000, 5100):
        inst = get_instance("polska", 0.9, "link", F, 4, i)
        if inst is not None:
            return inst
    raise RuntimeError


def _fidelity(a, b):
    return abs(np.vdot(a, b)) ** 2


@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.parametrize("p", [1, 2])
def test_numpy_simulator_matches_qiskit(name, p):
    inst = _small(F=2 if name != "binary" else 3)
    enc = build_encoding(inst, name)
    pr = QAOAProblem.from_encoding(enc)
    theta = np.random.default_rng(p).uniform(0.1, 1.5, size=2 * p)
    ours = pr.state(theta)
    ref = Statevector(qaoa_circuit(enc, theta)).data
    assert _fidelity(ours, ref) == pytest.approx(1.0, abs=1e-9)


def test_xy_mixer_preserves_one_hot():
    inst = COUPLED[0]
    enc = build_encoding(inst, "onehot_xy")
    pr = QAOAProblem.from_encoding(enc)
    probs = pr.probs(np.array([0.7, 0.3, 1.1, 0.9]))
    valid, _ = enc.feasible_mask(np.arange(2 ** enc.n_qubits))
    assert probs.sum() == pytest.approx(1.0, abs=1e-10)
    assert probs[valid].sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("name", ENCODINGS)
def test_norm_and_cvar(name):
    enc = build_encoding(COUPLED[1], name)
    pr = QAOAProblem.from_encoding(enc)
    pb = pr.probs(np.array([0.4, 0.8]))
    assert pb.sum() == pytest.approx(1.0, abs=1e-10)
    assert pr.cvar(pb, 1.0) == pytest.approx(float(pb @ pr.diag), rel=1e-10)
    assert pr.cvar(pb, 0.1) <= pr.cvar(pb, 1.0) + 1e-12
    assert pr.cvar(pb, 1e-9) >= pr.diag.min() - 1e-9


def test_xy_groups_disjoint_and_complete():
    for K in (2, 3, 4, 5, 8):
        groups = xy_ring_groups(2, K)
        pairs = [pq for g in groups for pq in g]
        for g in groups:
            qs = [q for pq in g for q in pq]
            assert len(qs) == len(set(qs))
        expected = 2 * (K if K > 2 else 1)
        assert len(pairs) == expected


def test_optimizer_improves_cvar():
    enc = build_encoding(COUPLED[2], "binary")
    pr = QAOAProblem.from_encoding(enc)
    th0 = linear_ramp(2, 0.5, 0.5)
    before = pr.cvar(pr.probs(th0), 0.2)
    th, after, _ = optimize([pr], th0, 0.2, 60)
    assert after <= before + 1e-12


def test_resource_counts_run():
    enc = build_encoding(COUPLED[0], "binary")
    qc = qaoa_circuit(enc, linear_ramp(1, 0.3, 0.3), measure=True)
    r = resource_counts(qc)
    assert r["twoq"] > 0 and r["depth"] > 0
