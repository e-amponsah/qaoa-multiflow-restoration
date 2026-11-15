import itertools

import numpy as np
import pytest

from restore.classical import independent, milp_candidate
from restore.encodings import ENCODINGS, build_encoding, minimal_overload_sets
from restore.instance import FAILURE_TYPES, evaluate, get_instance


def _coupled(n_per=6, F=3, K=4):
    out = []
    for topo, ftype, i in itertools.product(("polska", "nobel-germany"), FAILURE_TYPES, range(40)):
        inst = get_instance(topo, 0.9, ftype, F, K, 5000 + i)
        if inst is not None and not independent(inst)["feasible"]:
            out.append(inst)
        if sum(1 for x in out if x.topo == topo and x.failure_type == ftype) >= n_per:
            continue
    # keep at most n_per per (topo, ftype)
    seen, keep = {}, []
    for x in out:
        key = (x.topo, x.failure_type)
        if seen.get(key, 0) < n_per:
            keep.append(x); seen[key] = seen.get(key, 0) + 1
    return keep


COUPLED = _coupled()


def _poly_diag(poly, n):
    z = np.arange(2 ** n, dtype=np.int64)
    d = np.zeros(2 ** n)
    for S, c in poly.items():
        mask = sum(1 << q for q in S)
        d += c * (1 - 2 * (np.bitwise_count(z & mask).astype(np.int64) & 1))
    return d


def test_have_coupled_instances():
    assert len(COUPLED) >= 20


@pytest.mark.parametrize("inst", COUPLED)
def test_cover_sets_characterise_infeasibility(inst):
    covers = minimal_overload_sets(inst)
    assert all(len(s) >= 2 for s in covers)              # pruned candidates fit alone
    for a in itertools.product(range(inst.K), repeat=inst.F):
        chosen = {(f, k) for f, k in enumerate(a)}
        has_cover = any(s <= chosen for s in covers)
        assert has_cover == (not evaluate(inst, a)["feasible"])


@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.parametrize("inst", COUPLED[:12])
def test_polynomial_equals_direct_energy(inst, name):
    for mode, norm in (("cover", False), ("unbalanced", False), ("unbalanced", True)):
        enc = build_encoding(inst, name, capacity_mode=mode, lam=(0.7, 1.3), unb_norm=norm)
        assert np.allclose(_poly_diag(enc.polynomial(), enc.n_qubits), enc.diagonal(), atol=1e-9)


@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.parametrize("inst", COUPLED)
def test_ground_state_is_milp_optimum(inst, name):
    enc = build_encoding(inst, name)
    diag = enc.diagonal()
    z = np.arange(2 ** enc.n_qubits)
    valid, feas = enc.feasible_mask(z)
    if name == "onehot_xy":
        diag = np.where(valid, diag, np.inf)                 # XY dynamics stay in the one-hot subspace
    zmin = int(np.argmin(diag))
    a = enc.decode(np.array([zmin]))[0]
    assert (a >= 0).all() and feas[zmin]
    opt = milp_candidate(inst)["cost"]
    assert evaluate(inst, a)["cost"] == pytest.approx(opt, abs=1e-9)
    # every optimal-energy state is an optimal assignment
    ties = np.flatnonzero(np.isclose(diag, diag[zmin], atol=1e-12))
    for t in ties:
        assert feas[t]


@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.parametrize("inst", COUPLED[:8])
def test_feasible_mask_matches_evaluate(inst, name):
    enc = build_encoding(inst, name)
    z = np.arange(2 ** enc.n_qubits)
    valid, feas = enc.feasible_mask(z)
    dec = enc.decode(z)
    assert np.array_equal(valid, (dec >= 0).all(axis=1))
    for zi in np.flatnonzero(valid)[:: max(1, valid.sum() // 200)]:
        assert feas[zi] == evaluate(inst, dec[zi])["feasible"]


def test_qubit_counts():
    inst = COUPLED[0]
    assert build_encoding(inst, "onehot_penalty").n_qubits == inst.F * inst.K
    assert build_encoding(inst, "onehot_xy").n_qubits == inst.F * inst.K
    assert build_encoding(inst, "binary").n_qubits == inst.F * 2
