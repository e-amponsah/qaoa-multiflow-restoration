import numpy as np
import pytest

from restore.classical import milp_candidate
from restore.encodings import ENCODINGS, build_encoding
from restore.metrics import distribution_metrics, sample_metrics, state_table, tts99
from restore.qaoa import QAOAProblem
from restore.sa import anneal

from test_encodings import COUPLED


@pytest.mark.parametrize("name", ENCODINGS)
@pytest.mark.parametrize("inst", COUPLED[:6])
def test_sa_finds_optimum_small(inst, name):
    enc = build_encoding(inst, name)
    opt = milp_candidate(inst)["cost"]
    tab = state_table(enc, opt)
    z = anneal(enc, enc.diagonal(), reads=256, sweeps=200, rng=np.random.default_rng(1))
    if name == "onehot_xy":
        assert tab.valid[z].all()                     # option moves never leave one-hot
    m = sample_metrics(tab, z, float(inst.cost[:, -1].sum()))
    assert m["found_opt"] and m["gap"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("name", ENCODINGS)
def test_metric_ordering_and_uniform(name):
    inst = COUPLED[3]
    enc = build_encoding(inst, name)
    opt = milp_candidate(inst)["cost"]
    tab = state_table(enc, opt)
    assert tab.optimal.any()
    pr = QAOAProblem.from_encoding(enc)
    dm = distribution_metrics(tab, pr.probs(np.array([0.3, 0.6])))
    assert dm["p_opt"] <= dm["p_feasible"] <= dm["p_valid"] <= 1 + 1e-12
    # zero-depth: uniform (or W) start gives exact closed-form p_valid
    dm0 = distribution_metrics(tab, np.abs(pr.psi0) ** 2)
    if name == "onehot_xy" or name == "binary":
        assert dm0["p_valid"] == pytest.approx(1.0)
    else:
        assert dm0["p_valid"] == pytest.approx((inst.K / 2 ** inst.K) ** inst.F)


def test_tts():
    assert tts99(1.0) == 1 and tts99(0.0) == np.inf
    assert tts99(0.5) == 7
