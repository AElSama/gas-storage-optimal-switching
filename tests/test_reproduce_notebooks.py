"""The package must reproduce the thesis notebooks bit for bit (same seeds,
same numbers). Small configurations so the suite stays fast."""
import numpy as np
import pytest

from gas_storage import engine as E
from gas_storage import models as Mo
from legacy_notebooks import nb02, nb03

SMALL = {"M": 60, "N": 300, "N_eval": 1500, "n_grid": 12, "degree": 4, "ridge": 1e-4}


def _same_coefs(a, b):
    return all(np.array_equal(a[j][m], b[j][m]) for j in E.REG for m in range(len(a[j])))


@pytest.mark.parametrize("use_quasi", [False, True])
def test_model1_bitwise(use_quasi):
    p_old = nb02.set_degree(dict(nb02.BASE, a_in=0.06 * 365, a_out=0.25 * 365), 4)
    old = nb02.make_ex1(p_old)
    new = Mo.make_ex1(Mo.ex1_params(0.06, 0.25))
    cc_old = nb02.train_backward(old, SMALL, np.random.default_rng(83), use_quasi=use_quasi)
    cc_new = E.train_backward(new, SMALL, np.random.default_rng(83), use_quasi=use_quasi)
    assert _same_coefs(cc_old, cc_new)
    pv_old = nb02.value_forward_vec(old, cc_old, SMALL, np.random.default_rng(84))
    pv_new = E.value_forward(new, cc_new, SMALL, np.random.default_rng(84))
    assert np.array_equal(pv_old, pv_new)
    assert nb02.value_tvr(old, cc_old) == E.value_tvr(new, cc_new)


def test_model1_record_is_neutral():
    phys = Mo.make_ex1(Mo.ex1_params(0.06, 0.25))
    cc = E.train_backward(phys, SMALL, np.random.default_rng(83))
    a = E.value_forward(phys, cc, SMALL, np.random.default_rng(84))
    b, tr = E.value_forward(phys, cc, SMALL, np.random.default_rng(84), record=True)
    c, steps = E.value_forward(phys, cc, SMALL, np.random.default_rng(84), return_steps=True)
    assert np.array_equal(a, b) and np.array_equal(a, c)
    assert tr["c"].shape == (SMALL["M"], SMALL["N_eval"])


def test_model2_bitwise():
    p_old = dict(Mo.P2); old = nb02.make_ex2(p_old)
    new = Mo.make_ex2(dict(Mo.P2))
    cfg = dict(SMALL, ridge=1e-5)
    cc_old = nb02.train_backward(old, cfg, np.random.default_rng(7))
    cc_new = E.train_backward(new, cfg, np.random.default_rng(7))
    assert _same_coefs(cc_old, cc_new)
    assert np.array_equal(nb02.value_forward_vec(old, cc_old, cfg, np.random.default_rng(8)),
                          E.value_forward(new, cc_new, cfg, np.random.default_rng(8)))


def test_model3_bitwise():
    cfg = dict(SMALL, degree=3)
    params = dict(Mo.PARAMS3)
    cc_old, basis, _ = nb03.train_backward(cfg, params, np.random.default_rng(11))
    phys = Mo.make_two_factor(params, degree=3)
    cc_new = E.train_backward(phys, cfg, np.random.default_rng(11))
    assert _same_coefs(cc_old, cc_new)
    pv_old = nb03.value_forward(cc_old, basis, cfg, params, np.random.default_rng(200))
    pv_new = E.value_forward(phys, cc_new, cfg, np.random.default_rng(200))
    assert np.array_equal(pv_old, pv_new)
