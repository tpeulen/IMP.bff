"""Time-averaged kappa^2 of rotating dyes (PRD-157): the simulator, pinned by its limits, and
the shipped surrogate, pinned by the simulator.

* The mean of a time average is the average: 2/3 for every window and every pair of
  diffusion coefficients.
* T D -> 0: nothing moves, the static isotropic density (isotropic_kappa2_density).
* One dye static, the other averaged out (T D_D >> 1): with mu_A fixed and R_DA along x,
  <kappa^2>_D = |mu_A - 3 a_x x|^2 / 3 = (1 + 3 a_x^2) / 3, a_x uniform on [-1, 1]: its
  q-quantile is 1/3 + q^2. Exact, and it fails if the donor does not diffuse isotropically or
  the average is taken wrong.
"""
import numpy as np
import pytest

import IMP
import IMP.bff as bff


def _sim(t_dd, t_da, n=20000, seed=1, max_step=0.02, bins=121):
    """max_step 0.02: converged (test_the_step_is_converged), and four times faster than the default."""
    d = bff.simulate_time_averaged_kappa2(1.0, t_dd, t_da, n, bins, seed, max_step)
    return np.asarray(d.values, float), np.asarray(d.hist, float), np.asarray(d.scale, float)


@pytest.mark.parametrize("t_dd,t_da", [(0.0, 0.0), (0.01, 0.3), (1.0, 1.0), (20.0, 0.0)])
def test_the_mean_is_two_thirds_for_every_window(t_dd, t_da):
    v, _, _ = _sim(t_dd, t_da, n=40000)
    assert v.mean() == pytest.approx(2 / 3, abs=4 * v.std() / np.sqrt(v.size))


def test_no_motion_is_the_static_isotropic_density():
    _, h, edges = _sim(1e-5, 1e-5, n=200000, bins=41)
    p = h / h.sum()
    fine = np.linspace(0, 4, 40001)
    mid = 0.5 * (fine[1:] + fine[:-1])
    dens = np.asarray(bff.isotropic_kappa2_density(mid.tolist()), float) * np.diff(fine)
    exact = np.histogram(mid, bins=edges, weights=dens)[0]
    assert 0.5 * np.abs(p - exact / exact.sum()).sum() < 0.01


def test_a_static_acceptor_and_a_fast_donor_give_the_exact_quantiles():
    """The q-quantile of (1 + 3 a_x^2)/3 is 1/3 + q^2 and its SD sqrt(4/45). Away from the
    edge at 1/3 only: there the CDF sqrt(y - 1/3) is vertical, and the residual spread a finite
    T D leaves (SD ~ sqrt(Var kappa^2 / (3 T D)) ~ 0.02 here) moves it by its square root."""
    v, _, _ = _sim(200.0, 0.0, n=10000)
    for q in (0.25, 0.5, 0.75, 0.9):
        assert np.quantile(v, q) == pytest.approx(1 / 3 + q * q, abs=0.025), q
    assert v.std() == pytest.approx(np.sqrt(4 / 45), abs=0.01)


def test_the_distribution_narrows_as_the_dyes_rotate_faster():
    sd = [_sim(x, x, n=8000)[0].std() for x in (0.01, 1.0, 30.0)]
    assert sd[0] > sd[1] > sd[2]
    assert sd[2] < 0.15


def test_the_step_is_converged():
    a = _sim(3.0, 0.5, n=40000, seed=2, max_step=0.02, bins=41)[1]
    b = _sim(3.0, 0.5, n=40000, seed=3, max_step=0.0025, bins=41)[1]
    assert 0.5 * np.abs(a / a.sum() - b / b.sum()).sum() < 0.02


def test_reproducible_and_refuses_nonsense():
    np.testing.assert_array_equal(_sim(1.0, 2.0, n=200, seed=5)[0], _sim(1.0, 2.0, n=200, seed=5)[0])
    with pytest.raises(IMP.ValueException):
        bff.simulate_time_averaged_kappa2(0.0, 1.0, 1.0)
    with pytest.raises(IMP.ValueException):
        bff.simulate_time_averaged_kappa2(1.0, -1.0, 1.0)


# --- the shipped surrogate ---------------------------------------------------

def _net(window, dd, da):
    d = bff.time_averaged_kappa2_distribution(window, dd, da)
    return np.asarray(d.hist, float)


def test_the_surrogate_is_a_distribution_symmetric_in_the_two_dyes():
    p = _net(4.0, 0.05, 0.3)
    assert p.shape == (120,) and p.min() >= 0 and p.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(p, _net(4.0, 0.3, 0.05), atol=1e-12)
    np.testing.assert_allclose(p, _net(1.0, 0.2, 1.2), atol=1e-12)   # only T D matters


def test_the_surrogate_refuses_beyond_its_range_and_takes_slow_dyes_as_static():
    lo, hi = bff.time_averaged_kappa2_range()
    with pytest.raises(IMP.ValueException):
        _net(1.0, 10 ** (hi + 0.5), 1.0)
    np.testing.assert_allclose(_net(1.0, 0.0, 0.0), _net(1.0, 10 ** lo, 10 ** lo), atol=1e-12)


@pytest.mark.parametrize("t_dd,t_da", [(0.002, 0.002), (0.05, 0.7), (1.0, 1.0), (3.0, 40.0), (90.0, 90.0)])
def test_the_surrogate_matches_the_simulator(t_dd, t_da):
    _, h, _ = _sim(t_dd, t_da, n=20000 if max(t_dd, t_da) < 10 else 8000, seed=11)
    tv = 0.5 * np.abs(h / h.sum() - _net(1.0, t_dd, t_da)).sum()
    assert tv < 0.07, tv   # sampling alone is ~0.02-0.04 at these sample sizes
