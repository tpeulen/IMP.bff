"""Time-averaged kappa^2 with restricted rotation (PRD-161 step 2): the order-parameter
simulator, pinned by its limits.

* S = 0 is the free-rotation simulator of PRD-157, bit for bit (same random stream).
* The equilibrium of the walk has <P2> = S: with the donor axis and a frozen acceptor both
  along R_DA (x), kappa = mu_D.x - 3 mu_Dx = -2 cos(beta), so <kappa^2> = 4 (2S + 1)/3 --
  at a short window (the start, drawn from exp(k P2)) and at a long one (the dynamics).
* S = 1 is frozen: kbar2 = kappa^2 of the axes for every window.
* The mean of kbar2 is the closed form <kappa^2>(S) (paper eq. 7) for every window.
* The step is converged at the bound the training uses.
"""
import numpy as np
import pytest

import IMP.bff as bff


def motion(d_d, d_a, s_d=0.0, s_a=0.0, axes=None):
    m = bff.Kappa2Motion(d_d, d_a, s_d, s_a)
    if axes is not None:
        m.set_axes(*axes)
    return m


def values(window, m, n=20000, seed=1, max_step=0.005, bins=121):
    d = bff.simulate_restricted_time_averaged_kappa2(window, m, n, bins, seed, max_step)
    return np.asarray(d.values, float)


# The free simulator's output before PRD-161 (dev 335a4f756), recorded from that build:
# (window, D_D, D_A, n, bins, seed, max_step) -> (sum of the values, the first three).
# Recorded on macOS arm64. Fused multiply-add and the sine and cosine of another
# platform change the last digits, so the record is compared to 1e-9. That covers
# the small values too: kappa is a difference of terms of order one, and an error
# e in it is 2 e / |kappa| in kappa^2, 80 e for the smallest here (6e-4).
# Free against restricted, the property itself, is exact below.
BEFORE = [
    ((1.0, 0.3, 0.05, 500, 121, 7, 0.005), 338.60776867987727,
     [1.6458242585854184, 0.3199358798219918, 0.542264492595706]),
    ((2.0, 1.0, 0.0, 300, 121, 3, 0.02), 200.75263832361782,
     [0.3971272312685713, 0.49016129073647174, 1.123860371707144]),
    ((1.0, 0.0, 0.0, 100, 121, 1, 0.005), 71.34138040755359,
     [0.10102723904202636, 0.0006119798839386183, 0.2996365563165056]),
    ((0.5, 5.0, 2.0, 200, 41, 11, 0.01), 129.3361374456217,
     [0.450676009402002, 0.957774731464128, 0.5234923145747408]),
]


@pytest.mark.parametrize("args,total,first", BEFORE)
def test_s0_is_the_free_simulator_bit_for_bit(args, total, first):
    v = np.asarray(bff.simulate_time_averaged_kappa2(*args).values, float)
    np.testing.assert_allclose(v[:3], first, rtol=1e-9)
    assert v.sum() == pytest.approx(total, rel=1e-9)
    w, dd, da, n, bins, seed, step = args
    r = values(w, motion(dd, da), n=n, seed=seed, max_step=step, bins=bins)
    np.testing.assert_array_equal(r, v)


def test_windows_end_on_the_single_window_result():
    m = motion(0.7, 0.2, 0.5, 0.3)
    w = [0.01, 0.1, 0.5, 1.0, 2.0]
    x = np.asarray(bff.simulate_kappa2_windows(w, m, 300, 4, 0.01), float).reshape(300, len(w))
    np.testing.assert_array_equal(x[:, -1], values(2.0, m, n=300, seed=4, max_step=0.01))
    assert np.all(x >= 0) and np.all(x <= 4)


@pytest.mark.parametrize("s", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("td", [1e-4, 5.0])
def test_the_equilibrium_order_parameter_is_s(s, td):
    """td = 1e-4: the start (exact rejection sampler); td = 20: the walk's own equilibrium,
    at the coarse step the training uses (Metropolis keeps it exact at any step)."""
    m = motion(td, 0.0, s, 1.0, axes=(0.0, 0.0, 0.0))
    v = values(1.0, m, n=40000 if td < 1 else 12000, seed=3, max_step=0.02)
    s_est = (0.75 * v.mean() - 1.0) / 2.0
    se = 0.75 * v.std() / np.sqrt(v.size) / 2.0
    assert abs(s_est - s) < 3 * se + 1e-12, (s_est, se)


def test_the_potential_strength_gives_s():
    c = np.linspace(0, 1, 400001)
    p2 = 1.5 * c * c - 0.5
    for s in (0.05, 0.3, 0.6, 0.9, 0.99):
        k = bff.wobbling_potential_strength(s)
        w = np.exp(k * (p2 - 1))
        assert np.trapezoid(p2 * w, c) / np.trapezoid(w, c) == pytest.approx(s, abs=1e-7)
    assert bff.wobbling_potential_strength(0.0) == 0.0
    with pytest.raises(ValueError):
        bff.wobbling_potential_strength(1.0)


def test_s1_is_frozen_at_the_axes():
    geo = (0.4, 1.3, 2.1)
    m = motion(3.0, 5.0, 1.0, 1.0, axes=geo)
    w = [1e-3, 0.1, 1.0, 10.0]
    x = np.asarray(bff.simulate_kappa2_windows(w, m, 50, 2, 0.02), float)
    np.testing.assert_allclose(x, m.get_kappa2_axes(), rtol=1e-12)
    td, ta, ph = geo
    k = np.sin(td) * np.sin(ta) * np.cos(ph) - 2 * np.cos(td) * np.cos(ta)
    assert m.get_kappa2_axes() == pytest.approx(k * k)
    assert m.get_mean_kappa2() == pytest.approx(k * k)


@pytest.mark.parametrize("s_d,s_a", [(0.4, 0.7), (0.8, 0.0), (0.6, 0.6)])
def test_the_mean_is_the_closed_form_for_every_window(s_d, s_a):
    m = motion(1.0, 0.5, s_d, s_a, axes=(0.7, 1.9, 2.3))
    w = [0.01, 0.3, 8.0]
    n = 6000
    x = np.asarray(bff.simulate_kappa2_windows(w, m, n, 5, 0.02), float).reshape(n, len(w))
    for j in range(len(w)):
        se = x[:, j].std() / np.sqrt(n)
        assert x[:, j].mean() == pytest.approx(m.get_mean_kappa2(), abs=3 * se), (w[j], se)
    # the long window has narrowed to a spread well below the static one
    assert x[:, -1].std() < 0.3 * x[:, 0].std()


def test_the_closed_form_mean_by_monte_carlo_over_cones():
    """eq. 7 against a direct average over equilibrium dipoles (no dynamics)."""
    m = motion(0.0, 0.0, 0.45, 0.75, axes=(1.1, 0.5, 2.7))
    v = values(1.0, motion(1e-6, 1e-6, 0.45, 0.75, axes=(1.1, 0.5, 2.7)), n=100000, seed=8, max_step=0.02)
    assert v.mean() == pytest.approx(m.get_mean_kappa2(), abs=3 * v.std() / np.sqrt(v.size))


def test_random_axes_keep_the_isotropic_static_limit_and_the_mean():
    v = values(1.0, motion(1e-5, 1e-5, 0.7, 0.5), n=100000, seed=9, bins=41)
    assert v.mean() == pytest.approx(2 / 3, abs=3 * v.std() / np.sqrt(v.size))
    fine = np.linspace(0, 4, 40001)
    mid = 0.5 * (fine[1:] + fine[:-1])
    dens = np.asarray(bff.isotropic_kappa2_density(mid.tolist()), float) * np.diff(fine)
    edges = np.linspace(0, 4, 41)
    exact = np.histogram(mid, bins=edges, weights=dens)[0]
    p = np.histogram(v, bins=edges)[0]
    assert 0.5 * np.abs(p / p.sum() - exact / exact.sum()).sum() < 0.015


def test_the_step_is_converged():
    """The training's bound (D(1+k) dt <= 0.02) against a four times finer step, at T D = 1."""
    m = motion(1.0, 0.3, 0.8, 0.5)
    a = np.histogram(values(1.0, m, n=40000, seed=2, max_step=0.02), bins=40, range=(0, 4))[0]
    b = np.histogram(values(1.0, m, n=40000, seed=3, max_step=0.005), bins=40, range=(0, 4))[0]
    assert 0.5 * np.abs(a / a.sum() - b / b.sum()).sum() < 0.02


def test_refuses_nonsense():
    with pytest.raises(ValueError):
        values(1.0, motion(1.0, 1.0, -0.1, 0.0), n=10)
    with pytest.raises(ValueError):
        values(1.0, motion(1.0, 1.0, 0.0, 1.2), n=10)
    with pytest.raises(ValueError):
        bff.simulate_kappa2_windows([1.0, 0.5], motion(1.0, 1.0), 10, 0, 0.01)
