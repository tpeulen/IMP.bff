"""The donor decay with p(kbar2(t)) at every time since excitation (PRD-161 step 4).

* t -> 0: the slope of the transfer survival is the static average sum_R p_R k_R <kappa^2>.
* T D >> 1: the dynamic single exponential with <kappa^2>(S) (eq. 7).
* S = 1: the static decay at kappa^2 of the axes.
* Against a direct Monte Carlo of the excited-state survival -- kappa^2 integrated along each
  trajectory, exp(-k_R t kbar2(t)) averaged -- for three (rho/tau0, S) cases.
* The one-window (T = tau0) and static approximations as options, checked by hand.
* The time grid is converged; ms per 4096-channel decay measured.
"""
import time

import numpy as np
import pytest

import IMP.bff as bff

TAU0, R0 = 4.0, 52.0
R = np.array([44.0, 48.0, 52.0, 56.0, 60.0])
PR = np.exp(-0.5 * ((R - 52.0) / 5.0) ** 2)
PR /= PR.sum()
DIST = np.column_stack([PR, R]).ravel().tolist()
K = 1.5 / TAU0 * (R0 / R) ** 6


def settings(approximation="time_resolved", source="network", **kw):
    s = bff.Kappa2DecaySettings()
    s.approximation, s.source = approximation, source
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def survival(t, m, s):
    return np.asarray(bff.time_resolved_transfer_survival(list(map(float, t)), DIST, R0, TAU0, m, s))


def free(rho):
    d = 1 / (6 * rho)
    return bff.Kappa2Motion(d, d, 0.0, 0.0)


def fixed(rho, s_order, geo=(0.6, 1.2, 2.0)):
    d = 1 / (6 * rho)
    m = bff.Kappa2Motion(d, d, s_order, s_order)
    m.set_axes(*geo)
    return m


@pytest.mark.parametrize("m,src,rel", [(free(1.0), "network", 0.01),
                                       # simulated: the sample mean of 40000 kappa^2 of
                                       # SD ~0.35 is within 0.5 % (3 SE) of eq. 7
                                       (fixed(1.0, 0.5), "simulation", 0.015)])
def test_the_initial_slope_is_the_static_average(m, src, rel):
    t = np.array([0.0, 1e-5, 2e-5, 4.0])
    e = survival(t, m, settings(source=src, n_trajectories=40000))
    slope = (1 - e[1]) / t[1]
    assert e[0] == 1.0
    assert slope == pytest.approx(np.sum(PR * K) * m.get_mean_kappa2(), rel=rel)


def test_fast_rotation_is_the_dynamic_single_exponential():
    t = np.linspace(0.05, 20, 200)
    e = survival(t, free(1e-4), settings())
    exact = (PR[:, None] * np.exp(-np.outer(K, t) * 2 / 3)).sum(0)
    np.testing.assert_allclose(e, exact, rtol=2e-3)


def test_fast_restricted_rotation_is_single_exponential_at_eq7():
    m = fixed(1 / 120, 0.5)  # D = 20 / ns
    t = np.array([1.0, 3.0, 6.0])
    e = survival(t, m, settings(source="simulation", n_trajectories=1000, max_step=0.02))
    exact = (PR[:, None] * np.exp(-np.outer(K, t) * m.get_mean_kappa2())).sum(0)
    np.testing.assert_allclose(e, exact, rtol=0.02)
    d = survival(t, m, settings("dynamic", source="simulation"))
    np.testing.assert_allclose(d, exact, rtol=1e-12)


def test_frozen_dyes_are_the_static_decay_at_the_axes():
    m = fixed(1.0, 1.0)
    t = np.linspace(0, 15, 61)
    e = survival(t, m, settings(source="simulation", n_trajectories=200))
    exact = (PR[:, None] * np.exp(-np.outer(K, t) * m.get_kappa2_axes())).sum(0)
    np.testing.assert_allclose(e, exact, rtol=1e-9)


def direct_mc(t, m, n=20000, seed=99):
    """The excited-state survival along each simulated trajectory, at every channel."""
    x = np.asarray(bff.simulate_kappa2_windows(list(map(float, t)), m, n, seed, 0.02), float).reshape(n, t.size)
    s = np.einsum("r,nrt->nt", PR, np.exp(-K[None, :, None] * t[None, None, :] * x[:, None, :]))
    return s.mean(0), s.std(0) / np.sqrt(n)


@pytest.mark.parametrize("m,src,floor", [
    (free(0.25 * TAU0), "network", 0.004),   # rho/tau0 = 0.25, S = 0
    (free(1.0 * TAU0), "network", 0.004),    # rho/tau0 = 1, S = 0
    (fixed(1.0 * TAU0, 0.5), "simulation", 0.0),  # rho/tau0 = 1, S = 0.5, a site's axes
])
def test_agrees_with_a_direct_monte_carlo(m, src, floor):
    """Declared: |eps - eps_MC| < 4 SE_MC + floor; floor = the network's own error (its
    held-out TV is ~0.015, which moves eps by a few 1e-3), 0 for the simulated source."""
    t = np.linspace(0.1, 16, 40)
    mc, se = direct_mc(t, m)
    e = survival(t, m, settings(source=src, n_trajectories=20000, seed=5))
    dev = np.abs(e - mc)
    assert np.all(dev < 4 * se + floor), (dev.max(), se.max())


def test_one_window_and_static_are_their_own_options():
    m = free(1.0)
    t = np.linspace(0.0, 12, 49)
    d = bff.time_averaged_kappa2_distribution(TAU0, m.d_donor, m.d_acceptor)
    p = np.asarray(d.hist, float)
    p /= p.sum()
    edges = np.asarray(d.scale, float)
    lo, w = edges[:-1], edges[1] - edges[0]

    def by_hand(p):
        a = np.outer(K, t)[:, :, None]
        # uniform density across each bin
        x = a * w
        f = np.where(x > 1e-12, -np.expm1(-x) / np.where(x > 1e-12, x, 1), 1.0)
        return (PR[:, None] * (p[None, None, :] * np.exp(-a * lo[None, None, :]) * f).sum(-1)).sum(0)

    # the grid's interpolation budget: max |error| 9e-5 at 8 points per decade (2e-5 at 16,
    # 6e-6 at 32) for a fixed distribution, whose h_R(t) bends most
    e = survival(t, m, settings("window", window=TAU0))
    np.testing.assert_allclose(e, by_hand(p), rtol=0, atol=1.5e-4)
    e = survival(t, m, settings("window", window=TAU0, points_per_decade=32))
    np.testing.assert_allclose(e, by_hand(p), rtol=0, atol=1e-5)
    fine = np.linspace(0, 4, 120 * 400 + 1)
    mid = 0.5 * (fine[1:] + fine[:-1])
    dens = np.asarray(bff.isotropic_kappa2_density(mid.tolist()), float)
    ps = dens.reshape(120, 400).sum(1)
    e = survival(t, m, settings("static"))
    np.testing.assert_allclose(e, by_hand(ps / ps.sum()), rtol=0, atol=1.5e-4)


def test_time_resolved_lies_between_static_and_dynamic_in_e():
    donor = [1.0, TAU0]
    es = {a: bff.time_resolved_fret_efficiency(donor, DIST, R0, TAU0, free(1.0), settings(a))
          for a in ("static", "window", "time_resolved", "dynamic")}
    assert es["static"] < es["time_resolved"] < es["dynamic"]
    # E from the decay integrated on a fine grid
    t = np.linspace(0, 160, 160001)
    f = np.asarray(bff.time_resolved_fret_decay(t.tolist(), donor, DIST, R0, TAU0, free(1.0), settings()))
    assert es["time_resolved"] == pytest.approx(1 - np.trapezoid(f, t) / TAU0, abs=2e-5)


def test_the_grid_is_converged_and_cheap():
    t = (np.arange(4096) + 0.5) * (50.0 / 4096)
    m = free(1.0)
    ref = survival(t, m, settings(points_per_decade=64))
    e = survival(t, m, settings())
    assert np.abs(e - ref).max() < 2e-4
    dist = np.column_stack([np.full(64, 1 / 64), np.linspace(35, 70, 64)]).ravel().tolist()
    donor = [0.7, 4.0, 0.3, 1.5]
    tl = t.tolist()
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        bff.time_resolved_fret_decay(tl, donor, dist, R0, TAU0, m, settings())
    ms = (time.perf_counter() - t0) / reps * 1e3
    print(f"\n4096-channel decay, 64 distances: {ms:.2f} ms")
    assert ms < 20


def test_refusals():
    with pytest.raises(ValueError):
        survival([1.0], fixed(1.0, 0.5), settings())          # network: random axes only
    with pytest.raises(ValueError):
        survival([1.0], free(1.0), settings("nonsense"))


def test_the_transfer_kernel_per_distance():
    """K(t; R) for a vector of R: sum_R p_R K(t; R) is the survival; one R alone is a
    one-distance survival; 4096 t x 100 R timed."""
    m = free(1.0)
    t = np.linspace(0, 20, 801)
    K_ = np.asarray(bff.time_resolved_transfer_kernel(t.tolist(), R.tolist(), R0, TAU0, m, settings()))
    K_ = K_.reshape(t.size, R.size)
    np.testing.assert_allclose(K_ @ PR, survival(t, m, settings()), rtol=2e-4)
    one = np.asarray(bff.time_resolved_transfer_kernel(t.tolist(), [R[1]], R0, TAU0, m, settings()))
    np.testing.assert_allclose(one, K_[:, 1], rtol=1e-12)
    # simulated source, fixed axes, against the direct Monte Carlo per distance
    mf = fixed(TAU0, 0.5)
    tt = np.linspace(0.2, 12, 12)
    Kf = np.asarray(bff.time_resolved_transfer_kernel(tt.tolist(), R.tolist(), R0, TAU0, mf,
                                                      settings(source="simulation", n_trajectories=20000)))
    x = np.asarray(bff.simulate_kappa2_windows(tt.tolist(), mf, 20000, 41, 0.02)).reshape(20000, tt.size)
    mc = np.exp(-K[None, None, :] * tt[None, :, None] * x[:, :, None])
    se = mc.std(0) / np.sqrt(20000)
    assert np.all(np.abs(Kf.reshape(tt.size, R.size) - mc.mean(0)) < 4 * se + 1e-12)
    tl = ((np.arange(4096) + 0.5) * (50 / 4096)).tolist()
    rl = np.linspace(30, 80, 100).tolist()
    t0 = time.perf_counter()
    for _ in range(10):
        bff.time_resolved_transfer_kernel(tl, rl, R0, TAU0, m, settings())
    ms = (time.perf_counter() - t0) / 10 * 1e3
    print(f"\ntransfer kernel 4096 t x 100 R: {ms:.2f} ms")
    assert ms < 50
