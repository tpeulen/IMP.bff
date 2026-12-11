"""A dye's local motion (PRD-161 step 3): phi_w(S, D), its inverse, and the anisotropy
routes 2 (residual + steady-state anisotropy) and 3 (fitted r(t), global part removed).

* phi_w(0, D) = 1/(6D).
* The exact local anisotropy (Galerkin on the Smoluchowski operator) is what the walk of
  the kappa^2 simulator does: C2(t) and phi_w against simulate_wobbling_correlation.
* Route 2 round trip: simulate r(t), integrate r_ss with a single-exponential donor,
  recover phi_w within 2 %.
* Route 3: a synthetic r(t) (paper eq. 6) with noise, fitted with two exponentials, gives S
  and phi_w back within the declared bounds.
"""
import numpy as np
import pytest

import IMP.bff as bff


def test_free_rotation_is_one_over_6d():
    for d in (0.01, 0.3, 7.0):
        assert bff.wobbling_correlation_time(0.0, d) == pytest.approx(1 / (6 * d), rel=1e-12)
    # the Galerkin path at S -> 0 is continuous with it (no special case there)
    assert bff.wobbling_correlation_time(1e-6, 0.5) == pytest.approx(1 / 3.0, rel=1e-3)


def test_phi_w_falls_with_s_and_inverts():
    s = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    phi = [bff.wobbling_correlation_time(x, 1.0) for x in s]
    assert all(a > b for a, b in zip(phi, phi[1:]))
    for x, p in zip(s, phi):
        assert bff.wobbling_diffusion_coefficient(p * 2.5, x) == pytest.approx(0.4, rel=1e-12)
    # strong restriction: the harmonic limit, relaxation rate 3 k D for the m = 1 modes
    k = bff.wobbling_potential_strength(0.99)
    assert phi[-1] == pytest.approx(1 / (3 * k), rel=0.1)


def test_local_anisotropy_limits():
    t = np.array([0.0, 1e3])
    for x in (0.0, 0.5, 0.9):
        c = np.asarray(bff.wobbling_local_anisotropy(t.tolist(), x, 1.0))
        assert c[0] == pytest.approx(1.0, abs=1e-9)
        assert c[1] == pytest.approx(x * x, abs=1e-9)


@pytest.mark.parametrize("s", [0.0, 0.5, 0.8])
def test_the_walk_has_the_exact_correlation(s):
    d = 1.0
    lags = np.linspace(0, 6 * bff.wobbling_correlation_time(s, d), 61)
    n = 40000
    sim = np.asarray(bff.simulate_wobbling_correlation(lags.tolist(), d, s, n, 3, 0.005))
    exact = np.asarray(bff.wobbling_local_anisotropy(lags.tolist(), s, d))
    # SD of P2(cos) is at most ~0.45: 3 SE ~ 0.007 at n = 40000
    assert np.abs(sim - exact).max() < 0.008
    # integral correlation time, the tail beyond 6 phi_w from the exact form
    tail = lags[-1]
    far = np.linspace(tail, tail + 40 * bff.wobbling_correlation_time(s, d), 4001)
    extra = np.trapezoid(np.asarray(bff.wobbling_local_anisotropy(far.tolist(), s, d)) - s * s, far)
    phi_sim = (np.trapezoid(sim - s * s, lags) + extra) / (1 - s * s)
    assert phi_sim == pytest.approx(bff.wobbling_correlation_time(s, d), rel=0.03)


@pytest.mark.parametrize("s,phi_w,tau,rho_g", [(0.5, 1.0, 4.0, 10.0), (0.3, 0.5, 4.0, 0.0),
                                               (0.7, 2.0, 3.0, 20.0)])
def test_route2_perrin_round_trip(s, phi_w, tau, rho_g):
    """r(t) simulated (the walk) to 8 phi_w, the plateau S^2 beyond; r_ss with the donor
    exp(-t/tau); the helper recovers phi_w within 2 %."""
    r0 = 0.38
    d = bff.wobbling_diffusion_coefficient(phi_w, s)
    lags = np.linspace(0, 8 * phi_w, 161)
    c2 = np.asarray(bff.simulate_wobbling_correlation(lags.tolist(), d, s, 40000, 7, 0.005))
    t = np.concatenate([lags, np.linspace(lags[-1], 40 * tau, 4000)[1:]])
    c2 = np.concatenate([c2, np.full(t.size - lags.size, s * s)])
    glob = np.exp(-t / rho_g) if rho_g > 0 else 1.0
    r = r0 * c2 * glob
    r_ss = np.trapezoid(r * np.exp(-t / tau), t) / tau
    e = bff.wobbling_from_steady_state_anisotropy(r0 * s * s, r_ss, tau, r0, rho_g)
    assert e.s == pytest.approx(s, rel=1e-12)
    assert e.phi_w == pytest.approx(phi_w, rel=0.02), (e.phi_w, e.phi_w_perrin)
    assert e.d == pytest.approx(d, rel=0.03)
    # eq. 8's single exponential is close for this model: report, bound loosely
    assert e.phi_w_perrin == pytest.approx(phi_w, rel=0.10), e.phi_w_perrin


def test_route2_is_exact_on_the_exact_model_and_refuses_impossible_values():
    s, d, tau, rho_g, r0 = 0.6, 0.4, 4.0, 15.0, 0.38
    t = np.linspace(0, 400, 400001)
    r = r0 * np.asarray(bff.wobbling_local_anisotropy(t.tolist(), s, d)) * np.exp(-t / rho_g)
    r_ss = np.trapezoid(r * np.exp(-t / tau), t) / tau
    e = bff.wobbling_from_steady_state_anisotropy(r0 * s * s, r_ss, tau, r0, rho_g)
    assert e.d == pytest.approx(d, rel=1e-5)
    with pytest.raises(ValueError):
        bff.wobbling_from_steady_state_anisotropy(0.1, 0.39, 4.0, 0.38, 0.0)


def test_route3_exact_components():
    s, phi_w, rho_g, r0 = 0.55, 0.8, 12.0, 0.38
    phi_eff = 1 / (1 / phi_w + 1 / rho_g)
    e = bff.wobbling_from_anisotropy_decay([r0 * (1 - s * s), r0 * s * s], [phi_eff, rho_g], 0.0)
    assert (e.s, e.phi_w, e.rho_g) == pytest.approx((s, phi_w, rho_g), rel=1e-12)
    assert e.d == pytest.approx(bff.wobbling_diffusion_coefficient(phi_w, s), rel=1e-12)
    with pytest.raises(ValueError):
        bff.wobbling_from_anisotropy_decay([0.3], [1.0], 0.0)


@pytest.mark.parametrize("s,phi_w,rho_g", [(0.4, 0.5, 8.0), (0.7, 1.5, 20.0)])
def test_route3_recovers_s_and_phi_w_from_a_noisy_fit(s, phi_w, rho_g):
    """Declared bounds: |S - S_true| < 0.03 and phi_w within 10 % for r(t) on 0-25 ns with
    Gaussian noise of SD 0.004 (a good TCSPC anisotropy at ~1e6 counts)."""
    curve_fit = pytest.importorskip("scipy.optimize").curve_fit
    r0 = 0.38
    t = np.linspace(0.05, 25, 500)
    r = r0 * ((1 - s * s) * np.exp(-t / phi_w) + s * s) * np.exp(-t / rho_g)
    rng = np.random.default_rng(4)
    y = r + rng.normal(0, 0.004, t.size)
    model = lambda t, b1, p1, b2, p2: b1 * np.exp(-t / p1) + b2 * np.exp(-t / p2)
    p, _ = curve_fit(model, t, y, p0=(0.2, 1.0, 0.1, 10.0), bounds=(0, np.inf))
    e = bff.wobbling_from_anisotropy_decay([p[0], p[2]], [p[1], p[3]], r0)
    assert abs(e.s - s) < 0.03, e.s
    assert e.phi_w == pytest.approx(phi_w, rel=0.10), e.phi_w
    assert e.rho_g == pytest.approx(rho_g, rel=0.15)


def test_model_anisotropy_is_eq6_with_the_exact_phi_w():
    """r(t) = r0 [(1 - S^2) exp(-t/phi_w) + S^2] exp(-t/rho_g): free rotation is exp(-6 D t);
    its local integral time equals that of the exact multi-exponential local decay."""
    t = np.linspace(0, 30, 3001)
    r = np.asarray(bff.wobbling_anisotropy(t.tolist(), 0.0, 0.2, 0.38, 0.0))
    np.testing.assert_allclose(r, 0.38 * np.exp(-1.2 * t), rtol=1e-12)
    s, d, rho_g = 0.6, 0.5, 12.0
    r = np.asarray(bff.wobbling_anisotropy(t.tolist(), s, d, 0.38, rho_g))
    phi = bff.wobbling_correlation_time(s, d)
    np.testing.assert_allclose(r, 0.38 * ((1 - s * s) * np.exp(-t / phi) + s * s) * np.exp(-t / rho_g), rtol=1e-12)
    exact = np.asarray(bff.wobbling_local_anisotropy(t.tolist(), s, d))
    model = r / (0.38 * np.exp(-t / rho_g))
    assert np.trapezoid(model - s * s, t) == pytest.approx(np.trapezoid(exact - s * s, t), rel=1e-3)
    # the shape difference the single exponential makes (reported): max |delta r/r0|
    print(f"\nmax |r_eq6 - r_exact| / r0 at S = {s}: {np.abs(model - exact).max():.4f}")
