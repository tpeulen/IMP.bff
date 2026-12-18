"""The shipped order-parameter kappa^2 network (PRD-161 step 5).

* Held out: at (S, phi_w, T) the network never saw, its total variation (TV) to a fresh
  simulation is below the sampling floor, the TV between two independent simulations of
  the same size.
* Its S = 0 slice is the shipped two-input network of PRD-157.
* It refuses what it was not trained on: fixed axes, S > S_max, x > x_max.
* With it, the time-resolved decay at S > 0 matches a direct Monte Carlo of the walk.
"""
import numpy as np
import pytest

import IMP.bff as bff

TAU0, R0 = 4.0, 52.0
R = np.array([44.0, 48.0, 52.0, 56.0, 60.0])
PR = np.exp(-0.5 * ((R - 52.0) / 5.0) ** 2)
PR /= PR.sum()
K = 1.5 / TAU0 * (R0 / R) ** 6
DIST = np.column_stack([PR, R]).ravel().tolist()


def motion(phi_d, phi_a, s_d, s_a):
    return bff.Kappa2Motion(bff.wobbling_diffusion_coefficient(phi_d, s_d),
                            bff.wobbling_diffusion_coefficient(phi_a, s_a), s_d, s_a)


def net(window, m):
    return np.asarray(bff.restricted_kappa2_distribution(window, m).hist, float)


def sim(windows, m, n, seed):
    x = np.asarray(bff.simulate_kappa2_windows(list(windows), m, n, seed, 0.02), float)
    x = x.reshape(n, len(windows))
    return [np.histogram(x[:, j], bins=120, range=(0.0, 4.0))[0] / n for j in range(len(windows))]


def tv(p, q):
    return 0.5 * np.abs(np.asarray(p) / np.sum(p) - np.asarray(q) / np.sum(q)).sum()


def test_the_declared_range():
    assert list(bff.restricted_kappa2_range()) == [-2.0, 3.0, 0.9]


def test_inputs_are_symmetric_and_clamped():
    m = motion(0.3, 2.0, 0.6, 0.2)
    swapped = motion(2.0, 0.3, 0.2, 0.6)
    x = np.asarray(bff.restricted_kappa2_inputs(1.0, m), float)
    np.testing.assert_array_equal(x, bff.restricted_kappa2_inputs(1.0, swapped))
    assert x[0] <= x[1]
    assert x[0] == pytest.approx(np.log10(1.0 / 2.0))
    assert x[2] == 0.2 and x[3] == 0.6
    np.testing.assert_allclose(net(1.0, m), net(1.0, swapped), rtol=0, atol=1e-15)
    # a frozen dye is the bottom of the range
    assert bff.restricted_kappa2_inputs(1.0, bff.Kappa2Motion(0.0, 1.0, 0.5, 0.5))[0] == -2.0


def test_refuses_what_it_was_not_trained_on():
    fixed = motion(1.0, 1.0, 0.5, 0.5)
    fixed.set_axes(0.3, 1.2, 0.4)
    with pytest.raises(ValueError):
        bff.restricted_kappa2_distribution(1.0, fixed)
    with pytest.raises(ValueError):
        bff.restricted_kappa2_distribution(1.0, motion(1.0, 1.0, 0.95, 0.5))
    with pytest.raises(ValueError):
        bff.restricted_kappa2_distribution(1001.0, motion(1.0, 1.0, 0.5, 0.5))
    # and the decay with the network source refuses S > S_max
    s = bff.Kappa2DecaySettings()
    with pytest.raises(ValueError):
        bff.time_resolved_transfer_survival([0.0, 1.0], DIST, R0, TAU0, motion(1.0, 1.0, 0.95, 0.0), s)


# held out: (phi_d, phi_a, s_d, s_a) and windows, none on the training grid
HELD_OUT = [
    ((0.37, 1.9, 0.43, 0.17), (0.05, 0.6, 4.0)),
    ((0.8, 0.8, 0.62, 0.81), (0.2, 1.3, 7.0)),
    ((2.6, 0.21, 0.08, 0.55), (0.1, 0.9, 5.0)),
]


@pytest.mark.parametrize("phis,windows", HELD_OUT)
def test_held_out_below_the_sampling_floor(phis, windows):
    m = motion(*phis)
    n = 20000
    a, b = sim(windows, m, n, 11), sim(windows, m, n, 12)
    for j, w in enumerate(windows):
        floor = tv(a[j], b[j])
        err = tv(net(w, m), 0.5 * (a[j] + b[j]))
        # against the mean of both runs (2n samples): a perfect network scores floor / sqrt(2)
        assert err < floor, (w, err, floor)


@pytest.mark.parametrize("x1,x2", [(-1.5, -1.5), (-1.0, 0.5), (0.0, 0.0), (0.5, 2.0), (1.5, 2.5),
                                   (2.0, 2.0)])
def test_the_s0_slice_is_the_two_input_network(x1, x2):
    """S = 0: phi_w = 1/(6D); the PRD-157 network takes log10(T D). Declared bound 0.03 (the
    two networks' held-out TVs to the simulation are ~0.015 each)."""
    window = 1.0
    d1, d2 = 10.0 ** x1 / (6.0 * window), 10.0 ** x2 / (6.0 * window)
    m = bff.Kappa2Motion(d1, d2, 0.0, 0.0)
    free = np.asarray(bff.time_averaged_kappa2_distribution(window, d1, d2).hist, float)
    assert tv(net(window, m), free) < 0.03


def test_the_decay_with_order_parameters_matches_a_direct_monte_carlo():
    """|eps - eps_MC| < 4 SE_MC + 0.004 (the network's own error), S = (0.5, 0.3), rho ~ tau0."""
    m = motion(TAU0, 0.5 * TAU0, 0.5, 0.3)
    t = np.linspace(0.1, 16, 40)
    n = 20000
    x = np.asarray(bff.simulate_kappa2_windows(t.tolist(), m, n, 99, 0.02), float).reshape(n, t.size)
    s = np.einsum("r,nrt->nt", PR, np.exp(-K[None, :, None] * t[None, None, :] * x[:, None, :]))
    mc, se = s.mean(0), s.std(0) / np.sqrt(n)
    e = np.asarray(bff.time_resolved_transfer_survival(t.tolist(), DIST, R0, TAU0, m,
                                                       bff.Kappa2DecaySettings()), float)
    dev = np.abs(e - mc)
    assert np.all(dev < 4 * se + 0.004), (dev.max(), se.max())
