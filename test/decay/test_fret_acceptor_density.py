"""A donor quenched by acceptors at a density, in 1, 2 or 3 dimensions.

The laws differ in one exponent (d/6) and a half-gamma prefactor, which are
easy to transcribe wrongly without any smoke test noticing, so both are pinned
separately, and the efficiency against its series and Foerster's closed form.

The model is tested against what a detector counts: the law convolved with the
response histogram and integrated over every channel. The slope of the quenching
factor is infinite at t = 0, so the values at the channel edges are not enough.
"""

import json
import math

import numpy as np
import pytest

import IMP.bff as bff

@pytest.mark.parametrize("dimension, volume", [(3, 4 / 3 * math.pi * 50.0 ** 3), (2, math.pi * 50.0 ** 2), (1, 100.0)])
def test_the_characteristic_density_is_one_acceptor_per_forster_volume(dimension, volume):
    assert bff.acceptor_characteristic_density(50.0, dimension) == pytest.approx(1.0 / volume, rel=1e-14)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_reduced_density_is_a_half_gamma(dimension):
    assert bff.acceptor_reduced_density(1.7, dimension) == pytest.approx(
        0.5 * math.gamma(1 - dimension / 6) * 1.7, rel=1e-14)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_stretch_exponent_is_d_over_six(dimension):
    t = np.array([0.5, 2.0, 8.0])
    factor = np.asarray(bff.acceptor_quenching_factor(t, 4.0, 1.0, dimension))
    eta = bff.acceptor_reduced_density(1.0, dimension)
    np.testing.assert_allclose(-np.log(factor) / (2 * eta), (t / 4.0) ** (dimension / 6), rtol=1e-13)


def _donor_yield(s, p):
    """int_0^inf exp(-t - s t^p) dt = sum_k (-s)^k Gamma(1 + k p) / k!, for p < 1."""
    return math.fsum((-1.0) ** k * math.exp(k * math.log(s) + math.lgamma(1 + k * p) - math.lgamma(k + 1))
                     for k in range(120))


@pytest.mark.parametrize("c_over_c0", [0.1, 1.0, 2.5])
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_efficiency_is_the_integral_of_the_decay(dimension, c_over_c0):
    s = math.gamma(1 - dimension / 6) * c_over_c0
    efficiency = bff.acceptor_transfer_efficiency(c_over_c0, dimension)
    assert efficiency == pytest.approx(1.0 - _donor_yield(s, dimension / 6), abs=1e-9)
    if dimension == 3:   # Foerster 1949
        gamma = 0.5 * s
        assert efficiency == pytest.approx(
            math.sqrt(math.pi) * gamma * math.exp(gamma ** 2) * math.erfc(gamma), abs=1e-9)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_a_longer_lived_donor_meets_a_larger_density(dimension):
    spectrum = [0.3, 1.2, 0.7, 4.1]
    prefactor = math.gamma(1 - dimension / 6) * 0.8
    with_acceptors = sum(a * tau * _donor_yield(prefactor * (tau / 2.5) ** (dimension / 6), dimension / 6)
                         for a, tau in ((0.3, 1.2), (0.7, 4.1)))
    expected = 1.0 - with_acceptors / (0.3 * 1.2 + 0.7 * 4.1)
    assert bff.acceptor_density_efficiency(spectrum, 2.5, 0.8, dimension) == pytest.approx(expected, abs=1e-9)
    assert bff.acceptor_density_efficiency(spectrum, 2.5, 0.0, dimension) == pytest.approx(0.0, abs=1e-15)


def test_folding_adds_the_preceding_pulses_quenched_at_their_own_times():
    spectrum = [1.0, 3.0]
    single = np.asarray(bff.acceptor_density_decay(spectrum, 64, 0.1, 4.0, 0.8, 2))
    folded = np.asarray(bff.acceptor_density_decay(spectrum, 64, 0.1, 4.0, 0.8, 2, 10.0, 2))
    t = np.arange(64) * 0.1
    expected = sum(np.exp(-(t + k * 10.0) / 3.0) * np.asarray(
        bff.acceptor_quenching_factor(t + k * 10.0, 4.0, 0.8, 2)) for k in range(3))
    np.testing.assert_allclose(single, expected[:] - sum(np.exp(-(t + k * 10.0) / 3.0) * np.asarray(
        bff.acceptor_quenching_factor(t + k * 10.0, 4.0, 0.8, 2)) for k in (1, 2)), rtol=1e-13)
    np.testing.assert_allclose(folded, expected, rtol=1e-13)


def test_an_unsupported_dimension_is_refused():
    with pytest.raises(Exception):
        bff.acceptor_reduced_density(1.0, 4)


def _collected(spectrum, n, dt, tau0, c_over_c0, dimension, period, pulses=40):
    """The law integrated over a response channel and a detection channel, per lag.

    With G the second antiderivative of the law that is a second difference,
    (G(t + dt) - 2 G(t) + G(t - dt)) / dt. G is integrated in u = t^(1/6).
    """
    prefactor = math.gamma(1 - dimension / 6) * c_over_c0

    def law(t):
        return sum(a * np.exp(-t / tau) for a, tau in zip(spectrum[::2], spectrum[1::2])) * np.exp(
            -prefactor * (t / tau0) ** (dimension / 6))

    u = np.linspace(0.0, ((n + 1) * dt) ** (1 / 6), 400001)
    t, h = u ** 6, u[1]

    def antiderivative(y):
        y = y * 6 * u ** 5
        return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]))]) * h

    second = antiderivative(antiderivative(law(t)))
    at = np.interp((np.arange(n + 1) * dt) ** (1 / 6), u, second)
    out = np.empty(n)
    out[0] = at[1] / dt
    out[1:] = (at[2:] - 2 * at[1:-1] + at[:-2]) / dt
    if period:
        node, weight = np.polynomial.legendre.leggauss(6)
        for shift in np.arange(1, pulses + 1) * period:    # smooth there: quadrature, one side at a time
            for x, w in zip(0.5 * (1 + node), 0.5 * weight):
                for side in (-1, 1):
                    out += w * (1 - x) * dt * law(np.arange(n) * dt + shift + side * x * dt)
    return out


@pytest.mark.parametrize("period", [0.0, 12.5])
@pytest.mark.parametrize("dt", [0.004, 0.016, 0.05])
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_a_channel_collects_the_integral_of_the_law(dimension, dt, period):
    n, spectrum = 250, [0.4, 1.5, 0.6, 4.0]
    pulses = round(period / dt)

    def channels(c_over_c0):
        got = np.asarray(bff.acceptor_density_channels(spectrum, n, dt, 4.0, c_over_c0, dimension, period, 12))
        assert got.size == n + pulses
        return got[:n]

    # The donor alone has a closed form; what the acceptors take is integrated.
    donor = np.zeros(n)
    for a, tau in ((0.4, 1.5), (0.6, 4.0)):
        v = dt / tau
        donor[0] += a * (v + np.expm1(-v)) / v ** 2
        donor[1:] += a * (np.expm1(-v) / v) ** 2 * np.exp(-np.arange(n - 1) * v)
        if period:
            donor += a * (2 * np.sinh(v / 2) / v) ** 2 * np.exp(-(np.arange(n) * dt + period) / tau) / -np.expm1(-period / tau)
    np.testing.assert_allclose(channels(0.0), dt * donor, rtol=1e-12)
    taken = _collected(spectrum, n, dt, 4.0, 0.0, dimension, period) - _collected(
        spectrum, n, dt, 4.0, 1.0, dimension, period)
    np.testing.assert_allclose(channels(0.0) - channels(1.0), taken, rtol=3e-5)
    # the values at the channel edges are far from that where the law is steep
    edges = dt * np.asarray(bff.acceptor_density_decay(spectrum, n, dt, 4.0, 1.0, dimension, period, 12))
    assert np.abs(dt * donor - edges - taken)[:2].max() > 0.02 * taken[1]


N, DT, PERIOD = 781, 0.016, 12.5


def _dataset(values, x=None):
    dataset = bff.FitDataset()
    dataset.set_values_array(np.ascontiguousarray(values))
    if x is not None:
        dataset.set_coordinate_array(0, "x", np.ascontiguousarray(x))
        dataset.set_noise_family(bff.FIT_NOISE_FAMILY_STORED)
        dataset.set_stored_variance_array(np.ascontiguousarray(np.maximum(values, 1.0)))
    return dataset


def _response(n=N, dt=DT):
    return 1e4 * np.exp(-0.5 * ((np.arange(n) * dt - 1.5) / 0.08) ** 2)


def _spec(family, y, dt=DT, period=PERIOD, **scalars):
    spec = bff.ModelSearchSpec.from_name(family)
    spec.set_dataset("decay", _dataset(y, np.arange(y.size) * dt))
    spec.set_dataset("response", _dataset(_response(y.size, dt)))
    for key, value in {"dt": dt, "period": period, **scalars}.items():
        spec.set_scalar(key, float(value))
    return spec


def _curve(family, structure, values, **settings):
    model = _spec(family, np.full(settings.pop("n", N), 50.0), **settings).get_model()
    model.select_structure(structure)
    for key, value in values.items():
        parameter = model.get_parameter(key)
        parameter.fixed = False
        parameter.value = value
    return np.array(model.get_structure_output(structure, structure + ".decay"))


@pytest.mark.parametrize("periodic", [0, 1])
@pytest.mark.parametrize("dt, period, n", [(0.016, 12.5, 781), (0.05, 12.5, 200), (0.0141, 13.6, 900)])
def test_without_acceptors_it_is_the_lifetime_model(dt, period, n, periodic):
    """Curve, n0, scatter and the tail before the pulse, for a window as long as the period or shorter."""
    settings = {"dt": dt, "period": period, "n": n, "periodic_excitation": periodic}
    instrument = {"instrument.n0": 1000.0, "instrument.scatter": 0.05, "instrument.background": 0.3,
                  "instrument.timeshift": 0.37}
    lifetime = _curve("tcspc_lifetime", "lifetime.components.1",
                      {"lifetime.tau.0": 4.0, "lifetime.amplitude.0": 1.0, **instrument}, **settings)
    for dimension in (1, 2, 3):
        density = _curve("tcspc_fret_acceptor_density", "tcspc_fret_acceptor_density.dimensions.%d" % dimension,
                         {"donor.tau.0": 4.0, "donor.amplitude.0": 1.0, "acceptor.c_over_c0": 0.0, **instrument},
                         **settings)
        np.testing.assert_allclose(density, lifetime, rtol=0, atol=1e-11 * lifetime.max())
    before = lifetime[: int(1.0 / dt)].mean() - 0.3
    assert before > 0.5 if periodic else before < 0.05    # the earlier pulses are there


@pytest.mark.parametrize("c_over_c0", [0.0, 1.0])
def test_a_window_longer_than_the_period_repeats(c_over_c0):
    curve = _curve("tcspc_fret_acceptor_density", "tcspc_fret_acceptor_density.dimensions.2",
                   {"donor.tau.0": 4.0, "donor.amplitude.0": 1.0, "acceptor.c_over_c0": c_over_c0,
                    "instrument.n0": 1000.0, "instrument.background": 0.0},
                   dt=0.05, period=5.0, n=256, periodic_excitation=1)
    before, after = curve[:20], curve[100:120]    # the response is negligible in these channels
    np.testing.assert_allclose(before, after, rtol=1e-3)


def _counts(dimension, c_over_c0, periodic=True):
    """What a detector counts, of one photon: response histogram and law, integrated per channel."""
    law = _collected([1.0, 4.0], N, DT, 4.0, c_over_c0, dimension, N * DT if periodic else 0.0)
    both = np.convolve(_response() / _response().sum(), law)
    counts = both[:N]
    if periodic:    # the photons of the previous pulse, excited later in the period
        counts = counts + np.append(both[N:], 0.0)
    return counts / counts.sum()


def _fit(y, dimension, periodic=True):
    """One geometry fitted from a start away from the truth: chi2r, C/C0, tau, E."""
    model = _spec("tcspc_fret_acceptor_density", y, period=N * DT, periodic_excitation=periodic).get_model()
    structure = "tcspc_fret_acceptor_density.dimensions.%d" % dimension
    model.select_structure(structure)
    for key, value in {"donor.amplitude.0": 1.0, "donor.tau.0": 3.6, "acceptor.c_over_c0": 0.6,
                       "instrument.n0": y.sum() / 2.0, "instrument.background": 0.0}.items():
        model.get_parameter(key).value = value
    model.get_parameter("donor.amplitude.0").fixed = True
    model.get_parameter("instrument.background").fixed = True
    model.fit_active_structure()
    curve = np.array(model.get_structure_output(structure, structure + ".decay"))
    return (float(np.sum((y - curve) ** 2 / np.maximum(y, 1.0)) / N),
            model.get_parameter("acceptor.c_over_c0").value, model.get_parameter("donor.tau.0").value,
            model.get_structure_port(structure, structure + ".quenched", "transfer_efficiency")[0])


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_density_comes_back(dimension, periodic):
    chi2r, c_over_c0, tau, efficiency = _fit(1e6 * _counts(dimension, 1.0, periodic), dimension, periodic)
    assert c_over_c0 == pytest.approx(1.0, rel=5e-3)
    assert tau == pytest.approx(4.0, rel=5e-3)
    assert chi2r < 1e-2
    assert efficiency == pytest.approx(bff.acceptor_transfer_efficiency(1.0, dimension), abs=2e-3)


@pytest.mark.parametrize("dimension, c_over_c0", [(1, 1.7), (2, 1.3), (3, 0.9)])
def test_the_right_dimension_fits_best(dimension, c_over_c0):
    y = np.random.default_rng(4).poisson(1e6 * _counts(dimension, c_over_c0)).astype(float)
    chi2r = {d: _fit(y, d)[0] for d in (1, 2, 3)}
    assert min(chi2r, key=chi2r.get) == dimension, chi2r
    assert 0.85 < chi2r[dimension] < 1.15, chi2r
