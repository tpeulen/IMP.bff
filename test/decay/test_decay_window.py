"""The window of a decay: its first channel, and a window longer than the excitation period.

The convolution kernels are tttrlib's and assume a response that starts after
channel 0 and a window of one period at most. IMP.bff corrects both around them.
"""

import json

import numpy as np
import pytest

import IMP.bff as bff

DT, PERIOD, CHANNELS = 0.05, 12.5, 250


def _dataset(values, x=None):
    dataset = bff.FitDataset()
    dataset.set_values_array(np.ascontiguousarray(values))
    if x is not None:
        dataset.set_coordinate_array(0, "x", np.ascontiguousarray(x))
        dataset.set_noise_family(bff.FIT_NOISE_FAMILY_STORED)
        dataset.set_stored_variance_array(np.ascontiguousarray(np.maximum(values, 1.0)))
    return dataset


def _decay(response, lifetimes, mode="periodic", basis=False, dt=DT):
    node = bff.GraphNodeRegistry.create("TCSPCDecay", "decay")
    node.configure(json.dumps({"timing": [dt, PERIOD], "number_of_lifetimes": len(lifetimes),
                               "convolution_mode": mode, "emit_basis": basis}))
    node.bind_dataset("response", _dataset(np.asarray(response, dtype=float)))
    node.add_output_port("decay", bff.GraphPort([0.0], False, True))
    for i, tau in enumerate(lifetimes):
        node.get_input_port("a%d" % i).value = 1.0
        node.get_input_port("t%d" % i).value = tau
    node.get_input_port("n0").value = 1.0
    node.update()
    if basis:
        return np.asarray(node.get_output_port("basis").value).reshape(len(response), len(lifetimes))
    return np.asarray(node.get_output_port("decay").value)


def _impulse(n):
    return np.eye(n)[0]


@pytest.mark.parametrize("mode", ["periodic", "single"])
@pytest.mark.parametrize("tau", [0.3, 4.5])
def test_an_impulse_in_channel_0_gives_the_decay_itself(mode, tau):
    got = _decay(_impulse(200), [tau], mode)
    np.testing.assert_allclose(got[1:] / got[:-1], np.exp(-DT / tau), rtol=1e-10)
    tail = 1.0 / (1.0 - np.exp(-PERIOD / tau)) if mode == "periodic" else 1.0
    assert got[0] == pytest.approx(tau * -np.expm1(-DT / tau) * tail, rel=1e-12)
    if mode == "periodic":
        np.testing.assert_allclose(_decay(_impulse(200), [tau], basis=True)[:, 0], got, rtol=1e-12)


@pytest.mark.parametrize("mode", ["periodic", "single"])
def test_the_light_of_channel_0_counts_as_the_light_of_channel_1(mode):
    """The same response one channel later gives the same curve one channel later."""
    first, second = np.zeros(CHANNELS), np.zeros(CHANNELS)
    first[:4], second[1:5] = [0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1]
    a, b = _decay(first, [4.0], mode), _decay(second, [4.0], mode)
    np.testing.assert_allclose(a[5:-1], b[6:], rtol=3e-3)


def _data_without_response(n):
    t = np.arange(n) * DT
    law = sum(0.5 * np.exp(-t / tau) / (1.0 - np.exp(-PERIOD / tau)) for tau in (1.0, 4.5))
    return t, np.random.default_rng(1).poisson(1e6 * law / law.sum()).astype(float)


@pytest.mark.parametrize("n", [CHANNELS, 200])
def test_the_lifetime_model_without_a_response_returns_the_lifetimes(n):
    """0.92 and 4.31 ns came back for 1.0 and 4.5 ns: the first channel was twice too high."""
    t, y = _data_without_response(n)
    spec = bff.ModelSearchSpec.from_name("tcspc_lifetime")
    spec.set_dataset("decay", _dataset(y, t))
    spec.set_dataset("response", _dataset(_impulse(n)))
    spec.set_scalar("dt", DT)
    spec.set_scalar("period", PERIOD)
    model = spec.get_model()
    model.select_structure("lifetime.components.2")
    for key, value in {"lifetime.tau.0": 0.7, "lifetime.tau.1": 5.5, "lifetime.amplitude.0": 1.0,
                       "lifetime.amplitude.1": 1.0, "instrument.n0": y.sum() / 4.0,
                       "instrument.background": 0.0}.items():
        model.get_parameter(key).value = value
    for key in ("lifetime.amplitude.0", "instrument.background", "instrument.timeshift"):
        model.get_parameter(key).fixed = True
    model.fit_active_structure()
    curve = np.array(model.get_structure_output("lifetime.components.2", "lifetime.components.2.decay"))
    assert np.sum((y - curve) ** 2 / np.maximum(y, 1.0)) / n < 1.3
    taus = sorted(model.get_parameter("lifetime.tau.%d" % i).value for i in (0, 1))
    assert taus == pytest.approx([1.0, 4.5], rel=0.05)


@pytest.mark.parametrize("n", [CHANNELS, 200])
def test_the_lifetime_distribution_without_a_response_returns_the_lifetimes(n):
    """Its peaks were at 1.9 and 5.3 ns for 1.0 and 4.5 ns."""
    t, y = _data_without_response(n)
    spec = bff.ModelSearchSpec.from_name("tcspc_maxent_lifetime")
    spec.set_dataset("decay", _dataset(y, t))
    spec.set_dataset("response", _dataset(_impulse(n)))
    spec.set_scalar("dt", DT)
    spec.set_scalar("period", PERIOD)
    model = spec.get_model()
    key = list(model.get_structure_keys())[0]
    model.select_structure(key)
    for name in ("instrument.background", "instrument.scatter"):
        model.get_parameter(name).value = 0.0
        model.get_parameter(name).fixed = True
    curve = np.array(model.get_structure_output(key, model.get_structure_curve_node(key, "decay")))
    assert np.sum((y - curve) ** 2 / np.maximum(y, 1.0)) / n < 1.3
    amplitude, tau = np.array(model.get_structure_output(key, key + ".maxent")).reshape(-1, 2).T
    for truth, chosen in ((1.0, tau <= 2.2), (4.5, tau > 2.2)):
        assert np.average(tau[chosen], weights=amplitude[chosen]) == pytest.approx(truth, rel=0.05)
        assert amplitude[chosen].sum() / amplitude.sum() == pytest.approx(0.5, abs=0.05)


def _steady_state(tau, response):
    """One period under periodic excitation, collected over the channels, with all earlier pulses."""
    k = np.arange(CHANNELS)
    q = np.exp(-DT / tau)
    later = tau ** 2 / DT * (1.0 - q) ** 2 / q
    lag = later * q ** k / (1.0 - q ** CHANNELS)
    lag[0] = later * q ** CHANNELS / (1.0 - q ** CHANNELS) + tau * (1.0 - tau / DT * (1.0 - q))
    return np.array([np.dot(response, lag[(i - k) % CHANNELS]) for i in range(CHANNELS)])


@pytest.mark.parametrize("n", [CHANNELS - 1, CHANNELS, CHANNELS + 1, 256, 262, 500, 610])
def test_a_window_longer_than_the_period_shows_the_next_pulse(n):
    """The earlier pulses' light was taken at the end of the window: 6 % too low before the pulse at 12.8 ns."""
    one = np.exp(-0.5 * ((np.arange(CHANNELS) * DT - 1.5) / 0.1) ** 2)
    one /= one.sum()
    expected = np.resize(_steady_state(4.0, one), n)
    response = np.resize(one, n)
    np.testing.assert_allclose(_decay(response, [4.0]), expected, rtol=1e-9)
    np.testing.assert_allclose(_decay(response, [4.0, 1.0], basis=True)[:, 0], expected, rtol=1e-9)
    # a response recorded for one period only, or with the first pulse cut off, is the same one
    if n >= 500:
        for half in (np.arange(n) < CHANNELS, np.arange(n) >= CHANNELS):
            np.testing.assert_allclose(_decay(np.where(half, response, 0.0), [4.0]), expected, rtol=1e-9)


def test_the_next_pulse_comes_after_the_period_not_after_whole_channels():
    """12.5 ns are 390.625 channels of 32 ps; a pulse 0.4 channels late is off by several percent on its edge."""
    n, dt = 512, 0.032
    t = np.arange(-6250, n) * dt    # 16 earlier pulses
    pulse = lambda k: np.exp(-0.5 * ((t - 1.5 - k * PERIOD) / 0.1) ** 2)
    unit = pulse(0) / pulse(0).sum()
    light = sum(pulse(k) for k in range(-16, 2)) / pulse(0).sum()
    lag = 4.0 ** 2 / dt * (2.0 * np.sinh(dt / 8.0)) ** 2 * np.exp(-np.arange(t.size) * dt / 4.0)
    lag[0] = 4.0 * (1.0 + 4.0 / dt * np.expm1(-dt / 4.0))
    expected = np.fft.irfft(np.fft.rfft(light, 2 * t.size) * np.fft.rfft(lag, 2 * t.size))[6250:6250 + n]
    np.testing.assert_allclose(_decay(unit[6250:], [4.0], dt=dt), expected, rtol=0, atol=4e-3 * expected.max())
