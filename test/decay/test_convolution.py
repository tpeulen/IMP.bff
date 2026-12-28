"""A generic convolution node, and the TCSPC instrument fed from a port.

The convolution knows nothing about what it convolves; the instrument stage
is TCSPCDecay's own, run on a curve that arrives instead of a spectrum. And a
catalogue of decay equations meets both through the convolved-equations frame.
"""

import json

import numpy as np
import pytest

import IMP.bff as bff

N = 128
DT = 0.05


def _response(center=1.0, width=0.1):
    x = np.arange(N) * DT
    return x, np.exp(-0.5 * ((x - center) / width) ** 2)


def _node(kind, name, response, **config):
    node = bff.GraphNodeRegistry.create(kind, name)
    if config:
        node.configure(json.dumps(config))
    dataset = bff.FitDataset()
    dataset.set_values_array(np.ascontiguousarray(response))
    node.bind_dataset("response", dataset)
    node.add_output_port(name, bff.GraphPort([0.0], False, True))
    return node


def _vector_input(node, key, values):
    port = node.get_input_port(key)
    if port is None:
        port = bff.GraphPort([0.0])
        node.add_input_port(key, port)
    port.set_values_array(np.ascontiguousarray(np.asarray(values, dtype=float)))
    return port


def test_the_node_is_numpys_causal_convolution_with_a_unit_response():
    x, response = _response()
    curve = 3.0 * np.exp(-x / 1.2) + 0.5 * np.exp(-x / 0.3)
    node = _node("Convolution", "conv", response)
    _vector_input(node, "curve", curve)
    node.update()
    got = np.asarray(node.get_output_port("conv").value)
    expected = np.convolve(curve, response / response.sum(), "full")[:N]
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-15)


def test_the_node_shifts_the_response_as_the_instrument_does():
    """A delta convolves to the prepared response, which TCSPCDecay's scatter term also is."""
    _, response = _response()
    delta = np.zeros(N)
    delta[0] = 1.0
    conv = _node("Convolution", "conv", response)
    _vector_input(conv, "curve", delta)
    conv.add_input_port("timeshift", bff.GraphPort(2.37))
    conv.update()
    shifted = np.asarray(conv.get_output_port("conv").value)

    # Scatter is a fraction of the fluorescence total, so it needs a curve;
    # what it adds, per unit of that total, is the prepared response.
    curve = np.full(N, 2.0)
    decay = _node("TCSPCDecay", "decay", response, curve_from_port=True, timing=[DT, 12.5])
    _vector_input(decay, "curve", curve)
    decay.get_input_port("n0").value = 1.0
    decay.get_input_port("timeshift").value = 2.37
    decay.get_input_port("scatter").value = 1.0
    decay.update()
    with_scatter = np.asarray(decay.get_output_port("decay").value).copy()
    decay.get_input_port("scatter").value = 0.0
    decay.update()
    without = np.asarray(decay.get_output_port("decay").value)
    np.testing.assert_allclose((with_scatter - without) / curve.sum(), shifted, rtol=1e-12, atol=1e-15)
    assert not np.allclose(shifted, response / response.sum())


def test_the_instrument_runs_on_a_curve_from_a_port():
    _, response = _response()
    curve = np.linspace(-1.0, 4.0, N)
    decay = _node("TCSPCDecay", "decay", response, curve_from_port=True, timing=[DT, 12.5])
    _vector_input(decay, "curve", curve)
    decay.get_input_port("scatter").value = 0.2
    decay.get_input_port("n0").value = 3.0
    decay.get_input_port("background").value = 0.5
    decay.update()
    # The instrument stage: scatter and background as fractions of sum(curve).
    total = curve.sum()
    expected = np.maximum(3.0 * (curve + 0.2 * total * response / response.sum() + 0.5 * total / N), 0.0)
    np.testing.assert_allclose(np.asarray(decay.get_output_port("decay").value), expected, rtol=1e-13)


def test_a_curve_of_the_wrong_length_is_refused():
    _, response = _response()
    decay = _node("TCSPCDecay", "decay", response, curve_from_port=True, timing=[DT, 12.5])
    _vector_input(decay, "curve", np.ones(N - 1))
    with pytest.raises((ValueError, RuntimeError)):
        decay.update()


def test_a_basis_from_a_curve_is_refused():
    decay = bff.TCSPCDecay("decay")
    decay.set_curve_from_port(True)
    with pytest.raises((ValueError, RuntimeError)):
        decay.set_emit_basis(True)


def _collected(law, n, dt=DT):
    """What the channels of lag 0 .. n-1 between a response and a detection channel collect of a law.

    With G the second antiderivative of the law, the second difference of G over dt; per channel, not per
    time. Integrated in u = t^(1/6), where a stretched exponential is smooth.
    """
    u = np.linspace(0.0, ((n + 1) * dt) ** (1 / 6), 400001)

    def antiderivative(y):
        y = y * 6 * u ** 5
        return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]))]) * u[1]

    second = np.interp((np.arange(n + 1) * dt) ** (1 / 6), u, antiderivative(antiderivative(law(u ** 6))))
    return np.concatenate([[second[1]], second[2:] - 2 * second[1:-1] + second[:-2]]) / dt ** 2


def _convolved_spec(y, response, x):
    measured = bff.FitDataset()
    measured.set_values_array(np.ascontiguousarray(y))
    measured.set_coordinate_array(0, "x", np.ascontiguousarray(x))
    measured.set_noise_family(bff.FIT_NOISE_FAMILY_STORED)
    measured.set_stored_variance_array(np.ascontiguousarray(np.maximum(y, 1.0)))
    irf = bff.FitDataset()
    irf.set_values_array(np.ascontiguousarray(response))
    spec = bff.ModelSearchSpec.from_name("equations_convolved")
    spec.set_equations(json.dumps({
        "one": {"equation": "a1*exp(-x/tau1)", "initial": {"a1": 1000.0, "tau1": 1.0}},
        "two": {"equation": "a1*exp(-x/tau1)+a2*exp(-x/tau2)", "initial": {"a2": 500.0, "tau2": 0.3}},
    }))
    spec.set_dataset("decay", measured)
    spec.set_dataset("response", irf)
    spec.set_scalar("period", 12.5)
    return spec


def test_decay_equations_meet_the_response_and_the_instrument_through_the_frame():
    x, response = _response()
    model = _convolved_spec(np.full(N, 50.0), response, x).get_model()
    assert list(model.get_structure_keys()) == ["one", "two"]
    ids = list(model.get_parameter_ids())
    assert ids[:4] == ["instrument.scatter", "instrument.background", "instrument.n0", "instrument.timeshift"]
    assert {"a1", "tau1", "a2", "tau2"} <= set(ids)
    assert "instrument.timeshift" in model.get_structure_parameter_ids("one")

    model.select_structure("two")
    law = _collected(lambda t: 2000.0 * np.exp(-t / 2.0) + 3000.0 * np.exp(-t / 0.4), N)
    convolved = np.convolve(law, response / response.sum(), "full")[:N]
    # The descriptions take ChiSurf's counts: 3 counts per channel.
    truth = {"a1": 2000.0, "tau1": 2.0, "a2": 3000.0, "tau2": 0.4, "instrument.background": 3.0}
    for name, value in truth.items():
        port = model.get_parameter(name)
        port.fixed = False
        port.value = value
    node = model.get_structure_curve_node("two", "decay")
    clean = np.array(model.get_structure_output("two", node))
    expected = convolved + 3.0
    np.testing.assert_allclose(clean, expected, rtol=1e-5)

    fitted = _convolved_spec(clean, response, x).get_model()
    fitted.select_structure("two")
    for name, value in {"a1": 1500.0, "tau1": 1.5, "a2": 2500.0, "tau2": 0.5}.items():
        fitted.get_parameter(name).value = value
    fitted.fit_active_structure()
    taus = sorted(fitted.get_parameter(t).value for t in ("tau1", "tau2"))
    assert taus == pytest.approx([0.4, 2.0], rel=1e-4)



@pytest.mark.parametrize("beta, tau", [(0.7, 1.5), (0.5, 1.0)])
def test_a_stretched_exponential_comes_back(beta, tau):
    """Its slope is infinite at t = 0: sampled at the channels' starts, 0.50 and 1.00 ns gave 0.53 and 1.17 ns."""
    n, dt = 781, 0.016
    x = np.arange(n) * dt
    response = np.exp(-0.5 * ((x - 1.5) / 0.08) ** 2)
    counts = np.convolve(_collected(lambda t: np.exp(-(t / tau) ** beta), n, dt), response / response.sum())[:n]
    y = 1e6 * counts / counts.sum()
    spec = _convolved_spec(y, response, x)
    spec.set_equations(json.dumps({"one": {"equation": "a*exp(-(x/tau)**b)",
                                           "initial": {"a": 1.2 * y.max(), "tau": 1.2 * tau, "b": 0.9 * beta}}}))
    model = spec.get_model()
    model.select_structure("one")
    model.get_parameter("instrument.background").value = 0.0
    model.get_parameter("instrument.background").fixed = True
    model.fit_active_structure()
    assert model.get_parameter("b").value == pytest.approx(beta, rel=1e-4)
    assert model.get_parameter("tau").value == pytest.approx(tau, rel=1e-3)


def test_an_equation_without_a_value_at_zero_gives_a_curve():
    """x (1 + c / sqrt(x)) is 0 times infinity at x = 0; such a decay was NaN in every channel."""
    x, response = _response()
    spec = _convolved_spec(np.full(N, 50.0), response, x)
    spec.set_equations(json.dumps({
        "singular": {"equation": "a*exp(-x/tau-k*x*(1+c/sqrt(x)))", "initial": {"a": 100, "tau": 3, "k": 0.2, "c": 2}},
        "same": {"equation": "a*exp(-x/tau-k*x-k*c*sqrt(x))", "initial": {"a": 100, "tau": 3, "k": 0.2, "c": 2}}}))
    model = spec.get_model()
    curves = []
    for key in ("singular", "same"):
        model.select_structure(key)
        curves.append(np.array(model.get_structure_output(key, model.get_structure_curve_node(key, "decay"))))
    assert np.all(np.isfinite(curves[0])) and curves[0].max() > 10.0
    np.testing.assert_allclose(curves[0], curves[1], rtol=1e-9)


@pytest.mark.parametrize("center", [1.0, None])
@pytest.mark.parametrize("periodic", [0, 1])
@pytest.mark.parametrize("n, dt", [(781, 0.016), (200, 0.05), (300, 0.05)])
def test_an_exponential_equation_is_the_lifetime_model(n, dt, periodic, center):
    """With and without a response (None: an impulse in channel 0), in windows shorter and longer than the period."""
    x = np.arange(n) * dt
    response = np.eye(n)[0] if center is None else np.exp(-0.5 * (((x % 12.5) - center) / 0.1) ** 2)
    spec = _convolved_spec(np.full(n, 50.0), response, x)
    spec.set_equations(json.dumps({"one": {"equation": "a*exp(-x/tau)", "initial": {"a": 1000.0 * dt, "tau": 4.0}}}))
    spec.set_scalar("periodic_excitation", float(periodic))
    model = spec.get_model()
    model.select_structure("one")
    model.get_parameter("instrument.background").value = 0.0
    equation = np.array(model.get_structure_output("one", model.get_structure_curve_node("one", "decay")))

    node = _node("TCSPCDecay", "decay", response, timing=[dt, 12.5], number_of_lifetimes=1,
                 convolution_mode="periodic" if periodic else "single")
    for key, value in {"a0": 1.0, "t0": 4.0, "n0": 1000.0}.items():
        node.get_input_port(key).value = value
    node.update()
    lifetime = np.asarray(node.get_output_port("decay").value)
    # At lag 0 the lifetime kernel's trapezoid rule has dt / 2, the average over the channel dt / 2 (1 - dt / (3 tau)).
    if center is None:
        np.testing.assert_allclose(equation, lifetime, rtol=1e-4)
    else:
        lag0 = 1000.0 * dt * dt / (6 * 4.0) * response / (response.sum() if not periodic else response[x < 12.5].sum())
        np.testing.assert_allclose(equation + lag0, lifetime, rtol=0, atol=2e-5 * lifetime.max())


def test_scattered_light_beside_an_equation_is_a_number_of_photons():
    """An equation gives counts with n0 = 1, so scatter is in photons, up to all of the decay."""
    x, response = _response()
    model = _convolved_spec(np.full(N, 50.0), response, x).get_model()
    model.select_structure("one")
    node = model.get_structure_curve_node("one", "decay")
    before = np.array(model.get_structure_output("one", node))
    scatter = model.get_parameter("instrument.scatter")
    scatter.value = 2000.0
    assert scatter.value == 2000.0
    added = np.array(model.get_structure_output("one", node)) - before
    np.testing.assert_allclose(added, 2000.0 * response / response.sum(), atol=1e-9)


def test_an_autoscaled_scale_is_published_to_the_models_parameter():
    """A fitted scale nobody can read is a fit nobody can report."""
    x, response = _response()
    law = _collected(lambda t: np.exp(-t / 1.5), N)
    y = 400.0 * np.convolve(law, response / response.sum(), "full")[:N] + 5.0
    spec = _convolved_spec(y, response, x)
    spec.set_scalar("autoscale", 1.0)
    model = spec.get_model()
    model.select_structure("one")
    for name, value in {"a1": 1.0, "tau1": 1.5, "instrument.background": 5.0}.items():
        model.get_parameter(name).value = value
    node = model.get_structure_curve_node("one", "decay")
    curve = np.array(model.get_structure_output("one", node))
    assert model.get_parameter("instrument.n0").value == pytest.approx(400.0, rel=1e-5)
    assert model.get_parameter("instrument.n0").fixed
    np.testing.assert_allclose(curve, y, rtol=1e-5)


def _mode_node(response, curve, **config):
    node = _node("Convolution", "conv", response, **config)
    _vector_input(node, "curve", curve)
    node.update()
    return np.asarray(node.get_output_port("conv").value)


def _fold(full, n, period):
    """What periodic excitation adds: the spill of every earlier pulse, interpolated."""
    out = np.array(full[:n], dtype=float)
    for i in range(n):
        k = 1
        while i + k * period <= full.size - 1:
            position = i + k * period
            j = int(np.floor(position))
            f = position - j
            out[i] += (1 - f) * full[j] + (f * full[j + 1] if j + 1 < full.size else 0.0)
            k += 1
    return out


def test_the_centered_mode_is_numpys_same():
    x, _ = _response()
    kernel = np.exp(-0.5 * ((x - x.mean()) / 0.2) ** 2)
    curve = np.sin(x) ** 2
    expected = np.convolve(curve, kernel / kernel.sum(), "same")
    np.testing.assert_allclose(_mode_node(kernel, curve, mode="centered"), expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("period", [64.0, 51.37])
def test_the_periodic_mode_folds_the_spill_of_earlier_pulses(period):
    x, response = _response(center=4.5, width=0.4)   # a late, broad response spills far
    curve = np.exp(-x / 2.0)
    unit = response / response.sum()
    expected = _fold(np.convolve(curve, unit, "full"), N, period)
    got = _mode_node(response, curve, mode="periodic", period=period)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
    causal = _mode_node(response, curve)
    assert np.all(got >= causal - 1e-15)
    assert got.sum() > causal.sum()


@pytest.mark.parametrize("length", [150, 200])
def test_the_cyclic_mode_continues_with_the_end_of_the_period(length):
    """The curve is one period or more of a steady state; the result is as long as the response."""
    _, response = _response(center=4.5, width=0.4)
    period = 150
    curve = np.tile(np.exp(-np.arange(period) / 30.0), 2)[:length]
    unit = response / response.sum()
    expected = [sum(unit[j] * curve[(i - j) % period] for j in range(N)) for i in range(N)]
    got = _mode_node(response, curve, mode="cyclic", period=period + 0.3)    # whole samples
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)


def test_in_a_window_longer_than_the_period_the_cyclic_mode_repeats():
    """The response shows a second pulse then; it is the first one again, not more light."""
    x, response = _response(center=1.0, width=0.1)
    period = 90
    response = response + np.exp(-0.5 * ((x - 1.0 - period * DT) / 0.1) ** 2)
    curve = np.exp(-np.arange(N) / 30.0)
    unit = response[:period] / response[:period].sum()
    one = [sum(unit[j] * curve[(i - j) % period] for j in range(period)) for i in range(period)]
    got = _mode_node(response, curve, mode="cyclic", period=period)
    np.testing.assert_allclose(got, np.resize(one, N), rtol=1e-12, atol=1e-15)


def test_a_cyclic_convolution_needs_one_period_of_the_curve():
    _, response = _response()
    with pytest.raises((ValueError, RuntimeError)):
        _mode_node(response, np.ones(N), mode="cyclic", period=N + 1)


def test_a_curve_longer_than_the_response_is_cut_where_the_mode_allows_it():
    x, response = _response()
    curve = np.exp(-np.arange(2 * N) * DT / 2.0)
    np.testing.assert_allclose(_mode_node(response, curve), _mode_node(response, curve[:N]), rtol=0, atol=0)
    for mode in ("periodic", "centered"):
        with pytest.raises((ValueError, RuntimeError)):
            _mode_node(response, curve, mode=mode, period=64.0)


def test_a_mode_that_is_not_one_is_refused_and_a_period_is_required():
    _, response = _response()
    with pytest.raises((ValueError, RuntimeError)):
        _node("Convolution", "conv", response, mode="reflect")
    node = _node("Convolution", "conv", response, mode="periodic")
    _vector_input(node, "curve", np.ones(N))
    with pytest.raises((ValueError, RuntimeError)):
        node.update()


def test_a_frame_switches_the_convolution_to_periodic_by_a_flag():
    x, response = _response(center=4.5, width=0.4)
    spec = _convolved_spec(np.full(N, 50.0), response, x)
    spec.set_scalar("period", 5.0)            # 100 channels at dt = 0.05
    causal = spec.get_model()
    causal.select_structure("one")
    causal.get_parameter("instrument.background").value = 0.0
    node = causal.get_structure_curve_node("one", "decay")
    before = np.array(causal.get_structure_output("one", node))

    spec.set_scalar("periodic_excitation", 1.0)
    periodic = spec.get_model()
    periodic.select_structure("one")
    after = np.array(periodic.get_structure_output("one", node))
    a1, tau1 = periodic.get_parameter("a1").value, periodic.get_parameter("tau1").value
    # The response is over within the period of 100 channels; the window shows the start of the next one.
    law = _collected(lambda t: sum(a1 * np.exp(-(t + k * 5.0) / tau1) for k in range(9)), 100)
    law[0] += 0.5 * a1 * sum(np.exp(-k * 5.0 / tau1) for k in range(1, 9))   # earlier light is there from the start
    unit = response[:100] / response[:100].sum()
    one = np.array([sum(unit[j] * law[(i - j) % 100] for j in range(100)) for i in range(100)])
    np.testing.assert_allclose(after, np.resize(one, N), rtol=2e-3)
    assert after.sum() > before.sum()

    spec.set_scalar("periodic_excitation", 2.0)
    with pytest.raises((ValueError, RuntimeError)):
        spec.get_model()


def _prepared(response, background, start, stop, timeshift):
    """ChiSurf's IRF preparation: background, clip, window, shift, unit sum."""
    from numpy import clip
    r = clip(response - background, 0.0, None)
    r[:start] = 0.0
    r[stop:] = 0.0
    ts = -timeshift
    i0 = int(np.floor(ts)); f = ts - i0
    shifted = np.array([
        (1 - f) * (r[j + i0] if 0 <= j + i0 < r.size else 0.0)
        + f * (r[j + i0 + 1] if 0 <= j + i0 + 1 < r.size else 0.0)
        for j in range(r.size)])
    return shifted / shifted.sum()


@pytest.mark.parametrize("kind", ["Convolution", "TCSPCDecay"])
def test_both_nodes_prepare_the_response_the_same_way(kind):
    x, response = _response(center=1.5, width=0.12)
    response = response * 1000.0 + 7.0          # a lamp background under the peak
    delta = np.zeros(N)
    delta[0] = 1.0
    if kind == "Convolution":
        node = _node(kind, "conv", response, response_range=[10, 90])
        _vector_input(node, "curve", delta)
        node.add_input_port("timeshift", bff.GraphPort(-1.4))
        key = "conv"
    else:
        node = _node(kind, "decay", response, curve_from_port=True, timing=[DT, 12.5],
                     response_range=[10, 90])
        # Scatter is a fraction of the fluorescence total: a flat curve of
        # total 1 makes the scatter term the prepared response itself.
        _vector_input(node, "curve", np.full(N, 1.0 / N))
        node.get_input_port("scatter").value = 1.0
        node.get_input_port("timeshift").value = -1.4
        key = "decay"
    node.add_input_port("response_background", bff.GraphPort(7.5))
    node.update()
    got = np.asarray(node.get_output_port(key).value)
    if kind == "TCSPCDecay":
        got = got - 1.0 / N
    np.testing.assert_allclose(got, _prepared(response, 7.5, 10, 90, -1.4), rtol=1e-12, atol=1e-15)


def _classic_background_pattern(curve, pattern, data, timeshift, t_background, t_decay, shift=True):
    """ChiSurf's LifetimeModel: shift the pattern, split the counts, add."""
    if shift and timeshift != 0.0:
        ts = -timeshift
        i0 = int(np.floor(ts)); f = ts - i0
        pattern_used = np.array([
            (1 - f) * (pattern[j + i0] if 0 <= j + i0 < pattern.size else 0.0)
            + f * (pattern[j + i0 + 1] if 0 <= j + i0 + 1 < pattern.size else 0.0)
            for j in range(pattern.size)])
    else:
        pattern_used = pattern
    n_bg = pattern.sum() / t_background * t_decay
    n_fl = max(data.sum() - n_bg, 1.0)
    return curve * n_fl / curve.sum() + pattern_used * n_bg / pattern_used.sum()


@pytest.mark.parametrize("shift", [True, False])
def test_a_background_pattern_takes_its_share_of_the_counts(shift):
    x, response = _response()
    curve = np.convolve(np.exp(-x / 1.5), response / response.sum(), "full")[:N] * 500.0
    pattern = 40.0 + 30.0 * np.exp(-0.5 * ((x - 2.0) / 0.5) ** 2)
    data = np.full(N, 25.0)
    decay = _node("TCSPCDecay", "decay", response, curve_from_port=True, timing=[DT, 12.5],
                  background_times=[4.0, 2.5], shift_background_with_response=shift)
    measured = bff.FitDataset()
    measured.set_values_array(np.ascontiguousarray(data))
    decay.bind_dataset("data", measured)
    background = bff.FitDataset()
    background.set_values_array(np.ascontiguousarray(pattern))
    decay.bind_dataset("background_pattern", background)
    _vector_input(decay, "curve", curve)
    decay.get_input_port("timeshift").value = 1.3
    # The pattern is a fraction n_bg / n_fl of the fluorescence total; ChiSurf's
    # rescaling of the model to n_fl counts is the scale n0 = n_fl / sum(curve).
    n_bg = pattern.sum() / 4.0 * 2.5
    decay.get_input_port("n0").value = max(data.sum() - n_bg, 1.0) / curve.sum()
    decay.update()
    expected = _classic_background_pattern(curve, pattern, data, 1.3, 4.0, 2.5, shift)
    np.testing.assert_allclose(np.asarray(decay.get_output_port("decay").value), expected, rtol=1e-12)


def _spectrum_decay(response, **config):
    node = _node("TCSPCDecay", "decay", response, timing=[DT, 6.0], **config)
    node.set_number_of_lifetimes(2) if not config.get("number_of_lifetimes") else None
    for key, value in {"a0": 0.3, "t0": 0.7, "a1": 0.7, "t1": 3.4, "n0": 1.0}.items():
        node.get_input_port(key).value = value
    node.update()
    return np.asarray(node.get_output_port("decay").value)


def test_a_single_excitation_is_tttrlibs_non_periodic_recursion():
    tttrlib = pytest.importorskip("tttrlib")
    x, response = _response()
    got = _spectrum_decay(response, number_of_lifetimes=2, convolution_mode="single")
    expected = np.zeros(N)
    tttrlib.fconv(fit=expected, irf=response / response.sum(), x=np.array([0.3, 0.7, 0.7, 3.4]),
                  start=0, stop=N, dt=DT)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
    periodic = _spectrum_decay(response, number_of_lifetimes=2)
    assert periodic.sum() > got.sum()      # earlier pulses add their tails


@pytest.mark.parametrize("mode", ["periodic", "single"])
def test_without_convolution_the_model_is_the_ideal_decay(mode):
    x, response = _response()
    got = _spectrum_decay(response, number_of_lifetimes=2, convolution_mode=mode, convolve=False)
    tail = (lambda tau: 1.0 / (1.0 - np.exp(-6.0 / tau))) if mode == "periodic" else (lambda tau: 1.0)
    t = x % 6.0 if mode == "periodic" else x    # the window is longer than the period
    expected = 0.3 * tail(0.7) * np.exp(-t / 0.7) + 0.7 * tail(3.4) * np.exp(-t / 3.4)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_the_basis_is_only_the_periodic_convolutions():
    decay = bff.TCSPCDecay("decay")
    decay.set_number_of_lifetimes(1)
    decay.set_convolution_mode("single")
    with pytest.raises((ValueError, RuntimeError)):
        decay.set_emit_basis(True)
    with pytest.raises((ValueError, RuntimeError)):
        decay.set_convolution_mode("reflected")


def test_a_modelled_response_is_the_generalized_normal_peak():
    node = bff.GraphNodeRegistry.create("GeneralizedNormalCurve", "irf")
    node.configure(json.dumps({"n_points": N, "dt": DT, "area": 5000.0, "floor": 1.0}))
    for key, value in {"loc": 1.2, "scale": 0.12, "shape": -0.31}.items():
        node.add_input_port(key, bff.GraphPort(value))
    node.add_output_port("irf", bff.GraphPort([0.0], False, True))
    node.update()
    x = np.arange(N) * DT
    density = np.asarray(bff.generalized_normal_distribution(x, 1.2, 0.12, -0.31, True)) * 5000.0
    density[density < 1.0] = 0.0
    np.testing.assert_allclose(np.asarray(node.get_output_port("irf").value), density, rtol=1e-13)


def test_a_lifetime_family_fits_with_a_modelled_response():
    """No IRF measured: the peak's width is a parameter like any other."""
    x = np.arange(N) * DT
    spec = bff.ModelSearchSpec.from_name("tcspc_lifetime")
    placeholder = bff.FitDataset()
    placeholder.set_values_array(np.ascontiguousarray(np.full(N, 10.0)))
    placeholder.set_coordinate_array(0, "x", np.ascontiguousarray(x))
    spec.set_dataset("decay", placeholder)
    spec.set_scalar("dt", DT)
    spec.set_scalar("period", 12.5)
    spec.set_scalar("generated_response", 1.0)
    model = spec.get_model()
    model.select_structure("lifetime.components.1")
    assert "instrument.irf_width" in list(model.get_parameter_ids())
    node = model.get_structure_curve_node("lifetime.components.1", "decay")
    curve = np.array(model.get_structure_output("lifetime.components.1", node))
    assert np.all(np.isfinite(curve)) and curve.max() > curve.min()


@pytest.mark.parametrize("window", ["flat", "hanning", "hamming", "bartlett", "blackman"])
def test_the_linearization_table_is_chisurfs(window):
    """ChiSurf's compute_linearization_table, written out in numpy as it was."""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 40, 128)
    data = rng.poisson(np.sin(x) * 100 + 9900).astype(float)
    length, x_min, x_max = 12, 10, 90
    x2 = data / data[x_min:x_max].mean()
    mask = np.array([i < x_min or i > x_max for i in range(x2.size)])
    yn = np.where(mask, 1.0, x2 / x2[~mask].mean())
    s = np.r_[2 * yn[0] - yn[length:1:-1], yn, 2 * yn[-1] - yn[-1:-length:-1]]
    w = np.ones(length) if window == "flat" else getattr(np, window)(length)
    expected = np.convolve(w / w.sum(), s, mode="same")[length - 1:-length + 1]
    got = np.asarray(bff.linearization_table(data, length, window, x_min, x_max, 1.0))
    np.testing.assert_allclose(got, expected, rtol=1e-12)
