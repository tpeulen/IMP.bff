"""FitMinimizer with bounds: optima on a bound, starts on a bound, what is reported.

The reference of an optimum on a bound is the fit with that parameter fixed at
the bound, which has no bound left and is MINPACK's.
"""

import numpy as np
import pytest

import IMP.bff as bff

INF = float("inf")
CONVERGED = (1, 2, 3, 4)
T = np.linspace(0.0, 12.0, 300)


class Residuals(bff.FitResidualFunction):
    """Weighted residuals of *model*; remembers where it was asked."""

    def __init__(self, model, y, ey):
        super().__init__()
        self.model, self.y, self.ey = model, y, ey
        self.visited = []

    def evaluate(self, p):
        self.visited.append(np.array(p, dtype=float))
        return (self.y - self.model(np.asarray(p, dtype=float))) / self.ey


def decays(p):
    """Two exponentials: amplitude and lifetime, twice."""
    return p[0] * np.exp(-T / p[1]) + p[2] * np.exp(-T / p[3])


TRUTH = np.array([600.0, 0.8, 400.0, 3.5])
#: The second lifetime wants 3.5 and may go to 2.5; the first wants 0.8 and may go down to 1.0.
BOXES = {
    "upper": ([0.0, 0.01, 0.0, 0.01], [1e4, 10.0, 1e4, 2.5]),
    "lower": ([0.0, 1.0, 0.0, 0.01], [1e4, 10.0, 1e4, 10.0]),
    "corner": ([0.0, 1.0, 450.0, 0.01], [1e4, 10.0, 1e4, 10.0]),
    "one-sided": ([-INF, -INF, -INF, -INF], [INF, INF, INF, 2.5]),
}
AT_BOUND = {"upper": {3: 2.5}, "lower": {1: 1.0}, "corner": {1: 1.0, 2: 450.0}, "one-sided": {3: 2.5}}


def data(noise="exact"):
    y = decays(TRUTH)
    if noise == "poisson":
        y = np.random.default_rng(3).poisson(y).astype(float)
    return y, np.sqrt(np.maximum(y, 1.0))


def minimizer(function, start, lower, upper, **options):
    m = bff.FitMinimizer()
    m.set_residual_function(function)
    m.set_initial_values([float(v) for v in start])
    m.set_bounds([float(v) for v in lower], [float(v) for v in upper])
    for key, value in options.items():
        setattr(m, key, value)
    m._function = function
    return m


def fixed_at(values, start, noise):
    """The fit with the parameters *values* held, without bounds."""
    y, ey = data(noise)
    free = [i for i in range(4) if i not in values]

    def model(q):
        p = np.empty(4)
        p[free] = q
        for index, value in values.items():
            p[index] = value
        return decays(p)

    m = minimizer(Residuals(model, y, ey), np.asarray(start)[free], [-INF] * len(free), [INF] * len(free))
    assert m.run() in CONVERGED
    return m, free


#: The first lifetime stays the shorter one: with the species swapped, the bound
#: falls on the other of them and the box has a second optimum.
STARTS = {
    "interior": [500.0, 1.2, 500.0, 2.0],
    "far": [3000.0, 1.2, 3000.0, 1.6],
    "near the bound": [500.0, 1.0 + 1e-9, 500.0, 2.5 - 1e-9],
    "on the bound": [500.0, 1.0, 450.0, 2.5],
}


@pytest.mark.parametrize("epsfcn", [0.0, 1e-6])
@pytest.mark.parametrize("noise", ["exact", "poisson"])
@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("box", BOXES)
def test_an_optimum_on_a_bound_is_reached(box, start, noise, epsfcn):
    reference, _ = fixed_at(AT_BOUND[box], STARTS["interior"], noise)
    y, ey = data(noise)
    lower, upper = BOXES[box]
    m = minimizer(Residuals(decays, y, ey), STARTS[start], lower, upper, epsfcn=epsfcn)

    assert m.run() in CONVERGED
    # Both fits stop on tolerances of 1.5e-8; 1e-3 is a thirtieth of a standard deviation.
    assert m.chi2 <= reference.chi2 + 1e-3
    for index, value in AT_BOUND[box].items():
        assert m.x[index] == value
    assert m.active_bounds == [
        0 if i not in AT_BOUND[box] else (-1 if AT_BOUND[box][i] == lower[i] else 1) for i in range(4)]
    assert m.n_evaluations < 250


@pytest.mark.parametrize("box", BOXES)
def test_the_model_is_never_asked_outside_the_box(box):
    y, ey = data()
    lower, upper = BOXES[box]
    for start in STARTS.values():
        m = minimizer(Residuals(decays, y, ey), start, lower, upper)
        m.run()
        m.finite_difference_covariance()
        seen = np.array(m._function.visited)
        assert np.all(seen >= lower) and np.all(seen <= upper)


@pytest.mark.parametrize("margin", [1e-2, 1e-4, 1e-6])
def test_an_optimum_just_inside_a_bound_is_not_put_on_it(margin):
    y, ey = data()
    lower, upper = [0.0, 0.01, 0.0, 0.01], [1e4, 10.0, 1e4, TRUTH[3] + margin]
    for start in ([500.0, 1.2, 500.0, 2.0], [500.0, 1.2, 500.0, TRUTH[3] + margin]):
        m = minimizer(Residuals(decays, y, ey), start, lower, upper)
        assert m.run() in CONVERGED
        np.testing.assert_allclose(m.x, TRUTH, rtol=1e-6)
        assert m.active_bounds == [0, 0, 0, 0]


def test_a_start_on_every_bound_leaves_them():
    """The optimum is inside; three of the four start on a bound."""
    y, ey = data()
    m = minimizer(Residuals(decays, y, ey), [0.0, 0.5, 2000.0, 9.0], [0.0, 0.5, 0.0, 0.5],
                  [2000.0, 2.0, 2000.0, 9.0])
    assert m.run() in CONVERGED
    np.testing.assert_allclose(m.x, TRUTH, rtol=1e-6)


def test_a_start_outside_the_box_is_moved_onto_it():
    y, ey = data()
    m = minimizer(Residuals(decays, y, ey), [500.0, 1.2, 500.0, 40.0], *BOXES["upper"])
    assert m.run() in CONVERGED
    assert m._function.visited[0][3] == 2.5


def test_the_answer_does_not_depend_on_the_last_digits_of_the_start():
    """Starts that differ by rounding once ended at chi-squares apart by factors."""
    y, ey = data("poisson")
    chi2 = []
    for exponent in np.linspace(-15, -3, 25):
        start = np.array(STARTS["interior"]) * (1.0 + 10.0 ** exponent)
        m = minimizer(Residuals(decays, y, ey), start, *BOXES["upper"], epsfcn=1e-6)
        assert m.run() in CONVERGED
        chi2.append(m.chi2)
    assert np.ptp(chi2) < 1e-3


def decay_of(lifetimes, channels, dt, center, width, keys, **values):
    """A decay behind a Gaussian response, as a function of the inputs *keys*."""
    x = np.arange(channels) * dt
    node = bff.TCSPCDecay("decay")
    node.set_number_of_lifetimes(lifetimes)
    node.add_output_port("decay", bff.GraphPort([0.0], False, True))
    node.set_response_array(1000.0 * np.exp(-0.5 * ((x - center) / width) ** 2))
    node.set_timing(dt, 12.5)
    node.set_convolution_range(channels, channels)
    node.set_normalize_amplitudes(True)
    for key, value in values.items():
        node.get_input_port(key).value = value
    ports = [node.get_input_port(k) for k in keys]

    def model(p):
        for port, value in zip(ports, p):
            port.value = float(value)
        node.update()
        return np.array(node.get_output_port("decay").value)

    return model


def test_an_ordinary_decay_fit_does_not_end_in_a_corner_of_its_box():
    """Two lifetimes, scatter, background and a shift, as a program starts them.

    Scatter and background start on their lower bounds. A first step of a
    hundred times the start vector put five of seven parameters on a bound; the
    fit then shifted the instrument response by five channels instead of finding
    the scatter, at a chi-square 160 larger, and called itself converged.
    """
    model = decay_of(2, 2048, 0.008, 1.0, 0.08, ("t0", "t1", "a0", "n0", "background", "scatter", "timeshift"), a1=0.4)
    y = np.random.default_rng(7).poisson(model([3.8, 1.1, 0.6, 5e5, 5.0, 0.02, 0.4])).astype(float)
    residuals = Residuals(model, y, np.sqrt(np.maximum(y, 1.0)))
    lower, upper = [0.01, 0.01, 0.0, 0.0, 0.0, 0.0, -50.0], [12.0, 12.0, 1.0, 1e9, 1e4, 1.0, 50.0]
    rng = np.random.default_rng(5)
    chi2 = []
    for _ in range(12):
        start = np.array([3.0, 0.7, 0.5, 5e5, 1.0, 0.0, 0.0]) * (1.0 + 0.2 * rng.uniform(-1.0, 1.0, 7))
        m = minimizer(residuals, start, lower, upper, epsfcn=1e-6)
        assert m.run() in CONVERGED
        assert m.active_bounds == [0] * 7
        chi2.append(m.chi2)
    assert np.ptp(chi2) < 1e-2


def test_a_kink_of_the_model_does_not_stop_the_fit():
    """The response is interpolated between channels, so its shift has a kink at each.

    On the way from shift 0 the fit comes close to a whole channel. The
    difference step, 1e-3 of the shift, reaches across the kink and gives the
    slope of the other side: no step along it helps. All 21 fits stopped there,
    two channels off and without scatter, at a chi-square of 6400 instead of
    1047. With the smallest step they go on; the few that sit on the whole
    channel itself stay, since chi-square rises from it to both sides.
    """
    model = decay_of(1, 1024, 0.016, 1.2, 0.0374, ("t0", "n0", "background", "scatter", "timeshift"))
    y = np.random.default_rng(7).poisson(model([1.49, 7.6e5, 2.7, 0.05, 0.77])).astype(float)
    residuals = Residuals(model, y, np.sqrt(np.maximum(y, 1.0)))
    lower, upper = [0.01, 0.0, 0.0, 0.0, -50.0], [12.0, 1e9, 1e4, 1.0, 50.0]
    reached = 0
    for amplitude in (6.5e5, 6.8e5, 7e5, 7.05e5, 7.1e5, 7.4e5, 8e5):
        for lifetime in (1.45, 1.49, 1.53):
            m = minimizer(residuals, [lifetime, amplitude, 1.0, 0.0, 0.0], lower, upper, epsfcn=1e-6)
            status = m.run()
            if m.chi2 < 1200.0:
                assert status in CONVERGED
                assert abs(m.x[4] - 0.77) < 0.05
                reached += 1
    assert reached > 10


# ------------------------------------------------------------- uncertainty

@pytest.mark.parametrize("box", BOXES)
def test_the_covariance_is_that_of_the_fit_with_the_bound_parameter_fixed(box):
    reference, free = fixed_at(AT_BOUND[box], STARTS["interior"], "poisson")
    y, ey = data("poisson")
    m = minimizer(Residuals(decays, y, ey), STARTS["interior"], *BOXES[box])
    m.run()
    held = list(AT_BOUND[box])
    covariance = m.covariance
    assert covariance.shape == (4, 4)
    assert np.all(np.isnan(covariance[held])) and np.all(np.isnan(covariance[:, held]))
    np.testing.assert_allclose(covariance[np.ix_(free, free)], reference.covariance, rtol=1e-3)
    assert np.all(np.isnan(m.errors[held]))
    np.testing.assert_allclose(m.errors[free], reference.errors, rtol=1e-3)

    differenced, used = m.finite_difference_covariance()
    assert used == free
    np.testing.assert_allclose(differenced, reference.finite_difference_covariance()[0], rtol=1e-3)


def test_a_covariance_away_from_a_fit_keeps_every_parameter():
    """A sampler asks for the curvature where it stands; there the bound means nothing."""
    y, ey = data()
    m = minimizer(Residuals(decays, y, ey), STARTS["interior"], *BOXES["upper"])
    covariance, used = m.finite_difference_covariance_at(STARTS["on the bound"])
    assert used == [0, 1, 2, 3]
    assert np.all(np.isfinite(covariance))


def test_a_parameter_without_effect_has_no_error():
    """The lifetime of a species without amplitude: MINPACK's covariance says 0, known exactly."""
    y = 1000.0 * np.exp(-T / 3.0)
    model = lambda p: p[0] * np.exp(-T / p[1]) + 0.0 * p[2]
    m = minimizer(Residuals(model, y, np.sqrt(np.maximum(y, 1.0))), [900.0, 2.0, 1.0], [0.0, 0.1, 0.0], [1e4, 10.0, 5.0])
    assert m.run() in CONVERGED
    assert np.isnan(m.errors[2]) and np.all(m.errors[:2] > 0.0)


@pytest.mark.parametrize("amplitude", [0.0, 1e-12, 1e-9, 1e-6, 1e-3])
def test_a_parameter_close_to_zero_is_not_lost(amplitude):
    """The difference step is relative to the parameter; here the first ones change nothing.

    The fit called itself converged at an amplitude of 1e-9, chi-square 5000
    times too large. The first step must not be relative to such a start either.
    """
    y = 1000.0 * np.exp(-T / 3.0)
    model = lambda p: p[0] * np.exp(-T / p[1]) + 10.0
    ey = np.sqrt(np.maximum(y, 1.0))
    m = minimizer(Residuals(model, y + 10.0, ey), [amplitude, 2.0], [0.0, 0.1], [1e4, 10.0])
    assert m.run() in CONVERGED
    np.testing.assert_allclose(m.x, [1000.0, 3.0], rtol=1e-6)


# --------------------------------------------------------- what is reported

def test_the_parameters_on_their_bounds_are_named():
    y, ey = data()

    class Node(bff.FitObjective):
        def evaluate(self):
            p = np.array([self.inputs[n].value for n in names])
            self.set_residuals(list(map(float, (y - decays(p)) / ey)))
            self.set_valid(True)

    names = ["a0", "tau0", "a1", "tau1"]
    node = Node("chi2")
    for name, value in zip(names, STARTS["interior"]):
        port = bff.GraphPort(float(value))
        port.name = name
        node.add_input_port(name, port)
    ports = [node.get_input_port(n) for n in names]
    m = bff.FitMinimizer()
    m.set_parameter_ports(ports)
    m.set_objective(node)
    m.set_bounds([0.0, 1.0, 0.0, 0.01], [1e4, 10.0, 1e4, 10.0])
    assert m.run() in CONVERGED
    assert m.active_bounds == [0, -1, 0, 0]
    assert m.describe_active_bounds() == "tau0 at its lower bound 1"
    assert "tau0 at its lower bound 1" in m.describe()

    m.set_bounds([0.0, 0.01, 0.0, 0.01], [1e4, 10.0, 1e4, 10.0])
    assert m.run() in CONVERGED
    assert m.describe_active_bounds() == ""
    assert "at a bound" not in m.describe()


def test_the_evaluation_limit_is_not_convergence():
    y, ey = data()
    m = minimizer(Residuals(decays, y, ey), STARTS["far"], *BOXES["upper"], maxfev=12)
    assert m.run() == 5
    assert "maxfev = 12" in m.message
    assert m.covariance.size == 0 and m.errors.size == 0


@pytest.mark.parametrize("bounded", [False, True])
def test_a_stop_away_from_an_optimum_is_not_called_convergence(bounded):
    """A model in steps: along the lifetime the difference quotient has the wrong sign.

    The step it gives fails at every length, the trust region shrinks below
    ``xtol``, and MINPACK reports 2, "the relative error between two iterates is
    at most xtol". The lifetime is then still a third off.
    """
    def saw(p):
        return p[0] * np.exp(-T / (p[1] - 2.0 * (p[1] % 1e-3)))

    y = 1000.0 * np.exp(-T / 3.0)
    box = ([0.0, 0.1], [1e4, 10.0]) if bounded else ([-INF] * 2, [INF] * 2)
    m = minimizer(Residuals(saw, y, np.sqrt(np.maximum(y, 1.0))), [900.0, 2.0], *box)
    assert m.run() == 9
    assert abs(m.x[1] - 3.0) > 0.5
    assert m.relative_offset > 0.1
    assert "not at an optimum" in m.message
    assert m.covariance.size == 0


@pytest.mark.parametrize("bounded", [False, True])
def test_data_without_noise_and_a_spare_species_are_converged(bounded):
    """Down at the rounding of the model any share of the residual looks removable.

    One species is spare, so the linear model asks for long steps as well. The
    chi-square is 1e-11 or less in all of these fits, from about 1e4.
    """
    y = 1000.0 * np.exp(-T / 3.0)
    box = ([0.0, 0.01, 0.0, 0.01], [1e4, 10.0, 1e4, 10.0]) if bounded else ([-INF] * 4, [INF] * 4)
    rng = np.random.default_rng(1)
    for k in range(40):
        start = rng.uniform([100.0, 0.5, 100.0, 1.0], [900.0, 4.0, 900.0, 8.0])
        m = minimizer(Residuals(decays, y, np.sqrt(np.maximum(y, 1.0))), start, *box, epsfcn=(0.0, 1e-6)[k % 2])
        assert m.run() in CONVERGED
        assert m.chi2 < 1e-8


@pytest.mark.parametrize("noise", ["exact", "poisson"])
@pytest.mark.parametrize("box", BOXES)
def test_the_relative_offset_is_small_at_an_optimum(box, noise):
    y, ey = data(noise)
    for start in STARTS.values():
        m = minimizer(Residuals(decays, y, ey), start, *BOXES[box])
        assert m.run() in CONVERGED
        assert 0.0 <= m.relative_offset < 0.01
