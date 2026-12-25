"""A distance component narrower than the steps of the distance axis.

Its density at the axis points misses it: the component then sat on the nearest point (5 %
apart on the default axis), and at a width of 0 nothing was left of it (NaN). It has to keep
its weight and its mean distance, and to become a single distance as the width goes to 0.
"""

import numpy as np
import pytest

import IMP.bff as bff

AXIS = np.logspace(np.log10(1.0), np.log10(130.0), 96)    # the default of the FRET models
STEP = np.log(AXIS[1] / AXIS[0])
R0 = 52.0
KERNELS = [bff.GAUSSIAN_MIXTURE_GENERALIZED_NORMAL, bff.GAUSSIAN_MIXTURE_NORMAL,
           bff.GAUSSIAN_MIXTURE_DISTANCE_BETWEEN_GAUSSIANS]


def _weights(means, sigmas, amplitudes=(1.0,), kernel=KERNELS[0], shapes=(), axis=AXIS):
    return np.asarray(bff.gaussian_distance_mixture(
        np.ascontiguousarray(axis), np.array(means, dtype=float), np.array(sigmas, dtype=float),
        np.array(shapes, dtype=float), np.array(amplitudes, dtype=float), kernel, True, True))


def _efficiency(r):
    return 1.0 / (1.0 + (r / R0) ** 6)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("sigma", [0.0, 1e-9, 1e-3, 0.05])
@pytest.mark.parametrize("mean", [21.0, 40.0, 50.0, 52.5, 60.0, 80.0, 100.0])
def test_a_width_of_zero_is_a_single_distance(kernel, sigma, mean):
    """E of a single distance to 0.001; it was 0.585 instead of 0.559 at 50 A, or NaN."""
    w = _weights([mean], [sigma], kernel=kernel)
    assert w.sum() == pytest.approx(1.0)
    assert w @ AXIS == pytest.approx(mean, rel=2e-4)
    assert w @ _efficiency(AXIS) == pytest.approx(_efficiency(mean), abs=1.2e-3)


def test_every_width_gives_the_average_over_the_gaussian():
    """The weights are G(R) per step of the axis; summed here on an axis 200 times finer."""
    fine = np.logspace(np.log10(1.0), np.log10(130.0), 95 * 200 + 1)
    for mean in (35.0, 50.0, 63.0, 80.0):
        for sigma in np.concatenate([np.linspace(0.05, 4.5, 60), [6.0, 10.0]]):
            g = np.exp(-0.5 * ((fine - mean) / sigma) ** 2)
            expected = g @ _efficiency(fine) / g.sum()
            got = _weights([mean], [sigma]) @ _efficiency(AXIS)
            assert got == pytest.approx(expected, abs=1.3e-3), (mean, sigma)


def test_a_resolved_width_gives_the_density_at_the_points():
    mean, sigma = 50.0, 1.02 * 50.0 * STEP
    g = np.exp(-0.5 * ((AXIS - mean) / sigma) ** 2)
    np.testing.assert_allclose(_weights([mean], [sigma]), g / g.sum(), rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("shape", [0.0, 0.3])
def test_a_narrow_component_keeps_its_share_of_a_mixture(shape):
    w = _weights([40.0, 80.0], [0.0, 5.0], (0.3, 0.7), shapes=(shape, 0.0))
    assert w[AXIS < 50.0].sum() == pytest.approx(0.3, abs=1e-6)


def test_a_distance_beyond_the_axis_counts_at_its_end():
    assert _weights([150.0], [0.0])[-1] == pytest.approx(1.0, abs=0.1)
    assert _weights([0.2], [0.0])[0] == pytest.approx(1.0, abs=0.1)


def test_the_node_follows_the_single_distance():
    """GaussianDistances with a width of 0 against DiscreteDistances, by mean efficiency."""
    node = bff.GaussianDistances("g")
    node.set_number_of_components(1)
    node.set_axis_array(np.ascontiguousarray(AXIS))
    node.add_output_port("g", bff.GraphPort([0.0], False, True))
    for key, value in {"mean0": 50.0, "sigma0": 0.0, "shape0": 0.0, "amplitude0": 1.0}.items():
        node.get_input_port(key).value = value
    node.update()
    weight, distance = np.asarray(node.get_output_port("g").value).reshape(-1, 2).T
    assert weight @ _efficiency(distance) == pytest.approx(_efficiency(50.0), abs=1.2e-3)


def test_a_linker_without_extent_leaves_the_chain():
    bare = np.asarray(bff.worm_like_chain(AXIS, 0.4, 0.0, True, False))
    np.testing.assert_allclose(bff.worm_like_chain_linker(AXIS, 0.4, 0.0, 0.0), bare, rtol=1e-14)
    np.testing.assert_allclose(bff.worm_like_chain_linker(AXIS, 0.4, 0.0, 1e-3), bare, rtol=1e-9)
