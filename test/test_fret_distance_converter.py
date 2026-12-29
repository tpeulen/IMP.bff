"""`FRETDistanceConverter`: from the distance between two mean positions to the
distance that an experiment measures.

The two dyes are two Gaussian clouds in space. The vector from one dye to the
other is the vector between the two centres plus a normal deviate of the width
`sigma` in each of the three directions. The converter must give the mean
distance, the FRET-averaged distance and the mean efficiency of this
distribution, as `gaussian_rmp_to_rda_mean` and the functions on accessible
volumes do:

* the mean distance against the closed form of the distribution;
* against `gaussian_rmp_to_rda_mean`, R + sigma^2 / R, far from zero;
* all three values against distances drawn from two clouds;
* a width of zero gives the values of the distance itself.
"""

import math

import numpy as np
import pytest

import IMP.bff

R0, SIGMA = 52.0, 6.0


def exact_mean(d, s):
    """Mean length of a vector with the centre `d` and a normal deviate of the
    width `s` in each of its three components."""
    return (s * math.sqrt(2.0 / math.pi) * math.exp(-d * d / (2.0 * s * s))
            + (d + s * s / d) * math.erf(d / (s * math.sqrt(2.0))))


@pytest.fixture(scope="module")
def converter():
    # points every 0.5 A, up to 130 A
    return IMP.bff.FRETDistanceConverter(R0, SIGMA, 1.0, 130.0, 259)


@pytest.mark.parametrize("d", [10.0, 20.0, 30.0, 50.0, 70.0, 90.0])
def test_mean_distance_of_two_clouds(converter, d):
    assert converter.get_distance_mean(d) == pytest.approx(exact_mean(d, SIGMA), abs=0.02)


@pytest.mark.parametrize("d", [30.0, 50.0, 70.0, 90.0])
def test_same_value_as_the_formula_of_the_library(converter, d):
    expected = IMP.bff.gaussian_rmp_to_rda_mean(d, SIGMA)
    assert expected == pytest.approx(d + SIGMA ** 2 / d)
    assert converter.get_distance_mean(d) == pytest.approx(expected, abs=0.02)


def test_the_default_table():
    """R0 52 A, width 6 A, 128 points from 1 to 100 A."""
    c = IMP.bff.FRETDistanceConverter()
    assert c.get_distance_mean(50.0) == pytest.approx(50.72, abs=0.02)


def test_against_distances_drawn_from_two_clouds(converter):
    """Two clouds of the width sigma / sqrt(2) each, 45 A apart."""
    rng = np.random.default_rng(1)
    n = 400000
    width = SIGMA / math.sqrt(2.0)
    a = rng.normal(0.0, width, (n, 3))
    b = rng.normal(0.0, width, (n, 3)) + np.array([45.0, 0.0, 0.0])
    r = np.linalg.norm(a - b, axis=1)
    mean, r_e, e_mean, sd = IMP.bff.distance_sample_statistics(r, np.ones(n), R0)
    # the statistical error of the mean of n distances is 6 / sqrt(n) = 0.01 A
    assert converter.get_distance_mean(45.0) == pytest.approx(mean, abs=0.05)
    assert converter.get_distance_mean_fret(45.0) == pytest.approx(r_e, abs=0.05)
    assert converter.get_fret_efficiency_mean(45.0) == pytest.approx(e_mean, abs=1e-3)
    assert sd == pytest.approx(SIGMA, abs=0.1)


def test_a_width_of_zero_gives_the_distance_itself():
    c = IMP.bff.FRETDistanceConverter(R0, 0.0, 1.0, 130.0, 259)
    for d in (20.0, 50.0, 90.0):
        assert c.get_distance_mean(d) == pytest.approx(d, abs=1e-9)
        assert c.get_distance_mean_fret(d) == pytest.approx(d, abs=1e-9)
        assert c.get_fret_efficiency_mean(d) == pytest.approx(1.0 / (1.0 + (d / R0) ** 6), abs=1e-9)
