"""A buried label has an empty accessible volume, and there is no distance to it.

Until 2026-12-28 `av_pair_statistics` gave three numbers that look like
distances: from the attachment atom where it was known, and otherwise from the
origin of the coordinates, so the number depended on where the structure lies.
"""

import math

import numpy as np
import pytest

import IMP.bff as bff

ORIGIN = [0.0, 0.0, 0.0]


def _volume(points, attachment=None):
    return bff.ProbeAccessibleVolume(
        points=np.asarray(points, dtype=float).reshape(-1, 4), density=np.zeros((1, 1, 1)),
        grid_origin=np.zeros(3), grid_step=1.0,
        attachment_point=np.asarray([] if attachment is None else attachment, dtype=float))


@pytest.fixture(scope="module")
def buried():
    """The volume of a label in the middle of a ball of atoms."""
    axis = np.arange(-8.0, 8.1, 1.6)
    grid = np.array(np.meshgrid(axis, axis, axis)).reshape(3, -1).T
    ball = grid[np.linalg.norm(grid, axis=1) < 8.0]
    atoms = np.c_[ball, np.full(len(ball), 1.7)]
    volume = bff.get_av(atoms, ORIGIN, 20.0, 4.5, 3.5, 0.0, 0.0, 1.0, 2.0)
    assert volume.get_n_points() == 0
    return volume


@pytest.fixture(scope="module")
def cloud():
    rng = np.random.default_rng(4)
    return np.c_[rng.normal([50.0, 0.0, 0.0], 4.0, (400, 3)), rng.uniform(0.2, 1.0, 400)]


def _nothing(buried, cloud):
    """Every way a volume can hold nothing."""
    weightless = cloud.copy()
    weightless[:, 3] = 0.0
    return {"buried": buried, "no points": _volume([]), "no points, with its atom": _volume([], ORIGIN),
            "no weight": _volume(weightless), "no weight, with its atom": _volume(weightless, ORIGIN)}


def test_the_four_statistics_are_not_numbers(buried, cloud):
    full = _volume(cloud)
    for name, nothing in _nothing(buried, cloud).items():
        for pair in ((nothing, full), (full, nothing), (nothing, nothing)):
            stats = bff.av_pair_statistics(*pair, 52.0, 2000)
            assert len(stats) == 4 and np.isnan(stats).all(), (name, stats)


def test_no_other_distance_is_a_number(buried, cloud):
    full = _volume(cloud)
    for name, nothing in _nothing(buried, cloud).items():
        for a, b in ((nothing, full), (full, nothing), (nothing, nothing)):
            got = {
                "dRmp": a.dRmp(b), "dRDA": a.dRDA(b, 500), "dRDAE": a.dRDAE(b, 52.0, 500),
                "Rmp": bff.distance_between_mean_positions(a, b),
                "RDA": bff.states_average_distance(a, b, 500),
                "RDAE": bff.states_mean_fret_distance(a, b, 52.0, 500),
                "sigma": bff.standard_deviation_of_distances(a, b, 500)}
            got.update({t: bff.model_distance(a, b, t, 52.0, 500) for t in ("Rmp", "RDAMean", "RDAMeanE")})
            assert all(math.isnan(v) for v in got.values()), (name, got)


def test_nor_between_two_plain_clouds(cloud):
    weightless = cloud.copy()
    weightless[:, 3] = 0.0
    for nothing in ([], weightless.ravel()):
        for a, b in ((nothing, cloud.ravel()), (cloud.ravel(), nothing)):
            assert math.isnan(bff.average_distance(a, b, 500))
            assert math.isnan(bff.mean_fret_distance(a, b, 52.0, 500))
            for kind in (bff.PROBE_PAIR_DISTANCE_MEAN, bff.PROBE_PAIR_DISTANCE_E,
                         bff.PROBE_PAIR_DISTANCE_MP, bff.PROBE_PAIR_EFFICIENCY):
                assert math.isnan(bff.cloud_model_distance(a, b, kind, 52.0, 500)), kind
            assert math.isnan(bff.rmp_from_model_distance(a, b, 50.0, bff.PROBE_PAIR_DISTANCE_MEAN))


def test_the_mean_position_is_the_atom_or_nothing(buried):
    np.testing.assert_allclose(buried.get_mean_position(), ORIGIN, atol=1e-9)
    np.testing.assert_allclose(_volume([], [1.0, 2.0, 3.0]).get_mean_position(), [1.0, 2.0, 3.0])
    assert np.isnan(_volume([]).get_mean_position()).all()


def test_a_correction_for_a_volume_that_is_not_there_changes_nothing(cloud):
    assert list(bff.fit_transfer_polynomial(_volume([], ORIGIN), _volume(cloud), "RDAMean")) == [0.0, 0.0, 1.0, 0.0]


def test_a_network_with_an_empty_volume_is_rejected(buried, cloud):
    """Neither a number that looks like a score, nor a pair that is left out."""
    network = bff.SimpleProbeNetworkRestraint()
    network.add_av("d", _volume(cloud))
    network.add_av("a", _volume(cloud + [40.0, 0.0, 0.0, 0.0]))
    network.add_measurement(bff.AVMeasurement("d", "a", 40.0, 3.0, 3.0, 52.0, "RDAMean"))
    assert math.isfinite(network.evaluate())
    network.add_av("b", buried)
    network.add_measurement(bff.AVMeasurement("d", "b", 40.0, 3.0, 3.0, 52.0, "RDAMean"))
    assert network.evaluate() == math.inf
    assert math.isnan(network.get_model_distances()["d_b"])


def test_full_clouds_keep_their_distances(cloud):
    a, b = _volume(cloud), _volume(cloud + [0.0, 40.0, 0.0, 0.0])
    rmp, rda, rda_e, sigma = bff.av_pair_statistics(a, b, 52.0, 200000)
    weights = np.outer(cloud[:, 3], cloud[:, 3])
    distance = np.linalg.norm(cloud[:, None, :3] - (cloud[None, :, :3] + [0.0, 40.0, 0.0]), axis=2)
    mean = np.average(distance, weights=weights)
    assert rmp == pytest.approx(40.0, abs=1e-9)
    assert rda == pytest.approx(mean, abs=0.05)
    assert rda_e == pytest.approx(
        52.0 * (1 / np.average(1 / (1 + (distance / 52.0) ** 6), weights=weights) - 1) ** (1 / 6), abs=0.05)
    assert sigma == pytest.approx(math.sqrt(np.average((distance - mean) ** 2, weights=weights)), abs=0.05)
