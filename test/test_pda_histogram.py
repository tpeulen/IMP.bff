"""PDAHistogram: the two-colour PDA forward model as a graph node.

The node feeds TTTRLib's ``Pda`` engine the species ChiSurf's
``Pda2cGaussianDistanceModel`` builds (donor-only first, then one channel-1
probability per distance), so its S1S2 matrix and 1D fit histogram must equal
what ``tttrlib.Pda`` returns for that same probability spectrum. Parity with
the ChiSurf model object itself is pinned on the ChiSurf side
(``test/core/test_global_pda.py``).
"""

import numpy as np
import pytest

import IMP.bff as bff

tttrlib = pytest.importorskip("tttrlib")

pytestmark = pytest.mark.skipif(
    not bff.PDAHistogram.get_available(), reason="bff is not linked with TTTRLib")

N_MAX = 60
SETTINGS = dict(R0=52.0, xD0=0.05, BG=0.3, BR=0.2, gR=1.4, cRD=0.07 / 1.4, ExAG=0.05 * 0.8)


def _photon_numbers():
    n = np.arange(N_MAX + 1)
    p = np.exp(-0.5 * ((n - 30.0) / 9.0) ** 2)
    p[n < 5] = 0.0
    return p / p.sum()


def _distribution(mean=50.0, sigma=6.0):
    r = np.linspace(10.0, 150.0, 141)
    p = np.exp(-0.5 * ((r - mean) / sigma) ** 2)
    return np.ravel(np.column_stack([p / p.sum(), r]))


def _chisurf_spectrum(distribution, s):
    """ChiSurf's pdagauss arithmetic, with gG = cGD = cRA = QY = ExDG = 1 and cGA = 0."""
    p, r = distribution[0::2], distribution[1::2]
    e = np.clip(1.0 / (1.0 + (r / s["R0"]) ** 6), 1e-12, 1.0 - 1e-12)
    green = 1.0 - e
    red = s["gR"] * (s["cRD"] * (1.0 - e) + (e + s["ExAG"]))
    spectrum = [s["xD0"], 1.0 / (1.0 + s["gR"] * s["cRD"])]
    for pi, gi, ri in zip((1.0 - s["xD0"]) * p / p.sum(), green, red):
        spectrum += [pi, gi / (gi + ri)]
    return np.asarray(spectrum)


def _node(distribution, projection="ch1_fraction", data_total=0.0):
    node = bff.PDAHistogram("pda")
    node.build_ports()
    node.add_output_port("pda", bff.GraphPort([0.0], False, True))
    node.configure('{"projection": "%s", "n_bins": 81, "x_min": 0.0, "x_max": 1.0, '
                   '"log_x": false, "n_min": 10}' % projection)
    pn = bff.FitDataset()
    pn.set_values_array(np.ascontiguousarray(_photon_numbers()))
    node.bind_dataset("photon_numbers", pn)
    if data_total:
        data = bff.FitDataset()
        data.set_values_array(np.ascontiguousarray([data_total]))
        node.bind_dataset("data", data)
    node.get_input_port("distance_distribution").value = list(distribution)
    for key, value in (("forster_radius", SETTINGS["R0"]), ("x_donly", SETTINGS["xD0"]),
                       ("background_ch1", SETTINGS["BG"]), ("background_ch2", SETTINGS["BR"]),
                       ("gR", SETTINGS["gR"]), ("cRD", SETTINGS["cRD"]), ("ExAG", SETTINGS["ExAG"])):
        node.get_input_port(key).value = value
    node.update()
    return node


def _reference(distribution):
    pda = tttrlib.Pda(hist2d_nmax=N_MAX, hist2d_nmin=5, pF=_photon_numbers())
    pda.background_ch1 = SETTINGS["BG"]
    pda.background_ch2 = SETTINGS["BR"]
    pda.set_probability_spectrum_ch1(_chisurf_spectrum(distribution, SETTINGS).tolist())
    return pda


def test_the_s1s2_matrix_is_tttrlibs_for_chisurfs_species():
    distribution = _distribution()
    node = _node(distribution, projection="s1s2")
    pda = _reference(distribution)
    expected = np.asarray(pda.s1s2, dtype=float).ravel()
    np.testing.assert_allclose(np.asarray(node.get_species()), _chisurf_spectrum(distribution, SETTINGS),
                               rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(node.get_s1s2()), expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(node.get_output_port("pda").value), expected,
                               rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("projection, function", [
    ("ch1_fraction", lambda ch1, ch2: ch1 / max(1, ch1 + ch2)),
    ("ch2_fraction", lambda ch1, ch2: ch2 / max(1, ch1 + ch2)),
])
def test_the_fit_histogram_is_the_1d_projection_chisurf_fits(projection, function):
    distribution = _distribution(60.0, 4.0)
    node = _node(distribution, projection=projection, data_total=1234.0)
    pda = _reference(distribution)
    pda.histogram_function = function
    x, y = pda.get_1dhistogram(x_min=0.0, x_max=1.0, n_bins=81, log_x=False, n_min=10)
    y = np.asarray(y) * 1234.0 / np.sum(y)
    np.testing.assert_allclose(np.asarray(node.get_output_port("pda").value), y, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(node.get_histogram_axis()), np.asarray(x), rtol=1e-12)


def test_a_node_without_photon_numbers_refuses():
    node = bff.GraphNodeRegistry.create("PDAHistogram", "pda")
    node.add_output_port("pda", bff.GraphPort([0.0], False, True))
    with pytest.raises(Exception):
        node.update()
    with pytest.raises(Exception):
        node.configure('{"projection": "efficiency"}')
