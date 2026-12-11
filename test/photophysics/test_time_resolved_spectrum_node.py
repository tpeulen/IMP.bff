"""FRETSpectrumNode orientation "time_resolved" (PRD-161 step 6).

The node turns each distance's transfer survival into a non-negative mixture of exponentials
(time_resolved_transfer_rates), so its lifetime spectrum, summed as a decay, is the
time-resolved donor decay of time_resolved_fret_decay.
"""
import json

import numpy as np
import pytest

import IMP.bff as bff

TAU0, R0 = 4.0, 52.0
DONOR = [0.7, 4.0, 0.3, 2.0]
DIST = np.ravel(np.column_stack([[0.2, 0.5, 0.3], [44.0, 52.0, 60.0]]))


MOTION = ("d_donor", "d_acceptor", "s_donor", "s_acceptor")


def node(settings, x_donly=0.0):
    """A node with *settings*; the dyes' motion (D, S) goes to its input ports."""
    n = bff.FRETSpectrumNode("fret")
    n.build_ports()
    settings = dict(settings)
    motion = {k: settings.pop(k) for k in MOTION if k in settings}
    n.configure(json.dumps(settings))
    for k, v in motion.items():
        n.get_input_port(k).value = v
    n.add_output_port("fret", bff.GraphPort([0.0], False, True))
    n.add_output_port("fret_rates", bff.GraphPort([0.0], False, True))
    n.get_input_port("donor_lifetime_spectrum").set_values_array(np.array(DONOR))
    n.get_input_port("distance_distribution").set_values_array(np.ascontiguousarray(DIST))
    n.get_input_port("forster_radius").value = R0
    n.get_input_port("tau0").value = TAU0
    n.get_input_port("x_donly").value = x_donly
    n.update()
    return n


def decay_of(spectrum, t):
    s = np.asarray(spectrum, float).reshape(-1, 2)
    return (s[:, 0][None, :] * np.exp(-t[:, None] / s[:, 1][None, :])).sum(1)


@pytest.mark.parametrize("approx,rho", [("time_resolved", 1.0), ("time_resolved", 0.25),
                                        ("time_resolved", 8.0), ("window", 1.0), ("static", 1.0)])
def test_the_node_spectrum_is_the_time_resolved_decay(approx, rho):
    d = 1 / (6 * rho)
    n = node({"orientation": "time_resolved", "d_donor": d, "d_acceptor": d,
              "kappa2_approximation": approx})
    t = np.linspace(0, 30, 601)
    s = bff.Kappa2DecaySettings()
    s.approximation = approx
    ref = np.asarray(bff.time_resolved_fret_decay(t.tolist(), DONOR, DIST.tolist(), R0, TAU0,
                                                  bff.Kappa2Motion(d, d, 0.0, 0.0), s))
    got = decay_of(n.get_output_port("fret").value, t)
    err = np.abs(got - ref).max() / ref[0]
    assert err < 2e-3, err
    rates = np.asarray(n.get_output_port("fret_rates").value).reshape(-1, 2)
    assert np.all(rates[:, 0] >= 0) and rates[:, 0].sum() == pytest.approx(1.0, abs=5e-3)


def test_settings_reach_the_node_and_donor_only_still_appends():
    n = node({"orientation": "time_resolved", "d_donor": 0.2, "d_acceptor": 0.1,
              "s_donor": 0.0, "s_acceptor": 0.0, "kappa2_source": "network",
              "kappa2_rates": 16, "kappa2_t_max": 40.0}, x_donly=0.25)
    m = n.get_kappa2_motion()
    assert (m.d_donor, m.d_acceptor) == (0.2, 0.1)
    spec = np.asarray(n.get_output_port("fret").value).reshape(-1, 2)
    np.testing.assert_allclose(spec[-2:, 1], [4.0, 2.0])
    np.testing.assert_allclose(spec[-2:, 0], [0.7 * 0.25, 0.3 * 0.25])


def test_bad_settings_are_refused():
    with pytest.raises(Exception):
        node({"orientation": "time_resolved", "d_donor": 0.2, "d_acceptor": 0.2,
              "kappa2_approximation": "sometimes"})
    with pytest.raises(Exception):
        node({"orientation": "time_resolved", "kappa2_typo": 1})


def test_the_motion_is_input_ports_a_fit_can_free():
    n = node({"orientation": "time_resolved", "kappa2_approximation": "dynamic"})
    for k in MOTION:
        assert n.get_input_port(k) is not None
    slow = node({"orientation": "time_resolved", "d_donor": 1 / 24, "d_acceptor": 1 / 24})
    first = np.asarray(slow.get_output_port("fret").value).copy()
    slow.get_input_port("d_donor").value = 10.0
    slow.get_input_port("d_acceptor").value = 10.0
    slow.update()
    t = np.linspace(0, 30, 301)
    assert np.max(np.abs(decay_of(slow.get_output_port("fret").value, t) - decay_of(first, t))) > 1e-3
    # set_kappa2_motion writes the ports.
    slow.set_kappa2_motion(bff.Kappa2Motion(0.2, 0.1, 0.3, 0.0))
    assert slow.get_input_port("d_donor").value == 0.2
    assert slow.get_input_port("s_donor").value == 0.3
    with pytest.raises(Exception):
        node({"orientation": "time_resolved", "phi_donor": 0.8})
