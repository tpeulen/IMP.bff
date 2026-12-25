"""Forster radius from any two measured curves (forster_radius_from_curves).

The general form every library R0 goes through: curves on their own grids,
no library needed. Checked against the library route (bit for bit), against
the same curves on other grids, against a closed form, and at its edges.
"""
import itertools

import numpy as np
import pytest

import IMP.bff as bff


def curves(name):
    p = bff.get_probe(name)
    s = p.spectrum
    return (np.asarray(s.wavelength), np.asarray(s.emission),
            np.asarray(s.excitation), p.quantum_yield, p.extinction_coefficient)


def fluorescent_with_spectra():
    out = []
    for name in bff.available_probes():
        p = bff.get_probe(name)
        if p.spectrum.size() and bff.probe_is_fluorescent(p.probe_type) \
                and p.quantum_yield == p.quantum_yield \
                and p.extinction_coefficient == p.extinction_coefficient:
            out.append(name)
    return out


def test_the_library_route_is_this_one_bit_for_bit():
    names = fluorescent_with_spectra()
    assert len(names) > 20
    for d, a in itertools.permutations(names[:12], 2):
        wd, emd, _, qyd, _ = curves(d)
        wa, _, exa, _, eps = curves(a)
        general = bff.forster_radius_from_curves(wd, emd, qyd, wa, exa, eps, 0.666667, 1.4)
        library = bff.forster_radius_from_spectra(d, a, 0.666667, "", 1.4)
        assert general == library, (d, a)


def test_other_grids_give_the_same_radius():
    """The curves of two dyes, the donor on 0.5 nm, the acceptor on a coarser,
    shifted grid over a shorter range: the same R0 to the interpolation error."""
    wd, emd, _, qyd, _ = curves("AlexaFluor488")
    wa, _, exa, _, eps = curves("AlexaFluor647")
    ref = bff.forster_radius_from_curves(wd, emd, qyd, wa, exa, eps)
    fine = np.arange(wd[0], wd[-1] + 1e-9, 0.5)
    coarse = np.arange(451.5, 801.0, 2.0)
    r = bff.forster_radius_from_curves(fine, np.interp(fine, wd, emd), qyd,
                                       coarse, np.interp(coarse, wa, exa), eps)
    assert r == pytest.approx(ref, rel=2e-3)


def test_a_closed_form():
    """Box emission on [500, 600], box excitation on [550, 650], height 1:
    J = eps x (trapezoid of lambda^4 on the overlap [550, 600]) / 100, the
    emission integral."""
    wd = np.array([500.0, 600.0])
    emd = np.array([1.0, 1.0])
    wa = np.array([550.0, 650.0])
    exa = np.array([1.0, 1.0])
    eps = 1e5
    # the trapezoid of lambda^4 on the two points 550, 600 (the overlap)
    expected = eps * 0.5 * (550.0 ** 4 + 600.0 ** 4) * 50.0 / 100.0
    assert bff.spectral_overlap_from_curves(wd, emd, wa, exa, eps) == pytest.approx(expected, rel=1e-14)
    r0 = 0.2108 * (2.0 / 3.0 * 0.5 / 1.4 ** 4 * expected) ** (1.0 / 6.0)
    assert bff.forster_radius_from_curves(wd, emd, 0.5, wa, exa, eps) == pytest.approx(r0, rel=1e-12)


def test_no_overlap_is_zero_not_nan():
    w1 = np.arange(400.0, 501.0)
    w2 = np.arange(600.0, 701.0)
    one = np.ones_like(w1)
    assert bff.forster_radius_from_curves(w1, one, 0.9, w2, np.ones_like(w2), 1e5) == 0.0
    # a reversed pair on the library's curves: red donor, blue acceptor
    wd, emd, _, qyd, _ = curves("AlexaFluor647")
    wa, _, exa, _, eps = curves("AlexaFluor488")
    r = bff.forster_radius_from_curves(wd, emd, qyd, wa, exa, eps)
    assert r == r and r >= 0.0


@pytest.mark.parametrize("args", [
    ([500.0, 600.0], [1.0], [500.0, 600.0], [1.0, 1.0]),     # length mismatch
    ([500.0], [1.0], [500.0, 600.0], [1.0, 1.0]),            # one point
    ([600.0, 500.0], [1.0, 1.0], [500.0, 600.0], [1.0, 1.0]),  # decreasing
    ([500.0, 600.0], [1.0, float("nan")], [500.0, 600.0], [1.0, 1.0]),
])
def test_bad_curves_are_refused(args):
    with pytest.raises(ValueError):  # bff.ValueException is one; the standalone build raises ValueError
        bff.spectral_overlap_from_curves(*args, 1e5)
