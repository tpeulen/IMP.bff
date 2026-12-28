"""The effective volume of the Enderlein profile, over the whole axis.

The axial integral of the collection efficiency ended at 60 Rayleigh lengths. The
efficiency falls as 1/z^2 only, so 2 % (wide focus) to 90 % (wide pinhole) of the volume was
missing.
"""
import numpy as np
import pytest

import IMP.bff

integrate = pytest.importorskip("scipy.integrate")

INDEX = 1.33
OPTICS = [  # waist, waist of the emission, pinhole radius (um)
    (0.20, 0.20, 25 / 60), (0.25, 0.30, 25 / 60), (0.50, 0.40, 25 / 60), (0.20, 0.20, 25 / 6), (0.30, 0.20, 0.05),
]


def volume(w0, r0, a, *grid, ex=0.485, em=0.520):
    return IMP.bff.fcs_mdf_effective_volume(w0, r0, ex, em, INDEX, a, *grid)


def by_quadrature(w0, r0, a, ex=0.485, em=0.520):
    """pi (int kappa)^2 / int kappa^2 / w^2 with z = s tan(t), from -infinity to infinity."""
    s = np.pi * r0 ** 2 * INDEX / em

    def kappa(z):
        return -np.expm1(-2 * a ** 2 / (r0 ** 2 * (1 + (em * z / (np.pi * r0 ** 2 * INDEX)) ** 2)))

    def width2(z):
        return w0 ** 2 * (1 + (ex * z / (np.pi * w0 ** 2 * INDEX)) ** 2)

    def whole(f):
        return 2 * integrate.quad(lambda t: f(s * np.tan(t)) * s / np.cos(t) ** 2, 0, np.pi / 2,
                                  epsabs=0, epsrel=1e-11, limit=400)[0]

    return np.pi * whole(kappa) ** 2 / whole(lambda z: kappa(z) ** 2 / width2(z))


@pytest.mark.parametrize("optics", OPTICS)
def test_it_is_the_integral_over_the_whole_axis(optics):
    # what is left is the other integral, which ends at 60 Rayleigh lengths
    assert volume(*optics) == pytest.approx(by_quadrature(*optics), rel=2e-4 if optics[2] > 1 else 1e-7)


@pytest.mark.parametrize("optics", OPTICS)
def test_the_span_does_not_matter(optics):
    assert volume(*optics, 8001, 120.0) == pytest.approx(volume(*optics), rel=2e-4 if optics[2] > 1 else 1e-7)


def test_a_narrow_pinhole_has_a_formula():
    """No optics make this profile a 3D Gaussian, whose volume is pi^1.5 w^2 z. For a narrow
    pinhole and one wavelength it is a Gaussian across and a Lorentzian along the axis:
    V = 8/3 pi^2 w^2 z_R."""
    w, wavelength = 0.25, 0.5
    rayleigh = np.pi * w ** 2 * INDEX / wavelength
    assert volume(w, w, 1e-4, ex=wavelength, em=wavelength) == pytest.approx(
        8 / 3 * np.pi ** 2 * w ** 2 * rayleigh, rel=1e-6)


def test_the_absolute_correlation_starts_at_one_over_the_volume():
    shape, absolute = (np.asarray(IMP.bff.fcs_mdf_g_diff(
        [0.0, 1e-5, 1e-3], 0.25, 0.3, 400.0, 0.485, 0.520, INDEX, 25 / 60, 201, 40.0, normalize))
        for normalize in (True, False))
    np.testing.assert_allclose(absolute * by_quadrature(0.25, 0.3, 25 / 60), shape, rtol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
