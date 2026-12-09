"""Vectorial confocal optics (optics/ConfocalOptics.h) against known answers.

What is pinned:

* the focus of a uniformly filled aplanatic aperture, x polarised, against the
  classic Richards-Wolf Bessel integrals I0, I1, I2 -- an independent
  implementation (quadrature in theta, cylindrical coordinates) of the same
  physics the Cartesian pupil transform evaluates;
* linear polarisation breaks the symmetry: the focus is wider along the
  polarisation and has a longitudinal field;
* an underfilled pupil focuses like a paraxial Gaussian, waist
  lambda / (pi w_pupil NA);
* pupil-integrated collection (no pinhole) is Axelrod's Ka, Kb, Kc;
* a pinhole collects less of the cross-polarised image than the whole plane
  (its four-lobed image has a zero on axis), so l2 drops below Axelrod's;
* the orientation average against Monte Carlo (collinear r0 = 0.4 and r = 0);
* polarisation_mixing_factors: ideal polarisers and no mixing give r_seen = r0;
* Jones matrices: rotation, a half-wave plate at 45 degrees, the PBS ports from their intensity specs,
  the product's order, and a leaky PBS mixing what the pinhole sees;
* a folded path: ideal mirrors keep intensities; a PBS in a fold acts on the axes its plane fixes; a
  periscope (two folds in crossed planes) rotates the field 90 degrees;
* the band average is exact for intensities: |J_bar f|^2 equals the weighted mean of |J_k f|^2 for any field f.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv

import IMP.bff as bff

NA, N_IMM, LAM = 1.2, 1.333, 0.488
SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _pupil(n):
    g = (np.arange(n) + 0.5) / n * 2 - 1
    return np.meshgrid(g, g, indexing="xy")


def _field(amp_x, amp_y=None):
    ay = np.zeros_like(amp_x) if amp_y is None else amp_y
    return np.concatenate([amp_x.ravel(), 0 * amp_x.ravel(), ay.ravel(), 0 * ay.ravel()]).astype(float)


def _focus(n, field, xs, zs, phase=()):
    t = bff.confocal_focus_tensor(n, NA, N_IMM, LAM, field, np.asarray(phase, float),
                                  np.asarray(xs, float), np.asarray(zs, float))
    return np.asarray(t).reshape(6, len(zs), len(xs), len(xs))


def _bessel(rho, phi, z):
    a = np.arcsin(NA / N_IMM)
    k = 2 * np.pi * N_IMM / LAM

    def I(f):
        re = quad(lambda t: np.sqrt(np.cos(t)) * f(t) * np.cos(k * z * np.cos(t)), 0, a, limit=200)[0]
        im = quad(lambda t: np.sqrt(np.cos(t)) * f(t) * np.sin(k * z * np.cos(t)), 0, a, limit=200)[0]
        return re + 1j * im
    I0 = I(lambda t: np.sin(t) * (1 + np.cos(t)) * jv(0, k * rho * np.sin(t)))
    I1 = I(lambda t: np.sin(t) ** 2 * jv(1, k * rho * np.sin(t)))
    I2 = I(lambda t: np.sin(t) * (1 - np.cos(t)) * jv(2, k * rho * np.sin(t)))
    ex, ey, ez = I0 + I2 * np.cos(2 * phi), I2 * np.sin(2 * phi), -2j * I1 * np.cos(phi)
    return abs(ex) ** 2, abs(ey) ** 2, abs(ez) ** 2


def test_focus_matches_the_bessel_integrals():
    n = 128
    ux, uy = _pupil(n)
    f = _field(np.ones_like(ux))
    xs = np.linspace(-0.6, 0.6, 13)
    scale = None
    for z in (0.0, 0.4):
        M = _focus(n, f, xs, [z])[:, 0]
        mid = len(xs) // 2
        ref_x = np.array([_bessel(abs(x), 0.0 if x >= 0 else np.pi, z) for x in xs])
        ref_y = np.array([_bessel(abs(y), np.pi / 2 if y >= 0 else -np.pi / 2, z) for y in xs])
        if scale is None:
            scale = ref_x[:, 0].max() / M[0, mid].max()
        tol = 0.01 * ref_x[:, 0].max()
        assert np.allclose(M[0, mid] * scale, ref_x[:, 0], atol=tol)          # |Ex|^2 along x
        assert np.allclose(M[2, mid] * scale, ref_x[:, 2], atol=tol)          # |Ez|^2 along x
        assert np.allclose(M[0, :, mid] * scale, ref_y[:, 0], atol=tol)       # |Ex|^2 along y


def test_linear_polarisation_elongates_the_focus():
    n = 96
    ux, uy = _pupil(n)
    xs = np.linspace(-0.6, 0.6, 121)
    M = _focus(n, _field(np.ones_like(ux)), xs, [0.0])[:, 0]
    I = M[0] + M[1] + M[2]
    fwhm = lambda line: (line >= line.max() / 2).sum() * (xs[1] - xs[0])
    assert fwhm(I[60]) > 1.05 * fwhm(I[:, 60])
    assert M[2].max() / M[0].max() > 0.05


def test_underfilled_pupil_is_a_paraxial_gaussian():
    n, wp = 128, 0.25
    ux, uy = _pupil(n)
    xs = np.linspace(-2, 2, 201)
    M = _focus(n, _field(np.exp(-(ux ** 2 + uy ** 2) / wp ** 2)), xs, [0.0])[:, 0]
    I = (M[0] + M[1] + M[2])[100]
    w = 2 * np.sqrt((I * xs ** 2).sum() / I.sum())
    assert abs(w / (LAM / (np.pi * wp * NA)) - 1) < 0.03


def _collect(pinhole, jones=(1, 0, 0, 0, 0, 0, 1, 0), n=96, xs=None, zs=(0.0,), mask=()):
    xs = np.linspace(-0.4, 0.4, 5) if xs is None else xs
    t = bff.confocal_collection_tensor(n, NA, N_IMM, 0.53, np.asarray(mask, float), np.zeros(0),
                                       np.asarray(jones, float), pinhole, np.asarray(xs, float),
                                       np.asarray(zs, float))
    return np.asarray(t).reshape(6, len(zs), len(xs), len(xs))


def test_whole_pupil_collection_is_axelrod():
    """x polariser, no pinhole: x, y, z dipoles give Kc, Kb, Ka"""
    C = _collect(0.0, jones=(1, 0, 0, 0, 0, 0, 0, 0))[:, 0, 2, 2]
    Ka, Kb, Kc = bff.axelrod_collection_factors(NA, N_IMM)
    assert abs(C[1] / C[0] - Kb / Kc) < 0.01 * Kb / Kc + 2e-4
    assert abs(C[2] / C[0] - Ka / Kc) < 0.01 * Ka / Kc


def test_large_pinhole_approaches_the_whole_pupil_and_small_one_mixes_less():
    xs = np.arange(-1.0, 1.0001, 0.04)
    xpol = (1, 0, 0, 0, 0, 0, 0, 0)
    c = len(xs) // 2
    big = _collect(6.0, jones=xpol, xs=xs)[:, 0, c, c]
    whole = _collect(0.0, jones=xpol)[:, 0, 2, 2]
    assert abs(big[1] / big[0] - whole[1] / whole[0]) < 0.2 * whole[1] / whole[0]
    small = _collect(0.3, jones=xpol, xs=xs)[:, 0, c, c]
    assert small[1] / small[0] < 0.6 * whole[1] / whole[0]


def test_orientation_average_against_monte_carlo():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3)); Mm = A @ A.T
    B = rng.normal(size=(3, 3)); Cm = B @ B.T
    m6 = np.array([Mm[a, b] for a, b in SYM], float)
    c6 = np.array([Cm[a, b] for a, b in SYM], float)
    o = rng.normal(size=(200000, 3)); o /= np.linalg.norm(o, axis=1)[:, None]
    e = rng.normal(size=(200000, 3)); e /= np.linalg.norm(e, axis=1)[:, None]
    om = np.einsum("ni,ij,nj->n", o, Mm, o)
    collinear = np.mean(om * np.einsum("ni,ij,nj->n", o, Cm, o))
    independent = np.mean(om * np.einsum("ni,ij,nj->n", e, Cm, e))
    assert abs(bff.orientation_average(m6, c6, 0.4)[0] / collinear - 1) < 0.01
    assert abs(bff.orientation_average(m6, c6, 0.0)[0] / independent - 1) < 0.01


def test_ideal_polarisers_see_r0():
    m = np.array([1.0, 0, 0, 0, 0, 0])
    cp = np.array([1.0, 0, 0, 0, 0, 0])
    cs = np.array([0, 1.0, 0, 0, 0, 0])
    l1, l2, g, r = bff.polarisation_mixing_factors(m, cp, cs, 0.4)
    assert l1 == 0 and l2 == 0 and abs(g - 1) < 1e-12 and abs(r - 0.4) < 1e-12


def test_input_lengths_are_checked():
    with pytest.raises(Exception):
        bff.confocal_focus_tensor(8, NA, N_IMM, LAM, np.zeros(10), np.zeros(0), np.zeros(3), np.zeros(1))
    with pytest.raises(Exception):
        bff.confocal_collection_tensor(8, NA, N_IMM, LAM, np.zeros(0), np.zeros(0), np.zeros(7), 0.5,
                                       np.array([0.0, 0.1, 0.3]), np.zeros(1))


def _J(v):
    v = np.asarray(v)
    return np.array([[v[0] + 1j * v[1], v[2] + 1j * v[3]], [v[4] + 1j * v[5], v[6] + 1j * v[7]]])


def test_jones_elements():
    pol0 = _J(bff.jones_linear_element(1, 0, 0, 0))
    assert np.allclose(pol0, [[1, 0], [0, 0]])
    pol90 = _J(bff.jones_linear_element(1, 0, 0, 90))
    assert np.allclose(pol90, [[0, 0], [0, 1]], atol=1e-12)
    hwp = _J(bff.jones_linear_element(1, 1, np.pi, 22.5))                 # half wave at 22.5 deg: x -> 45 deg
    out = hwp @ [1, 0]
    assert np.allclose(abs(out) ** 2, [0.5, 0.5])
    qwp = _J(bff.jones_linear_element(1, 1, np.pi / 2, 45))               # quarter wave at 45 deg: x -> circular
    o = qwp @ [1, 0]
    assert np.allclose(abs(o) ** 2, [0.5, 0.5]) and abs(abs(np.angle(o[1] / o[0])) - np.pi / 2) < 1e-12


def test_pbs_ports_follow_their_specs():
    Tp, Ts, Rs, Rp = 0.95, 1e-3, 0.995, 0.05
    t = _J(bff.jones_polarising_beamsplitter(False, Tp, Ts, Rs, Rp, 0.0))
    r = _J(bff.jones_polarising_beamsplitter(True, Tp, Ts, Rs, Rp, 0.0))
    assert np.allclose(abs(t @ [1, 0]) ** 2, [Tp, 0]) and np.allclose(abs(t @ [0, 1]) ** 2, [0, Ts])
    assert np.allclose(abs(r @ [1, 0]) ** 2, [Rp, 0]) and np.allclose(abs(r @ [0, 1]) ** 2, [0, Rs])
    with pytest.raises(Exception):
        bff.jones_polarising_beamsplitter(False, 0.9, 0.5, 0.6, 0.2, 0.0)          # Ts + Rs > 1


def test_jones_product_order():
    a = np.array(bff.jones_linear_element(1, 0, 0, 0))
    b = np.array(bff.jones_linear_element(1, 1, np.pi, 22.5))
    ab = _J(bff.jones_multiply(a, b))
    assert np.allclose(ab, _J(a) @ _J(b))
    assert not np.allclose(ab, _J(b) @ _J(a))


def test_a_leaky_pbs_mixes_through_the_pinhole():
    xs = np.arange(-0.6, 0.601, 0.05)
    c = len(xs) // 2
    spec = (0.95, 1e-3, 0.995, 0.05, 0.0)
    Cp = _collect(0.4, jones=bff.jones_polarising_beamsplitter(False, *spec), xs=xs)[:, 0, c, c].reshape(6, 1)
    Cs = _collect(0.4, jones=bff.jones_polarising_beamsplitter(True, *spec), xs=xs)[:, 0, c, c].reshape(6, 1)
    m = np.zeros((6, 1)); m[0] = 1
    l1, l2, g, r = bff.polarisation_mixing_factors(m.ravel(), Cp.ravel(), Cs.ravel(), 0.4)
    assert 0.03 < l1 < 0.07                     # Rp 5 % lets x light into the s port
    assert l2 < 0.02 and r < 0.4


def test_band_average_is_exact_for_intensities():
    rng = np.random.default_rng(1)
    n = 40
    Js = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(n)]
    w = rng.random(n)
    flat = np.concatenate([[J[0, 0].real, J[0, 0].imag, J[0, 1].real, J[0, 1].imag,
                            J[1, 0].real, J[1, 0].imag, J[1, 1].real, J[1, 1].imag] for J in Js])
    Jb = _J(bff.jones_band_average(flat, w))
    for _ in range(20):
        f = rng.normal(size=2) + 1j * rng.normal(size=2)
        ref = sum(wk * np.sum(abs(J @ f) ** 2) for wk, J in zip(w, Js)) / w.sum()
        assert abs(np.sum(abs(Jb @ f) ** 2) / ref - 1) < 1e-12
    # crossed polarisers in equal parts are an unpolarised attenuator
    px = np.array(bff.jones_linear_element(1, 0, 0, 0)); py = np.array(bff.jones_linear_element(1, 0, 0, 90))
    assert np.allclose(_J(bff.jones_band_average(np.concatenate([px, py]), np.array([1.0, 1.0]))),
                       np.eye(2) / np.sqrt(2))


def _fold(normals, refl, amps):
    start = np.array([0, 0, -1.0, 1, 0, 0])
    k = len(amps)
    a = np.asarray(amps, float).reshape(k, len(refl), 4).ravel()
    out = np.asarray(bff.jones_fold_path(start, np.asarray(normals, float).ravel(), np.asarray(refl, np.int32), a))
    return [_J(out[8 * w:8 * w + 8]) for w in range(k)]


def test_folded_path_geometry():
    s2 = 1 / np.sqrt(2)
    # beam down (-z), mirror at 45 deg folds it to +x: plane of incidence x-z, so pupil x is p, pupil y is s
    n1 = [s2, 0, s2]
    J = _fold([n1], [1], [[1, 0, 1, 0]])[0]
    assert np.allclose(abs(J) ** 2, np.eye(2), atol=1e-12)                       # an ideal fold keeps both
    J = _fold([n1], [1], [[1, 0, 0, 0]])[0]                                      # reflects only s (= pupil y)
    assert np.allclose(np.sum(abs(J) ** 2, axis=0), [0, 1], atol=1e-12)
    # periscope: then a fold from +x to +y (plane x-y): the pupil x field is s there -> axes swap
    n2 = [-s2, s2, 0]
    J = _fold([n1, n2], [1, 1], [[1, 0, 0, 0, 1, 0, 0, 0]])[0]                   # both reflect s only
    assert np.allclose(np.sum(abs(J) ** 2, axis=0), [0, 0], atol=1e-12)          # s of one is p of the other
    J = _fold([n1, n2], [1, 1], [[1, 0, 0, 0, 0, 0, 1, 0]])[0]                   # s at the first, p at the second
    assert np.allclose(np.sum(abs(J) ** 2, axis=0), [0, 1], atol=1e-12)


def test_folded_path_per_wavelength():
    s2 = 1 / np.sqrt(2)
    amps = [[1, 0, 0.5, 0], [0.9, 0, 0.1, 0]]
    Js = _fold([[s2, 0, s2]], [1], amps)
    assert np.allclose(np.sum(abs(Js[0]) ** 2, axis=0), [0.25, 1.0])
    assert np.allclose(np.sum(abs(Js[1]) ** 2, axis=0), [0.01, 0.81])
