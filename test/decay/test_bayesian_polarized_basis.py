"""`bayesian_polarized_basis`: VV / VH columns over a lifetime x rotation grid.

Checked against an independent NumPy construction (periodic exponentials, circular convolution with
the shifted response, the VV / VH formula), and in two limits: no anisotropy (VV = g VH) and a rigid
dye without polarisation mixing (VV / (g VH) = (1 + 2 r0) / (1 - r0)).
"""
import math

import numpy as np
import pytest

bff = pytest.importorskip("IMP.bff")
if not hasattr(bff, "bayesian_polarized_basis"):
    pytest.skip("this IMP.bff has no bayesian_polarized_basis", allow_module_level=True)

N, DT, PERIOD = 256, 0.05, 12.8


def response(peak, width):
    t = np.arange(N) * DT
    r = np.exp(-0.5 * ((t - peak) / width) ** 2)
    return r / r.sum()


def periodic_exponential(tau):
    """Light absorbed uniformly within channel 0, detected in channel k (s = tau/dt, q = exp(-dt/tau)):
    K(0) = 1 - s (1 - q), K(k >= 1) = s (1 - q)^2 q^(k-1), earlier pulses folded back; times tau, the
    decay's area per period."""
    n = round(PERIOD / DT)
    s, q = tau / DT, math.exp(-DT / tau)
    k = np.arange(n)
    K = s * (1 - q) ** 2 * q ** (k - 1.0) / (1 - q ** n)
    K[0] = 1 - s * (1 - q) + s * (1 - q) ** 2 * q ** (n - 1) / (1 - q ** n)
    return tau * K


def convolve(resp, tau, shift_ns):
    """Circular convolution with the response shifted by shift_ns (Fourier phase ramp)."""
    n = resp.size
    f = np.fft.rfft(resp) * np.exp(-2j * np.pi * np.arange(n // 2 + 1) / n * shift_ns / DT)
    shifted = np.clip(np.fft.irfft(f, n), 0.0, None)
    shifted /= shifted.sum()                              # clamped, then unit sum again
    return np.fft.irfft(np.fft.rfft(shifted) * np.fft.rfft(periodic_exponential(tau)), n)


def reference(rv, rh, sv, sh, taus, rhos, r0, g, l1, l2):
    cols = []
    for tau in taus:
        for rho in rhos:
            fv, fh = convolve(rv, tau, sv), convolve(rh, tau, sh)
            if rho > 0 and math.isfinite(rho):
                q = 1 / (1 / tau + 1 / rho)
                qv, qh, r = convolve(rv, q, sv), convolve(rh, q, sh), r0
            else:
                qv, qh, r = fv, fh, (r0 if math.isinf(rho) else 0.0)
            vv = fv + (2 - 3 * l1) * r * qv
            vh = (fh - (1 - 3 * l2) * r * qh) / g
            col = np.concatenate([vv, vh])
            cols.append(col / (vv.sum() + 2 * g * vh.sum()))
    return np.stack(cols, axis=1)


def basis(rv, rh, sv, sh, taus, rhos, r0, g, l1, l2):
    A = bff.bayesian_polarized_basis(list(rv), list(rh), DT, PERIOD, sv, sh, list(taus), list(rhos), r0, g, l1, l2)
    return np.asarray(A).reshape(2 * N, len(taus) * len(rhos))


def test_equals_an_independent_construction():
    rv, rh = response(1.0, 0.08), response(1.1, 0.1)
    args = (rv, rh, 0.013, -0.02, [0.5, 1.7, 4.0], [0.0, 0.3, 2.5, math.inf], 0.38, 0.95, 0.02, 0.05)
    A, R = basis(*args), reference(*args)
    assert np.max(np.abs(A - R)) < 1e-9 * np.max(np.abs(R))
    assert np.allclose(A[:N].sum(0) + 2 * 0.95 * A[N:].sum(0), 1.0)


def test_no_anisotropy_and_a_rigid_dye():
    r = response(1.0, 0.08)
    iso = basis(r, r, 0.0, 0.0, [2.0], [0.0], 0.38, 0.9, 0.0, 0.0)           # free rotor
    assert np.allclose(iso[:N, 0], 0.9 * iso[N:, 0], atol=1e-15)
    rigid = basis(r, r, 0.0, 0.0, [2.0], [math.inf], 0.38, 0.9, 0.0, 0.0)
    ratio = rigid[:N, 0].sum() / (0.9 * rigid[N:, 0].sum())
    assert ratio == pytest.approx((1 + 2 * 0.38) / (1 - 0.38), rel=1e-12)


@pytest.mark.parametrize("bad", [dict(rh=np.ones(10)), dict(taus=[]), dict(taus=[-1.0]), dict(g=0.0)])
def test_bad_input_is_refused(bad):
    r = response(1.0, 0.08)
    kw = dict(rv=r, rh=r, sv=0.0, sh=0.0, taus=[1.0], rhos=[1.0], r0=0.4, g=1.0, l1=0.0, l2=0.0)
    kw.update(bad)
    with pytest.raises(Exception):
        bff.bayesian_polarized_basis(list(kw["rv"]), list(kw["rh"]), DT, PERIOD, kw["sv"], kw["sh"],
                                     list(kw["taus"]), list(kw["rhos"]), kw["r0"], kw["g"], kw["l1"], kw["l2"])
