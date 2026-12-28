"""Polymer chain distributions, and the linker convolution that used to raise.

``worm_like_chain_linker`` had **no test**, which is why it went on raising
``TypingError`` for a whole commit: it was numba-jitted and called
``normal_distribution``, which had become a C++ delegation numba cannot type.
The C++ port fixed it, and this file is what stops it recurring silently.
"""

import math

import numpy as np
import pytest

import IMP.bff
from IMP.bff import (
    distance_between_gaussian, gaussian_chain, gaussian_chain_ree, i0,
    i0_array, ising_chain, saw_nu, worm_like_chain, worm_like_chain_linker,
)

R = np.linspace(0.5, 120.0, 241)


def test_ideal_chain_scales_as_sqrt_n():
    assert gaussian_chain_ree(3.8, 20) == pytest.approx(3.8 * np.sqrt(20))
    assert gaussian_chain_ree(3.8, 80) == pytest.approx(2.0 * gaussian_chain_ree(3.8, 20))


def test_ideal_chain_peaks_near_the_rms_extension():
    ree = gaussian_chain_ree(3.8, 20)
    pdf = gaussian_chain(R, 3.8, 20)
    assert pdf.min() >= 0.0
    peak = R[int(np.argmax(pdf))]
    assert 0.5 * ree < peak < 1.5 * ree


def test_a_worm_like_chain_cannot_exceed_its_contour():
    pdf = worm_like_chain(R, 0.4, chain_length=60.0)
    assert np.all(pdf[R >= 60.0] == 0.0)
    assert pdf[R < 60.0].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("kappa", [0.05, 0.125, 0.4, 2.0])
def test_it_is_a_distribution_on_both_sides_of_the_branch(kappa):
    """The closed form branches at kappa = 0.125; both branches must behave."""
    pdf = worm_like_chain(R, kappa)
    assert np.all(np.isfinite(pdf)) and pdf.min() >= 0.0
    assert pdf.sum() == pytest.approx(1.0)


KAPPAS = [0.05, 0.08, 0.12, 0.13, 0.2, 0.3, 0.5, 1.0]
FINE = (np.arange(4000) + 0.5) / 4000


def exact_rms(kappa):
    """Kratky and Porod (1949): <R^2> = 2 lp L (1 - lp/L (1 - exp(-L/lp))), here for L = 1."""
    return math.sqrt(2.0 * kappa * (1.0 - kappa * (1.0 - math.exp(-1.0 / kappa))))


def rms(r, weight):
    return math.sqrt(np.sum(weight * r ** 2) / np.sum(weight))


def simulated_chains(kappa, count=20000, seed=4):
    """End-to-end vectors of worm-like chains of contour length 1.

    The tangent turns by von Mises-Fisher steps whose mean cosine is the
    chain's own, exp(-ds/lp).
    """
    rng = np.random.default_rng(seed)
    steps = int(max(100, 10 / kappa))
    ds = 1.0 / steps
    focus = kappa / ds
    for _ in range(50):  # coth(focus) - 1/focus = exp(-ds/lp)
        focus = 1.0 / (1.0 / np.tanh(focus) - np.exp(-ds / kappa))
    tangent = rng.normal(size=(count, 3))
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    ends = np.zeros((count, 3))
    for _ in range(steps):
        ends += 0.5 * ds * tangent
        u = rng.random(count)
        cosine = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * focus)) / focus
        side = rng.normal(size=(count, 3))
        side -= tangent * np.sum(side * tangent, axis=1)[:, None]
        side /= np.linalg.norm(side, axis=1)[:, None]
        tangent = cosine[:, None] * tangent + np.sqrt(np.maximum(1.0 - cosine ** 2, 0.0))[:, None] * side
        ends += 0.5 * ds * tangent
    return ends


def histogram_distance(samples, r, weight, stop, bins=30):
    """Half the summed difference of two normalised histograms: 0 equal, 1 disjoint."""
    a = np.histogram(samples, bins, (0.0, stop))[0] / len(samples)
    b = np.histogram(r, bins, (0.0, stop), weights=weight)[0]
    return 0.5 * np.abs(a - b / b.sum()).sum()


@pytest.mark.parametrize("kappa", KAPPAS)
def test_the_mean_square_distance_is_the_exact_one(kappa):
    """Within 2 %. The formula's r^4 term once had the wrong sign: 9 to 17 % short."""
    weight = worm_like_chain(FINE, kappa, 1.0)
    assert rms(FINE, weight) == pytest.approx(exact_rms(kappa), rel=0.02)


@pytest.mark.parametrize("kappa", KAPPAS)
def test_the_distances_are_those_of_simulated_chains(kappa):
    distances = np.linalg.norm(simulated_chains(kappa), axis=1)
    assert rms(distances, np.ones_like(distances)) == pytest.approx(exact_rms(kappa), rel=0.01)
    weight = worm_like_chain(FINE, kappa, 1.0)
    assert histogram_distance(distances, FINE, weight, 1.0) < 0.035


def test_the_branch_at_an_eighth_is_nearly_continuous():
    """d is 1 below and 0.92 above; it was kappa + 1 = 1.125 below."""
    below, above = (rms(FINE, worm_like_chain(FINE, k, 1.0)) for k in (0.12499, 0.12501))
    assert below / above == pytest.approx(1.0, abs=0.006)


@pytest.mark.parametrize("kappa", [50.0, 500.0, 5000.0])
def test_a_stiff_chain_does_not_overflow_and_stretches_out(kappa):
    """I0 of the chain's argument overflows a double long before the density
    does: a stiff chain once raised from boost mid-fit. The density is formed
    in log space, so it stays finite, normalised and peaked at the contour."""
    r = np.linspace(0.5, 99.5, 200)
    pdf = np.asarray(worm_like_chain(r, kappa, chain_length=100.0))
    assert np.all(np.isfinite(pdf)) and pdf.min() >= 0.0
    assert pdf.sum() == pytest.approx(1.0)
    assert r[int(np.argmax(pdf))] > 95.0


def test_the_linker_convolution_runs_and_broadens():
    """The regression: this raised TypingError and nothing noticed."""
    bare = worm_like_chain(R, 0.4)
    broad = worm_like_chain_linker(R, 0.4, sigma=6.0)
    assert np.all(np.isfinite(broad))
    assert broad.sum() == pytest.approx(1.0)
    sd = lambda p: np.sqrt(np.sum(p * (R - np.sum(p * R)) ** 2))
    assert sd(broad) > sd(bare), "linker broadening must widen the distribution"


LENGTH, WIDTH = 100.0, 6.0
AXES = {"linear": np.linspace(0.5, 150.0, 300), "log": np.geomspace(1.0, 150.0, 300)}


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("kappa", [0.05, 0.12, 0.3, 1.0])
def test_the_linkers_add_a_random_vector_in_three_dimensions(kappa, axis):
    """Against simulated chains with a Gaussian vector added to each end-to-end vector.

    Until 2026-12-28 the *density per volume* was broadened, and an earlier
    version of this test did the same and agreed with it.
    """
    r = AXES[axis]
    step = np.gradient(r)
    ends = LENGTH * simulated_chains(kappa)
    ends += np.random.default_rng(8).normal(scale=WIDTH, size=ends.shape)
    distances = np.linalg.norm(ends, axis=1)

    density = np.asarray(worm_like_chain_linker(r, kappa, LENGTH, WIDTH))
    assert histogram_distance(distances, r, density * step, 150.0) < 0.05
    expected = math.sqrt((LENGTH * exact_rms(kappa)) ** 2 + 3.0 * WIDTH ** 2)
    assert rms(distances, np.ones_like(distances)) == pytest.approx(expected, rel=0.01)
    assert rms(r, density * step) == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("axis", AXES)
def test_the_linker_converges_to_the_bare_chain(axis):
    r = AXES[axis]
    bare = np.asarray(worm_like_chain(r, 0.3, LENGTH))
    difference = [np.abs(np.asarray(worm_like_chain_linker(r, 0.3, LENGTH, width)) - bare).sum()
                  for width in (3.0, 1.0, 0.1, 1e-3, 0.0)]
    assert difference == sorted(difference, reverse=True)
    assert difference[2] < 1e-2 and difference[3] < 1e-9 and difference[4] == 0.0


@pytest.mark.parametrize("mode", ["worm_like_chain", "worm_like_chain_linker"])
@pytest.mark.parametrize("persistence_length", [5.0, 12.0, 30.0, 80.0])
def test_the_node_gives_the_fret_models_distances(mode, persistence_length):
    """The FRET models read the weights as weights of distances: their rms is the chain's.

    With 100 A and 30 A the density per volume that the node once gave had an rms
    of 39.5 A instead of 65.3 A, and a FRET efficiency of 0.77 instead of 0.31 at R0 = 52 A.
    """
    node = IMP.bff.PolymerDistances("p")
    node.set_mode(mode)
    node.set_axis_array(np.ascontiguousarray(AXES["linear"]))
    node.add_output_port("p", IMP.bff.GraphPort([0.0], False, True))
    for name, value in (("chain_length", LENGTH), ("persistence_length", persistence_length), ("sigma_linker", WIDTH)):
        node.get_input_port(name).value = value
    node.update()
    weight, r = np.asarray(node.get_output_port("p").value).reshape(-1, 2).T
    assert weight.sum() == pytest.approx(1.0)
    square = (LENGTH * exact_rms(persistence_length / LENGTH)) ** 2
    if mode == "worm_like_chain_linker":
        square += 3.0 * WIDTH ** 2
    assert rms(r, weight) == pytest.approx(math.sqrt(square), rel=0.02)


# --- the Ising two-state chain -------------------------------------------
#
# Ported from `chisurf.core.math.functions.rdf.ising_chain` because it was the
# single largest piece of model compute ChiSurf still ran in the interpreter:
# 55 ms a curve, 0.6 s per LM iteration at its ten free parameters, which is
# more than half of everything `test/minimizer/bench_models.py` measures as
# movable. The transfer-matrix product is the whole cost and it is a Python
# loop numpy cannot vectorise -- ~80k iterations of 2x2 arithmetic.

ISING_R = np.linspace(1.0, 200.0, 96)


def test_the_ising_chain_is_a_normalised_distribution():
    pr = ising_chain(ISING_R, 40, 4.0, 8.0)
    assert np.all(np.isfinite(pr)) and pr.min() >= 0.0
    assert np.trapezoid(pr, ISING_R) == pytest.approx(1.0)


def test_one_bond_length_reduces_to_the_ideal_chain():
    """b_S = b_U removes the two states, so the Ising chain *is* Gaussian.

    The reduction is the cheapest check that the transfer matrix is being
    contracted correctly: with one bond variance the Ising weights cancel out
    of the ratio phi(k)/phi(0) entirely, whatever J and h are.
    """
    pr = ising_chain(ISING_R, 40, 6.0, 6.0, coupling=1.5, field=0.3)
    ideal = gaussian_chain(ISING_R, 6.0, 40)
    ideal = ideal / np.trapezoid(ideal, ISING_R)
    assert np.max(np.abs(pr - ideal)) < 2e-3


def test_the_ising_weights_drop_out_when_the_bonds_are_equal():
    """Same reduction, stated as an invariance: J and h cannot matter."""
    a = ising_chain(ISING_R, 30, 5.0, 5.0, coupling=0.2, field=-2.0)
    b = ising_chain(ISING_R, 30, 5.0, 5.0, coupling=4.0, field=3.0)
    assert np.max(np.abs(a - b)) < 1e-12


@pytest.mark.parametrize("field,expected", [(-6.0, 9.0), (6.0, 3.0)])
def test_the_field_drives_the_chain_to_one_state(field, expected):
    """h biases towards structured, so a large |h| picks out one bond length.

    Written as the *mean* extension rather than as a curve comparison: the
    two limits are the two ideal chains, and which one it lands on is the
    sign convention this kernel has to get right.
    """
    pr = ising_chain(ISING_R, 40, 3.0, 9.0, coupling=0.0, field=field)
    mean = np.trapezoid(pr * ISING_R, ISING_R)
    reference = gaussian_chain(ISING_R, expected, 40)
    reference = reference / np.trapezoid(reference, ISING_R)
    assert mean == pytest.approx(
        np.trapezoid(reference * ISING_R, ISING_R), rel=0.02)


def test_a_degenerate_chain_is_zero_rather_than_a_nan():
    assert np.all(ising_chain(ISING_R, 0, 4.0, 8.0) == 0.0)
    assert np.all(np.isfinite(ising_chain(ISING_R, 1, 4.0, 8.0)))


def test_a_long_strongly_coupled_chain_stays_finite():
    """The transfer product is formed unscaled, so overflow is possible.

    `include/fret/PolymerChain.h` says why it is not rescaled -- a per-k rescaling
    would change the ratio it is used in. What this pins is the consequence:
    an overflowed phi must leave zeros behind, never a NaN that propagates
    into the FRET rate spectrum downstream.
    """
    pr = ising_chain(ISING_R, 400, 4.0, 8.0, coupling=8.0, field=2.0)
    assert np.all(np.isfinite(pr)) and pr.min() >= 0.0


# --- I0, and the worm-like chain that was computing exp instead ------------
#
# `worm_like_chain` multiplied by `exp(x)` where the Becker-Rosa-Everaers form
# has `I0(x)`, from the original transcription until 2026-09-02. Nothing but
# this file called it -- ChiSurf ran its own Python copy -- so the error was
# latent, and it would have gone live the moment that copy was forwarded here,
# which is exactly the change that found it.


def test_i0_is_even_which_is_the_whole_point():
    """I0(-x) = I0(x). exp(-x) does not, and that was the bug."""
    for x in (0.5, 3.0, 3.75, 8.0, 25.0):
        assert i0(-x) == pytest.approx(i0(x), rel=1e-15)


def test_i0_matches_its_series_on_both_sides_of_the_branch():
    """The polynomial branches at |x| = 3.75; check against the I0 series.

    The tolerance is 3e-4, not machine precision, and that is the honest
    number: this is the Abramowitz & Stegun polynomial, kept deliberately
    inexact so that fitted distributions do not move (see `SpecialFunctions.h`).
    What the test is for is a transcription slip, which moves it by far more.
    """
    for x in (0.1, 1.0, 3.7, 3.8, 6.0):
        series = sum((x / 2.0) ** (2 * k) / float(math.factorial(k)) ** 2
                     for k in range(80))
        assert i0(x) == pytest.approx(series, rel=3e-4)


def test_i0_array_agrees_with_the_scalar():
    x = np.linspace(-20.0, 20.0, 101)
    assert np.allclose(i0_array(x), [i0(v) for v in x], rtol=0, atol=0)


def test_gamma_q_array_agrees_with_the_scalar():
    import IMP.bff as bff
    x = np.concatenate(([-1.0, 0.0], np.linspace(1e-3, 60.0, 200)))
    for a in (0.5, 1.0, 2.5, 7.0):
        got = bff.gamma_q_array(a, x)
        assert got.shape == x.shape
        assert got[0] == 1.0 and got[1] == 1.0  # no misfit: weight one
        assert np.array_equal(got[2:], [bff.gamma_q(a, v) for v in x[2:]])


def test_the_worm_like_chain_extends_as_it_stiffens():
    """The regression, stated as physics rather than as a number.

    <R^2>/L^2 must RISE with kappa = lp/L -- a stiffer chain is a more extended
    one, and Kratky-Porod gives the exact value. With `exp` in place of `I0`
    this sequence fell instead: 0.070, 0.026, 0.007 against an exact
    0.095, 0.736, 0.852. Any future transcription slip in that factor moves the
    trend, so the trend is what is pinned.
    """
    r = np.linspace(1e-6, 1.0 - 1e-9, 20001)
    moments = []
    for kappa in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        pdf = worm_like_chain(r, kappa, 1.0)
        moments.append(float(np.sum(pdf * r * r) / np.sum(pdf)))
    assert np.all(np.diff(moments) > 0.0), moments
    # and it must stay in the right neighbourhood of the exact result
    for kappa, got in zip((0.05, 0.1, 0.25, 0.5, 1.0, 2.0), moments):
        exact = 2 * kappa - 2 * kappa ** 2 * (1 - np.exp(-1.0 / kappa))
        assert 0.5 * exact < got < 1.2 * exact


def test_the_contour_cut_is_a_prefix_not_a_mask():
    """The reference `break`s at the first r >= L, so the tail stays zero.

    On an unsorted axis a prefix and a mask are different functions, and
    nothing requires the axis to be sorted. A short distance placed *after* a
    long one must therefore still be zero.
    """
    axis = np.array([10.0, 20.0, 70.0, 30.0, 40.0])
    pdf = worm_like_chain(axis, 0.4, 60.0, False)
    assert pdf[0] > 0.0 and pdf[1] > 0.0
    assert pdf[2] == 0.0                      # reaches the contour length
    assert pdf[3] == 0.0 and pdf[4] == 0.0    # after it, though both are short


# --- the self-avoiding walk ------------------------------------------------


def test_saw_nu_reduces_to_the_ideal_chain():
    """nu = 0.5 with gamma_exp = 1 is the Gaussian chain, by construction."""
    axis = np.linspace(0.5, 200.0, 400)
    r_rms = gaussian_chain_ree(3.8, 40)
    saw = saw_nu(axis, r_rms, 0.5, 1.0)
    ideal = gaussian_chain(axis, 3.8, 40)
    saw = saw / np.trapezoid(saw, axis)
    ideal = ideal / np.trapezoid(ideal, axis)
    assert np.max(np.abs(saw - ideal)) < 1e-3


@pytest.mark.parametrize("nu", [0.33, 0.5, 0.588, 0.75])
def test_saw_nu_hits_the_rms_distance_it_was_given(nu):
    """r0 is fixed so that sqrt(<r^2>) = r_rms; that is the whole scaling."""
    axis = np.linspace(1e-3, 600.0, 60001)
    pdf = saw_nu(axis, 50.0, nu)
    assert np.all(np.isfinite(pdf)) and pdf.min() >= 0.0
    rms = np.sqrt(np.trapezoid(pdf * axis ** 2, axis)
                  / np.trapezoid(pdf, axis))
    assert rms == pytest.approx(50.0, rel=1e-3)


def test_saw_nu_rejects_an_impossible_exponent():
    axis = np.linspace(1.0, 100.0, 50)
    assert np.all(saw_nu(axis, 50.0, 0.0) == 0.0)
    assert np.all(saw_nu(axis, 50.0, 1.0) == 0.0)
    assert np.all(saw_nu(axis, -1.0, 0.588) == 0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
