"""minimize_scalar_bounded is scipy's bounded minimize_scalar, to rounding (FMA allowed)."""
import numpy as np
import pytest

import IMP.bff as bff

scipy_optimize = pytest.importorskip("scipy.optimize")


class _F(bff.MinimizeObjective):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def evaluate(self, x):
        return float(self.fn(x[0]))


CASES = [
    (lambda x: (x - 0.3) ** 2, -0.5, 0.5, 1e-5),
    (lambda x: np.cos(3 * x) + 0.1 * x, -2.0, 2.0, 2e-3),
    (lambda x: abs(x - 0.123), -0.5, 0.5, 2e-3),
    (lambda x: x, 0.0, 1.0, 1e-5),  # the minimum on a bound
    (lambda x: np.exp(-x) * x**2 - np.sin(x), 0.5, 10.0, 1e-8),
]


@pytest.mark.parametrize("fn,a,b,xatol", CASES)
def test_matches_scipy_step_for_step(fn, a, b, xatol):
    r = bff.minimize_scalar_bounded(_F(fn), a, b, xatol)
    s = scipy_optimize.minimize_scalar(
        fn, bounds=(a, b), method="bounded", options={"xatol": xatol}
    )
    assert r.x[0] == pytest.approx(s.x, abs=xatol)
    assert r.fun == pytest.approx(s.fun, rel=1e-9, abs=1e-12)
    assert abs(r.nfev - s.nfev) <= 2
    assert (r.status, r.success) == (s.status, s.success)
    assert r.message == s.message


def test_evaluation_limit_reports_status_1():
    fn = lambda x: np.exp(-x) * x**2 - np.sin(x)  # noqa: E731
    r = bff.minimize_scalar_bounded(_F(fn), 0.5, 10.0, 1e-5, 5)
    s = scipy_optimize.minimize_scalar(
        fn, bounds=(0.5, 10.0), method="bounded", options={"maxiter": 5}
    )
    assert r.x[0] == pytest.approx(s.x, rel=1e-9)
    assert (r.nfev, r.status, r.success) == (s.nfev, s.status, s.success)
    assert r.status == 1 and not r.success


def test_inverted_bounds_raise_value_error():
    with pytest.raises(ValueError, match="lower bound"):
        bff.minimize_scalar_bounded(_F(lambda x: x * x), 1.0, 0.0)
