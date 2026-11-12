"""Linked variables in `inference_fitting`, `inference_covariance`, `inference_hessian` and
`inference_laplace_evidence`: `linked[k]` takes the value of `linked_to[k]`.

Toy graph with a closed form: a and b, each measured once (Gaussian, means m_a, m_b, sds s_a, s_b),
plus a third free variable c. Linked, a and b are one value whose mode is the precision-weighted
mean and whose variance is 1 / (1/s_a^2 + 1/s_b^2); unlinked, each stays at its own measurement.
"""
import math

import numpy as np
import pytest

bff = pytest.importorskip("IMP.bff")
if not hasattr(bff, "inference_fitting"):
    pytest.skip("this IMP.bff has no inference_fitting", allow_module_level=True)


class Gauss(bff.InferenceFactorScore):
    def __init__(self, m, s):
        super().__init__("gauss")
        self.m, self.s = m, s

    def eval(self, x, derivatives):
        r = (x[0] - self.m) / self.s
        lp = -0.5 * r * r - math.log(self.s) - 0.5 * math.log(2 * math.pi)
        return np.array([lp, -r / self.s, 1 / self.s ** 2]) if derivatives else np.array([lp])


MA, SA, MB, SB, MC, SC = 1.0, 0.5, 2.0, 1.0, -3.0, 2.0


def graph():
    g = bff.InferenceFactorGraph()
    scores = []
    for i, (name, m, s) in enumerate((("a", MA, SA), ("b", MB, SB), ("c", MC, SC))):
        g.add_variable(name, name, i)
        g.add_factor("y_" + name, bff.INFERENCE_FACTOR_LIKELIHOOD, [name])
        scores.append(Gauss(m, s))
        g.set_factor_score("y_" + name, scores[-1])
    return g, scores


def test_linked_variables_fit_to_the_precision_weighted_mean():
    g, keep = graph()
    f = bff.inference_fitting(g, [0.0, 5.0, 0.0], 100, 1e-12, 1.0, [], ["b"], ["a"])
    pa, pb = 1 / SA ** 2, 1 / SB ** 2
    mode = (pa * MA + pb * MB) / (pa + pb)
    assert f.converged and abs(f.theta[0] - mode) < 1e-10 and f.theta[1] == f.theta[0]
    assert abs(f.theta[2] - MC) < 1e-10
    assert list(f.linked) == ["b"] and list(f.linked_to) == ["a"]
    cov = np.asarray(bff.inference_covariance(g, list(f.theta), [], False, ["b"], ["a"])).reshape(2, 2)
    assert abs(cov[0, 0] - 1 / (pa + pb)) < 1e-12 and abs(cov[1, 1] - SC ** 2) < 1e-12
    H = np.asarray(bff.inference_hessian(g, list(f.theta), [], 1e-5, ["b"], ["a"])).reshape(2, 2)
    assert np.allclose(H, np.linalg.inv(cov), rtol=1e-6)
    # Laplace evidence of the linked model: integral of N(x; MA, SA) N(x; MB, SB) N(c; MC, SC)
    exact = -0.5 * math.log(2 * math.pi * (SA ** 2 + SB ** 2)) - 0.5 * (MA - MB) ** 2 / (SA ** 2 + SB ** 2)
    ev = bff.inference_laplace_evidence(g, list(f.theta), [], False, ["b"], ["a"])
    assert abs(ev - exact) < 1e-10 and abs(f.laplace_evidence - exact) < 1e-10


def test_without_links_the_fit_is_unchanged():
    g, keep = graph()
    plain = bff.inference_fitting(g, [0.0, 5.0, 0.0], 100, 1e-12)
    empty = bff.inference_fitting(g, [0.0, 5.0, 0.0], 100, 1e-12, 1.0, [], [], [])
    assert list(plain.theta) == list(empty.theta) and plain.laplace_evidence == empty.laplace_evidence
    assert abs(plain.theta[0] - MA) < 1e-10 and abs(plain.theta[1] - MB) < 1e-10


def test_a_follower_of_a_held_leader_is_held_at_its_value():
    g, keep = graph()
    f = bff.inference_fitting(g, [0.7, 5.0, 0.0], 100, 1e-12, 1.0, ["a"], ["b"], ["a"])
    assert f.theta[0] == 0.7 and f.theta[1] == 0.7 and abs(f.theta[2] - MC) < 1e-10


@pytest.mark.parametrize("fixed,linked,to,why", [
    ([], ["b"], ["b"], "itself"),
    ([], ["b", "b"], ["a", "c"], "twice"),
    ([], ["b", "c"], ["a", "b"], "itself linked"),
    (["b"], ["b"], ["a"], "held fixed and linked"),
    ([], ["b"], ["z"], "no variable"),
    ([], ["b"], [], "differ in length"),
])
def test_bad_links_are_refused(fixed, linked, to, why):
    g, keep = graph()
    with pytest.raises(Exception, match=why):
        bff.inference_fitting(g, [0.0, 0.0, 0.0], 10, 1e-8, 1.0, fixed, linked, to)
