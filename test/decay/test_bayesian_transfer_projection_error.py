"""The convolution error of the transfer basis, reported per distance (2026-11-12).
Written by claude-code/Opus 5.5 for tpeulen (ucfret GUI rebuild step 3: "the convolution error
(basis projection residual) reported").

**What it is.** The donor decay under FRET is not convolved exactly: each basis lifetime's decay,
shortened by the transfer rate k = (1/tau_ref)(R0/R)^6, is projected (ridge least squares) onto the
basis of response-convolved lifetimes, and the model works with the coefficients.
`bayesian_decay_transfer_projection_error(directory)` gives, for each R/R0 on the grid, the largest
fraction of such a decay's light the projection misplaces, |B x - y|_1 / |y|_1.

What makes each check fail:
* at R >> R0 the rate is ~0 and the quenched decay *is* a basis column: what is left is the bias
  of the ridge, and it must scale with the ridge strength (measured: 6.7e-5, 6.5e-6, 6.6e-7 at
  relative ridge 1e-8, 1e-10, 1e-12 -- as sqrt(lambda)); a residual against the wrong column or
  with a wrong area does not vanish with the ridge and fails;
* where quenching takes the decay below the basis' shortest lifetime (0.05 ns) but not yet onto
  the response itself (column 0), the error must stand well above that floor. It is not monotone
  in R: at R/R0 = 0.35 the quenched lifetime is ~7 ps and the decay is nearly the response, so the
  error falls again (measured 2026-11-12: 3.4e-3 at 0.35, 4.6e-3 at 0.5);
* a coarser lifetime grid (fewer lifetimes per decade) represents the decays worse: its error must
  be larger at every short distance (an error independent of the basis fails).
"""
import json
import math
import tempfile

import numpy as np
import pytest

from bayesian_cxx import run_driver

bff = pytest.importorskip("IMP.bff")
if not hasattr(bff, "bayesian_decay_transfer_projection_error"):
    pytest.skip("this IMP.bff has no bayesian_decay_transfer_projection_error", allow_module_level=True)

REL = [0.35, 0.5, 0.7, 1.0, 1.5, 30.0]


def error(per_decade=10, sigma=0.075):
    """The CBM56 axis (488 bins of 64 ps) and transfer settings; only the manifest is read."""
    m = dict(axis=dict(n=488, dt=0.064, period=31.232),
             transfer=dict(response_sigma=sigma, log10_tau_lo=math.log10(0.05), per_decade=per_decade,
                           R0=52.0, tau_ref=4.0, rel=REL, rho=[1.0], tau_a=[4.0], rho_a=[1.0]))
    d = tempfile.mkdtemp()
    with open(d + "/manifest.json", "w") as fh:
        json.dump(m, fh)
    return np.asarray(bff.bayesian_decay_transfer_projection_error(d), float)


RIDGE = r"""
#include <IMP/bff/bayesian/BayesianDecayModel.h>
#include <cstdio>
using namespace IMP::bff;
int main() {
  BayesianTransferBasisSpec spec; spec.axis = BayesianDecayAxis{488, 0.064, 488};
  const BayesianTransferBasis tb = bayesian_transfer_basis(spec);
  std::printf("[");
  const double ridges[3] = {1e-8, 1e-10, 1e-12};
  for (int i = 0; i < 3; ++i) {
    const auto P = bayesian_transfer_projector(tb.basis, ridges[i]);
    std::printf("%s%.17g", i ? "," : "", bayesian_transfer_rate_map_residuals(tb, P, {1e-10})[0]);
  }
  std::printf("]\n");
}
"""


def test_without_transfer_only_the_ridge_bias_is_left():
    e = error()
    assert e.shape == (len(REL),) and np.all(e >= 0)
    assert e[-1] < 1e-4, e                      # R = 30 R0: k = 3e-10 / ns
    floor = run_driver(RIDGE)
    print({"ridge 1e-8, 1e-10, 1e-12": floor})
    assert math.isclose(floor[0], e[-1], rel_tol=1e-3)
    assert floor[1] < floor[0] / 5 and floor[2] < floor[1] / 3


def test_the_error_stands_above_the_floor_where_quenching_leaves_the_basis():
    e = error()
    assert max(e[:3]) > 30 * e[-1], e


def test_a_coarser_basis_has_a_larger_error():
    fine, coarse = error(10), error(5)
    print({"fine": fine.tolist(), "coarse": coarse.tolist()})
    assert np.all(coarse[:3] > fine[:3]), (fine, coarse)


def test_a_manifest_without_a_transfer_block_is_refused():
    d = tempfile.mkdtemp()
    with open(d + "/manifest.json", "w") as fh:
        json.dump(dict(axis=dict(n=10, dt=0.1, period=1.0)), fh)
    with pytest.raises(Exception, match="transfer"):
        bff.bayesian_decay_transfer_projection_error(d)
