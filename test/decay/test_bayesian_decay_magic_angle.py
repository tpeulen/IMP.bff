"""Magic-angle parts (`pol` 2) in the Bayesian decay model.

At the magic angle the anisotropy term of a decay vanishes and no g factor
applies: the channel weight of `PhotophysicsPolarisation.h` is 0. A part with
`pol` 2 must therefore give

* exactly the amplitudes of the same part read as VV with l1 = 2/3 (where the
  VV weight 2 - 3 l1 is zero), on every channel of the synthetic experiment;
* amplitudes that do not move when g, l1, l2 or the rotational spectrum move,
  while the VV and VH parts do move (the negative control: the comparison can
  see a dependence);
* analytic amplitude and count Jacobians equal to central differences on every
  column, as for VV/VH parts (test_bayesian_decay_model.py).

A `pol` outside 0, 1, 2 is refused on load.

Written 2026-12-17 (ucfret: LiF eTCSPC, magic-angle detection; owner request
"magic angle is common, so code should always be able to work with magic angle").
"""

import json
import os
import tempfile

import pytest

from bayesian_cxx import run_driver
import bayesian_decay_synthetic as syn

DRIVER = r"""
#include <IMP/bff/bayesian/BayesianDecayModel.h>
#include <cstdio>
using namespace IMP::bff;

static double maxrel(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0, p = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { d = std::max(d, std::fabs(a[i] - b[i])); p = std::max(p, std::fabs(a[i])); }
  return p > 0 ? d / p : d;
}

int main(int argc, char** argv) {
  const std::string dir = argv[1];
  BayesianDecayExperiment ex;
  bayesian_decay_experiment_load(dir, ex);
  const std::size_t dim = ex.dim;
  std::vector<double> th(dim);
  std::ifstream(dir + "/theta.bin", std::ios::binary).read(reinterpret_cast<char*>(th.data()), std::streamsize(dim * sizeof(double)));
  const BayesianDecayTensors E(ex);
  BayesianDecayValues v = bayesian_decay_unpack(ex, th);

  BayesianDecayExperiment ma = ex, vv = ex;
  for (auto& p : ma.parts) p.pol = 2;
  for (auto& p : vv.parts) p.pol = 0;
  const std::vector<double> a_ma = bayesian_decay_amplitudes(ma, E, v);
  BayesianDecayValues v23 = v; v23["l1"] = {2.0 / 3.0};
  const std::vector<double> a_vv23 = bayesian_decay_amplitudes(vv, E, v23);
  const double vs_vv_two_thirds = maxrel(a_ma, a_vv23);

  // dependence on g, l1, l2 and the rotational spectrum: none for magic, some for VV/VH
  BayesianDecayValues w = v;
  w["l1"] = {0.2}; w["l2"] = {0.3}; w["g"] = {v.at("g")[0] * 1.3};
  for (auto& x : w.at("w_rho")) x = 1.0 / double(w.at("w_rho").size());
  const double ma_moves = maxrel(a_ma, bayesian_decay_amplitudes(ma, E, w));
  const double vvvh_moves = maxrel(bayesian_decay_amplitudes(ex, E, v), bayesian_decay_amplitudes(ex, E, w));

  // Jacobians of the magic-angle experiment against central differences
  const std::vector<double> Ja = bayesian_decay_amplitude_jacobian(ma, E, v);
  std::vector<double> Jc;
  const std::vector<double> lam = bayesian_decay_expected_counts(ma, E, v, &Jc, &Ja, &a_ma);
  const std::size_t na = a_ma.size(), nc = lam.size();
  double worst_a = 0, worst_c = 0;
  for (std::size_t c = 0; c < dim; ++c) {
    double ea = 1e300, ec = 1e300, pcmax = 0;
    for (double h : {1e-3, 1e-4, 1e-5, 1e-6}) {
      std::vector<double> tp = th, tm = th; tp[c] += h; tm[c] -= h;
      const auto vp = bayesian_decay_unpack(ma, tp), vm = bayesian_decay_unpack(ma, tm);
      const auto ap = bayesian_decay_amplitudes(ma, E, vp), am = bayesian_decay_amplitudes(ma, E, vm);
      const auto lp = bayesian_decay_expected_counts(ma, E, vp), lm = bayesian_decay_expected_counts(ma, E, vm);
      double pa = 0, da = 0, pc = 0, dc = 0;
      for (std::size_t r = 0; r < na; ++r) { const double fd = (ap[r] - am[r]) / (2 * h); pa = std::max(pa, std::fabs(fd)); da = std::max(da, std::fabs(fd - Ja[r * dim + c])); }
      for (std::size_t r = 0; r < nc; ++r) { const double fd = (lp[r] - lm[r]) / (2 * h); pc = std::max(pc, std::fabs(fd)); dc = std::max(dc, std::fabs(fd - Jc[r * dim + c])); }
      ea = std::min(ea, pa > 0 ? da / pa : da);
      if (pc > 0) ec = std::min(ec, dc / pc);
      pcmax = std::max(pcmax, pc);
    }
    worst_a = std::max(worst_a, ea);
    if (pcmax > 0) worst_c = std::max(worst_c, ec);
  }
  std::printf("{\"vs_vv_two_thirds\": %.6e, \"magic_moves\": %.6e, \"vv_vh_moves\": %.6e,"
              " \"amplitude_jacobian\": %.6e, \"count_jacobian\": %.6e}\n",
              vs_vv_two_thirds, ma_moves, vvvh_moves, worst_a, worst_c);
  return 0;
}
"""

LOAD_ONLY = r"""
#include <IMP/bff/bayesian/BayesianDecayModel.h>
#include <cstdio>
using namespace IMP::bff;
int main(int argc, char** argv) {
  BayesianDecayExperiment ex;
  try { bayesian_decay_experiment_load(argv[1], ex); std::printf("{\"refused\": false}\n"); }
  catch (const std::exception& e) { std::printf("{\"refused\": true}\n"); }
  return 0;
}
"""


@pytest.fixture(scope="module")
def result():
    tmp = tempfile.mkdtemp()
    syn.write(tmp)
    return run_driver(DRIVER, args=[tmp])


def test_magic_angle_is_vv_at_l1_two_thirds(result):
    assert result["vs_vv_two_thirds"] < 1e-12, result


def test_magic_angle_ignores_g_l1_l2_and_rotation(result):
    assert result["magic_moves"] < 1e-12, result
    # negative control: the same change moves the polarised parts
    assert result["vv_vh_moves"] > 1e-3, result


def test_magic_angle_jacobians_are_the_derivatives(result):
    assert result["amplitude_jacobian"] < 1e-6, result
    assert result["count_jacobian"] < 1e-6, result


def test_an_unknown_polarisation_is_refused():
    tmp = tempfile.mkdtemp()
    syn.write(tmp)
    path = os.path.join(tmp, "manifest.json")
    m = json.load(open(path))
    m["parts"][0]["pol"] = 3
    json.dump(m, open(path, "w"))
    assert run_driver(LOAD_ONLY, args=[tmp])["refused"], "pol 3 was accepted"
