"""Pile-up after Coates (1968): the pulses that are left before a channel.

A detector that registers one photon per excitation pulse sees channel `k`
only in the pulses that had no photon in the channels `0 ... k-1`. With the
mean photon number `mu_k` per pulse and channel, and `N` pulses, the expected
count is

    d_k = N exp(-(mu_0 + ... + mu_(k-1))) (1 - exp(-mu_k))

Coates' correction divides `d_k` by the pulses that are left before channel
`k`, `N - (d_0 + ... + d_(k-1))`. For these counts this gives `mu_k` back
exactly. `add_pile_up_to_model_ad` applies the same relation to a model: a
model that is proportional to `mu_k` must come out proportional to `d_k`.

The check needs no second implementation: both sides are closed forms.
"""

import pytest

from bayesian_cxx import run_driver

DRIVER = r"""
#include <IMP/bff/internal/DecayConvolution.h>
#include <cmath>
#include <cstdio>
#include <vector>

// largest relative deviation of out[k] / d[k] from its mean over the channels
static double spread(const std::vector<double>& out, const std::vector<double>& d) {
  double mean = 0; for (std::size_t k = 0; k < d.size(); ++k) mean += out[k] / d[k];
  mean /= double(d.size());
  double m = 0; for (std::size_t k = 0; k < d.size(); ++k) m = std::max(m, std::fabs(out[k] / d[k] / mean - 1.0));
  return m;
}

static double run(double photons_per_pulse, int n) {
  const double rate_mhz = 20.0, n_pulses = 2.0e8;
  // mean photon number per pulse and channel: a decay of 4 ns in 25 ns
  std::vector<double> mu(n); double s = 0;
  for (int k = 0; k < n; ++k) { mu[k] = std::exp(-(25.0 * k / n) / 4.0); s += mu[k]; }
  for (double& x : mu) x *= photons_per_pulse / s;
  // expected counts of a detector that takes the first photon of a pulse
  std::vector<double> d(n); double before = 0;
  for (int k = 0; k < n; ++k) { d[k] = n_pulses * std::exp(-before) * -std::expm1(-mu[k]); before += mu[k]; }
  std::vector<double> model = mu;
  add_pile_up_to_model_ad<double>(model.data(), n, d.data(), n, rate_mhz, 0.0,
                                  n_pulses / (rate_mhz * 1e6), 0, -1);
  return spread(model, d);
}

int main() {
  std::printf("{\"strong\": %.6e, \"usual\": %.6e, \"coarse\": %.6e}\n",
              run(0.2, 256), run(0.01, 1024), run(0.2, 16));
  return 0;
}
"""


# The function computes -log(1 - p). For a small probability p this keeps about
# 1e-16 / p digits, so the shape is exact to 1e-7 here and not to 1e-15.
TOLERANCE = 1e-7


@pytest.fixture(scope="module")
def result():
    return run_driver(DRIVER)


def test_a_model_of_the_photon_numbers_gives_the_piled_up_counts(result):
    """0.2 photons per pulse in 256 channels: the shape is exact."""
    assert result["strong"] < TOLERANCE, result


def test_usual_count_rate(result):
    """1 photon in 100 pulses, 1024 channels."""
    assert result["usual"] < TOLERANCE, result


def test_few_channels(result):
    """16 channels hold many photons each: here the channel's own photons
    count most if they are taken off the pulses by mistake."""
    assert result["coarse"] < TOLERANCE, result
