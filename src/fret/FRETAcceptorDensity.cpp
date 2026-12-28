/**
 * \file FRETAcceptorDensity.cpp
 * \brief A donor quenched by acceptors at a density rather than at a distance.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/fret/FRETAcceptorDensity.h>
#include <IMP/bff/internal/ChannelAverage.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

IMPBFF_BEGIN_NAMESPACE

namespace {
int checked_dimension(int dimension) {
  if (dimension < 1 || dimension > 3) {
    throw std::domain_error("acceptor density: dimension must be 1, 2 or 3, got " +
                            std::to_string(dimension));
  }
  return dimension;
}

//! x^(d/6)
double sixth_power(double x, int d) {
  if (d == 3) return std::sqrt(x);
  return d == 2 ? std::cbrt(x) : std::cbrt(std::sqrt(x));
}
}  // namespace

double acceptor_characteristic_density(double forster_radius, int dimension) {
  const int d = checked_dimension(dimension);
  if (!(forster_radius > 0.0)) {
    throw std::domain_error("acceptor_characteristic_density: R0 must be positive");
  }
  const double r0 = forster_radius;
  if (d == 3) return 1.0 / (4.0 / 3.0 * M_PI * r0 * r0 * r0);
  if (d == 2) return 1.0 / (M_PI * r0 * r0);
  return 1.0 / (2.0 * r0);
}

double acceptor_reduced_density(double c_over_c0, int dimension) {
  const int d = checked_dimension(dimension);
  if (c_over_c0 < 0.0) {
    throw std::domain_error("acceptor_reduced_density: C/C0 must be non-negative");
  }
  return 0.5 * std::tgamma(1.0 - d / 6.0) * c_over_c0;
}

std::vector<double> acceptor_quenching_factor(const std::vector<double>& time, double tau0,
                                              double c_over_c0, int dimension) {
  const int d = checked_dimension(dimension);
  if (!(tau0 > 0.0)) throw std::domain_error("acceptor_quenching_factor: tau0 must be positive");
  const double eta = acceptor_reduced_density(c_over_c0, d);
  std::vector<double> out(time.size());
  for (std::size_t i = 0; i < time.size(); ++i) {
    if (time[i] < 0.0) {
      throw std::domain_error("acceptor_quenching_factor: time must be non-negative");
    }
    out[i] = std::exp(-2.0 * eta * std::pow(time[i] / tau0, d / 6.0));
  }
  return out;
}

double acceptor_transfer_efficiency(double c_over_c0, int dimension, int n_points,
                                    double t_max_tau) {
  const int d = checked_dimension(dimension);
  if (n_points < 3) throw std::domain_error("acceptor_transfer_efficiency: n_points >= 3");
  const double eta = acceptor_reduced_density(c_over_c0, d);
  // in u = t^(1/6), where t^(d/6) is the polynomial u^d
  const double step = std::cbrt(std::sqrt(t_max_tau)) / (n_points - 1);
  double quenched = 0.0, reference = 0.0;
  for (int i = 1; i < n_points; ++i) {
    const double u = i * step, u3 = u * u * u, t = u3 * u3;
    const double r = (i + 1 < n_points ? 1.0 : 0.5) * u3 * u * u * std::exp(-t);
    reference += r;
    quenched += r * std::exp(-2.0 * eta * (d == 3 ? u3 : d == 2 ? u * u : u));
  }
  return 1.0 - quenched / reference;
}

double acceptor_density_efficiency(const std::vector<double>& donor_spectrum, double tau0,
                                   double c_over_c0, int dimension) {
  const int d = checked_dimension(dimension);
  if (donor_spectrum.size() % 2) {
    throw std::domain_error("acceptor_density_efficiency: the donor spectrum is (a, tau) pairs");
  }
  if (!(tau0 > 0.0)) throw std::domain_error("acceptor_density_efficiency: tau0 must be positive");
  double with = 0.0, without = 0.0;
  for (std::size_t c = 0; c < donor_spectrum.size(); c += 2) {
    const double tau = donor_spectrum[c + 1], area = donor_spectrum[c] * tau;
    if (!(tau > 0.0)) continue;
    without += area;
    with += area * (1.0 - acceptor_transfer_efficiency(c_over_c0 * sixth_power(tau / tau0, d), d));
  }
  return 1.0 - with / without;
}

std::vector<double> acceptor_density_decay(const std::vector<double>& donor_spectrum,
                                           int n_points, double dt, double tau0,
                                           double c_over_c0, int dimension, double period,
                                           int folded_periods) {
  const int d = checked_dimension(dimension);
  if (donor_spectrum.size() % 2) {
    throw std::domain_error("acceptor_density_decay: the donor spectrum is (a, tau) pairs");
  }
  if (!(tau0 > 0.0)) throw std::domain_error("acceptor_density_decay: tau0 must be positive");
  const double eta = acceptor_reduced_density(c_over_c0, d);
  std::vector<double> out(n_points > 0 ? n_points : 0, 0.0);
  const int n_fold = period > 0.0 ? std::max(0, folded_periods) : 0;
  for (int i = 0; i < n_points; ++i) {
    double value = 0.0;
    for (int k = 0; k <= n_fold; ++k) {
      const double t = i * dt + k * period;
      double donor = 0.0;
      for (std::size_t c = 0; c < donor_spectrum.size(); c += 2) {
        const double tau = donor_spectrum[c + 1];
        if (tau > 0.0) donor += donor_spectrum[c] * std::exp(-t / tau);
      }
      value += donor * std::exp(-2.0 * eta * std::pow(t / tau0, d / 6.0));
    }
    out[i] = value;
  }
  return out;
}

std::vector<double> acceptor_density_channels(const std::vector<double>& donor_spectrum,
                                              int n_points, double dt, double tau0,
                                              double c_over_c0, int dimension, double period,
                                              int folded_periods) {
  const int d = checked_dimension(dimension);
  if (donor_spectrum.size() % 2) {
    throw std::domain_error("acceptor_density_channels: the donor spectrum is (a, tau) pairs");
  }
  if (!(tau0 > 0.0)) throw std::domain_error("acceptor_density_channels: tau0 must be positive");
  if (!(dt > 0.0)) throw std::domain_error("acceptor_density_channels: dt must be positive");
  const double eta = acceptor_reduced_density(c_over_c0, d);
  // As in TCSPCDecay's convolution the last pulse before the window lies a whole
  // number of channels back, and each one before it a period further.
  const int shift = period > 0.0 ? static_cast<int>(std::ceil(period / dt - 0.5)) : 0;
  const int n = std::max(n_points, shift);
  if (n <= 0) return std::vector<double>();
  std::vector<double> out(static_cast<std::size_t>(n), 0.0);

  // What the acceptors take away, donor (factor - 1): zero at t = 0, with an
  // infinite slope there. The donor itself follows below.
  const auto taken = [&](double t) {
    double donor = 0.0;
    for (std::size_t c = 0; c < donor_spectrum.size(); c += 2) {
      const double tau = donor_spectrum[c + 1];
      if (tau > 0.0) donor += donor_spectrum[c] * std::exp(-t / tau);
    }
    return donor * std::expm1(-2.0 * eta * sixth_power(t / tau0, d));
  };
  if (eta > 0.0) {
    const internal::ChannelAverage average(n, dt);
    std::vector<double> values(average.get_times().size());
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = taken(average.get_times()[i]);
    average.reduce(values, out.data());
    if (shift > 0) {
      // the decays of the earlier pulses: far from t = 0, so point and curvature do
      std::vector<double> earlier(static_cast<std::size_t>(n) + 2, 0.0);  // lags -1 .. n
      for (int k = 1; k <= folded_periods; ++k) {
        for (int i = 0; i < n + 2; ++i) {
          earlier[static_cast<std::size_t>(i)] += taken((i - 1 + shift) * dt + (k - 1) * period);
        }
      }
      for (int i = 0; i < n; ++i) {
        const double* e = &earlier[static_cast<std::size_t>(i) + 1];
        out[static_cast<std::size_t>(i)] += e[0] + (e[-1] - 2.0 * e[0] + e[1]) / 12.0;
      }
    }
  }
  // The donor as TCSPCDecay convolves a lifetime, so that a density of zero is
  // the lifetime model: the trapezoid rule, all earlier pulses as a series.
  for (std::size_t c = 0; c < donor_spectrum.size(); c += 2) {
    const double tau = donor_spectrum[c + 1];
    if (!(tau > 0.0)) continue;
    const double tail =
        shift > 0 ? std::exp(-shift * dt / tau) / -std::expm1(-period / tau) : 0.0;
    for (int i = 0; i < n; ++i) {
      out[static_cast<std::size_t>(i)] +=
          donor_spectrum[c] * std::exp(-i * dt / tau) * ((i == 0 ? 0.5 : 1.0) + tail);
    }
  }
  for (double& v : out) v *= dt;
  return out;
}

IMPBFF_END_NAMESPACE
