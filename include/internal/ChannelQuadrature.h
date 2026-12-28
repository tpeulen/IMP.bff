/**
 *  \file IMP/bff/internal/ChannelQuadrature.h
 *  \brief A decay law as the channels of a TCSPC histogram see it.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_INTERNAL_CHANNELQUADRATURE_H
#define IMPBFF_INTERNAL_CHANNELQUADRATURE_H

#include <IMP/bff/bff_config.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

IMPBFF_BEGIN_INTERNAL_NAMESPACE

//! The average of a law f(t), zero before t = 0, over the lags of a convolution.
/*!
    The response is a histogram, too: a photon of channel i was excited anywhere
    in the response channel j and is counted anywhere in its own. With both
    spread evenly, lag k = i - j stands for

        c_k = int f(t) (1 - |t/dt - k|) dt / dt   over (k-1) dt .. (k+1) dt.

    For a smooth law that is f(k dt), and f(0)/2 at lag 0: the trapezoid rule of
    TCSPCDecay's convolution. It is not for a law whose slope at t = 0 is
    infinite, as t^(1/6) or a stretched exponential. Those are integrated here:
    cell 0 in u = (t/dt)^(1/6), the next cells in t, both by Gauss-Legendre
    quadrature, and from lag 8 on by f(k dt) and its second difference over 12.

    With a period the law of the earlier pulses is added, and the lags cover one
    period at least: the steady state of a periodic excitation. As in TCSPCDecay's
    convolution the last pulse before the window lies a whole number of channels
    back, and each one before it a period further.

    Use: evaluate the law at get_times(), all later than 0, and hand the values to
    reduce().
*/
class ChannelQuadrature {
 public:
  ChannelQuadrature(int n_points, double dt, double period = 0.0, int folded_periods = 0)
      : shift_(period > 0.0 ? static_cast<int>(std::ceil(period / dt - 0.5)) : 0),
        n_(std::max(0, std::max(n_points, shift_))),
        folded_(shift_ > 0 ? std::max(0, folded_periods) : 0) {
    static const double x16[8] = {0.0950125098376374, 0.2816035507792589, 0.4580167776572274,
                                  0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
                                  0.9445750230732326, 0.9894009349916499};
    static const double w16[8] = {0.1894506104550685, 0.1826034150449236, 0.1691565193950025,
                                  0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
                                  0.0622535239386479, 0.0271524594117541};
    static const double x8[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267,
                                 0.9602898564975363};
    static const double w8[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745,
                                 0.1012285362903763};
    if (n_ == 0) return;
    for (int s = 0; s < 16; ++s) {
      const double u = 0.5 * (1.0 + (s < 8 ? -x16[s] : x16[s - 8]));
      const double u5 = u * u * u * u * u;
      add_node(0, u5 * u, 0.5 * w16[s % 8] * 6.0 * u5, dt);
    }
    for (int cell = 1; cell < std::min(n_, kCells); ++cell) {
      for (int s = 0; s < 8; ++s) {
        add_node(cell, 0.5 * (1.0 + (s < 4 ? -x8[s] : x8[s - 4])), 0.5 * w8[s % 4], dt);
      }
    }
    if (n_ > kCells) {
      for (int k = kCells - 1; k <= n_ + 1; ++k) times_.push_back(k * dt);
    }
    for (int pulse = 0; pulse < folded_; ++pulse) {
      for (int k = -1; k <= n_ + 1; ++k) times_.push_back((k + shift_) * dt + pulse * period);
    }
  }

  //! The channels of one period; 0 for a single excitation.
  int get_period_channels() const { return shift_; }
  //! The number of lags: the points asked for, or one period if that is longer.
  int get_number_of_lags() const { return n_; }
  //! Where the law is needed.
  const std::vector<double>& get_times() const { return times_; }

  //! c_0 .. c_(n-1) from the law's values at get_times().
  /*! With \p from_start not null also what each channel collects of light that comes
      at the start of channel 0, `int f(t) dt / dt` over k dt .. (k+1) dt. That is how
      the response in channel 0 is read: without a measured response it is an
      impulse there (internal/WindowConvolution.h). */
  void reduce(const std::vector<double>& values, std::vector<double>& out,
              std::vector<double>* from_start = nullptr) const {
    out.assign(static_cast<std::size_t>(n_), 0.0);
    if (from_start) from_start->assign(static_cast<std::size_t>(n_), 0.0);
    double inner[kCells] = {}, outer[kCells] = {};  // the two halves of the triangle, per cell
    for (std::size_t s = 0; s < cell_.size(); ++s) {
      const double v = weight_[s] * values[s];
      outer[cell_[s]] += v * fraction_[s];
      inner[cell_[s]] += v * (1.0 - fraction_[s]);
    }
    for (int k = 0; k < std::min(n_, kCells); ++k) {
      out[static_cast<std::size_t>(k)] = inner[k] + (k > 0 ? outer[k - 1] : 0.0);
      if (from_start) (*from_start)[static_cast<std::size_t>(k)] = inner[k] + outer[k];
    }
    const double* f = values.data() + cell_.size();
    if (n_ > kCells) {
      for (int k = kCells; k < n_; ++k) add_smooth(f + (k - kCells), k, out, from_start);
      f += n_ - kCells + 3;
    }
    for (int pulse = 0; pulse < folded_; ++pulse, f += n_ + 3) {
      for (int k = 0; k < n_; ++k) add_smooth(f + k, k, out, from_start);
    }
  }

 private:
  static const int kCells = 8;

  void add_node(int cell, double fraction, double weight, double dt) {
    times_.push_back((cell + fraction) * dt);
    cell_.push_back(cell);
    fraction_.push_back(fraction);
    weight_.push_back(weight);
  }

  //! Far from t = 0 a few values do; \p f points at the lag before \p k.
  static void add_smooth(const double* f, int k, std::vector<double>& out,
                         std::vector<double>* from_start) {
    out[static_cast<std::size_t>(k)] += f[1] + (f[0] - 2.0 * f[1] + f[2]) / 12.0;
    if (from_start) {
      (*from_start)[static_cast<std::size_t>(k)] += (13.0 * (f[1] + f[2]) - f[0] - f[3]) / 24.0;
    }
  }

  int shift_, n_, folded_;
  std::vector<double> times_, fraction_, weight_;
  std::vector<int> cell_;
};

IMPBFF_END_INTERNAL_NAMESPACE

#endif  // IMPBFF_INTERNAL_CHANNELQUADRATURE_H
