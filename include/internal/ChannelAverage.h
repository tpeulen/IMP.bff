/**
 *  \file IMP/bff/internal/ChannelAverage.h
 *  \brief A decay law as the channels of a TCSPC histogram see it.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_INTERNAL_CHANNELAVERAGE_H
#define IMPBFF_INTERNAL_CHANNELAVERAGE_H

#include <IMP/bff/bff_config.h>

#include <algorithm>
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

    Use: evaluate the law at get_times(), hand the values to reduce().
*/
class ChannelAverage {
 public:
  ChannelAverage(int n_lags, double dt) : n_(std::max(0, n_lags)) {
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
    times_.reserve(static_cast<std::size_t>(n_ + 1 + 16 + 8 * (kCells - 1)));
    for (int k = 0; k <= n_; ++k) times_.push_back(k * dt);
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
  }

  //! Where the law is needed: at 0, dt .. n_lags dt, then at the quadrature nodes.
  const std::vector<double>& get_times() const { return times_; }

  //! c_0 .. c_(n_lags-1) from the law's values at get_times().
  void reduce(const std::vector<double>& values, double* out) const {
    double inner[kCells] = {}, outer[kCells] = {};  // the two halves of the triangle, per cell
    for (std::size_t s = 0; s < cell_.size(); ++s) {
      const double v = weight_[s] * values[static_cast<std::size_t>(n_ + 1) + s];
      outer[cell_[s]] += v * fraction_[s];
      inner[cell_[s]] += v * (1.0 - fraction_[s]);
    }
    for (int k = 0; k < std::min(n_, kCells); ++k) out[k] = inner[k] + (k > 0 ? outer[k - 1] : 0.0);
    for (int k = kCells; k < n_; ++k) {
      const std::size_t i = static_cast<std::size_t>(k);
      out[k] = values[i] + (values[i - 1] - 2.0 * values[i] + values[i + 1]) / 12.0;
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

  int n_;
  std::vector<double> times_, fraction_, weight_;
  std::vector<int> cell_;
};

IMPBFF_END_INTERNAL_NAMESPACE

#endif  // IMPBFF_INTERNAL_CHANNELAVERAGE_H
