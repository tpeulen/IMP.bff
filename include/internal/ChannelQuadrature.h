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

    For an exponential that is TCSPCDecay's convolution. The slope of a law at t = 0
    may be infinite, as that of t^(1/6) or a stretched exponential, so the first
    cell is integrated in u = (t/dt)^(1/6), the next cells in t, both by
    Gauss-Legendre quadrature. From lag 8 on f(k dt) and its second difference
    over 12 do.

    With a period T the law of the earlier pulses is added: the steady state of a
    periodic excitation. What response channel j adds to an earlier channel i was
    sent one period before, so its lag is T - (j - i) dt. T need not be a whole
    number of channels, so these are lags of their own. They follow after the
    `n_points` lags from 0 on, for i - j = -P, ..., -1 with P channels in a period
    (-P stands for no pair of channels). A response channel that is cut by the end
    of the period counts as ending there: no such lag is shorter than a channel.

    Use: evaluate the law at get_times(), all later than 0, and hand the values to
    reduce().
*/
class ChannelQuadrature {
 public:
  ChannelQuadrature(int n_points, double dt, double period = 0.0, int folded_periods = 0)
      : period_(period > 0.0 && n_points > 0 ? static_cast<int>(std::ceil(period / dt - 0.5)) : 0),
        n_(std::max(0, n_points)) {
    // in channels from here on; the lag at place k of the second part is k + rest
    const double rest = period_ > 0 ? period / dt - period_ : 0.0;
    for (int k = 0; k < std::min(n_, kCells); ++k) add_cell(k, k + 1, k, true, true);
    for (int k = 0; k < std::min(period_, kCells); ++k) {
      const double lag = std::max(1.0, k + rest);
      add_cell(lag - 1.0, lag, n_ + k, false, false);
      add_cell(lag, lag + 1.0, n_ + k, true, false);
    }
    add_smooth(0.0, kCells, n_, 0, true);
    add_smooth(rest, kCells, period_, n_, false);
    for (int pulse = 1; period_ > 0 && pulse <= folded_periods; ++pulse) {
      add_smooth(pulse * period / dt, 0, n_, 0, true);
      add_smooth(pulse * period / dt + rest, 0, period_, n_, false);
    }
    for (double& t : times_) t *= dt;
  }

  //! The channels of one period; 0 for a single excitation.
  int get_period_channels() const { return period_; }
  //! The number of lags: the points asked for and then those of one period.
  int get_number_of_lags() const { return n_ + period_; }
  //! Where the law is needed.
  const std::vector<double>& get_times() const { return times_; }

  //! The lags from the law's values at get_times().
  /*! With \p from_start not null also what each channel collects of light that comes
      at the start of channel 0, `int f(t) dt / dt` over k dt .. (k+1) dt. That is how
      the response in channel 0 is read: without a measured response it is an
      impulse there (internal/WindowConvolution.h). It has the first `n_points` lags. */
  void reduce(const std::vector<double>& values, std::vector<double>& out,
              std::vector<double>* from_start = nullptr) const {
    out.assign(static_cast<std::size_t>(n_ + period_), 0.0);
    if (from_start) from_start->assign(static_cast<std::size_t>(n_), 0.0);
    const double* f = values.data();
    for (const Node& node : nodes_) {
      const double v = *f++;
      out[static_cast<std::size_t>(node.lag)] += v * node.weight;
      if (node.shared && node.lag + 1 < std::min(n_, kCells)) out[static_cast<std::size_t>(node.lag) + 1] += v * node.rest;
      if (node.shared && from_start) (*from_start)[static_cast<std::size_t>(node.lag)] += v * (node.weight + node.rest);
    }
    for (const Run& run : runs_) {
      for (int k = 0; k < run.count; ++k, ++f) {
        out[static_cast<std::size_t>(run.lag + k)] += f[1] + (f[0] - 2.0 * f[1] + f[2]) / 12.0;
        if (run.start && from_start) {
          (*from_start)[static_cast<std::size_t>(run.lag + k)] += (13.0 * (f[1] + f[2]) - f[0] - f[3]) / 24.0;
        }
      }
      f += run.start ? 3 : 2;
    }
  }

 private:
  static const int kCells = 8;

  struct Node {
    int lag;
    double weight, rest;  //!< of this lag; what is left of the node's weight
    bool shared;          //!< the rest is the next lag's, below lag 8, and the sum that of light at the start
  };
  struct Run {
    int lag, count;
    bool start;
  };

  //! The nodes of the cell \p from .. \p to, on the falling or the rising side of a lag.
  void add_cell(double from, double to, int lag, bool falling, bool shared) {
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
    const bool steep = from < 1.0;  // near t = 0: in the sixth root of the time
    const int half = steep ? 8 : 4;
    const double* x = steep ? x16 : x8;
    const double* w = steep ? w16 : w8;
    const double a = steep ? std::pow(from, 1.0 / 6.0) : from, b = steep ? std::pow(to, 1.0 / 6.0) : to;
    for (int s = 0; s < 2 * half; ++s) {
      const double u = a + 0.5 * (b - a) * (1.0 + (s < half ? -x[s] : x[s - half]));
      double t = u, weight = 0.5 * (b - a) * w[s % half];
      if (steep) {
        const double u5 = u * u * u * u * u;
        t = u5 * u;
        weight *= 6.0 * u5;
      }
      const double part = weight * (falling ? to - t : t - from);
      times_.push_back(t);
      nodes_.push_back({lag, part, weight - part, shared});
    }
  }

  //! Far from t = 0 a few values do: the lags `offset + k`, k = \p first .. \p end - 1.
  void add_smooth(double offset, int first, int end, int lag, bool start) {
    if (first >= end) return;
    for (int k = first - 1; k <= end + (start ? 1 : 0); ++k) times_.push_back(offset + k);
    runs_.push_back({lag + first, end - first, start});
  }

  int period_, n_;
  std::vector<double> times_;
  std::vector<Node> nodes_;
  std::vector<Run> runs_;
};

IMPBFF_END_INTERNAL_NAMESPACE

#endif  // IMPBFF_INTERNAL_CHANNELQUADRATURE_H
