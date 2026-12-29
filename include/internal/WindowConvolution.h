/**
 *  \file IMP/bff/internal/WindowConvolution.h
 *  \brief The lifetime convolution of DecayConvolution.h, with the first
 *         channel and windows longer than the excitation period done right.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_INTERNAL_WINDOWCONVOLUTION_H
#define IMPBFF_INTERNAL_WINDOWCONVOLUTION_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/internal/DecayConvolution.h>

#include <algorithm>
#include <cmath>
#include <vector>

IMPBFF_BEGIN_INTERNAL_NAMESPACE

//! The whole channels of one excitation period, as fconv_per_cs_ad rounds them.
inline int period_channels(double period, double dt) {
  return static_cast<int>(std::ceil(period / dt - 0.5));
}

//! The time since the last pulse at time \p t, with pulses at 0, \p period, ...
inline double since_last_pulse(double t, double period) {
  return std::max(0.0, t - std::floor(t / period + 1e-9) * period);
}

//! Continue the first period of \p curve, its first \p channels values, to \p n values.
/*! The next pulse comes after \p period channels, which need not be a whole number:
    between two channels the value is interpolated, as in a shift of the response. */
template <typename T>
void repeat_first_period(T* curve, int channels, double period, int n) {
  for (int i = channels; i < n; ++i) {
    const double pulses = std::max(1.0, std::floor((i + 1e-9) / period));
    const double at = std::max(0.0, i - pulses * period);
    const int left = std::min(static_cast<int>(at + 1e-9), channels - 1);
    const double part = std::min(at - left, 1.0);
    if (part < 1e-9) {
      curve[i] = curve[left];
    } else {
      curve[i] = curve[left] * (1.0 - part) + curve[left + 1 < channels ? left + 1 : 0] * part;
    }
  }
}

//! Keep one period of a response and repeat it over the window; scaled to unit sum if \p normalize.
/*! A window longer than the period shows (part of) a second pulse. The sum over the
    earlier pulses already has it, so one period is the response. That is the
    first one that holds anything. \p period is in channels. */
inline void repeat_one_period(std::vector<double>& response, double period, bool normalize = true) {
  const int n = static_cast<int>(response.size()), channels = period_channels(period, 1.0);
  if (channels < 1 || channels >= n) return;
  for (int pulse = 0; ; ++pulse) {
    const int begin = static_cast<int>(std::floor(pulse * period + 0.5));
    if (begin >= n) return;
    const int end = std::min(begin + channels, n);
    double sum = 0.0;
    for (int i = begin; i < end; ++i) sum += response[static_cast<std::size_t>(i)];
    if (!(sum > 0.0)) continue;
    if (!normalize) sum = 1.0;
    std::vector<double> one(static_cast<std::size_t>(n), 0.0);
    for (int i = begin; i < end; ++i) {
      one[static_cast<std::size_t>(i - begin)] = response[static_cast<std::size_t>(i)] / sum;
    }
    repeat_first_period(one.data(), channels, period, n);
    response.swap(one);
    return;
  }
}

//! Convolve a lifetime spectrum with a response of unit sum; \p fit is `n_points` long and zero.
/*! fconv_per_cs_ad (\p periodic) or fconv_ad, the integral over every channel, with

    - the light of response channel 0 at the start of the window, not anywhere within the
      channel: an impulse in channel 0, which is how "no response" is written, gives the
      decay itself, `tau (1 - q) q^i` with `q = exp(-dt/tau)`.
    - Under periodic excitation a window longer than the period repeats. The kernel
      would keep on decaying. \p response has to be that of #repeat_one_period.

    \p stop and \p conv_stop are inclusive, as in fconv_per_cs_ad. */
template <typename T, typename L = double>
void convolve_lifetimes(T* fit, const T* x, const L* response, int numexp, bool periodic,
                        int stop, int n_points, double period, int conv_stop, double dt) {
  using std::exp;
  int n = n_points, last = stop;
  if (periodic) {
    const int channels = period_channels(period, dt);
    if (channels >= 1 && channels < n) {
      n = channels;
      last = std::min(stop, n - 1);
      conv_stop = std::min(conv_stop, n - 1);
    }
  } else {
    last = std::min(conv_stop, n - 1);
  }
  std::vector<L> later(response, response + n);
  later[0] = L(0.0);
  if (periodic) {
    fconv_per_cs_ad<T, L>(fit, x, later.data(), numexp, last, n, period, conv_stop, dt);
  } else {
    fconv_ad<T, L>(fit, x, later.data(), numexp, 0, last + 1, dt);
  }
  if (response[0] != L(0.0)) {
    for (int ne = 0; ne < numexp; ++ne) {
      const T tau = x[2 * ne + 1], q = exp(-dt / tau);
      T same, next;
      exponential_channel_shares(tau, dt, same, next);
      // dt - same dt / tau = tau (1 - q), without the loss of digits for long lifetimes
      T light = response[0] * x[2 * ne] * (dt - same * dt / tau);
      if (periodic) light = light / (1.0 - exp(-period / tau));
      for (int i = 0; i <= last; ++i) {
        fit[i] += light;
        light = light * q;
      }
    }
  }
  if (n < n_points) repeat_first_period(fit, n, period / dt, stop + 1);
}

IMPBFF_END_INTERNAL_NAMESPACE

#endif  // IMPBFF_INTERNAL_WINDOWCONVOLUTION_H
