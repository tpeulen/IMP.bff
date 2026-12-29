/**
 *  \file IMP/bff/fret/FRETAcceptorDensity.h
 *  \brief A donor quenched by acceptors at a density rather than at a distance.
 *
 *  When acceptors are spread at random through a volume, across a membrane or
 *  along a helix, a donor has many acceptors at many distances and what the
 *  data determine is an acceptor density. For a random distribution without
 *  diffusion or excluded volume the donor decay is known in closed form
 *  (Förster; Wolber and Hudson):
 *
 *      I_DA(t) = I_D(t) exp[-2 eta_d (t / tau0)^{d/6}],
 *      eta_d = Gamma(1 - d/6) / 2 * C/C0,
 *
 *  for dimensionality d = 1, 2, 3. C0 is the density that places, on average,
 *  one acceptor within R0 of a donor, so C/C0 is "acceptors within a Förster
 *  radius". tau0 is the donor lifetime R0 belongs to (R0 and tau0 are one
 *  pair, as in FRETSpectrumNode). kappa^2 = 2/3 is assumed in R0.
 *
 *  The decay is not a sum of exponentials, so it is built on the time axis and
 *  convolved as a curve. Moved here from ChiSurf's
 *  `core/fluorescence/fret/dimensionality.py`, which forwards to it.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_FRETACCEPTORDENSITY_H
#define IMPBFF_FRETACCEPTORDENSITY_H

#include <IMP/bff/bff_config.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! C0, the density with one acceptor within R0 on average, in length^-d.
/*! 3-D: 1/(4/3 pi R0^3); 2-D: 1/(pi R0^2); 1-D: 1/(2 R0).
    \throws std::domain_error unless R0 > 0 and d is 1, 2 or 3. */
IMPBFFEXPORT double acceptor_characteristic_density(double forster_radius, int dimension);

//! eta_d = Gamma(1 - d/6) / 2 * C/C0.
IMPBFFEXPORT double acceptor_reduced_density(double c_over_c0, int dimension);

//! exp[-2 eta_d (t/tau0)^{d/6}] on \p time (non-negative).
IMPBFFEXPORT std::vector<double> acceptor_quenching_factor(const std::vector<double>& time,
                                                           double tau0, double c_over_c0,
                                                           int dimension);

//! The transfer efficiency a density implies, 1 - int I_DA / int I_D.
/*! For a donor with the lifetime tau0. No closed form in one and two dimensions:
    the decay is integrated with the trapezoid rule on \p n_points points in
    `u = (t/tau0)^(1/6)`, from 0 to `t_max_tau^(1/6)`. In t the slope at 0 is
    infinite; in u the integrand is smooth and the error of 201 points is
    below 1e-10. */
IMPBFFEXPORT double acceptor_transfer_efficiency(double c_over_c0, int dimension,
                                                 int n_points = 401,
                                                 double t_max_tau = 200.0);

//! The transfer efficiency of a donor with a lifetime spectrum.
/*! `1 - sum_k a_k tau_k (1 - E_k) / sum_k a_k tau_k` over the pairs (a_k, tau_k) of
    \p donor_spectrum, where E_k is #acceptor_transfer_efficiency at
    `C/C0 (tau_k/tau0)^(d/6)`: a donor that lives longer than tau0, the lifetime R0
    belongs to, meets a larger effective density. */
IMPBFFEXPORT double acceptor_density_efficiency(const std::vector<double>& donor_spectrum,
                                                double tau0, double c_over_c0, int dimension);

//! The quenched donor decay on `t_i = i dt`, from its donor-only lifetime spectrum.
/*! `sum_k a_k exp(-t/tau_k)` times the quenching factor. With \p period > 0 the
    decays of the \p folded_periods preceding pulses are added, each quenched at
    its own elapsed time -- folding the *decay*, which keeps the stretched term
    exact where folding a spectrum could not. */
IMPBFFEXPORT std::vector<double> acceptor_density_decay(
    const std::vector<double>& donor_spectrum, int n_points, double dt, double tau0,
    double c_over_c0, int dimension, double period = 0.0, int folded_periods = 8);

//! The same decay as the channels of a histogram collect it.
/*! What a Convolution node convolves with a response of unit sum to get the counts
    of TCSPCDecay for the same amplitudes. Entry k is the integral of the decay
    over the lag k between a response channel and a detection channel, in units of
    amplitude times time (internal/ChannelQuadrature.h). The values at the channel
    edges, #acceptor_density_decay, are not enough: the slope of the quenching
    factor at t = 0 is infinite, and a fit with them gives C/C0 5 to 20 % too low
    at channels of 50 ps.

    With \p period > 0 the result is the steady state of a periodic excitation: \p
    n_points lags from 0 on and then those of the light later in the period, as a
    "cyclic" Convolution takes them. The donor's decay is summed over all earlier pulses,
    what the acceptors take from it over \p folded_periods of them. At
    `c_over_c0 = 0` the convolved result is TCSPCDecay's lifetime model.

    With \p from_start the light comes at the start of channel 0 instead of spread
    over a response channel: the \p n_points lags of the response's first channel. */
IMPBFFEXPORT std::vector<double> acceptor_density_channels(
    const std::vector<double>& donor_spectrum, int n_points, double dt, double tau0,
    double c_over_c0, int dimension, double period = 0.0, int folded_periods = 8,
    bool from_start = false);

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_FRETACCEPTORDENSITY_H
