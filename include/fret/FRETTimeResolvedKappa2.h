/**
 *  \file IMP/bff/fret/FRETTimeResolvedKappa2.h
 *  \brief The donor decay with the time-averaged \f$\kappa^2\f$ of every time since
 *         excitation.
 *
 * A donor excited at 0 and still excited at t has averaged \f$\kappa^2\f$ over [0, t]
 * only. For R fixed over the excited state the donor survival is exact (paper eqs. 3-5):
 *
 * \f[ \bar\kappa^2(t) = \frac1t\int_0^t\kappa^2(t')dt',\qquad
 *     f_{DA}(t) = f_D(t)\sum_R p(R)\,\Big\langle\exp\Big[-\frac32\Big(\frac{R_0}{R}\Big)^6
 *     \frac{t\,\bar\kappa^2(t)}{\tau_0}\Big]\Big\rangle_{p(\bar\kappa^2(t))} \f]
 *
 * and only the one-time distribution \f$p(\bar\kappa^2_T)\f$ at T = t enters each time
 * point. The approximations it replaces are options of the same functions:
 * `"static"` (\f$p(\kappa^2)\f$ at T -> 0 for every t), `"dynamic"` (T -> infinity:
 * \f$\langle\kappa^2\rangle\f$ of paper eq. 7, or with random axes and S > 0 its
 * distribution over the axes) and `"window"` (one window T for every t; T = tau0 is
 * the common practice).
 *
 * \par Where p(kbar2(t)) comes from
 * `source = "network"`: the shipped surrogate (time_averaged_kappa2_distribution() for
 * S = 0; restricted_kappa2_distribution() with order parameters), random axes only.
 * `source = "simulation"`: simulate_kappa2_windows() at the grid times, any
 * Kappa2Motion (fixed axes too) -- the reference, ~10^3 times slower.
 *
 * \par Time grid and interpolation (why it is cheap)
 * For each distance, \f$K(t; R)\f$ is evaluated exactly on a grid of
 * #Kappa2DecaySettings::points_per_decade log-spaced times between the first positive
 * and the last time asked for (for E: to 40 donor lifetimes), and carried to every
 * channel by interpolating the effective rate \f$h_R(t) = -\ln K(t; R)/t\f$ -- smooth and
 * bounded, from \f$k_R\langle\kappa^2\rangle\f$ at t = 0 (exact: the mean of
 * \f$\bar\kappa^2_T\f$ is the same for every T) to the dynamic rate -- with a monotone
 * cubic (PCHIP) in ln t, linear in t below the first grid point. Per distance, not
 * after summing over p(R): a mixture of rates is not one smooth h (interpolating the
 * sum erred by 2e-4 relative where each distance alone is exact), while a single
 * exponential is a constant h and is reproduced exactly. Cost: ~50 network calls,
 * 50 x n_R x 120 terms on the grid, then one exp per channel and distance. Each bin
 * of a histogram is integrated exactly (uniform density in the bin):
 * \f$\langle e^{-a\kappa^2}\rangle_{bin} = e^{-a\kappa_{lo}}(1 - e^{-a\Delta})/(a\Delta)\f$.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_FRETTIMERESOLVEDKAPPA2_H
#define IMPBFF_FRETTIMERESOLVEDKAPPA2_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/bff/fret/FRETOrientationFactor.h>

#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! How the time-resolved decay treats \f$\kappa^2\f$.
struct IMPBFFEXPORT Kappa2DecaySettings {
    //! `"time_resolved"` (exact), `"static"`, `"dynamic"` or `"window"`.
    std::string approximation;
    //! The one window of `"window"`, ns; <= 0 takes tau0.
    double window;
    //! `"network"` or `"simulation"`.
    std::string source;
    //! Simulation source: trajectories, seed, bound on D dt.
    int n_trajectories;
    int seed;
    double max_step;
    //! Grid points per decade of time.
    int points_per_decade;

    Kappa2DecaySettings()
        : approximation("time_resolved"), window(0.0), source("network"),
          n_trajectories(4000), seed(0), max_step(0.02), points_per_decade(8) {}

    IMP_SHOWABLE_INLINE(Kappa2DecaySettings,
                        out << "Kappa2DecaySettings(" << approximation << ", "
                            << source << ")");
};
IMP_VALUES(Kappa2DecaySettings, Kappa2DecaySettingsList);

//! Gives the factor by which FRET lowers the donor decay, for every time and distance.
/*! \f[ K(t; R) = \left\langle \exp\left( -\frac{3}{2}
        \left(\frac{R_0}{R}\right)^6 \frac{t\,\bar\kappa^2(t)}{\tau_0}
        \right) \right\rangle \f]
    The average runs over the distribution of \f$ \bar\kappa^2(t) \f$, the
    orientation factor averaged over the time from excitation to \f$ t \f$.
    A donor decay \f$ f_D(t) \f$ becomes \f$ f_D(t) K(t; R) \f$ at the
    distance \f$ R \f$. `settings.approximation` selects the distribution:
    `time_resolved` (averaging time t), `static` (no averaging), `dynamic`
    (complete averaging) or `window` (the averaging time `settings.window`
    for every t; a value that is not positive takes `tau0`).
    `settings.source` is `network` (trained networks, random axes) or
    `simulation` (#IMP::bff::simulate_kappa2_windows). For each distance the
    kernel is computed at `settings.points_per_decade` times per decade and
    interpolated between them.

    \param[in] times times since excitation, ns, not negative
    \param[in] distances donor-acceptor distances R, Angstrom, positive
    \param[in] forster_radius \f$ R_0 \f$ for \f$ \kappa^2 = 2/3 \f$,
               Angstrom, positive
    \param[in] tau0 donor lifetime that \f$ R_0 \f$ belongs to, ns, positive
    \param[in] motion rotational motion of both dyes
    \param[in] settings approximation, source and time grid
    \return flat array of length len(times) * len(distances): entry
            `i * len(distances) + j` is K at time i and distance j, from 0
            to 1; 1 at t = 0
    \throw IMP::ValueException for no distance, a negative time, a distance, forster_radius or tau0 that is not positive, an unknown approximation or source, less than one point per decade, or fixed axes with the source `network` (except `dynamic`)
*/
IMPBFFEXPORT void time_resolved_transfer_kernel(
        const std::vector<double>& times, const std::vector<double>& distances,
        double forster_radius, double tau0, const Kappa2Motion& motion,
        const Kappa2DecaySettings& settings, double** out_view, int* n_out_view);

//! The donor decay in the presence of the acceptor, \f$f_{DA}(t)\f$ (paper eq. 4).
/*!
    \param[in] times ns, >= 0, ascending
    \param[in] donor_spectrum interleaved `(a, tau)`: \f$f_D(t) = \sum a\,e^{-t/\tau}\f$
    \param[in] distances interleaved `(p, R)`, any normalisation (normalised here)
    \param[in] forster_radius \f$R_0\f$ (at \f$\kappa^2 = 2/3\f$), units of R
    \param[in] tau0 the donor lifetime \f$R_0\f$ belongs to, ns
    \param[in] motion the dyes' motion
    \param[in] settings approximation, source, grid
    \param[out] out_view,n_out_view \f$f_{DA}\f$ at each time
*/
IMPBFFEXPORT void time_resolved_fret_decay(
        const std::vector<double>& times, const std::vector<double>& donor_spectrum,
        const std::vector<double>& distances, double forster_radius, double tau0,
        const Kappa2Motion& motion, const Kappa2DecaySettings& settings,
        double** out_view, int* n_out_view);

//! \f$\varepsilon(t) = f_{DA}(t)/f_D(t)\f$, the survival of transfer alone.
IMPBFFEXPORT void time_resolved_transfer_survival(
        const std::vector<double>& times, const std::vector<double>& distances,
        double forster_radius, double tau0, const Kappa2Motion& motion,
        const Kappa2DecaySettings& settings, double** out_view, int* n_out_view);

//! Gives the FRET efficiency for dyes that reorient during the donor lifetime.
/*! \f[ E = 1 - \frac{\int_0^\infty f_{DA}(t)\,dt}{\int_0^\infty f_D(t)\,dt},
        \quad f_D(t) = \sum_i a_i e^{-t/\tau_i},
        \quad f_{DA}(t) = f_D(t) \sum_j p_j K(t; R_j) \f]
    with the kernel \f$ K \f$ of #IMP::bff::time_resolved_transfer_kernel.
    The integral of \f$ f_D \f$ is \f$ \sum_i a_i \tau_i \f$. The integral
    of \f$ f_{DA} \f$ is computed numerically from 0 to 40 times the longest
    donor lifetime.

    \param[in] donor_spectrum donor decay without acceptor as interleaved
               pairs (amplitude \f$ a_i \f$, lifetime \f$ \tau_i \f$ in ns),
               lifetimes positive
    \param[in] distances distance distribution as interleaved pairs (weight
               \f$ p_j \f$, distance \f$ R_j \f$ in Angstrom); the weights
               are normalised to sum 1, the distances are positive
    \param[in] forster_radius \f$ R_0 \f$ for \f$ \kappa^2 = 2/3 \f$,
               Angstrom, positive
    \param[in] tau0 donor lifetime that \f$ R_0 \f$ belongs to, ns, positive
    \param[in] motion rotational motion of both dyes
    \param[in] settings approximation, source and time grid, as for the
               kernel
    \return the efficiency E
    \throw IMP::ValueException for an array that is empty or has an odd length, weights whose sum is not positive, a lifetime, distance, forster_radius or tau0 that is not positive, or settings that the kernel rejects
*/
IMPBFFEXPORT double time_resolved_fret_efficiency(
        const std::vector<double>& donor_spectrum, const std::vector<double>& distances,
        double forster_radius, double tau0, const Kappa2Motion& motion,
        const Kappa2DecaySettings& settings);

//! The transfer survival as a mixture of exponentials: interleaved `(p, k)`, ns^-1.
/*!
    For the lifetime-spectrum graph (FRETSpectrumNode orientation `"time_resolved"`):
    per distance, \f$\varepsilon_R(t) \approx \sum_j c_j e^{-k_j t}\f$, \f$c_j \ge 0\f$, fitted by
    non-negative least squares on the time grid up to \p t_max over \p n_rates rates
    \f$k_R\kappa^2_j\f$, \f$\kappa^2_j\f$ geometric on [0.005, 4] plus 0. A positive
    mixture exists: rotational diffusion is reversible, so the survival
    \f$\langle\sqrt{p}, e^{-Ht}\sqrt{p}\rangle\f$ (H symmetric, positive) is completely
    monotone. The static, dynamic and window approximations are positive mixtures
    exactly. The weights are \f$p_R c_j\f$.
    \param[out] out_view,n_out_view interleaved (weight, rate), rates of zero weight dropped
*/
IMPBFFEXPORT void time_resolved_transfer_rates(
        const std::vector<double>& distances, double forster_radius, double tau0,
        const Kappa2Motion& motion, const Kappa2DecaySettings& settings, double t_max,
        int n_rates, double** out_view, int* n_out_view);

IMPBFF_END_NAMESPACE

#endif
