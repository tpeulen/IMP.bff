/**
 *  \file IMP/bff/fret/FRETDyeWobbling.h
 *  \brief A dye's local motion: order parameter S, wobbling time phi_w, and the
 *         diffusion coefficient D behind them.
 *
 * The model is Kappa2Motion's: rotational diffusion D in the potential
 * \f$-k P_2(\cos\beta)\f$ about a fixed axis, \f$\langle P_2\rangle = S\f$ (S is
 * \f$S^{(2)}\f$, \f$r_\infty/r_0 = S^2\f$ -- not the Lipari--Szabo \f$S^2\f$). Its local
 * anisotropy is \f$r(t)/r_0 = \langle P_2(\hat\mu(t)\cdot\hat\mu(0))\rangle\f$, which
 * relaxes from 1 to \f$S^2\f$; \f$\phi_w\f$ is its integral correlation time,
 *
 * \f[ \phi_w = \int_0^\infty \frac{C_2(t) - S^2}{1 - S^2}\,dt , \f]
 *
 * \f$1/(6D)\f$ at S = 0 and shorter for S > 0. It is computed exactly (no sampling)
 * from the Smoluchowski operator of the potential: \f$C_2 = \sum_m
 * \frac{4\pi}{5}\langle Y_{2m}^*(0)Y_{2m}(t)\rangle\f$, each m a 1-D problem in
 * \f$x = \cos\beta\f$, solved by Galerkin on the associated Legendre functions
 * \f$P_l^m\f$, l = 2, 4, ..., 80 (the potential and \f$P_2^m\f$ are even in x). The
 * generalised eigenproblem gives \f$C_2(t)\f$ as a sum of exponentials whose rates
 * scale with D, so \f$6D\phi_w\f$ depends on S only and inverting for D is a division.
 *
 * Routes 2 and 3 of PRD-161 (paper section 2.6) turn measured anisotropies into
 * (S, phi_w, D):
 *
 * * wobbling_from_steady_state_anisotropy(): \f$S^2 = r_\infty/r_0\f$ and
 *   \f$\phi_w\f$ from \f$r_{ss}\f$ and the donor lifetime -- by Perrin's equation (paper
 *   eq. 8) and, exactly for this model, by the Laplace transform of \f$C_2\f$;
 * * wobbling_from_anisotropy_decay(): from the components of a fitted r(t), the
 *   global (slowest) component removed.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_FRETDYEWOBBLING_H
#define IMPBFF_FRETDYEWOBBLING_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/util/IMPCompatibility.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The wobbling correlation time \f$\phi_w(S, D)\f$, ns.
/*! \param[in] s order parameter \f$S^{(2)}\f$, [0, 0.99]
    \param[in] d rotational diffusion coefficient, 1/ns (> 0)
    \return \f$\phi_w\f$; exactly \f$1/(6D)\f$ at S = 0
    \throws IMP::ValueException outside those ranges */
IMPBFFEXPORT double wobbling_correlation_time(double s, double d);

//! Gives the rotational diffusion coefficient of a dye from its wobbling correlation time and order parameter.
/*! The inverse of #IMP::bff::wobbling_correlation_time. For rotational
    diffusion in the potential \f$ -k P_2(\cos\beta) \f$ the product
    \f$ 6 D \phi_w \f$ depends only on the order parameter \f$ S \f$, so
    \f[ D = \frac{g(S)}{6 \phi_w}, \quad
        g(S) = \frac{6}{1 - S^2} \sum_n \frac{a_n}{\lambda_n} . \f]
    \f$ a_n \f$ and \f$ \lambda_n \f$ are the amplitudes and reduced rates of
    the local orientation correlation of the model,
    \f$ C_2(t) - S^2 = \sum_n a_n \exp(-\lambda_n D t) \f$. At
    \f$ S = 0 \f$ the result is \f$ 1/(6 \phi_w) \f$.

    \param[in] phi_w wobbling correlation time, ns, positive
    \param[in] s order parameter \f$ S = \langle P_2 \rangle \f$, from 0 to
               0.99
    \return the diffusion coefficient D, 1/ns
    \throw IMP::ValueException when `phi_w` is not positive or `s` is outside 0 to 0.99
*/
IMPBFFEXPORT double wobbling_diffusion_coefficient(double phi_w, double s);

//! The local anisotropy \f$r(t)/r_0 = \langle P_2(\hat\mu(t)\cdot\hat\mu(0))\rangle\f$ of
//! the model, exact (its eigen-expansion), at each time.
/*! 1 at t = 0, \f$S^2\f$ as t grows; no global rotation.
    \param[out] out_view,n_out_view one value per time */
IMPBFFEXPORT void wobbling_local_anisotropy(
        const std::vector<double>& times, double s, double d,
        double** out_view, int* n_out_view);

//! The model anisotropy of one dye, paper eq. 6, from (S, D):
//! \f$r(t) = r_0[(1-S^2)e^{-t/\phi_w} + S^2]e^{-t/\rho_g}\f$, \f$\phi_w = \phi_w(S, D)\f$.
/*! The same motion model as the \f$\kappa^2\f$ of the FRET decay, so a fit can share
    (S, D) between VV/VH anisotropy data and FRET data. The local part is the single
    exponential with the exact integral correlation time (the paper's form);
    wobbling_local_anisotropy() is the exact multi-exponential local part.
    \param[in] times ns
    \param[in] s \f$S^{(2)}\f$ in [0, 0.99]
    \param[in] d rotational diffusion coefficient, 1/ns (> 0)
    \param[in] r0 fundamental anisotropy
    \param[in] rho_g global rotational correlation time, ns; <= 0 for none
    \param[out] out_view,n_out_view r at each time */
IMPBFFEXPORT void wobbling_anisotropy(
        const std::vector<double>& times, double s, double d, double r0, double rho_g,
        double** out_view, int* n_out_view);

//! The same correlation, simulated with Kappa2Motion's walk (one dye).
/*! Each trajectory starts at equilibrium; \f$P_2(\hat\mu(t)\cdot\hat\mu(0))\f$ is
    averaged at each lag, linearly interpolated between the two steps around it (dt as in
    simulate_restricted_time_averaged_kappa2(), from the last lag). Checks the exact
    form and the walk against each other.
    \param[in] lags ascending, >= 0, ns
    \param[out] out_view,n_out_view the mean at each lag */
IMPBFFEXPORT void simulate_wobbling_correlation(
        const std::vector<double>& lags, double d, double s,
        int n_trajectories, int seed, double max_step,
        double** out_view, int* n_out_view);

//! A dye's local motion recovered from anisotropy measurements.
struct IMPBFFEXPORT WobblingEstimate {
    //! \f$S^{(2)}\f$, \f$\sqrt{r_\infty/r_0}\f$ of the local part.
    double s;
    //! \f$\phi_w\f$, ns: exact for the model (wobbling_correlation_time()).
    double phi_w;
    //! D, 1/ns, from \f$\phi_w\f$ and S.
    double d;
    //! The global rotation removed, ns (0: none).
    double rho_g;
    //! \f$\phi_w\f$ by Perrin's equation for a single-exponential local decay (paper
    //! eq. 8) -- equal to #phi_w where the local decay is one exponential; the
    //! difference is the approximation that equation makes.
    double phi_w_perrin;

    WobblingEstimate() : s(0), phi_w(0), d(0), rho_g(0), phi_w_perrin(0) {}
    IMP_SHOWABLE_INLINE(WobblingEstimate,
                        out << "WobblingEstimate(S=" << s << ", phi_w=" << phi_w
                            << " ns, D=" << d << "/ns, rho_g=" << rho_g << " ns)");
};
IMP_VALUES(WobblingEstimate, WobblingEstimates);

//! Route 2: (S, phi_w, D) from the residual and steady-state anisotropy.
/*!
    \f$S^2 = r_\infty/r_0\f$; then \f$r_{ss} = \frac{1}{\tau}\int_0^\infty r(t)e^{-t/\tau}dt\f$
    with \f$r(t) = r_0 C_2(t) e^{-t/\rho_g}\f$ solved for D (monotone, bisection in
    log D on the exact \f$C_2\f$), and \f$\phi_w = \phi_w(S, D)\f$. #phi_w_perrin is the
    closed form of paper eq. 8,
    \f$r_{ss} = r_0[(1-S^2)/(1+\tau/\phi_{eff}) + S^2/(1+\tau/\rho_g)]\f$,
    \f$1/\phi_{eff} = 1/\phi_w + 1/\rho_g\f$.

    \param[in] r_inf the local residual anisotropy (\f$r_0 S^2\f$), not decayed by global rotation
    \param[in] r_ss steady-state anisotropy
    \param[in] tau donor lifetime (single exponential), ns
    \param[in] r0 fundamental anisotropy
    \param[in] rho_g global rotational correlation time, ns; 0 for none
    \throws IMP::ValueException if r_ss is not between the frozen and the
            infinitely fast local limits
*/
IMPBFFEXPORT WobblingEstimate wobbling_from_steady_state_anisotropy(
        double r_inf, double r_ss, double tau, double r0 = 0.38, double rho_g = 0.0);

//! Route 3: (S, phi_w, D) from the components of a fitted anisotropy decay.
/*!
    \f$r(t) = \sum_i b_i e^{-t/\rho_i}\f$, fitted; the model (paper eq. 6) is
    \f$r_0[(1-S^2)C(t) + S^2]e^{-t/\rho_g}\f$. The slowest component is the global
    one: \f$\rho_g\f$ its correlation time and \f$S^2 = b_g/r_0\f$. Every other component
    is local after removing the global factor,
    \f$1/\phi_{w,i} = 1/\rho_i - 1/\rho_g\f$, and \f$\phi_w\f$ is their amplitude-weighted
    mean -- the integral correlation time of the local part, the quantity
    wobbling_correlation_time() returns. A rigidly bound dye with no global tumbling
    in the window is a slowest component with a very long \f$\rho\f$ (1e30).

    \param[in] amplitudes \f$b_i\f$ (> 0)
    \param[in] correlation_times \f$\rho_i\f$, ns (> 0)
    \param[in] r0 fundamental anisotropy; <= 0 takes \f$\sum_i b_i\f$
    \throws IMP::ValueException with fewer than two components, or a local
            component not faster than the global one
*/
IMPBFFEXPORT WobblingEstimate wobbling_from_anisotropy_decay(
        const std::vector<double>& amplitudes,
        const std::vector<double>& correlation_times, double r0 = 0.0);

IMPBFF_END_NAMESPACE

#endif
