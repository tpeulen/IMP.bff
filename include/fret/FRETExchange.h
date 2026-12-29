/**
 *  \file IMP/bff/fret/FRETExchange.h
 *  \brief FRET when the labels exchange between states during the lifetime.
 *
 * The usual averages assume one of two limits: either each state holds its rate
 * for the whole excited-state lifetime (*static*), or it reorganises fast enough
 * to average over them (*dynamic*). Between the two, the answer depends on the
 * competition between fluorescence decay and conformational transition, and
 * neither limit is right.
 *
 * #IMP::bff::fret_efficiency_exact_kinetic solves that competition exactly, by
 * integrating the master equation of the labelled population; the three limits
 * are in #IMP::bff::fret_efficiency_regimes for comparison.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#ifndef IMPBFF_FRETEXCHANGE_H
#define IMPBFF_FRETEXCHANGE_H

#include <IMP/bff/bff_config.h>

#include <IMP/bff/util/IMPCompatibility.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The three averaging limits of a FRET pair, side by side.
struct IMPBFFEXPORT FRETRegimes {
    //! Each state keeps its rate for the whole lifetime: average the efficiency.
    double static_efficiency;
    //! Fast enough to average \f$\kappa^2\f$, then convert once.
    double dynamic;
    //! Fast enough to average the *rate*, then convert once.
    double dynamic_plus;
    double kappa2_avg;

    FRETRegimes()
        : static_efficiency(0), dynamic(0), dynamic_plus(0),
          kappa2_avg(2.0 / 3.0) {}

    IMP_SHOWABLE_INLINE(FRETRegimes,
                        out << "FRETRegimes(static=" << static_efficiency
                            << ", dynamic=" << dynamic << ")");
};
IMP_VALUES(FRETRegimes, FRETRegimesList);

//! Gives the FRET efficiency of states that exchange during the donor lifetime.
/*! Solves the rate equations of the excited donor. With the transition
    probability matrix \f$ P \f$ over the time step \f$ \Delta t \f$ the
    exchange rate matrix is \f$ M = (P - I)/\Delta t \f$. The time-integrated
    populations \f$ G \f$ solve
    \f[ (k_0 I + K_{FRET} - M)^T G = w, \quad k_0 = 1/\tau_0, \f]
    where \f$ K_{FRET} \f$ is the diagonal matrix of the FRET rates and
    \f$ w \f$ the populations at excitation. The efficiency is
    \f[ E = \sum_i k_{FRET,i} G_i , \f]
    the fraction of excitations that leave by transfer. `p_matrix[i*n + j]`
    is the probability of the step from state i to state j.

    \param[in] p_matrix transition probabilities over `dt`, flat n x n,
               row-major, each row sums to 1
    \param[in] fret_rates FRET rate of each state, length n, 1/ns
    \param[in] tau0 donor lifetime without acceptor, ns, positive
    \param[in] dt time step of `p_matrix`, ns, positive (default 1)
    \param[in] weights populations of the states at excitation, length n,
               used as given; empty (default) takes the stationary
               distribution of `p_matrix`, normalised to sum 1
    \return the efficiency, between 0 and 1 for normalised weights; 0 when
            `fret_rates` is empty
    \throw IMP::ValueException when `p_matrix` does not have n * n values, `weights` does not have n values, or `tau0` or `dt` is not positive
*/
IMPBFFEXPORT double fret_efficiency_exact_kinetic(
        const std::vector<double>& p_matrix,
        const std::vector<double>& fret_rates, double tau0, double dt = 1.0,
        const std::vector<double>& weights = std::vector<double>());

//! The exact efficiency for two exchanging ensembles.
/*!
    The joint kinetics is the Kronecker product of the two transition matrices,
    which is \f$(n_d n_a)^2\f$ — expensive for large libraries and the reason
    this is not the default.

    \param[in] dist_matrix,kappa2_matrix flat `nd * na`
    \param[in] p_d,p_a transition matrices, flat `nd * nd` and `na * na`
    \param[in] weights_d,weights_a stationary distributions
    \param[in] forster_radius \f$R_0\f$ at \f$\kappa^2 = 2/3\f$, A
    \param[in] tau0 donor lifetime, ns
    \param[in] dt the transition time step, ns
*/
IMPBFFEXPORT double fret_efficiency_exact_kinetic_pair(
        const std::vector<double>& dist_matrix,
        const std::vector<double>& kappa2_matrix,
        const std::vector<double>& p_d, const std::vector<double>& p_a,
        const std::vector<double>& weights_d,
        const std::vector<double>& weights_a, double forster_radius = 52.0,
        double tau0 = 4.0, double dt = 0.1);

//! Gives the FRET efficiency of a set of donor and acceptor states in three averaging limits.
/*! For donor state i and acceptor state j, with the weight
    \f$ w_{ij} = w_{d,i} w_{a,j} \f$, the distance \f$ R_{ij} \f$ and the
    orientation factor \f$ \kappa^2_{ij} \f$, the rate relative to the donor
    decay rate is
    \f[ \rho_{ij} = \frac{3}{2} \kappa^2_{ij} (R_0 / R_{ij})^6 . \f]
    The three limits are
    \f[ E_{static} = \sum_{ij} w_{ij} \frac{\rho_{ij}}{1 + \rho_{ij}}, \quad
        E_{dynamic} = \sum_{ij} w_{ij} \frac{\rho'_{ij}}{1 + \rho'_{ij}}, \quad
        E_{dynamic+} = \frac{\langle\rho\rangle}{1 + \langle\rho\rangle} \f]
    with \f$ \rho'_{ij} = \frac{3}{2} \langle\kappa^2\rangle (R_0/R_{ij})^6 \f$,
    \f$ \langle\kappa^2\rangle = \sum_{ij} w_{ij} \kappa^2_{ij} \f$ and
    \f$ \langle\rho\rangle = \sum_{ij} w_{ij} \rho_{ij} \f$. Static: every
    state keeps its rate during the donor lifetime. Dynamic: the orientation
    averages, the distance does not. Dynamic+: the rate itself averages.
    The weights are used as given; give weights that sum to 1 per label.

    \param[in] dist_matrix distances \f$ R_{ij} \f$, flat n_donor x
               n_acceptor, row-major, Angstrom
    \param[in] kappa2_matrix orientation factors, same shape
    \param[in] weights_d weight of each donor state, length n_donor
    \param[in] weights_a weight of each acceptor state, length n_acceptor
    \param[in] forster_radius \f$ R_0 \f$ for \f$ \kappa^2 = 2/3 \f$,
               Angstrom (default 52)
    \return #IMP::bff::FRETRegimes with `static_efficiency`, `dynamic`,
            `dynamic_plus` and `kappa2_avg`; with an empty weight array the
            three efficiencies are 0 and `kappa2_avg` is 2/3
    \throw IMP::ValueException when a matrix does not have n_donor * n_acceptor values
*/
IMPBFFEXPORT FRETRegimes fret_efficiency_regimes(
        const std::vector<double>& dist_matrix,
        const std::vector<double>& kappa2_matrix,
        const std::vector<double>& weights_d,
        const std::vector<double>& weights_a, double forster_radius = 52.0);

IMPBFF_END_NAMESPACE

#endif //IMPBFF_FRETEXCHANGE_H
