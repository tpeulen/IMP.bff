/**
 *  \file IMP/bff/bayesian/BayesianPolarizedBasis.h
 *  \brief Design matrix of a polarisation-resolved decay over a lifetime x rotation grid.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_BAYESIANPOLARIZEDBASIS_H
#define IMPBFF_BAYESIANPOLARIZEDBASIS_H

#include <IMP/bff/bff_config.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! Columns for a joint VV / VH fit over lifetimes `tau` and rotational correlation times `rho`.
/*! Rows: the VV histogram, then the VH histogram (`2 n`, n = length of each response). Column
    `i * rho.size() + j` is a species with lifetime tau_i and anisotropy r(t) = r0 exp(-t / rho_j):

        VV = e(tau_i) + (2 - 3 l1) r0 e(tau_ij)
        VH = (e(tau_i) - (1 - 3 l2) r0 e(tau_ij)) / g,     1 / tau_ij = 1 / tau_i + 1 / rho_j

    with e(x) the periodic exponential of lifetime x (area x per period) convolved with the channel's
    response shifted by its shift (ns). `rho_j <= 0` is a free rotor (r = 0), `rho_j = inf` a rigid one
    (r = r0). Each column is scaled so that VV + 2 g VH sums to one: an amplitude is the species'
    share of the magic-angle intensity. Responses are used as given (no background removed).
    \throws std::invalid_argument for responses of different length, an empty grid, a non-positive
    lifetime, dt or period, or g <= 0 */
IMPBFFEXPORT std::vector<double> bayesian_polarized_basis(const std::vector<double>& response_vv,
                                                          const std::vector<double>& response_vh,
                                                          double dt, double period, double shift_vv_ns,
                                                          double shift_vh_ns, const std::vector<double>& tau,
                                                          const std::vector<double>& rho, double r0, double g,
                                                          double l1, double l2);

IMPBFF_END_NAMESPACE

#endif /* IMPBFF_BAYESIANPOLARIZEDBASIS_H */
