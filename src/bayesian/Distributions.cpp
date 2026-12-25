/**
 * \file Distributions.cpp
 * \brief Probability distributions used by the dye and linker models.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/bayesian/Distributions.h>
#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/bff/internal/Normalize.h>
#include <IMP/bff/internal/OutputView.h>
#include <IMP/bff/internal/DistanceKernels.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

IMPBFF_BEGIN_NAMESPACE

//! The vector kernel behind the public (void, view-publishing) wrapper.
/*! Kept private so the skew and two-Gaussian kernels can reuse the normal
    density without allocating a second managed view. */
std::vector<double> normal_density(const std::vector<double>& x, double loc,
                                   double scale) {
    return internal::normal_density_t<double>(x, loc, scale);
}

void poisson_0toN(double lam, int n, double** out_view, int* n_out_view) {
    std::vector<double> p;
    if (n > 0) {
        p.assign(static_cast<std::size_t>(n), 0.0);
        p[0] = std::exp(-lam);
        for (std::size_t i = 1; i < p.size(); ++i) {
            p[i] = p[i - 1] * lam / static_cast<double>(i);
        }
    }
    internal::copy_to_view(p, out_view, n_out_view);
}

void normal_distribution(const std::vector<double>& x, double loc,
                         double scale, bool norm,
                         double** out_view, int* n_out_view) {
    std::vector<double> y(x.size(), 0.0);
    if (scale != 0.0) {
        const double a = 1.0 / (std::sqrt(2.0 * M_PI) * scale);
        const double two_s2 = 2.0 * scale * scale;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double d = x[i] - loc;
            y[i] = a * std::exp(-(d * d) / two_s2);
        }
        if (norm) internal::normalize_sum(y);
    }
    internal::copy_to_view(y, out_view, n_out_view);
}

double normal_log_density(double value, double loc, double scale) {
    if (!std::isfinite(value)) {
        IMP_THROW("normal_log_density: value must be finite", IMP::ValueException);
    }
    if (!std::isfinite(loc)) {
        IMP_THROW("normal_log_density: loc must be finite", IMP::ValueException);
    }
    if (!std::isfinite(scale) || scale <= 0.0) {
        IMP_THROW("normal_log_density: scale must be finite and > 0",
                  IMP::ValueException);
    }

    const double standardized_residual = (value - loc) / scale;
    return -0.5 * standardized_residual * standardized_residual -
           std::log(scale) - 0.5 * std::log(2.0 * std::acos(-1.0));
}

std::vector<double> generalized_normal_density_impl(
        const std::vector<double>& x, double loc, double scale, double shape,
        bool norm) {
    return internal::generalized_normal_density_t<double>(x, loc, scale, shape, norm);
}

void generalized_normal_distribution(const std::vector<double>& x, double loc,
                                     double scale, double shape, bool norm,
                                     double** out_view, int* n_out_view) {
    internal::copy_to_view(
            generalized_normal_density_impl(x, loc, scale, shape, norm),
            out_view, n_out_view);
}

std::vector<double> distance_between_gaussian_impl(
        const std::vector<double>& distances, double separation_distance,
        double sigma) {
    // `> 0` rather than `!= 0`: the reference selects the coincident branch
    // for every non-positive separation, and the separated branch divides by
    // it. The arithmetic is internal/DistanceKernels.h's, shared with the
    // derivatives the distance nodes report.
    return internal::distance_between_gaussian_t<double>(distances, separation_distance,
                                                         sigma);
}

void distance_between_gaussian(const std::vector<double>& distances,
                               double separation_distance, double sigma,
                               bool normalize,
                               double** out_view, int* n_out_view) {
    std::vector<double> pr =
            distance_between_gaussian_impl(distances, separation_distance, sigma);
    if (sigma != 0.0 && normalize) internal::normalize_sum(pr);
    internal::copy_to_view(pr, out_view, n_out_view);
}


std::vector<double> gaussian_distance_mixture_impl(
        const std::vector<double>& axis, const std::vector<double>& means,
        const std::vector<double>& sigmas, const std::vector<double>& shapes,
        const std::vector<double>& amplitudes, int kernel,
        bool normalize_components, bool normalize) {
    std::vector<double> density(axis.size(), 0.0);
    for (std::size_t c = 0; c < means.size(); ++c) {
        const double sigma = c < sigmas.size() ? sigmas[c] : 0.0;
        const double amplitude = c < amplitudes.size() ? amplitudes[c] : 0.0;
        std::vector<double> component;
        if (kernel == GAUSSIAN_MIXTURE_DISTANCE_BETWEEN_GAUSSIANS) {
            component = internal::distance_between_gaussian_component_t<double>(
                    axis, means[c], sigma);
            if (normalize_components) internal::normalize_sum(component);
        } else if (kernel == GAUSSIAN_MIXTURE_NORMAL) {
            component = sigma >= 0.0
                    ? internal::component_weights_t(
                              axis, means[c], sigma,
                              [](const std::vector<double>& x, double m, double s) {
                                  return normal_density(x, m, s);
                              })
                    : std::vector<double>(axis.size(), 0.0);
            if (normalize_components) internal::normalize_sum(component);
        } else {
            const double shape = c < shapes.size() ? shapes[c] : 0.0;
            // Not normalised, the density has no 1 / sigma: its values are
            // asked for, not the weights of a component.
            component = normalize_components
                    ? internal::generalized_normal_component_t<double>(
                              axis, means[c], sigma, shape)
                    : generalized_normal_density_impl(axis, means[c], sigma,
                                                      shape, false);
        }
        for (std::size_t j = 0; j < axis.size(); ++j) {
            density[j] += amplitude * component[j];
        }
    }
    if (normalize) internal::normalize_sum(density);
    return density;
}

void gaussian_distance_mixture(
        const std::vector<double>& axis, const std::vector<double>& means,
        const std::vector<double>& sigmas, const std::vector<double>& shapes,
        const std::vector<double>& amplitudes, int kernel,
        bool normalize_components, bool normalize,
        double** out_view, int* n_out_view) {
    internal::copy_to_view(
            gaussian_distance_mixture_impl(axis, means, sigmas, shapes,
                                           amplitudes, kernel,
                                           normalize_components, normalize),
            out_view, n_out_view);
}

IMPBFF_END_NAMESPACE
