/**
 * \file FRETOrientationFactor.cpp
 * \brief The FRET orientation factor kappa^2, from geometry and from wobbling.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/fret/FRETOrientationFactor.h>
#include <IMP/bff/fret/FRETDyeWobbling.h>
#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/bff/internal/OutputView.h>
#include <IMP/bff/internal/AxisQuadrature.h>

// The RNG. A byte-identical copy of tttrlib's
// `modules/math/include/Random.h`, kept in step by
// `test/photophysics/test_orientation_random_copy_is_identical.py` -- the
// same arrangement, and for the same reasons, as the decay kernels (see
// `src/TCSPCDecay.cpp`). Only the header-only pieces are used; nothing here
// links tttrlib. The two Monte-Carlo samplers below (wobbling_kappa2_distribution
// and sample_kappa2_diffusion_with_traps) draw through it rather than a local
// std::mt19937_64 so their randomness follows the rest of the app's
// TTTR_RNG_SEED / TTTR_RNG_ENGINE discipline instead of a third, independent
// generator.
#include <IMP/bff/internal/Random.h>
#include <IMP/bff/learn/NeuralNet.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>

IMPBFF_BEGIN_NAMESPACE

namespace {
//! Second-rank Legendre polynomial of a cosine, P2(cos x).
inline double p2_of_angle(double x) {
    const double c = std::cos(x);
    return (3.0 * c * c - 1.0) / 2.0;
}

//! Bin into edges that are uniform by construction; the last edge is inclusive.
void accumulate(std::vector<double>& hist, const std::vector<double>& scale,
                double value, double weight) {
    if (scale.size() < 2) return;
    const double lo = scale.front(), hi = scale.back();
    if (value < lo || value > hi) return;
    const double step = (hi - lo) / static_cast<double>(scale.size() - 1);
    std::size_t k = static_cast<std::size_t>((value - lo) / step);
    if (k >= hist.size()) k = hist.size() - 1;   // the closed right edge
    hist[k] += weight;
}

std::vector<double> bin_edges(int n_bins, double k2_min, double k2_max) {
    std::vector<double> scale;
    if (n_bins < 2) return scale;
    const double step = (k2_max - k2_min) / (n_bins - 1);
    scale.reserve(n_bins);
    for (int i = 0; i < n_bins; ++i) scale.push_back(k2_min + i * step);
    return scale;
}
}  // namespace

double wobbling_kappa2(double delta, double sD2, double sA2,
                       double beta1, double beta2) {
    const double s2delta = p2_of_angle(delta);
    const double s2beta1 = p2_of_angle(beta1);
    const double s2beta2 = p2_of_angle(beta2);
    return 2.0 / 3.0 * (
            1.0
            + sD2 * s2beta1
            + sA2 * s2beta2
            + sD2 * sA2 * (
                    s2delta
                    + 6.0 * s2beta1 * s2beta2
                    + 1.0
                    + 2.0 * s2beta1
                    + 2.0 * s2beta2
                    - 9.0 * std::cos(beta1) * std::cos(beta2) * std::cos(delta)
            )
    );
}

std::vector<double> dipole_kappa_distance(
        const std::vector<double>& d1, const std::vector<double>& d2,
        const std::vector<double>& a1, const std::vector<double>& a2) {
    double muD[3], muA[3], dM[3], aM[3], rda[3];
    double dD = 0.0, dA = 0.0;
    for (int i = 0; i < 3; ++i) {
        dD += (d1[i] - d2[i]) * (d1[i] - d2[i]);
        dA += (a1[i] - a2[i]) * (a1[i] - a2[i]);
    }
    dD = std::sqrt(dD);
    dA = std::sqrt(dA);
    for (int i = 0; i < 3; ++i) {
        muD[i] = (d2[i] - d1[i]) / dD;
        muA[i] = (a2[i] - a1[i]) / dA;
        dM[i] = d1[i] + dD * muD[i] / 2.0;
        aM[i] = a1[i] + dA * muA[i] / 2.0;
        rda[i] = dM[i] - aM[i];
    }
    const double dRDA = std::sqrt(rda[0] * rda[0] + rda[1] * rda[1] + rda[2] * rda[2]);
    double mu_dot = 0.0, d_dot_n = 0.0, a_dot_n = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double n = rda[i] / dRDA;
        mu_dot += muD[i] * muA[i];
        d_dot_n += muD[i] * n;
        a_dot_n += muA[i] * n;
    }
    return {dRDA, mu_dot - 3.0 * d_dot_n * a_dot_n};
}

void Kappa2Distribution::get_values(double** out_view, int* n_out_view) const {
    internal::copy_to_view(values, out_view, n_out_view);
}

void Kappa2Distribution::get_weights(double** out_view, int* n_out_view) const {
    internal::copy_to_view(weights, out_view, n_out_view);
}

void Kappa2Distribution::get_scale(double** out_view, int* n_out_view) const {
    internal::copy_to_view(scale, out_view, n_out_view);
}

void Kappa2Distribution::get_hist(double** out_view, int* n_out_view) const {
    internal::copy_to_view(hist, out_view, n_out_view);
}

Kappa2Distribution wobbling_kappa2_distribution_delta(
        double delta, double sD2, double sA2, double step,
        int n_bins, double k2_min, double k2_max) {
    Kappa2Distribution out;
    std::vector<double>& k2_scale = out.scale;
    std::vector<double>& k2_hist = out.hist;
    k2_scale = bin_edges(n_bins, k2_min, k2_max);
    k2_hist.assign(k2_scale.empty() ? 0 : k2_scale.size() - 1, 0.0);

    const double d_rad = step * M_PI / 180.0;
    std::vector<double> beta1, phi;
    for (double b = 0.001; b < M_PI / 2.0; b += d_rad) beta1.push_back(b);
    for (double p = 0.001; p < 2.0 * M_PI; p += d_rad) phi.push_back(p);

    std::vector<double> k2(beta1.size() * phi.size(), 0.0);
    std::vector<double> w(k2.size(), 0.0);
    const double sd = std::sin(delta), cd = std::cos(delta);
    for (std::size_t i = 0; i < beta1.size(); ++i) {
        const double cb = std::cos(beta1[i]), sb = std::sin(beta1[i]);
        // d1 is the donor axis; n1, n2 span the cone that phi sweeps.
        const double d1[3] = {cb, 0.0, sb};
        const double n1[3] = {-sb, 0.0, cb};
        const double n2[3] = {0.0, 1.0, 0.0};
        const double weight = std::sin(beta1[i]);   // the solid-angle element
        for (std::size_t j = 0; j < phi.size(); ++j) {
            const double cp = std::cos(phi[j]), sp = std::sin(phi[j]);
            // R_DA is along x, so beta2 needs only the x component of d2.
            //
            // Signed: beta2 runs over (0, pi). The cross term of eq. 9,
            // cos(beta1) cos(beta2) cos(delta), is only invariant when an axis
            // and delta flip together, so folding beta2 into (0, pi/2) on its
            // own made that term one-signed and biased every mean -- for a
            // fixed delta and an isotropic R_DA the mean came out 0.707 where
            // an independent Monte Carlo over the same geometry gives 0.668.
            const double d2x = (n1[0] * cp + n2[0] * sp) * sd + d1[0] * cd;
            const double beta2 = std::acos(std::max(-1.0, std::min(1.0, d2x)));
            const double v = wobbling_kappa2(delta, sD2, sA2, beta1[i], beta2);
            k2[i * phi.size() + j] = v;
            w[i * phi.size() + j] = weight;
            accumulate(k2_hist, k2_scale, v, weight);
        }
    }
    out.values.swap(k2);
    out.weights.swap(w);
    return out;
}

Kappa2Distribution wobbling_kappa2_distribution(
        double sD2, double sA2, int n_bins, double k2_min, double k2_max,
        int n_samples, int seed) {
    Kappa2Distribution out;
    std::vector<double>& k2_scale = out.scale;
    std::vector<double>& k2_hist = out.hist;
    k2_scale = bin_edges(n_bins, k2_min, k2_max);
    k2_hist.assign(k2_scale.empty() ? 0 : k2_scale.size() - 1, 0.0);

    std::vector<double> k2(std::max(0, n_samples), 0.0);
    // The centralized RNG (see the file header), seeded from the caller's
    // seed. Stream 0: donor and acceptor draws interleave on a single stream
    // rather than each getting their own, matching the loop order below.
    tttrlib::Random rng;
    rng.seed(static_cast<std::uint32_t>(seed));
    // Three standard normals, normalised: the only cheap way to hit the sphere
    // uniformly. Normalising three *uniform* variates gives the cube's positive
    // octant instead.
    for (int i = 0; i < n_samples; ++i) {
        double d1[3], d2[3], n1 = 0.0, n2 = 0.0;
        for (int c = 0; c < 3; ++c) {
            d1[c] = rng.normal();
            d2[c] = rng.normal();
            n1 += d1[c] * d1[c];
            n2 += d2[c] * d2[c];
        }
        n1 = std::sqrt(n1);
        n2 = std::sqrt(n2);
        double dot = 0.0;
        for (int c = 0; c < 3; ++c) dot += (d1[c] / n1) * (d2[c] / n2);
        // R_DA is along x by assumption, so beta is the angle to the x axis.
        const double delta = std::acos(std::max(-1.0, std::min(1.0, dot)));
        const double beta1 = std::acos(std::max(-1.0, std::min(1.0, d1[0] / n1)));
        const double beta2 = std::acos(std::max(-1.0, std::min(1.0, d2[0] / n2)));
        const double v = wobbling_kappa2(delta, sD2, sA2, beta1, beta2);
        k2[i] = v;
        accumulate(k2_hist, k2_scale, v, 1.0);
    }
    // Uniform samples on the sphere: every one counts the same.
    out.weights.assign(k2.size(), 1.0);
    out.values.swap(k2);
    return out;
}


void sample_kappa2_diffusion_with_traps(
        double sD2, double sA2, double fret_efficiency,
        int n_samples, int n_bins, double k2_min, double k2_max, int seed,
        double** out_view, int* n_out_view) {
    if (n_samples < 0) n_samples = 0;
    if (n_bins < 2) n_bins = 2;
    const std::size_t n_edges = static_cast<std::size_t>(n_bins);
    const std::size_t n_counts = n_edges - 1;
    double* out = internal::new_double_view(
            n_edges + n_counts + static_cast<std::size_t>(n_samples),
            out_view, n_out_view);
    if (out == nullptr) return;

    const double step = (k2_max - k2_min) / (n_bins - 1);
    for (std::size_t i = 0; i < n_edges; ++i) out[i] = k2_min + step * i;
    double* counts = out + n_edges;
    double* samples = counts + n_counts;

    // Three standard normals per direction. Normalising a *uniform* draw fills
    // the cube's positive octant rather than the sphere, and that halved
    // <kappa^2> to 0.333 in the isotropic limit where it must be exactly 2/3.
    // The centralized RNG (see the file header); a negative seed asks for a
    // non-deterministic draw, same convention as the caller-facing seed
    // argument had under std::mt19937_64.
    tttrlib::Random rng;
    rng.seed(seed < 0 ? static_cast<std::uint32_t>(std::random_device{}())
                       : static_cast<std::uint32_t>(seed));
    const double x = 1.0 / fret_efficiency - 1.0;

    for (int i = 0; i < n_samples; ++i) {
        double d[3], a[3];
        for (int k = 0; k < 3; ++k) { d[k] = rng.normal(); a[k] = rng.normal(); }
        const double nd = std::sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
        const double na = std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
        const double dot = d[0]*a[0] + d[1]*a[1] + d[2]*a[2];
        // R_DA is taken along x, so each beta is the angle to that axis.
        const double delta = std::acos(dot / (nd * na));
        const double beta1 = std::acos(d[0] / nd);
        const double beta2 = std::acos(a[0] / na);

        const double k2_tf = wobbling_kappa2(delta, 1.0, 0.0, beta1, beta2);
        const double k2_ft = wobbling_kappa2(delta, 0.0, 1.0, beta1, beta2);
        const double k2_tt = wobbling_kappa2(delta, 1.0, 1.0, beta1, beta2);

        // The four sub-populations -- donor free or trapped against acceptor
        // free or trapped -- combined into one efficiency, then inverted back
        // into the single kappa^2 that would have produced it.
        const double two_thirds = 2.0 / 3.0;
        const double e = (1.0 - sD2) * (1.0 - sA2) / (1.0 + x)
                       + sD2 * sA2 / (1.0 + two_thirds / k2_tt * x)
                       + sD2 * (1.0 - sA2) / (1.0 + two_thirds / k2_tf * x)
                       + (1.0 - sD2) * sA2 / (1.0 + two_thirds / k2_ft * x);
        samples[i] = two_thirds * x / (1.0 / e - 1.0);
    }

    // numpy's histogram convention: bins are half-open except the last, which
    // is closed, so a sample exactly at k2_max lands in it rather than nowhere.
    for (int i = 0; i < n_samples; ++i) {
        const double v = samples[i];
        if (v < out[0] || v > out[n_edges - 1]) continue;
        std::size_t b = 0;
        while (b + 1 < n_counts && v >= out[b + 1]) ++b;
        counts[b] += 1.0;
    }
}

void kappa2_dipole_matrix(const std::vector<double>& mu_donor,
                         const std::vector<double>& mu_acceptor,
                         const std::vector<double>& r_vectors,
                         double** out_view, int* n_out_view) {
    const std::size_t nd = mu_donor.size() / 3;
    const std::size_t na = mu_acceptor.size() / 3;
    double* out = internal::new_double_view(nd * na, out_view, n_out_view);
    if (out == nullptr) return;
    for (std::size_t i = 0; i < nd; ++i) {
        const double* md = &mu_donor[3 * i];
        for (std::size_t j = 0; j < na; ++j) {
            const double* ma = &mu_acceptor[3 * j];
            const std::size_t base = 3 * (i * na + j);
            if (base + 2 >= r_vectors.size()) continue;
            const double rx = r_vectors[base + 0];
            const double ry = r_vectors[base + 1];
            const double rz = r_vectors[base + 2];
            const double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
            // A zero separation contributes zero rather than a division by
            // zero: coincident states are reachable and are not an error.
            const double ux = rn > 0.0 ? rx / rn : 0.0;
            const double uy = rn > 0.0 ? ry / rn : 0.0;
            const double uz = rn > 0.0 ? rz / rn : 0.0;
            const double cos_da = md[0]*ma[0] + md[1]*ma[1] + md[2]*ma[2];
            const double cos_dr = md[0]*ux + md[1]*uy + md[2]*uz;
            const double cos_ar = ma[0]*ux + ma[1]*uy + ma[2]*uz;
            const double k = cos_da - 3.0 * cos_dr * cos_ar;
            out[i * na + j] = k * k;
        }
    }
}

void isotropic_kappa2_density(const std::vector<double>& k2,
                              double** out_view, int* n_out_view) {
    double* out = internal::new_double_view(k2.size(), out_view, n_out_view);
    if (out == nullptr) return;
    const double s3 = std::sqrt(3.0);
    for (std::size_t i = 0; i < k2.size(); ++i) {
        const double k = std::sqrt(k2[i]);
        if (k >= 0.0 && k <= 1.0) {
            out[i] = 0.5 / (s3 * k) * std::log(2.0 + s3);
        } else if (k > 1.0 && k <= 2.0) {
            out[i] = 0.5 / (s3 * k) * std::log((2.0 + s3) / (k + std::sqrt(k * k - 1.0)));
        } else {
            out[i] = 0.0;
        }
    }
}


void kappa2_distance_ratio_transform(const std::vector<double>& k2_amp,
                              const std::vector<double>& k2_val, int n_bins,
                              double** out_view, int* n_out_view) {
    if (k2_amp.size() != k2_val.size()) {
        IMP_THROW("k2_amp and k2_val must have the same shape.",
                  IMP::ValueException);
    }
    for (std::size_t i = 0; i < k2_val.size(); ++i) {
        if (k2_val[i] <= 0.0) {
            IMP_THROW("k2_val must be strictly positive (kappa^2 > 0).",
                      IMP::ValueException);
        }
        if (k2_amp[i] < 0.0) {
            IMP_THROW("k2_amp must be non-negative.", IMP::ValueException);
        }
    }
    double total = 0.0;
    for (std::size_t i = 0; i < k2_amp.size(); ++i) total += k2_amp[i];
    if (total <= 0.0) {
        IMP_THROW("Total amplitude must be positive.", IMP::ValueException);
    }
    if (n_bins < 1) n_bins = 1;

    const std::size_t n = k2_val.size();
    std::vector<double> w(n), r(n);
    double k2_mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        w[i] = k2_amp[i] / total;
        k2_mean += w[i] * k2_val[i];
    }
    // The change of variable, with its Jacobian. Carrying the weights across
    // unchanged would be wrong wherever the mapping is non-linear, which is
    // everywhere: |dk2/dr| = 6 <k2> / r^7.
    double wj_total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        r[i] = std::pow(k2_mean / k2_val[i], 1.0 / 6.0);
        w[i] *= 6.0 * k2_mean / std::pow(r[i], 7.0);
        wj_total += w[i];
    }
    if (wj_total > 0.0) {
        for (std::size_t i = 0; i < n; ++i) w[i] /= wj_total;
    }

    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&r](std::size_t a, std::size_t b) { return r[a] < r[b]; });
    std::vector<double> rs(n), ws(n);
    for (std::size_t i = 0; i < n; ++i) { rs[i] = r[order[i]]; ws[i] = w[order[i]]; }

    // A 5 % margin either side, clamped at zero: the transformed points are
    // not uniformly spaced, and an axis that stopped exactly at the extremes
    // would put half the end bins' mass outside it.
    double r_min = rs.front(), r_max = rs.back();
    const double span = r_max - r_min;
    r_min = std::max(0.0, r_min - 0.05 * span);
    r_max = r_max + 0.05 * span;

    double* out = internal::new_double_view(2 * static_cast<std::size_t>(n_bins) + 1,
                                            out_view, n_out_view);
    if (out == nullptr) return;
    double* axis = out;
    double* interp = out + n_bins;
    const double step = n_bins > 1 ? (r_max - r_min) / (n_bins - 1) : 0.0;
    for (int b = 0; b < n_bins; ++b) {
        const double x = n_bins > 1 ? r_min + step * b : r_min;
        axis[b] = x;
        // **Zero** outside the sampled range, not clamped to the end value.
        // The 5 % margin above puts the first and last bins outside it by
        // construction, so clamping instead would plant the extreme weight on
        // a ratio no kappa^2 in the input maps to.
        if (x < rs.front() || x > rs.back()) {
            interp[b] = 0.0;
        } else {
            const std::size_t hi = static_cast<std::size_t>(
                    std::upper_bound(rs.begin(), rs.end(), x) - rs.begin());
            const std::size_t lo = hi - 1;
            const double dx = rs[hi] - rs[lo];
            const double t = dx > 0.0 ? (x - rs[lo]) / dx : 0.0;
            interp[b] = ws[lo] + t * (ws[hi] - ws[lo]);
        }
    }
    // Renormalised *after* interpolation, not before: resampling onto a
    // uniform axis does not preserve the sum, and the caller is handed a
    // distribution.
    double interp_total = 0.0;
    for (int b = 0; b < n_bins; ++b) interp_total += interp[b];
    if (interp_total > 0.0) {
        for (int b = 0; b < n_bins; ++b) interp[b] /= interp_total;
    }
    out[2 * n_bins] = k2_mean;
}

double kappa2_isotropic() { return 2.0 / 3.0; }

std::vector<double> s2_delta_from_anisotropy(double s2_donor,
                                             double s2_acceptor,
                                             double r_inf_AD, double r_0) {
    const double s2_delta = r_inf_AD / (r_0 * s2_donor * s2_acceptor);
    std::vector<double> out(2);
    out[0] = s2_delta;
    out[1] = std::acos(std::sqrt((2.0 * s2_delta + 1.0) / 3.0));
    return out;
}

namespace {
//! One step of rotational diffusion on the unit sphere: a tangent Gaussian step taken
//! along the geodesic (the exponential map), so the angle turned is exactly
//! |sigma P_perp xi| -- normalising mu + sigma P_perp xi instead shortens every step
//! and slows the diffusion by O(D dt).
inline void rotate(double* mu, double sigma, tttrlib::Random& rng) {
    if (sigma <= 0.0) return;
    double xi[3] = {rng.normal(), rng.normal(), rng.normal()};
    const double along = xi[0] * mu[0] + xi[1] * mu[1] + xi[2] * mu[2];
    double v[3], vn = 0.0;
    for (int c = 0; c < 3; ++c) {
        v[c] = sigma * (xi[c] - along * mu[c]);
        vn += v[c] * v[c];
    }
    vn = std::sqrt(vn);
    if (vn <= 0.0) return;
    const double cs = std::cos(vn), sn = std::sin(vn) / vn;
    double n = 0.0;
    for (int c = 0; c < 3; ++c) {
        mu[c] = cs * mu[c] + sn * v[c];
        n += mu[c] * mu[c];
    }
    n = 1.0 / std::sqrt(n);  // rounding only
    for (int c = 0; c < 3; ++c) mu[c] *= n;
}

//! kappa^2 with R_DA along x.
inline double kappa2_x(const double* d, const double* a) {
    const double k = d[0] * a[0] + d[1] * a[1] + d[2] * a[2] - 3.0 * d[0] * a[0];
    return k * k;
}

inline void isotropic_unit(double* mu, tttrlib::Random& rng) {
    double n = 0.0;
    for (int c = 0; c < 3; ++c) { mu[c] = rng.normal(); n += mu[c] * mu[c]; }
    n = 1.0 / std::sqrt(n);
    for (int c = 0; c < 3; ++c) mu[c] *= n;
}

// The surrogate's trained range in log10(T D), and its histogram.
const double SURROGATE_LOG_MIN = -3.0;
const double SURROGATE_LOG_MAX = 2.0;
const int SURROGATE_BINS = 120;
}  // namespace

double Kappa2Motion::get_kappa2_axes() const {
    if (random_axes) return 2.0 / 3.0;
    const double k = std::sin(theta_donor) * std::sin(theta_acceptor) * std::cos(phi_axes)
                     - 2.0 * std::cos(theta_donor) * std::cos(theta_acceptor);
    return k * k;
}

double Kappa2Motion::get_mean_kappa2() const {
    if (random_axes) return 2.0 / 3.0;
    const double cd = std::cos(theta_donor), ca = std::cos(theta_acceptor);
    const double sd = s_donor, sa = s_acceptor;
    return 2.0 / 3.0 * (1.0 - sd) * (1.0 - sa)
           + (1.0 - sd) * sa * (1.0 + 3.0 * ca * ca) / 3.0
           + sd * (1.0 - sa) * (1.0 + 3.0 * cd * cd) / 3.0
           + sd * sa * get_kappa2_axes();
}

double wobbling_potential_strength(double s) {
    if (!(s >= 0.0) || !(s <= 0.999))
        IMP_THROW("wobbling_potential_strength: S must be in [0, 0.999]", IMP::ValueException);
    if (s == 0.0) return 0.0;
    const auto& q = internal::axis_quadrature();
    double k = s < 0.5 ? 5.0 * s : 1.0 / (1.0 - s);
    for (int it = 0; it < 200; ++it) {
        // moments of P2 under exp(k (P2 - 1)), shifted for overflow
        double z = 0.0, m1 = 0.0, m2 = 0.0;
        for (const auto& n : q) {
            const double p2 = 1.5 * n.first * n.first - 0.5;
            const double e = n.second * std::exp(k * (p2 - 1.0));
            z += e; m1 += e * p2; m2 += e * p2 * p2;
        }
        m1 /= z; m2 /= z;
        const double var = std::max(m2 - m1 * m1, 1e-300);
        double step = (m1 - s) / var;
        double k_new = k - step;
        if (k_new <= 0.0) k_new = 0.5 * k;
        if (std::fabs(k_new - k) < 1e-13 * std::max(1.0, k)) { k = k_new; break; }
        k = k_new;
    }
    return k;
}

namespace {
//! One dye: its motion, and the per-step constants.
struct DyeWalk {
    double d = 0.0, s = 0.0, k = 0.0;
    bool frozen = false, restricted = false;
    double sigma = 0.0, drift = 0.0;
    double axis[3] = {1.0, 0.0, 0.0};

    void setup(double d_, double s_) {
        d = d_; s = s_;
        frozen = s >= 1.0;
        restricted = s > 0.0 && !frozen;
        k = restricted ? wobbling_potential_strength(std::min(s, 0.999)) : 0.0;
    }
    //! The rate that bounds the step: D (1 + k).
    double rate() const { return frozen ? 0.0 : d * (1.0 + k); }
    void set_dt(double dt) {
        sigma = std::sqrt(2.0 * d * dt);
        drift = 3.0 * k * d * dt;
    }
    //! Equilibrium start about the axis: c = cos(beta) ~ exp(1.5 k c^2) on [0, 1] by
    //! rejection from the proposal ~ exp(1.5 k c) (c^2 <= c), acceptance exp(-a c (1-c)).
    void start(double* mu, tttrlib::Random& rng) const {
        if (frozen) { for (int c = 0; c < 3; ++c) mu[c] = axis[c]; return; }
        if (!restricted) { isotropic_unit(mu, rng); return; }
        const double a = 1.5 * k;
        double c = 0.0;
        for (;;) {
            const double u = rng.random_open();
            c = 1.0 + std::log1p(-u * (-std::expm1(-a))) / a;
            if (rng.random() < std::exp(-a * c * (1.0 - c))) break;
        }
        c = std::min(1.0, std::max(0.0, c));
        const double phi = 2.0 * M_PI * rng.random();
        double e1[3], e2[3];
        frame(e1, e2);
        const double sn = std::sqrt(std::max(0.0, 1.0 - c * c));
        for (int j = 0; j < 3; ++j)
            mu[j] = c * axis[j] + sn * (std::cos(phi) * e1[j] + std::sin(phi) * e2[j]);
    }
    void frame(double* e1, double* e2) const {
        // any unit vector perpendicular to the axis, and the third
        const double* a = axis;
        double t[3] = {0.0, 0.0, 0.0};
        t[std::fabs(a[0]) < 0.9 ? 0 : 1] = 1.0;
        const double ta = t[0] * a[0] + t[1] * a[1] + t[2] * a[2];
        double n = 0.0;
        for (int j = 0; j < 3; ++j) { e1[j] = t[j] - ta * a[j]; n += e1[j] * e1[j]; }
        n = 1.0 / std::sqrt(n);
        for (int j = 0; j < 3; ++j) e1[j] *= n;
        e2[0] = a[1] * e1[2] - a[2] * e1[1];
        e2[1] = a[2] * e1[0] - a[0] * e1[2];
        e2[2] = a[0] * e1[1] - a[1] * e1[0];
    }
    //! One step. Free: rotate() exactly. Restricted: the tangent noise plus the drift
    //! of the potential, along the geodesic, accepted by Metropolis--Hastings.
    void step(double* mu, tttrlib::Random& rng) const {
        if (frozen) return;
        if (!restricted) { rotate(mu, sigma, rng); return; }
        if (sigma <= 0.0) return;
        double xi[3] = {rng.normal(), rng.normal(), rng.normal()};
        const double along = xi[0] * mu[0] + xi[1] * mu[1] + xi[2] * mu[2];
        const double ca = axis[0] * mu[0] + axis[1] * mu[1] + axis[2] * mu[2];
        double v[3], noise2 = 0.0, vn = 0.0;
        for (int c = 0; c < 3; ++c) {
            const double nz = sigma * (xi[c] - along * mu[c]);
            noise2 += nz * nz;
            v[c] = nz + drift * ca * (axis[c] - ca * mu[c]);
            vn += v[c] * v[c];
        }
        vn = std::sqrt(vn);
        if (vn <= 0.0) return;
        const double cs = std::cos(vn), sn = std::sin(vn);
        double prop[3], n = 0.0;
        for (int c = 0; c < 3; ++c) {
            prop[c] = cs * mu[c] + sn * v[c] / vn;
            n += prop[c] * prop[c];
        }
        n = 1.0 / std::sqrt(n);
        for (int c = 0; c < 3; ++c) prop[c] *= n;
        // Metropolis--Hastings on the proposal (MALA on the sphere): the equilibrium is
        // exactly exp(k P2), whatever the step. The reverse move is the geodesic back,
        // w = -|v| (d/ds of the geodesic at its end); the exponential map's Jacobian
        // depends on |v| only and cancels.
        const double cp = axis[0] * prop[0] + axis[1] * prop[1] + axis[2] * prop[2];
        double rev2 = 0.0;
        for (int c = 0; c < 3; ++c) {
            const double w = -vn * (-sn * mu[c] + cs * v[c] / vn);
            const double r = w - drift * cp * (axis[c] - cp * prop[c]);
            rev2 += r * r;
        }
        const double s2 = sigma * sigma;
        const double log_alpha = 1.5 * k * (cp * cp - ca * ca) + (noise2 - rev2) / (2.0 * s2);
        if (log_alpha < 0.0 && rng.random() >= std::exp(log_alpha)) return;
        for (int c = 0; c < 3; ++c) mu[c] = prop[c];
    }
};

void check_motion(const char* who, const Kappa2Motion& m, double max_step) {
    if (!(m.d_donor >= 0.0) || !(m.d_acceptor >= 0.0))
        IMP_THROW(who << ": diffusion coefficients must be >= 0", IMP::ValueException);
    if (!(m.s_donor >= 0.0 && m.s_donor <= 1.0) || !(m.s_acceptor >= 0.0 && m.s_acceptor <= 1.0))
        IMP_THROW(who << ": order parameters must be in [0, 1]", IMP::ValueException);
    if (!(max_step > 0.0))
        IMP_THROW(who << ": max_step must be positive", IMP::ValueException);
}

//! The shared simulation. windows ascending; the last one sets the step as
//! simulate_time_averaged_kappa2 always did (dt = min(T/256, max_step / rate)), so a
//! single window reproduces it bit for bit. Calls sink(i, j, kbar2).
template <class Sink>
void run_kappa2_walk(const std::vector<double>& windows, const Kappa2Motion& m,
                     int n_trajectories, int seed, double max_step, Sink sink) {
    DyeWalk wd, wa;
    wd.setup(m.d_donor, m.s_donor);
    wa.setup(m.d_acceptor, m.s_acceptor);
    const bool needs_axis_d = wd.restricted || wd.frozen;
    const bool needs_axis_a = wa.restricted || wa.frozen;
    if (!m.random_axes) {
        wd.axis[0] = std::cos(m.theta_donor); wd.axis[1] = std::sin(m.theta_donor); wd.axis[2] = 0.0;
        wa.axis[0] = std::cos(m.theta_acceptor);
        wa.axis[1] = std::sin(m.theta_acceptor) * std::cos(m.phi_axes);
        wa.axis[2] = std::sin(m.theta_acceptor) * std::sin(m.phi_axes);
    }
    const double window = windows.back();
    const double d_max = std::max(wd.rate(), wa.rate());
    double dt = window / 256.0;
    if (d_max > 0.0) dt = std::min(dt, max_step / d_max);
    const long steps = std::max(1L, static_cast<long>(std::ceil(window / dt)));
    dt = window / static_cast<double>(steps);
    wd.set_dt(dt);
    wa.set_dt(dt);
    // each window in step units; the last exactly `steps`
    const std::size_t nw = windows.size();
    std::vector<double> u(nw);
    for (std::size_t j = 0; j < nw; ++j) u[j] = windows[j] / dt;
    u[nw - 1] = static_cast<double>(steps);

    tttrlib::Random rng;
    rng.seed(static_cast<std::uint32_t>(seed));
    const int n = std::max(0, n_trajectories);
    for (int i = 0; i < n; ++i) {
        if (m.random_axes && needs_axis_d) isotropic_unit(wd.axis, rng);
        double d[3], a[3];
        wd.start(d, rng);
        if (m.random_axes && needs_axis_a) isotropic_unit(wa.axis, rng);
        wa.start(a, rng);
        double k_prev = kappa2_x(d, a);
        // acc = 0.5 k_0 + sum_{1..s-1} k_i: the trapezoid up to step s-1 is acc - 0.5 k_{s-1}
        double acc = 0.5 * k_prev;
        std::size_t j = 0;
        for (long s = 1; s <= steps && j < nw; ++s) {
            wd.step(d, rng);
            wa.step(a, rng);
            const double k_s = kappa2_x(d, a);
            const double sd = static_cast<double>(s);
            while (j < nw && u[j] <= sd) {
                const double f = u[j] - (sd - 1.0);
                double val;
                if (f >= 1.0) val = acc + 0.5 * k_s;
                else val = (acc - 0.5 * k_prev) + f * k_prev + 0.5 * f * f * (k_s - k_prev);
                sink(i, j, val / u[j]);
                ++j;
            }
            acc += (s == steps ? 0.5 : 1.0) * k_s;
            k_prev = k_s;
        }
    }
}
}  // namespace

Kappa2Distribution simulate_restricted_time_averaged_kappa2(
        double window, const Kappa2Motion& motion,
        int n_trajectories, int n_bins, int seed, double max_step) {
    if (!(window > 0.0))
        IMP_THROW("simulate_time_averaged_kappa2: the window must be positive",
                  IMP::ValueException);
    check_motion("simulate_time_averaged_kappa2", motion, max_step);
    Kappa2Distribution out;
    out.scale = bin_edges(n_bins, 0.0, 4.0);
    out.hist.assign(out.scale.empty() ? 0 : out.scale.size() - 1, 0.0);
    const int n = std::max(0, n_trajectories);
    out.values.assign(n, 0.0);
    out.weights.assign(n, 1.0);
    run_kappa2_walk(std::vector<double>{window}, motion, n, seed, max_step,
                    [&out](int i, std::size_t, double v) {
                        out.values[i] = v;
                        accumulate(out.hist, out.scale, v, 1.0);
                    });
    return out;
}

Kappa2Distribution simulate_time_averaged_kappa2(
        double window, double d_donor, double d_acceptor,
        int n_trajectories, int n_bins, int seed, double max_step) {
    return simulate_restricted_time_averaged_kappa2(
            window, Kappa2Motion(d_donor, d_acceptor, 0.0, 0.0),
            n_trajectories, n_bins, seed, max_step);
}

void simulate_kappa2_windows(const std::vector<double>& windows, const Kappa2Motion& motion,
                             int n_trajectories, int seed, double max_step,
                             double** out_view, int* n_out_view) {
    if (windows.empty())
        IMP_THROW("simulate_kappa2_windows: no windows", IMP::ValueException);
    for (std::size_t j = 0; j < windows.size(); ++j)
        if (!(windows[j] > 0.0) || (j > 0 && !(windows[j] >= windows[j - 1])))
            IMP_THROW("simulate_kappa2_windows: windows must be positive and ascending",
                      IMP::ValueException);
    check_motion("simulate_kappa2_windows", motion, max_step);
    const int n = std::max(0, n_trajectories);
    const std::size_t nw = windows.size();
    double* out = internal::new_double_view(static_cast<std::size_t>(n) * nw, out_view, n_out_view);
    if (out == nullptr) return;
    run_kappa2_walk(windows, motion, n, seed, max_step,
                    [out, nw](int i, std::size_t j, double v) { out[static_cast<std::size_t>(i) * nw + j] = v; });
}

void simulate_wobbling_correlation(const std::vector<double>& lags, double d, double s,
                                   int n_trajectories, int seed, double max_step,
                                   double** out_view, int* n_out_view) {
    if (lags.empty())
        IMP_THROW("simulate_wobbling_correlation: no lags", IMP::ValueException);
    for (std::size_t j = 0; j < lags.size(); ++j)
        if (!(lags[j] >= 0.0) || (j > 0 && !(lags[j] >= lags[j - 1])))
            IMP_THROW("simulate_wobbling_correlation: lags must be >= 0 and ascending",
                      IMP::ValueException);
    check_motion("simulate_wobbling_correlation", Kappa2Motion(d, 0.0, s, 0.0), max_step);
    DyeWalk w;
    w.setup(d, s);
    w.axis[0] = 0.0; w.axis[1] = 0.0; w.axis[2] = 1.0;
    const double t_max = std::max(lags.back(), 1e-300);
    double dt = t_max / 256.0;
    if (w.rate() > 0.0) dt = std::min(dt, max_step / w.rate());
    const long steps = std::max(1L, static_cast<long>(std::ceil(t_max / dt)));
    dt = t_max / static_cast<double>(steps);
    w.set_dt(dt);
    // each lag between two steps, linearly interpolated (the mean is linear in the
    // sample, so this interpolates the correlation itself: O(dt^2), not the O(dt) of
    // rounding the lag to a step)
    std::vector<long> lo(lags.size());
    std::vector<double> wt(lags.size());
    for (std::size_t j = 0; j < lags.size(); ++j) {
        const double f = std::min(static_cast<double>(steps), lags[j] / dt);
        lo[j] = std::min(steps - 1, static_cast<long>(std::floor(f)));
        wt[j] = f - static_cast<double>(lo[j]);
    }
    std::vector<double> acc(lags.size(), 0.0);
    tttrlib::Random rng;
    rng.seed(static_cast<std::uint32_t>(seed));
    const int n = std::max(0, n_trajectories);
    std::size_t first = 0;
    for (int i = 0; i < n; ++i) {
        double mu[3], mu0[3];
        w.start(mu, rng);
        for (int c = 0; c < 3; ++c) mu0[c] = mu[c];
        first = 0;
        for (long st = 0; st <= steps && first < lags.size(); ++st) {
            if (st > 0) w.step(mu, rng);
            const double c = mu[0] * mu0[0] + mu[1] * mu0[1] + mu[2] * mu0[2];
            const double p2 = 1.5 * c * c - 0.5;
            for (std::size_t j = first; j < lags.size() && lo[j] <= st; ++j) {
                if (lo[j] == st) acc[j] += (1.0 - wt[j]) * p2;
                else if (lo[j] + 1 == st) acc[j] += wt[j] * p2;
            }
            while (first < lags.size() && lo[first] + 1 <= st) ++first;
        }
    }
    double* out = internal::new_double_view(lags.size(), out_view, n_out_view);
    if (out == nullptr) return;
    for (std::size_t j = 0; j < lags.size(); ++j) out[j] = n > 0 ? acc[j] / n : 0.0;
}

std::vector<double> time_averaged_kappa2_range() {
    return {SURROGATE_LOG_MIN, SURROGATE_LOG_MAX};
}

namespace {
//! A shipped network document, loaded once; null with the reason in `failure`.
struct ShippedNet {
    std::once_flag once;
    std::unique_ptr<NeuralNet> net;
    std::string failure;
};

const NeuralNet& shipped_net(ShippedNet& slot, const char* rel, int n_in, int n_out) {
    std::call_once(slot.once, [&] {
        std::string path;
        try {
            path = get_data_path(rel);
        } catch (...) {
            slot.failure = std::string("the shipped kappa^2 surrogate (") + rel + ") is missing";
            return;
        }
        std::ifstream in(path.c_str(), std::ios::binary);
        if (!in) {
            slot.failure = "cannot read " + path;
            return;
        }
        const MsgpackBytes bytes((std::istreambuf_iterator<char>(in)),
                                 std::istreambuf_iterator<char>());
        try {
            slot.net.reset(new NeuralNet(bytes));
        } catch (const std::exception& e) {
            slot.failure = path + ": " + e.what();
            return;
        }
        if (slot.net->get_n_inputs() != n_in || slot.net->get_n_outputs() != n_out) {
            std::ostringstream msg;
            msg << path << ": expected " << n_in << " inputs and " << n_out << " outputs";
            slot.failure = msg.str();
            slot.net.reset();
        }
    });
    if (!slot.net) IMP_THROW(slot.failure, IMP::ValueException);
    return *slot.net;
}

const NeuralNet& kappa2_surrogate() {
    static ShippedNet slot;
    return shipped_net(slot, "kappa2/time_averaged_kappa2.msgpack", 2, SURROGATE_BINS);
}

//! The softmax of a network's logits as a 120-bin distribution on [0, 4].
Kappa2Distribution softmax_distribution(const NeuralNet& net, const std::vector<double>& x) {
    double* logits = nullptr;
    int n_logits = 0;
    net.predict(x, 1, &logits, &n_logits);
    std::vector<double> p(logits, logits + n_logits);
    std::free(logits);
    const double m = *std::max_element(p.begin(), p.end());
    double z = 0.0;
    for (double& v : p) { v = std::exp(v - m); z += v; }
    for (double& v : p) v /= z;
    Kappa2Distribution out;
    out.scale = bin_edges(SURROGATE_BINS + 1, 0.0, 4.0);
    out.hist = p;
    out.weights = p;
    out.values.resize(SURROGATE_BINS);
    for (int i = 0; i < SURROGATE_BINS; ++i)
        out.values[i] = 0.5 * (out.scale[i] + out.scale[i + 1]);
    return out;
}
}  // namespace

Kappa2Distribution time_averaged_kappa2_distribution(
        double window, double d_donor, double d_acceptor) {
    if (!(window > 0.0) || !(d_donor >= 0.0) || !(d_acceptor >= 0.0))
        IMP_THROW("time_averaged_kappa2_distribution: window > 0 and coefficients >= 0",
                  IMP::ValueException);
    auto reduced = [window](double d) {
        const double x = d > 0.0 ? std::log10(window * d) : SURROGATE_LOG_MIN;
        return std::max(x, SURROGATE_LOG_MIN);
    };
    double x0 = reduced(d_donor), x1 = reduced(d_acceptor);
    if (x0 > x1) std::swap(x0, x1);
    if (x1 > SURROGATE_LOG_MAX + 1e-12) {
        std::ostringstream msg;
        msg << "time_averaged_kappa2_distribution: T*D = " << std::pow(10.0, x1)
            << " is beyond the trained range (at most " << std::pow(10.0, SURROGATE_LOG_MAX)
            << "); there the distribution is close to the dynamic delta at 2/3";
        IMP_THROW(msg.str(), IMP::ValueException);
    }
    return softmax_distribution(kappa2_surrogate(), std::vector<double>{x0, x1});
}

// --- with order parameters (PRD-161) -----------------------------------------

namespace {
const double RESTRICTED_X_MIN = -2.0;
const double RESTRICTED_X_MAX = 3.0;
const double RESTRICTED_S_MAX = 0.9;

const NeuralNet& restricted_surrogate() {
    static ShippedNet slot;
    return shipped_net(slot, "kappa2/restricted_kappa2.msgpack", 4, SURROGATE_BINS);
}
}  // namespace

std::vector<double> restricted_kappa2_range() {
    return {RESTRICTED_X_MIN, RESTRICTED_X_MAX, RESTRICTED_S_MAX};
}

std::vector<double> restricted_kappa2_inputs(double window, const Kappa2Motion& m) {
    if (!(window > 0.0) || !(m.d_donor >= 0.0) || !(m.d_acceptor >= 0.0))
        IMP_THROW("restricted_kappa2_distribution: window > 0 and coefficients >= 0",
                  IMP::ValueException);
    if (!m.random_axes)
        IMP_THROW("restricted_kappa2_distribution: the network is trained on isotropic random "
                  "axes; simulate a site's fixed axes (simulate_kappa2_windows)",
                  IMP::ValueException);
    for (double s : {m.s_donor, m.s_acceptor})
        if (!(s >= 0.0) || !(s <= RESTRICTED_S_MAX + 1e-12))
            IMP_THROW("restricted_kappa2_distribution: S = " << s << " is outside the trained [0, "
                      << RESTRICTED_S_MAX << "]", IMP::ValueException);
    auto reduced = [window](double d, double s) {
        if (!(d > 0.0)) return RESTRICTED_X_MIN;
        return std::max(RESTRICTED_X_MIN, std::log10(window / wobbling_correlation_time(s, d)));
    };
    double x0 = reduced(m.d_donor, m.s_donor), x1 = reduced(m.d_acceptor, m.s_acceptor);
    double s0 = m.s_donor, s1 = m.s_acceptor;
    if (x0 > x1 || (x0 == x1 && s0 > s1)) { std::swap(x0, x1); std::swap(s0, s1); }
    if (x1 > RESTRICTED_X_MAX + 1e-9)
        IMP_THROW("restricted_kappa2_distribution: T/phi_w = " << std::pow(10.0, x1)
                  << " is beyond the trained range (at most " << std::pow(10.0, RESTRICTED_X_MAX)
                  << ")", IMP::ValueException);
    return {x0, x1, s0, s1};
}

Kappa2Distribution restricted_kappa2_distribution(double window, const Kappa2Motion& motion) {
    const std::vector<double> x = restricted_kappa2_inputs(window, motion);
    return softmax_distribution(restricted_surrogate(), x);
}

IMPBFF_END_NAMESPACE
