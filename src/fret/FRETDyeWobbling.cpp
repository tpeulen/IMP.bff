/**
 * \file FRETDyeWobbling.cpp
 * \brief Wobbling correlation time, local anisotropy and the anisotropy routes (PRD-161).
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/fret/FRETDyeWobbling.h>
#include <IMP/bff/fret/FRETOrientationFactor.h>
#include <IMP/bff/internal/AxisQuadrature.h>
#include <IMP/bff/internal/OutputView.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>

IMPBFF_BEGIN_NAMESPACE

namespace {

const double S_MAX = 0.99;
const int N_BASIS = 40;  // l = 2, 4, ..., 80

//! Cyclic Jacobi for a small symmetric matrix (row-major n x n): eigenvalues in w,
//! eigenvectors in the columns of v.
void jacobi_eigen(std::vector<double> a, int n, std::vector<double>& w, std::vector<double>& v) {
    v.assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) v[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < n; ++i) {
            diag += a[i * n + i] * a[i * n + i];
            for (int j = i + 1; j < n; ++j) off += a[i * n + j] * a[i * n + j];
        }
        if (off <= 1e-30 * diag) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = a[p * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < n; ++k) {
                    const double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = a[p * n + k], aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = v[k * n + p], vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    w.resize(n);
    for (int i = 0; i < n; ++i) w[i] = a[i * n + i];
}

//! C2(t) - S^2 = sum_n amp[n] exp(-rate[n] D t), at D = 1.
struct LocalSpectrum {
    double s = 0.0;
    std::vector<double> amp, rate;
};

LocalSpectrum compute_spectrum(double s) {
    const double k = s > 0.0 ? wobbling_potential_strength(s) : 0.0;
    const auto& q = internal::axis_quadrature();
    const std::size_t nq = q.size();
    std::vector<double> W(nq);
    double Z = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        const double c = q[i].first;
        W[i] = q[i].second * std::exp(k * (1.5 * c * c - 1.5));
        Z += W[i];
    }
    for (double& x : W) x /= Z;
    const int nb = N_BASIS, lmax = 2 * N_BASIS;
    const double mode_weight[3] = {1.0, 2.0 / 6.0, 2.0 / 24.0};
    LocalSpectrum out;
    out.s = s;
    for (int m = 0; m <= 2; ++m) {
        // basis values f (P_l^m) and g ((1-x^2) dP_l^m/dx) at the nodes, l = 2, 4, ...
        std::vector<double> f(static_cast<std::size_t>(nb) * nq), g(f.size());
        std::vector<double> P(lmax + 2);
        for (std::size_t i = 0; i < nq; ++i) {
            const double x = q[i].first, sx = std::sqrt(std::max(0.0, 1.0 - x * x));
            std::fill(P.begin(), P.end(), 0.0);
            double pmm = 1.0, fact = 1.0;
            for (int j = 1; j <= m; ++j) { pmm *= -fact * sx; fact += 2.0; }
            P[m] = pmm;
            P[m + 1] = x * (2 * m + 1) * pmm;
            for (int l = m + 2; l <= lmax; ++l)
                P[l] = (x * (2 * l - 1) * P[l - 1] - (l + m - 1) * P[l - 2]) / (l - m);
            for (int b = 0; b < nb; ++b) {
                const int l = 2 * (b + 1);
                const double pl1 = l - 1 >= m ? P[l - 1] : 0.0;
                f[b * nq + i] = P[l];
                g[b * nq + i] = (l + m) * pl1 - l * x * P[l];
            }
        }
        if (m == 0) {  // centre: the constant is the null mode
            for (int b = 0; b < nb; ++b) {
                double mean = 0.0;
                for (std::size_t i = 0; i < nq; ++i) mean += W[i] * f[b * nq + i];
                for (std::size_t i = 0; i < nq; ++i) f[b * nq + i] -= mean;
            }
        }
        std::vector<double> B(nb * nb, 0.0), A(nb * nb, 0.0);
        for (int a = 0; a < nb; ++a)
            for (int b = a; b < nb; ++b) {
                double sb = 0.0, sa = 0.0;
                for (std::size_t i = 0; i < nq; ++i) {
                    const double x = q[i].first, om = 1.0 - x * x;
                    const double fa = f[a * nq + i], fb = f[b * nq + i];
                    sb += W[i] * fa * fb;
                    sa += W[i] * (g[a * nq + i] * g[b * nq + i] + m * m * fa * fb) / om;
                }
                B[a * nb + b] = B[b * nb + a] = sb;
                A[a * nb + b] = A[b * nb + a] = sa;
            }
        // scale to unit diagonal, then an orthonormal basis of B's range
        std::vector<double> sc(nb);
        for (int a = 0; a < nb; ++a) sc[a] = B[a * nb + a] > 0 ? 1.0 / std::sqrt(B[a * nb + a]) : 0.0;
        for (int a = 0; a < nb; ++a)
            for (int b = 0; b < nb; ++b) {
                B[a * nb + b] *= sc[a] * sc[b];
                A[a * nb + b] *= sc[a] * sc[b];
            }
        std::vector<double> bw, bv;
        jacobi_eigen(B, nb, bw, bv);
        const double bmax = *std::max_element(bw.begin(), bw.end());
        std::vector<int> keep;
        for (int a = 0; a < nb; ++a) if (bw[a] > 1e-11 * bmax) keep.push_back(a);
        const int nk = static_cast<int>(keep.size());
        std::vector<double> T(nb * nk);  // T = U_k Lambda_k^{-1/2}
        for (int r = 0; r < nb; ++r)
            for (int c = 0; c < nk; ++c) T[r * nk + c] = bv[r * nb + keep[c]] / std::sqrt(bw[keep[c]]);
        std::vector<double> M(nk * nk, 0.0), AT(nb * nk, 0.0);
        for (int r = 0; r < nb; ++r)
            for (int c = 0; c < nk; ++c) {
                double acc = 0.0;
                for (int j = 0; j < nb; ++j) acc += A[r * nb + j] * T[j * nk + c];
                AT[r * nk + c] = acc;
            }
        for (int r = 0; r < nk; ++r)
            for (int c = 0; c < nk; ++c) {
                double acc = 0.0;
                for (int j = 0; j < nb; ++j) acc += T[j * nk + r] * AT[j * nk + c];
                M[r * nk + c] = acc;
            }
        // the target P_2^m is basis function 0: its projections b_j = B_{j0}
        std::vector<double> cvec(nk, 0.0);
        for (int c = 0; c < nk; ++c) {
            double acc = 0.0;
            for (int j = 0; j < nb; ++j) acc += T[j * nk + c] * B[j * nb + 0];
            cvec[c] = acc;
        }
        std::vector<double> mw, mv;
        jacobi_eigen(M, nk, mw, mv);
        // the target's variance in the unscaled basis is 1/sc[0]^2
        const double var0 = 1.0 / (sc[0] * sc[0]);
        for (int n = 0; n < nk; ++n) {
            double proj = 0.0;
            for (int j = 0; j < nk; ++j) proj += mv[j * nk + n] * cvec[j];
            const double amp = mode_weight[m] * var0 * proj * proj;
            if (amp <= 1e-16 || !(mw[n] > 1e-12)) continue;
            out.amp.push_back(amp);
            out.rate.push_back(mw[n]);
        }
    }
    return out;
}

const LocalSpectrum& spectrum(double s) {
    if (!(s >= 0.0) || !(s <= S_MAX))
        IMP_THROW("wobbling: S must be in [0, " << S_MAX << "], not " << s, IMP::ValueException);
    static std::mutex mtx;
    static std::map<double, LocalSpectrum> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(s);
    if (it != cache.end()) return it->second;
    if (cache.size() > 256) cache.clear();
    return cache.emplace(s, compute_spectrum(s)).first->second;
}

//! 6 D phi_w as a function of S.
double reduced_time(const LocalSpectrum& sp) {
    double tau = 0.0;
    for (std::size_t n = 0; n < sp.amp.size(); ++n) tau += sp.amp[n] / sp.rate[n];
    return 6.0 * tau / (1.0 - sp.s * sp.s);
}
}  // namespace

double wobbling_correlation_time(double s, double d) {
    if (!(d > 0.0))
        IMP_THROW("wobbling_correlation_time: D must be positive", IMP::ValueException);
    if (s == 0.0) return 1.0 / (6.0 * d);
    return reduced_time(spectrum(s)) / (6.0 * d);
}

double wobbling_diffusion_coefficient(double phi_w, double s) {
    if (!(phi_w > 0.0))
        IMP_THROW("wobbling_diffusion_coefficient: phi_w must be positive", IMP::ValueException);
    if (s == 0.0) return 1.0 / (6.0 * phi_w);
    return reduced_time(spectrum(s)) / (6.0 * phi_w);
}

void wobbling_local_anisotropy(const std::vector<double>& times, double s, double d,
                               double** out_view, int* n_out_view) {
    if (!(d >= 0.0))
        IMP_THROW("wobbling_local_anisotropy: D must be >= 0", IMP::ValueException);
    const LocalSpectrum& sp = spectrum(s);
    double* out = internal::new_double_view(times.size(), out_view, n_out_view);
    if (out == nullptr) return;
    for (std::size_t i = 0; i < times.size(); ++i) {
        double c = s * s;
        for (std::size_t n = 0; n < sp.amp.size(); ++n) c += sp.amp[n] * std::exp(-sp.rate[n] * d * times[i]);
        out[i] = c;
    }
}

void wobbling_anisotropy(const std::vector<double>& times, double s, double d, double r0,
                         double rho_g, double** out_view, int* n_out_view) {
    const double phi = wobbling_correlation_time(s, d);
    const double inv_g = rho_g > 0.0 ? 1.0 / rho_g : 0.0;
    double* out = internal::new_double_view(times.size(), out_view, n_out_view);
    if (out == nullptr) return;
    for (std::size_t i = 0; i < times.size(); ++i) {
        const double t = times[i];
        out[i] = r0 * ((1.0 - s * s) * std::exp(-t / phi) + s * s) * std::exp(-t * inv_g);
    }
}

WobblingEstimate wobbling_from_steady_state_anisotropy(double r_inf, double r_ss, double tau,
                                                       double r0, double rho_g) {
    if (!(r0 > 0.0) || !(tau > 0.0) || !(rho_g >= 0.0))
        IMP_THROW("wobbling_from_steady_state_anisotropy: r0 > 0, tau > 0, rho_g >= 0",
                  IMP::ValueException);
    if (!(r_inf >= 0.0) || !(r_inf < r0))
        IMP_THROW("wobbling_from_steady_state_anisotropy: need 0 <= r_inf < r0", IMP::ValueException);
    WobblingEstimate e;
    e.s = std::sqrt(r_inf / r0);
    e.rho_g = rho_g;
    const double S2 = e.s * e.s;
    const double inv_g = rho_g > 0.0 ? 1.0 / rho_g : 0.0;
    const double sl = 1.0 / tau + inv_g;  // Laplace variable
    const double frozen = r0 / (tau * sl);           // D -> 0
    const double fast = r0 * S2 / (tau * sl);         // D -> infinity
    if (!(r_ss < frozen) || !(r_ss > fast))
        IMP_THROW("wobbling_from_steady_state_anisotropy: r_ss = " << r_ss
                  << " is outside (" << fast << ", " << frozen
                  << "), the fast and frozen local limits", IMP::ValueException);
    // Perrin, paper eq. 8
    const double X = r_ss / r0 - S2 / (1.0 + tau * inv_g);
    const double phi_eff = tau / ((1.0 - S2) / X - 1.0);
    e.phi_w_perrin = 1.0 / (1.0 / phi_eff - inv_g);
    if (!(e.phi_w_perrin > 0.0)) e.phi_w_perrin = std::numeric_limits<double>::infinity();
    // exact for the model: bisection in log D
    const LocalSpectrum& sp = spectrum(e.s);
    auto model = [&](double d) {
        double acc = S2 / sl;
        for (std::size_t n = 0; n < sp.amp.size(); ++n) acc += sp.amp[n] / (sl + sp.rate[n] * d);
        return r0 * acc / tau;
    };
    double lo = std::log(1e-12 / tau), hi = std::log(1e12 / tau);
    for (int it = 0; it < 200 && hi - lo > 1e-13; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (model(std::exp(mid)) > r_ss) lo = mid; else hi = mid;
    }
    e.d = std::exp(0.5 * (lo + hi));
    e.phi_w = wobbling_correlation_time(e.s, e.d);
    return e;
}

WobblingEstimate wobbling_from_anisotropy_decay(const std::vector<double>& amplitudes,
                                                const std::vector<double>& correlation_times,
                                                double r0) {
    const std::size_t n = amplitudes.size();
    if (n < 2 || correlation_times.size() != n)
        IMP_THROW("wobbling_from_anisotropy_decay: need two or more components, as many "
                  "times as amplitudes", IMP::ValueException);
    double total = 0.0;
    std::size_t g = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(amplitudes[i] > 0.0) || !(correlation_times[i] > 0.0))
            IMP_THROW("wobbling_from_anisotropy_decay: amplitudes and times must be positive",
                      IMP::ValueException);
        total += amplitudes[i];
        if (correlation_times[i] > correlation_times[g]) g = i;
    }
    if (!(r0 > 0.0)) r0 = total;
    WobblingEstimate e;
    e.rho_g = correlation_times[g];
    const double S2 = amplitudes[g] / r0;
    if (!(S2 < 1.0))
        IMP_THROW("wobbling_from_anisotropy_decay: the global amplitude is not below r0",
                  IMP::ValueException);
    e.s = std::sqrt(S2);
    const double inv_g = e.rho_g < 1e29 ? 1.0 / e.rho_g : 0.0;
    double bsum = 0.0, phi = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == g) continue;
        const double inv = 1.0 / correlation_times[i] - inv_g;
        if (!(inv > 0.0))
            IMP_THROW("wobbling_from_anisotropy_decay: a local component is not faster than "
                      "the global one", IMP::ValueException);
        bsum += amplitudes[i];
        phi += amplitudes[i] / inv;
    }
    e.phi_w = phi / bsum;
    e.phi_w_perrin = e.phi_w;
    e.d = wobbling_diffusion_coefficient(e.phi_w, e.s);
    return e;
}

IMPBFF_END_NAMESPACE
