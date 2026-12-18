/**
 * \file FRETTimeResolvedKappa2.cpp
 * \brief The donor decay with the time-averaged kappa^2 of every time since excitation.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/fret/FRETTimeResolvedKappa2.h>
#include <IMP/bff/internal/OutputView.h>
#include <IMP/bff/fret/FRETDyeWobbling.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>

IMPBFF_BEGIN_NAMESPACE

namespace {
const int NB = 120;
const double DK = 4.0 / NB;
const double NEG_INF = -std::numeric_limits<double>::infinity();

//! A kappa^2 distribution: weighted values, either on a uniform grid v0 + b dv with
//! a uniform density across each bin of width dv (a histogram), or point samples.
struct Dist {
    bool uniform = true;
    double v0 = 0.5 * DK, dv = DK;
    std::vector<double> w;       // weights, sum 1
    std::vector<double> values;  // samples only
    double mean() const {
        double m = 0.0;
        if (uniform) for (std::size_t b = 0; b < w.size(); ++b) m += w[b] * (v0 + b * dv);
        else for (std::size_t i = 0; i < w.size(); ++i) m += w[i] * values[i];
        return m;
    }
};

void normalise(std::vector<double>& w) {
    double s = 0.0;
    for (double x : w) s += x;
    if (s > 0) for (double& x : w) x /= s;
}

//! ln < exp(-a kappa^2) > over the distribution, without underflow.
double log_mean_exp(const Dist& d, double a) {
    if (a <= 0.0) return 0.0;
    if (d.uniform) {
        std::size_t b0 = 0;
        while (b0 < d.w.size() && !(d.w[b0] > 0.0)) ++b0;
        if (b0 == d.w.size()) return NEG_INF;
        const double x = a * d.dv;
        const double z = std::exp(-x);
        double s = 0.0, zp = 1.0;
        for (std::size_t b = b0; b < d.w.size(); ++b) {
            s += d.w[b] * zp;
            zp *= z;
            if (zp < 1e-300) break;
        }
        // bin [v - dv/2, v + dv/2]: <e^{-a k}> = e^{-a (v - dv/2)} (1 - e^{-x}) / x
        const double lo = d.v0 + b0 * d.dv - 0.5 * d.dv;
        const double shape = x > 1e-12 ? std::log(-std::expm1(-x) / x) : -0.5 * x;
        return -a * lo + shape + std::log(s);
    }
    double vmin = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < d.values.size(); ++i)
        if (d.w[i] > 0.0) vmin = std::min(vmin, d.values[i]);
    if (!std::isfinite(vmin)) return NEG_INF;
    double s = 0.0;
    for (std::size_t i = 0; i < d.values.size(); ++i)
        if (d.w[i] > 0.0) s += d.w[i] * std::exp(-a * (d.values[i] - vmin));
    return -a * vmin + std::log(s);
}

std::vector<std::pair<double, double>> pairs(const std::vector<double>& flat, const char* what,
                                             bool normalise_first) {
    if (flat.size() % 2 != 0 || flat.empty())
        IMP_THROW("time_resolved_fret: " << what << " must be interleaved pairs", IMP::ValueException);
    std::vector<std::pair<double, double>> out;
    double s = 0.0;
    for (std::size_t i = 0; i < flat.size(); i += 2) {
        out.emplace_back(flat[i], flat[i + 1]);
        s += flat[i];
    }
    if (normalise_first) {
        if (!(s > 0.0))
            IMP_THROW("time_resolved_fret: " << what << " has no weight", IMP::ValueException);
        for (auto& p : out) p.first /= s;
    }
    return out;
}

//! The static isotropic density, integrated over the 120 bins.
const std::vector<double>& static_isotropic_hist() {
    static const std::vector<double> h = [] {
        const int fine = 400;  // per bin, midpoints
        std::vector<double> x(static_cast<std::size_t>(NB) * fine);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = (i + 0.5) * DK / fine;
        double* dens = nullptr;
        int n = 0;
        isotropic_kappa2_density(x, &dens, &n);
        std::vector<double> out(NB, 0.0);
        for (int i = 0; i < n; ++i) out[i / fine] += dens[i];
        std::free(dens);
        normalise(out);
        return out;
    }();
    return h;
}

//! eq. 7 over isotropic random axes, histogrammed (the dynamic limit with S > 0).
Dist dynamic_random_axes(double sd, double sa) {
    static std::mutex mtx;
    static std::map<std::pair<double, double>, std::vector<double>> cache;
    std::vector<double> h;
    {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = cache.find({sd, sa});
        if (it != cache.end()) h = it->second;
    }
    if (h.empty()) {
        h.assign(NB, 0.0);
        const int n = 64;
        Kappa2Motion m(0.0, 0.0, sd, sa);
        for (int i = 0; i < n; ++i) {
            const double td = std::acos(-1.0 + (2.0 * i + 1.0) / n);
            for (int j = 0; j < n; ++j) {
                const double ta = std::acos(-1.0 + (2.0 * j + 1.0) / n);
                for (int l = 0; l < n; ++l) {
                    m.set_axes(td, ta, 2.0 * M_PI * (l + 0.5) / n);
                    const double k = m.get_mean_kappa2();
                    h[std::min(NB - 1, static_cast<int>(k / DK))] += 1.0;
                }
            }
        }
        normalise(h);
        std::lock_guard<std::mutex> lock(mtx);
        cache[{sd, sa}] = h;
    }
    Dist d;
    d.w = h;
    return d;
}

Dist point(double v) {
    Dist d;
    d.uniform = false;
    d.values = {v};
    d.w = {1.0};
    return d;
}

//! The network's p(kbar2_T), random axes. Beyond the trained range in T the free-rotation
//! histogram is shrunk toward 2/3 by sqrt(T_max / T) -- the central-limit scaling of a
//! time average; with order parameters it is taken at the range's end (there its
//! spread is the axes', converged).
Dist network_dist(double T, const Kappa2Motion& m) {
    if (!m.random_axes)
        IMP_THROW("time_resolved_fret: the network covers random axes only; use source "
                  "\"simulation\" for fixed axes", IMP::ValueException);
    const double dmax = std::max(m.d_donor, m.d_acceptor);
    if (m.s_donor == 0.0 && m.s_acceptor == 0.0) {
        const double hi = std::pow(10.0, time_averaged_kappa2_range()[1]);
        double Tc = T, f = 1.0;
        if (dmax > 0.0 && T * dmax > hi) {
            Tc = hi / dmax;
            f = std::sqrt(Tc / T);
        }
        Kappa2Distribution k = time_averaged_kappa2_distribution(Tc, m.d_donor, m.d_acceptor);
        Dist d;
        d.w = k.hist;
        normalise(d.w);
        const double mean = 2.0 / 3.0;
        d.v0 = mean + (0.5 * DK - mean) * f;
        d.dv = DK * f;
        return d;
    }
    // order parameters: the restricted network, the window clamped at x_max
    const std::vector<double> range = restricted_kappa2_range();
    double Tc = T;
    for (int pass = 0; pass < 2; ++pass) {
        double xmax = -1e300;
        for (int dye = 0; dye < 2; ++dye) {
            const double d = dye == 0 ? m.d_donor : m.d_acceptor;
            const double s = dye == 0 ? m.s_donor : m.s_acceptor;
            if (d > 0.0) xmax = std::max(xmax, std::log10(Tc / wobbling_correlation_time(s, d)));
        }
        if (xmax > range[1]) Tc *= std::pow(10.0, range[1] - xmax) * (1.0 - 1e-12);
    }
    Kappa2Distribution k = restricted_kappa2_distribution(Tc, m);
    Dist d;
    d.w = k.hist;
    normalise(d.w);
    return d;
}

struct Problem {
    std::vector<std::pair<double, double>> dist;  // (p, k_R)
    Kappa2Motion motion;
    Kappa2DecaySettings settings;
    double tau0 = 0.0;
};

Problem make_problem(const std::vector<double>& distances, double r0, double tau0,
                     const Kappa2Motion& motion, const Kappa2DecaySettings& s) {
    if (!(r0 > 0.0) || !(tau0 > 0.0))
        IMP_THROW("time_resolved_fret: R0 and tau0 must be positive", IMP::ValueException);
    if (s.approximation != "time_resolved" && s.approximation != "static" &&
        s.approximation != "dynamic" && s.approximation != "window")
        IMP_THROW("time_resolved_fret: approximation is time_resolved, static, dynamic or "
                  "window, not '" << s.approximation << "'", IMP::ValueException);
    if (s.source != "network" && s.source != "simulation")
        IMP_THROW("time_resolved_fret: source is network or simulation, not '" << s.source << "'",
                  IMP::ValueException);
    if (s.points_per_decade < 1)
        IMP_THROW("time_resolved_fret: points_per_decade >= 1", IMP::ValueException);
    Problem p;
    p.motion = motion;
    p.settings = s;
    p.tau0 = tau0;
    for (const auto& pr : pairs(distances, "distances", true)) {
        if (!(pr.second > 0.0))
            IMP_THROW("time_resolved_fret: distances must be positive", IMP::ValueException);
        if (pr.first > 0.0) p.dist.emplace_back(pr.first, 1.5 / tau0 * std::pow(r0 / pr.second, 6));
    }
    return p;
}

//! The kappa^2 distribution at each grid time.
std::vector<Dist> distributions(const Problem& p, const std::vector<double>& grid) {
    const Kappa2DecaySettings& s = p.settings;
    const Kappa2Motion& m = p.motion;
    const std::size_t G = grid.size();
    std::vector<Dist> out;
    const bool random_restricted = m.random_axes && (m.s_donor > 0.0 || m.s_acceptor > 0.0);
    if (s.approximation == "dynamic") {
        Dist d = random_restricted ? dynamic_random_axes(m.s_donor, m.s_acceptor)
                                   : point(m.get_mean_kappa2());
        return std::vector<Dist>(G, d);
    }
    const double window = s.window > 0.0 ? s.window : p.tau0;
    if (s.source == "network") {
        if (s.approximation == "static") {
            if (!m.random_axes)
                IMP_THROW("time_resolved_fret: the network covers random axes only",
                          IMP::ValueException);
            Dist d;
            d.w = static_isotropic_hist();
            return std::vector<Dist>(G, d);
        }
        if (s.approximation == "window") return std::vector<Dist>(G, network_dist(window, m));
        for (double t : grid) out.push_back(network_dist(t, m));
        return out;
    }
    // simulation
    std::vector<double> windows;
    if (s.approximation == "time_resolved") windows = grid;
    else if (s.approximation == "window") windows = {window};
    else {  // static: a window in which nothing turns
        const double dmax = std::max(m.d_donor, m.d_acceptor);
        windows = {dmax > 0.0 ? 1e-9 / dmax : 1.0};
    }
    double* v = nullptr;
    int nv = 0;
    simulate_kappa2_windows(windows, m, s.n_trajectories, s.seed, s.max_step, &v, &nv);
    const std::size_t nw = windows.size(), n = static_cast<std::size_t>(s.n_trajectories);
    for (std::size_t j = 0; j < nw; ++j) {
        Dist d;
        d.uniform = false;
        d.values.resize(n);
        d.w.assign(n, 1.0 / n);
        for (std::size_t i = 0; i < n; ++i) d.values[i] = v[i * nw + j];
        out.push_back(std::move(d));
    }
    std::free(v);
    if (nw == 1) out.resize(G, out[0]);
    return out;
}

//! Per distance, h_R(t) = -ln K(t; R) / t on a log grid, and its interpolant: PCHIP in
//! ln t, linear in t from h_R(0) = k_R <kappa^2> to the first grid point, constant
//! beyond the last. A single exponential (dynamic, frozen) is a constant h: exact.
struct Kernel {
    std::vector<double> u, grid;     // ln t_j, t_j
    std::vector<double> h, dh, h0;   // [r * G + j], [r]
    std::size_t nr = 0, G = 0;

    //! Fills row[r] = K(t; R_r) for every distance.
    void eval(double t, double* row) const {
        if (t <= 0.0) { for (std::size_t r = 0; r < nr; ++r) row[r] = 1.0; return; }
        if (t <= grid[0]) {
            const double f = t / grid[0];
            for (std::size_t r = 0; r < nr; ++r) row[r] = std::exp(-(h0[r] + (h[r * G] - h0[r]) * f) * t);
            return;
        }
        const double x = std::log(t);
        if (x >= u.back()) {
            for (std::size_t r = 0; r < nr; ++r) row[r] = std::exp(-h[r * G + G - 1] * t);
            return;
        }
        const std::size_t k = static_cast<std::size_t>(std::upper_bound(u.begin(), u.end(), x) - u.begin()) - 1;
        const double dx = u[k + 1] - u[k], sx = (x - u[k]) / dx, s2 = sx * sx, s3 = s2 * sx;
        const double b0 = 2 * s3 - 3 * s2 + 1, b1 = (s3 - 2 * s2 + sx) * dx;
        const double b2 = -2 * s3 + 3 * s2, b3 = (s3 - s2) * dx;
        for (std::size_t r = 0; r < nr; ++r) {
            const double* hr = &h[r * G];
            const double* d = &dh[r * G];
            row[r] = std::exp(-(b0 * hr[k] + b1 * d[k] + b2 * hr[k + 1] + b3 * d[k + 1]) * t);
        }
    }
};

Kernel make_kernel(const Problem& p, double t_lo, double t_hi) {
    Kernel K;
    const int ppd = p.settings.points_per_decade;
    // one grid step beyond the last time, so no time falls in the end interval, whose
    // slope is one-sided
    t_hi = std::max(t_hi, t_lo) * std::pow(10.0, 1.0 / ppd);
    const int G = std::max(3, static_cast<int>(std::ceil(std::log10(t_hi / t_lo) * ppd)) + 1);
    K.G = G;
    K.nr = p.dist.size();
    K.grid.resize(G);
    K.u.resize(G);
    for (int j = 0; j < G; ++j) {
        K.grid[j] = t_lo * std::pow(t_hi / t_lo, static_cast<double>(j) / (G - 1));
        K.u[j] = std::log(K.grid[j]);
    }
    const std::vector<Dist> dists = distributions(p, K.grid);
    const double m0 = dists[0].mean();
    K.h.assign(K.nr * G, 0.0);
    K.dh.assign(K.nr * G, 0.0);
    K.h0.assign(K.nr, 0.0);
    std::vector<double> del(G - 1);
    for (std::size_t r = 0; r < K.nr; ++r) {
        const double k = p.dist[r].second;
        K.h0[r] = k * m0;
        double* hr = &K.h[r * G];
        for (int j = 0; j < G; ++j) hr[j] = -log_mean_exp(dists[j], k * K.grid[j]) / K.grid[j];
        double* d = &K.dh[r * G];
        for (int j = 0; j + 1 < G; ++j) del[j] = (hr[j + 1] - hr[j]) / (K.u[j + 1] - K.u[j]);
        // PCHIP (Fritsch--Carlson inside, the three-point shape-preserving ends)
        auto end_slope = [](double h1, double h2, double d1, double d2) {
            double e = ((2 * h1 + h2) * d1 - h1 * d2) / (h1 + h2);
            if (e * d1 <= 0.0) e = 0.0;
            else if (d1 * d2 <= 0.0 && std::fabs(e) > 3 * std::fabs(d1)) e = 3 * d1;
            return e;
        };
        d[0] = end_slope(K.u[1] - K.u[0], K.u[2] - K.u[1], del[0], del[1]);
        d[G - 1] = end_slope(K.u[G - 1] - K.u[G - 2], K.u[G - 2] - K.u[G - 3], del[G - 2], del[G - 3]);
        for (int j = 1; j + 1 < G; ++j) {
            if (del[j - 1] * del[j] <= 0.0) { d[j] = 0.0; continue; }
            const double h1 = K.u[j] - K.u[j - 1], h2 = K.u[j + 1] - K.u[j];
            const double w1 = 2 * h2 + h1, w2 = h2 + 2 * h1;
            d[j] = (w1 + w2) / (w1 / del[j - 1] + w2 / del[j]);
        }
    }
    return K;
}

std::pair<double, double> time_range(const std::vector<double>& times) {
    double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (!(times[i] >= 0.0))
            IMP_THROW("time_resolved_fret: times must be >= 0", IMP::ValueException);
        if (times[i] > 0.0) lo = std::min(lo, times[i]);
        hi = std::max(hi, times[i]);
    }
    if (!(hi > 0.0)) return {0.0, 0.0};
    return {std::max(lo, 1e-6 * hi), hi};
}

//! sum_R p_R K(t; R) at each time.
std::vector<double> mixed_survival(const Problem& p, const std::vector<double>& times,
                                   double t_lo, double t_hi) {
    std::vector<double> out(times.size(), 1.0);
    if (!(t_hi > 0.0)) return out;
    const Kernel K = make_kernel(p, t_lo, t_hi);
    std::vector<double> row(K.nr);
    for (std::size_t i = 0; i < times.size(); ++i) {
        K.eval(times[i], row.data());
        double acc = 0.0;
        for (std::size_t r = 0; r < K.nr; ++r) acc += p.dist[r].first * row[r];
        out[i] = acc;
    }
    return out;
}
}  // namespace

void time_resolved_transfer_survival(const std::vector<double>& times,
                                     const std::vector<double>& distances, double forster_radius,
                                     double tau0, const Kappa2Motion& motion,
                                     const Kappa2DecaySettings& settings, double** out_view,
                                     int* n_out_view) {
    const Problem p = make_problem(distances, forster_radius, tau0, motion, settings);
    const auto range = time_range(times);
    const std::vector<double> e = mixed_survival(p, times, range.first, range.second);
    double* out = internal::new_double_view(times.size(), out_view, n_out_view);
    if (out == nullptr) return;
    std::copy(e.begin(), e.end(), out);
}

void time_resolved_transfer_kernel(const std::vector<double>& times,
                                   const std::vector<double>& distances, double forster_radius,
                                   double tau0, const Kappa2Motion& motion,
                                   const Kappa2DecaySettings& settings, double** out_view,
                                   int* n_out_view) {
    if (distances.empty())
        IMP_THROW("time_resolved_transfer_kernel: no distances", IMP::ValueException);
    std::vector<double> flat;
    for (double r : distances) { flat.push_back(1.0); flat.push_back(r); }
    const Problem p = make_problem(flat, forster_radius, tau0, motion, settings);
    const std::size_t nr = distances.size(), nt = times.size();
    const auto range = time_range(times);
    double* out = internal::new_double_view(nt * nr, out_view, n_out_view);
    if (out == nullptr) return;
    if (!(range.second > 0.0)) {
        for (std::size_t i = 0; i < nt * nr; ++i) out[i] = 1.0;
        return;
    }
    const Kernel K = make_kernel(p, range.first, range.second);
    for (std::size_t i = 0; i < nt; ++i) K.eval(times[i], out + i * nr);
}

void time_resolved_fret_decay(const std::vector<double>& times,
                              const std::vector<double>& donor_spectrum,
                              const std::vector<double>& distances, double forster_radius,
                              double tau0, const Kappa2Motion& motion,
                              const Kappa2DecaySettings& settings, double** out_view,
                              int* n_out_view) {
    const auto donor = pairs(donor_spectrum, "donor_spectrum", false);
    const Problem p = make_problem(distances, forster_radius, tau0, motion, settings);
    const auto range = time_range(times);
    const std::vector<double> e = mixed_survival(p, times, range.first, range.second);
    double* out = internal::new_double_view(times.size(), out_view, n_out_view);
    if (out == nullptr) return;
    for (std::size_t i = 0; i < times.size(); ++i) {
        double fd = 0.0;
        for (const auto& c : donor) fd += c.first * std::exp(-times[i] / c.second);
        out[i] = fd * e[i];
    }
}

double time_resolved_fret_efficiency(const std::vector<double>& donor_spectrum,
                                     const std::vector<double>& distances,
                                     double forster_radius, double tau0,
                                     const Kappa2Motion& motion,
                                     const Kappa2DecaySettings& settings) {
    const auto donor = pairs(donor_spectrum, "donor_spectrum", false);
    const Problem p = make_problem(distances, forster_radius, tau0, motion, settings);
    double tau_max = 0.0, k_max = 0.0, fd_int = 0.0;
    for (const auto& c : donor) {
        if (!(c.second > 0.0))
            IMP_THROW("time_resolved_fret: lifetimes must be positive", IMP::ValueException);
        tau_max = std::max(tau_max, c.second);
        fd_int += c.first * c.second;
    }
    for (const auto& r : p.dist) k_max = std::max(k_max, r.second * 4.0);
    const double t_end = 40.0 * tau_max;
    const double t_lo = std::max(std::min(1e-4 * tau_max, 1e-3 / std::max(k_max, 1e-300)), 1e-7 * t_end);
    // panels: [0, t_lo] then geometric, 8-point Gauss--Legendre each
    static const double gx[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290,
                                 -0.1834346424956498, 0.1834346424956498, 0.5255324099163290,
                                 0.7966664774136267, 0.9602898564975363};
    static const double gw[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873,
                                 0.3626837833783620, 0.3626837833783620, 0.3137066458778873,
                                 0.2223810344533745, 0.1012285362903763};
    std::vector<double> edges{0.0};
    for (double t = t_lo; t < t_end; t *= 1.25) edges.push_back(t);
    edges.push_back(t_end);
    std::vector<double> nodes, weights;
    for (std::size_t e = 0; e + 1 < edges.size(); ++e) {
        const double a = edges[e], b = edges[e + 1];
        for (int i = 0; i < 8; ++i) {
            nodes.push_back(0.5 * (a + b) + 0.5 * (b - a) * gx[i]);
            weights.push_back(0.5 * (b - a) * gw[i]);
        }
    }
    const std::vector<double> eps = mixed_survival(p, nodes, t_lo, t_end);
    double fda_int = 0.0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        double fd = 0.0;
        for (const auto& c : donor) fd += c.first * std::exp(-nodes[i] / c.second);
        fda_int += weights[i] * fd * eps[i];
    }
    return 1.0 - fda_int / fd_int;
}

namespace {
//! Lawson--Hanson non-negative least squares, min |A x - b|, A row-major m x n.
std::vector<double> nnls(const std::vector<double>& A, const std::vector<double>& b, int m, int n) {
    std::vector<double> x(n, 0.0);
    std::vector<char> passive(n, 0);
    auto gradient = [&](std::vector<double>& w) {
        std::vector<double> r(m);
        for (int i = 0; i < m; ++i) {
            double acc = b[i];
            for (int j = 0; j < n; ++j) acc -= A[i * n + j] * x[j];
            r[i] = acc;
        }
        w.assign(n, 0.0);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) w[j] += A[i * n + j] * r[i];
    };
    // least squares on the passive set by normal equations (Cholesky)
    auto solve_passive = [&](std::vector<double>& z) {
        std::vector<int> P;
        for (int j = 0; j < n; ++j) if (passive[j]) P.push_back(j);
        const int k = static_cast<int>(P.size());
        std::vector<double> G(k * k, 0.0), g(k, 0.0);
        for (int a = 0; a < k; ++a) {
            for (int c = a; c < k; ++c) {
                double acc = 0.0;
                for (int i = 0; i < m; ++i) acc += A[i * n + P[a]] * A[i * n + P[c]];
                G[a * k + c] = G[c * k + a] = acc;
            }
            for (int i = 0; i < m; ++i) g[a] += A[i * n + P[a]] * b[i];
        }
        for (int a = 0; a < k; ++a) G[a * k + a] *= 1.0 + 1e-12;
        // Cholesky
        for (int a = 0; a < k; ++a) {
            for (int c = 0; c <= a; ++c) {
                double acc = G[a * k + c];
                for (int l = 0; l < c; ++l) acc -= G[a * k + l] * G[c * k + l];
                if (a == c) G[a * k + a] = std::sqrt(std::max(acc, 1e-300));
                else G[a * k + c] = acc / G[c * k + c];
            }
        }
        for (int a = 0; a < k; ++a) {
            double acc = g[a];
            for (int l = 0; l < a; ++l) acc -= G[a * k + l] * g[l];
            g[a] = acc / G[a * k + a];
        }
        for (int a = k - 1; a >= 0; --a) {
            double acc = g[a];
            for (int l = a + 1; l < k; ++l) acc -= G[l * k + a] * g[l];
            g[a] = acc / G[a * k + a];
        }
        z.assign(n, 0.0);
        for (int a = 0; a < k; ++a) z[P[a]] = g[a];
    };
    std::vector<double> w, z;
    for (int outer = 0; outer < 3 * n; ++outer) {
        gradient(w);
        int best = -1;
        double wmax = 1e-14;
        for (int j = 0; j < n; ++j)
            if (!passive[j] && w[j] > wmax) { wmax = w[j]; best = j; }
        if (best < 0) break;
        passive[best] = 1;
        for (int inner = 0; inner < 3 * n; ++inner) {
            solve_passive(z);
            bool ok = true;
            for (int j = 0; j < n; ++j) if (passive[j] && z[j] <= 0.0) ok = false;
            if (ok) { x = z; break; }
            double alpha = 1.0;
            for (int j = 0; j < n; ++j)
                if (passive[j] && z[j] <= 0.0) alpha = std::min(alpha, x[j] / (x[j] - z[j]));
            for (int j = 0; j < n; ++j) {
                if (!passive[j]) continue;
                x[j] += alpha * (z[j] - x[j]);
                if (x[j] <= 1e-15) { x[j] = 0.0; passive[j] = 0; }
            }
        }
    }
    return x;
}
}  // namespace

void time_resolved_transfer_rates(const std::vector<double>& distances, double forster_radius,
                                  double tau0, const Kappa2Motion& motion,
                                  const Kappa2DecaySettings& settings, double t_max, int n_rates,
                                  double** out_view, int* n_out_view) {
    if (!(t_max > 0.0) || n_rates < 2)
        IMP_THROW("time_resolved_transfer_rates: t_max > 0 and n_rates >= 2", IMP::ValueException);
    const auto pr = pairs(distances, "distances", true);
    std::vector<double> rs;
    std::vector<double> ps;
    for (const auto& x : pr) { ps.push_back(x.first); rs.push_back(x.second); }
    // fitting times: log-spaced and linear, so both the early decay and the bulk count
    std::vector<double> t;
    const int nlog = 64, nlin = 64;
    for (int i = 0; i < nlog; ++i) t.push_back(t_max * 1e-4 * std::pow(1e4, i / (nlog - 1.0)));
    for (int i = 1; i <= nlin; ++i) t.push_back(t_max * i / nlin);
    std::sort(t.begin(), t.end());
    double* kv = nullptr;
    int nk = 0;
    time_resolved_transfer_kernel(t, rs, forster_radius, tau0, motion, settings, &kv, &nk);
    const int m = static_cast<int>(t.size()), nr = static_cast<int>(rs.size());
    std::vector<double> kappa(n_rates, 0.0);
    for (int j = 1; j < n_rates; ++j)
        kappa[j] = 0.005 * std::pow(4.0 / 0.005, (j - 1.0) / std::max(1, n_rates - 2));
    std::vector<double> out;
    for (int r = 0; r < nr; ++r) {
        const double k = 1.5 / tau0 * std::pow(forster_radius / rs[r], 6);
        std::vector<double> A(m * n_rates), b(m);
        for (int i = 0; i < m; ++i) {
            b[i] = kv[i * nr + r];
            for (int j = 0; j < n_rates; ++j) A[i * n_rates + j] = std::exp(-k * kappa[j] * t[i]);
        }
        const std::vector<double> c = nnls(A, b, m, n_rates);
        for (int j = 0; j < n_rates; ++j) {
            if (!(c[j] > 0.0)) continue;
            out.push_back(ps[r] * c[j]);
            out.push_back(k * kappa[j]);
        }
    }
    std::free(kv);
    double* o = internal::new_double_view(out.size(), out_view, n_out_view);
    if (o == nullptr) return;
    std::copy(out.begin(), out.end(), o);
}

IMPBFF_END_NAMESPACE
