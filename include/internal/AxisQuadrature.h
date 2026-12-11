/**
 *  \file IMP/bff/internal/AxisQuadrature.h
 *  \brief Quadrature over cos(beta) for distributions concentrated about an axis.
 *
 * The wobbling potential exp(k P2(cos beta)) of PRD-161 concentrates within
 * ~1/(3k) of cos(beta) = 1; a uniform rule misses it for large k. Panels in
 * s = 1 - cos(beta), geometric from 1e-7 to 0.05 and uniform above, each with
 * 24-point Gauss--Legendre: exact to ~1e-12 for k up to 1e5 and for the
 * Legendre basis (degree <= 80) of the Galerkin correlation times.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_INTERNAL_AXIS_QUADRATURE_H
#define IMPBFF_INTERNAL_AXIS_QUADRATURE_H

#include <IMP/bff/bff_config.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

IMPBFF_BEGIN_INTERNAL_NAMESPACE

//! Gauss--Legendre nodes and weights on [-1, 1].
inline void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.assign(n, 0.0); w.assign(n, 0.0);
    for (int i = 0; i < (n + 1) / 2; ++i) {
        double z = std::cos(M_PI * (i + 0.75) / (n + 0.5)), pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            const double z1 = z; z = z1 - p1 / pp;
            if (std::fabs(z - z1) < 1e-15) break;
        }
        x[i] = -z; x[n - 1 - i] = z;
        w[i] = w[n - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
}

//! (c, weight) nodes on c = cos(beta) in [0, 1]; never touching c = 1.
inline const std::vector<std::pair<double, double>>& axis_quadrature() {
    static const std::vector<std::pair<double, double>> q = [] {
        std::vector<std::pair<double, double>> out;
        std::vector<double> edges{0.0};
        for (double s = 1e-7; s < 0.05; s *= 1.5) edges.push_back(s);
        for (double s = 0.05; s < 1.0 - 1e-12; s += 0.025) edges.push_back(s);
        edges.push_back(1.0);
        std::sort(edges.begin(), edges.end());
        std::vector<double> gx, gw;
        gauss_legendre(24, gx, gw);
        for (std::size_t p = 0; p + 1 < edges.size(); ++p) {
            const double a = edges[p], b = edges[p + 1];
            if (b - a <= 0.0) continue;
            for (std::size_t i = 0; i < gx.size(); ++i) {
                const double s = 0.5 * (a + b) + 0.5 * (b - a) * gx[i];
                out.emplace_back(1.0 - s, 0.5 * (b - a) * gw[i]);
            }
        }
        return out;
    }();
    return q;
}

IMPBFF_END_INTERNAL_NAMESPACE

#endif
