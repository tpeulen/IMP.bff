/**
 * \file SolventExcludedSurface.cpp
 * \brief Accessible probe centres, their exterior sheets, and the distance
 *        to the solvent-excluded surface.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/structure/SolventExcludedSurface.h>
#include <IMP/bff/structure/SolventAccessibleSurface.h>
#include <IMP/bff/internal/OutputView.h>
#include <IMP/bff/util/IMPCompatibility.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

namespace {

/* Names carry a `ses_` prefix: the unity build compiles this file into one
   translation unit with every other source of the module. */

//! A uniform cell list over points, compressed-row: the items of cell `k`
//! are `items[start[k] .. start[k + 1])`.
struct SesCells {
    double lo[3];
    double cell;
    int dim[3];
    std::vector<int> start;
    std::vector<int> items;

    SesCells() : cell(1.0) {
        lo[0] = lo[1] = lo[2] = 0.0;
        dim[0] = dim[1] = dim[2] = 0;
    }

    void build(const std::vector<double>& xyz, double cell_size) {
        const std::size_t n = xyz.size() / 3;
        cell = cell_size;
        double hi[3];
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::numeric_limits<double>::max();
            hi[k] = -std::numeric_limits<double>::max();
        }
        for (std::size_t i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], xyz[3 * i + k]);
                hi[k] = std::max(hi[k], xyz[3 * i + k]);
            }
        if (n == 0)
            for (int k = 0; k < 3; ++k) lo[k] = hi[k] = 0.0;
        for (int k = 0; k < 3; ++k)
            dim[k] = static_cast<int>(std::floor((hi[k] - lo[k]) / cell)) + 1;
        const std::size_t n_cells =
                static_cast<std::size_t>(dim[0]) * dim[1] * dim[2];
        start.assign(n_cells + 1, 0);
        std::vector<int> owner(n);
        for (std::size_t i = 0; i < n; ++i) {
            owner[i] = index_of(&xyz[3 * i]);
            ++start[owner[i] + 1];
        }
        for (std::size_t c = 0; c < n_cells; ++c) start[c + 1] += start[c];
        items.resize(n);
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (std::size_t i = 0; i < n; ++i) items[fill[owner[i]]++] = static_cast<int>(i);
    }

    int coord(const double* p, int k) const {
        return static_cast<int>(std::floor((p[k] - lo[k]) / cell));
    }

    int index_of(const double* p) const {
        int c[3];
        for (int k = 0; k < 3; ++k) c[k] = std::min(std::max(coord(p, k), 0), dim[k] - 1);
        return (c[0] * dim[1] + c[1]) * dim[2] + c[2];
    }

    //! Call `f(item)` for every item in the cells within `reach` of `p`.
    template <class F>
    void visit(const double* p, double reach, F f) const {
        int c0[3], c1[3];
        for (int k = 0; k < 3; ++k) {
            c0[k] = std::max(static_cast<int>(std::floor((p[k] - reach - lo[k]) / cell)), 0);
            c1[k] = std::min(static_cast<int>(std::floor((p[k] + reach - lo[k]) / cell)),
                             dim[k] - 1);
            if (c0[k] > c1[k]) return;
        }
        for (int x = c0[0]; x <= c1[0]; ++x)
            for (int y = c0[1]; y <= c1[1]; ++y)
                for (int z = c0[2]; z <= c1[2]; ++z) {
                    const int c = (x * dim[1] + y) * dim[2] + z;
                    for (int k = start[c]; k < start[c + 1]; ++k) f(items[k]);
                }
    }
};

inline double ses_d2(const double* a, const double* b) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

//! The spheres, and the one test everything below is built from: is a point
//! a free place for a probe centre?
struct SesSpheres {
    const std::vector<double>& xyz;
    std::vector<double> R;  // r_i + r_p
    double r_max;
    SesCells cells;

    SesSpheres(const std::vector<double>& x, const std::vector<double>& radii,
               double probe)
        : xyz(x), R(radii.size()), r_max(0.0) {
        for (std::size_t i = 0; i < radii.size(); ++i) {
            R[i] = radii[i] + probe;
            r_max = std::max(r_max, R[i]);
        }
        cells.build(xyz, std::max(r_max, 0.5));
    }

    /*! True when `m` is outside every sphere. Spheres `a` and `b` (the ones
        the segment's ends sit on, -1 for none) are shrunk by `tol_scale / R`,
        the dip of a segment of length L into a sphere it starts on being at
        most L^2 / 8R; `tol_scale` is L^2 / 8. */
    bool free_point(const double* m, int a, int b, double tol_scale) const {
        bool ok = true;
        cells.visit(m, r_max, [&](int c) {
            if (!ok) return;
            double r = R[c];
            if (c == a || c == b) r -= tol_scale / std::max(r, 1e-12);
            if (r <= 0.0) return;
            if (ses_d2(m, &xyz[3 * c]) < r * r) ok = false;
        });
        return ok;
    }

    bool free_segment(const double* p, const double* q, int a, int b,
                      double tol_scale) const {
        const double m[3] = {0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]),
                             0.5 * (p[2] + q[2])};
        return free_point(m, a, b, tol_scale);
    }
};

//! Union-find with path halving and union by size.
struct SesUnionFind {
    std::vector<int> parent, size;
    explicit SesUnionFind(std::size_t n) : parent(n), size(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int find(int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (size[a] < size[b]) std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    }
};

}  // namespace

SolventExcludedSurface::SolventExcludedSurface()
    : probe_radius_(0.0), grid_spacing_(0.0), n_accessible_(0), n_sheets_(0),
      n_exterior_sheets_(0), n_unresolved_(0), cell_(1.0) {
    lo_[0] = lo_[1] = lo_[2] = 0.0;
    dim_[0] = dim_[1] = dim_[2] = 0;
}

SolventExcludedSurface::SolventExcludedSurface(
        const std::vector<double>& xyz, const std::vector<double>& radii,
        double probe_radius, int n_sphere_points, bool exterior_only,
        double grid_spacing, int max_grid_points)
    : SolventExcludedSurface() {
    const std::size_t n_atoms = radii.size();
    if (xyz.size() != 3 * n_atoms) {
        IMP_THROW("SolventExcludedSurface: " << xyz.size() << " coordinates for "
                  << n_atoms << " radii; expected three per atom",
                  IMP::ValueException);
    }
    if (!(probe_radius >= 0.0)) {
        IMP_THROW("SolventExcludedSurface: probe radius must be >= 0, not "
                  << probe_radius, IMP::ValueException);
    }
    if (n_sphere_points < 4) {
        IMP_THROW("SolventExcludedSurface: n_sphere_points must be >= 4, not "
                  << n_sphere_points, IMP::ValueException);
    }
    if (exterior_only && !(grid_spacing > 0.0)) {
        IMP_THROW("SolventExcludedSurface: grid spacing must be > 0, not "
                  << grid_spacing, IMP::ValueException);
    }
    for (std::size_t i = 0; i < n_atoms; ++i) {
        if (!(radii[i] >= 0.0)) {
            IMP_THROW("SolventExcludedSurface: radius " << i << " is " << radii[i]
                      << "; radii must be >= 0", IMP::ValueException);
        }
    }
    probe_radius_ = probe_radius;
    if (n_atoms == 0) return;

    const SesSpheres sph(xyz, radii, probe_radius);
    const std::vector<double> unit = sphere_points(n_sphere_points);
    const int n_unit = n_sphere_points;

    // ---- 1. accessible probe centres (Shrake-Rupley) -----------------------
    std::vector<std::vector<int> > kept(n_atoms);
#pragma omp parallel for schedule(dynamic, 64)
    for (long a = 0; a < static_cast<long>(n_atoms); ++a) {
        const double* xa = &xyz[3 * a];
        const double Ra = sph.R[a];
        if (Ra <= 0.0) continue;
        std::vector<int> nb;
        sph.cells.visit(xa, Ra + sph.r_max, [&](int b) {
            if (b == a) return;
            const double s = Ra + sph.R[b];
            if (ses_d2(xa, &xyz[3 * b]) < s * s) nb.push_back(b);
        });
        int last = -1;
        for (int j = 0; j < n_unit; ++j) {
            const double p[3] = {xa[0] + Ra * unit[3 * j], xa[1] + Ra * unit[3 * j + 1],
                                 xa[2] + Ra * unit[3 * j + 2]};
            if (last >= 0) {
                const double Rb = sph.R[last];
                if (ses_d2(p, &xyz[3 * last]) < Rb * Rb) continue;
            }
            bool occluded = false;
            for (std::size_t k = 0; k < nb.size(); ++k) {
                const int b = nb[k];
                const double Rb = sph.R[b];
                if (ses_d2(p, &xyz[3 * b]) < Rb * Rb) {
                    occluded = true;
                    last = b;
                    break;
                }
            }
            if (!occluded) kept[a].push_back(j);
        }
    }
    std::vector<double> pts;
    std::vector<int> owner;
    for (std::size_t a = 0; a < n_atoms; ++a) {
        const double Ra = sph.R[a];
        for (int j : kept[a]) {
            for (int k = 0; k < 3; ++k) pts.push_back(xyz[3 * a + k] + Ra * unit[3 * j + k]);
            owner.push_back(static_cast<int>(a));
        }
        std::vector<int>().swap(kept[a]);
    }
    const int n_pts = static_cast<int>(owner.size());
    n_accessible_ = n_pts;
    if (n_pts == 0) return;

    // ---- 2. sheets: probe centres joined through free space ----------------
    const double link = 2.0 * sph.r_max * std::sqrt(4.0 * M_PI / n_unit);
    const double link2 = link * link;
    const double link_tol = link2 / 8.0;
    SesUnionFind uf(n_pts);
    {
        SesCells pc;
        pc.build(pts, link);
        for (int i = 0; i < n_pts; ++i) {
            const double* p = &pts[3 * i];
            pc.visit(p, link, [&](int j) {
                if (j <= i) return;
                const double* q = &pts[3 * j];
                if (ses_d2(p, q) >= link2) return;
                if (uf.find(i) == uf.find(j)) return;
                if (sph.free_segment(p, q, owner[i], owner[j], link_tol)) uf.unite(i, j);
            });
        }
    }
    std::vector<int> root(n_pts);
    for (int i = 0; i < n_pts; ++i) root[i] = uf.find(i);
    for (int i = 0; i < n_pts; ++i)
        if (root[i] == i) ++n_sheets_;

    std::vector<char> keep(n_pts, 1);
    if (exterior_only) {
        // ---- 3. exterior: flood fill of the free space from the box faces --
        double h = grid_spacing;
        double lo[3], ext[3];
        int g[3];
        double mn[3], mx[3];
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::numeric_limits<double>::max();
            mx[k] = -std::numeric_limits<double>::max();
        }
        for (std::size_t a = 0; a < n_atoms; ++a)
            for (int k = 0; k < 3; ++k) {
                mn[k] = std::min(mn[k], xyz[3 * a + k]);
                mx[k] = std::max(mx[k], xyz[3 * a + k]);
            }
        for (;;) {
            const double padh = sph.r_max + 2.0 * h;
            double n_total = 1.0;
            for (int k = 0; k < 3; ++k) {
                lo[k] = mn[k] - padh;
                ext[k] = mx[k] - mn[k] + 2.0 * padh;
                g[k] = static_cast<int>(std::ceil(ext[k] / h)) + 1;
                n_total *= g[k];
            }
            if (n_total <= std::max(max_grid_points, 1000)) break;
            h *= 1.05;
        }
        grid_spacing_ = h;
        const std::size_t gyz = static_cast<std::size_t>(g[1]) * g[2];
        const std::size_t n_grid = gyz * g[0];
        enum { BLOCKED = 1, BAND = 2, EXTERIOR = 4 };
        std::vector<std::uint8_t> state(n_grid, 0);
        for (std::size_t a = 0; a < n_atoms; ++a) {
            const double Ra = sph.R[a];
            if (Ra <= 0.0) continue;
            const double reach = Ra + 0.5 * h;
            const double* xa = &xyz[3 * a];
            int i0[3], i1[3];
            for (int k = 0; k < 3; ++k) {
                i0[k] = std::max(static_cast<int>(std::ceil((xa[k] - reach - lo[k]) / h)), 0);
                i1[k] = std::min(static_cast<int>(std::floor((xa[k] + reach - lo[k]) / h)),
                                 g[k] - 1);
            }
            for (int x = i0[0]; x <= i1[0]; ++x) {
                const double dx = lo[0] + x * h - xa[0];
                for (int y = i0[1]; y <= i1[1]; ++y) {
                    const double dy = lo[1] + y * h - xa[1];
                    const double dxy = dx * dx + dy * dy;
                    if (dxy >= reach * reach) continue;
                    std::uint8_t* row = &state[x * gyz + static_cast<std::size_t>(y) * g[2]];
                    for (int z = i0[2]; z <= i1[2]; ++z) {
                        const double dz = lo[2] + z * h - xa[2];
                        const double d2 = dxy + dz * dz;
                        if (d2 < Ra * Ra) row[z] |= BLOCKED;
                        else if (d2 < reach * reach) row[z] |= BAND;
                    }
                }
            }
        }
        auto point_of = [&](std::size_t v, double* p) {
            const int x = static_cast<int>(v / gyz);
            const int y = static_cast<int>((v / g[2]) % g[1]);
            const int z = static_cast<int>(v % g[2]);
            p[0] = lo[0] + x * h;
            p[1] = lo[1] + y * h;
            p[2] = lo[2] + z * h;
        };
        std::vector<std::size_t> queue;
        queue.reserve(n_grid / 4);
        for (int x = 0; x < g[0]; ++x)
            for (int y = 0; y < g[1]; ++y)
                for (int z = 0; z < g[2]; ++z) {
                    if (x != 0 && y != 0 && z != 0 && x != g[0] - 1 && y != g[1] - 1 &&
                        z != g[2] - 1)
                        continue;
                    const std::size_t v = x * gyz + static_cast<std::size_t>(y) * g[2] + z;
                    if (state[v] & (BLOCKED | EXTERIOR)) continue;
                    state[v] |= EXTERIOR;
                    queue.push_back(v);
                }
        const std::ptrdiff_t step[6] = {static_cast<std::ptrdiff_t>(gyz),
                                        -static_cast<std::ptrdiff_t>(gyz),
                                        static_cast<std::ptrdiff_t>(g[2]),
                                        -static_cast<std::ptrdiff_t>(g[2]), 1, -1};
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const std::size_t u = queue[head];
            const int ux = static_cast<int>(u / gyz);
            const int uy = static_cast<int>((u / g[2]) % g[1]);
            const int uz = static_cast<int>(u % g[2]);
            const bool inside[6] = {ux + 1 < g[0], ux > 0, uy + 1 < g[1],
                                    uy > 0,        uz + 1 < g[2], uz > 0};
            for (int s = 0; s < 6; ++s) {
                if (!inside[s]) continue;
                const std::size_t v = u + step[s];
                if (state[v] & (BLOCKED | EXTERIOR)) continue;
                if ((state[u] & BAND) && (state[v] & BAND)) {
                    double pu[3], pv[3];
                    point_of(u, pu);
                    point_of(v, pv);
                    if (!sph.free_segment(pu, pv, -1, -1, 0.0)) continue;
                }
                state[v] |= EXTERIOR;
                queue.push_back(v);
            }
        }
        std::vector<std::size_t>().swap(queue);

        // A sheet is exterior when one of its probe centres sees an exterior
        // grid point at a corner of its cell; it is resolved when it sees any
        // free grid point at all.
        const double corner_tol = 3.0 * h * h / 8.0;
        std::vector<char> sheet_exterior(n_pts, 0), sheet_free(n_pts, 0);
        for (int i = 0; i < n_pts; ++i) {
            const int r = root[i];
            if (sheet_exterior[r]) continue;
            const double* p = &pts[3 * i];
            int c[3];
            for (int k = 0; k < 3; ++k)
                c[k] = std::min(std::max(static_cast<int>(std::floor((p[k] - lo[k]) / h)), 0),
                                g[k] - 2);
            for (int corner = 0; corner < 8 && !sheet_exterior[r]; ++corner) {
                const std::size_t v = (c[0] + (corner & 1)) * gyz +
                                      static_cast<std::size_t>(c[1] + ((corner >> 1) & 1)) * g[2] +
                                      (c[2] + ((corner >> 2) & 1));
                if (state[v] & BLOCKED) continue;
                double pv[3];
                point_of(v, pv);
                if (!sph.free_segment(p, pv, owner[i], -1, corner_tol)) continue;
                sheet_free[r] = 1;
                if (state[v] & EXTERIOR) sheet_exterior[r] = 1;
            }
        }
        for (int i = 0; i < n_pts; ++i) {
            const int r = root[i];
            keep[i] = sheet_exterior[r];
            if (!sheet_free[r]) ++n_unresolved_;
            if (i == r && sheet_exterior[r]) ++n_exterior_sheets_;
        }
    } else {
        n_exterior_sheets_ = n_sheets_;
    }

    // ---- 4. the kept centres, and a cell list for the distance queries -----
    for (int i = 0; i < n_pts; ++i) {
        if (!keep[i]) continue;
        for (int k = 0; k < 3; ++k) centres_.push_back(pts[3 * i + k]);
        centre_atom_.push_back(owner[i]);
    }
    if (centre_atom_.empty()) return;
    SesCells kc;
    kc.build(centres_, 2.0);
    cell_ = kc.cell;
    for (int k = 0; k < 3; ++k) {
        lo_[k] = kc.lo[k];
        dim_[k] = kc.dim[k];
    }
    cell_start_.swap(kc.start);
    cell_items_.swap(kc.items);
}

void SolventExcludedSurface::distances(const std::vector<double>& query_xyz,
                                       std::vector<double>& out) const {
    if (query_xyz.size() % 3 != 0) {
        IMP_THROW("SolventExcludedSurface: " << query_xyz.size()
                  << " query coordinates; expected three per point",
                  IMP::ValueException);
    }
    const long n = static_cast<long>(query_xyz.size() / 3);
    out.assign(n, std::numeric_limits<double>::quiet_NaN());
    if (centre_atom_.empty()) return;
#pragma omp parallel for schedule(dynamic, 256)
    for (long i = 0; i < n; ++i) {
        const double* q = &query_xyz[3 * i];
        int c[3], reach = 0;
        for (int k = 0; k < 3; ++k) {
            c[k] = static_cast<int>(std::floor((q[k] - lo_[k]) / cell_));
            reach = std::max(reach, std::max(std::abs(c[k]), std::abs(dim_[k] - 1 - c[k])));
        }
        double best = std::numeric_limits<double>::max();
        for (int s = 0; s <= reach; ++s) {
            // shell s: cells at Chebyshev distance exactly s from c
            for (int x = c[0] - s; x <= c[0] + s; ++x) {
                if (x < 0 || x >= dim_[0]) continue;
                const bool xe = (x == c[0] - s || x == c[0] + s);
                for (int y = c[1] - s; y <= c[1] + s; ++y) {
                    if (y < 0 || y >= dim_[1]) continue;
                    const bool ye = xe || (y == c[1] - s || y == c[1] + s);
                    const int zstep = ye ? 1 : 2 * s;
                    for (int z = c[2] - s; z <= c[2] + s; z += std::max(zstep, 1)) {
                        if (z < 0 || z >= dim_[2]) continue;
                        const int cell = (x * dim_[1] + y) * dim_[2] + z;
                        for (int k = cell_start_[cell]; k < cell_start_[cell + 1]; ++k) {
                            const double d2 = ses_d2(q, &centres_[3 * cell_items_[k]]);
                            if (d2 < best) best = d2;
                        }
                    }
                }
            }
            // any centre in shell s + 1 or beyond is at least s cells away
            const double bound = s * cell_;
            if (best <= bound * bound) break;
        }
        out[i] = std::sqrt(best) - probe_radius_;
    }
}

void SolventExcludedSurface::get_distances(const std::vector<double>& query_xyz,
                                           double** out_view, int* n_out_view) const {
    std::vector<double> d;
    distances(query_xyz, d);
    double* out = internal::new_double_view(d.size(), out_view, n_out_view);
    if (!out) return;
    std::copy(d.begin(), d.end(), out);
}

void SolventExcludedSurface::get_mean_distances(const std::vector<double>& query_xyz,
                                                const std::vector<int>& group,
                                                double** out_view,
                                                int* n_out_view) const {
    if (group.size() * 3 != query_xyz.size()) {
        IMP_THROW("SolventExcludedSurface: " << group.size() << " group indices for "
                  << query_xyz.size() / 3 << " points", IMP::ValueException);
    }
    std::vector<double> d;
    distances(query_xyz, d);
    int n_groups = 0;
    for (int g : group) n_groups = std::max(n_groups, g + 1);
    std::vector<double> sum(n_groups, 0.0);
    std::vector<int> count(n_groups, 0);
    for (std::size_t i = 0; i < group.size(); ++i) {
        if (group[i] < 0) continue;
        sum[group[i]] += d[i];
        ++count[group[i]];
    }
    double* out = internal::new_double_view(n_groups, out_view, n_out_view);
    if (!out) return;
    for (int g = 0; g < n_groups; ++g)
        out[g] = count[g] ? sum[g] / count[g] : std::numeric_limits<double>::quiet_NaN();
}

void SolventExcludedSurface::get_probe_centres(double** out_view, int* n_out_view) const {
    double* out = internal::new_double_view(centres_.size(), out_view, n_out_view);
    if (!out) return;
    std::copy(centres_.begin(), centres_.end(), out);
}

void SolventExcludedSurface::get_probe_centre_atoms(int** out_view_i,
                                                    int* n_out_view_i) const {
    int* out = internal::new_int_view(centre_atom_.size(), out_view_i, n_out_view_i);
    if (!out) return;
    std::copy(centre_atom_.begin(), centre_atom_.end(), out);
}

IMPBFF_END_NAMESPACE
