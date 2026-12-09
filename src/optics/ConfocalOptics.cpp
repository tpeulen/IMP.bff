/**
 *  \file IMP/bff/ConfocalOptics.cpp
 *  \brief Vectorial confocal optics: implementation.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/optics/ConfocalOptics.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if __has_include("pocketfft/pocketfft_hdronly.h")
#include "pocketfft/pocketfft_hdronly.h"
#define IMPBFF_CONFOCAL_HAS_POCKETFFT 1
#endif

IMPBFF_BEGIN_NAMESPACE

// unique names: IMP's unity build shares one translation unit (and its anonymous namespace)
namespace {

typedef std::complex<double> confocal_cplx;
const double kConfocalPi = 3.14159265358979323846;
// xx yy zz xy xz yz
const int kConfocalSymA[6] = {0, 1, 2, 0, 0, 1};
const int kConfocalSymB[6] = {0, 1, 2, 1, 2, 2};

//! The pupil grid: u = n sin(theta) / NA on cell centres, row = y.
struct ConfocalPupilGrid {
  int n;
  double na, n_imm, du;
  std::vector<double> g;                        // grid coordinate per index
  std::vector<double> cos_t, sin_t, cphi, sphi; // per pupil point
  std::vector<char> inside;

  ConfocalPupilGrid(int n_, double na_, double n_imm_) : n(n_), na(na_), n_imm(n_imm_) {
    if (n < 4) throw std::invalid_argument("confocal optics: n_pupil must be >= 4");
    if (!(na > 0) || !(n_imm > 0) || na >= n_imm)
      throw std::invalid_argument("confocal optics: need 0 < na < n_imm");
    du = 2.0 / n;
    g.resize(n);
    for (int i = 0; i < n; ++i) g[i] = (i + 0.5) / n * 2.0 - 1.0;
    const size_t m = size_t(n) * n;
    cos_t.resize(m); sin_t.resize(m); cphi.resize(m); sphi.resize(m); inside.resize(m);
    for (int iy = 0; iy < n; ++iy)
      for (int ix = 0; ix < n; ++ix) {
        const size_t k = size_t(iy) * n + ix;
        const double rho = std::hypot(g[ix], g[iy]);
        inside[k] = rho <= 1.0;
        const double s = std::min(na * rho / n_imm, 1.0 - 1e-12);
        sin_t[k] = s;
        cos_t[k] = std::sqrt(1.0 - s * s);
        const double phi = std::atan2(g[iy], g[ix]);
        cphi[k] = std::cos(phi);
        sphi[k] = std::sin(phi);
      }
  }
  double k_t(double wavelength, int i) const { return 2 * kConfocalPi / wavelength * na * g[i]; }
  double k_z(double wavelength, size_t k) const { return 2 * kConfocalPi / wavelength * n_imm * cos_t[k]; }
};

void confocal_check_len(int got, size_t want, const char* what) {
  if (size_t(got) != want)
    throw std::invalid_argument(std::string("confocal optics: ") + what + " has " + std::to_string(got) +
                                " values, expected " + std::to_string(want));
}

void confocal_hand_out(const std::vector<double>& v, double** out, int* n_out) {
  *n_out = int(v.size());
  *out = static_cast<double*>(std::malloc(sizeof(double) * std::max<size_t>(v.size(), 1)));
  if (!*out) throw std::bad_alloc();
  if (!v.empty()) std::memcpy(*out, v.data(), sizeof(double) * v.size());
}

//! sum over the pupil of F(iy, ix) exp(i sign_z kz z) exp(i (kt[iy] y + kt[ix] x)) for every (z, y, x).
//! `F` is (n_fields, N, N); the result (n_fields, nz, ny, nx), as two complex matrix products per z.
void confocal_pupil_transform(const ConfocalPupilGrid& P, double wavelength, const std::vector<confocal_cplx>& F, int n_fields,
                     const std::vector<double>& xs, const std::vector<double>& zs, double sign_z,
                     std::vector<confocal_cplx>& out) {
  const int N = P.n, nx = int(xs.size()), nz = int(zs.size());
  const size_t NN = size_t(N) * N;
  std::vector<confocal_cplx> Ex(size_t(N) * nx);         // [ix][x] = exp(i kt[ix] x); the same table for y
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < nx; ++j) Ex[size_t(i) * nx + j] = std::polar(1.0, P.k_t(wavelength, i) * xs[j]);
  std::vector<double> kz(NN);
  for (size_t k = 0; k < NN; ++k) kz[k] = P.k_z(wavelength, k);
  out.assign(size_t(n_fields) * nz * nx * nx, confocal_cplx(0, 0));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (int iz = 0; iz < nz; ++iz) {
    std::vector<confocal_cplx> A(NN), B(size_t(N) * nx);
    std::vector<confocal_cplx> pz(NN);
    for (size_t k = 0; k < NN; ++k) pz[k] = std::polar(1.0, sign_z * kz[k] * zs[iz]);
    for (int f = 0; f < n_fields; ++f) {
      const confocal_cplx* Ff = F.data() + size_t(f) * NN;
      bool any = false;
      for (size_t k = 0; k < NN; ++k) {
        A[k] = Ff[k] * pz[k];
        any = any || Ff[k] != confocal_cplx(0, 0);
      }
      if (!any) continue;
      // B[iy][x] = sum_ix A[iy][ix] Ex[ix][x]
      std::fill(B.begin(), B.end(), confocal_cplx(0, 0));
      for (int iy = 0; iy < N; ++iy) {
        confocal_cplx* Brow = B.data() + size_t(iy) * nx;
        for (int ix = 0; ix < N; ++ix) {
          const confocal_cplx a = A[size_t(iy) * N + ix];
          if (a == confocal_cplx(0, 0)) continue;
          const confocal_cplx* Erow = Ex.data() + size_t(ix) * nx;
          for (int j = 0; j < nx; ++j) Brow[j] += a * Erow[j];
        }
      }
      // out[y][x] = sum_iy Ey[iy][y] B[iy][x]
      confocal_cplx* O = out.data() + ((size_t(f) * nz + iz) * nx) * nx;
      for (int iy = 0; iy < N; ++iy) {
        const confocal_cplx* Brow = B.data() + size_t(iy) * nx;
        const confocal_cplx* Erow = Ex.data() + size_t(iy) * nx;
        for (int y = 0; y < nx; ++y) {
          const confocal_cplx e = Erow[y];
          confocal_cplx* Orow = O + size_t(y) * nx;
          for (int j = 0; j < nx; ++j) Orow[j] += e * Brow[j];
        }
      }
    }
  }
}

//! anti-aliased disk of radius r on a grid of spacing dx (area weights), odd size
std::vector<double> confocal_disk_kernel(double r, double dx, int& half) {
  half = int(std::ceil(r / dx)) + 1;
  const int w = 2 * half + 1;
  std::vector<double> k(size_t(w) * w, 0.0);
  const int sub = 4;
  for (int i = 0; i < w; ++i)
    for (int j = 0; j < w; ++j) {
      int hits = 0;
      for (int a = 0; a < sub; ++a)
        for (int b = 0; b < sub; ++b) {
          const double x = (j - half + (a + 0.5) / sub - 0.5) * dx;
          const double y = (i - half + (b + 0.5) / sub - 0.5) * dx;
          if (x * x + y * y <= r * r) ++hits;
        }
      k[size_t(i) * w + j] = double(hits) / (sub * sub) * dx * dx;
    }
  return k;
}

//! 2D linear convolution of every (n_planes, ny, nx) plane with a centred kernel (w x w), 'same' size
void confocal_convolve_same(std::vector<double>& planes, int n_planes, int ny, int nx,
                   const std::vector<double>& kern, int half) {
  const int w = 2 * half + 1;
#ifdef IMPBFF_CONFOCAL_HAS_POCKETFFT
  const size_t Py = size_t(ny + w - 1), Px = size_t(nx + w - 1);
  const size_t Pxh = Px / 2 + 1;
  pocketfft::shape_t shape{Py, Px};
  pocketfft::stride_t s_r{ptrdiff_t(sizeof(double) * Px), ptrdiff_t(sizeof(double))};
  pocketfft::stride_t s_c{ptrdiff_t(sizeof(confocal_cplx) * Pxh), ptrdiff_t(sizeof(confocal_cplx))};
  pocketfft::shape_t axes{0, 1};
  std::vector<double> kp(Py * Px, 0.0);
  for (int i = 0; i < w; ++i)
    for (int j = 0; j < w; ++j) kp[size_t(i) * Px + j] = kern[size_t(i) * w + j];
  std::vector<confocal_cplx> K(Py * Pxh);
  pocketfft::r2c(shape, s_r, s_c, axes, pocketfft::FORWARD, kp.data(), K.data(), 1.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (int p = 0; p < n_planes; ++p) {
    std::vector<double> a(Py * Px, 0.0);
    double* src = planes.data() + size_t(p) * ny * nx;
    for (int y = 0; y < ny; ++y)
      std::memcpy(a.data() + size_t(y) * Px, src + size_t(y) * nx, sizeof(double) * nx);
    std::vector<confocal_cplx> A(Py * Pxh);
    pocketfft::r2c(shape, s_r, s_c, axes, pocketfft::FORWARD, a.data(), A.data(), 1.0);
    for (size_t k = 0; k < A.size(); ++k) A[k] *= K[k];
    pocketfft::c2r(shape, s_c, s_r, axes, pocketfft::BACKWARD, A.data(), a.data(), 1.0 / double(Py * Px));
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x) src[size_t(y) * nx + x] = a[size_t(y + half) * Px + (x + half)];
  }
#else
  // direct summation (only where pocketfft is not on the include path)
  for (int p = 0; p < n_planes; ++p) {
    double* src = planes.data() + size_t(p) * ny * nx;
    std::vector<double> o(size_t(ny) * nx, 0.0);
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x) {
        double s = 0.0;
        for (int i = 0; i < w; ++i) {
          const int yy = y + i - half;
          if (yy < 0 || yy >= ny) continue;
          for (int j = 0; j < w; ++j) {
            const int xx = x + j - half;
            if (xx < 0 || xx >= nx) continue;
            s += src[size_t(yy) * nx + xx] * kern[size_t(i) * w + j];
          }
        }
        o[size_t(y) * nx + x] = s;
      }
    std::memcpy(src, o.data(), sizeof(double) * o.size());
  }
#endif
}

}  // namespace

namespace {
std::vector<double> confocal_jones_out(const confocal_cplx J[2][2]) {
  return {J[0][0].real(), J[0][0].imag(), J[0][1].real(), J[0][1].imag(),
          J[1][0].real(), J[1][0].imag(), J[1][1].real(), J[1][1].imag()};
}
}  // namespace

std::vector<double> jones_linear_element(double t_par, double t_perp, double retardance, double angle_deg) {
  const double a = angle_deg * kConfocalPi / 180.0, c = std::cos(a), s = std::sin(a);
  const confocal_cplx d0(t_par, 0.0), d1 = std::polar(t_perp, retardance);
  // R(-a) diag(d0, d1) R(a), R(a) = [[c, s], [-s, c]]
  const confocal_cplx J[2][2] = {{c * c * d0 + s * s * d1, c * s * (d0 - d1)},
                                 {c * s * (d0 - d1), s * s * d0 + c * c * d1}};
  return confocal_jones_out(J);
}

std::vector<double> jones_polarising_beamsplitter(bool reflected, double t_p, double t_s, double r_s, double r_p,
                                                  double angle_deg, double retardance) {
  for (double v : {t_p, t_s, r_s, r_p})
    if (!(v >= 0.0 && v <= 1.0))
      throw std::invalid_argument("jones_polarising_beamsplitter: intensities must lie in [0, 1]");
  if (t_p + r_p > 1.0 + 1e-9 || t_s + r_s > 1.0 + 1e-9)
    throw std::invalid_argument("jones_polarising_beamsplitter: T + R exceeds 1 for one polarisation");
  return reflected ? jones_linear_element(std::sqrt(r_p), std::sqrt(r_s), retardance, angle_deg)
                   : jones_linear_element(std::sqrt(t_p), std::sqrt(t_s), retardance, angle_deg);
}

std::vector<double> jones_multiply(double* in_a, int n_a, double* in_b, int n_b) {
  confocal_check_len(n_a, 8, "in_a");
  confocal_check_len(n_b, 8, "in_b");
  confocal_cplx A[2][2], B[2][2], J[2][2];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      A[i][j] = confocal_cplx(in_a[4 * i + 2 * j], in_a[4 * i + 2 * j + 1]);
      B[i][j] = confocal_cplx(in_b[4 * i + 2 * j], in_b[4 * i + 2 * j + 1]);
    }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) J[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j];
  return confocal_jones_out(J);
}

namespace {
typedef double ConfocalVec3[3];
inline void confocal_cross(const double* a, const double* b, double* o) {
  o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
inline double confocal_dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline bool confocal_normalise(double* a) {
  const double l = std::sqrt(confocal_dot(a, a));
  if (!(l > 1e-12)) return false;
  for (int i = 0; i < 3; ++i) a[i] /= l;
  return true;
}
inline void confocal_householder(const double* v, const double* n, double* o) {
  const double k = 2 * confocal_dot(v, n);
  for (int i = 0; i < 3; ++i) o[i] = v[i] - k * n[i];
}
}  // namespace

std::vector<double> jones_fold_path(double* in_start, int n_start, double* in_normals, int n_normals,
                                    int* in_reflected, int n_reflected, double* in_amplitudes, int n_amplitudes) {
  confocal_check_len(n_start, 6, "in_start");
  if (n_normals != 3 * n_reflected)
    throw std::invalid_argument("jones_fold_path: need 3 normal values per element");
  const int m = n_reflected;
  if (m == 0 || n_amplitudes % (4 * m) != 0 || n_amplitudes == 0)
    throw std::invalid_argument("jones_fold_path: need 4 amplitude values per element and wavelength");
  const int k = n_amplitudes / (4 * m);
  double d[3] = {in_start[0], in_start[1], in_start[2]}, ex[3] = {in_start[3], in_start[4], in_start[5]};
  if (!confocal_normalise(d)) throw std::invalid_argument("jones_fold_path: d0 is zero");
  const double dex = confocal_dot(ex, d);
  for (int i = 0; i < 3; ++i) ex[i] -= dex * d[i];
  if (!confocal_normalise(ex)) throw std::invalid_argument("jones_fold_path: ex0 is parallel to d0");
  double ey[3];
  confocal_cross(ex, d, ey);  // (ex, ey, -d) right-handed: the collection tensor's pupil frame
  // geometry per element: s, p_in, p_out (the ray's own frame; independent of wavelength)
  std::vector<double> S(3 * m), Pin(3 * m), Pout(3 * m);
  double u1[3] = {ex[0], ex[1], ex[2]};
  for (int j = 0; j < m; ++j) {
    double n[3] = {in_normals[3 * j], in_normals[3 * j + 1], in_normals[3 * j + 2]};
    if (!confocal_normalise(n)) throw std::invalid_argument("jones_fold_path: a normal is zero");
    double s[3];
    confocal_cross(d, n, s);
    if (!confocal_normalise(s)) {
      // normal incidence: s and p are degenerate; take the carried x axis as s
      for (int i = 0; i < 3; ++i) s[i] = u1[i];
    }
    double p[3];
    confocal_cross(d, s, p);
    double po[3] = {p[0], p[1], p[2]}, dn[3] = {d[0], d[1], d[2]};
    if (in_reflected[j]) {
      confocal_householder(p, n, po);
      confocal_householder(d, n, dn);
      double u[3];
      confocal_householder(u1, n, u);
      for (int i = 0; i < 3; ++i) u1[i] = u[i];
    }
    for (int i = 0; i < 3; ++i) {
      S[3 * j + i] = s[i]; Pin[3 * j + i] = p[i]; Pout[3 * j + i] = po[i]; d[i] = dn[i];
    }
  }
  double u2[3];
  confocal_cross(d, u1, u2);
  std::vector<double> out(8 * size_t(k));
  for (int w = 0; w < k; ++w) {
    // carry the two pupil basis fields through the path
    confocal_cplx E[2][3];
    for (int i = 0; i < 3; ++i) { E[0][i] = ex[i]; E[1][i] = ey[i]; }
    for (int j = 0; j < m; ++j) {
      const double* a = in_amplitudes + 4 * (size_t(w) * m + j);
      const confocal_cplx as(a[0], a[1]), ap(a[2], a[3]);
      const double* s = &S[3 * j];
      const double* pi = &Pin[3 * j];
      const double* po = &Pout[3 * j];
      for (int b = 0; b < 2; ++b) {
        confocal_cplx es = 0, ep = 0;
        for (int i = 0; i < 3; ++i) { es += E[b][i] * s[i]; ep += E[b][i] * pi[i]; }
        for (int i = 0; i < 3; ++i) E[b][i] = as * es * s[i] + ap * ep * po[i];
      }
    }
    confocal_cplx J[2][2];
    for (int b = 0; b < 2; ++b) {
      confocal_cplx c1 = 0, c2 = 0;
      for (int i = 0; i < 3; ++i) { c1 += E[b][i] * u1[i]; c2 += E[b][i] * u2[i]; }
      J[0][b] = c1; J[1][b] = c2;
    }
    const std::vector<double> v = confocal_jones_out(J);
    std::copy(v.begin(), v.end(), out.begin() + 8 * size_t(w));
  }
  return out;
}

std::vector<double> jones_band_average(double* in_jones, int n_jones, double* in_weight, int n_weight) {
  if (n_weight < 1 || size_t(n_jones) != 8 * size_t(n_weight))
    throw std::invalid_argument("jones_band_average: need 8 Jones values per weight");
  confocal_cplx H[2][2] = {{0, 0}, {0, 0}};
  double wsum = 0.0;
  for (int k = 0; k < n_weight; ++k) {
    const double w = in_weight[k];
    if (!(w >= 0.0)) throw std::invalid_argument("jones_band_average: weights must be >= 0");
    if (w == 0.0) continue;
    const double* v = in_jones + 8 * size_t(k);
    const confocal_cplx J[2][2] = {{confocal_cplx(v[0], v[1]), confocal_cplx(v[2], v[3])},
                                   {confocal_cplx(v[4], v[5]), confocal_cplx(v[6], v[7])}};
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) H[a][b] += w * (std::conj(J[0][a]) * J[0][b] + std::conj(J[1][a]) * J[1][b]);
    wsum += w;
  }
  if (!(wsum > 0)) throw std::invalid_argument("jones_band_average: the weights sum to zero");
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) H[a][b] /= wsum;
  // Hermitian PSD square root of a 2x2: (H + sqrt(det) I) / sqrt(tr + 2 sqrt(det))
  const double det = std::max(std::real(H[0][0] * H[1][1] - H[0][1] * H[1][0]), 0.0);
  const double sd = std::sqrt(det), tr = std::real(H[0][0] + H[1][1]);
  const double t = std::sqrt(std::max(tr + 2 * sd, 0.0));
  confocal_cplx R[2][2] = {{0, 0}, {0, 0}};
  if (t > 0) {
    R[0][0] = (H[0][0] + sd) / t; R[0][1] = H[0][1] / t;
    R[1][0] = H[1][0] / t;        R[1][1] = (H[1][1] + sd) / t;
  }
  return confocal_jones_out(R);
}

std::vector<double> axelrod_collection_factors(double na, double n_imm) {
  if (!(na > 0) || na >= n_imm) throw std::invalid_argument("axelrod_collection_factors: need 0 < na < n_imm");
  const double c = std::sqrt(1.0 - (na / n_imm) * (na / n_imm));
  const double d = 1.0 - c;
  return {(2 - 3 * c + c * c * c) / (6 * d), (1 - 3 * c + 3 * c * c - c * c * c) / (24 * d),
          (5 - 3 * c - c * c - c * c * c) / (8 * d)};
}

void cover_glass_phase(int n_pupil, double na, double n_imm, double n_glass, double wavelength, double dt_um,
                       double** out_phase, int* n_out_phase) {
  ConfocalPupilGrid P(n_pupil, na, n_imm);
  std::vector<double> ph(size_t(n_pupil) * n_pupil, 0.0);
  const double k0 = 2 * kConfocalPi / wavelength;
  for (int iy = 0; iy < n_pupil; ++iy)
    for (int ix = 0; ix < n_pupil; ++ix) {
      const double s = na * std::hypot(P.g[ix], P.g[iy]);
      const double opd = dt_um * (std::sqrt(std::max(n_glass * n_glass - s * s, 0.0)) -
                                  std::sqrt(std::max(n_imm * n_imm - s * s, 0.0)));
      ph[size_t(iy) * n_pupil + ix] = k0 * opd;
    }
  confocal_hand_out(ph, out_phase, n_out_phase);
}

void confocal_focus_tensor(int n_pupil, double na, double n_imm, double wavelength, double* in_field, int n_field,
                           double* in_phase, int n_phase, double* in_xs, int n_xs, double* in_zs, int n_zs,
                           double** out_tensor, int* n_out_tensor) {
  ConfocalPupilGrid P(n_pupil, na, n_imm);
  const size_t NN = size_t(n_pupil) * n_pupil;
  confocal_check_len(n_field, 4 * NN, "in_field");
  if (n_phase != 0) confocal_check_len(n_phase, NN, "in_phase");
  std::vector<confocal_cplx> F(3 * NN, confocal_cplx(0, 0));
  for (size_t k = 0; k < NN; ++k) {
    if (!P.inside[k]) continue;
    const confocal_cplx jx(in_field[k], in_field[NN + k]), jy(in_field[2 * NN + k], in_field[3 * NN + k]);
    if (jx == confocal_cplx(0, 0) && jy == confocal_cplx(0, 0)) continue;
    const double c = P.cphi[k], s = P.sphi[k];
    const confocal_cplx Es = -jx * s + jy * c;                       // along s = (-sin phi, cos phi)
    const confocal_cplx Ep = jx * c + jy * s;                        // along the pupil's radial p
    confocal_cplx apod = 1.0 / std::sqrt(P.cos_t[k]) * P.du * P.du;
    if (n_phase) apod *= std::polar(1.0, in_phase[k]);
    // focus side: s stays s, p tilts to (cos t cos phi, cos t sin phi, -sin t)
    F[k] = (Es * (-s) + Ep * (P.cos_t[k] * c)) * apod;
    F[NN + k] = (Es * c + Ep * (P.cos_t[k] * s)) * apod;
    F[2 * NN + k] = (Ep * (-P.sin_t[k])) * apod;
  }
  std::vector<double> xs(in_xs, in_xs + n_xs), zs(in_zs, in_zs + n_zs);
  std::vector<confocal_cplx> E;
  confocal_pupil_transform(P, wavelength, F, 3, xs, zs, +1.0, E);
  const size_t vox = size_t(n_zs) * n_xs * n_xs;
  std::vector<double> M(6 * vox);
  for (int c = 0; c < 6; ++c) {
    const confocal_cplx* A = E.data() + size_t(kConfocalSymA[c]) * vox;
    const confocal_cplx* B = E.data() + size_t(kConfocalSymB[c]) * vox;
    double* o = M.data() + size_t(c) * vox;
    for (size_t v = 0; v < vox; ++v) o[v] = std::real(A[v] * std::conj(B[v]));
  }
  confocal_hand_out(M, out_tensor, n_out_tensor);
}

void confocal_collection_tensor(int n_pupil, double na, double n_imm, double wavelength, double* in_mask,
                                int n_mask, double* in_phase, int n_phase, double* in_jones, int n_jones,
                                double pinhole_radius, double* in_xs, int n_xs, double* in_zs, int n_zs,
                                double** out_tensor, int* n_out_tensor) {
  ConfocalPupilGrid P(n_pupil, na, n_imm);
  const size_t NN = size_t(n_pupil) * n_pupil;
  if (n_mask != 0) confocal_check_len(n_mask, NN, "in_mask");
  if (n_phase != 0) confocal_check_len(n_phase, NN, "in_phase");
  confocal_check_len(n_jones, 8, "in_jones");
  if (n_xs < 2) throw std::invalid_argument("confocal_collection_tensor: need at least two lateral points");
  const double dx = in_xs[1] - in_xs[0];
  for (int i = 2; i < n_xs; ++i)
    if (std::fabs(in_xs[i] - in_xs[i - 1] - dx) > 1e-9 * std::max(1.0, std::fabs(dx)))
      throw std::invalid_argument("confocal_collection_tensor: in_xs must be uniform");
  const confocal_cplx J[2][2] = {{confocal_cplx(in_jones[0], in_jones[1]), confocal_cplx(in_jones[2], in_jones[3])},
                        {confocal_cplx(in_jones[4], in_jones[5]), confocal_cplx(in_jones[6], in_jones[7])}};
  // pupil fields of unit dipoles x, y, z after the Jones matrix: (3 dipoles x 2 components, N, N)
  std::vector<confocal_cplx> F(6 * NN, confocal_cplx(0, 0));
  for (size_t k = 0; k < NN; ++k) {
    if (!P.inside[k]) continue;
    const double m = n_mask ? in_mask[k] : 1.0;
    if (m == 0.0) continue;
    const double c = P.cphi[k], s = P.sphi[k];
    const double s_hat[3] = {-s, c, 0.0};
    const double p_foc[3] = {P.cos_t[k] * c, P.cos_t[k] * s, -P.sin_t[k]};
    confocal_cplx apod = m / std::sqrt(P.cos_t[k]) * P.du * P.du;
    if (n_phase) apod *= std::polar(1.0, -in_phase[k]);
    for (int a = 0; a < 3; ++a) {
      // mu = e_a: Es = mu.s, Ep = mu.p_focus; pupil field Es s + Ep p_pupil
      const double fx = s_hat[a] * (-s) + p_foc[a] * c;
      const double fy = s_hat[a] * c + p_foc[a] * s;
      for (int i = 0; i < 2; ++i) F[(size_t(a) * 2 + i) * NN + k] = (J[i][0] * fx + J[i][1] * fy) * apod;
    }
  }
  // image grid: the emitter grid plus the pinhole radius and a margin, same spacing
  const bool whole = !(pinhole_radius > 0);
  const int pad = whole ? 0 : int(std::ceil((pinhole_radius + 4 * dx) / dx));
  const int ni = n_xs + 2 * pad;
  std::vector<double> xi(ni);
  for (int i = 0; i < ni; ++i) xi[i] = in_xs[0] + (i - pad) * dx;
  std::vector<double> zs(in_zs, in_zs + n_zs);
  const size_t vox_out = size_t(n_zs) * n_xs * n_xs;
  std::vector<double> C(6 * vox_out, 0.0);
  if (whole) {
    // pupil-integrated (Parseval): the image intensity over the whole plane, the same at every position
    for (int c = 0; c < 6; ++c) {
      double acc = 0.0;
      for (int i = 0; i < 2; ++i)
        for (size_t k = 0; k < NN; ++k)
          acc += std::real(F[(size_t(kConfocalSymA[c]) * 2 + i) * NN + k] * std::conj(F[(size_t(kConfocalSymB[c]) * 2 + i) * NN + k]));
      // image-plane integral of |sum_k F e^{ik.r}|^2 = (2 pi / dk)^2 sum |F|^2, dk = k0 NA du
      const double dk = 2 * kConfocalPi / wavelength * na * P.du;
      acc *= (2 * kConfocalPi / dk) * (2 * kConfocalPi / dk);
      std::fill(C.begin() + size_t(c) * vox_out, C.begin() + size_t(c + 1) * vox_out, acc);
    }
    confocal_hand_out(C, out_tensor, n_out_tensor);
    return;
  }
  std::vector<confocal_cplx> G;
  confocal_pupil_transform(P, wavelength, F, 6, xi, zs, -1.0, G);
  const size_t vox_img = size_t(n_zs) * ni * ni;
  std::vector<double> H(6 * vox_img);
  for (int c = 0; c < 6; ++c) {
    double* o = H.data() + size_t(c) * vox_img;
    for (size_t v = 0; v < vox_img; ++v) {
      double acc = 0.0;
      for (int i = 0; i < 2; ++i)
        acc += std::real(G[(size_t(kConfocalSymA[c]) * 2 + i) * vox_img + v] * std::conj(G[(size_t(kConfocalSymB[c]) * 2 + i) * vox_img + v]));
      o[v] = acc;
    }
  }
  int half = 0;
  std::vector<double> kern = confocal_disk_kernel(pinhole_radius, dx, half);
  confocal_convolve_same(H, 6 * n_zs, ni, ni, kern, half);
  for (int c = 0; c < 6; ++c)
    for (int iz = 0; iz < n_zs; ++iz)
      for (int y = 0; y < n_xs; ++y)
        for (int x = 0; x < n_xs; ++x)
          C[((size_t(c) * n_zs + iz) * n_xs + y) * n_xs + x] =
              H[((size_t(c) * n_zs + iz) * ni + (y + pad)) * ni + (x + pad)];
  confocal_hand_out(C, out_tensor, n_out_tensor);
}

void orientation_average(double* in_m, int n_m, double* in_c, int n_c, double r, double** out_rate,
                         int* n_out_rate) {
  if (n_m != n_c || n_m % 6 != 0) throw std::invalid_argument("orientation_average: M and C must be 6 * n each");
  const size_t n = size_t(n_m) / 6;
  std::vector<double> out(n);
  for (size_t v = 0; v < n; ++v) {
    const double* M[6];
    const double* C[6];
    for (int k = 0; k < 6; ++k) { M[k] = in_m + k * n + v; C[k] = in_c + k * n + v; }
    const double trM = *M[0] + *M[1] + *M[2], trC = *C[0] + *C[1] + *C[2];
    const double trMC = *M[0] * *C[0] + *M[1] * *C[1] + *M[2] * *C[2] +
                        2 * (*M[3] * *C[3] + *M[4] * *C[4] + *M[5] * *C[5]);
    out[v] = (1 - r) / 9 * trM * trC + r / 3 * trMC;
  }
  confocal_hand_out(out, out_rate, n_out_rate);
}

std::vector<double> polarisation_mixing_factors(double* in_m, int n_m, double* in_c_par, int n_c_par,
                                                double* in_c_perp, int n_c_perp, double r0) {
  if (n_m != n_c_par || n_m != n_c_perp || n_m % 6 != 0)
    throw std::invalid_argument("polarisation_mixing_factors: tensors must be 6 * n each");
  const size_t n = size_t(n_m) / 6;
  double P[3] = {0, 0, 0}, S[3] = {0, 0, 0};
  double iso_p = 0, iso_s = 0, rp = 0, rs = 0;
  for (size_t v = 0; v < n; ++v) {
    const double w = in_m[v] + in_m[n + v] + in_m[2 * n + v];
    for (int a = 0; a < 3; ++a) {
      P[a] += w * in_c_par[a * n + v];
      S[a] += w * in_c_perp[a * n + v];
    }
    const double trCp = in_c_par[v] + in_c_par[n + v] + in_c_par[2 * n + v];
    const double trCs = in_c_perp[v] + in_c_perp[n + v] + in_c_perp[2 * n + v];
    double mcp = 0, mcs = 0;
    for (int k = 0; k < 6; ++k) {
      const double f = k < 3 ? 1.0 : 2.0;
      mcp += f * in_m[k * n + v] * in_c_par[k * n + v];
      mcs += f * in_m[k * n + v] * in_c_perp[k * n + v];
    }
    iso_p += w * trCp / 9;
    iso_s += w * trCs / 9;
    rp += (1 - r0) / 9 * w * trCp + r0 / 3 * mcp;
    rs += (1 - r0) / 9 * w * trCs + r0 / 3 * mcs;
  }
  const double l1 = (P[0] + S[0]) > 0 ? S[0] / (P[0] + S[0]) : NAN;
  const double l2 = (P[1] + S[1]) > 0 ? P[1] / (P[1] + S[1]) : NAN;
  const double g = iso_s > 0 ? iso_p / iso_s : NAN;
  const double r_seen = (rp + 2 * g * rs) > 0 ? (rp - g * rs) / (rp + 2 * g * rs) : NAN;
  return {l1, l2, g, r_seen};
}

IMPBFF_END_NAMESPACE
