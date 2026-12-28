/**
 *  \file FitMinimizer.cpp
 *  \brief ChiSurf's bounded least-squares optimiser, in C++.
 *
 *  The Levenberg-Marquardt core is MINPACK's `lmdif` and its helpers
 *  (More, Garbow & Hillstrom, ANL-80-74; public domain), transcribed rather
 *  than re-derived so that a fit which converged under
 *  `scipy.optimize.leastsq` converges here to the same answer from the same
 *  start. What is added is the treatment of bounds, see the header; without a
 *  bound every branch of it is skipped. The tolerances and the progress
 *  arithmetic are chisurf's `leastsqbound`.
 *
 *  Matrices follow MINPACK's column-major convention -- element (i, j) of an
 *  `m x n` matrix with leading dimension `lda` is `a[j * lda + i]` -- because
 *  the transcription is line by line and re-indexing it would be the one
 *  place a transcription can silently go wrong.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#include <IMP/bff/fit/FitMinimizer.h>

#include <IMP/bff/graph/GraphNode.h>
#include <IMP/bff/graph/GraphPort.h>
#include <IMP/bff/internal/OutputView.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>

IMPBFF_BEGIN_NAMESPACE

const int MINIMIZER_EXPECTED_ITERATIONS = 6;

namespace {

//! chisurf's `_BAR_HALF_LIFE`: how many multiples of the estimate the bar
//! takes to cover its first half.
const double BAR_HALF_LIFE = 2.0;

//! chisurf's `_MAX_RUNNING_RATIO`: a full bar is reserved for completion.
const double MAX_RUNNING_RATIO = 0.99;

const double MACHINE_EPS = std::numeric_limits<double>::epsilon();

//! MINPACK's `dpmpar(2)`, the smallest positive magnitude.
const double DWARF = std::numeric_limits<double>::min();

//! chisurf's `_is_unbounded`: `None`, infinite and NaN all mean "no bound".
bool is_unbounded(double v) { return !std::isfinite(v); }

//! Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations.
/*!
    `a` is `n x n` row-major and is consumed; the eigenvalues come back in
    `values` and the eigenvectors as the *columns* of `vectors`, which is
    LAPACK's convention and therefore `scipy.linalg.eigh`'s.

    Jacobi rather than a tridiagonal reduction because the matrices here are
    the size of a fit's free vector -- three to a dozen -- and Jacobi is
    thirty lines with no workspace, no pivoting and no LAPACK dependency. It
    is also the more accurate of the two for small matrices: the rotations
    are orthogonal to working precision, so a nearly singular `J'J` keeps the
    relative accuracy of its small eigenvalues, which is exactly the corner
    this is used in. `MCMCSampler.cpp` carries the eigenvalue-only sibling of
    this routine; the covariance needs the vectors too, so it cannot share.
*/
void symmetric_eigen(std::vector<double>& a, int n,
                     std::vector<double>* values,
                     std::vector<double>* vectors) {
  values->assign(n, 0.0);
  vectors->assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) (*vectors)[i * n + i] = 1.0;
  if (n <= 0) return;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) off += a[p * n + q] * a[p * n + q];
    if (!(off > 0.0)) break;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[p * n + q];
        if (apq == 0.0) continue;
        const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
        const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                         (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0);
        const double s = t * c;
        // A' = G' A G, applied as the two one-sided sweeps rather than a
        // matrix product: only rows p, q and columns p, q change.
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
          const double vkp = (*vectors)[k * n + p];
          const double vkq = (*vectors)[k * n + q];
          (*vectors)[k * n + p] = c * vkp - s * vkq;
          (*vectors)[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  for (int i = 0; i < n; ++i) (*values)[i] = a[i * n + i];
}

//! `scipy.linalg.pinvh` for a symmetric matrix, `n x n` row-major.
/*!
    The Moore-Penrose pseudo-inverse through the eigen-decomposition, with
    scipy's own default cutoff: an eigenvalue is inverted when its magnitude
    exceeds `max|w| * n * machine eps`, and dropped otherwise. Written to
    match rather than to improve on it, because chisurf's error bars are
    pinned to `pinvh`'s answer and the two must not disagree on a
    rank-deficient fit -- which is the case the cutoff exists for.

    A true inverse would do for a full-rank `J'J`, and this reduces to one
    there. It is the degenerate fit -- two parameters the data cannot tell
    apart -- where the two differ, and that fit is common enough that
    chisurf's numpy path has always used `pinvh`.
*/
std::vector<double> pseudo_inverse_symmetric(std::vector<double> a, int n) {
  std::vector<double> w, v;
  symmetric_eigen(a, n, &w, &v);
  double wmax = 0.0;
  for (int i = 0; i < n; ++i) wmax = std::max(wmax, std::fabs(w[i]));
  const double cutoff = wmax * static_cast<double>(n) * MACHINE_EPS;
  std::vector<double> out(static_cast<std::size_t>(n) * n, 0.0);
  for (int k = 0; k < n; ++k) {
    if (!(std::fabs(w[k]) > cutoff)) continue;
    const double inv = 1.0 / w[k];
    for (int i = 0; i < n; ++i) {
      const double vik = v[i * n + k];
      if (vik == 0.0) continue;
      for (int j = 0; j < n; ++j) out[i * n + j] += vik * inv * v[j * n + k];
    }
  }
  return out;
}

//! MINPACK's `enorm`: the Euclidean norm, scaled to avoid over/underflow.
double enorm(int n, const double* x) {
  const double rdwarf = 3.834e-20, rgiant = 1.304e19;
  double s1 = 0.0, s2 = 0.0, s3 = 0.0;
  double x1max = 0.0, x3max = 0.0;
  const double agiant = rgiant / static_cast<double>(n > 0 ? n : 1);
  for (int i = 0; i < n; ++i) {
    const double xabs = std::fabs(x[i]);
    if (xabs > rdwarf && xabs < agiant) {
      s2 += xabs * xabs;  // intermediate components
    } else if (xabs > rdwarf) {
      if (xabs > x1max) {  // large components
        const double ratio = x1max / xabs;
        s1 = 1.0 + s1 * ratio * ratio;
        x1max = xabs;
      } else {
        const double ratio = xabs / x1max;
        s1 += ratio * ratio;
      }
    } else {
      if (xabs > x3max) {  // small components
        const double ratio = x3max / xabs;
        s3 = 1.0 + s3 * ratio * ratio;
        x3max = xabs;
      } else if (xabs != 0.0) {
        const double ratio = xabs / x3max;
        s3 += ratio * ratio;
      }
    }
  }
  if (s1 != 0.0) return x1max * std::sqrt(s1 + (s2 / x1max) / x1max);
  if (s2 != 0.0) {
    if (s2 >= x3max)
      return std::sqrt(s2 * (1.0 + (x3max / s2) * (x3max * s3)));
    return std::sqrt(x3max * ((s2 / x3max) + (x3max * s3)));
  }
  return x3max * std::sqrt(s3);
}

//! MINPACK's `qrfac`: Householder QR with column pivoting.
/*! \param[in,out] a `m x n`, overwritten with the factorisation
    \param[out] ipvt the column permutation, 0-based here (MINPACK's is 1-based)
    \param[out] rdiag the diagonal of R
    \param[out] acnorm the original column norms
    \param[in] wa scratch, length n */
void qrfac(int m, int n, double* a, int lda, int* ipvt, double* rdiag,
           double* acnorm, double* wa) {
  const double p05 = 0.05;
  for (int j = 0; j < n; ++j) {
    acnorm[j] = enorm(m, &a[j * lda]);
    rdiag[j] = acnorm[j];
    wa[j] = rdiag[j];
    ipvt[j] = j;
  }
  const int minmn = std::min(m, n);
  for (int j = 0; j < minmn; ++j) {
    // Bring the column of largest norm into the pivot position.
    int kmax = j;
    for (int k = j; k < n; ++k)
      if (rdiag[k] > rdiag[kmax]) kmax = k;
    if (kmax != j) {
      for (int i = 0; i < m; ++i)
        std::swap(a[j * lda + i], a[kmax * lda + i]);
      rdiag[kmax] = rdiag[j];
      wa[kmax] = wa[j];
      std::swap(ipvt[j], ipvt[kmax]);
    }
    // The Householder transformation reducing column j to a multiple of
    // the j-th unit vector.
    double ajnorm = enorm(m - j, &a[j * lda + j]);
    if (ajnorm != 0.0) {
      if (a[j * lda + j] < 0.0) ajnorm = -ajnorm;
      for (int i = j; i < m; ++i) a[j * lda + i] /= ajnorm;
      a[j * lda + j] += 1.0;
      // Apply it to the remaining columns and update the norms.
      for (int k = j + 1; k < n; ++k) {
        double sum = 0.0;
        for (int i = j; i < m; ++i) sum += a[j * lda + i] * a[k * lda + i];
        const double temp = sum / a[j * lda + j];
        for (int i = j; i < m; ++i) a[k * lda + i] -= temp * a[j * lda + i];
        if (rdiag[k] != 0.0) {
          double t = a[k * lda + j] / rdiag[k];
          rdiag[k] *= std::sqrt(std::max(0.0, 1.0 - t * t));
          t = rdiag[k] / wa[k];
          if (p05 * t * t <= MACHINE_EPS) {
            rdiag[k] = enorm(m - j - 1, &a[k * lda + j + 1]);
            wa[k] = rdiag[k];
          }
        }
      }
    }
    rdiag[j] = -ajnorm;
  }
}

//! MINPACK's `qrsolv`: solve `(R^T R + D^T D) x = R^T Q^T b` by Givens.
void qrsolv(int n, double* r, int ldr, const int* ipvt, const double* diag,
            const double* qtb, double* x, double* sdiag, double* wa) {
  const double p5 = 0.5, p25 = 0.25;
  // Copy R and Q^T b, saving R's diagonal in x.
  for (int j = 0; j < n; ++j) {
    for (int i = j; i < n; ++i) r[j * ldr + i] = r[i * ldr + j];
    x[j] = r[j * ldr + j];
    wa[j] = qtb[j];
  }
  for (int j = 0; j < n; ++j) {
    // Prepare the row of D to be eliminated, locating the diagonal element
    // using the permutation from the QR factorisation.
    const int l = ipvt[j];
    if (diag[l] != 0.0) {
      for (int k = j; k < n; ++k) sdiag[k] = 0.0;
      sdiag[j] = diag[l];
      // The transformations modify only a single element of (Q^T b, 0)
      // beyond the first n, which is initially zero.
      double qtbpj = 0.0;
      for (int k = j; k < n; ++k) {
        if (sdiag[k] == 0.0) continue;
        double sn, cs;
        if (std::fabs(r[k * ldr + k]) < std::fabs(sdiag[k])) {
          const double cotan = r[k * ldr + k] / sdiag[k];
          sn = p5 / std::sqrt(p25 + p25 * cotan * cotan);
          cs = sn * cotan;
        } else {
          const double tn = sdiag[k] / r[k * ldr + k];
          cs = p5 / std::sqrt(p25 + p25 * tn * tn);
          sn = cs * tn;
        }
        r[k * ldr + k] = cs * r[k * ldr + k] + sn * sdiag[k];
        const double temp = cs * wa[k] + sn * qtbpj;
        qtbpj = -sn * wa[k] + cs * qtbpj;
        wa[k] = temp;
        for (int i = k + 1; i < n; ++i) {
          const double t = cs * r[k * ldr + i] + sn * sdiag[i];
          sdiag[i] = -sn * r[k * ldr + i] + cs * sdiag[i];
          r[k * ldr + i] = t;
        }
      }
    }
    // Store S's diagonal element and restore R's.
    sdiag[j] = r[j * ldr + j];
    r[j * ldr + j] = x[j];
  }
  // Solve the triangular system; a singular one gets a least-squares answer.
  int nsing = n;
  for (int j = 0; j < n; ++j) {
    if (sdiag[j] == 0.0 && nsing == n) nsing = j;
    if (nsing < n) wa[j] = 0.0;
  }
  for (int k = nsing - 1; k >= 0; --k) {
    double sum = 0.0;
    for (int i = k + 1; i < nsing; ++i) sum += r[k * ldr + i] * wa[i];
    wa[k] = (wa[k] - sum) / sdiag[k];
  }
  for (int j = 0; j < n; ++j) x[ipvt[j]] = wa[j];
}

//! MINPACK's `lmpar`: the Levenberg-Marquardt parameter and its step.
void lmpar(int n, double* r, int ldr, const int* ipvt, const double* diag,
           const double* qtb, double delta, double* par, double* x,
           double* sdiag, double* wa1, double* wa2) {
  const double p1 = 0.1, p001 = 0.001;
  // The Gauss-Newton direction; a rank-deficient Jacobian gets a
  // least-squares solution.
  int nsing = n;
  for (int j = 0; j < n; ++j) {
    wa1[j] = qtb[j];
    if (r[j * ldr + j] == 0.0 && nsing == n) nsing = j;
    if (nsing < n) wa1[j] = 0.0;
  }
  for (int k = nsing - 1; k >= 0; --k) {
    wa1[k] /= r[k * ldr + k];
    const double temp = wa1[k];
    for (int i = 0; i < k; ++i) wa1[i] -= r[k * ldr + i] * temp;
  }
  for (int j = 0; j < n; ++j) x[ipvt[j]] = wa1[j];
  // Evaluate the function at the origin and test the Gauss-Newton direction.
  int iter = 0;
  for (int j = 0; j < n; ++j) wa2[j] = diag[j] * x[j];
  double dxnorm = enorm(n, wa2);
  double fp = dxnorm - delta;
  if (fp <= p1 * delta) {
    *par = 0.0;
    return;
  }
  // A full-rank Jacobian gives a lower bound for the zero of the function.
  double parl = 0.0;
  if (nsing >= n) {
    for (int j = 0; j < n; ++j) {
      const int l = ipvt[j];
      wa1[j] = diag[l] * (wa2[l] / dxnorm);
    }
    for (int j = 0; j < n; ++j) {
      double sum = 0.0;
      for (int i = 0; i < j; ++i) sum += r[j * ldr + i] * wa1[i];
      wa1[j] = (wa1[j] - sum) / r[j * ldr + j];
    }
    const double temp = enorm(n, wa1);
    parl = ((fp / delta) / temp) / temp;
  }
  // An upper bound for the zero of the function.
  for (int j = 0; j < n; ++j) {
    double sum = 0.0;
    for (int i = 0; i <= j; ++i) sum += r[j * ldr + i] * qtb[i];
    wa1[j] = sum / diag[ipvt[j]];
  }
  const double gnorm = enorm(n, wa1);
  double paru = gnorm / delta;
  if (paru == 0.0) paru = DWARF / std::min(delta, p1);
  // Move an input `par` outside (parl, paru) to the nearer endpoint.
  *par = std::max(*par, parl);
  *par = std::min(*par, paru);
  if (*par == 0.0) *par = gnorm / dxnorm;

  for (;;) {
    ++iter;
    if (*par == 0.0) *par = std::max(DWARF, p001 * paru);
    double temp = std::sqrt(*par);
    for (int j = 0; j < n; ++j) wa1[j] = temp * diag[j];
    qrsolv(n, r, ldr, ipvt, wa1, qtb, x, sdiag, wa2);
    for (int j = 0; j < n; ++j) wa2[j] = diag[j] * x[j];
    dxnorm = enorm(n, wa2);
    temp = fp;
    fp = dxnorm - delta;
    if (std::fabs(fp) <= p1 * delta ||
        (parl == 0.0 && fp <= temp && temp < 0.0) || iter == 10) {
      break;
    }
    // The Newton correction.
    for (int j = 0; j < n; ++j) {
      const int l = ipvt[j];
      wa1[j] = diag[l] * (wa2[l] / dxnorm);
    }
    for (int j = 0; j < n; ++j) {
      wa1[j] /= sdiag[j];
      const double t = wa1[j];
      for (int i = j + 1; i < n; ++i) wa1[i] -= r[j * ldr + i] * t;
    }
    temp = enorm(n, wa1);
    const double parc = ((fp / delta) / temp) / temp;
    if (fp > 0.0) parl = std::max(parl, *par);
    if (fp < 0.0) paru = std::min(paru, *par);
    *par = std::max(parl, *par + parc);
  }
  if (iter == 0) *par = 0.0;
}

//! MINPACK's `covar`: `(J^T J)^-1` from the R of the final QR.
/*! \param[in,out] r on entry the `n x n` upper triangle of the factorisation,
                     on exit the symmetric covariance, permuted back
    \param[in] ipvt the 0-based column permutation
    \param[in] tol the rank tolerance
    \param[in] wa scratch, length n
    \return the rank found; 0 means the whole matrix is singular */
int covar(int n, double* r, int ldr, const int* ipvt, double tol, double* wa) {
  // Invert R in place, in its own upper triangle.
  const double tolr = tol * std::fabs(r[0]);
  int l = 0;
  bool full = true;
  for (int k = 0; k < n && full; ++k) {
    if (std::fabs(r[k * ldr + k]) <= tolr) {
      full = false;
      break;
    }
    r[k * ldr + k] = 1.0 / r[k * ldr + k];
    for (int j = 0; j < k; ++j) {
      const double temp = r[k * ldr + k] * r[k * ldr + j];
      r[k * ldr + j] = 0.0;
      for (int i = 0; i <= j; ++i) r[k * ldr + i] -= temp * r[j * ldr + i];
    }
    l = k + 1;
  }
  // Form the upper triangle of the inverse of R^T R.
  for (int k = 0; k < l; ++k) {
    for (int j = 0; j < k; ++j) {
      const double temp = r[k * ldr + j];
      for (int i = 0; i <= j; ++i) r[j * ldr + i] += temp * r[k * ldr + i];
    }
    const double temp = r[k * ldr + k];
    for (int i = 0; i <= k; ++i) r[k * ldr + i] *= temp;
  }
  // Permute back: the lower triangle of the covariance, plus its diagonal
  // in `wa`.
  for (int j = 0; j < n; ++j) {
    const int jj = ipvt[j];
    const bool sing = j >= l;
    for (int i = 0; i <= j; ++i) {
      if (sing) r[j * ldr + i] = 0.0;
      const int ii = ipvt[i];
      if (ii > jj) r[jj * ldr + ii] = r[j * ldr + i];
      if (ii < jj) r[ii * ldr + jj] = r[j * ldr + i];
    }
    wa[jj] = r[j * ldr + j];
  }
  // Symmetrise.
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i <= j; ++i) r[j * ldr + i] = r[i * ldr + j];
    r[j * ldr + j] = wa[j];
  }
  return l;
}

//! `run()`'s status for a stop that is not at an optimum.
const int STOPPED_SHORT = 9;

//! The relative offset above which a stop is not called converged.
/*! Below it the answer is within a tenth of a joint standard deviation of the
    optimum of the linear model. Of 4995 stops of bounded fits (exponentials,
    anisotropy, exact and Poisson data, poor starts) none was above 0.004. */
const double MAX_RELATIVE_OFFSET = 0.1;

//! `Q^T b` in place, with the reflections `qrfac` left below the diagonal.
void apply_qt(int m, int n, const double* a, int lda, double* b) {
  for (int j = 0; j < n; ++j) {
    const double* col = &a[static_cast<std::size_t>(j) * lda];
    if (col[j] == 0.0) continue;
    double sum = 0.0;
    for (int i = j; i < m; ++i) sum += col[i] * b[i];
    const double temp = -sum / col[j];
    for (int i = j; i < m; ++i) b[i] += col[i] * temp;
  }
}

//! How far a parameter may be expected to go: its value, but at least 1 when it
//! has a bound, and at most the width of its box.
double parameter_size(double x, double lower, double upper) {
  if (std::isinf(lower) && std::isinf(upper)) return std::fabs(x);
  return std::min(upper - lower, std::max(1.0, std::fabs(x)));
}

//! The linear model of the residuals in the parameters that may move.
/*! `r`, `ipvt` and `qtf` are MINPACK's factorisation of the Jacobian's columns
    `free`; `x`, `lower` and `upper` have one entry per parameter. */
struct FreeModel {
  std::vector<int> free;       //!< the parameters that may move
  const double* r;             //!< upper triangle, column-major
  int ldr;
  const int* ipvt;
  const double* qtf;
  const double* diag;          //!< step scale, one per entry of `free`
  const double* x;
  const double* lower;
  const double* upper;
};

//! Put a step that leaves the box onto the bounds, and solve the rest again.
/*!
    The components that would cross a bound end on it, and the others are
    solved again for that, within what is left of the trust region. Shortening
    the whole step to the first bound instead (MPFIT) stops every parameter
    because of one, and was seen to end fits on `ftol` far from the optimum.

    A parameter that is more than a hundredth of its size away from the bound
    goes nine tenths of the way: a poor linear model sends parameters to bounds
    they do not belong on, and from there they come back slowly.

    \param[in,out] p the step, one entry per entry of `model.free`
    \param[out] target the bound a component ends on exactly, NaN elsewhere
    \return whether anything was changed */
bool stop_at_bounds(const FreeModel& model, double delta, double par,
                    bool cautious, double* p, double* target) {
  const int n = static_cast<int>(model.free.size());
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<char> stopped(n, 0);
  for (int k = 0; k < n; ++k) target[k] = nan;
  bool changed = false;
  for (;;) {
    bool crossed = false;
    for (int k = 0; k < n; ++k) {
      if (stopped[k]) continue;
      const int j = model.free[k];
      const double to = model.x[j] + p[k];
      const double bound = to > model.upper[j]   ? model.upper[j]
                           : to < model.lower[j] ? model.lower[j]
                                                 : nan;
      if (std::isnan(bound)) continue;
      p[k] = bound - model.x[j];
      target[k] = bound;
      stopped[k] = 1;
      crossed = true;
    }
    if (!crossed) break;
    changed = true;

    std::vector<int> rest;
    double left = delta * delta;
    for (int k = 0; k < n; ++k) {
      if (stopped[k]) {
        left -= model.diag[k] * p[k] * (model.diag[k] * p[k]);
      } else {
        rest.push_back(k);
        p[k] = 0.0;
      }
    }
    if (rest.empty() || !(left > 0.0)) break;

    // min || R_rest p_rest + Q^T f + R_stopped p_stopped ||
    const int nr = static_cast<int>(rest.size());
    std::vector<double> a(static_cast<std::size_t>(n) * nr, 0.0);
    std::vector<double> b(model.qtf, model.qtf + n);
    std::vector<int> column(n);
    for (int c = 0; c < n; ++c) column[model.ipvt[c]] = c;
    for (int k = 0; k < n; ++k) {
      if (!stopped[k] || p[k] == 0.0) continue;
      const int c = column[k];
      for (int i = 0; i <= c; ++i) b[i] += model.r[c * model.ldr + i] * p[k];
    }
    std::vector<double> scale(nr);
    for (int q = 0; q < nr; ++q) {
      const int c = column[rest[q]];
      for (int i = 0; i <= c; ++i) a[q * n + i] = model.r[c * model.ldr + i];
      scale[q] = model.diag[rest[q]];
    }
    std::vector<int> pivot(nr);
    std::vector<double> rdiag(nr), norms(nr), w1(nr), w2(nr), step(nr);
    qrfac(n, nr, &a[0], n, &pivot[0], &rdiag[0], &norms[0], &w1[0]);
    apply_qt(n, nr, &a[0], n, &b[0]);
    for (int q = 0; q < nr; ++q) a[q * n + q] = rdiag[q];
    double par_rest = par;
    lmpar(nr, &a[0], n, &pivot[0], &scale[0], &b[0], std::sqrt(left),
          &par_rest, &step[0], &norms[0], &w1[0], &w2[0]);
    for (int q = 0; q < nr; ++q) p[rest[q]] = -step[q];
  }
  if (changed && cautious) {
    for (int k = 0; k < n; ++k) {
      if (!stopped[k]) continue;
      const int j = model.free[k];
      const double size =
          parameter_size(model.x[j], model.lower[j], model.upper[j]);
      if (std::fabs(p[k]) > 1.0e-2 * size) {
        p[k] *= 0.9;
        target[k] = nan;
      }
    }
  }
  return changed;
}

//! `|| J p ||` for a step in the free parameters, from the factorisation.
double linear_change(const FreeModel& model, const double* p) {
  const int n = static_cast<int>(model.free.size());
  std::vector<double> w(n, 0.0);
  for (int c = 0; c < n; ++c)
    for (int i = 0; i <= c; ++i)
      w[i] += model.r[c * model.ldr + i] * p[model.ipvt[c]];
  return n ? enorm(n, &w[0]) : 0.0;
}

//! The scaled length of the parameter vector, \p xnorm in a fit without bounds.
/*! In a box a start near zero in every parameter is not a short way from the
    optimum; the length is then a tenth of that of the parameters' sizes. */
double parameter_length(const double* x, const std::vector<double>& diag,
                        const std::vector<double>& lower,
                        const std::vector<double>& upper, bool bounded,
                        double xnorm) {
  if (!bounded) return xnorm;
  std::vector<double> scaled(diag.size());
  for (std::size_t j = 0; j < diag.size(); ++j)
    scaled[j] = diag[j] * parameter_size(x[j], lower[j], upper[j]);
  return std::max(xnorm,
                  0.1 * enorm(static_cast<int>(diag.size()), &scaled[0]));
}

//! How far the linear model puts the optimum, in units of the uncertainty.
/*!
    Bates and Watts (1981), Technometrics 23, 179-183: the part of the residual
    vector the parameters can still remove against the part they cannot, each
    per degree of freedom. 1 means that the parameters are about one joint
    standard deviation from where the linear model puts the optimum.

    Only steps inside the bounds count, and only up to a tenth of \p length, that
    of the parameter vector: along a direction the data do not determine, the
    linear model promises gains no step can fetch.

    Data without noise are fitted down to the rounding of the model, and any
    share of that rounding may look removable. A gain that changes the residuals
    by less than a millionth of the model itself is therefore none. */
double relative_offset(const FreeModel& model,
                       const std::vector<double>& gradient, double fnorm,
                       int m, double length) {
  const int n = static_cast<int>(model.free.size());
  if (n == 0 || m <= n || !(fnorm > 0.0) || !(length > 0.0)) return 0.0;
  const double region = 0.1 * length;
  std::vector<double> r(static_cast<std::size_t>(n) * n, 0.0);
  for (int c = 0; c < n; ++c)
    for (int i = 0; i <= c; ++i) r[c * n + i] = model.r[c * model.ldr + i];
  std::vector<double> p(n), sdiag(n), wa1(n), wa2(n), target(n);
  double par = 0.0;
  lmpar(n, &r[0], n, model.ipvt, model.diag, model.qtf, region, &par, &p[0],
        &sdiag[0], &wa1[0], &wa2[0]);
  for (int k = 0; k < n; ++k) p[k] = -p[k];
  stop_at_bounds(model, region, par, false, &p[0], &target[0]);

  double slope = 0.0;
  for (int k = 0; k < n; ++k)
    slope += gradient[model.free[k]] / fnorm * (p[k] / fnorm);
  const double change = linear_change(model, &p[0]) / fnorm;
  const double gain = -(2.0 * slope + change * change);
  // The size of the model: what every parameter contributes at its value.
  for (int c = 0; c < n; ++c)
    wa1[c] = enorm(c + 1, &model.r[static_cast<std::size_t>(c) * model.ldr]) *
             model.x[model.free[model.ipvt[c]]];
  if (!(gain > 0.0) || std::sqrt(gain) * fnorm <= 1.0e-6 * enorm(n, &wa1[0]))
    return 0.0;
  if (gain >= 1.0) return std::numeric_limits<double>::infinity();
  return std::sqrt(gain / (1.0 - gain) * (m - n) / n);
}

}  // namespace

// ------------------------------------------------------------ progress bar

int minimizer_expected_evaluations(int n, int maxfev) {
  const int limit = (maxfev > 0) ? maxfev : 200 * (n + 1);
  const int estimate = MINIMIZER_EXPECTED_ITERATIONS * (n + 1);
  return std::max(1, std::min(limit, estimate));
}

int minimizer_reported_total(int nfev, int expected) {
  const double scale =
      std::max(1.0, BAR_HALF_LIFE * static_cast<double>(std::max(1, expected)));
  // The ceiling is folded into the curve rather than clamped on afterwards:
  // a constant fraction over integer totals oscillates, and the reported
  // fraction stepped backwards once every hundred evaluations.
  double fraction =
      MAX_RUNNING_RATIO * (1.0 - std::pow(2.0, -static_cast<double>(nfev) / scale));
  fraction = std::max(fraction, 1e-6);
  const double total = std::ceil(static_cast<double>(nfev) / fraction);
  return std::max(nfev + 1, static_cast<int>(total));
}

// -------------------------------------------------------------- the class

FitMinimizer::FitMinimizer(const std::string& algorithm) { set_algorithm(algorithm); }

FitMinimizer::~FitMinimizer() {}

void FitMinimizer::set_algorithm(const std::string& algorithm) {
  if (algorithm != "leastsq") {
    throw FitMinimizerConfigurationError(
        "FitMinimizer: unknown algorithm '" + algorithm + "'; the only one is "
        "'leastsq' (MINPACK's lmdif, with bounds)");
  }
  algorithm_ = algorithm;
}

const std::string& FitMinimizer::get_algorithm() const { return algorithm_; }

void FitMinimizer::set_parameter_ports(
    const std::vector<std::shared_ptr<GraphPort> >& parameters) {
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    if (!parameters[i])
      throw FitMinimizerConfigurationError(
          "set_parameter_ports: a null port in the list");
    if (parameters[i]->get_fixed())
      throw FitMinimizerConfigurationError(
          "set_parameter_ports: port '" + parameters[i]->get_name() +
          "' is fixed and cannot be optimised");
  }
  parameters_ = parameters;
  configure_from_ports();
}

std::vector<std::shared_ptr<GraphPort> > FitMinimizer::get_parameter_ports() const {
  return parameters_;
}

std::vector<std::string> FitMinimizer::get_parameter_names() const {
  std::vector<std::string> names;
  names.reserve(parameters_.size());
  for (std::size_t i = 0; i < parameters_.size(); ++i)
    names.push_back(parameters_[i]->get_name());
  return names;
}

void FitMinimizer::configure_from_ports() {
  const double inf = std::numeric_limits<double>::infinity();
  ndim_ = static_cast<unsigned int>(parameters_.size());
  initial_values_.assign(ndim_, 0.0);
  lower_.assign(ndim_, -inf);
  upper_.assign(ndim_, inf);
  for (unsigned int i = 0; i < ndim_; ++i) {
    initial_values_[i] = parameters_[i]->get_value();
    if (parameters_[i]->get_is_bounded()) {
      lower_[i] = parameters_[i]->get_lower_bound();
      upper_[i] = parameters_[i]->get_upper_bound();
    }
  }
}

void FitMinimizer::set_initial_values(const std::vector<double>& values) {
  if (ndim_ != 0 && values.size() != ndim_)
    throw FitMinimizerConfigurationError(
        "set_initial_values: as many values as parameters are needed");
  initial_values_ = values;
  if (ndim_ == 0) {
    const double inf = std::numeric_limits<double>::infinity();
    ndim_ = static_cast<unsigned int>(values.size());
    lower_.assign(ndim_, -inf);
    upper_.assign(ndim_, inf);
  }
}

std::vector<double> FitMinimizer::get_initial_values() const {
  return initial_values_;
}

void FitMinimizer::set_bounds(const std::vector<double>& lower,
                           const std::vector<double>& upper) {
  if (lower.size() != upper.size())
    throw FitMinimizerConfigurationError(
        "set_bounds: the lower and upper lists differ in length");
  if (ndim_ != 0 && lower.size() != ndim_)
    throw FitMinimizerConfigurationError(
        "set_bounds: as many bounds as parameters are needed");
  for (std::size_t i = 0; i < lower.size(); ++i) {
    if (!is_unbounded(lower[i]) && !is_unbounded(upper[i]) &&
        !(upper[i] > lower[i])) {
      std::ostringstream m;
      m << "set_bounds: parameter " << i << " has an upper bound (" << upper[i]
        << ") that does not exceed its lower bound (" << lower[i] << ")";
      throw FitMinimizerConfigurationError(m.str());
    }
  }
  lower_ = lower;
  upper_ = upper;
  ndim_ = static_cast<unsigned int>(lower.size());
  if (initial_values_.size() != ndim_) initial_values_.assign(ndim_, 0.0);
}

std::vector<double> FitMinimizer::get_lower_bounds() const { return lower_; }
std::vector<double> FitMinimizer::get_upper_bounds() const { return upper_; }

void FitMinimizer::set_objective(std::shared_ptr<FitObjective> objective) {
  if (!objective)
    throw FitMinimizerConfigurationError("set_objective: the objective is a null pointer");
  objective->get_residuals_port();
  objective_ = objective;
  if (objective) residual_function_ = nullptr;
}

std::shared_ptr<FitObjective> FitMinimizer::get_objective() const {
  return objective_;
}

bool FitMinimizer::has_objective() const {
  return objective_ != nullptr || residual_function_;
}

void FitMinimizer::set_observer(FitMinimizerObserver* observer) {
  observer_ = observer;
}

FitMinimizerObserver* FitMinimizer::get_observer() const { return observer_.get(); }

void FitMinimizer::clear_observer() { observer_ = nullptr; }

void FitMinimizer::set_ftol(double v) { ftol_ = v; }
double FitMinimizer::get_ftol() const { return ftol_; }
void FitMinimizer::set_xtol(double v) { xtol_ = v; }
double FitMinimizer::get_xtol() const { return xtol_; }
void FitMinimizer::set_gtol(double v) { gtol_ = v; }
double FitMinimizer::get_gtol() const { return gtol_; }
void FitMinimizer::set_maxfev(int v) { maxfev_ = v; }
int FitMinimizer::get_maxfev() const { return maxfev_; }
void FitMinimizer::set_epsfcn(double v) { epsfcn_ = v; }
double FitMinimizer::get_epsfcn() const { return epsfcn_; }

void FitMinimizer::set_factor(double v) {
  if (!(v > 0.0))
    throw FitMinimizerConfigurationError("set_factor: the factor must be positive");
  factor_ = v;
}
double FitMinimizer::get_factor() const { return factor_; }

void FitMinimizer::set_diag(const std::vector<double>& diag) {
  for (std::size_t i = 0; i < diag.size(); ++i)
    if (!(diag[i] > 0.0))
      throw FitMinimizerConfigurationError(
          "set_diag: every scale factor must be positive");
  diag_ = diag;
}
std::vector<double> FitMinimizer::get_diag() const { return diag_; }

// ------------------------------------------------------------- evaluation

void FitMinimizer::set_residual_function(FitResidualFunction* function) {
  residual_function_ = function;
  if (function) {
    objective_ = nullptr;
    parameters_.clear();
  }
}

FitResidualFunction* FitMinimizer::get_residual_function() const {
  return residual_function_.get();
}

std::vector<double> FitMinimizer::evaluate_external(
    const std::vector<double>& xe) {
  if (residual_function_) return residual_function_->evaluate(xe);
  for (unsigned int i = 0; i < ndim_; ++i) parameters_[i]->set_value(xe[i]);
  objective_->update();
  return objective_->get_residuals();
}

bool FitMinimizer::evaluate_counted(const std::vector<double>& x,
                                    std::vector<double>* fvec) {
  std::vector<double> res = evaluate_external(x);
  if (!fvec->empty() && res.size() != fvec->size()) {
    std::ostringstream m;
    m << "FitMinimizer: the objective returned " << res.size()
      << " residuals after returning " << fvec->size()
      << "; the residual length must not depend on the parameters";
    throw FitMinimizerConfigurationError(m.str());
  }
  *fvec = res;
  ++n_evaluations_;
  if (observer_) {
    double chi2 = 0.0;
    for (std::size_t i = 0; i < fvec->size(); ++i)
      chi2 += (*fvec)[i] * (*fvec)[i];
    const int total = minimizer_reported_total(n_evaluations_,
                                               expected_evaluations_);
    if (!observer_->report(n_evaluations_, total, chi2)) {
      cancelled_ = true;
      return false;
    }
  }
  return true;
}

// -------------------------------------------------------------------- run

void FitMinimizer::validate() const {
  if (ndim_ == 0)
    throw FitMinimizerConfigurationError(
        "no parameters: call set_parameter_ports() or set_initial_values()");
  if (!has_objective())
    throw FitMinimizerConfigurationError(
        "no objective: call set_objective()");
  if (initial_values_.size() != ndim_)
    throw FitMinimizerConfigurationError(
        "the starting values and the parameters differ in number");
  if (lower_.size() != ndim_ || upper_.size() != ndim_)
    throw FitMinimizerConfigurationError(
        "the bounds and the parameters differ in number");
  if (!diag_.empty() && diag_.size() != ndim_)
    throw FitMinimizerConfigurationError(
        "the scale factors and the parameters differ in number");
}

void FitMinimizer::compute_objective_batch(double* in_candidates, int n_rows,
                                       int n_cols, double** out_view,
                                       int* n_out_view) {
  if (!has_objective()) {
    throw FitMinimizerConfigurationError(
        "no objective: call set_objective()");
  }
  if (ndim_ == 0) {
    throw FitMinimizerConfigurationError(
        "no parameters: call set_parameter_ports() or set_initial_values()");
  }
  if (n_cols != static_cast<int>(ndim_)) {
    std::ostringstream m;
    m << "compute_objective_batch: the candidates have " << n_cols
      << " columns and there are " << ndim_
      << " free parameters; one column per parameter, one row per candidate";
    throw FitMinimizerConfigurationError(m.str());
  }
  const int rows = std::max(0, n_rows);
  if (rows == 0 || in_candidates == nullptr) {
    internal::new_double_view(0, out_view, n_out_view);
    return;
  }

  // What the ports hold now, so a surface scan does not move somebody's fit.
  // A residual function has no ports and nothing to restore.
  const bool graph = !residual_function_;
  std::vector<double> saved(ndim_);
  if (graph)
    for (unsigned int i = 0; i < ndim_; ++i) saved[i] = parameters_[i]->get_value();

  double* out = internal::new_double_view(static_cast<std::size_t>(rows),
                                          out_view, n_out_view);
  if (out == nullptr) return;

  std::vector<double> xe(ndim_);
  for (int r = 0; r < rows; ++r) {
    const double* row = in_candidates + static_cast<std::size_t>(r) * ndim_;
    for (unsigned int i = 0; i < ndim_; ++i) xe[i] = row[i];
    // evaluate_external, not evaluate_counted: a surface scan is not part of
    // the minimisation the observer watches.
    const std::vector<double>& res = evaluate_external(xe);
    double chi2 = 0.0;
    for (double v : res) chi2 += v * v;
    out[r] = std::isnan(chi2) ? std::numeric_limits<double>::infinity() : chi2;
  }

  // Put the ports back and leave the graph consistent with them, so the model
  // curve a caller reads off the graph is the one the ports say it is.
  if (graph) {
    for (unsigned int i = 0; i < ndim_; ++i) parameters_[i]->set_value(saved[i]);
    objective_->update();
  }
}

void FitMinimizer::reset() {
  x_.clear();
  fvec_.clear();
  r_.clear();
  ipvt_.clear();
  free_.clear();
  covariance_.clear();
  covariance_parameters_.clear();
  chi2_ = 0.0;
  relative_offset_ = 0.0;
  n_evaluations_ = 0;
  status_ = 0;
  cancelled_ = false;
}

int FitMinimizer::run() {
  validate();
  reset();
  const int n = static_cast<int>(ndim_);
  expected_evaluations_ = minimizer_expected_evaluations(n, maxfev_);

  // No bound, or a start outside its own box: the port would clip the latter.
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> lower(ndim_), upper(ndim_), x(initial_values_);
  for (int j = 0; j < n; ++j) {
    lower[j] = is_unbounded(lower_[j]) ? -inf : lower_[j];
    upper[j] = is_unbounded(upper_[j]) ? inf : upper_[j];
    if (x[j] < lower[j]) x[j] = lower[j];
    if (x[j] > upper[j]) x[j] = upper[j];
  }

  std::vector<double> fvec;
  status_ = lmdif(lower, upper, epsfcn_, &x, &fvec);
  // A difference step across a kink of the model -- the shift of a sampled
  // instrument response at a whole channel -- gives the slope of the wrong side,
  // and one too long for many photons a slope too inexact to end on. Both look
  // like a stop short of the optimum: on from there with the smallest step.
  // (Central differences reached the optimum as often in 1600 random decays.)
  if (status_ == STOPPED_SHORT)
    status_ = lmdif(lower, upper, MACHINE_EPS, &x, &fvec);

  x_ = x;
  fvec_ = fvec;
  chi2_ = 0.0;
  for (std::size_t i = 0; i < fvec_.size(); ++i) chi2_ += fvec_[i] * fvec_[i];
  if (std::isnan(chi2_)) chi2_ = std::numeric_limits<double>::infinity();

  // Leave the ports -- and the graph hanging off them -- at the solution, so
  // that a caller reads the fitted curve without evaluating anything again.
  if (!residual_function_) {
    for (unsigned int i = 0; i < ndim_; ++i) parameters_[i]->set_value(x_[i]);
    objective_->update();
  }

  // Only for a converged fit: an R from a run that stopped on maxfev describes
  // a point the optimiser was passing through.
  if (status_ >= 1 && status_ <= 4) covariance_ = covariance_from_r();

  if (observer_ && !cancelled_) {
    // A converged fit fills its own bar; `leastsqbound` reports (nfev, nfev).
    observer_->report(n_evaluations_, n_evaluations_, chi2_);
  }
  return status_;
}

//! `(J^T J)^-1` over the parameters inside their bounds, NaN for the others.
/*! NaN also for a parameter the residuals do not respond to, for which
    MINPACK's `covar` leaves zeros. */
std::vector<double> FitMinimizer::covariance_from_r() const {
  const std::size_t n = ndim_;
  const std::vector<int> bounds = get_active_bounds();
  const int nf = static_cast<int>(free_.size());
  std::vector<int> column(nf), inside;  // positions in `free_`
  for (int c = 0; c < nf; ++c) column[ipvt_[c]] = c;
  for (int k = 0; k < nf; ++k)
    if (bounds[free_[k]] == 0) inside.push_back(k);
  const int ni = static_cast<int>(inside.size());

  std::vector<double> result(n * n, std::numeric_limits<double>::quiet_NaN());
  if (ni == 0) return result;

  std::vector<double> r, wa(ni);
  std::vector<int> pivot(ni);
  if (ni == nf) {
    r = r_;
    pivot = ipvt_;
  } else {
    // A parameter reached its bound in the last step: R without its column.
    std::vector<double> a(static_cast<std::size_t>(nf) * ni, 0.0);
    std::vector<double> rdiag(ni), norms(ni);
    for (int q = 0; q < ni; ++q)
      for (int i = 0; i < nf; ++i)
        a[q * nf + i] = r_[static_cast<std::size_t>(column[inside[q]]) * nf + i];
    qrfac(nf, ni, &a[0], nf, &pivot[0], &rdiag[0], &norms[0], &wa[0]);
    r.assign(static_cast<std::size_t>(ni) * ni, 0.0);
    for (int q = 0; q < ni; ++q)
      for (int i = 0; i <= q; ++i)
        r[q * ni + i] = i == q ? rdiag[q] : a[q * nf + i];
  }
  const int rank = covar(ni, &r[0], ni, &pivot[0], MACHINE_EPS, &wa[0]);
  if (rank == 0) return std::vector<double>();
  std::vector<char> determined(ni, 0);
  for (int q = 0; q < rank; ++q) determined[pivot[q]] = 1;
  // Symmetric, so MINPACK's column-major answer is the row-major one.
  for (int a = 0; a < ni; ++a)
    for (int b = 0; b < ni; ++b)
      if (determined[a] && determined[b])
        result[free_[inside[a]] * n + free_[inside[b]]] = r[a * ni + b];
  return result;
}

//! MINPACK's `lmdif`, with the parameters kept inside their bounds.
int FitMinimizer::lmdif(const std::vector<double>& lower,
                        const std::vector<double>& upper, double epsfcn,
                        std::vector<double>* xv, std::vector<double>* fvecv) {
  const double p1 = 0.1, p5 = 0.5, p25 = 0.25, p75 = 0.75, p0001 = 1.0e-4;
  const int n = static_cast<int>(ndim_);
  double* x = &(*xv)[0];

  // Which parameters have a bound at all. Without one, every branch below that
  // asks for it is skipped and the run is MINPACK's, evaluation by evaluation.
  std::vector<char> has_bound(n);
  bool bounded = false;
  for (int j = 0; j < n; ++j) {
    has_bound[j] = std::isfinite(lower[j]) || std::isfinite(upper[j]);
    bounded = bounded || has_bound[j];
  }

  int maxfev = maxfev_;
  if (maxfev <= 0) maxfev = 200 * (n + 1);

  // Evaluate at the starting point; its length is what `m` is.
  std::vector<double> fvec;
  if (!evaluate_counted(*xv, &fvec)) {
    *fvecv = fvec;
    return -1;
  }
  const int m = static_cast<int>(fvec.size());
  if (m < n) {
    std::ostringstream msg;
    msg << "FitMinimizer: " << n << " parameters against " << m
        << " residuals; a least-squares fit needs at least as many residuals "
           "as parameters";
    throw FitMinimizerConfigurationError(msg.str());
  }
  const int ldfjac = m;

  const bool internal_scaling = diag_.empty();
  std::vector<double> diag = internal_scaling ? std::vector<double>(n, 1.0)
                                              : diag_;
  std::vector<double> fjac(static_cast<std::size_t>(ldfjac) * n, 0.0);
  std::vector<double> qtf(n, 0.0), gradient(n, 0.0), norms(n, 0.0);
  std::vector<double> wa1(n), wa2(n), wa3(n), wa4(m), sdiag(n);
  std::vector<double> p(n), scaled(n), trial(n), target(n), free_diag(n);

  double fnorm = enorm(m, &fvec[0]);
  double par = 0.0, delta = 0.0, xnorm = 0.0;
  int iter = 1;
  int info = 0;
  int nf = n;  // how many parameters may move
  std::vector<double> at_jacobian(n);  // where the linear model was made
  FreeModel model;

  for (;;) {  // outer loop
    // The Jacobian, by forward differences (MINPACK's `fdjac2`).
    {
      const double eps = std::sqrt(std::max(epsfcn, MACHINE_EPS));
      for (int j = 0; j < n; ++j) {
        const double temp = x[j];
        const std::size_t col = static_cast<std::size_t>(j) * ldfjac;
        double h = eps * std::fabs(temp);
        if (h == 0.0) h = eps;
        if (has_bound[j]) {
          // Never outside the box, where the model may not exist: at an upper
          // bound the difference is taken inwards.
          if (temp == 0.0) h = eps * std::min(1.0, upper[j] - lower[j]);
          if (temp + h > upper[j]) h = -h;
          if (temp + h < lower[j])
            h = upper[j] - temp > temp - lower[j] ? upper[j] - temp
                                                  : lower[j] - temp;
          h = (temp + h) - temp;  // the step the model sees
        }
        if (h == 0.0) {  // a box without width
          std::fill(fjac.begin() + col, fjac.begin() + col + m, 0.0);
          continue;
        }
        x[j] = temp + h;
        std::vector<double> f = fvec;
        if (!evaluate_counted(*xv, &f)) {
          x[j] = temp;
          *fvecv = fvec;
          return -1;
        }
        // The step is relative to the parameter, so that of one near zero can
        // be lost in the rounding of the residuals: its column is then zero or
        // noise and the fit stops where it is. Once more with the step of a
        // parameter of size one.
        const double wide = eps * std::min(1.0, upper[j] - lower[j]);
        if (has_bound[j] && std::fabs(h) < wide) {
          double change = 0.0;
          for (int i = 0; i < m; ++i)
            change += (f[i] - fvec[i]) * (f[i] - fvec[i]);
          if (std::sqrt(change) <= 10.0 * MACHINE_EPS * fnorm) {
            x[j] = temp + wide > upper[j] ? temp - wide : temp + wide;
            h = x[j] - temp;
            if (!evaluate_counted(*xv, &f)) {
              x[j] = temp;
              *fvecv = fvec;
              return -1;
            }
          }
        }
        x[j] = temp;
        for (int i = 0; i < m; ++i) fjac[col + i] = (f[i] - fvec[i]) / h;
      }
    }

    // A parameter on a bound that the gradient pushes outwards is held there:
    // its column leaves the problem. It is asked again in every iteration, and
    // moves as soon as its gradient points inwards.
    free_.clear();
    for (int j = 0; j < n; ++j) {
      const double* col = &fjac[static_cast<std::size_t>(j) * ldfjac];
      gradient[j] = 0.0;
      for (int i = 0; i < m; ++i) gradient[j] += col[i] * fvec[i];
      if (bounded) {
        norms[j] = enorm(m, col);
        if ((x[j] <= lower[j] && gradient[j] > 0.0) ||
            (x[j] >= upper[j] && gradient[j] < 0.0))
          continue;
      }
      if (static_cast<int>(free_.size()) != j)
        std::copy(col, col + m,
                  &fjac[static_cast<std::size_t>(free_.size()) * ldfjac]);
      free_.push_back(j);
    }
    nf = static_cast<int>(free_.size());
    ipvt_.assign(nf, 0);
    if (nf == 0) {  // every parameter is held: nothing is left to improve
      info = 4;
      break;
    }

    qrfac(m, nf, &fjac[0], ldfjac, &ipvt_[0], &wa1[0], &wa2[0], &wa3[0]);
    if (!bounded)
      for (int j = 0; j < n; ++j) norms[j] = wa2[j];

    if (iter == 1) {
      if (internal_scaling) {
        for (int j = 0; j < n; ++j)
          diag[j] = (norms[j] == 0.0) ? 1.0 : norms[j];
      }
      for (int j = 0; j < n; ++j) wa3[j] = diag[j] * x[j];
      xnorm = enorm(n, &wa3[0]);
      // MINPACK's 100 lets the first step go a hundred times the length of the
      // start. In a box such a step ends on several bounds at once, the linear
      // model of the start decides on which, and the fit goes on from that
      // corner: a decay of two lifetimes started with its amplitude 20 % off
      // then shifted the instrument response instead of finding its scatter.
      const double length =
          parameter_length(x, diag, lower, upper, bounded, xnorm);
      delta = (bounded ? std::min(factor_, 1.0) : factor_) * length;
      if (delta == 0.0) delta = factor_;
      if (bounded && internal_scaling) {
        // A parameter the start hardly depends on -- the lifetime of a species
        // of amplitude zero -- has a column near zero and would be free to go
        // anywhere in the first step. It may go ten times its size.
        for (int j = 0; j < n; ++j) {
          if (!has_bound[j]) continue;
          const double size = parameter_size(x[j], lower[j], upper[j]);
          if (size > 0.0)
            diag[j] = std::max(diag[j], p1 * length / size);
        }
      }
    }

    // Q^T fvec, its first n components into qtf.
    for (int i = 0; i < m; ++i) wa4[i] = fvec[i];
    apply_qt(m, nf, &fjac[0], ldfjac, &wa4[0]);
    for (int j = 0; j < nf; ++j) {
      fjac[static_cast<std::size_t>(j) * ldfjac + j] = wa1[j];
      qtf[j] = wa4[j];
    }

    // The norm of the scaled gradient.
    double gnorm = 0.0;
    if (fnorm != 0.0) {
      for (int j = 0; j < nf; ++j) {
        const int l = ipvt_[j];
        if (wa2[l] == 0.0) continue;
        double sum = 0.0;
        for (int i = 0; i <= j; ++i)
          sum += fjac[static_cast<std::size_t>(j) * ldfjac + i] *
                 (qtf[i] / fnorm);
        gnorm = std::max(gnorm, std::fabs(sum / wa2[l]));
      }
    }
    if (gnorm <= gtol_) info = 4;
    if (info != 0) break;

    if (internal_scaling) {
      // MINPACK keeps the largest column seen. The scale of a parameter with a
      // bound may halve in every iteration: at a bound a column can be orders
      // of magnitude larger than anywhere else (the counts of a Poisson decay
      // near amplitude zero), and that scale would hold the parameter back for
      // the rest of the fit.
      for (int j = 0; j < n; ++j) {
        if (has_bound[j] && norms[j] > 0.0) diag[j] *= p5;
        diag[j] = std::max(diag[j], norms[j]);
      }
      if (bounded) {
        for (int j = 0; j < n; ++j) wa3[j] = diag[j] * x[j];
        xnorm = enorm(n, &wa3[0]);
      }
    }

    for (int k = 0; k < nf; ++k) free_diag[k] = diag[free_[k]];
    model.free = free_;
    model.r = &fjac[0];
    model.ldr = ldfjac;
    model.ipvt = &ipvt_[0];
    model.qtf = &qtf[0];
    model.diag = &free_diag[0];
    model.lower = &lower[0];
    model.upper = &upper[0];

    at_jacobian = *xv;
    model.x = &at_jacobian[0];
    const double fnorm_jacobian = fnorm;

    double actred = 0.0, prered = 0.0, ratio = 0.0;
    for (;;) {  // inner loop
      lmpar(nf, &fjac[0], ldfjac, &ipvt_[0], &free_diag[0], &qtf[0], delta,
            &par, &wa1[0], &sdiag[0], &wa3[0], &wa4[0]);
      // The direction p, the trial point x + p, and the norm of p.
      for (int k = 0; k < nf; ++k) p[k] = -wa1[k];
      const bool stopped =
          bounded && stop_at_bounds(model, delta, par, true, &p[0], &target[0]);
      for (int j = 0; j < n; ++j) trial[j] = x[j];
      for (int k = 0; k < nf; ++k) {
        const int j = free_[k];
        trial[j] = x[j] + p[k];
        if (stopped && !std::isnan(target[k])) trial[j] = target[k];
        scaled[k] = free_diag[k] * p[k];
      }
      const double pnorm = enorm(nf, &scaled[0]);
      if (iter == 1) delta = std::min(delta, pnorm);

      std::vector<double> ftrial = fvec;
      if (!evaluate_counted(trial, &ftrial)) {
        *fvecv = fvec;
        return -1;
      }
      const double fnorm1 = enorm(m, &ftrial[0]);

      actred = -1.0;
      if (p1 * fnorm1 < fnorm) {
        const double t = fnorm1 / fnorm;
        actred = 1.0 - t * t;
      }
      // The scaled predicted reduction and directional derivative. MINPACK's
      // short form holds for the step `lmpar` solved for, not for one that was
      // stopped at a bound.
      const double temp1 = linear_change(model, &p[0]) / fnorm;
      double dirder;
      if (stopped) {
        dirder = 0.0;
        for (int k = 0; k < nf; ++k)
          dirder += gradient[free_[k]] / fnorm * (p[k] / fnorm);
        prered = -(2.0 * dirder + temp1 * temp1);
        ratio = (prered > 0.0) ? actred / prered : 0.0;
      } else {
        const double temp2 = (std::sqrt(par) * pnorm) / fnorm;
        prered = temp1 * temp1 + temp2 * temp2 / p5;
        dirder = -(temp1 * temp1 + temp2 * temp2);
        ratio = (prered != 0.0) ? actred / prered : 0.0;
      }

      // Update the step bound.
      if (ratio <= p25) {
        double temp;
        if (actred >= 0.0) {
          temp = p5;
        } else if (stopped && dirder >= 0.0) {
          temp = p1;  // not a descent direction any more
        } else {
          temp = p5 * dirder / (dirder + p5 * actred);
        }
        if (p1 * fnorm1 >= fnorm || temp < p1) temp = p1;
        delta = temp * std::min(delta, pnorm / p1);
        par /= temp;
      } else if (par == 0.0 || ratio >= p75) {
        delta = pnorm / p5;
        par = p5 * par;
      }

      if (ratio >= p0001) {  // successful iteration
        for (int j = 0; j < n; ++j) {
          x[j] = trial[j];
          wa3[j] = diag[j] * x[j];
        }
        fvec = ftrial;
        xnorm = enorm(n, &wa3[0]);
        fnorm = fnorm1;
        ++iter;
      }

      // Convergence.
      if (std::fabs(actred) <= ftol_ && prered <= ftol_ && p5 * ratio <= 1.0)
        info = 1;
      if (delta <= xtol_ * xnorm) info = 2;
      if (std::fabs(actred) <= ftol_ && prered <= ftol_ &&
          p5 * ratio <= 1.0 && info == 2)
        info = 3;
      if (info != 0) break;
      // Termination, and tolerances too stringent to make progress.
      if (n_evaluations_ >= maxfev) info = 5;
      if (std::fabs(actred) <= MACHINE_EPS && prered <= MACHINE_EPS &&
          p5 * ratio <= 1.0)
        info = 6;
      if (delta <= MACHINE_EPS * xnorm) info = 7;
      if (gnorm <= MACHINE_EPS) info = 8;
      if (info != 0) break;
      if (ratio >= p0001) break;  // repeat the outer loop
    }
    if (info != 0) {
      // MINPACK's tests ask whether the last step was small, not why. A step is
      // also small when the trust region has collapsed far from the optimum.
      relative_offset_ =
          relative_offset(model, gradient, fnorm_jacobian, m,
                          parameter_length(x, diag, lower, upper, bounded, xnorm));
      if (info >= 1 && info <= 3 && relative_offset_ > MAX_RELATIVE_OFFSET)
        info = STOPPED_SHORT;
      break;
    }
  }

  // The upper nf x nf triangle of fjac, which is what `covar` consumes.
  r_.assign(static_cast<std::size_t>(nf) * nf, 0.0);
  for (int j = 0; j < nf; ++j)
    for (int i = 0; i <= j; ++i)
      r_[static_cast<std::size_t>(j) * nf + i] =
          fjac[static_cast<std::size_t>(j) * ldfjac + i];

  *fvecv = fvec;
  return info;
}

// ---------------------------------------------------------------- results

std::vector<double> FitMinimizer::get_x() const { return x_; }
std::vector<double> FitMinimizer::get_residuals() const { return fvec_; }
double FitMinimizer::get_chi2() const { return chi2_; }

double FitMinimizer::get_chi2r() const {
  const double dof = static_cast<double>(fvec_.size()) -
                     static_cast<double>(ndim_) - 1.0;
  return chi2_ / dof;
}

int FitMinimizer::get_number_of_evaluations() const { return n_evaluations_; }
int FitMinimizer::get_status() const { return status_; }
bool FitMinimizer::get_cancelled() const { return cancelled_; }

std::string FitMinimizer::get_message() const {
  std::ostringstream m;
  switch (status_) {
    case -1:
      return "The optimisation was cancelled by its observer.";
    case 0:
      return "Improper input parameters.";
    case 1:
      m << "Both actual and predicted relative reductions in the sum of "
           "squares are at most " << ftol_;
      return m.str();
    case 2:
      m << "The relative error between two consecutive iterates is at most "
        << xtol_;
      return m.str();
    case 3:
      m << "Both actual and predicted relative reductions in the sum of "
           "squares are at most " << ftol_
        << " and the relative error between two consecutive iterates is at "
           "most " << xtol_;
      return m.str();
    case 4:
      m << "The cosine of the angle between the residuals and any column of "
           "the Jacobian is at most " << gtol_ << " in absolute value";
      return m.str();
    case 5:
      m << "Number of calls to the objective has reached maxfev = "
        << (maxfev_ > 0 ? maxfev_ : 200 * (static_cast<int>(ndim_) + 1)) << ".";
      return m.str();
    case 6:
      m << "ftol=" << ftol_
        << " is too small, no further reduction in the sum of squares is "
           "possible.";
      return m.str();
    case 7:
      m << "xtol=" << xtol_
        << " is too small, no further improvement in the approximate solution "
           "is possible.";
      return m.str();
    case 8:
      m << "gtol=" << gtol_
        << " is too small, the residuals are orthogonal to the columns of the "
           "Jacobian to machine precision.";
      return m.str();
    case STOPPED_SHORT:
      m << "Stopped, but not at an optimum: the steps became too small while "
           "the linear model still promises an improvement (relative offset "
        << relative_offset_ << ", at most " << MAX_RELATIVE_OFFSET
        << " at an optimum). Start again from here.";
      return m.str();
    default:
      return "Unknown error.";
  }
}

std::vector<int> FitMinimizer::get_active_bounds() const {
  std::vector<int> active(x_.size(), 0);
  for (std::size_t j = 0; j < x_.size(); ++j) {
    if (!is_unbounded(lower_[j]) && x_[j] <= lower_[j]) active[j] = -1;
    else if (!is_unbounded(upper_[j]) && x_[j] >= upper_[j]) active[j] = 1;
  }
  return active;
}

std::string FitMinimizer::describe_active_bounds() const {
  const std::vector<int> active = get_active_bounds();
  const std::vector<std::string> names = get_parameter_names();
  std::ostringstream out;
  const char* separator = "";
  for (std::size_t j = 0; j < active.size(); ++j) {
    if (active[j] == 0) continue;
    out << separator;
    if (j < names.size() && !names[j].empty()) out << names[j];
    else out << "parameter " << j;
    out << (active[j] < 0 ? " at its lower bound " : " at its upper bound ")
        << x_[j];
    separator = ", ";
  }
  return out.str();
}

double FitMinimizer::get_relative_offset() const { return relative_offset_; }

std::vector<double> FitMinimizer::get_covariance() const { return covariance_; }

std::vector<double> FitMinimizer::get_errors() const {
  std::vector<double> errors;
  if (covariance_.empty()) return errors;
  const std::size_t n = ndim_;
  errors.assign(n, std::numeric_limits<double>::quiet_NaN());
  for (std::size_t i = 0; i < n; ++i) {
    const double v = covariance_[i * n + i];
    errors[i] = (v >= 0.0) ? std::sqrt(v)
                           : std::numeric_limits<double>::quiet_NaN();
  }
  return errors;
}

std::vector<double> FitMinimizer::jacobian_impl(const std::vector<double>& x,
                                             const std::vector<double>& f0,
                                             double epsilon, double floor) {
  const std::size_t m = f0.size();
  const int n = static_cast<int>(ndim_);
  std::vector<double> jac(static_cast<std::size_t>(n) * m, 0.0);
  std::vector<double> xp = x;
  for (int k = 0; k < n; ++k) {
    double step = epsilon * std::max(std::fabs(x[k]), floor);
    // Inwards at an upper bound; the model may not exist beyond it.
    if (!is_unbounded(upper_[k]) && x[k] + step > upper_[k] &&
        (is_unbounded(lower_[k]) || x[k] - step >= lower_[k]))
      step = -step;
    // Round the step to an exactly representable difference, so the divisor
    // below is the step the objective actually saw. `approx_grad` does the
    // same, and without it the gradient is wrong in the last digits for
    // every parameter whose binary expansion does not end where the step
    // begins -- which is most of them.
    step = (x[k] + step) - x[k];
    if (step == 0.0) continue;
    xp[k] = x[k] + step;
    const std::vector<double> f = evaluate_external(xp);
    xp[k] = x[k];
    if (f.size() != m) {
      std::ostringstream msg;
      msg << "FitMinimizer: the objective returned " << f.size()
          << " residuals after returning " << m
          << "; the residual length must not depend on the parameters";
      throw FitMinimizerConfigurationError(msg.str());
    }
    for (std::size_t i = 0; i < m; ++i)
      jac[k * m + i] = (f[i] - f0[i]) / step;
  }
  // Put the ports back where they were, and the graph with them: the last
  // thing evaluated above was a perturbation, and a caller reading the model
  // curve off an output port would otherwise get it. `approx_grad` restores
  // for the same reason, and learned it the hard way -- a cache keyed on
  // "did a value change" then serves residuals belonging to a different
  // parameter vector.
  evaluate_external(x);
  return jac;
}

void FitMinimizer::covariance_defaults(double* epsilon, double* floor) {
  // chisurf's `FINITE_DIFFERENCE_STEP` and `approx_grad`'s `max(|x|, 1.0)`.
  // Defaulted here rather than at the call site so that a caller who asks
  // for "the covariance" gets the one the error bars are pinned to.
  if (!(*epsilon > 0.0)) *epsilon = std::sqrt(MACHINE_EPS);
  if (!(*floor > 0.0)) *floor = 1.0;
}

std::vector<double> FitMinimizer::compute_jacobian(const std::vector<double>& x,
                                                double epsilon, double floor) {
  if (ndim_ == 0 || !has_objective() || x.size() != ndim_)
    return std::vector<double>();
  covariance_defaults(&epsilon, &floor);
  const std::vector<double> f0 = evaluate_external(x);
  if (f0.empty()) return std::vector<double>();
  return jacobian_impl(x, f0, epsilon, floor);
}

std::vector<double> FitMinimizer::covariance_from_jacobian(
    const std::vector<double>& jac, std::size_t m,
    const std::vector<int>& at_bound) {
  const int n = static_cast<int>(ndim_);
  covariance_parameters_.clear();
  std::vector<int> kept;
  for (int k = 0; k < n; ++k) {
    if (at_bound[k] != 0) continue;
    double ss = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      const double v = jac[k * m + i];
      ss += v * v;
    }
    // Exactly `covariance_matrix`'s `important_parameters` test. A row of
    // zeros is a parameter that does not move the objective -- chisurf's
    // `E_FRET` is one by construction -- and it is dropped rather than
    // inverted; see the header.
    if (ss > 0.0) kept.push_back(k);
  }
  const int p = static_cast<int>(kept.size());
  if (p == 0) return std::vector<double>();
  covariance_parameters_ = kept;

  std::vector<double> alpha(static_cast<std::size_t>(p) * p, 0.0);
  for (int a = 0; a < p; ++a) {
    for (int b = a; b < p; ++b) {
      double s = 0.0;
      const double* ja = &jac[kept[a] * m];
      const double* jb = &jac[kept[b] * m];
      for (std::size_t i = 0; i < m; ++i) s += ja[i] * jb[i];
      alpha[a * p + b] = s;
      alpha[b * p + a] = s;
    }
  }
  return pseudo_inverse_symmetric(alpha, p);
}

std::vector<double> FitMinimizer::compute_covariance_at(
    const std::vector<double>& x, double epsilon, double floor) {
  covariance_parameters_.clear();
  if (ndim_ == 0 || !has_objective() || x.size() != ndim_)
    return std::vector<double>();
  covariance_defaults(&epsilon, &floor);
  const std::vector<double> f0 = evaluate_external(x);
  if (f0.empty()) return std::vector<double>();
  return covariance_from_jacobian(jacobian_impl(x, f0, epsilon, floor),
                                  f0.size(), std::vector<int>(ndim_, 0));
}

std::vector<double> FitMinimizer::compute_covariance(double epsilon,
                                                  double floor) {
  covariance_parameters_.clear();
  if (ndim_ == 0 || !has_objective() || x_.size() != ndim_)
    return std::vector<double>();
  covariance_defaults(&epsilon, &floor);

  // `run()` leaves the ports at the solution and the graph evaluated there,
  // so `fvec_` *is* f0 -- the same numbers, not an approximation of them.
  // That is one of the p + 2 evaluations saved, and it is only sound because
  // nothing between `run()` and here may have written a port. A caller who
  // cannot promise that wants compute_covariance_at() instead.
  std::vector<double> f0 = fvec_;
  if (f0.empty()) f0 = evaluate_external(x_);
  if (f0.empty()) return std::vector<double>();
  return covariance_from_jacobian(jacobian_impl(x_, f0, epsilon, floor),
                                  f0.size(), get_active_bounds());
}

std::vector<int> FitMinimizer::get_covariance_parameters() const {
  return covariance_parameters_;
}

std::string FitMinimizer::describe() const {
  std::ostringstream out;
  out << "algorithm      : " << algorithm_ << "\n"
      << "parameters     : " << ndim_ << "\n"
      << "residuals      : " << fvec_.size() << "\n"
      << "evaluations    : " << n_evaluations_ << "\n"
      << "status         : " << status_ << " (" << get_message() << ")\n"
      << "chi2           : " << chi2_ << "\n";
  const std::string bounds = describe_active_bounds();
  if (!bounds.empty()) out << "at a bound     : " << bounds << "\n";
  return out.str();
}

IMPBFF_END_NAMESPACE
