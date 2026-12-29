/**
 *  \file IMP/bff/fit/MaxEnt.h
 *  \brief Maximum-entropy solutions of linear problems.
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#ifndef IMPBFF_MAXENT_H
#define IMPBFF_MAXENT_H

#include <IMP/bff/bff_config.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The answer of a maximum-entropy solve.
/*!
    The amplitudes `p` maximise the Skilling-Bryan entropy relative to the
    prior under the quadratic chi-square, both at the regularised optimum and
    at the early-stop maximum (the last iterate before the entropy weight
    stopped improving the objective). `converged` is the stopping test
    (`gradient_angle <= tol` at exit); `success` only says the solve ran to
    completion, which an exhausted iteration budget also does.
*/
class IMPBFFEXPORT MaxEntSolution {
 public:
  std::vector<double> amplitudes;
  double chisq = 0.0;
  double entropy = 0.0;
  //! chisq - nu/2 * entropy at the amplitudes; from maxent_invert(), which
  //! passes 2 nu^2, this is chisq - nu^2 * entropy.
  double objective = 0.0;
  std::vector<double> early_stop_amplitudes;
  double early_stop_chisq = 0.0;
  double early_stop_entropy = 0.0;
  double early_stop_objective = 0.0;
  int iterations = 0;
  bool success = false;
  bool converged = false;
  //! The Skilling-Bryan angle between the chi-square and entropy gradients.
  /*! Over the amplitudes that are not held at the positivity floor. It says
      nothing for `nu = 0`, where no entropy gradient balances the other: such
      a solve is never `converged`. */
  double gradient_angle = 0.0;

  std::vector<double> get_amplitudes() const { return amplitudes; }
  std::vector<double> get_early_stop_amplitudes() const {
    return early_stop_amplitudes;
  }
};

//! Gives the amplitudes of largest entropy for a quadratic chi-square.
/*! Minimises
    \f[ Q(p) = \chi^2(p) - \frac{\nu}{2} S(p), \quad
        \chi^2(p) = \frac{1}{2} p^T H p - g^T p + c, \quad
        S(p) = \sum_i \left[ p_i - m_i - p_i \ln(p_i / m_i) \right] \f]
    over \f$ p_i \ge \f$ `min_prob`. \f$ H \f$ is `hessian`, \f$ g \f$ is
    `gradient`, \f$ c \f$ is `chisq_constant` and \f$ m \f$ is `prior`. The
    entropy \f$ S \f$ is zero at \f$ p = m \f$ and negative elsewhere. The
    iteration starts at the prior and stops when the test value, half the
    norm of the difference between the normalised gradients of
    \f$ \chi^2 \f$ and \f$ S \f$, is at most `tol`.

    \param[in] hessian matrix H, flat n x n, row-major; its symmetric part
               is used
    \param[in] gradient linear term g, length n
    \param[in] prior m, length n, strictly positive
    \param[in] chisq_constant value c of the chi-square at p = 0
    \param[in] nu weight of the entropy; 0 gives the least-squares solution
               with the lower bound
    \param[in] max_iter largest number of iterations (default 200)
    \param[in] tol limit of the test value (default 1e-4)
    \param[in] min_prob lower bound of every amplitude (default 1e-12)
    \return #IMP::bff::MaxEntSolution: `amplitudes` (length n), `chisq`,
            `entropy`, `objective` (Q), the same four values for the
            least-squares solution without entropy (`early_stop_...`),
            `iterations`, `gradient_angle` (the test value) and `converged`
            (test value at most `tol`). For n = 0 the amplitudes are empty
            and `success` is false.
    \throw std::domain_error (ValueException in Python) when `hessian` does not have n * n values or `prior` does not have n values
*/
IMPBFFEXPORT MaxEntSolution maxent_solve(const std::vector<double>& hessian,
                                         const std::vector<double>& gradient,
                                         const std::vector<double>& prior,
                                         double chisq_constant, double nu,
                                         int max_iter = 200, double tol = 1e-4,
                                         double min_prob = 1e-12);

//! Gives the maximum-entropy solution of a weighted linear model.
/*! Minimises
    \f[ \sum_i w_i \left( (A x)_i - b_i \right)^2 - \nu^2 S(x) \f]
    over \f$ x_j \ge 10^{-12} \f$. \f$ S \f$ is the entropy of
    #IMP::bff::maxent_solve relative to `prior`. The problem is passed to
    that solver as \f$ H = 2 A^T W A \f$, \f$ g = 2 A^T W b \f$,
    \f$ c = b^T W b \f$ with the entropy weight \f$ 2 \nu^2 \f$.

    \param[in] design matrix A, flat n_rows x n_cols, row-major
    \param[in] measurements b, length n_rows
    \param[in] weights w, 1/sigma^2 per row, length n_rows; empty means 1
               for every row
    \param[in] prior length n_cols, strictly positive; empty means 1 for
               every column
    \param[in] nu weight of the entropy; 0 gives the least-squares solution
               with the lower bound
    \param[in] n_rows number of rows of A, positive
    \param[in] n_cols number of columns of A, positive
    \param[in] max_iter largest number of iterations (default 500)
    \param[in] tol limit of the test value of the solver (default 1e-8)
    \return #IMP::bff::MaxEntSolution as for #IMP::bff::maxent_solve, with
            `amplitudes` of length n_cols, `chisq` the weighted sum of
            squares and `objective` = `chisq` - nu^2 * `entropy`
    \throw std::domain_error (ValueException in Python) when n_rows or n_cols is not positive or an array does not have the length given above
*/
IMPBFFEXPORT MaxEntSolution maxent_invert(const std::vector<double>& design,
                                          const std::vector<double>& measurements,
                                          const std::vector<double>& weights,
                                          const std::vector<double>& prior,
                                          double nu, int n_rows, int n_cols,
                                          int max_iter = 500, double tol = 1e-8);

IMPBFF_END_NAMESPACE

#endif /* IMPBFF_MAXENT_H */
