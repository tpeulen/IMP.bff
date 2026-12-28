/**
 *  \file IMP/bff/fit/FitMinimizer.h
 *  \brief ChiSurf's bounded least-squares optimiser over a bff GraphPort/GraphNode model, in C++.
 *
 *  The deterministic counterpart of `MCMCSampler.h`, and the last piece of a fit
 *  that still returned to Python on every iteration. `MCMCSampler` moved the
 *  Markov walk into C++; this moves `fit.run()` -- the Levenberg-Marquardt
 *  minimisation chisurf's `core/math/optimization/leastsqbound.py` performs
 *  through `scipy.optimize._minpack._lmdif`.
 *
 *  **Why, given that MINPACK is already compiled.** Measured on this tree
 *  (okf/log.md, 2026-09-01 (6)): of a 512-point three-parameter fit, MINPACK's
 *  own arithmetic is about 4% and the residual *callback* is 57%. Replacing
 *  one compiled optimiser with another buys nothing on its own -- and that
 *  measurement is the reason this class exists in the shape it does. The cost
 *  is the boundary, not the algorithm: a Python-driven loop crosses once to
 *  write each parameter, once to evaluate the model, once to form residuals,
 *  every iteration. What removes that is not a faster optimiser but an
 *  optimiser on the *same side of the boundary as the objective*, so that the
 *  whole loop -- parameters, model, residuals, chi-square -- runs in C++ and
 *  the caller crosses once per `run()` rather than once per part per
 *  iteration.
 *
 *  So the point of the port is composition, not speed in isolation:
 *  `GraphExpression -> FitChiSquared -> FitMinimizer` is a fit that never re-enters the
 *  interpreter. A model bff cannot represent still gains, but less: a Python
 *  `GraphNode` director costs one crossing per residual evaluation instead of the
 *  four or five the numpy path pays.
 *
 *  **The algorithm is MINPACK's, ported rather than re-derived.** `lmdif`
 *  with its `enorm`, `fdjac2`, `qrfac`, `qrsolv`, `lmpar` and `covar`
 *  (More, Garbow & Hillstrom, ANL-80-74; public domain), so that a fit that
 *  converged under scipy converges here to the same answer from the same
 *  start. Every default is chisurf's: `ftol = xtol = 1.49012e-8`,
 *  `gtol = 0`, `factor = 100`, `maxfev = 200 * (n + 1)` for the
 *  forward-difference Jacobian.
 *
 *  **Bounds: the step is stopped, the parameter is not transformed.** The fit
 *  runs in the parameters themselves. Without bounds it is MINPACK's, evaluation
 *  by evaluation, up to MINPACK's stop. With bounds,
 *
 *  - a parameter on a bound that the gradient pushes outwards is held: its
 *    column leaves the problem. This is asked again in every iteration, and it
 *    is released when its gradient points inwards (scipy's `dogbox` and MPFIT
 *    hold parameters by the same rule);
 *  - a step that would cross a bound ends on it, and the other parameters are
 *    solved again for that. A parameter far from the bound goes nine tenths of
 *    the way first;
 *  - the forward difference is taken inwards at an upper bound, and once more
 *    with a larger step when the first is lost in the rounding of the residuals
 *    (a parameter close to zero);
 *  - the step scale MINPACK never lowers may halve per iteration for a
 *    parameter with a bound;
 *  - the first step is at most as long as the start vector, `factor` 1 where a
 *    larger one is set: a longer one mostly ends in a corner of the box. Where
 *    the start vector is near zero, a tenth of the parameters' sizes counts.
 *
 *  Before, a bounded parameter was mapped to an unconstrained one,
 *  `lower + (upper - lower)/2 * (sin(xi) + 1)`, as MINUIT, leastsqbound and
 *  lmfit do. At an optimum on a bound the derivative of that map is zero and the
 *  curvature of chi-square in `xi` comes from its second derivative alone, which
 *  Gauss-Newton leaves out. The step it computes grows without limit as the
 *  right one goes to zero, so the trust region, which all parameters share,
 *  shrank until the fit crawled or stopped short of the optimum.
 *
 *  A bound that is infinite or NaN means "no constraint".
 *
 *  **What a stop means.** `run()` returns MINPACK's `info` and one value of its
 *  own, 9: the fit stopped, but not at an optimum. See run().
 *
 *  \see MCMCSampler, FitChiSquared, GraphExpression, GraphNode
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#ifndef IMPBFF_FITMINIMIZER_H
#define IMPBFF_FITMINIMIZER_H

#include <IMP/bff/bff_config.h>
// IMP_OBJECT_METHODS, used by FitMinimizerObserver below. IMPCompatibility.h is what
// resolves the IMP macros in *either* configuration -- IMP's own headers in
// the module build, the standalone definitions otherwise -- so a header that
// uses one has to include it rather than rely on a neighbour having done so.
#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/bff/fit/FitObjective.h>

#include <IMP/Object.h>
#include <IMP/Pointer.h>

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

class GraphPort;
class GraphNode;

//! Raised for a misconfigured minimiser (no objective, fixed ports, a
//! bounds list that does not match the parameters...).
/*!
    `std::domain_error` so the wrapper maps it to a `ValueError`, which is
    the contract chisurf's optimiser raises under -- the same choice
    `MCMCSamplerConfigurationError` and `GraphLinkCycleError` make.
*/
class IMPBFFEXPORT FitMinimizerConfigurationError : public std::domain_error {
 public:
  explicit FitMinimizerConfigurationError(const std::string& what_arg)
      : std::domain_error(what_arg) {}
};

//! What a caller is told while a minimisation runs, and how it stops one.
/*!
    A SWIG director, so a Python caller -- a GUI progress dialog, most of the
    time -- subclasses it and overrides `report()`. This is the same shape
    `RRTCollision` uses for the growth loop: the C++ loop asks, the Python
    subclass answers.

    `report()` is called once per residual evaluation. **Returning false
    cancels the run**, which is how chisurf's `OptimizationCancelled` travels
    without an exception having to cross the boundary in the middle of a
    Fortran-shaped loop. The optimiser then stops at the *last accepted*
    parameter vector -- not the trial point it was evaluating -- so a
    cancelled fit leaves the model somewhere it has actually been.
*/
class IMPBFFEXPORT FitMinimizerObserver : public IMP::Object {
 public:
  explicit FitMinimizerObserver(std::string name = "FitMinimizerObserver%1%")
      : IMP::Object(name) {}

  //! One residual evaluation happened; return false to cancel.
  /*!
      \param[in] n_evaluations residual evaluations completed so far
      \param[in] total the evaluation budget to report against, from
                 `minimizer_reported_total()` -- an estimate that always
                 moves and never arrives, not a limit
      \param[in] chi2 the sum of squared residuals at this evaluation
  */
  virtual bool report(int n_evaluations, int total, double chi2) {
    return true;
  }

  IMP_OBJECT_METHODS(FitMinimizerObserver);
};

//! A residual vector as a function of the parameter vector.
/*!
    The other way to give a FitMinimizer something to minimise: instead of
    free-parameter ports and a node-graph objective, a function `x -> r(x)`.
    This is the shape of `scipy.optimize.least_squares(fun, x0)`, and it is
    what lets a caller with an arbitrary model -- a Python closure, most of
    the time -- use bff's bounded Levenberg-Marquardt without building a
    graph for it.

    A SWIG director: a Python subclass overrides `evaluate()`. Owned through
    an IMP::Pointer for the same reason the observer is -- the minimiser
    holds it across the whole run. The residual length must not depend on
    `x`.
*/
class IMPBFFEXPORT FitResidualFunction : public IMP::Object {
 public:
  explicit FitResidualFunction(std::string name = "FitResidualFunction%1%")
      : IMP::Object(name) {}

  //! The residuals at `x`.
  virtual std::vector<double> evaluate(const std::vector<double>& x) {
    return std::vector<double>();
  }

  IMP_OBJECT_METHODS(FitResidualFunction);
};

//! Levenberg-Marquardt iterations a well-posed fit typically needs.
/*! chisurf's `_EXPECTED_ITERATIONS`. Each iteration costs `n + 1` residual
    evaluations -- `n` for the forward-difference Jacobian and one for the
    trial step. */
IMPBFFEXPORT extern const int MINIMIZER_EXPECTED_ITERATIONS;

//! An evaluation budget a progress bar can usefully report against.
/*! chisurf's `_expected_evaluations`. MINPACK's `200 * (n + 1)` is a
    give-up limit, not an expectation, and using it as a denominator makes a
    fast fit look broken. */
IMPBFFEXPORT int minimizer_expected_evaluations(int n, int maxfev);

//! The total to report `nfev` against, so a progress bar always moves.
/*! chisurf's `_reported_total`. The reported fraction is asymptotic,
    `0.99 * (1 - 2^(-nfev / (2 * expected)))`, because a linear bar against a
    guessed total saturates on exactly the fits long enough for anyone to be
    watching -- a real MFD fit takes 450 evaluations against an estimate of
    42, and sat at 98-99% for 91% of its runtime. */
IMPBFFEXPORT int minimizer_reported_total(int nfev, int expected);

//! ChiSurf's bounded Levenberg-Marquardt over free-parameter ports and a
//! node-graph objective.
class IMPBFFEXPORT FitMinimizer {
 public:
  //! Configure the algorithm; everything else is set later.
  /*!
      \param[in] algorithm "leastsq" -- MINPACK's `lmdif` with bounds. The only
                 algorithm today; the name is taken now so that adding one
                 later is not an API change.
  */
  explicit FitMinimizer(const std::string& algorithm = "leastsq");
  ~FitMinimizer();

  // ------------------------------------------------------------ parameters

  //! The free parameters, as the ports the trial vector is written into.
  /*!
      Values start from the ports' current values and bounds from the ports
      that enforce them (`GraphPort::get_is_bounded`); a port without enforcement
      is unbounded in that direction. A fixed port cannot be optimised and
      is refused here.
  */
  void set_parameter_ports(
      const std::vector<std::shared_ptr<GraphPort> >& parameters);
  std::vector<std::shared_ptr<GraphPort> > get_parameter_ports() const;
  std::vector<std::string> get_parameter_names() const;

  //! The starting point. Defaults to the ports' current values.
  void set_initial_values(const std::vector<double>& values);
  std::vector<double> get_initial_values() const;

  //! Bounds, overriding whatever the ports carry.
  /*! Non-finite entries mean "no constraint in that direction", which is
      chisurf's `_is_unbounded` -- `None`, `+/-inf` and `nan` alike. */
  void set_bounds(const std::vector<double>& lower,
                  const std::vector<double>& upper);
  std::vector<double> get_lower_bounds() const;
  std::vector<double> get_upper_bounds() const;

  // ------------------------------------------------------------- objective

  //! The objective whose residuals are minimised.
  /*!
      \param[in] objective a `FitChiSquared`, a `FitJointChiSquared`, or a
                 Python `FitObjective` subclass wrapping a model bff cannot
                 represent

      The optimiser writes the trial vector into the parameter ports, calls
      `GraphNode::update()`, and reads the objective's residuals. Nothing else
      crosses.
  */
  void set_objective(std::shared_ptr<FitObjective> objective);
  std::shared_ptr<FitObjective> get_objective() const;
  //! Whether there is something to minimise: an objective or a function.
  bool has_objective() const;

  //! Minimise a residual function instead of a graph objective.
  /*!
      The scipy-shaped entry point: with a function there are no parameter
      ports, so the free vector is sized by `set_initial_values()` and bounded
      by `set_bounds()`. Setting a function drops any objective and ports,
      and setting an objective drops the function -- the minimiser evaluates
      exactly one of them.
  */
  void set_residual_function(FitResidualFunction* function);
  FitResidualFunction* get_residual_function() const;

  //! Where progress is reported and cancellation is asked for.
  /*! Null (the default) means neither. */
  void set_observer(FitMinimizerObserver* observer);
  FitMinimizerObserver* get_observer() const;
  //! Stop reporting; equivalent to `set_observer(nullptr)` from Python,
  //! where a null pointer is awkward to spell.
  void clear_observer();

  // --------------------------------------------------------------- options

  void set_algorithm(const std::string& algorithm);
  const std::string& get_algorithm() const;

  //! Relative error desired in the sum of squares. chisurf: 1.49012e-8.
  void set_ftol(double v);
  double get_ftol() const;
  //! Relative error desired in the approximate solution. chisurf: 1.49012e-8.
  void set_xtol(double v);
  double get_xtol() const;
  //! Orthogonality desired between the residuals and the Jacobian columns.
  void set_gtol(double v);
  double get_gtol() const;
  //! Hard limit on residual evaluations; 0 means `200 * (n + 1)`.
  void set_maxfev(int v);
  int get_maxfev() const;
  //! Step length for the forward-difference Jacobian; 0 means machine eps.
  void set_epsfcn(double v);
  double get_epsfcn() const;
  //! Initial step bound, `factor * ||diag * x||`. In (0.1, 100]; chisurf: 100.
  /*! With bounds a value above 1 counts as 1. */
  void set_factor(double v);
  double get_factor() const;
  //! Per-variable scale factors; empty means MINPACK's internal scaling.
  void set_diag(const std::vector<double>& diag);
  std::vector<double> get_diag() const;

  // ------------------------------------------------------------------- run

  //! Minimise, and return the status.
  /*!
      | status | meaning |
      |---|---|
      | 1, 2, 3, 4 | converged (`ftol`, `xtol`, both, `gtol`) |
      | 5 | `maxfev` reached; the fit was still under way |
      | 6, 7, 8 | a tolerance is too small to make further progress |
      | 9 | stopped, but not at an optimum |
      | 0 | improper input |
      | -1 | the observer cancelled |

      All but 9 and -1 are MINPACK's `info`. MINPACK calls a fit converged when
      its last step was small. That is also the case when the trust region has
      collapsed on the way. When get_relative_offset() is then above 0.1, the
      fit goes on once from there with the smallest difference step, whatever
      `epsfcn` is. A difference step across a kink of the model gives the slope
      of the wrong side; a kink is, for instance, the shift of a sampled
      instrument response at a whole channel. 9 stands in place of 1, 2 and 3
      when the offset is above 0.1 after that. get_message() says it in words.

      A start outside the bounds is moved onto them.

      The parameter ports are left holding the solution, and the objective
      graph is left evaluated there -- so a caller reads the fitted model
      curve off the graph without evaluating anything again.
  */
  int run();

  //! Reset the results, keeping the configuration.
  void reset();

  //! Score many candidate parameter vectors in one crossing of the boundary.
  /*!
      \param[in] in_candidates the candidates, row-major `n_rows x n_cols`
      \param[in] n_rows how many candidates
      \param[in] n_cols must equal the number of free parameters
      \param[out] out_view `n_rows` objective values, allocated here
      \param[out] n_out_view how many, i.e. \p n_rows

      The objective is the sum of the squared residuals -- the same number
      `get_chi2()` reports -- and a NaN becomes `+inf`, so a sampler rejects
      the candidate rather than propagating the NaN into a posterior. That is
      `FitChiSquared`'s convention and `FitJointChiSquared`'s.

      **Why this exists.** A chi-square surface, a support-plane interval, a
      population sampler and a random restart all ask the same question of a
      few hundred to a few million points, and asked one at a time each point
      pays a boundary crossing for arithmetic that is often shorter than the
      crossing. This walks the candidates in C++ and hands back one array.
      The graph is evaluated exactly as `run()` evaluates it, so the numbers
      are the optimiser's own, not a second implementation of them.

      **Not parallel, and it cannot be.** The candidates are independent but
      the graph is not: they are scored by writing the shared parameter ports,
      so two threads would race over one set of ports. Parallelism here needs
      a graph per thread, which is a different feature (a `GraphNode` deep copy)
      and not this one.

      The parameter ports are restored to what they held on entry, and the
      graph is left evaluated at those values -- scoring a surface must not
      quietly move the fit somebody is holding.
   */
  void compute_objective_batch(double* in_candidates, int n_rows, int n_cols,
                               double** out_view, int* n_out_view);

  // --------------------------------------------------------------- results

  //! The solution.
  std::vector<double> get_x() const;
  //! Residuals at the solution.
  std::vector<double> get_residuals() const;
  //! Sum of squared residuals at the solution.
  double get_chi2() const;
  //! `chi2 / (n_residuals - n_free - 1)`, chisurf's reduced chi-square.
  double get_chi2r() const;
  //! Residual evaluations used.
  int get_number_of_evaluations() const;
  //! What the last run() returned.
  int get_status() const;
  //! Which parameters ended on a bound: -1 lower, 1 upper, 0 neither.
  /*! One entry per parameter, scipy's `active_mask`. The value of such a
      parameter is the bound itself, so the comparison is exact. A fit whose
      optimum is on a bound says that the data or the model want a value the
      bounds do not allow. */
  std::vector<int> get_active_bounds() const;
  //! The same for a reader: "r0 at its upper bound 0.4, ...", or empty.
  std::string describe_active_bounds() const;
  //! How far from an optimum the last run stopped, in units of the uncertainty.
  /*!
      The relative offset of Bates and Watts (1981), Technometrics 23, 179-183:

          sqrt( (gain / n) / ((chi2 - gain) / (m - n)) )

      with `gain` the reduction of chi-square that the linear model at the last
      Jacobian still promises within the bounds, `m` residuals and `n`
      parameters not held on a bound. At 1 the answer is about one joint
      standard deviation of the parameters from the optimum. The step it looks
      at is at most a tenth of the scaled size of the parameters. 0 when there
      is nothing left to gain, for status 4, and when the step would change the
      residuals by less than a millionth of the model: data without noise are
      fitted down to the rounding.
  */
  double get_relative_offset() const;
  //! Whether the last run stopped because the observer said to.
  bool get_cancelled() const;
  //! What the last status means, in words.
  std::string get_message() const;

  //! Parameter covariance at the solution, `n x n` row-major.
  /*!
      `(J^T J)^-1`, built by MINPACK's `covar` from the `R` the optimiser
      already computed -- no second Jacobian.

      It is over the parameters inside their bounds. A parameter that ended
      **on a bound** has NaN in its row and column: chi-square has no minimum in
      it, so its curvature there is no uncertainty, and zero would claim that it
      is known exactly. The others are conditional on it, as if it were fixed at
      the bound. See get_active_bounds(). A parameter the residuals do not
      respond to, such as the lifetime of a species without amplitude, has NaN
      as well.

      This is the covariance of a *weighted* least-squares problem, so it is
      the parameter covariance only when the weights are real standard
      deviations. It must be scaled by the residual variance when they are
      not -- the defect okf/log.md 2026-09-01 (7) records, where unweighted
      data reported error bars 22x too large.

      Empty when the run did not converge, or when `R` is singular.
  */
  std::vector<double> get_covariance() const;

  //! Parameter standard errors: the square roots of the covariance diagonal.
  /*! NaN where get_covariance() has NaN; empty when there is no covariance. */
  std::vector<double> get_errors() const;

  //! The covariance differenced afresh at the solution, over the graph.
  /*!
      `get_covariance()` is free but not always usable: `lmdif` differences
      at a step **relative to the parameter** (`h_j = sqrt(epsfcn)|x_j|`), so
      a parameter that converged near zero is differenced at a step near
      zero, its Jacobian column is round-off, and `covar` reports an enormous
      variance for it. That is what a relative step means and it is not a
      defect -- scipy's `leastsqbound` reports the same thing for the same
      fit -- but it makes the matrix unusable for every real TCSPC model,
      whose free vector runs from a scatter fraction of 1e-5 to a lifetime of
      3.15.

      chisurf's answer was to rebuild the Jacobian in numpy, which costs
      `p + 1` trips through `Model.update_model()` and was **32% of a TCSPC
      fit** -- the largest thing still pulling a fit that optimises entirely
      in C++ back across the boundary. This does the same arithmetic here,
      where the graph and the data already are.

      **The step rule is chisurf's `approx_grad`, deliberately, and not
      `lmdif`'s.** `h_j = epsilon * max(|x_j|, floor)`, rounded to an exactly
      representable difference (`(x + h) - x`) so the divisor is the step the
      model actually saw. The floor is what makes it resolve: a parameter at
      1e-5 is differenced at `epsilon`, not at `epsilon * 1e-5`. The
      optimiser's `epsfcn` is *not* reused and must not be -- it is tuned for
      convergence (chisurf's 1e-6 is worth 23 more converged fits in 88) and
      this is tuned for resolution. Two different jobs, two different steps.

      Columns whose partial derivative is identically zero are **dropped**
      rather than inverted, which `get_covariance_parameters()` then reports.
      A zero column is legitimate: chisurf's `E_FRET` is a free parameter
      whose value comes from a callable, so nothing the optimiser writes
      moves it and the graph gives it a deliberately dangling port. Inverting
      a singular `alpha` instead would hand every FRET fit garbage error
      bars. A parameter that ended on a bound is left out as well, for the
      reason given at get_covariance().

      \warning Parameters that the data determine only together get errors that
      are far too small. The matrix is inverted with a pseudo-inverse, which
      leaves out a direction that the data say nothing about, and leaving it out
      means "known exactly". If only the sum of two amplitudes is determined,
      both get finite errors, as if their difference was known. Hold one of them,
      or look at the singular values of compute_jacobian(): a value near zero is
      such a direction.

      At an upper bound the difference is taken inwards.

      \param[in] epsilon relative step; 0 means `sqrt(machine eps)`, which is
                 chisurf's `FINITE_DIFFERENCE_STEP`
      \param[in] floor absolute floor on the step scale; 0 means 1.0, which
                 is `approx_grad`'s `max(|x|, 1)`
      \return the covariance of the kept parameters, `k x k` row-major. Empty
              before `run()`, or when no parameter moves the objective.

      Costs `p + 1` evaluations of the objective: one per parameter, plus one
      that puts the ports back where the solution left them.
  */
  std::vector<double> compute_covariance(double epsilon = 0.0,
                                         double floor = 0.0);

  //! The same covariance, at a parameter vector of the caller's choosing.
  /*!
      compute_covariance() reads the solution and reuses the residuals the
      optimiser left behind; this one takes the point and evaluates `f0`
      itself, so it works without a fit having been run. That is what
      chisurf's `covariance_matrix(fit, model=...)` is -- the curvature at
      wherever the model currently sits, asked for by a posterior view, an
      error-propagation onto a derived quantity, or a sampler looking for a
      preconditioner.

      A parameter on a bound stays in: at a point that is no fitted optimum
      the bound says nothing about it.

      Costs `p + 2` evaluations rather than `p + 1`: `f0` cannot be assumed.
  */
  std::vector<double> compute_covariance_at(const std::vector<double>& x,
                                            double epsilon = 0.0,
                                            double floor = 0.0);

  //! The forward-difference Jacobian at `x`, `n x m` row-major.
  /*!
      chisurf's `approx_grad`, in C++ and over the graph: one row per
      parameter, one column per residual, at the same step rule
      compute_covariance() uses. Rows are **not** dropped here -- a parameter
      that does not move the objective gets a row of zeros, which is what
      `approx_grad` returns and what its callers filter on.

      Costs `p + 2` evaluations.
  */
  std::vector<double> compute_jacobian(const std::vector<double>& x,
                                       double epsilon = 0.0,
                                       double floor = 0.0);

  //! Which parameters the last compute_covariance() kept, in order.
  /*! Indices into the parameter list. Shorter than it when a parameter does
      not move the objective or ended on a bound; see compute_covariance(). */
  std::vector<int> get_covariance_parameters() const;

  //! A summary: algorithm, parameters, status, chi-square, bounds reached.
  std::string describe() const;

  //! Evaluate the objective at a parameter vector.
  /*!
      Writes the parameter ports, updates the graph and returns the residual
      port -- one crossing, whatever the graph behind it costs. Public
      because the covariance is *not* the optimiser's business: a routine
      that differences the objective at its own step rule is written on top
      of this without touching `lmdif` or `epsfcn`, which is what
      compute_covariance() is. It is also the honest way for a test to ask
      "what does the graph say here?" without going through a fit.

      Unlike the loop inside run(), this does not count the evaluation and
      does not report it to the observer -- a progress bar measures the
      minimisation, not everything that ever touched the objective.
  */
  std::vector<double> evaluate_external(const std::vector<double>& xe);

 private:
  //! `epsilon = 0 -> sqrt(machine eps)`, `floor = 0 -> 1.0`, in one place.
  static void covariance_defaults(double* epsilon, double* floor);
  //! The forward-difference loop, given `f0`; restores the ports at the end.
  std::vector<double> jacobian_impl(const std::vector<double>& x,
                                    const std::vector<double>& f0,
                                    double epsilon, double floor);
  //! `pinvh(J J')` over the rows that are not identically zero.
  /*! Leaves out the parameters with an entry in `at_bound`, too, and sets
      covariance_parameters_ to the rows it kept. */
  std::vector<double> covariance_from_jacobian(const std::vector<double>& jac,
                                               std::size_t m,
                                               const std::vector<int>& at_bound);
  //! Evaluate at a trial vector, counting it and reporting it.
  bool evaluate_counted(const std::vector<double>& x,
                        std::vector<double>* fvec);
  void validate() const;
  void configure_from_ports();

  int lmdif(const std::vector<double>& lower, const std::vector<double>& upper,
            double epsfcn, std::vector<double>* x, std::vector<double>* fvec);
  std::vector<double> covariance_from_r() const;

  std::string algorithm_ = "leastsq";

  std::vector<std::shared_ptr<GraphPort> > parameters_;
  std::shared_ptr<FitObjective> objective_;
  //! Owned, because it outlives the call that set it: a Python observer
  //! held only by a raw pointer would be collected between iterations.
  IMP::Pointer<FitMinimizerObserver> observer_;
  //! The function-shaped objective, when there is no graph.
  IMP::Pointer<FitResidualFunction> residual_function_;

  std::vector<double> initial_values_;
  std::vector<double> lower_;
  std::vector<double> upper_;
  std::vector<double> diag_;
  unsigned int ndim_ = 0;

  double ftol_ = 1.49012e-8;
  double xtol_ = 1.49012e-8;
  double gtol_ = 0.0;
  double epsfcn_ = 0.0;
  double factor_ = 100.0;
  int maxfev_ = 0;

  std::vector<double> x_;
  std::vector<double> fvec_;
  //! The final `R` over the parameters in `free_`, column-major.
  std::vector<double> r_;
  //! The parameters the last Jacobian was factorised over: those not held.
  std::vector<int> free_;
  //! `covar`'s column permutation, 0-based (MINPACK's `ipvt` less one).
  std::vector<int> ipvt_;
  double relative_offset_ = 0.0;
  std::vector<double> covariance_;
  //! Which parameters the last compute_covariance() kept.
  std::vector<int> covariance_parameters_;
  double chi2_ = 0.0;
  int n_evaluations_ = 0;
  int expected_evaluations_ = 1;
  int status_ = 0;
  bool cancelled_ = false;
};

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_FITMINIMIZER_H
