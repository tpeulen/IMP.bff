/**
 *  \file IMP/bff/fit/InferenceFitting.h
 *  \brief One generic fit of an evaluable factor graph: the mode and its Laplace evidence (PRD-155).
 *
 *
 *  The graph (InferenceFactorGraph with an InferenceFactorScore on every
 *  factor) is the log posterior: the sum of its factors. This finds its mode by
 *  damped Newton steps on the summed gradient and information -- Fisher scoring
 *  when the factors give expected information -- with a line search on the log
 *  posterior itself (`DampedNewton`, the stepper `bayesian_decay_fit_node` uses),
 *  and reports the Laplace approximation of the evidence at the mode,
 *  `log p(y, theta*) + d/2 log 2 pi - 1/2 log det I`.
 *
 *  Nothing here knows a model: the same call fits a Bayesian decay analysis, a
 *  global fit of several datasets, or a two-factor toy, and the log posterior
 *  comes back split by factor and by kind (likelihood, prior, hyper).
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_INFERENCEFITTING_H
#define IMPBFF_INFERENCEFITTING_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/fit/InferenceFactorGraph.h>
#include <IMP/bff/fit/InferenceReduction.h>

#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! What `inference_fitting` found.
struct IMPBFFEXPORT InferenceFit {
  std::vector<double> theta;          //!< the mode
  InferenceScore at_mode;        //!< the log posterior there, by factor and kind, with gradient and information
  bool converged = false;             //!< the Newton decrement fell below the tolerance
  int iterations = 0;
  double decrement = 0.0;             //!< the last accepted step's `grad . step`
  int n_gradient_fallback = 0;        //!< steps the stepper had to take along the gradient
  double laplace_evidence = 0.0;      //!< log evidence of the Laplace approximation at the mode
  bool laplace_ok = false;            //!< the information was positive definite there
  //! the variables held at their `theta0` values (`fixed`); the steps and the evidence ran over the rest
  std::vector<std::string> fixed;
  //! `linked[k]` took the value of `linked_to[k]` (one fitted coordinate; InferenceReduction.h)
  std::vector<std::string> linked, linked_to;
  //! why the fit stopped: "tolerance" (the decrement fell below the requested tolerance),
  //! "no_accepted_step" (the stepper found no improving step) or "max_iterations".
  /*! `converged` is also true for "no_accepted_step" and "max_iterations" when the last accepted
      decrement was below 1e-3 -- the rule `bayesian_decay_fit_node` used and the stored results
      were made with. That is a weaker statement than the requested tolerance: use
      `converged_at_tolerance` and this field to tell them apart. */
  std::string stop_reason;
  //! the decrement fell below the requested tolerance (`stop_reason == "tolerance"`)
  bool converged_at_tolerance = false;
};

//! Fit the mode of an evaluable graph from `theta0`.
/*! Stops when the decrement is below `tolerance` (then `converged`), when a step
    is not accepted (converged if the last decrement was below 1e-3, as
    `bayesian_decay_fit_node` decides), or after `max_iterations`.

    `fixed` names variables held at their `theta0` values (PRD-156 D1). The steps and
    the Laplace evidence then run over the free coordinates only, so with a
    hyperparameter held (e.g. the P-spline weight `log10_lam`) `laplace_evidence` is
    log p(y | hyperparameter) -- what a user's hyperparameter loop weights by.
    `at_mode` keeps the full gradient and information. With `fixed` empty the result is
    the one of a fit without the argument, bit for bit.
    \throws std::domain_error if the graph is not evaluable
    `linked[k]` takes the value of `linked_to[k]` throughout: one fitted coordinate,
    its gradient and information summed over the linked positions (the chain rule; exact). A
    follower starts at its leader's value, whatever `theta0` holds for it (InferenceReduction.h).

    \throws std::invalid_argument for an unknown variable in `fixed`, if nothing is free, or for a
    link inference_reduction refuses */
IMPBFFEXPORT InferenceFit inference_fitting(const InferenceFactorGraph& graph,
                                                  const std::vector<double>& theta0,
                                                  int max_iterations = 300,
                                                  double tolerance = 1e-6,
                                                  double line_search_below = 1.0,
                                                  const std::vector<std::string>& fixed =
                                                      std::vector<std::string>(),
                                                  const std::vector<std::string>& linked =
                                                      std::vector<std::string>(),
                                                  const std::vector<std::string>& linked_to =
                                                      std::vector<std::string>());

IMPBFF_END_NAMESPACE

#endif /* IMPBFF_INFERENCEFITTING_H */
