/**\file InferenceFitting.cpp
 * One generic fit of an evaluable factor graph.
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/fit/InferenceFitting.h>
#include <IMP/bff/fit/Optimization.h>
#include <IMP/bff/bayesian/BayesianLaplace.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

IMPBFF_BEGIN_NAMESPACE

//: in this file (not its own) so every caller that compiles InferenceFitting.cpp has it
InferenceReduction inference_reduction(const InferenceFactorGraph& graph, const std::vector<std::string>& fixed,
                                       const std::vector<std::string>& linked,
                                       const std::vector<std::string>& linked_to) {
  if (linked.size() != linked_to.size())
    throw std::invalid_argument("inference: linked and linked_to differ in length");
  const std::size_t dim = graph.get_parameter_dimension();
  auto where = [&](const std::string& key, const char* role) {
    const int at = graph.index_of(key);
    if (at < 0) throw std::invalid_argument(std::string("inference: no variable '") + key + "' to " + role);
    return std::make_pair(at, std::max(1, graph.get_variable_size(key)));
  };
  std::vector<char> held(dim, 0);
  for (const std::string& key : fixed) {
    const auto v = where(key, "hold fixed");
    for (int k = 0; k < v.second; ++k) held[std::size_t(v.first + k)] = 1;
  }
  std::vector<int> leader_of(dim, -1);
  std::vector<std::string> followers;
  for (std::size_t l = 0; l < linked.size(); ++l) {
    const std::string &f = linked[l], &to = linked_to[l];
    if (f == to) throw std::invalid_argument("inference: '" + f + "' is linked to itself");
    if (std::find(followers.begin(), followers.end(), f) != followers.end())
      throw std::invalid_argument("inference: '" + f + "' is linked twice");
    if (std::find(fixed.begin(), fixed.end(), f) != fixed.end())
      throw std::invalid_argument("inference: '" + f + "' is held fixed and linked; unfix it, or hold '" + to + "'");
    followers.push_back(f);
    const auto a = where(f, "link"), b = where(to, "link to");
    if (a.second != b.second)
      throw std::invalid_argument("inference: '" + f + "' and '" + to + "' differ in size");
    for (int k = 0; k < a.second; ++k) leader_of[std::size_t(a.first + k)] = b.first + k;
  }
  for (std::size_t l = 0; l < linked_to.size(); ++l)
    if (std::find(followers.begin(), followers.end(), linked_to[l]) != followers.end())
      throw std::invalid_argument("inference: '" + linked_to[l] + "' is itself linked; link '" + linked[l] +
                                  "' to the variable it follows");
  InferenceReduction R;
  R.dim = dim;
  std::vector<int> group_of(dim, -1);
  for (std::size_t i = 0; i < dim; ++i)
    if (leader_of[i] < 0 && !held[i]) {
      group_of[i] = int(R.groups.size());
      R.groups.push_back({int(i)});
    }
  for (std::size_t i = 0; i < dim; ++i)
    if (leader_of[i] >= 0) {
      R.ties.emplace_back(int(i), leader_of[i]);
      const int g = group_of[std::size_t(leader_of[i])];
      if (g >= 0) R.groups[std::size_t(g)].push_back(int(i));   // a held leader's follower is held too
    }
  if (R.groups.empty()) throw std::invalid_argument("inference_fitting: every coordinate is fixed");
  return R;
}

InferenceFit inference_fitting(const InferenceFactorGraph& graph,
                                     const std::vector<double>& theta0, int max_iterations,
                                     double tolerance, double line_search_below,
                                     const std::vector<std::string>& fixed,
                                     const std::vector<std::string>& linked,
                                     const std::vector<std::string>& linked_to) {
  if (!graph.get_is_evaluable()) {
    throw std::domain_error("inference_fitting: every factor needs a score");
  }
  if (max_iterations < 1 || !(tolerance > 0.0)) {
    throw std::invalid_argument("inference_fitting: max_iterations >= 1 and tolerance > 0");
  }
  const std::size_t dim = graph.get_parameter_dimension();
  if (theta0.size() != dim) {
    throw std::invalid_argument("inference_fitting: theta0 has " + std::to_string(theta0.size()) +
                                " values, the graph " + std::to_string(dim));
  }
  //: the fitted coordinates: free variables, each with the variables linked to it (theta = P x);
  //: with nothing linked P selects the free positions in theta order, so the arithmetic below is
  //: the one of the fixed mask alone (copies in the same order change no number)
  const InferenceReduction P = inference_reduction(graph, fixed, linked, linked_to);
  const std::size_t nf = P.size();
  std::vector<double> th = theta0;
  P.tie(th);                                    //: a follower starts at its leader's value
  InferenceFit R;
  R.fixed = fixed;
  R.linked = linked;
  R.linked_to = linked_to;
  R.decrement = std::nan("");
  InferenceScore pt = graph.eval(th, true);
  std::vector<double> x(nf), g(nf), A(nf * nf);
  auto reduce = [&]() {
    x = P.gather(th);
    g = P.reduce_vector(pt.gradient);
    A = P.reduce_matrix(pt.information);
  };
  reduce();
  //: the loop of bayesian_decay_fit_node, on the graph's sums over the free coordinates: A is the
  //: information, g the gradient of the log posterior, the objective minus the log posterior
  std::vector<double> trial = th;
  auto objective = [&](const double* t) {
    P.scatter(t, trial);
    return -graph.eval(trial, false).log_density;
  };
  DampedNewton<decltype(objective)> stepper;
  stepper.line_search_below = line_search_below;
  int it = 0;
  for (; it < max_iterations; ++it) {
    const OptimizationStepResult r =
        stepper.step(A.data(), g.data(), nf, -pt.log_density, x.data(), objective);
    if (!r.accepted) {
      R.converged = std::isfinite(R.decrement) && R.decrement < 1e-3;
      R.stop_reason = "no_accepted_step";
      break;
    }
    R.n_gradient_fallback += r.gradient_fallback ? 1 : 0;
    R.decrement = r.decrement;
    P.scatter(x.data(), th);
    pt = graph.eval(th, true);
    reduce();
    if (R.decrement < tolerance) {
      R.converged = R.converged_at_tolerance = true;
      R.stop_reason = "tolerance";
      ++it;
      break;
    }
  }
  if (R.stop_reason.empty()) R.stop_reason = "max_iterations";
  if (!R.converged && std::isfinite(R.decrement) && R.decrement < 1e-3) R.converged = true;
  R.iterations = it;
  double ev = 0.0;
  R.laplace_ok = bayesian_laplace_log_evidence(pt.log_density, A.data(), nf, &ev);
  R.laplace_evidence = R.laplace_ok ? ev : -std::numeric_limits<double>::infinity();
  R.theta = th;
  R.at_mode = pt;
  return R;
}

IMPBFF_END_NAMESPACE
