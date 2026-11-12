/**
 *  \file IMP/bff/fit/InferenceReduction.h
 *  \brief Fitted coordinates of a factor graph: held variables and linked variables.
 *
 *  theta = P x, with P the 0/1 matrix copying each fitted coordinate into the theta positions of
 *  its group (a variable and the variables linked to it). Gradient P^T g, information P^T A P.
 *  Held positions belong to no group.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_INFERENCEREDUCTION_H
#define IMPBFF_INFERENCEREDUCTION_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/fit/InferenceFactorGraph.h>

#include <string>
#include <utility>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The fitted coordinates of a graph's theta (see the file's description).
struct IMPBFFEXPORT InferenceReduction {
  std::size_t dim = 0;
  //! per fitted coordinate, its theta positions: the leader's first, then its followers'
  std::vector<std::vector<int>> groups;
  //! every (follower position, leader position) pair, also where the leader is held
  std::vector<std::pair<int, int>> ties;

  std::size_t size() const { return groups.size(); }
  //! x: each group's leader value
  std::vector<double> gather(const std::vector<double>& theta) const {
    std::vector<double> x(groups.size());
    for (std::size_t a = 0; a < groups.size(); ++a) x[a] = theta[std::size_t(groups[a][0])];
    return x;
  }
  //! theta = P x on the fitted positions (held ones untouched)
  void scatter(const double* x, std::vector<double>& theta) const {
    for (std::size_t a = 0; a < groups.size(); ++a)
      for (int i : groups[a]) theta[std::size_t(i)] = x[a];
  }
  //! every follower takes its leader's value (held leaders included)
  void tie(std::vector<double>& theta) const {
    for (const auto& t : ties) theta[std::size_t(t.first)] = theta[std::size_t(t.second)];
  }
  //! P^T v
  std::vector<double> reduce_vector(const std::vector<double>& v) const {
    std::vector<double> out(groups.size(), 0.0);
    for (std::size_t a = 0; a < groups.size(); ++a)
      for (int i : groups[a]) out[a] += v[std::size_t(i)];
    return out;
  }
  //! P^T M P, M dim x dim row-major
  std::vector<double> reduce_matrix(const std::vector<double>& M) const {
    const std::size_t n = groups.size();
    std::vector<double> out(n * n, 0.0);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) {
        double s = 0.0;
        for (int i : groups[a])
          for (int j : groups[b]) s += M[std::size_t(i) * dim + std::size_t(j)];
        out[a * n + b] = s;
      }
    return out;
  }
};

//! The reduction of `graph`'s theta: `fixed` variables held, each `linked[k]` taking the value of
//! `linked_to[k]` (same size; a vector variable element by element).
/*! \throws std::invalid_argument for an unknown variable, linked lists of different lengths, a
    variable linked to itself, to a variable of another size, linked twice, linked to a variable
    that is itself linked (link both to the same one instead), a held variable that is linked
    (unfix it, or hold its leader), or when nothing is left to fit. A follower of a held leader is
    held at the leader's value. */
IMPBFFEXPORT InferenceReduction inference_reduction(const InferenceFactorGraph& graph,
                                                    const std::vector<std::string>& fixed,
                                                    const std::vector<std::string>& linked =
                                                        std::vector<std::string>(),
                                                    const std::vector<std::string>& linked_to =
                                                        std::vector<std::string>());

IMPBFF_END_NAMESPACE

#endif /* IMPBFF_INFERENCEREDUCTION_H */
