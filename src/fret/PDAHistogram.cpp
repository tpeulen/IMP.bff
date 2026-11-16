/**\file PDAHistogram.cpp
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/fret/PDAHistogram.h>
#include <IMP/bff/internal/NodeConfig.h>

#if IMP_BFF_HAS_TTTRLIB
#include <tttrlib/Pda.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

IMPBFF_BEGIN_NAMESPACE

namespace {

//! The scalar ports, in order, with ChiSurf's defaults for an ideal setup.
struct PdaScalarPort {
  const char* key;
  double value;
};
const PdaScalarPort kPdaScalarPorts[] = {
    {"forster_radius", 52.0}, {"x_donly", 0.0},
    {"background_ch1", 0.0},  {"background_ch2", 0.0},
    {"gG", 1.0},  {"gR", 1.0},  {"cGD", 1.0},  {"cGA", 0.0},
    {"cRD", 0.0}, {"cRA", 1.0}, {"QYD", 1.0},  {"QYA", 1.0},
    {"ExDG", 1.0}, {"ExAG", 0.0}};
enum {
  P_R0 = 0, P_XD0, P_BG1, P_BG2, P_GG, P_GR, P_CGD, P_CGA, P_CRD, P_CRA,
  P_QYD, P_QYA, P_EXDG, P_EXAG, P_COUNT
};

//! The channel-1 probability of a species, ChiSurf's pdagauss arithmetic.
double channel1_probability(double s_d, double s_a, const double* v) {
  const double s_dq = v[P_QYD] * s_d;
  const double s_aq = v[P_QYA] * s_a;
  const double g = v[P_GG] * (v[P_CGD] * s_dq + v[P_CGA] * s_aq);
  const double r = v[P_GR] * (v[P_CRD] * s_dq + v[P_CRA] * s_aq);
  const double total = g + r;
  return total > 0.0 ? g / total : 0.5;
}

}  // namespace

#if IMP_BFF_HAS_TTTRLIB
namespace {
//! A projection of an (S1, S2) cell onto the fitted axis, called by TTTRLib.
class PdaProjection : public PdaCallback {
 public:
  explicit PdaProjection(int kind) : kind_(kind) {}
  double run(double ch1, double ch2) override {
    switch (kind_) {
      case 1: return ch2 / std::max(1.0, ch1 + ch2);
      case 2: return ch2 / std::max(1.0, ch1);
      default: return ch1 / std::max(1.0, ch1 + ch2);
    }
  }
 private:
  int kind_;
};
}  // namespace
struct PDAHistogram::Engine {
  Pda pda;
  int projection_kind = -1;
};
#else
struct PDAHistogram::Engine {};
#endif

PDAHistogram::PDAHistogram(const std::string& name) : GraphNode(name) {}
PDAHistogram::~PDAHistogram() {}

bool PDAHistogram::get_available() {
#if IMP_BFF_HAS_TTTRLIB
  return true;
#else
  return false;
#endif
}

void PDAHistogram::build_ports() {
  if (distance_port_ != nullptr) return;
  std::shared_ptr<GraphPort> distances(
      new GraphPort(std::vector<double>{1.0, 52.0}));
  distances->set_sanitize(false);
  add_input_port(distance_port_key(), distances);
  distance_port_ = distances.get();
  scalar_ports_.clear();
  for (const PdaScalarPort& p : kPdaScalarPorts) {
    std::shared_ptr<GraphPort> port(new GraphPort(p.value));
    add_input_port(p.key, port);
    scalar_ports_.push_back(port.get());
  }
  set_valid(false);
}

void PDAHistogram::set_photon_numbers(const std::vector<double>& p_n) {
  if (p_n.size() < 2) {
    throw std::domain_error("PDAHistogram '" + get_name() +
                            "': P(N) needs at least N = 0 and N = 1");
  }
  p_n_ = p_n;
  set_valid(false);
}

void PDAHistogram::set_data_total(double total) {
  data_total_ = total;
  set_valid(false);
}

void PDAHistogram::set_projection(const std::string& projection) {
  if (projection != "ch1_fraction" && projection != "ch2_fraction" &&
      projection != "ch2_over_ch1" && projection != "s1s2") {
    throw std::domain_error(
        "PDAHistogram '" + get_name() + "': projection '" + projection +
        "' is none of ch1_fraction, ch2_fraction, ch2_over_ch1, s1s2");
  }
  projection_ = projection;
  set_valid(false);
}

void PDAHistogram::set_binning(int n_bins, double x_min, double x_max,
                               bool log_x) {
  if (n_bins < 2 || !(x_max > x_min) || (log_x && !(x_min > 0.0))) {
    throw std::domain_error("PDAHistogram '" + get_name() +
                            "': the binning needs n_bins >= 2 and x_max > "
                            "x_min (> 0 on a log axis)");
  }
  n_bins_ = n_bins;
  x_min_ = x_min;
  x_max_ = x_max;
  log_x_ = log_x;
  set_valid(false);
}

void PDAHistogram::set_n_min(int n_min) {
  n_min_ = std::max(0, n_min);
  set_valid(false);
}

void PDAHistogram::set_skip_zero_photon(bool skip) {
  skip_zero_photon_ = skip;
  set_valid(false);
}

std::vector<double> PDAHistogram::get_histogram_axis() const {
  std::vector<double> x;
  if (projection_ == "s1s2") return x;
  const double width = log_x_
      ? (std::log(x_max_) - std::log(x_min_)) / (n_bins_ - 1.0)
      : (x_max_ - x_min_) / (n_bins_ - 1.0);
  for (int b = 0; b < n_bins_; ++b) {
    x.push_back(log_x_ ? std::exp(std::log(x_min_) + width * b)
                       : x_min_ + width * b);
  }
  return x;
}

void PDAHistogram::evaluate() {
  if (distance_port_ == nullptr) {
    throw std::domain_error("PDAHistogram '" + get_name() +
                            "' has no ports; call build_ports() first");
  }
#if !IMP_BFF_HAS_TTTRLIB
  throw std::domain_error("PDAHistogram needs a bff build linked with TTTRLib");
#else
  if (p_n_.empty()) {
    throw std::domain_error("PDAHistogram '" + get_name() +
                            "' has no photon-number distribution; bind "
                            "'photon_numbers'");
  }
  const std::shared_ptr<GraphPort> in = get_input_port(distance_port_key());
  const std::vector<double>& distribution = in->get_values_ref();
  if (distribution.size() < 2 || distribution.size() % 2 != 0) {
    throw std::domain_error("PDAHistogram '" + get_name() +
                            "': the distance distribution is interleaved "
                            "(p, r) and has an odd or empty length");
  }
  double v[P_COUNT];
  for (int k = 0; k < P_COUNT; ++k) {
    v[k] = get_input_port(kPdaScalarPorts[k].key)->get_value();
  }
  const double r0 = v[P_R0];
  if (!(r0 > 0.0)) {
    throw std::domain_error("PDAHistogram '" + get_name() +
                            "': forster_radius is not positive");
  }
  const double x_d0 = std::min(1.0, std::max(0.0, v[P_XD0]));

  // The species: donor-only first, then one per distance -- the layout of
  // ChiSurf's probability spectrum, so the two engines see the same input.
  const std::size_t n = distribution.size() / 2;
  double total = 0.0;
  for (std::size_t i = 0; i < n; ++i) total += distribution[2 * i];
  species_.assign(2 * (n + 1), 0.0);
  species_[0] = x_d0;
  species_[1] = channel1_probability(v[P_EXDG], 0.0, v);
  const double eps = 1e-12;
  for (std::size_t i = 0; i < n; ++i) {
    const double r = distribution[2 * i + 1];
    double e = 1.0 / (1.0 + std::pow(r / r0, 6.0));
    e = std::min(1.0 - eps, std::max(eps, e));
    species_[2 * (i + 1)] =
        total > 0.0 ? (1.0 - x_d0) * distribution[2 * i] / total : 0.0;
    species_[2 * (i + 1) + 1] = channel1_probability(
        v[P_EXDG] * (1.0 - e), v[P_EXDG] * e + v[P_EXAG], v);
  }

  if (!engine_) engine_.reset(new Engine());
  Pda& pda = engine_->pda;
  const int n_max = static_cast<int>(p_n_.size()) - 1;
  if (static_cast<int>(pda.get_max_number_of_photons()) != n_max) {
    pda.set_max_number_of_photons(static_cast<unsigned int>(n_max));
  }
  pda.setPF(p_n_.data(), static_cast<int>(p_n_.size()));
  pda.set_ch1_background(v[P_BG1]);
  pda.set_ch2_background(v[P_BG2]);
  pda.set_probability_spectrum_ch1(species_.data(),
                                   static_cast<int>(species_.size()));
  pda.evaluate();
  {
    double* m = nullptr;
    int d1 = 0, d2 = 0;
    pda.get_S1S2_matrix(&m, &d1, &d2);
    s1s2_.assign(m, m + static_cast<std::size_t>(d1) * d2);
    std::free(m);
  }

  if (projection_ == "s1s2") {
    histogram_ = s1s2_;
  } else {
    const int kind = projection_ == "ch2_fraction" ? 1
                     : projection_ == "ch2_over_ch1" ? 2 : 0;
    if (engine_->projection_kind != kind) {
      pda.set_callback(new PdaProjection(kind));
      engine_->projection_kind = kind;
    }
    double* hx = nullptr;
    double* hy = nullptr;
    int nx = 0, ny = 0;
    pda.get_1dhistogram(&hx, &nx, &hy, &ny, x_max_, x_min_, n_bins_, log_x_,
                        std::vector<double>(), n_min_, skip_zero_photon_);
    histogram_.assign(hy, hy + ny);
    std::free(hx);
    std::free(hy);
  }
  if (data_total_ > 0.0) {
    double model_total = 0.0;
    for (double h : histogram_) model_total += h;
    if (model_total > 0.0) {
      const double scale = data_total_ / model_total;
      for (double& h : histogram_) h *= scale;
    }
  }
  const std::shared_ptr<GraphPort> out = get_output_port(get_name());
  if (out) {
    out->set_sanitize(false);
    out->set_value_vector(histogram_);
  }
#endif
}

std::string PDAHistogram::get_node_type() const { return "PDAHistogram"; }

void PDAHistogram::configure(const std::string& json_text) {
  internal::NodeConfig config(get_node_type(), json_text);
  if (config.has("projection")) set_projection(config.get_string("projection"));
  int n_bins = n_bins_;
  double x_min = x_min_, x_max = x_max_;
  bool log_x = log_x_;
  if (config.has("n_bins")) n_bins = config.get_int("n_bins");
  if (config.has("x_min")) x_min = config.get_double("x_min");
  if (config.has("x_max")) x_max = config.get_double("x_max");
  if (config.has("log_x")) log_x = config.get_bool("log_x");
  set_binning(n_bins, x_min, x_max, log_x);
  if (config.has("n_min")) set_n_min(config.get_int("n_min"));
  if (config.has("skip_zero_photon")) {
    set_skip_zero_photon(config.get_bool("skip_zero_photon"));
  }
  config.apply_common(*this);
  config.require_all_used();
}

void PDAHistogram::bind_dataset(const std::string& role,
                                const FitDataset& dataset) {
  if (role == "photon_numbers") {
    set_photon_numbers(dataset.get_values());
    return;
  }
  if (role == "data") {
    // Only its total: the misfit is FitChiSquared's, against its own copy.
    double total = 0.0;
    const std::vector<double>& values = dataset.get_values();
    const std::vector<double>& mask = dataset.get_mask();
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (mask.empty() || mask[i] != 0.0) total += values[i];
    }
    set_data_total(total);
    return;
  }
  throw std::domain_error("node type 'PDAHistogram' has no role '" + role +
                          "'; it takes 'photon_numbers' and 'data'");
}

IMPBFF_END_NAMESPACE
