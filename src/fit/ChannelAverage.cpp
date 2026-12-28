/**
 * \file ChannelAverage.cpp
 * \brief An equation of time, averaged over the channels of a decay histogram.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/fit/ChannelAverage.h>

#include <IMP/bff/graph/GraphPort.h>
#include <IMP/bff/internal/ChannelQuadrature.h>
#include <IMP/bff/internal/NodeConfig.h>

#include <cmath>
#include <sstream>
#include <stdexcept>

IMPBFF_BEGIN_NAMESPACE

ChannelTimes::ChannelTimes(const std::string& name) : GraphNode(name) {}

void ChannelTimes::set_sampling(int n_points, double dt) {
  if (n_points <= 0 || !(dt > 0.0)) {
    throw std::domain_error(get_node_type() +
                            "::set_sampling: a positive number of points and a positive step");
  }
  n_points_ = n_points;
  dt_ = dt;
  set_valid(false);
}

void ChannelTimes::set_period(double period) {
  if (!(period >= 0.0) || !std::isfinite(period)) {
    throw std::domain_error(get_node_type() + "::set_period: a period is not negative");
  }
  period_ = period;
  set_valid(false);
}

void ChannelTimes::set_folded_periods(int n) {
  if (n < 0) {
    throw std::domain_error(get_node_type() + "::set_folded_periods: a number is not negative");
  }
  folded_periods_ = n;
  set_valid(false);
}

void ChannelTimes::write(const std::vector<double>& values) {
  const std::shared_ptr<GraphPort> out = get_output_port(get_name());
  if (!out) {
    throw std::domain_error(get_node_type() + " '" + get_name() +
                            "' writes to the output keyed by its own name, "
                            "which this node does not have");
  }
  // Fit transport: a NaN must reach the misfit rather than be floored.
  out->set_sanitize(false);
  out->set_value_vector(values);
  set_valid(true);
}

void ChannelTimes::evaluate() {
  if (n_points_ <= 0) {
    throw std::domain_error(get_node_type() + " '" + get_name() +
                            "' has no sampling; set n_points and dt");
  }
  const std::shared_ptr<GraphPort> axis = get_input_port("axis");
  if (axis && axis->get_values_ref().size() != static_cast<std::size_t>(n_points_)) {
    std::ostringstream m;
    m << "ChannelTimes '" << get_name() << "': an axis of " << axis->get_values_ref().size()
      << " channels, and n_points is " << n_points_;
    throw std::domain_error(m.str());
  }
  write(internal::ChannelQuadrature(n_points_, dt_, period_, folded_periods_).get_times());
}

std::string ChannelTimes::get_node_type() const { return "ChannelTimes"; }

void ChannelTimes::configure(const std::string& json_text) {
  internal::NodeConfig config(get_node_type(), json_text);
  if (config.has("n_points") || config.has("dt")) {
    set_sampling(config.has("n_points") ? config.get_int("n_points") : n_points_,
                 config.has("dt") ? config.get_double("dt") : dt_);
  }
  if (config.has("period")) set_period(config.get_double("period"));
  if (config.has("folded_periods")) set_folded_periods(config.get_int("folded_periods"));
  config.apply_common(*this);
  config.require_all_used();
}

ChannelAverage::ChannelAverage(const std::string& name) : ChannelTimes(name) {}

void ChannelAverage::evaluate() {
  const std::shared_ptr<GraphPort> law = get_input_port("law");
  if (!law || n_points_ <= 0) {
    throw std::domain_error("ChannelAverage '" + get_name() +
                            "' needs an input 'law' and the settings n_points and dt");
  }
  const internal::ChannelQuadrature channels(n_points_, dt_, period_, folded_periods_);
  const std::vector<double>& values = law->get_values_ref();
  if (values.size() != channels.get_times().size()) {
    std::ostringstream m;
    m << "ChannelAverage '" << get_name() << "': the law has " << values.size()
      << " values and not the " << channels.get_times().size()
      << " of a ChannelTimes node with the same settings";
    throw std::domain_error(m.str());
  }
  const std::shared_ptr<GraphPort> start_port = get_output_port("from_start");
  std::vector<double> out, from_start;
  channels.reduce(values, out, start_port ? &from_start : nullptr);
  if (start_port) {
    start_port->set_sanitize(false);
    start_port->set_value_vector(from_start);
  }
  write(out);
}

std::string ChannelAverage::get_node_type() const { return "ChannelAverage"; }

IMPBFF_END_NAMESPACE
