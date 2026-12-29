/**
 * \file IMP/bff/fit/ChannelAverage.h
 * \brief An equation of time, averaged over the channels of a decay histogram.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#ifndef IMPBFF_CHANNELAVERAGE_H
#define IMPBFF_CHANNELAVERAGE_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/graph/GraphNode.h>

#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The times at which a decay law has to be known to average it over channels.
/*!
    A histogram channel collects a decay law over its width. For a law that falls
    steeply at t = 0, such as a stretched exponential or transient quenching with
    its sqrt(t), the value at the start of the channel is not that average, and it
    may not exist. The law is evaluated at the times this node writes, and a
    ChannelAverage node with the same settings makes the channels of it.

    Settings (#configure) of both: `n_points` and `dt` (the channels), `period`
    (0, the default: a single excitation) and `folded_periods` (default 8: how many
    earlier pulses are added). Every time is later than 0, the time of the
    excitation. Writes to the output keyed by its own name.

    In a graph this node needs an input to be evaluated: the port `axis`, the
    measured time axis, whose length has to be `n_points`.
*/
class IMPBFFEXPORT ChannelTimes : public GraphNode {
 public:
  explicit ChannelTimes(const std::string& name = "channel_times");

  void set_sampling(int n_points, double dt);
  //! The repetition period, in the unit of `dt`; 0 for a single excitation.
  void set_period(double period);
  void set_folded_periods(int n);

  void evaluate() override;
  std::string get_node_type() const override;
  void configure(const std::string& json_text) override;

 protected:
  void write(const std::vector<double>& values);
  int n_points_ = 0;
  double dt_ = 1.0;
  double period_ = 0.0;
  int folded_periods_ = 8;
};

//! What each channel collects of a decay law, from its values at ChannelTimes.
/*!
    Reads the input port `law` and writes the averages to the output keyed by its
    own name: `n_points` values, with a period also the lags of the light later in the
    period (internal/ChannelQuadrature.h). They are in the unit of the law. A Convolution node (`causal`, or `cyclic` with a
    period) convolves them with the response. Channel k holds the mean over the
    lag k between a response channel and a detection channel, so channel 0 holds
    half of a law that starts at t = 0. For an exponential that is the convolution
    of TCSPCDecay.

    An output port `from_start`, where there is one, gets what each channel collects
    of light that comes at the start of channel 0. A Convolution node takes it for
    the response in its first channel; see there.

    With a period the law is summed over the earlier pulses. A constant term in
    the law is then counted once per pulse; it belongs into the background.
*/
class IMPBFFEXPORT ChannelAverage : public ChannelTimes {
 public:
  explicit ChannelAverage(const std::string& name = "channel_average");
  void evaluate() override;
  std::string get_node_type() const override;
};

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_CHANNELAVERAGE_H
