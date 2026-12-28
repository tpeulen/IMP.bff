/**
 *  \file IMP/bff/spectroscopy/AcceptorDensityDecay.h
 *  \brief The donor decay quenched by an acceptor density, as a graph node.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_ACCEPTORDENSITYDECAY_H
#define IMPBFF_ACCEPTORDENSITYDECAY_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/graph/GraphNode.h>

#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! #acceptor_density_channels (FRETAcceptorDensity.h) as a node.
/*!
    Input ports: `lifetime_spectrum` (the donor-only interleaved spectrum),
    scalars `c_over_c0` and `tau0`. Settings (#configure): `dimension` (1, 2, 3),
    `n_points`, `dt`, `period` (0 for single excitation), `folded_periods`
    (default 8). Writes the unconvolved decay, per channel, to the output keyed by
    its name: `n_points` values, or one period of them if that is longer. A
    Convolution node (`causal`, or `cyclic` with a period) convolves it and a
    TCSPCDecay with `curve_from_port` adds the instrument.
    Output ports that are filled where they exist: `transfer_efficiency`
    (#acceptor_density_efficiency) and `from_start`, the same decay for light at the
    start of channel 0, which Convolution takes for the response's first channel.
*/
class IMPBFFEXPORT AcceptorDensityDecay : public GraphNode {
 public:
  explicit AcceptorDensityDecay(const std::string& name = "quenched");

  void evaluate() override;
  std::string get_node_type() const override;
  void configure(const std::string& json_text) override;

 private:
  int dimension_ = 3;
  int n_points_ = 0;
  double dt_ = 1.0;
  double period_ = 0.0;
  int folded_periods_ = 8;
};

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_ACCEPTORDENSITYDECAY_H
