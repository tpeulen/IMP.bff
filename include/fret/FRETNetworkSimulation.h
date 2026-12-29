/**
 *  \file IMP/bff/fret/FRETNetworkSimulation.h
 *  \brief Photons of a FRET network measurement, simulated from its model.
 *
 *  What FRETNetworkModel scores, generated: a molecule's joint state
 *  `(hidden, donor, acceptor)` walks the measurement's joint generator
 *  (Gillespie); while it holds a state, each channel detects signal photons at
 *  `lambda_c(s) - beta_c` and background at `beta_c`; a signal photon's
 *  microtime bin is drawn from the state's emission table (the per-state
 *  distance distribution mixed in, as the likelihood mixes it), a background
 *  photon's from the channel's background density.
 *
 *  Each molecule is one segment of `duration`. A freely diffusing molecule is
 *  imitated by a Gaussian focus crossing: its signal (not the background) is
 *  thinned by `exp(-2 ((t - duration/2) / w)^2)` with `w = duration / 4`, so
 *  brightness changes within the segment for reasons no state explains --
 *  what the conditional arrival model is for. select_bursts() then cuts
 *  segments the way a burst search does, which puts the burst-selection
 *  bias into simulated data too.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#ifndef IMPBFF_FRET_NETWORK_SIMULATION_H
#define IMPBFF_FRET_NETWORK_SIMULATION_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/fret/FRETNetwork.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! How simulate_fret_measurement() generates photons.
class IMPBFFEXPORT FRETSimulationOptions {
 public:
  //! Molecules, each one segment.
  int n_molecules = 100;
  //! Length of each molecule's segment (macrotime units, the rates' unit).
  double duration = 1.0;
  //! Thin the signal by a Gaussian focus crossing (see the file comment).
  bool focus = false;
  //! Start each molecule from the measurement's start distribution
  //! (FRETMeasurement::get_start), else from the joint stationary one.
  bool product_start = true;
  unsigned int seed = 1;

  IMP_SHOWABLE_INLINE(FRETSimulationOptions,
                      out << "FRETSimulationOptions(" << n_molecules << " x " << duration << ")");
};
IMP_VALUES(FRETSimulationOptions, FRETSimulationOptionsList);

//! Gives simulated photons of one FRET measurement, one segment per molecule.
/*! Each molecule starts in a joint state (hidden, donor, acceptor) drawn
    from the start distribution of the measurement, or from its joint
    stationary distribution when `options.product_start` is false. The state
    then follows the rate matrix of the measurement (Gillespie algorithm) for
    the time `options.duration`. In state \f$ s \f$ channel \f$ c \f$ detects
    signal photons at the rate \f$ \max(\lambda_c(s) - \beta_c, 0) \f$ and
    background photons at the rate \f$ \beta_c \f$, with the detection rate
    \f$ \lambda_c(s) \f$ and the background rate \f$ \beta_c \f$ of the
    instrument. The microtime bin of a signal photon is drawn from the
    emission table of the state less the background part, that of a
    background photon from the background density of the channel. With
    `options.focus` a signal photon at time \f$ t \f$ is kept with the
    probability \f$ \exp(-2 ((t - T/2)/w)^2) \f$, \f$ T \f$ the duration and
    \f$ w = T/4 \f$. Molecule \f$ m \f$ (from 0) has the macrotimes
    \f$ 2 m T \f$ to \f$ 2 m T + T \f$. The same arguments give the same
    photons.

    \param[in] process hidden process (states and their exchange)
    \param[in] measurement measurement with its instrument and labels
    \param[in] options #IMP::bff::FRETSimulationOptions: number of molecules,
               duration (time unit of the rates), focus, start distribution
               and seed
    \return #IMP::bff::FRETPhotonData with macrotimes, channels, microtime
            bins (empty when the instrument has at most one bin) and one
            segment per molecule with at least one photon
    \throw std::invalid_argument (RuntimeError in Python) when `options.n_molecules` is negative or `options.duration` is not positive
*/
IMPBFFEXPORT FRETPhotonData simulate_fret_measurement(const FRETHiddenProcess& process,
                                                      const FRETMeasurement& measurement,
                                                      const FRETSimulationOptions& options);

//! The true joint state at each photon of simulate_fret_measurement().
IMPBFFEXPORT std::vector<int> simulated_fret_states(const FRETHiddenProcess& process,
                                                    const FRETMeasurement& measurement,
                                                    const FRETSimulationOptions& options);

//! Gives the photons with new segments found by an interphoton-time burst search.
/*! A burst is a longest run of photons inside one segment of `data` in
    which every gap between neighbouring photons is at most `max_gap`. A
    burst is kept when it has at least `min_photons` photons. The photon
    arrays are copied unchanged; photons outside every burst stay in the
    arrays and belong to no segment.

    \param[in] data photons with segments; bursts never cross a segment limit
    \param[in] max_gap largest time between neighbouring photons of a burst,
               in the unit of the macrotimes
    \param[in] min_photons smallest number of photons of a burst
    \return #IMP::bff::FRETPhotonData with the same macrotimes, channels and
            microtime bins and one segment (first and last photon index) per
            burst; no segments when no burst is found
*/
IMPBFFEXPORT FRETPhotonData select_bursts(const FRETPhotonData& data, double max_gap,
                                          int min_photons);

IMPBFF_END_NAMESPACE

#endif /* IMPBFF_FRET_NETWORK_SIMULATION_H */
