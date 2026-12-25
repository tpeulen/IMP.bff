/**\file IMP/bff/spectroscopy/PhotophysicsAnisotropySpectrumNode.h
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_PHOTOPHYSICSANISOTROPYSPECTRUMNODE_H
#define IMPBFF_PHOTOPHYSICSANISOTROPYSPECTRUMNODE_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/graph/GraphNode.h>
#include <IMP/bff/graph/GraphPort.h>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The polarised lifetime spectrum a VV or VH detector sees.
/**
 * A magic-angle decay carries no anisotropy, so a VM model needs none of
 * this. A polarisation-resolved one does: the measured decay is the
 * *product* of the fluorescence decay and the anisotropy decay
 * \f$r(t) = \sum_i b_i e^{-t/\rho_i}\f$, and because both are sums of
 * exponentials that product is again a sum of exponentials -- over the
 * Cartesian product of the two spectra, with the harmonic mean of the two
 * time constants. That is the whole reason this can be a spectrum transform
 * rather than a curve one, and it is why the instrument node downstream does
 * not have to know a polarisation happened.
 *
 * \f[
 *   f_{VV} = f\,(1 + (2 - 3 l_1)\,r), \qquad
 *   f_{VH} = f\,(1 - (1 - 3 l_2)\,r) / G
 * \f]
 *
 * \par Convention. The light passes three stages, in this order:
 *
 * 1. the sample emits \f$I_\parallel = f (1 + 2 r)\f$ and
 *    \f$I_\perp = f (1 - r)\f$, with \f$f\f$ the magic-angle decay, a third of
 *    the total \f$I_\parallel + 2 I_\perp\f$;
 * 2. the objective mixes the polarisations: the VV arm receives
 *    \f$(1 - l_1) I_\parallel + l_1 I_\perp\f$ and the VH arm
 *    \f$l_2 I_\parallel + (1 - l_2) I_\perp\f$;
 * 3. the detectors count: \f$G = S_{VV} / S_{VH}\f$ is the ratio of their
 *    sensitivities, VV has sensitivity one, and the whole mixed VH signal is
 *    **divided** by \f$G\f$. In the correction \f$G\f$ therefore
 *    **multiplies** the measured VH: \f$r = (VV - G\,VH) /
 *    ((1 - 3 l_2) VV + (2 - 3 l_1) G\,VH)\f$.
 *
 * Stages 1 to 3 multiplied out are the two formulas above. Dividing by
 * \f$G\f$ before the mixing is a different model: it leaves a \f$G\f$ in the
 * \f$l_1\f$ and \f$l_2\f$ terms. \f$l_1\f$, \f$l_2\f$: M. Koshioka, K. Sasaki,
 * H. Masuhara, Appl. Spectrosc. 49, 224 (1995). With \f$G\f$: J. Schaffer,
 * A. Volkmer, C. Eggeling, V. Subramaniam, G. Striker, C. A. M. Seidel,
 * J. Phys. Chem. A 103, 331 (1999), doi:10.1021/jp9833597. The same weights
 * are anisotropy_weight() in PhotophysicsPolarisation.h.
 *
 * \par The rotational amplitudes are normalised to r0, and that is a model
 * decision this node reproduces rather than invents. The fitted \f$b_i\f$
 * are taken absolute, divided by their sum and multiplied by `r0`, so `r0`
 * alone sets \f$r(0)\f$ and the \f$b_i\f$ only divide it up. The
 * correlation times are taken absolute for the same reason lifetimes are: a
 * fit that walks one through zero would otherwise put a growing exponential
 * in the model.
 *
 * Ports:
 *
 * | port | what it is |
 * |---|---|
 * | `lifetime_spectrum` | the unpolarised interleaved spectrum, from upstream |
 * | `r0` | the fundamental anisotropy, \f$r(0)\f$ |
 * | `g` | \f$S_\parallel / S_\perp\f$ |
 * | `l1`, `l2` | the fraction of the other polarisation in the VV and the VH arm |
 * | `b0`, `rho0`, `b1`, `rho1`, ... | amplitude and correlation time of each rotation |
 */
class IMPBFFEXPORT PhotophysicsAnisotropySpectrumNode : public GraphNode {
 public:
  //! What the detector selects; anything else leaves the spectrum alone.
  enum Polarization { VM = 0, VV = 1, VH = 2, VV_VH = 3 };

  explicit PhotophysicsAnisotropySpectrumNode(const std::string& name = "anisotropy");

  //! Build the ports: `2 * n` rotation ports plus `r0`, `g`, `l1`, `l2`.
  void set_number_of_rotations(int n);
  int get_number_of_rotations() const { return n_rotations_; }

  //! The key of the input port carrying the unpolarised spectrum.
  static const char* spectrum_port_key() { return "lifetime_spectrum"; }

  void set_polarization(Polarization p);
  Polarization get_polarization() const { return polarization_; }

  //! The same choice by the name the application spells it with.
  /** `"vm"`, `"vv"`, `"vh"` and `"vv/vh"`, case-insensitively. An unknown
      name is refused rather than silently treated as VM, which would return
      the spectrum unchanged and read as a model with no anisotropy at all. */
  void set_polarization_name(const std::string& name);
  std::string get_polarization_name() const;

  //! The rotation spectrum the last evaluation used, after normalisation.
  const std::vector<double>& get_rotation_spectrum() const {
    return rotation_;
  }

  //! The polarised spectrum from the last evaluation.
  const std::vector<double>& get_spectrum() const { return spectrum_; }

  void evaluate() override;

  std::string describe() const;

  std::string get_node_type() const override;
  void configure(const std::string& json_text) override;

 private:
  std::vector<double> rotation_;
  std::vector<double> spectrum_;
  std::vector<GraphPort*> rotation_ports_;
  GraphPort* spectrum_port_ = nullptr;
  GraphPort* r0_port_ = nullptr;
  GraphPort* g_port_ = nullptr;
  GraphPort* l1_port_ = nullptr;
  GraphPort* l2_port_ = nullptr;
  int n_rotations_ = 0;
  Polarization polarization_ = VM;

  void build_rotation_spectrum();
};

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_PHOTOPHYSICSANISOTROPYSPECTRUMNODE_H
