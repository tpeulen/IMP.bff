/**\file IMP/bff/fret/PDAHistogram.h
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_PDAHISTOGRAM_H
#define IMPBFF_PDAHISTOGRAM_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/fit/FitDataset.h>
#include <IMP/bff/graph/GraphNode.h>
#include <IMP/bff/graph/GraphPort.h>
#include <memory>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The two-colour photon distribution (PDA) of a FRET distance distribution.
/**
 * The PDA counterpart of FRETSpectrumNode: where that node turns a distance
 * distribution into a lifetime spectrum for a decay, this one turns it into
 * the histogram of photon counts in two detection channels over windows of
 * a fixed duration -- the forward model of photon distribution analysis
 * (Antonik et al. 2006), computed by TTTRLib's `Pda` engine, so a graph
 *
 *     GaussianDistances -> PDAHistogram -> FitChiSquared
 *
 * fits PDA the way GaussianDistances -> FRETSpectrumNode -> TCSPCDecay ->
 * FitChiSquared fits a decay, and a joint objective over many such chains is
 * a global PDA.
 *
 * \par The arithmetic, ChiSurf's two-colour PDA model exactly
 * Every distance r of the distribution becomes an efficiency
 * \f$E = 1/(1 + (r/R_0)^6)\f$, and every efficiency a probability that a
 * detected photon is in channel 1,
 * \f$p_1 = G/(G+R)\f$ with
 * \f$G = g_G (c_{GD} Q_D \mathrm{Ex}_{DG}(1-E) + c_{GA} Q_A S_A)\f$,
 * \f$R = g_R (c_{RD} Q_D \mathrm{Ex}_{DG}(1-E) + c_{RA} Q_A S_A)\f$ and
 * \f$S_A = \mathrm{Ex}_{DG} E + \mathrm{Ex}_{AG}\f$. A fraction `x_donly`
 * carries no acceptor and is detected as a donor (E = 0, no direct
 * excitation). The species are binomially split from the measured photon
 * number distribution P(N) and convolved with Poisson backgrounds of mean
 * `background_ch1`, `background_ch2` counts per window. With
 * \f$g_G = c_{GD} = c_{RA} = Q_D = Q_A = \mathrm{Ex}_{DG} = 1\f$ and
 * \f$c_{GA} = 0\f$, the accurate-FRET (Hellenkamp) factors are
 * \f$g_R = \gamma\f$, \f$c_{RD} = \alpha/\gamma\f$ and
 * \f$\mathrm{Ex}_{AG} = \delta\beta\f$.
 *
 * \par Output
 * The S1S2 matrix is (Nmax+1) x (Nmax+1), rows channel 1, columns channel 2
 * (TTTRLib's convention). With `projection` `"s1s2"` it is the output,
 * flattened row-major. Otherwise it is projected onto a 1D axis exactly as
 * TTTRLib's `Pda::get_1dhistogram` projects it: `"ch1_fraction"`
 * \f$S_1/\max(1, S_1+S_2)\f$ (ChiSurf's default `S1/(S0+S1)` axis),
 * `"ch2_fraction"` \f$S_2/\max(1, S_1+S_2)\f$ (the proximity ratio when
 * channel 2 is the acceptor), or `"ch2_over_ch1"` \f$S_2/\max(1, S_1)\f$,
 * binned on `n_bins` centred bins over `[x_min, x_max]` (`log_x`), counting
 * only cells with at least `n_min` photons (and none with zero photons in
 * either channel when `skip_zero_photon`). With a `data` measurement bound
 * the output is scaled to the measurement's total -- the model is a
 * probability, the data are counts -- which is how ChiSurf compares them.
 *
 * Ports:
 *
 * | port | what it is |
 * |---|---|
 * | `distance_distribution` | interleaved `(p, r)`, from upstream |
 * | `forster_radius` | R0, in the units of the distances |
 * | `x_donly` | fraction without an acceptor |
 * | `background_ch1`, `background_ch2` | mean background counts per window |
 * | `gG`, `gR`, `cGD`, `cGA`, `cRD`, `cRA`, `QYD`, `QYA`, `ExDG`, `ExAG` | detection and excitation (defaults 1, 1, 1, 0, 0, 1, 1, 1, 1, 0) |
 *
 * Measurements (`bind`): `photon_numbers` -- P(N), N = 0..Nmax, which also
 * sets Nmax (required); `data` -- the histogram the output is compared to,
 * for its total (optional).
 *
 * Settings: `projection`, `n_bins`, `x_min`, `x_max`, `log_x`, `n_min`,
 * `skip_zero_photon` (defaults `"ch1_fraction"`, 81, 0, 1, false, 10, true:
 * ChiSurf's PDA fit histogram).
 *
 * Needs a bff build linked with TTTRLib (`get_available()`); without it the
 * node refuses to evaluate rather than computing something else.
 */
class IMPBFFEXPORT PDAHistogram : public GraphNode {
 public:
  explicit PDAHistogram(const std::string& name = "pda");
  ~PDAHistogram();

  //! Build the node's ports. Cannot be done in the constructor.
  void build_ports();

  static const char* distance_port_key() { return "distance_distribution"; }

  //! Whether this build can evaluate the node (it is linked with TTTRLib).
  static bool get_available();

  //! The photon-number distribution P(N), N = 0..Nmax.
  void set_photon_numbers(const std::vector<double>& p_n);
  const std::vector<double>& get_photon_numbers() const { return p_n_; }
  //! The measured total the output is scaled to; 0 leaves it a probability.
  void set_data_total(double total);
  double get_data_total() const { return data_total_; }

  //! The model S1S2 matrix of the last evaluation, row-major, rows channel 1.
  const std::vector<double>& get_s1s2() const { return s1s2_; }
  //! The interleaved `(amplitude, p_ch1)` species of the last evaluation.
  const std::vector<double>& get_species() const { return species_; }
  //! The output of the last evaluation.
  const std::vector<double>& get_histogram() const { return histogram_; }
  //! The bin positions of the 1D projection (empty for `"s1s2"`).
  std::vector<double> get_histogram_axis() const;

  void evaluate() override;

  std::string get_node_type() const override;
  void configure(const std::string& json_text) override;
  void bind_dataset(const std::string& role,
                    const FitDataset& dataset) override;

  void set_projection(const std::string& projection);
  const std::string& get_projection() const { return projection_; }
  void set_binning(int n_bins, double x_min, double x_max, bool log_x);
  int get_n_bins() const { return n_bins_; }
  double get_x_min() const { return x_min_; }
  double get_x_max() const { return x_max_; }
  bool get_log_x() const { return log_x_; }
  void set_n_min(int n_min);
  int get_n_min() const { return n_min_; }
  void set_skip_zero_photon(bool skip);
  bool get_skip_zero_photon() const { return skip_zero_photon_; }

 private:
  struct Engine;
  std::unique_ptr<Engine> engine_;
  std::string projection_ = "ch1_fraction";
  int n_bins_ = 81;
  double x_min_ = 0.0;
  double x_max_ = 1.0;
  bool log_x_ = false;
  int n_min_ = 10;
  bool skip_zero_photon_ = true;
  std::vector<double> p_n_;
  double data_total_ = 0.0;
  std::vector<double> s1s2_;
  std::vector<double> species_;
  std::vector<double> histogram_;
  GraphPort* distance_port_ = nullptr;
  std::vector<GraphPort*> scalar_ports_;
};

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_PDAHISTOGRAM_H
