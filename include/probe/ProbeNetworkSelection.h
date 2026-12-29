/**
 *  \file IMP/bff/probe/ProbeNetworkSelection.h
 *  \brief Greedy selection of a probe network by a weighted mix of scores:
 *         structural resolution, dynamics, and how well the sites label.
 *
 * #IMP::bff::select_probe_pairs (Olga) picks the pairs that resolve the
 * *structure*: the expected RMSD over an ensemble. It is blind to dynamics.
 * Two pairs that separate A from B while seeing the same exchange look
 * complementary to it. This file generalises it into one selector with
 * pluggable terms, mixed by a weighted sum:
 *
 * - #IMP::bff::ProbeResolutionTerm: Olga's expected RMSD, relative to the
 *   RMSD before any measurement.
 * - #IMP::bff::ProbeKineticsTerm: how well the rates of a kinetic scheme are
 *   determined. Each pair is its own double mutant, measured on its own
 *   molecules, so pairs share the scheme's rates but not a trajectory. What a
 *   pair adds is its Fisher information on the rates after its own per-state
 *   distances are paid for (a Schur complement). That information adds up
 *   across pairs, and the loss is the geometric-mean posterior variance of the
 *   log-rates relative to their prior.
 * - #IMP::bff::ProbeLabellingTerm: the Labelizer's per-site label score and
 *   a cost per mutation, so reusing a chosen site is free.
 * - #IMP::bff::ProbePairCostTerm: a cost per pair, read as the probability that
 *   the pair is a problem (e.g. its sites co-evolve).
 * - #IMP::bff::ProbePairBenefitTerm: a benefit per pair, read as the
 *   probability that the pair sees a conformational change (e.g. from an
 *   elastic network, #IMP::bff::get_pair_change_probabilities).
 *
 * Every term reports a dimensionless loss in `[0, 1]`, relative to nothing
 * selected, so the weights of #IMP::bff::ProbeNetworkSelection::add_term are
 * comparable. With only a resolution term the selector is exactly
 * #IMP::bff::select_probe_pairs (pairs) or #IMP::bff::select_probe_positions
 * (sites).
 *
 * Homo-oligomers: #IMP::bff::ProbeOligomerPairs is the switch. From the dye
 * position of every site on every protomer it builds the measurable site
 * pairs of a dimer, trimer, ... with each pair's distance mixture, for site
 * mode (a mutation per site) and both the resolution and kinetics terms.
 *
 * A term scores a *set*: #IMP::bff::ProbeNetworkTerm::get_loss_with receives
 * everything one candidate would add (in site mode, all pairs a new site
 * implies), and the selector assumes neither additivity nor independent pairs.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_PROBENETWORKSELECTION_H
#define IMPBFF_PROBENETWORKSELECTION_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/fret/FRETNetwork.h>
#include <IMP/bff/fret/FRETNetworkSimulation.h>

#include <IMP/Object.h>
#include <IMP/Pointer.h>
#include <IMP/bff/util/IMPCompatibility.h>

#include <cmath>
#include <map>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! One score of a probe network: a loss in `[0, 1]` over a set of pairs.
/*!
    A term keeps the set committed so far and answers, without changing it,
    what its loss would be with a group of pairs and sites added. The
    selector calls #get_loss_with concurrently from several threads, so an
    implementation must not modify state there.

    Pairs are candidate indices, the columns of the prediction matrices;
    sites are labelling-site indices, as in `pair_sites` of
    #IMP::bff::select_probe_positions.
*/
class IMPBFFEXPORT ProbeNetworkTerm : public IMP::Object {
public:
    ProbeNetworkTerm(std::string name) : IMP::Object(name) {}

    //! Number of candidate pairs the term was built for; -1 when any.
    virtual int get_n_pairs() const { return -1; }
    //! Whether the term allows pair \p pair to be selected at all.
    virtual bool get_is_eligible_pair(int pair) const { return pair >= 0; }
    //! Whether the term allows site \p site to be selected at all.
    virtual bool get_is_eligible_site(int site) const { return site >= 0; }
    //! Told by the selector before a run: the most units and distinct sites
    //! the selection can reach.
    virtual void set_budget(int max_units, int max_sites) {
        (void)max_units;
        (void)max_sites;
    }

    //! The loss of the committed set.
    virtual double get_loss() const = 0;
    //! The loss with \p pairs and \p sites added to the committed set.
    virtual double get_loss_with(const std::vector<int>& pairs,
                                 const std::vector<int>& sites) const = 0;

    //! Forget the committed set.
    void reset();
    //! Add \p pairs and \p sites to the committed set.
    void commit(const std::vector<int>& pairs, const std::vector<int>& sites);
    //! The committed pairs, in the order they were committed.
    const std::vector<int>& get_committed_pairs() const { return pairs_; }
    //! The committed sites, each once, in the order they were committed.
    const std::vector<int>& get_committed_sites() const { return sites_; }

    IMP_OBJECT_METHODS(ProbeNetworkTerm);

protected:
    //! Clear the term's own state; the committed lists are already empty.
    virtual void do_reset() = 0;
    //! Add to the term's own state; \p new_sites excludes sites committed
    //! before.
    virtual void do_commit(const std::vector<int>& pairs,
                           const std::vector<int>& new_sites) = 0;

private:
    std::vector<int> pairs_, sites_;
};
IMP_OBJECTS(ProbeNetworkTerm, ProbeNetworkTerms);

//! The structural resolution of a probe network: the expected RMSD as a loss in `[0, 1]`.
/*!
    A ProbeResolutionTerm scores a set of probe pairs by how well their
    measurements tell the frames of an ensemble apart. The selected pairs
    \f$p\f$ give, for each two frames \f$i, j\f$,
    \f$\chi^2_{ij} = \sum_p (m_{ip} - m_{jp})^2 / \sigma^2\f$ with the
    predicted measurement \f$m_{ip}\f$ and the measurement error
    \f$\sigma\f$. From this follows the expected mean RMSD between the true
    frame and the frame that the measurements pick
    (#IMP::bff::expected_rmsd). The loss is this RMSD divided by its value
    without a measurement, `get_initial_rmsd()`.

    The weighting `"olga"` (default) weights two frames by the chi-squared
    right tail \f$Q(\nu/2, \chi^2_{ij}/2)\f$, as the program Olga does. The
    degrees of freedom are \f$\nu = \max(n, 1)\f$ for the loss of the \f$n\f$
    selected pairs (`get_loss`) and \f$\nu = \max(n + n_{new} - 2, 1)\f$ for
    the loss with \f$n_{new}\f$ more pairs (`get_loss_with`). With these
    rules a selection with this term alone gives the result of
    #IMP::bff::select_probe_pairs and #IMP::bff::select_probe_positions. The
    weighting `"likelihood"` (`set_weighting`) weights two frames by
    \f$\exp(-\chi^2_{ij}/2)\f$ and has no degrees of freedom.
*/
class IMPBFFEXPORT ProbeResolutionTerm : public ProbeNetworkTerm {
public:
    //! Make the term from the predicted measurements and the RMSDs of an ensemble.
    /*!
        \param[in] predicted_measurements,n_frames,n_pairs predicted
                   measurement per frame and pair, array of shape
                   `(n_frames, n_pairs)`, for example FRET efficiencies or
                   distances
        \param[in] rmsds,n_rmsd_rows,n_rmsd_cols RMSD between each two
                   frames, array of shape `(n_frames, n_frames)`, usually in
                   Angstrom
        \param[in] measurement_error expected absolute error of a
                   measurement, in the unit of the predictions
        \param[in] diag_weight the diagonal weight of
                   #IMP::bff::expected_rmsd. Default 0.99.
        \throw ValueException when rmsds is not of shape `(n_frames, n_frames)`
        \throw ValueException when measurement_error is not larger than 0
    */
    ProbeResolutionTerm(double* predicted_measurements, int n_frames, int n_pairs,
                        double* rmsds, int n_rmsd_rows, int n_rmsd_cols,
                        double measurement_error, double diag_weight = 0.99);

    int get_n_pairs() const override { return n_pairs_; }
    double get_loss() const override;
    double get_loss_with(const std::vector<int>& pairs,
                         const std::vector<int>& sites) const override;

    //! Expected mean RMSD before any measurement, the loss's unit.
    double get_initial_rmsd() const { return initial_; }
    //! "olga" (default, the chi-squared right tail) or "likelihood" (exp(-chi2/2)).
    void set_weighting(const std::string& weighting);
    std::string get_weighting() const { return likelihood_ ? "likelihood" : "olga"; }
    //! Expected mean RMSD of the committed set (`get_loss() * get_initial_rmsd()`).
    double get_expected_rmsd() const;

    IMP_OBJECT_METHODS(ProbeResolutionTerm);

protected:
    void do_reset() override;
    void do_commit(const std::vector<int>& pairs,
                   const std::vector<int>& new_sites) override;

private:
    int n_frames_, n_pairs_, n_measurements_ = 0;
    bool likelihood_ = false;
    double inv_err_sq_, diag_weight_, initial_ = 0.0;
    std::vector<double> e_t_;    // candidate-major predictions, n_pairs x n_frames
    std::vector<double> rmsds_;  // n_frames x n_frames
    std::vector<double> chi2_;   // n_frames x n_frames, committed
};
IMP_OBJECTS(ProbeResolutionTerm, ProbeResolutionTerms);

//! The measurable site pairs of a homo-oligomer, and what each one measures.
/*!
    The oligomer switch. Given the dye position of every candidate site on
    every protomer, in every frame -- `site_positions` of shape
    `(n_frames, n_protomers, n_sites, 3)`, e.g. accessible-volume mean
    positions per chain -- it lists the rows a statistical labelling makes
    measurable and the distances each row mixes:

    - row `(i, i)`: site `i` on two different protomers; one distance per
      unordered protomer pair (a dimer 1, a trimer 3, a tetramer 6);
    - row `(i, j)`, `i < j`: site `i` on protomer `a`, site `j` on protomer
      `b`, for every ordered `a != b`, plus, with \p include_intra, the
      intra-protomer `a == b` (both sites on one chain carry a dye).

    Every labelled combination is weighted equally. With one protomer only
    the intra rows remain: the rows are ordinary double-mutant pairs.

    The rows go to #IMP::bff::ProbeNetworkSelection::set_pair_sites (site
    mode greedies over mutations), the mean efficiencies to
    #IMP::bff::ProbeResolutionTerm, and the mixtures to
    #IMP::bff::ProbeKineticsTerm::add_oligomer_pairs.
*/
class IMPBFFEXPORT ProbeOligomerPairs {
public:
    ProbeOligomerPairs() {}
    /*!
        \param[in] site_positions,n_frames,n_protomers,n_sites,n_dim dye position per frame, protomer and site (Angstrom); `n_dim` must be 3
        \param[in] include_intra also count both dyes on one protomer for `i != j`
    */
    ProbeOligomerPairs(double* site_positions, int n_frames, int n_protomers,
                       int n_sites, int n_dim, bool include_intra = true);

    int get_n_frames() const { return n_frames_; }
    int get_n_protomers() const { return n_protomers_; }
    int get_n_sites() const { return n_sites_; }
    int get_n_rows() const { return static_cast<int>(rows_.size() / 2); }
    //! Labelled combinations row \p row mixes.
    int get_n_components(int row) const;
    //! The two site indices of every row, `n_rows x 2`.
    void get_pair_sites(int** out_pair_sites, int* n_out_rows, int* n_out_cols) const;
    //! The distances row \p row mixes in frame \p frame (Angstrom).
    std::vector<double> get_distances(int frame, int row) const;
    //! Mean FRET efficiency per frame and row, averaged over the mixture,
    //! `n_frames x n_rows`: the predictions #IMP::bff::ProbeResolutionTerm takes.
    void get_efficiencies(double forster_radius, double** out_matrix, int* n_out_rows,
                          int* n_out_cols) const;

    IMP_SHOWABLE_INLINE(ProbeOligomerPairs,
                        out << "ProbeOligomerPairs(" << n_protomers_ << " protomers, "
                            << n_sites_ << " sites, " << get_n_rows() << " rows)");

private:
    int n_frames_ = 0, n_protomers_ = 0, n_sites_ = 0;
    std::vector<int> rows_;                          // n_rows x 2
    std::vector<std::vector<double> > distances_;    // [frame * n_rows + row]
};
IMP_VALUES(ProbeOligomerPairs, ProbeOligomerPairsList);

//! Dynamics: how well the rates of a kinetic scheme are determined.
/*!
    For each candidate pair, bursts are simulated from \p process with that
    pair's per-state distances (#IMP::bff::simulate_fret_measurement, then
    #IMP::bff::select_bursts). A #IMP::bff::FRETNetworkModel with only the
    hidden rates and the pair's state means free gives the per-burst scores
    `S`, and the Fisher information per burst `F = S^T S / n_bursts` over
    `(log k, d)`. The pair's information on the rates after its own distances
    are paid for is the Schur complement

    \f[ G_p = F_{kk} - F_{kd} F_{dd}^{-1} F_{dk}, \f]

    scaled to \p n_bursts_per_pair. Pairs are measured on separate molecules,
    so the network's information is \f$F_0 + \sum_p G_p\f$ with the prior
    precision \f$F_0 = I / \sigma_0^2\f$ on the log-rates, and the loss

    \f[ L = \left[\det F_0 / \det(F_0 + \sum_p G_p)\right]^{1/n_k} \f]

    is the geometric-mean posterior variance of the log-rates relative to the
    prior. It is 1 for a pair whose distance is the same in every state.

    Candidates are added after construction: #add_pairs with one distance per
    state, #add_oligomer_pairs with the distance mixture of each row of a
    #IMP::bff::ProbeOligomerPairs (a mixture keeps its spread, and its mean is
    the pair's nuisance). The measurement template supplies dyes, instrument
    and Forster radius. Only discrete processes are supported.
*/
class IMPBFFEXPORT ProbeKineticsTerm : public ProbeNetworkTerm {
public:
    /*!
        \param[in] process the kinetic scheme, discrete, with its rates
        \param[in] measurement template pair: dyes, instrument, Forster radius
        \param[in] options how many molecules, how long, and the seed; candidate `p` uses `seed + p`
        \param[in] max_gap,min_photons burst selection; `max_gap <= 0` keeps each molecule as one segment
        \param[in] n_bursts_per_pair the planned measurement per pair, which scales the information
        \param[in] prior_sd prior standard deviation of each log-rate (default one decade)
    */
    ProbeKineticsTerm(const FRETHiddenProcess& process,
                      const FRETMeasurement& measurement,
                      const FRETSimulationOptions& options = FRETSimulationOptions(),
                      double max_gap = 0.0, int min_photons = 1,
                      double n_bursts_per_pair = 1000.0,
                      double prior_sd = 2.302585092994046);

    //! Add candidates with one distance per state. Returns the first new index.
    /*! \param[in] state_distances,n_states,n_pairs mean donor-acceptor distance per state and candidate pair */
    int add_pairs(double* state_distances, int n_states, int n_pairs);
    //! Add every row of \p pairs as a candidate, state `h` taking the
    //! distance mixture of frame `state_frames[h]`. Returns the first new index.
    int add_oligomer_pairs(const ProbeOligomerPairs& pairs,
                           const std::vector<int>& state_frames);

    int get_n_pairs() const override { return static_cast<int>(g_.size()); }
    double get_loss() const override;
    double get_loss_with(const std::vector<int>& pairs,
                         const std::vector<int>& sites) const override;

    //! Names of the rates, the rows and columns of the information matrices.
    const std::vector<std::string>& get_rate_names() const { return rate_names_; }
    //! Bursts simulated for candidate \p pair.
    int get_n_bursts(int pair) const { return n_bursts_.at(pair); }
    //! Candidate \p pair's rate information \f$G_p\f$, flat `n_k x n_k`.
    std::vector<double> get_pair_information(int pair) const;
    //! Posterior standard deviation of each log-rate with the committed set.
    std::vector<double> get_rate_sigmas() const;

    IMP_OBJECT_METHODS(ProbeKineticsTerm);

protected:
    void do_reset() override;
    void do_commit(const std::vector<int>& pairs,
                   const std::vector<int>& new_sites) override;

private:
    double loss_of(const std::vector<double>& information) const;
    //! One candidate from its distances per state (components of a mixture).
    void add_candidate(const std::vector<std::vector<double> >& state_components);
    FRETHiddenProcess process_;
    FRETMeasurement measurement_;
    FRETSimulationOptions options_;
    double max_gap_ = 0.0, n_bursts_per_pair_ = 1000.0;
    int min_photons_ = 1, n_k_ = 0;
    double prior_precision_ = 1.0;
    std::vector<std::string> rate_names_;
    std::vector<int> n_bursts_;
    std::vector<std::vector<double> > g_;  // per pair, n_k x n_k
    std::vector<double> committed_;        // sum of committed G, n_k x n_k
};
IMP_OBJECTS(ProbeKineticsTerm, ProbeKineticsTerms);

//! Labelling: how well the chosen sites label, and how many mutations.
/*!
    Fed by the Labelizer's combined score per residue key,
    #IMP::bff::labelizer_combined_by_key. That score is a likelihood ratio, so
    at even prior odds a site labels with probability `LS / (1 + LS)` and
    fails with `f_s = 1 / (1 + LS)`. Each distinct site costs
    `(m + f_s) / (m + 1)` with the mutation cost `m`: a pair that reuses a
    chosen site adds nothing, and a poorly labelled site costs more than a
    good one. The loss is the summed cost over the most sites the selection
    can reach (#set_budget), capped at 1. A site whose key the scores do not
    hold (excluded, unresolved) is not eligible.
*/
class IMPBFFEXPORT ProbeLabellingTerm : public ProbeNetworkTerm {
public:
    /*!
        \param[in] label_scores combined label score by residue key, `"<chain><seq_id>"`
        \param[in] site_keys the residue key of each site index
        \param[in] mutation_cost cost of one mutation relative to a failed label
    */
    ProbeLabellingTerm(const std::map<std::string, double>& label_scores,
                       const std::vector<std::string>& site_keys,
                       double mutation_cost = 1.0);

    bool get_is_eligible_site(int site) const override;
    void set_budget(int max_units, int max_sites) override;
    double get_loss() const override;
    double get_loss_with(const std::vector<int>& pairs,
                         const std::vector<int>& sites) const override;

    //! The cost of site \p site, `(m + f_s) / (m + 1)`; infinite when not eligible.
    double get_site_cost(int site) const;
    //! The site count the loss is normalised by.
    int get_reference_sites() const { return n_reference_; }

    IMP_OBJECT_METHODS(ProbeLabellingTerm);

protected:
    void do_reset() override;
    void do_commit(const std::vector<int>& pairs,
                   const std::vector<int>& new_sites) override;

private:
    std::vector<double> cost_;  // per site; +inf when not eligible
    int n_reference_ = 1;
    double committed_ = 0.0;
};
IMP_OBJECTS(ProbeLabellingTerm, ProbeLabellingTerms);

//! A cost per candidate pair: the chance that a selected pair is a problem.
/*!
    Each candidate pair carries a cost `c_p` in `[0, 1]`, read as the
    probability that measuring it causes a problem the other terms do not see,
    for example that its two sites co-evolve, so mutating both may disturb the
    coupling under study. The loss is the probability that at least one
    selected pair is a problem,

    \f[ L = 1 - \prod_{p \in S} (1 - c_p), \f]

    0 with nothing selected, growing with every costly pair, never above 1,
    and without a budget to set. A pair whose cost is NaN is not eligible.
    Pair-level only: in site mode each pair a new site implies is charged.
*/
class IMPBFFEXPORT ProbePairCostTerm : public ProbeNetworkTerm {
public:
    //! \param[in] costs one cost in `[0, 1]` per candidate pair, NaN for ineligible
    ProbePairCostTerm(const std::vector<double>& costs);

    int get_n_pairs() const override { return static_cast<int>(costs_.size()); }
    bool get_is_eligible_pair(int pair) const override;
    double get_loss() const override;
    double get_loss_with(const std::vector<int>& pairs,
                         const std::vector<int>& sites) const override;

    //! The cost of pair \p pair.
    double get_cost(int pair) const { return costs_.at(static_cast<std::size_t>(pair)); }

    IMP_OBJECT_METHODS(ProbePairCostTerm);

protected:
    void do_reset() override;
    void do_commit(const std::vector<int>& pairs,
                   const std::vector<int>& new_sites) override;

private:
    std::vector<double> costs_;
    double log_ok_ = 0.0;   // sum over committed pairs of log(1 - c_p)
};
IMP_OBJECTS(ProbePairCostTerm, ProbePairCostTerms);

//! Pair costs from a per-site model confidence, for a #IMP::bff::ProbePairCostTerm:
//! 0 when both sites reach \p min_confidence, NaN (not eligible) otherwise.
/*!
    With a predicted structure (an AlphaFold model, pLDDT per residue), a site
    below the threshold has no reliable position, so neither its distances nor
    the elastic network's view of it can guide the design; on AlphaFold models
    the low-pLDDT residues also took over the network's softest modes
    (okf/esm-contacts.md). NaN confidence counts as below.
    \param[in] site_confidence per site (e.g. from #IMP::bff::labelizer_confidence_by_key)
    \param[in] pair_sites,n_site_rows,n_site_cols two site indices (0-based) per pair
    \param[in] min_confidence the threshold (pLDDT 70 by default)
*/
IMPBFFEXPORT std::vector<double> probe_pair_confidence_costs(const std::vector<double>& site_confidence,
                                                          int* pair_sites, int n_site_rows,
                                                          int n_site_cols, double min_confidence = 70.0);

//! A benefit per candidate pair: the chance that a selected pair sees a change.
/*!
    Each candidate pair carries a probability `d_p` in `[0, 1]` that its
    distance changes between conformations, for example from an elastic
    network (#IMP::bff::get_pair_change_probabilities). The loss is the
    probability that no selected pair sees a change,

    \f[ L = \prod_{p \in S} (1 - d_p), \f]

    1 with nothing selected, as for the resolution and kinetics terms, and
    falling with every pair likely to report a change. A pair whose
    probability is NaN is not eligible. Pair-level only: in site mode each
    pair a new site implies counts.
*/
class IMPBFFEXPORT ProbePairBenefitTerm : public ProbeNetworkTerm {
public:
    //! \param[in] probabilities one probability in `[0, 1]` per candidate pair, NaN for ineligible
    ProbePairBenefitTerm(const std::vector<double>& probabilities);

    int get_n_pairs() const override { return static_cast<int>(probabilities_.size()); }
    bool get_is_eligible_pair(int pair) const override;
    double get_loss() const override;
    double get_loss_with(const std::vector<int>& pairs,
                         const std::vector<int>& sites) const override;

    //! The probability of pair \p pair.
    double get_probability(int pair) const {
        return probabilities_.at(static_cast<std::size_t>(pair));
    }

    IMP_OBJECT_METHODS(ProbePairBenefitTerm);

protected:
    void do_reset() override;
    void do_commit(const std::vector<int>& pairs,
                   const std::vector<int>& new_sites) override;

private:
    std::vector<double> probabilities_;
    double log_none_ = 0.0;   // sum over committed pairs of log(1 - d_p)
};
IMP_OBJECTS(ProbePairBenefitTerm, ProbePairBenefitTerms);

//! Greedy selection of a probe network by a weighted sum of term losses.
/*!
    Each step adds the unit (a pair, or in site mode a labelling site with
    every pair it completes) that minimises

    \f[ J = \sum_t w_t L_t, \f]

    the weighted sum of the terms' losses. A weight of 0 turns a term off; it
    is still reported. Ties go to the lowest index, as in
    #IMP::bff::select_probe_pairs.

    Site mode needs #set_pair_sites. A pair is implied once both of its sites
    are chosen, a homotypic pair `(i, i)` as soon as `i` is (homo-oligomers,
    as #IMP::bff::select_probe_positions); #IMP::bff::ProbeOligomerPairs
    builds these rows for any number of protomers. In pair mode the sites, when set,
    are passed to the terms so the labelling term sees them.
*/
class IMPBFFEXPORT ProbeNetworkSelection : public IMP::Object {
public:
    //! A selector over \p n_pairs candidate pairs.
    ProbeNetworkSelection(int n_pairs, std::string name = "ProbeNetworkSelection");

    int get_n_pairs() const { return n_pairs_; }
    //! The two site indices of every candidate pair, `n_pairs x 2`.
    void set_pair_sites(int* pair_sites, int n_site_rows, int n_site_cols);
    //! Add a term with weight \p weight (>= 0). Returns its index.
    int add_term(ProbeNetworkTerm* term, double weight = 1.0);
    int get_n_terms() const { return static_cast<int>(terms_.size()); }
    ProbeNetworkTerm* get_term(int i) const { return terms_.at(i); }
    double get_weight(int i) const { return weights_.at(i); }
    void set_weight(int i, double weight);
    //! Units (pairs in pair mode, sites in site mode) never to select.
    void set_excluded(const std::vector<int>& units) { excluded_ = units; }

    //! Run the greedy selection.
    /*!
        \param[in] max_units how many units to select
        \param[in] by_sites select labelling sites (needs #set_pair_sites) instead of pairs
        \param[out] out_units,n_out_units selected units in selection order (int view)
        \param[out] out_losses,n_out_losses the weighted total loss after each (double view)
    */
    void select(int max_units, bool by_sites = false,
                int** out_units = 0, int* n_out_units = 0,
                double** out_losses = 0, int* n_out_losses = 0);

    //! Pairs measured by the last selection, in the order they joined.
    const std::vector<int>& get_selected_pairs() const { return selected_pairs_; }
    //! Each term's loss after each step of the last selection, `steps x terms`.
    void get_term_losses(double** out_matrix, int* n_out_rows, int* n_out_cols) const;

    IMP_OBJECT_METHODS(ProbeNetworkSelection);

private:
    int n_pairs_;
    std::vector<int> pair_sites_;  // n_pairs x 2, or empty
    std::vector<IMP::PointerMember<ProbeNetworkTerm> > terms_;
    std::vector<double> weights_;
    std::vector<int> excluded_;
    std::vector<int> selected_pairs_;
    std::vector<double> term_losses_;  // steps x terms
};
IMP_OBJECTS(ProbeNetworkSelection, ProbeNetworkSelections);

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_PROBENETWORKSELECTION_H
