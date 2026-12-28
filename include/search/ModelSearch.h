/**
 *  \file IMP/bff/search/ModelSearch.h
 *  \brief Model-independent Monte Carlo tree search for fitted structures.
 *
 *  The tree knows only opaque state/action keys and scalar rewards.  The
 *  problem owns every model-specific object and performs each transition in
 *  C++; this keeps fitting data and the inner optimiser on the same side of
 *  the Python boundary.  A future adapter may therefore keep one state as a
 *  single fit and another as a heterogeneous global fit without teaching the
 *  search either representation.
 */
#ifndef IMPBFF_MODELSEARCH_H
#define IMPBFF_MODELSEARCH_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/bff/learn/NeuralNet.h>

#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

class IMPBFFEXPORT ModelSearchConfigurationError
    : public std::domain_error {
 public:
  explicit ModelSearchConfigurationError(const std::string& what)
      : std::domain_error(what) {}
};

//! One fully evaluated model state; its key is opaque to the tree.
//! How two competing models are compared.
/*!
    Not by chi-square alone. A richer model always fits at least as well, so
    a comparison that only counts misfit always prefers the richer one --
    measured here: dropping the sample size from a description makes the
    analytical FCS family choose a spurious relaxation term on a curve built
    from one diffusing species. Both criteria below are that misfit plus a
    price for each free parameter; they differ in the price.

    The reward the search maximises is a monotone transform of the criterion
    -- `-BIC/2` or `-AIC/2` -- so maximising reward is minimising the
    criterion, and the numbers a result carries can be read as either.
*/
enum ModelSelectionCriterion {
  //! chi2 + k ln n. The price grows with the data, so on a long measurement
  //! BIC is the more reluctant of the two to buy another parameter.
  MODEL_SELECTION_BIC = 0,
  //! chi2 + 2k. A fixed price per parameter, and the more permissive.
  MODEL_SELECTION_AIC = 1
};

class IMPBFFEXPORT ModelSearchState {
 public:
  ModelSearchState();
  ModelSearchState(const std::string& key, double reward,
                      bool acceptable = false);
  ModelSearchState(const std::string& key,
                      const std::string& structure_key, double reward,
                      bool acceptable = false);
  //! A state of a search over structures *and* fit settings.
  ModelSearchState(const std::string& key, const std::string& structure_key,
                   const std::string& fit_settings_key, double reward,
                   bool acceptable = false);
  const std::string& get_key() const;
  //! Canonical structural identity; several fitted snapshots may share it.
  const std::string& get_structure_key() const;
  //! The fit settings the state was fitted with; empty outside a
  //! fit-settings search (see FittingModelSearchProblem::set_action_space).
  const std::string& get_fit_settings_key() const;
  //! What the tree tells states apart by: the structure, and the fit
  //! settings when there are any (`"<structure>|<settings>"`).
  std::string get_search_key() const;
  double get_reward() const;
  bool get_acceptable() const;
  IMP_SHOWABLE_INLINE(ModelSearchState,
                      out << "ModelSearchState(" << key_ << ", "
                          << reward_ << ")");

 private:
  std::string key_;
  std::string structure_key_;
  std::string fit_settings_key_;
  double reward_;
  bool acceptable_;
};
IMP_VALUES(ModelSearchState, ModelSearchStates);

//! A structural move offered by a problem at an evaluated state.
class IMPBFFEXPORT ModelSearchAction {
 public:
  ModelSearchAction();
  ModelSearchAction(const std::string& key,
                       const std::string& predicted_state_key,
                       double prior = 1.0, bool terminal = false);
  const std::string& get_key() const;
  const std::string& get_predicted_state_key() const;
  double get_prior() const;
  bool get_terminal() const;
  IMP_SHOWABLE_INLINE(ModelSearchAction,
                      out << "ModelSearchAction(" << key_ << " -> "
                          << predicted_state_key_ << ")");

 private:
  std::string key_;
  std::string predicted_state_key_;
  double prior_;
  bool terminal_;
};
IMP_VALUES(ModelSearchAction, ModelSearchActions);

//! A weighted-residual trace as `width` bucket z-scores, `asinh`-compressed.
/*! Each bucket is `asinh(sum / sqrt(count))`, so the profile does not depend
    on how many points a curve has. Non-finite points are skipped and an empty
    bucket reads 0, so a trace shorter than `width` still maps. */
IMPBFFEXPORT std::vector<double> get_residual_profile(
    const std::vector<double>& residual, int width);

//! Which kind of measurement one block of a (joint) residual is.
/*! The modality token of a policy's state: the same residual shape means
    something different in a decay, a correlation curve and the acceptor
    channel of a PIE experiment, and a family-agnostic network can only tell
    them apart if the state says which it is looking at. A description
    declares it per dataset (`"dataset_kinds"`); undeclared is generic. */
enum ModelSearchBlockKind {
  BLOCK_GENERIC = 0,
  BLOCK_TCSPC = 1,
  BLOCK_POLARIZED = 2,
  BLOCK_FCS = 3,
  BLOCK_BURST_MFD = 4,
  BLOCK_PIE_ALEX = 5,
  BLOCK_KIND_COUNT = 6
};

//! A block kind from its name in a description (`"tcspc"`, `"pie_alex"`, ...).
/*! 	hrows ModelSearchConfigurationError naming the kinds there are. */
IMPBFFEXPORT int get_block_kind(const std::string& name);
//! The name a description uses for a block kind.
IMPBFFEXPORT std::string get_block_kind_name(int kind);

//! How many features describe a fitted state to an action policy.
IMPBFFEXPORT int get_policy_state_width();
//! How many features describe a candidate move to an action policy.
IMPBFFEXPORT int get_policy_action_width();

//! A fitted state as an action policy sees it, whatever the family.
/*! The residual profile, then the profile of the worst-fitting member
    block (`block_sizes` split a joint residual; empty is one block), then
    log10 of the reduced chi-square, the lag-1 autocorrelation, the compressed
    Wald-Wolfowitz runs z-score, the share of positive residuals, log(1 +
    free parameters), log10 of the worst block's mean squared residual and
    log of the number of blocks; then the modality token -- a one-hot of the
    worst block's #ModelSearchBlockKind (`block_kinds`, one per block; empty
    is generic) -- and log of the number of distinct kinds in the residual.
    Nothing names a dataset, a node or a parameter, which is what lets one
    network serve every model family and every kind of measurement. */
IMPBFFEXPORT std::vector<double> get_policy_state_features(
    const std::vector<double>& residual, int n_free,
    const std::vector<int>& block_sizes = std::vector<int>(),
    const std::vector<int>& block_kinds = std::vector<int>());

//! A candidate move as an action policy sees it, whatever the family.
/*! Terminal, returns to the same structure, the change in free parameters
    (clipped to +/-5 and scaled), whether it adds, whether it removes,
    log(1 + the target's free parameters), and the log of the move's share of
    the declared priors -- so a network can learn where a family's own priors
    are already the better guide, rather than only adding to them. */
IMPBFFEXPORT std::vector<double> get_policy_action_features(
    int source_free, int target_free, bool terminal, bool self_loop,
    double prior_share);

//! Model-specific topology and evaluation, implemented entirely in C++.
/*!
  `evaluate()` may return a key different from the action's predicted key.
  This is how an optimiser reports that a nominally larger model collapsed
  onto a canonical ancestor.  The tree records its reward, then makes that
  node a dead end so the collapsed structure is not searched repeatedly.
*/
class IMPBFFEXPORT ModelSearchProblem {
 public:
  virtual ~ModelSearchProblem();
  virtual ModelSearchState get_initial_state() = 0;
  virtual ModelSearchActions get_actions(
      const ModelSearchState& state) = 0;
  virtual ModelSearchState evaluate(
      const ModelSearchState& parent,
      const ModelSearchAction& action) = 0;
  //! Propagate a cooperative cancellation request into an active evaluator.
  virtual void request_cancel();
  virtual void clear_cancel();
  //! Make a cached state current after search (the root when cancelled).
  virtual void activate_state(const ModelSearchState& state);
  //! Measurements a move out of this state needed and nothing supplied.
  /*! Non-empty when the problem withheld a corrective move for lack of an
      observable (an acceptor-excitation correction without AA photons). The
      search reports `request_information` instead of pretending the best
      of what remained is the answer. Empty by default. */
  virtual std::vector<std::string> get_missing_observables(
      const ModelSearchState& state);
};

//! Which moves a fitting search makes. See FittingModelSearchProblem::set_action_space.
enum ModelSearchActionSpace {
  //! Moves between structures; every candidate is fitted the declared way.
  ACTION_SPACE_STRUCTURE = 0,
  //! Moves between structures and between the settings each is fitted with.
  ACTION_SPACE_FIT_SETTINGS = 1
};

//! How one candidate is fitted: optimiser, tolerances, starts and bounds.
/*! A structure that does not converge from its declared starts loses a
    model comparison it might win, and which optimiser settings reach its
    optimum is as much a property of the data as which structure explains
    it. A fit-settings search therefore treats the settings as a second
    action space, scored by the same reward and read by the same residual
    features as the structural one.

    - `algorithm`: what FitMinimizer::set_algorithm accepts (`"leastsq"`).
    - `ftol`, `xtol`, `gtol`: MINPACK's tolerances; zero keeps the minimiser's.
    - `maxfev`: residual evaluations; zero keeps the problem's budget.
    - `factor`: the initial step bound, in (0.1, 100]; zero keeps 100.
    - `start`: `"declared"` (every declared start, the default), `"primary"`
      (the first declared start only: cheaper) or `"parent"` (the values the
      parent state was fitted to: a warm start).
    - `use_bounds`: whether the declared bounds constrain the fit. Off lets a
      fit leave the physical range a description declares, so no default
      candidate turns it off.
*/
class IMPBFFEXPORT ModelSearchFitSettings {
 public:
  ModelSearchFitSettings();
  ModelSearchFitSettings(const std::string& key, const std::string& algorithm,
                         double ftol, double xtol, double gtol, int maxfev,
                         double factor, const std::string& start,
                         bool use_bounds);
  const std::string& get_key() const;
  const std::string& get_algorithm() const;
  double get_ftol() const;
  double get_xtol() const;
  double get_gtol() const;
  int get_maxfev() const;
  double get_factor() const;
  const std::string& get_start() const;
  bool get_use_bounds() const;
  IMP_SHOWABLE_INLINE(ModelSearchFitSettings,
                      out << "ModelSearchFitSettings(" << key_ << ")");

 private:
  std::string key_;
  std::string algorithm_;
  double ftol_, xtol_, gtol_;
  int maxfev_;
  double factor_;
  std::string start_;
  bool use_bounds_;
};
IMP_VALUES(ModelSearchFitSettings, ModelSearchFitSettingsList);

//! A callback-free finite problem, useful for persisted/pre-scored graphs.
/*!
  This is also the executable contract fixture for the SWIG surface.  Real
  fitting adapters subclass #ModelSearchProblem in C++ and keep their
  heterogeneous model states behind the same opaque keys.
*/
class IMPBFFEXPORT TabularModelSearchProblem : public ModelSearchProblem {
 public:
  TabularModelSearchProblem();
  void add_state(const std::string& key, double reward,
                 bool acceptable = false);
  void set_initial_state(const std::string& key);
  void add_action(const std::string& parent_key, const std::string& action_key,
                  const std::string& result_key, double prior = 1.0,
                  bool terminal = false);
  ModelSearchState get_initial_state() override;
  ModelSearchActions get_actions(
      const ModelSearchState& state) override;
  ModelSearchState evaluate(const ModelSearchState& parent,
                               const ModelSearchAction& action) override;
  int get_number_of_evaluations() const;
  void reset_number_of_evaluations();

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

class GraphNode;
class GraphPort;
class FitObjective;

//! A callback-free fitting search whose structures have different graphs.
/*!
  The problem owns one canonical parameter registry.  Every structure names
  every registered parameter and must supply the exact same owner #GraphPort
  for that canonical id.  A structure may omit a parameter from its objective
  topology by marking it fixed, but it does not get a private copy.  Switching
  structures therefore selects an objective graph while values, bounds, links,
  and snapshots remain properties of one shared native parameter state.

  Each structure also declares its starting value and fixed mask.  Values of
  parameters that remain free across a transition are warm-started in place.
  Newly enabled parameters and fixed structural constants take the target
  structure's declared starting value.  No value is copied between graphs and
  no parameter is matched by a port or node name.

  The default reward is `-chi2/2`.  Optional BIC metadata changes it to
  `-(chi2 + complexity * log(effective_sample_size))/2`; an explicit scalar
  score output overrides both.  A #FitJointChiSquared is simply another
  objective graph, so single and joint fits use the same path.
*/
class IMPBFFEXPORT FittingModelSearchProblem
    : public ModelSearchProblem {
 public:
  FittingModelSearchProblem();
  ~FittingModelSearchProblem();

  //! Register one stable canonical id and its scalar, unlinked owner port.
  void add_parameter(const std::string& canonical_id,
                     std::shared_ptr<GraphPort> owner);
  std::vector<std::string> get_parameter_ids() const;
  std::shared_ptr<GraphPort> get_parameter(
      const std::string& canonical_id) const;

  //! Register a complete native objective topology and parameter state.
  /*!
    `parameter_ids`, `parameter_ports`, `initial_values`, and `fixed_mask`
    describe the complete canonical registry. IDs may be in any order, but
    none may be duplicated or omitted. Every supplied port must be the exact
    owner already registered for its id.
  */
  void add_structure(
      const std::string& key, std::shared_ptr<FitObjective> objective,
      const std::vector<std::string>& parameter_ids,
      const std::vector<std::shared_ptr<GraphPort> >& parameter_ports,
      const std::vector<double>& initial_values,
      const std::vector<int>& fixed_mask);
  //! Declare another starting point for a structure, tried alongside its own.
  /*!
      \param[in] structure_key the structure this start belongs to
      \param[in] initial_values one value per canonical parameter, in
      registry order, exactly as #add_structure takes them

      Every declared start is fitted and the best result kept, so a
      topology's score is the best fit it admits rather than whatever the one
      seed happened to find. Measured on a two-species FCS curve, the
      generating topology scores -915 from its declared seed and -12.6 from a
      good one -- a difference large enough to lose the model selection.

      Because the starts are *declared*, the best of them still depends only
      on the model and the data, not on the route the search took to get
      here. That is the property #set_warm_start would otherwise cost.
  */
  void add_structure_start(const std::string& structure_key,
                           const std::vector<double>& initial_values);
  std::vector<std::string> get_structure_keys() const;
  std::shared_ptr<FitObjective> get_structure_objective(
      const std::string& key) const;
  //! Retain one upstream node that belongs to a structure's complete graph.
  /*!
    Graph links retain ports while a port retains its attached node weakly.
    Registering upstream nodes here gives the problem ownership of the full
    topology. The objective passed to #add_structure is retained already.
  */
  void add_structure_node(const std::string& structure_key,
                          std::shared_ptr<GraphNode> node);

  void set_initial_structure(const std::string& key);
  void add_action(const std::string& parent_structure,
                  const std::string& action_key,
                  const std::string& result_structure, double prior = 1.0,
                  bool terminal = false);
  //! Record a move the family declares but the bound data cannot support.
  /*! The move is not offered; `missing` names the measurements it needed.
      A search that ends on `parent_structure` without an acceptable fit
      reports `request_information` with them (ModelSearchResult::get_outcome). */
  void add_withheld_action(const std::string& parent_structure,
                           const std::string& action_key,
                           const std::string& result_structure,
                           const std::vector<std::string>& missing);
  //! The withheld moves out of a structure, as their action keys.
  std::vector<std::string> get_withheld_actions(
      const std::string& structure_key) const;
  std::vector<std::string> get_missing_observables(
      const ModelSearchState& state) override;

  //! The kind of each residual block of a structure, in block order.
  /*! One entry per member of a joint objective (one for a single one); see
      #ModelSearchBlockKind. Undeclared reads as one generic block. */
  void set_structure_block_kinds(const std::string& structure_key,
                                 const std::vector<int>& kinds);
  std::vector<int> get_structure_block_kinds(
      const std::string& structure_key) const;

  //! Search structures only (the default) or structures and fit settings.
  /*! In #ACTION_SPACE_FIT_SETTINGS every state is a structure fitted with
      one of the declared candidates (#add_fit_settings_candidate): moves
      between structures keep the settings, and from every state a move to
      each other candidate refits the same structure with it. The first
      candidate is the root's. A state's structure key stays the structure;
      ModelSearchState::get_fit_settings_key says how it was fitted.
      Changing the space discards cached search states.
      \throws ModelSearchConfigurationError for an unknown space, or the fit
      settings space without candidates. */
  void set_action_space(int space);
  int get_action_space() const;
  //! Declare one way of fitting a candidate. \throws ModelSearchConfigurationError
  //! for a duplicate or malformed key, an algorithm FitMinimizer does not
  //! know, or an unknown start strategy.
  void add_fit_settings_candidate(const ModelSearchFitSettings& settings);
  //! The default candidates: the declared way first, then looser and tighter
  //! tolerances, the primary start only, the parent's values as the start,
  //! and a small initial step. Bounds stay on in all of them.
  void add_default_fit_settings_candidates();
  void clear_fit_settings_candidates();
  ModelSearchFitSettingsList get_fit_settings_candidates() const;
  //! The declared prior shared by the settings moves out of a state,
  //! relative to the structural moves' total (default 0.25).
  void set_fit_settings_prior(double share);
  double get_fit_settings_prior() const;

  //! Weight the declared move priors by a family-agnostic network.
  /*! The network scores one row per available move -- the state features of
      the structure being expanded, from the residual recorded when it was
      scored, followed by that move's action features -- with one output.
      A move's prior becomes its declared prior times `exp(score)`,
      normalised over the available moves, so a declared zero stays zero.
      Expansion never refits or re-evaluates the graph, and a state scored
      without a residual keeps its declared priors. The policy is a PUCT
      hint; it never changes a score. `network` is a `bff.neural_net`
      msgpack document (bytes in Python, as get_shipped_action_policy and
      ModelSearchPolicyTraining::get_network return it); empty bytes remove
      the policy.
      `temperature` divides the scores: above 1 the policy leans on the
      declared priors more and leaves PUCT more to explore. Zero, the
      default, takes the document's own `"temperature"` (1 when it has
      none): a shipped policy passed its gate at that temperature. */
  void set_action_policy(const MsgpackBytes& network, double temperature = 0.0);
  void clear_action_policy();
  bool get_has_action_policy() const;

  //! Free parameters of a structure after the user's locks and releases.
  int get_number_of_free_parameters(const std::string& structure_key) const;
  //! The rows a policy scores for these moves out of this structure.
  /*! `actions.size()` rows of #get_policy_state_width plus
      #get_policy_action_width features, flattened row-major. */
  std::vector<double> get_policy_rows(
      const std::string& structure_key, const std::vector<double>& residual,
      const ModelSearchActions& actions,
      const std::vector<int>& block_sizes = std::vector<int>()) const;

  //! Bound the work each candidate's fit may do.
  /*! Zero keeps FitMinimizer's own default of `200 * (n + 1)` residual
      evaluations. A search runs one fit per candidate and may run many, so
      being able to say how long any one of them is allowed to take is the
      difference between a slow search and one that does not return. */
  void set_minimizer_maxfev(int value);
  int get_minimizer_maxfev() const;

  //! Carry a parent's fitted values into the parameters a child also frees.
  /*!
      Off by default, and that default is the important part.

      Warm starting is cheap and usually helps, but it makes a topology
      inherit whichever optimum its *route* landed in: the same structure,
      the same data and the same free parameters score differently depending
      on the order of the moves that reached them -- measured at 2528.9 in
      reward across two orderings of two commuting moves
      (okf/validation/model-search-strategy.md). A candidate that has no
      score of its own cannot be compared with another, which is the one
      thing model selection does.

      With warm starting off, every structure is fitted from the seeds it
      declares, so its score is a property of the model and the data and
      nothing else. Turn it on only where speed matters more than
      comparability -- refining a single known topology, not choosing between
      topologies.
  */
  void set_warm_start(bool value);
  bool get_warm_start() const;

  //! Use this structure's scalar output directly as reward.
  void set_structure_score_output(const std::string& structure_key,
                                  const std::string& output_key);
  void clear_structure_score_output(const std::string& structure_key);
  //! Optional scalar/bool output defining result.acceptable.
  void set_structure_acceptable_output(const std::string& structure_key,
                                       const std::string& output_key);
  void clear_structure_acceptable_output(const std::string& structure_key);
  //! How this structure is compared with the others, when it has no explicit
  //! score output.
  /*!
      \param[in] criterion BIC or AIC
      \param[in] effective_sample_size observations the fit actually used
      \param[in] complexity free parameters, counted once each

      A structure must have either this or a score output. There is
      deliberately no default: scoring by misfit alone is not a comparison
      between models, it is a preference for the larger one, and a family
      that forgot to say how it should be judged must fail rather than
      quietly overfit.
  */
  void set_structure_selection(const std::string& structure_key,
                               ModelSelectionCriterion criterion,
                               double effective_sample_size,
                               double complexity);
  void clear_structure_selection(const std::string& structure_key);

  //! Refuse a structure whose chi-square test falls below this probability.
  /*! Acceptability then means "describes the data", which is separate from
      winning the comparison. */
  void set_structure_acceptance(const std::string& structure_key,
                                double least_probability);

  //! Goodness of fit of the last evaluation: P(chi2 >= observed).
  /*! The chi-square test, which asks whether the winner describes the data
      at all -- a question no comparison between candidates answers, because
      the best of a bad family is still bad. NaN when the fit left no degrees
      of freedom. */
  double get_last_chi2_p_value() const;

  //! Reduced chi-square of the last evaluation: chi2 / (n - k - 1).
  /*! The goodness-of-fit question, which is separate from the comparison:
      a model can be the best of a family and still not describe the data.
      Near one is the expectation. */
  double get_last_reduced_chi2() const;

  ModelSearchState get_initial_state() override;
  ModelSearchActions get_actions(
      const ModelSearchState& state) override;
  ModelSearchState evaluate(const ModelSearchState& parent,
                            const ModelSearchAction& action) override;
  void request_cancel() override;
  void clear_cancel() override;
  void activate_state(const ModelSearchState& state) override;

  bool has_cached_state(const std::string& state_key) const;
  std::vector<double> get_cached_values(const std::string& state_key) const;
  std::vector<int> get_cached_fixed(const std::string& state_key) const;
  //! The weighted residual recorded when a cached state was scored.
  std::vector<double> get_cached_residual(const std::string& state_key) const;
  //! Its member block lengths when the objective is joint; empty otherwise.
  std::vector<int> get_cached_residual_blocks(const std::string& state_key) const;
  void restore_state(const std::string& state_key);
  //! Make one topology current, with its declared seeds and its fixed mask.
  /*! Evaluating a structure is not the same as selecting it: reading a
      node's output leaves the registry as it stands, while this puts the
      registry into the state the structure declares -- which is also what
      says *which* parameters that topology frees. */
  void activate_structure(const std::string& key);

  //! Record which node produces the curve compared against one measurement.
  /*! A described family knows this -- the objective bound to a measurement
      reads its model from exactly one node -- and it is what lets a family
      be run backwards, as its own generator, without anyone guessing at a
      naming convention. */
  void set_structure_curve(const std::string& structure_key,
                           const std::string& dataset_name,
                           const std::string& node_name);
  //! The measurements this structure produces a curve for.
  std::vector<std::string> get_structure_curve_datasets(
      const std::string& structure_key) const;
  //! The node producing the curve for one measurement.
  std::string get_structure_curve_node(const std::string& structure_key,
                                       const std::string& dataset_name) const;

  //! Evaluate one topology and read what a node in it produced.
  /*!
      \param[in] structure_key the topology to make current and evaluate
      \param[in] node_name the node's full name, which for a described
      family is `"<structure>.<node>"`

      The curve a topology predicts at the parameters currently in the
      registry. Fitting runs this graph already; this only makes its output
      readable, which is what turns a model family into its own data
      generator -- set the parameters, read the curve, and a fixture or a
      self-play episode has a measurement no hand-written simulator had to
      reproduce. A hand-written one is a second opinion about the model, and
      the first one is right here.
  */
  std::vector<double> get_structure_output(const std::string& structure_key,
                                           const std::string& node_name);

  //! A named output port of one node of a topology, evaluated now.
  /*! #get_structure_output reads the port keyed by the node's own name; this
      reads any other a description declared -- a decay's `spectrum`, say.
      \throws ModelSearchConfigurationError naming the node or port it lacks. */
  std::vector<double> get_structure_port(const std::string& structure_key,
                                         const std::string& node_name,
                                         const std::string& port_name);

  //! Publish a named output of the model, whichever topology is current.
  /*! `node_name` is a node of every topology as a description names it
      (`decay`, not `lifetime.components.2.decay`) and `port_name` one of its
      outputs. The port #get_output_port returns stays the same object while
      the model moves between topologies and while it is rebuilt, so another
      model's graph can follow it: a mixture reads the lifetime spectrum of
      each model it mixes this way, evaluated on demand. A topology without
      that node leaves the output unlinked. */
  void publish_output(const std::string& name, const std::string& node_name,
                      const std::string& port_name);
  //! The stable port of a published output. \throws ModelSearchConfigurationError
  std::shared_ptr<GraphPort> get_output_port(const std::string& name) const;
  //! A published output's values, evaluated now.
  /*! Reading the port alone reads what it last held; this brings it up to
      date first. \throws ModelSearchConfigurationError */
  std::vector<double> get_output(const std::string& name);
  //! The names of the published outputs.
  std::vector<std::string> get_output_names() const;
  //! Keep the published output ports of `previous`, which this model replaces.
  /*! Whatever follows them keeps following, now into this model. */
  void adopt_output_ports(const FittingModelSearchProblem& previous);

  //! Make a topology current without touching any value.
  /*! What an application does when a user picks a topology: the registry
      keeps the numbers the user sees, and only which of them the topology
      frees changes. #activate_structure is the search's operation -- it
      writes the declared seeds -- and is the wrong one under a user. */
  void select_structure(const std::string& key);

  //! The canonical ids a topology's graph reads, in registry order.
  /*! What an application shows for that topology: a lifetime row the
      topology has no component for is not part of it. Locks and releases do
      not change the answer. Undeclared, it is the ids the topology frees. */
  std::vector<std::string> get_structure_parameter_ids(
      const std::string& key) const;
  //! Declare which canonical parameters a topology's graph reads.
  /*! \throws ModelSearchConfigurationError for an unknown id, or when the
      topology frees a parameter its graph does not read. */
  void set_structure_parameter_uses(
      const std::string& key, const std::vector<std::string>& canonical_ids);

  //! Hold one parameter at its current value in every fit and every search.
  /*! A user who fixes a parameter means it for whichever topology is
      current, and for whichever one a search reaches. A locked parameter is
      never freed, no seed or start overwrites it, and it does not count
      towards the complexity a selection criterion charges. Changing a lock
      discards cached search states, which were scored under the old one. */
  void set_parameter_locked(const std::string& canonical_id, bool locked);
  bool get_parameter_locked(const std::string& canonical_id) const;
  //! Fit one parameter wherever a topology reads it, though the description
  //! holds it.
  /*! The other half of a user's say: an instrument time shift a family
      leaves alone by default is still the user's to fit. A released
      parameter keeps the user's value rather than a seed, is charged for
      where it is fitted, and has no effect on a topology whose graph does
      not read it. Locking and releasing exclude each other. Changing a
      release discards cached search states. */
  void set_parameter_released(const std::string& canonical_id, bool released);
  bool get_parameter_released(const std::string& canonical_id) const;

  //! Fit the current topology from the values the registry holds.
  /*! The ordinary fit, on the same graph the search uses: the parameters
      the active topology frees and no lock holds are refined in place.
      Scores the result when the topology declares a selection criterion,
      so #get_last_reduced_chi2 and #get_last_chi2_p_value describe it.
      \return the minimiser's status (1-4 converged). */
  int fit_active_structure();

  const std::string& get_active_structure() const;
  //! The topology a search starts from, and a new model stands at.
  const std::string& get_initial_structure() const;
  std::shared_ptr<FitObjective> get_active_objective() const;
  //! The active topology's weighted residual, evaluated now.
  /*! Read through the residual output the topology declared, so a caller
      never has to know that port's name. \throws ModelSearchConfigurationError */
  std::vector<double> get_active_residual();
  //! The status FitMinimizer::run() gave for the fit whose score was kept.
  /*! 1 to 4 converged. 9: stopped, but not at an optimum; it is scored, and a
      later fit may find a lower chi-square. 0: no fit could be scored, see
      get_last_failure(). -1: cancelled. */
  int get_last_fit_status() const;
  const std::string& get_last_failure() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  FittingModelSearchProblem(
      const FittingModelSearchProblem&) = delete;
  FittingModelSearchProblem& operator=(
      const FittingModelSearchProblem&) = delete;
};

//! Search controls, independent of any fitting model or data family.
class IMPBFFEXPORT ModelSearchConfig {
 public:
  ModelSearchConfig();
  void set_number_of_simulations(int value);
  int get_number_of_simulations() const;
  void set_c_puct(double value);
  double get_c_puct() const;
  void set_reward_scale(double value);
  double get_reward_scale() const;
  void set_dirichlet_alpha(double value);
  double get_dirichlet_alpha() const;
  void set_dirichlet_fraction(double value);
  double get_dirichlet_fraction() const;
  void set_seed(unsigned int value);
  unsigned int get_seed() const;
  IMP_SHOWABLE_INLINE(ModelSearchConfig,
                      out << "ModelSearchConfig(" << n_simulations_
                          << " simulations)");

 private:
  int n_simulations_;
  double c_puct_;
  double reward_scale_;
  double dirichlet_alpha_;
  double dirichlet_fraction_;
  unsigned int seed_;
};
IMP_VALUES(ModelSearchConfig, ModelSearchConfigs);

//! The best evaluated state and an auditable summary of one run.
class IMPBFFEXPORT ModelSearchResult {
 public:
  ModelSearchResult();
  const ModelSearchState& get_root_state() const;
  const ModelSearchState& get_best_state() const;
  const std::vector<std::string>& get_best_path() const;
  int get_number_of_states_evaluated() const;
  int get_number_of_simulations() const;
  double get_improvement() const;
  bool get_acceptable() const;
  bool get_cancelled() const;
  //! How the search ended: `"selected"`, `"request_information"` or
  //! `"cancelled"`.
  /*! `request_information` means the best state is not an acceptable fit
      and a move out of it was withheld because a measurement it needs is
      missing (#get_missing_observables): the answer is "measure this", not
      the best of what was left. */
  const std::string& get_outcome() const;
  //! The measurements a `request_information` outcome asks for.
  const std::vector<std::string>& get_missing_observables() const;
  IMP_SHOWABLE_INLINE(ModelSearchResult,
                      out << "ModelSearchResult(" << n_simulations_
                          << " simulations, best=" << best_state_.get_key()
                          << ")");

 private:
  friend class ModelSearch;
  ModelSearchState root_state_;
  ModelSearchState best_state_;
  std::vector<std::string> best_path_;
  int n_states_evaluated_;
  int n_simulations_;
  double improvement_;
  bool acceptable_;
  bool cancelled_;
  std::string outcome_;
  std::vector<std::string> missing_observables_;
};
IMP_VALUES(ModelSearchResult, ModelSearchResults);

//! PUCT traversal, lazy expansion, cancellation, and bookkeeping in C++.
class IMPBFFEXPORT ModelSearch {
 public:
  ModelSearch();
  explicit ModelSearch(std::shared_ptr<ModelSearchProblem> problem);
  ~ModelSearch();
  void set_problem(std::shared_ptr<ModelSearchProblem> problem);
  std::shared_ptr<ModelSearchProblem> get_problem() const;
  void set_config(const ModelSearchConfig& config);
  ModelSearchConfig get_config() const;

  //! Thread-safe cooperative cancellation, checked between simulations.
  void request_cancel();
  void clear_cancel();
  bool get_cancel_requested() const;

  //! Run from the problem's evaluated initial state.
  ModelSearchResult run();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ModelSearch(const ModelSearch&) = delete;
  ModelSearch& operator=(const ModelSearch&) = delete;
};

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_MODELSEARCH_H
