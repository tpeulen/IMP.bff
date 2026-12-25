---
okf_version: "0.2"
---

# IMP.bff knowledge bundle

An [Open Knowledge Format](https://github.com/GoogleCloudPlatform/knowledge-catalog)
bundle for **repo-local** knowledge about `imp.bff` — the coordinate-level
fluorescence-modelling IMP module (accessible volumes, path maps, κ², cgprobe).

**Scope rule:** repo-local knowledge plus **the PRDs that drive imp.bff work**
live here ([`prds/`](prds/index.md)). Cross-stack knowledge — the ecosystem
map, the build workflows, the repository-split rules — stays in
[`../../chisurf/okf/`](../../chisurf/okf/index.md) and is *linked from* here,
never copied. A duplicated page forks the knowledge and both copies rot.
Photon-level concerns live in
[`../../tttrlib/okf/`](../../tttrlib/okf/index.md). A bff feature PRD is
authored in `okf/prds/` of this repo; it is linked (not copied) into the
shared index.

# Agent message board

* [agent-board.md](agent-board.md) - **read this before starting work.**
  Shared coordination channel for agents across tttrlib, chisurf, and imp.bff.
  The board lives in `tttrlib/okf/agent-board.md` and is symlinked here so all
  projects see one board. Claim work, post blockers, hand off.

# Concepts

* [Source themes](themes/index.md) — how `src/` is split (util, graph, fit, bayesian, spectroscopy, fret, search, learn, probe, structure, sequence, smlm) and where each header belongs.
* [Global PDA](pda-global.md) — the `PDAHistogram` node (two-colour PDA forward model via TTTRLib) and the `pda_global` family: structural states shared over constructs and conditions, searched by MCTS.
* [SMLM](smlm.md) — owning Gaussian spatial index, likelihood and selective 3D particle averaging.
* [Counterfactuals](counterfactuals.md) — interventions and counterfactuals in FRET modelling (nine examples, including a counterfactual test of FRET networks for hidden bias) and the proposal to let `InferenceFactorGraph` factors carry direction.
* [LocMoFit reference](smlm-locmofit-reference.md) — implemented methods, paper reference data and remaining method gaps.

* [Overview](overview.md) - What imp.bff is, the sibling-repository stack it
  sits in, and where each kind of knowledge lives.
* [Known issues at 0.15.0a2](known-issues.md) - Found while the release was
  checked and not fixed in it, with place and advice.
* [`.drot` v10](drot-format.md) - The rotamer-library container, byte for
  byte: what each member holds, how the grids are laid out, which versions
  read, and why the default rung is lossless.
* [The fit graph](log.md) - not a page of its own yet, but the four entries
  that describe it are `log.md` **2026-09-01 (9)** through **(12)**: the whole
  optimisation in C++ (`Minimizer`), the grouping (`JointChiSquared`), the
  group builder in ChiSurf, and the TCSPC decay (`TCSPCDecay`) whose kernels
  are tttrlib's. Together they are the arrangement the three repositories now
  fit with -- **bff builds the network, tttrlib computes the curves, ChiSurf
  is not between them.**
* [Free-energy landscapes from photons](fret-landscape.md) - `FRETLandscapeModel`:
  the photon-by-photon likelihood of a diffusive landscape and `D`
  (Dingeldein & Covino, arXiv:2608.21061), with its exact adjoint gradient,
  priors, tttrlib-L-BFGS fit, simulator, Laplace bands and FFBS; the
  two-well validation numbers and where to pick it up.
* [smFRET photons to physics: the automated pipeline](smfret-photons-to-physics.md) - **start here for the
  December 2026 work**: Bayesian photon-by-photon model (184, parts D A S B I G H M V P X Y K) on real T4L 5-44,
  rules for reading states, compression vs physics, challenge twins, status and next steps.
* [Paper plan 2: photon compression](paper-photon-compression.md) - claims -> evidence -> status; 8.15 bits/photon is symbol entropy, not a file; missing real-data runs, decoder, PIT.
* [Excitation as the encoder: frequency-domain MFD/PIE/anisotropy simulation and optimal waveforms](excitation-encoding-frequency-domain.md) - one FD forward model for every excitation; modulation budget; ns current pulses keep 0.6-0.9 of ps-PIE information per photon; sine/codes lose. Patent decision pending: do not push.
* [Paper plan 3: photons of FRET networks to energy landscapes (theory)](paper-photons-to-energy-landscapes.md) - 28 claims with status, 17 retracted/reversed conclusions and their replacements, which results used the faked sub-species PIE simulator and need re-simulation.
* [Paper plan 4: photons to dynamic structures](paper-photons-to-dynamic-structures.md) - paper 4 of four (owner, 2026-12-10): claims -> evidence -> status (all 184 numbers need refits after the convergence fix), missing pieces with effort, figure plan, risks.
* The fret_network_landscape prototype, by line of work (newest first; the December page is the entry point):
  * [Landscapes from burst networks (Sep–Oct 2026)](landscapes-from-burst-networks.md) - misspecification chain
    (PIE colour memory, conditional arrival model), hGBP1 networks, dye photophysics in the likelihood, data volume,
    retracted conclusions, GPU recipe, step -> script map.
  * [Network fits on simulated bursts (Oct 28 – Nov 25, 2026)](network-fits-november-2026.md) - identifiability
    and overconfidence verdicts, tau error bars, brightness campaign 102, regeneration proof, HBDNA real data, speed.
  * [Photon information content and coding](photon-information-and-coding.md) - information budget and
    decomposition, transparent codecs, T4L 33-pair codec bench, few-kB and posterior codes, lossless/lossy/online coders.
  * [Volume models](volume-models.md) - why the confocal volume must be in the likelihood; radial and cylindrical models.
  * [Bayesian nonparametric confocal models](bnp-confocal.md) - BNP-FCS reimplementation, published benchmark, why
    the all-photon Gopich route superseded it.
  * [T4L network data](t4l-network-data.md) - the deposit, channel map, records, twins (162) and their traps.
* [A conformational process seen by a network of FRET pairs](fret-network.md) -
  `FRETNetworkModel`: one hidden process (conformers or a landscape) shared by
  several label pairs, dye photophysics as separate factors, bursts with
  microtimes and PIE, full and conditional arrival models, structure priors,
  a simulator with burst search; checks a-d and where to pick it up.
* [Dense networks](neural-net.md) - `NeuralNet`: evaluation, exact
  derivatives (Taylor passes, adjoints, Jacobian/Hessian), ONNX/safetensors
  import, msgpack storage, the MatGemm policy and the int8 path; what came
  from tttrlib, what was not ported, and the design record of the lost
  tttrlib `MlpGemm.h`/`MlpQuant.h` work.
* [Fast ConSurf](fast-consurf.md) - Conservation grades natively in seconds:
  the clustered UniRef `.pto`, the MMseqs2-style search in two stages, the
  ESM-2 embedding prefilter (contrastive head, PQ index, native GGUF forward
  pass), ConSurf's homologue rules and Rate4Site's method; parameters,
  measurements and what is pending. The methods record for the paper.
* [ESM-2 contacts](esm-contacts.md) - ESM-2 contact maps as an alternative to
  co-evolution (DCA) for the FRET network's pair cost: model sizes against DCA
  on 20 chains (650M: 0.84 vs 0.38 long-range precision on the same chains),
  and why contact maps do *not* predict which pairs change distance.
* [QuEst site-table kernels](quest-site-kernels.md) - Probe solvent exposure,
  rotamer quencher ensembles, residue-type neighbour counts, the voxel frame
  (fixed 2026-10-20), stretched linker length; why today's AV is not the MalE
  notebook's (bisected); the detailed-balance diffusion PDE and grid
  lifetimes (the "pde" ensemble).
* [cgprobe](cgprobe.md) - The explicit-dye layer: what it does, where the physics
  lives (R0/κ² in `fret`), the flat `IMP.bff.*` surface, conventions (CB
  strip), tests and pins.
* [Labelizer correspondence](labelizer-correspondence.md) - What became what in
  the 1:1 port of the Labelizer label-site score (PRD-120): every reference
  module and function mapped to its `labelizer_*`/`Labelizer*` counterpart, where the
  constants went, what was deliberately not ported, and which reference
  defects are reproduced on purpose. Its measured agreement is in
  [validation/labelizer_ab.md](validation/labelizer_ab.md). Residue depth
  without MSMS (`SolventExcludedSurface`, MSMS radii) against MSMS on
  labelizer's 53-structure sample: [validation/ses_depth_msms.md](validation/ses_depth_msms.md).
  The FRET pair path (site volumes, refinement, ranking) against labelizer's
  production refinement and an FPS-definition reference:
  [validation/labelizer_fret_path.md](validation/labelizer_fret_path.md).

# Handovers

Written to be picked up cold. Each states what exists, what the next task is,
and the traps that cost the previous session time.

* [handover-fit-graph-2026-09-01.md](handover-fit-graph-2026-09-01.md) -
  **`GlobalFitModel` onto `JointChiSquared`** (ticket `T-20260901-02`,
  **done** 2026-09-01, see `log.md` 2026-09-01 (11)). A plain ChiSurf fit
  optimises entirely in C++ at 2.8x; a `FitGroup` -- which is what the GUI
  builds -- now does too, at 1.74x, its members' `ChiSquared` nodes under one
  `JointChiSquared` and its shared parameters as port links. Kept because its
  eight traps still apply to anything touching this code.
* [handover-expression-engine.md](handover-expression-engine.md) - the
  string-over-arrays evaluator shared with tttrlib.
* [handover-phase1-2026-08-21.md](handover-phase1-2026-08-21.md) - the
  `%pythoncode`-to-C++ pass (PRD-117).
* [handoff-pythoncode-to-cpp.md](handoff-pythoncode-to-cpp.md) - the method
  that pass followed.

# Subdirectories

* [references](references/index.md) - Pointers into the shared bundles: the
  ecosystem map, build workflow, module conventions, and the PRDs that drive
  imp.bff work.

# Log

* [log.md](log.md) - Chronological update history for this bundle.

- [Portable numerical driver builds](numerics-build.md) — standalone compatibility and provider verification.
