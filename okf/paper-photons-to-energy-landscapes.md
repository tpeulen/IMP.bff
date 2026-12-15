---
okf_version: "0.2"
---

# Paper 3 plan: photons of FRET networks to energy landscapes (theory; state 2026-12-10)

**What this page is:** the plan for paper 3 of the owner's series (2026-12-10):
1. ucfret Bayesian networks: decays to distances (`/Users/tpeulen/dev/ucfret/okf/paper1-pinn-ucfret-plan.md`);
2. photon compression (draft `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/paper_photon_information/main.tex`);
3. **photons of FRET networks to energy landscapes: theory and controlled simulation (this page)**;
4. FRET networks to dynamic structures (`/Users/tpeulen/dev/imp.bff/okf/paper-photons-to-dynamic-structures.md`).

Paper 4's §0 assigns these claims to paper 3: which likelihood is exact (MMPP vs conditional), what hidden
brightness/volume, dead time and colour memory do, identifiability and overconfidence, and landscapes to rates.

Prototype folder: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/` (gitignored in imp.bff; own
local git repository). Results: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/`.
Source pages (okf, all in `/Users/tpeulen/dev/imp.bff/okf/`): `landscapes-from-burst-networks.md` (LB),
`network-fits-november-2026.md` (NF), `volume-models.md` (VM), `fret-network.md` (FN), `fret-landscape.md` (FL),
`bnp-confocal.md`, `smfret-photons-to-physics.md` (PP). Reviews:
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/reviews/code_cpp.md` and `.../reviews/code_scripts.md`.

**Read first:** §3 below. A large part of the September–October evidence was simulated with the faked sub-species
PIE simulator and must be re-simulated before it can be cited.

## 1. Working title and story

**Working title:** "What it takes to read an energy landscape from the photons of a FRET network: the exact
likelihood and what goes wrong without it".

**Story:**
- A FRET network is a set of single-pair constructs. Each pair is measured on its own molecules. The pairs share
  only the hidden process: a landscape U(q) with diffusion D(q), and one distance map R_k(q) per pair.
- Every photon (colour, microtime, gap to the previous photon) enters one likelihood: a Markov-modulated Poisson
  process (MMPP) over conformation × brightness (the passage through the focus) × dye states × instrument.
- That likelihood is exact only if it contains:
  - the count-rate term (the photon times carry state information);
  - the brightness/volume process;
  - the dye dark states;
  - the detector dead time;
  - a simulator free of artefacts such as colour memory, when it is tested.
- Controlled simulations show what each omission does. It does not show up as a bad fit. The fit turns it into
  wrong physics: split wells, ⟨R⟩ off by several Å, relaxation times off by up to 100×, destroyed landscapes.
- With the exact likelihood, a six-pair network pins U, D and the maps. What remains is genuine
  non-identifiability: exact mirror and gauge symmetries, mirrored cross-pair arrangements, and an estimation cost
  that makes Laplace and local samplers overconfident.
- Last step: rates and transition paths from the landscape. Report only mirror-invariant quantities.

**Novelty (owner rule 2026-11-23, NF §1):** do not reinvent Gopich–Szabo, H2MM/mpH2MM, burstML, BNP-FRET or
Dingeldein & Covino (arXiv:2608.21061, single-pair landscape; FL). New here: (1) one landscape shared across
separately measured constructs; (2) the controlled catalogue of what breaks the photon likelihood, with numbers.

## 2. Claims and evidence

Status key:
- **solid:** the evidence exists, uses a clean simulator, and nothing later contradicts it;
- **retracted:** shown wrong later (see §2.2);
- **needs rerun:** the number exists, but its data came from the faked PIE simulator (§3), or it is a single
  replicate where the paper needs several, or the fit was not checked for convergence;
- **missing:** not done.

Path abbreviation in this table only: `…/` = `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`.

### 2.1 Claims table

| # | Claim | Evidence (script, figure, result) | Status |
|---|---|---|---|
| 1 | The conditional arrival model (Gopich–Szabo / H2MM: photon factor E(s)/Λ_tot(s)) is misspecified for large burst data. It drops Λ(s)·e^{−Λ(s)τ}; Λ_tot varies ~7 % across states. The fit splits a 70 Å well into ~60 + 80 Å and beats the truth by 25 nats at 1× and 100 nats at 4× data (the gap grows with N). | Steps 15, 24. `…/2026_10_12_15_more_data.py`, `…/2026_10_12_24_exact_rate.py`; figures `…/results/2026_10_12_15_scaling.png`, `…/results/2026_10_12_24_compare.png`; LB §2 | **needs rerun**: data from 21 (`tttrlib_pie.py` sub-species PIE + 0.5 µs dead-time workaround). The single-factor control (conditional vs exact on photons drawn from a known MMPP, gap vs N) is **missing** |
| 2 | The exact MMPP α' = α·exp(DEAD·K)·exp((K − diag Λ)(τ − DEAD))·diag(E), first photon p0·f/(p0·Λ), fixes it: the truth then beats the split-well fits by 47–50 nats. | Step 24; LB §2 | formula **solid** (theory; C++ has it without DEAD as `FRET_ARRIVAL_FULL`, `/Users/tpeulen/dev/imp.bff/src/fret/FRETNetworkFilter.cpp:87-139`); the 47–50 nats **need rerun** (same data as 1) |
| 3 | The exact MMPP with constant brightness is not enough: it invents dark time (11.8 % donor dark time; conditional 0.0 %). Hidden brightness levels are required. With 3 levels the split gains only +4.3 nats, within the overfitting level (8). | C++ check d (`/Users/tpeulen/dev/imp.bff/examples/spectroscopy/fret_network_validation.py`, FN "Validation"); step 25 `…/2026_10_13_25_exact_rate_levels.py` (logs `…/results/2026_10_13_25_*.log`, no figure) | check d **solid** (bff simulator, one species per state); step 25 **needs rerun** (21's data) |
| 4 | Colour memory: the sub-species PIE simulation gives consecutive photons < 0.1 µs apart P(same channel and pulse) 0.70 vs 0.34 expected (excess decays with τ ≈ 0.07 µs). An HMM fits it as a fast two-state exchange (the split well). A 0.5 µs dead time removes it (gap 60 → 39–41 nats). | Step 21 `…/2026_10_12_21_dead_time.py`, `…/results/2026_10_12_21_corr.png`; LB §2 "Root cause 1"; `/Users/tpeulen/dev/tttrlib/okf/design/sim-light-dependent-rates-branch.md` | **solid** as a diagnosis of a simulator artefact. Its place in the paper: a simulation-fidelity lesson, not a property of real data. The comparison against tttrlib's one-species PIE mode is **missing** (branch not merged) |
| 5 | Two molecules in the focus (`molecules=6`) give fast A→B→A jumps (2.7 % of photon pairs < 5 µs apart jump ≥ 10 states; 0.01 % expected). Double-occupancy bursts are 2.0–2.3 %. | Steps 16, 17, 23; LB §2 | diagnosis **needs rerun** (faked PIE data). A model for two molecules is **missing** (PP §5 open item) |
| 6 | The estimator is sound: on photons redrawn from the model the fits beat the truth by only 8 nats and the well stays whole. | Step 18 `…/2026_10_12_18_model_bootstrap.py`, `…/results/2026_10_12_18_compare.png` | **solid** (model-drawn photons) |
| 7 | An unmodelled volume becomes wrong physics. With a 3-level brightness chain on SimEngine streams through real foci: ⟨R⟩ +1.2 Å (gaussian3d), +3.0 Å (Gaussian–Lorentzian), −1.4 to −5.7 Å (acceptor detection volume 1.3×); relaxation times off by up to 100×; the likelihood still improves. The volume carries 0.03–0.05 bits/photon. Cause: Gopich–Szabo conditions (I) and (II) broken. | Run 135 `…/2026_11_30_135_confocal_sim.py`, `…/results/2026_11_30_135_volume_finding.png`, `…/results/2026_11_30_135_score_ep0.json`, `…/results/2026_11_30_135_score_chroma1.3_ep0.json`; run 144; VM §1–2 | **solid** (tttrlib SimEngine, one species per state, no PIE, so no colour memory). Replicates: one truth (ep0) |
| 8 | A continuous volume model fixes it. Radial shells (153): the sphere case recovers all physics; the 3-level chain is 377 nats worse with E 0.33/0.82 vs 0.25/0.75. (ρ, z) grid with free κ (155): the elongated focus recovers everything, κ 3.09 (truth 3), E 0.249/0.750, 630 nats better than 3 levels; PIT lag-1 passes. Intensity E absorbs the volume error, lifetimes do not. | `…/2026_12_01_153_continuous_volume.py`, `…/2026_12_01_155_cylindrical_volume.py`; `…/results/2026_12_01_153_continuous.png`, `…/results/2026_12_01_155_cylindrical.png`, JSONs `…/results/2026_12_01_15{3,5}_{sphere,elongated}.json`; VM §3 | **solid** on one Brownian-dynamics truth per case (two-state, single pair). Not shown on a network |
| 9 | Colour-only Gopich–Szabo / H2MM and burstML are biased by a mismatched (chromatic, non-Gaussian) volume. | Study 147 designed: `…/2026_11_30_147_volume_mismatch.py` (untracked until 2026-12-10, untested); VM §4 | **missing** (never run) |
| 10 | Dye dark states must be inside the likelihood. Without them a blinking Alexa488/647-like pair destroys the landscape (U swings to −3…−6 kT, D dips 100×, map spikes +20 Å). The 864-state model is 51,400 nats better and recovers U, D, all six maps and the dye rates within ~7 % (e.g. S→T 49.4 vs 50, T→trans 211 vs 200). Shortcuts fail: a fixed POD basis is off by 1.4e4–1.1e5 nats (73); FRET-independent photophysics by 320–1730 nats (74). | `…/2026_10_27_42_photophysics_model.py` (its own exact-model `simulate`, 3414 bursts per pair), `…/results/2026_10_27_42_photophysics.png`; `…/results/2026_10_29_73_reduced.png`, `…/results/2026_10_29_74_factorised.png`; LB §5.1 | **solid** on exact-model photons, one replicate. Caveat: truth and model share the 3-level brightness chain and rates frozen at the focus centre |
| 11 | Blinking acceptor vs second conformer: without PIE and microtimes they tie (ΔlogL 0.2); with them the blinking model wins by 16.5 with one parameter fewer. | C++ check b; FN "Validation" | **solid** (bff simulator) |
| 12 | Microtimes narrow the bands: C++ check a 1.4–2× (rates, distances); torch 08/11 u(q) 1.8×, maps 1.3–1.4×. | C++ check a (solid); `…/2026_10_09_08_microtime_ablation.py`, `…/2026_10_10_11_hessian_fix.py` | check a **solid**; 08/11 **needs rerun** (faked PIE data from 03, no dead time) |
| 13 | A six-pair network (net6) gives one mode and recovers U, D and all six maps, including the path excursions: exact-model photons barrier 1.48 ± 0.55 kT (truth 1.47); tttrlib photons barrier 1.54 ± 0.60, D 1.67 (1.5). Two state reporters (pairs2) pick the right mode with much wider bands (1.02 ± 0.93). | `…/2026_10_19_33_hgbp1_network.py` (`…/results/2026_10_19_33_network.png`), `…/2026_10_26_36_tttrlib_network.py` (`…/results/2026_10_26_36_network.png`); LB §4 | 33 (exact MMPP photons) **solid**, one replicate; 36 **needs rerun** (faked PIE + dead-time workaround). "Within the bands" is weak because the Laplace bands are overconfident (claim 19) |
| 14 | Data volume decides whether the path shape is identified: at 400 bursts per pair the truth and sampled paths tie within ±10 nats; at 7200 bursts per pair (2 h at ~1 burst/s) the true path wins by 330–560 nats. | Step 61 `…/2026_10_28_61_hsgp_exact_hmc.py`, `…/results/2026_10_28_61_landscape.png`, `…/results/2026_10_28_72_av_7200_landscape.png`; LB §5.2 | **solid** (model photons), one truth; replicates **missing** |
| 15 | One Gaussian emission width per pair cannot represent AV distance distributions whose width changes along the path; the posterior bends two maps to compensate. A width varying along the path (Legendre K = 3) closes the gap (truth −6.0 nats from the median, inside the scatter). | Steps 76, 78, 80–82; `…/results/2026_10_29_78_spread_test.png`, `…/results/2026_10_29_82_spread_along_path.png`; LB §5.3, NF §12 | diagnosis **solid** (AV truth, model photons); width not in the sampler, coverage at 7200 bursts **missing** |
| 16 | Exact symmetries: q → 1 − q (reverse U, D and every map) gives identical logL; a monotone q-gauge g(q) leaves the data nearly invariant. Only gauge-invariant quantities are identified: joint distance distribution, relaxation spectrum, U at matched states. | Steps 28, 47; LB §3, §4 | **solid** (exact theory, checked numerically) |
| 17 | Separately measured pairs do not fix the cross-pair arrangement (which state of pair A goes with which of B). Mirrored arrangements fit equally; SMC ln Z(true) − ln Z(mirror) scatters −51 to +17 nats. Score only mirror-invariant quantities: per-pair p(R) KL, within-burst τ_i, t1, test photon likelihood. | Steps 99, 102; `…/results/2026_11_09_99_bnp_compare.png`; NF §5; PAPER_NOTES A4 | **solid** (model photons). Owner: "mirror landscapes are also allowed" (2026-11-10). Symmetry breakers (structural prior, coupling data) **missing** |
| 18 | Two pairs at low E: two sharp modes 13 nats apart in log posterior, separated by ~4000 nats; both predict held-out bursts equally (+5 ± 6 nats). An honest posterior keeps both. | Steps 28, 30, 32; `…/results/2026_10_14_30_curvature.png`, `…/results/2026_10_19_32_heldout.png`; LB §3 | **needs rerun** (21's faked PIE data) |
| 19 | Overconfidence is an estimation cost. Laplace with the empirical Fisher is overconfident (z sd 2.2–2.5; 47/48). The refitted true structure overfits by 30–40 bits and lands 15–58 bits worse on TEST, like the fits; its τ scatters 0.4–1.7×. SMC stays near one optimum. Coverage falls with brightness: τ 90 % coverage 0.93 (×0.5), 0.80/0.76 (×1), 0.65 (×2), 0.22 (×4); error floor 0.3–0.4 (ln); at ×4 the error is 13× the claimed sd. | Steps 47/48, 108, 109, campaign 102 (`…/2026_11_11_102_campaign.py`; `…/results/102_calibration.png`, `…/results/102_hgbp1_settings.png`; `…/results/102_campaign_state.json`); NF §2, §4 | diagnosis **solid** (model photons; 173 of 179 jobs; 6 failed with ln Z = −inf, not fixed). The fix (a sampler that reaches several optima) is **missing**. 104–108 outputs are not in the local `results/` (numbers only in `…/PAPER_NOTES.md`) |
| 20 | Honest τ error bars are open. Laplace is invalid (samples 11k–41k nats below the MAP instead of ~d/2 = 106–176). Per-photon Fisher widens the bars, but z stays 11–195. Preconditioned MALA and Gibbs stay at the MAP. The likelihood is multimodal: near-equal optima with pair-0 τ 3–6× apart (22.0 vs 6.4 µs, true 5.1). Tempered SMC collapsed to one lineage by β = 0.01. | Steps 123–126; `…/results/2026_11_24_124_tau_posterior.png`, `…/results/2026_11_24_125_tau_bias.png`, `…/results/2026_11_24_126_smc.png`; NF §3 | negative result **solid**; fix **missing** |
| 21 | What the photons resolve: the true 18-state network collapses to 7–9 effective states at < 2 bits; the whole kinetic network is worth ~50 bits on 2e6 photons. τ of 2 µs networks is not resolved (fits 0.06–39× at no cost): report "τ < few µs". | Step 106; PAPER_NOTES "106 summary" | **solid** as a measurement (model photons); its first reading ("search failure") is **retracted** (§2.2). Shared with paper 2 (§6) |
| 22 | Landscapes to rates. Splat model k_ij = D0·BC_ij·e^{−ΔU/2}: k_AB ≈ 1.0 in every hGBP1 setting; t_TP mostly 0.6–1.5× with wide intervals; t1 74 µs (70–167) vs truth 77 µs in the true arrangement. k_AB and t_TP are not mirror-invariant. | Steps 97, 99, 102; `…/results/102_hgbp1_settings.png`; PAPER_NOTES A3, A5 | **needs rerun**: from the overconfident sampler (claim 19); mirror-dependent. Per-pair projected reactive flux and TP-time distributions are **missing** |
| 23 | A learned network regenerates the data: E, τ, E-τ, microtime, gaps, BVA and photon ccf match as well as the truth refitted on TRAIN (+38 bits TEST, the yardstick); 117 K7/K12 and 118 K7 pass; 118 K12 fails (+414 bits, wrong E/τ landscape). | `…/2026_11_23_120_regenerate.py`; `…/results/2026_11_23_120_regen_br2_t0.png`, `.json`; NF §7 | **solid** for one truth at brightness ×2, NREP 12 |
| 24 | Conformational change during the excited state: the frozen-conformation emission errs by KL ∝ (κτ_D)² per photon (6e-4 nats at κτ_D 0.13; 0.034 at 1.3); no static model fits κτ_D ≈ 0.1–10. The excited-state operator is exact (1e-13 vs Van Loan; χ²/dof 0.93–1.04 vs Gillespie). | `…/2026_11_21_103_excited_state.py`; `…/results/2026_11_21_103_excited_state.png`; NF §9 | **solid**; not in 184 or C++ |
| 25 | Fixed-count burst truncation is exact (stopping rule ignorable; `TRUNC=150` keeps 94 % of photons). Burst *selection* biases unless P(pass \| θ) is modelled. | NF §6; PAPER_NOTES A2 | truncation **solid** (theory); selection-bias size **missing** (FN item 7) |
| 26 | Dead time: 0.5 µs (global) is an analysis trick against colour memory; real detectors have ~80 ns per detector. | LB §2; PP §4.3 claim 7 of paper 4 | real dead time in the likelihood **missing** (neither 184 nor C++). Note (not yet checked): exp(DEAD·K) blinds all channels; a per-detector non-paralysable dead time makes the dead window colour-dependent and needs its own operator |
| 27 | Brightness: one free scale per pair fixes D (2.35 ± 0.22 → 1.70 ± 0.24, truth 1.50) at ~0.3 M photons under the conditional model. Free level values under a weak prior gain +969/+1002 nats without moving the landscape. A two-stage calibration from acceptor-only photons does not transfer (2950 nats worse). | 04b/10/11 (CONTINUE.md table); 38, 40; FN item 2; LB §5.4 | **needs rerun** (faked PIE data; 04b without dead time). Superseded in substance by claims 3 and 7–8 |
| 28 | The single-pair C++ landscape model reproduces Dingeldein & Covino Fig. 2: barrier 5.50 ± 0.73 kT (true 5.00), D 1.71 ± 0.24 (1.5), 98 %/100 % of the landscape within 1σ/2σ (1.78 M photons). | `/Users/tpeulen/dev/imp.bff/examples/spectroscopy/fret_landscape_two_well.py`; FL "Validation" | **solid** (baseline for the comparison, not a new claim) |

### 2.2 Retracted or reversed conclusions, and what replaced them

| Claimed | Where, when | Retracted by | What holds instead |
|---|---|---|---|
| "Joint p(R1, R2) is not identifiable from separate single-pair bursts; not a search problem" | step 14, 2026-10-12; `CONTINUE.md` | step 15, same day | Misspecification (gap grows 25 → 100 nats with N): colour memory + dropped count-rate term (claims 1–4) |
| "pairs2 wrong modes 37–53 nats below the truth mode" | step 33 | step 34 | 33's fits were capped at 80 evaluations; converged gaps 26–35 nats ln Z |
| "pairs2 landscape is biased on tttrlib photons" | step 36 | step 38 | Within its own bands (barrier 0.74 ± 0.91 vs 1.47, z 0.8): precision, not bias |
| "Laplace bands too wide (coverage 98–100 %)" | step 37 | steps 47, 48 | Fits had started at the truth; converged Laplace is **overconfident** (z sd 2.2–2.5) |
| "56–61 deviations are sampler bias" | 56–61 | 61 | At 400 bursts per pair the photons cannot tell the paths apart (claim 14) |
| "72 is undersampled" | first reading of 72 | 76 | Emission-width mismatch (claim 15) |
| D ± 0.54 (04b); "microtimes add little" (08) | steps 04b, 08 | step 11, 2026-10-10 | Hessian bug from a linear emission table; C1 cubic table; D ± 0.24; microtimes narrow u(q) 1.8× |
| "One free brightness per pair is enough" | FN item 2 | FN correction 2026-12-10 | Only at ~0.3 M photons and under the conditional model; at ~1.2 M the exact model plus hidden levels are needed |
| "The conditional model is the safe default for bursts" | C++ header `/Users/tpeulen/dev/imp.bff/include/fret/FRETNetwork.h:444-448` | LB §2; FN correction 2026-12-10 | Unsafe at ~1 M photons per pair. Keep the C++ default only until brightness levels exist (check d) |
| "Exact MMPP is missing in the C++" | FN, LB §11 | `code_cpp.md` §1 item 4 | `FRET_ARRIVAL_FULL` is the exact MMPP; dead time and levels are missing |
| "10 Å prior with 64 particles selects the true arrangement" (+12, +17 nats) | PAPER_NOTES 2026-11-10 | 2026-11-12 | Seed 20 gives −7; ln Z(true − mirror) −51…+17: evidence does not decide (claim 17) |
| "Dim is better" (coverage at ×0.5) | 2026-11-14 | same entry | Trivial coverage from wide intervals |
| "Starts do not mix → pool starts with equal weights" (coverage 0.83–0.93) | 2026-11-16 | owner 2026-11-16 (no invented calibrations) | Diagnosis kept; equal pooling removed from the code |
| "Search failure: the truth-like description is ~70 bits shorter on held-out photons" | 106, 2026-11-22 | 108 + refit test, 2026-11-23 | Estimation cost: the refitted truth structure is as bad on TEST (claim 19) |
| 84 dye clouds | 84 | NF §12 | Invalid: `chi_table` folds mass beyond the grid end to 20 Å |
| 121 general net | 121 | NF §12 | Abandoned: binned inputs broke the raw-photons rule |
| "Emission mismatch at 81 is identifiability" | 80/81 reading | owner 2026-11-02 | Not identifiability: one width per pair cannot represent AV distributions (claim 15) |

## 3. Which results used the faked sub-species PIE simulator

**The artefact:** `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/tttrlib_pie.py` splits every
hidden state into four (pulse, channel) sub-species that switch at 5000 per ms. That gives colour memory (claim 4).
The fix is tttrlib's one-species-per-state PIE mode on branch `feature/sim-light-dependent-rates`
(worktree `/Users/tpeulen/dev/tttrlib-lightsim`, 2 commits, **not merged, not pushed**; status and merge steps in
`/Users/tpeulen/dev/tttrlib/okf/design/sim-light-dependent-rates-branch.md`). The branch also adds real
per-channel non-paralysable dead time, light-driven rates and saturation.

Traced from the imports (`grep tttrlib_pie`, data constants `DATA = m21.DATA`, `m36.SIM`) on 2026-12-10:

| Steps | Data source | Colour memory? | Action |
|---|---|---|---|
| 01–06, 08–11 (incl. 04b and its C++ fit 10) | `tttrlib_pie.py`, **no** dead time | yes, uncorrected | re-simulate before citing (claims 12, 27) |
| 15–25 (misspecification chain, exact MMPP, levels) | 17/21 data via `tttrlib_pie.py`; 21 onward with the 0.5 µs workaround | yes; removed by the workaround from 21 on | re-simulate; this is the core of claims 1–3, 5 |
| 26–32 (VB, ADF, mixture, two modes, held-out) | 21's dead-time data | workaround | re-simulate (claim 18); 26/27 are method negatives, SI only |
| 36, 38, 40 (net6/pairs2 on tttrlib photons, acceptor-only calibration, free levels) | 36's data via 03 (`tttrlib_pie.py`) + workaround | workaround | re-simulate (claims 13 second half, 27) |
| 41 chunks (photophysics on tttrlib photons) | `tttrlib_pie.py`, rates frozen at the focus centre | workaround | 42's cited result uses its own exact-model `simulate`, so claim 10 is not affected |
| 33, 34, 37, 42, 47–99, 102–130 (hGBP1 network, AV truth, splats, campaign, coding) | the model's own exact MMPP with 0.5 µs dead time (33 `simulate_pair`; 64/90 AV and BD truths) | no | not affected. Caveat: truth and model share the brightness chain, so these tests contain no real diffusion (stated in 135's docstring) |
| 135, 144, 153, 155 (volume) | tttrlib `SimEngine`, one species per state, no PIE; dead time by 21's rule on the times | no | not affected |
| 162, 189 (T4L twins, paper 4) | own numpy simulator; PIE pulse drawn per photon | no | not affected; twins have no dead time |
| C++ checks a–d, FL two-well | bff `simulate_fret_measurement` / Euler–Maruyama | no | not affected |

**Re-simulation once the branch lands:**
1. Merge the branch (its review lists: rebase on `dev`, fix the dipole-tensor conflict, warnings, tests, merge).
2. Switch `tttrlib_pie.py` to `settings.pie` with one species per hidden state and per-(pulse, channel)
   `decay_by_laser`. Keep the sub-species path selectable, so old results stay reproducible. Declare light-driven
   dye rates in `transitions[].light` only, not also in bff's K.
3. Rerun the 15 → 25 chain three ways: sub-species + 0.5 µs (old), PIE mode without dead time, PIE mode with
   80 ns per-channel dead time. Pass: colour memory gone (21's P(same) curve flat), and the conditional-vs-exact gap
   still grows with N. **If the gap shrinks once colour memory is gone, claim 1 must be rewritten.**
4. Rerun 36 (net6/pairs2) and 28–32 on the same simulator.

## 4. Role of the C++ models

- **What exists** (`code_cpp.md` §1–2):
  - `FRETLandscapeModel` (single pair, Dingeldein & Covino);
  - `FRETNetworkModel`: both arrival models (`FRET_ARRIVAL_FULL` = exact MMPP without dead time;
    `FRET_ARRIVAL_CONDITIONAL` = the default, `FRETNetworkFilter.cpp:459`), dye states as data (`FRETDye`),
    microtime groups, an exact TAC-bin kernel, Laplace (Fisher / observed / sandwich);
  - a bursts simulator with one species per state (no colour memory) and a burst search.
- **What is missing for paper 3:** dead time; hidden brightness levels or a volume factor; a presence factor
  (whole stream); the excited-state operator; a path-varying width; per-detector dead time.
- **Does a theory paper need them?** Not for the claims: a tested PyTorch reference implementation is enough, and
  the owner's rule is "C++ only once a design has settled" (2026-11-21). Three reasons to use them anyway:
  1. **An independent second implementation of the key comparison.** The C++ already has both arrival models side
     by side and a clean simulator. Claim 1's single-factor control can run in both.
  2. **Settled pieces:** the exact MMPP with dead time is settled; the review rates the dead-time change as small
     (`code_cpp.md` §4 item 5). Levels as a generic factor (item 6) are settled in structure, not in form
     (discrete levels vs continuous volume, VM §4).
  3. **Downstream:** `ProbeKineticsTerm` (`/Users/tpeulen/dev/imp.bff/src/probe/ProbeNetworkSelection.cpp:358`)
     uses the conditional model, so the paper's verdict changes pair selection.
- **Parity harness:** the only torch–C++ parity check is step 09
  (`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_10_09_09_bff_cpp_parity.py`, bridge
  `bff_cpp.py`, test `/Users/tpeulen/dev/imp.bff/test/landscape/test_fret_network_ports.py`), last run 2026-10-10:
  |ΔlogL| < 0.001 of 1.39 M, gradients to 0.002. Nothing ties the C++ to steps 12–190. For paper 3, revive it on
  a frozen clean dataset: for every ported part, "old likelihood reproduced exactly + gradient vs finite
  differences" (`code_cpp.md` §4 item 10).
- **Placement** (tttrlib MMPP primitive vs imp.bff network) is an open owner decision (`code_cpp.md` §3). Paper 3
  does not need it settled.

## 5. Missing pieces, in order

Effort figures are rough estimates for one person who knows the code (not measured). Compute runs on `ssh home`
(owner rule); 155 took 7.2 h + 4.9 h at 40 threads, a 102 campaign job up to 8 h.

| # | Piece | What exactly | Rough effort |
|---|---|---|---|
| 1 | **Land the tttrlib branch** | Steps in the branch page's review (rebase, tensor conflict + test, warnings, tests, perf notes, merge) | 2–4 days |
| 2 | **Switch `tttrlib_pie.py`** | §3 step 2; 11 files import it, ~11 more reuse the 0.5 µs workaround | 0.5–1 day |
| 3 | **Controlled exact-vs-conditional matrix** | Factors: Λ_tot spread across states (0 / 7 / 20 %), photons per pair (0.3 / 1.2 / 4.8 M), brightness model (none / levels / continuous), dead time (none / global / per-channel 80 ns), simulator (sub-species / PIE mode). Outputs: ΔlogL(fit − truth) vs N, ⟨R⟩, rates. ≥ 5 replicates. Also in C++ (§4) | 1–2 weeks + 1–2 GPU days |
| 4 | **Real dead time in the likelihood** | Per-detector non-paralysable dead time: derive the operator, test against the branch simulator | 3–5 days |
| 5 | **Volume: the two open studies** | (a) 147 (colour-only GS / H2MM / burstML under five foci); (b) 12-level chain (184 style) vs a (ρ, z) elongated chromatic truth (VM §4). Then one network case with a real volume | 1–2 weeks + home compute |
| 6 | **Re-simulate the network results** | 36 (net6/pairs2) and 28–32 on clean photons, with photophysics (42) and path-varying width (82) together; coverage at 7200 bursts per pair over ≥ 5 truths | 1–2 weeks + GPU days |
| 7 | **A sampler that reaches several optima** (or a per-optimum report with evidence) | NF §3, §13; fix the 6 failed campaign jobs; recalibrate coverage vs brightness | 2–4 weeks; research risk |
| 8 | **Landscapes to rates** | Mirror-invariant rate observables: per-pair projected reactive flux and TP-time distributions per start; τ_i(T = 1 ms) | ~1 week |
| 9 | **C++: dead time, level factor, parity harness** | `code_cpp.md` §4 items 5, 6, 10 | 1.5–3 weeks |
| 10 | **Burst-selection bias size** | P(pass \| θ) in the likelihood vs ignored, on the clean simulator | 3–5 days |
| 11 | **Provenance** | Each cited result: script, git revision, config, data file. 104–108 outputs are not in the local `results/`; Oct npz (627 MB) are local-only and gitignored | 2–3 days |

## 6. Figure plan

All figure paths below are in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/`.

| Fig | Content | Existing | Gap |
|---|---|---|---|
| 1 | Concept: separately measured pairs share U(q), D(q); per pair the MMPP over conformation × brightness/volume × dyes × instrument | none | new schematic |
| 2 | Conditional vs exact: ΔlogL vs N, split well, recovery with levels | `2026_10_12_15_scaling.png`, `2026_10_12_24_compare.png`, `2026_10_12_15_distance_space.png` | rerun on the clean simulator (§5 item 3) |
| 3 | Simulation fidelity: colour memory (P(same) vs gap) in sub-species vs PIE mode; dead time | `2026_10_12_21_corr.png` | new panel with the branch |
| 4 | Hidden volume: bias by focus shape; (ρ, z) model recovers; PIT lag-1 | `2026_11_30_135_volume_finding.png`, `2026_12_01_153_continuous.png`, `2026_12_01_155_cylindrical.png` | add 147 and the 12-level test |
| 5 | Dyes inside the likelihood | `2026_10_27_42_photophysics.png` | SI: `2026_10_29_73_reduced.png`, `2026_10_29_74_factorised.png` |
| 6 | Network design and data volume: net6 vs pairs2; 400 vs 7200 bursts per pair; emission width along the path | `2026_10_19_33_network.png`, `2026_10_26_36_network.png` (rerun), `2026_10_28_61_landscape.png`, `2026_10_28_72_av_7200_landscape.png`, `2026_10_29_82_spread_along_path.png` | replicates |
| 7 | Identifiability: mirror and gauge, mirrored arrangements, overconfidence vs brightness, multimodal τ | `2026_10_13_28_components.png`, `2026_11_09_99_bnp_compare.png`, `102_calibration.png`, `2026_11_24_125_tau_bias.png`, `2026_11_24_124_tau_posterior.png` | the fixed sampler (§5 item 7) |
| 8 | Landscapes to rates and regeneration | `102_hgbp1_settings.png`, `2026_11_23_120_regen_br2_t0.png` | mirror-invariant flux (§5 item 8) |

SI: excited-state operator `2026_11_21_103_excited_state.png`; model-drawn control `2026_10_12_18_compare.png`;
two modes `2026_10_14_30_curvature.png`, `2026_10_19_32_heldout.png` (rerun); retraction table (§2.2); the
simulator map (§3); C++ parity table.

## 7. Overlap with papers 2 and 4

- **Paper 2 (compression):** owns bits per photon, the information budget (149/152/159), codecs, microtime-gate
  rule (103 gates), MDL/lossy codes (104–118), and the information hierarchy numbers (PP §4.2: summed decays and
  colour windows lose the short state; only all photons without burst search recover it). Paper 3 cites the
  hierarchy as one sentence ("the kinetics level must read the photon sequence") and uses 106 (what the photons
  resolve) as an identifiability statement. Decide which paper shows 106's numbers.
- **Paper 4 (dynamic structures):** owns real data, the instrument model (I, G, H, afterpulses, timing shift), the
  184 pipeline, challenge twins, part K, T4L 5-44 and the 33 pairs. Paper 3 supplies the justification for 184's
  design (exact MMPP, levels, dye states, dead time) from controlled simulation. The volume finding is shared:
  paper 3 owns the controlled studies (135/153/155/147); paper 4 states whether 184's 12 levels pass them.
  T4L twins c7/c8 (a dark acceptor hides a 33 Å C3) are an identifiability example, but they stay in paper 4:
  they are 184 fits that have not converged (PP §4.7).
- **Paper 1 (ucfret):** no direct overlap. Shared lesson: a free instrument response invents short distances.

## 8. Risks

- **The core claim may weaken on a clean simulator.** Claims 1–3 rest on photons that carried colour memory
  (removed by a workaround). If the conditional-vs-exact gap shrinks in PIE mode, the headline changes. Resolve
  first (§5 items 1–3).
- **Novelty.** The count-rate term, volume effects and burstML are in Gopich's work; the single-pair landscape is
  Dingeldein & Covino. The new content must be the network and the quantified failure catalogue, not "exact MMPP".
- **Brightness levels vs real volume.** Most network results (33–130) use model-drawn photons with the same
  brightness chain as the fit. No network result has been tested against real diffusion.
- **Error bars are not calibrated.** Laplace and SMC are overconfident (claims 19–20); every "within 2σ" statement
  from Sep–Nov is optimistic until item 7 is solved.
- **Single replicates.** Claims 8, 10, 13, 14, 23 rest on one truth each.
- **Convergence is not recorded** for most Sep–Nov fits. Step 33's cap at 80 evaluations already produced one
  retraction. Check before citing; the 184 lesson (PP §4.7) applies.
- **Reproducibility.** Scripts import each other by module name (`code_scripts.md` §7); moving files breaks them.
  Some outputs exist only on home or not at all locally (104–108; 175).
- **Real dead time** (80 ns, per detector) is modelled nowhere yet.
- **Mirror symmetry** may make the landscape "result" a set of arrangements, which readers may find weak without a
  symmetry breaker.
- **Patent:** patent check by the owner before any manuscript.

## 8b. Formal proofs in Lean (owner decision, 2026-12-15)

**Owner, 2026-12-15:** paper 3 uses Lean for proofs ("tell paper 3 to use lean"). Recorded here by claude-code/Opus 5.5
from the ucfret paper 1 session. That session's assessment was that Lean helps little in paper 1, where the errors
were numerical and attributional. It does help here, because paper 3's central claims are exact statements about
likelihoods and symmetries, and a machine-checked proof makes them unarguable.

Toolchain: Lean 4 + Mathlib, through elan/lake. Not installed on the laptop as of 2026-12-15; Mathlib's prebuilt
cache is about 5 GB. Suggested place: a Lake project `lean/` inside the prototype folder
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/` (own local git; prototypes are exempt from the C++
rule). Pin the Mathlib version in `lake-manifest.json`. **The owner decides the location before setup.** Every
theorem is cited by name in the paper's `.tex`, and the paper states which claims are machine-checked and which are
numerical.

Candidate theorems, in order of value. Each corresponds to a claim in §2.1:

| Claim | Statement to prove | Notes |
|---|---|---|
| 2 | The exact MMPP photon likelihood: the forward variable α' = α·exp((K − diag Λ)τ)·diag(E) gives the probability density of the observed arrival times and colours. The first photon uses p0·f/(p0·Λ). With dead time, exp(DEAD·K) is the no-detection propagation over the dead window. | Matrix exponential and Markov semigroup; Mathlib has `NormedSpace.exp`. The hardest and most valuable one |
| 1 | The conditional (Gopich–Szabo/H2MM) likelihood equals the exact one iff Λ_tot(s) is the same in all states. Otherwise it drops the factor Λ(s)·e^{−Λ(s)τ}. | Follows from claim 2; makes the misspecification a theorem, not a simulation finding |
| 16 | Exact symmetries: q → 1 − q (with U, D and every map reversed) leaves logL unchanged. A monotone reparametrisation g(q) leaves the likelihood of the discretised chain unchanged up to the stated terms. Only gauge-invariant quantities are identified. | Algebraic; good first target |
| 17 | The mirrored cross-pair arrangements of separately measured pairs have identical likelihood, so no data from separate pairs can tell them apart. | Product-likelihood argument; short |
| 25 | Fixed-count burst truncation is ignorable: the stopping rule does not depend on the parameters, so the likelihood is unchanged up to a constant. Burst *selection* with P(pass \| θ) is not ignorable. | Likelihood principle; short |
| 24 | The frozen-conformation emission differs from the excited-state operator by KL = O((κτ_D)²) per photon. | Asymptotic bound; harder (analysis) |

Not for Lean: anything numerical, such as the nats gaps, coverage, the overconfidence z, or the "7–9 effective
states". Those stay numerical results, with the fit statistic and convergence rules.

## 9. How to continue

1. Read LB §2, §6; NF §2–5; VM; this page's §3.
2. Land the tttrlib branch (§5 item 1) and switch `tttrlib_pie.py` (item 2).
3. Run the controlled matrix (item 3) on home, one GPU job at a time; first the 15 → 25 chain three ways.
   Update claims 1–3 in §2.1.
4. Run 147 and the 12-level volume test (item 5).
5. Re-simulate 36 and 28–32 (item 6); then the sampler work (item 7) and the rate observables (item 8).
6. Port dead time and the level factor to C++ only after items 3–5 settle; revive the step-09 parity harness then.
7. Keep this page's status column current; record retractions in §2.2 the day they happen.
8. Run notes: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/log.md` (to step 97),
   `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/PAPER_NOTES.md` (98 onward),
   `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/IDEAS.md` (sampler and speed ideas).
