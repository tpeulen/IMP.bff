---
okf_version: "0.2"
---

# Bayesian nonparametrics from the Pressé group, reimplemented (prototype runs 171–175, December 2026)

**Status:** a side route. These methods were tried as physics models and as the FCS-preserving "outside" model of
a codec. For the physics, the photon-by-photon Gopich-type model on all photons took over (runs 179 → 184; see
§6 and [smfret-photons-to-physics.md](smfret-photons-to-physics.md)).

Code: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/` (gitignored here; own git repository).
- `2026_12_02_171_bnp_confocal.py`: BNP-FCS sampler and codec outside model.
- `2026_12_02_172_bnp_burst_smfret.py`: single-photon BNP smFRET.
- `2026_12_03_173_bnp_diag.py`: ground-truth diagnosis and published benchmark.
- `2026_12_05_174_bnp_species_decays.py`: species over bursts.

Results are in `PAPER_NOTES.md` sections 171/172/173 and 174-176.

**Literature notes** (written from the full texts and supplements; they flag printed errors):
- `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/literature/jazani2019_bnp_fcs.md`: error in SE77 sign.
- `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/literature/tavakoli2020_prx_single_photon.md`: errors
  in the filter and backward weights.
- `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/literature/saurabh2023_single_photon_smfret.md`:
  errors in S29 and S40–43.

## 1. Rule: reproduce the published setup first

When a published method seems to fail, first run it on the paper's own setup, with its fixed parameters and priors.
The early failures of 171 were all our own deviations from the paper. They were not the method's. (Owner,
2026-12-04: "run more on BNP, it is published after all. I don't believe that it does work that badly.")

## 2. BNP-FCS (Jazani et al. 2019; Tavakoli et al. 2020) as run 171

**Model:**
- **Molecule pool:** beta-Bernoulli, N = 20, q ~ Beta(α/N, β(N−1)/N).
- **PSF:** 3D Gaussian exp(−2(x² + y²) − 2z²/κ²), in units of w_xy.
- **Motion:** free Brownian motion with variance 2DΔt per coordinate.
- **Likelihood:** exact Poisson on time bins.
- **Sampler, one Gibbs sweep:**
  - particle Gibbs with ancestor sampling (PGAS) per active molecule;
  - conjugate and non-centred moves for D;
  - Gibbs flips of the molecule loads and a conjugate draw of q;
  - Metropolis–Hastings for μ_mol and κ;
  - concentration from the N¹ estimate (Jazani SE 20–23).

**The first synthetic check failed (2026-12-03).** Truth td 0.58 ms, κ 5, N 0.3. Result: td 0.189 ± 0.053 ms,
κ 29.5 (at the prior bound 30), μ 67.8 k (60 k), N_FCS 0.218.

**Ground truth showed where (run 173).** Windows were simulated with known paths. The exact log L at the **true
paths** peaks sharply at the true κ and D (κ 30: −10,600; D ×2: −4,000). So the model and likelihood were right, and
the sampler and priors were wrong. Started at the truth, the chain still drifted (κ 5 → 6.7 in 50 sweeps): a prior
effect, not only poor mixing.

### 2.1 The four bugs, each fixed and re-tested

| # | Bug | Effect | Fix |
|---|---|---|---|
| 1 | load q drawn per window, Beta(1/N, (N−1)/N): about one molecule per window whatever the data | dim out-of-focus molecules switched off; their light re-explained by larger κ and μ | one global load q for all windows (one sample, one concentration) |
| 2 | start-position prior sd (3, 3, 40) w | pool full of molecules that never reach the focus | uniform physical start box (a Gaussian (2, 2, 2κ) helped but biased μ −19 %, N +26 %) |
| 3 | box x, y ±4 w too small for 2 ms windows | molecules enter from outside, D forced up (td 0.35 vs 0.58 ms) | half-width ≥ focus + 4 rms steps √(2DKdt): ±7 w |
| 4 | z box ±4κ | the start prior of every dark active molecule depends on κ (−n log f per move plus a support wall), so κ froze at its start value; hidden when started at the truth (σ_κ 0.01 was the tell) | z box fixed at ±60 w |

**Also:**
- 2 ms windows (K 100, W 512).
- A joint κ/z move was added but left off: the dark paths' z steps pin it.
- D is not redrawn from its prior while no molecule is active.

**After the fixes:**
- **Dilute case** (N 0.03, like the twins and real data; chain started at κ 15, td 1.25 ms): td 0.51 ± 0.06 ms
  (0.58), N 0.030 (0.030), μ 69 k (60 k). **κ 20.8 ± 1.7 (5): κ is not identified from dilute 2 ms windows.** The
  same happens in FCS: the twin's own FCS fit also hits κ 20.
- **Dense case** (N 0.3, κ-scaled box, started at the truth): td 0.53, κ 5.4, μ 64 k, N 0.29.

### 2.2 The published benchmark reproduced (2026-12-04)

Setup of Jazani 2019 Supplementary Tables 5/6:
- focus w_xy 0.3 µm, w_z 1.5 µm, **κ fixed at 5**;
- box ±2/±2/±3 µm;
- D 10 µm²/s, μ 5e4, background 1e3;
- 100 µs bins, one 0.1 s trace, pool 50;
- the published priors.

Ours used exact-Poisson PGAS paths instead of their Anscombe EKF/UKF.

| D move | chain from D 2.7 | chain from D 45 | truth | paper |
|---|---|---|---|---|
| start-anchored non-centred | 47–66 w²/s | 230 w²/s | 111 w²/s | |
| **peak-anchored** non-centred | **11.3 ± 1.5 µm²/s** | **14.4 ± 3.3 µm²/s** | 10 µm²/s | 9.2 ± 2.8 µm²/s |

With the start-anchored move the two chains never met in 300 sweeps.

The peak-anchored move works as follows. It stretches the paths about their brightest bin and includes the
start-prior ratio. It rejects the proposal if an active molecule's brightest bin moves, which keeps the move exactly
reversible.

Other results:
- μ 46–47 k (50 k).
- N_FCS from N¹ is 0.37 vs the box expectation 0.16. **Open.**
- Figure: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/2026_12_04_173_published_benchmark.png`.
- Sampler fixes: `.../results/2026_12_03_173_sampler_fixes.png`.

**Conclusion:** BNP-FCS works as published once it is implemented faithfully and mixes.

### 2.3 On a T4L twin

Twin 5-44, 1 s of photons, 50 % background: td 0.33 ± 0.06 ms (0.58), N 0.036 (0.026), μ 51 k (61 k).

This misspecification is expected. The summed green + red brightness depends on the FRET state: C3 is about 1.6×
dimmer, with 4 µs / 230 µs flicker. The sampler reads that as faster diffusion. With the peak-anchored D move (v2)
the twins gave td 0.584/0.592/0.633 vs truth 0.580/0.641/0.681 ms (v1 was 35 % short).

## 3. 171 as the outside model of the padded-burst codec

The padded-burst hybrid ([photon-information-and-coding.md](photon-information-and-coding.md) §5) fails FCS because
its outside model is a Poisson count per second. Run 171 replaces it.
- **Encoder:** stores BNP-FCS posterior draws: 32·(4·min(n_draws, 64) + 8) bits.
- **Decoder:** simulates the box from one draw, with colours from the decoded bursts and buffer background.

**v1 bench (8 pairs, old D move, 2026-12-05):**
- Fano improves: twins 100 µs 0.39 → 0.75 and 10 ms 0.52 → 0.75; real 0.24 → 0.62 / 0.30 → 0.38.
- Worst ACF failures halve, but the ACF pass rate is only 0.12 (real) / 0.25 (twins).
- Bursts are unchanged (2–8 extra per pair).
- Figure: `.../results/2026_12_04_167_network_codecs_bnp_v1.png`.

**Decoder lessons (twin 5-44; per-lag figure `.../results/2026_12_05_173_acf_twin1_5-44_tails.png`):**
1. **Condition on "no burst" by resampling** the simulated stretches that contain a burst. Do not cut holes
   (photons 302 k vs 305 k real).
2. That alone fits the ACF to 3 ms but is −5 to −9σ at 5–50 ms, as are padded bursts alone. The burst molecule does
   not vanish when its burst ends. **Continue each burst molecule's Brownian path** (fitted D, μ, κ) from the focus
   edge, for 100 ms after the burst end and before the burst start, in the burst's own channel mix.
3. Those continuations *are* box molecules. **Thin the box density by their share** of the measured outside molecule
   photons. The analytic μρ(π/2)^1.5 κT overestimates after conditioning (−8 % photons, ACF +3 to +7σ at 0.3–30 ms).
   Result: box factor 0.19, i.e. 81 % of the outside molecule light is burst-molecule continuation.

**Final 5-44:**
- ACF max |Δ|/σ 4.1 (experiment vs experiment 4.6; padded bursts 15.5); CCF 3.9 (5.1); sCCF 3.4 (4.3).
- Photons 309 k vs 305 k.
- PDA, E and TCSPC unchanged.
- Fano at 10 ms is still off (1.7 vs 0.13).
- Size: 5.77 bits/photon.

## 4. Single-photon BNP smFRET (Saurabh et al. 2023, parts I–III) as run 172

**Model:**
- A reversible continuous-time HMM: Q_ij = S_ij π_j, eigendecomposition of the symmetrised matrix.
- A truncated stick-breaking prior on states, Kmax 6.
- Per-burst forward likelihood with expm(Δt Q) between photons.
- Donor decay τ_DA = τ_D0 (1 − E) and a sensitised acceptor, with the measured IRF.
- Crosstalk χ; background from the buffer.
- Mean-field Gaussian variational inference with Adam, on the XPU.
- Speed: about 1.6 s per step for 1312 bursts.

**Results on twin 5-44 bursts** (truth E 0.755 × 0.82 and 0.976 × 0.18, τ_D0 4.0 ns):

| Variant | result |
|---|---|
| no distance distribution | 5 states, τ_D0 2.4 ns, χ 0.08 (truth 0) |
| per-state Gaussian R/R0 width | E 0.57–0.63 split over 4 states plus 0.95; τ_D0 2.7 ns, γ 0.49 |

The method over-splits. The twins have no donor-only molecules, so τ_D0, γ and E are only weakly separable. Open,
and not pursued.

## 5. Species BNP-FCS (run 175, 2026-12-05)

Run 171 generalised to colour streams (windows × bins × colours), with species labels per pool molecule (exact
Gibbs) and a brightness per species. One stream and one species reduce to the published model.

Synthetic two-species check (q192, dilute):
- td 0.64 ms (0.58);
- brightness 47 k / 35 k (truth 80 k / 30 k);
- weights 0.79 / 0.21 (0.5 / 0.5).

**The species were not resolved.**

## 6. Why the Gopich route took over

Measured basis (PAPER_NOTES 174–176):
- **Where the information is:** 0.18–0.35 bits/photon. About 85 % is the passage through the focus (BNP-FCS
  territory) and about 15 % the conformation (Gopich territory).
- **Cost:** a Gopich-type ln L of 2 M photons takes 4.5–23 s on the XPU. BNP-FCS takes 0.6–1.9 h per 1 s of data.
  That makes Gopich about 10³–10⁴× cheaper per photon.
- **Where each fails:** Gopich with an ideal focus leaves 0.03–0.05 bits/photon unexplained (run 135;
  [volume-models.md](volume-models.md)). BNP-FCS with one brightness misfits species mixtures (PIE twin td 0.24 vs
  0.58 ms).
- **Physics from photon sums fails:** a burst-plus-BNP-FCS model let distances run to negative values (run 181).
  Summed species decays lose the short state (runs 176–180).
- **Gopich on all photons succeeds (run 179):** hidden brightness levels, 64 colour × TAC symbols, no burst search,
  on twin 5-44 with PIE.

  | Quantity | result | truth |
  |---|---|---|
  | short state | 26.6 ± 0.6 Å | |
  | share | 18.5 ± 0.8 % | |
  | rates | 0.82 / 3.62 per ms | 0.79 / 3.58 |
  | main state | 43.4 ± 0.2 Å | 42.3 Å |

  The lesson recorded there: the kinetics level must read the photon sequence, not species sums.

That model grew into 184, the automated pipeline. BNP-FCS stays useful only as an FCS-preserving outside model for a
codec (§3), if that line is resumed.

## 7. Open items

- N_FCS from N¹ (0.37 vs 0.16 on the published setup).
- κ is not identifiable from dilute windows: it would have to be fixed from a calibration (dye FCS), not inferred.
- Fano at 10 ms in the codec decoder (1.7 vs 0.13).
- The two-species model does not resolve species (175).
- Run 172's over-splitting.

## See also

- [smfret-photons-to-physics.md](smfret-photons-to-physics.md): the Gopich-type pipeline (184) that superseded this route.
- [photon-information-and-coding.md](photon-information-and-coding.md): the padded-burst codec and the information
  budget that motivated the comparison.
- [volume-models.md](volume-models.md): grid-based volume models in the Gopich-type likelihood.
- [t4l-network-data.md](t4l-network-data.md): twin 5-44 and the real data.
