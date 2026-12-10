---
okf_version: "0.2"
---

# Network fits on simulated bursts: identifiability, error bars, brightness, regeneration (Oct 28 - Nov 25, 2026)

This page records the prototype work between the October items in
[fret-network.md](fret-network.md) and the December pipeline in
[smfret-photons-to-physics.md](smfret-photons-to-physics.md). The compression and information results of the same
period (runs 104-130) are in [photon-information-and-coding.md](photon-information-and-coding.md), section
"November 2026 (runs 104-130)".

- **Folder:** `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`. It is gitignored in imp.bff and has
  its own local git repository. Nothing from this period went into the imp.bff, tttrlib or chisurf sources.
- **Run-by-run record:**
  - `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/log.md` covers steps up to 97 (2026-11-09).
  - `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/PAPER_NOTES.md` covers 98-130 (sections A1-A6 and
    the dated entries 2026-11-10 to 2026-11-26).
  - `CONTINUE.md` in the same folder stops at mid-October.
- **Test system:** hGBP1 with 6 FRET pairs (18-496, 254-525, 254-570, 18-570, 525-570, 254-540). Each pair is
  measured in its own bursts. There are also synthetic "splat" truths. Photons are scored with the exact Gopich
  photon-by-photon likelihood (MMPP forward filter with an adjoint gradient, scripts 70/71).

## 1. Owner rules set in this period

| Rule | Date | Source |
|---|---|---|
| Never run compute on the laptop, not even a no-op `python3` or `py_compile`. Subagent briefs must say so. The laptop only does rsync/scp, git, editing and viewing figures. | 2026-11-05 | owner message 11-05 11:00 |
| Heavy work runs on `ssh home`. Always use the GPU there (`CPU=0`), one GPU job at a time, with jobs queued one after another. | 2026-11-24 | owner message 11-24 11:58 |
| Nets read **raw photons**: exact Δmacrotime, microtime and channel. No hand-made features and no binned or coded inputs unless the owner asks for them. Ask before any substantive design choice. | 2026-11-24 | owner messages 11-24 06:21-06:23 |
| "Do not invent calibrations! Must be all based on photon counts and physics." No hand-set weights and no post-hoc pooling or inflation. | 2026-11-16 | owner message 11-16 07:27 |
| For prototyping, stay at the PyTorch level. C++ comes only once a design has settled. | 2026-11-21 | owner message |
| **Novelty decision:** do not reinvent established methods (Gopich/H2MM/mpH2MM, Viterbi, BNP-FRET, ICL/BIC, bootstrap). The new parts are (1) the network/free-energy landscape shared across FRET constructs and (2) the compression idea. | 2026-11-23 | owner messages 11-23 05:41-05:44 |
| "The physical model IS the compression of the data." Use "lossy compression, collapse to physics". The objective is rate constants, not simple binning. Lossy codes must keep at least 99 % of the kinetic information ("84 % is not enough"). | 2026-11-21 to 11-23 | owner messages |
| "Need exact first, keep JEPA as idea." | 2026-11-22 | owner message |
| Error bars are always required. A basis fitted on the same data, or a data split for the basis, is "cheat"-like for a paper. | 2026-11-09 | owner messages 11-09 04:57, 05:08 |
| Method rules for the path line: no structural model ("not general, has sampling problems"), no full AV dye-diffusion model, stay analytical and fast. Priors: "generally no prior; special cases e.g. endpoints from X-ray, a modelled transition path". Keep sequence connectivity, including label sites that are not in the FRET network. Keep the 2 h measurement level (7200 bursts per pair). | 2026-11-01/02 | summaries 11-02 |
| The dye width is unknown. It must not be fixed to AV values. | 2026-11-04 | owner message 11-04 09:12 |
| Mirrored landscapes are allowed: "the dataset cannot distinguish mirrors". | 2026-11-10 | owner message 11-10 02:39 |
| The side line on MFD with cheap diode excitation is **confidential**. | 2026-11-09 | owner |

## 2. Overconfidence: the verdict and its two reversals

**Verdict (2026-11-23): estimation cost.** Several network descriptions fit the photons about equally well. The
spread of τ between them is genuine uncertainty at this data size. The SMC stays near one optimum, so its intervals
are too narrow.

| Date | Claim | Status |
|---|---|---|
| 2026-11-16 | "Starts do not mix." SMC from the padded truth gave τ coverage 17/36 and moved to a coarser network (K_eff 2-11 vs K_truth 9-18). Posterior particles fit the training photons as well as the truth (−ln L within about 6 nats). Pooling starts with equal weights raised coverage to 0.83-0.93. | The diagnosis stands. Equal pooling was **removed** under the no-invented-calibrations rule. |
| 2026-11-22 | "Search failure" (106). On held-out photons the truth-like description was about 70 bits shorter than the fits, so the optimiser was thought to miss a better basin. | **Wrong.** That comparison gave the un-refitted truth an unfair advantage. |
| 2026-11-23 | "Estimation cost" (108 + refit test). | **Current.** |

**The deciding test (2026-11-23, PAPER_NOTES "CORRECTION of the 11-22 correction").** The collapsed truth structure
was refitted on the same FIT photons as the fits. Δ bits are relative to the true network.

| Truth | Collapsed K7, not fitted: FIT / TEST | Same structure refitted: FIT / TEST | Random K12 fit: FIT / TEST |
|---|---|---|---|
| t0 ×2 | +1.5 / +2.1 | −39.6 / +48.2 (τ 0.64-1.46×) | −32.9 / +68.3 |
| t4 ×2 | −0.2 / +3.9 | −32.3 / +14.6 (τ 0.42-1.26×) | −32.5 / +20.6 |
| t0 ×4 | +1.3 / +3.0 | −33.2 / +34.7 (τ 0.57-1.07×) | −19.8 / +32.9 |

The truth's own structure, once refitted, overfits by 30-40 bits and lands 15-58 bits worse on TEST, like the fits.
Its τ scatters 0.4-1.7×. The un-fitted collapsed truth only looked better because it never paid the estimation cost.

**Target width (109, 2026-11-23).** Refits of the collapsed K7 truth on fresh datasets simulated from the truth:

- pairs 1-3: τ/τ_true 0.74-1.76;
- pairs 4-6: τ/τ_true 0.8-1.2;
- t1: 0.92-1.12.

The SMC at KMAX = 7 underfits (K_eff ≈ 2, τ pulled to t1). That run was stopped after the novelty decision.

**Lesson.** Compare candidate descriptions only after each has been fitted on the same photons, and score them on
held-out photons.

## 3. τ error bars: an open problem

The state on 2026-11-25 (PAPER_NOTES "123/124" and "124 (MALA + Gibbs) and 125"):

- ⟨R⟩ per pair is calibrated in every encoding (|z| ≤ 0.6).
- Laplace τ bars are overconfident for every encoding, with |z_lnτ| 6-170 (123).
- **Per-photon Fisher.** The owner asked for "by photons, not burst groups; fast". It is implemented:
  - s_j = ∇ ln P(photon j | past) is a martingale difference, so F = Σ s sᵀ;
  - F is estimated with 64 Rademacher projections in one batched backward pass;
  - the bars widen (ln τ sd 0.1-0.3), but z stays 11-195.
- **Laplace is invalid here.**
  - Laplace samples lie 11k-41k nats below the MAP, where a Gaussian would give about d/2 = 106-176.
  - In those samples, 87-98 % of the distance variance sits in modes slower than 1 ms, so τ hits the 1000 µs window
    ceiling.
  - Cause: near-dead splats have almost zero curvature at the MAP and a cliff once they gain weight.
- **MCMC.**
  - Batched preconditioned MALA (16 chains × 1000 steps, 2 M photons, XPU fp32) stays at the MAP's τ: z 1.9-7.1 (K7).
  - Metropolis-within-Gibbs on near-dead splats gives the same result.
  - The posterior is flat with walls, so ln p − ln p(MAP) ≈ −d/2 is not a valid convergence check.
- **The likelihood is multimodal (125).** Optima of near-equal height have pair-0 τ 3-6× apart:

| Code | ln L(MAP K7) − truth | ln L(MAP K12) − truth | Descent from the truth | Pair-0 τ: MAP K7 / truth basin |
|---|---|---|---|---|
| fixed:24:0 | +0.2 | +17.5 | +22.7 | 22.0 / 6.4 µs (true 5.1) |
| fixed:8:8 | +6.7 | +17.2 | +18.0 | 20.4 / 3.6 µs |

- A tempered SMC (126, 2026-11-26, K7) collapsed to one lineage by β = 0.01.
- **Needed:** a sampler that reaches several optima, or a report of τ per optimum with its evidence.

## 4. Brightness campaign (102)

**Question** (owner, 2026-11-12): how does the result depend on the count rate per molecule? The brightness factor
scales `lnb` and the burst photon counts together.

**Final result** (2026-11-21; 173 of 179 jobs done). Starts are evidence-weighted. Columns: τ_i 90 % coverage, t1
coverage, median width ln(q95/q05) and median |ln(true/median)|.

| Set | n | τ coverage | t1 coverage | Width | Error |
|---|---|---|---|---|---|
| brightness ×0.5 | 9 | 0.93 | 0.78 | 3.25 | 0.48 |
| ×1, 2 starts | 20 | 0.80 | 0.55 | 1.84 | 0.39 |
| ×1, 4 starts | 66 | 0.76 | 0.73 | 1.58 | 0.44 |
| ×2 | 10 | 0.65 | 0.70 | 0.85 | 0.30 |
| ×4 | 6 | 0.22 | 0.33 | 0.28 | 0.39 |
| 900 / 1800 bursts | 10 / 10 | 0.78 / 0.83 | 0.50 / 0.60 | 2.95 / 2.11 | 0.71 / 0.45 |

- The width shrinks about 2× per doubling of brightness. The error floors at about 0.3-0.4 (ln).
- Overconfidence therefore grows with brightness: at ×4 the error is 13× the claimed sd. The cause is in §2.
- "Dim is better" (owner, 2026-11-14) is trivial coverage from wide intervals.
- Six jobs failed with SMC ln Z = −inf at step 0 (broken Hessian at the MAP). This was not fixed.
- Also from the campaign: k_AB ≈ 1.0 in every hGBP1 setting, and t_TP mostly 0.6-1.5× with wide intervals.

**How to run.**

- **Script:** `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_11_102_campaign.py run|status`,
  in tmux session `campaign` on home. It drives
  `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_09_99_bnp_splats.py calib`.
- **Base environment:** `CPU=0 CKPT=16 CHUNK_MAX=32 GRAD_CHUNK=32 TRUNC=150 KMAX=21 FUSED=1 MASS=1 LEAP=4 MOVES=3
  PARTICLES=32`. The 1800-burst jobs need `CHUNK_MAX=8 GRAD_CHUNK=8 CKPT=8`; larger chunks hung out of memory.
- **Job groups** (interleaved):
  - `prior`: G0 sd 5-20 Å;
  - `calib_a`/`calib_b`: truths 0-79;
  - `bright`: `BRIGHT=0.5,2,4`, `TRUNC=int(150*b)`, `RUN_TAG=_br{b}`;
  - `datasize`: 900/1800 bursts;
  - `sampler`: LEAP/PARTICLES variants;
  - `trunc`: 100 and 0;
  - later `diag`, `s4_*`, and `calib4` with `CAL_STARTS=6,8,12,16`.
- **State and logs:**
  - state: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/102_campaign_state.json`;
  - per-job logs: `.../results/102_campaign_logs/`;
  - supervisor log: `.../results/102_campaign.log`.
- **Watchdog:** a job is restarted when its log is silent for `STALL_MIN` = 60 min. `MAX_HOURS` = 8 per job,
  `RETRIES` = 2.
- **Abort guard in `smc`:** it raises when there are more than `SMC_MAX_STEPS` (400) steps, when ln Z is not
  finite, or when ε < 1e-5. It was added after an endless NaN loop (λ stuck at 0, log still growing) cost about 17 h
  of GPU time.
- **Figures:** `results/campaign_fig.py` writes `results/102_calibration.png` and `results/102_hgbp1_settings.png`.

## 5. Mirror-image non-identifiability and the scoring rule

- Each FRET pair is measured on its own molecules, so the likelihood factorises over pairs. The data fix each
  pair's p(R) and the relaxation of its distance signal. They do not fix which state of pair A goes with which state
  of pair B.
- **Observed (99, 2026-11-10).** Starts 0 and 2 converged to mirrored arrangements (e.g. 18-496 vs 18-570 basins at
  (60, 75)/(76, 50) instead of (58, 52)/(77, 75)).
- **SMC evidence does not decide.** ln Z(true) − ln Z(mirror) scatters from −51 to +17 nats across settings and
  seeds. The earlier claim "the 10 Å prior with 64 particles selects the true arrangement" was retracted on
  2026-11-12.
- **Scoring rule.** Score only mirror-invariant quantities against a truth:
  - per-pair p(R_i) KL;
  - within-burst relaxation τ_i(T = 1 ms) = Σc²(1−e^{−|λ|T})/|λ| / Σc²;
  - t1;
  - the test photon likelihood.

  Joint-space KL, k_AB and t_TP between the truth's end-state regions are not mirror-invariant. Report them per
  arrangement.
- **What could break the symmetry:** a structural prior (3D label geometry, sequence restraints), data that couple
  pairs (shared dye sites, three-colour FRET), or different relaxation spectra (weak here).
- This extends the October finding for two pairs in [fret-network.md](fret-network.md) and its folder's
  `CONTINUE.md` (scripts 12-14: the joint p(R1, R2) is not identifiable).

## 6. The BNP splat sampler (99) and its bugs

**Model** (owner design of 2026-11-09):

- an overfitted mixture of Gaussian "splats" in 6-D distance space with full covariances;
- π ~ Dir(α/K), α sampled with ln α ~ N(0, 1.5²);
- rates k_ij = D0·BC_ij·e^{−ΔU/2}, where BC is the Bhattacharyya overlap and π = softmax(−U);
- base measure G0 from 3D configurations of the 7 stripped-AV label blobs (crystal frame + N(0, 15²) Å per
  coordinate);
- re-placement moves for dead splats (π < 1e-3);
- one tempered SMC per start (Laplace q → HMC in whitened coordinates), evidence-weighted.

KMAX is 21 because the fused kernel needs n ≤ 64 states.

**Bugs that matter for a methods section** (PAPER_NOTES A3):

1. **The Laplace q floor pinned the dead splats.** A flat curvature floor of 1 made re-placement fail at every
   tempering step, so "let the data decide K" was off. Fix: q at prior width for dead-splat coordinates. Afterwards
   4-16 of 32 re-placements were accepted per step.
2. **Dead splats broke the slowest relaxation time.** Re-placed far away with almost no overlap, they made t1
   meaningless (1e7-1e13 µs). Fix: kinetics on occupied splats only, and the within-burst τ_i as the primary
   observable.

**Other lessons from 91-99:**

- **Splat representation.** The 24-splat truth is reproduced at +12.6 nats. Putting the dye spread inside the
  kinetic overlap cost +717 nats, so keep the conformational Σ and the per-pair dye sd separate.
- About 5 splats reach the truth's likelihood (+3.4 nats). SMC ln Z is best at K = 3: −5371678.9, vs K4 −686.0, K5
  −721.8, K6 −784.0 (offsets of −5371000).
- **Fixed-count burst truncation** (`TRUNC = 150`) is exact. A stopping rule on the photon count is ignorable. It
  keeps 94 % of the photons and cut SMC steps from 45 min to 2-7 min. Burst *selection* biases the result unless
  P(pass | θ) is modelled.
- **Joint MAP over the Dirichlet α is biased high.** The log prior grows like ((K−1)/2) ln α. Example: MAP α 735 vs
  posterior 126-223.
- **A basis fitted on the same data gives overconfident posteriors.** bmsm on the fill K128 basis: t1 63-74 µs,
  truth 77 µs outside.
- Negative results: AlphaZero/self-play search (95/96: no or weak learning, paired gain +0.05 / −0.27 nats); union
  fills (disconnected kinetics, t1 14-85 s).

## 7. Regeneration proof (120)

**Question** (owner, 2026-11-23): "need proof that [the learned network] can regenerate data".

**Method.** Each network simulates fresh streams with the TEST burst lengths (NREP = 12). The regenerated streams
are compared with the measured TEST photons:

- χ²/ndf on histograms of burst E, donor τ (mean microtime), E-τ, microtime and inter-photon dt;
- rms z on BVA and the photon cross-correlation (ccf).

Values are medians over the 6 pairs. Truth 0 at brightness ×2.

**Fair yardstick (control):** the truth's K7 structure refitted on TRAIN. It scores +38.0 bits on TEST, the best
estimate 2.4 M photons allow.

| Network | TEST Δ bits | E | τ | E-τ | micro | dt | BVA | ccf |
|---|---|---|---|---|---|---|---|---|
| truth | 0 | 1.03 | 0.95 | 1.12 | 0.91 | 1.03 | 0.94 | 1.11 |
| control: truth K7 refit on TRAIN | +38 | 1.42 | 0.97 | 1.04 | 0.95 | 1.00 | 0.95 | 1.04 |
| 117 lossless online K7 | +55 | 1.36 | 0.89 | 1.16 | 0.98 | 1.09 | 0.85 | 1.16 |
| 117 lossless online K12 | +51 | 1.24 | 0.81 | 1.09 | 0.93 | 1.03 | 1.02 | 1.01 |
| 118 lossy online K7 | +140 | 1.43 | 0.98 | 1.21 | 1.05 | 1.04 | 1.17 | 1.04 |
| 118 lossy online K12 | +414 | 2.32 | 1.01 | 1.79 | 1.15 | 1.39 | 0.98 | 1.08 |

- The E excess (χ² 1.2-1.5) appears for the control too. It is a finite-data effect, not a coder effect.
- 117 K7/K12 and 118 K7 regenerate every statistic as well as the control. Their TEST gaps beyond the control are
  +13 to +17 bits.
- 118 K12 fails: its +414 bits show up as a wrong E/τ landscape.
- The NREP = 4 "BVA deficit" (1.4-2.1) was replicate noise.

**Script and outputs:**

- `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_23_120_regenerate.py`;
- `.../results/2026_11_23_120_regen_br2_t0.json` and `.png`;
- the control refit: `.../results/2026_11_23_120_refit_K7_br2_t0.json`.

## 8. HBDNA real data (119)

- **Location:** `~/data/hbdna/` on home (`/home/tpeulen/data/hbdna/`), copied from the sd1tb disk. It holds:
  - `MalE-11Atto655-HBDNA-AL488-Lipo+100uM-Malt.ptu` (measurement TP_20261111_Lipo, 570 MB);
  - the Rh110 reference files;
  - the export `hbdna.npz`.
- **Never commit these data** (PTU, npz, or derived photon arrays).
- **Export:** run `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_23_119_real_ptu.py export`
  with the tttrlib/chisurf env on home
  (`/home/tpeulen/.cache/rattler/cache/envs/chisurf-18243488331246841628/envs/test/bin/python`). The torch env has no
  tttrlib.
- **Other modes:** `stats` and `codes` write `results/2026_11_23_119_stats.json` and `_codes.json`.

**Stats** (PAPER_NOTES 119):

| Quantity | Value |
|---|---|
| photons | 24.7 M |
| duration | 4828 s |
| count rate | 5.1 kHz |
| detectors | 4 (green/red × parallel/perpendicular) |
| excitation | PIE with a 40 ns period (prompt and delayed halves) |
| microtime | 80 ps bins, used range 0-503 |
| macrotime | 40 ns |
| burst photons | about 15 % (10-photon window, threshold from the data) |

The PTU file costs 184.5 bits/photon because about 118 M of its 142 M records are overflow records. Lossless and
lossy code sizes are in [photon-information-and-coding.md](photon-information-and-coding.md).

**Open: the physics model for this experiment.** It needs PIE windows and 4 polarised channels:

- per colour, I∥ ∝ f(t)(1 + 2r(t)) and I⊥ ∝ G·f(t)(1 − r(t));
- G, r0 and the IRF from the Rh110 reference photons;
- background from the photons;
- no invented calibration.

The owner asked "what about anisotropy channel? 4 channels" (2026-11-24). Whether to start with a simulation or
directly with HBDNA was asked and **not answered**.

## 9. Excited-state emission operator and the microtime-gate rule (103)

**Script:** `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_21_103_excited_state.py` (modes
`check`, `scan`, `irfcheck`, `gates`).

**Operator.**

- Emission becomes a matrix from excitation conformation to emission conformation.
- Excited-state generator: G = [[K − diag(γ_D), 0], [diag(k_T), K − γ_A·1]].
- Both diagonal blocks are symmetrised by Π^{1/2} (detailed balance) and diagonalised with `eigh`. The transfer
  block uses divided differences of the gate integrals.
- Exact Gaussian IRF per eigenvalue (exponentially modified Gaussian, erfcx form). Microtimes are folded modulo the
  25 ns period.

**Checks:**

- against the Van Loan augmented matrix exponential: 1e-13;
- against Gillespie of the excited-state process (3 × 3e6 excitations, κτ_D = 0.04 / 1.2 / 40): χ²/dof 0.99 / 0.95 /
  0.96;
- with IRF jitter and folding: χ²/dof 0.93 / 1.04 / 1.03;
- σ → 0 limit: 8e-9.

**Error of frozen-conformation emission** (99's model, no refit):

- KL per detected photon grows as (κτ_D)²;
- 6e-4 nats at κτ_D = 0.13 (about 5000 photons to reach 3 nats);
- 0.034 nats at 1.3 (about 90 photons);
- 0.47 nats at the fast limit;
- at κτ_D = 1.2, 35 % of emissions occur in a different conformation than the excitation.

A refitted averaged state absorbs the fast limit (motional narrowing). No static model fits κτ_D ≈ 0.1-10.

**Microtime-gate rule.** Measure: worst-direction Fisher efficiency vs 8192 gates, worst case over 72 models (κτ_D
0.01-100, contact quenching 0-5/ns, two distance sets), IRF μ and σ fitted as nuisance:

| Design | 16 | 24 | 32 | 48 | 64 | 128 gates |
|---|---|---|---|---|---|---|
| uniform | 0.00 | 0.00 | 0.01 | 0.02 | 0.12 | 0.81 |
| log (widths follow the decay, first σ/2) | 0.79 | 0.87 | 0.91 | 0.95 | 0.96 | 0.97 |
| edge (16 gates over μ ± 4σ) + log | – | 0.15 | 0.82 | 0.97 | 0.98 | 0.98 |

**Rule:** about 48 log or edge+log gates per channel keep ≥ 95 % of the microtime information for every model of
the class. That brings 4096 TDC bins from about 12 to about 6 bits per photon. Uniform gating is far worse at equal
size.

**Pitfall:** compute gate integrals per gate, not as differences of cumulatives. Far-tail cancellation to 0 made
the Fisher information diverge with gate resolution.

## 10. Speed: negative and partial results

| Attempt | Result | Source |
|---|---|---|
| Profile of the adjoint gradient (71) | Launch-bound: a Python loop over about 480 photon steps × about 16 kernel launches; 0.24 s per particle at 16 splats | 98, PAPER_NOTES A2 |
| Checkpointed adjoint (`CKPT`) | Gradient identical (relative 4e-8); peak memory 10.2 → 4.4 GiB at 32 particles; **no speed gain** | A2 |
| Fused Triton forward + adjoint (100, `FUSED=1`) | About 3× faster than eager; needs n ≤ 64 (shared memory 288 KB > 128 KB at n = 72), hence KMAX 21. tf32 is inaccurate; tf32x3 equals ieee. Compute the Hessian with the eager gradient, because the fused one is noisy. | 100, summary 11-12 |
| XPU graph capture (`GRAPH`) | Out of memory even after `empty_cache`; abandoned | summary 11-12 |
| torch.compile, WebGPU/WGSL (101, wgpu-py 0.33 on Vulkan) | Correct, but slower than eager; naga rejects `enable subgroups`; long submits lose the device | PAPER_NOTES 11-11 |
| Delayed acceptance, plain and control variate | Step size collapsed and particles degenerated; dropped | PAPER_NOTES 11-11 |
| Cheap SMC moves (LEAP 4, MOVES 3) | About 3× faster, but ln Z biased low by up to 180 nats, more than the differences between starts | PAPER_NOTES 11-16 |
| Exact parallel associative scan of the filter (107) | Exact to about 1e-9 nats; 24× (K6) to 44× (K12) slower than the eager walk. The walk is not latency-bound at this batch size, and the scan does matrix-matrix work. | PAPER_NOTES 107 |
| Pairwise matrix scan (130, 2026-11-26) | 4-20× slower. K12 has about 15 s of fixed cost, unexplained. | PAPER_NOTES 130 |
| fp64 on the Intel Arc | Emulated. fp64 `index_add_` atomics into few slots stall for minutes. Run such passes on the CPU and the IB design in float32. | summary 11-23 21:29 |
| What worked | Overall about 9× from the morning of 2026-11-10: kernel about 3×, cheap moves about 3×, setup 260 s → seconds (disk caches `results/64_sim_cache_*.pt` and `results/97_data_*.pt`). Batched MALA on the XPU: likelihood + gradient for 16 chains on 2 M photons in 6 s. | summary 11-12; PAPER_NOTES 124 |

## 11. Operational traps on home (this period)

- **Python:** `/home/tpeulen/venvs/torch-xpu/bin/python`. `CPU=0` selects the XPU.
- **Stopping jobs:** never `pkill -f` over ssh with a pattern that appears in the ssh command, because it kills the
  ssh session itself. Use `tmux kill-session -t "=NAME"`.
- **`tmux -t NAME` prefix-matches** (`fill` matched `fillu`). Use quoted `'=NAME'`; an unquoted `=NAME` is zsh
  `=cmd` expansion and aborts the line. Avoid session names that are prefixes of each other. `tmux has -s` is
  invalid; use `has-session`.
- **Waiting on a process:** use an anchored pattern,
  `pgrep -f "^/home/tpeulen/venvs/torch-xpu/bin/python 2026_..."`. The tmux server keeps its launch command line, so
  an unanchored pattern always matches.
- **Background ssh watchers die with exit 255.** Poll from a local retry loop with `ssh -o ConnectTimeout=20`.
- **zsh on home** has no `timeout`.
- **Multiprocessing:** a `Pool` inside pool workers fails ("daemonic processes are not allowed to have children"),
  and fork deadlocks under torch OpenMP. Use a spawn `ProcessPoolExecutor` with a per-worker setup. Workers return
  numpy arrays, not tensors (otherwise "received 0 items of ancdata"). Every script that spawns processes needs an
  `if __name__ == "__main__":` guard.
- **Environment variables:** use `AV_STRIP`, not `STRIP`, because `STRIP` is a conda variable on the laptop. Editing
  on the laptop needs `KMP_DUPLICATE_LIB_OK=TRUE`, but compute does not run there.

## 12. Step numbers → scripts

All in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`; results go to `results/` with the script's
prefix.

| Step | Script | Content / status |
|---|---|---|
| 78-83 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_10_29_78_spread_test.py` … `2026_10_29_83_spread_curve_map.py` | Per-pair spread explains about 95 of 107 nats (78). Joint-MAP spreads 8.79/11.91/11.82/10.41/11.81/10.70 Å (80). Truth still +34.5 nats (5.5 sd) outside 80's particles (81): an emission mismatch on AV data, **not** identifiability. A spread varying along the path closes the gap: truth − median −6.0 nats at K = 3 (82). |
| 84-85 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_10_29_84_dye_clouds.py`, `2026_10_29_85_dye_covariance.py` | 84 is **invalid**: `chi_table` folds mass beyond the grid end to 20 Å. 85 (anisotropic dye covariance, 6³ Gauss-Hermite, within 0.15 % of Monte Carlo) is parked. |
| 86-87 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_10_29_86_free_maps.py`, `2026_10_29_87_branches.py` | Free maps are worse than 80. Branches: the truth and 80 tie within about 6-16 nats; random starts are +54 nats or worse. |
| 88-90 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_02_88_av_blobs.py`, `2026_11_03_89_blob_potential.py`, `2026_11_03_90_bd_truth.py` | Stripped-AV blobs (backbone + CB, 7 labels). Representability fails (87 % gradient residual). BD truth on a path-CV valley (σ 3 Å, D 525 Å²/µs; relaxation 128-213 µs) → 24-state MSM truth rescaled to 80 µs. |
| 91-97 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_03_91_splats.py` … `2026_11_03_97_flood.py` | Splats, MCTS, EM, SMC, AlphaZero, self-play, flooding/TPT/FCS/fill/bmsm (§6) |
| 98 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_09_98_score_bench.py` | Scoring benchmark |
| 99 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_09_99_bnp_splats.py` | BNP sampler; modes base/run/combine/rescore/calib (§6) |
| 100, 101 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_10_100_fused_walk.py`, `2026_11_11_101_wgsl_walk.py` | Triton kernel (in use, `FUSED=1`); WGSL (slower) |
| 102 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_11_102_campaign.py` | Campaign supervisor (§4) |
| 103 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_21_103_excited_state.py` | §9 |
| 104-108 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_22_104_prequential_mdl.py`, `_105_physical_codec.py`, `_106_info_collapse.py`, `_107_scan_filter.py`, `_108_search.py` | MDL, collapse, scan, search: see [photon-information-and-coding.md](photon-information-and-coding.md) and §2 |
| 109 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_23_109_refit_spread.py` | Target width (§2) |
| 110-118 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_23_110_spectral.py` … `2026_11_23_118_online_lossy.py` | Coding (see photon-information-and-coding.md). There is no script 112 or 115. |
| 119 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_23_119_real_ptu.py` | HBDNA (§8) |
| 120 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_23_120_regenerate.py` | §7 |
| 121 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_24_121_general_net.py` | **Abandoned:** a GRU on binned inputs broke the raw-photons rule. Do not reuse. |
| 122-127 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_24_122_cmix_tokens.py`, `_122_figure.py`, `_123_lossy_codes.py`, `_124_tau_posterior.py`, `_125_tau_bias.py`, `_126_tempered_smc.py`, `_127_mdl_set.py` | Coding and τ error bars (§3) |
| 128-130 | `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_26_128_compress_agent.py`, `_129_posterior_coders.py`, `_130_scan_bench.py` | 2026-11-26, see photon-information-and-coding.md |

Untracked in the local repo: `2026_10_29_79_noncentral_chi.py` (dropped: analytical two-cloud emission, truth fit
+1158 nats), `results/102_calibration.png`, `results/102_hgbp1_settings.png`.

## 13. Open items (state 2026-11-25)

1. **Honest τ error bars:** a sampler that reaches several near-equal optima, or a per-optimum report with its
   evidence (§3).
2. **The physics coder must learn the physics.** The owner asked that shot noise propagate to uncertainty
   (2026-11-24); Laplace is invalid (§3).
3. **Learning from lossy symbols needs a warm start.** There is no EM on coded symbols (118 K12 +414 bits).
4. **The per-photon Fisher for the exact (lossless) mode** needs SplatJob internals. Not built.
5. **HBDNA:** PIE/polarisation emission model with G, r0 and IRF from Rh110. Anisotropy (4 channels): simulation
   first or HBDNA directly is unanswered (§8).
6. **Campaign 102:** six jobs with ln Z = −inf at step 0, not fixed. In
   `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_03_96_selfplay.py`, root fits are not
   retried when both roots fail.
7. **Mirror symmetry breakers** (structural prior, coupling data); per-pair projected reactive flux and TP-time
   distributions per start.
8. **Owner question at the period end** (2026-11-25 23:49): "ok what is problem here, we had good compression now
   what? physics compresses good 8:8 also." Not yet answered in the record.

## 14. Unresolved, check the transcript

The outcome of these owner messages is not in the session digests. Check the transcript
`/Users/tpeulen/.claude/projects/-Users-tpeulen-dev/90b2581f-e576-4c78-8cff-a87782ac9715.jsonl` before documenting
them:

- 2026-11-04 12:38: "extract irf from ref dyes".
- 2026-11-09 08:53: "kill strata if still on gpu and rerun".
- 2026-11-24 21:26: "3" (the answer to a question that is not recorded).

## See also

- [smfret-photons-to-physics.md](smfret-photons-to-physics.md): the December pipeline on real T4L data.
- [photon-information-and-coding.md](photon-information-and-coding.md): compression and information, including
  November runs 104-130.
- [landscapes-from-burst-networks.md](landscapes-from-burst-networks.md): landscapes from networks of burst
  measurements.
- [fret-network.md](fret-network.md): the C++ `FRETNetworkModel` and the prototype up to 2026-10-10.
