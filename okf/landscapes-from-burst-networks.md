---
okf_version: "0.2"
---

# Landscapes from burst networks: the photon-only prototype line (October 2026)

This page records the prototype work from 2026-10-11 to 2026-10-29: steps 12–82 in
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`. That folder is gitignored in imp.bff and has its own
local git repository. Before this page, the findings were only in its `log.md` and `IDEAS.md`.

Related pages:
- Steps 01–11, and the C++ model the prototype mirrors: [fret-network.md](fret-network.md).
- November work: `PAPER_NOTES.md` in the same folder.
- December work: [smfret-photons-to-physics.md](smfret-photons-to-physics.md).

## 1. Objective

- Recover a free-energy landscape U(q), a diffusion coefficient D(q) and one distance map R_k(q) per FRET pair.
- Work from smFRET burst photons, photon by photon, with the Gopich–Szabo (burstML) likelihood.
- The FRET network is a set of **separate single-pair constructs**. Each pair is measured in its own bursts
  (owner, 2026-10-19).
- **The wells must come from the photons** (owner, 2026-10-11): no MSM and no structural prior may define the states.
- Owner's thesis (2026-10-19): "smFRET bursts can resolve energy landscapes, for complex proteins, using FRET networks."
- Test data are simulated:
  - with tttrlib (PIE, 1 ms transits, burst search);
  - or with the exact model;
  - from 2026-10-28 on, from accessible-volume (AV) distance distributions along the hGBP1 closed→open morph.

## 2. The misspecification chain (steps 12–25, 2026-10-11 to 10-13)

On two separately measured pairs with free P-spline maps, the fits split pair 2's 70 Å well into about 60 + 80 Å.
Even so, they beat the true parameters in log-likelihood. The table follows how the cause was found.

| Step | Test | Result |
|---|---|---|
| 12 | u and both maps free on 24 grid states; smoothness weight by MacKay evidence | Each pair's marginal p(R) and the relaxation are recovered (0.081 ms; truth 0.075). The joint p(R1,R2) is not (Hellinger 0.73). u goes flat: with free maps, the state density along q trades against u. |
| 13 | 10 cubic B-splines (P-splines), Gamma(1, 0.01) hyperprior, arc-length gauge | u has its barrier again; 58 % of u within 2σ. Arc length is misspecified for a constant-D truth. |
| 14 | Starts from the truth and blind starts | Evidence spread of 0.8 nats. **Retracted** verdict: "not identifiable" (see §6). |
| 15 | 4× the bursts | The fits beat the truth by 25 nats at 1× and 100 nats at 4×. A gap that grows with N means **misspecification**; overfitting stays near k/2. |
| 16 | Brightness factor (4 levels) under the conditional model | No gain. The simulator's true states show fast A→B→A jumps (2.7 % of photon pairs < 5 µs apart jump ≥ 10 states; 0.01 % expected). Cause: **two molecules in the focus** (`molecules=6`). |
| 17 | One molecule in the box (`molecules=1.0`) | The jump excess falls 6×. The truth still loses by 60 nats, and pair 2 is still split. |
| 18 | Control: photons redrawn from the model itself | The fits beat the truth by only 8 nats, and the well is whole. **The estimator is sound**; the data and the model disagree. |
| 19 | tttrlib path, model emission | The pair-2 gap falls to 8–10 nats: an emission mismatch. |
| 21 | Colour statistics of consecutive photons | **Root cause 1: colour memory** (below). A 0.5 µs dead time removes it; the gap falls from 60 to 39–41 nats. |
| 20, 22 | Brightness levels with a waiting-time term | Worse; dropped. |
| 23 | Remove the bursts with double occupancy (2.0–2.3 %) | 36–38 nats. Not the rest. |
| 24 | **Exact MMPP likelihood** | The truth now beats the split-well fits by 47–50 nats. **Root cause 2: the dropped count-rate term.** |
| 25 | Exact MMPP on (state × 3 brightness levels) | The split gains only +4.3 nats over the truth, within the overfitting level (8). The misspecification is gone. |

### Root cause 1: colour memory in the PIE simulation

- `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/tttrlib_pie.py` builds PIE from tttrlib species. It
  splits every state into four (pulse, channel) sub-species that switch at 5000 per ms.
- So consecutive photons less than 0.1 µs apart tend to share channel and pulse: P(same) is 0.70, against 0.34
  expected below 0.05 µs. The excess decays with τ ≈ 0.07 µs.
- The HMM can mimic this only with two fast-exchanging states of different FRET efficiency, which is the split well.
- **Analysis fix:** a 0.5 µs dead time (`DEAD = 0.5e-3` ms; 3.4 % of photons dropped). The rule looks at times only,
  so the conditional likelihood stays unbiased.
- **Simulator fix:** one species per hidden state with tttrlib's new PIE mode. It is on the unmerged branch
  described in `/Users/tpeulen/dev/tttrlib/okf/design/sim-light-dependent-rates-branch.md`, and `tttrlib_pie.py`
  has not been switched yet.

### Root cause 2: the conditional arrival model drops the count-rate term

- The conditional (Gopich–Szabo / H2MM) model scores each photon by E(s)/Λ_tot(s). It drops Λ(s)·exp(−Λ(s)τ), so it
  treats the path as independent of the photon times.
- Λ_tot varies about 7 % across states. Over about 1.2 M photons, the times therefore carry state information.
- **The exact MMPP filter** handles this. With dead time:

  α' = α · exp(DEAD·K) · exp((K − diag Λ)(τ − DEAD)) · diag(E(row))

  where row = channel × 64 + microtime bin. The first photon of a burst gets p0·f / (p0·Λ).
- A reversible K stays symmetrisable after subtracting diag Λ, so one `eigh` per pair suffices.
- Once the times inform the state, the focus brightness, which changes about 10× per transit, must also be modelled.
  Step 25 uses three hidden levels c = (1, 0.45, 0.2) that jump at rate k to a level drawn from weights w.
  - The generator is G = K ⊕ Q_l (24 × 3 = 72 states).
  - exp(DEAD·G) uses `matrix_exp`: the level block is degenerate, and the gradient of `eigh` gives NaN there.
- Step 38/40 made the level values free (see §5.4).

## 3. Posterior shape with two pairs (steps 26–32, 2026-10-13 to 10-19)

- **Conjugate Gamma / VB updating fails (26).** Photons arrive about 5 µs apart, with several jumps between them, so
  almost the whole path is missing. The rates stay at the prior (about 800 per ms), with about 1.3 M imputed jumps
  per edge and falsely thin bands.
- **Gaussian assumed-density updating (27)** uses exact scores from Fisher's identity (exact to 1e-12). It locks
  into a wrong mode early: the truth beats its posterior mean by 84 nats.
- **A Gaussian mixture over 8 seeds with Laplace evidence weights (28)** fixes the lock-in.
- **q → 1−q is an exact symmetry** of likelihood and prior: reverse U, D and every map.
  - Mirror twins have identical logL.
  - The mixture *mean* averages mirror images and is meaningless.
  - Show components in a fixed gauge, for example R_1(0) ≥ R_1(1).
- **Two sharp modes (30).** The leader and the truth are 13 nats apart in log posterior, with a dip of about 4000
  nats between them.
  - The local curvature is right: the diagonal is within 5–7 % of the precision P.
  - The overconfidence is the missing second mode.
- **Held-out test (32).** The two modes predict new bursts equally well: pooled leader − truth +5 ± 6 nats.
- **Conclusion.** With two separately measured pairs and pair 2 at 60–80 Å (low E), U(q) and the maps are coupled
  only through the shared kinetics. An honest posterior keeps both modes.
- **Cost (31).**
  - The backward pass dominates: E-step 85 s per pair, against 1.6 s for the forward filter.
  - The exact log-likelihood of all data takes 3.6 s.
  - Reverse-mode autodiff through the forward filter takes 18 s per pair.
  - The per-burst jacfwd Jacobian is exact (5e-14) but slow (407 s).
  - MAP-EM with SQUAREM (29) is no faster per forward–backward pass.

## 4. FRET networks (steps 33–36, 2026-10-19 to 10-26)

- **Set-up.** Maps come from hGBP1's closed → open morph: chisurf test data, 464 frames, CB–CB distances, smoothed,
  clamped to 24–90 Å. U has two wells.
  - A pair does not probe q directly. Along the path its distance can pass through values far from both end states.
    Examples: 525-570 goes 60 → 24 → 56 Å; 18-570 goes 66 → 29 → 53 Å.
- **Designs.** Both use about 21,000 bursts in total.
  - `pairs2` = 18-496 and 254-525 (state reporters).
  - `net6` = pairs2 plus 254-570, 18-570, 525-570 and 254-540 (path reporters).

| Data | Design | Result |
|---|---|---|
| exact-model photons (33, 34) | net6 | One mode. The next mode is ≥ 750 nats worse on a quarter of the bursts. Barrier 1.48 ± 0.55 kT (truth 1.47). All six maps on the truth, including the path excursions. |
| exact-model photons (34, converged) | pairs2 | Truth mode wins; the other modes are 26–35 nats lower in ln Z. Barrier 1.02 ± 0.93 kT. |
| tttrlib photons, 1 molecule, dead time (36) | net6 | One mode. Barrier 1.54 ± 0.60 kT (truth 1.47), second well 0.39 ± 0.86 (0.15), D 1.67 (1.5). Six maps on the truth. |
| tttrlib photons (36) | pairs2 | Barrier 0.74 ± 0.91, second well 0.83 ± 0.93, D 1.16. Inside its own bands (see §6). |

- **Reading.** The six-pair network gives a single mode and recovers U and D within the bands, even on photons whose
  brightness the model only approximates. Two state reporters pick the right mode but give much wider bands.
- **Elastic label sites (34; owner, 2026-10-19).** Maps become |x_a(q) − x_b(q)|, with springs inside rigid domains.
  - The maps are about 10 % sharper; U is unchanged.
  - The model also gives the never-measured distances along the path: the truth is inside the 95 % band at 100 % of q
    (496-570: 83 %).
  - The Laplace approximation needs generalised Gauss–Newton. The exact prior Hessian through |x_a − x_b| is
    indefinite, and clamping it blew the bands up to 1e3–1e4 Å.
- **Secondary-structure network (35; owner, 2026-10-20; scratchpad `anm35.py`).** An ANM around the closed state
  cannot contain the path: Mahalanobis²/18 is 100–1400. A harmonic marginal prior would bias the maps.
- **q-gauge freedom (47).** A 1-D diffusion on an abstract coordinate is nearly invariant under a monotone
  reparametrisation q → g(q), with U and D(q) transformed along.
  - Only gauge-invariant quantities are identified: the joint distance distribution, the relaxation spectrum, and U
    at matched states.
  - U(q_12) − U(q_6) and R_k(q) at a fixed q are gauge-dependent. Their coverage is not a calibration test.
- **Network space (48; owner, 2026-10-28: "gimbal-locked network of springs").**
  - Label sites are in 3-D per grid state, with the frame locked: site 1 at the origin, site 2 on +x, site 3 in the
    xy-plane, so 12 free coordinates per state.
  - The motion between states has equal arc length. The Fisher information follows by the chain rule, Aᵀ F_R A.
  - Perturbed starts end 31–33 nats worse, so the posterior over paths is genuinely multimodal.

## 5. Photophysics, brightness and data volume

### 5.1 Dark states must be inside the likelihood (steps 41–42, 2026-10-27)

- **Dyes**, declared as IMP.bff `FRETDye` data:
  - Alexa488-like donor: S / T / B.
  - Alexa647-like acceptor: trans / cis (accepts, quantum yield 0) / T / B.
  - Light-driven intersystem crossing and isomerisation; bleaching.
  - Explicit start weights. Without them the acceptor starts bleached.
- **Model** in `2026_10_27_42_photophysics_model.py`: (q × level × donor × acceptor) = **864 joint states**.
  - The light-driven rates scale with the level brightness.
  - The generator is non-reversible, so it uses a complex `eig` of K − Λ (CPU float64) and a complex64 photon loop
    on the GPU. Against a per-gap `matrix_exp` it agrees to 3.7e-12.
- **Result** on exact-model data (net6, 3414 bursts per pair):

| Model | Log posterior | Landscape |
|---|---|---|
| no dye states, free levels | −2883234 | Destroyed: wells and barrier lost, U swings to −3…−6 kT, D(q) dips 100× at the barrier, spurious map spikes of +20 Å |
| 864-state photophysics model | −2831862.7 (51,400 nats better) | U, D and all six maps on the truth |

- **Recovered dye rates (truth in brackets):**

| Transition | Fitted | Truth |
|---|---|---|
| S→T | 49.4 | 50 |
| T→S | 307 | 300 |
| S→B | 0.0505 | 0.05 |
| trans→cis | 4.84 | 5 |
| cis→trans | 9.63 | 10 |
| trans→T | 4.71 | 5 |
| T→trans | 211 | 200 |
| trans→B | 0.0496 | 0.05 |

- **Owner rules (2026-10-27):**
  - The method must be general, usable by others with complicated dyes. The owner uses Alexa488/Alexa647.
  - The Alexa647 R0 does not depend on the isomer, because the overlap integral does not change.
  - Model donor and acceptor blinking both.
  - Dark states go inside the likelihood.
- **Shortcuts tested and rejected.** The owner's rule: implement only if the error is small.
  - **73, one fixed reduced POD basis.** Over one 2 h measurement it is off by 1.4e4–1.1e5 nats, while the exact
    ln L varies by only 1.8e3 over the θ tested. The basis moves with the maps.
  - **74, photophysics independent of the FRET state.** This is the owner's *optional* assumption, which he does
    not make (2026-10-29). The detected rate depends strongly on FRET (residual 22 %), giving 320–1730 nats of
    error. It is exact only for balanced γ.

### 5.2 Data volume decides whether the path shape is identified (61, 2026-10-28)

- At **400 bursts per pair**, the truth and the paths sampled in 59 and 61 explain the photons equally well,
  within about ±10 nats.
- At the owner's realistic volume, **2 h at about 1 burst/s ≈ 7200 bursts per pair**, the true path wins by
  330–560 nats. The shape (18-570 dip, 525-570 plateau) is then identifiable.
- Small test beds are for speed only. Identifiability is judged at 7200 bursts per pair.

### 5.3 AV truth and the emission-width mismatch (steps 64–82, 2026-10-28 to 11-02)

- **AV truth (64; owner, 2026-10-28).** The end states are the minima, and the relaxation is 10–100 µs; use 80 µs.
  - U = 2 sin²(πq) kT and D = 4.34.
  - Per frame, AVs from IMP.bff `LabelDistributionAV`: Alexa488-like donor, Alexa647-like acceptor, attached at CB.
  - The AV distance sd is 9–12 Å. ⟨R_DA⟩ differs a lot from CB–CB.
- **On AV data at 7200 bursts per pair (72),** U and the 525-570 V are recovered. 254-570 and 18-570 are not.
- **Diagnosis.**
  - **76, not undersampled.** d_eff ≈ 78, so draws scatter by √(d_eff/2) ≈ 6.3 nats, and the median − best spread
    of 11–14 nats is correct. The truth is about 95 nats (≈ 15 sd) worse than a typical draw.
  - **75, not the location of R.** The KL-projected truth gains only 7 nats.
  - **78, the width.** With a fixed 10.9 Å spread the gap is +107 nats; with per-pair optimised spreads it is about
    +27 nats.
  - **80/81.** Per-pair spreads by joint MAP with the path (8.8–11.9 Å) still leave the truth 34.5 nats above the
    posterior median (5.5 sd).
  - **82, which closes it.** A spread that varies along the path, ln σ_i(s) as a Legendre series with K = 3,
    leaves the truth −6.0 nats from the median, inside the scatter. K = 5 adds nothing. The fitted σ_i(s) is an
    effective width (6–16 Å), not the AV width.
- **Conclusion (owner-corrected, 2026-11-02).** This is not a network identifiability limit. One Gaussian width per
  pair cannot represent AV distributions whose width changes along the path, so the posterior bends 254-570 and
  18-570 to compensate.
- **Owner (2026-10-29):**
  - The Gaussian model allows sterically impossible paths.
  - Keep sequence connectivity, including label sites that are not in the network.
  - A full structural model is not general and has its own sampling problems: "stay as analytical / fast as possible".

### 5.4 Brightness calibration from PIE acceptor photons (38, 40, 2026-10-26/27)

- **Two-stage calibration: dropped.**
  - The acceptor-only (AA) photons alone pick L = 3 levels, dim–bright–dim (1, 2.32, 1.03), and independent
    calibration sets agree.
  - The full data want decreasing levels (1, 0.60, 0.23). Under the calibrated prior they converge 2950 nats worse.
  - Discrete levels approximate continuous diffusion through the focus differently for each model, so they do not
    transfer.
- **Default since 2026-10-27 (owner: "include acceptor in likelihood").**
  - Use the joint model with free level values ln c under a weak prior. The AA photons are already in the
    likelihood rows: the acceptor-pulse half of the 64 microtime bins.
  - Gain: +969 nats (pairs2) and +1002 nats (net6). The landscape does not move: net6 barrier 1.54 ± 0.60.
- **A transferable calibration** would need a physical focus model: hidden position in the Gaussian focus (w0, z0,
  translational D, molecular brightness).
- **For real data,** add an acceptor dark state; the AA photons identify it.

## 6. Retracted conclusions

| Claimed | Where | Retracted by | What holds instead |
|---|---|---|---|
| "The joint p(R1,R2) is not identifiable from separate single-pair bursts; not a search problem" | step 14 (2026-10-12); also local `CONTINUE.md` | step 15, same day | Misspecification: the gap grows with N (25 → 100 nats). Causes: colour memory and the dropped count-rate term (§2). On model photons the estimator recovers the truth (18). |
| "pairs2 wrong modes are 37–53 nats below the truth mode" | step 33 | step 34 | 33's wrong-mode fits were unconverged (80-evaluation cap). Converged gaps are 26–35 nats ln Z. net6's conclusion stands. |
| "pairs2 landscape is biased on tttrlib photons" | step 36 | step 38 | Within its own bands: barrier 0.74 ± 0.91 vs 1.47 (z 0.8). The difference from net6 is precision, not bias. |
| "Laplace bands are too wide (coverage 98–100 %)" | step 37 | steps 47, 48 | 37's fits started at the truth and L-BFGS barely moved in weak directions. Converged: Laplace with the empirical Fisher is **overconfident** (z sd 2.2–2.5). Most of the excess is other modes and q-gauge shifts, so 47 is not a calibration verdict either. |
| "56–61 deviations are sampler bias" | 56–61 | 61 final | At 400 bursts per pair the photons cannot tell the paths apart (data limit plus mode collapse of a 32-particle SMC). |
| "72 is undersampled" | first reading of 72 | step 76 | Wrong reference. 72 is stationary, and the gap is the emission width (§5.3). |
| 04b D ± 0.54; 08 "microtimes add little" | steps 04b, 08 | step 11 (2026-10-10) | A Hessian bug from linear table interpolation. See [fret-network.md](fret-network.md), item 8. |

## 7. Speed, GPU and how to run

### 7.1 Environment

- **Laptop** (8 cores, 16 GB; it crashes under memory pressure):

  ```sh
  cd /Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape
  export PYTHONPATH=/Users/tpeulen/dev/imp/cmake-build-arm64/lib   # IMP.bff for the simulations
  export KMP_DUPLICATE_LIB_OK=TRUE                                   # torch + IMP OpenMP clash
  /Users/tpeulen/mambaforge/envs/arm64/bin/python <script>.py ...
  ```

- **`ssh home`** (48 cores, Intel Arc Pro B60) for anything heavy (owner, 2026-10-26).
  - The prototype is mirrored 1:1 at `/home/tpeulen/dev/imp.bff/prototypes/fret_network_landscape`. The first copy
    was an rsync including `.git` and the uncommitted files, not a clone; December practice is scp without `--delete`.
  - torch 2.14.1+xpu is in `/home/tpeulen/venvs/torch-xpu`.
- Long runs go in tmux with a checkpoint per round or stage. Background jobs die with the session.
- **One GPU job at a time.** Two processes on the Arc nearly stall each other: the 6-pair fit went from 27 s to more
  than 6 min per evaluation.
- `torch.compile` on the Arc needs the system package `oneapi-level-zero-devel`, which needs sudo. Once it was
  installed (step 62), compiled steps work.
- Iterate on small beds (`BURSTS=400`) and kill long jobs (owner, 2026-10-27).

### 7.2 Speed results

| Step | Change | Result |
|---|---|---|
| 39 | CPU spawn pool over burst chunks | ×7 (16 workers 30.9 s vs 8 threads 217.5 s). Tasks must carry their own (pair, bucket) items: the first version double-counted chunks. |
| 40 | Forward filter on the Arc (float32 photon loop, float64 pieces on the CPU) | pairs2 value + gradient 32.7 s vs 679.5 s on the CPU (×21). All pairs in one bmm: net6 16.4 s. |
| 43 | Per-burst scores by jacfwd on the GPU | Fisher 51 s vs 15–30 min on the CPU pool. |
| 44 | Many datasets as rows of one job | Only ×1.7. |
| 47 | Hand-written forward-mode tangent filter | Slots = shared coordinates plus each pair's own (ln b_i, R_i): 75 instead of 202 tangents. Small bed ×1.6. |
| 47 | Hybrid optimiser | Damped Gauss–Newton with a 1/4-bucket Fisher while decrement/2 > 50, then BFGS, then a full Fisher at the end: 344 s vs 901 s. |
| 62 | Train batch 32768 + compiled step | value_grad 11.6 → 4.0 s (×2.9). |
| 63 | One fused Triton kernel | Correct, but 2.5–10× slower: fp32 dot is emulated on the XMX units, and tf32 is 1.6 nats off. Dropped. |
| 67 | bf16 | Stochastic rounding is about unbiased (−0.35 nats per 2400 bursts) and value_grad goes 4.04 → 2.97 s. Round-to-nearest drifts −6. bf16 *tangents* overflow to NaN. |
| 70 | Compact VRAM-resident filter | Data once per pair (uint8 classes, fp32 gaps), longest-first walk. 7200 bursts per pair: 74 ms per particle per forward pass; 256 particles in 19 s / 18 GiB; ×7 per burst. |
| 71 | Hand-written adjoint of 70 | 1e-5 relative to autograd. value_grad 12.1 s for 32 particles (5.4× a forward pass). Gradient chunk capped at 8. |

- Owner (2026-10-28): pack bursts by *local* macrotime (absolute time is irrelevant); 128 microtime bins per PIE
  window are enough; bf16 saves VRAM.

### 7.3 Pitfalls

- Batched LU in torch 2.11 and 2.14 fails with "Pivots given to lu_solve…". This covers `linalg.solve`,
  `linalg.inv` and the backward of batched `linalg.eig`, real matrices too. Loop per matrix.
- `eigh` and `matrix_exp` on XPU fall back to the CPU, bit-identical. Keep the small n×n pieces on the CPU, computed
  once per evaluation, and send detached device copies.
- A full-size tangent chunk (C = 64) aborted the Intel driver (`direct_submission_hw.inl`). Size chunks from a memory
  budget (`TANGENT_ELEMENTS = 1.5e8`).
- In Python, `min(0.0, nan)` returns 0.0, so NaN states were accepted. Guard the Metropolis step (`mh()`).
- An einsum built a 380 GB intermediate (step 50). Construct the D matrices per row.
- Unconverged L-BFGS gives an indefinite Hessian and NaN evidence. Precondition with the last Hessian and refit
  until H > 0 (`converge` in step 12).
- The full autograd Hessian on 1.2 M photons ran out of memory. Sum it over chunks of 4 buckets; this matches to 8e-10.
- In zsh, `set -- $var` does not word-split. Step 14's first launch silently ran the compare branch.
- A debug script without a main guard hung for 3 h, because step 64's `replicates()` spawns a pool.

## 8. Sampler and compression findings (`IDEAS.md`, steps 49–71)

`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/IDEAS.md` holds the full list.

| Idea | Step | Outcome |
|---|---|---|
| Fast-mode drop per gap (modes below e^-40) | 50 | Keeps 50–55 % of the modes, exact: about 2×. Worth a C++ port. |
| Soft burst sort (PIE/ALEX classes, exact split) | 50 | Small: 8–26 % of bursts negligible. |
| Model-order reduction (POD/Galerkin) | 50 | Effective dimension 43 (1e-3) / 179 (1e-6) of 864. k = 160 is 3× faster at about 1e-3 nats per burst. Surrogate only. |
| Split operator (Strang), Kronecker factors | 52 | 8 sub-steps: max error 0.16 nats at 1.9 s vs exact 1.6 s. Not worth it. |
| Krylov / Arnoldi expm action | 52 | m = 20: max error 20.2, 5.7 s vs exact 2.1 s. Poor. |
| Surrogate-trajectory HMC (1/4 bursts) | 51, 60 | ESJD/s 0.6 vs 54; step size collapsed. Parked. |
| SGHMC / subset gradients | 53 | A quarter-burst gradient misses the full one by about one posterior width. Not viable. |
| Dense Laplace mass (static) | 51 | ESJD/s 7.6 vs 54 for a diagonal mass. |
| Replica-exchange HMC | 49 | Runs: acceptance 0.5–1.0, swaps 0–0.2, about 13 s per iteration on the small bed. |
| Untempered SMC over burst batches | 53 | ESS 1/16: log-weights hundreds of nats apart underflow. Owner: "SMC will only work if prob never zero". |
| Tempered SMC (Δβ by bisection, ESS ≥ N/2, HMC rejuvenation) | 53 | Particles condense onto the truth where U < ~3 kT. Unpopulated tails stay prior-driven. |
| Diffusion-style SMC (springs and photons annealed together) | 54, 55 | Not converged: a geometric schedule wastes levels, and without resampling nothing selects particles. |
| GMM energy surface + minimum-energy string | 56, 57 | Example-tuned (K, ordering, threading): dropped (owner, 2026-10-28: "must work in general"). |
| Transition path as a GP / HSGP (Matérn-3/2, inferred hyperparameters) | 58, 61 | Adopted. Per-state prior counted 1/G; equal arc length by construction. |
| Dense HMC mass = λ·burst Fisher + exact prior Hessian, renewed per stage | 59 | Reaches λ = 1. This is the working sampler (with 71's adjoint: step 72). |
| Stage-acceptance retry (< 20 % → step × 0.3, redo) | 80 | Rescued a collapse; still exact MCMC. |
| Gradient-free moves (zeus ensemble slice, elliptical slice) + RealNVP flow proposals | 68, 69 | Pass on known targets. No mixing in 197-D. Flows only as an SMC proposal (owner); a flow over structure space is unconstrained where no pair looks. |
| ChEES-HMC trajectory adaptation | – | Later (owner, 2026-10-28). |
| Turbo decoding; deferred contraction (H2MM trick 2); unique-gap cache (H2MM trick 1) | – | Not tried. The gap cache belongs in a C++ port. |

**Prior policy (owner, 2026-10-28):**
- No structural prior by default.
- Generic physics is allowed: sequence-separation distances, mean √((3.8√n)² + 10²) Å and sd √((0.42·3.8√n)² + 5²)
  Å; contact walls.
- Optional and off by default: X-ray endpoints as AV-distance priors on the path ends; a modelled path (for example a
  morph) as the GP mean.

## 9. Owner rules of this period (method)

- Prototype in Python/PyTorch with date-numbered scripts (`2026_MM_DD_NN_topic.py`), and write every output to
  `results/`. C++ comes only once the approach is settled.
  - Since 2026-10-10, a settled torch model gets a C++ counterpart in `bff_cpp.py` and a parity row in step 09.
- The prototype folder is tracked in its own local git repository. Commits are authored by tpeulen, with no AI
  attribution, and are not pushed.
- The wells come from the photons: non-parametric, with no MSM or structure prior defining states (2026-10-11).
- Use the full photon information (colour, macrotime, microtime), photon by photon, à la Gopich burstML, with
  Bayesian updating (2026-10-13).
- The stance on sampling changed over the period:
  - 2026-10-13: "no sampling, all analytical, need speed".
  - 2026-10-28: "sampling in real space with checkpointing, as the MD people do"; transition-path sampling rather
    than path optimisation.
  - 2026-10-29: stay as analytical and fast as possible; no full structural model.
- Methods must be general and not tuned to the test example (2026-10-28).
- Always report figures, with 68 % and 95 % bands. Show the energy landscape as a 2-D plot as well (2026-10-11,
  10-27, 10-28).
- Realistic simulation settings:
  - transit 1 ms (2 ms is also OK); tens of photons per burst; one molecule in the focus;
  - relaxation 10–100 µs (80 µs);
  - a 2 h measurement at about 1 burst/s.
- No titration is planned. FRET-FCS adds no information, because it comes from the same photons. Physics priors
  apply only in the abstract space: each pair sees a projection.
- Push heavy work to `ssh home`.

## 10. Map: steps → scripts

All scripts are in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`. Outputs are
`results/<script prefix>_*`; npz files are not committed.

| Step | Script | Topic |
|---|---|---|
| 12 | `2026_10_11_12_nonparametric_landscape.py` | free grid, MacKay evidence |
| 13 | `2026_10_12_13_pspline_arclength.py` | P-splines + arc length |
| 14 | `2026_10_12_14_optima_check.py` | starts vs evidence (verdict retracted) |
| 15 | `2026_10_12_15_more_data.py` | 4× data; chunked gradient and Hessian |
| 16 | `2026_10_12_16_brightness_factor.py` | brightness factor; two molecules |
| 17 | `2026_10_12_17_single_molecule.py` | 1 molecule; `sim`/`merge` pattern |
| 18 | `2026_10_12_18_model_bootstrap.py` | model-drawn control |
| 19 | `2026_10_12_19_path_or_emission.py` | path vs emission bisection |
| 20, 22 | `2026_10_12_20_rate_brightness.py`, `2026_10_12_22_dead_time_rate.py` | rate-aware brightness (dropped) |
| 21 | `2026_10_12_21_dead_time.py` | colour memory; `DEAD = 0.5e-3` ms; dead-time data used by 27–32 |
| 23 | `2026_10_12_23_double_occupancy.py` | double occupancy |
| 24 | `2026_10_12_24_exact_rate.py` | exact MMPP |
| 25 | `2026_10_13_25_exact_rate_levels.py` | exact MMPP × 3 levels |
| 26 | `2026_10_13_26_conjugate_vb.py` | conjugate updating (fails) |
| 27 | `2026_10_13_27_gaussian_updating.py` | Gaussian ADF; class `Gaussian` reused later |
| 28 | `2026_10_13_28_gaussian_mixture.py` | mixture over modes, mirror |
| 29 | `2026_10_13_29_squarem_em.py` | EM + SQUAREM bench |
| 30 | `2026_10_14_30_curvature.py` | two modes, curvature |
| 31 | `2026_10_19_31_fast_filter.py` | fast forward filter (`burst_logl`) |
| 32 | `2026_10_19_32_heldout_modes.py` | held-out test |
| 33 | `2026_10_19_33_hgbp1_network.py` | hGBP1 pairs2 / net6, model photons |
| 34 | `2026_10_19_34_elastic_sites.py` | elastic label sites |
| 36 | `2026_10_26_36_tttrlib_network.py` | net6 / pairs2 on tttrlib photons; parallel driver |
| 37 | `2026_10_26_37_coverage.py` | coverage (retracted reading) |
| 38 | `2026_10_26_38_aa_brightness.py` | AA calibration (dropped); `Weak` free levels |
| 39 | `2026_10_27_39_parallel_likelihood.py` | CPU pool |
| 40 | `2026_10_27_40_gpu_filter.py` | Arc filter |
| 41, 42 | `2026_10_27_41_photophysics_data.py`, `2026_10_27_42_photophysics_model.py` | dye data; 864-state model |
| 43–47 | `2026_10_27_43_gpu_newton.py` … `2026_10_27_47_tangent_filter.py` | GPU Fisher, batching, quasi-Newton, tangent filter, hybrid optimiser |
| 48, 49 | `2026_10_28_48_network_space.py`, `2026_10_28_49_replica_hmc.py` | network space; replica HMC |
| 50–52 | `2026_10_28_50_compression_diagnostics.py`, `_51_sampler_variants.py`, `_52_propagators.py` | IDEAS round 1–2 |
| 53–55 | `2026_10_28_53_smc_updating.py`, `_54_diffusion_smc.py`, `_55_guided_diffusion.py` | SMC variants; prior v2 |
| 56–61 | `2026_10_28_56_gmm_diffusion.py` … `2026_10_28_61_hsgp_exact_hmc.py` | GMM / string / GP / HSGP paths, Fisher-HMC |
| 62, 63 | `2026_10_28_62_filter_speed.py`, `2026_10_28_63_triton_filter.py` | GPU profile; Triton (dropped) |
| 64–66 | `2026_10_28_64_av_transition.py`, `_65_av_gp_smc.py`, `_66_subset_smc.py` | AV truth; SMC on it |
| 67–72 | `2026_10_28_67_bf16_filter.py` … `2026_10_28_72_adjoint_smc.py` | bf16, gradient-free and flow moves, compact filter, adjoint, 7200-burst SMC |
| 73, 74 | `2026_10_29_73_photophysics_reduced.py`, `2026_10_29_74_factorized_photophysics.py` | photophysics shortcuts (rejected) |
| 75–82 | `2026_10_29_75_projected_truth.py` … `2026_10_29_82_spread_along_path.py` | emission-width diagnosis |
| helpers | `tttrlib_pie.py`, `run.py`, `bff_cpp.py`, `ensemble_prior.py`, `figures.py` | PIE simulation, scenario, C++ map, MSM prior, old figures |

Step 35 has no script in the folder; its diagnostic ran as scratchpad `anm35.py`.

## 11. Open items (as of 2026-10-29)

- Switch `tttrlib_pie.py` to tttrlib's one-species-per-state PIE mode once the branch `feature/sim-light-dependent-rates`
  is merged. Light-driven dye rates go in `transitions[].light`, not also into bff's K.
- Add dead time and hidden brightness levels to the C++ `FRETNetworkModel`. Its exact MMPP (`FRET_ARRIVAL_FULL`)
  already exists, but the conditional model is the default (see [fret-network.md](fret-network.md), corrected
  2026-12-10).
- Replace discrete brightness levels with a physical focus-position model that is shared by AA-only and full photons.
- Add an emission width that varies along the path (82, K = 3) to the sampler, then check coverage at 7200 bursts
  per pair. Gaussian dye clouds on the network sites (84) followed in November.
- Calibration parameters: R0 with a tight prior, γ uncertain, crosstalk Bayesian (owner, 2026-10-26).
- Port the photon filter to C++ in tttrlib (forward filter, adjoint, fast-mode drop, gap cache).
- Calibrate the coverage per replicate with several starts and a mixture over modes. Report only gauge-invariant
  quantities.
- Use sequence connectivity for all labelled sites, including those outside the network (owner, 2026-10-29).
