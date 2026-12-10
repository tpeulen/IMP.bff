---
okf_version: "0.2"
---

# Photon information content and coding (prototype, November–December 2026)

What a single-molecule photon stream really contains, and what follows for compressing it. Runs 104–170 of the
local prototype `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/` (gitignored here; own local git
repository). Per-run details are in its `PAPER_NOTES.md`. Compute ran on `ssh home` (see
[smfret-photons-to-physics.md](smfret-photons-to-physics.md) §2 for hosts and environments).

Scripts are named `2026_MM_DD_NNN_topic.py`; "run 152" means `2026_12_01_152_shot_noise_vs_information.py`.
Results go to `results/` in that folder.

## 1. Owner goals, constraints and principles

**Goals (owner, 2026-11-30):**
- (a) Near-lossless compression of TTTR photon data. Decays, correlation functions and the other downstream
  analyses must stay the same, checked in simulation.
- (b) One single-molecule experiment in a few kB.
- (c) Fast physical, dynamic structural models (FRET networks) from experiments. "a and b may help c."

**Constraints (owner, 2026-11-30):**
- The user selects the compression level, like JPEG.
- Background photons may be discarded only "very softly".
- Ideally no burst selection: it biases the result and loses dim molecules.
- "Ideally the compression is not noticed by downstream processes and preserves physics."
- The microtime must stay good enough for decay analysis.

**Principles (owner):**
- **A formal surrogate is acceptable** (2026-11-28): the end product need not be physical, if it is a highly
  compressed formal description that is accurate down to shot noise.
- **Compress to a probability distribution, not to one network** (2026-11-26). Several networks code the
  photons equally well (§6), so the compressed physics is the posterior over (structure, θ). The prior over network
  space is nonparametric: Dirichlet-process state weights and beta-process rate-graph edges.
- **"HMM is dangerous, as it models max likelihood only"** (2026-12-02). A codec must keep the probability, not a
  point estimate (implemented as run 168, §5).
- **Usability target** (2026-11-26): 30 photon streams to a posterior in 10 minutes. Not met (§7).
- **Test of optimality** (2026-12-01): if xz shrinks the coded output further, the encoding is not optimal.

## 2. Where the bits of a photon go

### 2.1 Lossless coding is saturated by shot noise (run 149, 2026-12-01)

Toy: a marked Markov-modulated Poisson process (empty state plus two FRET states, exact decays plus IRF), 203 k
photons, 20 s, 12.5 ns ticks, 1024 TAC bins.

| Coder | macrotime | channel | microtime | total (bits/photon) |
|---|---|---|---|---|
| model-free context coder | 11.89 | 0.96 | 9.24 | 22.09 |
| homogeneous Poisson model | | | | 24.64 |
| empty/bright model | | | | 21.98 |
| true model (floor) | 11.81 | 0.86 | 9.10 | 21.76 |

A model-free coder is only 1.5 % above the true-model floor. Better physics cannot make lossless files materially
smaller. All further gain must come from replacing shot noise with fresh shot noise (lossy, transparent coding).

### 2.2 Exact chain-rule decomposition (run 152, 2026-12-01)

H(X) = H(X | S, θ) [shot noise] + I(X; L) [occupancy / passage path] + I(X; C | L) [conformation path] + I(X; θ).

| Toy | total | shot noise | I(level path) | I(conformation path) | I(θ) | path information |
|---|---|---|---|---|---|---|
| step (149) | 21.76 | 21.58 | 0.147 | 0.034 | 79 bits | 4.6 kB |
| volume (151) | 22.27 | 21.91 | 0.308 | 0.046 | 184 bits | 8.1 kB |

(bits/photon unless stated)

- 98.4–99.2 % of the bits are shot noise. Shot-noise bits depend on the recording resolution (tick, TAC bin); the
  information does not.
- Real information is 0.18–0.35 bits/photon. Most of it is *when and where* a molecule is in the focus.
- Conformation information is 0.03–0.05 bits/photon: about 60 % from the channel, 40 % from the microtime. The
  microtime must stay informative.
- Goal (b)'s "few kB" is exactly the information content of the hidden path. The physics (θ) is about 100 bits.

### 2.3 Scaling law (run 159, 2026-12-02)

Exact decomposition swept over k12 = k21 = 0.02–50 /ms, brightness 30–1000 /ms and E contrast 0.45/0.55 to 0.1/0.9
(18 scenarios, ~200 k photons each).

- Shot noise has a closed form: ⟨log2(e / (λΔt))⟩ + H_b(E) + log2(e τ / δ).
- Parameter information follows Clarke–Barron: I(X; θ) ≈ (d/2) log2 N.
- Conformation information per burst ≈ min(N_mol · i1, H(C0) + (r / k_out) · log2(1 + λ · i1 / r)). Here i1 is the
  single-photon capacity (channel 0.19 + microtime 0.09 bits at E 0.25/0.75).
- Prediction / exact = 0.95–1.27. Worst 1.48 at E 0.45/0.55 (entry state not resolved).
- Occupancy information per burst ≈ 2 log2(λ / (k_in + k_out)) + 2.9 bits.

### 2.4 Estimator for real data (run 160, 2026-12-02)

Without the true path: î_S = E_{S|X}[log P(X | S)] − log P(X), with posterior paths by forward-filtering
backward-sampling at the photons plus uniformisation bridges between them. Four path samples per stream:

| Toy | shot noise est / exact | I_level est / exact | I_conf est / exact |
|---|---|---|---|
| step | 21.5833 / 21.5835 | 0.1474 / 0.1470 | 0.0341 / 0.0344 |
| volume | 21.9147 / 21.9135 | 0.3056 / 0.3076 | 0.0472 / 0.0465 |

The decomposition can therefore be computed on real data under a fitted model. Not yet done on real data.

### 2.6 What one MFD photon can carry, without shot noise (run 193, 2026-12-10)

**Owner question (2026-12-10).** Earlier: how many photons give one lifetime (Köllner & Wolfrum 1992). Now: what
information can a photon carry in a multiparameter fluorescence experiment, excluding shot noise? Read as: per photon,
not per N photons. N photons only divide the variance by N; the per-photon quantity is the physics.

**Three per-photon measures**, for a donor-excited photon y = (colour, polarisation, microtime):
- Fisher information J(R) per photon: sd(R) = 1/√(N·J). Köllner–Wolfrum is the same quantity for τ.
- Chernoff / KL information between two states: photons needed to tell them apart.
- Capacity C = max over p(R) of I(R; y): the most one photon can say about distance, whatever the ensemble.

Model constants are those of 184/192 (R0 52 Å at τ_D 4 ns, τ_A 1.5 ns, r0 0.38, ρ 1 ns), with equal quantum
yields and detection efficiencies (ideal bound; no calibration). Window 20 ns (PIE 25 MHz), 5 ps bins.

| Read-out | C (bits/photon) | photons for 1 Å at 40 Å | I(state; photon) 40 vs 26 / 33 / 47 Å | photons for 1 % error 40 vs 26 / 33 Å |
|---|---|---|---|---|
| colour only | 0.92 | 313 | 0.060 / 0.022 / 0.031 | 96 / 291 |
| microtime only (one detector) | 0.14 | 807 | 0.018 / 0.008 / 0.012 | 366 / 857 |
| colour + microtime | 0.94 | 117 | 0.123 / 0.055 / 0.070 | 39 / 107 |
| + polarisation | 0.94 | 117 | same | same |
| + IRF 0.15 ns, 64 bins | 0.94 | 119 | 0.109 / 0.052 / 0.070 | 46 / 113 |
| + background 3 %, crosstalk 2 % | 0.83 | 137 | 0.098 / 0.046 / 0.062 | 58 / 134 |

**Findings.**
- Köllner–Wolfrum is reproduced: donor-only microtime, window 5 τ, gives 0.83 of the ideal Fisher information
  in log τ (F ≈ 1.1, as in their paper).
- A donor-excited photon carries **less than one bit** about distance (0.94 ideal, 0.83 with background and
  crosstalk). The capacity is reached by two extreme distances, so the photon is in effect a binary channel. The
  microtime barely raises the capacity, but it raises the precision near R0 by 2.7× (117 vs 313 photons per Å
  at 40 Å).
- For T4L-like states the information is 0.05–0.12 bits/photon. That matches the toy i1 of run 159 (0.28 at E
  0.25/0.75). Against the 8.15–33 bits stored per photon, over 98 % is shot noise, as §2.2 found by another route.
- Polarisation adds nothing about R in this model (κ² fixed). It carries rotation and κ² information, a separate
  budget.
- The macrotime carries nothing about R when brightness does not depend on E (equal yields). Per photon it carries
  Fisher 1 in log(brightness), the same as the microtime carries in log τ. With unequal yields (γ ≠ 1) brightness
  carries distance; not computed.
- Photons needed per state visit: C3 (26 Å) vs C1 (40 Å) about 40–60, C2 (33 Å) vs C1 about 110–130. This is the
  floor for naming a state from its own photons in one dwell; it ties dwell time × brightness to what paper 4 can
  resolve.

**Limits of run 193.**
- Not modelled: acceptor-excitation (PIE) photons (stoichiometry, acceptor blinking = part K), κ² distributions,
  dynamics within the photon stream, γ ≠ 1.
- Small artifact: at large R the IRF variant is about 1 % above the ideal. Cause: the edge renormalisation of the
  "same" convolution.

Script `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_12_10_193_photon_capacity.py` →
`results/2026_12_10_193_capacity.json`, `results/2026_12_10_193_capacity.png` (home and laptop).

### 2.5 Paper draft

`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/paper_photon_information/main.tex` (and `main.pdf`, 7
pages): "How much does a photon tell about a molecule? Information content of single-molecule fluorescence and
physics-based optimal coding". The research design for the T4L network is `RESEARCH_DESIGN.md` in the same folder.
Before any submission:
- verify the references (marked "TODO verify");
- run the decomposition on real data under a fitted model;
- do a patent check.

LaTeX on home lacks geometry, booktabs and caption; the draft compiles without them.

## 3. Transparency must be tested with PIT

**Rule:** test a codec or a decoder with the probability integral transform (Rosenblatt transform / time-rescaling
theorem). Under the best available model, the predictive CDF values of gap, channel and microtime must be iid
uniform. Check KS per component and the lag-1 correlation of Φ⁻¹(gap PIT). Compare against fresh re-simulations
(run 149).

- The mean log-likelihood alone is **blind to symmetric jitter**: ε 0.3 looked perfect (N·Δ = −1 nat).
- G(τ) is blind as well: it stays within ≤ 2.9σ up to ε 0.3 (run 148 sweep).
- PIT lag-1 detects ε 0.3: −0.0066 vs ±0.002 for fresh streams. Error feedback anticorrelates successive gaps.
  ε 0.1 is borderline; ε 0.03 is clean.
- PIT also found a fitting bug (§8, chunk warm-up).

Downstream yardstick for real data: compare decoded vs raw against experiment vs experiment (§5.1).

## 4. Transparent (photon-preserving) coding

### 4.1 Microtime gates (run 137, 2026-11-30)

Worst-case fraction of the lifetime Fisher information kept, IRF as nuisance:

| Gate design | worst efficiency | bits/photon (microtime) |
|---|---|---|
| edge + log, 48 gates per colour | 0.969 | 5.8 |
| log, 24 | 0.871 | 4.7 |
| uniform, 8 | ~0 | — |
| equal-count quantile, 48 | 0.155 | — |
| reference: 12 ps grid | 1 | 9.8 |

- Late bins relative to the pulse need fewer bits (the owner's idea); edge + log does that.
- The decoder redraws the TAC bin inside its gate. Drawing it from the pooled decay is detected by PIT (KS micro
  0.0055 vs fresh ≤ 0.0038; +0.045 bits/photon, run 149).
- **The decoder-side model must carry physics.** A generic gate HMM as decoder fails: +0.047 (n4) and +0.052 (n8)
  bits/photon, worse than the pooled decay (+0.043) (run 150). A structured model has per-state lifetime and E, and
  brightness = excitation × detection. Fitted by exact ML, it recovers 21 parameters within 1–4 % and redraws
  transparently: +0.0017 ± 0.0010 bits/photon, truth +0.0006 (run 151).

### 4.2 Macrotime: lookahead dithered log-gap code (runs 142, 148)

- **Code:** subtractively dithered quantiser of ln(gap), step ε. Encoding is `s = round(ln g / ε − u)` and the
  reconstruction is `exp((s + u) ε)`, with a shared dither seed u. Error feedback keeps absolute times. The log-gap
  is floored at one tick via log(g + 1/ε) (run 156; without it small gaps cost more than raw).
- **Lookahead (run 148):** with own-gap precision, a short gap after a long one inherits the long gap's error. The
  adjacent-lag error p99 is 0.21 at ε = 1 %, and G(τ) is wrong at short lags.
  - Fix: quantise photon j at the precision of min(g_j, g_{j+1}). The side symbol is
    r_j = floor(log2(g_j / g_{j+1})) ≥ 0 and the step is ε / 2^r.
  - Result: adjacent-lag p99 = 0.011 at ε = 1 %.
  - At equal G(τ) fidelity lookahead is cheaper: ε 3 % lookahead (10.75 bits, G(τ) 0.7–1.4σ) beats ε 0.3 %
    own-gap (11.28 bits, 1.3–2.6σ).
- **ε sweep** (lookahead, 3 seeds each):

| ε | 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| macrotime bits/photon | 9.82 | 8.61 | 7.47 | 6.83 |

  **Safe choice for "not noticed downstream": ε ≤ 0.05.** PIT detects 0.3, and 0.1 is borderline.

### 4.3 Exact information loss of time codes (run 156, 2026-12-01)

Method: every code is a dithered quantiser, so the decoder knows an interval that holds each true gap. The
interval-censored MMPP likelihood is then exact. Its value at the truth is the ideal code length. Its Hessian is the
observed Fisher information in log(k_in, k_out, k12, k21, B). Efficiency is the Cramér–Rao variance ratio vs raw
12.5 ns ticks.

Scenarios: 12, with peak brightness 100/500/2000 per ms and k12 = k21 = 0.5 or 20 per ms. "fret": two FRET states.
"quench": equal E and lifetime, brightness 1 vs 0.3, so only the timing carries the state.

- **Fixed bins lose information as the count rate grows.** 10 µs bins at 2000/ms keep 0.09–0.18 of the brightness
  information; quench fast k12 keeps 0.40. At 100–150/ms, 10 µs bins look almost harmless. This is why earlier toys
  did not show the loss (the owner's suspicion, 2026-12-01).
- FRET kinetics are almost immune (k12 ≥ 0.95 with 10 µs bins): the state is in channel and microtime. The loss
  falls on timing-only physics: quenching, PIFE, blinking, diffusion brightness.
- **Log-gap ε 0.1 keeps ≥ 0.993 for every parameter in all 12 scenarios** and saves 2–7 bits/photon. ε 0.3 keeps
  ≥ 0.957.
- Rate-adaptive bins (ε × causal mean rate) are worse at equal savings. The rare short gaps carry the fast kinetics.
  **Resolution must follow the gap, not the mean rate.**

### 4.4 Entropy coding (run 157) and Slepian–Wolf (run 158)

**Run 157.** A real one-pass adaptive arithmetic coder: KT counts, halved above 2^16; context = log2 bucket of the
previous decoded gap plus a dither bucket; decoder round trip asserted.

| Code | over the model floor |
|---|---|
| log-gap codes | +0.3 to +2.2 % |
| raw 12.5 ns ticks | +0.0 to +1.2 % |
| rate-adaptive | +2 to +11 % |
| fixed coarse bins at high rate | +39 to +61 % (sub-bit symbols) |
| xz -9e on the indices alone | +10 to +15 % |

xz on the arithmetic-coded bytes never shrinks them (+~3 bytes). By the owner's criterion the coder is optimal.
Example, fret at 2000/ms, log-gap ε 0.1: floor 4.838, coder 4.854, xz(coder output) 4.857, xz(indices) 5.360
bits/photon.

**Run 158 is a negative result.** The encoder sends LDPC syndromes (XOR only) of Gray-coded gap indices. The decoder
runs a turbo loop of LDPC belief propagation and MMPP forward-backward, with channel and microtime as side
information.
- It decodes exactly at 1.16–1.20× the Slepian–Wolf limit.
- The limit is only 2–4 % below the model-free adaptive coder (e.g. 4.83 vs 4.95 bits/photon). Model side
  information is worth 0.1–0.2 bits/photon.
- With this code SW is 12–17 % *larger* than plain adaptive coding. It is useful only for an XOR-only hardware
  encoder.

### 4.5 No-selection presets and the .pto codec (runs 140–146, 2026-11-30)

- **Presets** q100/90/75/50/25 set (ε, gates G, background δ). Soft background uses a 2-state whole-stream HMM:
  stretches with P(empty) > 1 − δ become (duration, counts per channel). On 60 s tttrlib streams vs 32-bit raw:

| q | ε | G | δ | ratio vs raw | G(τ) max deviation | lifetime information kept |
|---|---|---|---|---|---|---|
| 100 | 0 | 1024 | 0 | 1.2 | 0 | 100 % |
| 90 | 0.3 % | 128 | 1e-6 | 1.7 | 1.3–1.6σ | 98 % |
| 75 | 1 % | 64 | 1e-4 | 2.0 | 2–3.3σ | 98 % |
| 50 | 3 % | 48 | 1e-2 | 2.6–3.0 | 2.4–4.5σ | 97 % |
| 25 | 10 % | 24 | 0.1 | 4.8–10.3 | broken | 87 % |

  (These presets predate lookahead; their G(τ) deviations are the own-gap effect of §4.2.)
- **Rejected by the owner:** hard burst selection with background stretches stored as counts (run 139: 2.4–10×
  smaller, but 8–12 % of signal photons lose their position).
- **`.pto` format tttrq-0.2 (run 145):** an adaptive context arithmetic coder inside a ptolib `.pto` container.
  Exact at q100: 29.5 bits/photon; q90 20.0 (1.60× vs 32-bit, 1.49× vs xz); q75 16.8. Run 146 checks at q90/q75:
  Fano factors Δ ≤ 0.04σ, background-gap KS p = 1, bursts and burstML bursts identical, lifetimes ≤ 0.05σ. See
  tttrlib's [okf/design/tttrq-photon-codec.md](../../tttrlib/okf/design/tttrq-photon-codec.md) for the stub.

## 5. The T4L network: codecs on 33 real pairs and their twins (runs 161–170, 2026-12-02/03)

Data, twins and paths: [t4l-network-data.md](t4l-network-data.md). 300 s per pair. Model-based codecs were run on 8
pairs (5-44, 19-86, 44-150, 55-119, 60-132, 69-86, 70-119, 8-132).

### 5.1 Yardstick

A codec passes an analysis when the decoded-vs-raw difference is no larger than the experiment-vs-experiment
difference:
- twins: twin seed 2 vs seed 1;
- real data: the second half of the measurement vs the first half (the codec is applied to the first half).

Real measurements drift between halves (τ Δ/σ up to 12.6 on 70-119, E z 2.8), so the real yardstick is loose.

Analyses (run 164, all via tttrlib import of the decoded HT3): TCSPC decays (64 ps), burst E and τ, PDA (1 ms, 60×60),
FCS (green ACF, red ACF, G×R CCF), fFCS (species filters from low-/high-E bursts, sCCF; rank split since 2026-12-03),
Fano factors, and the H2MM posterior (run 169).

### 5.2 Sizes on real data (33 pairs)

| Code | bits/photon |
|---|---|
| HT3 file | ~60 (overflow records every 16 µs) |
| xz(HT3) | ~35 |
| lossless (adaptive KT) | ~31–33 (gap ~15–17, channel ~2.9, microtime ~13.2–13.5) |
| transparent ε 0.01 / 0.03 / 0.1 | ~25–27 / ~22–24 / ~19–21 |
| padded-burst hybrid, pad 0.5 / 2 ms | 4.8 / 5.5 (median; twins 6.2 / 6.8) |
| generic HMM / VB-HMM codecs | 0.02–0.2 |

Twins give nearly the same codec sizes as the real data.

### 5.3 What survives

| Codec | downstream analyses | H2MM posterior (169) |
|---|---|---|
| transparent ε 0.01–0.1 | all pass; E KS p = 1, PDA χ² ≪ 1, ACF Δ/σ 0.2–1.7 | z 0.02–0.1, widths equal (ratio 0.98–1.0) |
| padded bursts 2 ms | TCSPC, smFRET, PDA pass; **FCS fails** (ACF pass rate 0.30 real / 0.48 twin), Fano fails | ≡ transparent (z ≤ 0.15) |
| padded bursts 0.5 ms | as 2 ms | shifted on real data (E z ≤ 0.55, k z ≤ 1.1, 5–15 % wider): the cut truncates dwells |
| burst summary | FCS fails (ACF Δ/σ 7.8–13.8), E KS p down to 1e-8 | 9.8 / 7.5 (twins) |
| generic HMM, ML or VB, any size | **FCS ACF/CCF fail on every pair** (Δ/σ 5–21 vs yardstick 2–4.6), mostly E/PDA too | 4–7.5, widths up to ~50× |

**Why the generic HMMs fail:** a discrete symbol HMM cannot represent diffusion through the focus, so the
regenerated stream has the wrong correlations. Keeping the probability (VB) does not fix a wrong model class. On toys
the same HMMs looked good (run 132: n8 within 0.002 bits/photon of the oracle; run 143: a 7.8 kB n8 model
regenerated a stream as close as an independent repeat). Do not take those toy results as valid for real foci.

**VB evidence vs ML (run 168):** VB-EM with Dirichlet α = ½ + expected counts. The stored model is α; the decoder
draws θ ~ Dir(α); −ELBO is the Bayesian code length. Evidence picks n4 on twins (7 of 8 pairs) and n8 on real data.
ML −log L keeps falling with n, so it cannot choose a size.

**H2MM posterior settings (run 169):** tttrlib `HMM.sample`, 2 states, 1 µs time units, 4 chains × 500 draws, split
R̂ ≤ 1.1 on E-ordered draws. Three states were not identifiable at 1 µs (label switching).

**Padded-burst hybrid (run 170)** (owner's idea, 2026-12-03):
- Inside: bursts padded by 0.5 or 2 ms are coded with the transparent ε 0.03 code, with gate-level microtimes. The
  1 ps decay table cost 28 bits/inside photon; gate histograms cost 25.5.
- Outside: per-channel counts per 1 s bin plus a per-channel 48-gate histogram, decoded as uniform Poisson photons.
- 19–22 % of the real photons are inside (6–41 %).
- **It is a burst-level archive, not an FCS archive.** The outside model has no correlations below 1 s and drops
  sub-threshold molecules. The BNP-FCS outside model that tries to fix this is in [bnp-confocal.md](bnp-confocal.md).

## 6. Few-kB codes and the posterior (runs 127–133, 154)

- **The photons do not pin the relaxation times (run 127).** 10 of 34 fitted networks code the photons within ½
  log2 n = 10.5 bits of the best. Across them ⟨R⟩ agrees to ≤ 0.7 Å, but τ spans 6.5–24 µs (pair 0), 2.3–162 µs
  (pair 1) and 12–160 µs (pair 2). τ ≈ the photon spacing within bursts for every pair. The truth codes 33 bits worse
  than the best fit, so ½ log2 n is too tight a threshold.
  - Laplace samples lie 11 k–41 k nats below the MAP (run 124).
  - Tempered SMC collapsed to one ancestor by β = 0.01 (run 126).
  - The ln p gap ≈ −d/2 is not a valid convergence check for this non-Gaussian posterior.
- **Both encodings of the posterior work (run 129).** −log2 Z = 479,860 bits. Route 1 (sequential mixture
  arithmetic coding) is +0.8 bits, route 2 (bits-back rANS) −0.2 bits. Both decode exactly. A bit-exact coding path
  needs CPU fp64 (or quantised GPU results).
- **Path codec (run 154, 2026-12-01).** Store a posterior sample of the hidden path (FFBS at the photons plus
  uniformisation bridges), arithmetic-coded under the model prior. The decoder draws photons from P(X | path, θ).
  Step toy, 201 k photons, raw lossless 547 kB, I(X; S) = 4.6 kB:

| Path quantisation | size | vs lossless | realism (PIT vs fresh) |
|---|---|---|---|
| 1 µs | 7.6 kB | 72× | inside (KS micro at the fresh maximum) |
| 10 µs | 5.7 kB | 96× | inside |
| 100 µs | 3.7 kB | 150× | KS gap marginally above the fresh maximum |

  - The posterior state agrees with the truth for 98.7 % of photons.
  - Passage fidelity over ~1440 passages: photon-count correlation 0.989 and acceptor-fraction rmsd 0.073. Both
    equal regenerating from the true path (0.987 / 0.075).
  - **Not yet run on the network twins or real data.**

**Codec ranking given to the owner (2026-12-02), toy streams:**

| Code | bits/photon | note |
|---|---|---|
| lossless context coder | 22.09 | floor 21.76 |
| log-gap ε 0.03 + 46 gates + model redraw | 15.8 | transparent |
| same, ε 0.1 / 0.3 | 14.2 / 12.6 | borderline / detected by PIT |
| path codec (154) | ≈ 0.23 | 5.7 kB, perfect realism |
| information content | ≈ 0.18 | 4.6 kB |

On real data the physics level later read photons compressed to 8 TAC gates × 50 log-gap bins (8.15 bits/photon)
without change; see [smfret-photons-to-physics.md](smfret-photons-to-physics.md) §4.4.

## 7. Speed (runs 130, 131)

The usability target is 30 streams to a posterior in 10 minutes (≈ 20 s per stream including sampling).
- The forward filter is launch-bound: ~0.45–0.75 ms per step, independent of the state count at 16 chunks.
- K12 at 16 chunks: log-posterior 1.7 s forward, 6.1 s with gradient.
- Loop over 256 networks on 2 M photons: 4.5 s (K7), 18–23 s (K12).
- A pairwise matrix scan (parallel in time) is 4–20× *slower* than the loop, because n³ work beats the launch
  savings at burst lengths ≤ 150.
- So the target is about two orders of magnitude away with this filter. A fused kernel would belong in tttrlib.

## 8. Pitfalls found here

- **Chunk-start bias (run 151).** Starting each likelihood chunk from the stationary π biases the fit: photons
  arrive mostly in bright states. Level rates were off by 25 %, and the torch objective and the exact likelihood
  disagreed by 360 nats. **Fix: 64 preceding photons as uncounted warm-up per chunk.** The fits of runs
  128/133/134/143 were not rechecked.
- **Identical padded dead slots** give exactly degenerate eigenvalues; the `eigh` backward returns NaN and the
  padded rows never move (run 128). Use distinct dead-slot widths.
- A surrogate HMM can put mass on symbols with physical probability 0. Condition its samples on the observed
  support (run 133).
- τ_DA = τ_A makes the sensitised acceptor decay singular (run 149 used τ_A 1.2 ns for that reason).
- Local torch on macOS: set `KMP_DUPLICATE_LIB_OK=TRUE` before importing torch.
- tttrlib H2MM: give times in coarse units (1 µs). At 15.6 ns ticks the set of unique Δt explodes and fit/sample
  take far too long.

## 9. Open items

- Path codec (154) on the network twins and real data; bits-back to bring it from 5.7 kB toward I(X; S) = 4.6 kB.
- Information decomposition per pair on real data (planned as step 165; not done).
- tttrq-0.3: lookahead precision and the adaptive arithmetic coder in the `.pto` codec; register the `_tttrq.*`
  tags in MMFDB; C++ in tttrlib/ptolib.
- Remove the fork's ptolib copy `/home/tpeulen/tmp/ptolib_py` on home once the codec moves into the real repos.
- An FCS-preserving outside model for the padded-burst hybrid (attempted with BNP-FCS: [bnp-confocal.md](bnp-confocal.md)).
- Recheck the chunk warm-up bias in runs 128/133/134/143.
- Burst summary v2 with gate-level decay tables (not done).

## 10. November 2026: lossless and lossy codes, online coders (runs 104–130)

**Folder:** `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`, a local git repo that imp.bff gitignores.
The run-by-run notes are in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/PAPER_NOTES.md`, sections
"2026-11-22 physical MDL" through "127 / 128 / 129 / 130" and "Photon information budget".

**Data.** Unless marked "real", every number is from simulated streams: 6 FRET constructs sharing one network,
truth 0 at brightness ×2, 2.0-2.4 M photons. The network fits, error bars and the regeneration proof of the same
period are in [network-fits-november-2026.md](network-fits-november-2026.md).

### Owner framing (2026-11-21 to 11-24)

- "The physical model IS the compression of the data." The compression is lossy and "collapses to physics".
- The objective is rate constants, not a simple binning.
- A lossy code must keep at least 99 % of the kinetic information ("84 % is not enough").
- "Need exact first, keep JEPA as idea."
- The coder must learn the physics, and the encoding must carry errors: shot noise propagated to uncertainty.
- Coders read raw photons (exact Δmacrotime, microtime, channel). Ask before any design choice.

### Lossless: a photon is mostly shot noise

| Code | bits/photon | Run |
|---|---|---|
| TTTR T3 record | 32 | 122 |
| real PTU file (HBDNA; overflow records dominate) | 184.5 | 119 real |
| packed fixed width (14 Δt + 1 ch + 6 µt + 3 burst/pair) | 24 | 122 |
| xz | 17.95 (40 ns ticks) / 18.96 (12.5 ns ticks) | 122 / 111 |
| physics arithmetic coder, real file, bit-exact decode | 18.229 (12.5 ns ticks) | 111 |
| order-n contexts (cmix in PyTorch) | 16.92 | 122 |
| order-n + LSTM + learned physics (cmix in PyTorch) | **16.54** | 122 |
| true physics alone | 17.08 | 122 |
| prequential oracle (104) | 18.105 (xz 20.38, bz2 20.27) | 104 |

**111, the real arithmetic coder.** A 62-bit integer coder driven by the exact Gopich forward filter on quantised
times.
- The ideal −log2 P agrees with the likelihood to 5e-4 bits/photon.
- Burst counts cost 0.117 bits/photon (Elias γ).
- Decoding is bit-exact.
- Physics beats xz by 0.73 bits/photon (4 %).

**Where the bits go (122, 16.54 total):**
- interval octave 2.72;
- interval below the octave 7.22;
- microtime 5.56;
- channel 0.98;
- burst/pair bookkeeping 0.06.

About 13.8 of these bits are random given the state.

**Lessons from 122:**
- Exact-Δ "letters" are too unique for BPE: 260 k distinct letters in 2.63 M photons, so only 5 merges.
- BPE tokens on lossy symbols do not form either (1.00 photon per token).
- The logistic mixer needs updates every 2048 bits at lr 0.01. Slower updates make the mix worse than the best
  single expert.

### Kinetics are almost free in bits

- **111:** collapsing the true network to K2 costs about 10 bits per 673 k photons, so the kinetics carry about
  1e-5 bits/photon.
  - The ideal −log2 P of the networks relative to the truth: K7 −0.5, K5 +0.4, K3 +7.3, K2 +10.2 bits.
  - The coder's quantisation noise in a real file is a few bits, the same size as this signal.
- **The naive parameter cost k/2 log2 N overprices by more than 10×** (5034 bits for the 520-parameter truth). Most
  parameters are not identified, so price the model part by the Bayes mixture code (ln Z) or by k_eff.
- **106, information collapse.** Greedy merges and drops, loss = N × KL-rate of the photon process, information
  projection on two simulated datasets.
  - The truth goes from 18 to 7 states at ≤ 2 bits (τ 0.99-1.40×), and to 5, 4, 2 states at 9, 22, 47 bits.
  - The whole kinetic network is worth about 50 bits on 2e6 photons. The estimator noise is about ±3 bits.
  - Truth t4 (slow, 33-65 µs) collapses to 5 states.
  - Truth t2 (about 2 µs kinetics) collapses to 2 states at 0.7 bits. Its τ is unresolvable; report "τ < few µs,
    not resolved".
- **105** (Fisher/linear collapse from Hessians) failed by 4e3-1.3e5 bits, because the posterior is not Gaussian.
- **113, per construct.** The likelihood is a sum over FRET pairs, so the bits split per pair.
  - Network bits per construct are 0.7-13 per pair: t0 [5.1, 8.0, 11.3, 9.4, 7.4, 5.9]; t4 [1.1, 9.1, 0.7, 13.1,
    −1.1, 10.1] (pairs 18-496, 254-525, 254-570, 18-570, 525-570, 254-540).
  - Some constructs are nearly redundant for a given network. This is an experimental-design quantity.
  - Aggregation from the kinetics alone loses against the photon-scored greedy collapse. At K′ 7 on t0: greedy
    +2.0, DIB +6.4, spectral (Deng-Mehta-Meyn) +18.3 bits. The distortion has to be the photon-process KL.
- **110, spectral/Hankel surrogate: failed.**
  - Linear CCA resolves 1 mode per pair.
  - The χ² knee of the colour-only moments sits at K ≈ 5, matching 106.
  - The surrogate fit lands +18355 bits on exact TEST (+1917 after an exact refit), because colour-only moments
    lose the microtime.
- **117:** about 43 directions are learned (k_eff ≈ 43, from 21.5 bits of regret per doubling of photons). That is
  a few hundred bits of model for 2.4 M photons.

### Lossy codes with an exact likelihood

- **Construction.** Per photon, keep only a bin of the live interval and a microtime group.
  - The likelihood of the coded data stays exact: bin [a, b) replaces diag(e^{ev·l}) by
    diag((e^{ev a} − e^{ev b})/(−ev)).
  - Merged microtime classes are summed rows of the emission operator.
  - Pitfall: in the open last bin, d/dev of e^{ev·∞} is ∞·0 = NaN. Make the exponent finite before masking
    (`bin_int_safe`).
- **114:** kept = Δbits of wrong models vs the truth on the same TEST photons. This estimate has ±4-bit noise.
  - All 64 microtime classes with 2/4/8/16/32/64 interval bins: 6.5/7.4/8.0/9.1/10.2/11.2 bits/photon, kept
    0.46/0.64/0.82/0.98/0.99/0.99.
  - 16 interval bins with 1/2/4/8/16/64 microtime groups per colour: 3.6/4.4/5.2/6.2/7.2/9.1 bits/photon, kept
    0.55/0.75/0.84/0.89/0.92/0.98.
  - Colour alone loses half the kinetic information: the microtime separates the states.
- **116, noise-free estimator.** Rao-Blackwellised process KL: both filters run on the coded photons, and the
  one-step KL is summed exactly over all symbols. SE of kept ≈ 1e-4.
  - The worst case is always a state collapse (K3/K2), not a rate error. Rate-type errors keep ≥ 99.4 % already at
    8.4 bits/photon.
  - **≥ 99 % at 9.92 bits/photon** with the joint code: a microtime grouping per interval bin, 1536 symbols, 24 IB
    interval bins, 99.03 %. Separable codes cross 99 % at about 10.2 bits (64 log × 96 IB groups: 10.37 bits,
    99.37 %).
  - IB designs from the coarse collapsed K3 model match truth-designed ones within 0.3 %, so no oracle is needed.
  - Context-adaptive codes (27 decoder-side contexts) give no gain: 8192 symbols 10.40 bits, 99.27 %.
- **123, same learner for every encoding,** converged MAP. K12 τ in µs; truth 5.2 4.3 13.8 12.3 17.4 17.2:

| Encoding | bits/photon | τ (K12) |
|---|---|---|
| exact (lossless) | 16.54 | 17.8 5.5 18.3 13.4 25.4 13.2 |
| fixed:96:0 | 11.34 | 32.8 6.9 34.7 14.8 25.4 14.1 |
| fisher:24:1536 | 9.82 | 37.1 7.4 32.8 14.4 27.2 14.1 |
| ib:24:1536 | 9.80 | 24.2 5.6 17.6 14.4 26.2 13.6 |
| fixed:24:0 | 9.29 | 19.9 5.9 18.0 14.0 25.8 12.2 |
| fixed:8:8 | **4.74** | 22.7 4.4 17.2 12.9 24.2 13.5 |

  - **τ survives 4.74 bits/photon** (8 Δt bins × 8 microtime groups per channel), as well as with exact photons.
  - A Fisher-preserving code gives no gain over plain quantisation.
  - ⟨R⟩ is calibrated in every encoding (|z| ≤ 0.6).
  - Pair 0 is about 4× too slow in every encoding. 125 shows why: the likelihood is multimodal in pair-0 τ.
  - Correction: 122's "τ is not learned from IB symbols" was a **misdiagnosis**. The online learner had not
    converged, and the Laplace samples saturated at the 1000 µs window.

### Online (cmix-style) physics coders: 117 and 118

- **117, online coder on lossless photons.** Owner request: "fold the photons with a coder that learns the encoding
  while photons arrive; the learned encoding is the information."
  - Setup: 65 TRAIN blocks of about 38 k photons in random burst order. Each block is coded first, then learned
    (prequential).
  - Experts: splat networks K5/K7/K12, EM on block 0, then 6 Adam steps per block on the new block plus 2 replayed
    blocks. Adam runs in scaled coordinates with LR 1.0; 0.02 was 50× too small.
  - Mixer: Bayes with fixed share 1e-3.
  - **Polyak tail averaging is essential.** Constant-step Adam codes with jittering parameters and gives linear
    regret (474 bits). With averaging the regret after the one-off start (6839 bits) grows logarithmically: 21.5
    bits per doubling, 140 bits over 2.4 M photons. Blocks after about 8 code within about 1 bit of the true network.
  - Learned networks on held-out TEST: K12 +50.7, K7 +55.0, K5 +64.6 bits vs the truth. Raw (non-averaged)
    iterates: +613 to +750.
  - The mixer shifts from K12 to K7 after about 1.6 M photons.
- **118, the online coder drives the lossy code.**
  - The code is redesigned from the best expert at blocks 1, 2, 4, 8, 16, 32 (24 IB interval bins + joint microtime
    grouping, 1536 symbols per construct). Learning uses the coded symbols only.
  - Stream rate 9.81 bits/photon, truth 9.80 on the same symbols.
  - Kept: rates 99.73-99.75 %, collapsed K5 99.00 %, K3 98.67 %, K2 98.32 %. The worst case, 98.3 %, is just below
    the target.
  - Networks learned from the lossy stream are worse on raw TEST: K7 +139.6, K12 +413.8 bits. EM needs raw
    photons, so Adam starts from scratch and lands in a worse basin.
- **Decoding.**
  - The decoder replays the learning and ends with the same network. A real file needs bit-reproducible learning
    (seeds, deterministic arithmetic; GPU float math is not).
  - Time within a bin and class within a group (about 8 bits/photon) are lost by design. They can be resimulated
    consistently from the learned network. Uses: standard analyses on the compressed file, multiple imputation,
    and a missing-physics detector.
- **Extrapolated scale (not measured).** 20 GB of TTTR (about 5e9 photons):
  - about 11 GB as a lossless physics code (real data with 4096 microtime channels: about 14-16 GB);
  - about 6 GB lossy at ≥ 99 %;
  - about 0.6-2 GB for burst photons only, with background as a rate;
  - about 1 kB for the learned network itself.

### Real data (119, HBDNA PIE / polarisation PTU)

- **File:** `/home/tpeulen/data/hbdna/MalE-11Atto655-HBDNA-AL488-Lipo+100uM-Malt.ptu` on home. Never commit it.
  - 24.7 M photons, 4828 s, 4 detectors with PIE, microtime 80 ps (used range 0-503), macrotime 40 ns.

| Code | bits/photon |
|---|---|
| PTU (about 118 M of 142 M records are overflow records) | 184.5 |
| zlib on separated streams | 31.1 |
| xz / bz2 | 25.2 / 25.3 |
| adaptive context coder | 23.7 |
| lossy, interval to its octave + 32 microtime bins (information kept not measured) | 9.2 |
| lossy, interval 2^-2 relative + 64 microtime bins | 12.1 |

- Adaptive-coder parts: channel 1.9, interval bucket 3.1, interval mantissa 10.6 (raw), microtime 8.1.
- Kept information can be measured only with a physics model of this experiment: PIE, 4 polarised channels, G and
  IRF from the Rh110 references. Not built in November.

### τ error bars and the multimodal likelihood (123-127)

- **Per-photon Fisher.** s_j = ∇ ln P(photon j | past) is a martingale difference, so F = Σ s sᵀ. It is estimated
  with 64 Rademacher projections in one batched backward pass (`is_grads_batched=True`).
  - The bars widen, but |z_lnτ| stays 11-195.
  - Laplace is invalid: its samples lie 11k-41k nats below the MAP, against d/2 = 106-176 for a Gaussian.
- **MCMC.** Batched MALA (16 chains, likelihood + gradient on 2 M photons in 6 s on the XPU) and
  Metropolis-within-Gibbs on near-dead splats stay at the MAP's τ (z −1.9 to 7.8).
- **125, multimodal likelihood.** Optima of near-equal height have pair-0 τ 3-6× apart.
  - fixed:24:0: MAP K7 is +0.2 nats vs the truth, with pair-0 τ 22.0 µs. The truth basin gives 6.4 µs (true 5.1).
  - So the photons do not pin pair-0 τ. This is not an encoding effect: it is the same in the lossless fit.
- **126** (2026-11-26): tempered SMC from prior to posterior collapsed to one lineage by β = 0.01. Its final
  particles were 230 nats below the MAP.
- **127, MDL set** (2026-11-26, fixed:24:0, Δ ≤ ½ log2 n = 10.5 bits): 10 of 34 networks.
  - ⟨R⟩ agrees to ≤ 0.7 Å across the set.
  - τ spans 6.5-24 µs (pair 0), 2.3-162 µs (pair 1) and 12-160 µs (pair 2).
  - The truth's own parameters code 33 bits worse than the best fit, so ½ log2 n is too tight and these ranges are
    lower bounds.
- **Reading:** "how compressible" and "how identifiable" are the same question. Several equally short codes are
  several physical explanations. Error bars must come from the set of equally good codes, not from the curvature at
  one optimum.

### Compress to a distribution, and the runs of 2026-11-26 (128-130)

- **Owner, 2026-11-26:** with ambiguous data the compressed physics is the posterior over networks. The shortest
  code is the Bayes mixture code −log2 Z. It equals the prequential code with the posterior predictive. Two routes:
  1. a sequential mixture with an arithmetic coder;
  2. bits-back (BB-ANS), whose net cost is KL(q‖prior) + E_q[−log2 p(D|θ)].
- **129:** both routes decode exactly on 9 networks and 100,880 photons. Route 1 costs +0.8 bits over −log2 Z;
  route 2 nets −0.2 bits. The posterior there was degenerate (truth weight 1.000).
- **128:** the prequential evaluator was not yet structure-sensitive. A padding bug is suspected: padded K12 must
  equal unpadded K12 to the bit.
- **130:** see "Speed" in [network-fits-november-2026.md](network-fits-november-2026.md). The pairwise scan is 4-20×
  slower than the loop.

### Scripts

All in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`:

| Run | Script |
|---|---|
| 104 | `2026_11_22_104_prequential_mdl.py` |
| 105 | `2026_11_22_105_physical_codec.py` |
| 106 | `2026_11_22_106_info_collapse.py` |
| 110 | `2026_11_23_110_spectral.py` |
| 111 | `2026_11_23_111_tttr_coder.py` |
| 113 | `2026_11_23_113_rd_design.py` |
| 114 | `2026_11_23_114_lossy_bins.py` |
| 116 | `2026_11_23_116_kl_codes.py` |
| 117 | `2026_11_23_117_online_coder.py` |
| 118 | `2026_11_23_118_online_lossy.py` |
| 119 | `2026_11_23_119_real_ptu.py` |
| 122 | `2026_11_24_122_cmix_tokens.py`, `2026_11_24_122_figure.py` |
| 123 | `2026_11_24_123_lossy_codes.py` (env `CODE=fixed:NB:G|ib:NB:N|fisher:NB:N|exact`, `FISHER=photon|burst`, `FRP`, `STEPSF`) |
| 124 | `2026_11_24_124_tau_posterior.py` |
| 125 | `2026_11_24_125_tau_bias.py` |
| 126 | `2026_11_24_126_tempered_smc.py` |
| 127 | `2026_11_24_127_mdl_set.py` |
| 128 | `2026_11_26_128_compress_agent.py` |
| 129 | `2026_11_26_129_posterior_coders.py` |
| 130 | `2026_11_26_130_scan_bench.py` |

Key figures are in `.../results/`: `2026_11_23_114_lossy.png`, `2026_11_24_122_compression.png` and
`2026_11_24_123_rate_physics.png`.

## See also

- [smfret-photons-to-physics.md](smfret-photons-to-physics.md): the automated pipeline (184) that took over from this work.
- [volume-models.md](volume-models.md): why the focus must be modelled.
- [bnp-confocal.md](bnp-confocal.md): Pressé-style nonparametrics, and the BNP-FCS outside model.
- [t4l-network-data.md](t4l-network-data.md): the T4L data and the twins used in §5.

## 2.7 What each detected mark encodes (run 196, 2026-12-10)

Script: `prototypes/fret_network_landscape/2026_12_10_196_marks_fisher.py`. Results:
`results/2026_12_10_196_marks.{json,png}`. The model computes the per-photon Fisher matrix over (R, ln γ, ln ρ, r∞) for every subset of colour/microtime/polarisation, with ps-PIE at R 40 Å, ρ 1 ns and r∞ 0.1.
- **Intensities alone determine nothing.** Colour fixes only Eγ. Steady-state anisotropy fixes only one ρ/r∞ combination (the Perrin degeneracy).
- **Microtime alone** determines R and γ together (the colour mixture of the decay carries γ). Colour + microtime gives R to 1 Å in 187 photons, with γ from the same photons.
- **Polarisation** adds nothing about R or γ given colour and microtime. It carries all of the ρ and r∞ information.
  - ρ and r∞ are strongly correlated: the efficient information is 15 % of the diagonal.
  - ρ to 10 % needs 4.4e5 photons and r∞ to ±0.02 needs 2.5e5, because only donor photons are polarised.
  - So orientation is an ensemble quantity for a FRET state at 40 Å.
- **Macrotime (run 152):** 0.137 of 0.147 bits/photon of the occupancy information and no conformation information.
- **IRF 0.15 ns** keeps 95 % of both the R and the ρ information.

Paper 2: the encoding section is now "Information of a single photon: encoding and detection". Its subsections, in order:
- framework (`sections/frame.tex`);
- general measures;
- detection (`sections/marks.tex` and `sections/balance_split.tex`);
- encoding (waveforms);
- photon budget (`sections/balance_bleach.tex`).

Macros are `mk*` from `extract_marks.py`.
