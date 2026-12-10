---
type: research
title: Excitation as the encoder — frequency-domain simulation of MFD/PIE/anisotropy and optimal excitation waveforms
description: One frequency-domain forward model for every excitation scheme (ps-PIE, ns current pulses, gain-switched, sine, square, PRBS, chirps, CW); Fisher information per photon for lifetime, rotation, distance distributions, mixtures and dynamics; modulation-budget theorem; waveform design; Bayesian p(R). Material for paper 2.
---

# Excitation as the encoder: frequency-domain MFD simulation and optimal waveforms (study 2026-11-09, integrated 2026-12-10)

> **Disclosure status (read first).** This was the confidential "side_cw_lifetime / cheap-diode MFD" side line.
> On 2026-12-10 the owner lifted the keep-out-of-okf rule so the work can go into paper 2.
> - The patent check is still open. The prior-art notes say Europe has essentially no grace period.
> - imp.bff (`fork` = github.com/tpeulen/imp.bff, upstream Fluorescence-Tools/IMP.bff) is **public**. Pushing the
>   commit that adds this page is a public disclosure.
> - **Do not push imp.bff `dev` past this commit until the owner has decided on filing.** A local pre-push hook in
>   `/Users/tpeulen/dev/imp.bff/.git/hooks/pre-push` refuses pushes that contain this file.

Source study (prototype repo, no remote):
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/side_cw_lifetime/`. It has four reports:
- `report.md`: CW / modulated / pulsed lifetime and anisotropy;
- `hetero/report.md`: distance distributions, mixtures, dynamics;
- `design/report.md`: window design, bleaching, codes, antibunching, joint estimation;
- `bayes_pR/report.md`: Bayesian multimodal p(R), 2,028 posterior runs.

Patent notes: `patents/report.md`, `patents/followup_likelihood_antibunching.md` and
`/Users/tpeulen/dev/research_notes/Frequency domain MFD patentability/` (`invention.md`, `prior_art.md`, `legal.md`).
The hardware proof-of-concept plan is `/Users/tpeulen/dev/cmc/okf/hardware/cw-fd-smfret-poc.md`.

## 1. The idea: one frequency-domain forward model, the waveform is the code

Every MFD/PIE/ALEX experiment is described by one periodic excitation waveform per laser, e_D(t) and e_A(t):
- PIE is two interleaved waveforms;
- µs-ALEX gates them;
- CW is e ≡ 1.

The photon law of a detected photon is the symbol (colour, polarisation, phase φ = microtime mod period):

p(c, s, φ) ∝ IFFT[ Ê(f) · K̂_cs(f) ] ⊛ jitter + background

K_cs are the analytically periodised, bin-integrated decay kernels:
- donor;
- sensitised acceptor k_T k_A (e^{−k_A t} − e^{−k_DA t})/(k_DA − k_A);
- direct acceptor;
- ∥/⊥ weighting by (1 + 2r(t)) and (1 − r(t)), with r(t) = r0 e^{−t/ρ}.

Gaussian jitter is a multiplication by exp(−2(π f σ)²). The models are on a 4 ps grid, `hetcore.py` (validated
against `fd.py` to 1e-12) and `fd.py` with polarisation. Distance distributions enter as Gauss–Hermite nodes or
1 Å grid components.

Consequences:
- **Pulsed TCSPC/PIE, gain-switched and current-pulsed diodes, sine/square FD, PRBS/Hadamard codes, chirps, sweeps
  and CW are one model.** Only Ê changes. "Time domain vs frequency domain" is not a different physics. It is the
  choice of excitation code.
- **The information per photon is the Fisher information of this photon law.** It extends run 193 (one photon
  under ideal pulses, PIC §2.6) to arbitrary excitation. F = σ_τ√N/τ (Köllner–Wolfrum); 1/F² = information per
  photon relative to ideal.
- **The simulator is the same object.** `mfd.py` samples phases from these laws for 51,722 bursts with µs-ALEX,
  polarised donor detection, background and jitter. It re-times the same photons for each scheme, so every scheme
  is compared at equal photon budget.

## 2. The modulation-budget theorem (why low duty beats frequency diversity)

For a mean-normalised waveform e with Fourier coefficients c_k, Σ_k 2|c_k|² = var(e).
- Any waveform bounded between 0 and 2× its mean (sine, square, chirp, sweep, 50 % PRBS) has var ≤ 1: sine 0.5,
  square 1. A sweep or chirp only divides this budget among frequencies.
- A rectangular pulse of width w at period P has var ≈ P/w − 1: 11 for 2 ns, 24 for 1 ns, about 350 for 70 ps.
  Every harmonic up to about 1/w then has full depth.
- **The information is carried by a high peak-to-mean ratio (low duty), not by frequency diversity.**
- **Codes have no multiplex advantage under Poisson counting.** Binary 0/1 at 50 % duty has var = 1. A 50 % PRBS
  reaches 0.21–0.32 of a single window; sparse PRBS at 6 % duty reaches 0.84–0.96. Codes win only under a binding
  peak-power limit, and there a single 4 ns window is better still.

## 3. Information per photon by excitation scheme (2 % background, 50 ps jitter)

| excitation | F = σ_τ√N/τ | information per photon vs pulsed |
|---|---|---|
| ps-pulsed 70 ps (PIE) | 1.04–1.12 | 1 |
| gain-switched diode 0.2–1 ns | 1.19–1.54 | 0.5–0.8 |
| rectangular current pulse 1–2 ns, perfect extinction | 1.10–1.43 | 0.6–0.9 |
| same, off-level 1 % / 5 % of peak | 1.39–1.67 / 2.0–2.8 | 0.4–0.6 / 0.15–0.25 |
| square 50 %, best f | 1.76–1.88 | 0.35 |
| sine m = 1, best f (ωτ ≈ 1) | 2.45 | 0.2 |
| sine m = 0.5 | 5.6 | 0.04 |
| pure CW, antibunching pairs only (200 kHz) | ~60 | ~3·10⁻⁴ (= 2(ζ(3)−1)·I·τ ≈ 0.40·I·τ, exact) |

- **Extinction dominates.** An off-level of 1 % of the peak during the off-time is 10–20 % of all excitation at
  40 MHz with 1 ns pulses.
- **Sine is best at ωτ ≈ 1,** so one frequency cannot serve both τ_D 4 ns and τ_DA 0.5 ns.
- **Jitter hardly matters** for phase methods: < 5 % up to 200 ps.

**Rotation:** F_ρ is about 7–15 for every scheme, pulsed included. Time-resolved anisotropy is a sub-ensemble
quantity everywhere. Modulated or current-pulsed diodes are within 1.0–1.6× of pulsed. Steady-state r per burst
needs no pulses.

**Simulated MFD** (`mfd.py`, `fig_mfd_2d.png`): per-burst robust SD of τ for D-only / E 0.25 / E 0.75 / τ_A:
- pulsed 8.7 / 10.8 / 19.6 / 10.4 %;
- rectangular 2 ns 11.3 / 14.0 / 25.9 / 13.8 %;
- sine 80 MHz 30 / 33 / 64 / 32 %.

The E–τ and r–τ histograms survive with current pulses. Pure CW gives no per-burst τ: one sub-ensemble lifetime per E
bin, weighted ⟨τ³⟩/⟨τ²⟩, which needs its own "CW dynamic FRET line".

## 4. Two information sources: first order (phase) and second order (antibunching)
- **(a) Phase relative to the waveform.** Information is 1/F²: sine 0.17, square 0.32, current pulses 0.4–0.8,
  pulsed 0.8–0.9.
- **(b) Antibunching pairs.** About 0.4·I·τ: 0.6–5·10⁻⁴ at 50–300 kHz, linear in I.
- **(a) and (b) add.** With any useful modulation, (b) adds ≤ 0.2 % to τ. No waveform design gives a useful
  per-burst antibunching channel; the net pair information is −1.4 % to +4 % of (a).
- **Only (b) gives:**
  - the absolute k_exc;
  - the emitter number;
  - D→A transfer timing;
  - ns–µs dynamics (ns-FCS).

## 5. Optimal excitation design (`design/`)
- **Best fixed pattern:** a single 0.5 ns rectangular current window with a 15 ns gap, i.e. a 15.5 ns period (the design report rounds this to "16 ns, 62.5 MHz"). Use 23–25 ns if
  bleaching is weak.
  - Off-level ≤ 0.1 %; falling edge ≤ 0.3 ns, rising edge ≤ 0.6 ns.
  - The waveform is measured on scatter.
  - It is within 0.91 (no bleaching) to 1.03 (strong two-step bleaching) of ps-PIE per burst, at 7.3–26× lower peak
    intensity.
- **Mixing window lengths does not help.** The shortest window is the most informative at every τ from 0.3 to
  4.5 ns. The optimum over 10 widths puts all weight on 0.5–1 ns. Geometric sequences reach only 0.63–0.82.
- **Bleaching moves only the best period.** Two-step bleaching per excitation is ≈ b_S·p/2 for w ≲ 2τ, so it is
  set by the excitation probability per window, not the peak intensity.
- **PIE ↔ ALEX dial:** 2–8 % duty is optimal. Beyond about 15 %, first-order information falls faster than the
  photon budget grows.
- **Fast dynamics:** all designs give t_r within 1.4× of each other at the best excitation level.
- **Joint (R, σ_R, t_r, τ_D, x) at about 100 bursts** works with short windows, except at t_r ≈ 1–10 ns. That
  static-vs-dynamic degeneracy (3–5.5× in σ_R) holds for every design, ps-PIE included. Pairs break it from
  t_r ≳ 30 ns.

## 6. Distance distributions, mixtures, dynamics (`hetero/`, `bayes_pR/`)
- **σ(σ_R) = 2 Å at R̄ 52, σ_R 6 Å:**

  | scheme | D-only decay (donor photons) | DA, D-ex photons (with colour + ALEX) |
  |---|---|---|
  | pulsed | 1.1·10⁴ | 614 (≈ 3 bursts) |
  | rectangular 1 ns, clean | 1.3·10⁴ | 650 |
  | sine 80 MHz | not identifiable | 2,430 |

  A single sine gives 2 numbers for 3 parameters. Donor-only analysis is fragile to background and pedestal; D+A
  is robust but needs γ to ≤ 2–3 %.
- **Model-free p(R)** (Fisher eigen-modes at 10⁴ / 10⁵ / 10⁶ donor photons): pulsed 3 / 4 / 6, 1 ns pulses
  2 / 4 / 5, chirp/sweep/square 1 / 2 / 3. A single sine has a hard maximum of 2 (4 with DA).
- **Per-photon state information** (symmetrised KL per D-ex photon, E 0.2/0.8): colour 0.79; colour + phase
  pulsed 1.40 (×1.76); rectangular 2 ns 1.17; sine ≤ 0.90. This matches run 193 (PIC §2.6), where the microtime
  cuts photons per state 2.5×.
- **Dynamic FRET lines depend on the waveform.** The apparent τ of a 50:50 0.8/3.2 ns mixture is 2.72 (ideal
  pulsed), 2.61 (rectangular 2 ns), 2.57 (sine 80 MHz) and 2.12 ns (320 MHz). Compute the lines per waveform by
  KL projection.
- **Bayesian p(R)** (K = 6 truncated Gaussians, Dirichlet, tempered SMC + HMC, 512 particles):
  - SBC is uniform (KS p 0.11–0.93), and 90 % intervals cover 88–94 %.
  - For 42/60 Å at 3·10⁴ D-ex photons, P(n ≥ 2) is 0.98 (pulsed, 1 ns), not the report's "≥ 0.99"; P(exactly 2) is only 0.69–0.70. With a sine, P(2) is 0.42 / 0.49 / 0.52 and band coverage 0.60–0.70 at N ≤ 3·10⁵.
  - The resolution limit for two σ 3 Å modes is 12–15 Å; the photon cost rises steeply with separation (2·10³ / 7·10⁴ / 3·10⁵ / 2·10⁶ / 2·10⁷ at Δ 18 / 12 / 10 / 8 / 6 Å), a log-log slope of about −8.5. The report's "Δ⁻⁶" is wrong.
  - A trimodal 38/50/62 Å is not resolved at ≤ 3·10⁵.
  - An unmodelled 0.5 % off-level creates a false mode in every replicate.

## 7. Photon-by-photon likelihood with periodic excitation (sketch, not implemented)
Gopich–Szabo with the ns photophysics kept:
- hidden state = conformation ⊗ (G, D*, A*[, T]);
- Q(t) = K_conf ⊗ 1 + 1 ⊗ Q_ph(t), with k_e(t) = k̄_e·w(t mod P) gated by ALEX;
- L = 1ᵀ Π_i [(R_{c_i} + b_{c_i} I) U(t_i, t_{i−1})] p₀.

Phase and antibunching information both come out of it. Use the one-period (Floquet) propagator for long gaps. At
low excitation it reduces to the usual w ⊛ decay microtime model. This is the general form of the 184/192 MMPP
likelihood (PP §4). There, the pulsed waveform enters only through the IRF.

## 8. How this enters paper 2
Paper 2 asks how much a photon tells and how to keep it. This study supplies the encoding side.
- **The excitation waveform is the source code.** The modulation-budget theorem plus the Fisher table say low-duty
  pulses are near-optimal. Sine, square, chirps and 50 % codes waste information per photon. Cheap ns current
  pulses keep 0.6–0.9 of it.
- **The detection codes (gates, log-gap) are the channel code.** PIC §4 shows they keep ≥ 0.97 of the Fisher
  information at 5.8 bits.
- **The frequency-domain forward model is the unifying simulator** for MFD + anisotropy + PIE/ALEX under any
  excitation.
- New claims 28–33 are in `paper-photon-compression.md` §2.
- **Still missing for the paper:**
  1. Run the 184/192 likelihood with a non-pulsed waveform (replace the IRF by the measured waveform), on twins.
  2. A Monte Carlo of the joint and pair channels (§5; only the first-order CRLB is MC-validated).
  3. κ² and linker-dye models (all runs use κ² = 2/3, isotropic rotor, γ = 1).
  4. An experiment (the cmc proof of concept) to show the effect on real photons.
  5. The patent decision before submission.

## 9. Literature to cite and to position against
- **Patents** (status estimates; see `patents/report.md`):
  - Seidel, Brand, Günther US 6,137,584 (expired): per-photon delay against a periodically modulated excitation.
  - Weiss et al. ALEX, US 7,456,954.
  - Lee & Notari: PRBS CW diode.
  - ISS/Gratton DFD.
- **Papers:**
  - Pressé et al., Single-photon smFRET I–III (Biophys Rep 2022/23): λex(t) is mentioned in I.
  - Zarrabi … Börsch arXiv:0708.3910: AWG-gated ns windows.
  - Nettels/Gopich/Schuler ns-FCS.
  - Berglund 2002.
  - Sakhapov/Enderlein 2022.
  - Lakowicz FD distance distributions (1988–1994).
  - Kalinin 2010 / Barth 2022: FRET lines.
  - Eggeling 1998/2006: bleaching.
  - Köllner & Wolfrum 1992: from memory, to verify.

## 9b. Corrections found when the manuscript numbers were regenerated (2026-12-10)
Every manuscript number is now recomputed from the result files: `paper_photon_information/make_numbers.py` plus
`extract_sidecw.py`. This found errors in the source reports:
- the period is 15.5 ns, not 16 ns;
- the cost exponent is about −8.5, not −6;
- P(n ≥ 2) is 0.98, not ≥ 0.99;
- the peak-intensity ratio is 7.3–26, not 7–25;
- the hetero Monte Carlo bias reaches 0.73 Å (D, rect 2 ns, σ_R 12, 2·10⁴ photons), not "≤ 0.5 Å"; its SD/CRLB is
  0.70–1.19 (its summary says 0.8–1.2);
- the 50 % PRBS ratio is 0.22–0.31 exactly ("0.21–0.32" is outward-rounded);
- "pairs −1.4 % to +4 %" holds for moderate bleaching only (−3.6 % to +6.0 % without bleaching);
- "duty 2–8 % optimal" is not stored anywhere. The manuscript now states the criterion: per-burst σ(ln τ) within
  10 % of ps-PIE at τ = 1 and 4 ns, which gives 2.3–8.3 %.

## 10. Files
- **Scripts:**
  - `side_cw_lifetime/{fisher,mc,analyze,polar,fd,fd2,mfd,summ_fd}.py`
  - `hetero/{hetcore,hetfd,analyze_het,mc_hetero,systematics,hetnp,npmc,check_core}.py`
  - `design/{dcore,designs,info,robust,evalfull,pr,antib,dyn,joint,analyze,analyze2}.py`
  - `bayes_pR/{bpr,run_grid,analyze,crlb_mix}.py`
- **Figures:** `fig_modulation_fisher.png`, `fig_mfd_2d.png`, `fig_cw_lifetime.png`, `fig_polarization_jitter.png`,
  `hetero/fig_het_*.png`, `design/fig_*.png`, `bayes_pR/fig_*.png`.
- **Large results:** `bayes_pR/res_*.jsonl` (≈ 41 MB) is kept out of git; `design/mix.json` (16 MB) is on home only.

## See also
[paper-photon-compression.md](paper-photon-compression.md),
[photon-information-and-coding.md](photon-information-and-coding.md) §2.6,
[smfret-photons-to-physics.md](smfret-photons-to-physics.md).

## 11. Colour vs microtime and the photon-budget balance (run 194, 2026-12-10)

Script: `prototypes/fret_network_landscape/2026_12_10_194_colour_microtime_balance.py`. Results:
`results/2026_12_10_194_balance.{json,png}`. Paper 2 §"Intensity and microtime are complementary"
(`paper_photon_information/sections/balance.tex`, macros `bal*` from `extract_balance.py`).
- **Split per donor-excited photon (ps-PIE, ideal):** at 40 Å, colour carries 38 % of the R Fisher information and microtime-given-colour 62 %. The microtime share is 64/62/49/14 % at 30/40/50/70 Å.
  - This matches the 152 decomposition (step toy: channel 62 %, microtime 38 % of the conformation information).
  - The split depends on the order of the chain rule: microtime alone carries only 14 %. Microtime given colour is worth 2.2–5.6× more (the acceptor rise).
- **Orthogonality, exact:**
  - In the Fisher matrix over (R, ln γ), colour is rank one. The microtime-given-colour block has no γ component (relative size < 2e-11).
  - With γ estimated from the same photons, the remaining R information equals the microtime-given-colour part exactly.
  - So per state, without a γ calibration, only the microtime informs R. Across a data set γ is shared: the microtimes pin it, then the colour counts in full. This is self-calibration from photon counts.
- **Balance (dial from `side_cw_lifetime/design/dyn.json`; opt10, P_bleach ≤ 0.1; N at τ 4 ns):** the measure is distance information per molecule at 40 Å, relative to ps-PIE.
  - CW gives 1.10–1.64× more photons but only 0.41–0.62 of the information with γ known, and 0 with γ from data.
  - The best waveform is a 0.3 ns window (1.4 % duty) at 1.03–1.09×.
  - 2 ns windows give 0.88–0.93×, 4 ns 0.72–0.77× and a 50 % square 0.54–0.70×.
  - The optimum is a few per cent duty, not CW.
- **Caveats:**
  - Bleaching scenarios are anchored to an onset irradiance only.
  - Acceptor bleaching is not in the budget.
  - Only a single R is treated; no distributions.

## 12. FRET-pair photobleaching along the dial (run 195, 2026-12-10)

Literature: `prototypes/fret_network_landscape/side_cw_lifetime/design/literature_bleaching.md` has 28 papers, per-dye parameters and the paywalled papers still to obtain.

**Key measurement (Kong et al. 2007, JACS 129:4643):** in the same instrument, with Alexa488/647 at equal mean power, acceptor bleaching is 4× larger with ps-diode ns-ALEX/PIE than with CW µs-ALEX (E 0.9).
- Pathway: the FRET-excited acceptor S1 absorbs a donor-laser photon. For Alexa647 the triplet route is negligible.
- Eggeling 2006 reports ×5 for Rh110/Cy5.

**Model (`2026_12_10_195_fret_bleaching_balance.py`):**
- ns-scale donor S1 with saturation; acceptor S1 fed by FRET.
- Acceptor bleaching = b_A ∫ k (k/k_ref)^(β−1) S_A dt.
- Validation:
  - β = 1 gives ps/CW 0.63 at 70 ps: the pulse ends before FRET has filled the acceptor's S1.
  - Kong's ×4 needs β = 1.36, which matches Oracz 2017 (β 1.35–1.89 for red dyes; Atto647N 1.39). Two independent measurements, one model.
- Donor triplet parameters: Chmyrov thesis (Atto488).
- Extinction 1000:1.
- b_A is unknown and scanned over 0 and 1e-5 to 1e-3.

**Results (R 40 Å, information per molecule relative to ps-PIE, γ known):**
- **CW:** 1.6–2.2× more photons, but only 0.60–0.84 of the information.
- **Sine 80 MHz:** 0.64–1.00 (40 MHz: 0.54–0.89).
- **ns windows:**
  - They beat ps-PIE only when b_A = 0 (2 ns window: 1.16).
  - From b_A = 1e-5 on, no waveform beats ps pulses.
  - ns windows (≈ τ_DA) are the worst case for the acceptor: 0.57 at the largest b_A.

**Conclusion:**
- The hypothesis that bleaching savings from CW or frequency-domain excitation outweigh the lost microtime is not supported under the measured acceptor pathway.
- Short pulses win twice: they keep the microtime, and they end before the acceptor is excited. This is also why Kong proposes shorter pulses.

**Open:**
- Measure b_A and β per dye pair (ps vs CW at several E).
- Model 0.1–0.3 ns windows and fs pulses.
- Acceptor direct excitation (PIE red pulse) is not yet in the bleaching budget.
- Only one distance (40 Å) has been treated.

Paper 2 section: `paper_photon_information/sections/balance.tex` (macros `blc*` from `extract_bleach.py`).

## 13. Pulse train, alternation and head imperfections (runs 200 / 200b, 2026-12-10)

Question from the hardware session (rvzingle.electronics): how to alternate, how long the gates, what the head's imperfections cost. Scripts `prototypes/fret_network_landscape/2026_12_10_200_alternation_head.py` and `2026_12_10_200b_simulated_head.py`; full numbers in `side_cw_lifetime/design/report.md` §16. Paper 2 section: `paper_photon_information/sections/alternation.tex` (macros `nal*` from `extract_alternation.py`).

**Model:** run 194 law (γ free), run 195 bleaching (β 1.36, b_A scanned), dcore µs photophysics integrated through a 1 ms transit with explicit gates; opt10.

**Findings (R 40 Å, Alexa488/647, b_A 1e-5):**
- **Interleave, don't alternate in µs.** The A window inside every period gives up to 7.2× the information per molecule of 50 µs ALEX, and 1.35× the best µs-ALEX at any gate length (Atto647N 1.35). Cause: Alexa647 goes cis under FRET excitation; only red light returns it. The simple choice is green at 0, red at 8 ns in 16 ns (6.0×).
- **ps-PIE:** better per photon, but per molecule the best 1 ns interleaving gives 1.15–1.4× ps-PIE.
- **If µs-ALEX:** keep H 2–5 µs for Alexa647 (H 1 µs 5.3×, 500 µs 0.27×); it hardly matters for Atto647N.
- **Head imperfections per photon:**
  - off-level 0.1 %: 0.93;
  - 1 %: 0.74;
  - red 0.01 %: 0.999;
  - known delay: free;
  - unknown constant delay: 0.60;
  - jitter 0.25 ns: 0.94;
  - relaxation spike: 0.92.
- **Simulated head shapes (NOT measured; ngspice + laser rate equations, green 520 nm assumed):**
  - Waveform known: 0.89–0.93 of the ideal rectangle per photon.
  - Per molecule: interleaved 0.89 of ideal, 1.1× ps-PIE, 1.76× the same head in 5 µs ALEX.
  - Unknown delay drift: 0.60–0.68.
  - Jitter ≤ 6 ps and gate-on weak pulses (0.05 % of a 5 µs gate): negligible.

**Consequence:** measure the waveform including its delay on scatter (or hold the delay), and interleave.

**Open:**
- Decompose why run 195 favoured ps pulses (γ known, no dark states) while run 200 favours 1 ns interleaving.
- Measure b_A at both wavelengths.
- Replace the simulated head shapes with measured ones.
