---
okf_version: "0.2"
---

# Paper 2 plan: photon compression (state 2026-12-10)

**What this page is:** the plan for paper 2 of the owner's four-paper series (2026-12-10). It maps each claim to its
evidence, says what the draft already has, and lists the missing runs and controls.

Main source: [photon-information-and-coding.md](photon-information-and-coding.md) (cited as PIC §n). Others:
[smfret-photons-to-physics.md](smfret-photons-to-physics.md) (PP §n), [bnp-confocal.md](bnp-confocal.md),
[volume-models.md](volume-models.md), [t4l-network-data.md](t4l-network-data.md), the paper 4 plan
[paper-photons-to-dynamic-structures.md](paper-photons-to-dynamic-structures.md), and tttrlib's
`/Users/tpeulen/dev/tttrlib/okf/design/tttrq-photon-codec.md`.

Path abbreviations:
- `P` = `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape` (own local git repository, gitignored in imp.bff)
- `R` = `P/results`
- `D` = `P/paper_photon_information` (draft `D/main.tex`, `D/main.pdf`, research design `D/RESEARCH_DESIGN.md`)
- Run notes: `P/PAPER_NOTES.md`. "Run 152" = `P/2026_12_01_152_shot_noise_vs_information.py`.

**Two warnings before using any number:**
- **Toys vs real data.** Runs 104–160 are simulations (toys with a known path, or the 6-construct network of
  November). Only runs 119 (HBDNA PTU), 161–170 (T4L, real halves) and q220 (real 5-44) touch measured photons.
- **184 fits did not converge** (PP §4.7: 68 of 85 two-state JSONs have `hess_min < 0`, 71 have `max_grad > 1`).
  Every compression result that comes from a 184 fit (181/182/185, q220, figure 190) needs a refit.

## 0. Paper series (owner, 2026-12-10)

1. ucfret Bayesian networks: decays to distances (`/Users/tpeulen/dev/ucfret/okf/paper1-pinn-ucfret-plan.md`).
2. **Photon compression (this page).**
3. Photons of FRET networks to energy landscapes (theory). No plan page yet.
4. FRET networks to dynamic structures ([paper-photons-to-dynamic-structures.md](paper-photons-to-dynamic-structures.md)).

EXC = [excitation-encoding-frequency-domain.md](excitation-encoding-frequency-domain.md) (paths there are relative to `P/side_cw_lifetime/`).

Paper 4's §0 gives paper 2 "the compression and information claims (bits per photon, codecs, the information
hierarchy)". Its §5 says paper 4 cites paper 2 and keeps only the T4L compression result (8.15 bits/photon, same
physics) as one panel. Section 6 below covers the overlap.

## 1. Working title and story

**Title (owner, 2026-12-10):** "Information of single photons: optimal coding and information on macromolecules".
Earlier working title: "How much does a photon tell about a molecule? Information content of
single-molecule fluorescence and physics-based optimal coding."
Proposed extension (2026-12-10): "… information content of single-molecule fluorescence, from excitation to
storage". The paper follows one photon from encoding (excitation waveform) through information (decomposition) to
storage (codecs).

**Story, in steps:**
1. **How much a photon tells.** A TTTR photon is stored in ~22 bits (toy) to ~31–33 bits (real T4L, lossless). An
   exact chain-rule decomposition shows that 98.4–99.2 % of it is shot noise. The information is 0.18–0.35
   bits/photon: mostly when and where a molecule is in the focus, and 0.03–0.05 bits/photon of conformation (toys,
   PIC §2).
   The per-photon view (run 193, claim 27) is the Köllner–Wolfrum question for MFD. One donor-excited photon carries
   < 1 bit about distance (capacity 0.94), so ~117 photons are needed per Å at 40 Å.
1b. **The excitation is the encoder (frequency-domain study, EXC).** One frequency-domain forward model covers
   MFD + anisotropy + PIE/ALEX under any excitation waveform; only the waveform spectrum changes. The modulation
   budget Σ2|c_k|² = var(e) shows that low duty, not frequency diversity, carries the information. Cheap ns current
   pulses keep 0.6–0.9 of the per-photon information of ps-PIE; sine 0.2; square 0.35; 50 % codes 0.2–0.3; CW
   antibunching ~3·10⁻⁴ (EXC §2–5). **Disclosure:** the patent decision is pending (EXC banner).
2. **Physics as a codec.** The ideal code length is −log2 P(X | θ). The bits that remain after compression are the
   physics. Lossless coding is saturated by shot noise: a model-free coder is 1.5 % above the true-model floor (PIC
   §2.1).
3. **Transparent vs lossy codes.**
   - Transparent: keep the photons, replace shot noise with fresh shot noise, undetectable by PIT and by every
     downstream analysis. Lookahead log-gap macrotime, edge+log microtime gates, a physics-carrying redraw decoder,
     and an adaptive arithmetic coder at the model floor (PIC §3, §4).
   - Lossy, physics-preserving: coarser symbols that the physics fit still reads unchanged (toys 116/123; real q220).
4. **Posterior codes.** The photons do not pin one network (127), so the compressed object is a posterior. Bayes
   mixture and bits-back codes decode exactly (129). The path codec stores one posterior path sample and regenerates
   the photons: 5.7 kB for 201 k photons, 96× below lossless (154, toy).
5. **The T4L 33-pair codec bench.** Real data and digital twins, judged by the experiment-vs-experiment yardstick:
   transparent codes pass every analysis; generic HMM codecs fail FCS on every pair; padded bursts are a burst archive,
   not an FCS archive (PIC §5).
6. **Same physics on real data at 8.15 bits/photon.** Real 5-44 read as 8 TAC gates × 50 log-gap bins gives the same
   physics as 32 × 400 (13.0 bits); pieces differ more than compression changes the result (PP §4.4, figure 190).

## 2. Claims and evidence

Status key: **solid** (evidence exists, not tied to a non-converged 184 fit); **needs refit** (184 result, not
converged); **needs control** (number exists, control missing); **missing** (not done). "toy" / "twin" / "real" say
what data the evidence is on.

| # | Claim | Evidence (script → result → figure) | Data | Status |
|---|---|---|---|---|
| 1 | Lossless coding is shot-noise bound: model-free context coder 22.09 vs true-model floor 21.76 bits/photon (+1.5 %). | `P/2026_12_01_149_information_budget.py` → `R/2026_12_01_149_budget.json` → `R/2026_12_01_149_budget.png`; PIC §2.1 | toy | solid (toy). On real data only sizes exist (T4L lossless KT 31–33, xz(HT3) ~35; HBDNA adaptive 23.7 vs xz 25.2, run 119 `R/2026_11_23_119_codes.json`); no real floor |
| 2 | Exact decomposition: shot noise 98.4–99.2 %; information 0.182 (step) / 0.355 (volume) bits/photon = 4.6 / 8.1 kB; conformation 0.034–0.047, 60 % channel / 40 % microtime; θ 79 / 184 bits. | 152 → `R/2026_12_01_152_decomposition.json` → `R/2026_12_01_152_decomposition.png`; PIC §2.2 | toy | solid (toy); **missing** on real (claim 5) |
| 3 | Scaling law: bits needed to write down the shot noise at a given clock step, closed form (shot noise itself is the physical Poisson limit, NOT set by the instrument; owner, 2026-12-14); I(θ) ≈ (d/2) log2 N (Clarke–Barron); conformation per burst ≈ min(N_mol i1, H(C0) + (r/k_out) log2(1 + λ i1/r)); prediction/exact 0.95–1.27, worst 1.48 (E 0.45/0.55); occupancy 2 log2(λ/(k_in+k_out)) + 2.9 bits per burst. | `P/2026_12_02_159_information_scaling.py` → `R/2026_12_02_159_scaling.json` → `R/2026_12_02_159_scaling.png`; PIC §2.3 | toy, 18 scenarios | solid as an empirical fit; needs control: the law is a heuristic, no derivation (draft says so) |
| 4 | The decomposition can be estimated without the true path (posterior path samples): e.g. shot 21.5833 vs 21.5835, I_conf 0.0341 vs 0.0344 (step). | `P/2026_12_02_160_posterior_decomposition.py` → `R/2026_12_02_160_posterior.json` (no figure); PIC §2.4 | toy, **true θ** | solid under the true θ; needs control: under a *fitted* θ |
| 5 | Real-data decomposition per pair (T4L), and the scaling law tested across pairs with different contrast. | step 165 in `D/RESEARCH_DESIGN.md`; no script, no result (`P/reviews/code_scripts.md`: 165 planned) | real | **missing** |
| 6 | Transparency must be tested with PIT: mean log L is blind to symmetric jitter (ε 0.3: N·Δ = −1 nat); G(τ) stays ≤ 2.9σ up to ε 0.3; PIT lag-1 detects ε 0.3 (−0.0066 vs ±0.002); ε 0.1 borderline, 0.03 clean. | 149 (`R/2026_12_01_149_budget.json`); 148 (`P/2026_11_30_148_lookahead_precision.py` → only `R/148_lookahead_eps_sweep.log`, no JSON, no figure); PIC §3 | toy | solid (toy); needs control: no PIT on real or twin decoded streams (164 used the yardstick only) |
| 7 | Lookahead log-gap code: adjacent-lag error p99 0.21 → 0.011 at ε 1 %; ε 3 % lookahead (10.75 bits, G(τ) 0.7–1.4σ) beats ε 0.3 % own-gap (11.28 bits, 1.3–2.6σ). ε sweep 0.05/0.1/0.2/0.3 → 9.82/8.61/7.47/6.83 bits. | 148 → `R/148_lookahead_eps_sweep.log`; PAPER_NOTES "148"; PIC §4.2 | toy | solid, but the evidence is a log only (needs a result file and a figure) |
| 8 | Exact information loss of time codes: log-gap ε 0.1 keeps ≥ 0.993 of every parameter's Fisher information in 12 scenarios and saves 2–7 bits; fixed 10 µs bins at 2000/ms keep 0.09–0.18 of brightness; loss falls on timing-only physics; resolution must follow the gap, not the mean rate. | `P/2026_12_01_156_variable_time_resolution.py` → `R/2026_12_01_156_s{0..11}.json` → `R/2026_12_01_156_variable_res.png`; PIC §4.3 | toy | solid (toy) |
| 9 | Microtime gates: edge+log 48 per colour keep ≥ 0.969 of lifetime Fisher information at 5.8 bits; equal-count quantile 48 only 0.155. | `P/2026_11_30_137_microtime_gates.py` → `R/2026_11_30_137_gates.json` → `R/2026_11_30_137_gates.png`; PIC §4.1 | toy | solid (toy) |
| 10 | The decoder-side model must carry physics: structured model redraw +0.0017 ± 0.0010 bits/photon (truth +0.0006); generic gate HMM +0.047/+0.052, pooled decay +0.043. | 150 → `R/2026_12_01_150_decode.json`, `.png`; 151 → `R/2026_12_01_151_structured.json`, `.png`; PIC §4.1 | toy | solid (toy) |
| 11 | Adaptive arithmetic coder at the model floor: log-gap codes +0.3 to +2.2 %; xz on its output never shrinks it (owner's optimality test). | `P/2026_12_01_157_adaptive_entropy_coding.py` → `R/2026_12_01_157_adaptive.json` (no figure); PIC §4.4 | toy | solid (toy) |
| 12 | Slepian–Wolf (XOR-only encoder) decodes at 1.16–1.20× its limit, but the limit is only 2–4 % below adaptive coding; model side information is worth 0.1–0.2 bits/photon. Negative result. | 158 → `R/2026_12_01_158_s{0..3}.json` → `R/2026_12_01_158_slepian_wolf.png`; PIC §4.4 | toy | solid (toy); SI material |
| 13 | `.pto` tttrq-0.2: q90 20.0 bits (1.60× vs 32-bit, 1.49× vs xz), q75 16.8; downstream at q90/q75 unchanged (Fano Δ ≤ 0.04σ, bursts identical, lifetimes ≤ 0.05σ) except G(τ) worst lag 1.9–3.7σ. | 145 → `R/2026_11_30_145_bench.json`, `R/2026_11_30_145_bench_ac.json`; 146: numbers only in PAPER_NOTES "135 / 144 / 145-146" (no local result file); tttrq page | sim (tttrlib SimEngine) | needs control: predates lookahead; tttrq-0.3 with lookahead not built or rerun; 146 has no result file |
| 14 | Toy lossy codes keep the kinetics: ≥ 99 % kinetic information at 9.92 bits (116); K12 τ survives 4.74 bits (8 Δt bins × 8 microtime groups, 123); online coder drives the lossy code at 9.81 bits (118). | 116 → `R/2026_11_23_116_kl_br2_t0.json` → `R/2026_11_23_116_rate_kept.png`; 123 → `R/2026_11_24_123_*.json` → `R/2026_11_24_123_rate_physics.png`; 118 → `R/2026_11_23_118_online_lossy_br2_t0.json`, `.png`; PIC §10 | toy (6-construct sim) | solid (toy); pair-0 τ ~4× slow in every encoding (multimodal likelihood, 125) |
| 15 | Equally short codes are several physical explanations: 10 of 34 networks within ½ log2 n of the best; ⟨R⟩ agrees to ≤ 0.7 Å, τ spans up to 70×. Laplace and tempered SMC fail. | 127 → `R/2026_11_24_127_*.json` → `R/2026_11_24_127_mdl_set.png`; 124/126 figures; PIC §6 | toy | solid (toy); ½ log2 n too tight (truth +33 bits), ranges are lower bounds |
| 16 | Posterior codes decode exactly: −log2 Z = 479,860 bits; sequential mixture +0.8 bits, bits-back −0.2 bits. | `P/2026_11_26_129_posterior_coders.py` → `R/2026_11_26_129_ep0.json`, `R/2026_11_26_129_ep0_fitted.json` (no figure); PIC §6 | toy | needs control: the posterior was degenerate (truth weight 1.000); test on an ambiguous posterior (e.g. the 127 set) |
| 17 | Path codec: 7.6 / 5.7 / 3.7 kB at 1 / 10 / 100 µs (72× / 96× / 150×); realism inside fresh PIT at 1–10 µs; 98.7 % of photons in the true state; passage fidelity equal to regeneration from the true path (0.989 / 0.073 vs 0.987 / 0.075). | `P/2026_12_01_154_path_codec.py` → `R/2026_12_01_154_q{1,10,100}.json` → `R/2026_12_01_154_path_codec.png`; PIC §6 | toy (step, true θ) | solid (toy); **missing** on twins and real; bits-back toward 4.6 kB not done |
| 18 | T4L codec sizes (33 pairs): HT3 ~60, xz ~35, lossless ~31–33, transparent ε 0.01/0.03/0.1 ~25–27/22–24/19–21, padded bursts 4.8/5.5 (real median), generic HMM 0.02–0.2 bits/photon; twins give nearly the same sizes. | 161 → `R/2026_12_02_161_pairs.json`; 163 `P/2026_12_02_163_network_codecs.py`; 167 → `R/2026_12_02_167_summary.json` → `R/2026_12_02_167_network_codecs_v2.png`; 170 → `R/2026_12_02_170_{real,twin1}.json`; PIC §5.2 | real + twin | solid (sizes) |
| 19 | Transparent codes pass every downstream analysis on 8 pairs (E KS p = 1, PDA χ² ≪ 1, ACF Δ/σ 0.2–1.7) and keep the H2MM posterior (z 0.02–0.1, width ratio 0.98–1.0). | 164 → `R/2026_12_02_164_{real,twin1}.json`; 169 → `R/2026_12_02_169_{real,twin1}_<pair>.json` → `R/2026_12_02_167_posterior.png`; PIC §5.3 | real + twin, 8 pairs | solid; needs control: real yardstick is loose (drift between halves, τ Δ/σ up to 12.6 on 70-119); 25 pairs not benched |
| 20 | Generic HMM codecs (ML or VB, any size) fail FCS ACF/CCF on every pair (Δ/σ 5–21 vs yardstick 2–4.6): a discrete symbol HMM cannot represent diffusion through the focus. Toy HMMs (132/143) looked good. | 166 → `R/2026_12_02_166_{real,twin1}.json`; 168 → `R/2026_12_02_168_{real,twin1}.json`; 164/169 as above; PIC §5.3 | real + twin | solid (the toy contrast in 132/143 also lacks the chunk warm-up recheck) |
| 21 | VB evidence chooses a size (n4 on twins 7/8, n8 on real); ML −log L keeps falling. | 168 as above; PIC §5.3 | real + twin | solid |
| 22 | Padded-burst hybrid is a burst archive (TCSPC, smFRET, PDA, H2MM pass at 2 ms) but not an FCS archive (ACF pass 0.30 real / 0.48 twin); 0.5 ms padding shifts the real H2MM posterior. | 170 → `R/2026_12_02_170_{real,twin1}.json`; PIC §5.3 | real + twin | solid |
| 23 | A BNP-FCS outside model restores FCS: final 5-44 ACF max Δ/σ 4.1 (yardstick 4.6; padded bursts 15.5), 5.77 bits/photon; Fano at 10 ms still off (1.7 vs 0.13). | 171 → `R/2026_12_04_167_network_codecs_bnp_v1.png` (v1, 8 pairs), `R/2026_12_05_173_acf_twin1_5-44_tails.png`; bnp-confocal §3 | twin 5-44 (final); v1 on 8 pairs | needs control: final decoder only on one pair; v1 ACF pass 0.12 real / 0.25 twin |
| 24 | Physics survives compression on twins: 5-44 at 5.8 bits/photon (4 × 15) gives 25.4/42.1 Å, 0.185, 0.76/3.35 per ms vs raw 25.4/42.2 Å, 0.186, 0.82/3.59 (truth 25.1/42.3, 0.18, 0.79/3.58); same in five pairs; 8-132 off 2–3 Å; 70-119 fails. | 181 `P/2026_12_07_181_codec_physics.py` → `R/2026_12_07_182_codec_physics.json` → `R/2026_12_07_182_codec_physics.png`, `R/2026_12_08_185_pairs.png`; PP §4.2 | twin | needs refit (181 era); TREF bias ~0.7 % (PP §4.7) |
| 25 | Real 5-44: 8.15 bits/photon (8 × 50) gives the same physics as 13.0 bits (32 × 400): main distance 39.8–41.0 vs 39.7–41.8 Å, no-transfer share 0.22–0.32; 5.6 bits (4 × 15) destabilises open states, back rate −20 %. | q220 (`R/q220.sh`, logs `R/q220/`); JSONs `R/2026_12_08_184_real_5-44_c2_60_raw_G{32_D400,8_D50,4_D15}_PDASBIGMVPY_L12h_s{0,8,16}.json`; figure `P/2026_12_09_190_compressed_physics_figure.py` → `R/2026_12_09_190_compressed_physics.png`; PP §4.4 | real, 1 pair, 3 pieces | **needs refit**: all 9 JSONs have `hess_min < 0` (−0.0005 to −7.66) and `max_grad` 1.3–25.0; piece 0 at 8 × 50 R_sd 5.7 Å. Also needs control (below) |
| 26 | HBDNA PIE PTU: 184.5 bits/photon on disk, adaptive context coder 23.7, lossy 9.2 / 12.1. | 119 → `R/2026_11_23_119_codes.json`, `R/2026_11_23_119_stats.json`; PIC §10 | real (PIE) | sizes solid; information kept **missing** (no physics model of that experiment) |
| 27 | Per-photon budget of one MFD photon (owner question 2026-12-10, the Köllner–Wolfrum question for MFD): a donor-excited photon carries < 1 bit about distance (capacity 0.94 ideal, 0.83 with 3 % background and 2 % crosstalk); 117 photons per Å at 40 Å with colour + microtime vs 313 with colour alone; 0.05–0.12 bits/photon for T4L-like state pairs; 40–60 photons to tell 26 from 40 Å. Köllner–Wolfrum reproduced (0.83 at window 5τ). | `P/2026_12_10_193_photon_capacity.py` → `R/2026_12_10_193_capacity.json` → `R/2026_12_10_193_capacity.png`; PIC §2.6 | theory, ideal yields | solid (theory); missing: PIE photons, γ ≠ 1, κ², dynamics. Candidate for the paper's opening figure |
| 28 | One frequency-domain forward model (periodised kernels × waveform spectrum, jitter as a Gaussian filter) simulates MFD + anisotropy + PIE/µs-ALEX/fast ALEX for any excitation; validated to 1e-12 between `fd.py` and `hetcore.py`; event-level MC matches its CRLB within 0.7–1.2. | `side_cw_lifetime/fd.py`, `hetero/hetcore.py`, `hetero/check_core.py`, `hetero/mc_hetero.py` → `hetero/mc_hetero.json` → `hetero/fig_het_mc.png`; EXC §1 | sim | solid (sim) |
| 29 | Modulation budget: Σ2\|c_k\|² = var(e); bounded waveforms ≤ 1, pulses ≈ P/w − 1. Low duty beats frequency diversity; sweeps and chirps lose; 50 % PRBS 0.21–0.32 of a single window (no multiplex advantage under Poisson). | `hetero/hetnp.py` → `hetero/hetnp.json` → `hetero/fig_het_modelfree.png`; `design/info.py` → `design/fig_prbs.png`; EXC §2 | theory + sim | solid |
| 30 | Information per photon by waveform: F 1.04–1.12 (ps), 1.10–1.43 (1–2 ns current pulses), 1.76–1.88 (square), 2.45 (sine), ~60 (CW pairs; exact 2(ζ(3)−1)Iτ). Extinction dominates (1 % off-level → F 1.4–1.6). | `fd.py`, `fd2.py`, `fisher.py` → `fd.json`, `fd2.json`, `fisher.json` → `fig_modulation_fisher.png`, `fig_cw_lifetime.png`; EXC §3 | theory | solid |
| 31 | Simulated MFD at equal photon budget (51,722 bursts): per-burst τ SD 8.7 / 11.3 / 30 % (pulsed / rect 2 ns / sine) for D-only; E–τ and r–τ survive with ns pulses; CW needs a ⟨τ³⟩/⟨τ²⟩ line. | `mfd.py` → `mfd.json` → `fig_mfd_2d.png`; EXC §3 | sim | solid (sim) |
| 32 | Optimal excitation: single 0.5 ns window at a 15.5 ns period, within 0.91–1.03 of ps-PIE per burst at 7.3–26× lower peak; varying lengths, codes and squares do not help; antibunching adds ≤ 4 %; static/dynamic degeneracy at t_r 1–10 ns is design-independent. | `design/*.py` → `design/analysis.json`, `info.json`, `joint.json`, `dyn.json`, `antib.json` → `design/fig_*.png`; EXC §4–5 | theory + sim | solid; MC of joint and pair channels missing |
| 33 | Distance distributions by waveform: σ(σ_R) 2 Å needs 614 (pulsed) / 650 (1 ns) / 2,430 (sine) D-ex photons with DA; single sine cannot identify (R̄, σ_R, x) from the donor; Bayesian p(R) SBC-calibrated, 42/60 Å resolved from 3·10⁴ photons except by sine; false modes from an unmodelled 0.5 % off-level. | `hetero/hetfd.py`, `hetero/systematics.py`, `bayes_pR/bpr.py`, `bayes_pR/analyze.py` → `hetero/hetfd.json`, `bayes_pR/summary.json` → `hetero/fig_het_dist_crlb.png`, `bayes_pR/fig_resolution.png`, `bayes_pR/fig_sbc.png`; EXC §6 | sim | solid (sim); κ² = 2/3, γ = 1 only |

**What "8.15 bits/photon" is (claim 25):** `symbol_bits` in 184 is the order-0 entropy of the symbols the likelihood
reads (`P/2026_12_08_184_real_photophysics.py` line 229: `bits = H(sym) + H(lg)`). No file was written and no decoder exists; it is
not a transparent code. Compressed photons also have no afterpulse term (piece 16 needs one: decay χ² 2.28/1.66 vs
1.23 with H). The paper must say "the physics fit reads only 8.15 bits/photon of order-0-coded symbols", or write a
real file with a decoder first.

**Draft numbers to align:** the abstract says 0.18–0.36 bits (0.355 rounded); PIC says 0.18–0.35. The draft uses 46
gates (run 149); the tttrq/presets use 48. Pick one wording.

## 3. What the draft `D/main.tex` covers and what is missing

**Reproducible build (2026-12-10).** `D/make_paper.sh` (sims | numbers | pdf | all, run on home) rebuilds the
manuscript from scripts only:
- `D/make_numbers.py` (with `D/extract_sidecw.py`) writes every number as a macro to `D/gen/numbers.tex`, each with
  its source file in a comment, and writes the table bodies `D/gen/tab_{budget,capacity,waveforms}.tex`.
- Each figure line in `main.tex` has a `% source:` comment naming its script.
- Methods has a source table (Table "Sources of the results").
- Regenerating the numbers corrected the old text: the step/volume shot-noise shares were swapped (step 99.2 %,
  volume 98.4 %); the scaling law agrees to within 6 % (slow) and 27 % (crossover), and only to a factor 1.34–1.48
  at the low contrasts, so the abstract no longer claims 5–30 % across contrast.
- Still hand-typed: simulation inputs (rates, E values, ticks); the 10–20 % extinction arithmetic; the "10⁴–10⁵ bursts"
  for CW lifetimes, which is in `side_cw_lifetime/report.md` but not exported from `analyze.py`.
- `make_paper.sh sims` lists the run order but has not been run end to end (the design stage needs the input
  `design/rec.json`).
- The "Encoding at the source" section is now in `main.tex` (13 pages).

7 pages, sections Introduction, Theory, Results, Implications for optimal coding, Discussion, Methods; 3 figures
(`R/2026_12_01_152_decomposition.png`, `R/2026_12_02_159_scaling.png`, `R/2026_12_02_159_ladder.png`); 1 table (152).

**Covered:**
- exact decomposition (eq. 1), shot noise closed form, Clarke–Barron, demand/supply law, occupancy law (claims 2, 3);
- lossless saturation (claim 1);
- transparency by PIT; log-gap Fisher efficiency; arithmetic coder + xz test; microtime gates and physics redraw
  (claims 6, 8–11), in one paragraph each;
- the path codec as rate–distortion–perception (claim 17);
- limitations: toys only; the law is heuristic.

**Missing from the draft:**
- **All real data.** No T4L bench, no sizes on 33 pairs, no HMM failure, no padded bursts, no BNP outside model, no
  8.15-bit physics (claims 18–25), no HBDNA (26).
- **Lookahead precision** (claim 7). The draft describes a log-gap code but not the lookahead side symbol.
- **Posterior codes** (claims 15, 16): the "compress to a distribution" principle, the MDL set, Bayes mixture vs
  bits-back. Only one sentence on bits-back.
- **Toy lossy kinetics results** (claim 14) and the time-bin information loss at high count rate as a figure (156).
- **The estimator for real data** (claim 4) in Methods.
- **Transparency figure** (PIT vs G(τ) vs mean log L).
- **The `.pto` container / presets** (claim 13), if the paper wants a usable format.
- **Negative results** for the SI: Slepian–Wolf (12), generic HMM decoders (10, 20), spectral surrogate 110, toy
  few-kB HMMs that fail on real foci.
- **References:** every entry is marked "TODO verify" (main.tex line 290). Specific gaps: `talaga2009` has no
  volume/pages; `zang2026` is an arXiv entry without an identifier. Not cited yet: Gopich & Szabo 2007 (volume
  conditions), burstML (Gopich, Kim & Chung 2023), H2MM, BNP-FCS (Jazani 2019, Tavakoli 2020), Sanabria et al. 2020
  (T4L data), TTTR/compression prior art in fluorescence (search not done). All to be checked before use.
- **Per-photon budget and excitation encoding** (claims 27–33): not in the draft at all. They need:
  - a new section "Encoding at the source" between Theory and Results: the frequency-domain forward model, the
    modulation budget, Fisher information per waveform, MFD/anisotropy/PIE simulation, the design optimum, p(R);
  - a Methods subsection on the FD kernels and the Fisher/CRLB/SBC machinery;
  - references: Köllner & Wolfrum 1992, Pressé single-photon smFRET I–III, Zarrabi 2007, Lakowicz FD distance
    distributions, Nettels/Gopich ns-FCS, Kalinin 2010 / Barth 2022, Eggeling 1998/2006; Seidel et al. US 6,137,584
    as prior art.
- **Methods details:** code availability says "scripts 149–159"; it must list 104–170 and 190 actually used.
- **Author list, data statement** (T4L Zenodo 10.5281/zenodo.3376527, CC-BY; upload-prep records are the owner's
  decision, [t4l-network-data.md](t4l-network-data.md) §1).

## 4. Missing runs and controls, in order

Effort is a rough estimate of working days plus compute on `ssh home`.

| # | Item | Why | Effort | Depends on |
|---|---|---|---|---|
| 1 | Minimal 184 convergence stop (gradient/Hessian) + provenance in the JSON; refit the 9 q220 JSONs and the 181/182/185 twin results | claims 24, 25 are the only real-data physics-vs-bits evidence | patch ~1 day (full `p2p` package 7–9 days, PP §4.7); refit queue ~1 day | shared with paper 4 §3 item 1 |
| 2 | Write a real 8 × 50 (and 4 × 15) file with a decoder (redraw within gate and gap bin from the fitted model); bench it with 164 | turns claim 25 from "symbol entropy" into a codec; PP §5 open item | 2–3 days | 1 |
| 3 | Afterpulse term for compressed photons | piece 16 fails without it (claim 25) | ~1 day | 184 |
| 4 | 160 estimator under a *fitted* θ on the toys (fit, then estimate; compare with exact) | needed before claim 5 is believable | ~0.5 day, laptop | — |
| 5 | Real-data information decomposition per pair (165): adapt 160 to the fitted model (184 symbols or a continuous-time model), run on 5-44 first, then the pairs benched in 164; report under 2/3/4-state models | claim 5; draft's main limitation | 3–5 days + home GPU | 1, 4 |
| 6 | Raw-stream PIT under the fitted model on real pairs (model check) and PIT of decoded vs raw for the transparent codec on twins and real | claim 6 is toy-only; `D/RESEARCH_DESIGN.md` "Verification" requires per-pair PIT | 1–2 days | 1 |
| 7 | Path codec 154 on twins, then real: path under a model with occupancy (184's brightness levels), bench through 164 + PIT; then bits-back toward I(X; S) | claim 17 is toy-only; it is the paper's headline (96×) | 4–6 days | 1, 5 (fitted model) |
| 8 | Non-degenerate posterior code test: 129 on the ambiguous 127 set or a twin with a multimodal posterior | claim 16 | ~1 day | — |
| 9 | Chunk warm-up recheck of runs 128/133/134/143 (64 uncounted photons per chunk) | PIC §8; only matters if these toy results are cited (claim 20 contrast) | ~1 day | — |
| 10 | 148 as a result file + figure; 146 rerun with saved JSON; tttrq-0.3 (lookahead + adaptive coder) rerun of the 146 bench | claims 7, 13 have logs or notes only | 1–2 days (prototype); C++ port in tttrlib is separate | — |
| 11 | Downstream bench on the remaining 25 pairs (164 covered 8 for model-based codecs) and the BNP outside model beyond 5-44 | claims 19, 23 | 1–2 days compute | — |
| 12 | Verify every reference; literature search for prior art on TTTR compression | draft "TODO verify" | ~0.5–1 day | — |
| 13 | Optional: derive the scaling law from Poisson-channel filtering theory | claim 3 heuristic | open-ended | — |
| 14 | Patent check by the owner before any manuscript; now also covers the excitation study (EXC banner): filing decision before any push of imp.bff or any preprint | owner rule; Europe has no grace period | owner | — |
| 15 | 193 extensions: PIE photons, γ ≠ 1 brightness, κ² distributions, per-photon information about dynamics; fix the 1 % edge artifact of the IRF variant | claim 27 is ideal-yield, donor-excitation only | ~1 day | — |
| 16 | 184/192 likelihood with a measured non-pulsed waveform in place of the IRF, on twins (ns current pulses, sine) | ties claims 28–33 to the real pipeline; shows that the photon-by-photon fit works under any excitation | 2–3 days | 1 |
| 17 | Monte Carlo of the joint (R, σ_R, t_r, τ_D, x) and antibunching pair channels | claim 32 is CRLB-only there | 1–2 days CPU | — |
| 18 | κ², linker-dye and γ/crosstalk calibration models in the FD study | claims 28–33 assume κ² = 2/3, γ = 1, no crosstalk | 1–2 days | — |
| 19 | Experiment: cmc proof of concept (current-pulsed diodes on the tagger clock; waveform and extinction on scatter; DNA FRET standards vs ps-PIE) | simulation-only claims 28–33 need real photons | owner / hardware | 14 |

Out of scope for paper 2 (owned by papers 3/4): volume-model bias of 184's 12 brightness levels, the 147 study, TREF,
part K.

## 5. Figure plan

All existing files are in `R`.

| Fig | Content | Existing | Gap |
|---|---|---|---|
| 1 | Code-length ladder and codec taxonomy: lossless → transparent → physics-preserving lossy → path codec → information | `2026_12_02_159_ladder.png` | add taxonomy schematic; real-data rungs |
| 2 | Exact decomposition (toys) | `2026_12_01_152_decomposition.png`, `2026_12_01_149_budget.png` | real-data panel (item 5) |
| 3 | Scaling law | `2026_12_02_159_scaling.png` | — |
| 4 | Transparency: PIT vs G(τ) vs mean log L over ε; lookahead vs own-gap | none (data in `2026_12_01_149_budget.json`, `148_lookahead_eps_sweep.log`) | new figure (item 10) |
| 5 | What resolution to keep: time-code Fisher efficiency vs count rate; microtime gates | `2026_12_01_156_variable_res.png`, `2026_11_30_137_gates.png` | combine |
| 6 | Posterior codes: MDL set; path codec size vs realism | `2026_11_24_127_mdl_set.png`, `2026_12_01_154_path_codec.png` | twin/real path codec (item 7) |
| 7 | T4L 33-pair codec bench: sizes and pass rates per analysis; H2MM posterior preservation | `2026_12_02_167_network_codecs_v2.png`, `2026_12_02_167_posterior.png` | redraw with one pass/fail matrix |
| 0 | What one photon carries: photons per Å, bits per photon for two states, photons to tell states apart (claim 27) | `2026_12_10_193_capacity.png` | PIE photons, γ ≠ 1 (item 15) |
| 1b | Excitation as encoder: modulation budget; information per photon by waveform; design dial (claims 28–32) | `side_cw_lifetime/fig_modulation_fisher.png`, `hetero/fig_het_modelfree.png`, `design/fig_dial.png`, `design/fig_info_vs_tau.png` | combine into one figure; same constants as 193 |
| 1c | Simulated MFD under each excitation: E–τ, r–τ; p(R) resolution and SBC (claims 31, 33) | `side_cw_lifetime/fig_mfd_2d.png`, `bayes_pR/fig_resolution.png`, `bayes_pR/fig_sbc.png` | twin through 184/192 (item 16) |
| 8 | Physics vs bits: twins (5.8 bits) and real 5-44 (13 / 8.15 / 5.6 bits) | `2026_12_07_182_codec_physics.png`, `2026_12_08_185_pairs.png`, `2026_12_09_190_compressed_physics.png` | refit (item 1); 190 parses queue-log last lines, keep that format |

SI: `2026_12_01_150_decode.png`, `2026_12_01_151_structured.png` (decoder must carry physics);
`2026_12_01_158_slepian_wolf.png`; `2026_11_23_114_lossy.png`, `2026_11_23_116_rate_kept.png`,
`2026_11_24_122_compression.png`, `2026_11_24_123_rate_physics.png` (November toy codes);
`2026_12_04_167_network_codecs_bnp_v1.png`, `2026_12_05_173_acf_twin1_5-44_tails.png` (BNP outside model);
`2026_12_02_161_network.png` (data overview); 157 table (no figure).

## 6. Overlap with papers 3 and 4

| Topic | Shown in | Cited by |
|---|---|---|
| Information decomposition, scaling law, codecs, PIT, posterior codes, T4L codec bench | **paper 2** | 3, 4 |
| Physics vs bits on real 5-44 (figure 190) and twins (182/185) | **owner to decide.** Paper 4 §5 keeps it as one panel. Proposal: paper 2 shows the full sweep (twins + real, 13/8.15/5.6 bits); paper 4 shows one panel and cites paper 2 | — |
| Exact MMPP likelihood vs conditional, volume models (135, 153, 155), identifiability, landscapes | paper 3 | 2 cites the volume deficit (0.03–0.05 bits/photon, run 135) to explain why generic HMMs fail |
| Multimodal τ, MDL set (125–127) | shared: paper 2 uses it as "a posterior, not a point" (claim 15); paper 3 as identifiability | decide one owner; the other cites |
| 184 instrument/photophysics model, challenge twins, structure | paper 4 | 2 cites it as the model behind claim 25 |
| Per-photon information (193) and excitation encoding (EXC) | **paper 2** | 4 cites the photons-per-state-visit floor (40–60 photons for 26 vs 40 Å); 1 (ucfret) may cite the per-waveform information for decays |
| Photon-by-photon likelihood under periodic excitation (EXC §7) | paper 2 as a sketch; implementation via 184/192 (item 16) | 3, 4 |
| Lookahead log-gap / microtime gates as a tttrlib format | paper 2 (method); tttrlib implementation later | — |

Paper 2 should not depend on paper 4's unconverged fits for its core. The toy theory, the codec results and the T4L
bench (claims 1–23) stand without 184.

## 7. Risks

- **Toy-only core.** The headline numbers (0.18–0.35 bits, 96× path codec) are all on toys. Without items 5 and 7 a
  referee will ask for real data; the draft admits it.
- **Model dependence on real data.** A decomposition under a fitted model depends on the model class. The volume
  deficit (0.03–0.05 bits/photon, run 135) is as large as the whole conformation information.
- **Refits move claim 25.** Pieces vary more than compression; if converged fits change the main distance by more
  than that spread, "same physics" must be restated.
- **8.15 is not a file.** See §2. Without item 2 it is a symbol-entropy statement, not a codec.
- **Loose yardstick on real data.** Drift between halves makes the experiment-vs-experiment bar wide; passing it is a
  weak test. Twins are the stronger test.
- **Path codec on real foci.** Generic HMMs looked good on toys and failed on real foci (claim 20). The path codec may
  fail the same way if its model lacks diffusion through a realistic focus.
- **Bit-exact decoding** needs CPU fp64 or quantised GPU results (run 129); online/learned coders need bit-reproducible
  learning (118).
- **Speed:** 30 streams to a posterior in 10 min is ~two orders of magnitude away (PIC §7). State it as a limitation.
- **Provenance:** result JSONs lack settings and git revision; 146 and 148 have no result files; 183 fits exist only on
  home.
- **Data release:** T4L Zenodo is CC-BY; upload-prep records are the owner's decision.
- **Patent and disclosure:** patent check by the owner before any manuscript. The excitation study (claims 28–33) is the
  former confidential side line. imp.bff is public, so do not push it past commit 1158a8d57 before the filing
  decision (a local pre-push hook blocks it). Prior art is close (Seidel et al. US 6,137,584; Pressé λex(t); Zarrabi
  2007), so present it as an information-theory result, not as a new instrument.
- **Simulation-only excitation claims:** no real photons under ns current pulses yet (item 19); κ² = 2/3, γ = 1.

## 8. How to continue

1. Read PIC §1–§6 and §8, PP §4.4 and §4.7, and `D/main.tex`.
2. Decide with the owner: who shows figure 190 (§6); whether claim 25 needs a real file (item 2) before submission.
3. Cheap items first, no 184 needed: item 4 (160 under fitted θ), item 8 (posterior code test), item 10 (148/146
   result files), item 12 (references). Item 9 only if 128/133/134/143 stay cited.
4. After the 184 convergence patch (shared with paper 4): items 1, 3, 2, 6, then 5 and 7 on home.
5. Update the status column in §2 after each run; record runs in `P/PAPER_NOTES.md` and commit in the prototype
   repository as tpeulen.
6. Extend `D/main.tex` along §3 "Missing"; add the T4L section and the posterior-codes section.

## See also

- [photon-information-and-coding.md](photon-information-and-coding.md): all runs 104–170 in detail.
- [smfret-photons-to-physics.md](smfret-photons-to-physics.md): the 184 pipeline, §4.4 compression on real data,
  §4.7 code review.
- [paper-photons-to-dynamic-structures.md](paper-photons-to-dynamic-structures.md): paper 4 plan.
- [bnp-confocal.md](bnp-confocal.md), [volume-models.md](volume-models.md), [t4l-network-data.md](t4l-network-data.md).
- `/Users/tpeulen/dev/tttrlib/okf/design/tttrq-photon-codec.md`: the `.pto` codec stub.

## 8. Draft state 2026-12-10 (restructure + supplement)

Draft: `prototypes/fret_network_landscape/paper_photon_information/` (prototype repo commit be89547):
`main.tex` (32 p) + `supplement.tex` (80 p), shared `preamble.tex`, topic files `sections/*.tex`, `si/*.tex`.
Every number is a macro from `make_numbers.py`, which auto-loads `extract_<topic>.py`. The topics are
`gopich` (gz), `t4l` (tf), `transparent` (tc), `lossy` (pc) and `excitation` (ex); there are about 1300 macros, and the
generated tables are `gen/tab_*`. Build on home: `bash make_paper.sh` (numbers+pdf). The build host has no bold
TS1 fonts, so `\S` is redefined as "Sec.". The cross-refs main↔SI use xr-hyper prefixes `SI-`/`M-`.
Open: 18 TODOs in the main text and 64 in the SI. Most are numbers that exist only in okf prose; the rest are figure 24/25,
the transparency figure, run 165, the q227 refits and the HBDNA decision.

**Corrections found while extracting (result files win over okf prose):**
- Volume deficit: 0.03–0.05 bits/photon is 27–41 k bits per refit. "1e5–4e5 bits" is the true-network
  excess over the HMM, a different quantity.
- Gopich cost: 4.5–23 s is for 256 networks (17–90 ms per network). The fair comparison with BNP is whole
  fits per second of data: 600–1600× (not 10³–10⁴×).
- Final BNP decoder 5-44 (latest `164_twin1.json`): ACF g 4.5 / r 4.0, CCF 4.1, sCCF 3.2, Fano 1.77.
- T4L bench (home 164): HMM FCS Δ/σ 7–27 vs yardstick 2.3–4.8 (real), 6–35 vs 1.9–5.1 (twins).
  Transparent codes are not "all pass": real TCSPC lifetime 0.91; twin fFCS 0.64. VB picks n4 in 6/8 twins;
  real pairs pick n4/n8/n16 in 2/4/2. Padded 2 ms twin ACF pass is 0.52.
- Twin 181 fits are unconverged too (22/40, incl. the 5-44 reference, max_grad 27), not only 184.
  H2MM twin posteriors are unconverged in 4/8 pairs. 184 has no chunk warm-up.
- Transparent: only ε ≤ 0.05 passes the PIT cleanly (ε 0.03 = 15.8 bits). ε 0.1 is borderline. Gates alone
  cost 4.99 bits (137's 5.8 includes the channel). xz on the coder output adds 61–75 bytes. The 157 context
  uses the dither bucket only for fixed/rate codes.
- Lossy: 123 "exact" 1.98 is a density, not a code length. 117 switches mixer at 1.9 M photons. 124 Laplace
  11–39 k nats. 127 max τ ratio 72×. Scan 1.0–21× slower (C = networks). 154 microtime KS 0.0040 is
  marginally above fresh 0.0038. 119: 184.6 bits, 143 M records.
- Excitation: 2037 Bayes runs (not 2028) and 159 SBC runs. Scheme cost vs ps pulses: rect1 1.1–1.8,
  gain-switched 1.7–2.4, rect2 2.4–4.6, fast ALEX 3.7–6.8, square 39–183. Pairs-only rotation 14–127×.
  F_ρ 7–27. The CRLB 90 % width is 4.2–5.5 Å, so the 2.8 Å posterior is narrower than the bound
  (the width prior probably contributes).

## 9. Review + benchmark + published data + perspective (owner, 2026-12-10 evening)

**Owner brief:**
- "Discuss different data reduction techniques: classic, burstwise, FRET eff histograms, PDA, FCS, etc. BNP: a lot is
  already there, but no good introduction. The paper will be a bit review, a bit something new, benchmark.
  Experimental (excitation and detection schemes) and theoretical. Using published data (T4L, hGBP1) will dissect
  the information."
- Then: "perspective future. archiving: optimized compression, analysis: multi-step data reduction (non-parametric,
  information theory), physical model as optimal compressor, used for physical interpretation of experimental data
  also in a Bayesian fashion, i.e. handling uncertainties, data noise. PGMs! factor likelihoods, get posteriors."

**New sections** (all under `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/paper_photon_information/`):
- `sections/reduction_review.tex`: each reduction is a statistic T(X); data-processing inequality; Fisher ratio
  J_T/J_X as the kept fraction. Covers ensemble/seTCSPC, burst E/S, MFD FRET lines, static and dynamic PDA,
  BVA/2CDE/RASP, FRET-FCS/fFCS/nsFCS, Gopich/H2MM/mpH2MM, change point, model choice. Table `tab:reductions`.
- `sections/bnp_intro.tex`: an introduction to BNP (DP, iHMM/HDP-HMM, beta-Bernoulli loads, MCMC); its
  applications (Sgouralis 2017/2019, BNP-FCS, Tavakoli 2020, single-photon smFRET I–III); BNP in information terms
  (no added information; evidence = code length; expected posterior contraction = I(θ;X)); limits seen in 171–173.
- `sections/reduction_bench.tex`: run 197 (stub until the run is done; macros `rb*` from `extract_reduction.py`,
  table `gen/tab_reduction_bench.tex`).
- `sections/hgbp1.tex`: runs 198/199 (stub).
- `sections/perspective.tex`: archive / reduce / interpret; the physical model as the optimal compressor; the PGM
  factorisation (Eq. pgm: structure, kinetics, instrument, dye per pair, path per molecule); calibrations as nodes
  with posteriors; reductions as factor approximations; model comparison as code length; design closes the loop.
- `main.tex`: an intro paragraph (review + benchmark + published data); a new section
  `sec:reductions` before Results; `\label{sec:theory}`; hgbp1 after t4l; perspective before Discussion.
- Bibliography:
  - `bib_reduction.tex` has 26 new entries, each checked against Crossref by a subagent. The other cited keys
    were reused from existing bib files.
  - `bib_perspective.tex` has Koller & Friedman 2009, Kschischang 2001, MacKay 2003 and Cranmer 2020; I checked
    the DOIs on Crossref myself.

**Run 197** (`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_12_10_197_reduction_benchmark.py`):
- **Simulation:** diffusing molecules (3D Gaussian focus, τ_diff 1 ms, 150 kHz peak), two states (E 0.8/0.4),
  k12 = k21 = k ∈ {0, 30 … 30000} s⁻¹, ps excitation with microtimes, background. 16 replicates × 120 s.
- **Reductions:**
  - estimators: E-histogram 2 Gaussians, static PDA, exact dynamic PDA (1 ms windows, 2D generating function),
    seTCSPC, FRET-FCS (ratio form G_gg/G_gr and G_rr/G_gr, which cancels diffusion), photon-by-photon colour (h2c)
    and colour + microtime (h2m);
  - detection: BVA, E–τ line deviation, FCS amplitude, LLRs.
- **Metrics:** relative information MSE(h2m)/MSE(method); detection z against the k = 0 replicates.
- **Compute:** CPU multiprocessing, 24 workers with OMP_NUM_THREADS=1. Without that setting each worker started
  48 BLAS threads, so the first launch was restarted. tmux session `q197`.
- **Test, 30 s at k = 1000:**

  | method | E | k |
  |---|---|---|
  | h2m | 0.793/0.403 | 1052/1009 |
  | h2c | 0.795/0.400 | 1012/993 |
  | dPDA | 0.786/0.391 | 890/911 |

  The first FCS fit, a global fit with diffusion, gave k_R 38 for a truth of 2000. The ratio form gives:
  - k = 30000: 62195 (truth 60000);
  - k = 3000: 4830 (truth 6000);
  - k = 300: 1051 (truth 600);
  - static: 181 (unconstrained).

**hGBP1 published data** (198/199):
- **Deposit:** Zenodo 10.5281/zenodo.6534557 (CC-BY 4.0, Peulen et al. eLife 2023), 38 GB in 24 tgz files. Home
  has only about 22 GB free, so only Q344C.Q525C and its donor-only references Q344C and Q525C were downloaded
  (md5 verified, extracted, tgz removed). Location: `~/data/hgbp1_zenodo_6534557/` on home. Never commit these
  data.
- **Format:** Becker & Hickl SPC-130 records ("SPC 132" in the lab software Paris). Routing: green 8, 0; red 9, 1
  (Rh110 photons go to 0 and 8). Laser repetition and macrotime clock 13.596 ns. TAC: 65.104 ps per 256-channel bin,
  i.e. 4.069 ps per raw ADC code (from `Sample/burstwise_All 0.2000#30/Info/Paris_x64 info.txt`).
- **The raw 12-bit ADC has missing codes (a comb),** so the microtime likelihoods use the 256 channels.
  Convolutions are done on the fine grid and then binned.
- **Microtime-scale check:**
  - The tail of the D-only Q344C decay gives 3.8–3.9 ns at 4.07 ps per code; the deposit's ensemble fit has
    4.15 ns as the main component.
  - Rh110 gives 2.8–3.0 ns, which is unexplained. Do not use Rh110 as a lifetime reference.
- **The DA sample** (LP, 21 files):
  - 2236 s, 3.48 M photons;
  - 1514 bursts with ≥ 40 photons (burst search: 10 photons within 0.5 ms), median 92 photons, 2.8 ms;
  - a donor-only peak at 0 plus a FRET population near a red fraction of 0.65 with a bridge between them;
  - **no PIE**, so the model needs a D-only class per burst.
- **Background (buffer):** 922/626 Hz (g/r).
- **Crosstalk:** α = 0.0199 from D-only bursts.
- **The D-only references were measured on different days:**
  - Q344C has a different TAC window (starts at 2 ns) and its own water and buffer.
  - The Q525C window matches the DA day.
- **Run 199 design:**
  - common estimands: PR_hi, PR_lo, k_R, x0;
  - information by bootstrap over bursts (B = 40) relative to h2m; FCS by blocks;
  - donor decay = a 50:50 mixture of the two D-only references, because labelling is stochastic (stated
    assumption; sensitivity `W344`).
- **Owner rule (2026-12-10):** hGBP1 data go to home only, never the laptop. hGBP1 must get a new version of its
  deposit, made the same way as the T4L one. The request was passed to the `t4l.upload` session, and nothing is
  published without the owner's decision.
- **What `t4l.upload` reported back (2026-12-10):**
  - It has started phase 1 of the hGBP1 re-deposit (inventory + plan); nothing is written to Zenodo.
  - The full deposit (35.2 GB, 26 files) is being downloaded to `/data/hgbp1/source/` on home. Do not add more
    hGBP1 data under `/home`; my copy in `/home/tpeulen/data/hgbp1_zenodo_6534557/` stays as it is.
  - Zenodo record 6534557 already has an open, unpublished edit. Do not touch it until the owner decides.
  - A request to add the record to the "fluorescence-spectroscopy" community has been open since today.
  - The T4L production upload runs on home until about Sunday (2026-12-13), so keep heavy network jobs there
    throttled.

## 10. hGBP1 instrument model: TAC linearity, responses, donor decays (runs 201–205, 2026-12-14)

**Owner's input (2026-12-14):** limit the TAC range; the Q344C data come from an old, poor setup; the hGBP1 donor has at
least two lifetimes and two rotation times; ~120 Å means donor-only / FRET-inactive; source lives on the laptop, home is
a mirror (tttrlib: git remote `home`, `git push home dev`; installed in `~/venvs/torch-xpu`). On home the prototype's
`results/` is a link to `/data/fret_network_landscape/results` (3 TB disk); sync with `rsync -K` so the link survives.

**Scripts** (`prototypes/fret_network_landscape/`): `2026_12_14_203_hgbp1_joint_day.py` (one model per day: code widths,
responses, dyes, sample), `2026_12_14_204_afterpulsing.py`, `2026_12_14_205_local_lifetime.py`. 201/202 are superseded.

**Facts**
- **Room light exists:** 2011-12-01 (`/data/hgbp1/share/Singlem/singlem11-4/December/01_hgbp1_TP_YA_MR/Roomlight`) and
  2010-10-27 (`/data/hgbp1/flatlight/Singlem/singlem10-4/October/27_Klenow MR/Roomlight`), found by `t4l.upload`. The
  2011 one is flat to ~1 % over codes 600–3200; the last ~350 codes widen to ~4x. No slope.
- **Time axis (model-free, 205):** Rh110 divided by the room light decays with 3.9–4.0 ns at the nominal 4.069 ps per
  code, constant over codes 1100–3200, both days, 39 kHz to 1.16 MHz. Nominal code width and Rh110 = 4.0 ns both hold.
  This replaces the older note in §9 that Rh110 gives 2.8–3.0 ns.
- **Afterpulses (204):** ~0.5 % (routing 8) and ~1 % (routing 0) per photon.

**Wrong turns, do not repeat**
- A prior of 3.69 ps ± 5 % on the code width (from Rh110 tail fits) bent the Q344C widths into a 30 % slope. Any
  decay-only width table with a slope is suspect; check it against flat light.
- One common fit window: the Q344C sample starts ~70 codes later in routing 0. Use a start per measurement.
- A free constant background took 8–10 % of the dye photons (measured: ≤ ~1 %) and gave Rh110 = 3.1 ns.
- A 10 ps limit on the shift between measurements: dyes at high count rate arrive ~0.1 ns later than water. Own shift and
  broadening per measurement: objective better by 335, and the slope vanishes without room light (4.07 ± 0.02 ps).

**Open**
- With the Rh110 lifetime free the fit still gives 3.68 ns and 3 % afterpulses; a response tail is the suspect.
- 2010 days (Q525C, FRET sample): no flat light with the same TAC window; their ±4 % waves come from dyes only. Test
  whether the structure of the 2010-10-27 room light carries over.
- Tables for the hGBP1 re-deposit (`t4l.upload` owns it): one CSV per setup, day and routing channel incl. red 9/1, relative
  widths only, flat-light vs decay-derived marked, raw `.spc` unchanged; final tables only, the owner publishes.
- Then: responses, widths and the FRET-inactive species into 199.

## 11. Simulations of 2026-12-14 (runs 206–208)

Scripts in `prototypes/fret_network_landscape/`, results in `results/` (on home: 3 TB disk, see §10).

- **206 `2026_12_14_206_molecule_overlap.py`** (GPU, 256 data sets × 120 s per rate): the upward bias of ln k_R in run 197's
  photon-by-photon fits comes from bursts with a second molecule (11 % of the bursts). Bias of ln k_R at k = 30 /s:
  all bursts +0.495 ± 0.014, background removed +0.470, single-molecule bursts +0.071, both −0.002 ± 0.009. The rest in
  single-molecule bursts is the constant background share per burst (local share: +0.011). A molecule-change rate fixed
  at the measured burst rate does not repair it (+0.349). Needed: a model with the number of molecules in the focus, or
  a more dilute sample. Relevant for T4L and hGBP1 where k_R is not much larger than the burst rate.
- **207 `2026_12_14_207_decomposition_fitted.py`** (plan item 4, done): posterior-path decomposition with parameters fitted
  to the same stream, 8 streams of the volume toy: I_conf 0.0455 exact, difference +0.0002 (sd 0.0005); occupancy 0.3015,
  difference 0.0000 (sd 0.0019). The model structure was the true one.
- **208 `2026_12_14_208_posterior_code_mdl.py`** (plan item 8, done): 13 networks of 127's MDL set, 167,424 fresh photons,
  weights 0.02–0.19; sequential mixture +1.1 bits, bits-back +0.1 bits from −log2 Z, both decode exactly.
  Trap: 129's stream has another truth (128000 + EP) than 127's networks (99100, brightness × 2); 208 patches this.
- **GPU (Arc B60, torch-xpu):** double-precision `index_add_` of many rows into few rows stalls the device. Sum on the CPU.

### Scope of the polarisation result (owner, 2026-12-14)

"Polarisation carries no distance information" holds only in the model of runs 193/196: hetero-FRET, fixed kappa^2,
rotation independent of transfer, depolarised acceptor. It fails for homo-FRET (polarisation is then the only mark that
reports the transfer rate) and when k_FRET and rotation are correlated (through kappa^2 or the conformation). The paper
now says so (abstract, `sections/frame.tex`, `sections/marks.tex`, SI excitation). Neither case has been computed.

### Equation audit (owner, 2026-12-14; runs 209, 210)

All displayed equations of paper 2 and the SI and the main inline formulas were re-derived; numeric checks in run 210.
Corrected:
- Homo-FRET r(t): the short form r_rot (1 + e^-2kt)/2 is wrong unless the second dye is depolarised and kappa^2 is
  averaged; replaced by the orientation average over both dyes. Photon simulation (209): chi2/pt 0.7-1.7; short form off
  by up to 0.07 in r.
- Shot-noise description length: state-resolved (count rate, channel and microtime entropy per state), reproduces run 152.
- Colour fixes gamma E/(1-E), not gamma E.
- Conformation formula: only the photon term is a bound; the molecule term is an estimate (exceeds the bound by 1/ln 2
  for fast exchange).
- Clarke-Barron: expectation over the prior also on log det F. Ideal code length: density times the tick.
- Photon law with waveform: written as a convolution with explicit background; polarisation factors on donor only.
- <tau^3>/<tau^2> (CW pairs) vs <tau^2>/<tau> (pulsed): averages over pairs vs over photons.
Unchanged and checked: chain rule, MMPP likelihood, log-gap code, CW pair information 2(zeta(3)-1) I tau, modulation
budget, kernels, data-processing inequality. Not simulated: anisotropy with coupled hetero-FRET.

## 12. Lean formalisation (2026-12-16, SI section S25)

- **Setup on home:** Lean 4.37.0 + Mathlib b19a33db33 in `/data/lean` (elan in `/data/lean/elan`, Lake project
  `/data/lean/photon_info`, 3.6 GB). `/home` is nearly full (~9 GB free), so **always export
  `ELAN_HOME=/data/lean/elan`**; without it elan silently installs a second toolchain into `~/.elan`.
- **Source:** `prototypes/fret_network_landscape/lean/PhotonInfo/*.lean` (laptop is the source). `lean/check.sh`
  copies the sources into the Lake project, builds each module, and `lean/audit.py` runs `#print axioms` on every
  theorem → `results/2026_12_15_211_lean.json`. Proved = no `sorryAx`. It is wired into `make_paper.sh sims()`;
  `extract_lean.py` writes `gen/tab_lean.tex` and the `nLean*` macros.
- **Result:** 34 theorems + 13 helpers, all proved, using only propext, Classical.choice and Quot.sound.
  Modules:
  - Elementary: log-gap error and no drift, modulation-budget bounds, conformation-formula molecule term
    (bound and limit), 1−H_b(1/4), forward filter = likelihood, magic-angle sum.
  - Info: entropy split, CMI ≥ 0, DPI, two- and N-photon memoryless bound (photon term of Eq. law).
  - Analysis: kernel areas, CW ζ(3) integral, macrotime and microtime shot-noise limits, two-site homo-FRET.
  - Budget: Parseval.
  - Fisher: pulsed lifetime 1/τ².
  - Compression: Gibbs, Kraft, Shannon code.
  - Mismatch: cross entropy = H + KL.
- **Not formalised (and why):** physical models (the photon law, MMPP, the general homo-FRET orientation average,
  pgm) are definitions. Clarke–Barron and Cramér–Rao need regularity conditions and asymptotics that Mathlib
  does not have. The lossy limit (channel simulation) is not formalised. Eq. law as a whole is a heuristic; only
  its parts are theorems.
- **Phrasing rules (SI S25.1):** "≈" becomes a limit or an explicit remainder; numbers become rational bounds;
  assumptions become explicit hypotheses (finite alphabet, positivity); model and theorem are kept apart.
- **Added 2026-12-16 (SI S25.2; prototype commit 1c5ef0b; 72/72 theorems proved, 46 in Table S58):**
  - Factorization: f_DA = f_D·ε if quenching and FRET are uncorrelated (w_ij = x_i p_j, Peulen 2017); for any
    joint weights f_DA − f_D·ε = Cov_w(e^{−k_D t}, e^{−k_RET t}), so it holds iff that covariance is 0.
  - MLE: single exponential, τ is the MLE iff τ = t̄ (no hypothesis on where the data came from).
    Finite window: score n(1/λ − T/(e^{λT}−1) − t̄). Multi-exponential with free x_i and τ_i: Σx̂τ̂ = t̄ at every
    maximum. Proof: the path τ_i + sτ_i², x_i(1 + s(τ_i − μ)) has derivative Σ_k(t_k − μ). With lifetimes
    fixed, this does NOT hold (script 212: 2.617 vs t̄ = 2.658 ns).
  - Moments: histogram = polynomial, m0 = p(1), m1 = p'(1). Means add under linear convolution. tttrlib
    TTTR::compute_mean_lifetime (both background branches) returns the mean arrival time of the decay exactly.
    Conditions: linear convolution (no wrap-around from the previous pulse), correct background fraction.
- **Next:** finite-orientation homo-FRET model, i.e. a proof of Eq. homofret for discrete orientations.

## 13. Orientation factor moved to ucfret paper 1 (owner, 2026-12-16)

Owner: "take the k2 out of photon theory paper. place in ucfret". Done 2026-12-16 by claude-code/Opus 5.5:
- `sections/frame.tex`: the homo-FRET equation (eq:homofret) and the coupled transfer--rotation paragraph replaced by
  a short pointer to ucfret paper 1; the uncoupled-model statement stays.
- `si/excitation.tex`: run-209 subsection and figure removed; `si/lean.tex`: homo-FRET sentences removed;
  `extract_lean.py`, `gen/tab_lean.tex`: the two homo-FRET rows removed; `lean/PhotonInfo/Analysis.lean`: the two
  homo-FRET theorems removed. **Rerun `lean/check.sh` on home** so results/2026_12_15_211_lean.json drops them
  (until then the helper count in the Lean macros is 2 too high).
- Kept: run 209's script and results (extract_eqcheck.py still reads the JSON; its \neqHomo macros are now unused).
- New home: ucfret `paper/paper1/paper1_si.tex` (section "Polarisation, homo-FRET and coupled rotation"),
  `paper/paper1/lean/Kappa2/Polarisation.lean`, `investigation/kappa2_time_resolved/s03_homofret_anisotropy.py`.
- Paper 2 was not recompiled here (its generated tables carry another session's uncommitted edits).
