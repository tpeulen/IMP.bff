---
okf_version: "0.2"
---

# Paper 2 plan: photon by photon to dynamic structures (state 2026-12-10)

**What this page is:** the plan for the second of the two papers the owner decided on (2026-12-10):
1. PINN / ucfret (`/Users/tpeulen/dev/ucfret`);
2. **photon by photon to dynamic structures** (this page).

It maps each claim to its evidence and lists what is missing. Main working page:
[smfret-photons-to-physics.md](smfret-photons-to-physics.md) (cited as PP §n).

Abbreviations for paths:
- `P` = `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape` (own local git repository, gitignored in imp.bff)
- `R` = `P/results`

**Read §4.7 of PP first.** Of 85 two-state 184 result JSONs, 68 have `hess_min < 0` and 71 have `max_grad > 1`.
Every number below that comes from a 184 fit is provisional until it is refitted with a convergence criterion.

## 0. Paper series (owner, 2026-12-10) and where this plan's claims go

1. ucfret Bayesian networks: experimental decays to distances, end to end (`/Users/tpeulen/dev/ucfret/okf/paper1-pinn-ucfret-plan.md`).
2. Photon compression.
3. Photons of FRET networks to energy landscapes (theory).
4. FRET networks to dynamic structures. **This page is the plan for paper 4.**

How the claims of §2 split:
- **Paper 2:** the compression and information claims (bits per photon, codecs, the information hierarchy).
- **Paper 3:** the theory and simulation claims: which likelihood is exact (MMPP vs conditional), what hidden brightness
  and volume, dead time and colour memory do, identifiability and overconfidence, from landscapes to rates. Evidence is
  in the Sep–Nov pages. Plan: [paper-photons-to-energy-landscapes.md](paper-photons-to-energy-landscapes.md).
- **Paper 4:** the instrument and photophysics model on real data, the challenge twins, T4L 5-44 and the 33 pairs, and
  the structure step.

## 1. Working title and story

**Working title:** "From photons to dynamic structures: automated Bayesian photon-by-photon smFRET of the T4 lysozyme
network".

**Story (one paragraph):** The user only acquires TTTR data. Every photon (colour, TAC gate, log gap to the previous
photon) enters one exact likelihood of the whole stream: a Markov-modulated Poisson process with conformations, dye
photophysics, diffusion through the focus as brightness levels, and a measured instrument (response, background,
afterpulses, detector timing shift). There is no burst search and no invented calibration: every instrument number
comes from the deposit's water, buffer and dye files or from the sample photons (PP §2 "Rules"). The data are
compressed to a physics representation: states, distance distributions with uncertainty, rates, nuisance
photophysics and provenance. That representation is all that survives compression (8 TAC gates × 50 log-gap bins,
8.15 bits/photon of order-0 symbol entropy, not a written file, gives the same physics; PP §4.4). IMP.bff consumes it and builds a dynamic structure. Test case: the
33-pair T4L network of Sanabria et al. 2020 (Zenodo 10.5281/zenodo.3376527), against challenge twins with known
truth.

## 2. Claims and evidence

Status key:
- **solid:** evidence exists and does not depend on the 184 optimum;
- **needs refit:** a 184 result; the fit did not converge (PP §4.7);
- **needs control:** the number exists, but a control is missing;
- **missing:** not done.

| # | Claim | Evidence | Status |
|---|---|---|---|
| 1 | A photon carries 0.18–0.35 bits of information out of ~22 recorded bits; ~85 % of it is the passage through the focus, ~15 % the conformation. | Runs 149, 152, 159, 160 (toys with known path). Figures `R/2026_12_01_149_budget.png`, `R/2026_12_01_152_decomposition.png`, `R/2026_12_02_159_scaling.png`; `R/2026_12_01_149_budget.json`. [photon-information-and-coding.md](photon-information-and-coding.md) §2. Draft `P/paper_photon_information/main.tex`. | solid on toys; **missing** on real data (step 165 never run, photon-information §2.4) |
| 2 | Lossless coding is shot-noise bound (22.09 vs floor 21.76 bits/photon); further gain needs lossy, physics-preserving codes. | Run 149, photon-information §2.1 | solid (toy) |
| 3 | Physics survives compression: twin 5-44 at 5.8 bits/photon (4 × 15) gives 25.4/42.1 Å, 0.185, 0.76/3.35 per ms vs raw 25.4/42.2 Å, 0.186, 0.82/3.59 (truth 25.1/42.3, 0.18, 0.79/3.58). Same in five twin pairs. | Scripts 181/182/185; `R/2026_12_07_182_codec_physics.png`, `R/2026_12_08_185_pairs.png`; PP §4.2 | needs refit (181 era; also the TREF bias, claim 9) |
| 4 | Real 5-44 at 8.15 bits/photon (8 × 50) gives the same physics as full resolution: main distance 39.8–41.0 vs 39.7–41.8 Å; pieces vary more than compression changes the result. 5.6 bits makes open-state fits unstable. | q220; `R/2026_12_09_190_compressed_physics.png`; JSONs `R/2026_12_08_184_real_5-44_c2_60_raw_G{32_D400,8_D50,4_D15}_PDASBIGMVPY_L12h_s{0,8,16}.json`; PP §4.4 | needs refit (all 9 JSONs `hess_min < 0` or `max_grad` 1.3–25; piece 0 at 8 × 50 `hess_min` −7.7, R_sd 5.7 Å) |
| 5 | Summed species decays, colour windows and generic HMM codecs lose the short state or the diffusion; only all photons without burst search recover it (26.6 ± 0.6 Å, 0.185, 0.82/3.62 per ms). | Runs 176–179; `R/2026_12_07_180_bump.png`, `R/2026_12_07_177_twin1_pie_5-44.png`; HMM codecs fail FCS on every pair (Δ/σ 5–21; photon-information §5.3) | solid as a comparison; 179 numbers predate the 184 convergence check |
| 6 | Real data need a measured instrument: response per detector (deviance/bin 0.94–1.10); water-IRF dark-count baseline (+20,000 nats); background shapes (G); every fit before G is void. | Script 183; `R/2026_12_08_183_references.png`; tttrlib `/Users/tpeulen/dev/tttrlib/okf/design/detector-artifacts-and-response.md`; PP §4.3 | solid as nats differences; needs control: doc/code mismatch on the baseline (184:144 clips at 0 and uses 0.61 ns, the okf says 1.1 ns and no clip; review `P/reviews/code_pipeline.md` §1.2) |
| 7 | Detector artifacts are measurable from the sample photons (twin detectors at equal lag): afterpulses 0.1–0.7 % within 10 µs (+2684 nats); red detectors fire ~250 ps early 1–5 µs after their own photon; same kernels in Rh101, DNA and protein files. | Script 187; `R/2026_12_08_187_artifacts.png`; `R/2026_12_08_187_<pair>.json` (on home); tttrlib detector page | solid (measurement); dead time 80 ns not modelled |
| 8 | Photophysics model on real 5-44 passes both acceptance checks: haze (+276 nats), donor-only diffusion/brightness/bleaching V+P (+212); decay chi² 1.15–1.28 / 0.97–1.24 over seven 300 s pieces. | `R/2026_12_08_186_states_haze.png`, `R/2026_12_08_186_states_diffusion_bleaching.png`, `R/2026_12_09_188_pieces.png`, `R/2026_12_09_186_states_extra_slot.png`; JSONs `R/2026_12_08_184_real_5-44_c2_60_raw_G32_D400_PDASBIGHMVP_L12h_s{4,8,12,16,20,23}.json` | needs refit (all `hess_min < 0`, `max_grad` 1.1–2.2); nats gains likely stable (PP §4.6: only with/without differences are stable) |
| 9 | Challenge twins c0–c4 (every real effect added: three donor components, donor-only pool, acceptor-only, direct excitation, crosstalk, bleaching, blinking, static species, PIE) recover C3: 41.9–43.1 / 24.8–26.0 Å, share 0.18–0.21, 0.78–0.92 / 3.38–3.66 per ms (truth 42.3/25.1, 0.18, 0.79/3.58). | Script 189, truth `R/2026_12_09_189_twins.json`; queue q223; `R/2026_12_09_191_challenges.png`; JSONs `R/2026_12_08_184_twinc{0,1,2,3,3s2,4_pie}_5-44_c2_30_*.json` | needs refit (none has `max_grad` < 1; c0 9.7) and **TREF fix**: 184 uses 4.0 ns, 189 uses 4.1626 ns, so every twin distance is ~0.7 % high (truth effectively 42.6/25.3 Å) |
| 10 | Nothing is invented: c5 (no C3) gives 42.5 Å + ~110 Å no-transfer, no C3. c6 (C3 share 0.055) is found (26.2 Å, 0.070; back rate ~30 % low). | q223, q224; JSONs `twinc5`, `twinc5s2`, `twinc6` | needs refit |
| 11 | Detection limit: a C3 at 33 Å (c7, c8) is **missed** by two states; the dark acceptor takes the second state. Fix candidate: part K. | q224; JSONs `twinc7`, `twinc8` (c7: `hess_min` −0.41, `max_grad` 20.4) | needs refit; **K verdict pending (q226)** |
| 12 | Part K recovers C3 at 33 Å (c7/c8), keeps c3, invents nothing on c5. | q226 running on home; logs `R/q226/` (only a partial c7 log is local, not a result) | missing |
| 13 | Open number of states (grid) finds C3 at 25 Å (24 Å, share 0.105 vs 0.18), invents nothing on c5s2, half-sees the 33 Å C3 (36 Å, 0.084). | q225; PP §4.5; `R/2026_12_08_184_twinc*_np_*_dark.json` | needs refit + needs control (weakest part: c1 decay chi² 1.94/1.41; c4 PIE σ 9.4 Å, s_red 0.15); S must stay off (PP §4.6) |
| 14 | Real 5-44: main state 40.6 Å (39.5–41.7); slow no-transfer state ~20 % (0.02–0.03 out, 0.07–0.16 back per ms), read as dark acceptor; red-only slot ~4–5 %, red share 0.89, rx 26–28 Å. No C3 at 25 Å (q222). Pattern matches twin c5. | PP §4.3, q222/q223; JSONs `R/2026_12_08_184_real_5-44_c2_60_raw_G32_D400_PDASBIGHMVPY_L12h_s{0,8,16}.json` (`max_grad` 3.6–15.3) and `..._c2_25_..._c3_s{0,8,16}.json` | needs refit; needs control: red-only slot not proven a species (PIE would decide); "no C3" only for C3 ≈ 25 Å until K (claim 12) |
| 15 | Absolute scale: distances are right as ratios, not absolutely (twin with Y: 38.3/21.9 Å vs truth 42.3/25.1). Real main distance 40.6 Å vs published 42.3 Å (C1/C2 of 5-44, the twin truth from `Experimental_distances_and_errors.dat`). | PP §4.1, §4.4 (s_red falls with compression) | missing (scale not fixed) |
| 16 | Kinetics agree with Sanabria et al. 2020 (C1⇋C2 115/134 per ms, C2⇋C3 1.70/3.58 per ms; relaxation 4 µs / 230 µs). | Twins only: c0 0.80/3.58 per ms against the Sanabria scheme built into 189; twin 60-132 shows the fast exchange (104/114 per ms, PP §4.2). On real data the only result (5-44) has **no** 230 µs C3 exchange. | missing on real data; on twins needs refit |
| 17 | The pipeline runs on all 33 pairs and gives a network consistent with the published distances. | 161 reads all 33 pairs (`R/2026_12_02_161_network.png`, `results/2026_12_02_161_pairs.json`); codecs ran on 8 pairs; 184 only on 5-44 (real) | missing |
| 18 | A dynamic structure (C1/C2/C3 structures + kinetics) follows from the representation via IMP.bff. | C++ `FRETNetworkModel` has distance maps with structure priors ([fret-network.md](fret-network.md)); representation unspecified (PP §5 step 4) | missing |

## 3. Missing pieces, in order

Effort figures are rough estimates for one person who knows the code. GPU time from logs: one two-state fit
13–45 min on the Arc B60 (e.g. `R/q223/np_c4_pie.log`, 2612 s).

| # | Piece | What exactly | Rough effort |
|---|---|---|---|
| 1 | **Convergence fix + refit** | Gradient/Hessian stop rule (today: "round gains < 0.1 nat", 184:523), flag non-converged runs, Hessian only on free parameters, sd void when `hess_min < 0`. Write the config (DONOR, XT, HIST, SEG, INIT, git revision) into every JSON. Then refit every JSON cited in §2 (~40 fits). Plan: `P/reviews/code_pipeline.md` §4 (golden test first, then package `p2p/`). | patch + flags 1–2 days; package 7–9 days; refits 1–2 GPU days |
| 2 | **Twin TREF 0.7 % bias** | One convention for kF (184 TREF 4.0 vs 189 τ0 4.1626 ns); 191 must read truths from `R/2026_12_09_189_twins.json`, not hard-coded. Fold into the refit of 1. | 0.5 day + refits in 1 |
| 3 | **K verdict (q226)** | Pass: c7/c8 find C3 at 33 Å, c5 stays without, c3 keeps it. Then real pieces 0/8/16. Decide whether K joins the default parts. | queue running; 0.5 day to read |
| 4 | **Automated model choice driver** | One driver chooses parts, PIE/X/Y, number of states (two / K / open grid) by evidence plus automatic per-state photon checks (decay chi², figure-186 check); runs unchanged on all twins c0–c8. BIC currently counts freed-but-unused extras (review §2.2): fix first. | 1–2 weeks + a full twin sweep (~1 GPU day) |
| 5 | **Absolute distance scale** | Fix from photons (donor-only vs FRET brightness, direct excitation, PIE where present) or carry s_red/R0 as a correlated posterior. Reuse ucfret's calibration-as-parameters (`P/reviews/ucfret_research.md` §3). | 1–3 weeks; research risk |
| 6 | **All 33 T4L pairs** | 183 → 187 → 184 per pair, several 300 s pieces each (only 300 s of 7200 s used so far on 5-44). Compare with Sanabria distances and kinetics. | 2–4 weeks, mostly GPU (~33 × 3 pieces × several models) |
| 7 | **Representation spec for IMP.bff** | States, p(R) with uncertainty (correlated with the scale), rates, nuisance photophysics, provenance. The C++ fit/Laplace output types wait on it (`P/reviews/code_cpp.md` §4 "Wait"). | 2–3 days spec + owner review |
| 8 | **Structure step** | Feed the representation into IMP.bff (`FRETNetworkModel`, distance maps with structure priors); build C1/C2/C3 structures plus the kinetic network; compare with Sanabria's C1/C2/C3 and PDB 9A08. | 3–6 weeks |
| 9 | **C++ status** (see below) | Settled photon-level pieces to tttrlib; network/structure in imp.bff. | see below |

**C++: what a methods paper needs vs what can stay PyTorch.** Source: `P/reviews/code_cpp.md` §2–4.
- **Already C++ (imp.bff):**
  - exact MMPP filter (`FRET_ARRIVAL_FULL`), but the default arrival model is still the conditional one;
  - exact TAC-bin kernel, microtime groups, dye photophysics as data (`FRETDye`);
  - structure priors on distance maps, Laplace.
- **Must exist in a reproducible, tested form for the paper:**
  - the pipeline as a package with golden-likelihood tests (`p2p/`, review §4), in PyTorch;
  - detector preprocessing in tttrlib: timing-shift correction, afterpulse kernels, IRF baseline, background shapes.
    These are settled and every user needs them. Nothing is in tttrlib C++ yet.
  - the structure step in IMP.bff C++: it exists in part.
- **Can stay PyTorch for the paper** (unsettled, so C++ would be premature; owner rule "C++ comes only once a
  design has settled"):
  - brightness levels vs continuous volume ([volume-models.md](volume-models.md) §4);
  - species slots Y/X;
  - open-state grid;
  - K (until q226);
  - dead time;
  - the GPU filter engineering.
- **Owner must settle before porting:** the placement split (tttrlib MMPP primitive vs imp.bff network;
  `P/reviews/code_cpp.md` §3).

## 4. Figure plan

Main figures:

| Fig | Content | Existing figure | Gap |
|---|---|---|---|
| 1 | Concept: photons → MMPP likelihood (states × brightness levels × photophysics × instrument) → representation → IMP.bff structure | none | new schematic |
| 2 | Information and compression: bits per photon, where the information sits, physics vs bits | `R/2026_12_01_152_decomposition.png`, `R/2026_12_07_182_codec_physics.png`, `R/2026_12_09_190_compressed_physics.png` | refit; real-data decomposition (165) if claim 1 stays in paper 2 |
| 3 | Instrument model on real data: per-detector response, IRF baseline, background shapes, afterpulse and timing-shift kernels | `R/2026_12_08_183_references.png`, `R/2026_12_08_187_artifacts.png` | combine; baseline doc/code check |
| 4 | Photons per state, real 5-44: every state's green/red, red share, decays match | `R/2026_12_09_186_states_extra_slot.png`, `R/2026_12_09_188_pieces.png` | refit |
| 5 | Challenge twins c0–c8: recovered vs missed, with and without K | `R/2026_12_09_191_challenges.png` | refit, TREF, K results, truths from JSON |
| 6 | T4L network: 33 pairs vs published distances and kinetics (Sanabria) | `R/2026_12_02_161_network.png` (data overview only) | new |
| 7 | Dynamic structure: C1/C2/C3 structures with kinetics from the representation | none | new |

SI:
- volume finding: `R/2026_11_30_135_volume_finding.png`;
- short-state loss by summary level: `R/2026_12_07_180_bump.png`, `R/2026_12_07_177_twin1_pie_5-44.png`;
- other twin pairs: `R/2026_12_08_185_pairs.png`;
- old twin and spare slots: `R/2026_12_09_186_states_twin_VP.png`, `R/2026_12_09_186_states_twin_VPX.png`;
- photophysics steps: `R/2026_12_08_186_states_haze.png`, `R/2026_12_08_186_states_diffusion_bleaching.png`,
  `R/2026_12_08_186_states.png`;
- open states: `R/2026_12_07_182_open_states.png`;
- convergence table for every cited fit (new);
- part list with on/off identity tests (new, from the `p2p` tests).

## 5. Photon information and compression: its own paper (paper 2)

**Decided by the owner on 2026-12-10: four papers.** Photon compression is paper 2, with its own plan still to write.
This replaces the "inside paper 2 of two" note made earlier the same day.

- The draft `P/paper_photon_information/main.tex` is the start of paper 2.
- Paper 4 cites it and keeps only the T4L compression result (8.15 bits/photon, same physics) as one panel.
- To write for paper 2: the real-data information decomposition (165), the path codec (154) on twins and real data,
  checking the draft's "TODO verify" references, and refits of the q220 JSONs once the convergence fix exists.

## 6. Risks

- **Refits move the story.** Second starts already end 37–72 nats apart (PP §4.6). Distances and the c5-vs-c3
  verdicts may shift once fits converge.
- **K fails (q226).** Then "no C3 in real 5-44" holds only for C3 ≈ 25 Å, and C3 at 33 Å stays undetectable behind
  acceptor blinking.
- **Disagreement with the published network.** The published 5-44 C3 is at 25.1 Å with 18 %. The real fits find
  no such state; the pattern matches c5 (no C3). The paper must explain this: scale, blinking, sample, or a
  pair-specific result. It needs the other 32 pairs.
- **Scale not fixable from non-PIE photons.** Then the structure step gets only ratios plus a correlated scale
  posterior. That is weaker than published distances.
- **Volume model.** 12 discrete brightness levels were never tested against a continuous, chromatic, elongated focus
  (volume-models §4). A 3-level chain biased ⟨R⟩.
- **Donor spectrum as a point estimate** (DONOR from 183). ucfret found ~2 sd distance bias from a mis-fixed donor
  (`P/reviews/ucfret_research.md` §3). A propagation test is missing.
- **Red-only slot.** It may be a contaminant rather than a very-high-FRET species. Only PIE decides, and the T4L data
  are not PIE. Real PIE data cannot be processed by 184 yet (review §2.2).
- **Instrument unknowns in the deposit:**
  - possible polarisation-label swap in 5-44;
  - "Rh101" not single-exponential;
  - drift between halves (τ Δ/σ up to 12.6 on 70-119).
- **Provenance.** Reproducing a number needs the queue script, the log and a deleted `/tmp` NPZ. The 183 fits and
  the 189 per-photon truth exist only on home or in `/tmp`.
- **Overlap with paper 1.** The instrument-response findings (baseline, uncut IRF, response tied to water) were
  found on both CBM56 (ucfret) and T4L. Decide which paper owns which part.
- **Unexplained red short-distance mass.** ucfret keeps 15–20 % short-distance mass from the red detectors after the
  green pulse. It is unexplained and could also affect T4L red channels.
- **Data release.** Manuscript use of the upload-prep records is the owner's decision ([t4l-network-data.md](t4l-network-data.md) §1).
  The Zenodo deposit is CC-BY.
- **Patent.** Patent check by the owner before any manuscript.

## 7. How to continue

1. Read [smfret-photons-to-physics.md](smfret-photons-to-physics.md) §1, §4.7, §5 and
   `P/reviews/code_pipeline.md` §2.3, §4.
2. Read q226 (`R/q226/` on home: `/home/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/q226/`) against
   the pass criteria in PP §5.
3. Do §3 item 1: convergence patch plus provenance in the JSON. Then refit the JSONs named in §2 (claims 3, 4, 8–14)
   in one queue. Update this page's status column.
4. Fix TREF (§3 item 2) before the twin refits, not after.
5. Run notes: `P/PAPER_NOTES.md` sections q219–q226. Twin truth: `R/2026_12_09_189_twins.json`.
6. Other pages:
   - data: [t4l-network-data.md](t4l-network-data.md);
   - information: [photon-information-and-coding.md](photon-information-and-coding.md);
   - volume: [volume-models.md](volume-models.md);
   - C++ model: [fret-network.md](fret-network.md), [fret-landscape.md](fret-landscape.md);
   - instrument: `/Users/tpeulen/dev/tttrlib/okf/design/detector-artifacts-and-response.md`;
   - earlier lines: [landscapes-from-burst-networks.md](landscapes-from-burst-networks.md),
     [network-fits-november-2026.md](network-fits-november-2026.md), [bnp-confocal.md](bnp-confocal.md).
7. Reviews: `P/reviews/code_pipeline.md`, `P/reviews/code_cpp.md`, `P/reviews/ucfret_research.md`.
8. Paper 1 material and the instrument overlap: `P/reviews/ucfret_research.md` §2, §6.
