---
okf_version: "0.2"
---

# smFRET photons to physics: the automated pipeline (prototype, December 2026)

**Read this first to continue the work.** State on 2026-12-10.

- **Run details:** `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/PAPER_NOTES.md`, sections 174 onward.
  That folder is gitignored in imp.bff and has its own local git repository, which holds the scripts, queue scripts,
  logs and result JSONs.
- **Earlier lines of the same prototype:**

| Page | Covers |
|---|---|
| [landscapes-from-burst-networks.md](landscapes-from-burst-networks.md) | Sep–Oct: landscapes from burst networks |
| [network-fits-november-2026.md](network-fits-november-2026.md) | Nov: identifiability, error bars, brightness, regeneration |
| [photon-information-and-coding.md](photon-information-and-coding.md) | information content and codecs |
| [volume-models.md](volume-models.md) | the confocal volume in the likelihood |
| [bnp-confocal.md](bnp-confocal.md) | Bayesian nonparametric FCS / smFRET |
| [t4l-network-data.md](t4l-network-data.md) | the T4L deposit and twins |
| tttrlib `okf/design/detector-artifacts-and-response.md` | afterpulses, timing shift, dead time, IRF and background recipe |

## 1. Objective (owner, 2026-12-09)

- **Goal:** automated smFRET processing in a Bayesian framework, photon by photon, ending in a **dynamic structure**.
  The user only acquires data.
- **Test case:** T4 lysozyme (Sanabria et al. 2020). The network has 33 label pairs; the data are at hand.
- **What this project delivers:** the spectroscopic data compressed to physics. This *intermediate representation* holds:
  - states
  - distance distributions with uncertainty
  - rates
  - nuisance photophysics
- **Who consumes it:** IMP.bff, for dynamic structural modelling. The structure problem is separate and is not done
  here.
- **Earlier goals that still hold** (owner, 2026-11-30):
  - near-lossless TTTR compression
  - a few-kB code per experiment
  - fast physical models
  - a JPEG-like, user-selected level
  - background discarded only softly
  - ideally no burst selection
- **"Physics as a codec":** the bits that remain after compression *are* the physics.
- **Owner principles from the coding work** ([photon-information-and-coding.md](photon-information-and-coding.md)):
  - Compress to a posterior, not to a point network.
  - "HMM is dangerous, it models max likelihood only."
  - A formal surrogate is acceptable.
  - Target: 30 streams to a posterior in 10 min.

### Papers (owner, 2026-12-10)

Four papers (owner, 2026-12-10; this replaces the "two papers" statement made earlier the same day):
1. **ucfret Bayesian networks: end to end from experimental decays to distances.** In `/Users/tpeulen/dev/ucfret`.
   Plan: `/Users/tpeulen/dev/ucfret/okf/paper1-pinn-ucfret-plan.md`.
2. **Photon compression:** [photon-information-and-coding.md](photon-information-and-coding.md). Draft:
   `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/paper_photon_information/main.tex`.
3. **Photons of FRET networks to energy landscapes (theory):** [landscapes-from-burst-networks.md](landscapes-from-burst-networks.md),
   [network-fits-november-2026.md](network-fits-november-2026.md), [volume-models.md](volume-models.md),
   [fret-network.md](fret-network.md), [fret-landscape.md](fret-landscape.md).
4. **FRET networks to dynamic structures:** this pipeline (184), the challenge twins, the T4L network and the IMP.bff
   structure step.

Plan page for 2–4: [paper-photons-to-dynamic-structures.md](paper-photons-to-dynamic-structures.md). It was written
for paper 4; its §0 assigns each claim to papers 2, 3 or 4.

**Link to ucfret's Bayesian decay model:** ucfret stage 1 (lifetime basis) and stage 2 (p(R)) are levels L2/L3 here.
- 184 fixes the donor as a 3-exponential point estimate. ucfret showed that the donor spectrum leaks into p(R): coverage
  went from 0/8 to 6/8 once it was confined to the 6 data-determined directions.
- ucfret's calibration priors are the machinery for the open absolute distance scale.
- See `/Users/tpeulen/dev/ucfret/okf/bayesian-formulation-status.md` and the paper 1 plan
  `/Users/tpeulen/dev/ucfret/okf/paper1-pinn-ucfret-plan.md`.

### Consequences for every step

- **No per-pair hand choices.** The data decide the model parts, PIE or not, Y vs X, and the number of states. The
  basis is evidence plus automatic per-state photon checks.
- **The absolute distance scale is needed.** Structure cannot use a scale-free result. The scale must either be fixed
  from photons or carried into the representation as a correlated posterior (§4.1).
- **It must also work on PIE data** (owner, 2026-12-05). The real T4L data are not PIE.

## 2. Where things are and how to run

### Scripts

All in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`, as `2026_12_DD_NNN_*.py`. Outputs go to
`results/`.

| Script | Role |
|---|---|
| 161 | T4L pair records → `results/2026_12_02_161_pairs.json` |
| 162 | old twins: double-labelled molecules only |
| 163 / 164 | codecs / import and bench |
| 166 / 170 | HMM codecs / padded-burst hybrid |
| 171 / 172 / 173 | BNP-FCS sampler / Saurabh smFRET VI / diagnostics and published benchmark ([bnp-confocal.md](bnp-confocal.md)) |
| 174 | species by Dirichlet process over bursts (MDL) |
| 175 | species BNP-FCS |
| 176 | hierarchy L1 → L3 physics |
| 177 | window PDA |
| 178 | threshold loss from true labels |
| 179 | first all-photon Gopich fit |
| 180 | bump figure |
| 181 | codec physics. `prep` takes `CODEC=raw\|transp_x\|padburst_x\|bnpfcs_2\|burstsum\|hmmvb_n16\|hmm_n16\|dil<x>`. Superseded by 184 for fits. |
| 182 / 185 | figures |
| 183 | references: response per detector from water + dye files; ensemble donor-only decay (3 exponentials); writes `results/2026_12_08_183_<pair>_fit.npz` |
| **184** | **the model (§3)** |
| 186 | photons per hidden state (figure) |
| 187 | detector artifacts (afterpulse and timing-shift kernels) |
| 188, 190, 191 | figures |
| 189 | challenge twins |

### Compute and environments

- **Compute host:** `ssh home` (48 cores, Intel Arc Pro B60). The repository copy there is
  `/home/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`.
- **No compute on the laptop** (owner).
- **Syncing:** copy files with scp or rsync, never with `--delete`. After each queue, copy result JSONs and
  `results/qNNN/*.log` back and commit them in the prototype repository (raw data and npz are never committed).
- **Login shell:** zsh. Use `ssh home 'bash -s' <<'E' ... E` or bash scripts. Write a queue as a file; do not launch
  it through nested heredocs.
- **Two Python environments on home:**
  - torch (fit), XPU, fp64: `/home/tpeulen/venvs/torch-xpu/bin/python`
  - chisurf/tttrlib (prep, twins; no torch): `/home/tpeulen/.cache/rattler/cache/envs/chisurf-18243488331246841628/envs/test/bin/python`

### Running 184

1. **`prep`** (chisurf env) writes `/tmp/2026_12_08_184_<SRC>_<PAIR>_<CODEC>[_hist][_sK].npz`.
   - For `SRC=real` it subtracts each detector's water-IRF dark-count baseline: the level in the first 1.1 ns, not
     clipped.
2. **`fit`** (torch env).

**Standard environment for every queue:** `DEVICE=xpu THREADS=8 LEVELS=12 WARM=200`.

**Real 5-44:**
- `HIST=1 SRC=real XT=1 DIRECT=1 DONOR=4.1626:0.7086,2.7547:0.2244,0.4836:0.067 SEG=k`
- two states: `NCONF=2 R2=60` (the C3 test used `R2=25`), `PARTS=DASBIGHMVPY[K]`

**Twins (189):**
- `XT=1 DIRECT=1` and the same `DONOR`, `PARTS=DASBIMVPY[K]` (no G or H: twins have no detector artifacts or measured
  background shapes), `NCONF=2 R2=30`
- c0: `XT=0 FREE_TD=0 TAUD0=4.0 DONOR=4.0:1.0`
- c4 (PIE): X instead of Y
- old 162 twin: `SRC=twin1 XT=0 FREE_TD=0 TAUD0=3.98 DONOR=3.98:0.9,2.75:0.05,0.48:0.05`

**Open number of states:** `NCONF=0 NPGRID=18,24,30,36,42,48,54,60,66,120` and **without S**
(`PARTS=${P/S/}`, see §4.6).

**Compression levels:** `GATES` × `DTBINS` = 32 × 400 (full), 8 × 50, 4 × 15, set at fit time.

### Queues

- **GPU queues** are tmux scripts `results/qNNN.sh`; logs go to `results/qNNN/`.
  - Run one GPU job at a time. CPU jobs may run in parallel.
  - A queue waits for its predecessors with `while tmux has-session -t "=qA" || tmux has-session -t "=qB"; do sleep 3; done`.
  - Each queue ends with `rm -f /tmp/2026_12_08_184_*.npz`.
- **Keep the GPU busy** (owner): queue the next script before the current one ends, and have a replacement ready
  before stopping one.
- **Check GPU load:** compare `drm-cycles-ccs` with `drm-total-cycles-ccs` in `/proc/PID/fdinfo` over 5 s.
- **Waiting:** no chained foreground sleeps. Use a background until-loop that reconnects
  (`ssh -o ConnectTimeout=20 -o ServerAliveInterval=15`); ssh waiters dropped with exit 255 several times.
- **Stopping jobs:** `tmux kill-session -t "=NAME"` plus the specific python PIDs, never `pkill -f`.
- **Other sessions' jobs on home** (e.g. HYDROPRO, kicad) are never touched.

**189 challenge twins:**

```
env DUR=300 SEED=1 CH=c6[,c7] [PAIRS=5-44] [TAGSUF=s2] <chisurf python> 2026_12_09_189_challenge_twins.py run
```

- Writes `/home/tpeulen/data/t4l_zenodo_3376527/twins/<pair>/twin_<name><suf>.ht3`, read as `SRC=twin<name><suf>`.
- Also writes the per-photon truth `/tmp/2026_12_09_189_truth_<pair>_<tag>.npz` and `results/2026_12_09_189_twins.json`.

### Data

- **T4L deposit (read-only):** `/home/tpeulen/work/t4l_vm` and `/data/t4l_fcs/root/records`. Never use
  `/data/t4l_fcs/records/`.
- **Re-synced records:** `/data/fret_network_landscape/t4l_records_0M`. **Never `rsync --delete` there:** it keeps
  46 extra files, the full 2013-08-12 Rh101/Rh110 calibration folders that the deposit trims.
  - A peer session (t4l.upload) rebuilds the records. Do not re-sync while it works.
  - Details: [t4l-network-data.md](t4l-network-data.md).
- **Real 5-44:** 7200 s exist. `SEG=k` is the 300 s starting at k/24 of the file list (about 387 k photons). Only
  300 s pieces have been used so far.
- **`peulen.xyz:/mnt/user/Science/Measurements`** is strictly read-only. HBDNA data are never committed.

### Rules (owner)

- Do not invent calibrations: everything must come from photon counts and physics.
- Prototype in PyTorch.
- Always send result figures.
- Explain plainly, without jargon.
- Ask only about substantive design choices.
- When a published method looks bad, reproduce it faithfully before judging it.
- Name files with full absolute paths.
- Commit as tpeulen with no AI attribution, and do not push.
- The side line (cheap MFD diode excitation) was confidential. On 2026-12-10 the owner released it for paper 2; it is in
  [excitation-encoding-frequency-domain.md](excitation-encoding-frequency-domain.md). The patent check is still needed
  before any manuscript, and imp.bff must not be pushed past that commit before the filing decision.

## 3. The model (184): Markov-modulated Poisson process, photon by photon

### State space and photons

- **Hidden state:** dark, or (brightness level l of L) × (slot q). The slots are J conformations, then donor-only,
  then the red-only slot, then optionally X.
- **Brightness levels:** they stand in for diffusion through the focus (a birth–death chain). Brightness of level l is
  Bmax·2^(−l·LSTEP).
- **Why L = 12:** 12 levels instead of 8 gave +1117 nats on the twin with the same physics, because 8 levels cut off
  the dim edge of the focus.
  - 16 finer levels added only 5 nats.
  - Whether discrete levels suffice in general is open: see [volume-models.md](volume-models.md).
- **Photon symbol:** colour × TAC gate (`GATES`) plus the log gap to the previous photon (`DTBINS`).
- **Fit:** an exact likelihood of the whole stream, with no burst search. Adam warm-up, then L-BFGS on XPU, fp64.

### Conformations

- **`NCONF=2`:** R1 and R2 exchanging with k12 and k21. Distance Gaussian with width σ, R0 52 Å.
- **`NCONF=0`:** an open grid of states. Each grid state has its own share and leaving rate.

### Parts (`PARTS` letters)

Each part was checked: the old likelihood is reproduced exactly, and autograd matches finite differences (`CHECK=`).

| Letter | What it adds |
|---|---|
| D | donor decay with the ensemble donor-only exponentials (`DONOR=tau:x,...`), each quenched by the same FRET rate |
| A | two acceptor lifetimes |
| S | amounts per state |
| B | rotation |
| I | response free only within the 183 posterior (water + dye counts), plus a shift per colour. A free ns tail in the red response makes false short distances (ucfret lesson), so the response stays tied to the water data. |
| G | background per detector: scatter (water response) + fluorescence + constant, shapes from the buffer counts, amounts per colour fitted in the sample |
| H | afterpulses from the 187 kernels, exact in the likelihood (a known intensity from the recorded photons). Needs `HIST=1` in prep and fit, which also removes the red detectors' timing shift photon by photon. Real data only. |
| M | haze: light of many distant molecules, a constant rate with the species' decays |
| V | own diffusion speed (dv) and brightness (br) for donor-only and the red-only slot |
| P | bleaching ∝ level brightness (FRET → donor-only → gone; red-only → gone); stationary state solved |
| Y | the red-only slot is FRET at its own distance rx, plus direct excitation. **The model for non-PIE data:** without PIE, acceptor-only molecules are not identifiable. |
| X | an extra static FRET slot next to donor-only and acceptor-only. For PIE data. Degenerate on non-PIE twins. |
| K | acceptor blinking: state = conformation × acceptor (on, dark), with off/on rates (bk). Two states only. Added 2026-12-10. |

### Other switches

- `XT=1`: fit crosstalk.
- `DIRECT=1`: direct acceptor excitation.
- `FREE_TD`, `TAUD0`: donor lifetime fixed or free.
- `INIT=<json>` with `KEEPCONF=1`: start from a finished fit.
- `TAG`: output name suffix.
- `STATES=file.npz` (with `GATES=128`): photons sorted per hidden state by the posterior, for figure 186.
- `TIME=1`: time one likelihood evaluation.
- `CHECK=i`: gradient check from parameter i.
- `LSTEP`: brightness step between levels.

### Output and acceptance

- **Output:** a JSON line at the end of the log and in `results/2026_12_08_184_*.json`. It contains nll, R, short
  share, rates, species, extras, decay_chi2, and for `NCONF=0` the shares `pi` and rates `k_per_ms`.
- **Accepted when both checks pass:**
  1. `decay_chi2` (all photons vs the model's average mixture) ≈ 1 in green and red.
  2. The per-state check (figure 186): every state's green, red, red share and decays match the model.

## 4. What was learned (with the evidence)

### 4.1 Rules for reading states (owner corrections)

- **Name a state by its own photons, not by its model slot.** Read green/red counts, red share, brightness and timing.
  - Use descriptive names, e.g. "slot 4, red share 0.94", and list the candidates.
  - Failure that taught this: the "acceptor-only" slot of real 5-44 had red share 0.935 and a prompt green excess. Its
    green/red ratio was never computed before naming it.
- **Without PIE, acceptor-only molecules are invisible** (only weak direct excitation), so their slot is not
  identified. Use Y.
- **Distances need slack without a fixed scale.**
  - The absolute scale trades against red detection (s_red), direct excitation and R0.
  - Twin with Y: 38.3/21.9 Å is the truth 42.3/25.1 Å (ratio 1.75 vs 1.69); share 0.187 and rates 0.80/3.48 per ms
    were right.
  - Compare ratios, shares and rates before calling a check failed.
- **Kinetic scheme (Sanabria et al. 2020):** C1⇋C2 fast (115/134 per ms), C2⇋C3 slow (1.70/3.58 per ms).
  - Relaxation times 4 µs / 230 µs; fractions 0.44/0.38/0.18.
  - C12⇋C3 runs at ≈ 0.79/3.58 per ms.
- **Twin truth for 5-44:**
  - C1/C2/C3 at 42.3/42.3/25.1 Å; σ 6 Å, redrawn per photon; R0 52 Å
  - τD0 4.0 ns, τA 1.2 ns; s_red 0.2475 (from the real red share)
  - NMOL 4, 300 s
  - PIE twin species 0.7/0.2/0.1

### 4.2 Information and the hierarchy (174–182; twins)

- **Information content:** lossless coding is shot-noise bound (22.1 vs floor 21.8 bits/photon). The information is
  0.18–0.35 bits/photon.
  - About 85% is the passage through the focus; about 15% is the conformation.
  - Details: [photon-information-and-coding.md](photon-information-and-coding.md).
- **Speed:** Gopich-type fits are about 10³–10⁴ times cheaper per photon than BNP-FCS. The all-photon Gopich fit
  (179 → 184) superseded the BNP/hierarchy route for physics ([bnp-confocal.md](bnp-confocal.md)).

**Where the short state was lost** (176–178):
- **Summed species decays lose it:** E 0.99 and τDA inside the IRF; only 0.7 nats.
- **The burst threshold** drops 42% of FRET photons but is a minor loss.
- **Colour windows + green decay** (177, 5.6 kB) give 27.1 Å, 13%, rates 2–3× too low.
- **All photons, no burst search** (179) recover it: 26.6 ± 0.6 Å, 0.185, 0.82/3.62 per ms.
- **Lesson:** the kinetics level must read the photon sequence, not species sums.
- **Generic HMM codecs fail by construction.** They cannot represent diffusion through the focus, so FCS fails on all
  pairs (Δ/σ 5–21). Do not retry them as physics carriers.

**Physics vs bits, twin 5-44** (181/182; truth 25.1/42.3 Å, 0.18, 0.79/3.58):

| Code | Result |
|---|---|
| raw | 25.4/42.2 Å, 0.186, 0.82/3.59 |
| transparent codec (27 → 20.8 bits) | unchanged |
| 4 gates × 15 log gap bins (5.8 bits/photon, order-0 entropy, no file written) | 25.4/42.1 Å, 0.185, 0.76/3.35; keeps 90% of the second state's gain |
| colour only | rates and share fine, distances ±7 Å |
| padded bursts (5.1–5.8 bits) | distances 1.5–3 Å short, share 0.22–0.24 |
| HMM with 16 states (0.52 bits) | degraded: 28.9/41.9 Å, 0.227, 1.11/3.79 |
| variational HMM, burst sums, bursts + BNP-FCS | lost |

**Other pairs** (twins, two states, full vs 5.8 bits; 185):
- **Same physics in five pairs:** 5-44, 19-86, 44-150, 55-119 and 69-86 give the same physics at full and 5.8 bits.
  - e.g. 19-86: 51.0/31.9 Å (truth 51.0/32.3).
  - C3 0.18–0.20.
- **60-132:** shows the fast C1⇋C2 exchange instead (38.1/48.2 Å, 104/114 per ms).
- **8-132:** needs open states; 2–3 Å off at 5.8 bits.
- **70-119:** fails (19.9/27.0 Å, σ 13); the two-state model is wrong there.

**Two molecules at once:** in PIE twins, a spurious 72 Å state falls from 1.14% to 0.21% at 1/5 concentration
(`CODEC=dil5`).

### 4.3 Real data needs a real instrument and photophysics model (183, 184, 187; real 5-44)

**Instrument**

- **Response:** one spline per detector from water plus dye files (deviance/bin 0.94–1.10). Red detectors peak
  2.01–2.30 ns; they must be aligned photon by photon before summing to colours.
- **Water IRF dark counts:** 2/3 of the red water-IRF counts are dark-count baseline. Subtracting it in prep gave
  +20,000 nats and removed σ 0.1 Å, τD 2.7 and τA 0.53 ns.
- **Background must be modelled (G).** The raw 60 s buffer histogram put its noise into every model decay (chi²/bin
  4.5–6).
  - **Every real-data fit of 181/184 before part G is void.** That includes the 181 "no-FRET 118 Å" state, q201,
    q204 and q208; do not reuse those JSONs.
  - Twins simulated with that histogram could not show the problem.
- **Reference dyes:** the "Rh101" reference file is not a single-lifetime dye (more green than red counts).
  - Fit it with two exponentials and bounded rotation: Rh110 4.06/1.46 ns, ρ 0.11 ns; "Rh101" 3.47/0.91 ns,
    ρ 0.23 ns.
- **Possible polarisation-label swap for 5-44, unconfirmed:**
  - Channels 1, 3, 5, 7 see about 2× the water scatter.
  - The rotation of both dyes has the sign of "1, 3, 5, 7 parallel" (2.5 sd each).
- **Donor-only decay:** needs 3 exponentials (deviance/bin 5.99 / 1.23 / 1.02 for 1 / 2 / 3).

**Detector artifacts (187)**

- **Method:** each detector against its twin detector (0-4, 1-5, 2-6, 3-7) at the same lag, so the molecules are the
  same.
- **Afterpulses:** 0.1–0.7% of photons within 10 µs, flat in TAC; +2684 nats.
- **Timing shift:** red detectors 2, 3 and 7 fire about 250 ps early 1–5 µs after their own photon, about 100 ps early
  at 15 µs, and the shift is gone by 0.3 ms. Detector 6 differs. Green detectors shift less than 20 ps. 184 models the
  kernel up to −300 ps.
- **Dead time:** 80 ns, not modelled.
- **The same kernel** appears in the Rh101, DNA and protein files.

**Molecules**

- **Haze (M):** +276 nats. It removed the red misfit between molecules (2.92 → 0.68).
  - First wrong explanation: the dim edge of the focus. 12 levels gave +207 nats but did not fix the misfit.
- **Donor-only molecules give 12–18% fewer photons per visit,** so V + P are needed (+212 nats).
  - First wrong explanation: sampling of few molecules. But the misfit appeared in all seven pieces.
  - Donor-only diffuses 1.8–3.4× faster (free dye?).
  - Donor-only bleaching is about 1500 per s at the centre; FRET → donor-only 22 per s.
  - The acceptor-only share falls from 0.058 to 0.042 over the measurement.
- **Acceptance numbers, seven 300 s pieces with V + P:** decay chi² 1.15–1.28 (green) and 0.97–1.24 (red), was
  1.8–2.7 / 1.5–2.0. Haze 31–55 / 3–6 / 29–39 per s.
- **What V + P cost:** the main distance moves 40.9 → 39.7 Å, more than the fit error. Its spread between pieces grows
  from 0.33 to 0.8 Å.

**Real 5-44 physics** (two states + V P Y)

- **Main state:** 40.6 Å (39.5–41.7).
- **Slow no-transfer state:** about 20%, 0.02–0.03 per ms out and 0.07–0.16 back. Read as a dark/blinking acceptor.
- **Red-only slot** ("slot 4/5, red share 0.89", ~4–5%, static during a passage, rx 26–28 Å). This is not proven to
  be a molecule species:
  - **Evidence:**
    - red share 0.89 = model 0.888
    - prompt green excess (216 seen vs 114 expected; centroid 0.36 ns after the red peak)
    - brightness 0.32 vs direct excitation 0.047 → E ≈ 0.99
  - **Candidates:** very high FRET (favoured), or a red contaminant excited at 485 nm. PIE would decide.
- **Per-state check passes;** the extra-slot fit's figure is `results/2026_12_09_186_states_extra_slot.png`.
- **No C3 at 25 Å** (q222): a fit started at 25 Å returns the 40 Å + ~105 Å solution. But see §4.5: a C3 at 33 Å would
  be hidden.

### 4.4 Compression on real data (q220, figure 190)

Pieces 0/8/16, two states + Y, without H.

**What "bits/photon" means here:** `symbol_bits` (184:229) is the order-0 entropy of the symbols the likelihood reads
(colour × TAC gate, plus the log-gap bin). No compressed file was written and no decoder exists. All 9 q220 fits are
also unconverged (hess_min < 0, max_grad 1.3–25; see §4.7). Read the table as "the fit needs only this much
information per photon", not as a codec result, until it is refitted and a real encoder/decoder exists
([paper-photon-compression.md](paper-photon-compression.md) §2).

| Bits/photon (gates × gap bins) | Main distance | s_red | Decay chi² | Open states |
|---|---|---|---|---|
| 13.0 (32 × 400) | 39.7–41.8 Å | 0.46–0.59 | as full | stable |
| 8.15 (8 × 50) | 39.8–41.0 Å | 0.46–0.55 | as full | as full |
| 5.6 (4 × 15) | 40.1–41.1 Å | 0.43–0.49 | 10–13, not meaningful with 4 gates | unstable (acceptor-only 0.24–0.38, rx 40 Å) |

- **No-transfer share:** 0.22–0.32 across all levels (0.27 at 5.6 bits in every piece).
- **Rates:** out 0.022–0.031 per ms. The return rate drifts down about 20% at 5.6 bits.
- **Pieces vary more than compression changes the result.** s_red falls with compression (scale slack).
- **Afterpulses:** compressed photons have no afterpulse term yet. Piece 16 needs one: decay chi² 2.28/1.66 without H
  vs 1.23 with.
- **One failed uncertainty estimate:** piece 0, 8 × 50, R_sd 5.7 Å.

### 4.5 Twins: the test must contain the physics

- **The old twin (162) cannot judge photophysics parts.** It has only double-labelled molecules, no bleaching, no
  direct excitation and a single-exponential donor.
  - The model's spare slots soak up its brightness-profile mismatch (q221). Their per-state red shares are 0.48–0.60,
    copies of the FRET molecules.
  - X on that twin gives s_red 0.02, σ 12 Å and 38/14 Å.
- **Challenge twins (189)** put in every effect seen in the real fits:
  - three donor components
  - a donor-only pool (9%, 2.8× faster diffusion, brightness 0.85)
  - acceptor-only 10%
  - direct excitation 0.02
  - crosstalk 0.01
  - bleaching (acceptor 50 per s, donor 10 per s at the focus peak)
  - acceptor blinking (0.025/0.09 per ms)
  - a static species (26.5 Å, 5%)
- **Truth:** `results/2026_12_09_189_twins.json`; each photon's state goes to `/tmp`.

**Results** (184, same settings for every twin; figure 191; scale slack small, s_red 0.22–0.34 vs truth 0.24–0.31):

| Twin | Content | Two-state result | Verdict |
|---|---|---|---|
| c0 | ideal | 43.1/26.0 Å, 0.18, 0.80/3.58 | pass |
| c1 | + species, direct excitation, crosstalk | 41.9/25.1, 0.19, 0.85/3.66 | pass |
| c2 | + bleaching, blinking | 42.8/26.0, 0.19, 0.84/3.48; blinking goes to the donor-only slot (0.32) | pass |
| c3 | + static 26.5 Å | 42.2/24.8, 0.19, 0.78/3.38; static found at 25.8 Å | pass |
| c3, seed 2 | replicate | 42.0/25.8, 0.20, 0.78/3.15 | pass |
| c4 | c3 + PIE (X) | 41.9/25.0, 0.21, 0.92/3.52; static 25.0 Å; acceptor-only 0.079 (truth 0.10) | pass |
| c5 (+ seed 2) | c3 without C3 | 42.5 Å + ~110 Å no transfer, 0.26, 0.05/0.14; static 27.1 Å | pass, nothing invented. **The real 5-44 pattern.** |
| c6 | C3 share 0.055 | 26.2 Å, share 0.070, 0.18/2.42 | found; back rate ~30% low |
| c7 | C3 at 33 Å, 0.18 | 40 Å + ~100 Å | **missed** |
| c8 | C3 at 33 Å, 0.055 | missed | **missed** |

- **Why c7/c8 fail:** with two exchanging states, the dark acceptor takes the second state and hides C3. Part K is the
  fix (q226).
- **Open number of states** (q225; leaving rates in parentheses):

| Twin | Result |
|---|---|
| c3s2 | 24 Å 0.105 (3.9 per ms), share low vs 0.18 |
| c5s2 | no fast short state, nothing invented |
| c7 | 36 Å 0.084 (1.95 per ms): about half of the 33 Å C3 |

  In all three, the static species shows at 30 Å, slow.
- **Meaning for the real data:** "no C3 in real 5-44" holds only for a C3 at about 25 Å, until K is tested.
- **The open-state fit is the weakest part:**
  - c1: decay chi² 1.94/1.41
  - c4 (PIE): σ 9.4 Å, s_red 0.15

### 4.5b Part K (acceptor blinking) on the twins: fails (q226, 2026-12-10)

PARTS=DASBIMVPYK, NCONF=2, R2 start 30 Å.

| Twin | Truth for the second state | Found (Å) | short share | dark share | blink off/on per ms | hess_min | max_grad |
|---|---|---|---|---|---|---|---|
| c3 | C3 at 25.1 Å | 43.0 / 25.9 | 0.21 | 0.30 | 0.049 / 0.114 | −0.56 | 1.8 |
| c5 | **no C3** | 42.5 / **26.6** | 0.06 | 0.28 | 0.048 / 0.124 | −0.19 | 4.5 |
| c7 | C3 at 33 Å | 40.5 / 26.1 | 0.12 | 0.30 | 0.052 / 0.119 | −0.58 | 2.3 |
| c8 | C3 at 33 Å (+ more) | 42.5 / 26.5 | 0.07 | 0.28 | 0.051 / 0.128 | −0.19 | 7.8 |

- **With K, every twin gets a second state at about 26 Å.** That includes c5, which has none (the fit without K found
  nothing there). In c7 and c8 the 33 Å state is not found, and a 26 Å state appears instead.
- **The dark share is about 0.3 in every twin,** whatever the truth. Compare it with the twins' true acceptor dark
  fraction before reading it as physics (189 truth files on home: `/tmp/2026_12_09_189_truth_<pair>_<tag>.npz`).
- **No run converged** (hess_min < 0, max_grad > 1), so the verdict is provisional. With the current fit, however, K
  makes things worse: it invents a state.
- **Next:**
  - the convergence fix (§4.7);
  - refit with K from the converged non-K solution;
  - compare ΔBIC with and without K per twin;
  - check whether the second-state start (R2 = 30) drives the 26 Å.
- **Real 5-44 with K** (PARTS=DASBIGHMVPYK, R2 start 30):

  | Piece | Found (Å) | short share | dark share | blink off/on per ms | hess_min | max_grad |
  |---|---|---|---|---|---|---|
  | 0 | 40.4 / 26.3 | 0.10 | 0.22 | 0.025 / 0.092 | −0.07 | 3.3 |
  | 8 | 45.6 / 40.6 | 0.70 | 0.23 | 0.024 / 0.081 | −0.007 | 2.3 |
  | 16 | 40.6 / 28.9 | 0.11 | 0.23 | 0.023 / 0.076 | −0.40 | 5.8 |

  - Pieces 0 and 16 show a ~10 % state at 26–29 Å, the same pattern K produces on the no-C3 twin c5, so it is not
    evidence for C3. Piece 8 splits the main state instead.
  - The blinking rates are consistent across pieces (off ≈ 0.024, on ≈ 0.08 per ms; dark share ≈ 0.22).
  - None converged; the q227 refits decide.

### 4.6 Traps and lessons

- **Open states with per-state photophysics (S) go wrong.** On the twin they gave 79% "18 Å" with a nearly dark
  acceptor, 900 nats "better". Open-state fits run without S.
- **Exact bin kernel:** photons start uniformly within a TAC bin. Starting them at the bin edge (half a bin, 0.03 ns,
  early) shifted the main distance by 1.1 Å.
- **Starts and optima:**
  - Starts at 25 Å can swap the acceptor lifetimes (same physics, objective 28 worse).
  - Second starts end 37–72 nats apart; fits are not at the global optimum. Only with/without differences are stable.
  - Differences below about 25 nats between open-state fits mean nothing.
- **Likelihood vs decays:**
  - Likelihood and decays can disagree. A short-state grid gained 165–254 nats while the decays fit better without it
    (q213).
  - Likelihood gains from extra slots are not evidence by themselves. X/Y gained 93–210 nats on a twin without such a
    species. Check the per-state photons.
  - `decay_chi2` (average mixture) is the stricter check. The per-state check assigns photons with the same model, so
    it is milder.
- **The Hessian is sometimes not positive** (R_sd 5.7 or 16 Å). Treat those error bars as void.
- **GPU likelihood engineering** (needed before a C++ port):
  - a custom autograd `Chain` (forward–backward that stores only state vectors);
  - expm on the GPU with plain scaling and squaring; `torch.linalg.matrix_exp` backward was wrong for norms
    1e-3…1e4;
  - per-gap-bin and per-symbol sums in fixed-size padded blocks; `index_add_` with repeated indices was slow;
  - result: about 1 s per evaluation for 466 k photons (was 8–10 s), 98–99% GPU;
  - on NaN in the line search, return to the best point; up to 12 L-BFGS rounds;
  - cast uint16 microtimes to int64: an overflow voided the first dilution test.
- **PIE IRF:**
  - `pie_pulses` uses a smoothed (64-bin), baseline-subtracted prominence > 0.35. At 0.02, reflections and
    afterpulsing gave 4 "pulses".
  - `irf_components` keeps each pulse's IRF uncut. More than 50% of the T4L water IRF mass is flat baseline; cutting it
    gave τD0 5.14 ns.
  - The acceptor pulse goes to the red detectors only. The PIE roll uses the period 15625, not 16384.
- **tttrlib H2MM** needs coarse time units (1 µs). At 1 µs, 3 states are not identifiable; use 2.
- **Chunked likelihoods:** each chunk needs a warm-up of 64 uncounted photons.
- **Identical padded dead slots freeze gradients.**
- **Transparency of a codec** is tested with PIT. G(τ) and mean log L are blind to symmetric jitter.
- **tttrlib `Correlator`** with `tttr=` returns x_axis in seconds; with `set_events`, in ticks.

### 4.7 Code review of 184 (2026-12-10): read before trusting any number

Full report: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/reviews/code_pipeline.md` (with the script
classification, C++ and tttrlib branch reviews in the same folder).

- **Most fits have not converged.** Of the 85 two-state 184 result JSONs, 68 have `hess_min < 0` and 71 have
  `max_grad > 1` (median 2.2, max 41). Checked 2026-12-10. Example: `results/2026_12_08_184_twinc7_5-44_c2_30_raw_G32_D400_PDASBIMVPY_L12.json`
  (hess_min −0.41, max_grad 20.4, R_sd 8.7 Å).
  - **Cause:** the stop rule is "a round gains less than 0.1 nat" (184:523), not a gradient criterion.
  - **Error bars:** negative eigenvalues are clamped to 1e-3 (184:563), and the other sd are reported as if valid.
  - **Consequence:** the reported sd and ΔBIC are not trustworthy, and some state differences may move.
  - **Fix before any paper number:** add a gradient/Hessian stop, flag non-converged runs, and refit the cited ones.
- **Twin distances are about 0.7 % high:** 189 uses kF = 1/4.1626 ns (189:96), but 184 uses TREF = 4.0 ns.
- **The chunked likelihood is not exact:** the 512 chunks start without a warm-up (see the trap in 4.6).
- **Provenance is missing from the result JSONs:**
  - not stored: DONOR, XT, HIST, SEG, INIT and the git revision
  - the prep→fit cache in /tmp is not keyed on the 183/187 inputs
  - `results/2026_12_08_183_<pair>_fit.npz` exists only on home
- **Parts change each other without saying so:**
  - Y ignores DIRECT=0.
  - Y takes over the acceptor-only diffusion, brightness, bleaching and haze.
  - K with S gives the dark-acceptor copies their own donor amounts.
  - K with NCONF=1 crashes.
  - H does nothing unless prep ran with HIST=1.
- **Two different baselines, not a contradiction (checked 2026-12-10):**
  - The 183 response fit (no clipping, baseline a fitted constant in the Poisson model) is what the tttrlib page
    describes.
  - 184:144 builds a separate *scatter shape* for the background model: the water histogram minus the median of its
    first 40 TAC bins, clipped at 0.
  - Clipping removes the negative noise only, so the effect should be small. It is untested; check it once in the
    package tests.
- **The fix is built: `2026_12_10_192_converged_fit.py` (2026-12-10).**
  - Same model, prep and parameter order as 184. It reproduces 184's stored nll exactly: twin c3 K, −1520838.9479;
    there |g| = 11.7, so the stored point is not stationary.
  - Cause found: the twin fits hit 184's 12-round cap while still gaining 7 → 1 → 0.4 nat per round.
  - 192 runs L-BFGS until gain < 0.1 nat **and** max|g| < GTOL = 0.05 (cap 60 rounds).
  - Then saddle-free Newton with a finite-difference Hessian over the free parameters, and up to 2 escapes along a
    negative eigenvector.
  - Writes `converged`, `conv` and `provenance` (env, sha256, git rev) into every JSON.
  - Queue `results/q227.sh` continues every cited 184 two-state fit from its stored point (INIT, KEEPCONF=1):
    the K twins, the Y twins c0–c8 with seeds and c4_pie, and real 5-44 (R60, R25, K, compression G32/G8/G4 for
    pieces 0/8/16).
  - Results go to `results/2026_12_10_192_*.json`, logs to `results/q227/`.
- **Package plan (not started):**
  - Record golden nll/gradients from the frozen 184.
  - Build a package `p2p/` (config dataclasses, likelihood core moved verbatim, per-part builders, content-addressed
    prep cache, CLI) with `tests/`.
  - About 7–9 days of work.
  - Leave the numerics (`Chain`, `expm`), the parameter order and the optimiser untouched until the golden test
    passes.

### 4.5c Part K converged: segments agree, the ~26 Å state is still not proven (q227, q228, 2026-12-14)

- **Owner (2026-12-14):** a fitted state near 120 Å is donor-only, i.e. the FRET-inactive species. Without K every real
  5-44 fit puts its second state at 118–132 Å; with K (dark acceptor) it is gone and −lnL is 135–270 lower.
- **Cross-started fits** (`results/q228/run.sh` on home; each 300 s segment started from another segment's solution;
  all converged):

  | Segment | Best start | R (Å) | short share | −lnL gain over the q227 fit |
  |---|---|---|---|---|
  | 0 | own (from 8: same optimum) | 40.4 / 26.1 | 0.10 | – |
  | 8 | from 0 or 16 | 41.5 / 24.8, 41.3 / 26.6 | 0.10 | 43 / 38 |
  | 16 | own (from 8: 41.9 / 34.9, worse by 45) | 40.5 / 28.9 | 0.11 | – |

  The 45.6 / 40.6 Å of segment 8 was a local optimum. Always start each segment from the others' solutions.
- **Caution:** on twin c5, which has no short state, the converged K fit still gives 42.4 / 26.6 Å (share 0.06). The
  ~26 Å state of the real data (share 0.10) is therefore reproducible but not shown to be a conformation.
- **Next:** find what in c5 the 26 Å state absorbs (photons of that state: colour ratio, lifetime, duration).

## 5. Status and next steps (2026-12-10)

**Running:** q226 on home.

- **What it fits:** part K on twins c7, c5, c8, c3 (`PARTS=DASBIMVPYK`), then real 5-44 pieces 0/8/16
  (`PARTS=DASBIGHMVPYK`). Logs are in `results/q226/`.
- **Pass criteria:**
  - c7/c8 find C3 at 33 Å
  - c5 stays without C3
  - c3 keeps C3
- **Then:** on real data, does a C3 appear next to the blinking?

**Plan, in order:**

1. **Read q226.** Decide whether K joins the default parts.
2. **One driver for the automated choice.** It picks parts, PIE/X/Y, number of states (two states / K / open grid),
   using evidence plus automatic per-state photon checks. It then runs unchanged on all challenge twins.
3. **The distance scale.** Fix it from photons (donor-only vs FRET brightness, direct excitation, PIE where present),
   or carry s_red/R0 as a correlated posterior into the representation.
4. **Specify the representation for IMP.bff.** States, p(R) with uncertainty, rates, nuisance photophysics, provenance.
5. **The whole T4L network.** Run the pipeline on all 33 pairs through 183/187/184; compare with the paper's network.
6. **Open items:**
   - a more robust open-state fit
   - afterpulses for compressed photons
   - dead time (80 ns)
   - afterpulses later than 10 µs
   - writing a real compressed file (5.8–8 bits/photon)
   - the physics itself as a codec (~30 numbers)
   - use more than 300 s of the 7200 s
   - check whether the old IRF baseline and buffer background affect older real-data analyses
   - rerun the q190 PIE codec chain with the corrected PIE IRF
   - species-driven decoder (sCCF)
   - model two molecules at once
   - ensemble donor–acceptor decay check
   - real PIE data (MalE/HBDNA PTU, 119)
   - patent check before any manuscript
   - whether 184's 12 discrete brightness levels bias ⟨R⟩ or intensity E against a continuous, chromatic, elongated
     volume truth ([volume-models.md](volume-models.md) §4)
   - the 147 study: bias of colour-only Gopich–Szabo / H2MM with a mismatched volume (designed, never run)
   - the path codec (154) on twins and real data
   - information decomposition per pair on real data (165)
   - the six 0 M records through 161 → 164 ([t4l-network-data.md](t4l-network-data.md))
   - recheck the chunk warm-up bias in runs 128/133/134/143
   - remove `/home/tpeulen/tmp/ptolib_py` from home

## 6. Key figures

All in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/`:

| File | Shows |
|---|---|
| `2026_12_09_188_pieces.png` | seven real pieces |
| `2026_12_09_186_states_extra_slot.png` | real 5-44, photons per state |
| `2026_12_09_186_states_twin_VP.png`, `2026_12_09_186_states_twin_VPX.png` | old twin, spare slots |
| `2026_12_09_190_compressed_physics.png` | real physics vs bits |
| `2026_12_09_191_challenges.png` | the challenge twins |

## See also

- [fret-network.md](fret-network.md): the C++ `FRETNetworkModel`.
- [fret-landscape.md](fret-landscape.md): continuous landscapes from photons.
- The pages in the table at the top.
