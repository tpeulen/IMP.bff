---
okf_version: "0.2"
---

# smFRET photons to physics: the automated pipeline (prototype, December 2026)

**Read this first to continue the work.** State on 2026-12-10. Details per run are in
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/PAPER_NOTES.md` (sections 174 onward). That folder is
gitignored here and has its own local git repository.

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
- **"Physics as a codec":** the bits that remain after compression *are* the physics.

### Consequences for every step

- **No per-pair hand choices.** The data decide the model parts, PIE or not, Y vs X, and the number of states. The
  basis is evidence plus automatic per-state photon checks.
- **The absolute distance scale is needed.** Structure cannot use a scale-free result. The scale must either be fixed
  from photons or carried into the representation as a correlated posterior (§4.3).

## 2. Where things are and how to run

### Code and documents

- **Prototype folder:** `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`. Scripts are date-numbered
  `2026_12_DD_NNN_topic.py`; outputs go to `results/`.
- **Older documents in the folder:** `CONTINUE.md` and `log.md` cover September to November.
- **Main model:** `2026_12_08_184_real_photophysics.py` (§3).
- **Supporting scripts:**

| Script | Purpose |
|---|---|
| 183 | references: response per detector, donor-only decay |
| 187 | detector artifacts |
| 186 | photons per hidden state (figure) |
| 189 | challenge twins |
| 188, 190, 191 | figures |

- **Older twin generator:** `2026_12_02_162_network_twins.py`.

### Compute and environments

- **Compute host:** `ssh home` (48 cores, Intel Arc Pro B60). The repository copy there is
  `/home/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`.
- **Syncing:** copy files with scp. Do not sync with `--delete`.
- **Login shell:** zsh. Use `ssh home 'bash -s' <<'E' ... E` or bash scripts.
- **Two Python environments on home:**
  - torch (fit), XPU, fp64: `/home/tpeulen/venvs/torch-xpu/bin/python`
  - chisurf/tttrlib (prep, twins; no torch): `/home/tpeulen/.cache/rattler/cache/envs/chisurf-18243488331246841628/envs/test/bin/python`
- **Run:** `prep` (chisurf env) writes `/tmp/2026_12_08_184_<SRC>_<PAIR>_<CODEC>[_hist][_sK].npz`; then `fit` (torch env).
- **GPU queues** are tmux scripts `results/qNNN.sh`.
  - Run one GPU job at a time. CPU jobs may run in parallel.
  - Queue the next script before the current one ends; each script waits with
    `while tmux has-session -t "=qPREV"`.
  - Check GPU load: compare `drm-cycles-ccs` with `drm-total-cycles-ccs` in `/proc/PID/fdinfo` over 5 s.
- **Stopping jobs:** `tmux kill-session -t "=NAME"` plus the specific python PIDs, never `pkill -f`.

### Data

- **Real T4L deposit (read-only):** `/home/tpeulen/work/t4l_vm` and `/data/t4l_fcs/root/records`. Never use
  `/data/t4l_fcs/records/`.
- **Pair records:** `results/2026_12_02_161_pairs.json`.
- **Twins:** `/home/tpeulen/data/t4l_zenodo_3376527/twins/<pair>/twin_<name>.ht3`, loaded as `SRC=twin<name>`
  (suffix `_pie` for PIE twins).
- **Real data:** `SRC=real`, `SEG=k` = the 300 s starting at k/24 of the 2 h measurement.

### Rules (owner)

- Do not invent calibrations: everything must come from photon counts and physics.
- Prototype in PyTorch.
- Name files with full absolute paths.
- Commit as tpeulen with no AI attribution, and do not push.
- Raw data and npz files are not committed.
- The side line (cheap MFD diode excitation) is confidential, and a patent check is needed before any manuscript.

## 3. The model (184): Markov-modulated Poisson process, photon by photon

### State space and photons

- **Hidden state:** dark, or (brightness level l of L=12, step 2×) × (species/conformation slot q).
  - The brightness levels stand in for diffusion through the focus (a birth–death chain).
  - Slots: J conformations, then donor-only, then the red-only slot, then optionally X.
- **Photon symbol:** colour × TAC gate (`GATES`, default 32), plus the log gap to the previous photon (`DTBINS`,
  default 400).
- **Fit:** an exact likelihood of the whole stream, with no burst search. Adam warm-up, then L-BFGS on XPU, fp64.

### Conformations

- **`NCONF=2`:** two exchanging states R1 and R2, with k12 and k21. Distance Gaussian with width σ, R0 52 Å.
- **`NCONF=0`:** open number of states on a grid `NPGRID` (e.g. 18,…,66,120 Å; 120 = no transfer). Each grid state
  has its own share and leaving rate.

### Parts (`PARTS` letters)

Each part is switched by a letter in `PARTS`. Every one was checked: the old likelihood is reproduced exactly where it
should be, and autograd matches finite differences (`CHECK=`).

| Letter | What it adds |
|---|---|
| D | donor decay with the exponentials of the ensemble donor-only decay (`DONOR=tau:x,...`; for 5-44: 4.1626:0.7086, 2.7547:0.2244, 0.4836:0.067), each quenched by the same FRET rate |
| A | two acceptor lifetimes |
| S | amounts per state |
| B | rotation |
| I | response free within the 183 posterior (water + dye counts), plus a shift per colour |
| G | background per detector: scatter + fluorescence + constant, amounts fitted in the sample. The raw 60 s buffer histogram was noise in every model decay (chi²/bin 5). |
| H | afterpulses from measured kernels (187), exact in the likelihood. Needs `HIST=1` in prep and fit, which also removes the red detectors' timing shift (up to −300 ps, 1–300 µs after their own photon). Real data only. |
| M | haze: constant light of many distant molecules, with the species' decays |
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
- `STATES=file.npz`: no fit; photons sorted per hidden state by the posterior (feeds figure 186).
- `TIME=1`: time one likelihood evaluation.
- `CHECK=i`: finite-difference gradient check from parameter i.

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
  - Failure that taught this: the "acceptor-only" slot of real 5-44 held very-high-FRET molecules. Red share 0.935,
    prompt green excess, brightness of about full transfer, E ≈ 0.99. It was missed because the green/red ratio was
    never computed.
- **Without PIE, acceptor-only molecules are invisible** (only weak direct excitation), so their slot is not
  identified. Use Y.
- **Distances need slack without a fixed scale.**
  - The absolute scale trades against red detection (s_red), direct excitation and R0.
  - Twin with Y: 38.3/21.9 Å is the truth 42.3/25.1 Å (ratio 1.75 vs 1.69); share 0.187 and rates 0.80/3.48 per ms
    were right.
  - Compare ratios, shares and rates before calling a check failed.
- **Kinetic scheme (Sanabria et al. 2020):** C1⇋C2 fast (115/134 per ms), C2⇋C3 slow (1.70/3.58 per ms).
  - Relaxation times 4 µs / 230 µs; fractions 0.44/0.38/0.18.
  - Because C1⇋C2 is fast, C12⇋C3 runs at ≈0.79/3.58 per ms.

### 4.2 Information and the hierarchy (174–182; twins)

- **Information content:** lossless coding is shot-noise bound (22.1 vs floor 21.8 bits/photon). The information is
  0.18–0.35 bits/photon.
  - About 85% of it is the passage through the focus; about 15% is the conformation.
- **Speed:** Gopich-type (photon-by-photon HMM) fits are about 10³–10⁴ times cheaper per photon than BNP-FCS.
- **Hierarchy:** photons → one streaming pass → per-species pseudo-likelihood → physics.
- **The kinetics level must read the photon sequence, not species sums.** Summed decays lose the short state.
- **The physics survives compression.** Twin 5-44 at 4 TAC gates × 15 log gap bins (5.8 bits/photon, order-0
  entropy, not a written file) gives 25.4/42.1 Å, 0.185, 0.76/3.35 per ms.
  - The same holds on 5 of 8 pairs. 70-119 fails because the two-state model is wrong there.
- **Lost:** colour-only (distances ±7 Å), burst sums and HMM codecs.
- **Two molecules at once** appear as a spurious 72 Å state at about 1% (gone at 1/5 concentration).

### 4.3 Real data needs a real instrument and photophysics model (183, 184, 187; real 5-44)

**Instrument and detectors**

- **Response:** one spline per detector from water plus dye files. Red detectors peak 2.0–2.3 ns later; they must be
  aligned photon by photon.
- **Deposit labels:** parallel and perpendicular look swapped for 5-44 (0,4 / 2,6).
- **Donor-only decay:** needs 3 exponentials.
- **Water IRF:** 2/3 of the red counts are dark-count baseline.
- **Background:** must be modelled (G). The raw buffer histogram made every decay chi² 4.5–6.
  - Twins simulated with that histogram could not show the problem.
- **Afterpulses (H):** 0.1–0.7% of photons within 10 µs; +2684 nats.
- **Timing shift:** red detectors fire about 250 ps early 1–5 µs after their own photon.
- **Dead time:** 80 ns, not modelled.

**Molecules**

- **Haze (M):** +276 nats; removed the red misfit between molecules.
- **Donor-only differs:** it gives 12–18% fewer photons per visit, so V + P are needed (+212 nats; decay chi² 2.3 → 1.15).
  - Donor-only diffuses 1.8–3.4× faster than FRET molecules (free dye?).

**Real 5-44 physics** (seven 300 s pieces, two states + V P Y):

- main state 40.6 Å (39.5–41.7)
- a slow no-transfer state, about 20%, 0.02–0.03 per ms out and 0.07–0.16 back: a dark/blinking acceptor
- static very high FRET at 26–28 Å, about 4–5%, does not exchange during a passage
- donor-only and bleaching as above
- the per-state check passes; the extra-slot fit's figure is `results/2026_12_09_186_states_extra_slot.png`
  ("looks perfect", owner)

**No C3 at 25 Å** (q222): starting the second state at 25 Å returns the same 40 Å + ~105 Å solution.

### 4.4 Compression on real data (q220, figure 190)

| Level | Gates × gap bins | Result |
|---|---|---|
| 13.0 bits/photon | 32 × 400 | full photons |
| 8.15 bits/photon | 8 × 50 | the same physics: distance 39.7–41.8 Å, no-transfer share 0.22–0.32, rates, rx |
| 5.6 bits/photon | 4 × 15 | the return rate drifts by about 20%; decay chi² is not meaningful with 4 gates; the open-state fit becomes unstable |

- **Pieces vary more than compression changes the result.**
- **s_red falls with compression** (scale slack).
- **Compressed photons have no afterpulse term yet.** Piece 16 needs one.

### 4.5 Twins: the test must contain the physics

- **The old twin (162) cannot judge photophysics parts.** It has only double-labelled molecules, no bleaching, no
  direct excitation and a single-exponential donor.
  - The model's spare slots soak up its brightness-profile mismatch (q221).
  - X on that twin gives a red detection efficiency of 0.02, σ 12 Å and 38/14 Å.
- **Challenge twins (189)** put in every effect seen in the real fits:
  - three donor components
  - a donor-only pool (9%, 2.8× faster diffusion)
  - acceptor-only 10%
  - direct excitation 0.02
  - crosstalk 0.01
  - bleaching (acceptor 50 per s, donor 10 per s at the focus peak)
  - acceptor blinking (0.025/0.09 per ms)
  - a static species (26.5 Å, 5%)
  - each photon's true state saved to `/tmp/2026_12_09_189_truth_*.npz`
- **Truth file:** `results/2026_12_09_189_twins.json`.

**Results** (184, same settings for every twin; figure 191):

| Twin | Content | Two-state result | Verdict |
|---|---|---|---|
| c0 | ideal | 43.1/26.0 Å, 0.18, 0.80/3.58 | pass |
| c1 | + species, direct excitation, crosstalk | 41.9/25.1, 0.19, 0.85/3.66 | pass |
| c2 | + bleaching, blinking | 42.8/26.0, 0.19, 0.84/3.48; blinking goes to the donor-only slot | pass |
| c3 | + static 26.5 Å | 42.2/24.8, 0.19; static found at 25.8 Å | pass |
| c3, seed 2 | replicate | 42.0/25.8, 0.20, 0.78/3.15 | pass |
| c4 | c3 + PIE (X) | 41.9/25.0, 0.21; static 25.0 Å; acceptor-only 0.079 | pass |
| c5 | c3 without C3 | 42.5 Å + ~110 Å no transfer, 0.26, 0.05/0.14; static 27.1 Å | pass, nothing invented. **The real 5-44 pattern.** |
| c6 | C3 share 0.055 | 26.2 Å, 0.070 | pass |
| c7 | C3 at 33 Å, 0.18 | 40 Å + ~100 Å: missed | **fail** |
| c8 | C3 at 33 Å, 0.055 | missed | **fail** |

- **Why c7/c8 fail:** with two exchanging states, the dark acceptor takes the second state and hides C3. Part K is the
  fix.
- **Open number of states on c7:** sees only half of it (36 Å, 0.084, 1.95 per ms).
- **Meaning for the real data:** "no C3 in real 5-44" holds only for a C3 at about 25 Å, until K is tested.
- **The open-state fit is the weakest part:**
  - c1: decay chi² 1.94/1.41
  - c4 (PIE): σ 9.4 Å, s_red 0.15
  - starts differ by about 25 nats; differences below that mean nothing

### 4.6 Technical pitfalls

- `torch.linalg.matrix_exp` backward was wrong for batches with norms 1e-3…1e4. Use plain scaling and squaring.
- tttrlib H2MM needs coarse time units (1 µs).
- PIE IRF: the acceptor pulse goes to the red detectors only.
- The Hessian is sometimes not positive (e.g. an R_sd of 5.7 or 16 Å). Treat such error bars as void.
- `decay_chi2` (average mixture) is the stricter check. The per-state posterior check assigns photons with the same
  model, so it is milder.
- Likelihood gains from extra slots are not evidence by themselves. X/Y gained 93–210 nats on a twin without such a
  species. Look at the per-state photons.

## 5. Status and next steps (2026-12-10)

**Running:** q226 on home.

- **What it fits:** part K on twins c7, c5, c8, c3, then real 5-44 pieces 0/8/16 (`PARTS=DASBIGHMVPYK`). Logs are in
  `results/q226/`.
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
5. **The whole T4L network.** Run the pipeline on all 33 pairs; compare with the paper's network.
6. **Open items:**
   - a more robust open-state fit
   - an afterpulse term for compressed photons
   - dead time
   - afterpulses later than 10 µs
   - writing a real compressed file (about 5.8–8 bits/photon)
   - ensemble donor–acceptor decay check
   - patent check before any manuscript

## 6. Key figures

All in `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/`:

| File | Shows |
|---|---|
| `2026_12_09_188_pieces.png` | seven real pieces: chi², distance, shares, short-state gain |
| `2026_12_09_186_states_extra_slot.png` | real 5-44, photons per state |
| `2026_12_09_186_states_twin_VP.png`, `2026_12_09_186_states_twin_VPX.png` | old twin, spare slots |
| `2026_12_09_190_compressed_physics.png` | real physics vs bits per photon |
| `2026_12_09_191_challenges.png` | the pipeline on the challenge twins |

## See also

- [fret-network.md](fret-network.md): the C++ `FRETNetworkModel` and the earlier prototype line (items 1–8).
- [fret-landscape.md](fret-landscape.md): continuous landscapes from photons.
