---
okf_version: "0.2"
---

# Photon-by-photon FRET needs a real volume model (prototype, November–December 2026)

**Key finding (owner, 2026-11-30: "write this down, this is important in practice, the gopich fails. needs real
volume model").** If a photon-by-photon likelihood does not model diffusion through the real confocal focus, the
volume does not show up as a bad fit. The fit turns it into wrong physics: distances off by several Å and relaxation
times off by up to 100×, while the likelihood still improves.

Evidence: runs 135, 144, 153 and 155 of the local prototype
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/` (gitignored here; own git repository; details in its
`PAPER_NOTES.md`, sections "KEY FINDING", 135/144, 153, 155). Figure:
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/results/2026_11_30_135_volume_finding.png`.

## 1. Why: the Gopich–Szabo conditions

Gopich & Szabo (J. Phys. Chem. B 111, 12925, 2007): the colour pattern given the photon times is free of the volume
only if
- **(I)** the FRET efficiency does not depend on the position in the focus, and
- **(II)** the photon count does not depend on the conformation.

Real optics break (I): chromatic detection volumes, pinhole, PSF shape. Quenching and γ ≠ 1 break (II). Then the
volume enters every photon-by-photon likelihood. That includes colour-only ones (Gopich–Szabo MLE, H2MM) and ours
(times + colours + microtimes).

burstML (Gopich, Kim & Chung, J. Chem. Phys. 159(2), 2023; tttrlib `BurstML`) goes in the right direction: a radial
lattice, a Gaussian profile, and the burst-selection rule inside the likelihood. Its own operator is a spherical
Gaussian (w0 = z0), however. It has no non-Gaussian and no per-channel (chromatic) detection volumes. (It is not by
Hoffmann et al.; that paper is RASP. tttrlib's header was corrected on 2026-11-30.)

## 2. The evidence: a 3-level brightness chain on real foci (runs 135, 144; 2026-11-30)

**Run 135 setup.** tttrlib `SimEngine` streams: molecules diffuse through gaussian3d and Gaussian–Lorentzian foci,
optionally with an acceptor detection volume 1.3× wider than the donor's (chromatic). The colour and lifetime
physics are exactly the model's. Fits use the prototype's 3-level brightness chain.

| Stream | true network | generic HMM n8 | physics refit | ⟨R⟩ bias of the refit |
|---|---|---|---|---|
| 3-level chain (control) | 4.7640 | 4.7640 | 4.7640 | ≤ 0.2 Å |
| gaussian3d | 4.9653 | 4.8379 | 4.8658 | up to +1.2 Å |
| Gaussian–Lorentzian | 5.2160 | 4.9141 | 4.9415 | up to +3.0 Å |
| gaussian3d, acceptor volume 1.3× | 5.0016 | 4.8396 | 4.8915 | −1.4 to −5.7 Å |
| GL, acceptor volume 1.3× | 5.0874 | 4.8674 | 4.9159 | −2.6 to −5.0 Å |

(bits/photon on the test stream)

- The volume carries 0.03–0.05 bits/photon that the 3-level physics cannot express. On millions of photons that is
  1e5–4e5 bits.
- The refit absorbs it into wrong distances and relaxation times wrong by up to 100×.
- Chromatic detection (condition I broken) biases ⟨R⟩ the most.

**Run 144** (the whole stream, no burst selection, gaussian3d, 48 gates). Physics plus an absent state equals a
generic HMM n4 (+282 bits), but HMM n8 is better by 0.035 bits/photon (21.9 k bits on 631 k photons): the same
deficit.

## 3. Continuous volume models fix it

### 3.1 Radial-shell diffusion (run 153, 2026-12-01)

- **Truth:** Brownian dynamics of one molecule in a periodic box (dt 1 µs), chromatic Gaussian focus with
  w_A / w_D = 1.25.
- **Model:** 13 numbers (td, w_A, B, concentration phi, E1, E2, τ1, τ2, τ_A, k12, k21, background D/A).
  - 20 radial shells, with edges `concat(linspace(0, 2.2, 15), geomspace(2.2, 3.5, 6)[1:])` in units of w.
  - Reversible birth–death rates D·A / (V·dr), plus a lumped far state.
  - Per-channel effective waists.
- **Fit:** exact ML in torch, chunked with a 64-photon warm-up.

| Case | radial model | 3-level model (21 numbers) |
|---|---|---|
| sphere (κ 1), 90.6 k photons | all physics recovered: td 0.97, w_A 1.25, E 0.249/0.746, τ 2.95/0.997 ns, k 0.54/0.55 (0.5); PIT inside the null; −ln L 10 nats better than the truth parameters | 377 nats worse; microtime PIT fails (0.0065 > 0.0045); **E biased 0.33/0.82** (truth 0.25/0.75); lifetimes right |
| elongated (κ 3), 129 k photons | conformation physics right (E 0.241/0.740, τ 2.99/1.00, k 0.498/0.487); geometry absorbed into td 1.46 and phi 0.28; only PIT lag-1 fails (−0.0084 vs ±0.0056) | 572 nats worse; E biased 0.322/0.818 |

**Lessons:**
- Intensity FRET absorbs the volume error; lifetimes do not.
- A wrong focus geometry leaves its signature in the PIT lag-1 gap correlation.
- Microtime redraw is transparent under both volume models (the lifetime does not depend on position); the pooled
  decay is not (+0.06 to +0.077 bits/photon).

Script: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_12_01_153_continuous_volume.py`
(`CASE=sphere|elongated`).

### 3.2 Cylindrical (ρ, z) grid with free axial ratio κ (run 155, 2026-12-01/02)

- **Grid:** ρ in 11 cells (`concat(linspace(0, 2.0, 9), geomspace(2.0, 3.0, 4)[1:])`) by z ≥ 0 in 10 cells (the
  same form up to 2.5, scaled by κ). Together with the far state that makes 221 states.
- **Rates:** reversible, from faces and volumes.
- **Emission:** the cell average of exp(−2ρ²/w² − 2z²/(κw)²).
- **Parameters:** 14 (the radial set plus κ).
- **Sanity checks:** π stationary to 1e-16; mean brightness within 0.03 % of the analytic value.

| Case | result |
|---|---|
| elongated (κ 3), 129 k photons | **all parameters recovered, geometry included:** κ 3.09, td 0.996, w_A 1.25, E 0.249/0.750, τ 3.00/1.00, k 0.493/0.481. 57 nats better than radial, 630 better than 3-level. PIT lag-1 passes (−0.0046 vs ±0.0056). |
| sphere (κ 1), 91 k photons | conformation physics right (E 0.25/0.747, τ 2.95/0.997, k 0.53/0.54), PIT inside the null; but κ 1.57 and td 0.75 trade off (weakly identified for a round focus); radial 13 nats better (one parameter fewer). |

- **Conclusion:** the (ρ, z) model is the general volume model. κ is identified when the focus is elongated, as in
  confocal practice (κ 3–6).
- **Cost:** about 30× the radial model per likelihood. 7.2 h (elongated) and 4.9 h (sphere) on home at 40 threads.

Script: `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_12_01_155_cylindrical_volume.py`.

## 4. Open questions

- **Is the 184 model's brightness chain adequate?** The automated pipeline
  ([smfret-photons-to-physics.md](smfret-photons-to-physics.md) §3) models diffusion as L = 12 discrete brightness
  levels (step 2×), not as a continuous radial or (ρ, z) volume. Runs 135 and 153 showed that a 3-level chain biases
  intensity E and ⟨R⟩. Twelve levels are far finer, but this has not been tested against a continuous-volume truth
  or a continuous-volume fit.
  Suggested check: fit 184 to a run-155-style elongated, chromatic Brownian-dynamics truth and compare ⟨R⟩, rates
  and PIT lag-1 against the (ρ, z) model.
- **The colour-only Gopich–Szabo / H2MM bias was never measured.** The volume-mismatch study (run 147) was designed
  but never run: home went offline on 2026-11-30 and the study was not resumed. Its script
  `/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/2026_11_30_147_volume_mismatch.py` is untracked and
  untested.
  - **Truth:** E 0.25/0.75, k12 = k21 = 1/ms, peak brightness 100/ms, D 0.01 µm²/ms, dead time 0.5 µs. Bursts end at
    a gap > 0.1 ms and need ≥ 20 photons.
  - **Five volumes,** each with uniform excitation and per-channel detection fields:
    1. sphere w0 = z0 = 0.3 µm, the only exact match to burstML;
    2. 3D Gaussian, z0 1.5 µm;
    3. Gaussian–Lorentzian, zR 0.6 µm;
    4. and 5. the last two with a 1.3× wider acceptor volume.
  - **Fits:** burstML with errors from a numerical Hessian, colour-only Gopich–Szabo, and a proximity-ratio baseline.
  - **Background:** 0 and 1/ms.
- **No C++ yet.** The volume models exist only in the torch prototype. In the stack they belong in tttrlib
  (photons): a stream mode of `BurstML` with per-channel profiles, as planned in
  [counterfactuals.md](counterfactuals.md) §6.2.

## See also

- [smfret-photons-to-physics.md](smfret-photons-to-physics.md): the automated pipeline and its brightness levels.
- [photon-information-and-coding.md](photon-information-and-coding.md): volume information is most of a photon's
  information (§2.2); PIT as the test.
- [bnp-confocal.md](bnp-confocal.md): a continuous-space alternative (Brownian paths in a 3D Gaussian PSF).
- [fret-network.md](fret-network.md) item 2: the earlier brightness-scale fix in the C++ model.
- [t4l-network-data.md](t4l-network-data.md): the twins simulate a cylindrical Gaussian focus with κ.
