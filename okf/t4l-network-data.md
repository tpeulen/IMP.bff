---
okf_version: "0.2"
---

# T4 lysozyme FRET-network data and digital twins: how to find, read and simulate them

The test case for the photon work ([smfret-photons-to-physics.md](smfret-photons-to-physics.md),
[photon-information-and-coding.md](photon-information-and-coding.md)): T4 lysozyme measured by a network of 33
donor–acceptor label pairs (Sanabria et al. 2020; Dimura et al. 2020). The data and their twins live on the compute
host `ssh home`. The code is in the local prototype
`/Users/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/` (gitignored here; own git repository). The home copy
of the prototype is `/home/tpeulen/dev/imp.bff/prototypes/fret_network_landscape/`, synced by scp or rsync, not git.

State: 2026-12-02/03 (runs 161–164), with the challenge twins of 2026-12-09 noted at the end.

## 1. Permissions (owner and the t4l.upload session)

- **Use allowed** (owner, 2026-12-02): all data in the upload preparation and all of Zenodo 3376527. The owner is an
  author; the data may be used before the upload. Manuscript use is the owner's decision.
- **Read-only, owned by the t4l.upload session:**
  - `/home/tpeulen/work/t4l_vm`
  - `/data/t4l_fcs/root/records`
- **Never use `/data/t4l_fcs/records/`.**
- **The source archive is strictly read-only:** `peulen.xyz:/mnt/user/Science/Measurements/`.
- Raw data and npz files stay on home and are not committed.

## 2. Primary network data: Zenodo 10.5281/zenodo.3376527

- **Licence:** CC-BY 4.0.
- **Location on home:** `/home/tpeulen/data/t4l_zenodo_3376527/`.
- **Downloaded zips** (md5 verified): `Single_molecule_wildtype.zip` (11.3 GB), `Single_molecule_Functional_variants.zip`
  (4.8 GB), `eTCSPC_wildtype.zip`, `FRET_screening_of_PDB_structures.zip`, `EPR_wildtype.zip`, plus
  `Description_of_uploaded_data.pdf`.
- **Extraction:** `x/` holds `Single_molecule/` (20 GB, 33 pair folders), `eTCSPC/` (ensemble decays: DA, D0, IRFs)
  and `FRET_screening_of_PDB_structures/` (experimental distances, Suppl. Table 2, in
  `Experimental_distances_and_errors.dat`). **Extract with `7z x`;** `unzip` fails on these zip64 archives.
- **Related structures:** PDB 9A08.

### 2.1 Layout of one pair

`/home/tpeulen/data/t4l_zenodo_3376527/x/Single_molecule/<X-Y>/` contains:
- `<X-Y>.yml`
- the DA folder (e.g. `5-44 smd 0M`)
- `IRF` (water)
- `pbs0M` (buffer, background)
- `Rh110` and `Rh101` (g factors)
- `DNA` (relative green/red detection efficiency)

The data files are HydraHarp HT3.

The 33 pairs are 5-44, 5-132, 8-69, 8-86, 8-119, 8-132, 19-69, 19-86, 19-119, 19-132, 22-127, 36-86, 36-132, 44-69,
44-86, 44-119, 44-127, 44-132, 44-150, 55-69, 55-119, 55-132, 55-150, 60-86, 60-119, 60-132, 60-150, 69-86, 69-119,
69-132, 69-150, 70-119 and 70-132. Each has 6–121 M photons at 1–7 kHz over 2,700–36,000 s.

### 2.2 The yml format

Each yml has:
- the sample name;
- **detector groups** as YAML anchors: Green [0, 1, 4, 5], Red [2, 3, 6, 7], Green parallel [0, 4], Green
  perpendicular [1, 5], Red parallel [2, 6], Red perpendicular [3, 7];
- **calibration parameters:** IRF measurement (Water); background per group in kHz (Buffer); relative detection
  efficiencies gG/gR (from DNAmix), gGp/gGs (Rhodamine 110) and gRp/gRs;
- a `Filepath` per dataset.

`2026_12_02_161_t4l_network_data.py` reads it. It does a fuzzy folder match (`Rh` vs `Rhod`) and assigns dataset roles
DA / IRF / buffer / Rh110 / Rh101 / DNA.

### 2.3 Known deposit errors

- **5-44:** the yml sample name says "T4 Lysozyme E55pAcF S44C" (E55, not K5). Its Red background count rate line is
  indented outside the Red block.
- **69-132:** the yml's DA path does not exist. 161 then uses the single folder that is neither a calibration nor
  listed (`DA_note` in the output).
- **5-44 polarisation:** parallel and perpendicular look swapped (0,4 vs 2,6; see
  [smfret-photons-to-physics.md](smfret-photons-to-physics.md) §4.3).

### 2.4 HT3 channel map and resolution

| Group | routing channels |
|---|---|
| green | 0, 1, 4, 5 (parallel 0, 4; perpendicular 1, 5) |
| red | 2, 3, 6, 7 (parallel 2, 6; perpendicular 3, 7) |

- Macrotime resolution 15.62 ns; microtime 1 ps; TAC up to 16384 bins (laser period 15625 bins).
- An HT3 file costs about 60 bits/photon because of overflow records every 16 µs.
- Microtimes can exceed the period. The codec scripts use `period = max(round(mres / ures), micro.max() + 1)`.
- tttrlib: `TTTR(file, "HT3")`.
- To write: `ref[0:0].append_events(macro u64, micro u16, ch i8, et i8, False, 0)` then `.write(path)`, with a
  read-back round-trip check.

### 2.5 Derived files

- `results/2026_12_02_161_pairs.json` (in the prototype folder): per pair, the datasets, calibration values,
  photon counts and durations.
- `/home/tpeulen/data/t4l_zenodo_3376527/derived/<pair>.npz`: per-channel microtime histograms (16384 bins) of DA,
  IRF and buffer.

## 3. The upload-preparation records (second tier)

Inventory from the t4l.upload session (2026-12-02); see also `paper_photon_information/RESEARCH_DESIGN.md` in the
prototype folder.

**The six 0 M single-molecule records:**

| Record | location (read-only) |
|---|---|
| 2012-06-15, 2012-09-11, 2016-02-10, 2016-02-15 | `/data/t4l_fcs/root/records/` |
| 2013-08-12, 2014-01-24 | `/home/tpeulen/work/t4l_vm/data/records/` |

- **Local copy:** `/data/fret_network_landscape/t4l_records_0M/` (22 GB; `t4l-raw-<date>_<setup>` folders plus
  `.deposit.json`).
- 2012-09-11, 2016-02-10 and 2016-02-15 were rebuilt on 2026-12-02 (16:36; README and labels only, HT3 unchanged) and
  re-synced.
- **Not processed yet** through 161 → 164.

**Other tiers** (RESEARCH_DESIGN.md):
- urea series: K60/N132 dense 0–8 M; S44/R119, N55/R119, K19/P86 0–8 M; K60/R119 0, 5, 8 M;
- dye swaps: Alexa488 vs Atto488, reversed labelling, PIE, 2016-02-10;
- donor-only references: R8/N132 2014-01-24, S44/R119 2016-02;
- long fFCS runs.

Raw files: HT3, 485 nm pulsed, PIE on some days.

**Where everything else is** (all read-only):
- **Source archive layout:** `peulen.xyz:/mnt/user/Science/Measurements/Singlem/<setup, e.g. singlem12-3>/<Month>/<DD_topic_initials>/`.
- **Partial mirror on home:** `/data/t4l_fcs/mirror/Singlem/` (1.1 TB), pulled by `/data/t4l_fcs/pull.sh` with
  `/data/t4l_fcs/files-from.txt` and `/data/t4l_fcs/files-from-0715.txt`.
- **Indexes:** `/data/t4l_fcs/day_folders.txt`, `/data/t4l_fcs/fcs_folders.txt`, `/data/t4l_fcs/legacy_inventory.json`,
  `/data/t4l_fcs/protocols_all.json`, `/data/t4l_fcs/protocol_facts.tsv`.
- **Record definitions** (each unit's `source` path relative to the mirror):
  `/home/tpeulen/work/t4l_vm/repo/scripts/records/*.json`.
- **Provenance tools:** `/home/tpeulen/work/t4l_vm/repo/scripts/origins.py` and `crosscheck_origins.py`.
- **Mirror day folders that are in no record:**
  - `singlem12-3/August/31_T4L_Daniel` (K19amb/I150C DA, D0 and pH 2);
  - `singlem13-3/September/02`, `03`, `05` and `06` urea series (K60/N132 and K60/R119, 2–8 M);
  - `singlem14-4/October/20 FCSLSM KH` (LSM acceptor-direct runs, not MFD bursts).
- **Prior state model, for comparison only:** K. Hemmen, dissertation HHU 2016, `/data/t4l_fcs/thesis/hemmen2016.pdf`.

**Calibration convention per day folder:**
- `irf` / `h2o` / `H2O` = IRF;
- `buffer*` = background per condition;
- `rho110` / `Rhod110` (sm / thick) = green G factor and IRF;
- `rho101` = red;
- `DNA` / `DNA mix` = FRET reference.

D0 references are rare separate sample folders (K19amb_I150C_Donly; R8/N132C 2014-01-24; S44/R119C 2016-02-18).

## 4. Reference values for the network

Sanabria et al. 2020:
- three conformers C1 ⇋ C2 ⇋ C3, fractions 0.44 / 0.38 / 0.18, relaxation times 4 µs and 230 µs;
- rate solution with fast C1 ⇋ C2: k12 115, k21 134, k23 1.70, k32 3.58 per ms (an alternative solution has a slow
  C1 ⇋ C2);
- R0 52 Å, td 0.54 ms.

Distances per pair and state come from `Experimental_distances_and_errors.dat`.

## 5. Digital twins: run 162 (2026-12-02)

`2026_12_02_162_network_twins.py` (chisurf/tttrlib env on home) writes one twin HT3 per pair and seed:
`/home/tpeulen/data/t4l_zenodo_3376527/twins/<pair>/twin_<seed>.ht3`, plus
`results/2026_12_02_162_twins.json`.

**What it simulates:**
- Brownian dynamics at dt = 10 µs in a periodic box, through a cylindrical Gaussian focus with axial ratio κ.
- Thinning to candidate photons. The conformation at each candidate photon is drawn exactly via expm(QΔt)
  eigendecomposition (the 3-state network above).
- A distance draw per photon (σ_DA 6 Å) gives E and τ_DA; an acceptor delay.
- An IRF draw per routing channel, from the measured IRF; Poisson background with the measured shapes and rates.

**What comes from the data (`instrument()`, `fcs_fit()`):**
- IRF and background shapes and rates, the channel split, the molecular rate and the red fraction.
- Diffusion time, κ and N, from an FCS fit of the green detector cross-correlation ([0, 1] × [4, 5]) with a g∞ term
  and bunching.

**What was assumed (flagged in the script):** τ_D0 4.0 ns, τ_A 1.2 ns, σ_DA 6 Å, at most 4 molecules (NMOL).

### 5.1 Traps

- **FCS N must be background-corrected:** N_true = N_fit · (S / (S + B))², with S and B from the DA and buffer green
  counts. Without it the twins were far too dilute (8-86 had 2 bursts). With it, bursts match the real data: 1648 vs
  1514, 3163 vs 2882, 2208 vs 2346. 60-132 still has too many (3554 vs 2379). The uncorrected version is kept as
  `results/2026_12_02_162_twins_v1_uncorrected.json`.
- **tttrlib `Correlator` with `tttr=` returns x_axis in seconds**, not ticks. The first FCS fit ran into its bounds
  because of that.
- **Speed:** dt 1 µs with a Python jump-time loop was too slow. 10 µs plus per-photon expm sampling takes ~3 s per
  20 s simulated.
- **The 5-44 FCS fit puts κ at the bound 20** (truth for that twin: td 0.58 ms, N 0.026, peak 61 kHz). κ is not
  identified from dilute FCS.
- **The 162 twins cannot judge photophysics.** They contain only double-labelled molecules, with no donor-only, no
  acceptor-only, no bleaching, no direct excitation and a single-exponential donor. For model parts use the
  challenge twins (run 189, 2026-12-09) described in [smfret-photons-to-physics.md](smfret-photons-to-physics.md)
  §4.5. Those are written next to the 162 twins as `twin_c0` … `twin_c4_pie` (plus `twin_1_pie` / `twin_2_pie`).

### 5.2 Loading in the codec and bench scripts

| Script | what it does |
|---|---|
| 163 `network_codecs.py` | `SRC=real`, `twin1` or `twin2`; `TMAX=300` s. Real data use the first 300 s; 184 uses `SEG=k`. Writes `/home/tpeulen/data/t4l_zenodo_3376527/codec/<src>/<pair>/{raw,transp_<eps>,burstsum}.ht3` and `results/2026_12_02_163_<src>.json`. |
| 164 `import_bench.py` | yardstick: twin2 for twins, the half-split for real data. Writes `results/2026_12_02_164_<src>.json`. |
| 166 / 168 / 170 / 171 | add `hmm_n*`, `hmmvb_n*`, `padburst_*` and `bnpfcs_*` files to the same codec tree. |

The model-based codecs ran on 8 pairs: 5-44, 19-86, 44-150, 55-119, 60-132, 69-86, 70-119, 8-132.

## See also

- [smfret-photons-to-physics.md](smfret-photons-to-physics.md): the pipeline that fits these data (184), challenge
  twins (189), compute and queue rules.
- [photon-information-and-coding.md](photon-information-and-coding.md): codec results on these pairs.
- [volume-models.md](volume-models.md): why the twins use a cylindrical focus.
- [bnp-confocal.md](bnp-confocal.md): BNP-FCS on twin 5-44.
