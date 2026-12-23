# Labelizer → IMP.bff: what became what

The map from the reference Python package
(`../labelizer-backend/src_labelizer/labelizer/`, 17 modules, ~4.2 kLOC) to the
native port (PRD-120). Read this when you have a line of the reference in front
of you and want the C++ that replaced it, or the reverse.

Conventions: everything ported carries the `labelizer_` / `Labelizer` prefix so the ported
model is distinguishable from the module's own physics. Reference line numbers
are as of the checkout at `../labelizer-backend` on 2026-08-24.

## Public files

The C++ API has four headers, each with a matching source file:
`LabelizerFeatures.h` for structure properties, `LabelizerScore.h` for the
labelability model, `LabelizerFRET.h` for pair scoring and its accessible-volume
provider, and `LabelizerIO.h` for scored containers. Include the header for the
operation you call; the Python API remains flat under `IMP.bff`.

## Module by module

| reference module | lines | became | note |
|---|---|---|---|
| `labelizer.py` | 466 | `labelizer_score_structure`, `imp_bff labelizer` (src/CommandLineLabelizer.cpp) | orchestration; the `Labelizer` class does not survive as a class |
| `labeling_parameter.py` | 267 | `LabelizerTable`, `labelizer_load_table`, `labelizer_lookup`, `labelizer_lookup_key`, `labelizer_parameter_scores` | the base class becomes a table plus a dispatch |
| `labeling_score.py` | 286 | `labelizer_labeling_score`, `LabelizerParameter`, `labelizer_model_paper` | the weighted geometric mean |
| `cysteine_resemblance.py` | 85 | `labelizer_parameter_scores`, tag `cr` | pure lookup |
| `secondary_structure.py` | 158 | **`labelizer_dssp`** + tag `ss` | the DSSP *binary* became C++ |
| `solvent_exposure.py` | 163 | **`labelizer_residue_depth`**, `labelizer_relative_solvent_accessibility`, `labelizer_half_sphere_exposure` + tag `se` | the MSMS *binary* became C++; `labelizer_half_sphere_exposure_cb` is Biopython 1.84's `HSExposureCB` count for count, on arrays from labelizer.org's own reader (its `I_SE*_HSE*` models) |
| `conservation_score.py` | 155 | `labelizer_read_consurf`, `labelizer_read_consurf_records`, **`labelizer_conservation_from_msa`** + tag `cs` | ConSurf import, or computed natively from an alignment (below) |
| `methionin_exclusion.py` | 100 | `labelizer_parameter_scores`, tag `me` | |
| `tryptophan_proximity.py` | 234 | `labelizer_parameter_scores`, tag `tp` | ported *working*; raises in the reference |
| `charge_environment.py` | 351 | `labelizer_parameter_scores`, tag `ce` | ported *working*; raises in the reference |
| `fret_score.py` | 978 | `LabelizerFRET.h` in full; `labelizer_neighbour_mean` for labelizer.org's GEBHARDT pre-screen (`NeighborSearch.search` atom set, float64 index-order mean) | the biggest module |
| `measurement_score.py` | 196 | `LabelizerPairScore`, `labelizer_pair_scores*` | the CSV base class is gone |
| `fluorophore.py` | 218 | **not ported** — `ProbeLibrary.h` already had it | see *Not ported*, below |
| `label_lib_functions.py` | 148 | **not ported** — `ProbeAccessibleVolumeBuilder.h` / `StatesDistance.h` | LabelLib is banned here |
| `pdbhelper.py` | 108 | `labelizer_read_structure` | over `read_pdb_records` |
| `auxiliary_functions.py` | 82 | **not ported** | MSMS binary discovery, plus dead code |
| `config.py` | 147 | `LabelizerOptions`, `LabelizerFRETOptions` | constants become defaults on a struct |
| `__init__.py` | 65 | `labelizer_model_paper`, `labelizer_available_tables` | |

## Function by function, where it is not obvious

| reference | imp.bff |
|---|---|
| `Labelizer.calc_parameter_score()` (`labelizer.py:216`) | `labelizer_parameter_scores` |
| `Labelizer.calc_labeling_score()` (`:246`) | `labelizer_labeling_score` |
| `Labelizer.calc_fret_score()` (`:261`) | `labelizer_fret_pair_scores` / `labelizer_pair_scores_two_states` |
| `FRETScore.calc_measurement_scores(chains_apo, chains_holo)` (`fret_score.py:479`) and the chain filter at `:728` | `LabelizerFRETOptions::donor_chain` / `::acceptor_chain`, plus `::chain_map` for two files that name a chain differently. **Ported 2026-09-07**; it was missing until then, and without it a homodimer cannot be screened at all — see `okf/log.md` 2026-09-07 (1). |
| `Labelizer.zip_files()` (`:423`) | `labelizer_write_pto` — one container, not a zip |
| `LabelingParameter.factory(tag)` (`labeling_parameter.py:56`) | a tag string on `LabelizerParameter`; no class hierarchy |
| `LabelingParameter.calc_score_frequency(v)` (`:184`) | `labelizer_lookup` (numeric) / `labelizer_lookup_key` (categorical) |
| `LabelingParameter._load_logic(m)` (`:198`) | `labelizer_load_table`, cached on name |
| `LabelingParameter._save_pdb/_save_csv` (`:~230`) | **gone** — see *What did not come across* |
| `LabelingScore._labeling_score(...)` (`labeling_score.py:187`) | `labelizer_labeling_score`, weight as repeat count |
| `label_score_model_paper` (`labelizer.py:40`) | `labelizer_model_paper()` |
| `Labelizer.parameter_score_model` (`:72`) | the `table` field of each `LabelizerParameter` |
| `FRETScore.joined_label_score(...)` (`fret_score.py:192`) | `labelizer_joined_label_score` |
| `FRETScore.calc_measurement_score(...)` (`:225`) | `labelizer_pair_score_double` |
| `FRETScore.calc_measurement_score_single(...)` (`:263`) | `labelizer_pair_score_single` |
| the negative control (`:243`) | `labelizer_pair_score_negative_control` — the reference computes and discards it |
| `FRETScore._fret_efficiency(r)` (`:260`) | `IMP::bff::fret_efficiency`, which already existed |
| `FRETScore._get_cb_position(res)` (`:317`) | `labelizer_cbeta_position` |
| `FRETScore._get_gly_cb_vector(...)` (`:293`) | folded into `labelizer_cbeta_position` |
| `FRETScore._calc_simple_mean_position(...)` (`:326`) | `labelizer_alpha_cone_mean_position` |
| `FRETScore._calc_single_av(...)` (`:404`) | `compute_av_from_structure` — the module's own AV |
| `FRETScore._calc_distances_single(...)` (`:641`) | `labelizer_fret_pair_scores`, with the AVs cached per site |
| `FRETScore._calc_heat_map(...)` (`:920`) | `labelizer_cbeta_difference_map` |
| `Fluorophore.calc_foerster_radius(a)` (`fluorophore.py:130`) | `IMP::bff::forster_radius` — already existed, derived not supplied |
| `llf.effDistance(av1, av2, R0, n)` (`label_lib_functions.py:138`) | `model_distance(s1, s2, "RDAMeanE")` |
| `llf.meanAV(av)` (`:122`) | `ProbeAccessibleVolume::get_mean_position` |
| `pdbhelper.remove_hetatoms(model)` (`pdbhelper.py:16`) | the `protein_only` argument of `labelizer_read_structure` |
| `ChargeEnvironment.calc_global_charge()` (`charge_environment.py:160`) | `labelizer_global_charge` — net, positive and negative formal charge. Offered by the reference and consumed by nothing there. Its PQR variant, which reads a partial charge out of the **occupancy** column, is not ported: see the header. |
| `llf.saveXYZ/savePqr/saveAV/loadAV` (`label_lib_functions.py`) | `write_path_map` and `ProbeAccessibleVolume::get_points` / `PathMap::get_xyz_density`, plus IMP.em's map writers — the capability is here and is not a text format of our own |

## Constants

All of `config.py` moved onto two option structs, so a caller sets them rather
than editing a module-level singleton.

| reference | imp.bff |
|---|---|
| `LS_THRESHOLD = 0.5` | `LabelizerFRETOptions::label_score_threshold` |
| `AV_CALC_RADIUS = 20.0` | `LabelizerFRETOptions::alpha_cone_radius` |
| `COLLISION_RADIUS = 1.7` | `LF_COLLISION_RADIUS` (file-local in `LabelizerFRET.cpp`) |
| `GS_PRECISE = 0.8` / `GS_FAST = 1.2` | `LabelizerFRETOptions::grid_resolution` |
| `N_KALININ_PRECISE = 100000` | no equivalent — the AV distance is deterministic quadrature, not Monte Carlo |
| `SPEED = "precise"` | gone; the caller sets the numbers directly |
| `max_bad_aa_distance = 6`, `min_bad_aa_solvent_exposure = 0.4` | `LabelizerOptions::exclusion_distance`, `::exclusion_exposure` |
| `HSE_RADIUS = 13.0` | `LabelizerOptions::hse_radius` |
| `RADII`/`WEIGHTS` (`tp`, `ce`) | file-local in `LabelizerScore.cpp`, at their use site |
| the `IMG_PIXELSIZE` / `ENDCAP_RANGE` / `R_DIST_*` block | **not ported** — dead in the reference, copied in from another project |

## Not ported, and why

* **`fluorophore.py`** — `ProbeLibrary.h` already models a dye and derives
  \(R_0\) from spectra (`forster_radius`). Porting a second one would have
  given the package two descriptions of a dye, which PRD-113 exists to prevent.
  The reference's linker length, width and three radii are *not* dye
  properties: they are AV parameters, and they live on `LabelizerFRETOptions` here and
  on the `AV` decorator in general.
* **`label_lib_functions.py`** — a wrapper over LabelLib, **banned in imp.bff**
  (owner rule, 2026-08-11). Every call has a native counterpart above.
* **`auxiliary_functions.py`** — MSMS binary discovery (there is no MSMS now),
  plus two classes nothing calls that contain a Python-2 bug.
* **`_save_pdb`** — writing a dimensionless score into a PDB B-factor column,
  a field that means "isotropic displacement parameter, in Å²". The container
  replaces it. This is also the mechanism behind the shipped example's
  conservation feedback loop; see `okf/validation/labelizer_ab.md`.
* The six CSV writers, the heat-map JSON writer and `zip_files` — one
  `.mmfdb.pto` replaces all of them.

## Conservation: imported, or computed from an alignment

The reference imports ConSurf's score only and implements one of the six
conservation tables (`N_CS2_Score`). ConSurf itself is a web service: HMMER
against UniRef90, CD-HIT, MAFFT, then Rate4Site `-ib -zn -Mj -bn`, then its
nine-grade binning. Here:

- `labelizer_read_consurf_records` imports **every** field of a `.grades`
  table: score, grade, interval and its grades, MSA data, variety.
- `labelizer_conservation_from_msa` computes the same fields from an
  alignment. It uses `compute_sequence_conservation`, an independent
  implementation of Rate4Site's method whose default is ConSurf's `-bn`
  setting, and `get_consurf_grades`, which bins as ConSurf does. It maps the
  alignment's reference onto every chain that matches it by local alignment.
  `labelizer_score_structure` takes an alignment path (`.fasta`, `.a2m`, ...)
  where it took a ConSurf file.
- All six conservation tables score:
  - `N_CS2` reads the score;
  - `N_CS3` and `N_CS4` read the interval bounds;
  - `I_CS1` reads the grade. Its keys are grades 1..8, so grade 9 reads the
    nearest key, 8;
  - `I_CS5` reads the number of amino acids at the position;
  - `C_CS6` reads whether a cysteine is among them.

  The reference never implemented the last five, so these readings are
  interpretations of the table keys.
- A/B (see `okf/log.md`, 2026-09-28): on ConSurf's own example run (1lk2
  chain A), the native records equal ConSurf's `.grades` in grade, flag and
  variety on all 274 residues, and scores agree to 5e-4. The Labelizer's
  conservation rows are identical through either path.

The alignment itself is still the expensive, external step.

## Behaviour that deliberately differs

| | reference | here |
|---|---|---|
| DSSP | external binary; **fails on macOS** (`secondary_structure.py:126`) | `labelizer_dssp`, native. Reproduces the binary exactly on 1DDB (195/195) |
| residue depth | MSMS binary; **does not execute** (32-bit ppc/i386) | `labelizer_residue_depth`, native. No bias, r = 0.976 vs the reference's output |
| accessible volume | LabelLib | `compute_av_from_structure` |
| AV distance | `ll.meanEfficiency`, 100 000 MC samples | deterministic lattice quadrature |
| AV rebuild cost | inner site rebuilt per outer site (`fret_score.py:653`) | placed once per site |
| a score that was not computed | `-1` (excluded) and `0` (no contribution), in the score column | **absent**, with a `status` saying why |
| a sequence gap | array-indexed turns bridge it silently | `labelizer_dssp` refuses to bridge; see `test_dssp_does_not_infer_a_peptide_bond_across_a_sequence_gap` |
| matching sites across two conformations | by residue number (`fret_score.py:512`), so chains collide on a multimer | by `(chain, seq_id)`, with `LabelizerFRETOptions::chain_map` when the names differ. The reference's behaviour is not selectable: it returns `distance_2 = 0` for every inter-chain pair, which is not a modelling choice but a defect |
| the Cbeta difference map on a multimer | indexed by residue number, every chain on the same row | `labelizer_cbeta_difference_map` takes a `chain` |
| residues with insertion codes (`52`, `52A`, `52B`) | Biopython keys `(hetflag, 52, "A")`, but the residue key `A52` drops the code, so 52A overwrites 52 | three residues, keys `A52`, `A52A`, `A52B` (`labelizer_residue_key(chain, seq_id, insertion_code)`, labelizer.org's keys since 2026-12-20); ConSurf `THR52A:A` and the B-factor PDB read per residue; a numbering-based chain link `52 -> 52A -> 52B -> 53` (`labelizer_residue_follows`); without insertion codes everything is as before; since 2026-12-21 also the rotamer, quencher, probe-position, attachment, FlexFit, docking-reference and command-line paths (okf/log.md 2026-12-21) |
| a β-bulge | (the reference's DSSP joins the ladder) | joined by union-find over bridges; without it sheets fragment into isolated `B` |
| a `G` shorter than three residues | (the reference's DSSP does not emit one) | suppressed — the span must be free, or the residues fall through to `T` |
| output | 6 CSV + 4 PDB + 1 JSON + zip | one `.mmfdb.pto` |

Two arithmetic differences are **selectable, not fixed** — `LabelizerModel`,
defaulting to the published behaviour. See PRD-120.

## labelizer.org's settings (opt-in, 2026-12-21)

labelizer.org computes its parameter scores with `labelizer_parameter_scores`
(its reader builds the `LabelizerStructure`, its writer keeps the CSV/PDB
files). Its settings differ from the published pins and are options, each off
by default so every default output is unchanged:

| option | labelizer.org | default |
|---|---|---|
| `LabelizerOptions::depth` | `LABELIZER_DEPTH_SES`: `labelizer_ses_depth`, `SolventExcludedSurface` with MSMS's united-atom radii, probe 1.5 | `LABELIZER_DEPTH_PROBE` (`labelizer_residue_depth`, the pins') |
| `depth_environment` | true: the `se` surface includes `LabelizerStructure::environment_*` (every HETATM atom but the protein residues, waters included) | true (no environment, no effect) |
| `exclusion_environment` | true since 2026-12-21: the `me` exposure surface includes the environment (until then false: the residues alone) | true |
| `exclusion_waters` | false: the environment's waters are not part of the `me` surface (owner, 2026-12-21) | true |
| `exclusion_residue` | the user's amino acid | `MET` |
| `score_without_ca` | true: `cs`, `cr`, `ss` and the mean-depth `se` score a residue without CA (2Q2E B605) | false (`unresolved`) |
| `secondary_structure` argument | mkdssp 4.6.1's codes, `?` where it has none | `labelizer_dssp` |
| `labelizer_read_consurf(path, blank_unscored)` | true: a blank B-factor is no grade | false (0.0) |

Which HETATM residues are protein residues (owner, 2026-12-21): a modified
residue of the sequence (MSE, CSO, SEP, MLY, PCA, ...) is a labelling site,
scored as its parent amino acid (MSE as MET, also as the excluded residue);
every other HETATM residue is environment. `labelizer_polymer_residues`
decides per residue from the file's records -- the residue's `MODRES` (PDB)
or `_pdbx_struct_mod_residue` (mmCIF) record, else the chain's `SEQRES` or
`_entity_poly_seq` -- and, for a chain the file has no records of (an upload
reduced to its coordinates), from a peptide bond (1.33 +- 0.25 A to a residue
of the chain). The parent is the record's, else
`labelizer_modified_residue_parent`'s table; a residue whose records name
several parents (1EMA's chromophore CRO) has none and stays environment in
labelizer.org. labelizer.org's reader builds the `LabelizerStructure` with
those residues as residues (named as the parent, MSMS radii of their own
name) and the rest as the environment.

labelizer.org's switch "Additional obstacles" (owner, 2026-12-22; on by
default) reaches IMP.bff in three places, each an option that is off by
default:

| option | on (labelizer.org's default) | off | IMP.bff default |
|---|---|---|---|
| `ProbeRotamerSiteOptions::hetatm_obstacles` | `rotamer.site/pair`: every HETATM atom by its file name (`probe_frame_hetatm_names`), so ligands, nucleic acids and MSE are steric obstacles; waters and monatomic ions never (`labelizer_is_ion`) | the same (modified residues are protein either way) | false: the IMP-style reader names every HETATM atom `HET:`, `atom_type` reads `H`, and `ignore_h` masks it -- no HETATM atom was ever an obstacle of the rotamer screen, nor a HETATM site placeable |
| `ProbeRotamerSiteOptions::protein_only` | false | true: `probe_protein_only_frame` keeps the standard amino acids and the modified residues `labelizer_polymer_residues` puts in the polymer with an amino-acid parent (by the file's records; `from_frame` without a file: the peptide bond) | false |
| `LabelizerFRETOptions::alpha_cone_environment` | the browser labelizer: the alpha cone's neighbour centroid counts `LabelizerStructure::environment_xyz` without waters and ions | false | false |
| `LabelizerFRETOptions::obstacle_ions` | false: `labelizer_site_av` drops the monatomic ions from `labelling_site_obstacles` | false | true (FPS's obstacles) |

The accessible volumes need no switch: `labelling_site_obstacles` already
keeps every atom but the solvent, so the caller decides by what the file
holds; `obstacle_ions` drops the ions for `labelizer_site_av`.

**Ions count as waters do** (owner, 2026-12-23: "ions out everywhere").
`labelizer_is_ion(comp_id)` is an explicit list (`labelizer_ion_names`) of
the wwPDB chemical component dictionary's one-atom metal and halide ions:
alkali and alkaline-earth (LI NA K RB CS MG CA SR BA), transition metals and
their other oxidation states (MN MN3 FE FE2 CO 3CO NI 3NI CU CU1 ZN CD HG AG
AU AU3 PT PD IR IR3 OS RU RH RH3 CR V W ZR Y1), post-transition (AL GA IN TL
PB SN), lanthanides (LA CE PR ND SM EU EU3 GD TB DY HO ER TM YB LU), halides
(F CL BR IOD). Polyatomic ions (SO4, PO4, NO3, NH4, OH, CO3, ACT) are
ligands: they are molecules with a shape and occupy a site as a ligand does;
lone non-metal atoms (O, S, SE) are not ions either. Wherever a water is left
out an ion is too: `probe_frame_hetatm_names` (the ion stays IMP-named and
masked), the alpha cone, `labelizer_ses_depth(..., waters=false)` (the `me`
surface with `exclusion_waters` false); where waters count (`se`,
`depth_environment`) ions count too. Found on the way:
`probe_frame_hetatm_names` renamed only atoms IMP names `HET:` (a file name
starting in column 14); a name starting in column 13 (`CL1`, `C10A`, metals)
reads `HET:CL1` and stayed masked -- now renamed too.
Tests: `test/label/test_labelizer_obstacles_switch.py`.

`LabelizerStructure` carries the extras the SES depth reads: `ses_radius`
(per atom; derived from residue and atom name when empty), the environment
(`environment_xyz`, `environment_radius`, `environment_comp_id`) and
`depth_xyz` / `depth_residue` (the points a residue's depth averages over:
every alternate location, as MSMS's `residue_depth` over Biopython's unpacked
list). The probe-sphere kernels never read them. Tests:
`test/label/test_labelizer_ses_options.py`.

## Where a reference defect is reproduced on purpose

| defect | reference | reproduced under |
|---|---|---|
| joined label score uses `prod ** 0.5`, not `prod ** (1/N)` | `fret_score.py:220` | `LABELIZER_MODEL_PUBLISHED` |
| a weight-0 term reading exactly `0.0` zeroes the whole score | `labeling_score.py:166` | `LABELIZER_MODEL_PUBLISHED` |
| the excluded amino acid is always MET whatever is configured | `labelizer.py:233` | no longer: since 2026-12-21 `LabelizerOptions::exclusion_residue` is honoured in every model (default `MET`, so the published numbers stand; labelizer.org honours the user's choice) |

And two that are **fixed unconditionally**, because they make the reference
raise rather than compute: `tp` and `ce` call their base `set_up` without a
table name (`tryptophan_proximity.py:40`, `charge_environment.py:63`), and the
LabelLib guard tests its import the wrong way round (`fret_score.py:121`, moot
here).

## Data

| reference | here |
|---|---|
| `resources/probabilities/*.json` (29 tables) | `data/labelizer/probabilities/` — verbatim, they are the fitted model |
| `resources/fluorophores/*.fluo`, `*.csv` | **all 15 covered.** 13 were already in `data/rotamer_library/R0/probe_library.cif` under vendor spellings with identical QY and ε (both sets descend from the same upstream data); `Atto532` and `Atto643` were imported from Labelizer's own tables by `utility/import_labelizer_dyes.py`. |
| the fluorophore database as a whole | `data/dyes.mmfdb.pto` (`ProbeContainer.h`), in `_mmfdb_optical_property` / `_mmfdb_spectrum` terms. ChiSurf's `spectra.db` is the large one — 2 288 probes in the same schema. |
| `examples/1DDB/*` | `test/input/labelizer/` — the A/B fixtures |
| `tests/test_methionin_exclusion.py` | the golden 3j0e counts, in `test/label/` |
| Supplementary Data 1, sheet "MalE - LS" | `test/input/labelizer/malE_*_reference.csv` — the β-rich A/B, and the only published output the two-state layer can be checked against |

Fixture provenance and the two caveats that go with it are in
[`test/input/labelizer/README.md`](../test/input/labelizer/README.md).
