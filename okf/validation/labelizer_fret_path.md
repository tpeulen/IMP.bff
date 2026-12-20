# The labelizer FRET path: site volumes, refinement, ranking

*2026-12-20, branch `fret-path-fixes`. Owner decision the same day: "Fix
IMP.bff bugs only" -- labelizer's production refinement is not changed and
does not call this path.*

## What was wrong

A study on the labelizer side (labelizer branch `fret-check`,
`tests/fret_check/fret_check.py` and `analyze.py`; data on home under
`/data/labelizer-staging/fret-check`) compared labelizer's production AV
refinement, IMP.bff's `labelizer_fret_pair_scores` and an FPS-definition
reference on production's own top-300 refinement lists of 10 cases (8 single
state, 2 two-state: 1OMP->1ANF, 4AKE->1AKE), one knob at a time. It found five
problems in IMP.bff's path:

1. **Two-state refinement missing.** `labelizer_pair_scores_two_states`
   ignored `n_refine`; only the single-state screen refined.
2. **The site volume.** `labelizer_get_av_door_name()` was `"core"` in the
   wheel labelizer's image installs: the door that should have taken the
   structure road was installed by `src/imp/` (the connection layer), which
   the pip core does not compile. The core road (`get_av_from_pdb`) made every
   record an obstacle -- crystal waters and all alternate locations -- and
   left the labelled residue's side chain in place. The IMP road was no
   better for this use: `get_av_from_structure` forces the weights to one,
   which turns an AV3 into the AV1 of its smallest radius.
3. **Empty volumes.** A site with no volume fell back to the attachment
   point and the pair was ranked with the volume rows (flagged CBETA).
4. **Glycine** was labelled at its C-alpha.
5. **The absolute lattice.** Where an attachment point falls inside its
   voxel changes with a rigid motion of the structure; anchoring the lattice
   on it halved that noise in the study.

## What changed (one commit each, tests in `test/label/test_labelizer_fret_path.py`, `test_labelizer_fret.py`)

1. The two-state screen refines its top `n_refine` pairs in both
   conformations (`distance`, `distance_2`, score), sharing the single-state
   helpers.
2. `labelizer_site_av(pdb, chain, seq_id, options)` builds every AV site of
   the screen, the same in both builds. Its obstacles are
   `labelling_site_obstacles(records, chain, resseq)`: first model, no
   solvent (ligands and ions stay), one alternate location per atom (highest
   occupancy, first on a tie), the labelled residue stripped beyond CB; IMP's
   radii x `options.radius_scale` (0.84); FPS's allowed sphere 0.5 W
   (`options.allowed_sphere_radius = -1`); the cloud keeps its AV3 weights
   (`get_av`). `PDBAtomRecord` now carries `occupancy` and `insertion_code`.
   The door (`LabelizerAvDoor`, `labelizer_set_av_door`,
   `labelizer_get_av_door_name`, the installer in
   `src/imp/ProbeAccessibleVolumeDecorator.cpp`) is removed.
3. A site without a volume pairs with nothing: left out of a volume screen,
   and a refined top pair with such a site is removed from the result. A
   row's `probe_model` is the model its distance came from.
4. The attachment point is the CB; a glycine or a residue without CB takes
   the ideal CB from N, CA, C (`labelizer_cbeta_position`, as the alpha cone
   and production).
5. `get_av(..., lattice_on_source=False)`: with `True` the obstacles are moved
   by less than a voxel so that the attachment point is a lattice node, and
   the volume is moved back. Default off (the array door is unchanged);
   `LabelizerFRETOptions::lattice_on_source` is on by default.

## Result

Measured with the library itself (a wheel of the branch in labelizer's r52
image; each pair `model_distance(RDAMeanE, 52)` of two `labelizer_site_av`
clouds, exactly what a refined row reports), dye 20.5/4.5/8.1/4.2/1.5, grid
0.8, on the study's pairs. "As is" is fork/dev 0617b52be (the study's
`bff_door`, reproduced to the digit).

| IMP.bff | vs reference: mean ± sd (A) | top-20 overlap (min) | best same | vs production + FPS fixes | rotation noise sd (A) |
|---|---|---|---|---|---|
| as is | +0.32 ± 1.38 | 12.6 (5) | 5/10 | +0.14 ± 1.19 | 1.07 |
| fixed, absolute lattice | +0.12 ± 0.84 | 15.5 (11) | 6/10 | -0.08 ± 0.40 | 0.65 |
| **fixed (default)** | **+0.13 ± 0.80** | **16.6 (15)** | **8/10** | **-0.06 ± 0.29** | **0.38** |
| production + FPS fixes (study) | +0.18 ± 0.67 | 16.6 (15) | 7/10 | -- | -- |
| production as it runs (study) | -1.31 ± 1.34 | 10.8 (6) | 1/10 | -- | -- |

The fixed library equals the study's Python model of the fixes
(`bff_fix_src`, `bff_fix`) to every printed digit. Pooled over both states'
distances; "reference" = FPS definition, 0.4 A grid, 10^6 samples
(`ref`); "rotation noise" = the same config on the structure under the
study's rotation 1.

**The library call** (`labelizer_fret_pair_scores` /
`labelizer_pair_scores_two_states`, `n_refine` 300, the case's label scores)
refines 265-300 rows per case; the two-state cases now refine (1OMP->1ANF 300,
4AKE->1AKE 298; before: 0). Every refined row equals the per-pair distance
above exactly (max difference 0 on 264-299 shared pairs per case). A case
with fewer than 300 refined rows lost the rest to sites without a volume.

Cost: a site's obstacle set now differs per site (its side chain is
stripped), so the whole-structure raster cache no longer serves the next
site: the per-pair stage took ~1.7x as long (1EMA 4.6 s -> 7.8 s for its
~200 sites).

**Production unchanged.** labelizer's own AV path
(`labelizer.accessible_volume` via `FRETScore._calc_single_av`, which calls
`get_av` with its own shift, and `effDistance` via `av_pair_statistics`) on
every residue of 1EMA-324, 1OMP-4 and 1ANF-3, weights off and on, plus
effDistance of each site with its seventh neighbour: SHA-256 of all bytes
identical between the fork/dev wheel and the branch wheel.

Figure (scatter vs reference, vs production + fixes, rotation noise):
`results/fret_path.png` (see Reproduce).

## Reproduce

On home, everything is in `/data/labelizer-staging/fret-path/results`:
`scripts/build_wheel.sh` (a wheel from a `git archive` of the branch, built in
a throwaway labelizer-backend container), `scripts/run.sh` (r52 image, one
wheel installed with `--target` on PYTHONPATH),
`scripts/fret_path_measure.py before before_rot1` (fork/dev wheel) and
`after after_abs after_rot1 after_abs_rot1` (branch wheel) into `runs/`,
`scripts/fret_path_analyze.py` (`tables.md`, `fret_path.png`), and
`scripts/prod_identity.py` (`identity_before.json`, `identity_after.json`).
