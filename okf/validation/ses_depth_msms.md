# Residue depth without MSMS: SolventExcludedSurface against MSMS 2.6.1

**Date: 2026-12-20. 53 structures, 46 119 scored residues.** labelizer's
solvent-exposure term (`se`, `N_SE11_MEAN_SURFACE_DIST`) and its methionine
exclusion (`me`) read residue depth from MSMS: the mean, over a residue's
atoms (every altloc), of the distance to the nearest vertex of MSMS's
triangulated solvent-excluded surface (probe 1.5 A, density 1 vertex/A^2,
MSMS united-atom radii; `se` on every atom of model 0 including ligands, ions
and waters, `me` on protein atoms only). `IMP::bff::SolventExcludedSurface`
(`include/structure/SolventExcludedSurface.h`) computes the same quantity
without a triangulation, and this page is what it costs.

## The kernel, in one paragraph

Exact identity: for a point inside the molecule the distance to the SES is
`min |x - c| - r_probe` over the accessible probe centres `c` (the SAS). The
SAS is sampled by Shrake-Rupley (590 golden-spiral points per sphere of
radius `r + r_probe`). Only probe centres the probe reaches from outside are
kept: centres closer than twice the largest sphere's point spacing are joined
into *sheets* when the midpoint between them is free (the two spheres they
sit on tested with the `L^2/8R` dip tolerance, every other sphere strictly),
and a sheet is exterior when one of its centres sees an exterior point of a
flood fill of the free space (0.5 A grid, from the faces of a padded box,
a step taken only when its midpoint is free too). The grid never decides
connectivity, only which side a sheet faces: a pocket with a mouth narrower
than the grid stays exterior through its sheet (test:
`test_a_coarse_grid_does_not_close_a_narrow_mouth`, a 0.55 A neck and a 3 A
grid). Every separate body keeps its own exterior sheet; a body inside a
sealed cavity does not.

Radii: `IMP::bff::msms_atom_radius` is MSMS's typing as Biopython transcribes
it (labelizer's `surface._get_atom_radius`), rule for rule. On the 409 312
atoms of the sample it gives labelizer's radius for **every atom** (0
mismatches).

## Result (labelizer r52 image, wheel from branch ses-depth)

Same structures, residues and labelling-score set-up as the piece-impact
study (`/data/labelizer-staging/piece-impact`, CS if stored, SE, CR, SS;
weight 1, sensitivity medium). Results:
`/data/labelizer-staging/ses-depth/se/*.json` on home; script
`/data/labelizer-staging/ses-depth/scripts/ses_measure.py` (with `run.sh`, `build_wheel.sh`).

| variant | depth bias (A), depth < 4 | depth sd (A), depth < 4 | SE score changed | LS changed | top-10 overlap mean (min) | identical top-10 | Spearman median (min) | crossing LS 0.5 |
|---|---|---|---|---|---|---|---|---|
| **SolventExcludedSurface (C++)** | **+0.001** | **0.057** | **4187/46119 (9.1 %)** | 4000 (8.7 %) | **9.0 (2)** | 20/53 | 0.997 (0.761) | 408 |
| Python prototype (study's `ses`) | -0.005 | 0.081 | 4634/46119 (10.0 %) | 4404 (9.5 %) | 9.0 (2) | 20/53 | 0.996 (0.757) | 483 |
| MSMS at density 3 vs density 1 | -0.037 | 0.032 | 11.6 % (study) | | 9.0 (7) | | | |

(The study's own table divides by 46 906 rows; here residues sharing a
labelizer key -- insertion codes -- count once, as labelizer scores them.
The prototype's 9.9 % there is 10.0 % here.)

* **Protein-only input (`me`)**: depth vs protein-only MSMS bias +0.001 A,
  sd 0.058 A; methionines flipping between buried and exposed at 2.5 A:
  **14/809** (prototype 21/809).
* **The two chains MSMS leaves out** (1PUE chain E, HPO1 chain A, 509
  residues: MSMS measures them against the other body's surface, 12-75 A) get
  their own surface here (both structures report 2-3 exterior sheets). They
  are where the worst top-10 overlaps are (HPO1 2/10, 1PUE 5/10). Without
  them: SE changed 8.3 %, top-10 overlap mean 9.24 (min 5).
* Top-10 overlap distribution: 10/10: 22, 9/10: 22, 8/10: 6, 5/10: 2,
  2/10: 1 -- the same structures and counts as the prototype.
* Exterior test: median one exterior sheet per structure, 4 structures with
  more than one (separate bodies); 2 423 of 10.85 M probe centres unresolved
  (no free grid point near their sheet, counted as cavity).
* The figure: `/data/labelizer-staging/ses-depth/se_depth_scatter.png` (production
  depth vs kernel depth, and the difference histogram against the
  prototype's).

**Reading it.** The kernel differs from MSMS density 1 by less than MSMS
density 1 differs from MSMS density 3 in spread terms that matter for a
binned score (sd 0.057 A against MSMS's own 0.032 A, bias 0.001 A against
MSMS's 0.037 A), and the 9.1 % of SE scores that move are the residues near
a 0.268 A table bin edge. The prototype's left tail (residues read up to
0.6 A too shallow) is gone. Most likely cause, not traced residue by
residue: the prototype's grid ran with the probe shrunk by 0.3 A, which opens
cavities sealed by a gap below ~0.6 A; the sheet test here keeps them closed,
as MSMS does.

Production SE reproduced from the study's stored depths: exact except 3
residues of 2Q2E, 7E9G and 7O7F, where the study stored depths rounded to
1e-4 A and a residue sits on a bin edge (checked: r52's MSMS depths equal the
stored ones to 5e-5 A).

## Timing (home, 48 cores, shared)

| structure | atoms | kernel, 1 thread | kernel, 16 threads | MSMS (study) | Python prototype |
|---|---|---|---|---|---|
| FOLD_FMI_FULL_LENGTH_MODEL_0 (3603 res) | 28 154 | 3.1 s | 2.5 s | 3.0 s | 41.8 s |
| FMI_1TO3069 (3069 res) | 23 995 | 2.7 s | 2.0 s | 5.2 s | 34.5 s |
| 7E9G (2557 res) | 18 816 | 2.0 s | 1.4 s | 4.6 s | 40.4 s |
| 1EMA (221 res) | 1 866 | 0.15 s | 0.09 s | 0.12 s | 3.3 s |

Build plus query, best of three. Median over the sample during the
16-way parallel run: 0.9 s (MSMS 0.6 s). Threads help little: the sheet
union-find and the flood fill are serial; the probe centres and the
distance queries are the parallel part. On the laptop (M-series, 8 threads)
30 561 atoms take 1.2 s.

## Crambin and 1DDB (in the test suite)

* `1crn.xyzr` as MSMS ships it, probe 1.5: per-atom depth vs MSMS density 1
  bias -0.009 A, sd 0.064 A (MSMS density 1 vs 3: sd 0.061 A); at 1500
  points vs MSMS density 3, sd 0.033 A.
* 1DDB-39 against the labelizer reference's own `se` output: **187/195
  bin-exact** (the contact-surface `labelizer_residue_depth`, Bondi radii,
  probe 1.4: 146/195, `labelizer_ab.md`).

## How labelizer calls it

`se` (`solvent_exposure.py`, replacing `get_surface` + `residue_depth`):

```python
import numpy as np
import IMP.bff as bff

model = read_pdb("X", filepath)[0]                    # with hetero residues and water
atoms = [a for chain in model for res in chain for a in res]   # one altloc per atom
xyz = np.array([a.coord for a in atoms], float).ravel()
radii = [bff.msms_atom_radius(a.get_parent().resname, a.name, a.element or "",
                              a.get_parent().id[0])   # " ", "W" or "H_xxx"
         for a in atoms]                              # united column, = _get_atom_radius(a, "united")
surface = bff.SolventExcludedSurface(xyz, radii, 1.5, 590)   # exterior only, grid 0.5 A

# residue depth = mean over every altloc of the residue's atoms
residues = [...]                                      # the residues to score
query = [a for r in residues for a in r.get_unpacked_list()]
group = [i for i, r in enumerate(residues) for _ in r.get_unpacked_list()]
depth = surface.get_mean_distances(
    np.array([a.coord for a in query], float).ravel(), group)
se_value = min(depth[i], 4.0)                         # unchanged from here on
```

`me` (`methionin_exclusion.py`): the same, with the atoms of `self.model` (the
protein-only model it already uses for MSMS) instead of the full model, and
the MET residues as the groups; `se_value = 1 / max(depth, 1e-10)` as before.

## Limits

* A sampled surface: depths are upper bounds, within some 0.01-0.05 A at
  590 points; raise `n_sphere_points` for more.
* A cavity sealed by a gap thinner than the link tolerance (~0.05 A) or than
  half a grid step counts as open; a sheet with no free grid point near it
  (a void smaller than the grid) counts as a cavity and is reported.
* For points outside the molecule the value is not a distance (negative
  inside any accessible probe).
