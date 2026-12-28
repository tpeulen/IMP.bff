---
title: Global two-colour PDA (PDAHistogram, pda_global)
---

# Global two-colour PDA

Photon distribution analysis (PDA) as a factor graph, so many smFRET datasets
of one protein share one representation of its structural states and the
model search decides how many states there are.

## The node: `PDAHistogram` (`include/fret/PDAHistogram.h`)

The PDA counterpart of `FRETSpectrumNode`. Input: a distance distribution
(interleaved `(p, r)`, from `GaussianDistances` or any distance producer),
R0, a donor-only fraction, Poisson backgrounds per window, and ChiSurf's
detection/excitation terms (`gG gR cGD cGA cRD cRA QYD QYA ExDG ExAG`).
Measurements: `photon_numbers` = P(N) (sets Nmax), optional `data` (its total
scales the model). Output: TTTRLib's S1S2 matrix (`projection: "s1s2"`) or its
1D projection binned exactly as `Pda::get_1dhistogram` bins it
(`ch1_fraction` = ChiSurf's default `S1/(S0+S1)` axis, `ch2_fraction`,
`ch2_over_ch1`).

- The arithmetic is ChiSurf's `Pda2cGaussianDistanceModel._update_model`
  (species = donor-only + one channel-1 probability per distance) fed to
  TTTRLib's `Pda` engine, so the two engines see the same input. Pinned:
  `test/test_pda_histogram.py` (node vs `tttrlib.Pda` on ChiSurf's spectrum,
  S1S2 to 1e-12, 1D histogram to 1e-10) and ChiSurf's
  `test/core/test_global_pda.py` (node vs the ChiSurf model object).
- Accurate-FRET factors: `gR = γ`, `cRD = α/γ`, `ExAG = δβ`, the rest 1 (`cGA`
  0) -- burstwise.py's `apply_accurate_corrections` convention.
- Gated on `IMP_BFF_HAS_TTTRLIB` like `PhotonExperiment`; without TTTRLib it
  refuses to evaluate (`PDAHistogram.get_available()`).

## The family: `pda_global` (`data/model_search/pda_global.json`)

Datasets repeat over two scalars, `n_constructs` × `n_conditions`; slot
`pda_c_k` is the fit histogram (counts, Poisson deviance by `FitChiSquared`'s
dataset path), `pn_c_k` its P(N). Only `pda_0_0`/`pn_0_0` are required; an
unmeasured combination stays unbound and its nodes, joint member, free entries
and `ess` term drop out (`when_bound`, `<slot>_size` = 0).

| parameter | owner | free |
|---|---|---|
| `R.c.s` | construct × state | yes |
| `sigma.c` | construct (one width rule for all states) | yes |
| `x.k.s` | condition × state, shared by every construct; `x.k.0` the reference | s ≥ 1 |
| `x_donly.c.k` | dataset | yes (when bound) |
| `bg_ch1/bg_ch2/gR/cRD/ExAG.c.k` | dataset | no (caller sets and locks) |
| `forster_radius` | global | no |

Axis `n` = number of states (1..`max_states`); moves `stop`, `add-state`,
`remove-state`; selection BIC with `ess` = the summed histogram sizes.

## Schema extensions it needed (ModelSearchSpec.cpp)

- A scalar with an integer value is a binding: a `repeat`/`each` count (and
  `from`) may name it, like an axis.
- A `repeat` body is expanded as a whole before merging, so repeats nest
  (construct, then condition); an `each` whose body is a list splices it.
- `datasets`, `optional_datasets`, `dataset_kinds` are expanded with the same
  bindings; `get_dataset_names()` reads the expanded document.
- `ess` may be a list, summed.

Pinned by `test/mcts/test_pda_global.py` (2 constructs × 2 conditions, 2 true
states, binomially simulated windows: the search selects `states.2` and
recovers R within 1.5 Å and populations within 0.04).

## Where to pick this up

- **Tie a state to a structure.** Not built: a move that replaces `R.c.s` by a
  fixed AV `<R_DA>_E` per construct for a reference structure. Sketch: fixed
  parameters `ref.c.s`, an axis `t` (states tied), node inputs
  `#ref.c.s` for s < t; needs combos `t > n` excluded from the cross product
  (or `number_of_components = max(n, t)`).
- **Un-share a population for one construct.** Not built (optional).
- **Per-state widths.** One width per construct today; a per-state width is a
  parameter block and a template edit.
- **Cost.** Each dataset re-evaluates TTTRLib's S1S2 over the whole distance
  axis (`rda_resolution`, 141 by default) every evaluation: O(points · Nmax²).
  `Pda::get_1dhistogram_per_species` would make amplitude-only moves cheap.
- ChiSurf glue: `chisurf/core/experiments/pda2c/global_pda.py`.
