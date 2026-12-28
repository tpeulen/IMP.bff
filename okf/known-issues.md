---
type: reference
title: "Known issues at 0.15.0a2"
description: Defects that were found while 0.15.0a2 was checked and are not fixed in it - undefined values in graph ports, the random numbers and the GIL of the photon simulation, placeholder results in two programs, the width of the normal label distribution - and the tests that no CI job runs. Each with its place and what a fix has to look out for.
resource: /Users/tpeulen/dev/imp.bff
tags: [reference, imp.bff, known-issues, release]
timestamp: '2026-12-28T00:00:00Z'
---

# Known issues at 0.15.0a2

`ProbeDistributionNormal` and the errors of undetermined parameters are wrong numbers for a defined input. Strike an entry here when it is fixed.

| Place | What happens | For the fix |
|---|---|---|
| `src/graph/GraphPort.cpp`, `sanitize` | A NaN written to a port is read back as 2.2e-308, infinity as the largest double. A parameter cannot say "undefined". | Taken over from chinet: optimisers write both and rely on a finite port. Decide per port (output or parameter). ChiSurf works around it, its places are in its own `okf/references/known-issues.md`. |
| `include/internal/PhotonRace.h`, `photon_stream` | Without a seed (`seed < 0`) every photon reads `std::random_device` twice, through one static object shared by all OpenMP threads: slow. | One draw per call, then the seeded branch. Seeded results must not change. |
| `simulate_photon_trace` | Holds Python's GIL: a window stands still during a trace (2.3 s for 2 million photons). | Release it as `ModelSearch::run` does. |
| `src/imp/CommandLineDye.cpp` | A structure without pLDDT goes on with 100 for every residue, after a warning. | Leave the column out instead of scoring it. |
| `src/imp/FPSExport.cpp`, row of the parent pose | `converged` is always true; the parent is given, not fitted. | Write the state of the search or leave it empty. |
| `src/probe/ProbeAccessibleVolume.cpp`, `ProbeDistributionNormal` | Draws points from a Gaussian and weights each by the same Gaussian again: the effective width is the given one divided by sqrt(2). The draws come from `std::normal_distribution`, so one seed gives other points on Linux than on macOS. | Decide what `width` means, then uniform weights or a uniform grid, and `internal/PortableRandom.h`. Results change. |
| `src/fit/FitMinimizer.cpp`, `covariance_from_jacobian` (`finite_difference_covariance`, `compute_covariance`) | Parameters that the data determine only together get finite errors that are far too small: the pseudo-inverse leaves an undetermined direction out, which reads as "known exactly". Of two amplitudes of which only the sum matters, each gets half the error of the sum. The documentation of the function says so. | Report infinity or NaN for a parameter with a share in a direction that was cut. ChiSurf's error bars are pinned to `pinvh`, so both change together. |
| `src/search/ModelSearchSpec.cpp`, equations | A parameter that several equations share takes `initial`, `bounds` and `groups` from the first equation. What the others say about it is ignored without a message. | Take what the first leaves open from the next one, and refuse values that disagree. Catalogues that disagree today would then stop. |

## Tests that no CI job runs

A test that needs something the runner does not have is skipped, and a skip is easy to miss: 28 tests that
compile a C++ program against the headers were skipped in every job until 2026-12-28, because they looked for
pocketfft in a tttrlib checkout. `test/conftest.py` now ends each run with a table of the reasons and their
numbers, and on GitHub a missing checkout is a warning on the run's page.

Reasons in the Linux IMP job, which has the most (run of 2026-12-25, 389 skipped; the numbers change):

| Reason | Tests | What it would take |
|---|---|---|
| no pocketfft, no cereal: compiled C++ drivers | 126 | done 2026-12-28: they use IMP.bff's own copy and the environment's cereal, on Linux and macOS |
| `../tttrlib` not checked out: copies compared with their originals | 9 | done 2026-12-28 in the Linux IMP job, at the commit the copies come from (`TTTRLIB_COMMIT` in the workflow). What tttrlib's dev changed since is a note on the run's page |
| `../mmfdb` not checked out: the compiled dictionary terms against the dictionary | 46 | a sparse checkout of `src/mmfdb/data` (public repository) |
| Python package gguf | 45 | the package in the test environment |
| Python packages torch, onnx, mdtraj, mrcfile, statsmodels, scikit-learn, safetensors | about 25 | the packages; torch is large |
| a rotamer trajectory (`A56_C1R`, bcif) that is not in the repository | 20 | the file in the data registry |
| IMP.bff built with tttrlib linked | 19 | a job of its own; nothing in the release uses it |
| no graphics card | 18 | a runner with one; `IMP_BFF_GPU` tests run by hand before a release |
| reference numbers of other programs or data sets (Olga, FPS on the Zenodo set, imp-tricks, FASPR, Dunbrack library) | about 24 | the reference files; they are large or not ours to publish |

Two failures that these tests had meanwhile were not seen: a Tierney-Kadane width of zero
([PRD-149](prds/prd-149.md), A2) and a tolerance below the rounding of `pow`.
