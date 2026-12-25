---
type: reference
title: "Known issues at 0.15.0a2"
description: Defects that were found while 0.15.0a2 was checked and are not fixed in it - undefined values in graph ports, the random numbers and the GIL of the photon simulation, placeholder results in two programs. Each with its place and what a fix has to look out for.
resource: /Users/tpeulen/dev/imp.bff
tags: [reference, imp.bff, known-issues, release]
timestamp: '2026-12-25T00:00:00Z'
---

# Known issues at 0.15.0a2

None gives a wrong number for a defined input. Strike an entry here when it is fixed.

| Place | What happens | For the fix |
|---|---|---|
| `src/graph/GraphPort.cpp`, `sanitize` | A NaN written to a port is read back as 2.2e-308, infinity as the largest double. A parameter cannot say "undefined". | Taken over from chinet: optimisers write both and rely on a finite port. Decide per port (output or parameter). ChiSurf works around it, its places are in its own `okf/references/known-issues.md`. |
| `include/internal/PhotonRace.h`, `photon_stream` | Without a seed (`seed < 0`) every photon reads `std::random_device` twice, through one static object shared by all OpenMP threads: slow. | One draw per call, then the seeded branch. Seeded results must not change. |
| `simulate_photon_trace` | Holds Python's GIL: a window stands still during a trace (2.3 s for 2 million photons). | Release it as `ModelSearch::run` does. |
| `src/imp/CommandLineDye.cpp` | A structure without pLDDT goes on with 100 for every residue, after a warning. | Leave the column out instead of scoring it. |
| `src/imp/FPSExport.cpp`, row of the parent pose | `converged` is always true; the parent is given, not fitted. | Write the state of the search or leave it empty. |
