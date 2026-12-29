# pocketfft (vendored)

Vendored 2026-11-10, updated 2026-12-28.

- `include/pocketfft/pocketfft_hdronly.h`: byte-identical copy of
  `tttrlib/thirdparty/pocketfft/pocketfft_hdronly.h` (tttrlib commit
  f7104f2a95a80ab525a2fb046cba03bf981701cb), with its
  `#include <exception>`, which libc++ 23 no longer brings along.
  Upstream: https://gitlab.mpcdf.mpg.de/mtr/pocketfft (C++ header-only branch),
  Martin Reinecke and Peter Bell.
- `LICENSE.md`: the BSD-3-Clause licence shipped with it.

Why: the Bayesian decay headers (`include/bayesian/`) compile only where
`pocketfft/pocketfft_hdronly.h` is on the include path. Until now that was only
true for drivers given tttrlib's `thirdparty/`, so neither the native nor the
Pyodide wheel contained the Bayesian decay fit. Private to the library build:
no installed public header needs it.

The tests in `test/decay` compile their programs with this copy.

Update: copy the header from tttrlib again and record the tttrlib commit here
and as `TTTRLIB_COMMIT` in `.github/workflows/ci.yml`; `test/test_vendored_headers.py`
compares the two files, in CI with that commit of tttrlib.
