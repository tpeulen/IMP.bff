"""Compile and run a C++ driver against bff's Bayesian decay headers.

PRD-142's tests exercise header-only C++ directly, without the compiled module:
the headers are what the analysis runs on, and a driver compiled here is the
code a caller compiles. Written 2026-09-14.

The include path is the one the library itself is compiled with: bff's `include/`
under an `IMP/bff` shim (as `expensive_test_standalone_core_compiles.py` builds
it), `standalone/include/` for the module config, and `thirdparty/pocketfft/`.
cereal, which `probe/DensityGrid.h` includes, is taken from the environment of
this Python when it is installed there, else from the compiler's own path. A test
skips, and says why, when there is no compiler or the compiler is Microsoft's.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POCKETFFT = os.path.join(ROOT, "thirdparty", "pocketfft", "include")


def _environment_flags(cxx):
    """Options that let `cxx` use what is installed in this Python's environment.

    The headers go behind all others (`-isystem`), so an installed IMP.bff never
    stands in for the sources under test. A compiler that belongs to the
    environment links the environment's C++ library, which the program then has to
    find at run time; the system's compiler has to keep the system's.
    """
    flags = []
    include = os.path.join(sys.prefix, "include")
    if os.path.isfile(os.path.join(include, "cereal", "cereal.hpp")):
        flags += ["-isystem", include]
    if os.path.realpath(cxx).startswith(os.path.realpath(sys.prefix) + os.sep):
        flags.append("-Wl,-rpath," + os.path.join(sys.prefix, "lib"))
    return flags


def run_driver(source, args=(), timeout=600, stdin=None):
    """Compile `source` (a C++ translation unit) with -O2 and run it, feeding it
    `stdin` if given; its stdout must be one JSON object, which is returned."""
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if sys.platform == "win32":
        pytest.skip("the driver is compiled with the options of GCC and Clang")
    cxx = cxx and shutil.which(cxx)
    if not cxx:
        pytest.skip("no C++ compiler")
    tmp = tempfile.mkdtemp()
    try:
        shim = os.path.join(tmp, "inc", "IMP")
        os.makedirs(shim)
        os.symlink(os.path.join(ROOT, "include"), os.path.join(shim, "bff"))
        src = os.path.join(tmp, "driver.cpp")
        exe = os.path.join(tmp, "driver")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(source)
        cmd = [cxx, "-std=c++17", "-O2", "-DIMPBFF_STANDALONE", "-I", os.path.join(tmp, "inc"),
               "-I", os.path.join(ROOT, "standalone", "include"), "-I", POCKETFFT, *_environment_flags(cxx),
               "-o", exe, src, "-lpthread"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, "\n".join(l for l in r.stderr.splitlines() if "error" in l)[-4000:]
        r = subprocess.run([exe, *map(str, args)], input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        assert r.returncode == 0, r.stderr[-4000:]
        return json.loads(r.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
