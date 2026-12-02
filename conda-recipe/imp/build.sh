#!/bin/bash

# Help CMake to find CGAL

# Make sure the default encoding for files opened by Python 3 is UTF8
export LANG=en_US.UTF-8

# Fetch BFF's out-of-git data into the module tree before IMP's install rules
# copy it beside the compiled module.
python modules/bff/utility/data_registry.py --fetch modules/bff/data --quiet \
  ${IMP_BFF_DATA_CACHE:+--cache "$IMP_BFF_DATA_CACHE"}

# Don't build modules BFF does not need. BFF itself is deliberately absent:
# this recipe overlays the current checkout into modules/bff and installs it
# as part of this custom IMP package.
DISABLED=EMageFit:bayesianem:cgal:cnmultifit:domino:em2d:emseqfinder:example:foxs:gsl:integrative_docking:kmeans:misc:modeller:mpi:multi_state:multifit:nestor:npc:npctransport:parallel:pepdock:pmi1:sampcon:saxs_merge:scratch:spatiotemporal:spb:symmetry

# Avoid running out of memory on by splitting up IMP.cgal and IMP.spb

# Force C++17 compilation to build successfully with newer protobuf
if [ `uname -s` = "Darwin" ]; then
  CXX_FLAGS="-std=c++17"
fi

mkdir build && cd build
# Bundled RMF and ihm (the tarball ships both under modules/*/dependency):
# against the system rmf package, our libimp_rmf binds RMF inline functions
# lazily across .so boundaries -- with a second RMF-linked extension loaded
# first (this package's IMP.bff does exactly that), the calls can resolve
# into conda-forge's _IMP_rmf.so copy of the inline and operate on garbage
# (measured on cn1: add_hierarchies SIGSEGVs in std::string::_M_construct,
# only when IMP.bff imports before IMP.rmf). One bundled RMF inside imp
# removes the cross-library binding entirely.
# sccache when present, as imp.bff's build.sh has it: the cache makes a
# build killed mid-way (cn1 reboots every ~17 minutes) resume where it
# stopped instead of starting over.
SCCACHE_ARGS=()
if command -v sccache >/dev/null 2>&1; then
  SCCACHE_ARGS=(-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache)
  # The GitHub Actions cache backend, when the runner's tokens reached this
  # env (setup-miniconda's bash -el keeps them; rattler-build passes the
  # parent environment through). Without it the server falls back to local
  # disk, which is wiped with the work dir -- measured: full rebuilds every
  # run while the log said "Local disk".
  if [ "${ACTIONS_CACHE_URL:-}" != "" ] && [ "${ACTIONS_RUNTIME_TOKEN:-}" != "" ]; then
    export SCCACHE_GHA_ENABLED=true
    export SCCACHE_IDLE_TIMEOUT=0
  fi
  sccache --stop-server >/dev/null 2>&1 || true
  echo "sccache backend: $(sccache --show-stats 2>/dev/null | grep -m1 'Cache location' || echo starting)"
fi
# the bundled RMF wires doxygen targets into its install; a doxygen
# anywhere on the machine makes them build (windows found one in the SDK)
# -- refuse it explicitly, both platforms. (No comments inside the
# continuation: a '#' starts a comment that eats the line's backslash.)
NUMPY_INCLUDE="$(${PREFIX}/bin/python -c 'import numpy; print(numpy.get_include())')"
cmake "${SCCACHE_ARGS[@]}" -DCMAKE_BUILD_TYPE=Release -DIMP_DISABLED_MODULES=${DISABLED} \
      -G Ninja \
      -DPYTHON_EXECUTABLE="${PREFIX}/bin/python" \
      -DPython3_EXECUTABLE="${PREFIX}/bin/python" \
      -DPython3_FIND_STRATEGY=LOCATION \
      -DPYTHON_NUMPY_FOUND=TRUE \
      -DPYTHON_NUMPY_INCLUDE_DIR="${NUMPY_INCLUDE}" \
      -DIMP_USE_SYSTEM_RMF=off \
      -DDOXYGEN_EXECUTABLE=DOXYGEN_EXECUTABLE-NOTFOUND \
      -DIMP_USE_SYSTEM_IHM=off \
      ${CMAKE_ARGS} \
      -DCMAKE_CXX_FLAGS="${CXX_FLAGS}" \
      -DPython3_FIND_FRAMEWORK=NEVER \
      ..

# Make sure all modules we asked for were found (this is tested for
# in the final package, but quicker to abort here if they're missing)
python "${RECIPE_DIR}/check_disabled_modules.py" ${DISABLED} || exit 1

if [ `uname -s` = "Darwin" ]; then
  ninja install
else
  # The unity build files (core_all.cpp et al.) are the largest
  # translation units and want ~6 GB each at peak; parallel runs beyond the
  # machine's memory are OOM-killed (measured: cc1plus Killed in a 7 GB act
  # container -- the feedstock ships -j 1 for exactly this). So the job
  # count is one per 6 GB of available memory, capped by the core count.
  # rattler-build does not pass the parent environment to the build script,
  # which is why this is computed here rather than taken from an env var;
  # IMP_BUILD_JOBS still wins when the script is run by hand.
  # m is MiB (MemAvailable kB // 1024), so 6 GB is 6144: m // 6 made it the core count.
  JOBS=${IMP_BUILD_JOBS:-$(python -c "import os;c=os.cpu_count() or 1;m=sum(int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable'))//1024 if os.path.exists('/proc/meminfo') else 0;print(max(1,min(c,m//6144)) if m else max(1,c//2))")}

  echo "build: -j ${JOBS}"
  ninja install -j ${JOBS}
fi

# IMP's generated module install copies selected BFF documentation examples,
# but not the structure fixtures the module's public example API returns.
# Install the complete BFF tree beside the module so get_example_path() has
# the same contract in a package as it has from the checkout.
mkdir -p "${PREFIX}/share/doc/IMP/examples/bff"
cp -R "${SRC_DIR}/modules/bff/examples/." "${PREFIX}/share/doc/IMP/examples/bff/"

# Activation scripts: our kernel's compiled-in data path does not survive
# rattler-build's prefix relocation (the search list arrives empty at run
# time; conda-build builds don't hit this), so IMP_DATA -- the first thing
# IMP::internal::get_data_prefixes checks -- is exported on activation.
mkdir -p ${PREFIX}/etc/conda/activate.d ${PREFIX}/etc/conda/deactivate.d
echo "export IMP_DATA=\$CONDA_PREFIX/share/IMP" > ${PREFIX}/etc/conda/activate.d/imp.sh
echo "unset IMP_DATA" > ${PREFIX}/etc/conda/deactivate.d/imp.sh

# Don't distribute example application
rm -f ${PREFIX}/bin/imp_example_app
