# The standalone (IMP-free) build of IMP.bff's core: libimp_bff without the
# connection layer. PRD-137.
#
#   cmake -S standalone -B build-standalone -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
#   cmake --build build-standalone
#
# What it compiles: every source in src/ except the layer (src/imp/, reached
# by src/ImpLayer.cpp), plus src/standalone/ and the vendored python-ihm
# parser. What it needs: Eigen3, cereal, Boost headers (random), RMF (the
# library and its headers), OpenMP when available. What it does not need:
# IMP. The IMP-module build is the top-level CMakeLists.txt; this file never
# touches it.
cmake_minimum_required(VERSION 3.18)
# The version: the wheel build hands it in from the git tag
# (scikit-build-core's SKBUILD_PROJECT_VERSION); otherwise the release the
# conda recipe names. project() wants digits and dots only.
set(_imp_bff_version "0.15.0")
if(DEFINED SKBUILD_PROJECT_VERSION)
  string(REGEX MATCH "^[0-9]+(\\.[0-9]+)*" _imp_bff_version "${SKBUILD_PROJECT_VERSION}")
endif()
# What get_module_version() says and written files record: with the pre-release
# part, so that 0.15.0a2 does not call itself 0.15.0. The .devN+g<sha> of a
# build between tags stays out, it would make every commit a new compile.
# A build without scikit-build-core, such as conda-recipe/build_core.sh, takes
# the version written here: the one of conda-recipe/recipe-core.yaml
# (test/test_version_numbers.py).
set(_imp_bff_module_version "0.15.0a2")
if(DEFINED SKBUILD_PROJECT_VERSION_FULL)
  string(REGEX MATCH "^[0-9]+(\\.[0-9]+)*((a|b|rc)[0-9]+)?" _imp_bff_module_version
    "${SKBUILD_PROJECT_VERSION_FULL}")
endif()
project(imp_bff_core VERSION ${_imp_bff_version} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)

# MSVC's <cmath> hides M_PI and friends behind _USE_MATH_DEFINES, and its
# <windows.h> leaks min/max into every translation unit that includes it.
if(MSVC)
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
  # The unity build (bff_core_all.cpp) exceeds MSVC's object-file section
  # count without this (C1128).
  add_compile_options(/bigobj)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Default, not hidden, and that is a decision rather than an oversight:
# hidden visibility stops exporting the typeinfo of the exception classes,
# and the `catch (const IMP::ValueException&)` that translates them lives in
# the extension module while the `throw` is in this library -- across that
# boundary the match then fails and every refusal arrives as a bare
# RuntimeError. Measured: it saved 0.23 MB of a 5.5 MB wheel and broke four
# tests. Marking each thrown type visible would buy it back, if the size ever
# matters more than the risk.
set(CMAKE_CXX_VISIBILITY_PRESET default)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(IMPBFF_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
option(IMPBFF_UNITY "Compile the core as one translation unit, as IMP's build does" ON)
# The wheel layout (PRD-137 step 6d): everything under site-packages/IMP/bff/
# -- the extension, the shadow module, libimp_bff beside them (RPATH
# @loader_path / $ORIGIN), and the small data set in IMP/bff/data. The rest
# of data/ is fetched on demand (IMP.bff.fetch_data). scikit-build-core sets
# SKBUILD, so a `pip wheel .` needs no flag; a conda or plain install keeps
# the usual lib/ + include/ + share/IMP/bff layout.
option(IMPBFF_WHEEL "Lay the install out as a Python wheel" "${SKBUILD}")
if(IMPBFF_WHEEL)
  # no compiled-in directory: the wheel's __init__ sets IMP_BFF_DATA
  set(IMPBFF_DATA_DIR "")
  set(IMPBFF_EXAMPLE_DIR "")
endif()
set(IMPBFF_DATA_DIR "${CMAKE_INSTALL_PREFIX}/share/IMP/bff/data" CACHE PATH "Where get_data_path() looks at run time")
set(IMPBFF_EXAMPLE_DIR "${CMAKE_INSTALL_PREFIX}/share/IMP/bff/examples" CACHE PATH "Where get_example_path() looks at run time")

# ---- the connection layer, when a pre-built IMP is there (PRD-139)
#
# Two worlds, one source tree. Without IMP the shims in standalone/include
# stand in for IMP's vocabulary and only the core is built. With
# IMPBFF_WITH_IMP the shims are off the path, IMP's own headers are used, and
# src/imp/ is compiled in -- so the same sources produce the connection layer
# too, including the dye Langevin road. The two cannot be mixed in one
# library: both define IMP::Object, IMP::Exception and IMP::algebra::VectorD,
# so this is a switch, not an addition.
#
# The modules this needs, measured (PRD-139): kernel, algebra, display,
# score_functor, core, container, atom -- 10 MB -- plus em and rotamer for
# two single functions (create_density_map, the Dunbrack side-chain
# placement), 1.4 MB more. Nothing else of IMP is named anywhere in the tree.
option(IMPBFF_WITH_IMP "Build the IMP connection layer against a pre-built IMP" OFF)
set(IMPBFF_IMP_MODULES "kernel;algebra;display;score_functor;core;container;atom;em;statistics;rotamer"
    CACHE STRING "IMP modules to link when IMPBFF_WITH_IMP is on")

# ---- dependencies
# Eigen: no version asked. A "3.3" request makes Eigen 5's config refuse the
# match -- its PACKAGE_VERSION_COMPATIBLE holds only for a same-major
# request -- and conda-forge has moved to 5.0.1, so the version floor here
# became a build breaker. What this library uses of Eigen is stable across
# the 3/5 boundary; a real API break will surface as a compile error, not
# as a silent wrong answer.
find_package(Eigen3 REQUIRED CONFIG)
find_package(Boost 1.66 REQUIRED)            # headers: random (1.66 is what manylinux_2_28 ships)
option(IMPBFF_WITH_TTTRLIB_SIMULATION
       "Link TTTRLib SimEngine for native experiment-generating self-play" OFF)
if(IMPBFF_WITH_TTTRLIB_SIMULATION)
  find_package(tttrlib CONFIG REQUIRED)
endif()
find_package(cereal CONFIG QUIET)
if(NOT cereal_FOUND)
  find_path(CEREAL_INCLUDE_DIR cereal/cereal.hpp REQUIRED)
endif()
# RMF: one source file and four functions (write_rmf, the two rotamer-library
# doors, protein_frames_from_rmf), called from bin/imp_bff and nowhere in the
# library. Measured (PRD-139): librmf is 3.2 MB, but it links Boost.Iostreams,
# which in some builds pulls Boost.Regex and all of ICU -- 35 MB a wheel would
# carry for a file format most callers never open. On by default; a wheel that
# wants to stay small turns it off.
option(IMPBFF_WITH_RMF "Read and write RMF files (librmf)" ON)
if(IMPBFF_WITH_RMF)
  find_path(RMF_INCLUDE_DIR RMF/FileHandle.h REQUIRED)
  find_library(RMF_LIBRARY NAMES RMF REQUIRED)
endif()
# OpenMP, and the AppleClang hole it usually falls into.
#
# `find_package(OpenMP)` reports success on this platform and hands back an
# *empty* `OpenMP_CXX_FLAGS`: AppleClang does not accept `-fopenmp` directly,
# so CMake fills in the C flags and leaves C++ blank. A `#pragma` the compiler
# does not recognise is a comment, and nothing warns -- which is how every
# speed figure ever recorded for this library came to be single-threaded with
# 19 `#pragma omp` in the sources (okf/validation/openmp_is_not_enabled.md).
#
# So: take what CMake found when it is usable, and otherwise look for libomp
# ourselves and pass `-Xclang -fopenmp`, which is what AppleClang wants.
# `IMP::bff::built_with_openmp()` and `openmp_thread_count()` report the outcome
# at run time, so a build that silently lost it can be caught from Python.
#
# IMPBFF_WITH_OPENMP=OFF skips the search altogether, for a target that has no
# threads to run it on (the Pyodide wheel): the pragmas are then comments by
# design, not by accident, and built_with_openmp() says so.
option(IMPBFF_WITH_OPENMP "Parallelise the kernels with OpenMP when it is available" ON)
set(IMPBFF_OPENMP_FLAGS "")
set(IMPBFF_OPENMP_LIBS "")
set(IMPBFF_OPENMP_INCLUDE "")
if(IMPBFF_WITH_OPENMP)
  find_package(OpenMP QUIET)
endif()
if(NOT IMPBFF_WITH_OPENMP)
  message(STATUS "IMP.bff: OpenMP off (IMPBFF_WITH_OPENMP=OFF)")
elseif(OpenMP_CXX_FOUND AND NOT "${OpenMP_CXX_FLAGS}" STREQUAL "")
  # a string, and `-Xclang -fopenmp` is two arguments: passed whole it
  # reaches the compiler as one unknown option
  separate_arguments(IMPBFF_OPENMP_FLAGS NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
  set(IMPBFF_OPENMP_LIBS OpenMP::OpenMP_CXX)
  message(STATUS "IMP.bff: OpenMP through CMake (${OpenMP_CXX_FLAGS})")
else()
  find_path(IMPBFF_OMP_INCLUDE_DIR omp.h)
  find_library(IMPBFF_OMP_LIBRARY NAMES omp gomp iomp5)
  if(IMPBFF_OMP_INCLUDE_DIR AND IMPBFF_OMP_LIBRARY)
    set(IMPBFF_OPENMP_FLAGS "-Xclang;-fopenmp")
    set(IMPBFF_OPENMP_LIBS "${IMPBFF_OMP_LIBRARY}")
    set(IMPBFF_OPENMP_INCLUDE "${IMPBFF_OMP_INCLUDE_DIR}")
    message(STATUS "IMP.bff: OpenMP by hand (-Xclang -fopenmp, ${IMPBFF_OMP_LIBRARY})")
  else()
    message(STATUS "IMP.bff: no OpenMP; the kernels run on one thread")
  endif()
endif()

if(IMPBFF_WITH_IMP)
  # Found by hand rather than through IMPConfig.cmake: a wheel builds these
  # libraries itself (utility/wheel_deps.sh) and has no IMP installation,
  # only a prefix -- the same way RMF is found above.
  find_path(IMP_INCLUDE_DIR IMP/Object.h REQUIRED)
  # IMP reads its own data at run time (IMP::atom's top.lib and par.lib for
  # the CHARMM topology, the element table) through IMP_DATA. A wheel has to
  # carry it; an installation beside a real IMP does not.
  find_path(IMP_DATA_DIR IMP/atom/top.lib PATHS "${IMP_INCLUDE_DIR}/../share" PATH_SUFFIXES share)
  if(NOT IMP_DATA_DIR)
    find_path(IMP_DATA_DIR atom/top.lib PATHS "${IMP_INCLUDE_DIR}/../share/IMP" NO_DEFAULT_PATH)
  endif()
  set(IMPBFF_IMP_LIBRARIES "")
  foreach(m ${IMPBFF_IMP_MODULES})
    find_library(IMP_${m}_LIBRARY NAMES imp_${m} REQUIRED)
    list(APPEND IMPBFF_IMP_LIBRARIES "${IMP_${m}_LIBRARY}")
  endforeach()
  message(STATUS "IMP.bff: with the connection layer, against ${IMP_INCLUDE_DIR}")
endif()

# ---- the headers, laid out as IMP/bff/... like IMP's build tree
# Public headers sit in include/<theme>/ (include/imp/ is the connection
# layer), the umbrellas include/<theme>.h beside them, private helpers in
# include/internal/: each lands at IMP/bff/<same relative path>.
set(IMPBFF_GEN_INCLUDE "${CMAKE_BINARY_DIR}/include")
file(GLOB _umbrella_headers "${IMPBFF_ROOT}/include/*.h")
file(GLOB _public_headers "${IMPBFF_ROOT}/include/*/*.h")
list(FILTER _public_headers EXCLUDE REGEX "/include/internal/")
file(GLOB _internal_headers "${IMPBFF_ROOT}/include/internal/*.h")
# Renamed or moved headers must not survive in the generated tree or its install.
file(GLOB_RECURSE _generated_headers RELATIVE "${IMPBFF_GEN_INCLUDE}/IMP/bff"
     "${IMPBFF_GEN_INCLUDE}/IMP/bff/*.h")
foreach(n ${_generated_headers})
  if(NOT n STREQUAL "bff_config.h" AND NOT EXISTS "${IMPBFF_ROOT}/include/${n}")
    file(REMOVE "${IMPBFF_GEN_INCLUDE}/IMP/bff/${n}")
  endif()
endforeach()
foreach(h ${_umbrella_headers} ${_public_headers} ${_internal_headers})
  file(RELATIVE_PATH n "${IMPBFF_ROOT}/include" "${h}")
  configure_file("${h}" "${IMPBFF_GEN_INCLUDE}/IMP/bff/${n}" COPYONLY)
endforeach()

# ---- the sources: the core, and the layer when IMP is there
# Sources sit in src/<theme>/ (one level, the depth IMP's own globs reach);
# src/imp/ and src/standalone/ are the layer and this build's own, listed below.
file(GLOB _core_sources "${IMPBFF_ROOT}/src/*.cpp" "${IMPBFF_ROOT}/src/*/*.cpp")
list(FILTER _core_sources EXCLUDE REGEX "/src/(imp|standalone)/")
# ThemeSources.cpp and ImpLayer.cpp exist only for IMP's own unity build, which compiles no
# subdirectory; here the layer's sources are named directly.
list(FILTER _core_sources EXCLUDE REGEX "/(ImpLayer|ThemeSources)\\.cpp$")
file(GLOB _standalone_sources "${IMPBFF_ROOT}/src/standalone/*.cpp")
if(IMPBFF_WITH_IMP)
  file(GLOB _layer_sources "${IMPBFF_ROOT}/src/imp/*.cpp")
  list(APPEND _core_sources ${_layer_sources})
  # This build has no IMP.bff module inside IMP, so the module's own config
  # header and its data paths are still this project's -- only the shims of
  # IMP's vocabulary are not. The header goes into the generated tree, which
  # is ahead of IMP's on the include path.
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/include/IMP/bff/bff_config.h"
                 "${IMPBFF_GEN_INCLUDE}/IMP/bff/bff_config.h" COPYONLY)
endif()
set(_ihm_sources "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ihm/ihm_format.c")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ihm/cmp.c")
  list(APPEND _ihm_sources "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ihm/cmp.c")
endif()
if(IMPBFF_UNITY)
  set(_unity "${CMAKE_BINARY_DIR}/bff_core_all.cpp")
  set(_content "// generated: the core as one translation unit\n")
  # In file-name order, the order the flat src/ directory had: the unity
  # translation unit shares anonymous namespaces, so the order decides which
  # helper an unqualified name resolves to.
  set(_keyed "")
  foreach(s ${_core_sources})
    get_filename_component(_n "${s}" NAME)
    list(APPEND _keyed "${_n}|${s}")
  endforeach()
  list(SORT _keyed)
  set(_core_sources "")
  foreach(k ${_keyed})
    string(REGEX REPLACE "^[^|]*\\|" "" _p "${k}")
    list(APPEND _core_sources "${_p}")
  endforeach()
  foreach(s ${_core_sources} ${_standalone_sources})
    string(APPEND _content "#include <${s}>\n")
  endforeach()
  file(WRITE "${_unity}" "${_content}")
  set(_cxx_sources "${_unity}")
else()
  set(_cxx_sources ${_core_sources} ${_standalone_sources})
endif()

# The compute backend is optional at run time, so it must also be optional at
# build time: OFF both skips the plugin and compiles the loader out of
# ComputeBackend.cpp, leaving no dlopen anywhere. IMP's module tooling has no
# per-module options, so that build says the same thing with a compiler flag:
# `cmake .. -DCMAKE_CXX_FLAGS=-DIMPBFF_WITH_GPU=0`.
option(IMPBFF_WITH_GPU "Build and allow the run-time-loaded WGSL compute backend" ON)

if(NOT TARGET ptolib::ptolib)
  if(IMPBFF_WHEEL)
    add_subdirectory("${IMPBFF_ROOT}/thirdparty/ptolib" "${CMAKE_BINARY_DIR}/ptolib" EXCLUDE_FROM_ALL)
  else()
    add_subdirectory("${IMPBFF_ROOT}/thirdparty/ptolib" "${CMAKE_BINARY_DIR}/ptolib")
  endif()
endif()
# SHARED everywhere a loader can find a companion library beside the
# extension. STATIC links the core into _IMP_bff itself: the Pyodide wheel is
# one wasm side module, not two that the browser's loader would have to pair
# up (the tttrlib wheel takes the same line, PRD-041 there).
set(IMPBFF_LIBRARY_TYPE "SHARED" CACHE STRING "How libimp_bff is built: SHARED or STATIC")
set_property(CACHE IMPBFF_LIBRARY_TYPE PROPERTY STRINGS SHARED STATIC)
if(NOT IMPBFF_LIBRARY_TYPE MATCHES "^(SHARED|STATIC)$")
  message(FATAL_ERROR "IMPBFF_LIBRARY_TYPE must be SHARED or STATIC, not '${IMPBFF_LIBRARY_TYPE}'")
endif()
add_library(imp_bff ${IMPBFF_LIBRARY_TYPE} ${_cxx_sources} ${_ihm_sources})
# The whole archive (when static): a tttrlib linked before it exports its own
# ptolib, maybe another version; every ptolib symbol must resolve here.
if(PTOLIB_SHARED)
  target_link_libraries(imp_bff PUBLIC ptolib::ptolib)
else()
  target_link_libraries(imp_bff PUBLIC "$<LINK_LIBRARY:WHOLE_ARCHIVE,ptolib::ptolib>")
endif()
# ptolib's zstd compresses on threads; older glibc (manylinux) keeps pthread
# out of libc, so the executable would not link without it. Not in a Pyodide
# build: -pthread there would make a wheel Pyodide cannot load.
if(NOT EMSCRIPTEN)
  find_package(Threads REQUIRED)
  target_link_libraries(imp_bff PUBLIC Threads::Threads)
endif()
set_target_properties(imp_bff PROPERTIES VISIBILITY_INLINES_HIDDEN ON)
# Optional: zlib reads gzip-compressed FASTA into a sequence database.
option(IMPBFF_WITH_ZLIB "Read gzip-compressed FASTA (zlib)" ON)
if(IMPBFF_WITH_ZLIB)
  find_package(ZLIB QUIET)
  if(ZLIB_FOUND)
    target_link_libraries(imp_bff PRIVATE ZLIB::ZLIB)
    target_compile_definitions(imp_bff PRIVATE IMP_BFF_HAS_ZLIB=1)
  endif()
endif()
# Optional: libcurl asks an MSA server when no sequence database is set up.
option(IMPBFF_WITH_CURL "Ask MSA servers (libcurl)" ON)
if(IMPBFF_WITH_CURL)
  find_package(CURL QUIET)
  if(CURL_FOUND)
    target_link_libraries(imp_bff PRIVATE CURL::libcurl)
    target_compile_definitions(imp_bff PRIVATE IMP_BFF_HAS_CURL=1)
  endif()
endif()
# Optional: Accelerate's BLAS for the protein language model's matrix products
# on macOS (the AMX units); Eigen's own products otherwise.
if(APPLE)
  find_library(IMPBFF_ACCELERATE Accelerate)
  if(IMPBFF_ACCELERATE)
    target_link_libraries(imp_bff PRIVATE ${IMPBFF_ACCELERATE})
    target_compile_definitions(imp_bff PRIVATE IMP_BFF_HAS_ACCELERATE=1)
  endif()
endif()
if(IMPBFF_WITH_TTTRLIB_SIMULATION)
  target_link_libraries(imp_bff PRIVATE tttrlib::tttrlib)
  # PUBLIC: the SWIG wrapper compiles HMMSurrogate.h, whose class exists only
  # under this definition.
  target_compile_definitions(imp_bff PUBLIC IMP_BFF_HAS_TTTRLIB=1)
endif()
if(NOT IMPBFF_WITH_GPU)
  target_compile_definitions(imp_bff PUBLIC IMPBFF_WITH_GPU=0)
endif()
if(NOT IMPBFF_WITH_RMF)
  target_compile_definitions(imp_bff PUBLIC IMPBFF_NO_RMF=1)
endif()
target_compile_definitions(imp_bff PRIVATE IMPBFF_COMPILATION IMPBFF_EXPORTS
  IMPBFF_STANDALONE_VERSION="${_imp_bff_module_version}"
  IMPBFF_STANDALONE_DATA_DIR="${IMPBFF_DATA_DIR}"
  IMPBFF_STANDALONE_EXAMPLE_DIR="${IMPBFF_EXAMPLE_DIR}")
if(IMPBFF_WITH_IMP)
  # IMPCompatibility.h takes its IMP branch, and IMP's headers are on the path instead of
  # the shims
  target_compile_definitions(imp_bff PUBLIC IMPBFF_WITH_IMP=1)
  # the command line's IMP.rmf (dock trajectories, select-pairs --rmf) and
  # IMP.kinematics (flexfit) paths, only where those modules are linked
  if("rmf" IN_LIST IMPBFF_IMP_MODULES)
    target_compile_definitions(imp_bff PUBLIC IMPBFF_WITH_IMP_RMF=1)
  endif()
  if("kinematics" IN_LIST IMPBFF_IMP_MODULES)
    target_compile_definitions(imp_bff PUBLIC IMPBFF_WITH_IMP_KINEMATICS=1)
  endif()
  target_include_directories(imp_bff
    PUBLIC "$<BUILD_INTERFACE:${IMPBFF_GEN_INCLUDE}>" "${IMP_INCLUDE_DIR}"
           "$<INSTALL_INTERFACE:include>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ihm" ${RMF_INCLUDE_DIR})
  target_link_libraries(imp_bff PUBLIC Eigen3::Eigen Boost::headers
                        PRIVATE ${RMF_LIBRARY} ${IMPBFF_IMP_LIBRARIES})
else()
  target_compile_definitions(imp_bff PUBLIC IMPBFF_STANDALONE=1)
  target_include_directories(imp_bff
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"   # the IMP/ shims, first
           "$<BUILD_INTERFACE:${IMPBFF_GEN_INCLUDE}>"
           "$<INSTALL_INTERFACE:include>"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/ihm" ${RMF_INCLUDE_DIR}
            # nlohmann/json, for the settings and the embedding index: the copy ptolib vendors
            "${IMPBFF_ROOT}/thirdparty/ptolib/thirdparty/nlohmann_json/include")
  target_link_libraries(imp_bff PUBLIC Eigen3::Eigen Boost::headers PRIVATE ${RMF_LIBRARY})
endif()
if(cereal_FOUND)
  target_link_libraries(imp_bff PUBLIC cereal::cereal)
else()
  target_include_directories(imp_bff PUBLIC "${CEREAL_INCLUDE_DIR}")
endif()
# SciPy's special-function headers, private to src/Numerics.cpp.
target_include_directories(imp_bff PRIVATE "${IMPBFF_ROOT}/thirdparty/xsf/include")
# pocketfft (thirdparty/pocketfft, PRD-155): the Bayesian decay headers compile only
# where it is on the path, so without it neither wheel has the Bayesian decay fit.
target_include_directories(imp_bff PRIVATE "${IMPBFF_ROOT}/thirdparty/pocketfft/include")
if(IMPBFF_OPENMP_FLAGS)
  target_compile_options(imp_bff PRIVATE ${IMPBFF_OPENMP_FLAGS})
  target_link_libraries(imp_bff PRIVATE ${IMPBFF_OPENMP_LIBS})
  if(IMPBFF_OPENMP_INCLUDE)
    target_include_directories(imp_bff PRIVATE "${IMPBFF_OPENMP_INCLUDE}")
  endif()
endif()
# SIMD for the FP4 kernels (internal/MlpFp4Kernels.h), whose variant is
# chosen at compile time from the target macros, never by run-time cpuid.
# Apple Silicon needs nothing: AppleClang's arm64 target already has NEON
# and dotprod (QuantizedNeuralNet.get_kernel_name() says "neon-dotprod").
# Elsewhere both are opt-in, because a wheel must run on every CPU of its
# architecture: IMPBFF_WITH_AVX2 adds -mavx2 -mfma on x86-64 (the "avx2"
# kernels; also Mat.h's AVX path), IMPBFF_WITH_ARM_DOTPROD adds
# -march=armv8.2-a+dotprod on AArch64 Linux ("neon-dotprod" instead of
# "neon"). Off, the kernels are the plain-NEON or generic scalar ones.
option(IMPBFF_WITH_AVX2 "x86-64: compile with -mavx2 -mfma" OFF)
option(IMPBFF_WITH_ARM_DOTPROD "AArch64: compile with -march=armv8.2-a+dotprod" OFF)
if(IMPBFF_WITH_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  target_compile_options(imp_bff PRIVATE -mavx2 -mfma)
endif()
if(IMPBFF_WITH_ARM_DOTPROD AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND NOT APPLE)
  target_compile_options(imp_bff PRIVATE -march=armv8.2-a+dotprod)
endif()
if(IMPBFF_WHEEL)
  # one file, no version symlinks: a wheel cannot carry symlinks
  set_target_properties(imp_bff PROPERTIES OUTPUT_NAME imp_bff)
else()
  set_target_properties(imp_bff PROPERTIES OUTPUT_NAME imp_bff VERSION ${PROJECT_VERSION} SOVERSION 0)
endif()

# ---- the command line: bin/imp_bff.cpp, the one program (owner ruling
# 2026-09-14). All of its grammar is in the library (CommandLine.h), so this is
# a main() and a link. A wheel does not install it -- a scripts-dir executable
# cannot find the library inside site-packages/IMP/bff without a fragile rpath
# -- and offers the same dispatcher as the `imp_bff` console script instead.
#
# IMPBFF_COMMAND_LINE=OFF skips it, for a target with no command line (the
# Pyodide wheel, where a program would be a .js nobody runs).
option(IMPBFF_COMMAND_LINE "Build the imp_bff program" ON)
include(GNUInstallDirs)
if(IMPBFF_COMMAND_LINE)
  add_executable(imp_bff_exe "${IMPBFF_ROOT}/bin/imp_bff.cpp")
  target_link_libraries(imp_bff_exe PRIVATE imp_bff)
  set_target_properties(imp_bff_exe PROPERTIES OUTPUT_NAME imp_bff
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  if(APPLE)
    set_target_properties(imp_bff_exe PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
  elseif(UNIX)
    set_target_properties(imp_bff_exe PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
  endif()
endif()

# ---- install, in three components: python (the module and what it loads),
# data (what get_data_path() reads), dev (headers, the CMake export).
include(GNUInstallDirs)
if(IMPBFF_WHEEL)
  set(IMPBFF_PY_PKG_DIR "IMP/bff")
  # (COMPONENT binds to the artifact group it follows, so each group names it)
  # a STATIC core is inside the extension already; there is nothing to ship
  if(IMPBFF_LIBRARY_TYPE STREQUAL "SHARED")
    install(TARGETS imp_bff
      LIBRARY DESTINATION "${IMPBFF_PY_PKG_DIR}" COMPONENT python
      RUNTIME DESTINATION "${IMPBFF_PY_PKG_DIR}" COMPONENT python)
  endif()
  # the small set travels with the wheel; rotamer_library/ and cgprobe/ (62 MB)
  # are listed in data/registry.json and fetched on first use
  install(DIRECTORY "${IMPBFF_ROOT}/data/" DESTINATION "${IMPBFF_PY_PKG_DIR}/data" COMPONENT data
    PATTERN "rotamer_library" EXCLUDE PATTERN "cgprobe" EXCLUDE)
  if(IMPBFF_WITH_IMP AND IMP_DATA_DIR)
    # score_functor's statistical potentials are 18 of IMP's 21 MB and the dye
    # roads never open them; atom's topology is what they read.
    install(DIRECTORY "${IMP_DATA_DIR}/" DESTINATION "${IMPBFF_PY_PKG_DIR}/imp_data"
            COMPONENT data PATTERN "score_functor" EXCLUDE)
  endif()
else()
  install(TARGETS imp_bff EXPORT imp_bffTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT python
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT dev
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT python)
  if(IMPBFF_COMMAND_LINE)
    install(TARGETS imp_bff_exe RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT python)
  endif()
  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/" DESTINATION include COMPONENT dev)
  install(DIRECTORY "${IMPBFF_GEN_INCLUDE}/" DESTINATION include COMPONENT dev)
  install(DIRECTORY "${IMPBFF_ROOT}/data/" DESTINATION share/IMP/bff/data COMPONENT data)
  install(DIRECTORY "${IMPBFF_ROOT}/examples/" DESTINATION share/IMP/bff/examples COMPONENT data)
endif()

# ---- the Python module: IMP/bff/{__init__.py,_IMP_bff.so}, importable without IMP
option(IMPBFF_PYTHON "Build the Python module (SWIG, Python3, numpy)" ON)
if(IMPBFF_PYTHON)
  find_package(SWIG 4.0 REQUIRED)
  include(UseSWIG)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
  # every core header, for the wrapper's %{ %} block
  set(_agg "${CMAKE_BINARY_DIR}/bff_core_headers.h")
  # Layer headers whose declarations name no IMP type. Where the layer is
  # built they are wrapped like core headers -- that is the whole point of
  # them: a door shaped as arrays and file paths can be offered by a package
  # that carries IMP as a private C++ library and has no IMP in Python
  # (PRD-139). A header added here must keep that property, or SWIG needs
  # IMP's own .i files and the extension imports _IMP_kernel at load.
  set(_layer_array_doors "MolecularProbeSimulation.h" "StructureReader.h")
  set(_agg_content "// generated: every public core header\n")
  foreach(h ${_public_headers})
    file(RELATIVE_PATH rel "${IMPBFF_ROOT}/include" "${h}")
    get_filename_component(n "${h}" NAME)
    # include/imp/ is the connection layer: left out, but for its array doors
    set(_wrap ON)
    if(rel MATCHES "^imp/")
      list(FIND _layer_array_doors "${n}" _door_idx)
      if(NOT IMPBFF_WITH_IMP OR _door_idx EQUAL -1)
        set(_wrap OFF)
      endif()
    endif()
    if(_wrap AND NOT n STREQUAL "IMPCompatibility.h")
      string(APPEND _agg_content "#include <IMP/bff/${rel}>\n")
    endif()
  endforeach()
  file(WRITE "${_agg}" "${_agg_content}")
  set(_pydir "${CMAKE_BINARY_DIR}/python/IMP/bff")
  file(MAKE_DIRECTORY "${_pydir}")
  set(_entry "${CMAKE_CURRENT_SOURCE_DIR}/pyext/IMP_bff_standalone.i")
  set_property(SOURCE "${_entry}" PROPERTY CPLUSPLUS ON)
  set_property(SOURCE "${_entry}" PROPERTY SWIG_MODULE_NAME IMP_bff)
  set_property(SOURCE "${_entry}" PROPERTY INCLUDE_DIRECTORIES
    "${IMPBFF_ROOT}/pyext" "${IMPBFF_ROOT}/pyext/include" "${CMAKE_CURRENT_SOURCE_DIR}/pyext" "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${IMPBFF_GEN_INCLUDE}" "${CMAKE_BINARY_DIR}" "${Python3_NumPy_INCLUDE_DIRS}")
  set(_swig_defs "")
  if(NOT IMPBFF_WITH_RMF)
    list(APPEND _swig_defs IMPBFF_NO_RMF)
  endif()
  if(IMPBFF_WITH_IMP)
    list(APPEND _swig_defs IMPBFF_WITH_IMP)
  endif()
  if(IMPBFF_WITH_TTTRLIB_SIMULATION)
    list(APPEND _swig_defs IMP_BFF_HAS_TTTRLIB=1)
  endif()
  if(_swig_defs)
    set_property(SOURCE "${_entry}" PROPERTY COMPILE_DEFINITIONS ${_swig_defs})
  endif()
  set_property(SOURCE "${_entry}" PROPERTY COMPILE_OPTIONS -threads -castmode -naturalvar -fvirtual -Wextra -Dfinal= -DPySwigIterator=IMP_BFF_PySwigIterator -DSwigPyIterator=IMP_BFF_SwigPyIterator)
  swig_add_library(_IMP_bff LANGUAGE python TYPE MODULE
    OUTPUT_DIR "${_pydir}" OUTFILE_DIR "${CMAKE_BINARY_DIR}/swig" SOURCES "${_entry}")
  # UseSWIG otherwise watches only the entry file: included typemaps and
  # Python helpers must regenerate the wrapper when their contents change.
  file(GLOB _swig_inputs CONFIGURE_DEPENDS
    "${IMPBFF_ROOT}/pyext/include/*.i"
    "${IMPBFF_ROOT}/pyext/include/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/pyext/*.i")
  set_property(TARGET _IMP_bff PROPERTY SWIG_DEPENDS
    ${_swig_inputs} ${_public_headers} ${_internal_headers} "${_agg}")
  target_include_directories(_IMP_bff PRIVATE "${CMAKE_BINARY_DIR}" "${Python3_NumPy_INCLUDE_DIRS}" "${RMF_INCLUDE_DIR}")
  target_link_libraries(_IMP_bff PRIVATE imp_bff Python3::Module)
  set_target_properties(_IMP_bff PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${_pydir}" PREFIX "" SUFFIX "${Python3_SOABI_SUFFIX}")
  if(WIN32)
    # Windows Python imports .pyd, never .so (the wheel landed with
    # _IMP_bff.so beside __init__.py and import failed as a circular-import
    # report -- the tell is the extension naming in the install log).
    set_target_properties(_IMP_bff PROPERTIES SUFFIX ".pyd")
  elseif(APPLE)
    set_target_properties(_IMP_bff PROPERTIES SUFFIX ".so" INSTALL_RPATH "@loader_path/../../lib;@loader_path" BUILD_RPATH "${CMAKE_BINARY_DIR}")
  else()
    set_target_properties(_IMP_bff PROPERTIES SUFFIX ".so" INSTALL_RPATH "$ORIGIN/../../lib;$ORIGIN" BUILD_RPATH "${CMAKE_BINARY_DIR}")
  endif()
  # The shadow module is the package. SWIG gives a name either its signature
  # or the comment of its header as docstring, not both;
  # utility/swig_docstrings.py runs SWIG a second time with -doxygen and puts
  # the comment behind the signature. A failure there leaves the signatures
  # and does not stop the build.
  option(IMPBFF_PYTHON_DOCSTRINGS "Docstrings with the comments of the headers (a second SWIG run)" ON)
  if(IMPBFF_PYTHON_DOCSTRINGS)
    set(_swig_doc_args -python -c++ -module IMP_bff -interface _IMP_bff)
    foreach(_d ${_swig_defs})
      list(APPEND _swig_doc_args "-D${_d}")
    endforeach()
    get_property(_swig_doc_options SOURCE "${_entry}" PROPERTY COMPILE_OPTIONS)
    list(APPEND _swig_doc_args ${_swig_doc_options})
    get_property(_swig_doc_includes SOURCE "${_entry}" PROPERTY INCLUDE_DIRECTORIES)
    foreach(_d ${_swig_doc_includes})
      list(APPEND _swig_doc_args "-I${_d}")
    endforeach()
    add_custom_command(TARGET _IMP_bff POST_BUILD
      COMMAND "${Python3_EXECUTABLE}" "${IMPBFF_ROOT}/utility/swig_docstrings.py" build
              --plain "${_pydir}/IMP_bff.py" --out "${_pydir}/__init__.py"
              --work "${CMAKE_BINARY_DIR}/swig_doc" --include "${IMPBFF_GEN_INCLUDE}"
              --swig "${SWIG_EXECUTABLE}" --swig-lib "${SWIG_DIR}"
              -- ${_swig_doc_args} "${_entry}"
      COMMENT "IMP/bff/__init__.py from the SWIG shadow module, with the comments of the headers"
      VERBATIM)
  else()
    add_custom_command(TARGET _IMP_bff POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy "${_pydir}/IMP_bff.py" "${_pydir}/__init__.py"
      COMMENT "IMP/bff/__init__.py from the SWIG shadow module")
  endif()
  # In the build tree only: an IMP/__init__.py so that this IMP/ wins over an
  # installed IMP on PYTHONPATH (a regular package beats a namespace one). It
  # is not installed -- an installed core is a namespace portion of IMP/.
  file(WRITE "${CMAKE_BINARY_DIR}/python/IMP/__init__.py" "# build-tree marker: the standalone IMP.bff (PRD-137)\n")
  if(IMPBFF_WHEEL)
    set(_py_install_dir "${IMPBFF_PY_PKG_DIR}")
  else()
    set(IMPBFF_PYTHON_INSTALL_DIR "${Python3_SITEARCH}" CACHE PATH "Where IMP/bff/ is installed")
    set(_py_install_dir "${IMPBFF_PYTHON_INSTALL_DIR}/IMP/bff")
  endif()
  # The GPU backend sits beside the extension, because that is where
  # `IMP.bff.enable_gpu` looks for it. It is a plugin loaded at run time and
  # links no wgpu, so building it costs nothing and requires nothing.
  #
  # It has an off switch because it is *optional at run time* and therefore
  # must not be able to break the build that does not need it. As of
  # 2026-09-08 it has only ever been compiled and run on macOS/Metal; the
  # first Linux and Windows builds will be CI's.
  if(IMPBFF_WITH_GPU)
    set(IMPBFF_GPU_OUTPUT_DIR "${_pydir}")
    set(IMPBFF_GPU_INSTALL_DIR "${_py_install_dir}")
    add_subdirectory("${IMPBFF_ROOT}/gpu" "${CMAKE_BINARY_DIR}/gpu")
  endif()

  install(TARGETS _IMP_bff LIBRARY DESTINATION "${_py_install_dir}" COMPONENT python)
  install(FILES "${_pydir}/__init__.py" DESTINATION "${_py_install_dir}" COMPONENT python)
  if(IMPBFF_WHEEL AND APPLE)
    # install_name_tool rewrites the binaries' load commands at install and
    # leaves them with a stale ad-hoc signature, which arm64 macOS refuses
    # to load (the process is killed). Sign again, in place, after that.
    install(CODE "
      foreach(f \"\${CMAKE_INSTALL_PREFIX}/${_py_install_dir}/_IMP_bff.so\" \"\${CMAKE_INSTALL_PREFIX}/${_py_install_dir}/libimp_bff.dylib\")
        if(EXISTS \"\${f}\")
          execute_process(COMMAND /usr/bin/codesign --force --sign - \"\${f}\" RESULT_VARIABLE _rc)
          if(NOT _rc EQUAL 0)
            message(WARNING \"codesign failed for \${f}\")
          endif()
        endif()
      endforeach()" COMPONENT python)
  endif()
endif()
