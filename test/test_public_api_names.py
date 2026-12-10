"""The public surface: flat, resolvable, documented, and shim-free.

Every public name is an attribute of ``IMP.bff`` itself, wrapped from a C++
declaration, so what there is to check is structural:

* every public name resolves, carries a docstring, and is in ``dir()``;
* the surface is the one the build kind declares (``IMP.bff.get_build()``):
  the IMP module build has the connection layer, ``core+imp`` only the
  layer's array doors, ``core`` neither -- present where declared, absent
  where not;
* nothing is built lazily -- a missing attribute is a missing attribute;
* the retired names stay retired;
* ``import IMP.bff`` stays click-free and pulls no optional dependency;
* no ``IMP.bff.<submodule>`` package survives: the flat namespace is the only
  surface.
"""

from pathlib import Path
import subprocess
import sys

import pytest

import IMP.bff

#: What this module says it is: "imp" (the IMP module build), "core" (the
#: package `imp-bff`, no IMP at all) or "core+imp" (`imp-bff` built against a
#: private IMP, which wraps the layer's array doors and nothing else of it).
BUILD = IMP.bff.get_build()

#: The RMF readers and writers. `rmf` is one of this module's modules
#: (`dependencies.py`), so in the IMP build these are ordinary C++ attributes
#: -- nothing here is built on first use, and this list checks exactly that.
#: The core builds take RMF as an option (the wheel goes without, PRD-139):
#: there the group is all or nothing, never part of it.
RMF_NAMES = [
    "write_rmf",
    "write_rotamer_library_rmf",
    "read_rotamer_library_rmf",
    "protein_frames_from_rmf",
    "get_anchor_cb_position",
]

#: A sample of the always-defined flat surface, one per source `.i` group.
FLAT_NAMES = [
    "GraphNode",                  # graph runtime
    "GraphNodeRegistry",          # node types by name
    "ModelSearchSpec",            # a model family read from data
    "FitDataset",                 # deterministic fitting data
    "FitChiSquared",              # one fit objective
    "FitJointChiSquared",         # grouped objectives
    "FitMinimizer",               # deterministic optimizer
    "fit_weighted_residuals",      # deterministic residual helper
    "InferenceFactorGraph",        # inference structure
    "MCMCSampler",                 # Markov-chain sampling engine
    "CausalLinearGaussian",        # native counterfactuals
    "select_probe_pairs",           # generic measurement selection
    "select_probe_positions",       # generic position selection
    "ProbeNetworkSelection",        # greedy selection, weighted term mix
    "ProbeResolutionTerm",          # structural resolution (Olga)
    "ProbeKineticsTerm",            # rate information of a kinetic scheme
    "ProbeLabellingTerm",           # Labelizer site scores, shared sites
    "ProbeOligomerPairs",           # the oligomer switch: n protomers -> rows
    "ProbePairCostTerm",            # a cost per pair (e.g. co-evolution)
    "SequenceMSA",                  # an encoded multiple sequence alignment
    "read_sequence_msa",            # aligned FASTA / A2M reader
    "get_sequence_weights",         # redundancy weights
    "SequenceCoevolution",          # mean-field DCA result
    "compute_sequence_coevolution", # mean-field DCA
    "probe_pair_coevolution",       # DCA per probe pair
    "SequenceConservation",         # per-site rates (Rate4Site method)
    "SequenceConservationOptions",  # its presets: consurf, rate4site
    "compute_sequence_conservation",
    "get_consurf_grades",           # ConSurf's nine grades
    "get_settings_path",            # the user's settings file
    "SequenceSearchSettings",       # its sequence_search section
    "SequenceSearchServer",         # a remote MSA service
    "get_sequence_search_settings",
    "SequenceDatabase",             # binary FASTA in a .pto
    "create_sequence_database",     # FASTA (.gz) -> .pto, streaming
    "repack_sequence_database",     # 5-bit residues <-> bytes, streaming
    "SequenceSearchOptions",        # prefilter and alignment settings
    "SequenceSearchHit",            # one aligned target
    "search_sequence_database",     # MMseqs2's method, native
    "search_sequence_database_rows",  # a prefilter's candidates only
    "align_sequences",              # the search's pairwise alignment
    "get_query_msa",                # hits -> query-anchored SequenceMSA
    "get_blosum62",
    "SequenceHomologOptions",       # ConSurf's rules for homologues
    "select_sequence_homologs",
    "ConsurfOptions",               # ConSurf end to end
    "ConsurfResult",
    "compute_consurf",
    "compute_consurf_from_msa",
    "get_consurf_grades_text",      # ConSurf's .grades layout
    "write_consurf_grades",
    "write_consurf_msa",
    "labelizer_conservation_from_database",
    "get_sequence_server_available",  # built with libcurl and zlib
    "fetch_server_msa",             # colabfold-v1: ticket, poll, tar.gz
    "get_a3m_hits",                 # A3M rows as hit records
    "create_sequence_clusters",     # UniRef50 -> UniRef90 membership
    "SequenceClusters",
    "SequenceClusterSearchOptions",
    "search_clustered_sequence_database",  # representatives, then members
    "create_clustered_sequence_database",  # one cluster-ordered store
    "ProteinLanguageModel",        # ESM-2 from GGUF, native forward pass
    "probe_pair_contacts",         # ESM-2 contacts as a pair cost (alternative to DCA)
    "ElasticNetworkModes",         # ANM normal modes of a structure
    "get_site_contact_energy",     # contact terms on arrays (ContactPotentials.h)
    "get_pair_distance_fluctuations",
    "get_pair_change_probabilities",  # calibrated: P(distance changes > 5 A)
    "ProbePairBenefitTerm",        # dynamics reward in the network selection
    "probe_pair_confidence_costs",  # pLDDT: pairs with an unreliable site ineligible
    "labelizer_confidence_by_key",  # pLDDT rows of the Labelizer, by residue key
    "EmbeddingIndex",              # product-quantised nearest neighbours
    "create_embedding_index",
    "add_embedding_prefilter",     # model + index into the database: one file
    "get_has_embedding_prefilter",
    "LabelizerScore",              # labelability score row
    "LabelizerFRETOptions",        # FRET pair-score settings
    "labelizer_score_structure",   # Labelizer entry point
    "labelizer_fret_pair_scores",  # FRET pair-score entry point
    "get_probe_data_dir",           # shipped probe data
    "ProbeSimulation",              # common simulation interface
    "ProbeSimulationTrajectory",    # shared trajectory value
    "ProbeDiffusionSimulation",     # grid diffusion object
    "get_av",                    # avbuilder
    "ProbeAccessibleVolume",              # avmodel
    "read_fps_json",                 # fps
    "read_component_template_cif",   # cif
    "forcefield_system_from_json",   # forcefield / ProbeForceField
    "get_rotamer_score",         # scoring (pythoncode, flat)
    "create_probe_protein_system",      # topology (C++, ProbeTopology.h)
    "probe_forcefield_system",         # topology (C++, ProbeTopology.h)
    "ProbeRotamerEnsemble",               # rotamer_ensemble (C++, Rotamer.h)
    "ProbeRotamer",                      # rotamer FRET driver (C++, ProbeRotamer.h)
    "load_probe_rotamer_library",          # rotamer (C++, RotamerSite.h)
    # `build_system_from_specs` was here. It was the `build-system` command's
    # body -- build a system, write the CIF, print what it holds -- so it is
    # in `bin/imp_bff` with the command, not in the library. What the library
    # offers is `create_forcefield_system`, which takes `FFComponentSpec`
    # values rather than the CLI's `name=X,mol2=Y` strings.
    "create_forcefield_system",       # topology (C++, ProbeTopology.h)
    "simulate_probe_diffusion",        # probesampling
    "fret_rate_trace",               # quenching / FRETRateTrace
    "nps_isotropic_direct_score",      # NPS direct-FRET likelihood term
    "nps_cloud_prior_score",           # NPS cloud position prior term
    "NPSNetworkDye",                   # NPS network per-dye metadata
    "NPSMeasurement",                  # NPS network measurement record
    "nps_network_fret_efficiency",     # NPS network forward model
    "nps_network_transfer_anisotropy",  # NPS network TA
    "nps_network_log_likelihood",      # NPS multi-measurement likelihood
    "nps_convolved_efficiency",        # NPS distance-convolution polynomial
    "nps_orientation_row_index",       # NPS 625-row orientation grid
    "nps_single_orientation_row_index",  # NPS 25-row orientation grid
]

#: The connection layer to IMP (include/imp/, pyext/include/IMP_bff.layer.i):
#: IMP concepts, in the IMP module build only.
LAYER_NAMES = [
    "SoftSphereOverlapPairScore",  # the clash term of get_site_contact_energy as an IMP PairScore
    "SiteAccessibleAreaRestraint",  # gated residue area as an IMP Restraint
    "ProbeAccessibleVolumeDecorator",  # IMP particle representation
    "ProbeAccessibleVolumeOccupancyMap",  # IMP occupancy view
    "ProbeAccessibleVolumeMeanDistanceRestraint",
    "attach_probes",                   # label (pythoncode, flat)
    "AttachedProbeDynamics",            # sampling (pythoncode, flat)
    "strip_hierarchy",                  # the strip mask on a hierarchy
]

#: Layer headers that name no IMP type (standalone/CMakeLists.txt,
#: `_layer_array_doors`): wrapped wherever IMP is linked, Python-side IMP or not.
LAYER_DOOR_NAMES = [
    "MolecularProbeSimulation",     # molecular implementation (IMP), array-shaped
]

#: Which groups each build kind declares.
DECLARED = {
    "imp": {"layer": True, "doors": True, "rmf": True},
    "core+imp": {"layer": False, "doors": True, "rmf": None},
    "core": {"layer": False, "doors": False, "rmf": None},
}

#: Submodule paths that must not exist: the namespace is flat.
RETIRED_SUBMODULES = [
    "IMP.bff.api",
    "IMP.bff.io",
    "IMP.bff.io.cif",
    "IMP.bff.label",
    "IMP.bff.scoring",
    "IMP.bff.representation",
    "IMP.bff.representation.rotamer",
    "IMP.bff.restraints",
    "IMP.bff.cgprobe",
    "IMP.bff.cgprobe.topology",
    "IMP.bff.cgprobe.sampling",
    "IMP.bff.cgprobe.sim",
]


@pytest.mark.parametrize("name", FLAT_NAMES)
def test_flat_name_resolves_and_is_documented(name):
    value = getattr(IMP.bff, name)
    assert value is not None
    if not isinstance(value, (dict, tuple, list)):
        assert getattr(value, "__doc__", None), f"{name} has no docstring"
    assert name in dir(IMP.bff)


def test_the_build_kind_is_declared():
    assert BUILD in DECLARED, BUILD


def _assert_present(name):
    value = getattr(IMP.bff, name)
    assert value is not None
    if not isinstance(value, (dict, tuple, list)):
        assert getattr(value, "__doc__", None), f"{name} has no docstring"
    assert name in dir(IMP.bff)


def _assert_absent(name):
    assert not hasattr(IMP.bff, name), f"{name} exists in the {BUILD!r} build"
    assert name not in dir(IMP.bff)


@pytest.mark.parametrize("name", LAYER_NAMES)
def test_the_layer_exists_exactly_in_the_imp_build(name):
    if DECLARED[BUILD]["layer"]:
        _assert_present(name)
    else:
        _assert_absent(name)


@pytest.mark.parametrize("name", LAYER_DOOR_NAMES)
def test_the_layer_doors_exist_wherever_imp_is_linked(name):
    if DECLARED[BUILD]["doors"]:
        _assert_present(name)
    else:
        _assert_absent(name)


@pytest.mark.parametrize("name", RMF_NAMES)
def test_the_rmf_names_are_ordinary_attributes(name):
    if not hasattr(IMP.bff, name):
        # a core build without RMF: allowed, and the whole group must be
        # absent (test_the_rmf_group_is_all_or_nothing)
        assert DECLARED[BUILD]["rmf"] is not True, f"{name} missing from the {BUILD!r} build"
        return
    value = getattr(IMP.bff, name)
    assert value is not None
    assert getattr(IMP.bff, name) is value
    assert name in dir(IMP.bff)


def test_the_rmf_group_is_all_or_nothing():
    present = [n for n in RMF_NAMES if hasattr(IMP.bff, n)]
    assert present in ([], RMF_NAMES), present
    if DECLARED[BUILD]["rmf"]:
        assert present == RMF_NAMES


def test_there_is_no_lazy_machinery():
    """No lazy-name table, and no module `__getattr__` to consult one."""
    assert not hasattr(IMP.bff, "_LAZY")
    assert "__getattr__" not in vars(IMP.bff)


def test_no_retired_names_survive():
    retired = [
        # The graph runtime moved out of chinet's generic vocabulary.
        "Node", "Port", "Session", "EvaluationGraph", "Expression",
        # Fitting owns its data/objective/optimizer vocabulary.
        "Dataset", "ChiSquared", "JointChiSquared", "Minimizer",
        "FactorGraph", "PRIOR", "LIKELIHOOD", "HYPER",
        "Sampler", "SamplerConfigurationError",
        "select_informative_pairs", "select_informative_sites",
        "SimulationTrajectory", "DyeSimulation", "LangevinTrajectory",
        "AccessibleVolume", "AV", "AVMeanDistanceRestraint",
        "AVOccupancyMap", "AVOccupancyRegistry", "get_cgprobe_data_dir",
        "System", "read_ff_system", "write_ff_system", "read_cgprobe_template",
        "write_cgprobe_template", "resolve_site", "apply_rotamer_coords",
        "generate_rotamers", "compute_exact_efficiency", "calculate_fret_exact",
        "calculate_fret_regimes", "calculate_r0", "kappa2_from_vectors", "run_imp_rrt",
        "compute_boltzmann_weights", "mean_field_weights", "build_transition_probability_matrix",
        "load_reference_rotamers", "InternalEnergyEvaluator", "build_combined_system",
        "parse_mol2", "analyze_mobile", "LJ_PARAMETERS",
        # `AVNetworkRestraint` is `ProbeNetworkRestraint`, and the PMI wrapper
        # around it is gone entirely -- a `RestraintBase` subclass has no C++
        # spelling, and `probe_network_restraint_set` is what it did besides
        # PMI's bookkeeping.
        "AVNetworkRestraint", "AVNetworkRestraintWrapper",
        "SimpleAVNetworkRestraint", "av_network_restraint_set",
        # Writers with no caller. Templates and numpy/text rotamer libraries
        # are read here and authored elsewhere -- by hand, by `.drot`, or by
        # RMF -- so writing them back was API that only its own tests used.
        "write_component_template_cif", "write_probe_template_cif",
        "write_rotamer_library",
        # The probe vocabulary is flrCIF's: `_flr_probe_list`, not "dye".
        "DYE_PAIR_DISTANCE_MEAN", "DYE_PAIR_EFFICIENCY", "LABELIZER_DYE_CBETA",
        "LABELIZER_DYE_ACCESSIBLE_VOLUME", "DEFAULT_DYE_RADIUS",
    ]
    for name in retired:
        with pytest.raises(AttributeError):
            getattr(IMP.bff, name)


def test_labelizer_has_no_historical_abbreviations():
    assert not any(name.startswith(("Ll", "ll_", "LL_"))
                   for name in dir(IMP.bff))


def test_import_is_lazy_and_click_free():
    names = ["ProbeRotamer", "forster_radius_from_spectra"]
    if DECLARED[BUILD]["layer"]:
        names += ["strip_hierarchy", "attach_probes"]
    code = (
        "import sys; sys.modules['click'] = None\n"
        "import IMP.bff\n"
        + "".join(f"IMP.bff.{n}\n" for n in names)
        + "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_the_domain_packages_are_gone():
    """The shims under pyext/src are deleted; the flat namespace is the surface.

    A submodule reappearing is a regression: it forks the name space again,
    which is exactly what the domain layout was retired to end.
    """
    import importlib.util
    for module in RETIRED_SUBMODULES:
        try:
            spec = importlib.util.find_spec(module)
        except ModuleNotFoundError:      # a missing parent is the same miss
            spec = None
        assert spec is None, f"{module} exists again"


def test_import_works_with_the_optional_dependencies_blocked():
    """`IMP.pmi` is the optional one: blocking it must not break the import.

    `RMF` and `IMP.rmf` are not optional -- `rmf` is one of this module's
    `required_modules`, because `RmfIO.h` reads and writes RMF in C++. IMP.pmi
    is optional and stays optional: a `RestraintBase` subclass has no C++
    spelling, so a PMI wrapper is a program's business.
    """
    code = (
        "import sys\n"
        "sys.modules['IMP.pmi'] = None\n"
        "import IMP.bff\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "ok" in result.stdout


def _header(name):
    """The public header `name`, in whichever theme directory holds it, or None."""
    found = sorted((Path(__file__).resolve().parents[1] / "include").glob(f"*/{name}"))
    return found[0] if found else None


def test_labelizer_headers_have_distinct_public_homes():
    assert _header("Labelizer.h") is None
    for family in ("Features", "Score", "FRET", "IO"):
        assert _header(f"Labelizer{family}.h") is not None


def test_probe_pair_selection_has_a_generic_public_home():
    assert _header("GreedyOlga.h") is None
    assert _header("ProbePairSelection.h") is not None


@pytest.mark.parametrize("old,new", [
    ("Simulation", "ProbeSimulation"),
    ("DyeDynamics", "MolecularProbeSimulation"),
    ("AV", "ProbeAccessibleVolumeDecorator"),
    ("AVModel", "ProbeAccessibleVolume"),
    ("AVBuilder", "ProbeAccessibleVolumeBuilder"),
    ("AVMeanDistanceRestraint", "ProbeAccessibleVolumeMeanDistanceRestraint"),
    ("AVOccupancyMap", "ProbeAccessibleVolumeOccupancyMap"),
    ("ComponentTemplate", "ProbeComponentTemplate"),
    ("ForceFieldCIF", "ProbeForceFieldCIF"),
    ("TopologyBuild", "ProbeTopology"),
    ("Scoring", "RotamerScoring"),
    ("Potentials", "ProbePotentialRestraints"),
    ("PotentialTables", "ProbePotentialTables"),
    ("DataPaths", "ProbeDataPaths"),
])
def test_probe_headers_have_domain_names(old, new):
    assert _header(f"{old}.h") is None
    assert _header(f"{new}.h") is not None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p no:cacheprovider"]))
