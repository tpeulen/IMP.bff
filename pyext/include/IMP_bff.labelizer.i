/*
 * The native Labelizer: per-residue label-site scoring, and the FRET pair
 * score built on it.
 *
 * All of it is C++ -- the structural features, the likelihood tables, the
 * weighted geometric mean and the pair layer. Nothing is left here but the
 * SWIG declarations the wrapper cannot infer: the value semantics of the
 * result structs, the containers they travel in, and the numpy array
 * properties.
 *
 * The `Labelizer` prefix and the `labelizer_` free functions mark what came from the
 * Labelizer package, so a reader can tell the ported model from the module's
 * own physics without consulting a PRD.
 */

/* Value semantics before the header that declares them: SWIG resolves a type
   at the point of use, and the containers below instantiate on these. */
IMP_SWIG_VALUE(IMP::bff, LabelizerResidue, LabelizerResidues);
IMP_SWIG_VALUE(IMP::bff, LabelizerPolymerResidue, LabelizerPolymerResidues);
IMP_SWIG_VALUE(IMP::bff, LabelizerTable, LabelizerTables);
IMP_SWIG_VALUE(IMP::bff, LabelizerParameter, LabelizerParameters);
IMP_SWIG_VALUE(IMP::bff, LabelizerScore, LabelizerScores);
IMP_SWIG_VALUE(IMP::bff, LabelizerFRETPairScore, LabelizerFRETPairScores);
IMP_SWIG_VALUE(IMP::bff, LabelizerConservation, LabelizerConservations);
/* The three Mfdb* value types are declared in swig.i-in now, ahead of
   ProbeRotamerLibrary.h, which needs MfdbTags for `write_probe_rotamer_drot_with_provenance`. */

/* The Biopython-compatible kernels take plain float64/int32 arrays zero-copy
   and hand back managed views (labelizer_half_sphere_exposure_cb,
   labelizer_neighbour_mean). */
%apply(double* IN_ARRAY2, int DIM1, int DIM2) {
    (const double* in_backbone, int n_backbone, int n_backbone_cols),
    (const double* in_ca_alt, int n_ca_alt, int n_ca_alt_cols),
    (const double* in_xyz, int n_atoms, int n_xyz_dim),
    (const double* in_points, int n_points, int n_point_dim)
};
%apply(int* IN_ARRAY1, int DIM1) {
    (const int* in_ca_alt_residue, int n_ca_alt_residue)
};
%apply(int** ARGOUTVIEWM_ARRAY2, int* DIM1, int* DIM2) {
    (int** out_hse, int* n_hse_rows, int* n_hse_cols)
};
%apply(double** ARGOUTVIEWM_ARRAY2, int* DIM1, int* DIM2) {
    (double** out_mean, int* n_mean_rows, int* n_mean_cols)
};
%apply(int** ARGOUTVIEWM_ARRAY1, int* DIM1) {
    (int** out_count, int* n_count)
};

%include "IMP/bff/fret/LabelizerFeatures.h"
%include "IMP/bff/fret/LabelizerScore.h"
%include "IMP/bff/fret/LabelizerFRET.h"
%include "IMP/bff/fret/LabelizerIO.h"

/* The containers the free functions above take and return. Instantiated after
   the headers, on types SWIG has already seen. */
%template(LabelizerResidueList) std::vector<IMP::bff::LabelizerResidue>;
%template(LabelizerPolymerResidueList) std::vector<IMP::bff::LabelizerPolymerResidue>;
%template(LabelizerParameterList) std::vector<IMP::bff::LabelizerParameter>;
%template(LabelizerScoreList) std::vector<IMP::bff::LabelizerScore>;
%template(LabelizerPairScoreList) std::vector<IMP::bff::LabelizerFRETPairScore>;
%template(LabelizerConservationMap) std::map<std::string, IMP::bff::LabelizerConservation>;
%template(MfdbTagList) std::vector<IMP::bff::MfdbTag>;
%template(MfdbColumnList) std::vector<IMP::bff::MfdbColumn>;
%template(MfdbAttributionList) std::vector<IMP::bff::MfdbAttribution>;
