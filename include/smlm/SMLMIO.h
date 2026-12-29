/** \file IMP/bff/smlm/SMLMIO.h
 *  \brief Native, strict 3D localization CSV loading and spatial selection.
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_SMLMIO_H
#define IMPBFF_SMLMIO_H

#include <IMP/bff/smlm/SMLM.h>
#include <string>

IMPBFF_BEGIN_NAMESPACE

//! Explicit CSV opt-ins; defaults require measured 3D and retain every row.
struct IMPBFFEXPORT SMLMCSVOptions {
  bool allow_missing_z = false;
  //! Source-unit z used only if allow_missing_z and the z column is absent.
  double default_z = 0.0;
  bool allow_missing_sigmas = false;
  //! Three positive source-unit sigmas used ONLY for absent precision columns.
  std::vector<double> default_sigmas;
  //! Empty means unit weights, even when photon/intensity columns are present.
  std::string weight_column;
  //! Empty disables selection; otherwise names one numeric CSV field.
  std::string selection_column;
  //! Two finite inclusive source-field bounds [min, max], required for selection.
  //! Must be empty when selection_column is empty.
  std::vector<double> selection_range;
  //! SMAP/LocMoFit uses 0 for unassigned. Set false for zero-based source IDs.
  bool zero_particle_id_is_unassigned = true;
  int leaf_size = 16;
  IMP_SHOWABLE_INLINE(SMLMCSVOptions,
      out << "SMLMCSVOptions(strict measured 3D by default)");
};

//! Reads a CSV table of 3D localizations into an #IMP::bff::SMLMIndex.
/*! Coordinates are stored as `coordinate_scale * (source - origin)` and
    standard deviations as `coordinate_scale * source`. No unit is guessed
    from the file: the caller sets the scale.

    Column names are compared without case and without characters other than
    letters and digits (`x_nm` and `x [nm]` both match `xnm`). Coordinates are
    read from `xnm` or `x`, `ynm` or `y`, `znm` or `z`. Standard deviations
    are read per axis (for example `xnmerr`, `ynmerr`, `locprecznm`); a
    missing x or y value is taken from the lateral column (`locprecnm`,
    `uncertaintynm`, `uncertainty`, `precisionxy`). Particle IDs are read
    from a column such as `sitenumbers`, `particleid` or `group`: positive
    IDs are kept, negative IDs and a missing column give -1, and 0 gives -1 unless
    `options.zero_particle_id_is_unassigned` is false. Weights are 1 unless
    `options.weight_column` names a column. With `options.selection_column`
    and `options.selection_range` = [min, max] only rows whose value in that
    column lies in the range (limits included, source values) are kept; every
    row of the file is checked all the same. Kept rows keep the file order.

    \param[in] path CSV file with a header line
    \param[in] coordinate_scale factor from source unit to index unit, finite
               and positive (default 1)
    \param[in] origin three numbers in the source unit that are subtracted
               from the coordinates; empty (default) means zero
    \param[in] options #IMP::bff::SMLMCSVOptions: defaults for a missing z
               column or missing standard deviations, weight column, row
               selection, meaning of ID 0, leaf size of the index
    \return the index of the kept rows; it has no rows when the selection
            matches none
    \throw IMP::ValueException when the file cannot be opened, a required column is missing or named twice, a row has another number of fields than the header, a number is not finite, a standard deviation is not positive, a weight is negative or an ID is not an integer; the message names the file and, for a row, its line
*/
IMPBFFEXPORT SMLMIndex read_smlm_csv(
    const std::string& path, double coordinate_scale = 1.0,
    const std::vector<double>& origin = std::vector<double>(),
    const SMLMCSVOptions& options = SMLMCSVOptions());

//! Copy rows inside inclusive lower/upper bounds into a new owning native index.
/*! Bounds use the index coordinate unit. Coordinates, sigmas, weights and IDs
    are preserved. Negative new_particle_id leaves source IDs untouched; a
    nonnegative value explicitly assigns every selected row to that ID.
    Selection is a single native O(N) pass, outside scoring/optimizer loops. */
IMPBFFEXPORT SMLMIndex select_smlm_region(
    const SMLMIndex& index, const std::vector<double>& lower,
    const std::vector<double>& upper, int new_particle_id = -1);

//! Gives a new index with the localizations of the listed particles.
/*! Copies the coordinates, standard deviations, weights and IDs of all rows
    whose particle ID is in `particle_ids`, in the row order of the source
    index. No alignment and no quality filter is applied.

    \param[in] index localizations with particle IDs
    \param[in] particle_ids IDs to keep: not empty, unique, nonnegative, and
               each present in the index
    \return a new #IMP::bff::SMLMIndex with the selected rows
    \throw IMP::ValueException when the list is empty, or an ID is negative, repeated or absent from the index
*/
IMPBFFEXPORT SMLMIndex select_smlm_particles(
    const SMLMIndex& index, const std::vector<int>& particle_ids);

IMPBFF_END_NAMESPACE
#endif  // IMPBFF_SMLMIO_H
