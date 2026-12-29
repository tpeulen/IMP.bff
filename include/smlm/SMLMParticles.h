/** \file IMP/bff/smlm/SMLMParticles.h
 *  \brief Native particle initialization, rigid refinement and map export.
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_SMLMPARTICLES_H
#define IMPBFF_SMLMPARTICLES_H
#include <IMP/bff/smlm/SMLM.h>
#include <string>
IMPBFF_BEGIN_NAMESPACE

//! Per-particle source-to-reference frames and measured shape diagnostics.
struct IMPBFFEXPORT SMLMParticleFrames {
  std::vector<int> particle_ids, localization_counts;
  std::vector<double> transforms, centers, eigenvalues;
  IMP_SHOWABLE_INLINE(SMLMParticleFrames,
      out << "SMLMParticleFrames(" << particle_ids.size() << " particles)");
};

//! Gives one rigid frame per particle that centres it and turns its flattest axis to +z.
/*! The centre of a particle is a robust weighted mean. It starts at the
    per-axis median of the points with positive weight and is refined in at
    most 12 passes with the weights \f$ w_i \min(1, r/d_i) \f$, where
    \f$ w_i \f$ is the localization weight, \f$ d_i \f$ the distance of the
    point to the centre and \f$ r \f$ is `robust_radius`. The eigenvector of
    the smallest eigenvalue of the weighted covariance about the centre is the
    particle normal; its sign is chosen so that its z component is not
    negative. The frame is \f$ [R | -R c] \f$, with \f$ R \f$ the smallest
    rotation that turns the normal to +z and \f$ c \f$ the centre. The index
    is not changed.

    \param[in] index localizations with particle IDs
    \param[in] particle_ids particles to treat, unique and nonnegative; empty
               takes every nonnegative ID of the index in ascending order
    \param[in] robust_radius radius \f$ r \f$ in the coordinate unit of the
               index; 0 (default) gives plain weighted means
    \param[in] min_localizations smallest number of localizations of a
               particle, at least 3 (default 3); smaller particles are left out
    \param[in] max_localizations largest number of localizations; larger
               particles are left out; 0 (default) sets no upper limit
    \return #IMP::bff::SMLMParticleFrames with, per kept particle,
            `particle_ids`, `localization_counts`, `transforms` (12 numbers,
            row-major 3 x 4), `centers` (3 numbers, coordinate unit) and
            `eigenvalues` (3 numbers, ascending, coordinate unit squared)
    \throw std::invalid_argument (RuntimeError in Python) for a negative or non-finite radius, wrong count limits, a repeated or negative ID, fewer than three points with positive weight, or points on one line
*/
IMPBFFEXPORT SMLMParticleFrames align_smlm_particles(
    const SMLMIndex& index, const std::vector<int>& particle_ids,
    double robust_radius = 0.0, int min_localizations = 3,
    int max_localizations = 0);

//! Gives a new index with the localizations that have positive weight and pass the precision limits.
/*! A row is kept when its weight is larger than zero and, for each axis
    \f$ d \f$, its standard deviation \f$ \sigma_d \le \f$ `max_sigma[d]`.
    Kept rows keep their order, coordinates, standard deviations, weights and
    particle IDs (also the ID -1 of rows without a particle).

    \param[in] index localizations to select from
    \param[in] max_sigma three upper limits of the standard deviation along
               x, y, z, in the coordinate unit of the index, finite and
               positive; empty (default) sets no limit, rows with zero weight
               are still removed
    \return a new #IMP::bff::SMLMIndex with the kept rows; it has no rows
            when none passes
    \throw std::invalid_argument (RuntimeError in Python) when `max_sigma` has a length other than 0 or 3 or holds a value that is not finite and positive
*/
IMPBFFEXPORT SMLMIndex select_smlm_precision(
    const SMLMIndex& index,
    const std::vector<double>& max_sigma = std::vector<double>());

//! Apply a proper rigid row-major 3x4 transform to a flat coordinate array.
IMPBFFEXPORT std::vector<double> transform_smlm_points(
    const std::vector<double>& coordinates, const std::vector<double>& transform);

//! Fixed assembly axis and landmark-centered origin from proper rigid operators.
/*! Operators are flat N x 12. Solve (I-R)c=t for the common rotational axis;
    center its free axial coordinate on the mean landmark projection. Returns
    centre[3], unit axis[3], maximum fixed-axis residual. No scale fit. */
IMPBFFEXPORT std::vector<double> get_smlm_assembly_frame(
    const std::vector<double>& operators, const std::vector<double>& landmarks);

//! Refine translation AND rotation using native KDE likelihood gradients.
/*! Local backtracking descent; max_rotation_step is radians per iteration.
    Requires initial overlap. No scaling, symmetry, or shape constraints are
    introduced. The options' max_translation_step uses the coordinate unit. */
IMPBFFEXPORT SMLMRegistrationResult refine_smlm_rigid(
    const SMLMIndex& reference, const std::vector<double>& moving_coordinates,
    const std::vector<double>& initial_transform,
    const std::vector<double>& query_weights = std::vector<double>(),
    const SMLMRegistrationOptions& options = SMLMRegistrationOptions(),
    double max_rotation_step = 0.05);

//! Export the average or a particle half map directly from native storage.
/*! map=0 average, 1 first half, 2 second half. All physical units MUST be
    Angstrom for MRC. Isotropic spacing required by the existing MRC writer.
    Transposes x-fast SMLM storage to the writer's C-order contract in C++. */
IMPBFFEXPORT void write_smlm_average_mrc(
    const SMLMAverageResult& average, const std::string& path, int map = 0);

IMPBFF_END_NAMESPACE
#endif
