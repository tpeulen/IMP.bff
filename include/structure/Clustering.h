/**
 * \file IMP/bff/structure/Clustering.h
 * \brief Leader clustering of conformers by unaligned RMSD.
 *
 * Copyright 2007-2022 IMP Inventors. All rights reserved.
 */

#ifndef IMPBFF_CLUSTERING_H
#define IMPBFF_CLUSTERING_H

#include <IMP/bff/bff_config.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! RMSD between two conformers of `n_atoms`, without superposition.
/** The atoms are taken in the order given -- this is the metric a rotamer
    library is clustered under, where the conformers already share a frame. */
IMPBFFEXPORT double rmsd_no_align(
        double* coords_a, int n_coords_a,
        double* coords_b, int n_coords_b);

//! Gives the RMSD between every pair of frames of an ensemble as a square matrix.
/*! \f[ RMSD_{ij} = \sqrt{ \frac{1}{N} \sum_{k=1}^{N}
        \left| x_{i,k} - x_{j,k} \right|^2 } \f]
    \f$ x_{i,k} \f$ is the position of atom \f$ k \f$ in frame \f$ i \f$
    and \f$ N \f$ the number of atoms. With `superpose` frame \f$ i \f$ is
    first fitted onto frame \f$ j \f$ by the best rigid rotation and
    translation (Kabsch fit without reflection).

    \param[in] cluster_coords,n_frames,n_atoms,n_dim one array of shape
               (n_frames, n_atoms, 3), Angstrom
    \param[in] superpose true: fit each pair before the RMSD is taken;
               false: take the coordinates as given
    \return matrix of shape (n_frames, n_frames), Angstrom, symmetric, with
            zeros on the diagonal
    \throw IMP::ValueException when the last dimension of the array is not 3
*/
IMPBFFEXPORT void pairwise_rmsd(
        double* cluster_coords, int n_frames, int n_atoms, int n_dim,
        bool superpose,
        double** output, int* n_output1, int* n_output2);

//! Greedy leader clustering: the representative frames of `coords`.
/** `coords` is `(n_frames, n_atoms, 3)` flattened. Frame 0 is the first
    leader; each later frame joins the first leader within `threshold` and
    becomes a leader itself if there is none. The order of the sweep is part of
    the answer -- this is not a k-medoids that would find better centres.

    \note This is NOT the algorithm FRETpredict's shipped libraries were built
    with. Theirs (`rotamer_libraries.py` of FRETpredict) clusters on *linker
    dihedrals*: peaks per dihedral via `find_peaks`, cluster centres from the
    combinations of those peaks, two rounds of assign-and-average, then a
    representative frame per centre. What the two share is only the last step,
    the filter on minimum cluster population that `cutoff10/20/30` names.

    Measured on FRETpredict's own A48_C1R trajectory, leader clustering at a
    5 A threshold followed by a minimum-population-10 filter yields 1064
    conformers against their 711, and reproduces the r(CA->dye) distribution to
    an overlap of 0.825 -- at the 0.815 ceiling that their own trajectory
    scores against their own library. Equivalent in effect, different in
    construction; conformer counts will not match theirs and are not expected
    to. */
IMPBFFEXPORT void cluster_frames_leader(
        double* cluster_coords, int n_frames, int n_atoms, int n_dim,
        double threshold,
        int** out_view_i, int* n_out_view_i);

//! The nearest leader for every frame, by the same metric.
IMPBFFEXPORT void assign_frames_to_clusters(
        double* cluster_coords, int n_frames, int n_atoms, int n_dim,
        int* cluster_centers, int n_cluster_centers,
        int** out_view_i, int* n_out_view_i);

//! Gives the transition probability matrix for a table of transition counts.
/*! Each row of the counts is divided by its sum:
    \f[ P_{ij} = C_{ij} / \sum_k C_{ik} . \f]
    \f$ C_{ij} \f$ is the number of steps from state \f$ i \f$ to state
    \f$ j \f$. A state with a row sum of zero gets \f$ P_{ii} = 1 \f$: it
    stays where it is. The states can be rotamers, conformers or any other
    numbered states.

    \param[in] counts counts, flat n x n, row-major: entry `i * n + j`
               counts the steps from state i to state j
    \param[in] n number of states
    \return flat array of length n * n, row-major; every row sums to 1
*/
IMPBFFEXPORT void transition_matrix_from_counts(
        const std::vector<double>& counts, int n,
        double** out_view, int* n_out_view);

//! Relaxation times of the transition matrix, `-timestep / ln(|lambda_i|)`.
/*!
    The eigenvalues of the transpose, sorted by magnitude descending; the
    leading 1.0 (the stationary state) is dropped, so \p n - 1 times come
    back in that order. A mode with |lambda| outside (1e-10, 0.99999999)
    contributes 0.0 -- infinitely slow or fully relaxed within a step.
*/
IMPBFFEXPORT void relaxation_times(
        const std::vector<double>& counts, int n, double timestep,
        double** out_view, int* n_out_view);

//! A trajectory of state indices drawn from a transition matrix.
/*!
    The Markov walk a set of jump counts implies: start somewhere, then keep
    drawing the next state from the current one's row. What it is for is
    turning a *library* -- conformers and how often they followed one another
    -- back into something that varies in time, which is what a photon
    simulation or a correlation function needs.

    \param[in] counts flat `n * n` jump counts, as
               #IMP::bff::transition_matrix_from_counts takes them
    \param[in] n the state count
    \param[in] weights one per state, for choosing where to start; empty or
               summing to zero starts at \p start_index
    \param[in] n_frames how long a trajectory to draw
    \param[in] start_index the first state; negative draws it from \p weights
    \param[in] seed the random seed, so a run repeats
    \return \p n_frames state indices
    \throw ValueException when \p counts is not `n * n`
*/
IMPBFFEXPORT std::vector<int> markov_state_trajectory(
        const std::vector<double>& counts, int n,
        const std::vector<double>& weights, int n_frames,
        int start_index = -1, int seed = 0);

//! The slowest relaxation time of the transition matrix, or 0.0.
/*! It was `rotamer_rotational_correlation_time`, which claimed more than the
    arithmetic does: this is the slowest mode of a jump process, and it is a
    *rotational* correlation time only when the states are orientations. */
IMPBFFEXPORT double slowest_relaxation_time(
        const std::vector<double>& counts, int n, double timestep);

IMPBFF_END_NAMESPACE

#endif //IMPBFF_CLUSTERING_H
