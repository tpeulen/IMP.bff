/**
 *  \file IMP/bff/probe/ProbePairSelection.h
 *  \brief Greedy probe selection — which probe pair (or, for a homo-oligomer, which
 *         labelling site) to measure next.
 *
 * Experiment planning, after Olga: given an ensemble of candidate structures and
 * a set of measurable pairs, repeatedly add the pair that most reduces the
 * expected RMSD between the true structure and the one the measurements would
 * pick out. Greedy because each step takes the locally best pair and never
 * revisits it — which is what makes it tractable, and what makes the scoring
 * step the whole cost. When the experiment is a homo-oligomer with a
 * statistical labelling mix, the unit changes: sites are mutated once and all
 * their cross-protomer combinations are measured, so
 * #IMP::bff::select_probe_positions greedies over sites and scores each step
 * by the pair set the sites imply.
 *
 * The cost is in the scoring step. Every remaining candidate pair has to be
 * scored against every ordered pair of ensemble frames, and the natural
 * vectorised form builds a `(candidates, frames, frames)` array — at a thousand
 * frames and a hundred candidates, 800 MB that exists only to be reduced away.
 * The kernel here never materialises it: the reduction runs inside the loop, so
 * the memory is `O(frames)` per candidate and the arithmetic is the same.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#ifndef IMPBFF_PROBEPAIRSELECTION_H
#define IMPBFF_PROBEPAIRSELECTION_H

#include <IMP/bff/bff_config.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! Chi-squared right-tail probability \f$Q(\nu/2, \chi^2/2)\f$, elementwise.
/*!
    The regularized upper incomplete gamma. Because \f$\nu/2\f$ is an integer or
    a half-integer, a few-term closed form serves for all but the largest
    \f$\nu\f$, where a continued fraction takes over.

    \param[in] chisq values, any length
    \param[in] ndof degrees of freedom
    \return the right-tail probability, elementwise
*/
IMPBFFEXPORT std::vector<double> chi2_right_tail(
        const std::vector<double>& chisq, int ndof);

//! Expected mean RMSD after adding each candidate pair.
/*!
    For candidate \f$k\f$ the accumulated \f$\chi^2\f$ gains
    \f$(e_{ki} - e_{kj})^2 / \sigma^2\f$, the right-tail probability of the
    result weights the pairwise RMSDs, and the column means are averaged.

    \param[in] rmsds pairwise RMSD between frames, flat `n * n`
    \param[in] chi2 accumulated chi-squared so far, flat `n * n`
    \param[in] e_add per-frame predicted measurement of each candidate, flat `m * n`
    \param[in] inv_err_sq \f$1/\sigma^2\f$ of the new measurement
    \param[in] ndof degrees of freedom after the addition
    \param[in] diag_weight Olga's diagonal correction on the denominator
    \param[in] n_frames,n_candidates shapes
    \return one expected RMSD per candidate
*/
IMPBFFEXPORT std::vector<double> expected_rmsd_after_adding(
        const std::vector<double>& rmsds,
        const std::vector<double>& chi2,
        const std::vector<double>& e_add,
        double inv_err_sq, int ndof, double diag_weight,
        int n_frames, int n_candidates);

//! The expected mean RMSD between the true frame and the frame that the measurements pick.
/*!
    Each two frames \f$i, j\f$ get a weight \f$w_{ij}\f$: 1 where
    \f$\chi^2_{ij} \le 0\f$, else the chi-squared right tail
    \f$Q(\nu/2, \chi^2_{ij}/2)\f$ for \f$\nu > 0\f$ degrees of freedom, and
    \f$\exp(-\chi^2_{ij}/2)\f$ for \f$\nu \le 0\f$. The result is
    \f[
        \frac{1}{N} \sum_j \frac{\sum_i w_{ij} \, R_{ij}}{\sum_i w_{ij} - 1 + d}
    \f]
    with \f$N\f$ frames, the RMSD \f$R_{ij}\f$ between two frames and the
    diagonal weight \f$d\f$. The term \f$-1 + d\f$ counts the weight of a
    frame with itself as \f$d\f$ and not as 1. The program Olga computes the
    same number.

    \param[in] rmsds RMSD between each two frames, flat sequence of length
               `n_frames * n_frames` with element `(i, j)` at
               `i * n_frames + j`, usually in Angstrom
    \param[in] chi2 chi-squared between the predicted measurements of each
               two frames, same layout as `rmsds`
    \param[in] ndof degrees of freedom \f$\nu\f$. A value of 0 or less
               selects the weight \f$\exp(-\chi^2/2)\f$.
    \param[in] diag_weight the diagonal weight \f$d\f$
    \param[in] n_frames number of frames \f$N\f$
    \return the expected mean RMSD, in the unit of `rmsds`. 0 when
            `n_frames` is 0 or less.
*/
IMPBFFEXPORT double expected_rmsd(
        const std::vector<double>& rmsds, const std::vector<double>& chi2,
        int ndof, double diag_weight, int n_frames);

//! Select, one after the other, the probe pairs that best tell the frames of an ensemble apart.
/*!
    A greedy selection, the same as in the program Olga. In each step every
    candidate pair \f$k\f$ gets a score: the expected mean RMSD
    (#IMP::bff::expected_rmsd) that is left when the pair is added. For this
    the \f$\chi^2_{ij}\f$ of the pairs selected so far grows by
    \f$(m_{ik} - m_{jk})^2 / \sigma^2\f$, with the predicted measurement
    \f$m_{ik}\f$ of frame \f$i\f$ and the measurement error \f$\sigma\f$. The
    pair with the smallest score is selected, on a tie the one with the
    lowest index. With \f$s\f$ pairs selected so far the score uses
    \f$\max(s - 1, 1)\f$ degrees of freedom.

    \param[in] predicted_measurements,n_frames,n_pairs predicted measurement
               per frame and pair, array of shape `(n_frames, n_pairs)`, for
               example FRET efficiencies or distances. The values must be
               finite; they are not checked.
    \param[in] rmsds,n_rmsd_rows,n_rmsd_cols RMSD between each two frames,
               array of shape `(n_frames, n_frames)`, usually in Angstrom
    \param[in] measurement_error expected absolute error of a measurement, in
               the unit of the predictions. Must be larger than 0; it is not
               checked.
    \param[in] max_pairs number of pairs to select. At most `n_pairs` pairs
               are selected.
    \param[in] unique_only `true` (default): a pair is selected at most once.
               `false`: a pair can be selected again and then counts as one
               more measurement of it.
    \param[in] diag_weight the diagonal weight of #IMP::bff::expected_rmsd.
               Default 0.99.
    \return `(pairs, decay)`. `pairs` holds the indices of the selected pairs
            in the order of selection, int array. `decay` holds the expected
            mean RMSD after each selected pair, double array of the same
            length, in the unit of `rmsds`; entry \f$s\f$ (from 0) uses
            \f$s + 1\f$ degrees of freedom. Both are empty when `n_frames`,
            `n_pairs` or `max_pairs` is 0 or less.
    \throw ValueException when rmsds is not of shape `(n_frames, n_frames)`
*/
IMPBFFEXPORT void select_probe_pairs(
        double* predicted_measurements, int n_frames, int n_pairs,
        double* rmsds, int n_rmsd_rows, int n_rmsd_cols,
        double measurement_error, int max_pairs,
        bool unique_only = true, double diag_weight = 0.99,
        int** out_pairs = 0, int* n_out_pairs = 0,
        double** out_decay = 0, int* n_out_decay = 0);

//! Select, one after the other, the labelling sites whose pairs best tell the frames of an ensemble apart.
/*!
    A greedy selection over sites, for samples in which one mutation gives
    several measured pairs, such as a homo-oligomer: in a dimer the sites
    {1, 2} give the pairs 1:1, 2:2 and 1:2. A pair counts as measured when
    both of its sites are selected. In each step every site that is not yet
    selected gets a score: the expected mean RMSD (#IMP::bff::expected_rmsd)
    that is left when all pairs that the site completes are added. Each such
    pair \f$p\f$ adds \f$(m_{ip} - m_{jp})^2 / \sigma^2\f$ to
    \f$\chi^2_{ij}\f$, as in #IMP::bff::select_probe_pairs. The site with the
    smallest score is selected, on a tie the one with the lowest index. With
    \f$n\f$ pairs measured so far and \f$n_{new}\f$ pairs added by the site
    the score uses \f$\max(n + n_{new} - 2, 1)\f$ degrees of freedom. A site
    is selected at most once. Only sites that occur in `pair_sites` are
    candidates.

    \param[in] predicted_measurements,n_frames,n_pairs predicted measurement
               per frame and pair, array of shape `(n_frames, n_pairs)`, for
               example FRET efficiencies or distances. The values must be
               finite; they are not checked.
    \param[in] rmsds,n_rmsd_rows,n_rmsd_cols RMSD between each two frames,
               array of shape `(n_frames, n_frames)`, usually in Angstrom
    \param[in] pair_sites,n_site_rows,n_site_cols the two site indices of
               each pair, int array of shape `(n_pairs, 2)`, values 0 or
               larger. A pair of a site with itself (the same site on two
               protomers) has the same index twice. The number of sites is
               the largest index plus 1.
    \param[in] measurement_error expected absolute error of a measurement, in
               the unit of the predictions. Must be larger than 0; it is not
               checked.
    \param[in] max_sites number of sites to select. At most the number of
               sites is selected.
    \param[in] diag_weight the diagonal weight of #IMP::bff::expected_rmsd.
               Default 0.99.
    \return `(sites, decay)`. `sites` holds the indices of the selected sites
            in the order of selection, int array. `decay` holds the expected
            mean RMSD after each selected site, double array of the same
            length, in the unit of `rmsds`; it uses \f$\max(n, 1)\f$ degrees
            of freedom for the \f$n\f$ pairs measured up to this site. Both
            are empty when `n_frames`, `n_pairs` or `max_sites` is 0 or less.
    \throw ValueException when rmsds is not of shape `(n_frames, n_frames)`
    \throw ValueException when pair_sites is not of shape `(n_pairs, 2)` or has a negative index
*/
IMPBFFEXPORT void select_probe_positions(
        double* predicted_measurements, int n_frames, int n_pairs,
        double* rmsds, int n_rmsd_rows, int n_rmsd_cols,
        int* pair_sites, int n_site_rows, int n_site_cols,
        double measurement_error, int max_sites,
        double diag_weight = 0.99,
        int** out_sites = 0, int* n_out_sites = 0,
        double** out_decay = 0, int* n_out_decay = 0);

IMPBFF_END_NAMESPACE

#endif //IMPBFF_PROBEPAIRSELECTION_H
