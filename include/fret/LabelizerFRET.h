#ifndef IMPBFF_LABELIZER_FRET_H
#define IMPBFF_LABELIZER_FRET_H

/**
 *  \file IMP/bff/fret/LabelizerFRET.h
 *  \brief The Labelizer FRET pair score: which two labelling sites make the
 *         most informative FRET assay.
 *
 * The per-residue score in `LabelizerScore.h` says whether a dye can be put
 * somewhere. This says whether a *pair* of places is worth measuring: a pair is
 * good when both sites are labelable and the distance between the dyes sits
 * where FRET is sensitive to it — near \f$R_0\f$ for one conformation, or far
 * apart between two conformations.
 *
 * Three ways of placing the dye are offered, and they are a cost ladder rather
 * than alternatives. #PROBE_MODEL_CBETA puts it on the Cbeta and costs nothing;
 * #PROBE_MODEL_ALPHA_CONE is the reference's analytic approximation of where the dye
 * mean ends up; #PROBE_MODEL_ACCESSIBLE_VOLUME builds the real cloud. The reference
 * screens every pair with a cheap method and rebuilds only the best few hundred
 * exactly (`fret_score.py:537`), and #labelizer_fret_pair_scores does the same.
 *
 * **On the reference's `weights` switch, which does not arise here.** Its
 * deployed backend calls `calc_fret_score(..., weights=False)`
 * (`backendapp/tasks.py:167`), running `removeWeights` to set every occupied
 * voxel of the LabelLib grid to 1 — a parameter its own documentation calls
 * "I DON'T KNOW" (`labelizer.py:279`). Measured here: #IMP::bff::get_av
 * already returns a uniformly weighted cloud (2327 points at a real site, one
 * distinct weight, exactly 1), so weighted and binarised are the same cloud
 * and there is nothing to switch. An option for it was written, measured to
 * change no distance by more than 0, and removed.
 *
 * **The accessible volume is the module's own.** The reference calls LabelLib,
 * which is banned here (owner rule, 2026-08-11); the cloud comes from
 * #IMP::bff::get_av and the distance from #IMP::bff::model_distance, so
 * there is one AV implementation in this package and this is not it.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */

#include <limits>

#include <IMP/bff/fret/LabelizerScore.h>
#include <IMP/bff/probe/ProbeAccessibleVolume.h>

IMPBFF_BEGIN_NAMESPACE

//! How the dye position a pair distance is measured between is obtained.
enum ProbeModel {
    //! The Cbeta itself. No dye model at all; the reference's `SIMPLE`.
    PROBE_MODEL_CBETA = 0,
    //! The reference's `GEBHARDT` analytic mean position; see
    //! #labelizer_alpha_cone_mean_position.
    PROBE_MODEL_ALPHA_CONE = 1,
    //! A real accessible volume, through #IMP::bff::get_av. The
    //! reference's `KALININ`, with its LabelLib call replaced.
    PROBE_MODEL_ACCESSIBLE_VOLUME = 2
};

//! The dye and pair settings a FRET pair score needs.
struct IMPBFFEXPORT LabelizerFRETOptions {
    //! Which dye model the screen uses.
    ProbeModel probe_model;
    //! Which dye model the refinement uses; the reference refines with AVs.
    ProbeModel refine_probe_model;
    //! How many top-scoring pairs are recomputed with \p refine_probe_model.
    //! Zero refines nothing.
    int n_refine;
    //! Forster radius, Angstrom. Derive it with
    //! #IMP::bff::forster_radius rather than guessing.
    double forster_radius;
    //! Sites whose combined label score is below this are not paired at all
    //! (`config.py`, `LS_THRESHOLD`).
    double label_score_threshold;
    //! Linker length and width, Angstrom.
    double linker_length, linker_width;
    //! The three dye radii, Angstrom.
    double r1, r2, r3;
    //! AV grid spacing, Angstrom.
    double grid_resolution;
    //! Which pair distance the accessible-volume model reports: `"Rmp"` (the
    //! distance between the two mean positions), `"RDAMean"`
    //! (\f$\langle R_{DA}\rangle\f$) or `"RDAMeanE"` (\f$R_E\f$, the
    //! FRET-averaged distance).
    /*!
        **`RDAMeanE` is the default because it is what the reference reports.**
        Its `effDistance` inverts the mean *efficiency*
        (`label_lib_functions.py:138`), and that is not the distance between
        the mean positions. \f$R_{mp} \le \langle R_{DA}\rangle\f$ always
        holds: averaging a distance over two distributions cannot fall below
        the distance between their means (Jensen). \f$R_E\f$ has no fixed
        place: \f$E(R)\f$ is concave below about \f$0.95 R_0\f$ and convex
        above it, so \f$R_E\f$ is longer than \f$\langle R_{DA}\rangle\f$ at
        short distances, close to it near \f$R_0\f$, and shorter -- even
        shorter than \f$R_{mp}\f$ -- at long ones. Measured on real
        sites here the spread is **2.2 to 3.0 Angstrom**, and since the pair
        score peaks sharply at \f$R = R_0\f$ that is a large error in the
        quantity being ranked.

        Ignored by #PROBE_MODEL_CBETA and #PROBE_MODEL_ALPHA_CONE, which place a *point*
        and so have only one distance to report — as the reference's `SIMPLE`
        and `GEBHARDT` also do.
    */
    std::string distance_type;
    //! Neighbour radius the alpha cone measures burial over
    //! (`config.py`, `AV_CALC_RADIUS`).
    double alpha_cone_radius;
    //! The alpha cone's offset; negative derives it as the reference does.
    double alpha_cone_offset;
    //! Published or corrected arithmetic; see #LabelizerModel.
    LabelizerModel model;
    //! Restrict pairs to one donor chain and one acceptor chain.
    /*!
        Empty (the default) pairs every labelable site with every other,
        whatever chain they are in, which is what this module did before these
        fields existed. Set both and only pairs with the first site in
        \p donor_chain and the second in \p acceptor_chain survive.

        This is what makes a **homodimer** screen possible. A single-cysteine
        mutation puts the same residue on both protomers, so the only
        intermolecular distance that exists is i(A)-i(B); with the chains
        unset those pairs are drowned in intra-protomer ones, and on a
        structure with more than one copy of the assembly they are mixed with
        lattice contacts that are not biology at all. The reference Python
        carried exactly this argument (`fret_score.py:479`, filter at `:728`)
        and it was not ported.
    */
    std::string donor_chain, acceptor_chain;
    //! How the chains of the second conformation map onto the first.
    /*!
        Empty (the default) means the two files use the same chain names, which
        is the usual case. Give it when they do not: `{"A", "E"}, {"B", "F"}`
        reads state 1's chain A as state 2's chain E.
    */
    std::map<std::string, std::string> chain_map;

    //! The factor on IMP's atom radii as the obstacle set of a site's
    //! accessible volume (#IMP::bff::AV_DEFAULT_RADIUS_SCALE).
    double radius_scale;

    //! The allowed sphere around the attachment point, A; negative derives it
    //! from the linker width as FPS does (`LinkerInitialSphere`, half the width).
    double allowed_sphere_radius;

    //! Put a voxel centre on each site's attachment point (FPS's and
    //! LabelLib's grid) rather than on the absolute lattice; see
    //! #IMP::bff::get_av. On by default: where an attachment point falls
    //! inside an absolute voxel is arbitrary, and on labelizer's refinement it
    //! doubled the scatter of a distance under a rotation of the structure.
    bool lattice_on_source;

    //! Count the structure's environment in the alpha cone's neighbour
    //! centroid (#labelizer_alpha_cone_mean_position): the atoms of
    //! #LabelizerStructure::environment_xyz -- ligands, ions, nucleic acids,
    //! partner molecules recorded as HETATM -- but never its waters
    //! (#labelizer_is_water) or ions (#labelizer_is_ion). Off (the default, as before 2026-12-22): the
    //! residues alone. The accessible volume needs no switch: its obstacles
    //! (#IMP::bff::labelling_site_obstacles) are every atom of the file but
    //! the waters already.
    bool alpha_cone_environment;

    //! The monatomic ions of the file (#labelizer_is_ion, HETATM records) as
    //! obstacles of a site's accessible volume (#labelizer_site_av). On by
    //! default (FPS's obstacles: every atom but the solvent); labelizer.org
    //! turns it off (owner, 2026-12-23: ions count as waters do).
    bool obstacle_ions;

    LabelizerFRETOptions()
        : probe_model(PROBE_MODEL_ALPHA_CONE),
          refine_probe_model(PROBE_MODEL_ACCESSIBLE_VOLUME), n_refine(300),
          forster_radius(52.0), label_score_threshold(0.5),
          // The AV defaults every door shares (ProbeAccessibleVolumeDefaults.h):
          // the refinement is a three-radius AV, so it takes FPS's AV3 radii.
          // Owner, 2026-10-11: "all use same defaults". The reference's own dye
          // (`config.py`, radii 9/4.5/1.5 on a 1.5 A grid) is what these were.
          linker_length(AV_DEFAULT_LINKER_LENGTH), linker_width(AV_DEFAULT_LINKER_WIDTH),
          r1(AV_DEFAULT_AV3_RADIUS1), r2(AV_DEFAULT_AV3_RADIUS2), r3(AV_DEFAULT_AV3_RADIUS3),
          grid_resolution(AV_DEFAULT_SIMULATION_GRID_RESOLUTION), distance_type("RDAMeanE"),
          alpha_cone_radius(20.0), alpha_cone_offset(-1.0),
          model(LABELIZER_MODEL_PUBLISHED), radius_scale(AV_DEFAULT_RADIUS_SCALE),
          allowed_sphere_radius(-1.0), lattice_on_source(true),
          alpha_cone_environment(false), obstacle_ions(true) {}
};

//! One scored pair of labelling sites.
struct IMPBFFEXPORT LabelizerFRETPairScore {
    //! The two positions, as `_flr_poly_probe_position` names a position.
    std::string asym_id_1, asym_id_2;
    int seq_id_1, seq_id_2;
    //! The insertion codes of the two positions, empty when blank.
    std::string insertion_code_1, insertion_code_2;
    //! The FRET pair score.
    double value;
    //! The dye-dye distance, Angstrom. With two conformations, the first.
    double distance;
    //! The second conformation's distance; NaN when there is only one.
    double distance_2;
    //! The joined label score of the two sites.
    double joined_label_score;
    //! Which dye model produced `distance`, so a refined row is
    //! distinguishable from a screened one.
    ProbeModel probe_model;

    LabelizerFRETPairScore()
        // `distance_2` defaults to NaN, not 0: zero is a perfectly plausible
        // distance and would be read as an efficiency of 1, so "there is no
        // second conformation" must not look like "the two dyes coincide".
        : seq_id_1(0), seq_id_2(0), value(0.0), distance(0.0),
          distance_2(std::numeric_limits<double>::quiet_NaN()),
          joined_label_score(0.0), probe_model(PROBE_MODEL_CBETA) {}
    IMP_SHOWABLE_INLINE(LabelizerFRETPairScore,
                        out << "LabelizerFRETPairScore(" << asym_id_1 << seq_id_1
                            << insertion_code_1 << "_" << asym_id_2 << seq_id_2
                            << insertion_code_2 << "=" << value << ")");
};
IMP_VALUES(LabelizerFRETPairScore, LabelizerFRETPairScores);

// ---------------------------------------------------------------------------
// The scores
// ---------------------------------------------------------------------------

//! The combined label score of the sites of a pair.
/*!
    Under #LABELIZER_MODEL_PUBLISHED this is `prod(scores) ** 0.5`, the published
    definition (eqs. 5 and 6 of the paper; `fret_score.py:220`). It is the
    geometric mean only when there are two scores. With the four scores of a
    two-conformation pair it is the geometric mean *squared*, so the one- and
    two-conformation pair scores are not on a common scale.
    #LABELIZER_MODEL_CORRECTED uses `prod(scores) ** (1/N)`, which departs from
    the paper for two conformations.

    \param[in] scores the label scores of the sites, two or four of them
    \param[in] model which arithmetic
*/
IMPBFFEXPORT double labelizer_joined_label_score(const std::vector<double>& scores,
                                          LabelizerModel model = LABELIZER_MODEL_PUBLISHED);

//! The pair score of one conformation: best when the efficiency is one half.
/*! \f$jls \cdot (1 - 2|E - 0.5|)\f$ (`fret_score.py:263`). A pair is most
    informative where the transfer efficiency responds most steeply to the
    distance, which is at \f$R \approx R_0\f$. */
IMPBFFEXPORT double labelizer_pair_score_single(double joined_label_score,
                                         double distance,
                                         double forster_radius);

//! The pair score of two conformations: best when the efficiency changes most.
/*! \f$jls \cdot |E(d_1) - E(d_2)|\f$ (`fret_score.py:225`). */
IMPBFFEXPORT double labelizer_pair_score_double(double joined_label_score,
                                         double distance_1, double distance_2,
                                         double forster_radius);

//! The negative-control pair score: a pair that should *not* change.
/*!
    \f$jls \cdot (1 - |1 - (E_1 + E_2)|) \cdot \max(0, 1 - 20|E_1 - E_2|)\f$
    (`fret_score.py:243`) — rewarding a mid-range mean efficiency and punishing
    any change in it. The reference computes this and then discards it, the
    line that would have stored it being commented out at `fret_score.py:528`;
    it is exposed here because a control pair is a real experimental need and
    the formula was already written.
*/
IMPBFFEXPORT double labelizer_pair_score_negative_control(double joined_label_score,
                                                   double distance_1,
                                                   double distance_2,
                                                   double forster_radius);

// ---------------------------------------------------------------------------
// Where the dye is
// ---------------------------------------------------------------------------

//! The reference's analytic estimate of the dye's mean position.
/*!
    An "alpha cone": the dye mean is placed along the outward direction — from
    the centroid of the atoms near the site (and, with
    #LabelizerFRETOptions::alpha_cone_environment, of the environment's atoms
    but its waters) towards the Cbeta — at a distance
    that shrinks as the site becomes buried (`fret_score.py:326`):

    \f[
        \mathrm{mean} = c_\beta + \left(\tfrac{3}{4} - \frac{d}{R}\right)
                        (\ell + \mathrm{off})\,\hat{n}
    \f]

    where \f$d\f$ is the distance from the Cbeta to the centroid of the atoms
    within \f$R\f$ of it, \f$\ell\f$ the linker length, and the offset, when
    not given, is \f$b + 0.54\ell - 0.0225\ell^2\f$ with
    \f$b = \max(1.7,\, 2\min(r_i) - 1.7)\f$ — an empirical fit of how far the
    linker actually reaches.

    It costs one neighbour search where an accessible volume costs a grid
    search, which is what makes screening every pair of a protein affordable.

    \param[in] s the structure
    \param[in] residue index into `s.residues`
    \param[in] options the linker and cone settings
    \param[out] out_view,n_out_view three coordinates, or zero-length when the
                residue has no placeable Cbeta
*/
IMPBFFEXPORT void labelizer_alpha_cone_mean_position(const LabelizerStructure& s, int residue,
                                              const LabelizerFRETOptions& options,
                                              double** out_view,
                                              int* n_out_view);

//! The dye mean position at one site, by whichever model is asked for.
/*!
    \param[in] s the structure
    \param[in] pdb_path the same structure on disk; the accessible volume
               builder is a structure-level front door and reads it
    \param[in] residue index into `s.residues`
    \param[in] options which model, and its parameters
    \param[out] out_view,n_out_view three coordinates, or zero-length when the
                site cannot carry a dye — a buried site whose volume comes back
                empty returns nothing rather than a fabricated position
*/
IMPBFFEXPORT void labelizer_probe_mean_position(const LabelizerStructure& s,
                                       const std::string& pdb_path, int residue,
                                       const LabelizerFRETOptions& options,
                                       double** out_view, int* n_out_view);

// ---------------------------------------------------------------------------
// The pairs
// ---------------------------------------------------------------------------

//! Score every pair of labelable sites of one structure.
/*!
    Sites whose combined label score is below
    #LabelizerFRETOptions::label_score_threshold are dropped before pairing, so the
    cost is quadratic in the *labelable* sites rather than in the residues.

    Pairs are screened with #LabelizerFRETOptions::probe_model and the top
    #LabelizerFRETOptions::n_refine are then recomputed with
    #LabelizerFRETOptions::refine_probe_model. **Each site's dye position is computed
    once and reused**; the reference rebuilds the inner site's accessible
    volume inside the inner loop (`fret_score.py:653`), which makes its exact
    mode quadratic in AV builds rather than linear. That is a pure cost
    difference and changes no number, so it is not behind #LabelizerModel.

    **A site without an accessible volume pairs with nothing.** When the
    volume model is the screen's, a site whose volume is empty (no dye fits)
    is left out before pairing; when it is the refinement's, a top pair with
    such a site is removed from the result. Until 2026-12-20 those pairs were
    measured between the two attachment points and ranked with the volume
    rows (flagged #PROBE_MODEL_CBETA). Every row's `probe_model` is therefore
    the model its distance came from: the refinement's for the refined rows,
    the screen's for the rest.

    \param[in] pdb_path the structure
    \param[in] label_scores combined scores by residue key, from
               #IMP::bff::labelizer_combined_by_key
    \param[in] options the dye, the pair filter and the arithmetic
    \return the pairs, highest score first
*/
IMPBFFEXPORT std::vector<LabelizerFRETPairScore> labelizer_fret_pair_scores(
        const std::string& pdb_path,
        const std::map<std::string, double>& label_scores,
        const LabelizerFRETOptions& options);

//! Score every pair across two conformations of the same molecule.
/*!
    The pair score is the *change* in transfer efficiency, so this is the mode
    that answers "which pair would report on this conformational change".
    Positions are matched by chain and residue number between the two
    structures (#LabelizerFRETOptions::chain_map renames chains), so the two
    files must share a numbering.

    Screening and refinement work as in #labelizer_fret_pair_scores: the
    pairs are screened with #LabelizerFRETOptions::probe_model, and the top
    #LabelizerFRETOptions::n_refine are rebuilt with
    #LabelizerFRETOptions::refine_probe_model in *both* conformations, so
    `distance`, `distance_2` and the score of a refined row all come from the
    refinement's model.

    \param[in] pdb_path_1,pdb_path_2 the two conformations
    \param[in] label_scores_1,label_scores_2 combined scores for each
    \param[in] options the dye, the pair filter and the arithmetic
    \return the pairs, highest score first
*/
IMPBFFEXPORT std::vector<LabelizerFRETPairScore> labelizer_pair_scores_two_states(
        const std::string& pdb_path_1, const std::string& pdb_path_2,
        const std::map<std::string, double>& label_scores_1,
        const std::map<std::string, double>& label_scores_2,
        const LabelizerFRETOptions& options);

//! The change in Cbeta-Cbeta distance between two conformations.
/*!
    A residue-by-residue map of how far apart two positions move, which is what
    a conformational change looks like before any dye is involved
    (`fret_score.py:920`).

    The matrix is indexed by residue number, so it describes **one chain**,
    and a residue with an insertion code (`52A`) has no row: it is left out,
    not folded onto residue 52.
    Leaving \p chain empty on a multimer folds every chain onto the same index
    and the map is meaningless -- give the chain.

    \param[in] s1,s2 the two conformations
    \param[in] chain which chain to map; empty takes every residue, which is
               only correct for a single-chain structure
    \param[out] out_view,n_out_view a square matrix, row-major, over the union
                of the residue numbers present; a position missing from either
                structure is zero
    \return the residue number the matrix starts at, so a row index can be
            turned back into a position
*/
IMPBFFEXPORT int labelizer_cbeta_difference_map(const LabelizerStructure& s1,
                                         const LabelizerStructure& s2,
                                         double** out_view, int* n_out_view,
                                         const std::string& chain = "");

// -------- the accessible volume of a site --------

//! The accessible volume of a dye at one labelling site.
/*!
    The volume every accessible-volume site of the pair screen is built from,
    the same in the IMP module build and the standalone core:

    * the obstacles are #IMP::bff::labelling_site_obstacles -- first model, no
      solvent (ligands and ions stay), one alternate location per atom
      (highest occupancy, first on a tie), the labelled residue's side chain
      removed beyond the Cbeta -- at IMP's radii times
      #LabelizerFRETOptions::radius_scale;
    * the allowed sphere around the attachment point is
      #LabelizerFRETOptions::allowed_sphere_radius, FPS's
      `LinkerInitialSphere` (half the linker width) by default;
    * the attachment point is the Cbeta; a glycine, or a residue whose Cbeta
      is missing, takes the ideal Cbeta built from N, CA and C
      (#labelizer_cbeta_position, the reference's virtual Cbeta), not the
      C-alpha;
    * the lattice has a node on the attachment point
      (#LabelizerFRETOptions::lattice_on_source, on by default);
    * the dye is the options' three radii, and the cloud keeps FPS's AV3
      weights (a voxel reached by k of the three spheres weighs k/3) -- it is
      not flattened to one, which would turn an AV3 into the AV1 of its
      smallest radius.

    Until 2026-12-20 the screen built its volumes through a replaceable door:
    the core's road read *every* record (crystal waters and all alternate
    locations as obstacles, the labelled side chain in place), and the IMP
    road that the module build installed at load (#get_av_from_structure)
    flattened the AV3 weights. The pip core, which is what labelizer's image
    installs, never had the IMP road at all.

    \param[in] pdb_path the structure
    \param[in] chain,seq_id the labelled residue
    \param[in] options the dye, the grid and the obstacle settings
    \param[in] insertion_code the labelled residue's insertion code, empty for
               none: `52A` is \p seq_id 52 with insertion code `A`, and `52`
               is residue 52 without one
    \throw ValueException when the residue has no Cbeta and lacks N, CA or C
*/
IMPBFFEXPORT ProbeAccessibleVolume labelizer_site_av(const std::string& pdb_path,
                                                    const std::string& chain, int seq_id,
                                                    const LabelizerFRETOptions& options,
                                                    const std::string& insertion_code = "");

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_LABELIZER_FRET_H
