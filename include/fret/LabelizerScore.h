#ifndef IMPBFF_LABELIZER_SCORE_H
#define IMPBFF_LABELIZER_SCORE_H

/**
 *  \file IMP/bff/fret/LabelizerScore.h
 *  \brief The Labelizer label-site score: the fitted likelihood tables, the
 *         seven per-residue parameters, and the weighted geometric mean that
 *         combines them.
 *
 * A 1:1 port of the model published as Gebhardt *et al.*, *Nat. Commun.* **16**,
 * 4147 (2025), whose reference implementation is the Python package
 * `labelizer`. The structural inputs are in
 * #IMP::bff::labelizer_read_structure and its neighbours in `LabelizerFeatures.h`;
 * this header is the model on top of them.
 *
 * Two things about it are easy to get wrong and are therefore stated here.
 *
 * **A parameter score is a likelihood ratio, not a probability.** Each table
 * holds \f$P(\mathrm{labelable} \mid s) / P(\mathrm{labelable})\f$ binned over
 * the observable, so values run from 0 to about 3.9 and the combined score is
 * unbounded above. A cysteine on a surface loop exceeds 2 easily, and the
 * `LS_THRESHOLD` of 0.5 the pair layer filters on is a threshold on that
 * unbounded quantity.
 *
 * **The published arithmetic is the default.** #LabelizerModel selects; see its
 * documentation for what differs. The default is #LABELIZER_MODEL_PUBLISHED, so a
 * caller who asks for nothing gets the numbers in the paper.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */

#include <IMP/bff/fret/LabelizerFeatures.h>

IMPBFF_BEGIN_NAMESPACE

// ---------------------------------------------------------------------------
// Which arithmetic
// ---------------------------------------------------------------------------

//! Reproduce the published arithmetic, or a variant with one scale.
/*!
    Two choices change a number; #LABELIZER_MODEL_PUBLISHED takes both as the
    paper's values were computed.

    1. The joined label score of a pair is the square root of the product of
       its label scores. That is the published definition (eqs. 5 and 6 of the
       paper; `fret_score.py:220`). For a two-residue, one-conformation pair it
       is the geometric mean; for the four values of a two-conformation pair
       it is the geometric mean *squared*, so the single- and
       double-conformation scores are not on the same scale.
       #LABELIZER_MODEL_CORRECTED takes `prod() ** (1/N)` and departs from the
       paper here.
    2. A parameter whose weight is zero is still evaluated, and if its value
       is exactly `0.0` it zeroes the whole labeling score
       (`labeling_score.py:166`). Weight zero does not mean "ignored". This is
       a defect of the reference implementation.

    A second defect of the reference is not reproduced: the excluded amino acid
    of the exclusion term is configurable there, written to `bad_aa` and read
    from `self.aa`, so it is always methionine (`labelizer.py:233`). Here the
    excluded residue is #LabelizerOptions::exclusion_residue in both models,
    methionine by default, so the published numbers are unchanged.

    Two further reference defects are not selectable because they make the code
    raise rather than compute, and are ported as fixed: the tryptophan and
    charge terms call their base `set_up` without a table name and fail on load
    (`tryptophan_proximity.py:40`, `charge_environment.py:63`), and the
    accessible-volume guard tests its import the wrong way round
    (`fret_score.py:121`). Both are noted where they occur.
*/
enum LabelizerModel {
    //! The arithmetic the paper's numbers were computed with. The default.
    LABELIZER_MODEL_PUBLISHED = 0,
    //! The geometric mean of a pair's label scores, and weight zero ignored.
    LABELIZER_MODEL_CORRECTED = 1
};

// ---------------------------------------------------------------------------
// The fitted tables
// ---------------------------------------------------------------------------

//! One fitted likelihood-ratio table, as the reference ships it.
/*!
    The reference encodes the domain in the first character of the table name:
    `C_` is categorical and its keys are strings, `N_` and `I_` are numeric and
    their keys are bin centres (`labeling_parameter.py:198`).

    A numeric lookup is **nearest bin centre, with no interpolation**
    (`labeling_parameter.py:184`), which is reproduced exactly: interpolating
    would be smoother and would not be this model.
*/
struct IMPBFFEXPORT LabelizerTable {
    //! The table name, e.g. `"C_SS1_SS"`.
    std::string name;
    //! True when the keys are strings rather than bin centres.
    bool categorical;
    //! Categorical entries.
    std::map<std::string, double> by_key;
    //! Numeric bin centres, ascending, and their values.
    std::vector<double> bins;
    std::vector<double> values;

    LabelizerTable() : categorical(false) {}
    IMP_SHOWABLE_INLINE(LabelizerTable, out << "LabelizerTable(" << name << ")");
};
IMP_VALUES(LabelizerTable, LabelizerTables);

//! Load a fitted table by name from the shipped data directory.
/*!
    Cached on the name: a scoring run reads each table once however many
    residues it scores.

    \param[in] name e.g. `"C_CR1_Name"`, without the `_P_l_after_s.json` suffix
    \return the table
    \throw IOException when no such table ships
*/
IMPBFFEXPORT const LabelizerTable& labelizer_load_table(const std::string& name);

//! Every fitted table that ships, by name.
IMPBFFEXPORT std::vector<std::string> labelizer_available_tables();

//! Gives the value of a numeric score table at the bin nearest to an observable.
/*! Takes the entry of `table.values` whose bin centre in `table.bins` is
    closest to `value`. The values are not interpolated. When two centres
    are equally close, the one with the lower index is taken.

    \param[in] table numeric table with bin centres and values, for example
               from #IMP::bff::labelizer_load_table
    \param[in] value observable in the unit of the bin centres
    \return the table value of the nearest bin, a likelihood ratio without
            unit; 0 when the table has no bins (a categorical table)
*/
IMPBFFEXPORT double labelizer_lookup(const LabelizerTable& table, double value);

//! Look a categorical observable up in a table.
/*! \throw ValueException when the key is not in the table */
IMPBFFEXPORT double labelizer_lookup_key(const LabelizerTable& table, const std::string& key);

//! The one-letter code of a three-letter residue name, or `'X'`.
IMPBFFEXPORT char labelizer_one_letter(const std::string& comp_id);

// ---------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------

//! One term of the label score: which parameter, which table, what weight.
struct IMPBFFEXPORT LabelizerParameter {
    //! The reference's two-letter tag: `cs se ss ce tp cr me`.
    std::string tag;
    //! The fitted table this term reads, empty when the term is hard-coded.
    std::string table;
    //! The weight, an **integer repeat count** in the geometric mean.
    int weight;

    LabelizerParameter() : weight(0) {}
    LabelizerParameter(const std::string& t, const std::string& tb, int w)
        : tag(t), table(tb), weight(w) {}
    IMP_SHOWABLE_INLINE(LabelizerParameter,
                        out << "LabelizerParameter(" << tag << ", w=" << weight << ")");
};
IMP_VALUES(LabelizerParameter, LabelizerParameters);

//! Gives the terms of the label score as published in Gebhardt et al., 2025, Nat. Commun.
/*! Six terms, each with tag, table and weight: conservation (`cs`, table
    `N_CS2_Score`, weight 1), solvent exposure (`se`, table
    `N_SE11_MEAN_SURFACE_DIST`, weight 1), tryptophan proximity (`tp`, no
    table, weight 0), cysteine resemblance (`cr`, table `C_CR1_Name`,
    weight 1), secondary structure (`ss`, table `C_SS1_SS`, weight 1) and
    charge environment (`ce`, no table, weight 0). The weight is the number
    of times a term enters the geometric mean of the label score.

    \return list of six #IMP::bff::LabelizerParameter in the order given
            above
*/
IMPBFFEXPORT std::vector<LabelizerParameter> labelizer_model_paper();

//! How the `se` and `me` terms measure residue depth.
enum LabelizerDepth {
    //! #labelizer_residue_depth: probe spheres rolled over the residues'
    //! atoms. The default; the native score's pins are taken with it.
    LABELIZER_DEPTH_PROBE = 0,
    //! #labelizer_ses_depth: the solvent-excluded surface with MSMS's radii,
    //! what labelizer.org measures (probe 1.5 A there). Reads
    //! #LabelizerStructure::environment when #LabelizerOptions asks for it.
    LABELIZER_DEPTH_SES = 1
};

//! What the scoring run may be told, beyond the model itself.
struct IMPBFFEXPORT LabelizerOptions {
    //! Published or corrected arithmetic.
    LabelizerModel model;
    //! Rolling-probe radius for the surface terms, Angstrom.
    double probe_radius;
    //! Unit-sphere samples per atom for the surface terms.
    int n_sphere_points;
    //! Exclusion term: the contact distance between C-alpha atoms, Angstrom.
    double exclusion_distance;
    //! Exclusion term: the exposure above which the excluded residue counts.
    double exclusion_exposure;
    //! Exclusion term: which residue is excluded (three-letter, as
    //! #LabelizerResidue::comp_id), in every #LabelizerModel. Methionine by
    //! default, which is what the published implementation always used.
    std::string exclusion_residue;
    //! How the `se` and `me` terms measure depth; #LABELIZER_DEPTH_PROBE by default.
    LabelizerDepth depth;
    //! Under #LABELIZER_DEPTH_SES: the `se` term's surface includes the
    //! structure's environment (#LabelizerStructure::environment_xyz:
    //! ligands, ions, nucleic acids, waters). On by default; a structure
    //! without an environment is unaffected.
    bool depth_environment;
    //! Under #LABELIZER_DEPTH_SES: the exposure of the `me` term's excluded
    //! residues is measured on a surface that includes the environment. On by
    //! default; labelizer.org measured it on the residues alone until 2026-12-21.
    bool exclusion_environment;
    //! With #exclusion_environment: the waters of the environment are part of
    //! the `me` term's surface too. On by default; labelizer.org leaves them
    //! out (owner, 2026-12-21: DNA, ligands and bound peptides count, waters
    //! do not). The environment's monatomic ions (#labelizer_is_ion) follow
    //! the waters (owner, 2026-12-23).
    bool exclusion_waters;
    //! Score the terms that do not need a C-alpha (`cs`, `cr`, `ss`, and `se`
    //! by mean depth or accessibility) for a residue without one, as
    //! labelizer.org does. Off by default: such a residue is `unresolved`.
    bool score_without_ca;
    //! Half-sphere radius the tryptophan and charge terms weight exposure by.
    double hse_radius;
    //! The structure is a predicted model whose B-factor column holds a
    //! per-residue confidence (AlphaFold's pLDDT): #labelizer_score_structure
    //! then adds a `model_confidence` row per residue (the C-alpha's value).
    //! It never enters the combined label score; the network design reads it
    //! (#labelizer_confidence_by_key, #IMP::bff::probe_pair_confidence_costs,
    //! #IMP::bff::ElasticNetworkModes). Off for crystal structures, whose
    //! B-factor means something else.
    bool bfactor_is_confidence;

    LabelizerOptions()
        : model(LABELIZER_MODEL_PUBLISHED), probe_radius(1.4), n_sphere_points(590),
          exclusion_distance(6.0), exclusion_exposure(0.4),
          exclusion_residue("MET"), depth(LABELIZER_DEPTH_PROBE), depth_environment(true),
          exclusion_environment(true), exclusion_waters(true), score_without_ca(false), hse_radius(13.0),
          bfactor_is_confidence(false) {}
};

// ---------------------------------------------------------------------------
// The result
// ---------------------------------------------------------------------------

//! One score at one position — a row of `_mmfdb_label_score`.
/*!
    The field names are the MMFDB dictionary's, so a table of these *is* the
    artifact it will be written as, with no second naming convention in
    between.

    A position that was not scored carries **no value**: `status` says why, and
    `value` must not be read. The reference writes `-1` for "excluded" and `0`
    for "no contribution" into the same column, which is why a consumer of its
    CSVs cannot tell a deliberately excluded residue from a genuinely zero
    score, nor either from a real value that happens to be zero.
*/
struct IMPBFFEXPORT LabelizerScore {
    //! `_mmfdb_label_score.asym_id` — the chain, as the file names it.
    std::string asym_id;
    //! `_mmfdb_label_score.seq_id` — the residue number.
    int seq_id;
    //! `_mmfdb_label_score.pdbx_PDB_ins_code` — the insertion code, empty
    //! when the residue has none (`52A`: #seq_id 52, insertion code `A`).
    std::string insertion_code;
    //! `_mmfdb_label_score.comp_id` — the residue name.
    std::string comp_id;
    //! `_mmfdb_label_score.score_type` — a dictionary term, e.g.
    //! `"solvent_exposure"`, `"combined"`.
    std::string score_type;
    //! `_mmfdb_label_score.value`. Meaningful only when `status == "scored"`.
    double value;
    //! `_mmfdb_label_score.status` — `scored`, `excluded`, `unresolved` or
    //! `unavailable`.
    std::string status;

    LabelizerScore() : seq_id(0), value(0.0), status("unavailable") {}
    IMP_SHOWABLE_INLINE(LabelizerScore, out << "LabelizerScore(" << asym_id << seq_id
                                     << insertion_code << " "
                                     << score_type << "=" << value << ")");
};
IMP_VALUES(LabelizerScore, LabelizerScores);

//! Gives the full name of a score for its two-letter tag.
/*! `cs` gives `conservation`, `se` `solvent_exposure`, `ss`
    `secondary_structure`, `ce` `charge_environment`, `tp`
    `tryptophan_proximity`, `cr` `cysteine_resemblance`, `me`
    `methionine_exclusion`, and `combined` gives `combined`. The full names
    are the values of `score_type` in a #IMP::bff::LabelizerScore.

    \param[in] tag two-letter tag of a term, or `combined`
    \return the full name
    \throw IMP::ValueException for any other tag
*/
IMPBFFEXPORT std::string labelizer_score_type(const std::string& tag);

// ---------------------------------------------------------------------------
// The parameters
// ---------------------------------------------------------------------------

//! Every per-residue parameter score of one structure, tidy.
/*!
    One row per (position, parameter) for each parameter in \p model, whatever
    its weight — the reference evaluates weight-zero terms too, and under
    #LABELIZER_MODEL_PUBLISHED that is load-bearing.

    \param[in] s the structure
    \param[in] model the terms to evaluate; see #labelizer_model_paper
    \param[in] options probe radii, exclusion settings, and the arithmetic
    \param[in] conservation grades by residue key, from #labelizer_read_consurf; an
               empty map leaves every conservation row `unavailable`
    \param[in] secondary_structure one DSSP code per residue of \p s, from a
               DSSP program the caller ran (labelizer.org runs mkdssp); a code
               the table does not know (`?` for none) leaves the position
               `unavailable`. Empty: #labelizer_dssp.
    \return the parameter scores
*/
IMPBFFEXPORT std::vector<LabelizerScore> labelizer_parameter_scores(
        const LabelizerStructure& s, const std::vector<LabelizerParameter>& model,
        const LabelizerOptions& options,
        const std::map<std::string, double>& conservation,
        const std::string& secondary_structure = std::string());

//! The same, with every ConSurf field per residue.
/*! From #labelizer_read_consurf_records or #labelizer_conservation_from_msa;
    enables the conservation tables beyond `N_CS2_Score` (interval bounds,
    colour grade, residue variety). */
IMPBFFEXPORT std::vector<LabelizerScore> labelizer_parameter_scores(
        const LabelizerStructure& s, const std::vector<LabelizerParameter>& model,
        const LabelizerOptions& options,
        const std::map<std::string, LabelizerConservation>& conservation,
        const std::string& secondary_structure = std::string());

//! The combined label score per position, from parameter scores.
/*!
    The weighted geometric mean, with the weight acting as an **integer repeat
    count** rather than an exponent (`labeling_score.py:187`): a term of weight
    3 is multiplied in three times and the root is over the total count. For
    integer weights this equals the exponent form; the reference offers no
    other, and `harmonic` raises there.

    Two statuses propagate rather than becoming numbers. A position where any
    term is `unavailable` is `unavailable`. A position where any term is
    exactly zero scores zero — the published zero-veto, which is how the
    exclusion term vetoes a site.

    \param[in] parameter_scores the output of #labelizer_parameter_scores
    \param[in] model the same model, for the weights
    \param[in] options for #LabelizerModel
    \return one `combined` row per position
*/
IMPBFFEXPORT std::vector<LabelizerScore> labelizer_labeling_score(
        const std::vector<LabelizerScore>& parameter_scores,
        const std::vector<LabelizerParameter>& model, const LabelizerOptions& options);

//! Score a structure end to end: features, parameters, and the combination.
/*!
    The convenience door, and what the program and the examples call.

    \param[in] pdb_path the structure
    \param[in] model the terms; see #labelizer_model_paper
    \param[in] options the settings
    \param[in] conservation_path a ConSurf `.grades` table or B-factor PDB, an
               alignment (`.fasta`, `.fa`, `.fas`, `.faa`, `.afa`, `.a2m`, `.a3m`,
               `.msa`: conservation computed natively, as ConSurf does), a
               sequence database (`.pto`, or `db:NAME` for one the settings
               name, `db:` for their default: ConSurf end to end, see
               #labelizer_conservation_from_database), or empty
    \return the parameter rows followed by the `combined` rows
    \throw IOException when a file cannot be read
*/
IMPBFFEXPORT std::vector<LabelizerScore> labelizer_score_structure(
        const std::string& pdb_path, const std::vector<LabelizerParameter>& model,
        const LabelizerOptions& options, const std::string& conservation_path = "");

//! The combined score per residue key, for the pair layer.
/*! \param[in] scores rows from #labelizer_score_structure or #labelizer_labeling_score
    \return #labelizer_residue_key -> value, only for positions with `status`
            `scored` */
IMPBFFEXPORT std::map<std::string, double> labelizer_combined_by_key(
        const std::vector<LabelizerScore>& scores);

//! The model confidence per residue key (pLDDT for an AlphaFold model), from
//! the `model_confidence` rows #labelizer_score_structure adds with
//! #LabelizerOptions::bfactor_is_confidence; empty without them.
IMPBFFEXPORT std::map<std::string, double> labelizer_confidence_by_key(
        const std::vector<LabelizerScore>& scores);

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_LABELIZER_SCORE_H
