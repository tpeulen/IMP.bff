#ifndef IMPBFF_LABELIZER_IO_H
#define IMPBFF_LABELIZER_IO_H

/**
 *  \file IMP/bff/fret/LabelizerIO.h
 *  \brief A scored structure as one `.mmfdb.pto` container: the structure it
 *         was computed from, the scores, and how they were produced.
 *
 * The reference writes six CSVs, a JSON heat map, four PDBs whose B-factor
 * column carries a dimensionless score, and a zip of the lot
 * (`labelizer.py:423`). Those files cannot say what a row is, cannot say what
 * a column is in, and cannot say what produced them — and one of them, the
 * conservation PDB, is written to the same path it was read from, which is how
 * the shipped 1DDB example came to feed its own output back in as its input.
 *
 * This writes **one file**. It holds the structure verbatim, the scores as
 * tables whose columns are named by `_mmfdb_label_score` items, and the
 * complete settings; every controlled value is a term from the MMFDB
 * dictionary, checked by `MMFDBProfile.h`'s profile section before it is written.
 *
 * The container is `pto::File`'s and the vocabulary is
 * `MMFDBProfile.h`'s. Nothing here invents either.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */

#include <IMP/bff/fret/LabelizerFRET.h>
#include <IMP/bff/structure/MMFDBProfile.h>

IMPBFF_BEGIN_NAMESPACE

//! The object names a label container uses, so a reader can ask for one.
/*! Every kind this package writes is under the `label.` prefix. `drot.` and
    `rot.bbdep.` belong to the rotamer containers; the namespaces are disjoint
    by agreement so one walker can read both. */
IMPBFFEXPORT extern const char* const LABELIZER_PTO_README;
//! The input structure, byte for byte as it was read.
IMPBFFEXPORT extern const char* const LABELIZER_PTO_STRUCTURE;
//! The per-position scores, one row per (position, score_type).
IMPBFFEXPORT extern const char* const LABELIZER_PTO_SCORES;
//! The pair scores, one row per pair.
IMPBFFEXPORT extern const char* const LABELIZER_PTO_PAIRS;
//! The complete settings the run used.
IMPBFFEXPORT extern const char* const LABELIZER_PTO_MODEL;

//! Writes a scored structure with its scores and settings into one PTO file.
/*! The file holds five named objects: `README` (a text that explains the
    file), `structure.pdb` (the bytes of `pdb_path`, unchanged),
    `label_scores.json` (one row per position and score type),
    `label_pairs.json` (one row per pair; left out when `pairs` is empty)
    and `label_model.json` (the settings, the SHA-256 checksums of the other
    objects and their column descriptions). A score row has a value only
    when its `status` is `scored`. A pair row has `distance_2` only when it
    is not NaN.

    \param[in] path PTO file to write
    \param[in] pdb_path structure file that was scored
    \param[in] scores rows from #IMP::bff::labelizer_score_structure
    \param[in] pairs rows from #IMP::bff::labelizer_fret_pair_scores; may be
               empty
    \param[in] settings_json settings of the run as JSON text, for example
               from #IMP::bff::labelizer_settings_json
    \throw IMP::IOException when the structure file cannot be read or the PTO file cannot be written
    \throw nlohmann::json::parse_error (RuntimeError in Python) when `settings_json` is not valid JSON
*/
IMPBFFEXPORT void labelizer_write_pto(const std::string& path,
                               const std::string& pdb_path,
                               const std::vector<LabelizerScore>& scores,
                               const std::vector<LabelizerFRETPairScore>& pairs,
                               const std::string& settings_json);

//! Read the per-position scores back out of a container.
/*! \param[in] path a container written by #labelizer_write_pto
    \return the rows, in the order they were written
    \throw IOException when the file is not a PTO document or holds no scores */
IMPBFFEXPORT std::vector<LabelizerScore> labelizer_read_pto_scores(const std::string& path);

//! Reads the FRET pair scores from a PTO file written by #IMP::bff::labelizer_write_pto.
/*! Reads the object `label_pairs.json`. A row without second distance gets
    `distance_2` = NaN. A row without insertion code gets an empty one.

    \param[in] path PTO file
    \return list of #IMP::bff::LabelizerFRETPairScore in the order of the
            file, distances in Angstrom; empty when the file holds no pairs
    \throw IMP::IOException when the file cannot be opened as a PTO file
*/
IMPBFFEXPORT std::vector<LabelizerFRETPairScore> labelizer_read_pto_pairs(
        const std::string& path);

//! Recover the embedded structure, verifying it against its checksum.
/*!
    \param[in] path the container
    \param[in] out_pdb_path where to write the recovered structure
    \return the SHA-256 that was recorded and matched
    \throw IOException when the container has no structure, or when the bytes
           do not hash to what the container says they should
*/
IMPBFFEXPORT std::string labelizer_extract_pto_structure(
        const std::string& path, const std::string& out_pdb_path);

//! Reads the settings of a scoring run from a PTO file written by #IMP::bff::labelizer_write_pto.
/*! Gives the member `settings` of the object `label_model.json`: the text
    that was passed to the writer as `settings_json`, written again as
    compact JSON.

    \param[in] path PTO file
    \return the settings as JSON text; empty text when the file holds no
            settings
    \throw IMP::IOException when the file cannot be opened as a PTO file
*/
IMPBFFEXPORT std::string labelizer_read_pto_settings(const std::string& path);

//! Gives the settings of a scoring run as JSON text for #IMP::bff::labelizer_write_pto.
/*! The JSON object has these members: `model` (per term its `tag`,
    `score_type`, `table` and `weight`), `arithmetic` (`published` or
    `corrected`), `probe_radius`, `n_sphere_points`, `exclusion_distance`,
    `exclusion_exposure`, `exclusion_residue`, `hse_radius`,
    `conservation_path` and `fret`. With `options.depth` set to
    `LABELIZER_DEPTH_SES` it also has `depth`, `depth_environment`,
    `exclusion_environment` and, when false, `exclusion_waters`;
    `score_without_ca` is written when true. `fret` holds `probe_model`,
    `refine_probe_model`, `n_refine`, `forster_radius`,
    `label_score_threshold`, `linker_length`, `linker_width`, `r1`, `r2`,
    `r3`, `grid_resolution`, `alpha_cone_radius` and `alpha_cone_offset`.
    Other fields of the two option objects are not written. Lengths are in
    Angstrom.

    \param[in] model terms of the label score, for example
               #IMP::bff::labelizer_model_paper
    \param[in] options settings of the label score
    \param[in] fret_options settings of the FRET pair score
    \param[in] conservation_path path of the conservation input; may be
               empty
    \return the settings as compact JSON text
    \throw IMP::ValueException when a term of `model` has an unknown tag
*/
IMPBFFEXPORT std::string labelizer_settings_json(
        const std::vector<LabelizerParameter>& model, const LabelizerOptions& options,
        const LabelizerFRETOptions& fret_options, const std::string& conservation_path);

IMPBFF_END_NAMESPACE

 /* IMPBFF_LABELIZERIO_H */

#endif  // IMPBFF_LABELIZER_IO_H
