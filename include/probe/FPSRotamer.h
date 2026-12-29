/** \file IMP/bff/probe/FPSRotamer.h
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_FPSROTAMER_H
#define IMPBFF_FPSROTAMER_H

#include <IMP/bff/probe/ProbeRotamer.h>

// -------- from RotamerFps.h --------
/**
 *  (formerly IMP/bff/RotamerFps.h, now a section of this file)
 *  \brief fps.json and rotamer ensembles: reading a labelled pair out of a
 *         file, and writing predicted distances back into one.
 *
 * The fps.json format names the same thing several ways -- a position's chain
 * is `chain_identifier`, `chain` or `segid`, a distance's donor is
 * `position1_name`, `donor_position`, `donor_position_name` or
 * `dye1_position` -- because it has been written by several programs. The
 * aliases are the format's, so reading them is this module's job and not
 * every caller's.
 *
 * Entries cross the language boundary as JSON text, which is what the rest of
 * the fps layer does (#IMP::bff::read_fps_json, #IMP::bff::write_fps_json):
 * an entry carries whatever keys its writer put there, and a typed struct
 * would either lose them or have to grow a field per program. What *is* typed
 * is the part this module reasons about -- which chain, which residue, which
 * library, which dye.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */

#include <utility>

IMPBFF_BEGIN_NAMESPACE

//! A labelling position of an fps.json file.
struct IMPBFFEXPORT FPSRotamerPosition {
    std::string name;
    //! Empty when the file names none, which matches any chain.
    std::string chain;
    int residue;
    //! The residue's insertion code (`"A"` for 52A); empty for none.
    std::string insertion_code;
    //! The anchor atom; `CA` unless the file says otherwise.
    std::string atom_name;
    //! The dye, and the rotamer library; either may be empty.
    std::string dye, library;
    //! `donor`, `acceptor`, ... as the file spells it; may be empty.
    std::string role;

    FPSRotamerPosition() : residue(0), atom_name("CA") {}

    IMP_SHOWABLE_INLINE(FPSRotamerPosition,
                        out << "RotamerPosition(" << name << ", " << chain
                            << residue << insertion_code << ")");
};
IMP_VALUES(FPSRotamerPosition, FPSRotamerPositions);

//! A FRET distance between two labelling positions of an fps.json file.
struct IMPBFFEXPORT FPSRotamerDistance {
    std::string name;
    std::string donor_position, acceptor_position;
    //! The dyes and their libraries, taken from the distance entry when it
    //! names them and from the two positions when it does not.
    std::string donor, acceptor, libname_1, libname_2;

    FPSRotamerDistance() {}

    IMP_SHOWABLE_INLINE(FPSRotamerDistance,
                        out << "RotamerDistance(" << name << ": "
                            << donor_position << " -> " << acceptor_position
                            << ")");
};
IMP_VALUES(FPSRotamerDistance, FPSRotamerDistances);

//! One distance of an fps.json file, with both its positions and the document.
struct IMPBFFEXPORT FPSRotamerSelection {
    FPSRotamerPosition donor, acceptor;
    FPSRotamerDistance distance;
    //! The whole document, as JSON text: every position, every distance, and
    //! the score sets and extra sections merged.
    std::string positions, distances, extra;

    FPSRotamerSelection() : positions("{}"), distances("{}"), extra("{}") {}

    IMP_SHOWABLE_INLINE(FPSRotamerSelection,
                        out << "RotamerFpsSelection(" << distance.name << ")");
};
IMP_VALUES(FPSRotamerSelection, FPSRotamerSelections);

//! Parse one fps.json position entry.
/*! \param[in] name the entry's key
    \param[in] payload_json the entry */
IMPBFFEXPORT FPSRotamerPosition fps_rotamer_position_from_payload(
        const std::string& name, const std::string& payload_json);

//! Parse one fps.json distance entry, filling from its positions.
/*! A distance that names no dye or library takes the ones its positions name,
    which is how an fps file written position-first still describes a pair.

    \param[in] name the entry's key
    \param[in] payload_json the entry
    \param[in] positions_json every position of the document */
IMPBFFEXPORT FPSRotamerDistance fps_rotamer_distance_from_payload(
        const std::string& name, const std::string& payload_json,
        const std::string& positions_json);

//! Read one FRET distance and its two positions out of an fps.json file.
/*!
    \param[in] path the fps.json file
    \param[in] distance_name which distance; empty takes the first
    \throw ValueException when the file has no distances, when \p
           distance_name is not one of them, or when a distance names a
           position the file does not have
*/
IMPBFFEXPORT FPSRotamerSelection read_fps_rotamer(
        const std::string& path, const std::string& distance_name = "");

//! The fps.json entry of a rotamer position (`simulation_type` `R1`).
/*!
    \param[in] chain,residue,library what the position is
    \param[in] atom_name the anchor atom
    \param[in] dye the dye's name; empty leaves the key out
    \param[in] temperature K; NaN leaves the key out
    \param[in] electrostatic 1 true, 0 false, -1 leaves the key out
    \param[in] potential `lj` or `gauss`; empty leaves the key out
    \param[in] insertion_code the residue's insertion code; empty leaves the
               key out
    \return the entry, as JSON text

    A key that is left out is not the same as a key written empty: the reader
    falls back on its own default for the first and takes the second at its
    word.
*/
IMPBFFEXPORT std::string fps_rotamer_position_payload(
        const std::string& chain, int residue, const std::string& library,
        const std::string& atom_name = "CA", const std::string& dye = "",
        double temperature = std::numeric_limits<double>::quiet_NaN(),
        int electrostatic = -1, const std::string& potential = "",
        const std::string& insertion_code = "");

//! The fps.json position entries (`simulation_type` `R1`) of a set of rotamer ensembles.
/*!
    Makes one entry per ensemble with #IMP::bff::fps_rotamer_position_payload:
    `chain_identifier`, `residue_seq_number`, `insertion_code` (when there is
    one), `atom_name`, `simulation_type` and `rotamer_library` of the
    ensemble. The parameters with which the ensemble was computed
    (`get_params()`) give `dye_name`, `temperature` (K), `electrostatic` and
    `potential`. A parameter that the ensemble does not hold leaves its key
    out.

    \param[in] ensembles the ensembles, keyed by the name of the position
    \param[in] atom_name name of the attachment atom, written to every
               entry. Default `CA`.
    \return JSON text of an object `{position name: entry}`; `{}` for no
            ensembles
*/
IMPBFFEXPORT std::string fps_rotamer_positions_payload(
        const std::map<std::string, ProbeRotamerEnsemble>& ensembles,
        const std::string& atom_name = "CA");

//! Predicted fps.json distance entries between rotamer ensembles.
/*!
    \param[in] ensembles the screened ensembles, keyed by position name
    \param[in] pairs which of them to measure, donor first
    \param[in] forster_radius \f$R_0\f$ at \f$\kappa^2 = 2/3\f$, A
    \param[in] distance_type `RDAMean` (\f$\langle R_{DA}\rangle\f$),
               `RDAMeanE` (the FRET-averaged one) or `Rmp` (between mean
               positions) -- from the full pair matrix, with no sampling
    \param[in] error the error bar to write; negative uses \p error_fraction
    \param[in] error_fraction of the distance, when no \p error is given
    \param[in] kappa2 `isotropic` puts \f$\kappa^2 = 2/3\f$ on every pair,
               which is the fps.json and #IMP::bff::ProbeNetworkRestraint
               convention and is what makes the number comparable with an
               AV's; `dipoles` uses the ensembles' own per-pair
               \f$\kappa^2\f$, which is the orientation-resolved answer
    \return the entries, keyed `<donor>_<acceptor>`, as JSON text
    \throw ValueException for an unknown \p distance_type or \p kappa2, or a
           pair naming an ensemble that is not there
*/
IMPBFFEXPORT std::string fps_rotamer_distances_from_ensembles(
        const std::map<std::string, ProbeRotamerEnsemble>& ensembles,
        const std::vector<std::pair<std::string, std::string> >& pairs,
        double forster_radius,
        const std::string& distance_type = "RDAMeanE", double error = -1.0,
        double error_fraction = 0.05,
        const std::string& kappa2 = "isotropic");

//! One ensemble per fps.json position that names a rotamer library.
/*!
    A position's `rotamer_library` (or `library_name` / `libname` / `library`)
    field selects the library; \p library_map, keyed by position name,
    overrides it or supplies one for a position that names none -- which is
    how an AV-only fps file is screened as rotamers. Positions with neither
    are skipped rather than guessed at.

    The structure is read once and each library at most once, however many
    positions share them.

    \param[in] fps_json the fps.json path
    \param[in] structure the PDB the positions refer to
    \param[in] library_map position name -> library name
    \param[in] options the screening parameters, for every position alike
    \param[in] frame_index which model of a multi-MODEL PDB
*/
IMPBFFEXPORT std::map<std::string, ProbeRotamerEnsemble> fps_rotamer_ensembles(
        const std::string& fps_json, const std::string& structure,
        const std::map<std::string, std::string>& library_map =
                std::map<std::string, std::string>(),
        const ProbeRotamerSiteOptions& options = ProbeRotamerSiteOptions(),
        int frame_index = 0);

//! Write positions and distances to an fps.json file, alone or added to the content of another fps.json file.
/*!
    With `merge_into` the positions, distances, score sets and all other
    sections of that file are read first. The given positions and distances
    are then added; an entry with a name that is already there replaces the
    old one. The result is written to `path` with #IMP::bff::write_fps_json.
    The file `merge_into` itself is not changed unless it is also `path`.

    \param[in] path the file to write
    \param[in] positions_json the positions as JSON text
               `{name: {key: value}}`, for example from
               #IMP::bff::fps_rotamer_positions_payload. A text that is not a
               JSON object counts as `{}`.
    \param[in] distances_json the distances as JSON text, same form. Default
               `{}`.
    \param[in] merge_into path of an fps.json file to start from. Empty
               (default) starts from an empty document.
    \param[in] validate `true` (default): check the document against the
               fps.json schema before it is written
    \throw ValueException when `validate` is set and the document does not fit the schema
    \throw IOException when `merge_into` cannot be read or `path` cannot be written
*/
IMPBFFEXPORT void write_fps_rotamer(const std::string& path,
                                    const std::string& positions_json,
                                    const std::string& distances_json = "{}",
                                    const std::string& merge_into = "",
                                    bool validate = true);

//! Build a #IMP::bff::ProbeRotamer from an fps.json distance.
/*! The file names the two positions, their dyes and their libraries; anything
    it does not name is left at the constructor's default.

    \param[in] fps_path the fps.json file
    \param[in] protein the structure its positions refer to
    \param[in] distance_name which distance; empty takes the first
    \param[in] output_prefix what #IMP::bff::ProbeRotamer::save writes under
    \param[in] fixed_R0,r0 as in the constructor (\p r0 in Å)
    \param[in] temperature,electrostatic as in the constructor
*/
IMPBFFEXPORT ProbeRotamer fps_rotamer_fret(
        const std::string& fps_path, const std::string& protein,
        const std::string& distance_name = "",
        const std::string& output_prefix = "res", bool fixed_R0 = false,
        double r0 = 54.0, double temperature = 300.0,
        bool electrostatic = false);

IMPBFF_END_NAMESPACE

#endif
