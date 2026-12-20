/**
 *  \file IMP/bff/structure/VdwRadii.h
 *  \brief Olga's van der Waals radii, keyed by atom name, and the AV's choice
 *         of radii set.
 *
 * An accessible volume is a geometric object: its size is set entirely by the
 * linker parameters and by **how big the obstacles are**. Three radii sets are
 * in circulation in this ecosystem and they are not interchangeable:
 *
 *  - **FPS**: element-keyed Bondi, in Angstrom
 *    (`../chisurf/junk/fps/Fps/data/vdW.txt`: C 1.70, N 1.55, O 1.52,
 *    P 1.80, S 1.80);
 *  - **IMP**: united-atom radii assigned by `IMP::atom::read_pdb` from the
 *    CHARMM type, carrying *implicit hydrogens* -- a carbon is 1.85-2.275 A;
 *  - **Olga**: keyed by **atom name**, not element, from `vdWRadii.json`, with
 *    a flat fallback for a name the table does not carry.
 *
 * Mixing a constant calibrated against one set with another set is a defect,
 * not a preference. Measured: with FPS's `ClashTolerance` constants against
 * IMP's united-atom radii, HIV-RT's protein-DNA interface put 102.9 of a 134.8
 * parent score into the clash term and the bootstrap spread collapsed to
 * 0.000 +/- 0.000 A (PRD-121 G2). The volume must use **one** set.
 *
 * That set is **IMP's** -- the radius each particle carries (owner,
 * 2026-09-01). Not because it reproduces Olga's published numbers best; it
 * does not, and `okf/validation/fps_screening_ab.md` states the price. The
 * reason is that an accessible volume is one half of a docking score and the
 * other half is the excluded-volume term, `clash_container`, which reads
 * #IMP::core::XYZR -- the *particles'* radii. Inflate the volume's obstacles
 * by Olga's table while the clash term measures overlap with IMP's, and the
 * two halves of one score disagree about how big an atom is, silently, in a
 * quantity neither of them reports. Consistency with IMP docking is worth
 * more than agreement with Olga's table, which is still one call away
 * (#IMP::bff::AV_RADII_OLGA) and is what an Olga-era reproduction wants.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#ifndef IMPBFF_VDWRADII_H
#define IMPBFF_VDWRADII_H

#include <IMP/bff/bff_config.h>


#include <map>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! Which van der Waals radii an accessible volume inflates its obstacles by.
enum AVRadiiSource {
    //! Whatever radius each particle carries: IMP's own, which after
    //! `IMP::atom::read_pdb` is the CHARMM-derived **united-atom** set, and
    //! which is what `IMP::core::XYZR` -- and so every clash term in a
    //! docking score -- reads. **The default**; spelled `"imp"`.
    AV_RADII_IMP = 0,
    //! Olga's name-keyed table -- #IMP::bff::olga_vdw_radius. Spelled
    //! `"olga"`; what an Olga-era reproduction asks for.
    AV_RADII_OLGA = 1
};

//! `"imp"` / `"olga"` -> #IMP::bff::AVRadiiSource; throws on anything else.
/*! `"imp"` was spelled `"model"` under schema 1.5, for the one day that
    spelling existed. It is not accepted as an alias: two names for one
    quantity is the failure this module is trying not to have, and no file
    outside this repository was ever written with the old one. */
IMPBFFEXPORT AVRadiiSource av_radii_source_from_string(const std::string &s);

//! #IMP::bff::AVRadiiSource -> `"imp"` / `"olga"`.
IMPBFFEXPORT std::string av_radii_source_to_string(AVRadiiSource s);

//! Olga's van der Waals radius for a PDB atom name, in **Angstrom**.
/*!
    The table is `Olga/src/vdWRadii.json` (128 entries), vendored as
    `data/olga_vdw_radii.csv`; the C++ table in `src/VdwRadii.cpp` is the
    definition and the data file is regenerated from it by
    #IMP::bff::olga_vdw_radii_csv().

    **Unit.** Upstream the numbers are **nanometres** -- pteros, which Olga
    reads structures through, stores coordinates in nm. The conversion is not
    inferred from the magnitudes; it is on one line of Olga's own code, where
    the coordinate and the radius are scaled together before the AV kernel sees
    either (`Olga/src/AV/Position.cpp:118-124`, `coordsVdW()`):

    \code
        xyzw.emplace_back(frame.coord.at(i)[0] * 10.0f,
                          frame.coord.at(i)[1] * 10.0f,
                          frame.coord.at(i)[2] * 10.0f,
                          pterosVDW(system, i) * 10.0f);
    \endcode

    `calculateAV()` therefore works in Angstrom, as do the linker length,
    linker width and dye radii beside it -- and as does `IMP.bff`. So the
    values here are upstream's times ten: carbon 0.17 nm -> **1.70 A**, which
    is Bondi's carbon and the same number FPS's `vdW.txt` carries. Getting the
    factor wrong would be silent and catastrophic, which is why it is pinned
    (`test/representation/test_olga_vdw_radii.py`).

    **Unknown names.** Olga does *not* fall back to an element lookup. Its
    accessor is `vdWRMap.value(name, 0.15)` (`Position.cpp:110`) -- a flat
    0.15 nm = **1.50 A** for any name the table misses, which is smaller than
    every heavy atom in it and only marginally larger than its oxygen (1.49 A).
    That is reproduced here rather than improved on: the point of adopting a
    radii set is that the result is the set's, including where the set is
    coarse. #IMP::bff::olga_vdw_unknown_atom_names() reports which atoms of a
    structure take it.
 */
IMPBFFEXPORT double olga_vdw_radius(const std::string &atom_name);

//! The radius Olga gives an atom name it does not know: **1.50 A**.
IMPBFFEXPORT double get_olga_vdw_fallback_radius();

//! Number of entries in Olga's table (128).
IMPBFFEXPORT unsigned int get_number_of_olga_vdw_radii();

//! Every atom name in Olga's table, sorted.
IMPBFFEXPORT std::vector<std::string> get_olga_vdw_atom_names();

//! `data/olga_vdw_radii.csv`, regenerated from the table above.
/*! The data file is derived, not hand-edited; a test regenerates it and fails
    on drift, exactly as `data/fps_json_schema.json` is handled. */
IMPBFFEXPORT std::string olga_vdw_radii_csv();

//! Olga's radius for a particle, by its #IMP::atom::Atom name (Angstrom).
/*! Falls back to #IMP::bff::get_olga_vdw_fallback_radius() for a particle that
    is not an atom, or whose name the table does not carry. */

//! The atom names of `ps` that Olga's table does not carry, sorted, unique.
/*! Every one of them takes the 1.50 A fallback. Worth looking at before
    trusting a volume built over an unusual residue set: on the HIV-RT fixture
    the misses are `C7` (thymine's methyl, named `C5M` in the table's era) and
    `O1P`/`O2P` (the phosphate oxygens, `OP1`/`OP2` in the table) -- 94 atoms
    of 9023, and all but the thymine methyl within 0.01 A of the radius the
    table would have given them. */

//! IMP's radius for an atom, by residue and PDB atom name, in **Angstrom**.
/*! The radius `IMP::atom::read_pdb` gives the atom: the all-atom CHARMM
    type its residue topology assigns (default patches applied), and that
    type's radius from the CHARMM parameters -- carbon 1.85-2.275 A, oxygen
    1.70-1.77, nitrogen 1.85. Read **without linking IMP**: the table is
    IMP's own mapping, regenerated from IMP by
    `utility/imp_atom_radii.py`, so the IMP-free core and the
    IMP-linked doors inflate an accessible volume's obstacles by the same
    numbers (owner, 2026-10-12: one atom-radius set for accessible volumes
    everywhere, IMP's radii times #IMP::bff::AV_DEFAULT_RADIUS_SCALE). A key
    the table does not carry takes IMP's own default for an untyped atom,
    #IMP::bff::get_imp_atom_default_radius() (1.7 A) -- waters, and ligands
    and unusual residues the CHARMM topology does not know, exactly as
    `read_pdb` treats them. Cofactors it does know (ATP, GTP, HEME, NAD, MG,
    ...) are typed from HETATM records too, and carry their rows.

    \p atom_name is the name in the file (`C1'`). IMP's own spelling of a
    HETATM type, `HET: C1'`, names the same atom and is accepted.
    `test/representation/test_imp_atom_radii.py` holds every atom of the
    shipped fixtures equal to `read_pdb`'s radius.

    This is the **unscaled** radius; the obstacle doors multiply it by the
    scale (#IMP::bff::load_structure_with_vdw).
 */
IMPBFFEXPORT double imp_atom_radius(const std::string &res_name,
                                    const std::string &atom_name);

//! IMP's radius for an atom whose CHARMM type is unknown: **1.7 A**.
/*! `ForceFieldParameters::get_radius`'s own fallback; a property of IMP's
    code, so a constant here rather than a row of the table. */
IMPBFFEXPORT double get_imp_atom_default_radius();

//! Number of (residue, atom name) rows in IMP's radius table.
IMPBFFEXPORT unsigned int get_number_of_imp_atom_radii();

//! MSMS's atom type for an atom, or 0 when none of its rules matches.
/*! The typing MSMS 2.6.1's `pdb_to_xyzr` does with its `atmtypenumbers`
    patterns, as Biopython transcribes it (`Bio/PDB/ResidueDepth.py`,
    `_get_atom_radius`, Biopython 1.84), **rule for rule and
    in that order**: the first rule that matches decides. Since 2026-12 this is
    what labelizer's solvent-exposure term hands MSMS, and what a surface built
    here must use to give the same depths
    (#IMP::bff::SolventExcludedSurface).

    The names are compared exactly as given, the way Biopython holds them:
    \p res_name stripped (`Residue.resname`), \p atom_name the stripped name
    when it has one token and the four columns otherwise (`Atom.name`),
    \p element upper case (`Atom.element`). Two of the transcribed rules can
    therefore never match and are kept anyway, because the order is the
    table: the second `CG` rule for `LEU`, and the `"PC "` rules (a stripped
    residue name has no trailing blank).

    \param[in] res_name residue name, e.g. `"MET"`
    \param[in] atom_name atom name, e.g. `"SD"`
    \param[in] element element symbol, upper case, e.g. `"S"`
    \param[in] het_flag Biopython's hetero field of the residue id: `" "` (or
               empty) for an ATOM residue, `"W"` for water (HOH/WAT), anything
               else (`"H_HEM"`) for another HETATM residue
*/
IMPBFFEXPORT int msms_atom_type(const std::string &res_name,
                                const std::string &atom_name,
                                const std::string &element,
                                const std::string &het_flag = " ");

//! MSMS's radius for an atom, in Angstrom.
/*! The radius of #IMP::bff::msms_atom_type's type, from MSMS's table 1:
    the **united-atom** column (hydrogens folded into the heavy atom: a CA is
    2.00 A, a carbonyl O 1.40, a water O 1.60) when \p united, which is what
    MSMS and labelizer use, else the explicit-hydrogen column. An atom no
    rule types gets #IMP::bff::get_msms_fallback_radius(), 0.01 A, which is
    what Biopython returns (with a warning) -- in effect, no obstacle.

    \param[in] res_name,atom_name,element,het_flag as #msms_atom_type
    \param[in] united united-atom (default) or explicit-hydrogen radii
*/
IMPBFFEXPORT double msms_atom_radius(const std::string &res_name,
                                     const std::string &atom_name,
                                     const std::string &element,
                                     const std::string &het_flag = " ",
                                     bool united = true);

//! The radius MSMS's typing gives an atom it does not know: **0.01 A**.
IMPBFFEXPORT double get_msms_fallback_radius();

//! One radius per atom from a named radii set, in Angstrom.
/*! The radii sets of this module side by side, so a caller building a
    surface or a volume picks one by name instead of reimplementing a table:

    | set | keyed by | what it is |
    |---|---|---|
    | `"bondi"` | element | #IMP::bff::vdw_radius (Bondi; 1.70 for an unknown symbol) |
    | `"msms_united"` | residue, atom, element, hetero flag | #IMP::bff::msms_atom_radius, united-atom column (MSMS, labelizer) |
    | `"msms_explicit"` | same | the explicit-hydrogen column |
    | `"imp"` | residue, atom | #IMP::bff::imp_atom_radius (IMP's CHARMM united-atom radii) |
    | `"olga"` | atom name | #IMP::bff::olga_vdw_radius |

    Arrays a set does not read may be empty; \p het_flags may be empty for
    an all-ATOM selection.

    \throw ValueException for an unknown set or arrays of different lengths
*/
IMPBFFEXPORT std::vector<double> atom_radii(
        const std::string &radii_set,
        const std::vector<std::string> &res_names,
        const std::vector<std::string> &atom_names,
        const std::vector<std::string> &elements,
        const std::vector<std::string> &het_flags = std::vector<std::string>());

#ifndef SWIG
//! The whole table, atom name -> radius in Angstrom.
IMPBFFEXPORT const std::map<std::string, double> &get_olga_vdw_radii();

#endif

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_VDWRADII_H
