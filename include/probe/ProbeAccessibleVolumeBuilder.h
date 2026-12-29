/**
 *  \file IMP/bff/probe/ProbeAccessibleVolumeBuilder.h
 *  \brief Building an accessible volume without an IMP::Model: the array
 *         door, the lattice search behind it, and the PDB read.
 *
 * #IMP::bff::ProbeAccessibleVolume is the result; this is the core's way to one.
 * #IMP::bff::get_av takes **raw arrays** -- atoms with radii and an
 * attachment coordinate; no file, no fps position, no Model -- and
 * #IMP::bff::get_av_lattice is the search it runs: the decorator's lattice
 * path (window, two occupancy rasters, attachment-atom subtraction, bounded
 * search, dye-radius carve, contact weighting, read-out) as one call over
 * spheres. The PDB reader, the van der Waals table and the attachment-point
 * lookup are the way from a file to those arrays.
 *
 * #IMP::bff::get_av_from_structure and #IMP::bff::get_avs_for_structure read a
 * PDB file and the fields of an fps.json position; the first is the door for
 * one position, the second for a whole plan. They read every field of a
 * position that says something about its volume, so that a plan means the same
 * in every program that hands its positions over as they are.
 *
 * The door that goes through an `IMP::Model` -- #IMP::bff::resample_av, which
 * decorates a particle as an #IMP::bff::ProbeAccessibleVolumeDecorator -- is the
 * connection layer's, in ProbeAccessibleVolumeDecorator.h. Both roads compute
 * the same volume, and test/test_density_grid.py pins that with records
 * taken from each: the array door used to build a Model of its own to reach
 * the decorator, and the lessons that road taught -- IMP numbers voxels with
 * *x* fastest, so a C-order reshape into `(nx, ny, nz)` returns the volume
 * **transposed** -- are kept in the read-out here.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#ifndef IMPBFF_PROBEACCESSIBLEVOLUMEBUILDER_H
#define IMPBFF_PROBEACCESSIBLEVOLUMEBUILDER_H

#include <IMP/bff/bff_config.h>
#include <IMP/bff/probe/ProbeAccessibleVolume.h>
#include <IMP/bff/probe/ProbeAccessibleVolumeDefaults.h>
#include <IMP/bff/probe/DensityGrid.h>
#include <IMP/algebra/Vector3D.h>
#include <IMP/algebra/VectorD.h>


#include <IMP/bff/util/IMPCompatibility.h>


#include <map>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! Van der Waals radius per atomic number, Angstrom; 1.70 for anything else.
/*! Bondi's element radii, for the readers that want an element's size
    (#PDBAtomRecord::vdw_radius, the Labelizer's surface areas). **Not** an
    accessible volume's obstacle set: that is IMP's radii times
    #IMP::bff::AV_DEFAULT_RADIUS_SCALE at every door
    (#IMP::bff::imp_atom_radius, #load_structure_with_vdw). */
IMPBFFEXPORT std::map<int, double> vdw_radii();

//! The van der Waals radius of an element symbol, A.
/*! The same table #vdw_radii holds, addressed the way a caller with an atom
    name has it. Bondi's values; an unknown symbol gets carbon's 1.7, which is
    what every reader in this module already falls back to.

    There were two of these -- this one by atomic number and a second by
    symbol in the dye sampler -- and they disagreed about hydrogen (1.20
    against 1.10, Bondi against Rowland & Taylor). One table now. */
IMPBFFEXPORT double vdw_radius(const std::string& element);

//! The element symbol of a PDB ATOM/HETATM record.
/*!
    Columns 77-78 carry it in a modern PDB and are used verbatim when present.
    Older files — the shipped FPS screening structures are 66-character records
    — leave them empty, so the element comes from the atom-name field, where it
    is *right-justified in columns 13-14*: a blank or numeric column 13 means a
    one-letter element, so `" CA "` is an alpha-carbon while `"CA  "` is
    calcium. A two-letter reading is additionally rejected when columns 15-16
    contain a digit, which is how a four-character hydrogen name such as
    `"HE21"` is written — helium would otherwise win.
*/
IMPBFFEXPORT std::string element_symbol_from_pdb_line(const std::string& line);

//! One ATOM/HETATM record: where it is, how big, and what names it.
/*! Every field a reader in this package wanted of one. There were **two** such
    records until 2026-08-20 — this one, and a serial/element-carrying twin the
    MOL2 writer used — with two parsers behind them, only one of them cached. */
struct IMPBFFEXPORT PDBAtomRecord {
    //! The atom serial, columns 7-11. What `CONECT` records refer to.
    int serial;
    std::string chain;
    int resseq;
    std::string res_name, atom_name;
    double x, y, z;
    double vdw_radius;
    //! Temperature factor, columns 61-66; zero when absent or unparseable.
    double bfactor;
    //! The element symbol — see #IMP::bff::element_symbol_from_pdb_line.
    std::string element;
    //! A HETATM record (an ATOM one when false).
    bool hetatm;
    //! The alternate-location indicator, column 17; empty when blank.
    std::string alt_loc;
    //! How many `MODEL` records precede the atom: 0 or 1 is the first model.
    int model;
    //! The insertion code, column 27; empty when blank. `52` and `52A` are
    //! two residues with the same `resseq`.
    std::string insertion_code;
    //! Occupancy, columns 55-60; 1 when absent or unparseable.
    double occupancy;
    PDBAtomRecord()
        : serial(0), resseq(0), x(0), y(0), z(0), vdw_radius(1.70), bfactor(0),
          hetatm(false), model(0), occupancy(1.0) {}
    IMP_SHOWABLE_INLINE(PDBAtomRecord,
                        out << "PDBAtomRecord(" << chain << resseq << ":"
                            << atom_name << ")");
};
IMP_VALUES(PDBAtomRecord, PDBAtomRecords);

//! Every ATOM/HETATM record of a PDB's first model, with a van der Waals radius each.
/*!
    Parsed directly rather than through `IMP::atom::read_pdb`, which warns per
    unsupported HETATM residue and there are thousands in a labelled structure.

    **Cached on (path, mtime, size)**: an fps.json with a dozen positions reads
    the same file a dozen times, and the strip below reads it again per site.

    \param[in] pdb_path the file
    \param[in] first_model_only stop at the first `ENDMDL`. The models of an
               NMR entry are alternatives: together they are no structure, and
               as obstacles they fill the space the dye has. False reads every
               model; `model` says which one an atom belongs to.
    \throw IOException when the file has no coordinates at all
*/
IMPBFFEXPORT std::vector<PDBAtomRecord> read_pdb_records(
        const std::string& pdb_path, bool first_model_only = true);

//! The atoms that obstruct a dye attached to one residue, by FPS's rules.
/*!
    What an accessible volume at a labelling site should collide with, out of
    every record of a file:

    * the **first model** only;
    * **no solvent** (`HOH`, `DOD`, `WAT`, `H2O`, `SOL`, `TIP`, `SPC`): a
      crystal water is not there in solution. Ligands, ions and other HETATM
      records stay -- they are;
    * **one alternate location** per atom: the record with the highest
      occupancy, the first one on a tie (blank alternate locations are always
      kept);
    * the **labelled residue's side chain removed** beyond the Cbeta -- the
      dye's linker replaces it. The residue's backbone (`N`, `CA`, `C`, `O`,
      `OXT`, their hydrogens) and its `CB` stay.

    The labelled residue is \p chain, \p resseq and \p insertion_code: in a
    file that holds `52`, `52A` and `52B`, `(52, "")` is residue 52 and
    `(52, "A")` is 52A. (Until 2026-12-20 it was the first residue numbered
    \p resseq, whatever its insertion code.)

    \param[in] rows the records, as #read_pdb_records reads them
    \param[in] chain,resseq the labelled residue; an empty \p chain matches
               any chain
    \param[in] insertion_code the labelled residue's insertion code, empty
               for none
    \return the kept records, in file order
*/
IMPBFFEXPORT std::vector<PDBAtomRecord> labelling_site_obstacles(
        const std::vector<PDBAtomRecord>& rows, const std::string& chain, int resseq,
        const std::string& insertion_code = "");

//! `(N, 4)` of x, y, z, radius — the obstacle array the solver takes.
/*! Every ATOM/HETATM record of the first model (#read_pdb_records), its radius **IMP's**
    (#IMP::bff::imp_atom_radius, by residue and atom name) times
    \p radius_scale -- the one atom-radius set an accessible volume uses at
    every door (owner, 2026-10-12), so this file door and the structure door
    (#get_av_from_structure) inflate the same atoms by the same numbers. It
    used to be Bondi's element table (#vdw_radii), FPS's set, a second radii
    set the scale was fitted to replace.

    \param[in] radius_scale the factor on IMP's radii,
               #IMP::bff::AV_DEFAULT_RADIUS_SCALE (fitted to FPS); 1.0 gives
               IMP's radii as they are */
IMPBFFEXPORT void load_structure_with_vdw(const std::string& pdb_path,
                                          double** out_view, int* n_out_view,
                                          double radius_scale =
                                                  IMP::bff::AV_DEFAULT_RADIUS_SCALE);

//! The coordinates of an attachment atom, resolved by identity.
/*!
    A miss stays a miss: an unresolvable site returns an empty view rather than
    a positional guess, because a dye attached to an unrelated atom yields a
    plausible and entirely wrong accessible volume.

    \param[in] pdb_path the structure the site names
    \param[in] chain empty matches any chain
    \param[in] resseq,atom_name the site
    \param[out] out_view,n_out_view three coordinates, or zero-length
    \param[in] insertion_code the site residue's insertion code, empty for
               none: `52A` is \p resseq 52 with `A`, and `52` is not 52A
*/
IMPBFFEXPORT void get_attachment_point(const std::string& pdb_path,
                                        const std::string& chain, int resseq,
                                        const std::string& atom_name,
                                        double** out_view, int* n_out_view,
                                        const std::string& insertion_code = "");


//! The accessible-volume search over spheres, without an IMP::Model.
/*! The decorator's lattice path (ProbeAccessibleVolumeDecorator::resample_lattice_*) as one call over a
    list of (x, y, z, radius) spheres: the window, the two occupancy rasters,
    the attachment-atom subtraction, the bounded search, the dye-radius carve
    and the contact weighting, then the read-out. `source_radius` is the
    radius of the sphere at the attachment site (0 when none is there), the
    one the raster subtracts around the source so the linker is not blocked
    by the atom it is tied to. `search_stencil` is 74 (the seed-only "fast"
    search, the reference metric), 342 (FPS's link search: the 3-voxel cube
    hop from every node) or 26; 0, the default, takes the search of
    #IMP::bff::av_default_search_stencil, which is 74 unless the environment
    variable `IMP_BFF_AV_LINK_SEARCH` is "fps". `allowed_sphere_radius` defaults to #IMP::bff::AV_DEFAULT_ALLOWED_SPHERE
    and < 0 derives the clearance as the decorator does. `chain_weighting`
    weights the reached voxels by the linker's chain statistics
    (#IMP::bff::linker_weighting). get_av() is this over a caller's `(N, 4)` array. */
IMPBFFEXPORT ProbeAccessibleVolume get_av_lattice(
        const std::vector<IMP::algebra::Vector4D>& spheres,
        const IMP::algebra::Vector3D& source, double source_radius,
        double linker_length, double linker_width,
        double r1, double r2, double r3, double grid_resolution,
        double allowed_sphere_radius = IMP::bff::AV_DEFAULT_ALLOWED_SPHERE, int search_stencil = 0,
        double contact_volume_thickness = 0.0,
        double contact_volume_trapped_fraction = -1.0, bool chain_weighting = false);

//! The accessible volume of a label from the coordinates and radii of the atoms around it.
/*!
    Computes where the dye of a label can be when its flexible linker is tied
    to `source_xyz` and the atoms are obstacles. The volume is found on a
    cubic grid in three steps:

    - A voxel is open for the linker when no atom is closer than the atom
      radius plus half the linker width. An atom at `source_xyz` (the
      attachment atom) is not an obstacle. Voxels within
      `allowed_sphere_radius` of the attachment point are open in any case.
    - The shortest path through open voxels from the attachment point to
      each voxel is searched. A voxel is reached when its path is not longer
      than the linker length.
    - A reached voxel belongs to the volume when no atom is closer than the
      atom radius plus the dye radius. With more than one dye radius the
      weight of a voxel is the fraction of the dye radii that fit.

    \param[in] atoms_xyzr,n_atoms,n_cols the atoms, array of shape
               `(n_atoms, 4)` with x, y, z and radius, Angstrom
    \param[in] source_xyz attachment point of the linker, three coordinates,
               Angstrom
    \param[in] linker_length length of the linker, Angstrom. Default 20.
    \param[in] linker_width width (diameter) of the linker, Angstrom.
               Default 4.5.
    \param[in] r1 dye radius, Angstrom. Default 3.5.
    \param[in] r2 second dye radius, Angstrom. 0 (default): not used.
    \param[in] r3 third dye radius, Angstrom. 0 (default): not used.
               `(3.5, 0, 0)` is a volume with one dye radius (AV1), three
               radii above 0 give an AV3.
    \param[in] grid_resolution edge of a voxel, Angstrom. Default 0.9.
    \param[in] allowed_sphere_radius radius of the sphere around the
               attachment point in which the linker ignores the atoms,
               Angstrom. Default 2.25. A negative value uses half the linker
               width.
    \param[in] search_stencil number of neighbours of a voxel in the path
               search: 74 is the fast search, 342 the same search as FPS, 26
               the nearest neighbours only. 0 (default) uses 74, or 342 when
               the environment variable `IMP_BFF_AV_LINK_SEARCH` is `fps`.
    \param[in] lattice_on_source `false` (default): the voxel centres lie at
               whole multiples of `grid_resolution`. `true`: one voxel centre
               lies on the attachment point, so the volume does not depend
               on where the attachment point falls in its voxel.
    \return the accessible volume: the points as `(n, 4)` with x, y, z
            (Angstrom) and weight, the density grid, its origin and step,
            and the attachment point as given. `get_params()` holds the
            arguments of the call as text.
    \throw ValueException when `atoms_xyzr` has not 4 columns or `source_xyz` not 3 values
*/
IMPBFFEXPORT ProbeAccessibleVolume get_av(
        double* atoms_xyzr, int n_atoms, int n_cols,
        const std::vector<double>& source_xyz,
        double linker_length = IMP::bff::AV_DEFAULT_LINKER_LENGTH,
        double linker_width = IMP::bff::AV_DEFAULT_LINKER_WIDTH,
        double r1 = IMP::bff::AV_DEFAULT_RADIUS1, double r2 = 0.0, double r3 = 0.0,
        double grid_resolution = IMP::bff::AV_DEFAULT_SIMULATION_GRID_RESOLUTION,
        double allowed_sphere_radius = IMP::bff::AV_DEFAULT_ALLOWED_SPHERE, int search_stencil = 0,
        bool lattice_on_source = false);




//! The accessible volume of a label at an atom of a PDB file.
/*!
    Reads all ATOM and HETATM records of the first model of the file as
    obstacles, each with its IMP atom radius (#IMP::bff::imp_atom_radius, by
    residue and atom name) times `radius_scale`. Then looks up the attachment
    atom and computes the volume with #IMP::bff::get_av. Waters and the side
    chain of the labelled residue are obstacles here;
    #IMP::bff::get_av_from_structure leaves them out.

    \param[in] pdb_path path of the PDB file
    \param[in] chain chain of the attachment atom. Empty fits every chain.
    \param[in] resseq residue number of the attachment atom
    \param[in] atom_name name of the attachment atom, e.g. `CB`
    \param[in] linker_length length of the linker, Angstrom. Default 20.
    \param[in] linker_width width (diameter) of the linker, Angstrom.
               Default 4.5.
    \param[in] r1 dye radius, Angstrom. Default 3.5.
    \param[in] r2 second dye radius, Angstrom. 0 (default): not used.
    \param[in] r3 third dye radius, Angstrom. 0 (default): not used.
    \param[in] grid_resolution edge of a voxel, Angstrom. Default 0.9.
    \param[in] allowed_sphere_radius radius of the sphere around the
               attachment atom in which the linker ignores the atoms,
               Angstrom. Default 2.25. A negative value uses half the linker
               width.
    \param[in] search_stencil number of neighbours of a voxel in the path
               search, see #IMP::bff::get_av. Default 0.
    \param[in] radius_scale factor on the IMP atom radii. Default 0.84.
    \param[in] insertion_code insertion code of the residue of the
               attachment atom. Empty (default) for none.
    \return the accessible volume, as from #IMP::bff::get_av
    \throw ValueException when the attachment atom is not in the file
    \throw ValueException when `radius_scale` is not larger than 0
    \throw IOException when the file cannot be opened or holds no atom coordinates
*/
IMPBFFEXPORT ProbeAccessibleVolume get_av_from_pdb(
        const std::string& pdb_path, const std::string& chain, int resseq,
        const std::string& atom_name,
        double linker_length = IMP::bff::AV_DEFAULT_LINKER_LENGTH,
        double linker_width = IMP::bff::AV_DEFAULT_LINKER_WIDTH,
        double r1 = IMP::bff::AV_DEFAULT_RADIUS1, double r2 = 0.0, double r3 = 0.0,
        double grid_resolution = IMP::bff::AV_DEFAULT_SIMULATION_GRID_RESOLUTION,
        double allowed_sphere_radius = IMP::bff::AV_DEFAULT_ALLOWED_SPHERE, int search_stencil = 0,
        double radius_scale = IMP::bff::AV_DEFAULT_RADIUS_SCALE,
        const std::string& insertion_code = "");

//! An accessible volume from a structure as IMP reads it: the **structure** front door.
/*!
    The attachment residue is stripped (#IMP::bff::stripped_pdb_for, with
    \p strip_mask), then the atoms are read the way `IMP::atom::read_pdb`
    with a `NonWaterPDBSelector` reads them -- the first model only, the
    alternate location blank or `A`, no `HOH`/`DOD` -- each inflated by IMP's
    radius (#IMP::bff::imp_atom_radius) times \p radius_scale, and the
    lattice search (#get_av_lattice) runs from the attachment atom. The point
    weights are forced to one except for an accessible *contact* volume
    (\p contact_volume_thickness > 0 and a trapped fraction in [0, 1)), whose
    weights are the answer.

    One implementation for both builds: the IMP module build used to read the
    structure into an IMP::Model and resample a decorated particle, which made
    contact volumes unreachable from the standalone build; that route computes
    the same volume (`test/test_av_structure_door.py` holds them equal).

    \param[in] disc_step the voxel spacing, A
    \param[in] allowed_sphere_radius the allowed sphere; < 0 derives it from
               the linker width (#IMP::bff::av_derived_allowed_sphere_radius)
    \param[in] insertion_code the attachment residue's insertion code, empty
               for none (`52A`: \p resseq 52, insertion code `A`)
    \throw ValueException when the attachment atom is not in the structure
*/
IMPBFFEXPORT ProbeAccessibleVolume get_av_from_structure(
        const std::string& pdb_path, const std::string& chain, int resseq,
        const std::string& atom_name, double linker_length, double linker_width,
        double r1, double r2, double r3,
        double disc_step = IMP::bff::AV_DEFAULT_SIMULATION_GRID_RESOLUTION,
        const std::string& strip_mask = "",
        double allowed_sphere_radius = IMP::bff::AV_DEFAULT_ALLOWED_SPHERE,
        double contact_volume_thickness = 0.0,
        double contact_volume_trapped_fraction = -1.0,
        double radius_scale = IMP::bff::AV_DEFAULT_RADIUS_SCALE,
        int search_stencil = 0, const std::string& insertion_code = "");

//! The same front door, from an fps.json `Positions` entry.
/*!
    A position is data, so this takes it as data (JSON text), not as separate
    keywords. The entry's fields are read the way the fps dictionary states
    them (#IMP::bff::fps_position_fields):

    - the site: chain_identifier, residue_seq_number, insertion_code (as
      #IMP::bff::StructureTable names it; absent or empty for none, so a site
      `52A` is placed on 52A, not on 52), atom_name;
    - the dye: linker_length, linker_width, radius1..radius3 (an AV3 position's
      absent radii are FPS's three, #av_position_radii), simulation_type (AV1
      or AV3; another type has no volume and raises);
    - the obstacles: strip_mask (#position_strip_mask), radii_source,
      radius_scale;
    - the search: allowed_sphere_radius, link_search (absent:
      #av_default_link_search), simulation_grid_resolution;
    - the weights: contact_volume_thickness, contact_volume_trapped_fraction,
      chain_weighting.

    #get_av_position_unused_fields names what is left. A declared
    `simulation_grid_resolution` that disagrees with \p disc_step raises: that
    field would otherwise be silently overridden.

    \param[in] disc_step the voxel spacing, A; `<= 0` derives it from the
               entry's `simulation_grid_resolution` and then refuses a declared
               one that disagrees
    \throw ValueException on a disagreeing resolution or a missing attachment site
*/
IMPBFFEXPORT ProbeAccessibleVolume get_av_from_structure(
        const std::string& pdb_path, const std::string& position_json,
        double disc_step = -1.0);

//! Every position of an fps.json `Positions` section, keyed by name.
/*!
    Each volume is #get_av_from_structure's; a structure is read once for all
    of its positions. \p pdb_path may be one path or a JSON array of paths; a
    position's `body_id` indexes into it, which is how a docking run gives each
    rigid body its own structure (an index past the end means the first). A
    position whose attachment atom is not in its structure comes back as an
    **empty** volume rather than one computed at a guessed coordinate, and so
    does one that describes no volume (simulation_type XYZ, ATOM or R1).

    \param[in] positions_json the section as JSON text, or the whole document,
               whose own `strip_mask` then counts for every position
    \param[in] pdb_path one structure, or a JSON array of them
    \param[in] disc_step the voxel spacing of all volumes, A; `<= 0` takes each
               position's `simulation_grid_resolution`
    \return one volume per key of \p positions_json
    \throw ValueException on a field that cannot be read, or on a declared
           resolution that disagrees with \p disc_step; it names the position
*/
IMPBFFEXPORT std::map<std::string, ProbeAccessibleVolume> get_avs_for_structure(
        const std::string& positions_json, const std::string& pdb_path,
        double disc_step = -1.0);

//! The fields of a position that have no effect on its volume.
/*! For the message a program owes its user: a field the fps dictionary does
    not know (a misspelled one among them), and a known one that asks for
    something the structure doors do not compute (`min_sphere_volume_fraction`,
    `anchor_atoms`, a simulation_type without a volume, the rotamer fields). A known field at its default value is
    not named, nor are the names `residue_name` and `dye_name`.
    \param[in] position_json one fps.json `Positions` entry, as JSON text
    \return the names, sorted */
IMPBFFEXPORT std::vector<std::string> get_av_position_unused_fields(
        const std::string& position_json);

//! A position's dye radii (radius1..3), the absent ones from its model's defaults.
/*! An AV3 position that leaves its radii out gets FPS's three (5, 4.5, 1.5),
    not the AV1 radius and two zeros: zero is this library's "unused"
    sentinel, so an AV3 read with AV1 defaults would silently become an AV1.
    \param[in] position_json one fps.json `Positions` entry, as JSON text */
IMPBFFEXPORT IMP::algebra::Vector3D av_position_radii(const std::string& position_json);

//! The shortest linker path to every voxel, LabelLib's `minLinkerLength`.
/*!
    The same lattice search #get_av_lattice runs, read out as path lengths
    instead of as an accessible volume: each voxel carries the length of the
    shortest obstacle-free linker path from the attachment atom to it, and a
    voxel the linker cannot reach carries a negative value. The grid is the
    volume's grid -- same origin, same spacing, same (x, y, z) order.

    \param[in] spheres obstacles, (x, y, z, radius)
    \param[in] source,source_radius the attachment atom and its own radius
    \param[in] linker_length,linker_width the linker
    \param[in] dye_radius the probe radius the path must clear
    \param[in] h voxel spacing, A
    \param[in] allowed_sphere_radius the allowed sphere, A, on by default
               (#IMP::bff::AV_DEFAULT_ALLOWED_SPHERE); < 0 derives it from the linker width
    \param[in] search_stencil see #IMP::bff::resample_av
    \return a new #DensityGrid the caller owns
*/
IMPBFFEXPORT DensityGrid* get_linker_path_lengths(
        const std::vector<IMP::algebra::Vector4D>& spheres,
        const IMP::algebra::Vector3D& source, double source_radius,
        double linker_length, double linker_width, double dye_radius, double h,
        double allowed_sphere_radius = IMP::bff::AV_DEFAULT_ALLOWED_SPHERE, int search_stencil = 0);

//! The same, over a caller's `(N, 4)` array -- the twin of #get_av.
/*! Reads the obstacles and the attachment site exactly as #get_av does, so
    the path lengths and the volume are the same search read out twice. */
IMPBFFEXPORT DensityGrid* get_linker_path_lengths(
        double* atoms_xyzr, int n_atoms, int n_cols,
        const std::vector<double>& source_xyz,
        double linker_length = IMP::bff::AV_DEFAULT_LINKER_LENGTH,
        double linker_width = IMP::bff::AV_DEFAULT_LINKER_WIDTH,
        double dye_radius = IMP::bff::AV_DEFAULT_RADIUS1,
        double grid_resolution = IMP::bff::AV_DEFAULT_SIMULATION_GRID_RESOLUTION,
        double allowed_sphere_radius = IMP::bff::AV_DEFAULT_ALLOWED_SPHERE, int search_stencil = 0);

//! An accessible volume on a grid centred on its anchor.
/*! A scalar cube, x fastest. For an accessible volume the occupied cells
    carry the dye's weight; for #get_av_grid_path_lengths they carry the
    shortest linker path, negative where the linker cannot go. The
    anchor-centred mode of PRD-158 -- one grid, one search, no path map or
    occupancy raster; #get_av is the grid-aligned door. */
class IMPBFFEXPORT AVGrid {
    std::vector<float> grid_;
    std::vector<double> origin_;
    std::vector<int> shape_;
    double disc_step_;

public:
    //! An empty cube of `shape` cells from `origin` in steps of `disc_step`.
    AVGrid(const std::vector<int>& shape = std::vector<int>(3, 0),
                 const std::vector<double>& origin = std::vector<double>(3, 0.0),
                 double disc_step = 1.0);
#ifndef SWIG
    AVGrid(std::vector<float>&& grid, const std::vector<double>& origin,
                 const std::vector<int>& shape, double disc_step)
        : grid_(std::move(grid)), origin_(origin), shape_(shape), disc_step_(disc_step) {}
    const std::vector<float>& get_grid_vector() const { return grid_; }
#endif
    std::vector<int> get_shape() const { return shape_; }
    std::vector<double> get_origin() const { return origin_; }
    double get_disc_step() const { return disc_step_; }
    //! The cube, flat, x fastest.
    void get_grid(double** out_view, int* n_out_view) const;
    //! Replace the cube (flat, x fastest; as many values as cells).
    void set_grid(const std::vector<double>& values);
    //! The occupied cells as (4, n): x, y, z, value.
    void get_points(double** out_view, int* n_rows, int* n_cols) const;
    IMP_SHOWABLE_INLINE(AVGrid, out << "AVGrid(" << shape_[0] << "x"
                        << shape_[1] << "x" << shape_[2] << ", step " << disc_step_ << ")");
};
IMP_VALUES(AVGrid, AVGrids);

//! The accessible volume of a label on a grid that is centred on the attachment point.
/*!
    Makes a cubic grid around `source_xyz` with one cell centre on it and a
    half edge of the linker length plus three cells, rounded up to whole
    cells. The cells get their value in three steps:

    - A cell is closed for the linker when an atom is closer than the atom
      radius plus half the linker width, or when the cell is farther than
      the linker length from the attachment point. Cells within
      `anchor_clearance` of the attachment point are opened again.
    - The shortest path through open cells from the attachment point to each
      cell is searched. A cell with a path not longer than the linker length
      is reached and gets the value 1. The cell of the attachment point
      itself keeps 0.
    - Where an atom is closer than the atom radius plus the dye radius the
      value of a reached cell is 0. With three dye radii the value is the
      fraction of the radii that fit: 0, 1/3, 2/3 or 1.

    Cells that the linker does not reach have a negative value. An atom at
    the attachment point is an obstacle like every other atom: leave it out
    of `atoms_xyzr` or set `anchor_clearance`.

    \param[in] atoms_xyzr,n_atoms,n_cols the atoms, array of shape
               `(n_atoms, 4)` with x, y, z and radius, Angstrom
    \param[in] source_xyz attachment point of the linker, three coordinates,
               Angstrom
    \param[in] linker_length length of the linker, Angstrom
    \param[in] linker_width width (diameter) of the linker, Angstrom
    \param[in] dye_radii one dye radius (AV1) or three (AV3), Angstrom
    \param[in] disc_step edge of a cell, Angstrom
    \param[in] anchor_clearance radius around the attachment point in which
               the linker ignores the atoms, Angstrom. 0 (default): off.
    \return the grid. The cells above 0 are the accessible volume; their
            value is the weight of the cell.
    \throw ValueException when `atoms_xyzr` has not 4 columns or `source_xyz` not 3 values
    \throw ValueException when `dye_radii` has not 1 or 3 values
*/
IMPBFFEXPORT AVGrid get_av_grid(
        double* atoms_xyzr, int n_atoms, int n_cols,
        const std::vector<double>& source_xyz, double linker_length,
        double linker_width, const std::vector<double>& dye_radii,
        double disc_step, double anchor_clearance = 0.0);

//! The length of the shortest linker path to every cell of a grid that is centred on the attachment point.
/*!
    Uses the grid and the linker rules of #IMP::bff::get_av_grid, but
    follows the paths without a limit on their length. The value of a cell
    is:

    - 0 or larger: the length of the shortest path through open cells from
      the attachment point, Angstrom. It can be longer than `linker_length`.
    - -1: closed for the linker (an atom is closer than the atom radius plus
      half the linker width), or farther than `linker_length` from the
      attachment point in a straight line
    - -3: an atom is closer than the atom radius plus `dye_radius`. This
      value replaces the others.
    - the largest float (about 3.4e38): an open cell that no path reaches

    \param[in] atoms_xyzr,n_atoms,n_cols the atoms, array of shape
               `(n_atoms, 4)` with x, y, z and radius, Angstrom
    \param[in] source_xyz attachment point of the linker, three coordinates,
               Angstrom
    \param[in] linker_length length of the linker, Angstrom. It sets the size
               of the grid.
    \param[in] linker_width width (diameter) of the linker, Angstrom
    \param[in] dye_radius dye radius, Angstrom
    \param[in] disc_step edge of a cell, Angstrom
    \param[in] anchor_clearance radius around the attachment point in which
               the linker ignores the atoms, Angstrom. 0 (default): off.
    \return the grid of path lengths
    \throw ValueException when `atoms_xyzr` has not 4 columns or `source_xyz` not 3 values
*/
IMPBFFEXPORT AVGrid get_av_grid_path_lengths(
        double* atoms_xyzr, int n_atoms, int n_cols,
        const std::vector<double>& source_xyz, double linker_length,
        double linker_width, double dye_radius, double disc_step,
        double anchor_clearance = 0.0);

//! `xyzrq` (N, 5) adds q to the occupied cells within r of (x, y, z).
IMPBFFEXPORT AVGrid add_av_grid_weights(
        const AVGrid& grid, double* xyzrq, int n_rows, int n_cols);

//! The mean distance between the cells of two accessible volume grids, by random sampling.
/*!
    Draws `nsamples` pairs of cells, one cell of each grid. A cell is drawn
    with a probability proportional to its value; only cells above 0 are
    drawn. The result is the mean distance of the cell centres
    \f$\vec r_{1,k}\f$ and \f$\vec r_{2,k}\f$ of the \f$n\f$ pairs,
    \f[ \langle R \rangle = \frac{1}{n} \sum_{k=1}^{n} |\vec r_{1,k} - \vec r_{2,k}| \f]
    The random numbers start from a new seed in each call, so two calls give
    slightly different results.

    \param[in] g1 the first grid, e.g. the donor volume of
               #IMP::bff::get_av_grid
    \param[in] g2 the second grid, e.g. the acceptor volume
    \param[in] nsamples number of pairs \f$n\f$. Default 100000.
    \return the mean distance, Angstrom. NaN when a grid has no cell above 0.
*/
IMPBFFEXPORT double get_av_grid_mean_distance(
        const AVGrid& g1, const AVGrid& g2, int nsamples = 100000);

//! The mean FRET efficiency between the cells of two accessible volume grids, by random sampling.
/*!
    Draws `nsamples` pairs of cells, one cell of each grid. A cell is drawn
    with a probability proportional to its value; only cells above 0 are
    drawn. The result is the mean over the \f$n\f$ pairs with the distances
    \f$R_k\f$ of the cell centres,
    \f[ \langle E \rangle = \frac{1}{n} \sum_{k=1}^{n} \frac{1}{1 + (R_k / R_0)^6} \f]
    The random numbers start from a new seed in each call, so two calls give
    slightly different results.

    \param[in] g1 the first grid, e.g. the donor volume of
               #IMP::bff::get_av_grid
    \param[in] g2 the second grid, e.g. the acceptor volume
    \param[in] R0 Forster radius \f$R_0\f$, Angstrom
    \param[in] nsamples number of pairs \f$n\f$. Default 100000.
    \return the mean FRET efficiency, between 0 and 1. NaN when a grid has no
            cell above 0.
*/
IMPBFFEXPORT double get_av_grid_mean_efficiency(
        const AVGrid& g1, const AVGrid& g2, double R0,
        int nsamples = 100000);

//! Distances drawn from the two grids' clouds by their weights; none if one is empty.
IMPBFFEXPORT void get_av_grid_distance_samples(
        const AVGrid& g1, const AVGrid& g2, int nsamples,
        double** out_view, int* n_out_view);

//! A set of structures or a trajectory screened against an fps.json network.
/*! What #screen_fps_network returns: for every frame the model value of every
    distance (in its `distance_type`: RDAMean, RDAMeanE or Rmp, A), its
    weighted residual against the measured value (`error_neg` below it,
    `error_pos` above; NaN where nothing is measured or the model is NaN), and
    the chi-square and reduced chi-square of every score set. Arrays are
    frames x distances and frames x sets, row-major. */
class IMPBFFEXPORT FPSScreening {
public:
    std::vector<std::string> frame_names, distance_names, distance_types, set_names;
    std::vector<double> model, residual;   //!< frames x distances
    std::vector<double> chi2, chi2r;       //!< frames x sets
    std::vector<std::string> failed;       //!< per frame: positions without a volume, ";"-joined
    std::vector<std::string> warnings;     //!< notes on the input, frame independent

    FPSScreening() {}
    int get_n_frames() const { return static_cast<int>(frame_names.size()); }
    std::vector<std::string> get_frame_names() const { return frame_names; }
    std::vector<std::string> get_distance_names() const { return distance_names; }
    std::vector<std::string> get_distance_types() const { return distance_types; }
    std::vector<std::string> get_set_names() const { return set_names; }
    std::vector<std::string> get_failed() const { return failed; }
    //! Notes on the input, e.g. a score set naming a distance that does not exist.
    std::vector<std::string> get_warnings() const { return warnings; }
    void get_model(double** out_view, int* n_rows, int* n_cols) const;
    void get_residual(double** out_view, int* n_rows, int* n_cols) const;
    void get_chi2(double** out_view, int* n_rows, int* n_cols) const;
    void get_chi2r(double** out_view, int* n_rows, int* n_cols) const;
    //! One row per frame: name, chi2 and chi2r of every set, every model distance.
    std::string get_table(const std::string& separator = "\t") const;
    IMP_SHOWABLE_INLINE(FPSScreening, out << "FPSScreening(" << frame_names.size()
                        << " frames, " << distance_names.size() << " distances)");
};
IMP_VALUES(FPSScreening, FPSScreenings);

//! Screen structures, or the frames of a trajectory, against an fps.json network.
/*! Olga's screening on IMP.bff's volumes. Every position a distance names is
    built per frame through #get_av_from_structure's fps.json door (the
    position's geometry, strip mask, contact volume, radius scale, grid and
    link search); the model distance is the type the distance declares --
    RDAMean (#States::dRDA), RDAMeanE (#States::dRDAE with its
    `Forster_radius`, 52 A when absent) or Rmp -- sampled with a fixed seed.
    Score sets are the document's `χ²` section (`distances`,
    `maximum_NaNs_allowed`, `penalty_NaN`; Olga's rules: a NaN adds the
    penalty while there are at most that many, else the set is NaN); without
    one, a single set `chi2` of every distance with a measured value. chi2r is
    chi2 over the set's distances, NaN when any is NaN.

    \param[in] fps_json the document as JSON text
    \param[in] structure_paths PDB or mmCIF files; every model of a
               multi-model PDB is a frame
    \param[in] trajectory_path optional DCD, XTC or BinaryCIF trajectory; its
               frames are the coordinates of \p structure_paths[0] (the
               topology, atoms in file order), which is then not a frame itself
    \param[in] n_samples point pairs per sampled distance
    \param[in] max_frames stop after this many frames (negative: all)
    \throw ValueException for a distance whose position is not in the document */
IMPBFFEXPORT FPSScreening screen_fps_network(
        const std::string& fps_json, const std::vector<std::string>& structure_paths,
        const std::string& trajectory_path = "", int n_samples = 50000,
        int max_frames = -1);

//! A probe network chosen from an ensemble: which label pairs (or sites) to measure (FRET, EPR/DEER).
/*! What #design_probe_network returns. Matrices are flat, row-major, and their
    getters return `(rows, cols)` numpy arrays. */
class IMPBFFEXPORT ProbeNetworkDesign {
public:
    std::string method;                      //!< "olga", "sites" or "network"
    std::string measure;                     //!< what is predicted per frame and candidate
    std::vector<std::string> frame_names;
    std::vector<std::string> position_names;  //!< the sites (fps.json positions)
    std::vector<std::string> pair_names;     //!< the candidates
    std::vector<int> pair_position1, pair_position2;  //!< indices into position_names
    std::vector<double> predictions;         //!< frames x candidates, NaN filled (Olga), dropped columns NaN
    std::vector<double> rmsd;                //!< frames x frames
    std::vector<int> dropped;                //!< candidates with too many NaN (not eligible)
    std::vector<int> selected;               //!< candidates measured, in the order they joined
    std::vector<int> selected_sites;         //!< sites in selection order (site greedy)
    std::vector<double> expected_rmsd;       //!< after each step, Angstrom (NaN without the resolution term)
    double initial_rmsd = 0.0;               //!< before any measurement
    std::vector<std::string> term_names;     //!< network: the terms
    std::vector<double> term_losses;         //!< steps x terms
    std::vector<std::string> notes;
    std::string fps_json;                    //!< the chosen network as an fps.json

    int get_n_frames() const { return (int) frame_names.size(); }
    int get_n_candidates() const { return (int) pair_names.size(); }
    std::vector<std::string> get_frame_names() const { return frame_names; }
    std::vector<std::string> get_position_names() const { return position_names; }
    std::vector<std::string> get_pair_names() const { return pair_names; }
    std::vector<int> get_pair_position1() const { return pair_position1; }
    std::vector<int> get_pair_position2() const { return pair_position2; }
    std::vector<int> get_dropped() const { return dropped; }
    std::vector<int> get_selected() const { return selected; }
    std::vector<int> get_selected_sites() const { return selected_sites; }
    std::vector<double> get_expected_rmsd() const { return expected_rmsd; }
    double get_initial_rmsd() const { return initial_rmsd; }
    std::vector<std::string> get_term_names() const { return term_names; }
    std::vector<std::string> get_notes() const { return notes; }
    std::string get_method() const { return method; }
    std::string get_measure() const { return measure; }
    std::string get_fps_json() const { return fps_json; }
    void get_predictions(double** out_view, int* n_rows, int* n_cols) const;
    void get_rmsd(double** out_view, int* n_rows, int* n_cols) const;
    void get_term_losses(double** out_view, int* n_rows, int* n_cols) const;
    IMP_SHOWABLE_INLINE(ProbeNetworkDesign,
                        out << "ProbeNetworkDesign(" << method << ", " << selected.size()
                            << " of " << pair_names.size() << " pairs, "
                            << frame_names.size() << " frames)");
};
IMP_VALUES(ProbeNetworkDesign, ProbeNetworkDesigns);

//! Choose a probe network: which label pairs to measure to tell an ensemble apart.
/*! One door for every probe-network selector IMP.bff has (FRET, or EPR/DEER
    with a distance measure), on an fps.json's positions and an
    ensemble (PDB files and their models, or a topology and a DCD/XTC
    trajectory, read as #screen_fps_network reads them).

    Per frame, every position's volume is built from its fps.json fields
    (geometry, strip mask, contact volume, grid, link search) and every
    candidate pair predicted as `options.measure`:
    - `"E"` (default): the volume-averaged efficiency \f$\langle E\rangle\f$ (Olga's),
    - `"Emp"`: the efficiency at the distance between mean positions,
    - `"RDAMean"`, `"RDAMeanE"`, `"Rmp"`: distances in Angstrom.
    The frames' pairwise RMSD is over the CA atoms every frame has (Kabsch).
    NaN handling is Olga's: a candidate with more than `max_nan_fraction`
    NaN frames is dropped, the other NaNs take the value of the nearest frame
    (by RMSD) that has one.

    `options.method`:
    - `"olga"`: Olga's greedy over pairs (Dimura et al.; #select_probe_pairs),
    - `"sites"`: greedy over labelling sites, every pair the chosen sites
      imply measured (#select_probe_positions; homo-oligomers),
    - `"network"` (default): #ProbeNetworkSelection with the terms
      `options.weights` switches on -- `resolution` (Olga's expected RMSD),
      `labelling` (`label_scores` by position name), `confidence` (pLDDT of
      the attachment residue from the B-factor, `min_confidence`),
      `benefit` (`pair_benefits` by pair name), `kinetics` (2-4 frames as
      states, uniform exchange `exchange_ms`); `unit` "pairs" or "sites";
      `weighting` of the resolution "likelihood" (default: the expected
      posterior RMSD, exp(-chi2/2)) or "olga" (Olga's chi-squared tail).

    Candidates: `options.candidates` "auto" (the document's `Mean FRET
    Efficiencies`, else its `Distances` when they are placeholders, else all
    position pairs -- chisurf's rule), "distances" or "all". Further options:
    `error` (in the measure's units; 0.05 for E, 2 A for distances),
    `forster_radius` (52; a candidate's own wins), `max_pairs` (10),
    `max_sites`, `unique_only` (true), `diag_weight` (0.99), `n_samples`
    (20000), `max_frames`, `stride` (every n-th frame), `max_nan_fraction`
    (0.2), `superpose` (true).

    The result's `fps_json` is the document with `Distances` the chosen pairs
    (distance from the first frame, errors -1: to be measured) and a score set
    `selected` -- ready for #screen_fps_network once measured.
    \throw ValueException on an unknown option value or fewer than two frames
*/
IMPBFFEXPORT ProbeNetworkDesign design_probe_network(
        const std::string& fps_json, const std::vector<std::string>& structure_paths,
        const std::string& trajectory_path = "", const std::string& options_json = "{}");

IMPBFF_END_NAMESPACE

#endif //IMPBFF_PROBEACCESSIBLEVOLUMEBUILDER_H
