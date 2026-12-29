/** \file IMP/bff/probe/ProbeRotamer.h
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_PROBEROTAMER_H
#define IMPBFF_PROBEROTAMER_H


// -------- from RotamerEnergy.h --------
/**
 *  (formerly IMP/bff/RotamerEnergy.h, now a section of this file)
 *  \brief The interaction energy of each rotamer with its protein.
 *
 * A rotamer library is a list of candidate dye conformers; scoring turns it
 * into a weighted ensemble by asking how hard each one collides with the
 * structure it is attached to. That is an all-pairs problem — every dye atom
 * against every protein atom, for every conformer — and it is the inner loop
 * of `ProbeRotamer`.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#include <IMP/bff/bff_config.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

struct FRETPairGeometry;
struct FRETPairEfficiencies;

//! Which functional form the steric term takes.
enum ProbeRotamerPotential {
    PROBE_ROTAMER_POTENTIAL_LJ = 0,     //!< 12-6 Lennard-Jones
    PROBE_ROTAMER_POTENTIAL_GAUSS = 1   //!< a soft Gaussian well, for a coarse dye
};

//! Steric and electrostatic energy of every conformer against the structure.
/*!
    \param[in] rotamer_coords,n_rotamer_coords flat,
               `n_rotamers * n_probe_atoms * 3`. A raw buffer, so numpy's array
               passes straight through -- see #brownian_walk_in_volume on why.
    \param[in] protein_coords,n_protein_coords flat, `n_protein_atoms * 3`
    \param[in] rmin_ij combined \f$R_{min}\f$ per (dye atom, protein atom),
               flat `n_probe_atoms * n_protein_atoms`
    \param[in] eps_ij combined well depth, same shape
    \param[in] q_probe per dye atom, or **empty** to skip electrostatics
    \param[in] q_protein per protein atom, or empty
    \param[in] n_rotamers,n_probe_atoms,n_protein_atoms shapes
    \param[in] potential a #ProbeRotamerPotential
    \param[in] steric_cutoff pairs beyond this contribute nothing, Angstrom
    \param[in] coulomb_cutoff the same for the screened Coulomb term
    \param[in] debye_length screening length of the Debye-Huckel term, Angstrom
    \param[in] coulomb_prefactor the `q_i q_j / r` coefficient
    \return two values per rotamer: steric energy, then electrostatic energy.
            Separate rather than summed because the Boltzmann factor treats them
            differently -- the steric term is divided by RT and the screened
            Coulomb term is already in units of it.
*/
IMPBFFEXPORT std::vector<double> probe_rotamer_interaction_energies(
        double* rotamer_coords, int n_rotamer_coords,
        double* protein_coords, int n_protein_coords,
        double* rmin_ij, int n_rmin_ij,
        double* eps_ij, int n_eps_ij,
        const std::vector<double>& q_probe,
        const std::vector<double>& q_protein,
        int n_rotamers, int n_probe_atoms, int n_protein_atoms,
        int potential,
        double steric_cutoff = 10.0,
        double coulomb_cutoff = 20.0,
        double debye_length = 10.0,
        double coulomb_prefactor = 7.0);

//! Repulsive-only LJ energy between every pair of conformers of two sets.
/*!
    The mean-field weight update needs the interaction energy of conformer *i*
    of one dye against conformer *j* of another (or against a protein, which is
    one "conformer"). Those energies **do not depend on the weights**, so they
    are computed once here and the iteration becomes a matrix-vector product.
    Recomputing the matrix inside the iteration loop instead is ten times the
    work for the same answer.

    Repulsive-only: the attractive tail (\f$r \ge R_{min}\f$) is dropped, which
    is what the mean-field treatment wants -- it is asking what is *blocked*,
    not what is bound.

    Conformer pairs whose padded axis-aligned bounding boxes do not overlap are
    skipped entirely, which is most of them once two dyes are more than a linker
    apart.

    \param[in] coords_a flat, `n_a_conf * n_a_atoms * 3`
    \param[in] coords_b flat, `n_b_conf * n_b_atoms * 3`
    \param[in] rmin,eps combined parameters, flat `n_a_atoms * n_b_atoms`
    \param[in] r_cutoff pairs beyond this contribute nothing, Angstrom
    \param[in] aabb_pad padding on each bounding box, Angstrom
    \param[in] r_floor distance clamp keeping the energy finite
    \param[out] out_view,n_out_view flat `n_a_conf * n_b_conf`. Placed before
                the defaulted parameters, not after: a parameter without a
                default may not follow one that has it, and numpy's typemap
                binds on the pair's *names*, not its position.
*/
IMPBFFEXPORT void pair_energy_matrix_kernel(
        const std::vector<double>& coords_a,
        const std::vector<double>& coords_b,
        const std::vector<double>& rmin,
        const std::vector<double>& eps,
        int n_a_conf, int n_a_atoms, int n_b_conf, int n_b_atoms,
        double** out_view, int* n_out_view,
        double r_cutoff = 12.0,
        double aabb_pad = 3.5,
        double r_floor = 0.01);

//! Internal LJ energy of each frame, over an explicit list of atom pairs.
/*!
    The bonded exclusions have already decided which atom pairs interact, so
    this takes the list rather than rediscovering it. One energy per frame.

    The vectorised form it replaces gathered `(n_frames, n_pairs, 3)` twice --
    once for each end of every pair -- before taking a single difference. At ten
    thousand frames and twelve hundred pairs that is 288 MB per gather.

    \param[in] coords,n_coords flat, `n_frames * n_atoms * 3`, zero-copy
    \param[in] index_a,index_b atom indices of each pair
    \param[in] rmin,eps combined parameters per pair
    \param[in] n_frames,n_atoms,n_pairs shapes
    \param[in] repulsive_only drop the attractive tail beyond \f$R_{min}\f$
    \param[in] r_floor distance clamp keeping the energy finite
    \return one energy per frame
*/
IMPBFFEXPORT std::vector<double> lj_pair_energies(
        double* coords, int n_coords,
        const std::vector<int>& index_a,
        const std::vector<int>& index_b,
        const std::vector<double>& rmin,
        const std::vector<double>& eps,
        int n_frames, int n_atoms, int n_pairs,
        bool repulsive_only = true,
        double r_floor = 0.01);

IMPBFF_END_NAMESPACE

// -------- from RotamerSite.h --------
/**
 *  (formerly IMP/bff/RotamerSite.h, now a section of this file)
 *  \brief Placing a rotamer library on a residue: the backbone frame, the
 *         atom selectors, and the library registry.
 *
 * The transforms and the registry resolution were Python in
 * `representation/rotamer.py`. They are kernels and file logic, not glue:
 * the backbone frame is nine multiplications a caller should not re-type,
 * the selector matching has the same ambiguity rules as the scoring one, and
 * the registry is a JSON lookup with a cutoff-suffix grammar.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#include <IMP/bff/probe/ProbeRotamerLibrary.h>

#include <string>

IMPBFF_BEGIN_NAMESPACE

// --------------------------------------------------------------------------
// The backbone frame
// --------------------------------------------------------------------------

//! CA, N, C coordinates of `(chain, residue)` in a protein frame.
/*!
    The first atom of each name that matches: same chain when both name one
    (case-blind), and the residue number when the frame carries one. A missing
    backbone atom raises -- a frame that cannot place a library is not a frame
    a caller can guess around.

    \param[in] coords flat, three per atom
    \param[in] atom_names,chain_ids one per atom; chain_ids may be empty
    \param[in] residue_indices one per atom, -1 where unknown; may be empty
    \param[in] chain the chain asked for; empty matches any
    \param[in] residue the residue number asked for
    \param[out] out_view,n_out_view nine values: CA, then N, then C
    \param[in] insertion_codes one per atom, or empty for none anywhere
    \param[in] insertion_code the residue's insertion code (`"A"` for 52A);
               empty asks for the residue without one
    \throw ValueException when CA, N or C is missing
*/
IMPBFFEXPORT void resolve_backbone_site(
        const std::vector<double>& coords,
        const std::vector<std::string>& atom_names,
        const std::vector<std::string>& chain_ids,
        const std::vector<int>& residue_indices,
        const std::string& chain, int residue,
        double** out_view, int* n_out_view,
        const std::vector<std::string>& insertion_codes =
                std::vector<std::string>(),
        const std::string& insertion_code = "");

//! The site frame's rotation: rows are x (CA->N), y (in the N-CA-C plane),
//! z = x cross y.
/*! \param[out] out_view,n_out_view nine values, row-major */
IMPBFFEXPORT void backbone_rotation(
        const std::vector<double>& ca, const std::vector<double>& n,
        const std::vector<double>& c,
        double** out_view, int* n_out_view);

//! Library coordinates into the backbone frame at CA.
/*!
    \param[in] coords flat, `n_rotamers * n_atoms * 3`, the library's own frame
    \param[in] ca,n,c the site's backbone atoms, three values each
    \param[out] out_view,n_out_view flat, the input's shape, in the protein's
               frame: `rotated + ca`
*/
IMPBFFEXPORT void transform_library_to_site(
        const std::vector<double>& coords,
        const std::vector<double>& ca, const std::vector<double>& n,
        const std::vector<double>& c,
        double** out_view, int* n_out_view);

// --------------------------------------------------------------------------
// Atom selectors
// --------------------------------------------------------------------------

//! Indices of the atoms named by FRETpredict selectors.
/*!
    A selector is `NAME` or `NAME and resname RES`. The resname clause is
    **honoured** when \p resnames is given: atom names repeat between the dye
    residue and its linker -- `C13` is in both `A48` and `C1R` -- and a
    selector that ignores the residue takes whichever comes first in the atom
    ordering, which is the dye today only by luck. Without \p resnames the
    clause cannot be checked and the first name match is returned.

    \param[in] atom_names one per atom, uppercased internally
    \param[in] selectors one entry per wanted atom
    \param[in] resnames one per atom, or empty to skip the clause check
    \return one index per selector entry, in order
    \throw ValueException naming the selector when one matches no atom
*/
IMPBFFEXPORT std::vector<int> selector_atom_indices(
        const std::vector<std::string>& atom_names,
        const std::vector<std::string>& selectors,
        const std::vector<std::string>& resnames = std::vector<std::string>());

// `selector_resnames(selectors)` lives in RotamerScoring.h beside the rest of the
// selector mini-language.

// --------------------------------------------------------------------------
// The bundled library registry
// --------------------------------------------------------------------------

//! The registry key of a library name: the name without its cutoff suffix.
/*! `'AlexaFluor 488 C1R cutoff30'` -> `'AlexaFluor 488 C1R'`. */
IMPBFFEXPORT std::string normalize_library_name(const std::string& name);

//! The cutoff of a library name, or -1 when the name carries none.
IMPBFFEXPORT int library_name_cutoff(const std::string& name);

//! The registry of the rotamer libraries that come with the package, as JSON text.
/*!
    The registry is the file `libraries.json` of the rotamer library data.
    It is read at the first call and kept in memory. Each key is the name of
    a library, e.g. `AlexaFluor 488 C1R`. Its entry holds `filename` (the
    file stem of the library) and the atom selectors of the probe: `mu` (the
    transition dipole), `r` (the centre of the chromophore), `positive` and
    `negative` (the atoms with a charge). Use it to list the libraries;
    #IMP::bff::probe_rotamer_library_metadata gives the entry of one name.

    \return JSON text of an object `{library name: entry}`
    \throw IOException when the registry file cannot be read
*/
IMPBFFEXPORT std::string probe_rotamer_library_registry();

//! One registry entry of `libraries.json`, plus the resolved spelling.
/*! The returned JSON object is the registry's own entry with `name` (the
    key), `library_name` (the name as asked) and `cutoff` added. The registry
    is read once and cached. An unknown library raises. */
IMPBFFEXPORT std::string probe_rotamer_library_metadata(const std::string& name);

//! The registry entry a library *file* belongs to, or `{}` for none.
/*! The inverse of \c library_filename: a path names a library by its stem,
    so `A48_C1R_cutoff30.drot`, `A48_C1R_cutoff30.bcif` and the `A48_C1R.rmf3`
    template all resolve to Alexa488 C1R -- the first two carrying `cutoff`
    30, the third none. This is how an explicit path still knows its *dye*:
    the coordinates are in the file, but the transition-dipole and attachment
    selectors are in the registry, and without them an ensemble cannot orient
    itself.

    A library outside the registry -- a user's own dye -- returns the empty
    object `{}` rather than raising, because that is not an error: the caller
    supplies the selectors instead. */
IMPBFFEXPORT std::string probe_rotamer_library_metadata_for_path(
        const std::string& path);

//! The library file stem the metadata and cutoff select.
/*! The registry's `filename` carries FRETpredict's default cutoff; a name
    that asks for another cutoff replaces it. */
IMPBFFEXPORT std::string library_filename(const std::string& metadata_json,
                                          int cutoff);

//! Resolve a library name (or an explicit path) to a library file.
/*!
    The FRETpredict library files (module data, `data/rotamer_library`) are
    canonical: `<stem>.pdb` + `<stem>_cutoff<N>.bcif` (+ weights) per cutoff.
    They are tried first so the *requested cutoff* is the one loaded -- the
    RMF templates hold only the cutoff-30 clustering, so resolving every name
    to `<stem>.rmf3` silently returned the wrong library for cutoff10/20.

    \param[in] name a registry name, or a path that exists
    \param[in] lib_dir an extra directory to search after the canonical one;
               empty searches the module's template directory only
    \return the existing file path
    \throw IOException when nothing matches, or when only the cutoff-30 RMF
           template exists for another cutoff (that mismatch once answered
           quietly)
*/
IMPBFFEXPORT std::string resolve_probe_rotamer_library_path(
        const std::string& name, const std::string& lib_dir = "");

//! Read a rotamer library, given by its registry name or by a file path.
/*!
    Finds the file of the library (#IMP::bff::resolve_probe_rotamer_library_path)
    and reads it: a `.drot` or `.drot.pto` container, or a `.bcif` or `.dcd`
    trajectory with the `.pdb` file of the same stem (and a
    `<stem>_weights.txt` file, when there is one) next to it. The weights
    are scaled to the sum 1. `metadata` is the registry entry of the library
    as JSON text, `{}` for a file that is not in the registry. The residue
    name of each atom comes from the file, else from the `.pdb` file next to
    it, else it is derived from the atom names and the registry entry.

    \param[in] name a registry name with or without the cutoff, e.g.
               `"AlexaFluor 488 C1R cutoff10"`, or the path of a library file
    \param[in] lib_dir a folder that is searched for the file after the
               rotamer library data of the package. Empty (default) searches
               the rotamer template folder of the package.
    \return the library: coordinates `n_rotamers * n_atoms * 3` (Angstrom),
            one weight per rotamer, atom names, residue names, elements,
            `metadata` and `path`
    \throw ValueException when `name` is neither a file nor a registry name
    \throw ValueException when the file is not a `.drot`, `.drot.pto`, `.bcif` or `.dcd` file
    \throw IOException when no file is found for a registry name, or the file cannot be read
*/
IMPBFFEXPORT ProbeRotamerLibrary load_probe_rotamer_library(const std::string& name,
                                                 const std::string& lib_dir =
                                                         "");

//! The fully stretched linker of a probe, from CB to the chromophore centre.
/*!
    The linker length an accessible volume wants, measured on the probe's
    own structure (the library's first conformer) instead of quoted:

    1. bonds are atom pairs closer than the sum of their covalent radii plus
       0.45 A (C 0.76, N 0.71, O 0.66, S 1.05, H 0.31; others 0.8);
    2. the chromophore is the largest fused ring system of \p dye_residue (a
       bond is in a ring when the graph without it still joins its atoms), and
       its centre the mean of its heavy atoms;
    3. the route is the shortest bond path from the linker's CB (the carbon
       on \p linker_residue's CA that is bonded to a sulphur) to the ring atom
       nearest it in bonds;
    4. along the route a flexible bond counts its length times
       \f$\sin(109.5^\circ / 2)\f$, the all-trans zig-zag projection; a run of
       ring bonds counts the straight distance across it; and the entry
       atom-to-centre distance is added.

    \param[in] lib the probe's rotamer library (load_probe_rotamer_library())
    \param[in] linker_residue the residue that carries CA/CB, e.g. `"C1R"`
    \param[in] dye_residue the chromophore's residue, e.g. `"A48"`
    \return Angstrom
    \throw ValueException when the library has no such CA, no CB on it, or
           no ring in the dye residue
*/
IMPBFFEXPORT double stretched_linker_length(const ProbeRotamerLibrary& lib,
                                            const std::string& linker_residue,
                                            const std::string& dye_residue);

//! The same, for a library name (`"AlexaFluor 488 C1R"`) or path.
IMPBFFEXPORT double stretched_linker_length(const std::string& library_name,
                                            const std::string& linker_residue,
                                            const std::string& dye_residue);

//! Residue names per atom, inferred from a library's registry metadata.
/*!
    The fallback for a library whose container carries no residue names and
    has no `<stem>.pdb` beside it. The dye's own residue name comes from its
    selectors; the linker's from the registry name's `_C1R` suffix, whose
    atoms are a fixed set. Empty when the metadata names no residue at all --
    an inference with nothing to infer from is a guess, and a wrong residue
    name silently selects the wrong atom.
*/
IMPBFFEXPORT std::vector<std::string> infer_probe_rotamer_resnames(
        const std::vector<std::string>& atom_names,
        const std::string& metadata_json);

IMPBFF_END_NAMESPACE

// -------- from ProbeRotamerEnsemble.h --------
/**
 *  (formerly IMP/bff/ProbeRotamerEnsemble.h, now a section of this file)
 *  \brief A rotamer library placed and screened at one labelling site.
 *
 * The fps.json position type `R1`: a FRETpredict-style 1:1 rotamer
 * library transformed into a residue's backbone frame and Boltzmann-screened
 * against the protein. Per rotamer the chromophore centre, the transition
 * dipole and the weight are kept -- and every atom, so nothing downstream has
 * to re-derive them -- which is what a FRET *rate* distribution over a pair of
 * labels needs (\f$R_{ij}\f$, \f$\kappa^2_{ij}\f$, \f$w_i w_j\f$), and not
 * just a mean position.
 *
 * A **sibling** of #IMP::bff::ProbeAccessibleVolume, not a subclass: both are
 * #IMP::bff::States, so every distance and FRET helper takes either, while an
 * ensemble is spared the grid an AV has and it does not.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#include <IMP/bff/spectroscopy/States.h>

#include <IMP/bff/structure/HierarchyFrame.h>

#include <map>

IMPBFF_BEGIN_NAMESPACE

//! fps.json `simulation_type` of a screened 1:1 rotamer library.
IMPBFFEXPORT extern const char* const SIMULATION_TYPE_R1;

// --------------------------------------------------------------------------
// The ensemble
// --------------------------------------------------------------------------

//! How a library is screened at a site: the scoring parameters.
/*! FRETpredict's, with its defaults. They are a value rather than eight
    arguments because they travel together -- a site, a pair and a whole fps
    file are all screened with one setting of them. */
struct IMPBFFEXPORT ProbeRotamerSiteOptions {
    //! K.
    double temperature;
    //! Add the Debye-Hueckel term from the dye's charge selectors.
    bool electrostatic;
    //! `"lj"` or `"gauss"`.
    std::string potential;
    //! Mask hydrogens out of the steric term.
    bool ignore_h;
    //! Probe-probe scaling of the LJ parameters.
    double sigma_scaling, epsilon_scaling;
    //! Screen against the protein residues alone
    //! (#probe_protein_only_frame): the amino acids and the modified
    //! residues of the sequence (MSE as MET), no ligands, ions, nucleic
    //! acids or waters. Default false: every atom of the structure but its
    //! waters, as the screening has always been (labelizer.org's switch
    //! "Additional obstacles" off is true here).
    bool protein_only;
    //! Name the HETATM atoms by their file names (#probe_frame_hetatm_names)
    //! before screening. A frame read the way IMP reads a PDB names every
    //! HETATM atom `HET:`, which the steric term takes for a hydrogen: with
    //! #ignore_h (the default) ligands, ions, nucleic acids and modified
    //! residues (MSE) were no obstacle at all, and a HETATM site had no
    //! backbone. Waters and monatomic ions stay masked (#probe_frame_hetatm_names).
    //! Default false: as before 2026-12-22.
    bool hetatm_obstacles;

    ProbeRotamerSiteOptions(double temperature = 298.15,
                       bool electrostatic = false,
                       const std::string& potential = "lj",
                       bool ignore_h = true, double sigma_scaling = 0.5,
                       double epsilon_scaling = 1.0, bool protein_only = false,
                       bool hetatm_obstacles = false)
        : temperature(temperature), electrostatic(electrostatic),
          potential(potential), ignore_h(ignore_h),
          sigma_scaling(sigma_scaling), epsilon_scaling(epsilon_scaling),
          protein_only(protein_only), hetatm_obstacles(hetatm_obstacles) {}

    IMP_SHOWABLE_INLINE(ProbeRotamerSiteOptions,
                        out << "RotamerSiteOptions(" << potential << ", T="
                            << temperature << ")");
};
IMP_VALUES(ProbeRotamerSiteOptions, ProbeRotamerSiteOptionsList);

//! A frame whose HETATM atoms carry their names from the file.
/*! #IMP::bff::load_protein_frames reads a PDB the way IMP does and names a
    HETATM atom `HET:` (its type `HET: SE `); this takes the name from the
    type (`SE`). ATOM records are untouched, and so are waters
    (#labelizer_is_water: `WAT`; the reader drops `HOH` and `DOD`) and
    monatomic ions (#labelizer_is_ion), which stay `HET:` and so masked with
    the hydrogens: a water or an ion is never an obstacle (owner, 2026-12-23). */
IMPBFFEXPORT ProteinFrame probe_frame_hetatm_names(const ProteinFrame& frame);

//! A frame with its protein residues alone.
/*! A residue stays when it is one of the twenty standard amino acids
    (#labelizer_standard_residues), or when #labelizer_polymer_residues says it
    is part of the polymer and stands for an amino acid (`MSE` -> `MET`, by
    the file's `MODRES`/`SEQRES` records or, without them, a peptide bond).
    Everything else goes: ligands, ions, nucleic acids, chromophores of
    several parents (`CRO`), waters. The atoms keep their order.

    \param[in] frame the structure
    \param[in] path the file the frame was read from, for its records; ""
               decides by the geometry alone
*/
IMPBFFEXPORT ProteinFrame probe_protein_only_frame(const ProteinFrame& frame,
                                                   const std::string& path = "");

//! A rotamer library placed and screened at one labelling site.
/*! From #IMP::bff::States: `points` (the chromophore centre and the weight of
    each rotamer), `attachment_point` (the site's CA), `orientations` (the
    per-rotamer transition dipoles), `position_name` and `params`. Added here:
    every atom of every rotamer, the atom and residue names they are in the
    order of, the interaction energies the weights came from, and the
    partition function. */
class IMPBFFEXPORT ProbeRotamerEnsemble : public States {
    std::vector<double> atoms_;
    std::vector<std::string> atom_names_, resnames_;
    std::vector<double> energies_;
    double partition_;
    std::string library_, chain_;
    int residue_;
    std::string insertion_code_;

public:
    //! \param[in] points flat (x, y, z, w) per rotamer -- centre and weight
    /*! \param[in] attachment_point the site's CA
        \param[in] orientations flat transition dipoles, three per rotamer
        \param[in] position_name the site's name, e.g. "A344"
        \param[in] params how the ensemble was produced
        \param[in] atoms flat, `n_rotamers * n_atoms * 3`, in the protein frame
        \param[in] atom_names,resnames one per atom of a rotamer
        \param[in] energies one per rotamer, the interaction energy scored
        \param[in] partition the Boltzmann partition function Z
        \param[in] library the library's *name* -- never a rendering of it
        \param[in] chain,residue,insertion_code the site */
    ProbeRotamerEnsemble(
            const std::vector<double>& points = std::vector<double>(),
            const std::vector<double>& attachment_point =
                    std::vector<double>(),
            const std::vector<double>& orientations = std::vector<double>(),
            const std::string& position_name = "",
            const std::map<std::string, std::string>& params =
                    std::map<std::string, std::string>(),
            const std::vector<double>& atoms = std::vector<double>(),
            const std::vector<std::string>& atom_names =
                    std::vector<std::string>(),
            const std::vector<std::string>& resnames =
                    std::vector<std::string>(),
            const std::vector<double>& energies = std::vector<double>(),
            double partition = 0.0, const std::string& library = "",
            const std::string& chain = "", int residue = 0,
            const std::string& insertion_code = "");

    //! Every atom of every rotamer, flat `n_rotamers * n_atoms * 3`.
    void get_atoms(double** out_view, int* n_out_view) const;
    //! The interaction energy of each rotamer, kT.
    void get_energies(double** out_view, int* n_out_view) const;
    //! The chromophore centres, flat `n_rotamers * 3` -- `points` without the
    //! weight column.
    void get_centres(double** out_view, int* n_out_view) const;
    //! The normalised weights, one per rotamer -- `points`' fourth column.
    void get_weights(double** out_view, int* n_out_view) const;

    std::vector<std::string> get_atom_names() const { return atom_names_; }
    std::vector<std::string> get_resnames() const { return resnames_; }
    double get_partition() const { return partition_; }
    std::string get_library() const { return library_; }
    std::string get_chain() const { return chain_; }
    int get_residue() const { return residue_; }
    //! The site residue's insertion code, empty for none.
    std::string get_insertion_code() const { return insertion_code_; }
    int get_n_rotamers() const { return get_n_points(); }
    //! Atoms per rotamer; zero when the ensemble carries no atoms.
    int get_n_atoms() const;

    //! How many conformers this site's ensemble is really carrying.
    /*!
        Kish's effective sample size, \f$(\sum w)^2 / \sum w^2\f$. The library
        is one fixed sample of the *free* dye; a site reweights that sample and
        never resamples it, so what the site gets is only as good as the
        overlap between the sample and the conformations the site allows. The
        rotamer count does not show this -- a site can keep twenty rotamers and
        put three quarters of the weight on one of them.

        Measured on the bundled pins (2026-08-24): at Hsp90 residue 637 the
        cutoff-30 library carries **1.7**, and the answer it gives differs from
        the cutoff-10 library's by 0.068 in E and 0.32 in
        \f$\langle\kappa^2\rangle\f$. At the pp11 sites, which are open, the
        same comparison moves E by 0.008. Below roughly ten, treat what this
        ensemble says as unsupported and load a deeper cutoff.
    */
    double get_effective_sample_size() const;

    //! \f$R_{ij}\f$, \f$\kappa^2_{ij}\f$ and \f$w_i w_j\f$ against \p other.
    /*! \param[in] other any states: an AV cloud has no dipoles, and the
                   isotropic \f$\kappa^2 = 2/3\f$ is used for it
        \param[in] use_dipoles false ignores both ensembles' dipoles and puts
                   \f$\kappa^2 = 2/3\f$ on every pair -- the fps.json and
                   #IMP::bff::ProbeNetworkRestraint convention, which is what
                   makes a rotamer distance comparable with an AV's */
    FRETPairGeometry pair_geometry(const States& other,
                                   bool use_dipoles = true) const;

    //! The pair's FRET rate distribution and its three averages.
    /*! \param[in] other the acceptor states
        \param[in] forster_radius \f$R_0\f$ at \f$\kappa^2 = 2/3\f$, A
        \param[in] tau0 donor lifetime, ns; negative leaves `k_fret` empty */
    FRETPairEfficiencies pair_distribution(const States& other,
                                           double forster_radius,
                                           double tau0 = -1.0) const;

    //! The same, with \f$R_0\f$ computed from the two dyes' spectra.
    /*! FRETpredict's convention: the pair's own \f$\langle\kappa^2\rangle\f$
        enters \f$R_0\f$, which is then applied with the isotropic formula.
        \param[in] donor,acceptor dye names in the bundled spectra library
        \throw ValueException when either dye is unknown */
    FRETPairEfficiencies pair_distribution_from_probes(
            const States& other, const std::string& donor,
            const std::string& acceptor, double tau0 = -1.0) const;

    //! Place \p library on `(chain, residue)` of \p frame and screen it.
    /*!
        The scoring is FRETpredict's (Lennard-Jones or Gaussian, optionally
        Debye-Hueckel): the labelled residue's own atoms and, by default,
        hydrogens are not obstacles.

        Which atom is the chromophore centre, and which two span the
        transition dipole, come from the library's registry metadata (`r` and
        `mu`). A library with neither falls back to its first atom for the
        centre and to the vector from its first atom to its second for the
        dipole -- a direction, not the dye's, so an off-registry library
        should carry selectors.

        \param[in] frame the protein
        \param[in] chain,residue the labelled site; an empty chain matches any
        \param[in] library the rotamer library, with its metadata
        \param[in] options the screening parameters
        \param[in] position_name the ensemble's name; empty makes it
                   `<chain><residue><insertion_code>`
        \param[in] insertion_code the site residue's insertion code (`"A"` for
                   52A); empty is the residue without one
        \throw ValueException when the site has no CA, N or C, or when a
               selector matches no atom
    */
    static ProbeRotamerEnsemble from_frame(
            const ProteinFrame& frame, const std::string& chain, int residue,
            const ProbeRotamerLibrary& library,
            const ProbeRotamerSiteOptions& options = ProbeRotamerSiteOptions(),
            const std::string& position_name = "",
            const std::string& insertion_code = "");

    //! The same, reading the structure and the library from their files.
    /*! A separate name and not an overload: SWIG turns keyword arguments off
        for an overloaded function, and `from_site(pdb, "A", 452, dye,
        position_name="A452")` is how every caller of this writes it. */
    /*!
        \param[in] structure a PDB (or multi-MODEL PDB) path
        \param[in] chain,residue the labelled site
        \param[in] library a registry name, a locator or a path
        \param[in] options the screening parameters
        \param[in] position_name the ensemble's name
        \param[in] frame_index which model of a multi-MODEL PDB
        \param[in] insertion_code the site residue's insertion code, empty
                   for none
        \throw ValueException when \p frame_index is past the last model
    */
    static ProbeRotamerEnsemble from_site(
            const std::string& structure, const std::string& chain,
            int residue, const std::string& library,
            const ProbeRotamerSiteOptions& options = ProbeRotamerSiteOptions(),
            const std::string& position_name = "", int frame_index = 0,
            const std::string& insertion_code = "");

    IMP_SHOWABLE_INLINE(ProbeRotamerEnsemble,
                        out << "RotamerEnsemble(" << get_n_rotamers()
                            << " rotamers, \"" << library_ << "\", Z="
                            << partition_ << ")");
};
IMP_VALUES(ProbeRotamerEnsemble, ProbeRotamerEnsembles);

// --------------------------------------------------------------------------
// Weighted averaging over an ensemble
// --------------------------------------------------------------------------

//! Per-frame weights from a pair of partition functions.
/** Named `rotamer_frame_weights` for its first caller; nothing in it is
    particular to a rotamer. Two partition functions per frame -- from
    rotamer libraries, from an umbrella sampling, from anything that can say
    how much of its ensemble each frame leaves -- weight the frames by their
    product. */
/** `z` is `(n_frames, 2)` flattened -- the donor's and acceptor's partition
    function in each frame. The weight of a frame is the product, normalised
    over frames. A single `(2,)` row means one frame and weight 1.

    When every product is zero the weights are uniform rather than undefined:
    a frame in which neither dye has any accessible conformer says nothing
    about the others. */
IMPBFFEXPORT void frame_weights_from_partitions(
        double* z_values, int n_frames, int n_pair,
        double** out_view, int* n_out_view);

//! Weighted mean, standard deviation and standard error of `values`.
/** Non-finite values and their weights are dropped first -- a frame where the
    dye could not be placed contributes nothing rather than poisoning the mean.
    The weights are renormalised **after** that removal, so the surviving
    frames still sum to one.

    Returns `(mean, sd, se)`; all three are NaN when nothing is finite. The
    standard error divides by the *count* of surviving frames, not by the
    effective count. */
IMPBFFEXPORT std::vector<double> weighted_average_sd_se(
        double* values, int n_values,
        double* weights, int n_weights);

//! The effective number of contributing frames, `exp` of the entropy.
/** Zero weights are dropped, then `exp(-sum w log(w / uniform))`. Equals the
    frame count for uniform weights and falls toward 1 as the weight
    concentrates on one frame. Zero when nothing contributes. */
IMPBFFEXPORT double effective_frame_fraction(double* weights, int n_weights);

IMPBFF_END_NAMESPACE

#include <IMP/bff/fret/FRET.h>

// -------- ProbeRotamer: a labelled pair over a trajectory --------
/**
 *  (formerly IMP/bff/RotamerFret.h, then the FRET-named class in the fret
 *  theme; renamed `ProbeRotamer` and moved here on 2026-12-11 because the
 *  screened-rotamer-library engine serves dyes, spin labels and crosslinkers
 *  alike -- FRET is one of its outputs, not its name)
 *  \brief FRET over a trajectory from two screened rotamer libraries.
 *
 * The driver FRETpredict is: place a rotamer library at each of two labelled
 * residues in every frame, screen both against the protein, and report the
 * pair's \f$\langle\kappa^2\rangle\f$ and its efficiency in the three
 * averaging limits, frame by frame.
 *
 * **The parameter names here are FRETpredict's**, deliberately -- `fixed_R0`,
 * `ign_H`, `libname_1`, `r0lib` -- because the parity harness
 * (`test/cgprobe/rotamer/expensive_test_fretpredict_parity.py`) hands the *same*
 * keyword dictionary to this class and to FRETpredict and compares the files
 * they write. A rename here would be a rename of the experiment.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */


IMPBFF_BEGIN_NAMESPACE

//! What one frame of a trajectory says about a labelled pair.
struct IMPBFFEXPORT ProbeRotamerFrameResult {
    //! The two partition functions, donor first: how much of each library the
    //! site leaves accessible.
    double z_donor, z_acceptor;
    double kappa2_avg;
    //! The three averaging limits (see #IMP::bff::FRETPairEfficiencies).
    double static_efficiency, dynamic1, dynamic2;

    ProbeRotamerFrameResult()
        : z_donor(0), z_acceptor(0), kappa2_avg(2.0 / 3.0),
          static_efficiency(0), dynamic1(0), dynamic2(0) {}

    IMP_SHOWABLE_INLINE(ProbeRotamerFrameResult,
                        out << "ProbeRotamerFrameResult(E=" << static_efficiency
                            << ", k2=" << kappa2_avg << ")");
};
IMP_VALUES(ProbeRotamerFrameResult, ProbeRotamerFrameResults);

//! FRET over a trajectory from two screened rotamer libraries.
class IMPBFFEXPORT ProbeRotamer {
    std::vector<ProteinFrame> frames_;
    std::vector<int> residues_;
    std::vector<std::string> chains_;
    //! Two, the sites' insertion codes; empty strings for none.
    std::vector<std::string> insertion_codes_;
    std::string donor_, acceptor_, libname_1_, libname_2_, r0lib_;
    std::string output_prefix_;
    ProbeRotamerSiteOptions site_;
    ProbeRotamerLibrary lib_1_, lib_2_;
    bool fixed_r0_;
    double r0_, z_cutoff_;
    std::vector<double> user_weights_, weights_;

    std::vector<double> z_values_, k2_values_, estatic_, edynamic1_,
            edynamic2_;

    void load_libraries();
    //! Site \p k as the file names spell it: `52`, `52A`.
    std::string site_text(int k) const;
    void write_summary(const std::string& prefix,
                       const std::vector<double>& k2,
                       const std::vector<double>& es,
                       const std::vector<double>& ed1,
                       const std::vector<double>& ed2,
                       const std::vector<double>& weights) const;

    //! The frames-in constructor #from_frames uses.
    ProbeRotamer(const std::vector<ProteinFrame>& frames,
                const std::vector<int>& residues,
                const std::vector<std::string>& chains,
                const std::string& donor, const std::string& acceptor,
                const std::string& libname_1, const std::string& libname_2,
                const ProbeRotamerSiteOptions& site, bool fixed_R0, double r0,
                const std::string& r0lib, double z_cutoff,
                const std::string& output_prefix,
                const std::vector<double>& user_weights,
                const std::vector<std::string>& insertion_codes);

public:
    //! \param[in] protein a PDB (or multi-MODEL PDB) path
    /*! \param[in] residues the two labelled residue numbers
        \param[in] chains their chains; empty matches any
        \param[in] donor,acceptor the dye names the spectra are looked up by
        \param[in] libname_1,libname_2 the two rotamer libraries
        \param[in] temperature K
        \param[in] electrostatic add the Debye-Hueckel term
        \param[in] potential `lj` or `gauss`
        \param[in] ign_H mask hydrogens out of the steric term
        \param[in] sigma_scaling,epsilon_scaling dye-probe LJ scaling
        \param[in] fixed_R0 keep \p r0 rather than computing one per frame
        \param[in] r0 the Förster radius, **Angström** (it was nanometres
                   until 2026-08-25, when R0 became one unit across the
                   package: a fixed 5.5 nm is 55 here)
        \param[in] r0lib a dye-library CIF to take the spectra from
        \param[in] z_cutoff frames where either partition function falls below
                   this report NaN rather than a number the screening does not
                   support
        \param[in] output_prefix what #save writes its files under
        \param[in] max_frames stop after this many; negative reads all
        \param[in] user_weights one per frame, for the summary table
        \param[in] insertion_codes the two residues' insertion codes (`"A"`
                   for 52A), or empty for none; the output files then name
                   the site `52A`
        \throw ValueException unless exactly two residues are given */
    ProbeRotamer(const std::string& protein,
                const std::vector<int>& residues = std::vector<int>(),
                const std::vector<std::string>& chains =
                        std::vector<std::string>(),
                const std::string& donor = "AlexaFluor 488",
                const std::string& acceptor = "AlexaFluor 594",
                const std::string& libname_1 = "AlexaFluor 488 C1R cutoff30",
                const std::string& libname_2 = "AlexaFluor 594 C1R cutoff30",
                double temperature = 300.0, bool electrostatic = false,
                const std::string& potential = "lj", bool ign_H = true,
                double sigma_scaling = 0.5, double epsilon_scaling = 1.0,
                bool fixed_R0 = false, double r0 = 54.0,
                const std::string& r0lib = "", double z_cutoff = 0.05,
                const std::string& output_prefix = "res",
                int max_frames = -1,
                const std::vector<double>& user_weights =
                        std::vector<double>(),
                const std::vector<std::string>& insertion_codes =
                        std::vector<std::string>());

    //! The same, over frames a caller already has.
    /*! The door for the formats this module does not read itself: an RMF
        trajectory becomes `ProteinFrame` values (`protein_frames_from_rmf`)
        and comes in here.

        A named factory and not a second constructor, because SWIG turns
        keyword arguments off for anything overloaded and the constructor's
        twenty parameters are keyword arguments in every caller. */
    static ProbeRotamer from_frames(
            const std::vector<ProteinFrame>& frames,
                const std::vector<int>& residues,
                const std::vector<std::string>& chains =
                        std::vector<std::string>(),
                const std::string& donor = "AlexaFluor 488",
                const std::string& acceptor = "AlexaFluor 594",
                const std::string& libname_1 = "AlexaFluor 488 C1R cutoff30",
                const std::string& libname_2 = "AlexaFluor 594 C1R cutoff30",
                double temperature = 300.0, bool electrostatic = false,
                const std::string& potential = "lj", bool ign_H = true,
                double sigma_scaling = 0.5, double epsilon_scaling = 1.0,
                bool fixed_R0 = false, double r0 = 54.0,
                const std::string& r0lib = "", double z_cutoff = 0.05,
            const std::string& output_prefix = "res",
            const std::vector<double>& user_weights = std::vector<double>(),
            const std::vector<std::string>& insertion_codes =
                    std::vector<std::string>());

    //! What one frame says: both partition functions, ⟨κ²⟩ and the three
    //! efficiencies.
    /*! \note With `fixed_R0` false this **sets** the object's `r0` to the one
        this frame's \f$\langle\kappa^2\rangle\f$ gives, which is what
        FRETpredict does and why `r0` is readable afterwards. */
    ProbeRotamerFrameResult frame_fret(const ProteinFrame& frame);

    //! Every frame, into the value arrays.
    /*! A frame where either partition function is at or below `z_cutoff`
        keeps its partition functions and reports NaN for the rest: the
        screening left the dye nowhere to be, and a number computed from that
        would be a number about the fallback, not about the structure. */
    void trajectory_analysis();

    //! Write the FRETpredict-style output files.
    /*!
        `<prefix>-Z-<r1>-<r2>.dat` and one each for `w_s`, `k2`, `Es`, `Ed1`,
        `Ed2`, plus a labelled `-data-` table of (average, SD, SE) per
        quantity. A text table and not a pickled DataFrame: a `.pkl` cannot be
        read without the library that wrote it.

        \param[in] output_prefix overrides the constructor's
        \throw ValueException when `user_weights` is not one per frame
    */
    void save(const std::string& output_prefix = "");

    //! Recompute the summary table from the saved files with other weights.
    /*!
        \param[in] boltzmann_weights weight each frame by the product of its
                   two partition functions (read back from the `-Z-` file)
        \param[in] user_weights one per frame, multiplied into the above
        \param[in] output_prefix where the table goes; the inputs are always
                   read from the constructor's prefix
    */
    void reweight(bool boltzmann_weights = false,
                  const std::vector<double>& user_weights =
                          std::vector<double>(),
                  const std::string& output_prefix = "");

    //! #trajectory_analysis followed by #save.
    void run();

    //! `(n_frames, 2)` partition functions, donor first.
    void get_z_values(double** out_view, int* n_out_view) const;
    //! One per frame; NaN where the screening left nothing.
    void get_k2_values(double** out_view, int* n_out_view) const;
    void get_estatic_values(double** out_view, int* n_out_view) const;
    void get_edynamic1_values(double** out_view, int* n_out_view) const;
    void get_edynamic2_values(double** out_view, int* n_out_view) const;

    //! The Förster radius in Å -- the fixed one, or the last frame's.
    double get_r0() const { return r0_; }
    //! The two labelled residues, and the chains they are on.
    std::vector<int> get_residues() const { return residues_; }
    std::vector<std::string> get_chains() const { return chains_; }
    std::vector<std::string> get_insertion_codes() const { return insertion_codes_; }
    //! The two dyes, and the two libraries screened at their sites.
    std::string get_donor() const { return donor_; }
    std::string get_acceptor() const { return acceptor_; }
    std::string get_libname_1() const { return libname_1_; }
    std::string get_libname_2() const { return libname_2_; }
    int get_n_frames() const { return static_cast<int>(frames_.size()); }
    std::string get_output_prefix() const { return output_prefix_; }

    IMP_SHOWABLE_INLINE(ProbeRotamer,
                        out << "ProbeRotamer(" << frames_.size() << " frames, "
                            << donor_ << " -> " << acceptor_ << ")");
};

IMPBFF_END_NAMESPACE

#endif
