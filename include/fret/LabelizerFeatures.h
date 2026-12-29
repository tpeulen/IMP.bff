#ifndef IMPBFF_LABELIZER_FEATURES_H
#define IMPBFF_LABELIZER_FEATURES_H

/**
 *  \file IMP/bff/fret/LabelizerFeatures.h
 *  \brief The structural quantities a label-site score is computed from:
 *         secondary structure, half-sphere exposure, relative solvent
 *         accessibility, residue depth, and an imported conservation grade.
 *
 * These were the parts of the Labelizer package (Gebhardt *et al.*,
 * *Nat. Commun.* **16**, 4147, 2025) that did not run: `ss` shelled out to
 * DSSP and refused to start on macOS at all
 * (`secondary_structure.py:126`, `RuntimeError("Unknown platform")`), while
 * `se` and `me` shelled out to MSMS, whose bundled binaries are 32-bit
 * ppc/i386 Mach-O. A score model whose default solvent-exposure term cannot be
 * evaluated is not a model anyone can check, so the two external programs are
 * replaced here by native kernels and the difference is *measured* rather than
 * asserted — see `okf/validation/labelizer_ab.md`.
 *
 * Nothing here re-implements a kernel the module already has: the accessible
 * surface comes from #IMP::bff::solvent_accessible_surface_area, the structure
 * from #IMP::bff::read_pdb_records.
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#include <IMP/bff/bff_config.h>

#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/bff/structure/Consurf.h>
#include <map>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

// ---------------------------------------------------------------------------
// The residue view
// ---------------------------------------------------------------------------

//! One residue, and where its atoms are in the flat arrays of #LabelizerStructure.
/*! The backbone indices are resolved once, at read time, because every kernel
    below wants them and each would otherwise re-scan the atom list. A missing
    atom is `-1` and stays `-1`: a residue without a CA cannot be scored, and
    substituting a neighbouring atom yields a plausible, wrong answer. */
struct IMPBFFEXPORT LabelizerResidue {
    //! Author chain identifier, as the PDB writes it.
    std::string chain;
    //! Author residue number.
    int seq_id;
    //! The insertion code, PDB column 27; empty when blank. `52`, `52A` and
    //! `52B` are three residues with the same #seq_id.
    std::string insertion_code;
    //! Three-letter residue name, e.g. `"TRP"`.
    std::string comp_id;
    //! Indices into #LabelizerStructure::xyz (as triples) and the parallel arrays.
    std::vector<int> atoms;
    //! Backbone atom indices, or -1 when the atom is absent.
    int n, ca, c, o, cb;

    LabelizerResidue() : seq_id(0), n(-1), ca(-1), c(-1), o(-1), cb(-1) {}
    IMP_SHOWABLE_INLINE(LabelizerResidue,
                        out << "LabelizerResidue(" << chain << seq_id << insertion_code
                            << ":" << comp_id << ")");
};
IMP_VALUES(LabelizerResidue, LabelizerResidues);

//! A structure as the scoring layer sees it: flat coordinates, grouped residues.
struct IMPBFFEXPORT LabelizerStructure {
    //! `3N` coordinates, xyzxyz…
    std::vector<double> xyz;
    //! `N` van der Waals radii.
    std::vector<double> vdw;
    //! `N` temperature factors from the same selected atoms as the coordinates.
    std::vector<double> bfactor;
    //! `N` atom names, stripped of padding.
    std::vector<std::string> atom_name;
    //! Residues in file order.
    std::vector<LabelizerResidue> residues;

    //! Optional: one solvent-excluded-surface radius per atom (MSMS's
    //! united-atom radii, #IMP::bff::msms_atom_radius), for
    //! #labelizer_ses_depth. Empty: derived from the residue and atom names.
    std::vector<double> ses_radius;

    //! Optional: the atoms around the residues that are not residues of
    //! their own here -- ligands, ions, nucleic acids, modified residues,
    //! waters. `3M` coordinates, `M` surface radii and `M` residue names
    //! (`HOH` for a water). They are scored nowhere, and are part of the
    //! environment the depth of #labelizer_ses_depth is measured against when
    //! the caller asks for it. The kernels that read the arrays above never
    //! read these.
    std::vector<double> environment_xyz;
    std::vector<double> environment_radius;
    std::vector<std::string> environment_comp_id;

    //! Optional: the points each residue's depth averages over, when these
    //! are not the residue's own atoms -- every alternate location, say, as
    //! MSMS's residue depth averaged over Biopython's unpacked atom list.
    //! `3K` coordinates and `K` residue indices; empty: the residue's atoms.
    std::vector<double> depth_xyz;
    std::vector<int> depth_residue;

    //! Number of atoms.
    std::size_t size() const { return vdw.size(); }
};

//! The twenty standard amino acids, three-letter, uppercase.
IMPBFFEXPORT const std::vector<std::string>& labelizer_standard_residues();

//! Reads a PDB file into a #IMP::bff::LabelizerStructure: flat atom arrays grouped into residues.
/*! A residue is a chain, a residue number and an insertion code: `52`,
    `52A` and `52B` are three residues. Each residue lists its atoms and the
    indices of its N, CA, C, O and CB atoms (-1 when the atom is absent). Per
    atom the structure holds the coordinates in Angstrom, the van der Waals
    radius, the B-factor, the atom name and the radius for the
    solvent-excluded surface. With `protein_only` the atoms of all other
    residues (ligands, ions, nucleic acids, modified residues, waters) are
    stored as environment (`environment_xyz`, `environment_radius`,
    `environment_comp_id`) and are no residues. In a file with several
    models a new model starts where the first atom of the file appears
    again.

    \param[in] pdb_path PDB file
    \param[in] protein_only true (default): only the twenty standard amino
               acids are residues; false: every residue of the file is a
               residue and the environment stays empty
    \param[in] model index of the model to read, counted from 0 (default 0)
    \return the structure, with the residues in file order
    \throw IMP::IOException when the file cannot be opened or has no coordinates
    \throw IMP::ValueException when the file has no model with this index
*/
IMPBFFEXPORT LabelizerStructure labelizer_read_structure(const std::string& pdb_path,
                                           bool protein_only = true,
                                           int model = 0);

// ---------------------------------------------------------------------------
// What a HETATM residue is: part of the chain, or its environment
// ---------------------------------------------------------------------------

//! A water, by its residue name: `HOH`, `WAT` (labelizer.org's reader and
//! Biopython's), `DOD`.
IMPBFFEXPORT bool labelizer_is_water(const std::string& comp_id);

//! A monatomic ion, by its residue name: the wwPDB chemical component
//! dictionary's one-atom ions of a metal or a halogen.
/*! Owner, 2026-12-23: an ion is never an obstacle or part of a surface where
    a water is not -- labelizer.org counts neither. The list is explicit:
    the CCD components whose `_chem_comp.formula` is a single metal or halogen
    atom and whose `_chem_comp.name` is an ion (`NA` sodium, `CL` chloride,
    `ZN` zinc, `FE2` Fe(II), `IOD` iodide, ...); alkali, alkaline-earth,
    transition, post-transition and lanthanide metals and the halides.
    Polyatomic ions (`SO4`, `PO4`, `NO3`, `NH4`, `OH`, `CO3`, ...) are not in
    it: they are ligands. Neither are lone non-metal atoms (`O`, `S`, `SE`).
    Water models of MD files (`SOD`, `CLA`, `POT`) are not CCD names and not
    in it either. */
IMPBFFEXPORT bool labelizer_is_ion(const std::string& comp_id);

//! The CCD names #labelizer_is_ion knows, sorted.
IMPBFFEXPORT const std::vector<std::string>& labelizer_ion_names();

//! The standard amino acid or nucleotide a modified residue stands for, by
//! its name alone: `MSE` -> `MET`, `SEP` -> `SER`, `MLY` -> `LYS`, ... A
//! standard name stands for itself; a name the table does not know gives "".
/*! The fallback of #labelizer_polymer_residues for a file whose records do
    not name the parent (a file without `MODRES`). A small table of the
    modifications deposited structures carry most often, the parents the wwPDB
    chemical component dictionary gives (`_chem_comp.mon_nstd_parent_comp_id`). */
IMPBFFEXPORT std::string labelizer_modified_residue_parent(const std::string& comp_id);

//! One residue #labelizer_polymer_residues decided about.
struct IMPBFFEXPORT LabelizerPolymerResidue {
    std::string chain;
    int seq_id;
    std::string insertion_code;
    std::string comp_id;
    //! Part of the polymer chain (the sequence) rather than a molecule beside it.
    bool polymer;
    //! The standard residue it stands for (`MSE` -> `MET`); "" when it is not
    //! part of the polymer, or when its record names several (`CRO`, a
    //! chromophore made of three residues) or the table does not know it.
    std::string parent_comp_id;
    //! What decided it: `MODRES`, `SEQRES`, `pdbx_struct_mod_residue`,
    //! `entity_poly_seq` (the file's records), `peptide bond` (the geometry,
    //! for a chain the file has no records of); prefixed `not in` when the
    //! records or the geometry say no.
    std::string rule;

    LabelizerPolymerResidue() : seq_id(0), polymer(false) {}
    IMP_SHOWABLE_INLINE(LabelizerPolymerResidue,
                        out << "LabelizerPolymerResidue(" << chain << seq_id << insertion_code
                            << ":" << comp_id << " " << (polymer ? "polymer" : "not polymer")
                            << " " << parent_comp_id << " " << rule << ")");
};
IMP_VALUES(LabelizerPolymerResidue, LabelizerPolymerResidues);

//! Which residues recorded as HETATM are part of the polymer chain.
/*!
    A modified residue -- selenomethionine (`MSE`), a phosphoserine (`SEP`),
    a methylated lysine (`MLY`) -- is deposited as HETATM, as are the ligands,
    ions and waters beside the chain. Which of the two a HETATM residue is,
    is decided per residue, in this order:

    1. the file's record of that residue: a PDB `MODRES` line (chain, number,
       insertion code and name), an mmCIF `_pdbx_struct_mod_residue` row
       (`auth_asym_id`, `auth_seq_id`, `PDB_ins_code`). Part of the polymer;
       the parent is the record's (`stdRes`, `parent_comp_id`), "" when the
       records of one residue name different parents.
    2. the file's sequence of that chain: the PDB `SEQRES` lines of the chain,
       the mmCIF `_entity_poly_seq` of the entity whose
       `_entity_poly.pdbx_strand_id` names the chain. Part of the polymer if
       the residue's name is in the sequence; the parent from
       #labelizer_modified_residue_parent.
    3. no record of the chain at all (an uploaded file reduced to its
       coordinates): the geometry. Part of the polymer if its N is within
       `1.33 +- peptide_bond_tolerance` Angstrom of the C of another residue
       of the same chain, or its C of another residue's N (a peptide bond);
       the parent from #labelizer_modified_residue_parent.

    \param[in] s the residues, with their N and C atoms (`n`, `c`) where they
               have them: every residue of the model that may be bonded to a
               candidate, waters left out
    \param[in] candidates the indices in `s.residues` to decide about
    \param[in] path the file the residues were read from (`.cif`/`.mmcif`:
               mmCIF, else PDB), for its records; "" for none (the geometry)
    \param[in] peptide_bond_tolerance Angstrom around 1.33
    \return one entry per candidate, in the order of \p candidates
*/
IMPBFFEXPORT std::vector<LabelizerPolymerResidue> labelizer_polymer_residues(
        const LabelizerStructure& s, const std::vector<int>& candidates,
        const std::string& path, double peptide_bond_tolerance = 0.25);

// ---------------------------------------------------------------------------
// Geometry the reference needed and biopython supplied
// ---------------------------------------------------------------------------

//! The Cbeta position of a residue, real or reconstructed for glycine.
/*!
    A glycine has no Cbeta, and the reference builds a virtual one rather than
    skipping the residue: the N vector is centred on CA, rotated by -120
    degrees about the CA->C axis, and added back to CA
    (`fret_score.py:293`, itself lifted from `Bio/PDB/HSExposure.py`).

    \param[in] s the structure
    \param[in] residue index into `s.residues`
    \param[out] out_view,n_out_view three coordinates, or zero-length when the
                residue lacks the backbone atoms to place one
*/
IMPBFFEXPORT void labelizer_cbeta_position(const LabelizerStructure& s, int residue,
                                    double** out_view, int* n_out_view);

//! Gives the half-sphere exposure of every residue: the numbers of neighbours on the side-chain side and on the other side.
/*! For residue \f$ i \f$ the neighbours are the CA atoms of all other
    residues closer than `radius` to its CA atom. With the vector
    \f$ d \f$ from the CA of residue \f$ i \f$ to the CA of a neighbour and
    the direction \f$ u \f$ from CA to CB, a neighbour counts as `up` when
    \f$ d \cdot u > 0 \f$ and as `down` otherwise. A residue without CB (a
    glycine) takes the CB built from N, CA and C
    (#IMP::bff::labelizer_cbeta_position). Many `up` neighbours mean a
    buried side chain.

    \param[in] s structure, as read by #IMP::bff::labelizer_read_structure
    \param[in] radius radius of the sphere around CA, Angstrom
    \return flat array of length 2 * n_residues: `up` and `down` of residue
            0, then of residue 1, and so on, in the order of `s.residues`.
            A residue without CA, or without CB and without the atoms to
            build one, has 0 and 0.
*/
IMPBFFEXPORT void labelizer_half_sphere_exposure(const LabelizerStructure& s, double radius,
                                          double** out_view, int* n_out_view);

//! Biopython 1.84's `HSExposureCB`, count for count, on plain arrays.
/*!
    #labelizer_half_sphere_exposure is this module's own reading of the
    measure. This one is Biopython's (`Bio/PDB/HSExposure.py`, as labelizer.org
    called it for its `I_SE*_HSE*` models) restated rule for rule, so a caller
    that reads the structure itself gets the same integers and the same
    residues as `HSExposureCB(model, radius)`:

    * **Which residues take part** is decided by `CaPPBuilder().build_peptides`:
      within one chain, consecutive residues whose names are among the twenty
      standard amino acids (`is_aa(standard=True)`) and whose CA atoms are
      closer than 4.3 A form a polypeptide. The CA-CA distance is evaluated as
      Biopython does, in single precision (`Atom.__sub__` on float32
      coordinates), over every alternate location of either CA. A residue in
      no polypeptide of at least two residues gets no value **and is nobody's
      neighbour**.
    * **The side-chain direction** is CB - CA; for a residue named `GLY` it is
      the pseudo-CB (N rotated by -120 degrees about CA->C, centred on CA)
      even when the file has a CB. A non-glycine without CB gets no value.
    * **The counts**: every CA of every other polypeptide residue with
      `|d| < radius` (strict) is `up` when `arccos(d.pcb / (|d||pcb|)) < pi/2`
      (strict; a NaN cosine counts as -1, i.e. `down`, as Python's
      `max(-1, min(c, 1))` makes it), else `down`. Arithmetic in double on
      the given coordinates, summed in Biopython's order, without contraction
      into fused multiply-adds.

    Biopython raises (`AttributeError`) for a glycine lacking N or C that has
    any neighbour; so does this, with IMP::ValueException.

    \param[in] chain_ids one per residue, residues in the order
               `for chain in model: for residue in chain` visits them; a
               change of id between neighbours starts a new chain
    \param[in] residue_names `Residue.get_resname()`, one per residue
    \param[in] in_backbone,n_backbone,n_backbone_cols `(n, 12)` float64:
               N, CA, C, CB coordinates (the selected alternate location);
               NaN in a row's three columns marks the atom absent
    \param[in] in_ca_alt,n_ca_alt,n_ca_alt_cols `(m, 3)` every alternate
               location of disordered CA atoms (`disordered_get_list()`); may
               be `(0, 3)`
    \param[in] in_ca_alt_residue,n_ca_alt_residue `(m,)` int32, the residue
               each alternate CA belongs to; a residue listed here is
               connected over these positions instead of its CA column
    \param[in] radius sphere radius in A (Biopython's default 12;
               labelizer.org's `I_SE4_HSE1_10A` uses 10)
    \param[out] out_hse,n_hse_rows,n_hse_cols `(n, 2)` int32, `(up, down)`
                per residue, `(-1, -1)` where Biopython has no key
*/
IMPBFFEXPORT void labelizer_half_sphere_exposure_cb(
        const std::vector<std::string>& chain_ids,
        const std::vector<std::string>& residue_names,
        const double* in_backbone, int n_backbone, int n_backbone_cols,
        const double* in_ca_alt, int n_ca_alt, int n_ca_alt_cols,
        const int* in_ca_alt_residue, int n_ca_alt_residue,
        double radius,
        int** out_hse, int* n_hse_rows, int* n_hse_cols);

//! Mean position of the atoms within a radius of each query point.
/*!
    labelizer.org's GEBHARDT FRET pre-screen took
    `NeighborSearch(atoms).search(point, R)` and averaged the coordinates it
    found. The atom set is Biopython's exactly: `|x - point|^2 <= R^2`
    (boundary **included**, `Bio/PDB/kdtrees.c` `KDTree_report_point`), the
    squared distance summed over x, y, z in double, no fused multiply-add.

    The mean is **not** bit-identical to the old one, on purpose: NumPy summed
    float32 coordinates in float32 in KD-tree visiting order. Here the sum is
    float64 in ascending atom index, divided by the count in float64 -- the
    order no longer depends on the tree, and the result moves by the float32
    rounding of the old sum (~1e-7 relative).

    \param[in] in_xyz,n_atoms,n_xyz_dim `(n, 3)` float64 atom coordinates
    \param[in] in_points,n_points,n_point_dim `(m, 3)` float64 query points
    \param[in] radius search radius in A (labelizer.org: `AV_CALC_RADIUS`, 20)
    \param[out] out_mean,n_mean_rows,n_mean_cols `(m, 3)` float64 means; NaN
                for a point with no atom in range
    \param[out] out_count,n_count `(m,)` int32, atoms in range per point
*/
IMPBFFEXPORT void labelizer_neighbour_mean(
        const double* in_xyz, int n_atoms, int n_xyz_dim,
        const double* in_points, int n_points, int n_point_dim,
        double radius,
        double** out_mean, int* n_mean_rows, int* n_mean_cols,
        int** out_count, int* n_count);

// ---------------------------------------------------------------------------
// Secondary structure
// ---------------------------------------------------------------------------

//! DSSP secondary structure, one 8-state code per residue.
/*!
    Kabsch and Sander (1983), implemented natively. The electrostatic hydrogen
    bond energy between the C=O of residue `i` and the N-H of residue `j` is

        E = 332 * 0.42 * 0.20 * (1/r_ON + 1/r_CH - 1/r_OH - 1/r_CN)   kcal/mol

    with a bond declared below #LABELIZER_DSSP_HBOND_ENERGY. The amide hydrogen is not
    in the file and is placed the way DSSP places it: on N, along the direction
    opposite the preceding residue's C=O.

    The eight states are `H` (alpha helix), `B` (isolated bridge), `E` (strand),
    `G` (3-10 helix), `I` (pi helix), `T` (turn), `S` (bend) and `-` (none),
    assigned in that order of precedence.

    \param[in] s the structure
    \return one character per residue, in `s.residues` order
*/
IMPBFFEXPORT std::string labelizer_dssp(const LabelizerStructure& s);

//! The hydrogen-bond energy below which a bond is declared, kcal/mol.
IMPBFFEXPORT extern const double LABELIZER_DSSP_HBOND_ENERGY;

// ---------------------------------------------------------------------------
// Solvent exposure
// ---------------------------------------------------------------------------

//! Which maximum-accessibility scale a relative accessibility is taken against.
enum LabelizerMaxAsa {
    //! Tien *et al.* (2013) theoretical maxima. The reference's `N_SE1`.
    LABELIZER_MAXASA_WILKE = 0,
    //! Rost and Sander (1994), Proteins 20:216. The reference's `N_SE2`.
    LABELIZER_MAXASA_SANDER = 1,
    //! Miller *et al.* (1987). The reference's `N_SE3`.
    LABELIZER_MAXASA_MILLER = 2
};

//! The maximum solvent-accessible area per residue type, Angstrom squared.
IMPBFFEXPORT std::map<std::string, double> labelizer_max_asa(LabelizerMaxAsa scale);

//! Solvent-accessible surface area per residue, Angstrom squared.
/*!
    A Shrake-Rupley sum over the residue's atoms, through the module's existing
    #IMP::bff::solvent_accessible_surface_area.

    \param[in] s the structure
    \param[in] probe_radius rolling-probe radius; 1.4 is the DSSP convention
    \param[in] n_sphere_points sampling density per atom
    \param[out] out_view,n_out_view one area per residue
*/
IMPBFFEXPORT void labelizer_residue_sasa(const LabelizerStructure& s,
                                  double probe_radius, int n_sphere_points,
                                  double** out_view, int* n_out_view);

//! Gives the relative solvent accessibility of every residue.
/*! \f[ RSA_i = A_i / A_{max}(\mathrm{type}_i) \f]
    \f$ A_i \f$ is the solvent-accessible surface area of residue \f$ i \f$
    in the structure (#IMP::bff::labelizer_residue_sasa) and
    \f$ A_{max} \f$ the largest area of its residue type in the chosen
    scale (#IMP::bff::labelizer_max_asa), both in Angstrom squared.

    \param[in] s structure, as read by #IMP::bff::labelizer_read_structure
    \param[in] scale table of the largest areas: `LABELIZER_MAXASA_WILKE`,
               `LABELIZER_MAXASA_SANDER` or `LABELIZER_MAXASA_MILLER`
    \param[in] probe_radius radius of the solvent probe, Angstrom
    \param[in] n_sphere_points number of test points per atom sphere
    \return array with one fraction per residue in the order of
            `s.residues`; values above 1 are possible; -1 for a residue type
            that the scale does not hold
*/
IMPBFFEXPORT void labelizer_relative_solvent_accessibility(
        const LabelizerStructure& s, LabelizerMaxAsa scale, double probe_radius,
        int n_sphere_points, double** out_view, int* n_out_view);

//! Gives the depth of every residue: the mean distance of its atoms to the molecular surface.
/*! The surface is a set of points. On every atom `n_sphere_points` points
    are placed on the sphere of radius van der Waals radius plus
    `probe_radius`. A point is kept when it lies inside no such sphere of
    another atom, and is then moved along the radius onto the van der Waals
    sphere of its atom. The depth of an atom is its distance to the nearest
    surface point, and the depth of a residue is the mean over its atoms.
    The surface has no reentrant part; #IMP::bff::labelizer_ses_depth
    computes the depth to the full solvent-excluded surface.

    \param[in] s structure, as read by #IMP::bff::labelizer_read_structure;
               its atoms and `vdw` radii make the surface
    \param[in] probe_radius radius of the solvent probe, Angstrom
    \param[in] n_sphere_points number of points per atom sphere
    \return array with one depth per residue in the order of `s.residues`,
            Angstrom; 0 for a residue without atoms and for all residues
            when the structure has no atoms or no surface point
*/
IMPBFFEXPORT void labelizer_residue_depth(const LabelizerStructure& s, double probe_radius,
                                   int n_sphere_points, double** out_view,
                                   int* n_out_view);

//! Mean distance from a residue's atoms to the solvent-excluded surface,
//! built by #IMP::bff::SolventExcludedSurface (contact and reentrant parts,
//! exterior only, MSMS's radii).
/*!
    MSMS's residue depth, as labelizer.org computes it (probe 1.5 A, the
    united-atom radii; `okf/validation/ses_depth_msms.md`), and the opt-in
    depth of the `se` and `me` terms (#LabelizerOptions::depth).

    The surface is built on every atom of `s` with #LabelizerStructure::ses_radius
    (derived from the residue and atom names when empty) and, when
    \p environment is true, on #LabelizerStructure::environment_xyz as well
    (its waters, #labelizer_is_water, and its ions, #labelizer_is_ion, only
    when \p waters is true too: an ion counts exactly as a water does).
    A residue's depth is the mean distance of its atoms, or of its points in
    #LabelizerStructure::depth_xyz when those are given.

    \param[in] s the structure
    \param[in] probe_radius rolling-probe radius, Angstrom
    \param[in] n_sphere_points samples per atom sphere
    \param[in] environment include the environment atoms in the surface
    \param[in] waters with \p environment, include its waters and ions as well
    \param[out] out_view,n_out_view one depth per residue, Angstrom; NaN for a
                residue without atoms or points
*/
IMPBFFEXPORT void labelizer_ses_depth(const LabelizerStructure& s, double probe_radius,
                                      int n_sphere_points, bool environment, bool waters,
                                      double** out_view, int* n_out_view);

//! Distance from each residue's Cbeta to the solvent-excluded surface.
/*!
    The observable of the `N_SE10_CB_SURFACE_DIST` table, and a different
    quantity from #labelizer_residue_depth: that averages over every atom of the
    residue, this measures the one atom a label is attached at. The bins differ
    accordingly -- the Cbeta table starts at 0.69 Angstrom where the mean-atom
    table starts at 1.46.

    Glycine has no Cbeta and gets the reconstructed one from
    #labelizer_cbeta_position, so every residue has a value.

    \param[in] s the structure
    \param[in] probe_radius,n_sphere_points as #labelizer_residue_depth
    \param[out] out_view,n_out_view one distance per residue, Angstrom;
                negative where no Cbeta could be placed
*/
IMPBFFEXPORT void labelizer_cbeta_depth(const LabelizerStructure& s, double probe_radius,
                                 int n_sphere_points, double** out_view,
                                 int* n_out_view);

//! Gives the formal charge of all residues of a structure: net, positive and negative.
/*! Counts +1 for each ARG, LYS and HIS and -1 for each ASP and GLU; all
    other residues count 0. Histidine counts as fully charged. Termini,
    ligands and ions are not counted.

    \param[in] s structure, as read by #IMP::bff::labelizer_read_structure
    \return array of three values in units of the elementary charge: the net
            charge, the sum of the positive charges and the sum of the
            negative charges (a negative number), so that net = positive +
            negative
*/
IMPBFFEXPORT void labelizer_global_charge(const LabelizerStructure& s, double** out_view,
                                   int* n_out_view);

// ---------------------------------------------------------------------------
// Conservation, imported
// ---------------------------------------------------------------------------

//! Reads a conservation score per residue from a ConSurf file.
/*! Two file types are read. A file whose name ends in `.pdb` is a PDB file
    with the score in the B-factor column: the value of the first ATOM
    record of each residue is taken. Any other file is read as a ConSurf
    `.grades` table: the first 15 lines are skipped, the third column names
    the residue (`ALA123:A`, or `THR52A:A` with an insertion code) and the
    fourth column is the normalised score (low values: conserved). Lines of
    another form are skipped.

    \param[in] path `.grades` table or PDB file
    \param[in] blank_unscored for a PDB file: true leaves out a residue
               whose B-factor field is blank; false (default) reads a blank
               field as 0
    \return map from the residue key (#IMP::bff::labelizer_residue_key, for
            example `A123` or `A52A`) to the score; empty when the file
            holds no score
    \throw IMP::IOException when the file cannot be opened
*/
IMPBFFEXPORT std::map<std::string, double> labelizer_read_consurf(
        const std::string& path, bool blank_unscored = false);

//! Everything ConSurf reports for one position, as the conservation tables read it.
/*!
    `score` is the normalised Rate4Site score (low = conserved); `lower` and
    `upper` bound its 25-75 % interval; the grades are ConSurf's 1 (variable)
    .. 9 (conserved), 0 when unknown; `variety` holds the amino acids seen at
    the position, one letter each; `insufficient` is ConSurf's confidence
    cut-off. A record imported from a B-factor PDB carries the score only.
*/
struct IMPBFFEXPORT LabelizerConservation {
    double score, lower, upper;
    int grade, lower_grade, upper_grade;
    int n_data, n_sequences;
    std::string variety;
    bool insufficient;

    LabelizerConservation();
    IMP_SHOWABLE_INLINE(LabelizerConservation,
                        out << "LabelizerConservation(" << score << ", grade " << grade << ")");
};
IMP_VALUES(LabelizerConservation, LabelizerConservations);

//! Every ConSurf field per residue key, from a `.grades` table or a B-factor PDB.
/*! A `.grades` table gives score, grade, interval, interval grades, MSA data
    and residue variety; a PDB gives the score only.
    	hrow IOException when the file cannot be read */
IMPBFFEXPORT std::map<std::string, LabelizerConservation> labelizer_read_consurf_records(
        const std::string& path);

//! ConSurf's records computed from an alignment, for the chains of a structure.
/*!
    Runs #IMP::bff::compute_sequence_conservation (by default what ConSurf
    runs) on the alignment and grades it (#IMP::bff::get_consurf_grades). The
    alignment's reference sequence is matched to every chain of \p s by
    local alignment. A chain matches when the alignment covers at least
    \p min_coverage of the shorter of chain and reference and its aligned
    residues are at least \p min_identity identical; it receives the records of
    the positions it shares with the reference, keyed by its own residue
    numbers (all protomers of a homo-oligomer do). A short local hit on another
    protein or a peptide does not match.

    \param[in] s the structure
    \param[in] msa_path an aligned FASTA / A2M file whose reference (first
               sequence) is the protein
    \param[in] min_identity fraction of identical aligned residues a chain needs
    \param[in] min_coverage aligned fraction of the shorter of chain and reference
    \throw ValueException when no chain matches the reference
*/
IMPBFFEXPORT std::map<std::string, LabelizerConservation> labelizer_conservation_from_msa(
        const LabelizerStructure& s, const std::string& msa_path, double min_identity = 0.9,
        double min_coverage = 0.5);

//! ConSurf's records for every chain of a structure, computed end to end
//! from a sequence database (#IMP::bff::compute_consurf): each chain's own
//! sequence is its query, identical chains are searched once, and all share
//! one pass over the database. Chains without a result (a peptide with too
//! few homologues) have no records.
/*! \throw ValueException when no chain has a result */
IMPBFFEXPORT std::map<std::string, LabelizerConservation> labelizer_conservation_from_database(
        const LabelizerStructure& s, const ConsurfOptions& options = ConsurfOptions());

//! Gives the key that names a residue in the score maps: chain, residue number, insertion code.
/*! The three parts are joined without separator: chain `A`, number 123
    gives `A123`; with the insertion code `A`, residue 52 gives `A52A`.

    \param[in] chain chain identifier
    \param[in] seq_id residue number
    \param[in] insertion_code insertion code; empty (default) for none
    \return the key as text
*/
IMPBFFEXPORT std::string labelizer_residue_key(const std::string& chain, int seq_id,
                                               const std::string& insertion_code = "");

//! Whether residue \p r follows residue \p previous in its chain, by numbering.
/*! The same chain, and either the next number with any insertion code
    (`51 -> 52`, `51 -> 52A` when there is no `52`) or the same number with a
    later insertion code (`52 -> 52A -> 52B`). A gap in the numbering is a
    chain break; nothing here measures a peptide bond. */
IMPBFFEXPORT bool labelizer_residue_follows(const LabelizerResidue& previous,
                                            const LabelizerResidue& r);

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_LABELIZER_FEATURES_H
