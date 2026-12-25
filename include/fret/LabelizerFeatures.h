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

//! Read a structure and group it into residues.
/*!
    Reads through #IMP::bff::read_pdb_records, so the parse and its cache are
    shared with the AV builder. A residue is a chain, a number and an
    insertion code: `52`, `52A` and `52B` are three residues (they were one,
    holding the atoms of all three, before 2026-12-20).

    \param[in] pdb_path the structure
    \param[in] protein_only keep only the residues named by
               #labelizer_standard_residues. This is how the reference's
               `remove_hetatoms` (`pdbhelper.py:16`, which detaches every
               residue whose hetflag is not blank) is reproduced: the record
               type is not carried on a #IMP::bff::PDBAtomRecord, and for a
               protein the two tests differ only on modified residues such as
               MSE, which the reference also drops.
    \param[in] model for a multi-model file, which model to take. The reference
               takes `structure[0]` unconditionally (`pdbhelper.py:35`).

    The atoms \p protein_only leaves out -- ligands, ions, nucleic acids,
    modified residues, waters -- become the structure's environment
    (#LabelizerStructure::environment_xyz, with MSMS's radii), which the
    solvent-excluded depth (#LABELIZER_DEPTH_SES) counts as part of the
    surface; every atom gets its MSMS radius (#LabelizerStructure::ses_radius).
    Nothing else reads them, so the default scores are unchanged.
    \return the grouped structure
    \throw IOException when the file has no coordinates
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

//! Half-sphere exposure about Cbeta, the `(up, down)` neighbour counts.
/*!
    For each residue the CA-CB direction splits a sphere of the given radius in
    two; `up` counts the CA atoms of other residues on the side the side chain
    points to, `down` the rest. It is a cheap burial measure that needs no
    surface, which is why the reference offers it as an alternative to MSMS
    (`solvent_exposure.py:141`, `Bio.PDB.HSExposure.HSExposureCB`).

    \param[in] s the structure
    \param[in] radius sphere radius in Angstrom; the reference uses 13.0 for
               the tryptophan and charge terms and 10/13/16 for the `I_SE*`
               solvent-exposure tables
    \param[out] out_view,n_out_view `2 * n_residues` values, up then down for
                each residue in `s.residues` order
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

//! Relative solvent accessibility per residue, a fraction.
/*!
    #labelizer_residue_sasa divided by the residue's maximum. A residue type absent
    from the scale yields a negative value, which the caller must treat as
    "not computed" rather than as zero exposure.

    \param[in] s the structure
    \param[in] scale which maximum-accessibility table
    \param[in] probe_radius,n_sphere_points passed to #labelizer_residue_sasa
    \param[out] out_view,n_out_view one fraction per residue
*/
IMPBFFEXPORT void labelizer_relative_solvent_accessibility(
        const LabelizerStructure& s, LabelizerMaxAsa scale, double probe_radius,
        int n_sphere_points, double** out_view, int* n_out_view);

//! Mean distance from a residue's atoms to the solvent-excluded surface.
/*!
    The reference's default solvent-exposure term is MSMS residue depth
    (`N_SE11_MEAN_SURFACE_DIST`, `solvent_exposure.py:157`), and MSMS does not
    run on any machine this package is developed on. This computes the same
    quantity from a numerically-built solvent-excluded surface: the probe
    centre is rolled over the atoms on the golden-spiral point set
    #IMP::bff::sphere_points, the points that no atom occludes are kept, and
    each is pulled back onto the surface by one probe radius.

    It is *not* MSMS and is not claimed to be. What it is measured against is
    the reference's own published output for 1DDB; the agreement is recorded in
    `okf/validation/labelizer_ab.md`.

    The SES itself (contact *and* reentrant parts, exterior only, with MSMS's
    radii) is #IMP::bff::SolventExcludedSurface, which reproduces MSMS's
    depth to 0.06 A rms (`okf/validation/ses_depth_msms.md`); this function is
    kept as it is because the native score's pins are taken with it.

    \param[in] s the structure
    \param[in] probe_radius rolling-probe radius, Angstrom
    \param[in] n_sphere_points points per atom used to build the surface
    \param[out] out_view,n_out_view one depth per residue, Angstrom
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

//! The whole protein's formal charge: net, positive and negative.
/*!
    A charged dye is not indifferent to the charge of what it is attached to,
    and the reference computes this (`charge_environment.py:160`) — though
    nothing there consumes it, so it is offered rather than used.

    Formal charges only, from the same table the `ce` term counts with:
    ARG, LYS and HIS `+1`, ASP and GLU `-1`, everything else zero. Histidine
    counted as fully charged is the reference's choice and is wrong at
    physiological pH, where it is mostly neutral; it is reproduced because the
    charge environment term depends on it and the two must agree.

    The reference also offers a variant reading a per-atom partial charge out
    of the PDB **occupancy** column, for a PQR file loaded as a PDB. That is
    not ported: `IMP::bff::PDBAtomRecord` does not carry occupancy, and reading
    a charge out of a field that means "fraction of the site this atom
    occupies" is the same category of abuse as the score-in-the-B-factor this
    package's container exists to end. A caller wanting partial charges should
    read a PQR as a PQR.

    \param[in] s the structure
    \param[out] out_view,n_out_view three values: net, positive, negative.
                The negative total is reported as a negative number, so the
                three sum as `net = positive + negative`.
*/
IMPBFFEXPORT void labelizer_global_charge(const LabelizerStructure& s, double** out_view,
                                   int* n_out_view);

// ---------------------------------------------------------------------------
// Conservation, imported
// ---------------------------------------------------------------------------

//! A conservation grade per residue, keyed by #labelizer_residue_key.
/*!
    Nothing here computes conservation: an alignment and a rate estimate are a
    different program, and the reference imports them too
    (`conservation_score.py`, whose ConSurf call lives in the web backend, not
    in the package). Both shapes the reference reads are supported.

    \param[in] path a ConSurf `.grades` table, or a PDB carrying the normalised
               grade in the B-factor column
    \param[in] blank_unscored for a PDB: a residue whose first ATOM record has
               a blank B-factor has no grade. ConSurf writes blanks for the
               residues it did not score, which otherwise read as 0.0, an
               average grade. Off by default.
    \return grade by residue key; an empty map when the file holds none. A
            residue with an insertion code has its own grade (`"A52A"`): from a
            PDB the B-factor of its first ATOM record, from a table the row
            `THR52A:A`. Before 2026-12-20 `52`, `52A` and `52B` shared the key
            `"A52"`, holding the first one's grade from a PDB and the last
            one's from a table.
    \throw IOException when the file cannot be read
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

//! The residue key the score tables and the reference CSVs are indexed by.
/*! `"<chain><seq_id><insertion_code>"`, e.g. `"A123"`, or `"A52A"` for the
    residue with insertion code `A` -- the reference's own convention
    (`labeling_parameter.py:129`), kept so its output files can be compared
    row for row, with the insertion code labelizer.org's keys carry since
    2026-12-20. Without one the key is the reference's. */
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
