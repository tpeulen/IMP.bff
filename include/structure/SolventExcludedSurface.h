/**
 *  \file IMP/bff/structure/SolventExcludedSurface.h
 *  \brief Distance to the solvent-excluded (molecular) surface, without
 *         triangulating it: residue depth as MSMS gives it.
 *
 * The solvent-excluded surface (SES, Richards' molecular surface) of atoms
 * with radii \f$r_i\f$ is the boundary of what a probe sphere of radius
 * \f$r_p\f$ cannot reach. Its distance from a point \f$x\f$ inside the
 * molecule has an exact identity that needs no surface at all:
 *
 * \f[
 *   d_\mathrm{SES}(x) = \min_{c \in \mathcal{S}} |x - c| - r_p ,
 * \f]
 *
 * where \f$\mathcal{S}\f$ is the set of *accessible probe centres*, the
 * solvent-accessible surface (SAS): the probe touches the SES wherever it is
 * placed on the SAS, and the nearest probe to an interior point always sits
 * on it. This class samples the SAS by Shrake-Rupley (unoccluded
 * #IMP::bff::sphere_points on every sphere of radius \f$r_i + r_p\f$) and
 * answers the identity by nearest-neighbour search. Contact *and* reentrant
 * parts of the SES come out of it alike; the old contact-only depth of
 * #IMP::bff::labelizer_residue_depth (probe centres pulled back onto their
 * atom) misses the reentrant part and reads crevices too deep.
 *
 * **Exterior only.** MSMS triangulates one surface component, so an
 * internal cavity does not count as surface. Here the probe centres are
 * grouped into *sheets* (connected pieces of the SAS) and a sheet is kept
 * when the probe can reach it from outside the molecule; every separate body
 * (a second chain not touching the first, a bound ligand, an ion) keeps its
 * own exterior surface, which MSMS does not do (it measures such a body's
 * atoms against the first body's surface). How the exterior is decided is
 * described at #IMP::bff::SolventExcludedSurface.
 *
 * Reference: Richards, *Annu. Rev. Biophys. Bioeng.* **6**, 151 (1977);
 * Sanner, Olson & Spehner, *Biopolymers* **38**, 305 (1996) (MSMS);
 * Chakravarty & Varadarajan, *Structure* **7**, 723 (1999) (residue depth).
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#ifndef IMPBFF_SOLVENTEXCLUDEDSURFACE_H
#define IMPBFF_SOLVENTEXCLUDEDSURFACE_H

#include <IMP/bff/bff_config.h>

#include <IMP/bff/util/IMPCompatibility.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! The accessible probe centres of a set of spheres, and distances to the SES.
/*!
    Build it once from coordinates and radii, then ask for distances of any
    points. The atoms are whatever the caller passes -- protein only, or with
    ligands, ions and waters -- and the radii are the caller's choice too
    (#IMP::bff::atom_radii names the sets; MSMS's is `"msms_united"`).

    **Algorithm.**

    1. *Probe centres.* Atom \f$i\f$'s sphere of radius
       \f$R_i = r_i + r_p\f$ is sampled at \p n_sphere_points golden-spiral
       points; a point is kept when it lies outside every other sphere
       (\f$|c - x_j| \ge R_j\f$). These are the accessible probe centres.
    2. *Sheets.* Two probe centres closer than the link length
       \f$L = 2 R_\mathrm{max} \sqrt{4\pi / n}\f$ (twice the largest sphere's
       point spacing) are joined (union-find) when the midpoint of the segment
       between them is outside every sphere. The two spheres the centres sit
       on are tested with a tolerance of \f$L^2 / 8 R\f$, the largest dip of
       such a segment into the sphere it starts on; every other sphere is
       tested strictly. Two probe centres on opposite sides of a wall are
       therefore never joined unless the wall is thinner than that tolerance
       (some 0.05 A at the default sampling): the connectivity is that of the
       free space, measured at the resolution of the sampling, not at a grid's.
    3. *Exterior.* The free space (where a probe centre may sit) is
       flood-filled on a grid of spacing \p grid_spacing from the faces of a
       box padded beyond every sphere; a grid step is taken only when the
       target point and the step's midpoint are free. A sheet is *exterior*
       when one of its probe centres sees an exterior grid point among the
       eight corners of its grid cell (the segment between them free, as in
       2). The grid only has to tell, for each sheet, which side of the
       molecule it faces; it does not decide connectivity, so a pocket whose
       mouth is narrower than the grid is still exterior, because its sheet
       is joined to the outer sheet through the mouth in step 2.
    4. *Distances.* \f$d(x) = \min_c |x - c| - r_p\f$ over the kept probe
       centres (the exterior sheets, or all of them when \p exterior_only is
       false), by a cell-list nearest-neighbour search.

    **Limits.** The surface is only as fine as the sampling: with 590 points
    on spheres of 3.0-3.5 A the probe centres are 0.4-0.5 A apart and a
    depth is an upper bound that is typically within 0.01-0.05 A. A cavity
    sealed by a gap thinner than the tolerance of step 2, or than half a grid
    step in step 3, counts as open; a probe that fits a cavity only to within
    that much is ambiguous anyway (MSMS's own answer there depends on its
    density). A sheet with no free grid point near any of its probe centres
    (a void smaller than the grid) is *unresolved* and counted as a cavity;
    #get_number_of_unresolved_probe_centres() reports how many probe centres
    that dropped. For a point outside the molecule the value is not a
    distance: it is negative inside any probe placed at an accessible centre.

    Measured against MSMS 2.6.1 (labelizer's surface, probe 1.5 A,
    density 1) on labelizer's 53-structure sample: see
    `okf/validation/ses_depth_msms.md`.
*/
class IMPBFFEXPORT SolventExcludedSurface {
  public:
    //! An empty surface: no probe centres, every distance NaN.
    SolventExcludedSurface();

    //! Build the probe centres of the spheres \p xyz, \p radii.
    /*!
        \param[in] xyz atom coordinates, flat, three per atom, Angstrom
        \param[in] radii one radius per atom, Angstrom, \f$\ge 0\f$
        \param[in] probe_radius probe radius, Angstrom; 1.5 is MSMS's
                   (labelizer's), 1.4 the usual water
        \param[in] n_sphere_points samples per atom sphere
                   (#IMP::bff::sphere_points)
        \param[in] exterior_only keep only the probe centres the probe reaches
                   from outside (default); false keeps internal cavities too
        \param[in] grid_spacing spacing of the exterior flood fill, Angstrom.
                   Raised automatically when the grid would exceed
                   \p max_grid_points; #get_grid_spacing() says what was used.
        \param[in] max_grid_points cap on the flood-fill grid's size
        \throw ValueException on mismatched arrays, a negative radius or
               probe, or fewer than 4 sphere points
    */
    SolventExcludedSurface(const std::vector<double>& xyz,
                           const std::vector<double>& radii,
                           double probe_radius = 1.4,
                           int n_sphere_points = 590,
                           bool exterior_only = true,
                           double grid_spacing = 0.5,
                           int max_grid_points = 32000000);

    //! Distance from each query point to the SES, Angstrom.
    /*!
        \f$\min_c |x - c| - r_p\f$ over the kept probe centres; NaN when there
        are none.
        \param[in] query_xyz points, flat, three per point
        \param[out] out_view,n_out_view one distance per point
    */
    void get_distances(const std::vector<double>& query_xyz,
                       double** out_view, int* n_out_view) const;

    //! Mean distance to the SES over groups of points, Angstrom.
    /*!
        Residue depth: pass every atom of the residues (all alternate
        locations, if that is what the depth should average over) and, for
        each, the index of its residue. Group \f$g\f$'s value is the mean of
        #get_distances over the points with `group[i] == g`.

        \param[in] query_xyz points, flat, three per point
        \param[in] group group index of each point, \f$\ge 0\f$; a negative
                   index leaves the point out
        \param[out] out_view,n_out_view one mean per group
                    `0 .. max(group)`; NaN for a group with no point
        \throw ValueException when \p group does not match the points
    */
    void get_mean_distances(const std::vector<double>& query_xyz,
                            const std::vector<int>& group,
                            double** out_view, int* n_out_view) const;

    //! The kept probe centres, flat, three per centre.
    void get_probe_centres(double** out_view, int* n_out_view) const;

    //! The atom each kept probe centre sits on.
    void get_probe_centre_atoms(int** out_view_i, int* n_out_view_i) const;

    //! Probe radius the surface was built with.
    double get_probe_radius() const { return probe_radius_; }

    //! Grid spacing the exterior flood fill used (0 when it was not run).
    double get_grid_spacing() const { return grid_spacing_; }

    //! Number of kept probe centres.
    int get_number_of_probe_centres() const {
        return static_cast<int>(centre_atom_.size());
    }

    //! Number of accessible probe centres before the exterior test.
    int get_number_of_accessible_probe_centres() const { return n_accessible_; }

    //! Number of sheets (connected pieces of the SAS).
    int get_number_of_sheets() const { return n_sheets_; }

    //! Number of sheets kept as exterior.
    int get_number_of_exterior_sheets() const { return n_exterior_sheets_; }

    //! Probe centres dropped because their sheet saw no free grid point.
    int get_number_of_unresolved_probe_centres() const { return n_unresolved_; }

    IMP_SHOWABLE_INLINE(SolventExcludedSurface,
                        out << "SolventExcludedSurface(" << centre_atom_.size()
                            << " probe centres, " << n_exterior_sheets_ << "/"
                            << n_sheets_ << " sheets exterior, probe "
                            << probe_radius_ << ")");

  private:
    void distances(const std::vector<double>& query_xyz,
                   std::vector<double>& out) const;

    double probe_radius_;
    double grid_spacing_;
    int n_accessible_;
    int n_sheets_;
    int n_exterior_sheets_;
    int n_unresolved_;
    std::vector<double> centres_;     // kept probe centres, 3 per centre
    std::vector<int> centre_atom_;    // the atom each sits on
    // cell list over the kept centres
    double cell_;
    double lo_[3];
    int dim_[3];
    std::vector<int> cell_start_;     // CSR offsets, size n_cells + 1
    std::vector<int> cell_items_;     // centre indices
};
IMP_VALUES(SolventExcludedSurface, SolventExcludedSurfaces);

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_SOLVENTEXCLUDEDSURFACE_H
