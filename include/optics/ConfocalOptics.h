/**
 *  \file IMP/bff/optics/ConfocalOptics.h
 *  \brief Vectorial confocal optics: the focus of any pupil field and the
 *         collection of oriented dipoles through a pinhole and polarizers.
 *
 *  The `optics` theme: light paths as physics, from a pupil field to the
 *  maps a photon simulation or a forward model needs.
 *
 *  What `l1`, `l2` and `g` (spectroscopy/PhotophysicsPolarisation.h) are made of. The
 *  polarisation factors there are inputs; here they come out of the optics:
 *  the numerical aperture actually used (how the laser fills the back
 *  aperture), the pinhole, and the polarizers' leakage.
 *
 *  **Excitation.** A pupil field (two complex Jones components on an
 *  `n_pupil x n_pupil` grid over the back aperture, u = n sin(theta) / NA) is
 *  focused by an aplanatic objective (Richards & Wolf 1959): each pupil point
 *  splits into its s and p parts, the p part tilts into the focus, the
 *  apodization is 1 / sqrt(cos theta), and the Debye integral is evaluated in
 *  Cartesian pupil coordinates as two matrix products per z plane (Herrera &
 *  Quinto-Su 2022). The result per voxel is the photoselection tensor
 *  `M = Re(E E*)`: a molecule with absorption dipole o is excited at o.M.o;
 *  `|E|^2 = tr M`.
 *
 *  **Detection.** A dipole mu radiates `mu - (mu.k) k`; on the pupil this is
 *  `(mu.s) s + (mu.p) p` with the aplanatic factor. A mask (aperture,
 *  vignetting) and a phase act on the pupil, a 2x2 Jones matrix (PBS,
 *  dichroic, a polarizer) acts on the field, and a paraxial tube lens images
 *  it: the image is the Fourier transform of the pupil field, in sample
 *  units. The collection tensor `C_ab(r)` is the image intensity of unit
 *  dipoles a, b integrated over a pinhole of radius `pinhole_radius` (in
 *  sample units, i.e. the pinhole radius over the magnification), as a
 *  function of the emitter position. The image is shift invariant, so this is
 *  a disk convolution per z plane (pocketfft).
 *
 *  **Ensemble.** A dye whose anisotropy averages r over its lifetime is
 *  detected at `(1 - r)/9 tr M tr C + r/3 tr(M C)`, from
 *  `<o_a o_b e_c e_d> = A d_ab d_cd + B (d_ac d_bd + d_ad d_bc)` with
 *  `A = (1 - r)/9`, `B = r/6`. For r = 0 it factorises into `tr M` and `tr C`:
 *  the scalar excitation and detection maps of a freely rotating dye.
 *
 *  Tensor layout everywhere: 6 components in the order xx yy zz xy xz yz,
 *  then z, then y, then x (C order `[6][nz][nx][nx]`). Lateral grids are the
 *  same along x and y. Lengths in micrometres.
 *
 *  Checked against the classic Bessel integrals (I0, I1, I2) of a uniformly
 *  filled aperture, Axelrod's collection factors, the paraxial waist of an
 *  underfilled pupil, and Monte Carlo orientation averages
 *  (test/test_optics_confocal.py).
 *
 *  References: B. Richards, E. Wolf, Proc. R. Soc. A 253, 358 (1959);
 *  M. Herrera, P. A. Quinto-Su, arXiv:2211.06725 (2022); D. Axelrod,
 *  Biophys. J. 26, 557 (1979); M. Koshioka, K. Sasaki, H. Masuhara, Appl.
 *  Spectrosc. 49, 224 (1995); J. J. Fisz, J. Phys. Chem. A 111, 8606 (2007);
 *  S. F. Gibson, F. Lanni, J. Opt. Soc. Am. A 8, 1601 (1991).
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_CONFOCALOPTICS_H
#define IMPBFF_CONFOCALOPTICS_H

#include <IMP/bff/bff_config.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! \name Jones matrices
//! A Jones matrix is 8 values: Re, Im of J00, J01, J10, J11, acting on (Ex, Ey) in the pupil's x, y frame -- the
//! form confocal_collection_tensor takes. Rotations: an element at `angle_deg` has its axis rotated from x
//! towards y; the matrix is R(-a) J R(a).
//! @{

//! A linear element: amplitude transmission `t_par` along its axis and `t_perp` across it, with the perpendicular
//! component delayed by `retardance` (radians). A polarizer (t_perp ~ 0), a wave plate (t equal, retardance
//! pi or pi/2), a coated mirror or dichroic (diattenuation and retardance) are all this.
IMPBFFEXPORT std::vector<double> jones_linear_element(double t_par, double t_perp, double retardance,
                                                      double angle_deg);

//! One port of a polarizing beam splitter, from its intensity specifications. `reflected` false: the
//! transmitted port, (Tp along the p axis, Ts leaking across); true: the reflected port (Rs across, Rp leaking
//! along). The p axis lies at `angle_deg` from the pupil x axis. Extra retardance between s and p
//! (`retardance`, radians, applied to s) models the coating's phase. The mirror flip of the reflected beam is
//! not applied: collection tensors are intensities and do not see it.
IMPBFFEXPORT std::vector<double> jones_polarising_beamsplitter(bool reflected, double t_p, double t_s,
                                                               double r_s, double r_p, double angle_deg,
                                                               double retardance = 0.0);

//! The product a.b (light passes b first, then a), both 8 values.
IMPBFFEXPORT std::vector<double> jones_multiply(double* in_a, int n_a, double* in_b, int n_b);

//! The Jones matrices of a folded path, per wavelength, from its geometry.
/*! The collected field leaves the pupil along `d0` (away from the sample) with its x axis along `ex0`; y =
    ex0 x d0, so (x, y, -d0) is the right-handed frame of confocal_collection_tensor (z towards the sample). At each element (unit normal n_j,
    reflected or transmitted) the field is split on the element's own axes, s = d x n and p = d x s, which the
    geometry fixes (a tilted mirror tilts them); s and p are scaled by the element's complex amplitudes and the
    p vector is mirrored on reflection (E -> r_s (E.s) s + r_p (E.p) p', p' = p - 2 (p.n) n). The result per
    wavelength is a 2x2 Jones matrix from the pupil's (x, y) to the output frame (u1, u2), u1 the pupil x axis
    carried along the ideal path (amplitudes 1), u2 = d_out x u1.
    \param in_start 6 values: d0 and ex0
    \param in_normals 3 * m: the element normals in path order
    \param in_reflected m flags: 1 reflected, 0 transmitted
    \param in_amplitudes 4 * m * k values, wavelength-major: per wavelength, per element Re a_s, Im a_s,
               Re a_p, Im a_p (amplitudes: sqrt of the intensity specs times the coating's phase)
    \return 8 * k values: one Jones matrix per wavelength
 */
IMPBFFEXPORT std::vector<double> jones_fold_path(double* in_start, int n_start, double* in_normals, int n_normals,
                                                 int* in_reflected, int n_reflected,
                                                 double* in_amplitudes, int n_amplitudes);

//! The Jones matrix a detector sees for a band of wavelengths.
/*! A detector measures intensities, so it sees a Jones matrix J only through
    the Hermitian H = J^dagger J (|J f|^2 = f^dagger H f). The band average of
    the incoherent spectrum is therefore exact as H_bar = sum_k w_k H_k /
    sum_k w_k; the returned matrix is its Hermitian square root, a J with
    J^dagger J = H_bar. Diattenuation, retardance and tilted axes of every
    element are kept; pass the per-wavelength product of the chain.
    \param in_jones 8 * n values: the chain's Jones matrix at each wavelength
    \param in_weight n weights (emission spectrum x filters x detector), >= 0
 */
IMPBFFEXPORT std::vector<double> jones_band_average(double* in_jones, int n_jones, double* in_weight, int n_weight);

//! @}

//! Axelrod's collection factors (Ka, Kb, Kc) of an objective of numerical
//! aperture `na` in a medium of index `n_imm`, for a dipole at the focus and
//! the whole pupil: a z dipole gives Ka in each lateral polarisation, an x
//! dipole gives Kc x-polarised and Kb y-polarised.
IMPBFFEXPORT std::vector<double> axelrod_collection_factors(double na, double n_imm);

//! Phase (radians, `n_pupil * n_pupil`, row = y) of a cover-glass thickness
//! error `dt_um` (positive: thicker than the correction collar is set for) for
//! an index-matched immersion objective: water replaced by glass along each
//! ray (Gibson & Lanni).
IMPBFFEXPORT void cover_glass_phase(int n_pupil, double na, double n_imm, double n_glass,
                                    double wavelength, double dt_um,
                                    double** out_phase, int* n_out_phase);

//! Photoselection tensor of the focus of a pupil field.
/*! \param in_field 4 * n_pupil^2 values: Re Ex, Im Ex, Re Ey, Im Ey on the
               pupil grid (row = y), in the objective's x, y frame
    \param in_phase extra pupil phase (n_pupil^2) or empty
    \param in_xs lateral grid (x and y)
    \param in_zs axial grid (real lengths in the immersion medium)
    \param out_tensor 6 * nz * nx * nx, layout as in the file comment
 */
IMPBFFEXPORT void confocal_focus_tensor(int n_pupil, double na, double n_imm, double wavelength,
                                        double* in_field, int n_field,
                                        double* in_phase, int n_phase,
                                        double* in_xs, int n_xs,
                                        double* in_zs, int n_zs,
                                        double** out_tensor, int* n_out_tensor);

//! Collection tensor of a detection channel through a centred pinhole.
/*! \param in_mask pupil transmission (n_pupil^2, 0..1), or empty for the
               bare aperture
    \param in_phase pupil phase (n_pupil^2) or empty
    \param in_jones 8 values: Re, Im of J00, J01, J10, J11 (the channel's Jones
               matrix in the pupil x, y frame)
    \param pinhole_radius pinhole radius in sample units (um); <= 0: the whole
               image plane (pupil-integrated collection)
    \param in_xs uniform lateral grid of emitter positions (x and y)
    \param in_zs axial emitter positions
    \param out_tensor 6 * nz * nx * nx
 */
IMPBFFEXPORT void confocal_collection_tensor(int n_pupil, double na, double n_imm, double wavelength,
                                             double* in_mask, int n_mask,
                                             double* in_phase, int n_phase,
                                             double* in_jones, int n_jones,
                                             double pinhole_radius,
                                             double* in_xs, int n_xs,
                                             double* in_zs, int n_zs,
                                             double** out_tensor, int* n_out_tensor);

//! Detected rate per voxel of a dye with mean anisotropy r:
//! `(1 - r)/9 tr M tr C + r/3 tr(M C)`. M and C are 6 * n tensors.
IMPBFFEXPORT void orientation_average(double* in_m, int n_m, double* in_c, int n_c, double r,
                                      double** out_rate, int* n_out_rate);

//! The polarisation numbers of an instrument from its tensors.
/*! `in_m` the photoselection tensor (laser along x), `in_c_par` and
    `in_c_perp` the collection tensors of the parallel and perpendicular
    channels on the same lattice. Returns {l1, l2, g, r_seen}:
    l1 the share of an x dipole's light (focus weighted) in the perpendicular
    channel, l2 the share of a y dipole's light in the parallel channel, g the
    parallel / perpendicular efficiency ratio for unpolarised light, and r_seen
    the g-corrected anisotropy an immobile dye of anisotropy `r0` shows.
 */
IMPBFFEXPORT std::vector<double> polarisation_mixing_factors(double* in_m, int n_m,
                                                             double* in_c_par, int n_c_par,
                                                             double* in_c_perp, int n_c_perp,
                                                             double r0);

IMPBFF_END_NAMESPACE

#endif /* IMPBFF_CONFOCALOPTICS_H */
