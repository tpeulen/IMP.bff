# Confocal optics (`optics` theme)

`include/optics/ConfocalOptics.h`. What a confocal light path does to polarized light, from the pupil to the
tensors a photon simulation or a forward model needs. The spectroscopy theme takes the polarization factors
l1, l2, g as inputs (`PhotophysicsPolarisation.h`); this theme computes them from the optics.

- **Focus.** `confocal_focus_tensor`: Richards–Wolf focus of an aplanatic objective for any pupil Jones field and
  phase (Cartesian pupil, Herrera & Quinto-Su 2022); per voxel the photoselection tensor M = Re(E E*), 6 components.
- **Collection.** `confocal_collection_tensor`: unit dipoles radiate through the pupil (mask, phase), a Jones
  matrix and a paraxial tube lens; the image is integrated over a pinhole (disk convolution, pocketfft).
- **Jones matrices** (8 doubles, Re/Im of J00 J01 J10 J11): `jones_linear_element` (diattenuation + retardance
  about any axis: polarizer, wave plate, coated mirror/dichroic), `jones_polarising_beamsplitter` (a port from
  Tp, Ts, Rs, Rp), `jones_multiply`, `jones_fold_path` (a folded path per wavelength from its normals: the s/p
  axes each element's geometry fixes), `jones_band_average` (exact band average for intensities via J^dagger J).
- **Orientation average.** `orientation_average`: (1 − r)/9 tr M tr C + r/3 tr(MC).
- **Numbers.** `polarisation_mixing_factors` → l1, l2, g, r_seen; `axelrod_collection_factors`;
  `cover_glass_phase` (Gibson–Lanni).

Tests: `test/test_optics_confocal.py` (Bessel I0/I1/I2, focus elongation, paraxial waist of an underfilled pupil,
Axelrod, pinhole, Monte Carlo orientation average, Jones elements, PBS ports, product order).

Consumer: the RVZingle digital twin (`rvzingle/cad/twin/rvz_twin/backend/vectorial.py`) feeds the tensors to
tttrlib's `SimEngine.set_dipole_tensors` (tttrlib a1b610d11).

Unity-build trap: IMP's unity build puts every source in one translation unit, so helpers in an anonymous
namespace need file-unique names (`kPi` collided with FCS.cpp's).
