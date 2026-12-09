// optics theme: vectorial confocal optics (focus tensor, dipole collection through a pinhole and polarizers).
// Arrays in and out are numpy, zero-copy in; the outputs are fresh numpy arrays that own their buffer.
%apply(double* IN_ARRAY1, int DIM1) {(double* in_field, int n_field)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_phase, int n_phase)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_mask, int n_mask)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_jones, int n_jones)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_xs, int n_xs)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_zs, int n_zs)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_m, int n_m)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_c, int n_c)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_c_par, int n_c_par)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_c_perp, int n_c_perp)};
%apply(double** ARGOUTVIEWM_ARRAY1, int* DIM1) {(double** out_tensor, int* n_out_tensor)};
%apply(double** ARGOUTVIEWM_ARRAY1, int* DIM1) {(double** out_phase, int* n_out_phase)};
%apply(double** ARGOUTVIEWM_ARRAY1, int* DIM1) {(double** out_rate, int* n_out_rate)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_a, int n_a)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_b, int n_b)};
%include "IMP/bff/optics/ConfocalOptics.h"
