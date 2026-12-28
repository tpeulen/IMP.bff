/*
 * A TCSPC decay as a node: the multi-exponential model curve a
 * time-correlated instrument produces, so a lifetime fit joins a parse fit
 * on the graph instead of returning to Python once per iteration.
 *
 * The kernels are tttrlib's, taken header-only from the vendored copy of
 * DecayConvolution.h; this class is the graph around them, exactly as
 * GraphExpression is the graph around tttrlib's expression engine.
 */
%apply(double* IN_ARRAY1, int DIM1) {(double* in_response, int n_response)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_data_y, int n_data_y)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_data_ey, int n_data_ey)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_table, int n_table)};
%apply(double* IN_ARRAY1, int DIM1) {(double* in_pattern, int n_pattern)};
%shared_ptr(IMP::bff::TCSPCDecay);
%include "IMP/bff/spectroscopy/TCSPCDecay.h"

/* A sampled curve convolved with a measured response -- generic, and what
   feeds TCSPCDecay's instrument stage when the model is already a decay. */
%shared_ptr(IMP::bff::ChannelTimes);
%shared_ptr(IMP::bff::ChannelAverage);
%include "IMP/bff/fit/ChannelAverage.h"

%shared_ptr(IMP::bff::Convolution);
%include "IMP/bff/fit/Convolution.h"

/* A generalized-normal peak on an even axis: a response nobody measured. */
%shared_ptr(IMP::bff::GeneralizedNormalCurve);
%include "IMP/bff/fit/GeneralizedNormalCurve.h"
/* Lifetime spectra of several species weighted by fractions: a mixture of models. */
%shared_ptr(IMP::bff::LifetimeSpectrumMixture);
%include "IMP/bff/spectroscopy/LifetimeSpectrumMixture.h"
%shared_ptr(IMP::bff::SpectrumGrid);
%include "IMP/bff/fit/SpectrumGrid.h"
%shared_ptr(IMP::bff::MaxEntSpectrum);
%include "IMP/bff/fit/MaxEntSpectrum.h"
/* Maximum entropy on a linear problem: the engine under MaxEntSpectrum, for any design. */
%include "IMP/bff/fit/MaxEnt.h"
