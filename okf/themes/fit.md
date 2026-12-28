# fit: Curve fitting: objectives, minimizers, factor-graph inference, MaxEnt

Objectives and minimizers (chi-squared, joint chi-squared, L-BFGS-B, NNLS/BVLS), the factor-graph inference core (canonical forms, Gaussian elimination), MaxEnt and spectrum grids.

- **Inputs:** curves (decay, FCS) and their weights.
- **Relations:** `bayesian`, `spectroscopy`, `fret` use it for their likelihoods.
- **Layout:** sources in `src/fit/`, public headers in `include/fit/` (reached as `<IMP/bff/fit/X.h>`; `<IMP/bff/fit.h>` includes them all). The directory is the assignment; `cmake/ThemeHeaders.cmake` links the headers into the build tree.

**Bounds in `FitMinimizer`.** The fit runs in the parameters themselves; a parameter on a bound that its gradient pushes outwards is held, and asked again in every iteration. The former transform `lower + (upper - lower)/2 (sin(xi) + 1)` has derivative zero on a bound, so that an optimum there was reached slowly or not at all. A stop is judged by the relative offset of Bates and Watts (Technometrics 23, 179, 1981). Above 0.1 the fit goes on once with the smallest difference step, since a step across a kink of the model (the shift of a sampled response at a whole channel) gives the slope of the wrong side; what is above 0.1 after that returns status 9, not 1 to 3. The model search scores such a fit and keeps the status. A parameter that ends on its bound has the error NaN, the others have theirs with it fixed; `describe_active_bounds()` names it. Without bounds a fit is MINPACK's `lmdif`, evaluation by evaluation, up to MINPACK's stop.

**Equations of time in a decay histogram.** A channel collects the law over its width. `ChannelTimes` writes the times at which the law has to be known (all later than 0; dense in the first eight channels, where a stretched exponential falls steeply), an expression evaluates it there, `ChannelAverage` makes the channels of the values and `Convolution` convolves them with the response. For an exponential this is `TCSPCDecay`. With a period, the law is summed over the earlier pulses, a constant term included.

Public headers: `ChannelAverage.h`, `Convolution.h`, `FitChiSquared.h`, `FitDataset.h`, `FitJointChiSquared.h`, `FitMinimizer.h`, `FitObjective.h`, `FitStatistics.h`, `GeneralizedNormalCurve.h`, `InferenceCanonicalForm.h`, `InferenceFactorGraph.h`, `InferenceFactorGraphFromFit.h`, `InferenceGaussianElimination.h`, `LinearLeastSquares.h`, `MaxEnt.h`, `MaxEntSpectrum.h`, `Minimize.h`, `Optimization.h`, `SpectrumGrid.h`, `StripMask.h`.
