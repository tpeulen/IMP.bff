/**
 *  \file IMP/bff/fret/FRETOrientationFactor.h
 *  \brief The FRET orientation factor kappa^2, from geometry and from wobbling.
 *
 * Two questions that are usually confused. **Geometry**: two transition dipoles
 * and a separation vector give one number. **Distribution**: two dyes that
 * reorient during the donor's excited-state lifetime give a *distribution* of
 * numbers, whose width is what makes kappa^2 the dominant systematic in a FRET
 * distance -- and whose shape is set by the order parameters a time-resolved
 * anisotropy measures.
 *
 * The wobbling-in-a-cone form is eq. 9 of Sindbert et al., JACS 133, 2463
 * (2011).
 *
 * \authors Thomas-Otavio Peulen
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 *
 */
#ifndef IMPBFF_FRETORIENTATIONFACTOR_H
#define IMPBFF_FRETORIENTATIONFACTOR_H

#include <IMP/bff/bff_config.h>

#include <IMP/bff/util/IMPCompatibility.h>

#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! \f$\kappa^2\f$ for a wobbling-in-a-cone pair at given angles.
/*!
    \param[in] delta angle between the dyes' symmetry axes, radians
    \param[in] sD2,sA2 second-rank order parameters of donor and acceptor
    \param[in] beta1,beta2 angle of each symmetry axis to \f$R_{DA}\f$, radians
    \return the orientation factor; 2/3 when both order parameters vanish
*/
IMPBFFEXPORT double wobbling_kappa2(
        double delta, double sD2, double sA2, double beta1, double beta2);

//! Separation and \f$\kappa\f$ for two dipoles given by their end points.
/*!
    \param[in] d1,d2 the donor dipole's two ends, three coordinates each
    \param[in] a1,a2 the acceptor dipole's two ends
    \return two values: the centre-to-centre distance and \f$\kappa\f$ (not
            squared -- it is signed, and the sign is lost by squaring)
*/
IMPBFFEXPORT std::vector<double> dipole_kappa_distance(
        const std::vector<double>& d1, const std::vector<double>& d2,
        const std::vector<double>& a1, const std::vector<double>& a2);

//! A \f$\kappa^2\f$ distribution: every value, and a histogram over them.
/*! The three arrays the two `wobbling_kappa2_distribution` functions produce.
    Three numpy views on a value, not a return plus two
    `std::vector<double>&` out-parameters: a Python caller would have to build
    a wrapped vector to pass in, and the class to build one of is not this
    module's to give -- `std::vector<double>` is wrapped by `IMP.saxs` (see
    `IMP_bff.types.i`). */
struct IMPBFFEXPORT Kappa2Distribution {
    //! Every computed \f$\kappa^2\f$: one per sample, or row-major over the
    //! swept grid.
    std::vector<double> values;
    //! The `n_bins` histogram bin *edges*.
    std::vector<double> scale;
    //! The histogram: one fewer than #scale, weighted where the sweep weights.
    std::vector<double> hist;
    //! The weight of each entry of #values in any moment taken over them: 1
    //! for a random sample, the solid-angle element for a swept grid. Without
    //! it the mean of a grid over-counts the pole, where the grid points
    //! crowd, and reports a biased orientation factor.
    std::vector<double> weights;

    Kappa2Distribution() {}

    void get_values(double** out_view, int* n_out_view) const;
    void get_weights(double** out_view, int* n_out_view) const;
    void get_scale(double** out_view, int* n_out_view) const;
    void get_hist(double** out_view, int* n_out_view) const;

    IMP_SHOWABLE_INLINE(Kappa2Distribution,
                        out << "Kappa2Distribution(" << values.size()
                            << " values, " << hist.size() << " bins)");
};
IMP_VALUES(Kappa2Distribution, Kappa2Distributions);

//! \f$p(\kappa^2)\f$ for a known angle between the dyes' symmetry axes.
/*!
    Sweeps \f$\beta_1\f$ over \f$(0, \pi/2)\f$ and \f$\phi\f$ over
    \f$(0, 2\pi)\f$ on a regular grid, weighting each \f$\beta_1\f$ by
    \f$\sin\beta_1\f$ -- the solid-angle element, without which the poles are
    over-counted. Deterministic; no sampling.

    \param[in] delta angle between the symmetry axes, radians
    \param[in] sD2,sA2 second-rank order parameters
    \param[in] step angular step, degrees
    \param[in] n_bins histogram edges returned; the histogram has one fewer
    \param[in] k2_min,k2_max histogram range
    \return the values (row-major over (beta1, phi)), the bin edges and the
            solid-angle-weighted histogram
*/
IMPBFFEXPORT Kappa2Distribution wobbling_kappa2_distribution_delta(
        double delta, double sD2, double sA2, double step,
        int n_bins, double k2_min, double k2_max);

//! \f$p(\kappa^2)\f$ over isotropically oriented dyes.
/*!
    Dipole directions are drawn **uniformly on the sphere**, by normalising
    three standard normals. Normalising three *uniform* variates instead fills
    only the positive octant of the cube, and non-uniformly: that gives
    \f$\langle\kappa^2\rangle = 0.333\f$ where the rigid isotropic limit is
    \f$2/3\f$, a factor of two.

    \param[in] sD2,sA2 second-rank order parameters
    \param[in] n_bins histogram edges returned; the histogram has one fewer
    \param[in] k2_min,k2_max histogram range
    \param[in] n_samples orientation pairs to draw
    \param[in] seed for reproducibility
    \return the sampled values, the bin edges and the histogram
*/
IMPBFFEXPORT Kappa2Distribution wobbling_kappa2_distribution(
        double sD2, double sA2, int n_bins, double k2_min, double k2_max,
        int n_samples, int seed);


//! \f$p(\kappa^2)\f$ for **diffusion with traps**, given a measured efficiency.
/*!
    Each dye is either freely diffusing -- rotating fast enough to average its
    orientation, contributing \f$\kappa^2 = 2/3\f$ -- or *trapped*, wobbling in
    a cone set by its order parameter. \p sD2 and \p sA2 are the trapped
    fractions, so the pair splits into four sub-populations: free/free,
    trapped/trapped, trapped/free and free/trapped. Their efficiencies are
    combined and the result inverted into the single \f$\kappa^2\f$ that would
    have produced it.

    That inversion is what separates this from wobbling_kappa2_distribution():
    it does not ask what \f$\kappa^2\f$ the geometry gives, but what
    \f$\kappa^2\f$ the geometry *and the measured efficiency* together imply.

    Per sample: two isotropic directions are drawn, \f$R_{DA}\f$ is taken along
    x, and the four sub-populations (donor free or trapped, acceptor free or
    trapped) are combined into one efficiency before being inverted back into a
    single \f$\kappa^2\f$.

    Drawing the directions with three standard normals is load-bearing: the
    normalised components of a *uniform* draw fill the cube's positive octant,
    not the sphere, and that halved \f$\langle\kappa^2\rangle\f$ to 0.333 in the
    isotropic limit where it must be exactly 2/3.

    \param[in] sD2,sA2 second-rank order parameters of donor and acceptor
    \param[in] fret_efficiency the measured efficiency
    \param[in] n_samples orientation pairs to draw
    \param[in] n_bins bins between \p k2_min and \p k2_max
    \param[in] k2_min,k2_max histogram range
    \param[in] seed reproducible sampling; negative draws freely
    \param[out] out_view,n_out_view the bin edges (\p n_bins of them), then the
                raw counts in the \p n_bins - 1 bins between them, then the
                \p n_samples sampled values, concatenated: a numpy view is one
                array, and the caller splits it at those known offsets
*/
IMPBFFEXPORT void sample_kappa2_diffusion_with_traps(
        double sD2, double sA2, double fret_efficiency,
        int n_samples, int n_bins, double k2_min, double k2_max, int seed,
        double** out_view, int* n_out_view);

//! Gives the orientation factor of every pair of a donor and an acceptor transition dipole.
/*! For the donor dipole \f$ \mu_{D,i} \f$, the acceptor dipole
    \f$ \mu_{A,j} \f$ and the unit vector \f$ \hat r_{ij} \f$ along their
    separation
    \f[ \kappa^2_{ij} = \left( \mu_{D,i} \cdot \mu_{A,j}
        - 3 (\mu_{D,i} \cdot \hat r_{ij}) (\mu_{A,j} \cdot \hat r_{ij}) \right)^2 . \f]
    The separation vectors are normalised by the function. The dipoles are
    used as given: pass unit vectors. For a separation of length zero the
    second term is zero and the result is
    \f$ (\mu_{D,i} \cdot \mu_{A,j})^2 \f$.

    \param[in] mu_donor donor dipoles, unit vectors, flat (n_d, 3)
    \param[in] mu_acceptor acceptor dipoles, unit vectors, flat (n_a, 3)
    \param[in] r_vectors separation vectors from donor i to acceptor j, flat
               (n_d, n_a, 3), row-major, any length unit
    \return flat array of length n_d * n_a: entry `i * n_a + j` is the
            orientation factor of donor i and acceptor j, from 0 to 4 for
            unit vectors. A pair without a vector in `r_vectors` gives 0.
*/
IMPBFFEXPORT void kappa2_dipole_matrix(
        const std::vector<double>& mu_donor,
        const std::vector<double>& mu_acceptor,
        const std::vector<double>& r_vectors,
        double** out_view, int* n_out_view);

//! \f$p(\kappa^2)\f$ for isotropically oriented, *static* dipoles.
/*!
    The closed form, not a sample: the classic two-branch expression, singular
    at \f$\kappa^2 = 1\f$ and zero above 4. Static because each molecule keeps
    its orientation for the whole excited-state lifetime -- the dynamic limit is
    the delta function at 2/3 instead.

    \param[in] k2 the abscissa
    \param[out] out_view,n_out_view the density at each \p k2
*/
IMPBFFEXPORT void isotropic_kappa2_density(
        const std::vector<double>& k2, double** out_view, int* n_out_view);


//! Turn a \f$\kappa^2\f$ distribution into the distance-ratio distribution.
/*!
    A FRET measurement does not see \f$\kappa^2\f$; it sees an *apparent*
    distance. The two are related by
    \f$R_{app}/R_{DA} = (\langle\kappa^2\rangle/\kappa^2)^{1/6}\f$ -- a low
    \f$\kappa^2\f$ reads as a longer distance -- and this performs that change
    of variable, Jacobian included.

    **The Jacobian is the point.** Transforming the abscissa and carrying the
    weights across unchanged would give a distribution that is wrong wherever
    the mapping is not linear, which is everywhere: \f$|dк^2/dr| = 6\langle
    \kappa^2\rangle / r^7\f$. Weights are re-normalised after it is applied.

    The transformed points are then resampled onto a uniform axis by linear
    interpolation, which is what makes the result convolvable with a distance
    distribution.

    \param[in] k2_amp amplitudes, non-negative, not required to be normalised
    \param[in] k2_val \f$\kappa^2\f$ values, strictly positive
    \param[in] n_bins points on the output axis
    \param[out] out_view,n_out_view the axis (\p n_bins), then the interpolated
                weights (\p n_bins), then \f$\langle\kappa^2\rangle\f$ as a
                single trailing value
    \throws IMP::ValueException on mismatched lengths, a non-positive
            \f$\kappa^2\f$, a negative amplitude, or zero total amplitude

    One flat buffer rather than three returns, because a numpy view is one
    array. ``IMP.bff.photophysics.kappa2_to_distance_ratio`` is the front door
    and splits it into the `(axis, weights, mean)` tuple callers expect.
*/
IMPBFFEXPORT void kappa2_distance_ratio_transform(
        const std::vector<double>& k2_amp, const std::vector<double>& k2_val,
        int n_bins, double** out_view, int* n_out_view);

//! Gives the orientation factor of dyes that reorient fast and in all directions: 2/3.
/*! \f$ \langle\kappa^2\rangle = 2/3 \f$ is the average over all orientations
    of both transition dipoles. Forster radii are usually given for this
    value. Pass it where a function takes an orientation factor and nothing
    is known about the orientation of the dyes.

    \return 2/3
*/
IMPBFFEXPORT double kappa2_isotropic();

//! The order parameter of the inter-dye angle, from the residual anisotropies.
/*!
    Sindbert et al., JACS 133:2463 (2011), eq. 10.

    \param[in] s2_donor,s2_acceptor second-rank order parameters of the two dyes
    \param[in] r_inf_AD residual anisotropy of the FRET-sensitised emission
    \param[in] r_0 fundamental anisotropy
    \return \f$(S^2_\delta, \delta)\f$ — the order parameter of the angle
            between the two symmetry axes, and that angle in radians

    The name was `s2delta`, accurate domain shorthand. It was renamed to
    `kappa2_order_parameters`, which was wrong twice over: these are the *dyes'*
    order parameters, not \f$\kappa^2\f$'s, and it returns an angle as well.
*/
IMPBFFEXPORT std::vector<double> s2_delta_from_anisotropy(
        double s2_donor, double s2_acceptor, double r_inf_AD,
        double r_0 = 0.38);

//! \f$p(\bar\kappa^2)\f$ of two freely rotating dyes, averaged over a time window.
/*!
    Each transition dipole diffuses isotropically on the sphere with its own
    rotational diffusion coefficient, \f$\langle\hat\mu(t)\cdot\hat\mu(0)\rangle =
    e^{-2Dt}\f$ (the anisotropy's correlation time is \f$\rho = 1/(6D)\f$);
    \f$R_{DA}\f$ is fixed along x. Every trajectory starts at an isotropic
    orientation and reports \f$\bar\kappa^2 = T^{-1}\int_0^T \kappa^2(t)\,dt\f$
    (trapezoid rule). This is the distribution between the two textbook limits:
    \f$TD \to 0\f$ is the static isotropic density
    (isotropic_kappa2_density()), \f$TD \to \infty\f$ the dynamic delta at 2/3;
    its mean is 2/3 for every window.

    Only \f$T D_D\f$ and \f$T D_A\f$ matter -- the network of
    time_averaged_kappa2_distribution() is a function of those two.

    The step is a geodesic random walk: a tangent step \f$v = \sqrt{2D\,dt}\,P_\perp\xi\f$
    (\f$\xi\f$ three standard normals, \f$P_\perp\f$ the projection onto the tangent
    plane) followed along the great circle, \f$\hat\mu \leftarrow \cos|v|\,\hat\mu +
    \sin|v|\,\hat v\f$, so the mean squared angle per step is \f$4D\,dt\f$ exactly.
    (Normalising \f$\hat\mu + v\f$ instead shortens every step and slows the diffusion
    by \f$O(D\,dt)\f$.) \f$dt\f$ is the smaller of \f$T/256\f$ and \p max_step
    \f$/\max(D_D, D_A)\f$; the test suite checks it converged.

    \param[in] window the averaging time T, ns (> 0)
    \param[in] d_donor,d_acceptor rotational diffusion coefficients, 1/ns (>= 0;
               0 is a static dye)
    \param[in] n_trajectories pairs simulated
    \param[in] n_bins histogram edges over [0, 4]
    \param[in] seed reproducible; the RNG is the app's (see the .cpp)
    \param[in] max_step bound on \f$D\,dt\f$
    \return the per-trajectory \f$\bar\kappa^2\f$, unit weights, edges and counts
    \throws IMP::ValueException on a non-positive window, a negative coefficient
            or a non-positive \p max_step
*/
IMPBFFEXPORT Kappa2Distribution simulate_time_averaged_kappa2(
        double window, double d_donor, double d_acceptor,
        int n_trajectories = 20000, int n_bins = 121, int seed = 0,
        double max_step = 0.005);

//! How the two dyes move: restricted rotational diffusion about fixed axes.
/*!
    Each transition dipole diffuses on the sphere with the bare rotational
    diffusion coefficient \p d_donor / \p d_acceptor (1/ns) in the restoring
    potential \f$U(\beta)/k_BT = -k\,P_2(\cos\beta)\f$ about its wobbling axis
    (Maier--Saupe form), \f$\beta\f$ the angle to the axis. \f$k\f$ is set so that the
    equilibrium order parameter \f$\langle P_2(\cos\beta)\rangle\f$ is \p s_donor /
    \p s_acceptor (wobbling_potential_strength()).

    **S is \f$S^{(2)} = \langle P_2\rangle\f$**, the second-rank order parameter of the
    dipole about its axis, with \f$r_\infty/r_0 = S^2\f$ for the local anisotropy -- the
    S of s2_delta_from_anisotropy() (Sindbert 2011), not the Lipari--Szabo \f$S^2\f$.
    S = 0 is free rotation, S = 1 a frozen dipole along its axis.

    **Why a potential and not a cone with a reflecting wall.** (1) S = 0 is free
    rotation exactly (k = 0: the same random walk, the same random stream, as
    simulate_time_averaged_kappa2()); a cone of half-angle 90 degrees is a reflected
    hemisphere, which is not free rotation for a head--tail symmetric observable. (2)
    The drift is smooth, so the step converges at first order in dt; a reflecting wall
    adds an \f$O(\sqrt{dt})\f$ boundary error that needs a much finer step. (3) Its
    equilibrium is a closed form, so S is set exactly and \f$\phi_w(S, D)\f$ follows
    from the same Smoluchowski operator (wobbling_correlation_time()). The second
    moments of the dipole -- all that the dynamic limit and \f$r_\infty\f$ depend on --
    are those of any axially symmetric distribution with the same S; the two models
    differ only in the shape of the static distribution at the same S.

    Axes: with \p random_axes (the default) each trajectory draws both axes
    isotropically and independently -- the case of unknown site geometry; then the
    instantaneous dipoles are isotropic for every S, the static limit is
    isotropic_kappa2_density() and the mean is 2/3. Otherwise \f$\hat r\f$ is along x,
    the donor axis \f$(\cos\theta_D, \sin\theta_D, 0)\f$ and the acceptor axis
    \f$(\cos\theta_A, \sin\theta_A\cos\phi, \sin\theta_A\sin\phi)\f$.
*/
struct IMPBFFEXPORT Kappa2Motion {
    //! Bare rotational diffusion coefficients, 1/ns (free rotation: \f$\rho = 1/(6D)\f$).
    double d_donor;
    double d_acceptor;
    //! Order parameters \f$S^{(2)} = \langle P_2\rangle\f$ about the axes, in [0, 1].
    double s_donor;
    double s_acceptor;
    //! Draw both axes isotropically per molecule (true), or use the angles below.
    bool random_axes;
    //! Angles of the donor and acceptor axes to \f$R_{DA}\f$, and the dihedral between
    //! them about \f$R_{DA}\f$, radians.
    double theta_donor;
    double theta_acceptor;
    double phi_axes;

    Kappa2Motion(double d_donor_ = 0.0, double d_acceptor_ = 0.0,
                 double s_donor_ = 0.0, double s_acceptor_ = 0.0)
        : d_donor(d_donor_), d_acceptor(d_acceptor_), s_donor(s_donor_),
          s_acceptor(s_acceptor_), random_axes(true), theta_donor(0.0),
          theta_acceptor(0.0), phi_axes(0.0) {}

    //! Fix the axes (sets random_axes false).
    void set_axes(double theta_donor_, double theta_acceptor_, double phi_axes_) {
        theta_donor = theta_donor_; theta_acceptor = theta_acceptor_;
        phi_axes = phi_axes_; random_axes = false;
    }

    //! \f$\kappa^2\f$ of the two axes (fixed axes only; 2/3 for random axes, the mean).
    double get_kappa2_axes() const;

    //! The dynamic-limit \f$\langle\kappa^2\rangle\f$ (paper eq. 7); 2/3 for random axes.
    /*! \f$\frac23(1-S_D)(1-S_A) + \frac13(1-S_D)S_A(1+3\cos^2\theta_A)
        + \frac13 S_D(1-S_A)(1+3\cos^2\theta_D) + S_D S_A\kappa^2_{ax}\f$:
        it needs only \f$\langle\hat\mu\hat\mu^T\rangle = \frac{1-S}{3}I + S\hat a\hat a^T\f$,
        so it is the mean of \f$\bar\kappa^2_T\f$ for every window T. */
    double get_mean_kappa2() const;

    IMP_SHOWABLE_INLINE(Kappa2Motion,
                        out << "Kappa2Motion(D=" << d_donor << "," << d_acceptor
                            << " S=" << s_donor << "," << s_acceptor
                            << (random_axes ? " random axes" : " fixed axes") << ")");
};
IMP_VALUES(Kappa2Motion, Kappa2Motions);

//! The strength k of the wobbling potential \f$-k P_2(\cos\beta)\f$ whose equilibrium
//! \f$\langle P_2\rangle\f$ is \p s.
/*! 0 at s = 0, about \f$1/(1-s)\f$ as s approaches 1. Newton on
    \f$dS/dk = \mathrm{Var}(P_2)\f$ with a panel Gauss--Legendre quadrature refined
    toward the axis (exact to 1e-12 for k up to 1e5).
    \throws IMP::ValueException for s outside [0, 0.999] */
IMPBFFEXPORT double wobbling_potential_strength(double s);

//! \f$p(\bar\kappa^2_T)\f$ of two dyes with restricted rotation (Kappa2Motion).
/*!
    simulate_time_averaged_kappa2() with order parameters: the geodesic step gains
    the drift \f$3kD\,dt\,(\hat a\cdot\hat\mu)(\hat a - (\hat a\cdot\hat\mu)\hat\mu)\f$ of
    the potential and a Metropolis--Hastings test on the geodesic proposal (MALA on the
    sphere), so the walk's equilibrium is exactly \f$\propto e^{kP_2}\f$ for any step:
    without the test the Euler drift biased \f$\langle P_2\rangle\f$ by -0.002 at S = 0.5
    and \f$D(1+k)dt = 0.005\f$ (4 standard errors). The start is drawn from the
    equilibrium (exactly, by rejection from an exponential proposal), and \f$dt\f$ is bounded by
    \p max_step \f$/(D(1+k))\f$ -- the potential's relaxation rate is about
    \f$3kD\f$. S = 0 for both dyes is simulate_time_averaged_kappa2() bit for bit;
    S = 1 is a frozen dipole along its axis.

    \param[in] window T, ns (> 0)
    \param[in] motion both dyes' motion
    \param[in] n_trajectories,n_bins,seed,max_step as in simulate_time_averaged_kappa2()
    \throws IMP::ValueException on a non-positive window, a negative coefficient,
            S outside [0, 1] or a non-positive max_step
*/
IMPBFFEXPORT Kappa2Distribution simulate_restricted_time_averaged_kappa2(
        double window, const Kappa2Motion& motion,
        int n_trajectories = 20000, int n_bins = 121, int seed = 0,
        double max_step = 0.005);

//! Gives the time-averaged orientation factor of simulated dye pairs for a set of averaging times.
/*! Simulates the rotational diffusion of the donor and the acceptor
    transition dipole (#IMP::bff::Kappa2Motion) with the vector between the
    dyes along x, and computes for every window \f$ T \f$
    \f[ \bar\kappa^2(T) = \frac{1}{T} \int_0^T \kappa^2(t)\,dt . \f]
    All windows are read from one walk per trajectory. The integral uses the
    trapezoid rule, with \f$ \kappa^2 \f$ linear between two steps. Each
    trajectory starts at equilibrium. The time step is at most
    \f$ T_{max}/256 \f$ and at most `max_step` \f$ / (D (1 + k)) \f$ of the
    faster dye, with the last window \f$ T_{max} \f$, the diffusion
    coefficient \f$ D \f$ and the potential strength \f$ k \f$
    (#IMP::bff::wobbling_potential_strength).

    \param[in] windows averaging times T, ns, positive and ascending
    \param[in] motion diffusion coefficients (1/ns), order parameters and
               axes of both dyes
    \param[in] n_trajectories number of simulated dye pairs
    \param[in] seed seed of the random numbers; the same seed gives the same
               result
    \param[in] max_step upper limit of \f$ D (1 + k) \f$ times the time
               step, positive
    \return flat array of length n_trajectories * len(windows): entry
            `i * len(windows) + j` is \f$ \bar\kappa^2 \f$ of trajectory i
            for window j, from 0 to 4
    \throw IMP::ValueException for no window, a window that is not positive or not ascending, a negative diffusion coefficient, an order parameter outside 0 to 1, or a `max_step` that is not positive
*/
IMPBFFEXPORT void simulate_kappa2_windows(
        const std::vector<double>& windows, const Kappa2Motion& motion,
        int n_trajectories, int seed, double max_step,
        double** out_view, int* n_out_view);

//! Gives the range of \f$ \log_{10}(T D) \f$ that #IMP::bff::time_averaged_kappa2_distribution covers.
/*! \f$ T \f$ is the averaging time in ns and \f$ D \f$ the rotational
    diffusion coefficient of a dye in 1/ns. A dye below the lower limit is
    treated at the lower limit: it does not turn within the time \f$ T \f$.
    Above the upper limit #IMP::bff::time_averaged_kappa2_distribution
    throws IMP::ValueException.

    \return two values: the lowest (-3) and the highest (2)
            \f$ \log_{10}(T D) \f$
*/
IMPBFFEXPORT std::vector<double> time_averaged_kappa2_range();

//! \f$p(\bar\kappa^2)\f$ of two rotating dyes from the shipped network.
/*!
    The surrogate of simulate_time_averaged_kappa2(): a bff NeuralNet (two tanh
    layers) mapping \f$(\log_{10} T D_{min}, \log_{10} T D_{max})\f$ to the
    logits of the 120-bin histogram over [0, 4]; the result is their softmax.
    Trained with bff on simulations by
    `examples/spectroscopy/train_kappa2_surrogate.py`; shipped as
    `get_data_path("kappa2/time_averaged_kappa2.msgpack")`.

    \param[in] window averaging time T, ns
    \param[in] d_donor,d_acceptor rotational diffusion coefficients, 1/ns
    \return #values the bin centres, #weights and #hist the probabilities,
            #scale the 121 edges
    \throws IMP::ValueException outside the trained range (see
            time_averaged_kappa2_range()), or if the shipped network is missing
*/
IMPBFFEXPORT Kappa2Distribution time_averaged_kappa2_distribution(
        double window, double d_donor, double d_acceptor);

//! Gives the input range that #IMP::bff::restricted_kappa2_distribution covers.
/*! The inputs per dye are the order parameter \f$ S \f$ and
    \f$ x = \log_{10}(T/\phi_w) \f$, with the averaging time \f$ T \f$ and
    the wobbling correlation time \f$ \phi_w \f$
    (#IMP::bff::wobbling_correlation_time), both in ns. A dye below
    \f$ x_{min} \f$ is treated at \f$ x_{min} \f$. Above \f$ x_{max} \f$ or
    above \f$ S_{max} \f$ #IMP::bff::restricted_kappa2_inputs throws
    IMP::ValueException.

    \return three values: \f$ x_{min} \f$ (-2), \f$ x_{max} \f$ (3) and
            \f$ S_{max} \f$ (0.9)
*/
IMPBFFEXPORT std::vector<double> restricted_kappa2_range();

//! Gives the four inputs of the network of #IMP::bff::restricted_kappa2_distribution for an averaging time and a motion.
/*! For each dye
    \f[ x_i = \max\left( x_{min}, \log_{10} \frac{T}{\phi_w(S_i, D_i)} \right) \f]
    with \f$ \phi_w \f$ of #IMP::bff::wobbling_correlation_time; a dye with
    \f$ D = 0 \f$ has \f$ x = x_{min} \f$. The two dyes are sorted by
    ascending \f$ x \f$, and by ascending \f$ S \f$ when both \f$ x \f$ are
    equal: the orientation factor does not change when donor and acceptor
    are swapped. The limits are those of #IMP::bff::restricted_kappa2_range.

    \param[in] window averaging time T, ns, positive
    \param[in] motion diffusion coefficients (1/ns) and order parameters of
               both dyes, with random axes
    \return four values \f$ (x_1, x_2, S_1, S_2) \f$ with
            \f$ x_1 \le x_2 \f$
    \throw IMP::ValueException when the window is not positive, a diffusion coefficient is negative, the axes are fixed, an order parameter is outside 0 to 0.9, or the larger x is above 3
*/
IMPBFFEXPORT std::vector<double> restricted_kappa2_inputs(double window,
                                                         const Kappa2Motion& motion);

//! \f$p(\bar\kappa^2_T)\f$ with order parameters, random axes, from the shipped network.
/*!
    The surrogate of simulate_restricted_time_averaged_kappa2() with
    Kappa2Motion::random_axes: a bff NeuralNet mapping restricted_kappa2_inputs() to
    the logits of the 120-bin histogram on [0, 4]. Its S = 0 slice is
    time_averaged_kappa2_distribution() (\f$\phi_w = 1/(6D)\f$, tested).

    **Why T/phi_w, and why random axes.** \f$T/\phi_w\f$ puts every S on the scale on
    which the dipole decorrelates, so one input range covers static to dynamic for all
    S. Random axes keep the network at four inputs: with fixed axes the distribution
    needs three more (two angles to \f$R_{DA}\f$ and a dihedral) and, at large S,
    collapses toward a site-specific narrow peak that a 120-bin histogram over [0, 4]
    resolves poorly. A site with known axes takes simulate_kappa2_windows() (the
    decay's `source = "simulation"`) and its dynamic limit is the closed form
    Kappa2Motion::get_mean_kappa2().

    Trained by `examples/spectroscopy/train_restricted_kappa2_surrogate.py`, shipped as
    `get_data_path("kappa2/restricted_kappa2.msgpack")`.
*/
IMPBFFEXPORT Kappa2Distribution restricted_kappa2_distribution(
        double window, const Kappa2Motion& motion);

IMPBFF_END_NAMESPACE

#endif //IMPBFF_FRETORIENTATIONFACTOR_H
