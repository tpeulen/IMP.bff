/**
 * \file IMP/bff/probe/NPS.h
 * \brief Fast-NPS direct dye and dye-model metadata.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#ifndef IMPBFF_NPS_H
#define IMPBFF_NPS_H

#include <IMP/bff/bff_config.h>

#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/bff/graph/GraphNode.h>


#include <memory>
#include <string>
#include <vector>

IMPBFF_BEGIN_NAMESPACE

//! One direct Fast-NPS dye state.
struct IMPBFFEXPORT NPSDirectDye {
    //! Cartesian dye mean position, Å.
    double x, y, z;
    //! NPS convention: \f$m=-\cos(\theta)\f$.
    double m;
    //! Azimuth in radians.
    double phi;
    //! Steady-state anisotropy \f$r_{\rm avg}\f$.
    double steady_state_anisotropy;

    NPSDirectDye()
        : x(0.0), y(0.0), z(0.0), m(0.0), phi(0.0),
          steady_state_anisotropy(0.0) {}

    IMP_SHOWABLE_INLINE(NPSDirectDye,
                        out << "NPSDirectDye(" << x << ", " << y << ", "
                            << z << ", " << m << ", " << phi << ", "
                            << steady_state_anisotropy << ")");
};
IMP_VALUES(NPSDirectDye, NPSDirectDyes);

//! The metadata selected by one Fast-NPS dye-model index.
struct IMPBFFEXPORT NPSDyeModel {
    int index;
    //! Whether the model fixes the dye mean position.
    bool fixed_mean_position;
    //! Whether the model assumes isotropic dye orientation.
    bool isotropic;
    //! Whether the model evaluates a distance-convolved FRET observable.
    bool distance_convolved;

    NPSDyeModel()
        : index(0), fixed_mean_position(false), isotropic(false),
          distance_convolved(false) {}

    IMP_SHOWABLE_INLINE(NPSDyeModel, out << "NPSDyeModel(" << index << ")");
};
IMP_VALUES(NPSDyeModel, NPSDyeModels);

//! Resolve one of Fast-NPS's five dye-model selections.
IMPBFFEXPORT NPSDyeModel nps_dye_model(int index);

//! The FRET efficiency of two dyes with given positions, orientations and steady-state anisotropies.
/*!
    Computes
    \f[ E = \frac{1.5\,\kappa^2}{1.5\,\kappa^2 + (R/R_{iso})^6} \f]
    with the distance \f$R\f$ between the two dye positions and the
    orientation factor of two dyes that wobble in a cone,
    \f[ \kappa^2 = \tfrac{2}{3}\left[1 + q_1 P_2(\beta_1) + q_2 P_2(\beta_2)
        + q_1 q_2 \left(P_2(\delta) + 6 P_2(\beta_1) P_2(\beta_2) + 1
        + 2 P_2(\beta_1) + 2 P_2(\beta_2)
        - 9 \cos\beta_1 \cos\beta_2 \cos\delta\right)\right] \f]
    Here \f$q_i = \sqrt{r_i/0.4}\f$ follows from the steady-state anisotropy
    \f$r_i\f$ of dye \f$i\f$, \f$\delta\f$ is the angle between the two dye
    axes, \f$\beta_i\f$ the angle between the axis of dye \f$i\f$ and the
    line from dye 1 to dye 2, and \f$P_2(x) = (3\cos^2 x - 1)/2\f$. The axis
    of a dye is \f$(\sin\theta\cos\varphi, \sin\theta\sin\varphi,
    \cos\theta)\f$ with \f$\cos\theta = -m\f$. For \f$r_1 = r_2 = 0\f$ the
    result is \f$\kappa^2 = 2/3\f$ and \f$E = 1/(1 + (R/R_{iso})^6)\f$.

    \param[in] dye1 the first dye: position `x`, `y`, `z` (Angstrom), `m`,
               `phi` (rad) and `steady_state_anisotropy`
    \param[in] dye2 the second dye
    \param[in] r_iso Forster radius for \f$\kappa^2 = 2/3\f$, Angstrom
    \return the FRET efficiency, 0 to 1. 0 when the distance is larger than
            150 Angstrom or \f$\kappa^2\f$ is not above 0.
    \throw ValueException when a value of a dye is not finite, `m` is outside [-1, 1] or the anisotropy outside [0, 0.4]
    \throw ValueException when `r_iso` is not larger than 0 or both dyes are at the same position
*/
IMPBFFEXPORT double nps_direct_fret_efficiency(
        const NPSDirectDye& dye1, const NPSDirectDye& dye2, double r_iso);

//! The transfer anisotropy of two dyes with given orientations and steady-state anisotropies.
/*!
    Computes
    \f[ r_T = \frac{q_1 q_2}{5}\,(3\cos^2\delta - 1) \f]
    with \f$q_i = \sqrt{r_i/0.4}\f$ from the steady-state anisotropy
    \f$r_i\f$ of dye \f$i\f$ and the angle \f$\delta\f$ between the two dye
    axes. The axis of a dye is \f$(\sin\theta\cos\varphi,
    \sin\theta\sin\varphi, \cos\theta)\f$ with \f$\cos\theta = -m\f$. The
    positions of the dyes are checked but do not enter the result.

    \param[in] dye1 the first dye: `m`, `phi` (rad) and
               `steady_state_anisotropy` are used
    \param[in] dye2 the second dye
    \return the transfer anisotropy, between -0.2 and 0.4
    \throw ValueException when a value of a dye is not finite, `m` is outside [-1, 1] or the anisotropy outside [0, 0.4]
*/
IMPBFFEXPORT double nps_direct_transfer_anisotropy(
        const NPSDirectDye& dye1, const NPSDirectDye& dye2);

//! Per-dye network metadata, Fast-NPS's ``Dye`` anisotropy/model flags.
struct IMPBFFEXPORT NPSNetworkDye {
    //! Absolute average axial depolarization factor
    //! \f$\sqrt{r_{\rm avg}/0.4}\f$; Fast-NPS derives it from the
    //! steady-state anisotropy exactly this way (makeSetting.cpp:278).
    double dep;
    //! Whether the dye is isotropically averaged.
    bool iso;
    //! Whether the dye is averaged over several positions, selecting the
    //! distance-convolved (polynomial) efficiency branch.
    bool dist_conv;

    NPSNetworkDye() : dep(0.0), iso(false), dist_conv(false) {}

    IMP_SHOWABLE_INLINE(NPSNetworkDye,
                        out << "NPSNetworkDye(" << dep << ", " << iso
                            << ", " << dist_conv << ")");
};
IMP_VALUES(NPSNetworkDye, NPSNetworkDyes);

//! One Fast-NPS measurement: dye pair, active observables, and data.
struct IMPBFFEXPORT NPSMeasurement {
    int dye1;
    int dye2;
    //! Whether the FRET efficiency was measured for this pair.
    bool fret_active;
    //! Average observed FRET efficiency.
    double e_avg;
    //! Standard error of the observed FRET efficiency.
    double e_err;
    //! Isotropic Förster radius to the sixth power, in coordinate
    //! units to the sixth.
    double r_iso6;
    //! Whether the transfer anisotropy was measured for this pair.
    bool ta_active;
    //! Average observed transfer anisotropy.
    double r_t_avg;
    //! Standard error of the observed transfer anisotropy.
    double r_t_err;
    //! Distance-convolution coefficient rows (12 coefficients each). Which
    //! row a measurement uses follows the dye models: row 0 for an
    //! iso/iso pair, the 625-entry pair orientation grid for a
    //! non-iso/non-iso pair, the 25-entry single-dye grid for a mixed
    //! pair, indexed by nps_orientation_row_index() and
    //! nps_single_orientation_row_index().
    std::vector<std::vector<double>> eff_conv_coeff;

    NPSMeasurement()
        : dye1(0), dye2(0), fret_active(false), e_avg(0.0), e_err(1.0),
          r_iso6(0.0), ta_active(false), r_t_avg(0.0), r_t_err(1.0) {}

    //! Set the coefficient rows from a sequence of numeric rows.
    /*! A method, not the raw member, so Python lists and numpy arrays
        convert through the shared row typemap. */
    void set_eff_conv_coeff(
            const std::vector<std::vector<double>>& rows) {
        eff_conv_coeff = rows;
    }

    IMP_SHOWABLE_INLINE(NPSMeasurement,
                        out << "NPSMeasurement(" << dye1 << ", " << dye2
                            << ")");
};
IMP_VALUES(NPSMeasurement, NPSMeasurements);

//! The row of a 625-row efficiency table that belongs to the orientations of two dyes.
/*!
    Each dye gets an azimuth slot \f$a = \lfloor 5\varphi/3.142 \rfloor\f$
    and a polar slot \f$p = \lfloor 2.5\,(1 - m) \rfloor\f$, both limited to
    the range 0 to 4. The row is
    \f[ 125\,a_1 + 25\,p_1 + 5\,a_2 + p_2 \f]
    This is the row layout of #IMP::bff::nps_convolved_efficiency_table for
    two dyes on the orientation grid. It follows the tables of Fast-NPS.

    \param[in] m1 \f$m = -\cos\theta\f$ of dye 1 with its polar angle
               \f$\theta\f$, in [-1, 1]
    \param[in] phi1 azimuth \f$\varphi\f$ of dye 1, rad. A value below 0
               gives slot 0, a value of 3.142 or more slot 4.
    \param[in] m2 \f$m\f$ of dye 2
    \param[in] phi2 azimuth of dye 2, rad
    \return the row index, 0 to 624
    \throw ValueException when `m1` or `m2` is not finite or outside [-1, 1], or an azimuth is not finite
*/
IMPBFFEXPORT int nps_orientation_row_index(
        double m1, double phi1, double m2, double phi2);

//! The row of a 25-row efficiency table that belongs to the orientation of one dye.
/*!
    The dye gets an azimuth slot \f$a = \lfloor 5\varphi/3.142 \rfloor\f$
    and a polar slot \f$p = \lfloor 2.5\,(1 - m) \rfloor\f$, both limited to
    the range 0 to 4. The row is \f$5\,a + p\f$. This is the row layout of
    #IMP::bff::nps_convolved_efficiency_table for one dye on the orientation
    grid and one dye that is averaged over all orientations.

    \param[in] m \f$m = -\cos\theta\f$ of the dye with its polar angle
               \f$\theta\f$, in [-1, 1]
    \param[in] phi azimuth \f$\varphi\f$ of the dye, rad. A value below 0
               gives slot 0, a value of 3.142 or more slot 4.
    \return the row index, 0 to 24
    \throw ValueException when `m` is not finite or outside [-1, 1], or `phi` is not finite
*/
IMPBFFEXPORT int nps_single_orientation_row_index(double m, double phi);

//! A table of polynomial coefficients for the FRET efficiency of two labels as a function of their distance.
/*!
    The dye of each label is spread over a cloud of positions. For each
    distance \f$d\f$ = 1, 2, ..., 150 Angstrom cloud 2 is moved by \f$d\f$
    along +x and the efficiency is averaged over random pairs \f$s\f$ of
    points \f$\vec p_{1,s}\f$, \f$\vec p_{2,s}\f$ of the two clouds,
    \f[ \langle E \rangle(d) = \frac{1}{\sum_s w_s} \sum_s w_s
        \frac{1.5\,\kappa_s^2 R_{iso}^6}{1.5\,\kappa_s^2 R_{iso}^6 + r_s^6},
        \quad r_s = |\vec p_{1,s} - \vec p_{2,s} - d\,\hat x| \f]
    with the product \f$w_s\f$ of the two point weights. A polynomial of
    degree 11 in \f$d\f$ is fitted to the 150 values. A row of the table
    holds its coefficients \f$c_0, ..., c_{11}\f$, as
    #IMP::bff::nps_convolved_efficiency takes them. The clouds are not
    centred: give the coordinates of each cloud relative to its mean
    position.

    `dep1` and `dep2` select the layout of the table. The value 1 averages a
    dye over all orientations. A value \f$q\f$ below 1 puts the dye on a grid
    of 25 orientations (5 azimuth times 5 polar slots) and is its
    depolarization factor. The orientation factor is

    - both dyes averaged (1 row): \f$\kappa^2 = 2/3\f$
    - one dye on the grid (25 rows,
      #IMP::bff::nps_single_orientation_row_index):
      \f$\kappa^2 = (2 - q)/3 + q \cos^2\beta\f$
    - both dyes on the grid (625 rows, #IMP::bff::nps_orientation_row_index):
      \f$\kappa^2 = q_1 q_2 (\cos\delta - 3\cos\beta_1\cos\beta_2)^2
      + (2 - q_1 - q_2)/3 + q_1 (1 - q_2)\cos^2\beta_1
      + q_2 (1 - q_1)\cos^2\beta_2\f$

    with the angle \f$\beta\f$ between the dye axis of a slot and the line
    between the two points and the angle \f$\delta\f$ between the two axes.
    The value 1 is a switch here. It is not the value `dep = 1` of a rigid
    dye in `NPSNetworkDye`.

    \param[in] cloud1 points of label 1: flat sequence of x, y, z (Angstrom)
               and weight per point, length `4 * n`
    \param[in] cloud2 points of label 2, same form
    \param[in] dep1 1 or the depolarization factor of dye 1, in [0, 1]
    \param[in] dep2 1 or the depolarization factor of dye 2, in [0, 1]
    \param[in] r_iso6 sixth power of the Forster radius for
               \f$\kappa^2 = 2/3\f$, Angstrom^6
    \param[in] n_samples number of random pairs. They are drawn once and
               used for all distances and rows. 0 (default) or less uses
               200000 for 1 row, 40000 for 25 rows and 8000 for 625 rows.
    \param[in] seed seed of the random numbers. The same seed gives the same
               table. Default 0.
    \return the table: 1, 25 or 625 rows of 12 coefficients
    \throw ValueException when a cloud is empty or its length is not a multiple of 4, or the drawn pairs have no weight above 0
    \throw ValueException when `dep1` or `dep2` is outside [0, 1] or `r_iso6` is not larger than 0
*/
IMPBFFEXPORT std::vector<std::vector<double> > nps_convolved_efficiency_table(
        const std::vector<double>& cloud1,
        const std::vector<double>& cloud2,
        double dep1, double dep2, double r_iso6,
        int n_samples = 0, int seed = 0);

//! The FRET efficiency at a distance from one row of an efficiency table.
/*!
    Evaluates the polynomial
    \f[ E(d) = \sum_{k=0}^{11} c_k d^k \f]
    for the distance \f$d\f$ in Angstrom. The coefficients are one row of
    #IMP::bff::nps_convolved_efficiency_table.

    \param[in] distance distance \f$d\f$ between the mean positions of the
               two dyes, Angstrom
    \param[in] coefficients the 12 coefficients \f$c_0, ..., c_{11}\f$
    \return the FRET efficiency. 0 when the distance is larger than 150
            Angstrom.
    \throw ValueException when the distance is not finite
    \throw ValueException when there are not 12 coefficients or one is not finite
*/
IMPBFFEXPORT double nps_convolved_efficiency(
        double distance, const std::vector<double>& coefficients);

//! The FRET efficiency of one dye pair of a network of dyes.
/*!
    Takes the positions and orientations of the two dyes from `config` and
    their model from `dyes`. With `dist_conv` unset for both dyes the result
    is #IMP::bff::nps_direct_fret_efficiency with the steady-state
    anisotropy \f$0.4\,dep^2\f$ of each dye and the Forster radius
    `r_iso6^(1/6)`. With `dist_conv` set for one or both dyes the result is
    #IMP::bff::nps_convolved_efficiency at the distance of the two
    positions, with this row of `eff_conv_coeff`:

    - both dyes `iso`: row 0
    - no dye `iso`: row #IMP::bff::nps_orientation_row_index of the two
      orientations
    - one dye `iso`: row #IMP::bff::nps_single_orientation_row_index of the
      other dye

    \param[in] config one row `[x, y, z, m, phi]` per dye: position
               (Angstrom), \f$m = -\cos\theta\f$ in [-1, 1] and azimuth (rad)
    \param[in] dyes the model of each dye (`dep`, `iso`, `dist_conv`), in
               the order of the rows of `config`
    \param[in] dye1 index of the first dye
    \param[in] dye2 index of the second dye
    \param[in] r_iso6 sixth power of the Forster radius for
               \f$\kappa^2 = 2/3\f$, Angstrom^6
    \param[in] eff_conv_coeff table of coefficients, 12 per row, see
               #IMP::bff::nps_convolved_efficiency_table. Not used (default:
               empty) when no dye has `dist_conv` set.
    \return the FRET efficiency. 0 when the distance is larger than 150
            Angstrom.
    \throw ValueException when an index is outside `dyes` or `config`, a row of `config` has not 5 finite values or `m` is outside [-1, 1]
    \throw ValueException when `dep` is outside [0, 1] or `r_iso6` is not larger than 0
    \throw ValueException when the table has no row for the pair, or both dyes are at the same position and no dye has `dist_conv` set
*/
IMPBFFEXPORT double nps_network_fret_efficiency(
        const std::vector<std::vector<double>>& config,
        const NPSNetworkDyes& dyes,
        int dye1, int dye2, double r_iso6,
        const std::vector<std::vector<double>>& eff_conv_coeff
            = std::vector<std::vector<double>>());

//! The transfer anisotropy of one dye pair of a network of dyes.
/*!
    Computes
    \f[ r_T = \frac{dep_1\,dep_2}{5}\,(3\cos^2\delta - 1) \f]
    with the depolarization factors `dep` of the two dyes and the angle
    \f$\delta\f$ between their axes. The axis of a dye is
    \f$(\sin\theta\cos\varphi, \sin\theta\sin\varphi, \cos\theta)\f$ with
    \f$\cos\theta = -m\f$. It is #IMP::bff::nps_direct_transfer_anisotropy
    with the steady-state anisotropy \f$0.4\,dep^2\f$ of each dye.

    \param[in] config one row `[x, y, z, m, phi]` per dye: position
               (Angstrom), \f$m = -\cos\theta\f$ in [-1, 1] and azimuth (rad)
    \param[in] dyes the model of each dye, in the order of the rows of
               `config`; `dep` is used
    \param[in] dye1 index of the first dye
    \param[in] dye2 index of the second dye
    \return the transfer anisotropy, between -0.2 and 0.4
    \throw ValueException when an index is outside `dyes` or `config`, a row of `config` has not 5 finite values or `m` is outside [-1, 1]
    \throw ValueException when `dep` is outside [0, 1]
*/
IMPBFFEXPORT double nps_network_transfer_anisotropy(
        const std::vector<std::vector<double>>& config,
        const NPSNetworkDyes& dyes, int dye1, int dye2);

//! The log likelihood of the measurements of a network of dyes for given dye positions and orientations.
/*!
    Adds up, over all measurements, the log of a normal density for each
    active observable:
    \f[ \ln L = \sum_{FRET} \ln N(E_{obs}; \hat E, \sigma_E)
        + \sum_{TA} \ln N(r_{obs}; \hat r_T, \sigma_r), \quad
        \ln N(x; \mu, \sigma) = -\frac{(x - \mu)^2}{2\sigma^2} - \ln\sigma
        - \tfrac{1}{2}\ln 2\pi \f]
    The model efficiency \f$\hat E\f$ is
    #IMP::bff::nps_network_fret_efficiency with `r_iso6` and
    `eff_conv_coeff` of the measurement, the model anisotropy
    \f$\hat r_T\f$ is #IMP::bff::nps_network_transfer_anisotropy. A
    measurement with `fret_active` adds the first term (`e_avg`, `e_err`),
    one with `ta_active` the second (`r_t_avg`, `r_t_err`).

    \param[in] config one row `[x, y, z, m, phi]` per dye: position
               (Angstrom), \f$m = -\cos\theta\f$ in [-1, 1] and azimuth (rad)
    \param[in] dyes the model of each dye, in the order of the rows of
               `config`
    \param[in] measurements the measurements; `dye1` and `dye2` of each are
               indices into `dyes`
    \return the log likelihood. 0 when no observable is active.
    \throw ValueException when a measured value or error is not finite, an error or `r_iso6` is not larger than 0
    \throw ValueException when a dye index, a row of `config` or a dye model is not valid, as in #IMP::bff::nps_network_fret_efficiency
*/
IMPBFFEXPORT double nps_network_log_likelihood(
        const std::vector<std::vector<double>>& config,
        const NPSNetworkDyes& dyes,
        const NPSMeasurements& measurements);

//! Chi-square of the active measurements for one dye configuration.
/*! \f$\chi^2=\sum (({\rm obs}-{\rm model})/\sigma)^2\f$ over every active
    observable of every measurement — the -2 log likelihood up to the
    Gaussian constants, and the number MCMCSampler's chi2 mode reports
    for this objective. One number, one definition: "the model fits the
    data" is the same arithmetic whether a fit, a sampler or a report
    asks. \throws IMP::ValueException when no measurement is active or a
        data value/error is invalid. */
IMPBFFEXPORT double nps_network_chi2(
        const std::vector<std::vector<double>>& config,
        const NPSNetworkDyes& dyes,
        const NPSMeasurements& measurements);

//! The width of the Gaussian kernels that turn a cloud of weighted points into a smooth density.
/*!
    Computes
    \f[ h = n^{-1/5} \sqrt{\frac{\sum_i w_i\,|\vec x_i - \bar x|^2}{\sum_i w_i}} \f]
    for the \f$n\f$ points \f$\vec x_i\f$ of the cloud with the weights
    \f$w_i\f$ and the weighted mean position \f$\bar x\f$. The exponent is
    -1/5; Scott's rule for three dimensions has -1/7.
    #IMP::bff::nps_cloud_log_prior uses this width.

    \param[in] cloud flat sequence of x, y, z (Angstrom) and weight per
               point, length `4 * n`
    \return the kernel width \f$h\f$, Angstrom
    \throw ValueException when the cloud is empty or its length is not a multiple of 4
    \throw ValueException when a value is not finite, a weight is negative, no weight is above 0, or all points with weight are at one position
*/
IMPBFFEXPORT double nps_cloud_bandwidth(
        const std::vector<double>& cloud);

//! The log of the probability density of a position for a cloud of weighted points.
/*!
    The density is a sum of Gaussian kernels, one on each point of the
    cloud:
    \f[ \ln p(\vec x) = \ln \left[ \frac{1}{\sum_i w_i} \sum_i w_i\,
        (2\pi h^2)^{-3/2} \exp\left(-\frac{|\vec x - \vec x_i|^2}{2h^2}\right) \right] \f]
    with the points \f$\vec x_i\f$, their weights \f$w_i\f$ and the kernel
    width \f$h\f$ of #IMP::bff::nps_cloud_bandwidth. Use it as the prior of a
    dye position when the cloud is the accessible volume of the label.

    \param[in] cloud flat sequence of x, y, z (Angstrom) and weight per
               point, length `4 * n`
    \param[in] x x coordinate of the position, Angstrom
    \param[in] y y coordinate of the position, Angstrom
    \param[in] z z coordinate of the position, Angstrom
    \return the log density; the density is in 1/Angstrom^3
    \throw ValueException when the position is not finite
    \throw ValueException when the cloud is not valid, as in #IMP::bff::nps_cloud_bandwidth
*/
IMPBFFEXPORT double nps_cloud_log_prior(
        const std::vector<double>& cloud,
        double x, double y, double z);

//! A start row `[x, y, z, m, phi]` for a dye from a cloud of weighted points.
/*!
    The position is the weighted mean of the points of the cloud,
    \f$\bar x = \sum_i w_i \vec x_i / \sum_i w_i\f$. The orientation is
    `m = 0` and `phi = 0`. The row has the form that
    #IMP::bff::nps_network_fret_efficiency takes in `config`.

    \param[in] cloud flat sequence of x, y, z (Angstrom) and weight per
               point, length `4 * n`
    \return five values `[x, y, z, m, phi]`: position in Angstrom, `m` and
            `phi` 0
    \throw ValueException when the cloud is empty, its length is not a multiple of 4, a value is not finite, a weight is negative or no weight is above 0
*/
IMPBFFEXPORT std::vector<double> nps_config_from_cloud(
        const std::vector<double>& cloud);

//! The prior of a dye position for a cloud of weighted points, as a score to minimize.
/*!
    Computes
    \f[ S = -\lambda \ln p(\vec x) \f]
    with the log density \f$\ln p\f$ of #IMP::bff::nps_cloud_log_prior and
    the scale \f$\lambda\f$. A position that is not finite gives +infinity
    and no exception, so a sampler can reject the move.

    \param[in] cloud flat sequence of x, y, z (Angstrom) and weight per
               point, length `4 * n`
    \param[in] x x coordinate of the position, Angstrom
    \param[in] y y coordinate of the position, Angstrom
    \param[in] z z coordinate of the position, Angstrom
    \param[in] scale the factor \f$\lambda\f$, larger than 0. Default 1.
    \return the score. +infinity when the position or the log density is
            not finite.
    \throw ValueException when `scale` is not finite or not larger than 0
    \throw ValueException when the cloud is not valid, as in #IMP::bff::nps_cloud_bandwidth
*/
IMPBFFEXPORT double nps_cloud_prior_score(
        const std::vector<double>& cloud,
        double x, double y, double z, double scale = 1.0);

//! The Fast-NPS network posterior as a MCMCSampler objective node.
/*! One GraphNode whose update() builds the configuration rows
    \f$[x,y,z,m,\varphi]\f$ from its linked input ports \f$x0..x_{3n-1}\f$
    — one scalar port per dye coordinate (MCMCSampler's parameter ports
    are scalar), three per dye, the angles seeded isotropic at
    \f$m=0,\varphi=0\f$ — evaluates the committed
    nps_network_log_likelihood() (or nps_network_chi2() in chi2 mode)
    and publishes the value on the "chi2" output port.
    set_output_is_log_likelihood() selects the reading: the default
    publishes \f$\chi^2\f$ (MCMCSampler's native objective currency),
    log-likelihood mode publishes the actual normalized \f$\log L\f$
    on the legacy-named "chi2" port. The sampler must then read that port
    with its own set_output_is_log_likelihood(true); it treats the value
    as \f$\log L\f$ and reports \f$-2\log L\f$ as its chi2 record.

    Because the node fixes the dye angles and links no angle ports, it
    can only sample a position-only posterior. Construction therefore
    rejects orientation-dependent likelihoods: direct FRET requires
    dep = 0 for both dyes of every active pair (\f$\kappa^2 = 2/3\f$,
    the fully depolarized dye-model-2 chemistry of Muschielok &
    Michaelis 2011), distance-convolved FRET requires an iso/iso pair
    (row 0), and transfer anisotropy requires \f$dep_1 dep_2 = 0\f$.
    Measurement dye indices must address the dye array. Violations
    raise IMP::ValueException at construction instead of silently
    conditioning the posterior on the frozen orientation.

    This is the whole Fast-NPS sampling objective without a Python
    std::function and without a per-move crossing: the ports link to the
    sampler's parameter ports, so a proposal lands here by reference and
    update() is pure C++. The dyes and measurements are copied at
    construction and never change.
    \throws IMP::ValueException at construction when n_dyes is not
        positive, a measurement references a dye outside the array, or
        an active observable depends on the frozen dye orientation. */
class IMPBFFEXPORT NPSNetworkObjective : public GraphNode {
    NPSNetworkDyes dyes_;
    NPSMeasurements measurements_;
    int n_dyes_;
    bool output_is_log_likelihood_ = false;

public:
    /*! \param[in] dyes per-dye metadata
        \param[in] measurements the active measurements
        \param[in] n_dyes number of dyes (input ports
                   \f$x0..x_{3n-1}\f$ the caller links)
        \throws IMP::ValueException when n_dyes is not positive. */
    NPSNetworkObjective(const NPSNetworkDyes& dyes,
                        const NPSMeasurements& measurements,
                        int n_dyes,
                        std::string name = "NPSNetworkObjective%1%");

    //! Publish normalized log L (true) or chi2 (false, the default) on "chi2".
    void set_output_is_log_likelihood(bool v) {
        output_is_log_likelihood_ = v;
    }
    bool get_output_is_log_likelihood() const {
        return output_is_log_likelihood_;
    }

    //! Build the config from the linked ports and evaluate.
    virtual void evaluate() override;
};

//! The cross-entropy of a sampled chain: the mean of minus the log posterior over its states.
/*!
    Computes
    \f[ H = -\frac{1}{N} \sum_{i=1}^{N} \left(-\tfrac{1}{2}\chi^2_i + \ln \pi_i\right) \f]
    over the \f$N\f$ states for which both \f$\chi^2_i\f$ and the log prior
    \f$\ln \pi_i\f$ are finite. States with a value that is not finite are
    left out. The two inputs are the records of a sampler, e.g. of
    #IMP::bff::MCMCSampler.

    \param[in] chi2 \f$\chi^2\f$ of each state (minus two times the log
               likelihood)
    \param[in] ln_prior log prior of each state, same length
    \return the cross-entropy \f$H\f$
    \throw ValueException when the two inputs differ in length or are empty, or no state is finite
*/
IMPBFFEXPORT double nps_cross_entropy(
        const std::vector<double>& chi2,
        const std::vector<double>& ln_prior);

//! The Monte Carlo standard error of the mean of each parameter of a sampled chain.
/*!
    For each column of the chain it computes
    \f[ \mathrm{MCSE} = s / \sqrt{N_{eff}} \f]
    with the standard deviation \f$s\f$ of the column (divisor \f$N - 1\f$)
    and the effective sample size \f$N_{eff}\f$ of its mean
    (#IMP::bff::mcse_mean, with the chain split in two halves).

    \param[in] chain the chain: one row per state, one column per parameter
    \return one standard error per parameter, in the unit of the parameter.
            NaN for a chain with fewer than 4 states.
    \throw ValueException when the chain is empty or its rows differ in length
*/
IMPBFFEXPORT std::vector<double> nps_mean_mcse(
        const std::vector<std::vector<double>>& chain);

//! Isotropic direct efficiency between two label positions.
/*!
    The model of the `bff_structural_direct` tracer: with
    \f$\eta_R=\log(R_{\rm iso}/1\,\text{\AA})\f$, the efficiency
    \f$1/(1+(r/R_{\rm iso})^6)\f$ evaluated in log space,
    \f$z=6(\log r-\eta_R)\f$, so it stays finite for any finite
    \f$\eta_R\f$. Separations beyond the 150 Angstrom compatibility cutoff
    give exactly 0; coincident positions give the isotropic limit 1.
    Unscorable input (non-finite coordinates, \f$\eta_R\f$ or separation)
    returns +infinity.

    \param[in] donor,acceptor the two positions, x/y/z
    \param[in] log_r_iso \f$\eta_R\f$
    \throws IMP::ValueException when a position does not have three
        coordinates.
*/
IMPBFFEXPORT double nps_isotropic_direct_efficiency(
        const std::vector<double>& donor, const std::vector<double>& acceptor,
        double log_r_iso);

//! The score of a measured FRET efficiency for two dye positions: minus the log of a normal density.
/*!
    Computes
    \f[ S = \frac{(E_{obs} - \hat E - b)^2}{2\sigma^2} + \ln\sigma
        + \tfrac{1}{2}\ln 2\pi, \quad
        \hat E = \frac{1}{1 + (r/R_{iso})^6} \f]
    with the distance \f$r\f$ between the two positions, the Forster radius
    \f$R_{iso} = \exp(\eta_R)\f$ Angstrom for \f$\kappa^2 = 2/3\f$
    (`log_r_iso` is \f$\eta_R\f$) and the offset \f$b\f$ of the efficiency.
    \f$\hat E\f$ is #IMP::bff::nps_isotropic_direct_efficiency: 0 for
    \f$r\f$ above 150 Angstrom, 1 for \f$r = 0\f$. A state that cannot be
    scored gives +infinity and no exception, so a sampler can reject it.

    \param[in] donor position of the donor dye, three coordinates, Angstrom
    \param[in] acceptor position of the acceptor dye, three coordinates,
               Angstrom
    \param[in] bias offset \f$b\f$ that is added to the model efficiency
    \param[in] log_r_iso natural log of the Forster radius in Angstrom
    \param[in] observed_efficiency the measured efficiency \f$E_{obs}\f$
    \param[in] sigma standard deviation \f$\sigma\f$ of the measured
               efficiency, larger than 0
    \return the score \f$S\f$. +infinity when a coordinate, `bias` or
            `log_r_iso` is not finite.
    \throw ValueException when a position has not three coordinates
    \throw ValueException when `observed_efficiency` is not finite, or `sigma` is not finite or not larger than 0
*/
IMPBFFEXPORT double nps_isotropic_direct_score(
        const std::vector<double>& donor, const std::vector<double>& acceptor,
        double bias, double log_r_iso, double observed_efficiency, double sigma);

IMPBFF_END_NAMESPACE

#endif  // IMPBFF_NPS_H
