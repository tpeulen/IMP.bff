/**
 * \file SequenceConservation.cpp
 * \brief Per-site evolutionary rates (Rate4Site's method) and ConSurf grades.
 *
 * Written from the published method and Rate4Site's documented behaviour;
 * see the header for the references. The JTT exchangeabilities and
 * frequencies are the published data of Jones, Taylor & Thornton (1992).
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/sequence/SequenceConservation.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <sstream>

IMPBFF_BEGIN_NAMESPACE

namespace {

const int kA = 20;
const double kInf = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------------
// JTT: Jones, Taylor & Thornton, CABIOS 8:275 (1992). Exchangeabilities as a
// lower triangle, row by row, and equilibrium frequencies, both in the order
// A R N D C Q E G H I L K M F P S T W Y V.
// ---------------------------------------------------------------------------
const char kJttOrder[] = "ARNDCQEGHILKMFPSTWYV";
const double kJttExchange[190] = {
    58,
    54, 45,
    81, 16, 528,
    56, 113, 34, 10,
    57, 310, 86, 49, 9,
    105, 29, 58, 767, 5, 323,
    179, 137, 81, 130, 59, 26, 119,
    27, 328, 391, 112, 69, 597, 26, 23,
    36, 22, 47, 11, 17, 9, 12, 6, 16,
    30, 38, 12, 7, 23, 72, 9, 6, 56, 229,
    35, 646, 263, 26, 7, 292, 181, 27, 45, 21, 14,
    54, 44, 30, 15, 31, 43, 18, 14, 33, 479, 388, 65,
    15, 5, 10, 4, 78, 4, 5, 5, 40, 89, 248, 4, 43,
    194, 74, 15, 15, 14, 164, 18, 24, 115, 10, 102, 21, 16, 17,
    378, 101, 503, 59, 223, 53, 30, 201, 73, 40, 59, 47, 29, 92, 285,
    475, 64, 232, 38, 42, 51, 32, 33, 46, 245, 25, 103, 226, 12, 118, 477,
    9, 126, 8, 4, 115, 18, 10, 55, 8, 9, 52, 10, 24, 53, 6, 35, 12,
    11, 20, 70, 46, 209, 24, 7, 8, 573, 32, 24, 8, 18, 536, 10, 63, 21, 71,
    298, 17, 16, 31, 62, 20, 45, 47, 11, 961, 180, 14, 323, 62, 23, 38, 112, 25, 16};
const double kJttFrequencies[20] = {
    0.076748, 0.051691, 0.042645, 0.051544, 0.019803, 0.040752, 0.061830,
    0.073152, 0.022944, 0.053761, 0.091904, 0.058676, 0.023826, 0.040126,
    0.050901, 0.068765, 0.058565, 0.014261, 0.032102, 0.066005};

// The other models ConSurf offers (ProtTest chooses among them), published
// data in the same order and layout as JTT. A R N D C Q E G H I L K M F P S T W Y V.
// WAG: Whelan & Goldman, Mol Biol Evol 18:691 (2001); PAML dat/wag.dat
const double kWagExchange[190] = {
    0.551571,
    0.509848, 0.635346,
    0.738998, 0.147304, 5.429420,
    1.027040, 0.528191, 0.265256, 0.0302949,
    0.908598, 3.035500, 1.543640, 0.616783, 0.0988179,
    1.582850, 0.439157, 0.947198, 6.174160, 0.021352, 5.469470,
    1.416720, 0.584665, 1.125560, 0.865584, 0.306674, 0.330052, 0.567717,
    0.316954, 2.137150, 3.956290, 0.930676, 0.248972, 4.294110, 0.570025, 0.249410,
    0.193335, 0.186979, 0.554236, 0.039437, 0.170135, 0.113917, 0.127395, 0.0304501, 0.138190,
    0.397915, 0.497671, 0.131528, 0.0848047, 0.384287, 0.869489, 0.154263, 0.0613037, 0.499462, 3.170970,
    0.906265, 5.351420, 3.012010, 0.479855, 0.0740339, 3.894900, 2.584430, 0.373558, 0.890432, 0.323832, 0.257555,
    0.893496, 0.683162, 0.198221, 0.103754, 0.390482, 1.545260, 0.315124, 0.174100, 0.404141, 4.257460, 4.854020, 0.934276,
    0.210494, 0.102711, 0.0961621, 0.0467304, 0.398020, 0.0999208, 0.0811339, 0.049931, 0.679371, 1.059470, 2.115170, 0.088836, 1.190630,
    1.438550, 0.679489, 0.195081, 0.423984, 0.109404, 0.933372, 0.682355, 0.243570, 0.696198, 0.0999288, 0.415844, 0.556896, 0.171329, 0.161444,
    3.370790, 1.224190, 3.974230, 1.071760, 1.407660, 1.028870, 0.704939, 1.341820, 0.740169, 0.319440, 0.344739, 0.967130, 0.493905, 0.545931, 1.613280,
    2.121110, 0.554413, 2.030060, 0.374866, 0.512984, 0.857928, 0.822765, 0.225833, 0.473307, 1.458160, 0.326622, 1.386980, 1.516120, 0.171903, 0.795384, 4.378020,
    0.113133, 1.163920, 0.0719167, 0.129767, 0.717070, 0.215737, 0.156557, 0.336983, 0.262569, 0.212483, 0.665309, 0.137505, 0.515706, 1.529640, 0.139405, 0.523742, 0.110864,
    0.240735, 0.381533, 1.086000, 0.325711, 0.543833, 0.227710, 0.196303, 0.103604, 3.873440, 0.420170, 0.398618, 0.133264, 0.428437, 6.454280, 0.216046, 0.786993, 0.291148, 2.485390,
    2.006010, 0.251849, 0.196246, 0.152335, 1.002140, 0.301281, 0.588731, 0.187247, 0.118358, 7.821300, 1.800340, 0.305434, 2.058450, 0.649892, 0.314887, 0.232739, 1.388230, 0.365369, 0.314730,
};
const double kWagFrequencies[20] = {
    0.0866279, 0.043972, 0.0390894, 0.0570451, 0.0193078, 0.0367281, 0.0580589, 0.0832518, 0.0244313, 0.048466,
    0.086209, 0.0620286, 0.0195027, 0.0384319, 0.0457631, 0.0695179, 0.0610127, 0.0143859, 0.0352742, 0.0708956};

// LG: Le & Gascuel, Mol Biol Evol 25:1307 (2008); PAML dat/lg.dat
const double kLgExchange[190] = {
    0.425093,
    0.276818, 0.751878,
    0.395144, 0.123954, 5.076149,
    2.489084, 0.534551, 0.528768, 0.062556,
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
    1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
    2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
    0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
    0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
    0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
    0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
    1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
    0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
    1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
    4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
    0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
    0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
    2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313,
};
const double kLgFrequencies[20] = {
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937, 0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040, 0.061197, 0.053287, 0.012066, 0.034155, 0.069147};

// Dayhoff: Dayhoff, Schwartz & Orcutt, Atlas of Protein Sequence and Structure 5 suppl. 3 (1978); PAML dat/dayhoff.dat
const double kDayhoffExchange[190] = {
    27,
    98, 32,
    120, 0, 905,
    36, 23, 0, 0,
    89, 246, 103, 134, 0,
    198, 1, 148, 1153, 0, 716,
    240, 9, 139, 125, 11, 28, 81,
    23, 240, 535, 86, 28, 606, 43, 10,
    65, 64, 77, 24, 44, 18, 61, 0, 7,
    41, 15, 34, 0, 0, 73, 11, 7, 44, 257,
    26, 464, 318, 71, 0, 153, 83, 27, 26, 46, 18,
    72, 90, 1, 0, 0, 114, 30, 17, 0, 336, 527, 243,
    18, 14, 14, 0, 0, 0, 0, 15, 48, 196, 157, 0, 92,
    250, 103, 42, 13, 19, 153, 51, 34, 94, 12, 32, 33, 17, 11,
    409, 154, 495, 95, 161, 56, 79, 234, 35, 24, 17, 96, 62, 46, 245,
    371, 26, 229, 66, 16, 53, 34, 30, 22, 192, 33, 136, 104, 13, 78, 550,
    0, 201, 23, 0, 0, 0, 0, 0, 27, 0, 46, 0, 0, 76, 0, 75, 0,
    24, 8, 95, 0, 96, 0, 22, 0, 127, 37, 28, 13, 0, 698, 0, 34, 42, 61,
    208, 24, 15, 18, 49, 35, 37, 54, 44, 889, 175, 10, 258, 12, 48, 30, 157, 0, 28,
};
const double kDayhoffFrequencies[20] = {
    0.087127, 0.040904, 0.040432, 0.046872, 0.033474, 0.038255, 0.049530, 0.088612, 0.033618, 0.036886,
    0.085357, 0.080482, 0.014753, 0.039772, 0.050680, 0.069577, 0.058542, 0.010494, 0.029916, 0.064718};

// mtREV24: Adachi & Hasegawa, J Mol Evol 42:459 (1996); PAML dat/mtREV24.dat
const double kMtRev24Exchange[190] = {
    23.18,
    26.95, 13.24,
    17.67, 1.90, 794.38,
    59.93, 103.33, 58.94, 1.90,
    1.90, 220.99, 173.56, 55.28, 75.24,
    9.77, 1.90, 63.05, 583.55, 1.90, 313.56,
    120.71, 23.03, 53.30, 56.77, 30.71, 6.75, 28.28,
    13.90, 165.23, 496.13, 113.99, 141.49, 582.40, 49.12, 1.90,
    96.49, 1.90, 27.10, 4.34, 62.73, 8.34, 3.31, 5.98, 12.26,
    25.46, 15.58, 15.16, 1.90, 25.65, 39.70, 1.90, 2.41, 11.49, 329.09,
    8.36, 141.40, 608.70, 2.31, 1.90, 465.58, 313.86, 22.73, 127.67, 19.57, 14.88,
    141.88, 1.90, 65.41, 1.90, 6.18, 47.37, 1.90, 1.90, 11.97, 517.98, 537.53, 91.37,
    6.37, 4.69, 15.20, 4.98, 70.80, 19.11, 2.67, 1.90, 48.16, 84.67, 216.06, 6.44, 90.82,
    54.31, 23.64, 73.31, 13.43, 31.26, 137.29, 12.83, 1.90, 60.97, 20.63, 40.10, 50.10, 18.84, 17.31,
    387.86, 6.04, 494.39, 69.02, 277.05, 54.11, 54.71, 125.93, 77.46, 47.70, 73.61, 105.79, 111.16, 64.29, 169.90,
    480.72, 2.08, 238.46, 28.01, 179.97, 94.93, 14.82, 11.17, 44.78, 368.43, 126.40, 136.33, 528.17, 33.85, 128.22, 597.21,
    1.90, 21.95, 10.68, 19.86, 33.60, 1.90, 1.90, 10.92, 7.08, 1.90, 32.44, 24.00, 21.71, 7.84, 4.21, 38.58, 9.99,
    6.48, 1.90, 191.36, 21.21, 254.77, 38.82, 13.12, 3.21, 670.14, 25.01, 44.15, 51.17, 39.96, 465.58, 16.21, 64.92, 38.73, 26.25,
    195.06, 7.64, 1.90, 1.90, 1.90, 19.00, 21.14, 2.53, 1.90, 1222.94, 91.67, 1.90, 387.54, 6.35, 8.23, 1.90, 204.54, 5.37, 1.90,
};
const double kMtRev24Frequencies[20] = {
    0.072, 0.019, 0.039, 0.019, 0.006, 0.025, 0.024, 0.056, 0.028, 0.088,
    0.169, 0.023, 0.054, 0.061, 0.054, 0.072, 0.086, 0.029, 0.033, 0.043};

// cpREV45: Adachi, Waddell, Martin & Hasegawa, J Mol Evol 50:348 (2000), with the
// three-digit frequencies of the publication
const double kCpRev45Exchange[190] = {
    105,
    227, 357,
    175, 43, 4435,
    669, 823, 538, 10,
    157, 1745, 768, 400, 10,
    499, 152, 1055, 3691, 10, 3122,
    665, 243, 653, 431, 303, 133, 379,
    66, 715, 1405, 331, 441, 1269, 162, 19,
    145, 136, 168, 10, 280, 92, 148, 40, 29,
    197, 203, 113, 10, 396, 286, 82, 20, 66, 1745,
    236, 4482, 2430, 412, 48, 3313, 2629, 263, 305, 345, 218,
    185, 125, 61, 47, 159, 202, 113, 21, 10, 1772, 1351, 193,
    68, 53, 97, 22, 726, 10, 145, 25, 127, 454, 1268, 72, 327,
    490, 87, 173, 170, 285, 323, 185, 28, 152, 117, 219, 302, 100, 43,
    2440, 385, 2085, 590, 2331, 396, 568, 691, 303, 216, 516, 868, 93, 487, 1202,
    1340, 314, 1393, 266, 576, 241, 369, 92, 32, 1040, 156, 918, 645, 148, 260, 2151,
    14, 230, 40, 18, 435, 53, 63, 82, 69, 42, 159, 10, 86, 468, 49, 73, 29,
    56, 323, 754, 281, 1466, 391, 142, 10, 1971, 89, 189, 247, 215, 2370, 97, 522, 71, 346,
    968, 92, 83, 75, 592, 54, 200, 91, 25, 4797, 865, 249, 475, 317, 122, 167, 760, 10, 119,
};
const double kCpRev45Frequencies[20] = {
    0.076, 0.062, 0.041, 0.037, 0.009, 0.038, 0.049, 0.084, 0.025, 0.081,
    0.101, 0.050, 0.022, 0.051, 0.043, 0.062, 0.054, 0.018, 0.031, 0.066};


//! A reversible amino-acid model in SequenceMSA's order, with P(t) from the
//! eigen-decomposition of its symmetrised rate matrix.
struct Model {
    double pi[kA];
    double lambda[kA];
    double left[kA * kA];   // left[i*20+k]
    double right[kA * kA];  // right[k*20+j]

    Model(const double* exchange, const double* frequencies) {
        const std::string ours = get_sequence_alphabet();
        int to_ours[kA];
        for (int i = 0; i < kA; ++i) {
            to_ours[i] = static_cast<int>(ours.find(kJttOrder[i]));
        }
        double s[kA][kA] = {{0}};
        int k = 0;
        for (int i = 1; i < kA; ++i) {
            for (int j = 0; j < i; ++j, ++k) {
                s[to_ours[i]][to_ours[j]] = s[to_ours[j]][to_ours[i]] = exchange[k];
            }
        }
        for (int i = 0; i < kA; ++i) pi[to_ours[i]] = frequencies[i];
        // Q = S pi, scaled to one expected substitution per unit time.
        double q[kA][kA];
        double scale = 0.0;
        for (int i = 0; i < kA; ++i) {
            double row = 0.0;
            for (int j = 0; j < kA; ++j) {
                q[i][j] = i == j ? 0.0 : s[i][j] * pi[j];
                row += q[i][j];
            }
            q[i][i] = -row;
            scale += pi[i] * row;
        }
        Eigen::MatrixXd m(kA, kA);
        for (int i = 0; i < kA; ++i) {
            for (int j = 0; j < kA; ++j) {
                m(i, j) = q[i][j] / scale * std::sqrt(pi[i] / pi[j]);
            }
        }
        m = 0.5 * (m + m.transpose()).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(m);
        for (int kk = 0; kk < kA; ++kk) {
            lambda[kk] = es.eigenvalues()(kk);
            for (int i = 0; i < kA; ++i) {
                left[i * kA + kk] = es.eigenvectors()(i, kk) / std::sqrt(pi[i]);
                right[kk * kA + i] = es.eigenvectors()(i, kk) * std::sqrt(pi[i]);
            }
        }
    }

    //! dP/dt, row-major, without clamping.
    void transition_derivative(double t, double* dp) const {
        double e[kA];
        for (int k = 0; k < kA; ++k) e[k] = lambda[k] * std::exp(lambda[k] * t);
        for (int i = 0; i < kA; ++i) {
            for (int j = 0; j < kA; ++j) {
                double v = 0.0;
                for (int k = 0; k < kA; ++k) v += left[i * kA + k] * e[k] * right[k * kA + j];
                dp[i * kA + j] = v;
            }
        }
    }

    //! P(t), row-major P[a*20+b] = P(b at the end | a at the start).
    void transition(double t, double* p) const {
        if (t <= 0.0) {
            for (int i = 0; i < kA * kA; ++i) p[i] = 0.0;
            for (int i = 0; i < kA; ++i) p[i * kA + i] = 1.0;
            return;
        }
        double e[kA];
        for (int k = 0; k < kA; ++k) e[k] = std::exp(lambda[k] * t);
        for (int i = 0; i < kA; ++i) {
            double li[kA];
            for (int k = 0; k < kA; ++k) li[k] = left[i * kA + k] * e[k];
            for (int j = 0; j < kA; ++j) {
                double v = 0.0;
                for (int k = 0; k < kA; ++k) v += li[k] * right[k * kA + j];
                if (v < 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                if (v == 0.0 && i != j) v = DBL_EPSILON;
                p[i * kA + j] = v;
            }
        }
    }
};

//! The model by its name (SequenceConservationOptions::model), built once.
const Model& substitution_model(const std::string& name) {
    static const Model jtt(kJttExchange, kJttFrequencies);
    static const Model wag(kWagExchange, kWagFrequencies);
    static const Model lg(kLgExchange, kLgFrequencies);
    static const Model dayhoff(kDayhoffExchange, kDayhoffFrequencies);
    static const Model mtrev24(kMtRev24Exchange, kMtRev24Frequencies);
    static const Model cprev45(kCpRev45Exchange, kCpRev45Frequencies);
    std::string n;
    for (char c : name) n += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (n == "jtt") return jtt;
    if (n == "wag") return wag;
    if (n == "lg") return lg;
    if (n == "dayhoff") return dayhoff;
    if (n == "mtrev" || n == "mtrev24") return mtrev24;
    if (n == "cprev" || n == "cprev45") return cprev45;
    IMP_THROW("Unknown substitution model '" << name
              << "' (jtt, wag, lg, dayhoff, mtrev24, cprev45)", ValueException);
}

// ---------------------------------------------------------------------------
// Discrete gamma (Yang 1994), category means, shape alpha, mean one.
// ---------------------------------------------------------------------------

//! ln Gamma(x), Lanczos' approximation (g = 5) with the six coefficients of
//! Press et al. 1992, sec. 6.1. The leading series constant 1.000000000190015
//! is taken as 1.0, the value it has at single precision: Rate4Site 3.0.0
//! evaluates it so, and its category boundaries (bisection to 1e-5 in
//! probability) can turn on the last bits.
double lanczos_log_gamma(double x) {
    const double coefficients[] = {76.18009172947146, -86.50532032941677, 24.01409824083091,
                                   -1.231739572450155, 0.1208650973866179e-2,
                                   -0.5395239384953e-5};
    const double sqrt_two_pi = 2.5066282746310005;
    double series = 1.0;
    for (int k = 0; k < 6; ++k) series += coefficients[k] / (x + (k + 1));
    const double shifted = x + 5.5;
    return (x + 0.5) * std::log(shifted) - shifted + std::log(sqrt_two_pi * series / x);
}

//! Regularised lower incomplete gamma P(a, x): the power series (DLMF 8.7.1)
//! below a + 1, one minus the continued fraction (DLMF 8.9.2, summed with
//! Steed's method) above. Stopped at a relative change of 3e-7 or after 100
//! terms: Rate4Site's discrete gamma, and through it its alpha optimum and
//! every rate, sit on this precision; a tighter P moves alpha in the seventh
//! digit and can move a category boundary by one bisection step (4e-4 in that
//! category's rate).
double gamma_p(double a, double x) {
    if (!(x > 0.0)) return 0.0;
    if (std::isinf(x)) return 1.0;
    const double precision = 3e-7;
    const int terms = 100;
    const double factor = std::exp(a * std::log(x) - x - lanczos_log_gamma(a));
    if (x < a + 1.0) {
        double term = 1.0 / a, series = term;
        for (int n = 1; n <= terms && !(n > 1 && term < precision * series); ++n) {
            term *= x / (a + n);
            series += term;
        }
        return factor * series;
    }
    double denominator = x + 1.0 - a, ratio = 1.0 / denominator;
    double change = ratio, fraction = ratio;
    for (int k = 1; k <= terms; ++k) {
        denominator += 2.0;
        ratio = 1.0 / (denominator - k * (k - a) * ratio);
        change *= denominator * ratio - 1.0;
        const double before = fraction;
        fraction += change;
        if (std::fabs(change) < precision * std::fabs(before)) break;
    }
    return 1.0 - factor * fraction;
}

std::vector<double> gamma_rates(double alpha, int k) {
    if (k <= 1) return std::vector<double>(1, 1.0);
    alpha = std::max(alpha, 0.05);
    // quantiles z_i of the standard gamma(alpha) at i/k, by bisection to
    // 1e-5 in probability over [0, 99999] from 5000 (Rate4Site's search)
    std::vector<double> z(static_cast<std::size_t>(k) + 1, 0.0);
    z[static_cast<std::size_t>(k)] = kInf;
    for (int i = 1; i < k; ++i) {
        const double target = static_cast<double>(i) / k;
        double lo = 0.0, hi = 99999.0, x = 5000.0;
        for (int it = 0; it < 200; ++it) {
            const double v = gamma_p(alpha, x);
            if (std::fabs(v - target) < 1e-5) break;
            if (v < target) lo = x; else hi = x;
            x = 0.5 * (lo + hi);
        }
        z[static_cast<std::size_t>(i)] = x;
    }
    std::vector<double> r(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        r[static_cast<std::size_t>(i)] =
                k * (gamma_p(alpha + 1.0, z[static_cast<std::size_t>(i) + 1]) -
                     gamma_p(alpha + 1.0, z[static_cast<std::size_t>(i)]));
    }
    return r;
}

// ---------------------------------------------------------------------------
// One-dimensional minimisation in a bracket (Brent 1973, chapter 5).
// ---------------------------------------------------------------------------

//! A point of the search: position, value and, where known, derivative.
struct Probe {
    double x = 0.0, value = 0.0, slope = 0.0;
};

//! The bracket and the three lowest points so far, lowest first.
class MinimumSearch {
public:
    MinimumSearch(double ax, double cx, const Probe& start, double tolerance)
        : lower(std::min(ax, cx)), upper(std::max(ax, cx)),
          best(start), second(start), third(start), tolerance_(tolerance) {}

    double lower, upper;
    Probe best, second, third;
    double step = 0.0;         //!< last step
    double step_before = 0.0;  //!< the one before; a side of the bracket after a section

    //! Smallest distance at which a new point says something new.
    double resolution() const { return tolerance_ * std::fabs(best.x) + 1e-10; }
    double towards_middle() const { return 0.5 * (lower + upper) - best.x; }
    bool converged() const {
        return std::fabs(towards_middle()) <= 2.0 * resolution() - 0.5 * (upper - lower);
    }
    //! Take an interpolated step; next to an end of the bracket the smallest one inwards.
    void interpolate(double to) {
        step = to;
        const double x = best.x + to, margin = 2.0 * resolution();
        if (x - lower < margin || upper - x < margin)
            step = towards_middle() >= 0.0 ? resolution() : -resolution();
    }
    //! Step over \p fraction of the side of the bracket that is chosen.
    void section(bool to_lower, double fraction) {
        step_before = (to_lower ? lower : upper) - best.x;
        step = fraction * step_before;
    }
    bool smallest_step() const { return std::fabs(step) < resolution(); }
    double next() const {
        if (!smallest_step()) return best.x + step;
        return best.x + (step >= 0.0 ? resolution() : -resolution());
    }
    //! Sort \p p in and tighten the bracket. A tie for third place counts if \p ties.
    void add(const Probe& p, bool ties) {
        const bool improved = p.value <= best.value;
        const Probe& inner = improved ? best : p;       // the bracket ends here now ...
        const bool below = improved ? p.x >= best.x : p.x < best.x;  // ... on this side
        (below ? lower : upper) = inner.x;
        if (improved) {
            third = second;
            second = best;
            best = p;
        } else if (p.value <= second.value || second.x == best.x) {
            third = second;
            second = p;
        } else if (p.value < third.value || (ties && p.value == third.value) ||
                   third.x == best.x || third.x == second.x) {
            third = p;
        }
    }

private:
    double tolerance_;
};

//! Minimum of \p f between \p ax and \p cx from \p bx, by parabolas through the
//! three lowest points and golden sections; stopping width tol |x| + 1e-10.
double brent_minimise(const std::function<double(double)>& f, double ax, double bx,
                      double cx, double tol, double* fmin) {
    const double golden = 0.3819660;  // as many digits as Rate4Site has
    Probe p;
    p.x = bx;
    p.value = f(bx);
    MinimumSearch s(ax, cx, p, tol);
    for (int i = 0; i < 100 && !s.converged(); ++i) {
        bool interpolated = false;
        if (std::fabs(s.step_before) > s.resolution()) {
            // the vertex of the parabola lies at best.x + up / down
            const double from_second = s.best.x - s.second.x, from_third = s.best.x - s.third.x;
            const double r = from_second * (s.best.value - s.third.value);
            const double q = from_third * (s.best.value - s.second.value);
            double up = from_third * q - from_second * r, down = 2.0 * (q - r);
            if (down > 0.0) up = -up;
            down = std::fabs(down);
            // inside the bracket, and less than half of the step before the last
            interpolated = std::fabs(up) < std::fabs(0.5 * down * s.step_before) &&
                           up > down * (s.lower - s.best.x) && up < down * (s.upper - s.best.x);
            s.step_before = s.step;
            if (interpolated) s.interpolate(up / down);
        }
        if (!interpolated) s.section(s.towards_middle() <= 0.0, golden);
        p.x = s.next();
        p.value = f(p.x);
        s.add(p, true);
    }
    if (fmin) *fmin = s.best.value;
    return s.best.x;
}

//! The same with first derivatives: secant steps to the zero of the derivative
//! from the two other points, kept inside the bracket and pointing downhill,
//! else half of the downhill side. \p f returns the value and writes the
//! derivative.
double brent_minimise_derivative(const std::function<double(double, double*)>& f, double ax,
                                 double bx, double cx, double tol) {
    Probe p;
    p.x = bx;
    p.value = f(bx, &p.slope);
    MinimumSearch s(ax, cx, p, tol);
    for (int i = 0; i < 100 && !s.converged(); ++i) {
        bool interpolated = false;
        if (std::fabs(s.step_before) > s.resolution()) {
            double shortest = kInf;
            const Probe* others[] = {&s.third, &s.second};
            for (const Probe* other : others) {
                if (other->slope == s.best.slope) continue;
                const double to = (other->x - s.best.x) * s.best.slope /
                                  (s.best.slope - other->slope);
                const double x = s.best.x + to;
                if (x > s.lower && x < s.upper && s.best.slope * to <= 0.0 &&
                    std::fabs(to) < std::fabs(shortest))
                    shortest = to;
            }
            interpolated = std::fabs(shortest) <= std::fabs(0.5 * s.step_before);
            s.step_before = s.step;
            if (interpolated) s.interpolate(shortest);
        }
        if (!interpolated) s.section(s.best.slope >= 0.0, 0.5);
        const bool smallest = s.smallest_step();
        p.x = s.next();
        p.value = f(p.x, &p.slope);
        if (smallest && p.value > s.best.value) break;  // uphill already at the smallest step
        s.add(p, false);
    }
    return s.best.x;
}

// ---------------------------------------------------------------------------
// Tree: nodes 0..n-1 are the sequences; the root is trifurcating.
// ---------------------------------------------------------------------------
struct Tree {
    int n_leaves = 0;
    int root = -1;
    std::vector<int> parent;
    std::vector<std::vector<int> > children;
    std::vector<double> length;  // branch to the parent
    std::vector<int> postorder;  // children before parents, root last

    int add_node() {
        parent.push_back(-1);
        children.push_back(std::vector<int>());
        length.push_back(0.0);
        return static_cast<int>(parent.size()) - 1;
    }
    void finish() {
        postorder.clear();
        std::vector<std::pair<int, bool> > stack(1, std::make_pair(root, false));
        while (!stack.empty()) {
            const std::pair<int, bool> top = stack.back();
            stack.pop_back();
            if (top.second) {
                postorder.push_back(top.first);
                continue;
            }
            stack.push_back(std::make_pair(top.first, true));
            const std::vector<int>& ch = children[static_cast<std::size_t>(top.first)];
            for (std::size_t k = ch.size(); k-- > 0;) stack.push_back(std::make_pair(ch[k], false));
        }
    }
    std::string newick(const std::vector<std::string>& names) const {
        std::ostringstream out;
        std::function<void(int)> write = [&](int node) {
            const std::vector<int>& ch = children[static_cast<std::size_t>(node)];
            if (ch.empty()) {
                out << names[static_cast<std::size_t>(node)];
            } else {
                out << "(";
                for (std::size_t k = 0; k < ch.size(); ++k) {
                    if (k) out << ",";
                    write(ch[k]);
                }
                out << ")";
            }
            if (node != root) {
                char buffer[64];
                std::snprintf(buffer, sizeof(buffer), ":%.6f", length[static_cast<std::size_t>(node)]);
                out << buffer;
            }
        };
        write(root);
        out << ";";
        return out.str();
    }
};

//! Neighbour joining with the Studier-Keppler criterion; ties to the first pair.
Tree neighbour_joining(const std::vector<double>& dist, int n) {
    Tree tree;
    tree.n_leaves = n;
    for (int i = 0; i < n; ++i) tree.add_node();
    tree.root = tree.add_node();
    const int cap = 2 * n + 2;
    std::vector<double> d(static_cast<std::size_t>(cap) * cap, 0.0);
    auto at = [&](int i, int j) -> double& { return d[static_cast<std::size_t>(i) * cap + j]; };
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) at(i, j) = dist[static_cast<std::size_t>(i) * n + j];
    }
    std::vector<int> active;
    for (int i = 0; i < n; ++i) active.push_back(i);
    const double floor = 1e-6;
    std::vector<int> joined_under(static_cast<std::size_t>(cap), -1);
    while (active.size() > 3) {
        const int m = static_cast<int>(active.size());
        std::vector<double> r(static_cast<std::size_t>(m), 0.0);
        for (int a = 0; a < m; ++a) {
            for (int b = 0; b < m; ++b) r[static_cast<std::size_t>(a)] += at(active[a], active[b]);
        }
        int bi = 0, bj = 1;
        double best = kInf;
        for (int a = 0; a < m; ++a) {
            for (int b = a + 1; b < m; ++b) {
                const double q = at(active[a], active[b]) -
                        (r[static_cast<std::size_t>(a)] + r[static_cast<std::size_t>(b)]) / (m - 2);
                if (q < best) { best = q; bi = a; bj = b; }
            }
        }
        const int i = active[bi], j = active[bj];
        const double dij = at(i, j);
        double li = 0.5 * dij + (r[static_cast<std::size_t>(bi)] - r[static_cast<std::size_t>(bj)]) / (2.0 * (m - 2));
        double lj = dij - li;
        const int u = tree.add_node();
        tree.children[static_cast<std::size_t>(u)] = {i, j};
        tree.parent[static_cast<std::size_t>(i)] = u;
        tree.parent[static_cast<std::size_t>(j)] = u;
        tree.length[static_cast<std::size_t>(i)] = std::max(li, floor);
        tree.length[static_cast<std::size_t>(j)] = std::max(lj, floor);
        for (int k : active) {
            if (k == i || k == j) continue;
            at(u, k) = at(k, u) = 0.5 * (at(i, k) + at(j, k) - dij);
        }
        std::vector<int> next;
        for (int k : active) if (k != i && k != j) next.push_back(k);
        next.push_back(u);
        active.swap(next);
    }
    // the last three hang from the root
    std::vector<double> r(active.size(), 0.0);
    for (std::size_t a = 0; a < active.size(); ++a) {
        for (std::size_t b = 0; b < active.size(); ++b) r[a] += at(active[a], active[b]);
    }
    std::vector<double> l(active.size(), floor);
    if (active.size() == 3) {
        l[0] = 0.5 * at(active[0], active[1]) + 0.5 * (r[0] - r[1]);
        l[1] = 0.5 * at(active[0], active[1]) + 0.5 * (r[1] - r[0]);
        l[2] = 0.5 * at(active[0], active[2]) + 0.5 * (r[2] - r[0]);
    } else if (active.size() == 2) {
        l[0] = l[1] = 0.5 * at(active[0], active[1]);
    }
    for (std::size_t a = 0; a < active.size(); ++a) {
        tree.children[static_cast<std::size_t>(tree.root)].push_back(active[a]);
        tree.parent[static_cast<std::size_t>(active[a])] = tree.root;
        tree.length[static_cast<std::size_t>(active[a])] = std::max(l[a], floor);
    }
    tree.finish();
    return tree;
}

//! A Newick tree over the alignment's names; missing lengths become 0.05.
Tree parse_newick(const std::string& text, const std::vector<std::string>& names) {
    Tree tree;
    const int n = static_cast<int>(names.size());
    tree.n_leaves = n;
    for (int i = 0; i < n; ++i) tree.add_node();
    std::map<std::string, int> by_name;
    for (int i = 0; i < n; ++i) by_name[names[static_cast<std::size_t>(i)]] = i;
    std::vector<char> used(static_cast<std::size_t>(n), 0);
    std::size_t pos = 0;
    auto skip = [&]() { while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos; };
    std::function<int()> subtree = [&]() -> int {
        skip();
        int node;
        if (pos < text.size() && text[pos] == '(') {
            ++pos;
            node = tree.add_node();
            while (true) {
                const int child = subtree();
                tree.children[static_cast<std::size_t>(node)].push_back(child);
                tree.parent[static_cast<std::size_t>(child)] = node;
                skip();
                if (pos < text.size() && text[pos] == ',') { ++pos; continue; }
                if (pos < text.size() && text[pos] == ')') { ++pos; break; }
                IMP_THROW("Newick: expected ',' or ')' at " << pos, ValueException);
            }
            // an internal label, if any, is ignored
            while (pos < text.size() && text[pos] != ':' && text[pos] != ',' && text[pos] != ')' &&
                   text[pos] != ';') ++pos;
        } else {
            std::string label;
            while (pos < text.size() && text[pos] != ':' && text[pos] != ',' && text[pos] != ')' &&
                   text[pos] != ';') label.push_back(text[pos++]);
            while (!label.empty() && std::isspace(static_cast<unsigned char>(label.back()))) label.pop_back();
            while (!label.empty() && std::isspace(static_cast<unsigned char>(label.front()))) label.erase(0, 1);
            const auto it = by_name.find(label);
            if (it == by_name.end()) IMP_THROW("Newick: unknown sequence '" << label << "'", ValueException);
            node = it->second;
            used[static_cast<std::size_t>(node)] = 1;
        }
        double length = 0.05;
        skip();
        if (pos < text.size() && text[pos] == ':') {
            ++pos;
            std::size_t used_chars = 0;
            length = std::stod(text.substr(pos), &used_chars);
            pos += used_chars;
        }
        tree.length[static_cast<std::size_t>(node)] = length;
        return node;
    };
    tree.root = subtree();
    for (int i = 0; i < n; ++i) {
        if (!used[static_cast<std::size_t>(i)]) {
            IMP_THROW("Newick: sequence '" << names[static_cast<std::size_t>(i)] << "' is not in the tree",
                      ValueException);
        }
    }
    tree.length[static_cast<std::size_t>(tree.root)] = 0.0;
    tree.finish();
    return tree;
}

// ---------------------------------------------------------------------------
// Likelihood over site patterns, scaled.
// ---------------------------------------------------------------------------
class Engine {
public:
    Engine(const SequenceMSA& msa, const Tree& tree, const Model& model)
        : model_(model), tree_(tree) {
        n_seq_ = msa.get_n_sequences();
        const int n_col = msa.get_n_columns();
        std::map<std::string, int> index;
        pattern_of_column_.resize(static_cast<std::size_t>(n_col));
        for (int c = 0; c < n_col; ++c) {
            std::string key(static_cast<std::size_t>(n_seq_), '\0');
            for (int m = 0; m < n_seq_; ++m) key[static_cast<std::size_t>(m)] = static_cast<char>(msa.get_state(m, c));
            const auto it = index.find(key);
            if (it == index.end()) {
                const int p = static_cast<int>(counts_.size());
                index[key] = p;
                counts_.push_back(1.0);
                for (int m = 0; m < n_seq_; ++m) states_.push_back(msa.get_state(m, c));
                pattern_of_column_[static_cast<std::size_t>(c)] = p;
            } else {
                counts_[static_cast<std::size_t>(it->second)] += 1.0;
                pattern_of_column_[static_cast<std::size_t>(c)] = it->second;
            }
        }
        n_pat_ = static_cast<int>(counts_.size());
    }

    Tree& tree() { return tree_; }
    const Tree& tree() const { return tree_; }
    int n_patterns() const { return n_pat_; }
    int pattern_of_column(int c) const { return pattern_of_column_[static_cast<std::size_t>(c)]; }

    //! log L_c(pattern) for every category rate, row-major n_pat x K.
    std::vector<double> category_log_likelihoods(const std::vector<double>& rates) const {
        const int k = static_cast<int>(rates.size());
        std::vector<double> out(static_cast<std::size_t>(n_pat_) * k);
        for (int c = 0; c < k; ++c) {
            const std::vector<double> p = branch_matrices(rates[static_cast<std::size_t>(c)]);
            std::vector<double> msg, ls;
            up_pass(p, &msg, &ls, nullptr, nullptr);
            for (int s = 0; s < n_pat_; ++s) out[static_cast<std::size_t>(s) * k + c] = root_log_likelihood(msg, ls, s);
        }
        return out;
    }

    //! Total log-likelihood under equally weighted categories.
    double log_likelihood(const std::vector<double>& rates,
                          std::vector<double>* site = nullptr) const {
        const int k = static_cast<int>(rates.size());
        const std::vector<double> lc = category_log_likelihoods(rates);
        double total = 0.0;
        if (site) site->assign(static_cast<std::size_t>(n_pat_), 0.0);
        for (int s = 0; s < n_pat_; ++s) {
            double mx = -kInf;
            for (int c = 0; c < k; ++c) mx = std::max(mx, lc[static_cast<std::size_t>(s) * k + c]);
            double sum = 0.0;
            for (int c = 0; c < k; ++c) sum += std::exp(lc[static_cast<std::size_t>(s) * k + c] - mx);
            const double l = mx + std::log(sum / k);
            if (site) (*site)[static_cast<std::size_t>(s)] = l;
            total += counts_[static_cast<std::size_t>(s)] * l;
        }
        return total;
    }

    //! Expected transition counts per branch, category and (parent, child)
    //! state pair: row-major nodes x K x 20 x 20.
    std::vector<double> expected_counts(const std::vector<double>& rates,
                                        const std::vector<double>& site_ll) const {
        const int k = static_cast<int>(rates.size());
        const int n_nodes = static_cast<int>(tree_.parent.size());
        std::vector<double> counts(static_cast<std::size_t>(n_nodes) * k * kA * kA, 0.0);
        for (int c = 0; c < k; ++c) {
            const std::vector<double> p = branch_matrices(rates[static_cast<std::size_t>(c)]);
            std::vector<double> msg, ls_msg, up, ls_up;
            up_pass(p, &msg, &ls_msg, &up, &ls_up);
            std::vector<double> out, ls_out;
            down_pass(p, msg, ls_msg, &out, &ls_out);
            for (int node = 0; node < n_nodes; ++node) {
                if (node == tree_.root) continue;
                const double* pm = &p[static_cast<std::size_t>(node) * kA * kA];
                double* acc = &counts[(static_cast<std::size_t>(node) * k + c) * kA * kA];
                for (int s = 0; s < n_pat_; ++s) {
                    const double* o = &out[(static_cast<std::size_t>(node) * n_pat_ + s) * kA];
                    const double w = counts_[static_cast<std::size_t>(s)] *
                            std::exp(ls_out[static_cast<std::size_t>(node) * n_pat_ + s] +
                                     up_scale(node, s, ls_up) - site_ll[static_cast<std::size_t>(s)]) / k;
                    if (w == 0.0) continue;
                    if (node < n_seq_) {
                        const int x = states_[static_cast<std::size_t>(s) * n_seq_ + node];
                        if (x > 0) {
                            const int a = x - 1;
                            for (int b = 0; b < kA; ++b) acc[b * kA + a] += w * o[b] * pm[b * kA + a];
                        } else {
                            for (int b = 0; b < kA; ++b) {
                                for (int a = 0; a < kA; ++a) acc[b * kA + a] += w * o[b] * pm[b * kA + a];
                            }
                        }
                    } else {
                        const double* u = &up[(static_cast<std::size_t>(node) * n_pat_ + s) * kA];
                        for (int b = 0; b < kA; ++b) {
                            const double ob = w * o[b];
                            for (int a = 0; a < kA; ++a) acc[b * kA + a] += ob * pm[b * kA + a] * u[a];
                        }
                    }
                }
            }
        }
        return counts;
    }

    const Model& model() const { return model_; }

private:
    //! P(t r) for every branch, nodes x 400.
    std::vector<double> branch_matrices(double rate) const {
        const int n_nodes = static_cast<int>(tree_.parent.size());
        std::vector<double> p(static_cast<std::size_t>(n_nodes) * kA * kA, 0.0);
        for (int node = 0; node < n_nodes; ++node) {
            if (node == tree_.root) continue;
            model_.transition(tree_.length[static_cast<std::size_t>(node)] * rate,
                              &p[static_cast<std::size_t>(node) * kA * kA]);
        }
        return p;
    }

    double up_scale(int node, int s, const std::vector<double>& ls_up) const {
        return node < n_seq_ ? 0.0 : ls_up[static_cast<std::size_t>(node) * n_pat_ + s];
    }

    //! Messages to the parent, M_node(b) = sum_a P(b -> a) U_node(a), and
    //! (optionally) the conditional likelihoods U of internal nodes; each
    //! scaled to a maximum of one with the log scale kept.
    void up_pass(const std::vector<double>& p, std::vector<double>* msg,
                 std::vector<double>* ls_msg, std::vector<double>* up_out,
                 std::vector<double>* ls_up_out) const {
        const int n_nodes = static_cast<int>(tree_.parent.size());
        msg->assign(static_cast<std::size_t>(n_nodes) * n_pat_ * kA, 0.0);
        ls_msg->assign(static_cast<std::size_t>(n_nodes) * n_pat_, 0.0);
        std::vector<double> up_local, ls_local;
        std::vector<double>& up = up_out ? *up_out : up_local;
        std::vector<double>& ls_up = ls_up_out ? *ls_up_out : ls_local;
        up.assign(static_cast<std::size_t>(n_nodes) * n_pat_ * kA, 0.0);
        ls_up.assign(static_cast<std::size_t>(n_nodes) * n_pat_, 0.0);
        for (int node : tree_.postorder) {
            if (node < n_seq_) {
                if (node == tree_.root) continue;
                const double* pm = &p[static_cast<std::size_t>(node) * kA * kA];
                for (int s = 0; s < n_pat_; ++s) {
                    double* m = &(*msg)[(static_cast<std::size_t>(node) * n_pat_ + s) * kA];
                    const int x = states_[static_cast<std::size_t>(s) * n_seq_ + node];
                    if (x > 0) {
                        for (int b = 0; b < kA; ++b) m[b] = pm[b * kA + x - 1];
                    } else {
                        for (int b = 0; b < kA; ++b) m[b] = 1.0;
                    }
                }
                continue;
            }
            const std::vector<int>& ch = tree_.children[static_cast<std::size_t>(node)];
            for (int s = 0; s < n_pat_; ++s) {
                double* u = &up[(static_cast<std::size_t>(node) * n_pat_ + s) * kA];
                double ls = 0.0;
                for (int b = 0; b < kA; ++b) u[b] = 1.0;
                for (int child : ch) {
                    const double* m = &(*msg)[(static_cast<std::size_t>(child) * n_pat_ + s) * kA];
                    for (int b = 0; b < kA; ++b) u[b] *= m[b];
                    ls += (*ls_msg)[static_cast<std::size_t>(child) * n_pat_ + s];
                }
                double mx = 0.0;
                for (int b = 0; b < kA; ++b) mx = std::max(mx, u[b]);
                if (mx > 0.0) {
                    for (int b = 0; b < kA; ++b) u[b] /= mx;
                    ls += std::log(mx);
                }
                ls_up[static_cast<std::size_t>(node) * n_pat_ + s] = ls;
                if (node == tree_.root) continue;
                const double* pm = &p[static_cast<std::size_t>(node) * kA * kA];
                double* m = &(*msg)[(static_cast<std::size_t>(node) * n_pat_ + s) * kA];
                for (int b = 0; b < kA; ++b) {
                    double v = 0.0;
                    for (int a = 0; a < kA; ++a) v += pm[b * kA + a] * u[a];
                    m[b] = v;
                }
                (*ls_msg)[static_cast<std::size_t>(node) * n_pat_ + s] = ls;
            }
        }
    }

    double root_log_likelihood(const std::vector<double>& msg, const std::vector<double>& ls_msg,
                               int s) const {
        double v[kA];
        for (int b = 0; b < kA; ++b) v[b] = model_.pi[b];
        double ls = 0.0;
        for (int child : tree_.children[static_cast<std::size_t>(tree_.root)]) {
            const double* m = &msg[(static_cast<std::size_t>(child) * n_pat_ + s) * kA];
            for (int b = 0; b < kA; ++b) v[b] *= m[b];
            ls += ls_msg[static_cast<std::size_t>(child) * n_pat_ + s];
        }
        double sum = 0.0;
        for (int b = 0; b < kA; ++b) sum += v[b];
        return std::log(sum) + ls;
    }

    //! Outside likelihoods O_node(b): the data outside the node's subtree
    //! with its parent in state b (the root's pi included), scaled.
    void down_pass(const std::vector<double>& p, const std::vector<double>& msg,
                   const std::vector<double>& ls_msg, std::vector<double>* out,
                   std::vector<double>* ls_out) const {
        const int n_nodes = static_cast<int>(tree_.parent.size());
        out->assign(static_cast<std::size_t>(n_nodes) * n_pat_ * kA, 0.0);
        ls_out->assign(static_cast<std::size_t>(n_nodes) * n_pat_, 0.0);
        for (std::size_t k = tree_.postorder.size(); k-- > 0;) {
            const int f = tree_.postorder[k];
            const std::vector<int>& ch = tree_.children[static_cast<std::size_t>(f)];
            if (ch.empty()) continue;
            for (int s = 0; s < n_pat_; ++s) {
                // the part that does not depend on which child: data above f
                double above[kA];
                double ls_above = 0.0;
                if (f == tree_.root) {
                    for (int b = 0; b < kA; ++b) above[b] = model_.pi[b];
                } else {
                    const double* o = &(*out)[(static_cast<std::size_t>(f) * n_pat_ + s) * kA];
                    const double* pm = &p[static_cast<std::size_t>(f) * kA * kA];
                    for (int b = 0; b < kA; ++b) {
                        double v = 0.0;
                        for (int y = 0; y < kA; ++y) v += o[y] * pm[y * kA + b];
                        above[b] = v;
                    }
                    ls_above = (*ls_out)[static_cast<std::size_t>(f) * n_pat_ + s];
                }
                for (int child : ch) {
                    double* o = &(*out)[(static_cast<std::size_t>(child) * n_pat_ + s) * kA];
                    double ls = ls_above;
                    for (int b = 0; b < kA; ++b) o[b] = above[b];
                    for (int sib : ch) {
                        if (sib == child) continue;
                        const double* m = &msg[(static_cast<std::size_t>(sib) * n_pat_ + s) * kA];
                        for (int b = 0; b < kA; ++b) o[b] *= m[b];
                        ls += ls_msg[static_cast<std::size_t>(sib) * n_pat_ + s];
                    }
                    double mx = 0.0;
                    for (int b = 0; b < kA; ++b) mx = std::max(mx, o[b]);
                    if (mx > 0.0) {
                        for (int b = 0; b < kA; ++b) o[b] /= mx;
                        ls += std::log(mx);
                    }
                    (*ls_out)[static_cast<std::size_t>(child) * n_pat_ + s] = ls;
                }
            }
        }
    }

    const Model& model_;
    Tree tree_;
    int n_seq_ = 0, n_pat_ = 0;
    std::vector<int> states_;       // n_pat x n_seq
    std::vector<double> counts_;    // columns per pattern
    std::vector<int> pattern_of_column_;
};

//! Pairwise ML distances under the model without gamma; Jukes-Cantor start.
std::vector<double> ml_distances(const SequenceMSA& msa, const Model& model) {
    const int n = msa.get_n_sequences();
    const int n_col = msa.get_n_columns();
    std::vector<double> d(static_cast<std::size_t>(n) * n, 0.0);
    const int n_pairs = n * (n - 1) / 2;
#pragma omp parallel for schedule(dynamic)
    for (int pair = 0; pair < n_pairs; ++pair) {
        int i = 0, rest = pair;
        while (rest >= n - 1 - i) { rest -= n - 1 - i; ++i; }
        const int j = i + 1 + rest;
        double nxy[kA * kA] = {0};
        int compared = 0, mismatch = 0;
        for (int c = 0; c < n_col; ++c) {
            const int x = msa.get_state(i, c), y = msa.get_state(j, c);
            if (x > 0 && y > 0) {
                ++compared;
                mismatch += x != y;
                nxy[(x - 1) * kA + (y - 1)] += 1.0;
            }
        }
        const double pdiff = compared ? static_cast<double>(mismatch) / compared : 1.0;
        const double arg = 1.0 - 20.0 * pdiff / 19.0;
        double start = arg > 0.0 ? -19.0 / 20.0 * std::log(arg) : 15.0;
        if (!std::isfinite(start)) start = 1.0;
        if (start <= 0.0) start = 1e-6;
        double lo = 1e-7, hi = 5.0;
        if (start > hi) { hi = 15.0; start = 5.0; }
        auto negll = [&](double t, double* grad) {
            double pm[kA * kA], dpm[kA * kA];
            model.transition(t, pm);
            model.transition_derivative(t, dpm);
            double ll = 0.0, dll = 0.0;
            for (int k = 0; k < kA * kA; ++k) {
                if (nxy[k] > 0.0) {
                    ll += nxy[k] * std::log(pm[k]);
                    dll += nxy[k] * dpm[k] / pm[k];
                }
            }
            *grad = -dll;
            return -ll;
        };
        double value = start;
        if (compared > 0) {
            value = brent_minimise_derivative(negll, lo, std::min(std::max(start, lo), hi), hi, 0.01);
        }
        d[static_cast<std::size_t>(i) * n + j] = d[static_cast<std::size_t>(j) * n + i] = value;
    }
    return d;
}

//! One expectation-maximisation run over the branch lengths.
double branch_lengths_em(Engine& engine, const std::vector<double>& rates, int max_iter,
                         double epsilon, double tolerance) {
    Tree& tree = engine.tree();
    const int k = static_cast<int>(rates.size());
    const int n_nodes = static_cast<int>(tree.parent.size());
    double previous = -kInf;
    std::vector<double> saved = tree.length;
    for (int iter = 0; iter < max_iter; ++iter) {
        std::vector<double> site;
        const double ll = engine.log_likelihood(rates, &site);
        if (ll < previous + epsilon) {
            if (ll < previous) {
                tree.length = saved;
                return previous;
            }
            return ll;
        }
        saved = tree.length;
        previous = ll;
        const std::vector<double> counts = engine.expected_counts(rates, site);
        for (int node = 0; node < n_nodes; ++node) {
            if (node == tree.root) continue;
            const double* n_abc = &counts[static_cast<std::size_t>(node) * k * kA * kA];
            auto objective = [&](double t, double* grad) {
                double pm[kA * kA], dpm[kA * kA];
                double value = 0.0, slope = 0.0;
                for (int c = 0; c < k; ++c) {
                    const double r = rates[static_cast<std::size_t>(c)];
                    engine.model().transition(t * r, pm);
                    engine.model().transition_derivative(t * r, dpm);
                    const double* nn = n_abc + static_cast<std::size_t>(c) * kA * kA;
                    for (int q = 0; q < kA * kA; ++q) {
                        if (nn[q] > 0.0) {
                            if (pm[q] < 1e-10) {
                                value += nn[q] * std::log(1e-10);
                            } else {
                                value += nn[q] * std::log(pm[q]);
                                slope += nn[q] * r * dpm[q] / pm[q];
                            }
                        }
                    }
                }
                *grad = -slope;
                return -value;
            };
            const double start = std::min(std::max(tree.length[static_cast<std::size_t>(node)], 1e-7), 10.0);
            tree.length[static_cast<std::size_t>(node)] =
                    brent_minimise_derivative(objective, 1e-7, start, 10.0, tolerance);
        }
    }
    const double ll = engine.log_likelihood(rates);
    if (ll < previous) {
        tree.length = saved;
        return previous;
    }
    return ll;
}

//! Brent over the gamma shape on a fixed tree; returns the log-likelihood.
double optimise_alpha(const Engine& engine, int k, double start, double* alpha) {
    auto negll = [&](double a) {
        return -engine.log_likelihood(gamma_rates(std::max(a, 0.05), k));
    };
    double fmin = 0.0;
    const double best = brent_minimise(negll, 0.0, start, 5.0, 0.1, &fmin);
    *alpha = std::max(best, 0.05);
    return -fmin;
}

std::string format_g(double v, int width) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%*.4g", width, v);
    return buffer;
}

}  // namespace

// ---------------------------------------------------------------------------

SequenceConservationOptions SequenceConservationOptions::rate4site() {
    SequenceConservationOptions o;
    o.n_categories = 16;
    o.n_posterior_categories = 16;
    o.branch_lengths = "gamma";
    o.max_rounds = 2;
    o.rate_inference = "bayes";
    return o;
}

class SequenceConservationBuilder {
public:
    static SequenceConservation run(const SequenceMSA& msa, const SequenceConservationOptions& o) {
        const int n = msa.get_n_sequences();
        if (n < 3) IMP_THROW("compute_sequence_conservation: needs at least three sequences",
                             ValueException);
        if (o.n_categories < 1 || o.n_categories > 50 || o.n_posterior_categories < 1 ||
            o.n_posterior_categories > 50) {
            IMP_THROW("compute_sequence_conservation: categories must be 1..50", ValueException);
        }
        if (o.branch_lengths != "gamma" && o.branch_lengths != "homogeneous" &&
            o.branch_lengths != "none") {
            IMP_THROW("compute_sequence_conservation: branch_lengths is gamma, homogeneous or none",
                      ValueException);
        }
        if (o.rate_inference != "bayes" && o.rate_inference != "ml") {
            IMP_THROW("compute_sequence_conservation: rate_inference is bayes or ml", ValueException);
        }
        const Model& model = substitution_model(o.model);
        Tree tree = o.tree.empty() ? neighbour_joining(ml_distances(msa, model), n)
                                   : parse_newick(o.tree, msa.get_names());
        Engine engine(msa, tree, model);

        // the shape and the branch lengths, on every column
        double alpha = o.alpha > 0.0 ? std::max(o.alpha, 0.05) : 1.0;
        double ll = 0.0;
        const bool estimate = !(o.alpha > 0.0);
        if (o.branch_lengths == "gamma") {
            if (estimate) {
                double previous = -kInf;
                for (int round = 0; round < std::max(o.max_rounds, 1); ++round) {
                    ll = optimise_alpha(engine, o.n_categories, 1.5, &alpha);
                    if (ll < previous + 0.1) break;
                    const double after = branch_lengths_em(engine, gamma_rates(alpha, o.n_categories),
                                                           5, 0.1, 0.001);
                    const bool small = after < ll + 0.1;
                    ll = after;
                    if (small) break;
                    previous = ll;
                }
            } else {
                ll = branch_lengths_em(engine, gamma_rates(alpha, o.n_categories), 5, 0.1, 0.1);
            }
        } else if (o.branch_lengths == "homogeneous") {
            ll = branch_lengths_em(engine, std::vector<double>(1, 1.0), 5, 0.1, 0.1);
            if (estimate) ll = optimise_alpha(engine, o.n_categories, 1.0, &alpha);
            else ll = engine.log_likelihood(gamma_rates(alpha, o.n_categories));
        } else {
            if (estimate) ll = optimise_alpha(engine, o.n_categories, 1.0, &alpha);
            else ll = engine.log_likelihood(gamma_rates(alpha, o.n_categories));
        }

        SequenceConservation out;
        out.n_seq_ = n;
        out.n_categories_ = o.n_categories;
        out.alpha_ = alpha;
        out.log_likelihood_ = ll;
        out.tree_ = engine.tree().newick(msa.get_names());
        out.bayes_ = o.rate_inference == "bayes";
        const std::string alphabet = get_sequence_alphabet();
        const int ref = msa.get_reference();
        for (int c = 0; c < msa.get_n_columns(); ++c) {
            const int x = msa.get_state(ref, c);
            if (x <= 0) continue;
            out.column_.push_back(c);
            out.residues_.push_back(alphabet[static_cast<std::size_t>(x - 1)]);
            out.n_data_.push_back(get_n_with_data(msa, c));
        }
        const int np = static_cast<int>(out.column_.size());
        if (np < 2) IMP_THROW("compute_sequence_conservation: the reference has fewer than two residues",
                              ValueException);

        std::vector<double> rate(static_cast<std::size_t>(np)), lo(rate), hi(rate), sd(rate);
        if (out.bayes_) {
            const int kp = o.n_posterior_categories;
            const std::vector<double> r = gamma_rates(alpha, kp);
            const std::vector<double> lc = engine.category_log_likelihoods(r);
            for (int i = 0; i < np; ++i) {
                const int s = engine.pattern_of_column(out.column_[static_cast<std::size_t>(i)]);
                double mx = -kInf;
                for (int c = 0; c < kp; ++c) mx = std::max(mx, lc[static_cast<std::size_t>(s) * kp + c]);
                std::vector<double> post(static_cast<std::size_t>(kp));
                double z = 0.0;
                for (int c = 0; c < kp; ++c) {
                    post[static_cast<std::size_t>(c)] = std::exp(lc[static_cast<std::size_t>(s) * kp + c] - mx);
                    z += post[static_cast<std::size_t>(c)];
                }
                double mean = 0.0, second = 0.0;
                for (int c = 0; c < kp; ++c) {
                    post[static_cast<std::size_t>(c)] /= z;
                    mean += post[static_cast<std::size_t>(c)] * r[static_cast<std::size_t>(c)];
                    second += post[static_cast<std::size_t>(c)] * r[static_cast<std::size_t>(c)] *
                              r[static_cast<std::size_t>(c)];
                }
                double var = second - mean * mean;
                if (var < 0.0 && var >= -1e-4) var = 0.0;
                // the 25-75 % interval of the discrete posterior, no interpolation:
                // the category before the one crossing 25 %, and the one crossing 75 %
                double cdf = 0.0;
                int kl = -1, ku = -1;
                for (int c = 0; c < kp; ++c) {
                    cdf += post[static_cast<std::size_t>(c)];
                    if (kl < 0 && cdf > 0.25) kl = c;
                    if (kl >= 0 && ku < 0 && cdf > 0.75) { ku = c; break; }
                }
                if (kl < 0) kl = kp - 1;
                if (ku < 0) ku = kp - 1;
                rate[static_cast<std::size_t>(i)] = mean;
                sd[static_cast<std::size_t>(i)] = std::sqrt(var);
                lo[static_cast<std::size_t>(i)] = kl == 0 ? 0.0 : r[static_cast<std::size_t>(kl - 1)];
                hi[static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(ku)];
            }
        } else {
            // Maximum-likelihood rate per site, homogeneous, every branch
            // scaled by the rate, over [1e-5, 20]. All sites share one pass
            // per rate on a log grid (121 points, 11 % apart); each site's
            // optimum is then refined by the parabola through its best grid
            // point and its neighbours, in log rate.
            const int n_grid = 121;
            const double lmin = std::log(1e-5), lmax = std::log(20.0);
            std::vector<double> grid(static_cast<std::size_t>(n_grid));
            std::vector<double> table(static_cast<std::size_t>(n_grid) * engine.n_patterns());
            for (int g = 0; g < n_grid; ++g) {
                grid[static_cast<std::size_t>(g)] = lmin + (lmax - lmin) * g / (n_grid - 1);
                const std::vector<double> lc = engine.category_log_likelihoods(
                        std::vector<double>(1, std::exp(grid[static_cast<std::size_t>(g)])));
                std::copy(lc.begin(), lc.end(), table.begin() + static_cast<std::ptrdiff_t>(g) * engine.n_patterns());
            }
            for (int i = 0; i < np; ++i) {
                const int s = engine.pattern_of_column(out.column_[static_cast<std::size_t>(i)]);
                auto at = [&](int g) { return table[static_cast<std::size_t>(g) * engine.n_patterns() + s]; };
                int best = 0;
                for (int g = 1; g < n_grid; ++g) if (at(g) > at(best)) best = g;
                double x = grid[static_cast<std::size_t>(best)];
                if (best > 0 && best < n_grid - 1) {
                    const double f0 = at(best - 1), f1 = at(best), f2 = at(best + 1);
                    const double denom = f0 - 2.0 * f1 + f2;
                    if (denom < 0.0) x += 0.5 * (f0 - f2) / denom * (grid[1] - grid[0]);
                }
                rate[static_cast<std::size_t>(i)] = lo[static_cast<std::size_t>(i)] =
                        hi[static_cast<std::size_t>(i)] = std::exp(x);
                sd[static_cast<std::size_t>(i)] = 0.0;
            }
        }
        out.raw_ = rate;
        double sum = 0.0, sum2 = 0.0;
        for (double v : rate) { sum += v; sum2 += v * v; }
        double mean = sum / np;
        double sdev = std::sqrt((sum2 - sum * sum / np) / (np - 1));
        if (std::fabs(mean) < 1e-9) mean = 0.0;
        if (std::fabs(sdev - 1.0) < 1e-9) sdev = 1.0;
        if (!(sdev > 0.0)) IMP_THROW("compute_sequence_conservation: every rate is the same",
                                     ValueException);
        out.mean_ = mean;
        out.sd_ = sdev;
        for (int i = 0; i < np; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            out.score_.push_back((rate[k] - mean) / sdev);
            out.lower_.push_back((lo[k] - mean) / sdev);
            out.upper_.push_back((hi[k] - mean) / sdev);
            out.std_.push_back(sd[k] / sdev);
        }
        return out;
    }
};

SequenceConservation compute_sequence_conservation(const SequenceMSA& msa,
                                                   const SequenceConservationOptions& options) {
    return SequenceConservationBuilder::run(msa, options);
}

std::string SequenceConservation::get_rate4site_table() const {
    std::ostringstream out;
    char buffer[256];
    if (bayes_) {
        out << "#Rates were calculated using the expectation of the posterior rate distribution\n"
            << "#Prior distribution is Gamma with " << n_categories_ << " discrete categories\n\n"
            << "#SEQ: the amino acid in the reference sequence in one letter code.\n"
            << "#SCORE: The conservation scores. lower value = higher conservation.\n"
            << "#QQ-INTERVAL: the confidence interval for the rate estimates. The default interval is 25-75 percentiles\n"
            << "#STD: the standard deviation of the posterior rate distribution.\n"
            << "#MSA DATA: The number of aligned sequences having an amino acid (non-gapped) from the overall number of sequences at each position.\n\n"
            << "#POS SEQ  SCORE    QQ-INTERVAL     STD      MSA DATA\n";
        std::snprintf(buffer, sizeof(buffer), "#The alpha parameter %g\n", alpha_);
        out << buffer << "#The likelihood of the data given alpha and the tree is: \n";
        std::snprintf(buffer, sizeof(buffer), "#LL=%g\n", log_likelihood_);
        out << buffer;
        for (int i = 0; i < get_n_positions(); ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            std::snprintf(buffer, sizeof(buffer), "%5d %5c %s   [%s,%s] %s %4d/%d\n", i + 1,
                          residues_[k], format_g(score_[k], 7).c_str(),
                          format_g(lower_[k], 6).c_str(), format_g(upper_[k], 6).c_str(),
                          format_g(std_[k], 7).c_str(), n_data_[k], n_seq_);
            out << buffer;
        }
    } else {
        out << "#Rates were calculated using Maximim Likelihood\n"
            << "#The likelihood of the data given the tree is: \n";
        std::snprintf(buffer, sizeof(buffer), "#LL=%g\n", log_likelihood_);
        out << buffer
            << "#SEQ: the amino acid in the reference sequence in one letter code.\n"
            << "#SCORE: The conservation scores. lower value = higher conservation.\n"
            << "#MSA DATA: The number of aligned sequences having an amino acid (non-gapped) from the overall number of sequences at each position.\n\n"
            << "#POS SEQ  SCORE     MSA DATA\n";
        for (int i = 0; i < get_n_positions(); ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            std::snprintf(buffer, sizeof(buffer), "%5d %5c %s %4d/%d\n", i + 1, residues_[k],
                          format_g(score_[k], 7).c_str(), n_data_[k], n_seq_);
            out << buffer;
        }
    }
    out << "#Average = 0\n#Standard Deviation = 1\n";
    return out.str();
}

std::vector<int> get_consurf_grades(const std::vector<double>& scores,
                                    const std::vector<double>& lower,
                                    const std::vector<double>& upper,
                                    const std::vector<int>& n_data) {
    const std::size_t n = scores.size();
    if (lower.size() != n || upper.size() != n || n_data.size() != n) {
        IMP_THROW("get_consurf_grades: one bound pair and count per score", ValueException);
    }
    std::vector<int> out(4 * n, 0);
    if (n == 0) return out;
    // Nine equal bins from the lowest (most conserved) score m up to -m; a
    // value at or above -m is in the last bin, one below m in the first.
    const double m = *std::min_element(scores.begin(), scores.end());
    const double unit = m < 0.0 ? -m / 4.5 : m;
    auto bin = [&](double x) {
        for (int i = 0; i < 9; ++i) {
            if (x < m + i * unit) return i == 0 ? 0 : i - 1;
            if (x < m + (i + 1) * unit) return i;
        }
        return 8;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const int b = bin(scores[i]);
        const int bl = bin(lower[i]);
        const int bu = bin(upper[i]);
        out[4 * i] = 9 - b;
        out[4 * i + 1] = 9 - bl;
        out[4 * i + 2] = 9 - bu;
        out[4 * i + 3] = (bu - bl > 3 || n_data[i] <= 5) ? 1 : 0;
    }
    return out;
}

std::vector<int> get_consurf_grades(const SequenceConservation& conservation) {
    return get_consurf_grades(conservation.get_scores(), conservation.get_lower(),
                              conservation.get_upper(), conservation.get_n_data());
}

IMPBFF_END_NAMESPACE
