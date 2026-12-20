#include "discamb/Scattering/HansenCoppens_SF_Engine4.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <vector>

#include "discamb/BasicChemistry/periodic_table.h"
#include "discamb/BasicUtilities/Timer.h"
#include "discamb/BasicUtilities/on_error.h"
#include "discamb/BasicUtilities/string_utilities.h"
#include "discamb/HC_Model/HC_WfnData.h"
#include "discamb/MathUtilities/SphConverter.h"
#include "discamb/MathUtilities/math_utilities.h"
#include "discamb/Scattering/NGaussianFormFactorsTable.h"
#include "discamb/Scattering/SlaterTypeOrbitalScattering.h"
#include "discamb/Scattering/scattering_utilities.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifdef SYCL
#include <algorithm>
#include <array>
#include <ctime>
#include <iostream>
#include <map>
#include <numeric>
#include <sycl/sycl.hpp>
#include <tuple>
#include <type_traits>
#include <utility>

#include "sycl/access/access.hpp"
#include "sycl/accessor.hpp"
#include "sycl/atomic_ref.hpp"
#include "sycl/buffer.hpp"
#include "sycl/memory_enums.hpp"

#endif

using namespace std;

namespace discamb {

#ifdef SYCL
template <int l>
inline REAL gFunction_sycl_impl(const int n, REAL const h, REAL const Z) {
    const REAL K =
        (REAL)(2.0 * REAL(M_PI)) * h;  // K and Z symbols like in Coppens book

    const REAL K_pow2 = K * K;
    const REAL K_pow3 = K_pow2 * K;
    const REAL K_pow4 = K_pow2 * K_pow2;
    const REAL K_pow5 = K_pow2 * K_pow3;
    const REAL K_pow6 = K_pow4 * K_pow2;
    const REAL K_pow7 = K_pow6 * K;
    const REAL K_pow8 = K_pow4 * K_pow4;
    const REAL K_pow9 = K_pow8 * K;

    const REAL Z_pow2 = Z * Z;
    const REAL Z_pow3 = Z_pow2 * Z;
    const REAL Z_pow4 = Z_pow2 * Z_pow2;
    const REAL Z_pow5 = Z_pow2 * Z_pow3;
    const REAL Z_pow6 = Z_pow4 * Z_pow2;
    const REAL Z_pow7 = Z_pow6 * Z;
    const REAL Z_pow8 = Z_pow4 * Z_pow4;
    const REAL Z_pow9 = Z_pow8 * Z;

    const REAL d = K_pow2 + Z_pow2;

    const REAL d_inv = (REAL)1.0 / d;
    const REAL d_inv_pow2 = d_inv * d_inv;
    const REAL d_inv_pow4 = d_inv_pow2 * d_inv_pow2;
    const REAL d_inv_pow8 = d_inv_pow4 * d_inv_pow4;
    const REAL d_inv_pow3 = d_inv_pow2 * d_inv;
    const REAL d_inv_pow5 = d_inv_pow4 * d_inv;
    const REAL d_inv_pow6 = d_inv_pow4 * d_inv_pow2;
    const REAL d_inv_pow7 = d_inv_pow6 * d_inv;
    const REAL d_inv_pow9 = d_inv_pow8 * d_inv;
    const REAL d_inv_pow10 = d_inv_pow4 * d_inv_pow6;

    REAL value = (REAL)0;
    assert(l >= 0 && l <= 4);

    if (l == 0) {
        assert(n >= 2 && n <= 10);
        if (n == 2)
            value = 2 * Z * d_inv_pow2;
        else if (n == 3)
            value = 2 * (3 * Z_pow2 - K_pow2) * d_inv_pow3;
        else if (n == 4)
            value = 24 * Z * (Z_pow2 - K_pow2) * d_inv_pow4;
        else if (n == 5)
            value = 24 * (5 * Z_pow4 - 10 * K_pow2 * Z_pow2 + K_pow4) *
                    d_inv_pow5;  // poprawionywspolczynnk!
        else if (n == 6)
            value = 240 * Z * (K_pow2 - 3 * Z_pow2) * (3 * K_pow2 - Z_pow2) *
                    d_inv_pow6;
        else if (n == 7)
            value = 720 *
                    (7 * Z_pow6 - 35 * K_pow2 * Z_pow4 + 21 * K_pow4 * Z_pow2 -
                     K_pow6) *
                    d_inv_pow7;
        else if (n == 8)
            value = 40320 *
                    (Z_pow7 - 7 * K_pow2 * Z_pow5 + 7 * K_pow4 * Z_pow3 -
                     K_pow6 * Z) *
                    d_inv_pow8;
        else if (n == 9)
            value = (362880 * Z_pow8 - 3386880 * K_pow2 * Z_pow6 +
                     5080320 * K_pow4 * Z_pow4 - 1451520 * K_pow6 * Z_pow2 +
                     40320 * K_pow8) *
                    d_inv_pow9;
        else if (n == 10)
            value = (3628800 * Z_pow9 - 43545600 * K_pow2 * Z_pow7 +
                     91445760 * K_pow4 * Z_pow5 - 43545600 * K_pow6 * Z_pow3 +
                     3628800 * K_pow8 * Z) *
                    d_inv_pow10;
    }

    if (l == 1) {
        assert(n >= 3 && n <= 10);
        if (n == 3)
            value = 8 * K * Z * d_inv_pow3;
        else if (n == 4)
            value = 8 * K * (5 * Z_pow2 - K_pow2) * d_inv_pow4;
        else if (n == 5)
            value = 48 * K * Z * (5 * Z_pow2 - 3 * K_pow2) * d_inv_pow5;
        else if (n == 6)
            value = 48 * K * (35 * Z_pow4 - 42 * K_pow2 * Z_pow2 + 3 * K_pow4) *
                    d_inv_pow6;
        else if (n == 7)
            value = 1920 * K * Z *
                    (7 * Z_pow4 - 14 * K_pow2 * Z_pow2 + 3 * K_pow4) *
                    d_inv_pow7;
        else if (n == 8)
            value = 5760 * K *
                    (21 * Z_pow6 - 63 * K_pow2 * Z_pow4 + 27 * K_pow4 * Z_pow2 -
                     K_pow6) *
                    d_inv_pow8;
        else if (n == 9)
            value = (1209600 * K * Z_pow7 - 5080320 * K_pow3 * Z_pow5 +
                     3628800 * K_pow5 * Z_pow3 - 403200 * K_pow7 * Z) *
                    d_inv_pow9;
        else if (n == 10)
            value = (13305600 * K * Z_pow8 - 74511360 * K_pow3 * Z_pow6 +
                     79833600 * K_pow5 * Z_pow4 - 17740800 * K_pow7 * Z_pow2 +
                     403200 * K_pow9) *
                    d_inv_pow10;
    }

    if (l == 2) {
        assert(n >= 4 && n <= 10);
        if (n == 4)
            value = 48 * K_pow2 * Z * d_inv_pow4;
        else if (n == 5)
            value = 48 * K_pow2 * (7 * Z_pow2 - K_pow2) * d_inv_pow5;
        else if (n == 6)
            value = 384 * K_pow2 * Z * (7 * Z_pow2 - 3 * K_pow2) * d_inv_pow6;
        else if (n == 7)
            value = 1152 * K_pow2 *
                    (21 * Z_pow4 - 18 * K_pow2 * Z_pow2 + K_pow4) * d_inv_pow7;
        else if (n == 8)
            value = 11520 * K_pow2 * Z *
                    (21 * Z_pow4 - 30 * K_pow2 * Z_pow2 + 5 * K_pow4) *
                    d_inv_pow8;
        else if (n == 9)
            value = (2661120 * K_pow2 * Z_pow6 - 5702400 * K_pow4 * Z_pow4 +
                     1900800 * K_pow6 * Z_pow2 - 57600 * K_pow8) *
                    d_inv_pow9;
        else if (n == 10)
            value = (31933440 * K_pow2 * Z_pow7 - 95800320 * K_pow4 * Z_pow5 +
                     53222400 * K_pow6 * Z_pow3 - 4838400 * K_pow8 * Z) *
                    d_inv_pow10;
    }
    if (l == 3) {
        assert(n >= 5 && n <= 10);
        if (n == 5)
            value = (384 * K_pow3 * Z) * d_inv_pow5;
        else if (n == 6)
            value = (3456 * K_pow3 * Z_pow2 - 384 * K_pow5) * d_inv_pow6;
        else if (n == 7)
            value = (34560 * K_pow3 * Z_pow3 - 11520 * K_pow5 * Z) * d_inv_pow7;
        else if (n == 8)
            value = (380160 * K_pow3 * Z_pow4 - 253440 * K_pow5 * Z_pow2 +
                     11520 * K_pow7) *
                    d_inv_pow8;
        else if (n == 9)
            value = (4561920 * K_pow3 * Z_pow5 - 5068800 * K_pow5 * Z_pow3 +
                     691200 * K_pow7 * Z) *
                    d_inv_pow9;
        else if (n == 10)
            value = (59304960 * K_pow3 * Z_pow6 - 98841600 * K_pow5 * Z_pow4 +
                     26956800 * K_pow7 * Z_pow2 - 691200 * K_pow9) *
                    d_inv_pow10;
    }
    if (l == 4) {
        assert(n >= 6 && n <= 10);
        if (n == 6)
            value = (3840 * K_pow4 * Z) * d_inv_pow6;
        else if (n == 7)
            value = (42240 * K_pow4 * Z_pow2 - 3840 * K_pow6) * d_inv_pow7;
        else if (n == 8)
            value =
                (506880 * K_pow4 * Z_pow3 - 138240 * K_pow6 * Z) * d_inv_pow8;
        else if (n == 9)
            value = (6589440 * K_pow4 * Z_pow4 - 3594240 * K_pow6 * Z_pow2 +
                     138240 * K_pow8) *
                    d_inv_pow9;
        else if (n == 10)
            value = (92252160 * K_pow4 * Z_pow5 - 83865600 * K_pow6 * Z_pow3 +
                     9676800 * K_pow8 * Z) *
                    d_inv_pow10;
    }

    return value;
}

inline REAL gFunction_sycl(int l, const int n, REAL const h, REAL const Z) {
    if (l == 0) return gFunction_sycl_impl<0>(n, h, Z);
    if (l == 1) return gFunction_sycl_impl<1>(n, h, Z);
    if (l == 2) return gFunction_sycl_impl<2>(n, h, Z);
    if (l == 3) return gFunction_sycl_impl<3>(n, h, Z);
    if (l == 4) return gFunction_sycl_impl<4>(n, h, Z);
    return 0.0;
}

double polynomialSycl(const sycl::vec<REAL, 3> &v,  // noralized 3D vector,
                      int l, int m) {
    REAL x = v[0];
    REAL y = v[1];
    REAL z = v[2];
    switch (l) {
        case 0:
            return 1.0;
        case 1:
            if (m == -1)
                return y;
            else {
                if (m == 0)
                    return z;
                else
                    return x;
            }
            return 0;
        case 2:
            switch (m) {
                case -2:
                    return x * y;
                case -1:
                    return y * z;
                case 0:
                    return 3 * z * z - 1;
                case 1:
                    return x * z;
                case 2:
                    return x * x - y * y;
                default:
                    return 0;
            }
        case 3:
            switch (m) {
                case -3:
                    return (3 * x * x - y * y) * y;
                case -2:
                    return x * y * z;
                case -1:
                    return y * (5 * z * z - 1);
                case 0:
                    return z * (5 * z * z - 3);
                case 1:
                    return x * (5 * z * z - 1);
                case 2:
                    return (x * x - y * y) * z;
                case 3:
                    return (x * x - 3 * y * y) * x;
                default:
                    return 0;
            }
        case 4:
            switch (m) {
                case -4:
                    return x * y * (x * x - y * y);
                case -3:
                    return (3 * x * x - y * y) * y * z;
                case -2:
                    return x * y * (7 * z * z - 1);
                case -1:
                    return y * z * (7 * z * z - 3);
                case 0:
                    return z * z * (35 * z * z - 30) + 3;
                case 1:
                    return x * z * (7 * z * z - 3);
                case 2:
                    return (x * x - y * y) * (7 * z * z - 1);
                case 3:
                    return (x * x - 3 * y * y) * x * z;
                case 4:
                    return x * x * (x * x - 3 * y * y) -
                           y * y * (3 * x * x - y * y);
                default:
                    return 0;
            }
        default:
            return 0;
    }  // maxL>0
    return 0.0;
}

double densityNormalizedSycl(const sycl::vec<REAL, 3> &normalizedVector3D,
                             int l, int m) {
    return real_spherical_harmonics::densityNormalizationMultipliers[l][l + m] *
           polynomialSycl(normalizedVector3D, l, m);
}

#endif

HansenCoppens_SF_Engine4::HansenCoppens_SF_Engine4() { mUseIAM = false; }

HansenCoppens_SF_Engine4::~HansenCoppens_SF_Engine4() {}

void HansenCoppens_SF_Engine4::setSettings(
    const sf_engine_data_types::Engine4Settings &settings) {
    mSettings = settings;
}

inline void HansenCoppens_SF_Engine4::add_contribution_to_occupancy_derivative(
    REAL &occupancy_derivative, const complex<REAL> &dTarget_dF,
    const complex<REAL> &atomic_f_divided_by_occupancy) {
    occupancy_derivative += (dTarget_dF * atomic_f_divided_by_occupancy).real();
}

inline void HansenCoppens_SF_Engine4::add_contribution_to_position_derivatives(
    Vector3<REAL> &position_derivatives, const complex<REAL> dTarget_dF,
    const complex<REAL> &atomic_f, const Vector3<REAL> &h) {
    static const complex<REAL> two_pi_i =
        REAL(2 * REAL(M_PI)) * complex<REAL>(0, 1);
    complex<REAL> df_dparam;

    for (int k = 0; k < 3; k++) {
        df_dparam = two_pi_i * h[k] * atomic_f;
        position_derivatives[k] += (dTarget_dF * df_dparam).real();
    }
}

inline void HansenCoppens_SF_Engine4::add_contribution_to_adp_derivatives(
    std::vector<std::complex<REAL>> &adp_derivatives,
    const std::complex<REAL> &dTarget_dF, const std::complex<REAL> &atomic_f,
    const Vector3<REAL> &h) {
    complex<REAL> df_dparam;
    REAL hVectorLength = sqrt(h * h);

    if (adp_derivatives.size() == 1) {
        df_dparam = -hVectorLength * hVectorLength * atomic_f;
        adp_derivatives[0] += dTarget_dF * df_dparam;

    } else {
        for (int k = 0; k < 3; k++) {
            df_dparam = -h[k] * h[k] * atomic_f;
            adp_derivatives[k] += dTarget_dF * df_dparam;
        }

        // U_12
        df_dparam = -2 * h[0] * h[1] * atomic_f;
        adp_derivatives[3] += dTarget_dF * df_dparam;

        // U_13
        df_dparam = -2 * h[0] * h[2] * atomic_f;
        adp_derivatives[4] += dTarget_dF * df_dparam;

        // U_23
        df_dparam = -2 * h[1] * h[2] * atomic_f;
        adp_derivatives[5] += dTarget_dF * df_dparam;
    }
}

inline void HansenCoppens_SF_Engine4::process_adp_derivatives(
    std::complex<REAL> *pre_derivatives, const std::complex<REAL> &atomic_f,
    const Vector3<REAL> &h, REAL h_length, int n_adp_components) {
    if (n_adp_components == 1) {
        pre_derivatives[0] -= h_length * h_length * atomic_f;
        return;
    }

    pre_derivatives[0] -= h[0] * h[0] * atomic_f;
    pre_derivatives[1] -= h[1] * h[1] * atomic_f;
    pre_derivatives[2] -= h[2] * h[2] * atomic_f;
    pre_derivatives[3] -= 2 * h[0] * h[1] * atomic_f;
    pre_derivatives[4] -= 2 * h[0] * h[2] * atomic_f;
    pre_derivatives[5] -= 2 * h[1] * h[2] * atomic_f;
}

std::complex<double> HansenCoppens_SF_Engine4::calculateDeformationValence(
    const std::vector<std::vector<REAL>>
        &p_lm,  // coefficients for multipolar terms (with wavefunction
                // normalization of spherical harmonics)
    const std::vector<REAL> &g_functions_and_slater_normalization,
    // const Matrix3<REAL>& local_coordinates_system,
    int max_l, std::vector<std::vector<double>> &sphericalHarmonics) {
    if (max_l < 0) return 0;

    switch (max_l) {
        case 0:
            return combine_multipolar_terms<0>(
                p_lm, g_functions_and_slater_normalization, sphericalHarmonics);
        case 1:
            return combine_multipolar_terms<1>(
                p_lm, g_functions_and_slater_normalization, sphericalHarmonics);
        case 2:
            return combine_multipolar_terms<2>(
                p_lm, g_functions_and_slater_normalization, sphericalHarmonics);
        case 3:
            return combine_multipolar_terms<3>(
                p_lm, g_functions_and_slater_normalization, sphericalHarmonics);
        case 4:
            return combine_multipolar_terms<4>(
                p_lm, g_functions_and_slater_normalization, sphericalHarmonics);
        default:
            return 0;
    }
}

std::complex<REAL> HansenCoppens_SF_Engine4::calculateDeformationValence(
    const std::vector<std::vector<REAL>> &p_lm,
    const std::vector<REAL> &g_functions_and_slater_normalization,
    const Matrix3<REAL> &local_coordinates_system,
    const Vector3<REAL> &normalized_h_vector, int max_l,
    std::vector<std::vector<double>> &sphericalHarmonicBuffer) {
    if (max_l < 0) return 0;

    const Matrix3<REAL> &lcs = local_coordinates_system;
    const REAL x = (lcs(0, 0) * normalized_h_vector(0) +
                    lcs(1, 0) * normalized_h_vector(1) +
                    lcs(2, 0) * normalized_h_vector(2));  // hRotated[0];
    const REAL y = (lcs(0, 1) * normalized_h_vector(0) +
                    lcs(1, 1) * normalized_h_vector(1) +
                    lcs(2, 1) * normalized_h_vector(2));  // hRotated[1];
    const REAL z = (lcs(0, 2) * normalized_h_vector(0) +
                    lcs(1, 2) * normalized_h_vector(1) +
                    lcs(2, 2) * normalized_h_vector(2));  // hRotated[2];

    Vector3d h(x, y, z);

    switch (max_l) {
        case 0:
            real_spherical_harmonics::getDensityNormalized<0>(
                h, sphericalHarmonicBuffer);
            return combine_multipolar_terms<0>(
                p_lm,
                g_functions_and_slater_normalization,
                sphericalHarmonicBuffer);
        case 1:
            real_spherical_harmonics::getDensityNormalized<1>(
                h, sphericalHarmonicBuffer);
            return combine_multipolar_terms<1>(
                p_lm,
                g_functions_and_slater_normalization,
                sphericalHarmonicBuffer);
        case 2:
            real_spherical_harmonics::getDensityNormalized<2>(
                h, sphericalHarmonicBuffer);
            return combine_multipolar_terms<2>(
                p_lm,
                g_functions_and_slater_normalization,
                sphericalHarmonicBuffer);
        case 3:
            real_spherical_harmonics::getDensityNormalized<3>(
                h, sphericalHarmonicBuffer);
            return combine_multipolar_terms<3>(
                p_lm,
                g_functions_and_slater_normalization,
                sphericalHarmonicBuffer);
        case 4:
            real_spherical_harmonics::getDensityNormalized<4>(
                h, sphericalHarmonicBuffer);
            return combine_multipolar_terms<4>(
                p_lm,
                g_functions_and_slater_normalization,
                sphericalHarmonicBuffer);
        default:
            return 0;
    }
}

void HansenCoppens_SF_Engine4::pre_hkl_loop_sf_calc(
    const std::vector<sf_engine_data_types::HC_WfnParam> &wfn_parameters,
    const std::vector<sf_engine_data_types::HC_TypeParam> &type_parameters,
    const std::vector<int> &atom_to_wfn_map,
    const std::vector<int> &atom_to_type_map, std::vector<int> &type_2_wfn_type,
    std::vector<std::vector<REAL>> &def_val_slater_normalization,
    std::vector<int> &typeMaxL) {
    int nWfnTypes = wfn_parameters.size();
    int nTypes = type_parameters.size();
    int nAtoms = atom_to_wfn_map.size();
    int i, j, nL;

    if (mUseIAM) {
        typeMaxL.assign(nTypes, -1);
        return;
    }

    type_2_wfn_type.resize(nTypes);
    for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
        int atomWfnIdx = atom_to_wfn_map[atomIdx];
        int atomTypeIdx = atom_to_type_map[atomIdx];
        type_2_wfn_type[atomTypeIdx] = atomWfnIdx;
    }

    def_val_slater_normalization.resize(nWfnTypes);

    for (i = 0; i < nWfnTypes; i++) {
        nL = wfn_parameters[i].def_valence_pow.size();
        def_val_slater_normalization[i].resize(nL);
        for (j = 0; j < nL; j++)
            def_val_slater_normalization[i][j] =
                sto_atomic_wfn::stoDensityNormalizationFactor(
                    wfn_parameters[i].def_valence_pow[j],
                    wfn_parameters[i].def_valence_exp);
    }

    typeMaxL.resize(nTypes);
    int maxL_FromPlm;

    for (i = 0; i < nTypes; i++) {
        maxL_FromPlm = -1;
        for (int l = 0; l < type_parameters[i].p_lm.size(); l++) {
            for (j = 0; j < 2 * l + 1; j++)
                if (type_parameters[i].p_lm[l][j] != 0.0) maxL_FromPlm = int(l);
        }

        typeMaxL[i] = std::min(
            4,
            int(wfn_parameters[type_2_wfn_type[i]].def_valence_pow.size()) - 1);
        typeMaxL[i] = std::min(typeMaxL[i], maxL_FromPlm);
    }
}

void HansenCoppens_SF_Engine4::calculateSF_IAM(
    const UnitCell &unitCell, const std::vector<std::string> &atomicType,
    const std::vector<std::complex<REAL>> &atomTypeAnomalousScattering,
    const std::vector<int> &atom_to_type_map,
    const std::vector<Vector3<REAL>> &atomicPositions,
    const std::vector<std::vector<REAL>> &atomic_displacement_parameters,
    const std::vector<REAL> &atomic_occupancy,
    const std::vector<std::complex<REAL>> &anomalous_dispersion,
    const std::vector<REAL> &atomic_multiplicity_factor,
    const std::vector<sf_engine_data_types::SymmetryOperation>
        &symmetryOperations,
    bool centrosymmetric, const Vector3<REAL> &inversionTranslation,
    const std::vector<Vector3<REAL>> &hVectors,
    const std::vector<Vector3i> &hkl_indices,
    std::vector<std::complex<REAL>> &f,
    std::vector<TargetFunctionAtomicParamDerivatives> &dTarget_dparam,
    const std::vector<std::complex<REAL>> &dTarget_df,
    const std::vector<bool> &include_atom_contribution, int nThreads) {
    mUseIAM = true;
    mIamAtomType = atomicType;
    mAtomToIamTypeMap = atom_to_type_map;

    vector<sf_engine_data_types::HC_WfnParam> wfnParams(atomicType.size());
    vector<sf_engine_data_types::HC_TypeParam> typeParams(1);
    vector<int> atomToWfnMap = atom_to_type_map;
    vector<int> atomToTypeMap(atomicPositions.size(), 0);
    Matrix3d idenity;
    idenity.setToIdentity();
    vector<Matrix3d> localCoordinateSystems(atomicPositions.size(), idenity);

    int iamTypeIdx, nIamTypes = atomicType.size();

    mIamFormFactors.resize(nIamTypes);

    for (iamTypeIdx = 0; iamTypeIdx < nIamTypes; iamTypeIdx++) {
        wfnParams[iamTypeIdx].anomalous_scattering =
            atomTypeAnomalousScattering[iamTypeIdx];
        if (n_gaussian_form_factors_table::hasFormFactor(
                mIamAtomType[iamTypeIdx]))
            mIamFormFactors[iamTypeIdx] =
                n_gaussian_form_factors_table::getFormFactor(
                    mIamAtomType[iamTypeIdx]);
        else
            on_error::throwException(string("request for Gaussian type atomic "
                                            "form factor parameter for "
                                            "unknown atom type: ") +
                                         mIamAtomType[iamTypeIdx],
                                     __FILE__,
                                     __LINE__);
    }

    DerivativesSelector derivativesSwitch;
    calculateSF(unitCell,
                wfnParams,
                typeParams,
                atomToWfnMap,
                atomToTypeMap,
                atomicPositions,
                atomic_displacement_parameters,
                atomic_occupancy,
                anomalous_dispersion,
                atomic_multiplicity_factor,
                localCoordinateSystems,
                symmetryOperations,
                centrosymmetric,
                inversionTranslation,
                hVectors,
                hkl_indices,
                f,
                dTarget_dparam,
                dTarget_df,
                include_atom_contribution,
                nThreads,
                derivativesSwitch);
}

void HansenCoppens_SF_Engine4::pre_atom_loop_sf_calc(
    // in:
    const std::vector<sf_engine_data_types::HC_WfnParam> &wfnParams,
    const std::vector<sf_engine_data_types::HC_TypeParam> &typeParams,
    const std::vector<sf_engine_data_types::SymmetryOperation> &symOps,
    const std::vector<int> &type_2_wfn,
    const std::vector<std::vector<REAL>> &def_val_slater_normalization,
    const Vector3<REAL> &hVector, REAL hVectorLength,
    // out:
    vector<REAL> &wfn_spherical_core_sf, vector<REAL> &wfn_spherical_valence_sf,
    vector<vector<REAL>> &g_functions_and_slater_norm,
    vector<Vector3<REAL>> &rotated_h,
    vector<Vector3<REAL>> &rotated_normalized_h,
    std::vector<REAL> &translation_factor,
    std::vector<std::vector<REAL>> &adp_multipliers) {
    for (int symmOpIdx = 0; symmOpIdx < symOps.size(); symmOpIdx++) {
        translation_factor[symmOpIdx] = hVector * symOps[symmOpIdx].translation;
        rotated_h[symmOpIdx] = hVector * symOps[symmOpIdx].rotation;
        rotated_normalized_h[symmOpIdx] = rotated_h[symmOpIdx] / hVectorLength;

        // sets mAdpMultipliers
        Vector3<REAL> &h = rotated_h[symmOpIdx];
        REAL *adpMultipliers = &adp_multipliers[symmOpIdx][0];

        adpMultipliers[0] = h.x * h.x;
        adpMultipliers[1] = h.y * h.y;
        adpMultipliers[2] = h.z * h.z;
        adpMultipliers[3] = 2.0 * h.x * h.y;
        adpMultipliers[4] = 2.0 * h.x * h.z;
        adpMultipliers[5] = 2.0 * h.y * h.z;
    }

    if (mUseIAM) {
        for (int i = 0, n = wfn_spherical_core_sf.size(); i < n; i++)
            wfn_spherical_core_sf[i] =
                mIamFormFactors[i].calculate_h(hVectorLength);
        return;
    } else
        for (int wfnTypeIdx = 0; wfnTypeIdx < wfnParams.size(); wfnTypeIdx++)
            wfn_spherical_core_sf[wfnTypeIdx] =
                sto_scattering::scatteringSphericalDensity(
                    wfnParams[wfnTypeIdx].core_coeff,
                    wfnParams[wfnTypeIdx].core_exp,
                    wfnParams[wfnTypeIdx].core_pow,
                    hVectorLength);

    int nTypes = typeParams.size();

    for (int typeIdx = 0; typeIdx < nTypes; typeIdx++) {
        int wfnTypeIdx = type_2_wfn[typeIdx];

        wfn_spherical_valence_sf[typeIdx] =
            sto_scattering::scatteringSphericalDensity(
                wfnParams[wfnTypeIdx].valence_coeff,
                wfnParams[wfnTypeIdx].valence_exp,
                wfnParams[wfnTypeIdx].valence_pow,
                hVectorLength / typeParams[typeIdx].kappa_spherical);

        int nL = wfnParams[wfnTypeIdx].def_valence_pow.size();

        const vector<int> &def_valence_pow =
            wfnParams[wfnTypeIdx].def_valence_pow;

        if (nL > 0)
            g_functions_and_slater_norm[typeIdx][0] =
                def_val_slater_normalization[wfnTypeIdx][0] *
                sto_scattering::gFunction<0>(
                    int(def_valence_pow[0]) + 2,
                    hVectorLength / typeParams[typeIdx].kappa_def_valence,
                    wfnParams[wfnTypeIdx].def_valence_exp);
        if (nL > 1)
            g_functions_and_slater_norm[typeIdx][1] =
                def_val_slater_normalization[wfnTypeIdx][1] *
                sto_scattering::gFunction<1>(
                    int(def_valence_pow[1]) + 2,
                    hVectorLength / typeParams[typeIdx].kappa_def_valence,
                    wfnParams[wfnTypeIdx].def_valence_exp);

        if (nL > 2)
            g_functions_and_slater_norm[typeIdx][2] =
                def_val_slater_normalization[wfnTypeIdx][2] *
                sto_scattering::gFunction<2>(
                    int(def_valence_pow[2]) + 2,
                    hVectorLength / typeParams[typeIdx].kappa_def_valence,
                    wfnParams[wfnTypeIdx].def_valence_exp);
        if (nL > 3)
            g_functions_and_slater_norm[typeIdx][3] =
                def_val_slater_normalization[wfnTypeIdx][3] *
                sto_scattering::gFunction<3>(
                    int(def_valence_pow[3]) + 2,
                    hVectorLength / typeParams[typeIdx].kappa_def_valence,
                    wfnParams[wfnTypeIdx].def_valence_exp);
        if (nL > 4)
            g_functions_and_slater_norm[typeIdx][4] =
                def_val_slater_normalization[wfnTypeIdx][4] *
                sto_scattering::gFunction<4>(
                    int(def_valence_pow[4]) + 2,
                    hVectorLength / typeParams[typeIdx].kappa_def_valence,
                    wfnParams[wfnTypeIdx].def_valence_exp);
    }
}

void HansenCoppens_SF_Engine4::calculateFormFactors(
    const std::vector<sf_engine_data_types::HC_WfnParam> &wfn_parameters,
    const std::vector<sf_engine_data_types::HC_TypeParam> &type_parameters,
    const std::vector<double>
        &f_spherical,  // for each type spherical valence + core
    const std::vector<int> &atom_to_wfn_map,
    const std::vector<int> &atom_to_type_map,
    const std::vector<Matrix3<REAL>> &local_coordinate_systems,
    const Vector3<REAL> &h_vector,
    std::vector<std::complex<REAL>> &form_factors,
    const std::vector<bool> &include_atom,
    const std::vector<int> &type_2_wfn_type,
    const std::vector<std::vector<REAL>> &def_val_slater_normalization,
    const std::vector<int> &typeMaxL) {
    //--------

    mSphericalHarmonicsData.resize(1);
    mSphericalHarmonicsData[0].resize(5);
    for (int i = 0; i < 5; i++) mSphericalHarmonicsData[0][i].resize(2 * i + 1);

    //--------

    REAL hVectorLength;

    // hVectorLength2 = h_vector * h_vector;
    hVectorLength = sqrt(h_vector * h_vector);
    Vector3<REAL> normalized_h = h_vector / hVectorLength;

    int atomWfnIdx, atomTypeIdx;
    complex<REAL> atom_f_def_val, aux;

    //--

    vector<vector<REAL>> g_functions_and_slater_norm(type_parameters.size(),
                                                     vector<REAL>(5));

    int nAtoms;
    nAtoms = atom_to_type_map.size();

    form_factors.resize(nAtoms);

    //

    bool hkl000 = (hVectorLength < 1e-10);

    int nTypes = type_parameters.size();

    for (int typeIdx = 0; typeIdx < nTypes; typeIdx++) {
        int wfnTypeIdx = type_2_wfn_type[typeIdx];

        int nL = wfn_parameters[wfnTypeIdx].def_valence_pow.size();

        const vector<int> &def_valence_pow =
            wfn_parameters[wfnTypeIdx].def_valence_pow;

        if (nL > 0)
            g_functions_and_slater_norm[typeIdx][0] =
                def_val_slater_normalization[wfnTypeIdx][0] *
                sto_scattering::gFunction<0>(
                    int(def_valence_pow[0]) + 2,
                    hVectorLength / type_parameters[typeIdx].kappa_def_valence,
                    wfn_parameters[wfnTypeIdx].def_valence_exp);
        if (nL > 1)
            g_functions_and_slater_norm[typeIdx][1] =
                def_val_slater_normalization[wfnTypeIdx][1] *
                sto_scattering::gFunction<1>(
                    int(def_valence_pow[1]) + 2,
                    hVectorLength / type_parameters[typeIdx].kappa_def_valence,
                    wfn_parameters[wfnTypeIdx].def_valence_exp);

        if (nL > 2)
            g_functions_and_slater_norm[typeIdx][2] =
                def_val_slater_normalization[wfnTypeIdx][2] *
                sto_scattering::gFunction<2>(
                    int(def_valence_pow[2]) + 2,
                    hVectorLength / type_parameters[typeIdx].kappa_def_valence,
                    wfn_parameters[wfnTypeIdx].def_valence_exp);
        if (nL > 3)
            g_functions_and_slater_norm[typeIdx][3] =
                def_val_slater_normalization[wfnTypeIdx][3] *
                sto_scattering::gFunction<3>(
                    int(def_valence_pow[3]) + 2,
                    hVectorLength / type_parameters[typeIdx].kappa_def_valence,
                    wfn_parameters[wfnTypeIdx].def_valence_exp);
        if (nL > 4)
            g_functions_and_slater_norm[typeIdx][4] =
                def_val_slater_normalization[wfnTypeIdx][4] *
                sto_scattering::gFunction<4>(
                    int(def_valence_pow[4]) + 2,
                    hVectorLength / type_parameters[typeIdx].kappa_def_valence,
                    wfn_parameters[wfnTypeIdx].def_valence_exp);
    }

    //------------- end of pre_atom_loop_sf_calc

    for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
        if (!include_atom[atomIdx]) {
            form_factors[atomIdx] = 0;
            continue;
        }

        atomWfnIdx = atom_to_wfn_map[atomIdx];
        atomTypeIdx = atom_to_type_map[atomIdx];

        if (hkl000)
            atom_f_def_val = 0;
        else
            atom_f_def_val = calculateDeformationValence(
                type_parameters[atomTypeIdx].p_lm,
                g_functions_and_slater_norm[atomTypeIdx],
                local_coordinate_systems[atomIdx],
                normalized_h,
                typeMaxL[atomTypeIdx],
                mSphericalHarmonicsData[0]);

        form_factors[atomIdx] = atom_f_def_val + f_spherical[atomTypeIdx];
    }
}

void HansenCoppens_SF_Engine4::calculateSphericalTermsInFormFactors(
    const std::vector<sf_engine_data_types::HC_WfnParam> &wfn_parameters,
    const std::vector<sf_engine_data_types::HC_TypeParam> &type_parameters,
    const std::vector<double> h, std::vector<std::vector<REAL>> &f_core,
    std::vector<std::vector<REAL>> &f_sph_valence,
    const std::vector<int> &type_2_wfn_type,
    const std::vector<std::vector<REAL>> &def_val_slater_normalization,
    const std::vector<int> &typeMaxL) {
    //--
    int nTypes, nWfnTypes;
    nTypes = type_parameters.size();
    nWfnTypes = wfn_parameters.size();
    vector<REAL> wfn_spherical_core_sf(nWfnTypes);
    vector<REAL> wfn_spherical_valence_sf(nTypes);
    vector<vector<REAL>> g_functions_and_slater_norm(nTypes, vector<REAL>(5));

    int nH = h.size();

    f_core.resize(nWfnTypes, vector<double>(nH));
    f_sph_valence.resize(nTypes, vector<double>(nH));

    for (int hIndex = 0; hIndex < nH; hIndex++) {
        for (int wfnTypeIdx = 0; wfnTypeIdx < nWfnTypes; wfnTypeIdx++)
            // wfn_spherical_core_sf[wfnTypeIdx] =
            f_core[wfnTypeIdx][hIndex] =
                sto_scattering::scatteringSphericalDensity(
                    wfn_parameters[wfnTypeIdx].core_coeff,
                    wfn_parameters[wfnTypeIdx].core_exp,
                    wfn_parameters[wfnTypeIdx].core_pow,
                    h[hIndex]);

        for (int typeIdx = 0; typeIdx < nTypes; typeIdx++) {
            int wfnTypeIdx = type_2_wfn_type[typeIdx];

            // wfn_spherical_valence_sf[typeIdx] =
            f_sph_valence[typeIdx][hIndex] =
                sto_scattering::scatteringSphericalDensity(
                    wfn_parameters[wfnTypeIdx].valence_coeff,
                    wfn_parameters[wfnTypeIdx].valence_exp,
                    wfn_parameters[wfnTypeIdx].valence_pow,
                    h[hIndex] / type_parameters[typeIdx].kappa_spherical);

            // wfn_spherical_valence_sf[typeIdx] *=
            // type_parameters[typeIdx].p_val;
            f_sph_valence[typeIdx][hIndex] *= type_parameters[typeIdx].p_val;
        }
    }
}

void HansenCoppens_SF_Engine4::calculateGlobalCoordinatesPlm(
    const std::vector<sf_engine_data_types::HC_TypeParam> &type_parameters,
    const std::vector<int> &atom_to_type_map,
    const std::vector<Matrix3<REAL>>
        &local_coordinate_systems,  // rows are vectors
    std::vector<std::vector<std::vector<double>>> &atomPlms) {
    int maxL = 4;
    vector<vector<double>> den2wfn;
    real_spherical_harmonics::getDensityToWfnMultipliers(maxL, den2wfn);

    int nTypes = type_parameters.size();
    vector<vector<vector<double>>> typePlmWfn(nTypes);
    for (int typeIdx = 0; typeIdx < nTypes; typeIdx++) {
        int typeMaxL = type_parameters[typeIdx].p_lm.size() - 1;
        typePlmWfn[typeIdx] = type_parameters[typeIdx].p_lm;
        for (int l = 0; l <= typeMaxL; l++)
            for (int i = 0; i < 2 * l + 1; i++) {
                int abs_m = abs(l - i);
                typePlmWfn[typeIdx][l][i] *= den2wfn[l][abs_m];
            }
    }

    SphConverter sphConverter;
    vector<vector<vector<double>>> conversionMatrices;
    sphConverter.setMaxL(maxL);

    vector<vector<double>> localCoordinates(3, vector<double>(3));
    vector<vector<double>> cartesianCoordinates{
        {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    int nAtoms = atom_to_type_map.size();
    atomPlms.resize(nAtoms);

    for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                localCoordinates[i][j] =
                    local_coordinate_systems[atomIdx](i, j);

        sphConverter.convert(
            localCoordinates, cartesianCoordinates, conversionMatrices);
        int atomType = atom_to_type_map[atomIdx];
        int typeMaxL = type_parameters[atomType].p_lm.size() - 1;
        atomPlms[atomIdx].resize(typeMaxL + 1);
        for (int l = 0; l <= typeMaxL; l++) {
            atomPlms[atomIdx][l].resize(2 * l + 1);
            for (int i = 0; i < 2 * l + 1; i++) {
                atomPlms[atomIdx][l][i] = 0.0;
                for (int j = 0; j < 2 * l + 1; j++)
                    atomPlms[atomIdx][l][i] += conversionMatrices[l][i][j] *
                                               typePlmWfn[atomType][l][j];

                int abs_m = abs(l - i);
                atomPlms[atomIdx][l][i] /= den2wfn[l][abs_m];
            }
        }
    }
}
/*
 * void calculateSF(
 *    const UnitCell &unitCell,
 *    const std::vector<sf_engine_data_types::HC_WfnParam> &wfn_parameters,
 *    const std::vector<sf_engine_data_types::HC_TypeParam> &type_parameters,
 *    const std::vector<int> &atom_to_wfn_map,
 *    const std::vector<int> &atom_to_type_map,
 *    const std::vector<Vector3<REAL> > &atomicPositions,
 *    const std::vector<std::vector<REAL> > &atomic_displacement_parameters,
 *    const std::vector<REAL> &atomic_occupancy,
 *    const std::vector<REAL> &atomic_multiplicity_factor,
 *    const std::vector<Matrix3<REAL> > &local_coordinate_systems,
 *    const std::vector<sf_engine_data_types::SymmetryOperation>
 * &symmetry_operations, bool centrosymmetric, const Vector3<REAL>
 * &inversionTranslation, const std::vector<Vector3<REAL> > &h_vectors, const
 * std::vector<Vector3i >& hkl_indices, std::vector<std::complex<REAL> > &f,
 *    std::vector<TargetFunctionAtomicParamDerivatives> &dTarget_dparam,
 *    const std::vector<std::complex<REAL> > &dTarget_df,
 *    const std::vector<bool> &include_atom_contribution,
 *    int nThreads);
 */

inline void printStep(std::string name) {
    std::cout << "calculateSF: after - " << name << " - time = " << std::clock()
              << std::endl;
}

inline void printInLoop(std::string name) {
    // std::cout << "calculateSF-main: after - " << name << " - time = " <<
    // std::clock() << std::endl;
}

template <typename T>
inline void infrequentValueLog(std::string name, T value) {
    // std::cout << name << " = " << value << std::endl;
}

template <typename T>
inline void valueLog(std::string name, T value) {
    // std::cout << name << " = " << value << std::endl;
}

constexpr std::array<int, 3> binSize = {8, 8, 8};
// constexpr bool virtLinePhaseFlag = true; // maybe add later (the ability to
// change to false) constexpr bool virtLineTemperatureFlag = true; // maybe add
// later (the ability to change to false)
constexpr bool virtHklPhaseFlag = false;
constexpr bool virtHklTemperatureFlag = false;
constexpr bool virtHklTMulFlag = false;
// constexpr bool symOpExtractionFlag = true; // maybe add later (the ability to
// change to false) constexpr bool fSymDeduplicationFlag = false; // cctbx
// already dedupes // maybe add later (the ability to change to true) constexpr
// bool versorDeduplicationFlag = true; // maybe add later (the ability to
// change to true) since it should only speed it up ~1.2 times constexpr bool
// lengthDeduplicationFlag = true; // maybe add later (the ability to change to
// true) constexpr bool symOpOffsetDeduplication = false; // maybe add later
// (the ability to change to true)

constexpr double two_pi = 2.0 * M_PI;
constexpr double two_pi_squared = two_pi * M_PI;
constexpr double four_pi_squared = two_pi * two_pi;
constexpr double four_pi = 4.0 * M_PI;

inline REAL square(REAL x) { return x * x; }

inline bool closeToZero(REAL x) { return -1e-12 < x and x < 1e-12; }

inline bool closeToZero(Vector3<REAL> vec) {
    return (closeToZero(vec[0]) and closeToZero(vec[1]) and
            closeToZero(vec[2]));
}

inline bool closeToZero(Matrix3<REAL> mat) {
    return (closeToZero({mat(0, 0), mat(0, 1), mat(0, 2)}) and
            closeToZero({mat(1, 0), mat(1, 1), mat(1, 2)}) and
            closeToZero({mat(2, 0), mat(2, 1), mat(2, 2)}));
}

inline Matrix3<REAL> U(const std::vector<REAL> &adps) {
    assert(adps.size() == 6);
    return Matrix3<REAL>(adps[0],
                         adps[3],
                         adps[4],
                         adps[3],
                         adps[1],
                         adps[5],
                         adps[4],
                         adps[5],
                         adps[2]);
}

inline int gcd(int a, int b) {
    while (b != 0) {
        int t = b;
        b = a % b;
        a = t;
    }
    return a;
}

inline REAL sqrt(REAL x) {
    return std::sqrt(x);  // TODO make it use a more precise approach (some new
                          // c++ versions may not have support for double here)
}

inline REAL pow(REAL x, int n) {
    return std::pow(x,
                    n);  // TODO make it use a more precise approach (some new
                         // c++ versions may not have support for double here)
}
/* this breaks the results by ~10^-5 (tyrosine) TODO make a more robust
replacement (for now use the compiler default)
 * REAL cos(REAL x){
 *    return std::cosf(std::fmodf(x, two_pi));
}

REAL sin(REAL x){
return std::sinf(std::fmodf(x, two_pi));
}
*/

#include <algorithm>
#include <complex>
#include <iomanip>
#include <iostream>

// -----------------------------------------------------------------------------
// Helper print utilities
// -----------------------------------------------------------------------------

template <typename T>
void printVector3(const Vector3<T> &v, const std::string &name) {
    std::cout << name << " = (" << v.x << ", " << v.y << ", " << v.z << ")\n";
}

template <typename T>
void printMatrix3(const Matrix3<T> &m, const std::string &name) {
    std::cout << name << " =\n";

    for (int r = 0; r < 3; ++r) {
        std::cout << "    [ ";
        for (int c = 0; c < 3; ++c) {
            std::cout << std::setw(12) << m(r, c) << " ";
        }
        std::cout << "]\n";
    }
}

template <typename T>
void printStdVector(const std::vector<T> &v, const std::string &name,
                    size_t start = 0, size_t count = 5) {
    std::cout << name << " (size = " << v.size() << ", range = [" << start
              << ":" << (start + count) << "]) : ";

    if (start >= v.size()) {
        std::cout << "<out of range>\n";
        return;
    }

    size_t end = std::min(start + count, v.size());

    for (size_t i = start; i < end; ++i) {
        std::cout << v[i];

        if (i + 1 < end) std::cout << ", ";
    }

    if (end < v.size()) std::cout << " ...";

    std::cout << "\n";
}
template <typename T>
void printVector3Array(const std::vector<Vector3<T>> &v,
                       const std::string &name, size_t start = 0,
                       size_t count = 5) {
    std::cout << name << " (size = " << v.size() << ")\n";

    if (start >= v.size()) {
        std::cout << "  <out of range>\n";
        return;
    }

    size_t end = std::min(start + count, v.size());

    for (size_t i = start; i < end; ++i) {
        std::cout << "  [" << i << "] = (" << v[i].x << ", " << v[i].y << ", "
                  << v[i].z << ")\n";
    }
}

template <typename T>
void printComplex(const std::complex<T> &c, const std::string &name) {
    std::cout << name << " = " << c.real() << " + " << c.imag() << "i\n";
}

#ifdef SYCL
// -----------------------------------------------------------------------------
// SYCL implementations of calculateSF. calculateSF does the host preprocessing
// shared with the OpenMP path and hands its results over in SyclInputs.
// -----------------------------------------------------------------------------

template <typename R, bool TABLE>
class Engine4RebuiltKernel;

namespace engine4_sycl {

struct SyclInputs {
    const std::vector<sf_engine_data_types::HC_WfnParam> &wfnParams;
    const std::vector<sf_engine_data_types::HC_TypeParam> &typeParams;
    const std::vector<int> &atom_to_wfn_map;
    const std::vector<int> &atom_to_type_map;
    const std::vector<Vector3<REAL>> &atomicPositions;
    const std::vector<std::vector<REAL>> &atomic_displacement_parameters;
    const std::vector<REAL> &atomic_occupancy;
    const std::vector<std::complex<REAL>> &anomalous_dispersion;
    const std::vector<REAL> &atomic_multiplicity_factor;
    const std::vector<Matrix3<REAL>> &local_coordinate_systems;
    const std::vector<sf_engine_data_types::SymmetryOperation> &symOps;
    const std::vector<Vector3i> &hkl_indices;
    const std::vector<std::complex<REAL>> &dTarget_df;
    DerivativesSelector derivativesSwitch;
    bool electron;
    const std::vector<int> &atomic_numbers;
    int trueNAtoms;
    int hklCount;
    int nAtoms;
    int nSymOps;
    int symOpMultCount;
    int symOpOffsetCount;
    int wfnCount;
    const std::vector<int> &usedAtomIndices;
    const std::vector<Matrix3<REAL>> &symOpMults;
    const std::vector<int> &symOpToMult;
    const std::vector<Vector3<REAL>> &symOpOffsets;
    const std::vector<int> &symOpToOffset;
    const std::vector<std::vector<Vector3d>> &r_atom_rot;
    const std::vector<std::vector<Matrix3<REAL>>> &rotatedUs;
    const ReciprocalLatticeUnitCell &recUnitCell;
    const std::vector<int> &usedWfns;
    const std::vector<int> &usedTypes;
    const std::vector<std::array<int, 2>> &usedWfnTypeCombo;
    const std::vector<int> &atomToUsedWfnTypeCombo;
    const std::vector<std::vector<std::complex<REAL>>> &N;
    const std::vector<int> &typeMaxL;
    const std::vector<REAL> &electronF000;
};

// GPU-FP64: the FP64 kernel, one work-item per reflection, gradients
// accumulated with FP64 atomics for every (reflection, atom)
void calculateSF_sycl_fp64(
    const SyclInputs &in, std::vector<std::complex<REAL>> &f,
    std::vector<TargetFunctionAtomicParamDerivatives> &dTarget_dparam) {
    const auto &wfnParams = in.wfnParams;
    const auto &typeParams = in.typeParams;
    const auto &atom_to_wfn_map = in.atom_to_wfn_map;
    const auto &atom_to_type_map = in.atom_to_type_map;
    const auto &atomic_displacement_parameters =
        in.atomic_displacement_parameters;
    const auto &atomic_occupancy = in.atomic_occupancy;
    const auto &anomalous_dispersion = in.anomalous_dispersion;
    const auto &atomic_multiplicity_factor = in.atomic_multiplicity_factor;
    const auto &local_coordinate_systems = in.local_coordinate_systems;
    const auto &hkl_indices = in.hkl_indices;
    const auto &dTarget_df = in.dTarget_df;
    const DerivativesSelector derivativesSwitch = in.derivativesSwitch;
    const bool electron = in.electron;
    const auto &atomic_numbers = in.atomic_numbers;
    const int trueNAtoms = in.trueNAtoms;
    const int hklCount = in.hklCount;
    const int nAtoms = in.nAtoms;
    const int nSymOps = in.nSymOps;
    const int symOpMultCount = in.symOpMultCount;
    const int symOpOffsetCount = in.symOpOffsetCount;
    const int wfnCount = in.wfnCount;
    const auto &usedAtomIndices = in.usedAtomIndices;
    const auto &symOpMults = in.symOpMults;
    const auto &symOpToMult = in.symOpToMult;
    const auto &symOpOffsets = in.symOpOffsets;
    const auto &symOpToOffset = in.symOpToOffset;
    const auto &r_atom_rot = in.r_atom_rot;
    const auto &rotatedUs = in.rotatedUs;
    const auto &recUnitCell = in.recUnitCell;
    const auto &usedWfns = in.usedWfns;
    const auto &usedTypes = in.usedTypes;
    const auto &usedWfnTypeCombo = in.usedWfnTypeCombo;
    const auto &atomToUsedWfnTypeCombo = in.atomToUsedWfnTypeCombo;
    const auto &N = in.N;

    sycl::queue queue;

#define Vector3_to_vec(type, vector) \
    ([vector]() {                    \
        sycl::vec<type, 3> tmp;      \
        tmp[0] = vector.x;           \
        tmp[1] = vector.y;           \
        tmp[2] = vector.z;           \
        return tmp;                  \
    }())

#define vector_of_Vector3_to_buffer(type, value, name_prefix)              \
    auto name_prefix##_buf = [&]() {                                       \
        std::vector<sycl::vec<type, 3>> name_prefix##_vec(value.size());   \
        for (size_t i = 0; i < value.size(); ++i) {                        \
            Vector3<type> vec = value[i];                                  \
            name_prefix##_vec[i] = Vector3_to_vec(type, vec);              \
        }                                                                  \
        return sycl::buffer<sycl::vec<type, 3>>(name_prefix##_vec.begin(), \
                                                name_prefix##_vec.end());  \
    }();

#define vector_of_objects_to_buffer_of_values_for_property(  \
    type, list, prop, name_prefix)                           \
    auto name_prefix##_buf = [&]() {                         \
        std::vector<type> name_prefix##_vec;                 \
        name_prefix##_vec.reserve(list.size());              \
        for (const auto &item : list) {                      \
            name_prefix##_vec.push_back(item.prop);          \
        }                                                    \
        return sycl::buffer<type>(name_prefix##_vec.begin(), \
                                  name_prefix##_vec.end());  \
    }();

#define flattened(list)                                              \
    ([list]() {                                                      \
        std::remove_reference<decltype(list)>::type::value_type tmp; \
        for (auto &vec : list)                                       \
            for (auto &el : vec) tmp.push_back(el);                  \
        return tmp;                                                  \
    }())

#define offsets(list)                  \
    ([list]() {                        \
        std::vector<int> offsets;      \
        int offset = 0;                \
        for (auto &vec : list) {       \
            offsets.push_back(offset); \
            offset += vec.size();      \
        }                              \
        return offsets;                \
    }())

#define vecvec_to_buffers(list, buf_name_prefix)                         \
    auto buf_name_prefix##_value_buf = [&]() {                           \
        auto buf_name_prefix##_tmp = flattened(list);                    \
        return sycl::buffer<std::remove_reference<                       \
            decltype(list)>::type::value_type::value_type>(              \
            buf_name_prefix##_tmp.begin(), buf_name_prefix##_tmp.end()); \
    }();                                                                 \
    auto buf_name_prefix##_offset_buf = [&]() {                          \
        std::vector<int> buf_name_prefix##_offset_tmp = offsets(list);   \
        return sycl::buffer<int>(buf_name_prefix##_offset_tmp.begin(),   \
                                 buf_name_prefix##_offset_tmp.end());    \
    }();

#define vector_times_matrix(vector, col0, col1, col2)  \
    ([vector, col0, col1, col2]() {                    \
        decltype(vector) tmp(0);                       \
        decltype(vector) tmp2 = vector * col0;         \
        for (int i = 0; i < 3; ++i) tmp[0] += tmp2[i]; \
        tmp2 = vector * col1;                          \
        for (int i = 0; i < 3; ++i) tmp[1] += tmp2[i]; \
        tmp2 = vector * col2;                          \
        for (int i = 0; i < 3; ++i) tmp[2] += tmp2[i]; \
        return tmp;                                    \
    }())

#define vec_of_matrix_to_columns(list)                             \
    ([list]() {                                                    \
        std::array<std::vector<sycl::vec<REAL, 3>>, 3> res;        \
        for (auto matrix : list)                                   \
            for (int i = 0; i < 3; ++i) {                          \
                sycl::vec<REAL, 3> tmp;                            \
                for (int j = 0; j < 3; ++j) tmp[j] = matrix(j, i); \
                res[i].push_back(tmp);                             \
            }                                                      \
        return res;                                                \
    }())

#define vec_of_matrix_to_column_buffers(list, buf_name_prefix)               \
    auto [buf_name_prefix##_column0_buf,                                     \
          buf_name_prefix##_column1_buf,                                     \
          buf_name_prefix##_column2_buf] = [&]() {                           \
        auto buf_name_prefix##_tmp = vec_of_matrix_to_columns(list);         \
        using buffer_type = sycl::buffer<sycl::vec<REAL, 3>>;                \
        return std::make_tuple(buffer_type(buf_name_prefix##_tmp[0].begin(), \
                                           buf_name_prefix##_tmp[0].end()),  \
                               buffer_type(buf_name_prefix##_tmp[1].begin(), \
                                           buf_name_prefix##_tmp[1].end()),  \
                               buffer_type(buf_name_prefix##_tmp[2].begin(), \
                                           buf_name_prefix##_tmp[2].end())); \
    }();

    sycl::range<1> job_num(hklCount);

    vector_of_Vector3_to_buffer(int, hkl_indices, hkl);

    sycl::buffer<std::complex<REAL>> f_buf(hklCount);
    // per atom type: highest l with a non-zero population, capped by the
    // wavefunction (as in Engine3); -1 for spherical (HC-IAM) types
    const std::vector<int> &typeMaxL = in.typeMaxL;
    sycl::buffer<int> type_max_l_buf(typeMaxL);

    // used atoms ordered by (spherical, wfn, combo): spherical and multipolar
    // atoms do not mix within a stretch of the atom loop, and the kernel
    // recomputes the core and valence form factors only when they change
    auto atom_order_buf = [&]() {
        std::vector<int> order(nAtoms);
        std::iota(order.begin(), order.end(), 0);
        const auto key = [&](int atom) {
            const int combo = atomToUsedWfnTypeCombo[atom];
            const bool spherical =
                typeMaxL[atom_to_type_map[usedAtomIndices[atom]]] < 0;
            return std::make_tuple(
                !spherical, usedWfnTypeCombo[combo][0], combo);
        };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return key(a) < key(b);
        });
        return sycl::buffer<int>(order.begin(), order.end());
    }();

    // symOp indices grouped by rotation; rotation m owns
    // multSymOps[multSymOpStart[m] .. multSymOpStart[m + 1])
    std::vector<int> multSymOpStart(symOpMultCount + 1, 0);
    for (int symOpIdx = 0; symOpIdx < nSymOps; symOpIdx++)
        multSymOpStart[symOpToMult[symOpIdx] + 1]++;
    for (int m = 0; m < symOpMultCount; m++)
        multSymOpStart[m + 1] += multSymOpStart[m];
    std::vector<int> multSymOps(nSymOps);
    {
        std::vector<int> next(multSymOpStart.begin(), multSymOpStart.end() - 1);
        for (int symOpIdx = 0; symOpIdx < nSymOps; symOpIdx++)
            multSymOps[next[symOpToMult[symOpIdx]]++] = symOpIdx;
    }
    sycl::buffer<int> mult_sym_ops_buf(multSymOps);
    sycl::buffer<int> mult_sym_op_start_buf(multSymOpStart);
    sycl::buffer<std::array<int, 2>> used_wfn_type_combo_buf(usedWfnTypeCombo);
    vector_of_objects_to_buffer_of_values_for_property(
        REAL, typeParams, kappa_spherical, type_kappa_spherical);
    vector_of_objects_to_buffer_of_values_for_property(
        REAL, typeParams, p_val, type_p_val);
    vector_of_objects_to_buffer_of_values_for_property(
        REAL, typeParams, kappa_def_valence, type_kappa_def_valence);
    vector_of_objects_to_buffer_of_values_for_property(
        REAL, wfnParams, def_valence_exp, wfn_def_valence_exp);
    sycl::buffer<int> atom_to_used_wfn_type_combo_buf(atomToUsedWfnTypeCombo);
    sycl::buffer<REAL> atomic_occupancy_buf(atomic_occupancy);
    sycl::buffer<REAL> atomic_multiplicity_factor_buf(
        atomic_multiplicity_factor);
    sycl::buffer<int> used_atom_indices_buf(usedAtomIndices);
    sycl::buffer<int> used_wfns_buf(usedWfns);
    sycl::buffer<int> used_types_buf(usedTypes);
    sycl::buffer<int> atom_to_wfn_map_buf(atom_to_wfn_map);
    sycl::buffer<int> atom_to_type_map_buf(atom_to_type_map);
    sycl::buffer<int> sym_op_to_offset_buf(symOpToOffset);

    // p_lm of type t flattened; row l holds 2l+1 values, so rows 0..l-1 take
    // l*l entries and (l, m) is at typePlmOffsets[t] + l * l + (m + l)
    std::vector<REAL> typePlm;
    std::vector<int> typePlmOffsets;
    typePlmOffsets.reserve(typeParams.size());
    for (const auto &type : typeParams) {
        typePlmOffsets.push_back(typePlm.size());
        for (int l = 0; l < type.p_lm.size(); l++) {
            if (type.p_lm[l].size() != 2 * l + 1)
                on_error::throwException(
                    string("p_lm[l] must have 2l+1 elements"),
                    __FILE__,
                    __LINE__);
            typePlm.insert(
                typePlm.end(), type.p_lm[l].begin(), type.p_lm[l].end());
        }
    }
    sycl::buffer<REAL> type_p_lm_buf(typePlm);
    sycl::buffer<int> type_p_lm_offsets_buf(typePlmOffsets);

    vecvec_to_buffers(atomic_displacement_parameters,
                      atomic_displacement_parameters);
    size_t atomic_displacement_parameter_count =
        atomic_displacement_parameters_value_buf.size();
    size_t atomic_displacement_parameters_size =
        atomic_displacement_parameters.size();

    vecvec_to_buffers(N, n);

    vec_of_matrix_to_column_buffers(symOpMults, sym_op_mults);
    vec_of_matrix_to_column_buffers(local_coordinate_systems,
                                    local_coordinate_systems);

    // [atom][symOpMult][xyz]
    auto r_atom_rot_buf = [&]() {
        std::vector<REAL> values;
        values.reserve(size_t(nAtoms) * symOpMultCount * 3);
        for (const auto &perAtom : r_atom_rot)
            for (const auto &r : perAtom)
                for (int k = 0; k < 3; ++k) values.push_back(r[k]);
        return sycl::buffer<REAL>(values.begin(), values.end());
    }();

    // [symOpOffset][xyz]
    auto sym_op_offsets_buf = [&]() {
        std::vector<REAL> values;
        values.reserve(size_t(symOpOffsetCount) * 3);
        for (const auto &t : symOpOffsets)
            for (int k = 0; k < 3; ++k) values.push_back(t[k]);
        return sycl::buffer<REAL>(values.begin(), values.end());
    }();

    // [atom][symOpMult][U00, U11, U22, U01, U02, U12], zero for iso atoms
    auto rotated_us_buf = [&]() {
        std::vector<REAL> values(size_t(nAtoms) * symOpMultCount * 6, 0.0);
        for (int atom = 0; atom < nAtoms; ++atom) {
            for (int m = 0; m < (int)rotatedUs[atom].size(); ++m) {
                const auto &u = rotatedUs[atom][m];
                REAL *dst = &values[(size_t(atom) * symOpMultCount + m) * 6];
                dst[0] = u(0, 0);
                dst[1] = u(1, 1);
                dst[2] = u(2, 2);
                dst[3] = u(0, 1);
                dst[4] = u(0, 2);
                dst[5] = u(1, 2);
            }
        }
        return sycl::buffer<REAL>(values.begin(), values.end());
    }();

    Matrix3d f2c = recUnitCell.getFractionalToCartesianMatrix();
    sycl::vec<REAL, 3> f2c_0;
    for (int i = 0; i < 3; ++i) f2c_0[i] = f2c(0, i);
    sycl::vec<REAL, 3> f2c_1;
    for (int i = 0; i < 3; ++i) f2c_1[i] = f2c(1, i);
    sycl::vec<REAL, 3> f2c_2;
    for (int i = 0; i < 3; ++i) f2c_2[i] = f2c(2, i);

    // vector_of_objects_to_buffer_of_values_for_property(
    //     REAL, dTarget_dparam, occupancy_derivatives, occupancy_derivatives);

    // Wfn params
    struct wfn_param_meta {
        uint32_t core_coeff_off;
        uint32_t core_coeff_sz;

        uint32_t core_exp_off;
        uint32_t core_exp_sz;

        uint32_t core_pow_off;
        uint32_t core_pow_sz;

        uint32_t valence_coeff_off;
        uint32_t valence_coeff_sz;

        uint32_t valence_exp_off;
        uint32_t valence_exp_sz;

        uint32_t valence_pow_off;
        uint32_t valence_pow_sz;

        uint32_t def_valence_pow_off;
        uint32_t def_valence_pow_sz;
    };

    std::vector<wfn_param_meta> wfn_param_metas;
    std::vector<REAL> core_coeffs;
    std::vector<REAL> core_exps;
    std::vector<int> core_pows;
    std::vector<REAL> valence_coeffs;
    std::vector<REAL> valence_exps;
    std::vector<int> valence_pows;
    std::vector<int> def_valence_pows;
    std::vector<std::complex<REAL>> anomalous_scatterings;

    for (uint32_t i = 0; i < wfnCount; i++) {
        wfn_param_meta meta{};
        const auto &wfn = wfnParams[usedWfns[i]];

        anomalous_scatterings.push_back(wfn.anomalous_scattering);

#define PROCESS_PARAM(name)                    \
    uint32_t name##_sz = wfn.name.size();      \
    meta.name##_sz = name##_sz;                \
    meta.name##_off = name##s.size();          \
    for (uint32_t j = 0; j < name##_sz; j++) { \
        name##s.push_back(wfn.name[j]);        \
    }

        PROCESS_PARAM(core_coeff);
        PROCESS_PARAM(core_exp);
        PROCESS_PARAM(core_pow);
        PROCESS_PARAM(valence_coeff);
        PROCESS_PARAM(valence_exp);
        PROCESS_PARAM(valence_pow);
        PROCESS_PARAM(def_valence_pow);

#undef PROCESS_PARAM
        wfn_param_metas.push_back(meta);
    }

    constexpr auto make_buffer = [](auto values) {
        using value_type = typename decltype(values)::value_type;
        return sycl::buffer<value_type>(values.begin(), values.end());
    };

    auto wfn_param_metas_buff = make_buffer(std::move(wfn_param_metas));
    auto core_coeffs_buff = make_buffer(std::move(core_coeffs));
    auto core_exps_buff = make_buffer(std::move(core_exps));
    auto core_pows_buff = make_buffer(std::move(core_pows));
    auto valence_coeffs_buff = make_buffer(std::move(valence_coeffs));
    auto valence_exps_buff = make_buffer(std::move(valence_exps));
    auto valence_pows_buff = make_buffer(std::move(valence_pows));
    auto def_valence_pows_buff = make_buffer(std::move(def_valence_pows));
    auto anomalous_scatterings_buff =
        make_buffer(std::move(anomalous_scatterings));

    auto atomic_position_derivatives_buf = [&]() {
        std::vector<sycl::vec<REAL, 3>> atomic_position_derivatives_vec(
            dTarget_dparam.size(), sycl::vec{0., 0., 0.});
        return sycl::buffer<sycl::vec<REAL, 3>>(
            atomic_position_derivatives_vec.begin(),
            atomic_position_derivatives_vec.end());
    }();

    auto adp_derivatives_buf = [&]() {
        std::vector<std::array<REAL, 6>> adp_derivatives_vec(
            dTarget_dparam.size(), std::array{0., 0., 0., 0., 0., 0.});
        return sycl::buffer<std::array<REAL, 6>>(adp_derivatives_vec.begin(),
                                                 adp_derivatives_vec.end());
    }();

    auto occupancy_derivatives_buf = [&]() {
        std::vector<REAL> occupancy_derivatives_vec(dTarget_dparam.size(), 0);
        return sycl::buffer<REAL>(occupancy_derivatives_vec.begin(),
                                  occupancy_derivatives_vec.end());
    }();

    sycl::buffer<std::complex<REAL>> dtarget_df_buf(dTarget_df);
    sycl::buffer<std::complex<REAL>> anomalous_dispersion_buf(
        anomalous_dispersion);
    const bool anomalous_dispersion_empty = anomalous_dispersion.empty();

    // per atom (all atoms): Z and electron form factor at h = 0, used by the
    // Mott-Bethe conversion when electron scattering is on
    std::vector<REAL> atomicNumbersReal(trueNAtoms, 0.0);
    std::vector<REAL> electronF000(trueNAtoms, 0.0);
    if (electron) {
        electronF000 = in.electronF000;
        for (int i = 0; i < trueNAtoms; i++)
            atomicNumbersReal[i] = atomic_numbers[i];
    }
    sycl::buffer<REAL> atomic_numbers_buf(atomicNumbersReal);
    sycl::buffer<REAL> electron_f000_buf(electronF000);

    queue.submit([&](sycl::handler &cgh) {
        sycl::accessor f_ax(f_buf, cgh, sycl::write_only);
        sycl::accessor atom_order_ax(atom_order_buf, cgh, sycl::read_only);
        sycl::accessor mult_sym_ops_ax(mult_sym_ops_buf, cgh, sycl::read_only);
        sycl::accessor mult_sym_op_start_ax(
            mult_sym_op_start_buf, cgh, sycl::read_only);
        sycl::accessor hkl_ax(hkl_buf, cgh, sycl::read_only);
        sycl::accessor used_wfn_type_combo_ax(
            used_wfn_type_combo_buf, cgh, sycl::read_only);
        sycl::accessor type_kappa_spherical_ax(
            type_kappa_spherical_buf, cgh, sycl::read_only);
        sycl::accessor type_p_val_ax(type_p_val_buf, cgh, sycl::read_only);
        sycl::accessor type_kappa_def_valence_ax(
            type_kappa_def_valence_buf, cgh, sycl::read_only);
        sycl::accessor wfn_def_valence_exp_ax(
            wfn_def_valence_exp_buf, cgh, sycl::read_only);
        sycl::accessor atom_to_used_wfn_type_combo_ax(
            atom_to_used_wfn_type_combo_buf, cgh, sycl::read_only);
        sycl::accessor atomic_occupancy_ax(
            atomic_occupancy_buf, cgh, sycl::read_only);
        sycl::accessor atomic_multiplicity_factor_ax(
            atomic_multiplicity_factor_buf, cgh, sycl::read_only);
        sycl::accessor used_atom_indices_ax(
            used_atom_indices_buf, cgh, sycl::read_only);
        sycl::accessor used_wfns_ax(used_wfns_buf, cgh, sycl::read_only);
        sycl::accessor used_types_ax(used_types_buf, cgh, sycl::read_only);
        sycl::accessor atomic_displacement_parameters_value_ax(
            atomic_displacement_parameters_value_buf, cgh, sycl::read_only);
        sycl::accessor atomic_displacement_parameters_offset_ax(
            atomic_displacement_parameters_offset_buf, cgh, sycl::read_only);
        sycl::accessor atom_to_wfn_map_ax(
            atom_to_wfn_map_buf, cgh, sycl::read_only);
        sycl::accessor atom_to_type_map_ax(
            atom_to_type_map_buf, cgh, sycl::read_only);
        sycl::accessor n_value_ax(n_value_buf, cgh, sycl::read_only);
        sycl::accessor n_offset_ax(n_offset_buf, cgh, sycl::read_only);
        sycl::accessor sym_op_mults_column0_ax(
            sym_op_mults_column0_buf, cgh, sycl::read_only);
        sycl::accessor sym_op_mults_column1_ax(
            sym_op_mults_column1_buf, cgh, sycl::read_only);
        sycl::accessor sym_op_mults_column2_ax(
            sym_op_mults_column2_buf, cgh, sycl::read_only);
        sycl::accessor local_coordinate_systems_column0_ax(
            local_coordinate_systems_column0_buf, cgh, sycl::read_only);
        sycl::accessor local_coordinate_systems_column1_ax(
            local_coordinate_systems_column1_buf, cgh, sycl::read_only);
        sycl::accessor local_coordinate_systems_column2_ax(
            local_coordinate_systems_column2_buf, cgh, sycl::read_only);
        sycl::accessor sym_op_to_offset_ax(
            sym_op_to_offset_buf, cgh, sycl::read_only);
        sycl::accessor r_atom_rot_ax(r_atom_rot_buf, cgh, sycl::read_only);
        sycl::accessor sym_op_offsets_ax(
            sym_op_offsets_buf, cgh, sycl::read_only);
        sycl::accessor rotated_us_ax(rotated_us_buf, cgh, sycl::read_only);
        sycl::accessor type_max_l_ax(type_max_l_buf, cgh, sycl::read_only);
        sycl::accessor anomalous_scattering_ax(
            anomalous_scatterings_buff, cgh, sycl::read_only);
        sycl::accessor atomic_position_derivatives_ax(
            atomic_position_derivatives_buf, cgh, sycl::read_write);
        sycl::accessor adp_derivatives_ax(
            adp_derivatives_buf, cgh, sycl::read_write);
        sycl::accessor occupancy_derivatives_ax(
            occupancy_derivatives_buf, cgh, sycl::read_write);
        sycl::accessor dtarget_df_ax(dtarget_df_buf, cgh, sycl::read_only);
        sycl::accessor anomalous_dispersion_ax(
            anomalous_dispersion_buf, cgh, sycl::read_only);
        sycl::accessor atomic_numbers_ax(
            atomic_numbers_buf, cgh, sycl::read_only);
        sycl::accessor electron_f000_ax(
            electron_f000_buf, cgh, sycl::read_only);

        sycl::accessor type_p_lm_ax(type_p_lm_buf, cgh, sycl::read_only);
        sycl::accessor type_p_lm_offsets_ax(
            type_p_lm_offsets_buf, cgh, sycl::read_only);

        // Wfn params
        sycl::accessor wfn_param_metas_ax(
            wfn_param_metas_buff, cgh, sycl::read_only);
        sycl::accessor core_coeffs_ax(core_coeffs_buff, cgh, sycl::read_only);
        sycl::accessor core_exps_ax(core_exps_buff, cgh, sycl::read_only);
        sycl::accessor core_pows_ax(core_pows_buff, cgh, sycl::read_only);
        sycl::accessor valence_coeffs_ax(
            valence_coeffs_buff, cgh, sycl::read_only);
        sycl::accessor valence_exps_ax(valence_exps_buff, cgh, sycl::read_only);
        sycl::accessor valence_pows_ax(valence_pows_buff, cgh, sycl::read_only);
        sycl::accessor def_valence_pows_ax(
            def_valence_pows_buff, cgh, sycl::read_only);

        cgh.parallel_for<class calculate_sf>(job_num, [=](sycl::id<1> job_id) {
            size_t id = job_id.get(0);

            sycl::vec<int, 3> hkl = hkl_ax[id];

            std::complex<REAL> f_acc = 0;

            sycl::vec<REAL, 3> cartesian_h(0);
            sycl::vec<REAL, 3> hkl_real{hkl[0], hkl[1], hkl[2]};
            sycl::vec<REAL, 3> tmp = f2c_0 * hkl_real;
            cartesian_h[0] = tmp[0] + tmp[1] + tmp[2];
            tmp = f2c_1 * hkl_real;
            cartesian_h[1] = tmp[0] + tmp[1] + tmp[2];
            tmp = f2c_2 * hkl_real;
            cartesian_h[2] = tmp[0] + tmp[1] + tmp[2];

            const REAL h_length_sq = cartesian_h[0] * cartesian_h[0] +
                                     cartesian_h[1] * cartesian_h[1] +
                                     cartesian_h[2] * cartesian_h[2];
            REAL h_length = sycl::sqrt(h_length_sq);

            sycl::vec<REAL, 3> h_versor = closeToZero(h_length)
                                              ? sycl::vec<REAL, 3>{0}
                                              : cartesian_h / h_length;

            int current_wfn = -1;
            int current_combo = -1;
            REAL f_core = 0.0;
            REAL val = 0.0;

            for (int atom_ord = 0; atom_ord < nAtoms; ++atom_ord) {
                const int atom_i = atom_order_ax[atom_ord];
                const int combo_i = atom_to_used_wfn_type_combo_ax[atom_i];
                if (combo_i != current_combo) {
                    const auto combo = used_wfn_type_combo_ax[combo_i];
                    const wfn_param_meta wfn_meta =
                        wfn_param_metas_ax[combo[0]];
                    if (combo[0] != current_wfn) {
                        f_core = 0.0;
                        for (int k = 0; k < wfn_meta.core_coeff_sz; k++) {
                            REAL core_coeff_k =
                                core_coeffs_ax[wfn_meta.core_coeff_off + k];
                            REAL core_pow_k =
                                core_pows_ax[wfn_meta.core_pow_off + k];
                            REAL core_exp_k =
                                core_exps_ax[wfn_meta.core_exp_off + k];
                            // TODO find out why pow+2 in all gFunction pow
                            f_core +=
                                core_coeff_k *
                                gFunction_sycl(
                                    0, core_pow_k + 2, h_length, core_exp_k);
                        }
                        f_core *= four_pi;
                        current_wfn = combo[0];
                    }

                    const auto type_i = used_types_ax[combo[1]];
                    const auto h = h_length / type_kappa_spherical_ax[type_i];
                    val = 0.0;
                    for (int k = 0; k < wfn_meta.valence_coeff_sz; k++) {
                        REAL valence_pow_k =
                            valence_pows_ax[wfn_meta.valence_pow_off + k];
                        REAL valence_exp_k =
                            valence_exps_ax[wfn_meta.valence_exp_off + k];
                        REAL valence_coeff_k =
                            valence_coeffs_ax[wfn_meta.valence_coeff_off + k];
                        val += valence_coeff_k *
                               gFunction_sycl(
                                   0, valence_pow_k + 2, h, valence_exp_k);
                    }
                    val *= type_p_val_ax[type_i] * four_pi;
                    current_combo = combo_i;
                }

                std::complex<REAL> perAtomF = 0.0;

                bool iso = (used_atom_indices_ax[atom_i] + 1 ==
                                    atomic_displacement_parameters_size
                                ? atomic_displacement_parameter_count
                                : atomic_displacement_parameters_offset_ax
                                      [used_atom_indices_ax[atom_i] + 1]) -
                               atomic_displacement_parameters_offset_ax
                                   [used_atom_indices_ax[atom_i]] ==
                           1;
                const int wfn_i =
                    atom_to_wfn_map_ax[used_atom_indices_ax[atom_i]];

                const auto anomalous =
                    anomalous_dispersion_empty

                        ? anomalous_scattering_ax
                              [used_wfn_type_combo_ax[combo_i][0]]
                        : anomalous_dispersion_ax[used_atom_indices_ax[atom_i]];

                std::array<std::complex<REAL>, 6> d_adp_p;
                std::array<std::complex<REAL>, 3> d_xyz_p;

                const REAL iso_temperature_factor =
                    iso ? sycl::exp(
                              -atomic_displacement_parameters_value_ax
                                  [atomic_displacement_parameters_offset_ax
                                       [used_atom_indices_ax[atom_i]]] *
                              h_length_sq)
                        : 0.0;

                for (int symOpIdx = 0; symOpIdx < symOpMultCount; symOpIdx++) {
                    std::complex<REAL> symOpFMult = 0.0;
                    const int r_off = (atom_i * symOpMultCount + symOpIdx) * 3;
                    for (int j = mult_sym_op_start_ax[symOpIdx];
                         j < mult_sym_op_start_ax[symOpIdx + 1];
                         j++) {
                        const int t_off =
                            sym_op_to_offset_ax[mult_sym_ops_ax[j]] * 3;
                        REAL phase_angle = 0.0;
                        for (int k = 0; k < 3; k++)
                            phase_angle += (r_atom_rot_ax[r_off + k] +
                                            sym_op_offsets_ax[t_off + k]) *
                                           cartesian_h[k];
                        phase_angle *= two_pi;
                        symOpFMult += std::complex<REAL>(
                            sycl::cos(phase_angle), sycl::sin(phase_angle));
                    }

                    REAL localF = iso_temperature_factor;
                    if (not iso) {
                        const int u_off =
                            (atom_i * symOpMultCount + symOpIdx) * 6;
                        localF =
                            sycl::exp(-(cartesian_h[0] * cartesian_h[0] *
                                            rotated_us_ax[u_off + 0] +
                                        cartesian_h[1] * cartesian_h[1] *
                                            rotated_us_ax[u_off + 1] +
                                        cartesian_h[2] * cartesian_h[2] *
                                            rotated_us_ax[u_off + 2] +
                                        2.0 * (cartesian_h[0] * cartesian_h[1] *
                                                   rotated_us_ax[u_off + 3] +
                                               cartesian_h[0] * cartesian_h[2] *
                                                   rotated_us_ax[u_off + 4] +
                                               cartesian_h[1] * cartesian_h[2] *
                                                   rotated_us_ax[u_off + 5])));
                    }

                    const auto type_i =
                        atom_to_type_map_ax[used_atom_indices_ax[atom_i]];

                    // spherical (HC-IAM) types have nl = 0: no deformation
                    // term and no local frame
                    const int nl = type_max_l_ax[type_i] + 1;
                    sycl::vec<REAL, 3> h(0.0);
                    if (nl > 0) {
                        auto sym_op_mult_col0 =
                            sym_op_mults_column0_ax[symOpIdx];
                        auto sym_op_mult_col1 =
                            sym_op_mults_column1_ax[symOpIdx];
                        auto sym_op_mult_col2 =
                            sym_op_mults_column2_ax[symOpIdx];
                        auto local_coordinate_system_col0 =
                            local_coordinate_systems_column0_ax
                                [used_atom_indices_ax[atom_i]];
                        auto local_coordinate_system_col1 =
                            local_coordinate_systems_column1_ax
                                [used_atom_indices_ax[atom_i]];
                        auto local_coordinate_system_col2 =
                            local_coordinate_systems_column2_ax
                                [used_atom_indices_ax[atom_i]];
                        auto h_times_sym =
                            vector_times_matrix(h_versor,
                                                sym_op_mult_col0,
                                                sym_op_mult_col1,
                                                sym_op_mult_col2);
                        h = vector_times_matrix(h_times_sym,
                                                local_coordinate_system_col0,
                                                local_coordinate_system_col1,
                                                local_coordinate_system_col2);
                    }

                    std::complex<REAL> dval;
                    const int used_wfn_i = used_wfn_type_combo_ax
                        [atom_to_used_wfn_type_combo_ax[atom_i]][0];
                    const int p_lm_off = type_p_lm_offsets_ax[type_i];
                    for (int l = 0; l < nl; l++) {
                        // may be ordered differently than in publication
                        // because the publication doesn't seem to have a
                        // consistent ordering of arguments passed to g
                        REAL def_valence_pow_l =
                            def_valence_pows_ax[wfn_param_metas_ax[used_wfn_i]
                                                    .def_valence_pow_off +
                                                l];
                        const REAL multPerL = gFunction_sycl(
                            l,
                            def_valence_pow_l + 2,
                            h_length / type_kappa_def_valence_ax[type_i],
                            wfn_def_valence_exp_ax[wfn_i]);

                        REAL sumPerM = 0.0;
                        for (int m = -l; m <= l; m++) {
                            sumPerM +=
                                type_p_lm_ax[p_lm_off + l * l + (m + l)] *
                                densityNormalizedSycl(h, l, m);
                        }
                        dval += n_value_ax[n_offset_ax[wfn_i] + l] *
                                (multPerL * sumPerM);
                    }

                    // Mott-Bethe, as in Engine3; anomalous is not converted
                    std::complex<REAL> atomic_ff = dval + f_core + val;
                    if (electron) {
                        const int true_atom = used_atom_indices_ax[atom_i];
                        if (h_length < 1e-10)
                            atomic_ff = electron_f000_ax[true_atom];
                        else
                            atomic_ff =
                                0.023934 *
                                (atomic_numbers_ax[true_atom] - atomic_ff) /
                                (0.25 * h_length_sq);
                    }
                    atomic_ff += anomalous;

                    perAtomF += symOpFMult * localF * atomic_ff;

                    auto col0 = sym_op_mults_column0_ax[symOpIdx];
                    auto col1 = sym_op_mults_column1_ax[symOpIdx];
                    auto col2 = sym_op_mults_column2_ax[symOpIdx];
                    const auto h_rot =
                        vector_times_matrix(cartesian_h, col0, col1, col2);

                    if (derivativesSwitch.d_adp and not iso) {
                        const std::array<REAL, 6> d_adp_p_part = {
                            h_rot[0] * h_rot[0],
                            h_rot[1] * h_rot[1],
                            h_rot[2] * h_rot[2],
                            h_rot[0] * h_rot[1] * 2,
                            h_rot[0] * h_rot[2] * 2,
                            h_rot[1] * h_rot[2] * 2};
                        for (int i = 0; i < 6; i++) {
                            d_adp_p[i] += d_adp_p_part[i] * symOpFMult *
                                          localF * atomic_ff;
                        }
                    }
                    if (derivativesSwitch.d_xyz) {
                        for (int i = 0; i < 3; i++) {
                            d_xyz_p[i] +=
                                h_rot[i] * symOpFMult * localF * atomic_ff;
                        }
                    }
                }
                f_acc +=
                    perAtomF *
                    atomic_occupancy_ax[used_atom_indices_ax[atom_i]] *
                    atomic_multiplicity_factor_ax[used_atom_indices_ax[atom_i]];

                if (derivativesSwitch.d_xyz) {
                    for (int i = 0; i < 3; i++) {
                        auto ref = sycl::atomic_ref<
                            REAL,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope_device,
                            sycl::access::address_space::global_space>(
                            atomic_position_derivatives_ax
                                [used_atom_indices_ax[atom_i]][i]);
                        ref.fetch_sub(
                            (dtarget_df_ax[id].real() * d_xyz_p[i].imag() +
                             dtarget_df_ax[id].imag() * d_xyz_p[i].real()) *
                            atomic_occupancy_ax[used_atom_indices_ax[atom_i]] *
                            atomic_multiplicity_factor_ax
                                [used_atom_indices_ax[atom_i]] *
                            two_pi);
                    }
                }
                if (derivativesSwitch.d_adp) {
                    if (iso) {
                        const auto d_adp_part = perAtomF * square(h_length);
                        auto ref = sycl::atomic_ref<
                            REAL,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope_device,
                            sycl::access::address_space::global_space>(
                            adp_derivatives_ax[used_atom_indices_ax[atom_i]]
                                              [0]);
                        ref.fetch_add(
                            (d_adp_part.imag() * dtarget_df_ax[id].imag() -
                             d_adp_part.real() * dtarget_df_ax[id].real()) *
                            two_pi_squared *
                            atomic_occupancy_ax[used_atom_indices_ax[atom_i]] *
                            atomic_multiplicity_factor_ax
                                [used_atom_indices_ax[atom_i]]);
                    } else {
                        for (int i = 0; i < 6; i++) {
                            auto ref = sycl::atomic_ref<
                                REAL,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope_device,
                                sycl::access::address_space::global_space>(
                                adp_derivatives_ax[used_atom_indices_ax[atom_i]]
                                                  [i]);
                            ref.fetch_add(
                                (d_adp_p[i].imag() * dtarget_df_ax[id].imag() -
                                 d_adp_p[i].real() * dtarget_df_ax[id].real()) *
                                two_pi_squared *
                                atomic_occupancy_ax
                                    [used_atom_indices_ax[atom_i]] *
                                atomic_multiplicity_factor_ax
                                    [used_atom_indices_ax[atom_i]]);
                        }
                    }
                }
                if (derivativesSwitch.d_occ) {
                    const auto d_occ_part = perAtomF *
                                            atomic_multiplicity_factor_ax
                                                [used_atom_indices_ax[atom_i]];
                    auto ref = sycl::atomic_ref<
                        REAL,
                        sycl::memory_order::relaxed,
                        sycl::memory_scope_device,
                        sycl::access::address_space::global_space>(
                        occupancy_derivatives_ax[used_atom_indices_ax[atom_i]]);
                    ref.fetch_add(d_occ_part.real() * dtarget_df_ax[id].real() -
                                  d_occ_part.imag() * dtarget_df_ax[id].imag());
                }
            }
            f_ax[id] = f_acc;
        });
    });

    sycl::host_accessor f_ax(f_buf, sycl::read_only);
    sycl::host_accessor adp_derivatives_ax(adp_derivatives_buf,
                                           sycl::read_only);
    sycl::host_accessor occupancy_derivatives_ax(occupancy_derivatives_buf,
                                                 sycl::read_only);
    sycl::host_accessor atomic_position_derivatives_ax(
        atomic_position_derivatives_buf, sycl::read_only);

    for (int i = 0; i < hklCount; ++i) f[i] = f_ax[i];
    for (int i = 0; i < dTarget_dparam.size(); ++i) {
        dTarget_dparam[i].occupancy_derivatives = occupancy_derivatives_ax[i];
        const auto adp = adp_derivatives_ax[i];
        for (int j = 0; j < atomic_displacement_parameters[i].size(); ++j)
            dTarget_dparam[i].adp_derivatives[j] = adp[j];
        for (int j = 0; j < 3; ++j)
            dTarget_dparam[i].atomic_position_derivatives[j] =
                atomic_position_derivatives_ax[i][j];
    }
}

// -----------------------------------------------------------------------------
// GPU-MIX (R = float) and the intermediate variant (R = double): the rebuilt
// kernel. Pair arithmetic in R; sums over atoms and over reflections are
// accumulated in FP64. TABLE selects radial functions interpolated from tables
// built in FP64 (true) or evaluated in FP64 once per reflection and radial set
// (false).
// -----------------------------------------------------------------------------

// bits of the integer part of a fractional coordinate; h * x_hi is computed in
// uint32 arithmetic, exact modulo 2^kFracBits for any Miller index
constexpr int kFracBits = 20;
constexpr double kFracScale = 1.0 / double(1 << kFracBits);
// Mott-Bethe constant, as in Engine3
constexpr double kMottBethe = 0.023934;
// GPU-MIX with electron scattering computes reflections with d >= this (A) in
// FP64: the kMottBethe q / s^2 terms of charged atom types grow far above |F|
// at low angle and cancel in F, so their FP32 rounding dominates the error
constexpr double kElectronFp64MinD = 10.0;
// those reflections are few, so their atom loop is split into this many
// chunks to spread the FP64 work over the device
constexpr int kElectronFp64AtomChunks = 64;
// P_lm with l = 1..4 per radial set, (l, m) at l * l - 1 + l + m
constexpr int kPlmStride = 24;

template <typename R>
struct AtomData {
    int trueIdx;  // index in the input atom list
    int set;      // radial set
    int aniso;    // 1 for anisotropic ADPs
    R uIso;       // isotropic U, premultiplied by 2 pi^2
    R uIsoLo;     // uIso - R(uIso), for the compensated exponent
    R occMult;    // occupancy * multiplicity factor
    R mult;       // multiplicity factor
    R anomRe;
    R anomIm;
};

// fractional coordinate of a symmetry copy of an atom, reduced mod 1:
// x = hi * 2^-kFracBits + lo
template <typename R>
struct PhaseData {
    int32_t hi[3];
    R lo[3];
};

// FP64 parameters of a radial set: wave function, atom type and, with
// electron scattering, atomic number
struct RadialSetParams {
    int coreOff;
    int coreN;
    int valOff;
    int valN;
    int maxL;
    int defPow[5];
    double kappaSph;
    double pVal4pi;
    double kappaDef;
    double zetaDef;
    double z;
    // 4 pi N_l times the real (even l) or imaginary (odd l) part of i^l; the
    // l = 0 entry also carries the density-normalised P00
    double defCoef[5];
};

struct Mat3 {
    double m[9];  // row-major
};

// FP64 radial terms of a set at |h| = h: sph = f_core + P_val f_val + the
// l = 0 deformation term, c[l] = defCoef[l] g_l for l = 1..maxL
template <typename P, typename C, typename E, typename W>
inline void radialFp64(const P &p, const C &coeff, const E &expo, const W &pows,
                       double h, double &sph, double (&c)[5]) {
    double core = 0.0;
    for (int k = 0; k < p.coreN; k++)
        core +=
            coeff[p.coreOff + k] *
            gFunction_sycl(0, pows[p.coreOff + k] + 2, h, expo[p.coreOff + k]);
    double val = 0.0;
    const double hVal = h / p.kappaSph;
    for (int k = 0; k < p.valN; k++)
        val +=
            coeff[p.valOff + k] *
            gFunction_sycl(0, pows[p.valOff + k] + 2, hVal, expo[p.valOff + k]);
    sph = four_pi * core + p.pVal4pi * val;
    const double hDef = h / p.kappaDef;
    for (int l = 0; l < 5; l++) c[l] = 0.0;
    for (int l = 0; l <= p.maxL; l++)
        c[l] =
            p.defCoef[l] * gFunction_sycl(l, p.defPow[l] + 2, hDef, p.zetaDef);
    sph += c[0];
}

// electron scattering: s^2 f_e = kMottBethe (Z - f_x), for the spherical term
// and (without Z) for the deformation terms
inline void mottBetheTimesS2(double z, double &sph, double (&c)[5]) {
    sph = kMottBethe * (z - sph);
    for (int l = 1; l < 5; l++) c[l] *= -kMottBethe;
}

// s[l] = sum_m p(l, m) y_lm(x, y, z) for l = 1..maxL, where y_lm are the
// polynomials of polynomialSycl and p already holds the density normalisation
template <typename R, typename Acc>
inline void multipoleSums(R x, R y, R z, int maxL, const Acc &p, size_t o,
                          R (&s)[5]) {
    s[1] = p[o] * y + p[o + 1] * z + p[o + 2] * x;
    if (maxL < 2) return;
    const R xx = x * x;
    const R yy = y * y;
    const R zz = z * z;
    s[2] = p[o + 3] * x * y + p[o + 4] * y * z + p[o + 5] * (R(3) * zz - R(1)) +
           p[o + 6] * x * z + p[o + 7] * (xx - yy);
    if (maxL < 3) return;
    s[3] = p[o + 8] * (R(3) * xx - yy) * y + p[o + 9] * x * y * z +
           p[o + 10] * y * (R(5) * zz - R(1)) +
           p[o + 11] * z * (R(5) * zz - R(3)) +
           p[o + 12] * x * (R(5) * zz - R(1)) + p[o + 13] * (xx - yy) * z +
           p[o + 14] * (xx - R(3) * yy) * x;
    if (maxL < 4) return;
    s[4] = p[o + 15] * x * y * (xx - yy) +
           p[o + 16] * (R(3) * xx - yy) * y * z +
           p[o + 17] * x * y * (R(7) * zz - R(1)) +
           p[o + 18] * y * z * (R(7) * zz - R(3)) +
           p[o + 19] * (zz * (R(35) * zz - R(30)) + R(3)) +
           p[o + 20] * x * z * (R(7) * zz - R(3)) +
           p[o + 21] * (xx - yy) * (R(7) * zz - R(1)) +
           p[o + 22] * (xx - R(3) * yy) * x * z +
           p[o + 23] * (xx * (xx - R(3) * yy) - yy * (R(3) * xx - yy));
}

template <typename Acc>
inline void atomicAddDouble(const Acc &acc, size_t i, double value) {
    sycl::atomic_ref<double,
                     sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(acc[i])
        .fetch_add(value);
}

// buffers may not be empty: an unused one gets a single element
template <typename T>
sycl::buffer<T> bufferOf(std::vector<T> &values) {
    if (values.empty()) values.resize(1);
    return sycl::buffer<T>(values.begin(), values.end());
}

// Computes the reflections in.hkl_indices[reflections[i]]: writes their F and
// adds their contributions to dTarget_dparam, so that subsets of the
// reflections can run in different precisions. With atomChunks > 1 each
// reflection is computed by atomChunks work-items, one per contiguous chunk of
// the atom list, and the partial F are summed on the host.
template <typename R, bool TABLE>
void calculateSF_sycl_rebuilt(
    const SyclInputs &in, const std::vector<int> &reflections, int atomChunks,
    const sf_engine_data_types::Engine4Settings &settings,
    std::vector<std::complex<REAL>> &f,
    std::vector<TargetFunctionAtomicParamDerivatives> &dTarget_dparam) {
    const int hklCount = reflections.size();
    if (hklCount == 0) return;
    const int nAtoms = in.nAtoms;
    const int nSymOps = in.nSymOps;
    const int nMults = in.symOpMultCount;
    const int trueNAtoms = in.trueNAtoms;
    const bool electron = in.electron;
    const bool dXyz = in.derivativesSwitch.d_xyz;
    const bool dAdp = in.derivativesSwitch.d_adp;
    const bool dOcc = in.derivativesSwitch.d_occ;
    const bool anyDerivative = dXyz || dAdp || dOcc;
    const int tileSize = settings.tileSize;
    const int gridN = settings.radialGridSize;

    // radial sets (wave function, type and, for electron scattering, Z); the
    // atoms of a set are contiguous in the kernel's atom loop, so radial terms
    // are evaluated once per (reflection, set)
    std::vector<int> usedSet(nAtoms);
    std::vector<std::array<int, 3>> setKeys;
    std::vector<int> setFirstAtom;
    {
        std::map<std::array<int, 3>, int> setIndex;
        for (int a = 0; a < nAtoms; a++) {
            const int atom = in.usedAtomIndices[a];
            const std::array<int, 3> key = {
                in.atom_to_wfn_map[atom],
                in.atom_to_type_map[atom],
                electron ? in.atomic_numbers[atom] : 0};
            auto it = setIndex.find(key);
            if (it == setIndex.end()) {
                it = setIndex.emplace(key, int(setKeys.size())).first;
                setKeys.push_back(key);
                setFirstAtom.push_back(atom);
            }
            usedSet[a] = it->second;
        }
    }
    const int nSets = setKeys.size();
    std::vector<int> order(nAtoms);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return usedSet[a] < usedSet[b];
    });

    std::vector<int> setMaxL(nSets);
    std::vector<R> setPlm(size_t(nSets) * kPlmStride, R(0));
    std::vector<R> setF000(nSets, R(0));
    std::vector<RadialSetParams> setParams(nSets);
    std::vector<double> termCoeff;
    std::vector<double> termExp;
    std::vector<int> termPow;
    int maxLAll = 0;
    for (int s = 0; s < nSets; s++) {
        const auto &wfn = in.wfnParams[setKeys[s][0]];
        const auto &type = in.typeParams[setKeys[s][1]];
        const int maxL = in.typeMaxL[setKeys[s][1]];
        setMaxL[s] = maxL;
        maxLAll = std::max(maxLAll, maxL);
        for (int l = 1; l <= maxL; l++)
            for (int m = -l; m <= l; m++)
                setPlm[size_t(s) * kPlmStride + l * l - 1 + l + m] =
                    R(type.p_lm[l][l + m] *
                      real_spherical_harmonics::densityNormalizationMultipliers
                          [l][l + m]);
        if (electron) setF000[s] = R(in.electronF000[setFirstAtom[s]]);

        RadialSetParams &p = setParams[s];
        p.coreOff = termCoeff.size();
        p.coreN = wfn.core_coeff.size();
        for (int k = 0; k < p.coreN; k++) {
            termCoeff.push_back(wfn.core_coeff[k]);
            termExp.push_back(wfn.core_exp[k]);
            termPow.push_back(wfn.core_pow[k]);
        }
        p.valOff = termCoeff.size();
        p.valN = wfn.valence_coeff.size();
        for (int k = 0; k < p.valN; k++) {
            termCoeff.push_back(wfn.valence_coeff[k]);
            termExp.push_back(wfn.valence_exp[k]);
            termPow.push_back(wfn.valence_pow[k]);
        }
        p.maxL = maxL;
        p.kappaSph = type.kappa_spherical;
        p.pVal4pi = type.p_val * four_pi;
        p.kappaDef = type.kappa_def_valence;
        p.zetaDef = wfn.def_valence_exp;
        p.z = setKeys[s][2];
        for (int l = 0; l < 5; l++) {
            p.defPow[l] = 0;
            p.defCoef[l] = 0.0;
        }
        const auto &n = in.N[setKeys[s][0]];
        for (int l = 0; l <= maxL; l++) {
            p.defPow[l] = wfn.def_valence_pow[l];
            p.defCoef[l] = (l % 2 == 0) ? n[l].real() : n[l].imag();
        }
        if (maxL >= 0)
            p.defCoef[0] *=
                type.p_lm[0][0] *
                real_spherical_harmonics::densityNormalizationMultipliers[0][0];
    }
    const int nCols = 1 + maxLAll;

    const Matrix3d f2cMatrix = in.recUnitCell.getFractionalToCartesianMatrix();
    Mat3 f2c;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) f2c.m[3 * i + j] = f2cMatrix(i, j);

    // symmetry operations grouped by rotation, as in the FP64 kernel
    std::vector<int> multStart(nMults + 1, 0);
    for (int op = 0; op < nSymOps; op++) multStart[in.symOpToMult[op] + 1]++;
    for (int m = 0; m < nMults; m++) multStart[m + 1] += multStart[m];
    std::vector<int> multOps(nSymOps);
    {
        std::vector<int> next(multStart.begin(), multStart.end() - 1);
        for (int op = 0; op < nSymOps; op++)
            multOps[next[in.symOpToMult[op]]++] = op;
    }
    std::vector<R> multRot(size_t(nMults) * 9);
    for (int m = 0; m < nMults; m++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                multRot[size_t(m) * 9 + 3 * i + j] = R(in.symOpMults[m](i, j));

    std::vector<AtomData<R>> atoms(nAtoms);
    std::vector<PhaseData<R>> phases(size_t(nAtoms) * nSymOps);
    std::vector<R> adps(size_t(nAtoms) * nMults * 6, R(0));
    // remainders of rounding U to R, for the compensated exponent
    std::vector<R> adpsLo(size_t(nAtoms) * nMults * 6, R(0));
    std::vector<R> frames(size_t(nAtoms) * nMults * 9, R(0));
    for (int a = 0; a < nAtoms; a++) {
        const int used = order[a];
        const int atom = in.usedAtomIndices[used];
        const auto &adp = in.atomic_displacement_parameters[atom];
        const std::complex<REAL> anomalous =
            in.anomalous_dispersion.empty()
                ? in.wfnParams[in.atom_to_wfn_map[atom]].anomalous_scattering
                : in.anomalous_dispersion[atom];
        AtomData<R> &d = atoms[a];
        d.trueIdx = atom;
        d.set = usedSet[used];
        d.aniso = adp.size() == 6;
        d.uIso = adp.size() == 1 ? R(adp[0]) : R(0);
        d.uIsoLo = adp.size() == 1 ? R(adp[0] - double(d.uIso)) : R(0);
        d.occMult =
            R(in.atomic_occupancy[atom] * in.atomic_multiplicity_factor[atom]);
        d.mult = R(in.atomic_multiplicity_factor[atom]);
        d.anomRe = R(anomalous.real());
        d.anomIm = R(anomalous.imag());

        // fractional coordinates of the symmetry copies: h_cart . y = hkl . x
        // with x = f2c^T y, so x can be reduced mod 1
        const Vector3<REAL> &r = in.atomicPositions[atom];
        for (int j = 0; j < nSymOps; j++) {
            const auto &op = in.symOps[multOps[j]];
            const Vector3<REAL> y = op.rotation * r + op.translation;
            PhaseData<R> &ph = phases[size_t(a) * nSymOps + j];
            for (int k = 0; k < 3; k++) {
                double x = f2cMatrix(0, k) * y[0] + f2cMatrix(1, k) * y[1] +
                           f2cMatrix(2, k) * y[2];
                x -= std::floor(x);
                const double scaled = x * double(1 << kFracBits);
                const double hi = std::nearbyint(scaled);
                ph.hi[k] = int32_t(hi);
                ph.lo[k] = R((scaled - hi) * kFracScale);
            }
        }
        for (int m = 0; m < nMults; m++) {
            if (d.aniso) {
                const Matrix3<REAL> &u = in.rotatedUs[used][m];
                const double values[6] = {
                    u(0, 0), u(1, 1), u(2, 2), u(0, 1), u(0, 2), u(1, 2)};
                const size_t o = (size_t(a) * nMults + m) * 6;
                for (int k = 0; k < 6; k++) {
                    adps[o + k] = R(values[k]);
                    adpsLo[o + k] = R(values[k] - double(adps[o + k]));
                }
            }
            if (setMaxL[d.set] >= 1) {
                // local direction = (S L)^T h_versor
                const Matrix3<REAL> frame =
                    in.symOpMults[m] * in.local_coordinate_systems[atom];
                R *dst = &frames[(size_t(a) * nMults + m) * 9];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) dst[3 * i + j] = R(frame(i, j));
            }
        }
    }

    // radial tables on a grid uniform in |h| from 0 to past the largest |h|;
    // every column is even in |h|, so the point below 0 mirrors point 1
    double hMax = 0.0;
    for (const int r : reflections) {
        const auto &hkl = in.hkl_indices[r];
        double h2 = 0.0;
        for (int i = 0; i < 3; i++) {
            const double c = f2c.m[3 * i] * hkl[0] + f2c.m[3 * i + 1] * hkl[1] +
                             f2c.m[3 * i + 2] * hkl[2];
            h2 += c * c;
        }
        hMax = std::max(hMax, std::sqrt(h2));
    }
    const double dh = hMax > 0.0 ? hMax / (gridN - 3) : 1.0;
    const R invDh = R(1.0 / dh);
    std::vector<R> table;
    if constexpr (TABLE) {
        table.assign(size_t(nSets) * nCols * gridN, R(0));
        for (int s = 0; s < nSets; s++) {
            const RadialSetParams &p = setParams[s];
            for (int j = 0; j < gridN; j++) {
                // the first row stands for h = 0: limit at |h| = 1e-8
                const double h = j == 0 ? 1e-8 : j * dh;
                double sph;
                double c[5];
                radialFp64(p, termCoeff, termExp, termPow, h, sph, c);
                if (electron) mottBetheTimesS2(p.z, sph, c);
                table[size_t(s) * nCols * gridN + j] = R(sph);
                double hl = 1.0;
                for (int l = 1; l <= p.maxL; l++) {
                    hl *= h;
                    table[(size_t(s) * nCols + l) * gridN + j] = R(c[l] / hl);
                }
            }
        }
    }

    std::vector<int32_t> hklFlat(size_t(hklCount) * 3);
    for (int i = 0; i < hklCount; i++)
        for (int k = 0; k < 3; k++)
            hklFlat[3 * size_t(i) + k] = in.hkl_indices[reflections[i]][k];
    std::vector<double> dTarget;
    if (anyDerivative) {
        dTarget.resize(size_t(hklCount) * 2);
        for (int i = 0; i < hklCount; i++) {
            dTarget[2 * size_t(i)] = in.dTarget_df[reflections[i]].real();
            dTarget[2 * size_t(i) + 1] = in.dTarget_df[reflections[i]].imag();
        }
    }
    std::vector<double> dXyzSum(size_t(trueNAtoms) * 3, 0.0);
    std::vector<double> dAdpSum(size_t(trueNAtoms) * 6, 0.0);
    std::vector<double> dOccSum(size_t(trueNAtoms), 0.0);

    auto hkl_buf = bufferOf(hklFlat);
    auto dtarget_buf = bufferOf(dTarget);
    auto atom_buf = bufferOf(atoms);
    auto phase_buf = bufferOf(phases);
    auto adp_buf = bufferOf(adps);
    auto adp_lo_buf = bufferOf(adpsLo);
    auto frame_buf = bufferOf(frames);
    auto mult_start_buf = bufferOf(multStart);
    auto mult_rot_buf = bufferOf(multRot);
    auto set_max_l_buf = bufferOf(setMaxL);
    auto set_plm_buf = bufferOf(setPlm);
    auto set_f000_buf = bufferOf(setF000);
    auto set_params_buf = bufferOf(setParams);
    auto term_coeff_buf = bufferOf(termCoeff);
    auto term_exp_buf = bufferOf(termExp);
    auto term_pow_buf = bufferOf(termPow);
    auto table_buf = bufferOf(table);
    auto d_xyz_buf = bufferOf(dXyzSum);
    auto d_adp_buf = bufferOf(dAdpSum);
    auto d_occ_buf = bufferOf(dOccSum);
    // the reflections are padded to whole work-groups, once per atom chunk, so
    // that a sub-group always walks a single chunk
    constexpr size_t wgSize = 128;
    const size_t chunkItems = (size_t(hklCount) + wgSize - 1) / wgSize * wgSize;
    const size_t globalSize = chunkItems * atomChunks;
    sycl::buffer<double> f_buf{
        sycl::range<1>(size_t(hklCount) * atomChunks * 2)};

    sycl::queue queue;

    queue.submit([&](sycl::handler &cgh) {
        sycl::accessor hkl_ax(hkl_buf, cgh, sycl::read_only);
        sycl::accessor dtarget_ax(dtarget_buf, cgh, sycl::read_only);
        sycl::accessor atom_ax(atom_buf, cgh, sycl::read_only);
        sycl::accessor phase_ax(phase_buf, cgh, sycl::read_only);
        sycl::accessor adp_ax(adp_buf, cgh, sycl::read_only);
        sycl::accessor adp_lo_ax(adp_lo_buf, cgh, sycl::read_only);
        sycl::accessor frame_ax(frame_buf, cgh, sycl::read_only);
        sycl::accessor mult_start_ax(mult_start_buf, cgh, sycl::read_only);
        sycl::accessor mult_rot_ax(mult_rot_buf, cgh, sycl::read_only);
        sycl::accessor set_max_l_ax(set_max_l_buf, cgh, sycl::read_only);
        sycl::accessor set_plm_ax(set_plm_buf, cgh, sycl::read_only);
        sycl::accessor set_f000_ax(set_f000_buf, cgh, sycl::read_only);
        sycl::accessor set_params_ax(set_params_buf, cgh, sycl::read_only);
        sycl::accessor term_coeff_ax(term_coeff_buf, cgh, sycl::read_only);
        sycl::accessor term_exp_ax(term_exp_buf, cgh, sycl::read_only);
        sycl::accessor term_pow_ax(term_pow_buf, cgh, sycl::read_only);
        sycl::accessor table_ax(table_buf, cgh, sycl::read_only);
        sycl::accessor f_ax(f_buf, cgh, sycl::write_only, sycl::no_init);
        sycl::accessor d_xyz_ax(d_xyz_buf, cgh, sycl::read_write);
        sycl::accessor d_adp_ax(d_adp_buf, cgh, sycl::read_write);
        sycl::accessor d_occ_ax(d_occ_buf, cgh, sycl::read_write);

        cgh.parallel_for<Engine4RebuiltKernel<R, TABLE>>(
            sycl::nd_range<1>(globalSize, wgSize), [=](sycl::nd_item<1> item) {
                const auto sg = item.get_sub_group();
                const size_t gid = item.get_global_id(0);
                const int chunk = int(gid / chunkItems);
                const size_t rid = gid % chunkItems;
                const bool valid = rid < size_t(hklCount);
                // padding work-items repeat the last reflection with dT/dF = 0,
                // so that they take part in the sub-group reductions
                const size_t id = valid ? rid : size_t(hklCount) - 1;
                const int hh = hkl_ax[3 * id];
                const int kk = hkl_ax[3 * id + 1];
                const int ll = hkl_ax[3 * id + 2];

                // reflection geometry in FP64, then in R
                double hcd[3];
                for (int i = 0; i < 3; i++)
                    hcd[i] = f2c.m[3 * i] * hh + f2c.m[3 * i + 1] * kk +
                             f2c.m[3 * i + 2] * ll;
                const double h2d =
                    hcd[0] * hcd[0] + hcd[1] * hcd[1] + hcd[2] * hcd[2];
                const double hd = sycl::sqrt(h2d);
                R hc[3];
                R hv[3];
                for (int i = 0; i < 3; i++) {
                    hc[i] = R(hcd[i]);
                    hv[i] = hd > 1e-12 ? R(hcd[i] / hd) : R(0);
                }
                const R h2 = R(h2d);
                // |h|^2 and the products h_i h_j (off-diagonal ones doubled)
                // as unevaluated sums hi + lo, for the exponent of the
                // temperature factor
                const double qd[6] = {hcd[0] * hcd[0],
                                      hcd[1] * hcd[1],
                                      hcd[2] * hcd[2],
                                      2.0 * hcd[0] * hcd[1],
                                      2.0 * hcd[0] * hcd[2],
                                      2.0 * hcd[1] * hcd[2]};
                R qHi[6];
                R qLo[6];
                for (int k = 0; k < 6; k++) {
                    qHi[k] = R(qd[k]);
                    qLo[k] = R(qd[k] - double(qHi[k]));
                }
                const R h2Lo = R(h2d - double(h2));
                const bool at000 = electron && hd < 1e-10;
                const double invS2 = (electron && !at000) ? 4.0 / h2d : 1.0;
                R dtRe = R(0);
                R dtIm = R(0);
                if (anyDerivative && valid) {
                    dtRe = R(dtarget_ax[2 * id]);
                    dtIm = R(dtarget_ax[2 * id + 1]);
                }

                // Catmull-Rom points and weights depend only on |h|
                int ti[4] = {0, 0, 0, 0};
                R tw[4] = {R(0), R(0), R(0), R(0)};
                R hp[5] = {R(1), R(0), R(0), R(0), R(0)};
                if constexpr (TABLE) {
                    const R hl = R(hd);
                    const R x = hl * invDh;
                    int i = int(x);
                    i = i < 0 ? 0 : (i > gridN - 3 ? gridN - 3 : i);
                    const R t = x - R(i);
                    ti[0] = i == 0 ? 1 : i - 1;
                    ti[1] = i;
                    ti[2] = i + 1;
                    ti[3] = i + 2;
                    tw[0] = R(0.5) * t * (t * (R(2) - t) - R(1));
                    tw[1] = R(0.5) * (R(2) + t * t * (R(3) * t - R(5)));
                    tw[2] = R(0.5) * t * (R(1) + t * (R(4) - R(3) * t));
                    tw[3] = R(0.5) * t * t * (t - R(1));
                    hp[1] = hl;
                    hp[2] = h2;
                    hp[3] = h2 * hl;
                    hp[4] = h2 * h2;
                }

                double fRe = 0.0;
                double fIm = 0.0;
                R tileRe = R(0);
                R tileIm = R(0);
                int tileN = 0;
                int curSet = -1;
                int maxL = -1;
                R sph = R(0);
                R c[5] = {R(0), R(0), R(0), R(0), R(0)};

                // with derivatives, sub-groups start the atom loop at
                // different atoms: walking it in step, they would queue their
                // FP64 atomics on the same addresses
                const int atomBegin = int(size_t(nAtoms) * chunk / atomChunks);
                const int atomCount =
                    int(size_t(nAtoms) * (chunk + 1) / atomChunks) - atomBegin;
                int atomStart = 0;
                if (anyDerivative && atomCount > 0) {
                    const size_t sgIndex =
                        item.get_group_linear_id() * sg.get_group_range()[0] +
                        sg.get_group_linear_id();
                    atomStart = int((sgIndex * 7919) % size_t(atomCount));
                }
                for (int n = 0; n < atomCount; n++) {
                    const int a = atomBegin + (atomStart + n < atomCount
                                                   ? atomStart + n
                                                   : atomStart + n - atomCount);
                    const AtomData<R> at = atom_ax[a];
                    if (at.set != curSet) {
                        // radial terms, once per (reflection, radial set)
                        curSet = at.set;
                        maxL = set_max_l_ax[curSet];
                        for (int l = 1; l < 5; l++) c[l] = R(0);
                        if (at000) {
                            sph = set_f000_ax[curSet];
                            maxL = 0;
                        } else if constexpr (TABLE) {
                            const R scale = R(invS2);
                            for (int l = 0; l <= (maxL > 0 ? maxL : 0); l++) {
                                const size_t base =
                                    (size_t(curSet) * nCols + l) * gridN;
                                const R v = (tw[0] * table_ax[base + ti[0]] +
                                             tw[1] * table_ax[base + ti[1]] +
                                             tw[2] * table_ax[base + ti[2]] +
                                             tw[3] * table_ax[base + ti[3]]) *
                                            hp[l] * scale;
                                if (l == 0)
                                    sph = v;
                                else
                                    c[l] = v;
                            }
                        } else {
                            double s;
                            double cd[5];
                            radialFp64(set_params_ax[curSet],
                                       term_coeff_ax,
                                       term_exp_ax,
                                       term_pow_ax,
                                       hd,
                                       s,
                                       cd);
                            if (electron)
                                mottBetheTimesS2(
                                    set_params_ax[curSet].z, s, cd);
                            sph = R(s * invS2);
                            for (int l = 1; l <= maxL; l++)
                                c[l] = R(cd[l] * invS2);
                        }
                    }

                    // in FP32 a relative error u of the exponent x becomes an
                    // error u x of exp(-x), large at high resolution; the
                    // rounding errors of x are kept in xLo instead
                    R tIso = R(0);
                    if (!at.aniso) {
                        if constexpr (std::is_same_v<R, float>) {
                            const R x = at.uIso * h2;
                            const R xLo = sycl::fma(at.uIso, h2, -x) +
                                          at.uIso * h2Lo + at.uIsoLo * h2;
                            tIso = sycl::exp(-x) * (R(1) - xLo);
                        } else {
                            tIso = sycl::exp(-at.uIso * h2);
                        }
                    }
                    R fatRe = R(0);
                    R fatIm = R(0);
                    R dxRe[3] = {R(0), R(0), R(0)};
                    R dxIm[3] = {R(0), R(0), R(0)};
                    R daRe[6] = {R(0), R(0), R(0), R(0), R(0), R(0)};
                    R daIm[6] = {R(0), R(0), R(0), R(0), R(0), R(0)};
                    for (int m = 0; m < nMults; m++) {
                        // phase factors of the operations sharing rotation m
                        R phRe = R(0);
                        R phIm = R(0);
                        for (int j = mult_start_ax[m]; j < mult_start_ax[m + 1];
                             j++) {
                            const PhaseData<R> pd =
                                phase_ax[size_t(a) * nSymOps + j];
                            const uint32_t hi =
                                uint32_t(hh) * uint32_t(pd.hi[0]) +
                                uint32_t(kk) * uint32_t(pd.hi[1]) +
                                uint32_t(ll) * uint32_t(pd.hi[2]);
                            // the low kFracBits bits, sign-extended: phase of
                            // the integer parts in cycles, in [-1/2, 1/2)
                            const int32_t hiFrac =
                                int32_t(hi << (32 - kFracBits)) >>
                                (32 - kFracBits);
                            const R t = R(hiFrac) * R(kFracScale) +
                                        (R(hh) * pd.lo[0] + R(kk) * pd.lo[1] +
                                         R(ll) * pd.lo[2]);
                            phRe += sycl::cospi(R(2) * t);
                            phIm += sycl::sinpi(R(2) * t);
                        }

                        R tf = tIso;
                        if (at.aniso) {
                            const size_t o = (size_t(a) * nMults + m) * 6;
                            if constexpr (std::is_same_v<R, float>) {
                                // compensated dot product U . q (Dot2 of
                                // Ogita, Rump and Oishi)
                                R x = adp_ax[o] * qHi[0];
                                R xLo = sycl::fma(adp_ax[o], qHi[0], -x) +
                                        adp_ax[o] * qLo[0] +
                                        adp_lo_ax[o] * qHi[0];
                                for (int k = 1; k < 6; k++) {
                                    const R u = adp_ax[o + k];
                                    const R p = u * qHi[k];
                                    const R t = x + p;
                                    const R z = t - x;
                                    xLo += (x - (t - z)) + (p - z) +
                                           sycl::fma(u, qHi[k], -p) +
                                           u * qLo[k] +
                                           adp_lo_ax[o + k] * qHi[k];
                                    x = t;
                                }
                                tf = sycl::exp(-x) * (R(1) - xLo);
                            } else {
                                tf = sycl::exp(
                                    -(hc[0] * hc[0] * adp_ax[o] +
                                      hc[1] * hc[1] * adp_ax[o + 1] +
                                      hc[2] * hc[2] * adp_ax[o + 2] +
                                      R(2) * (hc[0] * hc[1] * adp_ax[o + 3] +
                                              hc[0] * hc[2] * adp_ax[o + 4] +
                                              hc[1] * hc[2] * adp_ax[o + 5])));
                            }
                        }

                        R ffRe = sph + at.anomRe;
                        R ffIm = at.anomIm;
                        if (maxL >= 1) {
                            const size_t o = (size_t(a) * nMults + m) * 9;
                            const R x = frame_ax[o] * hv[0] +
                                        frame_ax[o + 3] * hv[1] +
                                        frame_ax[o + 6] * hv[2];
                            const R y = frame_ax[o + 1] * hv[0] +
                                        frame_ax[o + 4] * hv[1] +
                                        frame_ax[o + 7] * hv[2];
                            const R z = frame_ax[o + 2] * hv[0] +
                                        frame_ax[o + 5] * hv[1] +
                                        frame_ax[o + 8] * hv[2];
                            R s[5] = {R(0), R(0), R(0), R(0), R(0)};
                            multipoleSums(x,
                                          y,
                                          z,
                                          maxL,
                                          set_plm_ax,
                                          size_t(curSet) * kPlmStride,
                                          s);
                            ffRe += c[2] * s[2] + c[4] * s[4];
                            ffIm += c[1] * s[1] + c[3] * s[3];
                        }

                        const R aRe = tf * ffRe;
                        const R aIm = tf * ffIm;
                        const R tRe = phRe * aRe - phIm * aIm;
                        const R tIm = phRe * aIm + phIm * aRe;
                        fatRe += tRe;
                        fatIm += tIm;

                        if (dXyz || (dAdp && at.aniso)) {
                            // h rotated as S^T h
                            const size_t o = size_t(m) * 9;
                            R hr[3];
                            for (int i = 0; i < 3; i++)
                                hr[i] = mult_rot_ax[o + i] * hc[0] +
                                        mult_rot_ax[o + 3 + i] * hc[1] +
                                        mult_rot_ax[o + 6 + i] * hc[2];
                            if (dXyz) {
                                for (int i = 0; i < 3; i++) {
                                    dxRe[i] += hr[i] * tRe;
                                    dxIm[i] += hr[i] * tIm;
                                }
                            }
                            if (dAdp && at.aniso) {
                                const R pr[6] = {hr[0] * hr[0],
                                                 hr[1] * hr[1],
                                                 hr[2] * hr[2],
                                                 R(2) * hr[0] * hr[1],
                                                 R(2) * hr[0] * hr[2],
                                                 R(2) * hr[1] * hr[2]};
                                for (int k = 0; k < 6; k++) {
                                    daRe[k] += pr[k] * tRe;
                                    daIm[k] += pr[k] * tIm;
                                }
                            }
                        }
                    }

                    // F: atoms summed in R until a tile holds tileSize pairs
                    tileRe += fatRe * at.occMult;
                    tileIm += fatIm * at.occMult;
                    tileN += nSymOps;
                    if (tileN >= tileSize) {
                        fRe += double(tileRe);
                        fIm += double(tileIm);
                        tileRe = R(0);
                        tileIm = R(0);
                        tileN = 0;
                    }

                    // gradients: this atom's terms summed in R over the
                    // sub-group's reflections, then one FP64 atomic; constant
                    // factors (-2 pi, 2 pi^2) are applied on the host
                    const size_t atom = size_t(at.trueIdx);
                    if (dXyz) {
                        for (int i = 0; i < 3; i++) {
                            const R v = sycl::reduce_over_group(
                                sg,
                                (dtRe * dxIm[i] + dtIm * dxRe[i]) * at.occMult,
                                sycl::plus<R>());
                            if (sg.leader())
                                atomicAddDouble(
                                    d_xyz_ax, 3 * atom + i, double(v));
                        }
                    }
                    if (dAdp) {
                        if (at.aniso) {
                            for (int k = 0; k < 6; k++) {
                                const R v = sycl::reduce_over_group(
                                    sg,
                                    (daIm[k] * dtIm - daRe[k] * dtRe) *
                                        at.occMult,
                                    sycl::plus<R>());
                                if (sg.leader())
                                    atomicAddDouble(
                                        d_adp_ax, 6 * atom + k, double(v));
                            }
                        } else {
                            const R v = sycl::reduce_over_group(
                                sg,
                                (fatIm * dtIm - fatRe * dtRe) * h2 * at.occMult,
                                sycl::plus<R>());
                            if (sg.leader())
                                atomicAddDouble(d_adp_ax, 6 * atom, double(v));
                        }
                    }
                    if (dOcc) {
                        const R v = sycl::reduce_over_group(
                            sg,
                            (fatRe * dtRe - fatIm * dtIm) * at.mult,
                            sycl::plus<R>());
                        if (sg.leader())
                            atomicAddDouble(d_occ_ax, atom, double(v));
                    }
                }
                if (valid) {
                    const size_t o = 2 * (size_t(chunk) * hklCount + id);
                    f_ax[o] = fRe + double(tileRe);
                    f_ax[o + 1] = fIm + double(tileIm);
                }
            });
    });

    sycl::host_accessor f_h(f_buf, sycl::read_only);
    sycl::host_accessor d_xyz_h(d_xyz_buf, sycl::read_only);
    sycl::host_accessor d_adp_h(d_adp_buf, sycl::read_only);
    sycl::host_accessor d_occ_h(d_occ_buf, sycl::read_only);
    for (int i = 0; i < hklCount; i++) {
        std::complex<REAL> sum = 0.0;
        for (int k = 0; k < atomChunks; k++) {
            const size_t o = 2 * (size_t(k) * hklCount + i);
            sum += std::complex<REAL>(f_h[o], f_h[o + 1]);
        }
        f[reflections[i]] = sum;
    }
    for (int atom = 0; atom < trueNAtoms; atom++) {
        auto &d = dTarget_dparam[atom];
        d.occupancy_derivatives += d_occ_h[atom];
        for (size_t j = 0; j < d.adp_derivatives.size(); j++)
            d.adp_derivatives[j] +=
                two_pi_squared * d_adp_h[6 * size_t(atom) + j];
        for (int j = 0; j < 3; j++)
            d.atomic_position_derivatives[j] +=
                -two_pi * d_xyz_h[3 * size_t(atom) + j];
    }
}

}  // namespace engine4_sycl
#endif

void HansenCoppens_SF_Engine4::calculateSF(
    const UnitCell &unitCell,
    const std::vector<sf_engine_data_types::HC_WfnParam> &wfnParams,  // per wfn
    const std::vector<sf_engine_data_types::HC_TypeParam>
        &typeParams,  // per type
    const std::vector<int> &atom_to_wfn_map,
    const std::vector<int> &atom_to_type_map,
    const std::vector<Vector3<REAL>> &atomicPositions,  // per atom
    const std::vector<std::vector<REAL>>
        &atomic_displacement_parameters,  // per atom and already premultiplied
                                          // by two_pi_squared
    const std::vector<REAL> &atomic_occupancy,
    const std::vector<std::complex<REAL>>
        &anomalous_dispersion,  // per atom // TODO use
    const std::vector<REAL> &atomic_multiplicity_factor,
    const std::vector<Matrix3<REAL>> &local_coordinate_systems,  // per atom
    const std::vector<sf_engine_data_types::SymmetryOperation> &symOps,
    bool centrosymmetric,                       // TODO use
    const Vector3<REAL> &inversionTranslation,  // TODO use
    const std::vector<Vector3<REAL>> &hVectors,
    const std::vector<Vector3i> &hkl_indices,  // unused
    std::vector<std::complex<REAL>> &f,
    std::vector<TargetFunctionAtomicParamDerivatives>
        &dTarget_dparam,  // per atom // TODO generate
    const std::vector<std::complex<REAL>> &dTarget_df,   // per hkl // TODO use
    const std::vector<bool> &include_atom_contribution,  // per atom
    int nThreads,
    const DerivativesSelector &derivativesSwitch,  // TODO use
    bool electron,                                 // TODO use
    const std::vector<int> &atomic_numbers)        // TODO use
{
    printStep("calculateSF start");
#ifndef SYCL
    if (mSettings.precision !=
        sf_engine_data_types::Engine4Settings::Precision::fp64)
        on_error::throwException(
            "Engine4 precision other than \"double\" needs a SYCL build",
            __FILE__,
            __LINE__);
#endif
    const int trueNAtoms = atom_to_wfn_map.size();
    std::vector<int> usedAtomIndices;
    usedAtomIndices.clear();
    for (int i = 0; i < trueNAtoms; i++) {
        if (include_atom_contribution[i]) usedAtomIndices.emplace_back(i);
    }
    const int hklCount = hVectors.size();
    const int nAtoms = usedAtomIndices.size();

    infrequentValueLog("nAtoms", nAtoms);
    for (int atom = 0; atom < nAtoms; atom++) {
        valueLog("usedAtomIndices[atom]", usedAtomIndices[atom]);
        for (int i = 0;
             i < atomic_displacement_parameters[usedAtomIndices[atom]].size();
             i++) {
            valueLog("atomic_displacement_parameters[usedAtomIndices[atom]]",
                     atomic_displacement_parameters[usedAtomIndices[atom]][i]);
        }
    }

    const int nSymOps = symOps.size();

    std::vector<Matrix3<REAL>> symOpMults;
    std::vector<int> symOpToMult;
    symOpToMult.resize(nSymOps);
    symOpMults.emplace_back(symOps[0].rotation);
    valueLog("symOpIdx", 0);
    valueLog("current(0,0)", symOps[0].rotation(0, 0));
    valueLog("current(0,1)", symOps[0].rotation(0, 1));
    valueLog("current(0,2)", symOps[0].rotation(0, 2));
    valueLog("current(1,0)", symOps[0].rotation(1, 0));
    valueLog("current(1,1)", symOps[0].rotation(1, 1));
    valueLog("current(1,2)", symOps[0].rotation(1, 2));
    valueLog("current(2,0)", symOps[0].rotation(2, 0));
    valueLog("current(2,1)", symOps[0].rotation(2, 1));
    valueLog("current(2,2)", symOps[0].rotation(2, 2));
    for (int symOpIdx = 1; symOpIdx < nSymOps; symOpIdx++) {
        auto &current = symOps[symOpIdx].rotation;
        valueLog("symOpIdx", symOpIdx);
        valueLog("current(0,0)", current(0, 0));
        valueLog("current(0,1)", current(0, 1));
        valueLog("current(0,2)", current(0, 2));
        valueLog("current(1,0)", current(1, 0));
        valueLog("current(1,1)", current(1, 1));
        valueLog("current(1,2)", current(1, 2));
        valueLog("current(2,0)", current(2, 0));
        valueLog("current(2,1)", current(2, 1));
        valueLog("current(2,2)", current(2, 2));
        bool isInMults = false;
        for (int multIdx = 0; multIdx < symOpMults.size(); multIdx++) {
            if (closeToZero(current - symOpMults[multIdx])) {
                isInMults = true;
                symOpToMult[symOpIdx] = multIdx;
                break;
            }
        }
        if (not isInMults) {
            symOpToMult[symOpIdx] = symOpMults.size();
            symOpMults.emplace_back(current);
        }
    }
    const int symOpMultCount = symOpMults.size();
    infrequentValueLog("symOpMultCount", symOpMultCount);

    std::vector<Vector3<REAL>> symOpOffsets;
    std::vector<int> symOpToOffset;
    symOpToOffset.resize(nSymOps);
    symOpOffsets.emplace_back(symOps[0].translation);
    valueLog("symOpIdx", 0);
    valueLog("current[0]", symOps[0].translation[0]);
    valueLog("current[1]", symOps[0].translation[1]);
    valueLog("current[2]", symOps[0].translation[2]);
    for (int symOpIdx = 1; symOpIdx < nSymOps; symOpIdx++) {
        auto &current = symOps[symOpIdx].translation;
        valueLog("symOpIdx", symOpIdx);
        valueLog("current[0]", current[0]);
        valueLog("current[1]", current[1]);
        valueLog("current[2]", current[2]);
        bool isInOffsets = false;
        for (int offsetIdx = 0; offsetIdx < symOpOffsets.size(); offsetIdx++) {
            if (closeToZero(current - symOpOffsets[offsetIdx])) {
                isInOffsets = true;
                symOpToOffset[symOpIdx] = offsetIdx;
                break;
            }
        }
        if (not isInOffsets) {
            symOpToOffset[symOpIdx] = symOpOffsets.size();
            symOpOffsets.emplace_back(current);
        }
    }
    const int symOpOffsetCount = symOpOffsets.size();
    infrequentValueLog("symOpOffsetCount", symOpOffsetCount);

    printStep("symOp deduplication");

    Vector3<int> minHkl = hkl_indices[0];
    Vector3<int> maxHkl = hkl_indices[0];
    Vector3<int> step = {0, 0, 0};
    // Vector3<REAL> minH = hVectors[0];
    // Vector3<REAL> maxH = hVectors[0];
    for (int hklIdx = 1; hklIdx < hklCount; hklIdx++) {
        const Vector3<int> &currentHkl = hkl_indices[hklIdx];
        const Vector3<REAL> &currentH = hVectors[hklIdx];
        for (int i = 0; i < 3; i++) {
            if (currentHkl[i] < minHkl[i]) {
                minHkl[i] = currentHkl[i];
                // minH[i] = currentH[i];
            }
            if (currentHkl[i] > maxHkl[i]) {
                maxHkl[i] = currentHkl[i];
                // maxH[i] = currentH[i];
            }
            const int diff = std::abs(currentHkl[i] - hkl_indices[0][i]);
            if (step[i] == 0)
                step[i] = diff;
            else if ((diff % step[i]) != 0) {
                step[i] = gcd(diff, step[i]);
            };
        }
    }

    for (int i = 0; i < 3; i++) {
        if (step[i] == 0) step[i] = 1;
    }

    infrequentValueLog("step[0]", step[0]);
    infrequentValueLog("step[1]", step[1]);
    infrequentValueLog("step[2]", step[2]);

    /*
     *    Vector3<REAL> scale;
     *    for (int i =0; i<3; i++){
     *        if (((maxHkl[i] - minHkl[i]) == 0) or closeToZero(maxH[i] -
  minH[i])){
     *          if ((maxHkl[i] == 0) or closeToZero(maxH[i])){
     *            scale[i]=1.0;
  } else {
    scale[i]=maxH[i]/maxHkl[i];
  }
  }
  else{
    scale[i]=(maxH[i] - minH[i]) / (maxHkl[i] - minHkl[i]);
  }
  }

  infrequentValueLog("scale[0]", scale[0]);
  infrequentValueLog("scale[1]", scale[1]);
  infrequentValueLog("scale[2]", scale[2]);
  */

    Vector3<int> nHkls;
    for (int i = 0; i < 3; i++) {
        const int diff = maxHkl[i] - minHkl[i];
        assert(diff % step[i] == 0);
        nHkls[i] = diff / step[i] + 1;
    }

    Vector3<int> nBins;
    for (int i = 0; i < 3; i++) {
        if ((nHkls[i] % binSize[i]) == 0)
            nBins[i] = nHkls[i] / binSize[i];
        else
            nBins[i] = (nHkls[i] / binSize[i]) + 1;
    }

    const int totalNBins = nBins[0] * nBins[1] * nBins[2];

    printStep("hkl binning");

    // [h*nk*nl + k*nl + l]
    std::vector<bool> isBinUsed;
    isBinUsed.resize(totalNBins, false);
    for (int hklIdx = 0; hklIdx < hklCount; hklIdx++) {
        const Vector3<int> &currentHkl = hkl_indices[hklIdx];
        Vector3<int> binIdx;
        for (int i = 0; i < 3; i++) {
            // assert((currentHkl[i] % step[i]) == 0)
            binIdx[i] = (currentHkl[i] - minHkl[i]) / (step[i] * binSize[i]);
        }
        isBinUsed[(binIdx[0] * nBins[1] + binIdx[1]) * nBins[2] + binIdx[2]] =
            true;
    }
    std::vector<int> allBinsMap;
    allBinsMap.resize(nBins[0] * nBins[1] * nBins[2]);
    std::vector<Vector3<int>> usedBins;
    usedBins.clear();
    for (int h = 0; h < nBins[0]; h++) {
        for (int k = 0; k < nBins[1]; k++) {
            for (int l = 0; l < nBins[2]; l++) {
                if (isBinUsed[(h * nBins[1] + k) * nBins[2] + l]) {
                    allBinsMap[(h * nBins[1] + k) * nBins[2] + l] =
                        usedBins.size();
                    usedBins.emplace_back(h, k, l);
                }
            }
        }
    }

    const int binCount = usedBins.size();

    infrequentValueLog("binCount", binCount);

    printStep("bin deduplication");

    vector<vector<Vector3d>> r_atom_rot(nAtoms,
                                        vector<Vector3<REAL>>(symOpMultCount));
#pragma omp parallel for num_threads(nThreads) collapse(2)
    for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
        for (int symOpMultIdx = 0; symOpMultIdx < symOpMultCount;
             symOpMultIdx++) {
            r_atom_rot[atomIdx][symOpMultIdx] =
                symOpMults[symOpMultIdx] *
                atomicPositions[usedAtomIndices[atomIdx]];
        }
    }

    ReciprocalLatticeUnitCell recUnitCell(unitCell);
    std::array<Vector3<REAL>, 3> stepCartesian;
    recUnitCell.fractionalToCartesian({(double)step[0], 0.0, 0.0},
                                      stepCartesian[0]);
    recUnitCell.fractionalToCartesian({0.0, (double)step[1], 0.0},
                                      stepCartesian[1]);
    recUnitCell.fractionalToCartesian({0.0, 0.0, (double)step[2]},
                                      stepCartesian[2]);

    std::vector<Vector3<REAL>> bin000Cartesian;
    bin000Cartesian.resize(binCount);
#pragma omp parallel for num_threads(nThreads)
    for (int binIdx = 0; binIdx < binCount; binIdx++) {
        Vector3<int> bin000;
        for (int i = 0; i < 3; i++) {
            bin000[i] = usedBins[binIdx][i] * step[i] * binSize[i] + minHkl[i];
            infrequentValueLog("bin000[i]", bin000[i]);
        }
        recUnitCell.fractionalToCartesian(bin000, bin000Cartesian[binIdx]);
        infrequentValueLog("bin000Cartesian[binIdx][0]",
                           bin000Cartesian[binIdx][0]);
        infrequentValueLog("bin000Cartesian[binIdx][1]",
                           bin000Cartesian[binIdx][1]);
        infrequentValueLog("bin000Cartesian[binIdx][2]",
                           bin000Cartesian[binIdx][2]);
    }

    printStep("fractional to cartesian conversion");

    // [atom][symOpMult | 0]
    std::vector<std::vector<Matrix3<REAL>>> rotatedUs;
    rotatedUs.resize(nAtoms);
    for (int atom = 0; atom < nAtoms; atom++) {
        rotatedUs[atom].resize(
            (atomic_displacement_parameters[usedAtomIndices[atom]].size() == 6)
                ? symOpMultCount
                : 0);
    }
#pragma omp parallel for num_threads(nThreads)
    for (int atom = 0; atom < nAtoms; atom++) {
        if (atomic_displacement_parameters[usedAtomIndices[atom]].size() == 6) {
            /*auto ftcMatrixT = recUnitCell.getFractionalToCartesianMatrix();
             *            ftcMatrixT.transpose();
             *            const auto orig =
             * recUnitCell.getFractionalToCartesianMatrix() *
             * U(atomic_displacement_parameters[usedAtomIndices[atom]]) *
             * ftcMatrixT;
             */
            valueLog("atom", atom);
            for (int i = 0; i < 6; i++) {
                valueLog(
                    "atomic_displacement_parameters[usedAtomIndices[atom]][i]",
                    atomic_displacement_parameters[usedAtomIndices[atom]][i]);
            }
            const auto orig =
                U(atomic_displacement_parameters[usedAtomIndices[atom]]);
            for (int symOpIdx = 0; symOpIdx < symOpMultCount; symOpIdx++) {
                Matrix3<REAL> symOpT;
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        symOpT(i, j) = symOpMults[symOpIdx](j, i);
                    }
                }
                // h is rotated as R^T h, so the exponent
                // (R^T h)^T U (R^T h) needs U' = R U R^T (as in Engine3)
                rotatedUs[atom][symOpIdx] =
                    symOpMults[symOpIdx] * orig * symOpT;
                /*
                 *                // trying to do M = symOp * orig * symOp^T
                 *                // because orig^T = orig and M^T = M
                 *                // it is enough to compute only 6/9 of acc and
            6/9 of M = P * symOp^T
                 *                  std::array<Matrix3<REAL>, 3> acc;
                 *                  for (int x=0; x<3; x++){
                 *                      for (int y=0; y<3; y++){
                 *                          for (int i=y; i<3; i++){
                 *                              acc[i](x, y) = symOp(i, y) *
            orig(x, i);
            }
            }
            }
            Matrix3<REAL> P;
            for (int x=0; x<3; x++){
                for (int y=0; y<3; y++){
                    for (int i=0; i<y; i++){
                        P(x, y) += acc[y](x, i);
            }
            for (int i=y; i<3; i++){
                P(x, y) += acc[i](x, y);
            }
            }
            }
            Matrix3<REAL> M;
            for (int x=0; x<3; x++){
                for (int y=0; y<=x; y++){
                    for (int i=0; i<3; i++){
                        M(x, y) += P(i, y) * symOp(i, x);
            }
            }
            }
            rotatedUs[atom][symOpIdx] = Matrix3<REAL>(
                M(0, 0), M(1, 0), M(2, 0),
                M(1, 0), M(1, 1), M(2, 1),
                M(2, 0), M(2, 1), M(2, 2));
                */
            }
        }
    }
    printStep("rotating Us");

#ifndef SYCL
    // the SYCL kernel evaluates phase and temperature factors directly per hkl,
    // so these per-bin tables are only built for the OpenMP path

    // [bin][atom][symOpMult | 1]
    std::vector<std::vector<std::vector<REAL>>> temperatureFactorRoots;
    temperatureFactorRoots.resize(binCount);
    for (int binIdx = 0; binIdx < binCount; binIdx++) {
        temperatureFactorRoots[binIdx].resize(nAtoms);
        for (int atom = 0; atom < nAtoms; atom++) {
            temperatureFactorRoots[binIdx][atom].resize(
                (atomic_displacement_parameters[usedAtomIndices[atom]].size() ==
                 1)
                    ? 1
                    : symOpMultCount);
        }
    }
#pragma omp parallel for num_threads(nThreads) collapse(2)
    for (int binIdx = 0; binIdx < binCount; binIdx++) {
        for (int atom = 0; atom < nAtoms; atom++) {
            bool iso =
                (atomic_displacement_parameters[usedAtomIndices[atom]].size() ==
                 1);
            if (iso) {
                REAL T1iso = std::exp(
                    -atomic_displacement_parameters[usedAtomIndices[atom]][0] *
                    (square(bin000Cartesian[binIdx][0]) +
                     square(bin000Cartesian[binIdx][1]) +
                     square(bin000Cartesian[binIdx][2])));
                temperatureFactorRoots[binIdx][atom][0] = T1iso;
            } else {
                for (int symOpIdx = 0; symOpIdx < symOpMultCount; symOpIdx++) {
                    Matrix3<REAL> currentU = rotatedUs[atom][symOpIdx];
                    REAL T1 = std::exp(-(
                        square(bin000Cartesian[binIdx][0]) * currentU(0, 0) +
                        square(bin000Cartesian[binIdx][1]) * currentU(1, 1) +
                        square(bin000Cartesian[binIdx][2]) * currentU(2, 2) +
                        2.0 *
                            (bin000Cartesian[binIdx][0] *
                                 bin000Cartesian[binIdx][1] * currentU(0, 1) +
                             bin000Cartesian[binIdx][0] *
                                 bin000Cartesian[binIdx][2] * currentU(0, 2) +
                             bin000Cartesian[binIdx][1] *
                                 bin000Cartesian[binIdx][2] * currentU(1, 2))));
                    temperatureFactorRoots[binIdx][atom][symOpIdx] = T1;
                }
            }
        }
    }

    printStep("temperature factor roots");

    // [bin][atom][symOp]
    std::vector<std::vector<std::vector<std::complex<REAL>>>> phaseFactorRoots;
    phaseFactorRoots.resize(binCount);
    for (int binIdx = 0; binIdx < binCount; binIdx++) {
        phaseFactorRoots[binIdx].resize(nAtoms);
        for (int atom = 0; atom < nAtoms; atom++) {
            phaseFactorRoots[binIdx][atom].resize(nSymOps);
        }
    }
#pragma omp parallel for num_threads(nThreads) collapse(3)
    for (int binIdx = 0; binIdx < binCount; binIdx++) {
        for (int atom = 0; atom < nAtoms; atom++) {
            for (int symOpIdx = 0; symOpIdx < nSymOps; symOpIdx++) {
                const REAL phase_angle_root =
                    two_pi *
                    (r_atom_rot[atom][symOpToMult[symOpIdx]] +
                     symOpOffsets[symOpToOffset[symOpIdx]]) *
                    bin000Cartesian[binIdx];
                const std::complex<REAL> result = {cos(phase_angle_root),
                                                   sin(phase_angle_root)};
                phaseFactorRoots[binIdx][atom][symOpIdx] = result;
            }
        }
    }

    printStep("phase factor roots");

    // [dir][atom][symOp][n]
    std::array<std::vector<std::vector<std::vector<std::complex<REAL>>>>, 3>
        phaseFactorMults;
    for (int i = 0; i < 3; i++) {
        phaseFactorMults[i].resize(nAtoms);
        for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
            phaseFactorMults[i][atomIdx].resize(nSymOps);
            for (int symOpIdx = 0; symOpIdx < nSymOps; symOpIdx++) {
                phaseFactorMults[i][atomIdx][symOpIdx].resize(binSize[i]);
            }
        }
    }
#pragma omp parallel for num_threads(nThreads) collapse(3)
    for (int i = 0; i < 3; i++) {
        for (int atom = 0; atom < nAtoms; atom++) {
            for (int symOpIdx = 0; symOpIdx < nSymOps; symOpIdx++) {
                const REAL phase_angle_mult =
                    two_pi *
                    (r_atom_rot[atom][symOpToMult[symOpIdx]] +
                     symOpOffsets[symOpToOffset[symOpIdx]]) *
                    stepCartesian[i];
                const std::complex<REAL> single = {cos(phase_angle_mult),
                                                   sin(phase_angle_mult)};
                std::complex<REAL> acc = 1.0;
                for (int j = 0; j < binSize[i]; j++) {
                    phaseFactorMults[i][atom][symOpIdx][j] = acc;
                    acc *= single;
                }
            }
        }
    }

    printStep("phase factor multipliers");

    // [h*nk*nl + k*nl + l][atom][symOp]
    std::vector<std::vector<std::vector<std::complex<REAL>>>> virtHklPhase;
    if constexpr (virtHklPhaseFlag) {
        virtHklPhase.resize(binSize[0] * binSize[1] * binSize[2]);
        for (int hklIdx = 0; hklIdx < (binSize[0] * binSize[1] * binSize[2]);
             hklIdx++) {
            virtHklPhase[hklIdx].resize(nAtoms);
            for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
                virtHklPhase[hklIdx][atomIdx].resize(nSymOps);
            }
        }
#pragma omp parallel for num_threads(nThreads) collapse(4)
        for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
            for (int h = 0; h < binSize[0]; h++) {
                for (int k = 0; k < binSize[1]; k++) {
                    for (int l = 0; l < binSize[2]; l++) {
                        for (int symOpIdx = 0; symOpIdx < nSymOps; symOpIdx++) {
                            virtHklPhase[(h * binSize[1] + k) * binSize[2] +
                                         l][atomIdx][symOpIdx] =
                                phaseFactorMults[0][atomIdx][symOpIdx][h] *
                                phaseFactorMults[1][atomIdx][symOpIdx][k] *
                                phaseFactorMults[2][atomIdx][symOpIdx][l];
                        }
                    }
                }
            }
        }
    }

    printStep("virtual hkl phase factors");

    // [dir][atom][symOpMult | 1][n]
    std::array<std::vector<std::vector<std::vector<REAL>>>, 3>
        temperatureFactorMults;
    for (int i = 0; i < 3; i++) {
        temperatureFactorMults[i].resize(nAtoms);
        for (int atom = 0; atom < nAtoms; atom++) {
            temperatureFactorMults[i][atom].resize(
                (atomic_displacement_parameters[usedAtomIndices[atom]].size() ==
                 1)
                    ? 1
                    : symOpMultCount);
            for (int symOp = 0;
                 symOp < ((atomic_displacement_parameters[usedAtomIndices[atom]]
                               .size() == 1)
                              ? 1
                              : symOpMultCount);
                 symOp++) {
                temperatureFactorMults[i][atom][symOp].resize(binSize[i]);
            }
        }
    }
#pragma omp parallel for num_threads(nThreads) collapse(2)
    for (int i = 0; i < 3; i++) {
        for (int atom = 0; atom < nAtoms; atom++) {
            bool iso =
                (atomic_displacement_parameters[usedAtomIndices[atom]].size() ==
                 1);
            if (iso) {
                REAL c = std::exp(
                    -atomic_displacement_parameters[usedAtomIndices[atom]][0] *
                    (square(stepCartesian[i][0]) + square(stepCartesian[i][1]) +
                     square(stepCartesian[i][2])));
                REAL mult = 1.0;
                REAL acc = c;
                REAL c_pow = square(c);
                temperatureFactorMults[i][atom][0][0] = 1.0;
                for (int j = 1; j < binSize[i]; j++) {
                    // mult*=pow(c, j*2 - 1);
                    mult *= acc;
                    temperatureFactorMults[i][atom][0][j] = mult;
                    acc *= c_pow;
                }
            } else {
                for (int symOp = 0; symOp < symOpMultCount; symOp++) {
                    Matrix3<REAL> currentU = rotatedUs[atom][symOp];
                    REAL c = std::exp(
                        -(square(stepCartesian[i][0]) * currentU(0, 0) +
                          square(stepCartesian[i][1]) * currentU(1, 1) +
                          square(stepCartesian[i][2]) * currentU(2, 2) +
                          2.0 * (stepCartesian[i][0] * stepCartesian[i][1] *
                                     currentU(0, 1) +
                                 stepCartesian[i][0] * stepCartesian[i][2] *
                                     currentU(0, 2) +
                                 stepCartesian[i][1] * stepCartesian[i][2] *
                                     currentU(1, 2))));
                    REAL mult = 1.0;
                    REAL acc = c;
                    REAL c_pow = square(c);
                    temperatureFactorMults[i][atom][symOp][0] = 1.0;
                    for (int j = 1; j < binSize[i]; j++) {
                        // mult*=pow(c, j*2 - 1);
                        mult *= acc;
                        temperatureFactorMults[i][atom][symOp][j] = mult;
                        acc *= c_pow;
                    }
                }
            }
        }
    }

    printStep("temperature factor multipliers");

    // [dir][atom][symOpMult | 1][n][m]
    std::array<std::vector<std::vector<std::vector<std::vector<REAL>>>>, 3>
        temperatureFactorMultsSquare;
    for (int i = 0; i < 3; i++) {
        temperatureFactorMultsSquare[i].resize(nAtoms);
        for (int atom = 0; atom < nAtoms; atom++) {
            temperatureFactorMultsSquare[i][atom].resize(
                (atomic_displacement_parameters[usedAtomIndices[atom]].size() ==
                 1)
                    ? 1
                    : symOpMultCount);
            for (int symOp = 0;
                 symOp < ((atomic_displacement_parameters[usedAtomIndices[atom]]
                               .size() == 1)
                              ? 1
                              : symOpMultCount);
                 symOp++) {
                temperatureFactorMultsSquare[i][atom][symOp].resize(
                    binSize[(i + 1) % 3]);
                for (int n = 0; n < binSize[(i + 1) % 3]; n++) {
                    temperatureFactorMultsSquare[i][atom][symOp][n].resize(
                        binSize[(i + 2) % 3]);
                }
            }
        }
    }
#pragma omp parallel for num_threads(nThreads) collapse(2)
    for (int i = 0; i < 3; i++) {
        for (int atom = 0; atom < nAtoms; atom++) {
            bool iso =
                (atomic_displacement_parameters[usedAtomIndices[atom]].size() ==
                 1);
            int ns = (i + 1) % 3;
            int ms = (i + 2) % 3;
            if (iso) {
                REAL c = std::exp(
                    -2.0 *
                    atomic_displacement_parameters[usedAtomIndices[atom]][0] *
                    (stepCartesian[ns][0] * stepCartesian[ms][0] +
                     stepCartesian[ns][1] * stepCartesian[ms][1] +
                     stepCartesian[ns][2] * stepCartesian[ms][2]));
                REAL mult = 1.0;
                for (int n = 0; n < binSize[ns]; n++) {
                    REAL acc = 1.0;
                    for (int m = 0; m < binSize[ms]; m++) {
                        temperatureFactorMultsSquare[i][atom][0][n][m] = acc;
                        acc *= mult;
                    }
                    mult *= c;
                }
            } else {
                for (int symOp = 0; symOp < symOpMultCount; symOp++) {
                    Matrix3<REAL> currentU = rotatedUs[atom][symOp];
                    REAL c = std::exp(
                        -2.0 * (stepCartesian[ns][0] * stepCartesian[ms][0] *
                                    currentU(0, 0) +
                                stepCartesian[ns][1] * stepCartesian[ms][1] *
                                    currentU(1, 1) +
                                stepCartesian[ns][2] * stepCartesian[ms][2] *
                                    currentU(2, 2) +
                                (stepCartesian[ns][0] * stepCartesian[ms][1] +
                                 stepCartesian[ns][1] * stepCartesian[ms][0]) *
                                    currentU(0, 1) +
                                (stepCartesian[ns][0] * stepCartesian[ms][2] +
                                 stepCartesian[ns][2] * stepCartesian[ms][0]) *
                                    currentU(0, 2) +
                                (stepCartesian[ns][1] * stepCartesian[ms][2] +
                                 stepCartesian[ns][2] * stepCartesian[ms][1]) *
                                    currentU(1, 2)));
                    REAL mult = 1.0;
                    for (int n = 0; n < binSize[ns]; n++) {
                        REAL acc = 1.0;
                        for (int m = 0; m < binSize[ms]; m++) {
                            temperatureFactorMultsSquare[i][atom][symOp][n][m] =
                                acc;
                            acc *= mult;
                        }
                        mult *= c;
                    }
                }
            }
        }
    }

    printStep("temperature factor square multipliers");

    // [h*nk*nl + k*nl + l][atom][symOpMult | 1]
    std::vector<std::vector<std::vector<REAL>>> virtHklTemperature;
    if constexpr (virtHklTemperatureFlag) {
        virtHklTemperature.resize(binSize[0] * binSize[1] * binSize[2]);
        for (int hklIdx = 0; hklIdx < (binSize[0] * binSize[1] * binSize[2]);
             hklIdx++) {
            virtHklTemperature[hklIdx].resize(nAtoms);
            for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
                virtHklTemperature[hklIdx][atomIdx].resize(
                    (atomic_displacement_parameters[usedAtomIndices[atomIdx]]
                         .size() == 1)
                        ? 1
                        : symOpMultCount);
            }
        }
#pragma omp parallel for num_threads(nThreads) collapse(4)
        for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
            for (int h = 0; h < binSize[0]; h++) {
                for (int k = 0; k < binSize[1]; k++) {
                    for (int l = 0; l < binSize[2]; l++) {
                        for (int symOp = 0;
                             symOp < ((atomic_displacement_parameters
                                           [usedAtomIndices[atomIdx]]
                                               .size() == 1)
                                          ? 1
                                          : symOpMultCount);
                             symOp++) {
                            virtHklTemperature[(h * binSize[1] + k) *
                                                   binSize[2] +
                                               l][atomIdx][symOp] =
                                temperatureFactorMults[0][atomIdx][symOp][h] *
                                temperatureFactorMults[1][atomIdx][symOp][k] *
                                temperatureFactorMults[2][atomIdx][symOp][l] *
                                temperatureFactorMultsSquare[0][atomIdx][symOp]
                                                            [k][l] *
                                temperatureFactorMultsSquare[1][atomIdx][symOp]
                                                            [l][h] *
                                temperatureFactorMultsSquare[2][atomIdx][symOp]
                                                            [h][k];
                        }
                    }
                }
            }
        }
    }

    printStep("virtual hkl temperature factors");

    // [bin][atom][symOpMult | 1]
    std::vector<std::vector<std::vector<Vector3<REAL>>>>
        perBinTemperatureFactorMult;
    perBinTemperatureFactorMult.resize(binCount);
    for (int binIdx = 0; binIdx < binCount; binIdx++) {
        perBinTemperatureFactorMult[binIdx].resize(nAtoms);
        for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
            perBinTemperatureFactorMult[binIdx][atomIdx].resize(
                (atomic_displacement_parameters[usedAtomIndices[atomIdx]]
                     .size() == 1)
                    ? 1
                    : symOpMultCount);
        }
    }
#pragma omp parallel for num_threads(nThreads) collapse(3)
    for (int binIdx = 0; binIdx < binCount; binIdx++) {
        for (int atom = 0; atom < nAtoms; atom++) {
            for (int i = 0; i < 3; i++) {
                if (atomic_displacement_parameters[usedAtomIndices[atom]]
                        .size() == 1) {
                    perBinTemperatureFactorMult[binIdx][atom][0][i] = std::exp(
                        -2.0 *
                        atomic_displacement_parameters[usedAtomIndices[atom]]
                                                      [0] *
                        (bin000Cartesian[binIdx] * stepCartesian[i]));
                } else {
                    for (int symOp = 0; symOp < symOpMultCount; symOp++) {
                        Matrix3<REAL> currentU = rotatedUs[atom][symOp];
                        perBinTemperatureFactorMult[binIdx][atom][symOp][i] =
                            std::exp(-2.0 *
                                     (bin000Cartesian[binIdx][0] *
                                          stepCartesian[i][0] * currentU(0, 0) +
                                      bin000Cartesian[binIdx][1] *
                                          stepCartesian[i][1] * currentU(1, 1) +
                                      bin000Cartesian[binIdx][2] *
                                          stepCartesian[i][2] * currentU(2, 2) +
                                      (bin000Cartesian[binIdx][0] *
                                           stepCartesian[i][1] +
                                       bin000Cartesian[binIdx][1] *
                                           stepCartesian[i][0]) *
                                          currentU(0, 1) +
                                      (bin000Cartesian[binIdx][0] *
                                           stepCartesian[i][2] +
                                       bin000Cartesian[binIdx][2] *
                                           stepCartesian[i][0]) *
                                          currentU(0, 2) +
                                      (bin000Cartesian[binIdx][1] *
                                           stepCartesian[i][2] +
                                       bin000Cartesian[binIdx][2] *
                                           stepCartesian[i][1]) *
                                          currentU(1, 2)));
                    }
                }
            }
        }
    }

    printStep("per bin temperature factor multipliers");

    // [bin][dir][n][atom][symOpMult | 1]
    std::vector<std::array<std::vector<std::vector<std::vector<REAL>>>, 3>>
        virtHklTMul;
    if constexpr (virtHklTMulFlag) {
        virtHklTMul.resize(binCount);
        for (int binIdx = 0; binIdx < binCount; binIdx++) {
            for (int i = 0; i < 3; i++) {
                virtHklTMul[binIdx][i].resize(binSize[i]);
                for (int n = 0; n < binSize[i]; n++) {
                    virtHklTMul[binIdx][i][n].resize(nAtoms);
                    for (int atom = 0; atom < nAtoms; atom++) {
                        virtHklTMul[binIdx][i][n][atom].resize(
                            (atomic_displacement_parameters
                                 [usedAtomIndices[atom]]
                                     .size() == 1)
                                ? 1
                                : symOpMultCount);
                    }
                }
            }
        }
#pragma omp parallel for num_threads(nThreads) collapse(3)
        for (int binIdx = 0; binIdx < binCount; binIdx++) {
            for (int i = 0; i < 3; i++) {
                for (int atom = 0; atom < nAtoms; atom++) {
                    for (int symOp = 0;
                         symOp <
                         ((atomic_displacement_parameters[usedAtomIndices[atom]]
                               .size() == 1)
                              ? 1
                              : symOpMultCount);
                         symOp++) {
                        REAL mult = 1.0;
                        for (int n = 0; n < binSize[i]; n++) {
                            virtHklTMul[binIdx][i][n][atom][symOp] = mult;
                            mult *= perBinTemperatureFactorMult[binIdx][atom]
                                                               [symOp][i];
                        }
                    }
                }
            }
        }
    }

    printStep("virtual hkl temperature multipliers");
#endif

    std::vector<int> usedWfns;
    usedWfns.clear();
    std::vector<int> usedTypes;
    usedTypes.clear();
    std::vector<std::array<int, 2>> usedWfnTypeCombo;
    usedWfnTypeCombo.clear();
    std::vector<int> atomToUsedWfnTypeCombo;
    atomToUsedWfnTypeCombo.resize(nAtoms);
    for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
        const int trueAtomIdx = usedAtomIndices[atomIdx];
        const int wfnIdx = atom_to_wfn_map[trueAtomIdx];
        const int typeIdx = atom_to_type_map[trueAtomIdx];

        int currentUsedWfnIdx = -1;
        for (int usedWfnIdx = 0; usedWfnIdx < usedWfns.size(); usedWfnIdx++) {
            if (usedWfns[usedWfnIdx] == wfnIdx) {
                currentUsedWfnIdx = usedWfnIdx;
                break;
            }
        }
        if (currentUsedWfnIdx < 0) {
            currentUsedWfnIdx = usedWfns.size();
            usedWfns.emplace_back(wfnIdx);
        }

        int currentUsedTypeIdx = -1;
        for (int usedTypeIdx = 0; usedTypeIdx < usedTypes.size();
             usedTypeIdx++) {
            if (usedTypes[usedTypeIdx] == typeIdx) {
                currentUsedTypeIdx = usedTypeIdx;
                break;
            }
        }
        if (currentUsedTypeIdx < 0) {
            currentUsedTypeIdx = usedTypes.size();
            usedTypes.emplace_back(typeIdx);
        }

        int currentUsedComboIdx = -1;
        for (int usedComboIdx = 0; usedComboIdx < usedWfnTypeCombo.size();
             usedComboIdx++) {
            if ((usedWfnTypeCombo[usedComboIdx][0] == currentUsedWfnIdx) and
                (usedWfnTypeCombo[usedComboIdx][1] == currentUsedTypeIdx)) {
                currentUsedComboIdx = usedComboIdx;
                break;
            }
        }
        if (currentUsedComboIdx < 0) {
            currentUsedComboIdx = usedWfnTypeCombo.size();
            std::array<int, 2> pair;
            pair[0] = currentUsedWfnIdx;
            pair[1] = currentUsedTypeIdx;
            usedWfnTypeCombo.emplace_back(pair);
        }

        atomToUsedWfnTypeCombo[atomIdx] = currentUsedComboIdx;
    }

    const int wfnCount = usedWfns.size();
    const int typeCount = usedTypes.size();
    const int comboCount = usedWfnTypeCombo.size();

    printStep("wfn and type deduplication");

    // [wfn][l]
    std::vector<std::vector<std::complex<REAL>>> N;
    N.resize(wfnParams.size());
    for (int wfnIdx = 0; wfnIdx < wfnCount; wfnIdx++) {
        N[usedWfns[wfnIdx]].resize(
            wfnParams[usedWfns[wfnIdx]].def_valence_pow.size());
    }
#pragma omp parallel for num_threads(nThreads)
    for (int wfnIdx = 0; wfnIdx < wfnCount; wfnIdx++) {
        const auto &wfn = wfnParams[usedWfns[wfnIdx]];
        const int nl = wfn.def_valence_pow.size();
        for (int l = 0; l < nl; l++) {
            std::complex<REAL> perL;
            const int rest = l % 4;
            if (rest == 0) {
                perL = {four_pi, 0.0};
            } else if (rest == 1) {
                perL = {0.0, four_pi};
            } else if (rest == 2) {
                perL = {-four_pi, 0.0};
            } else {
                perL = {0.0, -four_pi};
            }
            N[usedWfns[wfnIdx]][l] =
                perL * sto_atomic_wfn::stoDensityNormalizationFactor(
                           wfn.def_valence_pow[l], wfn.def_valence_exp);
        }
    }

    printStep("density normalization factor");

    f.resize(hklCount);

    dTarget_dparam.resize(trueNAtoms);
    for (int atomIdx = 0; atomIdx < trueNAtoms; atomIdx++) {
        dTarget_dparam[atomIdx].adp_derivatives.assign(
            atomic_displacement_parameters[atomIdx].size(), 0.0);
        dTarget_dparam[atomIdx].atomic_position_derivatives =
            Vector3<REAL>(0, 0, 0);
        dTarget_dparam[atomIdx].occupancy_derivatives = 0.0;
    }

#ifdef SYCL
    // typeMaxL and the electron form factors at h = 0 come from members; the
    // SYCL implementations are free functions
    std::vector<int> typeMaxL;
    {
        std::vector<int> type2Wfn;
        std::vector<std::vector<REAL>> defValSlaterNormalization;
        pre_hkl_loop_sf_calc(wfnParams,
                             typeParams,
                             atom_to_wfn_map,
                             atom_to_type_map,
                             type2Wfn,
                             defValSlaterNormalization,
                             typeMaxL);
    }
    std::vector<REAL> electronF000(trueNAtoms, 0.0);
    if (electron) electronScatteringAt000(atomic_numbers, electronF000);

    const engine4_sycl::SyclInputs in{wfnParams,
                                      typeParams,
                                      atom_to_wfn_map,
                                      atom_to_type_map,
                                      atomicPositions,
                                      atomic_displacement_parameters,
                                      atomic_occupancy,
                                      anomalous_dispersion,
                                      atomic_multiplicity_factor,
                                      local_coordinate_systems,
                                      symOps,
                                      hkl_indices,
                                      dTarget_df,
                                      derivativesSwitch,
                                      electron,
                                      atomic_numbers,
                                      trueNAtoms,
                                      hklCount,
                                      nAtoms,
                                      nSymOps,
                                      symOpMultCount,
                                      symOpOffsetCount,
                                      wfnCount,
                                      usedAtomIndices,
                                      symOpMults,
                                      symOpToMult,
                                      symOpOffsets,
                                      symOpToOffset,
                                      r_atom_rot,
                                      rotatedUs,
                                      recUnitCell,
                                      usedWfns,
                                      usedTypes,
                                      usedWfnTypeCombo,
                                      atomToUsedWfnTypeCombo,
                                      N,
                                      typeMaxL,
                                      electronF000};

    using Precision = sf_engine_data_types::Engine4Settings::Precision;
    const bool table = mSettings.radial ==
                       sf_engine_data_types::Engine4Settings::Radial::table;
    auto rebuilt = [&](auto real, const std::vector<int> &reflections) {
        using R = decltype(real);
        if (table)
            engine4_sycl::calculateSF_sycl_rebuilt<R, true>(
                in, reflections, 1, mSettings, f, dTarget_dparam);
        else
            engine4_sycl::calculateSF_sycl_rebuilt<R, false>(
                in, reflections, 1, mSettings, f, dTarget_dparam);
    };
    std::vector<int> allReflections(hklCount);
    std::iota(allReflections.begin(), allReflections.end(), 0);
    switch (mSettings.precision) {
        case Precision::fp64:
            engine4_sycl::calculateSF_sycl_fp64(in, f, dTarget_dparam);
            break;
        case Precision::mixed:
            if (electron) {
                const double maxH2 = 1.0 / (engine4_sycl::kElectronFp64MinD *
                                            engine4_sycl::kElectronFp64MinD);
                std::vector<int> fp32Reflections;
                std::vector<int> fp64Reflections;
                for (int i = 0; i < hklCount; i++) {
                    Vector3d h;
                    recUnitCell.fractionalToCartesian(
                        {double(hkl_indices[i][0]),
                         double(hkl_indices[i][1]),
                         double(hkl_indices[i][2])},
                        h);
                    if (h[0] * h[0] + h[1] * h[1] + h[2] * h[2] <= maxH2)
                        fp64Reflections.push_back(i);
                    else
                        fp32Reflections.push_back(i);
                }
                rebuilt(float(), fp32Reflections);
                // few reflections: radial functions per reflection, which
                // skips building the radial tables a second time, and the atom
                // loop split into chunks
                engine4_sycl::calculateSF_sycl_rebuilt<double, false>(
                    in,
                    fp64Reflections,
                    std::max(1,
                             std::min(nAtoms,
                                      engine4_sycl::kElectronFp64AtomChunks)),
                    mSettings,
                    f,
                    dTarget_dparam);
            } else {
                rebuilt(float(), allReflections);
            }
            break;
        case Precision::intermediate:
            rebuilt(double(), allReflections);
            break;
    }
#else
#pragma omp parallel for num_threads(nThreads) schedule(guided)
    for (int hklIdx = 0; hklIdx < hklCount; hklIdx++) {
        printInLoop("begin");
        valueLog("hklIdx", hklIdx);
        valueLog("hkl_indices[hklIdx][0]", hkl_indices[hklIdx][0]);
        valueLog("hkl_indices[hklIdx][1]", hkl_indices[hklIdx][1]);
        valueLog("hkl_indices[hklIdx][2]", hkl_indices[hklIdx][2]);
        Vector3<int> origBin;
        for (int i = 0; i < 3; i++) {
            origBin[i] =
                (hkl_indices[hklIdx][i] - minHkl[i]) / (step[i] * binSize[i]);
        }
        int binIdx =
            allBinsMap[(origBin[0] * nBins[1] + origBin[1]) * nBins[2] +
                       origBin[2]];

        printInLoop("bin index");
        valueLog("binIdx", binIdx);

        std::complex<REAL> f_acc = 0.0;

        Vector3<int> offset;
        for (int i = 0; i < 3; i++) {
            offset[i] = ((hkl_indices[hklIdx][i] - minHkl[i]) / step[i]) -
                        (usedBins[binIdx][i] * binSize[i]);
            valueLog("offset[i]", offset[i]);
        }

        printInLoop("offset");

        Vector3<REAL> cartesianH;
        recUnitCell.fractionalToCartesian({hkl_indices[hklIdx][0],
                                           hkl_indices[hklIdx][1],
                                           hkl_indices[hklIdx][2]},
                                          cartesianH);

        valueLog("cartesianH[0]", cartesianH[0]);
        valueLog("cartesianH[1]", cartesianH[1]);
        valueLog("cartesianH[2]", cartesianH[2]);

        printInLoop("fractional to cartesian conversion");

        REAL hLength = 0.0;
        for (int i = 0; i < 3; i++) {
            hLength += square(cartesianH[i]);
        }
        hLength = sqrt(hLength);

        printInLoop("length of h");

        std::vector<REAL> f_core;
        f_core.resize(wfnCount);
#pragma omp simd
        for (int wfnIdx = 0; wfnIdx < wfnCount; wfnIdx++) {
            const auto &wfn = wfnParams[usedWfns[wfnIdx]];
            const int kMax = wfn.core_coeff.size();
            for (int k = 0; k < kMax; k++)
                f_core[wfnIdx] +=
                    wfn.core_coeff[k] *
                    sto_scattering::gFunction(
                        0,
                        wfn.core_pow[k] + 2,
                        hLength,
                        wfn.core_exp[k]);  // TODO find out why pow+2
                                           // in all gFunction pow
            f_core[wfnIdx] *= four_pi;
        }

        printInLoop("core factor");

        std::vector<REAL> val;
        val.resize(comboCount);
#pragma omp simd
        for (int comboIdx = 0; comboIdx < comboCount; comboIdx++) {
            const auto &combo = usedWfnTypeCombo[comboIdx];
            const auto &wfn = wfnParams[usedWfns[combo[0]]];
            const auto &type = typeParams[usedTypes[combo[1]]];
            const int kMax = wfn.valence_coeff.size();
            const auto h = hLength / type.kappa_spherical;
            for (int k = 0; k < kMax; k++)
                val[comboIdx] +=
                    wfn.valence_coeff[k] *
                    sto_scattering::gFunction(
                        0, wfn.valence_pow[k] + 2, h, wfn.valence_exp[k]);
            val[comboIdx] *= type.p_val * four_pi;
        }

        printInLoop("valence component");

        Vector3<REAL> hVersor;
        for (int i = 0; i < 3; i++) {
            hVersor[i] = closeToZero(hLength) ? 0.0 : cartesianH[i] / hLength;
        }

        printInLoop("h versor");

        std::vector<std::vector<std::complex<REAL>>> virtHklPhaseCurrent;
        if constexpr (virtHklPhaseFlag)
            virtHklPhaseCurrent =
                virtHklPhase[(offset[0] * binSize[1] + offset[1]) * binSize[2] +
                             offset[2]];

        printInLoop("virtual hkl phase factors retreival");

        std::vector<std::vector<REAL>> virtHklTemperatureCurrent;
        if constexpr (virtHklTemperatureFlag)
            virtHklTemperatureCurrent =
                virtHklTemperature[(offset[0] * binSize[1] + offset[1]) *
                                       binSize[2] +
                                   offset[2]];

        printInLoop("virtual hkl temperature factors retreival");

        std::array<std::vector<std::vector<REAL>>, 3> virtHklTMulCurrent;
        if constexpr (virtHklTMulFlag) {
            for (int i = 0; i < 3; i++)
                virtHklTMulCurrent[i] = virtHklTMul[binIdx][i][offset[i]];
        }

        printInLoop("virtual hkl temperature multipliers retreival");

#pragma omp simd
        for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++) {
            std::complex<REAL> perAtomF = 0.0;
            std::vector<std::complex<REAL>> symOpFMult;
            symOpFMult.resize(symOpMultCount);
            for (int symOpIdx = 0; symOpIdx < nSymOps; symOpIdx++) {
                std::complex<REAL> localF =
                    phaseFactorRoots[binIdx][atomIdx][symOpIdx];
                valueLog("0 - localF", localF);
                if constexpr (virtHklPhaseFlag) {
                    localF *= virtHklPhaseCurrent[atomIdx][symOpIdx];
                } else {
                    localF *=
                        phaseFactorMults[0][atomIdx][symOpIdx][offset[0]] *
                        phaseFactorMults[1][atomIdx][symOpIdx][offset[1]] *
                        phaseFactorMults[2][atomIdx][symOpIdx][offset[2]];
                }
                valueLog("1 - localF", localF);
                symOpFMult[symOpToMult[symOpIdx]] += localF;
            }

            // const auto hVersorLocal =
            // local_coordinate_systems[usedAtomIndices[atomIdx]] * hVersor;

            bool iso = atomic_displacement_parameters[usedAtomIndices[atomIdx]]
                           .size() == 1;
            const int wfnIdx = atom_to_wfn_map[usedAtomIndices[atomIdx]];
            const auto &wfn = wfnParams[wfnIdx];
            const auto &type =
                typeParams[atom_to_type_map[usedAtomIndices[atomIdx]]];
            const auto anomalous =
                anomalous_dispersion.empty()
                    ? wfn.anomalous_scattering
                    : anomalous_dispersion[usedAtomIndices[atomIdx]];

            std::array<std::complex<REAL>, 6> d_adp_p;
            std::array<std::complex<REAL>, 3> d_xyz_p;

            for (int symOpIdx = 0; symOpIdx < symOpMultCount; symOpIdx++) {
                REAL localF =
                    temperatureFactorRoots[binIdx][atomIdx][iso ? 0 : symOpIdx];
                valueLog("2 - localF", localF);
                if constexpr (virtHklTemperatureFlag) {
                    localF *=
                        virtHklTemperatureCurrent[atomIdx][iso ? 0 : symOpIdx];
                } else {
                    localF *=
                        temperatureFactorMults[0][atomIdx][iso ? 0 : symOpIdx]
                                              [offset[0]] *
                        temperatureFactorMults[1][atomIdx][iso ? 0 : symOpIdx]
                                              [offset[1]] *
                        temperatureFactorMults[2][atomIdx][iso ? 0 : symOpIdx]
                                              [offset[2]] *
                        temperatureFactorMultsSquare[0][atomIdx]
                                                    [iso ? 0 : symOpIdx]
                                                    [offset[1]][offset[2]] *
                        temperatureFactorMultsSquare[1][atomIdx]
                                                    [iso ? 0 : symOpIdx]
                                                    [offset[2]][offset[0]] *
                        temperatureFactorMultsSquare[2][atomIdx]
                                                    [iso ? 0 : symOpIdx]
                                                    [offset[0]][offset[1]];
                }
                valueLog("3 - localF", localF);

                for (int i = 0; i < 3; i++) {
                    if constexpr (virtHklTMulFlag)
                        localF *=
                            virtHklTMulCurrent[i][atomIdx][iso ? 0 : symOpIdx];
                    else
                        localF *= pow(
                            perBinTemperatureFactorMult[binIdx][atomIdx]
                                                       [iso ? 0 : symOpIdx][i],
                            offset[i]);
                }

                valueLog("4 - localF", localF);

                const auto h =
                    (hVersor * symOpMults[symOpIdx]) *
                    local_coordinate_systems[usedAtomIndices[atomIdx]];
                valueLog("(square(h[0]) + square(h[1]) + square(h[2]))",
                         (square(h[0]) + square(h[1]) + square(h[2])));

                const int nl =
                    std::min(wfn.def_valence_pow.size(), type.p_lm.size());
                std::complex<REAL> dval;
                for (int l = 0; l < nl; l++) {
                    // may be ordered differently than in publication because
                    // the publication doesn't seem to have a consistent
                    // ordering of arguments passed to g
                    const REAL multPerL = sto_scattering::gFunction(
                        l,
                        wfn.def_valence_pow[l] + 2,
                        hLength / type.kappa_def_valence,
                        wfn.def_valence_exp);

                    REAL sumPerM = 0.0;
                    for (int m = -l; m <= l; m++) {
                        sumPerM += type.p_lm[l][m + l] *
                                   real_spherical_harmonics::densityNormalized(
                                       h, l, m);
                    }
                    dval += N[wfnIdx][l] * (multPerL * sumPerM);
                }

                valueLog("symOpFMult[symOpIdx]", symOpFMult[symOpIdx]);
                valueLog("dval", dval);
                valueLog(
                    "f_core[usedWfnTypeCombo[atomToUsedWfnTypeCombo[atomIdx]]["
                    "0]]",
                    f_core[usedWfnTypeCombo[atomToUsedWfnTypeCombo[atomIdx]]
                                           [0]]);
                valueLog("val[atomToUsedWfnTypeCombo[atomIdx]]",
                         val[atomToUsedWfnTypeCombo[atomIdx]]);

                perAtomF +=
                    symOpFMult[symOpIdx] * localF *
                    (dval +
                     f_core[usedWfnTypeCombo[atomToUsedWfnTypeCombo[atomIdx]]
                                            [0]] +
                     val[atomToUsedWfnTypeCombo[atomIdx]] + anomalous);

                const auto h_rot = (cartesianH * symOpMults[symOpIdx]);
                if (derivativesSwitch.d_adp and not iso) {
                    const std::array<REAL, 6> d_adp_p_part = {
                        h_rot[0] * h_rot[0],
                        h_rot[1] * h_rot[1],
                        h_rot[2] * h_rot[2],
                        h_rot[0] * h_rot[1] * 2,
                        h_rot[0] * h_rot[2] * 2,
                        h_rot[1] * h_rot[2] * 2};
                    for (int i = 0; i < 6; i++) {
                        d_adp_p[i] +=
                            d_adp_p_part[i] * symOpFMult[symOpIdx] * localF *
                            (dval +
                             f_core[usedWfnTypeCombo
                                        [atomToUsedWfnTypeCombo[atomIdx]][0]] +
                             val[atomToUsedWfnTypeCombo[atomIdx]] + anomalous);
                    }
                }
                if (derivativesSwitch.d_xyz) {
                    for (int i = 0; i < 3; i++) {
                        d_xyz_p[i] +=
                            h_rot[i] * symOpFMult[symOpIdx] * localF *
                            (dval +
                             f_core[usedWfnTypeCombo
                                        [atomToUsedWfnTypeCombo[atomIdx]][0]] +
                             val[atomToUsedWfnTypeCombo[atomIdx]] + anomalous);
                    }
                }
            }
            f_acc += perAtomF * atomic_occupancy[usedAtomIndices[atomIdx]] *
                     atomic_multiplicity_factor[usedAtomIndices[atomIdx]];

            if (derivativesSwitch.d_xyz) {
                for (int i = 0; i < 3; i++) {
                    dTarget_dparam[usedAtomIndices[atomIdx]]
                        .atomic_position_derivatives[i] -=
                        (dTarget_df[hklIdx].real() * d_xyz_p[i].imag() +
                         dTarget_df[hklIdx].imag() * d_xyz_p[i].real()) *
                        atomic_occupancy[usedAtomIndices[atomIdx]] *
                        atomic_multiplicity_factor[usedAtomIndices[atomIdx]] *
                        two_pi;
                }
            }
            if (derivativesSwitch.d_adp) {
                if (iso) {
                    const auto d_adp_part = perAtomF * square(hLength);
                    dTarget_dparam[usedAtomIndices[atomIdx]]
                        .adp_derivatives[0] +=
                        (d_adp_part.imag() * dTarget_df[hklIdx].imag() -
                         d_adp_part.real() * dTarget_df[hklIdx].real()) *
                        two_pi_squared *
                        atomic_occupancy[usedAtomIndices[atomIdx]] *
                        atomic_multiplicity_factor[usedAtomIndices[atomIdx]];
                } else {
                    for (int i = 0; i < 6; i++)
                        dTarget_dparam[usedAtomIndices[atomIdx]]
                            .adp_derivatives[i] +=
                            (d_adp_p[i].imag() * dTarget_df[hklIdx].imag() -
                             d_adp_p[i].real() * dTarget_df[hklIdx].real()) *
                            two_pi_squared *
                            atomic_occupancy[usedAtomIndices[atomIdx]] *
                            atomic_multiplicity_factor
                                [usedAtomIndices[atomIdx]];
                }
            }
            if (derivativesSwitch.d_occ) {
                const auto d_occ_part =
                    perAtomF *
                    atomic_multiplicity_factor[usedAtomIndices[atomIdx]];
                dTarget_dparam[usedAtomIndices[atomIdx]]
                    .occupancy_derivatives +=
                    d_occ_part.real() * dTarget_df[hklIdx].real() -
                    d_occ_part.imag() * dTarget_df[hklIdx].imag();
            }
        }
        printInLoop("atom loop");
        f[hklIdx] = f_acc;
        printInLoop("returning results");
    }
#endif

    printStep("main loop");

    // TODO add centrosymmetry support
    // TODO derivatives
    // TODO find out how to implement implement wfn.anomalous_scattering,
    // electron
    /*
     *    bool mUseIAM;
     *    std::vector<std::string> mIamAtomType;
     *    std::vector<int> mAtomToIamTypeMap;
     *    std::vector<NGaussianFormFactor> mIamFormFactors;
     */ // TODO use this
}  // calculateSF_parallel_2

void HansenCoppens_SF_Engine4::electronScatteringAt000(
    const std::vector<int> &atomic_numbers, std::vector<double> &f) {
    map<int, int> z_2_ff_idx;
    set<int> unique_z(atomic_numbers.begin(), atomic_numbers.end());
    vector<int> unique_z_vec(unique_z.begin(), unique_z.end());
    for (int i = 0; i < unique_z_vec.size(); i++)
        z_2_ff_idx[unique_z_vec[i]] = i;

    vector<double> ff_type;
    for (int i = 0; i < unique_z_vec.size(); i++)
        ff_type.push_back(
            n_gaussian_form_factors_table::getFormFactor(
                periodic_table::symbol(unique_z_vec[i]), "electron-IT")
                .calculate_h(0.0));

    int atomIdx, nAtoms = atomic_numbers.size();
    f.resize(nAtoms);
    for (atomIdx = 0; atomIdx < nAtoms; atomIdx++)
        f[atomIdx] = ff_type[z_2_ff_idx[atomic_numbers[atomIdx]]];
}

//---------------
/*
 * void calculateSF(
 *    const UnitCell &unitCell,
 *    const std::vector<sf_engine_data_types::HC_WfnParam> &wfn_parameters,
 *    const std::vector<sf_engine_data_types::HC_TypeParam> &type_parameters,
 *    const std::vector<int> &atom_to_wfn_map,
 *    const std::vector<int> &atom_to_type_map,
 *    const std::vector<Vector3<REAL> > &atomicPositions,
 *    const std::vector<std::vector<REAL> > &atomic_displacement_parameters,
 *    const std::vector<REAL> &atomic_occupancy,
 *    const std::vector<REAL> &atomic_multiplicity_factor,
 *    const std::vector<Matrix3<REAL> > &local_coordinate_systems,
 *    const std::vector<sf_engine_data_types::SymmetryOperation>
 * &symmetry_operations, bool centrosymmetric, const Vector3<REAL>
 * &inversionTranslation, const std::vector<Vector3<REAL> > &h_vectors, const
 * std::vector<Vector3i >& hkl_indices, std::vector<std::complex<REAL> > &f,
 *    std::vector<TargetFunctionAtomicParamDerivatives> &dTarget_dparam,
 *    const std::vector<std::complex<REAL> > &dTarget_df,
 *    const std::vector<bool> &include_atom_contribution,
 *    int nThreads);
 *
 */

void HansenCoppens_SF_Engine4::select_P10P20_atoms(
    const std::vector<sf_engine_data_types::HC_TypeParam> &type_parameters,
    const std::vector<int> &atom_to_type_map,
    std::vector<bool> &atom_selection) {
    int nTypes = type_parameters.size();
    int nAtoms = atom_to_type_map.size();
    vector<bool> pz_dz_type(nTypes, false);
    for (int typeIdx = 0; typeIdx < nTypes; typeIdx++) {
        auto const &plms = type_parameters[typeIdx].p_lm;
        if (plms.size() == 3)
            if (plms[0][0] == 0.0) {
                pz_dz_type[typeIdx] = true;
                for (int l = 1; l <= 2; l++)
                    for (int i = 0; i < 2 * l + 1; i++)
                        if (plms[l][i] != 0.0)
                            if (l != i) pz_dz_type[typeIdx] = false;
            }
    }
    atom_selection.resize(nAtoms);
    for (int atomIdx = 0; atomIdx < nAtoms; atomIdx++)
        atom_selection[atomIdx] = pz_dz_type[atom_to_type_map[atomIdx]];
}

}  // namespace discamb
